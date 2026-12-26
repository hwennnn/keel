"""Keel under a LangGraph agent, or any graph that calls a LangChain chat model and tools.

LangGraph keeps the loop. ``guarded_model`` wraps the LangChain chat model the graph calls,
and ``guarded_tool`` makes the LangChain tools its tool node runs::

    from keel.integrations.langgraph import guarded_model, guarded_tool

    with guarded_model(
        chat_model, store="keel.sqlite", run_id="email-1", spend_cap=0.50
    ) as model:
        agent = create_agent(model, [
            guarded_tool(read_contact, system="crm", access="read"),
            guarded_tool(send, system="mail", approval="review"),
        ])
        state = agent.invoke({"messages": [("user", "Write to contact 17.")]})

``create_agent`` is ``langchain.agents.create_agent``, LangGraph 1.x's agent; any graph that
calls the model and runs the tools works the same. What is wrapped is LangChain's
``BaseChatModel`` and ``StructuredTool``, which LangGraph is built on, so the module imports
only ``langchain_core``. It needs LangGraph installed: the ``langgraph`` extra. Without it,
importing this module raises ``keel.MissingExtra``.
"""

from __future__ import annotations

import contextvars
import inspect
import json
import os
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import Any, Literal

from keel._aio import run_sync
from keel.integrations._guard import (
    as_sent,
    asks_cache,
    guard,
    long_cache,
    missing,
    own_message,
    sdk_call,
    unnamed,
)

try:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, BaseMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.tools import StructuredTool
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from pydantic import PrivateAttr
except ModuleNotFoundError as error:
    missing(error, "langchain_core", "langgraph", "keel.integrations.langgraph")

from keel.llm.adapters import anthropic_cache_reads, checked_counts
from keel.llm.counts import attr_count
from keel.llm.retry_policy import RetryPolicy
from keel.llm.types import Completion, CompletionRequest, Message, ToolCall, ToolSpec
from keel.policy import Policy
from keel.spend.pricing import PRICED_AS_HINT, require_price
from keel.wrappers.byo import own_containers, quiet_copy, request_digest, retry_count
from keel.wrappers.middleware import wrap

__all__ = ["KeelModel", "KeelTool", "guarded_model", "guarded_tool"]

# For the turn ``wrap`` is inside: the real call of the chat model, sync or async, and what the
# request carries, its settings and its messages' content.
_live: contextvars.ContextVar[tuple[Callable[[], Any], list[Any]] | None] = contextvars.ContextVar(
    "keel_langchain_live", default=None
)
_DEFAULT_OUTPUT_TOKENS = 1024


class _Turn:
    """What ``wrap`` calls once the reservation is made: one real call of the chat model.

    ``provider`` and ``model`` are what the ledger records and prices the token counts as.
    """

    def __init__(self, provider: str, model: str) -> None:
        self.provider = provider
        self.model = model

    async def complete(self, request: CompletionRequest) -> Completion:
        live = _live.get()
        if live is None:
            raise RuntimeError(
                "KeelModel sets the live call before the turn, and none is set. "
                "This is a bug in Keel; please report it."
            )
        call, sent = live
        reply = call()
        if inspect.isawaitable(reply):
            reply = await reply
        usage = reply.usage_metadata or {}
        completion = Completion(
            content=reply.content if isinstance(reply.content, str) else str(reply.text),
            tool_calls=[
                ToolCall(str(item["id"]), item["name"], json.dumps(item["args"], sort_keys=True))
                for item in reply.tool_calls
            ],
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            response_id=reply.id,
        )
        # Tokens written to the cache: Anthropic's 5-minute and 1-hour ones, and the ones the
        # reply does not split (``cache_creation``). Those are billed Anthropic's 1-hour rate.
        # LangChain never splits OpenAI's: they are for 30 minutes, the default, unless the
        # request asks for 12 hours.
        name = request.model or self.model
        details = usage.get("input_token_details") or {}
        short = attr_count(details, "ephemeral_5m_input_tokens") or 0
        long = attr_count(details, "ephemeral_1h_input_tokens") or 0
        unsplit = _cache_tokens(details, "cache_creation")
        if long_cache(name) == "12h" and not asks_cache(sent, "12h"):
            short += unsplit
        else:
            long += unsplit
        return checked_counts(
            completion,
            name,
            replied=bool(completion.content or completion.tool_calls),
            cache_writes=(short, long),
            # Tokens read from the cache, at Anthropic's read rate when the model is Claude.
            cache_reads=anthropic_cache_reads(
                self.provider, name, _cache_tokens(details, "cache_read")
            ),
        )


def _cache_tokens(details: Any, name: str) -> int:
    """A cached count from LangChain's ``input_token_details``. ``ChatOpenAI`` puts the service
    tier the reply names in front of it: ``flex_cache_creation``."""

    return sum(attr_count(details, tier + name) or 0 for tier in ("", "flex_", "priority_"))


class KeelModel(BaseChatModel):
    """A LangChain chat model whose every turn is one capped, stored Keel step.

    Make it with ``guarded_model`` and use it as a ``with`` block around the run. Inside the
    block a ``guarded_tool``, ``durable_tool`` and ``wait_for_approval`` need no ``store`` or
    ``run_id``, and take the model's tenant and policy. Leaving the block stores how the run
    ended (``WrappedModel.as_run``) and closes the model's store connections, so make a new
    one for each start.

    The step is ``turn-{n}``, where ``n`` is how many model replies the transcript already
    holds, so a restart asks for the same step whether the graph starts from the top or
    from a LangGraph checkpoint. A stored turn is replayed only for the transcript, tools,
    output schema and ``tool_choice`` it was stored for. The first call a start makes at a
    step must have the messages and tools the run stored there, or it raises
    ``StepMismatch``. A later call at the step with other messages (a node that trims the
    history, a second agent that shares the model), and any call with another output schema,
    is a turn of its own, stored beside the first and replayed for the same request.

    A stored turn keeps the reply's text, tool calls and token counts. Other content blocks
    are dropped. Tokens are not streamed: ``stream`` makes the one capped call and yields
    the whole reply as one chunk.
    """

    inner: Any
    wrapped: Any
    tool_specs: list[dict[str, Any]] = []
    max_output_tokens: int = _DEFAULT_OUTPUT_TOKENS
    _block: Any = PrivateAttr(default=None)

    @property
    def _llm_type(self) -> str:
        return "keel"

    def __enter__(self) -> KeelModel:
        self._block = self.wrapped.as_run()
        self._block.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        block, self._block = self._block, None
        if block is not None:
            block.__exit__(exc_type, exc, tb)
        return False

    def close(self) -> None:
        """Close the store connections the model holds, without saying how the run ended."""

        self.wrapped.close()

    def bind_tools(self, tools: Any, **kwargs: Any) -> KeelModel:
        specs = [convert_to_openai_tool(tool) for tool in tools]
        bound = self.inner.bind_tools(tools, **kwargs)
        return self.model_copy(update={"inner": bound, "tool_specs": specs})

    def _request(
        self, messages: list[BaseMessage], stop: list[str] | None, options: Mapping[str, Any]
    ) -> CompletionRequest:
        turn = sum(isinstance(message, AIMessage) for message in messages)
        settings = _settings(self.inner, options)
        asked = {name: _schema(settings[name]) for name in _ASKED if settings.get(name)}
        digest = _request_hash(messages, self.tool_specs, stop)
        request = CompletionRequest(
            messages=[_keel_message(message) for message in messages],
            # The bound tools and the output schema go out with every turn, so the estimate
            # counts them.
            tools=[
                *(_tool_spec(spec) for spec in self.tool_specs),
                *(ToolSpec("", "", {"spec": asked[name]}) for name in _SCHEMAS if name in asked),
            ],
            model=self.wrapped.model,
            step=f"turn-{turn}",
            max_output_tokens=self.max_output_tokens,
            request_hash=(
                _request_hash(messages, self.tool_specs, stop, asked) if asked else digest
            ),
            # What 0.4 and earlier stored for this request.
            partial_hash=digest if asked else None,
        )
        return as_sent(request, settings)

    def _sent(self, messages: list[BaseMessage], options: Mapping[str, Any]) -> list[Any]:
        return [_settings(self.inner, options), [message.content for message in messages]]

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        messages, stop, kwargs = _own_call(messages, stop, kwargs)
        token = _live.set(
            (lambda: self.inner.invoke(messages, stop=stop, **kwargs), self._sent(messages, kwargs))
        )
        try:
            completion = run_sync(self.wrapped.complete(self._request(messages, stop, kwargs)))
        finally:
            _live.reset(token)
        return ChatResult(generations=[ChatGeneration(message=_ai_message(completion))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        messages, stop, kwargs = _own_call(messages, stop, kwargs)
        token = _live.set(
            (
                lambda: self.inner.ainvoke(messages, stop=stop, **kwargs),
                self._sent(messages, kwargs),
            )
        )
        try:
            completion = await self.wrapped.complete(self._request(messages, stop, kwargs))
        finally:
            _live.reset(token)
        return ChatResult(generations=[ChatGeneration(message=_ai_message(completion))])


def _own_call(
    messages: list[BaseMessage], stop: list[str] | None, options: dict[str, Any]
) -> tuple[list[BaseMessage], list[str] | None, dict[str, Any]]:
    """The turn as it was asked for, whatever the graph does to its messages meanwhile."""

    own = [own_message(message) for message in messages]
    return own, own_containers(stop), own_containers(options)


class KeelTool(StructuredTool):
    """The LangChain tool ``guarded_tool`` makes. It names the tool call for the Keel step."""

    def run(
        self, tool_input: Any, *args: Any, tool_call_id: str | None = None, **kwargs: Any
    ) -> Any:
        with sdk_call(tool_call_id):
            return super().run(tool_input, *args, tool_call_id=tool_call_id, **kwargs)

    async def arun(
        self, tool_input: Any, *args: Any, tool_call_id: str | None = None, **kwargs: Any
    ) -> Any:
        with sdk_call(tool_call_id):
            return await super().arun(tool_input, *args, tool_call_id=tool_call_id, **kwargs)


def guarded_model(
    model: BaseChatModel,
    *,
    store: str | os.PathLike[str],
    run_id: str,
    spend_cap: float,
    tenant_id: str | None = None,
    policy: Policy | None = None,
    priced_as: str | None = None,
    task: str | None = None,
    input: Mapping[str, Any] | None = None,
    max_output_tokens: int | None = None,
    lease_seconds: float = 30.0,
    max_turns: int | None = None,
    max_tool_calls: int | None = None,
    max_repeats: int | None = None,
) -> KeelModel:
    """Put a LangChain chat ``model`` under Keel for one run. Use the result as a ``with`` block.

    ``store`` and ``run_id`` name the run: the same two on a later start replay what finished.
    ``spend_cap`` is the run's cap in dollars, held before each model turn and each priced
    tool. ``tenant_id`` records the run under a tenant and counts its spend toward the
    tenant's cap in ``policy``, whose ``tools`` are the allow list every ``guarded_tool`` is
    checked against. ``priced_as`` is the model id the token counts are priced as; it is
    needed when the model has no ``model_name`` or ``model`` of its own.
    ``max_output_tokens`` is the output each turn reserves before the call: the model's own
    ``max_tokens`` when it has one, else 1024. A larger limit the request itself carries (a
    model field, ``bind``, ``extra_body``) is reserved instead, and ``n`` replies reserve
    ``n`` times as much. ``lease_seconds`` is how long a turn stays held after its process dies.

    Keel makes the retries, and charges each try that sent a request. A model with a
    ``max_retries`` of its own, or one that holds an ``anthropic`` or ``openai`` client
    (``ChatOpenAI``, ``ChatAnthropic``), is called through a copy whose retries are off, and
    Keel makes as many tries as the model would have (``max_retries + 1``). Your model object
    is not changed. A model with neither is called as it is, with Keel's three tries: turn
    off any retries of its own, or each of Keel's tries may send several requests.

    ``task`` is the name the run is found under in a task table: the key of a function that
    runs this agent, so ``keel runs tick`` and ``keel serve`` can start the run again after an
    approval or a crash. ``input`` is the JSON object the run was started with, stored with
    it and handed back to that function as ``Call.input``; inside a task function leave it
    out, and the request's input is stored.

    ``max_turns``, ``max_tool_calls`` and ``max_repeats`` are the run's loop limits, off by
    default: the model turns it may take, the ``guarded_tool`` calls it may make, and the
    calls of one tool with the same arguments. A call past one raises ``LoopLimit`` before it
    is sent and the run reads ``failed``. The counts survive a restart; a replay adds none.
    """

    name = priced_as or _own(model, "model_name") or _own(model, "model")
    if not isinstance(name, str) or not name.strip():
        raise unnamed("claude-haiku-5-5")
    # A name the price table lacks is refused here, not billed at the fallback rate.
    require_price(name, PRICED_AS_HINT)
    reserve = max_output_tokens or _own(model, "max_tokens") or _DEFAULT_OUTPUT_TOKENS
    if isinstance(reserve, bool) or not isinstance(reserve, int) or reserve <= 0:
        raise ValueError(f"max_output_tokens must be a positive whole number, not {reserve!r}")
    model, retries = _quiet(model)
    wrapped = wrap(
        _Turn(str(_own(model, "_llm_type") or "langchain"), name),
        retry_policy=retries,
        spend_cap=spend_cap,
        store=os.fspath(store),
        run_id=run_id,
        tenant_id=tenant_id,
        policy=policy,
        lease_seconds=lease_seconds,
        task=task,
        input=input,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        max_repeats=max_repeats,
    )
    return KeelModel(inner=model, wrapped=wrapped, max_output_tokens=reserve)


def guarded_tool(
    fn: Callable[..., Any],
    *,
    approval: str | None = None,
    description: str | None = None,
    **options: Any,
) -> KeelTool:
    """Make a LangChain tool whose calls are ``durable_tool`` steps.

    ``fn`` is a plain function, sync or async: the model sees its name, docstring (or
    ``description``) and arguments. With neither a docstring nor a ``description``, the
    description is the tool's name. ``options`` are ``durable_tool``'s: ``name``, ``system``,
    ``access``, ``cost``, ``reconcile``, ``retry`` and the rest. Each call is keyed by the
    model's own tool-call id, ``tool:{name}:id-{id}``, so a run resumed from a LangGraph
    checkpoint, which skips the nodes that finished, still finds each call's step.
    ``approval`` names an approval each call waits for before it runs: one
    decision for each call, stored with the call's arguments, and ``approval_when=`` (a
    function of the call's arguments) limits it to the calls that need it. Use the tool
    inside ``with guarded_model(...)``, or pin it with ``store=`` and ``run_id=``.
    """

    call = guard(fn, approval, options)
    name = str(options.get("name") or getattr(fn, "__name__", "") or "tool")
    if description is None and not inspect.getdoc(fn):
        # LangChain refuses a tool with no description. The other two SDKs take a function
        # with no docstring, so the same plain function works under all three: the model is
        # shown the tool's name.
        description = name
    if inspect.iscoroutinefunction(call):
        made = KeelTool.from_function(coroutine=call, name=name, description=description)
    else:
        made = KeelTool.from_function(func=call, name=name, description=description)
    return made  # type: ignore[return-value]


# Where LangChain's chat models keep the SDK client they send through, besides their fields:
# ``ChatAnthropic`` builds these two on first use.
_LAZY_CLIENTS = ("_client", "_async_client")


def _retrying(value: object) -> bool:
    """Whether ``value`` is an SDK client that retries by itself: it has a ``max_retries``
    count and ``with_options``, as the ``anthropic`` and ``openai`` clients do."""

    if retry_count(getattr(value, "max_retries", None)) is None:
        return False
    return callable(getattr(value, "with_options", None))


def _quiet(model: BaseChatModel) -> tuple[BaseChatModel, RetryPolicy | None]:
    """``model`` as Keel calls it, and the retry policy Keel follows for it.

    A LangChain chat model retries a failed request itself: through its SDK client
    (``ChatOpenAI``, ``ChatAnthropic``; 2 retries by default) or its own ``max_retries``. Keel
    would see one turn while the provider got up to three requests, each of which may have
    been billed. So Keel makes the retries instead: the model is copied with ``max_retries``
    0 and with each SDK client it holds replaced by ``client.with_options(max_retries=0)``,
    and Keel makes the tries the model would have made. The caller's model is left as it
    was. A model with no ``max_retries`` and no SDK client is called as it is, with Keel's
    default policy, and so is one that cannot be copied.
    """

    held = dict(vars(model))
    clients = {name: value for name, value in held.items() if _retrying(value)}
    declared = retry_count(getattr(model, "max_retries", None))
    counts = [declared] if declared is not None else []
    if declared is None:
        # ``ChatOpenAI(max_retries=None)`` leaves the count to its client. A client the
        # model has not built yet is built with the model's own count, read above.
        for name in _LAZY_CLIENTS:
            try:
                value = getattr(model, name, None)
            except Exception:
                continue
            if _retrying(value):
                clients[name] = value
        counts = [retry_count(client.max_retries) or 0 for client in clients.values()]
    if not counts:
        return model, None
    retries = max(counts)
    if retries == 0 and not any(retry_count(c.max_retries) for c in clients.values()):
        return model, RetryPolicy(max_attempts=1)
    update: dict[str, Any] = {}
    if "max_retries" in type(model).model_fields:
        update["max_retries"] = 0
    try:
        quiet = model.model_copy(update=update)
        swapped: dict[int, Any] = {}
        for name, client in clients.items():
            made = quiet_copy(client)
            if made is None:
                return model, None
            swapped[id(client)] = made
            quiet.__dict__[name] = made
        # A resource the model keeps (``ChatOpenAI.client`` is ``chat.completions``) sends
        # through the client it was made from: make it again from the quiet one.
        for name, value in held.items():
            parent = swapped.get(id(getattr(value, "_client", None)))
            if parent is not None and name not in clients:
                quiet.__dict__[name] = type(value)(parent)
        # A client built on first use is built again by the copy, with ``max_retries`` 0.
        for name in _LAZY_CLIENTS:
            if name not in clients:
                quiet.__dict__.pop(name, None)
    except Exception:
        return model, None
    return quiet, RetryPolicy(max_attempts=retries + 1)


# The settings of a LangChain chat model that change what a turn costs, by its field's name.
_COST_FIELDS = (
    "max_tokens",
    "max_output_tokens",
    "n",
    "service_tier",
    "speed",
    "extra_body",
    "prompt_cache_options",
)


# The settings that hold an output schema, by the names LangChain's chat models bind it under.
_SCHEMAS = (
    *("response_format", "output_config", "output_format"),
    *("response_schema", "response_json_schema"),
)
# All that a turn's digest has beside its messages, tools and stop words.
_ASKED = (*_SCHEMAS, "tool_choice")


def _schema(value: Any) -> Any:
    """``value``, or its JSON schema when it is a Pydantic model class (``bind`` keeps it)."""

    made = getattr(value, "model_json_schema", None) if isinstance(value, type) else None
    return made() if callable(made) else value


def _settings(model: Any, options: Mapping[str, Any]) -> dict[str, Any]:
    """What the chat model sends beside the messages, as far as it changes the cost: its own
    fields and ``model_kwargs``, then what ``bind`` added, then the call's own ``options``."""

    bound: dict[str, Any] = {}
    while not isinstance(model, BaseChatModel) and hasattr(model, "bound"):
        bound = {**(getattr(model, "kwargs", None) or {}), **bound}
        model = model.bound
    own = {name: getattr(model, name, None) for name in _COST_FIELDS}
    return {**own, **(getattr(model, "model_kwargs", None) or {}), **bound, **options}


def _own(model: object, name: str) -> Any:
    value = getattr(model, name, None)
    return value if isinstance(value, str | int) and not isinstance(value, bool) else None


def _request_hash(
    messages: list[BaseMessage],
    tools: list[dict[str, Any]],
    stop: Any,
    asked: Mapping[str, Any] | None = None,
) -> str:
    """Hash what the model is asked. Message ids are left out: LangGraph makes new ones."""

    body = {
        **(asked or {}),
        "messages": [
            [
                message.type,
                message.content,
                getattr(message, "tool_calls", None) or [],
                getattr(message, "tool_call_id", ""),
            ]
            for message in messages
        ],
        "tools": tools,
        "stop": stop,
    }
    return request_digest(body)


_ROLES = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}


def _tool_spec(spec: Any) -> ToolSpec:
    """A bound tool, in the OpenAI shape ``bind_tools`` keeps, as the estimate reads it."""

    function = spec.get("function") if isinstance(spec, dict) else None
    body = function if isinstance(function, dict) else {}
    parameters = body.get("parameters")
    return ToolSpec(
        str(body.get("name") or ""),
        str(body.get("description") or ""),
        parameters if isinstance(parameters, dict) else {"spec": spec},
    )


def _keel_message(message: BaseMessage) -> Message:
    content = message.content if isinstance(message.content, str) else json.dumps(message.content)
    return Message(role=_ROLES.get(message.type, "user"), content=content)


def _ai_message(completion: Completion) -> AIMessage:
    usage = None
    if completion.input_tokens is not None and completion.output_tokens is not None:
        usage = {
            "input_tokens": completion.input_tokens,
            "output_tokens": completion.output_tokens,
            "total_tokens": completion.input_tokens + completion.output_tokens,
        }
    return AIMessage(
        content=completion.content,
        tool_calls=[
            {"name": call.name, "args": json.loads(call.arguments), "id": call.call_id}
            for call in completion.tool_calls
        ],
        usage_metadata=usage,
    )
