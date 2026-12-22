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

from keel.integrations._guard import guard, missing, sdk_call, unnamed, wait

try:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, BaseMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.tools import StructuredTool
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from pydantic import PrivateAttr
except ModuleNotFoundError as error:
    missing(error, "langchain_core", "langgraph", "keel.integrations.langgraph")

from keel.llm.types import Completion, CompletionRequest, Message, ToolCall
from keel.policy import Policy
from keel.spend.pricing import PRICED_AS_HINT, require_price
from keel.wrappers.byo import request_digest
from keel.wrappers.middleware import wrap

__all__ = ["KeelModel", "KeelTool", "guarded_model", "guarded_tool"]

# The real call of the chat model for the turn ``wrap`` is inside, sync or async.
_live: contextvars.ContextVar[Callable[[], Any] | None] = contextvars.ContextVar(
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
        call = _live.get()
        if call is None:
            raise RuntimeError(
                "KeelModel sets the live call before the turn, and none is set. "
                "This is a bug in Keel; please report it."
            )
        reply = call()
        if inspect.isawaitable(reply):
            reply = await reply
        usage = reply.usage_metadata or {}
        return Completion(
            content=reply.content if isinstance(reply.content, str) else str(reply.text),
            tool_calls=[
                ToolCall(str(item["id"]), item["name"], json.dumps(item["args"], sort_keys=True))
                for item in reply.tool_calls
            ],
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            response_id=reply.id,
        )


class KeelModel(BaseChatModel):
    """A LangChain chat model whose every turn is one capped, stored Keel step.

    Make it with ``guarded_model`` and use it as a ``with`` block around the run. Inside the
    block a ``guarded_tool``, ``durable_tool`` and ``wait_for_approval`` need no ``store`` or
    ``run_id``, and take the model's tenant and policy. Leaving the block stores how the run
    ended (``WrappedModel.as_run``) and closes the model's store connections, so make a new
    one for each start.

    The step is ``turn-{n}``, where ``n`` is how many model replies the transcript already
    holds, so a restart asks for the same step whether the graph starts from the top or
    from a LangGraph checkpoint. A stored turn is replayed only for the transcript and tools
    it was stored for. The first call a start makes at a step must be the one the run stored
    there, or it raises ``StepMismatch``. A later call at the step with other messages (a
    node that trims the history, a second agent that shares the model) is a turn of its
    own, stored beside the first and replayed for the same messages.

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

    def _request(self, messages: list[BaseMessage], stop: list[str] | None) -> CompletionRequest:
        turn = sum(isinstance(message, AIMessage) for message in messages)
        return CompletionRequest(
            messages=[_keel_message(message) for message in messages],
            model=self.wrapped.model,
            step=f"turn-{turn}",
            max_output_tokens=self.max_output_tokens,
            request_hash=_request_hash(messages, self.tool_specs, stop),
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        token = _live.set(lambda: self.inner.invoke(messages, stop=stop, **kwargs))
        try:
            completion = wait(self.wrapped.complete(self._request(messages, stop)))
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
        token = _live.set(lambda: self.inner.ainvoke(messages, stop=stop, **kwargs))
        try:
            completion = await self.wrapped.complete(self._request(messages, stop))
        finally:
            _live.reset(token)
        return ChatResult(generations=[ChatGeneration(message=_ai_message(completion))])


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
    ``max_tokens`` when it has one, else 1024. ``lease_seconds`` is how long a turn stays
    held after its process dies.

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
    wrapped = wrap(
        _Turn(str(_own(model, "_llm_type") or "langchain"), name),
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
    ``description``) and arguments. ``options`` are ``durable_tool``'s: ``name``, ``system``,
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
    if inspect.iscoroutinefunction(call):
        made = KeelTool.from_function(coroutine=call, name=name, description=description)
    else:
        made = KeelTool.from_function(func=call, name=name, description=description)
    return made  # type: ignore[return-value]


def _own(model: object, name: str) -> Any:
    value = getattr(model, name, None)
    return value if isinstance(value, str | int) and not isinstance(value, bool) else None


def _request_hash(messages: list[BaseMessage], tools: list[dict[str, Any]], stop: Any) -> str:
    """Hash what the model is asked. Message ids are left out: LangGraph makes new ones."""

    body = {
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
