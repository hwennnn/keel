"""Keel under a Pydantic AI agent.

Pydantic AI keeps the loop: it calls the model, picks the tools and validates the arguments.
``guarded_model`` wraps its model and ``guarded_tool`` makes its tools::

    from keel.integrations.pydantic_ai import guarded_model, guarded_tool

    with guarded_model(
        "anthropic:claude-haiku-5-5", store="keel.sqlite", run_id="email-1", spend_cap=0.50
    ) as model:
        agent = Agent(model, tools=[
            guarded_tool(read_contact, system="crm", access="read"),
            guarded_tool(send, system="mail", approval="review"),
        ])
        result = agent.run_sync("Write to contact 17.")

Needs Pydantic AI: the ``pydantic-ai`` extra. Without it, importing this
module raises ``keel.MissingExtra``.
"""

from __future__ import annotations

import contextvars
import inspect
import json
import os
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import timedelta
from types import TracebackType
from typing import Any, Literal

from keel.integrations._guard import (
    as_sent,
    asks_cache,
    guard,
    long_cache,
    missing,
    own_message,
    refuse_stream,
    sdk_call,
)

try:
    from pydantic_ai import RunContext, Tool
    from pydantic_ai.messages import (
        CachePoint,
        ModelMessage,
        ModelMessagesTypeAdapter,
        ModelRequest,
        ModelResponse,
        TextPart,
        ToolCallPart,
        ToolReturnPart,
    )
    from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
    from pydantic_ai.models.wrapper import WrapperModel
    from pydantic_ai.settings import ModelSettings
except ModuleNotFoundError as error:
    missing(error, "pydantic_ai", "pydantic-ai", "keel.integrations.pydantic_ai")

from keel.llm.adapters import anthropic_cache_reads, checked_counts
from keel.llm.counts import attr_count
from keel.llm.retry import RetryPolicy
from keel.llm.types import Completion, CompletionRequest, Message, ToolCall, ToolSpec
from keel.policy import Policy
from keel.spend.pricing import PRICED_AS_HINT, require_price
from keel.wrappers.byo import own_containers, request_digest, retry_count
from keel.wrappers.middleware import WrappedRun, call_attempts, wrap
from keel.wrappers.sends import count_requests, sending

__all__ = ["KeelModel", "guarded_model", "guarded_tool"]

_Live = tuple[list[ModelMessage], ModelSettings | None, ModelRequestParameters]
_live: contextvars.ContextVar[_Live | None] = contextvars.ContextVar("keel_pai_live", default=None)


class KeelModel(WrapperModel):
    """A Pydantic AI model whose every request is one capped, stored Keel step.

    Make it with ``guarded_model`` and use it as a ``with`` block around the run. Inside the
    block a ``guarded_tool``, ``durable_tool`` and ``wait_for_approval`` need no ``store`` or
    ``run_id``, and take the model's tenant and policy. Leaving the block stores how the run
    ended (``WrappedModel.as_run``) and closes the model's store connections, so make a new
    one for each start.

    The step is ``turn-{n}``, where ``n`` counts the model responses already in the message
    history, so the same ``store`` and ``run_id`` replay a finished turn and do not call the
    model. The whole ``ModelResponse`` is stored and handed back on a replay. One guarded
    model is one run. The first call a start makes at a step must have the messages and
    tools the run stored there, or it raises ``StepMismatch``. A later call at the step with
    other messages, such as a second agent that shares the model, and any call with another
    output type or ``tool_choice``, is a turn of its own, stored beside the first.

    Streaming is refused: ``agent.run_stream`` raises ``StreamRefused`` (a ``KeelError`` and
    a ``NotImplementedError``) before the model is called. So are history compaction and
    batch requests through this model, which would call the provider with no reservation.
    """

    def __init__(
        self,
        wrapped: Model | str,
        *,
        store: str | os.PathLike[str],
        run_id: str,
        spend_cap: float,
        tenant_id: str | None = None,
        policy: Policy | None = None,
        priced_as: str | None = None,
        task: str | None = None,
        input: Mapping[str, Any] | None = None,
        lease_seconds: float = 30.0,
        max_turns: int | None = None,
        max_tool_calls: int | None = None,
        max_repeats: int | None = None,
    ) -> None:
        super().__init__(wrapped)
        self.store = os.fspath(store)
        self.run_id = run_id
        inner = _Inner(self.wrapped, priced_as)
        self._inner_quiet = inner.quiet
        self.keel = wrap(
            inner,
            retry_policy=inner.retry_policy,
            spend_cap=spend_cap,
            store=self.store,
            run_id=run_id,
            tenant_id=tenant_id,
            policy=policy,
            task=task,
            input=input,
            lease_seconds=lease_seconds,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            max_repeats=max_repeats,
        )
        self._block: WrappedRun | None = None

    def __enter__(self) -> KeelModel:
        self._block = self.keel.as_run()
        self._block.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        block, self._block = self._block, None
        if block is None:
            return False
        return block.__exit__(exc_type, exc, tb)

    def close(self) -> None:
        """Close the store connections the model holds, without saying how the run ended."""

        self.keel.close()

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        # The turn as it was asked for, whatever the caller does to the history meanwhile.
        messages = [_own(message) for message in messages]
        model_settings = own_containers(model_settings)
        transcript = [entry for message in messages for entry in _entries(message)]
        tools = [
            ToolSpec(tool.name, tool.description or "", tool.parameters_json_schema)
            for tool in model_request_parameters.function_tools
        ]
        turn = sum(isinstance(message, ModelResponse) for message in messages)
        settings = {**(self.wrapped.settings or {}), **(model_settings or {})}
        schemas = _output_schemas(model_request_parameters)
        asked = _asked(model_request_parameters, schemas, settings)
        digest = _digest(transcript, tools)
        request = CompletionRequest(
            messages=transcript,
            # The schemas of ``output_type=`` go out with the request, so the estimate counts them.
            tools=[*tools, *schemas],
            model=self.keel.model,
            step=f"turn-{turn}",
            request_hash=_digest(transcript, tools, asked) if asked else digest,
            # What 0.4 and earlier stored for this request.
            partial_hash=digest if asked else None,
        )
        request = as_sent(request, _as_named_by_the_api(settings, self.wrapped.system))
        token = _live.set((messages, model_settings, model_request_parameters))
        # A run's or an agent's own ``max_retries`` sets how many tries Keel makes for this
        # request, as it would have set the SDK client's (Keel turned those off).
        retries = _run_retries(model_settings) if self._inner_quiet else None
        tries = call_attempts.set(retries + 1 if retries is not None else None)
        try:
            completion = await self.keel.complete(request)
        finally:
            call_attempts.reset(tries)
            _live.reset(token)
        return ModelMessagesTypeAdapter.validate_json(completion.content)[0]  # type: ignore[return-value]

    @asynccontextmanager
    async def request_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[StreamedResponse]:
        raise refuse_stream(
            "pydantic_ai", "Use agent.run() or agent.run_sync(), not agent.run_stream()."
        )
        yield  # pragma: no cover

    async def compact_messages(self, *args: Any, **kwargs: Any) -> ModelResponse:
        raise NotImplementedError(
            "keel.integrations.pydantic_ai does not compact history: the compaction request "
            "would reach the model with no spend reservation. Compact with an unguarded model."
        )

    async def batch_create(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "keel.integrations.pydantic_ai does not send batch requests: a batch would reach "
            "the provider with no spend reservation."
        )


class _Inner:
    """What ``keel.wrap`` calls once the reservation is made: the real Pydantic AI request."""

    def __init__(self, model: Model, priced_as: str | None) -> None:
        self._model = model
        # ``wrap`` reads these two names for the ledger row and the policy's model list.
        self.provider = model.system
        self.model = priced_as or model.model_name
        # A name the price table lacks ("test", "function:...") is refused here, not billed
        # at the fallback rate.
        require_price(self.model, PRICED_AS_HINT)
        # The model's SDK client (``AsyncAnthropic``, ``AsyncOpenAI``, ``AsyncGroq``): its
        # retries are turned off for each request (``ModelSettings(max_retries=0)``) and Keel
        # makes them instead, as many as the model would have made, charging each try that
        # sent a request. Its HTTP requests are counted, so a try that sent none is released.
        client = _sdk_client(model)
        self._counted = count_requests(client)
        self.quiet = False
        self.retry_policy: RetryPolicy | None = None
        retries = _model_retries(model, client)
        if retries is not None:
            self.quiet = True
            self.retry_policy = RetryPolicy(max_attempts=retries + 1)

    async def complete(self, request: CompletionRequest) -> Completion:
        live = _live.get()
        if live is None:
            raise RuntimeError(
                "KeelModel.request sets the live request before the call, and none is set. "
                "This is a bug in Keel; please report it."
            )
        messages, settings, parameters = live
        merged = {**(self._model.settings or {}), **(settings or {})}
        if self.quiet:
            settings = ModelSettings({**(settings or {}), "max_retries": 0})
        # The cap layer releases the reservation only when no request left, or each one got an
        # error answer the provider does not bill (``keel.wrappers.sends``). A request sent
        # over a WebSocket (``openai_transport="websocket"``) is not seen by the HTTP hook, so
        # its failure is judged by its error alone, and billed.
        counted = self._counted if not _over_websocket(merged) else None
        with sending(counted=counted):
            response = await self._model.request(messages, settings, parameters)
        usage = response.usage
        name = request.model or self.model
        # Of the tokens written to the cache, the ones for the long-lived cache and the rest.
        # Pydantic AI has a count for Anthropic's 1-hour cache only. From any other provider the
        # reply does not say, so the request does.
        written = attr_count(usage, "cache_write_tokens") or 0
        long = min(written, attr_count(usage, "cache_write_1h_tokens") or 0)
        if written and not long and self.provider != "anthropic":
            long = written if _asks_long_cache(self._model, name, messages, merged) else 0
        completion = Completion(
            content=ModelMessagesTypeAdapter.dump_json([response]).decode(),
            tool_calls=[
                ToolCall(part.tool_call_id, part.tool_name, part.args_as_json_str())
                for part in response.parts
                if isinstance(part, ToolCallPart)
            ],
            # Keel prices these counts from its own table for the model's name.
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            stop_reason=response.finish_reason,
        )
        return checked_counts(
            completion,
            name,
            replied=any(isinstance(part, (TextPart, ToolCallPart)) for part in response.parts),
            cache_writes=(written - long, long),
            # Tokens read from the cache, at Anthropic's read rate when the model is Claude.
            cache_reads=anthropic_cache_reads(
                str(self.provider), name, attr_count(usage, "cache_read_tokens")
            ),
        )


def _asks_long_cache(
    model: Model, name: str, messages: list[ModelMessage], settings: Mapping[str, Any]
) -> bool:
    """Whether the request may write to the long-lived cache of the model priced as ``name``."""

    ttl = long_cache(name)
    # Pydantic AI's own reading of ``cache`` and of the provider's cache settings.
    kept = model.resolve_cache_retention(ModelSettings(**settings))  # type: ignore[typeddict-item]
    if kept is not None and kept >= timedelta(hours=int(ttl.removesuffix("h"))):
        return True
    if asks_cache(_as_named_by_the_api(settings, model.system), ttl):
        return True
    # A ``CachePoint``'s own lifetime. OpenAI ignores it, and it is never "12h".
    return any(
        isinstance(item, CachePoint) and item.ttl == ttl
        for message in messages
        for part in message.parts
        if isinstance(content := getattr(part, "content", None), (list, tuple))
        for item in content
    )


def _as_named_by_the_api(settings: Mapping[str, Any], system: str) -> dict[str, Any]:
    """``settings`` under the provider's own names: ``openai_service_tier`` is sent as
    ``service_tier`` and wins over the general one. To Anthropic the general one never asks
    for a faster mode: Pydantic AI sends ``"priority"`` there as ``"auto"``."""

    sent = dict(settings)
    if system == "anthropic":
        sent.pop("service_tier", None)
    for name, value in settings.items():
        for prefix in ("openai_", "anthropic_"):
            if name.startswith(prefix):
                sent[name.removeprefix(prefix)] = value
    return sent


def _over_websocket(settings: Mapping[str, Any]) -> bool:
    """Whether the request's settings send it over a WebSocket: ``openai_transport`` or any
    other ``*_transport`` set to ``"websocket"``."""

    return any(
        isinstance(name, str) and name.endswith("transport") and value == "websocket"
        for name, value in settings.items()
    )


def _run_retries(settings: Mapping[str, Any] | None) -> int | None:
    """The ``max_retries`` a request's own settings ask for (the run's or the agent's)."""

    return retry_count((settings or {}).get("max_retries"))


# The SDKs whose clients take ``max_retries`` from ``ModelSettings`` in Pydantic AI's models.
_RETRYING_SDKS = frozenset({"anthropic", "openai", "groq"})


def _sdk_client(model: Model) -> object:
    try:
        return getattr(model, "client", None)
    except Exception:
        return None


def _model_retries(model: Model, client: object) -> int | None:
    """The retries ``model``'s SDK client would make itself: its ``ModelSettings(max_retries=)``
    or the client's ``max_retries``. None for a model whose client Keel cannot quiet (no SDK
    client, or one Pydantic AI does not pass ``max_retries`` to): it is called as it is."""

    if client is None or type(client).__module__.split(".")[0] not in _RETRYING_SDKS:
        return None
    if not callable(getattr(client, "with_options", None)):
        return None
    retries = (model.settings or {}).get("max_retries")
    if retries is None:
        retries = getattr(client, "max_retries", None)
    return retry_count(retries)


def guarded_model(
    model: Model | str,
    *,
    store: str | os.PathLike[str],
    run_id: str,
    spend_cap: float,
    tenant_id: str | None = None,
    policy: Policy | None = None,
    priced_as: str | None = None,
    task: str | None = None,
    input: Mapping[str, Any] | None = None,
    lease_seconds: float = 30.0,
    max_turns: int | None = None,
    max_tool_calls: int | None = None,
    max_repeats: int | None = None,
) -> KeelModel:
    """Put a Pydantic AI ``model`` under Keel for one run. Use the result as a ``with`` block.

    ``store`` and ``run_id`` name the run: the same two on a later start replay what finished.
    ``spend_cap`` is the run's cap in dollars, held before each model turn and each priced
    tool. ``tenant_id`` records the run under a tenant and counts its spend toward the
    tenant's cap in ``policy``, whose ``tools`` are the allow list every ``guarded_tool`` is
    checked against. ``priced_as`` is the model id the token counts are priced as, when it is
    not the model's own name. ``lease_seconds`` is how long a turn stays held after its
    process dies.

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

    return KeelModel(
        model,
        store=store,
        run_id=run_id,
        spend_cap=spend_cap,
        tenant_id=tenant_id,
        policy=policy,
        priced_as=priced_as,
        task=task,
        input=input,
        lease_seconds=lease_seconds,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        max_repeats=max_repeats,
    )


def guarded_tool(
    fn: Callable[..., Any], *, approval: str | None = None, **options: Any
) -> Tool[Any]:
    """Make a Pydantic AI ``Tool`` whose calls are ``durable_tool`` steps.

    ``fn`` is a plain function, sync or async, with no ``RunContext`` parameter: the model
    sees its name, docstring and arguments. ``options`` are ``durable_tool``'s: ``name``,
    ``system``, ``access``, ``cost``, ``reconcile``, ``retry`` and the rest. Each call is keyed
    by the model's own tool-call id, ``tool:{name}:id-{id}``, so tools that run side by side
    replay whatever order they finish in. ``approval`` names an approval each call waits
    for before it runs: one decision for each call, stored with the call's arguments, and
    ``approval_when=`` (a function of the call's arguments) limits it to the calls that need
    it. Use the tool inside ``with guarded_model(...)``, or pin it with ``store=`` and
    ``run_id=``.

    """

    call = guard(fn, approval, options)
    signature = inspect.signature(call)
    first = next(iter(signature.parameters.values()), None)
    if first is not None and _is_context(first.annotation):
        raise ValueError(
            "guarded_tool takes a plain function. A RunContext parameter cannot be stored "
            "with the call's arguments."
        )

    invoke: Callable[..., Any]
    if inspect.iscoroutinefunction(call):

        async def invoke_async(ctx: RunContext[Any], *args: Any, **kwargs: Any) -> Any:
            with sdk_call(ctx.tool_call_id):
                return await call(*args, **kwargs)

        invoke = invoke_async
    else:

        def invoke_sync(ctx: RunContext[Any], *args: Any, **kwargs: Any) -> Any:
            with sdk_call(ctx.tool_call_id):
                return call(*args, **kwargs)

        invoke = invoke_sync

    context = inspect.Parameter(
        "ctx", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=RunContext[Any]
    )
    name = str(options.get("name") or getattr(fn, "__name__", "") or "tool")
    invoke.__signature__ = signature.replace(  # type: ignore[union-attr]
        parameters=[context, *signature.parameters.values()]
    )
    invoke.__name__ = name
    invoke.__qualname__ = getattr(fn, "__qualname__", name)
    invoke.__doc__ = fn.__doc__
    invoke.__module__ = getattr(fn, "__module__", invoke.__module__)
    hints = dict(getattr(fn, "__annotations__", {}))
    hints.pop("ctx", None)
    invoke.__annotations__ = {"ctx": RunContext[Any], **hints}
    return Tool(invoke, takes_ctx=True, name=name)


def _is_context(annotation: object) -> bool:
    if isinstance(annotation, str):
        return annotation.startswith("RunContext")
    return annotation is RunContext or getattr(annotation, "__origin__", None) is RunContext


def _own(message: ModelMessage) -> ModelMessage:
    own: ModelMessage = own_message(message)
    own.parts = [own_message(part) for part in own.parts]
    return own


def _entries(message: ModelMessage) -> list[Message]:
    """One Pydantic AI message as Keel transcript entries, without timestamps or run ids.

    The cap layer estimates the request from these, and the request hash is taken over them,
    so a restart that rebuilds the same transcript at another time still matches.
    """

    if isinstance(message, ModelResponse):
        calls = [
            ToolCall(part.tool_call_id, part.tool_name, part.args_as_json_str())
            for part in message.parts
            if isinstance(part, ToolCallPart)
        ]
        text = "".join(part.content for part in message.parts if isinstance(part, TextPart))
        return [Message("assistant", text, calls)]
    entries: list[Message] = []
    if isinstance(message, ModelRequest) and message.instructions:
        entries.append(Message("system", message.instructions))
    for part in message.parts:
        content = getattr(part, "content", "")
        body = content if isinstance(content, str) else json.dumps(content, default=str)
        if isinstance(part, ToolReturnPart):
            entries.append(Message("tool", body, tool_call_id=part.tool_call_id))
        else:
            role = "system" if part.part_kind == "system-prompt" else "user"
            entries.append(Message(role, body))
    return entries


def _output_schemas(parameters: ModelRequestParameters) -> list[ToolSpec]:
    """The schemas ``output_type=`` adds to a request; none for a plain text answer."""

    wanted = parameters.output_object
    if wanted is not None and not parameters.output_tools:
        # ``NativeOutput`` and ``PromptedOutput``: one schema, sent as no tool.
        return [ToolSpec(wanted.name or "", wanted.description or "", wanted.json_schema)]
    return [
        ToolSpec(tool.name, tool.description or "", tool.parameters_json_schema)
        for tool in parameters.output_tools
    ]


def _asked(
    parameters: ModelRequestParameters, schemas: list[ToolSpec], settings: Mapping[str, Any]
) -> dict[str, Any]:
    """What else changes the answer, as the digest has it: ``output_type=`` and
    ``tool_choice``. Empty for a request with neither."""

    asked: dict[str, Any] = {}
    if schemas:
        specs = [[spec.name, spec.description, spec.parameters] for spec in schemas]
        asked["output"] = [parameters.output_mode, parameters.allow_text_output, specs]
    if settings.get("tool_choice") is not None:
        asked["tool_choice"] = settings["tool_choice"]
    return asked


def _digest(
    transcript: list[Message], tools: list[ToolSpec], asked: Mapping[str, Any] | None = None
) -> str:
    body = {
        **(asked or {}),
        "messages": [
            [
                m.role,
                m.content,
                m.tool_call_id,
                [[c.call_id, c.name, c.arguments] for c in m.tool_calls],
            ]
            for m in transcript
        ],
        "tools": sorted(tool.name for tool in tools),
    }
    return request_digest(body)
