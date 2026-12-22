"""Wrap an OpenAI client so each Chat Completions or Responses turn is a durable, capped step.

The core does not import the OpenAI SDK: any object with ``chat.completions.create`` or
``responses.create`` works, a recorded fake included. The request hash follows the Anthropic
wrapper (every argument except transport knobs; ``None``, ``NotGiven`` and ``Omit`` count as
omitted), so a start whose first request at a step differs from the stored one raises
``StepMismatch``; a later, different request at the step is a turn of its own
(``WrappedModel.placed``). ``max_completion_tokens``, ``max_tokens`` or ``max_output_tokens``
is what the cap reserves.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn

from keel.llm.adapters import openai_completion, openai_responses_completion
from keel.llm.types import Completion, CompletionRequest, Message, Reply, ToolCall, ToolSpec
from keel.policy import Policy
from keel.runtime.credentials import CredentialResolver
from keel.runtime.loop_limits import loop_limits
from keel.runtime.tool_run import NO_SCOPE, RunScope, ToolRunScope, run_scope
from keel.spend.pricing import GPT5_MINI
from keel.wrappers.byo import (
    DurableStep,
    SdkValue,
    call_kwargs_var,
    check_no_stream,
    hash_call,
    is_unset,
    open_wrapped,
    positive_int,
    refuse_stream,
    sdk_raw,
    without_sdk_retries,
)
from keel.wrappers.client_keys import remember_client_keys
from keel.wrappers.sends import count_requests, sending

if TYPE_CHECKING:
    from keel.llm.retry import RetryPolicy

_IGNORED = frozenset({"extra_headers", "timeout", "extra_query", "idempotency_key"})


class OpenAIModel:
    """``complete`` for wrap. It calls one injected ``create``."""

    provider = "openai"

    def __init__(
        self,
        create: Callable[..., object],
        *,
        model: str,
        rates: tuple[float, float] | None,
        kind: str,
        client: object = None,
    ) -> None:
        self._create = create
        # The SDK client and the resource ``create`` belongs to, read for keys at every call.
        self._client = client
        self._resource = getattr(create, "__self__", None)
        # Each try's HTTP requests are counted when the client sends through httpx or httpx2,
        # so a try the SDK refused before sending is released (``keel.wrappers.sends``).
        self._counted = count_requests(client)
        self.model = model
        self._rates = rates
        self._kind = kind

    async def complete(self, request: CompletionRequest) -> Completion:
        body = dict(call_kwargs_var.get() or {})
        check_no_stream("wrap_openai", body)
        body.setdefault("model", request.model or self.model)
        # At every call, not once at the wrap: the key may have been rotated since, or be in
        # this call's ``extra_headers``. A provider can echo it in an error, which Keel stores.
        remember_client_keys(self._client, body, resource=self._resource)
        try:
            # The cap layer releases the reservation only when no request left, or each one
            # got an error answer the provider does not bill (``sending``).
            with sending(counted=self._counted):
                response = self._create(**body)
                if inspect.isawaitable(response):
                    response = await response
        except BaseException as exc:
            remember_client_keys(self._client, resource=self._resource, error=exc)
            raise
        remember_client_keys(self._client, resource=self._resource)
        if self._kind == "responses":
            mapped = openai_responses_completion(response, rates=self._rates)
            stop = _responses_stop(response)
        else:
            mapped = openai_completion(response, rates=self._rates)
            stop = _chat_stop(response)
        completion = mapped.as_completion()
        completion.input_tokens = mapped.usage.input_tokens
        completion.output_tokens = mapped.usage.output_tokens
        if isinstance(stop, str) and stop.strip():
            completion.stop_reason = stop.strip()
        if mapped.usage.cost_usd is not None:
            completion.priced_usd = mapped.usage.cost_usd
            completion.price_measured = True
        if self._kind == "responses":
            response_id = getattr(response, "id", None)
            if isinstance(response_id, str) and response_id.strip():
                completion.response_id = response_id.strip()
        # The SDK's own ``ChatCompletion`` or ``Response``, handed back now and on a replay.
        completion.raw = sdk_raw(response)
        return completion


class DurableOpenAI(ToolRunScope):
    """The client's ``chat.completions.create`` and ``responses.create``, durable and capped.

    ``with wrap_openai(...) as client`` binds the run for ``durable_tool`` until the block ends
    and closes the wrapper's connections there. Outside a ``with`` block, call ``close``.
    """

    _tool_spend_cap: float
    # ``None`` when the wrapped client has no such resource. ``Any`` so that
    # ``client.chat.completions.create(...)`` and ``client.responses.create(...)`` need no
    # ``None`` check in a caller that knows which API its client has.
    chat: Any
    responses: Any

    def __init__(
        self,
        chat: DurableStep | None,
        responses: DurableStep | None,
        *,
        awaitable: bool,
        store: str,
        run_id: str,
    ) -> None:
        self._tool_store = store
        self._tool_run_id = run_id
        self._tool_token = None
        self._steps = [step for step in (chat, responses) if step is not None]
        self.chat = None
        name = "wrap_async_openai" if awaitable else "wrap_openai"
        if chat is not None:
            self.chat = SimpleNamespace(
                completions=_Create(
                    chat, awaitable=awaitable, wrapper=name, path="chat.completions"
                )
            )
        self.responses = (
            None
            if responses is None
            else _Create(responses, awaitable=awaitable, wrapper=name, path="responses")
        )

    def close(self) -> None:
        for step in self._steps:
            step.close()


class _Create:
    def __init__(
        self,
        step: DurableStep,
        *,
        awaitable: bool,
        wrapper: str = "wrap_openai",
        path: str = "chat.completions",
    ) -> None:
        self._step = step
        self._awaitable = awaitable
        self._wrapper = wrapper
        self._path = path

    # A response from ``wrap_openai``, an awaitable of one from ``wrap_async_openai``; the two
    # share this class, so the return cannot say which. It is the SDK's own ``ChatCompletion``
    # or ``Response`` from an SDK client, live and on a replay.
    def create(self, **kwargs: SdkValue) -> Any:
        # Here, not in the coroutine, so an async caller is refused before it awaits.
        check_no_stream(self._wrapper, kwargs)
        if self._awaitable:
            return self._step.acreate(**kwargs)
        return self._step.create(**kwargs)

    def stream(self, *args: object, **kwargs: object) -> NoReturn:
        """Refused: a streamed turn would be neither capped, billed nor replayed."""

        raise refuse_stream(self._wrapper, f"{self._path}.stream()")


def wrap_openai(
    client: object,
    *,
    store: str | os.PathLike[str],
    spend_cap: float,
    run_id: str,
    model: str = GPT5_MINI,
    rates: tuple[float, float] | None = None,
    after_turn: Callable[[int], None] | None = None,
    tenant_id: str | None = None,
    policy: Policy | None = None,
    credentials: CredentialResolver | None = None,
    task: str | None = None,
    input: Mapping[str, Any] | None = None,
    max_turns: int | None = None,
    max_tool_calls: int | None = None,
    max_repeats: int | None = None,
) -> DurableOpenAI:
    """Wrap ``client`` so each Chat or Responses turn is a durable, capped step.

    ``spend_cap``, ``rates``, ``after_turn``, ``tenant_id``, ``policy``, ``credentials``,
    ``task``, ``input``, ``max_turns``, ``max_tool_calls`` and ``max_repeats`` mean what they
    do in ``wrap_messages``. ``create`` returns the SDK's own
    ``ChatCompletion`` or ``Response``, live and on a replay; from a client that is not the
    SDK's, such as ``FakeOpenAI``, a ``keel.llm.types.Reply`` with the same fields a loop
    reads and ``model_dump()``. ``stream=True`` and ``.stream()``
    raise ``NotImplementedError`` (also a ``ValueError``) before anything is sent, and a model
    with no price raises ``UnknownPrice`` unless ``rates`` is given. ``FakeOpenAI`` is a
    scripted client for offline use.
    """

    return _build(
        client,
        store=store,
        spend_cap=spend_cap,
        run_id=run_id,
        model=model,
        rates=rates,
        after_turn=after_turn,
        awaitable=False,
        scope=run_scope(
            tenant_id,
            policy,
            credentials,
            task,
            input,
            loop_limits(max_turns, max_tool_calls, max_repeats),
        ),
    )


def wrap_async_openai(
    client: object,
    *,
    store: str | os.PathLike[str],
    spend_cap: float,
    run_id: str,
    model: str = GPT5_MINI,
    rates: tuple[float, float] | None = None,
    after_turn: Callable[[int], None] | None = None,
    tenant_id: str | None = None,
    policy: Policy | None = None,
    credentials: CredentialResolver | None = None,
    task: str | None = None,
    input: Mapping[str, Any] | None = None,
    max_turns: int | None = None,
    max_tool_calls: int | None = None,
    max_repeats: int | None = None,
) -> DurableOpenAI:
    """Like ``wrap_openai``, but ``create`` is a coroutine."""

    return _build(
        client,
        store=store,
        spend_cap=spend_cap,
        run_id=run_id,
        model=model,
        rates=rates,
        after_turn=after_turn,
        awaitable=True,
        scope=run_scope(
            tenant_id,
            policy,
            credentials,
            task,
            input,
            loop_limits(max_turns, max_tool_calls, max_repeats),
        ),
    )


def _build(
    client: object,
    *,
    store: str | os.PathLike[str],
    spend_cap: float,
    run_id: str,
    model: str,
    rates: tuple[float, float] | None,
    after_turn: Callable[[int], None] | None,
    awaitable: bool,
    scope: RunScope = NO_SCOPE,
) -> DurableOpenAI:
    store = os.fspath(store)
    # The SDK client's keys: a provider can echo one in an error body, which Keel stores.
    # ``OpenAIModel.complete`` reads them again at every call.
    remember_client_keys(client)
    # The SDK's own retries would be sent and never charged: Keel makes them instead.
    sdk, retries = without_sdk_retries(client)
    completions, responses = _resources(sdk)
    chat_step = None
    responses_step = None
    if completions is not None:
        chat_step = _step(
            completions,
            store=store,
            spend_cap=spend_cap,
            run_id=run_id,
            model=model,
            rates=rates,
            after_turn=after_turn,
            kind="chat",
            client=sdk,
            retry_policy=retries,
            scope=scope,
            request_from=_chat_request,
            to_response=_chat_response,
            wrapper="wrap_async_openai" if awaitable else "wrap_openai",
        )
    if responses is not None:
        try:
            responses_step = _step(
                responses,
                store=store,
                spend_cap=spend_cap,
                run_id=run_id,
                model=model,
                rates=rates,
                after_turn=after_turn,
                kind="responses",
                client=sdk,
                retry_policy=retries,
                scope=scope,
                request_from=_responses_request,
                to_response=_responses_response,
                wrapper="wrap_async_openai" if awaitable else "wrap_openai",
            )
        except BaseException:
            if chat_step is not None:
                chat_step.close()
            raise
    made = DurableOpenAI(
        chat_step,
        responses_step,
        awaitable=awaitable,
        store=store,
        run_id=run_id.strip(),
    )
    made._tool_spend_cap = float(spend_cap)
    made._tool_scope = scope
    return made


def _step(
    resource: object,
    *,
    store: str | os.PathLike[str],
    spend_cap: float,
    run_id: str,
    model: str,
    rates: tuple[float, float] | None,
    after_turn: Callable[[int], None] | None,
    kind: str,
    request_from: Callable[[Mapping[str, SdkValue], str], CompletionRequest],
    to_response: Callable[[Completion, str], SimpleNamespace],
    client: object = None,
    scope: RunScope = NO_SCOPE,
    wrapper: str = "wrap_openai",
    retry_policy: RetryPolicy | None = None,
) -> DurableStep:
    create = getattr(resource, "create", None)
    if not callable(create):
        raise ValueError(f"wrap_openai needs {kind}.create. Got {type(resource).__name__}.")
    model_client = OpenAIModel(create, model=model, rates=rates, kind=kind, client=client)
    db, wrapped = open_wrapped(
        model_client,
        store=store,
        spend_cap=spend_cap,
        run_id=run_id,
        scope=scope,
        retry_policy=retry_policy,
    )
    return DurableStep(
        client=resource,
        wrapped=wrapped,
        store=db,
        run_id=run_id.strip(),
        model=model,
        after_turn=after_turn,
        request_from=request_from,
        to_response=to_response,
        wrapper=wrapper,
        priced=rates is not None,
    )


def _resources(client: object) -> tuple[object | None, object | None]:
    chat = getattr(client, "chat", None)
    completions = getattr(chat, "completions", None) if chat is not None else None
    responses = getattr(client, "responses", None)
    if completions is None and responses is None:
        raise ValueError(
            "wrap_openai needs a client with chat.completions.create or responses.create."
        )
    return completions, responses


def _named(kwargs: Mapping[str, SdkValue], model: str) -> str:
    named = kwargs.get("model")
    if isinstance(named, str) and named.strip():
        return named.strip()
    return model


def _chat_request(kwargs: Mapping[str, SdkValue], model: str) -> CompletionRequest:
    raw_messages = kwargs.get("messages")
    raw_tools = kwargs.get("tools")
    if is_unset(raw_messages):
        messages = []
    else:
        messages = [_chat_message(item) for item in raw_messages or ()]
    tools = [] if is_unset(raw_tools) else [_openai_tool(spec) for spec in raw_tools or ()]
    assistants = sum(1 for message in messages if message.role == "assistant")
    reserve = positive_int(kwargs.get("max_completion_tokens"))
    if reserve is None:
        reserve = positive_int(kwargs.get("max_tokens"))
    return CompletionRequest(
        messages=messages,
        tools=tools,
        model=_named(kwargs, model),
        step=f"chat:{assistants}",
        max_output_tokens=reserve,
        request_hash=hash_call(kwargs, model, ignored=_IGNORED),
    )


def _responses_request(kwargs: Mapping[str, SdkValue], model: str) -> CompletionRequest:
    raw_input = kwargs.get("input")
    raw_tools = kwargs.get("tools")
    messages = _responses_messages(raw_input)
    tools = [] if is_unset(raw_tools) else [_openai_tool(spec) for spec in raw_tools or ()]
    return CompletionRequest(
        messages=messages,
        tools=tools,
        model=_named(kwargs, model),
        step=_responses_step(kwargs),
        max_output_tokens=positive_int(kwargs.get("max_output_tokens")),
        request_hash=hash_call(kwargs, model, ignored=_IGNORED),
    )


def _chat_stop(response: object) -> str | None:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None
    reason = getattr(choices[0], "finish_reason", None)
    if isinstance(reason, str) and reason.strip():
        return reason.strip()
    return None


def _responses_stop(response: object) -> str | None:
    details = getattr(response, "incomplete_details", None)
    reason = getattr(details, "reason", None) if details is not None else None
    if isinstance(reason, str) and reason.strip():
        return reason.strip()
    status = getattr(response, "status", None)
    if isinstance(status, str) and status.strip():
        return status.strip()
    return None


def _chat_message(item: object) -> Message:
    role = item.get("role") if isinstance(item, dict) else getattr(item, "role", "")
    content = item.get("content") if isinstance(item, dict) else getattr(item, "content", "")
    if isinstance(item, dict):
        raw_calls = item.get("tool_calls")
    else:
        raw_calls = getattr(item, "tool_calls", None)
    calls = [] if is_unset(raw_calls) else [_chat_call(call) for call in raw_calls or ()]
    tool_call_id = ""
    if isinstance(item, dict):
        tool_call_id = str(item.get("tool_call_id") or "")
    else:
        tool_call_id = str(getattr(item, "tool_call_id", "") or "")
    return Message(
        role=str(role or ""),
        content=_text_of(content),
        tool_calls=calls,
        tool_call_id=tool_call_id,
    )


def _chat_call(call: object) -> ToolCall:
    function = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
    if isinstance(call, dict):
        call_id = call.get("id")
    else:
        call_id = getattr(call, "id", "")
    if isinstance(function, dict):
        name = function.get("name")
        arguments = function.get("arguments")
    else:
        name = getattr(function, "name", "")
        arguments = getattr(function, "arguments", "")
    return ToolCall(
        call_id=str(call_id or ""),
        name=str(name or ""),
        arguments=str(arguments or ""),
    )


def _responses_messages(raw: SdkValue) -> list[Message]:
    if is_unset(raw) or isinstance(raw, str) or raw is None:
        text = "" if is_unset(raw) or raw is None else str(raw)
        return [Message(role="user", content=text)] if text else []
    messages: list[Message] = []
    for item in raw or ():
        kind = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
        if kind == "function_call":
            if isinstance(item, dict):
                call_id = item.get("call_id") or item.get("id")
                name = item.get("name")
                arguments = item.get("arguments")
            else:
                call_id = getattr(item, "call_id", None) or getattr(item, "id", "")
                name = getattr(item, "name", "")
                arguments = getattr(item, "arguments", "")
            messages.append(
                Message(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            call_id=str(call_id or ""),
                            name=str(name or ""),
                            arguments=str(arguments or ""),
                        )
                    ],
                )
            )
            continue
        if kind == "function_call_output":
            output = item.get("output") if isinstance(item, dict) else getattr(item, "output", "")
            if isinstance(item, dict):
                call_id = item.get("call_id")
            else:
                call_id = getattr(item, "call_id", "")
            messages.append(
                Message(role="tool", content=_text_of(output), tool_call_id=str(call_id or ""))
            )
            continue
        messages.append(_chat_message(item))
    return messages


def _responses_step(kwargs: Mapping[str, SdkValue]) -> str:
    """First turn is ``responses:0``. A chain continues from the prior id.

    The usual loop sends ``previous_response_id`` and only the new items,
    so counting assistant items in ``input`` would reuse ``responses:0``.
    """

    prev = kwargs.get("previous_response_id")
    if is_unset(prev):
        return "responses:0"
    text = str(prev).strip()
    if not text:
        return "responses:0"
    return f"responses:{text}"


def _openai_tool(spec: object) -> ToolSpec:
    if isinstance(spec, dict):
        function = spec.get("function")
        if isinstance(function, dict):
            return ToolSpec(
                name=str(function.get("name") or ""),
                description=str(function.get("description") or ""),
                parameters=dict(function.get("parameters") or {}),
            )
        return ToolSpec(
            name=str(spec.get("name") or ""),
            description=str(spec.get("description") or ""),
            parameters=dict(spec.get("parameters") or spec.get("input_schema") or {}),
        )
    function = getattr(spec, "function", None)
    if function is not None:
        return ToolSpec(
            name=str(getattr(function, "name", "") or ""),
            description=str(getattr(function, "description", "") or ""),
            parameters=dict(getattr(function, "parameters", None) or {}),
        )
    return ToolSpec(
        name=str(getattr(spec, "name", "") or ""),
        description=str(getattr(spec, "description", "") or ""),
        parameters=dict(getattr(spec, "parameters", None) or {}),
    )


def _text_of(content: object) -> str:
    if is_unset(content) or content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            kind = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
            if kind in {None, "text", "output_text"}:
                if isinstance(block, dict):
                    raw = block.get("text", "")
                else:
                    raw = getattr(block, "text", "")
                if raw:
                    parts.append(str(raw))
        return "".join(parts)
    return str(content)


def _chat_response(completion: Completion, model: str) -> Reply:
    tool_calls = [
        Reply(
            id=call.call_id,
            type="function",
            function=Reply(name=call.name, arguments=call.arguments or ""),
        )
        for call in completion.tool_calls
    ]
    if isinstance(completion.stop_reason, str) and completion.stop_reason.strip():
        finish = completion.stop_reason.strip()
    elif tool_calls:
        finish = "tool_calls"
    else:
        finish = "stop"
    message = Reply(
        role="assistant",
        content=completion.content or None,
        tool_calls=tool_calls or None,
    )
    return Reply(
        model=model,
        choices=[Reply(finish_reason=finish, message=message)],
        usage=Reply(
            prompt_tokens=completion.input_tokens,
            completion_tokens=completion.output_tokens,
            total_tokens=(completion.input_tokens or 0) + (completion.output_tokens or 0),
        ),
    )


def _responses_response(completion: Completion, model: str) -> Reply:
    output: list[Reply] = []
    for call in completion.tool_calls:
        output.append(
            Reply(
                type="function_call",
                call_id=call.call_id,
                name=call.name,
                arguments=call.arguments or "",
            )
        )
    if completion.content:
        output.append(
            Reply(
                type="message",
                role="assistant",
                content=[Reply(type="output_text", text=completion.content)],
            )
        )
    stop = completion.stop_reason if isinstance(completion.stop_reason, str) else ""
    details = None
    if stop == "max_output_tokens":
        status = "incomplete"
        details = Reply(reason="max_output_tokens")
    elif stop.strip():
        status = stop.strip()
    else:
        status = "completed"
    return Reply(
        id=completion.response_id,
        model=model,
        status=status,
        incomplete_details=details,
        output=output,
        output_text=completion.content or "",
        usage=Reply(
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
        ),
    )
