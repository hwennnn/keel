"""Wrap an Anthropic Messages client as a model Keel calls.

The core does not import the Anthropic SDK: pass any object whose ``messages.create`` takes the
Messages API keyword arguments and returns ``content``, ``stop_reason`` and ``usage``. A
recorded fake is enough.

Each turn is one durable step, keyed by how many assistant messages the transcript already
holds. The checkpoint stores a hash of every ``create`` argument except the transport knobs
(``extra_headers``, ``timeout``, ``extra_query``, ``idempotency_key``); ``None``, ``NotGiven``
and ``Omit`` count as leaving the argument out. A later call at that step replays only when the
hash matches. The first call a start makes at a step is held to what the run stored there: a
different prompt, input or ``thinking`` config raises ``StepMismatch`` without calling the
model. Once a turn has been made at the step, another request there is a turn of its own, such
as a transcript the loop trimmed or a helper call with its own messages: it is stored beside
the first and replays for the same request (``WrappedModel.placed``). A request that uses only
the original fields hashes as before, so an older checkpoint replays.

``create`` returns what the client's own ``create`` does. From the Anthropic SDK that is its
``Message``, on the live call and on a replay, so ``response.content`` goes back into the
transcript and ``model_dump()`` works. From a client that is not the SDK's, such
as ``FakeMessages``, it is a ``keel.llm.types.Reply`` with ``role``, ``content``,
``stop_reason``, ``model`` and ``usage``, on which ``model_dump()`` works too. A streamed call
(``stream=True`` or ``messages.stream``) is refused before anything is sent.

Token counts are priced from the table in ``keel.spend.pricing`` for the response's model,
unless ``rates`` replaces it. A model the table lacks raises ``UnknownPrice`` before the call
unless ``rates`` or the two price environment variables are set. The call's ``max_tokens``
(else the guard's default) is what the cap reserves. A call killed
before this wrapper returns can run again, but the ledger settles a completed turn once.
"""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Callable, Mapping
from typing import Any, NoReturn, Protocol

from keel.errors import StepMismatch
from keel.llm.adapters import anthropic_completion
from keel.llm.types import Completion, CompletionRequest, Message, Reply, ToolCall, ToolSpec
from keel.policy import Policy
from keel.runtime.credentials import CredentialResolver
from keel.runtime.loop_limits import loop_limits
from keel.runtime.tool_run import RunScope, ToolRunScope, run_scope
from keel.spend.pricing import HAIKU
from keel.store.db import Store
from keel.wrappers.byo import (
    DurableStep,
    SdkValue,
    call_kwargs_var,
    hash_call,
    is_unset,
    open_wrapped,
    positive_int,
    refuse_stream,
    sdk_raw,
    without_sdk_retries,
)
from keel.wrappers.client_keys import remember_client_keys
from keel.wrappers.middleware import WrappedModel
from keel.wrappers.sends import count_requests, sending

__all__ = ["StepMismatch", "wrap_async_messages", "wrap_messages"]

# Transport only. They do not change the generated turn.
# ``extra_body`` stays in the hash: it can change the request the model sees.
_HASH_IGNORED = frozenset({"extra_headers", "timeout", "extra_query", "idempotency_key"})


class MessagesResource(Protocol):
    """The ``messages`` of an Anthropic client: ``create`` takes the Messages API arguments."""

    # ``Callable[..., object]`` because the SDK's ``create`` has dozens of keyword arguments and
    # a recorded fake has its own; an async client returns an awaitable.
    @property
    def create(self) -> Callable[..., object]: ...


class MessagesClient(Protocol):
    """What ``wrap_messages`` needs from a client: ``client.messages.create``."""

    @property
    def messages(self) -> MessagesResource: ...


class MessagesModel:
    """``complete`` for wrap. It calls the injected client's ``messages.create``."""

    provider = "anthropic"

    def __init__(
        self,
        client: MessagesClient,
        *,
        model: str = HAIKU,
        rates: tuple[float, float] | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self._rates = rates
        # Each try's HTTP requests are counted when the client sends through httpx or httpx2,
        # so a try the SDK refused before sending is released (``keel.wrappers.sends``).
        self._counted = count_requests(client)

    async def complete(self, request: CompletionRequest) -> Completion:
        body = dict(call_kwargs_var.get() or {})
        body.setdefault("model", request.model or self.model)
        # At every call, not once at the wrap: the key may have been rotated since, or be in
        # this call's ``extra_headers``. A provider can echo it in an error, which Keel stores.
        remember_client_keys(self.client, body)
        try:
            # The cap layer releases the reservation only when no request left, or each one
            # got an error answer the provider does not bill (``sending``).
            with sending(counted=self._counted):
                response = self.client.messages.create(**body)
                if inspect.isawaitable(response):
                    response = await response
        except BaseException as exc:
            remember_client_keys(self.client, error=exc)
            raise
        remember_client_keys(self.client)
        mapped = anthropic_completion(response, rates=self._rates)
        completion = mapped.as_completion()
        completion.input_tokens = mapped.usage.input_tokens
        completion.output_tokens = mapped.usage.output_tokens
        stop = getattr(response, "stop_reason", None)
        if isinstance(stop, str) and stop.strip():
            completion.stop_reason = stop.strip()
        if mapped.usage.cost_usd is not None:
            completion.priced_usd = mapped.usage.cost_usd
            completion.price_measured = True
        # The SDK's own ``Message``, so the wrapper hands one back now and on a replay.
        completion.raw = sdk_raw(response)
        return completion


class DurableMessages(ToolRunScope):
    """The client's ``messages.create``, with a ledger and a checkpoint.

    ``with wrap_messages(...) as client`` binds the run for ``durable_tool`` until the block ends
    and closes the wrapper's connections there. Outside a ``with`` block, call ``close``.
    """

    _tool_spend_cap: float

    def __init__(
        self,
        client: MessagesClient,
        wrapped: WrappedModel,
        *,
        store: Store,
        run_id: str,
        model: str,
        after_turn: Callable[[int], None] | None = None,
        wrapper: str = "wrap_messages",
        priced: bool = False,
    ) -> None:
        self._tool_store = str(store.path)
        self._tool_run_id = run_id
        self._tool_token = None
        self._client = client
        self._wrapper = wrapper
        self._step = DurableStep(
            client=client,
            wrapped=wrapped,
            store=store,
            run_id=run_id,
            model=model,
            after_turn=after_turn,
            request_from=_request_from_kwargs,
            to_response=_to_response,
            wrapper=wrapper,
            priced=priced,
        )
        self.messages = self

    def close(self) -> None:
        self._step.close()

    # The SDK's own ``Message`` from an SDK client, on the live call and on a replay. A
    # recorded fake that returns plain objects gets a namespace of the same shape.
    def create(self, **kwargs: SdkValue) -> Any:
        """Run one Messages turn; ``wrap_async_messages`` gives an awaitable ``create``.

        Raises ``NotImplementedError`` (also a ``ValueError``) for ``stream=True``, before
        anything is sent or reserved.
        """

        return self._step.create(**kwargs)

    def stream(self, *args: object, **kwargs: object) -> NoReturn:
        """Refused: a streamed turn would be neither capped, billed nor replayed."""

        raise refuse_stream(self._wrapper, "messages.stream()")

    # Counting tokens costs nothing and sends no turn, so it goes to the client as it is.
    def count_tokens(self, *args: Any, **kwargs: Any) -> Any:
        """The client's own ``messages.count_tokens``, unchanged."""

        return self._client.messages.count_tokens(*args, **kwargs)  # type: ignore[attr-defined]


class AsyncDurableMessages(DurableMessages):
    """``await messages.create(...)`` for a client whose ``create`` is async."""

    messages: AsyncDurableMessages

    # The async client's ``create`` is a coroutine under the same name, as in the SDK, so the
    # override cannot match the sync signature.
    async def create(self, **kwargs: SdkValue) -> Any:
        return await self._step.acreate(**kwargs)


def wrap_messages(
    client: MessagesClient,
    *,
    store: str | os.PathLike[str],
    spend_cap: float,
    run_id: str,
    model: str = HAIKU,
    rates: tuple[float, float] | None = None,
    after_turn: Callable[[int], None] | None = None,
    lease_seconds: float | None = None,
    tenant_id: str | None = None,
    policy: Policy | None = None,
    credentials: CredentialResolver | None = None,
    task: str | None = None,
    input: Mapping[str, Any] | None = None,
    max_turns: int | None = None,
    max_tool_calls: int | None = None,
    max_repeats: int | None = None,
) -> DurableMessages:
    """Wrap ``client`` so each Messages turn is a durable, capped step.

    The same ``store`` and ``run_id`` replay a finished turn only when the request matches.
    ``wrapped.messages.create(...)`` returns the SDK's own ``Message``, live and on a replay.
    ``stream=True`` and ``messages.stream(...)`` raise ``NotImplementedError`` (also a
    ``ValueError``) before anything is sent; ``messages.count_tokens`` goes to the client.
    A model with no price in ``keel.spend.pricing`` raises ``UnknownPrice`` before the call
    unless ``rates`` is given.

    Let Keel's stops leave the ``with`` block. Once a call inside it has raised
    ``RunSuspended``, ``ApprovalDenied`` or ``LoopLimit``, or a model call has raised
    ``BudgetExceeded``, the run has stopped: every later model call, ``durable_tool`` call
    and wait in the block raises that same error, and nothing is sent or billed. A loop that
    catches the stop (``except Exception`` around its tools) therefore cannot go on past a
    pending approval, and the block stores the stop's outcome even if its code returns.

    Args:
        spend_cap: The spend cap in dollars.
        rates: ``(input dollars per million, output dollars per million)``, replacing the
            price table for this client only.
        after_turn: Called with the count of real model calls after each one returns.
        lease_seconds: How long a crashed reservation stays held; unset, the middleware default.
        tenant_id: The tenant the run is for. The run is recorded under it, so
            ``list_runs(tenant_id=)`` finds it, and every turn and priced tool counts toward
            the tenant's cap. A run keeps its first tenant; another raises ``InputMismatch``.
        policy: The ``Policy`` the run is held to: its caps, providers and models for each
            turn, and its ``tools`` and the tenant's tools for each ``durable_tool`` call.
        credentials: ``credentials(tenant_id, system)``, the secret ``current_credential()``
            returns inside a ``durable_tool`` that declares a ``system``.
        task: The name the run is found under in a task table, so ``tick`` and ``keel serve``
            can start it again.
        input: The JSON object the run was started with. It is stored with a run that has a
            ``task``, and a later start hands it to the task's function as ``Call.input``.
            Inside a task function leave it out: the request's input is stored.
        max_turns: The most model calls the run may make; off by default. The next turn is
            refused before it is sent with ``LoopLimit``, and the run reads ``failed``.
        max_tool_calls: The most ``durable_tool`` calls the run may make inside the block.
        max_repeats: The most times one tool may be called with the same arguments.

    The counts behind the three limits are read from the store, so a restart keeps them and a
    replayed turn or tool call is not counted again.

    A ``durable_tool`` called inside the ``with`` block takes all four from the block.
    """

    return _wrap(
        client,
        store=store,
        spend_cap=spend_cap,
        run_id=run_id,
        model=model,
        rates=rates,
        after_turn=after_turn,
        lease_seconds=lease_seconds,
        scope=run_scope(
            tenant_id,
            policy,
            credentials,
            task,
            input,
            loop_limits(max_turns, max_tool_calls, max_repeats),
        ),
        cls=DurableMessages,
        wrapper="wrap_messages",
    )


def wrap_async_messages(
    client: MessagesClient,
    *,
    store: str | os.PathLike[str],
    spend_cap: float,
    run_id: str,
    model: str = HAIKU,
    rates: tuple[float, float] | None = None,
    after_turn: Callable[[int], None] | None = None,
    lease_seconds: float | None = None,
    tenant_id: str | None = None,
    policy: Policy | None = None,
    credentials: CredentialResolver | None = None,
    task: str | None = None,
    input: Mapping[str, Any] | None = None,
    max_turns: int | None = None,
    max_tool_calls: int | None = None,
    max_repeats: int | None = None,
) -> AsyncDurableMessages:
    """Like ``wrap_messages``, for a client whose ``messages.create`` is async.

    ``await wrapped.messages.create(...)`` forwards the call, and an awaitable response is
    awaited inside the step.
    """

    wrapped = _wrap(
        client,
        store=store,
        spend_cap=spend_cap,
        run_id=run_id,
        model=model,
        rates=rates,
        after_turn=after_turn,
        lease_seconds=lease_seconds,
        scope=run_scope(
            tenant_id,
            policy,
            credentials,
            task,
            input,
            loop_limits(max_turns, max_tool_calls, max_repeats),
        ),
        cls=AsyncDurableMessages,
        wrapper="wrap_async_messages",
    )
    assert isinstance(wrapped, AsyncDurableMessages)
    return wrapped


def _wrap(
    client: MessagesClient,
    *,
    store: str | os.PathLike[str],
    spend_cap: float,
    run_id: str,
    model: str,
    rates: tuple[float, float] | None,
    after_turn: Callable[[int], None] | None,
    lease_seconds: float | None,
    scope: RunScope,
    cls: type[DurableMessages],
    wrapper: str,
) -> DurableMessages:
    if not run_id or not str(run_id).strip():
        raise ValueError("wrap_messages needs a run_id. A restart has to find the same steps.")
    # The SDK client's keys: a provider can echo one in an error body, which Keel stores.
    # ``MessagesModel.complete`` reads them again at every call.
    remember_client_keys(client)
    # The SDK's own retries would be sent and never charged: Keel makes them instead.
    sdk, retries = without_sdk_retries(client)
    model_client = MessagesModel(sdk, model=model, rates=rates)
    db, wrapped = open_wrapped(
        model_client,
        store=store,
        spend_cap=spend_cap,
        run_id=run_id,
        lease_seconds=lease_seconds,
        scope=scope,
        retry_policy=retries,
    )
    made = cls(
        client,
        wrapped,
        store=db,
        run_id=run_id.strip(),
        model=model,
        after_turn=after_turn,
        wrapper=wrapper,
        priced=rates is not None,
    )
    made._tool_spend_cap = float(spend_cap)
    made._tool_scope = scope
    if lease_seconds is not None:
        made._tool_lease_seconds = float(lease_seconds)
    return made


def _request_from_kwargs(kwargs: Mapping[str, SdkValue], model: str) -> CompletionRequest:
    raw_messages = kwargs.get("messages")
    raw_tools = kwargs.get("tools")
    messages = [] if is_unset(raw_messages) else [_message(item) for item in raw_messages or ()]
    tools = [] if is_unset(raw_tools) else [_tool(spec) for spec in raw_tools or ()]
    step = str(sum(1 for message in messages if message.role == "assistant"))
    named = kwargs.get("model")
    return CompletionRequest(
        messages=messages,
        tools=tools,
        model=str(named).strip() if isinstance(named, str) and named.strip() else model,
        step=step,
        max_output_tokens=positive_int(kwargs.get("max_tokens")),
        request_hash=_request_hash(kwargs, model),
    )


def _request_hash(kwargs: Mapping[str, SdkValue], model: str) -> str:
    """The Anthropic digest of a ``create`` call (``hash_call``)."""

    return hash_call(kwargs, model, ignored=_HASH_IGNORED)


def _message(item: SdkValue) -> Message:
    role = item["role"] if isinstance(item, dict) else item.role
    content = item.get("content", "") if isinstance(item, dict) else getattr(item, "content", "")
    texts: list[str] = []
    calls: list[ToolCall] = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                kind = block.get("type")
                raw_text = block.get("text", "")
            else:
                kind = getattr(block, "type", None)
                raw_text = getattr(block, "text", "")
            if kind == "text":
                texts.append(str(raw_text))
            elif kind == "tool_use":
                raw = block.get("input") if isinstance(block, dict) else getattr(block, "input", {})
                call_id = block.get("id") if isinstance(block, dict) else getattr(block, "id", "")
                name = block.get("name") if isinstance(block, dict) else getattr(block, "name", "")
                calls.append(
                    ToolCall(
                        call_id=str(call_id or ""),
                        name=str(name or ""),
                        arguments=json.dumps(raw or {}, sort_keys=True),
                    )
                )
            elif kind == "tool_result":
                if isinstance(block, dict):
                    payload = block.get("content")
                else:
                    payload = getattr(block, "content", "")
                texts.append(_tool_result_text(payload))
    else:
        texts.append(str(content or ""))
    tool_call_id = ""
    if isinstance(item, dict):
        tool_call_id = str(item.get("tool_call_id") or "")
    return Message(
        role=str(role),
        content="".join(texts),
        tool_calls=calls,
        tool_call_id=tool_call_id,
    )


def _tool_result_text(payload: object) -> str:
    """Text from a tool result. A list of blocks contributes its text blocks."""

    if isinstance(payload, list):
        parts: list[str] = []
        for block in payload:
            if isinstance(block, dict):
                kind = block.get("type")
                raw = block.get("text", "")
            else:
                kind = getattr(block, "type", None)
                raw = getattr(block, "text", "")
            if kind == "text":
                parts.append(str(raw))
        return "".join(parts)
    return str(payload or "")


def _tool(spec: object) -> ToolSpec:
    if isinstance(spec, dict):
        return ToolSpec(
            name=str(spec.get("name") or ""),
            description=str(spec.get("description") or ""),
            parameters=dict(spec.get("input_schema") or {}),
        )
    return ToolSpec(
        name=str(getattr(spec, "name", "") or ""),
        description=str(getattr(spec, "description", "") or ""),
        parameters=dict(getattr(spec, "input_schema", None) or {}),
    )


def _to_response(completion: Completion, model: str) -> Reply:
    blocks: list[Reply] = []
    if completion.content:
        blocks.append(Reply(type="text", text=completion.content))
    for call in completion.tool_calls:
        try:
            payload = json.loads(call.arguments or "{}")
        except json.JSONDecodeError:
            payload = {}
        blocks.append(Reply(type="tool_use", id=call.call_id, name=call.name, input=payload))
    if isinstance(completion.stop_reason, str) and completion.stop_reason.strip():
        stop = completion.stop_reason.strip()
    elif completion.tool_calls:
        stop = "tool_use"
    else:
        stop = "end_turn"
    return Reply(
        type="message",
        role="assistant",
        stop_reason=stop,
        content=blocks,
        model=model,
        usage=Reply(
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
        ),
    )
