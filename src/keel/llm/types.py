"""Transcript types shared by the fake client, the provider client, and the loop, and
``LLMClient``, the one method a step needs from a model.

These are plain data. Building them does not call a model. Temporal
serializes them as JSON, so they stay dataclasses of strings, lists,
and dicts.
"""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Protocol, TypeAlias


class Reply(SimpleNamespace):
    """A reply, or a part of one, that Keel builds itself: what a fake client answers with,
    and what a wrapped client returns for a turn that stored no SDK object.

    The fields are attributes, as on the ``anthropic`` and ``openai`` response objects, and
    the calls a loop commonly makes on those work here too: ``model_dump()`` (with
    ``exclude_none=``, ``include=`` and ``exclude=`` of top-level names), ``model_dump_json()``,
    ``to_dict()`` and ``to_json()``. So ``messages.append(message.model_dump(exclude_none=True))``
    reads the same against a fake and against the real client. It is not the SDK's class: it
    has the fields a loop reads (role, content, tool calls, the stop reason, token counts),
    not every field the provider sends, and ``isinstance`` against an SDK type is False.
    """

    # As ``SimpleNamespace`` prints it. A fake counts a request's tokens from its text, and a
    # loop puts these objects back into the request, so the name is part of what a script
    # is billed: it stays the one it had before this class.
    def __repr__(self) -> str:
        return "namespace" + super().__repr__()[len(type(self).__name__) :]

    # The other arguments pydantic's ``model_dump`` takes (``mode``, ``by_alias``,
    # ``exclude_unset``, ``warnings``) change nothing here: every field is plain JSON and set.
    def model_dump(
        self,
        *,
        include: Any = None,
        exclude: Any = None,
        exclude_none: bool = False,
        **_options: Any,
    ) -> dict[str, Any]:
        """The fields as a dict of plain values, nested replies included."""

        body: dict[str, Any] = {}
        for name, value in vars(self).items():
            if include is not None and name not in include:
                continue
            if exclude is not None and name in exclude:
                continue
            if value is None and exclude_none:
                continue
            body[name] = _dumped(value, exclude_none)
        return body

    def model_dump_json(self, *, indent: int | None = None, **options: Any) -> str:
        """``model_dump`` as JSON text."""

        separators = (",", ":") if indent is None else None
        return json.dumps(self.model_dump(**options), indent=indent, separators=separators)

    def to_dict(self, **options: Any) -> dict[str, Any]:
        """``model_dump``, under the name the SDKs also give it."""

        return self.model_dump(**options)

    def to_json(self, *, indent: int | None = 2, **options: Any) -> str:
        """``model_dump_json``, indented by two spaces as the SDKs' ``to_json`` is."""

        return self.model_dump_json(indent=indent, **options)


def _dumped(value: Any, exclude_none: bool) -> Any:
    if isinstance(value, Reply):
        return value.model_dump(exclude_none=exclude_none)
    if isinstance(value, (list, tuple)):
        return [_dumped(item, exclude_none) for item in value]
    if isinstance(value, dict):
        return {key: _dumped(item, exclude_none) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class ToolSpec:
    """One tool as the model sees it: a name, a description, a JSON schema.

    The schema tells the model which arguments exist. Keel still
    checks them. A description is a hint, not a permission.
    """

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """One request from the model.

    ``arguments`` is the raw JSON string the model produced. It may be
    malformed. Keel parses it later; we keep the original so a
    retry of the same turn sees the same bytes, and so a bad payload
    can be reported instead of crashing the run.

    ``call_id`` pairs this request with the tool message we send back.
    Providers reject a follow-up turn that drops an id.
    """

    call_id: str
    name: str
    arguments: str


@dataclass
class Message:
    """One transcript entry.

    Roles used here: system, user, assistant, tool. An assistant message
    keeps its tool calls even when ``content`` is empty. A tool message
    sets ``tool_call_id`` to the call it answers.
    """

    role: str
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str = ""


@dataclass
class CompletionRequest:
    """Everything the model needs for one turn.

    The message list is the whole transcript so far, including earlier
    tool calls and their results. ``tools`` are the tools passed to the call.
    """

    messages: list[Message]
    tools: list[ToolSpec] = field(default_factory=list)
    # Set by the caller when it chose a model for this call. Providers
    # otherwise use the model they were constructed with.
    model: str | None = None
    # Checkpoint key suffix. Unset means the checkpoint layer does not store
    # this call, so a multi-turn loop is not collapsed into one replay.
    step: str | None = None
    # Unset keeps the guard's default.
    max_output_tokens: int | None = None
    # Unset means the checkpoint does not check that a later call is the
    # same request.
    request_hash: str | None = None


def call_model(request: CompletionRequest, fallback: str) -> str:
    """The model for this call. An empty request model keeps ``fallback``."""

    return request.model or fallback


@dataclass
class Completion:
    """One model turn.

    No tool calls means the model is offering a final answer. The loop
    still validates that answer before anything is committed.
    """

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Unset means the cap layer settles the estimate it reserved.
    input_tokens: int | None = None
    output_tokens: int | None = None
    # Unset means the cap layer prices the token counts itself.
    priced_usd: float | None = None
    # The provider's stop_reason. A replay must not invent end_turn.
    stop_reason: str | None = None
    # True only when priced_usd was computed from a real measurement.
    # A missing count must not settle at $0 just because this field is 0.
    price_measured: bool = False
    # Provider response id, so a Responses chain can pass previous_response_id
    # on the next turn and on a replay.
    response_id: str | None = None
    # The provider SDK's own response, as ``{"type": "module:Class", "body": {...}}``, when a
    # client wrapper made this turn. The wrapper hands the SDK's object back from it, on the
    # live call and on a replay.
    raw: dict[str, Any] | None = None


class LLMClient(Protocol):
    """A model that can take a transcript and return the next turn.

    A Temporal activity that calls ``complete`` may run twice: the worker
    can die after the request is sent and before the result is recorded.
    Callers should tolerate that.

    The fake client answers from the transcript, so the same request
    returns the same completion. A live provider may phrase the retry
    differently. Temporal keeps the attempt that succeeded and discards
    the failed one, so the workflow sees a single result either way.
    """

    async def complete(self, request: CompletionRequest) -> Completion:
        """Return the next assistant turn for ``request``."""


class ModelClient(Protocol):
    """A client ``wrap`` can call: ``complete`` takes the request, sync or async.

    It returns a ``Completion``, or the response a provider SDK returned (OpenAI ``choices`` or
    Anthropic content blocks), which the wrapper reads.
    """

    def complete(self, request: CompletionRequest, /) -> object: ...


# What ``wrap`` takes: a client with ``complete``, or a function of the request.
Model: TypeAlias = ModelClient | Callable[[CompletionRequest], object]

# The rest of the chain, as a middleware layer sees it.
Next: TypeAlias = Callable[[CompletionRequest], Awaitable[Completion]]

# One middleware layer: it gets the request and the rest of the chain.
Middleware: TypeAlias = Callable[[CompletionRequest, Next], Awaitable[Completion]]
