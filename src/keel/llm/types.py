"""Transcript types shared by the fake client, the provider client, and the loop, and
``LLMClient``, the one method a step needs from a model.

These are plain data. Building them does not call a model. Temporal
serializes them as JSON, so they stay dataclasses of strings, lists,
and dicts.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeAlias


@dataclass(frozen=True)
class ToolSpec:
    """One tool as the model sees it: a name, a description, a JSON schema.

    The schema tells the model which arguments exist. The harness still
    checks them. A description is a hint, not a permission.
    """

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """One request from the model.

    ``arguments`` is the raw JSON string the model produced. It may be
    malformed. The harness parses it later; we keep the original so a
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
    tool calls and their results. Tools are the registry's specs.
    """

    messages: list[Message]
    tools: list[ToolSpec] = field(default_factory=list)
    # Set by the activity when it chose a model for this call. Providers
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
