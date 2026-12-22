"""A deterministic model for tests and for the offline demo.

The script is a list of turns. Which turn we return depends on how many
assistant messages are already in the transcript, not on how many times
``complete`` has been called.

That choice is the whole point. A retried step sends the same
messages again. A counter would advance and hand back the *next* turn,
so the retry would skip a step or crash. Indexing by the transcript
returns the same completion for the same request, which is what a
retry needs.

Two different runs can share one ``FakeLLM``. Each run starts with zero
assistant messages, so each run starts at turn 0. A global counter would
make the second run eat the first run's leftover turns.

Each step of a ``run()`` sends a fresh transcript, so a list would answer
every step with turn 0. For ``run(model=...)`` pass a dict keyed by step
name instead.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from keel.errors import KeelError
from keel.llm.types import Completion, CompletionRequest, Message, Reply, ToolCall
from keel.spend.pricing import FAKE, GPT5_MINI, HAIKU


class ScriptExhausted(KeelError, RuntimeError):
    """The transcript asked for a turn the script does not contain."""


@dataclass(frozen=True)
class ScriptedTurn:
    """One canned assistant turn. ``tool_calls`` empty means a final answer."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


def assistant_turn_index(messages: list[Message]) -> int:
    """How many assistant messages are already in the transcript.

    The next completion we owe is the turn at this index.
    """

    return sum(1 for message in messages if message.role == "assistant")


# A step's script: one reply, or turns played by the step's own transcript.
StepScript = str | ScriptedTurn | Sequence[ScriptedTurn]


class FakeLLM:
    """Play back scripted turns, chosen by the transcript.

    ``turns`` is a list for one transcript-style loop, or a dict from step name to that step's
    reply (a string, a ``ScriptedTurn`` or a list of them) for ``run(model=...)``. A dict needs
    the step name ``run()`` puts on each request. Each reply reports token counts and is priced
    as model ``fake``: ``call_cost`` dollars, $0 by default. A subclass that sets ``model`` to
    a real id is priced as that model from its token counts instead.
    """

    model = FAKE

    def __init__(
        self,
        turns: Sequence[ScriptedTurn] | Mapping[str, StepScript],
        *,
        call_cost: float = 0.0,
    ) -> None:
        self._steps = (
            {name: _as_turns(script) for name, script in turns.items()}
            if isinstance(turns, Mapping)
            else None
        )
        self._turns = list(turns) if not isinstance(turns, Mapping) else []
        self.call_cost = float(call_cost)
        self.requests: list[CompletionRequest] = []

    def __enter__(self) -> "FakeLLM":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Nothing to close: the fake opens no connection, and closes as a wrapper does."""

    async def complete(self, request: CompletionRequest) -> Completion:
        # Snapshot the list. The loop keeps appending to the same list
        # after we return, and a later inspection should show what this
        # call actually saw.
        self.requests.append(
            CompletionRequest(messages=list(request.messages), tools=list(request.tools))
        )
        turns = self._turns if self._steps is None else self._step_turns(request)
        index = assistant_turn_index(request.messages)
        if index >= len(turns):
            raise ScriptExhausted(
                f"script has {len(turns)} turns; transcript asked for index {index}"
            )
        turn = turns[index]
        return Completion(
            content=turn.content,
            tool_calls=[
                ToolCall(call.call_id, call.name, call.arguments) for call in turn.tool_calls
            ],
            input_tokens=_tokens(" ".join(message.content or "" for message in request.messages)),
            output_tokens=_tokens(turn.content),
            priced_usd=self.price(),
            stop_reason="tool_use" if turn.tool_calls else "end_turn",
        )

    def price(self) -> float | None:
        """What each call costs, or None when ``model`` names a model the ledger prices."""

        return self.call_cost if self.model == FAKE else None

    def _step_turns(self, request: CompletionRequest) -> list[ScriptedTurn]:
        assert self._steps is not None
        if not request.step:
            raise ScriptExhausted(
                "this script is keyed by step name, and the request names no step. "
                "Pass it as run(model=...), or pass a list of turns."
            )
        # run() names a step's calls "{step}:live:{n}".
        name = request.step.partition(":")[0]
        if name not in self._steps:
            raise ScriptExhausted(
                f"no reply for step {name!r}. The script has: {', '.join(sorted(self._steps))}"
            )
        return self._steps[name]


class _CallOrder:
    """Which scripted turn a fake client's next ``create`` gets.

    A conversation that grows is answered by its transcript: the first request gets the turn
    its assistant messages count to, the same request again gets the same turn, and a
    request that adds to the one before gets the turn that many assistant messages later.
    So a retried request repeats its turn, and a new process, whose first live request
    already holds the replayed turns, starts at the right one.

    A request that does not extend the one before (a trimmed history, or a helper call with
    a conversation of its own) gets the next turn in call order: the one after the last
    turn handed out. When the script has no such turn, it is chosen by the assistant count,
    as every request was before, so two runs with their own conversations can share a fake.
    """

    def __init__(self, turns: int) -> None:
        self._turns = turns
        # The last request, as text per message, the assistant messages it held, the turn it
        # got, and the highest turn handed out.
        self._sent: list[str] | None = None
        self._held = 0
        self._index = 0
        self._last = -1

    def pick(self, sent: Sequence[Any], held: int) -> int:
        """The index of the turn for a request of ``sent`` with ``held`` assistant messages."""

        now = [json.dumps(item, default=str, sort_keys=True) for item in sent]
        before = self._sent
        if before is None:
            index = held
        elif now[: len(before)] == before and held >= self._held:
            index = self._index + held - self._held
        else:
            index = self._last + 1
            if index >= self._turns:
                index = held
        self._sent, self._held, self._index = now, held, index
        self._last = max(self._last, index)
        return index


class FakeMessages:
    """Play back scripted turns as an Anthropic client would: ``client.messages.create(...)``.

    Pass it where a loop takes ``anthropic.Anthropic()``, such as ``wrap_messages``. ``turns``
    is the list ``FakeLLM`` takes for one transcript: the turn returned is chosen by how many
    assistant messages the request's ``messages`` hold, so a replayed or retried request gets
    the same turn again. A request that does not extend the one before it, such as a trimmed
    history or a helper call with a conversation of its own, gets the next turn in call
    order, so script the turns in the order the loop asks for them. A turn's ``content``
    becomes a ``text`` block, and each of its
    ``tool_calls`` a ``tool_use`` block whose ``input`` is the call's JSON ``arguments``;
    ``stop_reason`` is ``tool_use`` when the turn has calls, else ``end_turn``.

    Each response names ``model`` and reports ``usage`` of about four characters a token, so a
    wrapper prices it as that model: fractions of a cent with the default. Pass
    ``rates=(0.0, 0.0)`` to ``wrap_messages`` for a script that must cost nothing.
    ``calls`` lists the keyword arguments of every ``create``, in order. It opens no
    connection, and ``ScriptExhausted`` is raised for a turn the script does not have.
    """

    def __init__(self, turns: Sequence[ScriptedTurn], *, model: str = HAIKU) -> None:
        self._turns = list(turns)
        self._order = _CallOrder(len(self._turns))
        self.model = model
        # The Anthropic client's ``messages`` resource is this object.
        self.messages = self
        # A fake records what its caller sent, whatever the arguments were.
        self.calls: list[dict[str, Any]] = []

    # The Messages API takes dozens of keyword arguments; the fake reads ``messages`` only.
    def create(self, **kwargs: Any) -> Reply:
        """Return the scripted turn for this transcript, shaped like a Messages response."""

        self.calls.append(dict(kwargs))
        sent = list(kwargs.get("messages") or ())
        held = sum(1 for message in sent if _role(message) == "assistant")
        # ``system`` is part of the conversation: a helper call often differs only there.
        index = self._order.pick([kwargs.get("system"), *sent], held)
        if index >= len(self._turns):
            raise ScriptExhausted(
                f"script has {len(self._turns)} turns; transcript asked for index {index}"
            )
        turn = self._turns[index]
        content: list[Reply] = []
        if turn.content or not turn.tool_calls:
            content.append(Reply(type="text", text=turn.content))
        for call in turn.tool_calls:
            content.append(
                Reply(
                    type="tool_use",
                    id=call.call_id,
                    name=call.name,
                    input=json.loads(call.arguments or "{}"),
                )
            )
        return Reply(
            id=f"msg_fake_{index}",
            type="message",
            role="assistant",
            model=str(kwargs.get("model") or self.model),
            content=content,
            stop_reason="tool_use" if turn.tool_calls else "end_turn",
            usage=Reply(
                input_tokens=_tokens(json.dumps(sent, default=str)),
                output_tokens=_tokens(turn.content),
            ),
        )


class FakeOpenAI:
    """Play back scripted turns as an OpenAI client would, for Chat Completions and Responses.

    Pass it where a loop takes ``openai.OpenAI()``, such as ``wrap_openai``; ``FakeMessages``
    is the same thing for an Anthropic loop. ``client.chat.completions.create(...)`` returns
    the turn chosen by how many assistant messages the request's ``messages`` hold, so a
    replayed or retried request gets the same turn again; a request that does not extend the
    one before it (a trimmed history, a helper call with a conversation of its own) gets the
    next turn in call order. ``client.responses.create(...)``
    chooses by ``previous_response_id`` (the turn after the one that id names), else by how
    many assistant messages and function calls ``input`` holds. A turn's ``tool_calls``
    become ``tool_calls`` on the chat message, or ``function_call`` items in the Responses
    ``output``.

    Each response names ``model`` and reports ``usage`` of about four characters a token, so
    a wrapper prices it as that model. Pass ``rates=(0.0, 0.0)`` to ``wrap_openai`` for a
    script that must cost nothing. ``calls`` lists the keyword arguments of every ``create``
    of either kind, in order. With ``awaitable=True`` each ``create`` is a coroutine, for
    ``wrap_async_openai``. It opens no connection, and ``ScriptExhausted`` is raised for a
    turn the script does not have.
    """

    def __init__(
        self, turns: Sequence[ScriptedTurn], *, model: str = GPT5_MINI, awaitable: bool = False
    ) -> None:
        self._turns = list(turns)
        self._order = _CallOrder(len(self._turns))
        self.model = model
        self._awaitable = awaitable
        # A fake records what its caller sent, whatever the arguments were.
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat_create))
        self.responses = SimpleNamespace(create=self._responses_create)

    def _turn(self, index: int) -> ScriptedTurn:
        if index >= len(self._turns):
            raise ScriptExhausted(
                f"script has {len(self._turns)} turns; transcript asked for index {index}"
            )
        return self._turns[index]

    def _answer(self, response: Reply) -> Any:
        if not self._awaitable:
            return response

        async def later() -> Reply:
            return response

        return later()

    # The Chat Completions API takes dozens of keyword arguments; the fake reads ``messages``.
    def _chat_create(self, **kwargs: Any) -> Any:
        self.calls.append(dict(kwargs))
        sent = list(kwargs.get("messages") or ())
        held = sum(1 for message in sent if _role(message) == "assistant")
        turn = self._turn(index := self._order.pick(sent, held))
        tool_calls = [
            Reply(
                id=call.call_id,
                type="function",
                function=Reply(name=call.name, arguments=call.arguments or "{}"),
            )
            for call in turn.tool_calls
        ]
        message = Reply(
            role="assistant", content=turn.content or None, tool_calls=tool_calls or None
        )
        return self._answer(
            Reply(
                id=f"chatcmpl_fake_{index}",
                object="chat.completion",
                model=str(kwargs.get("model") or self.model),
                choices=[
                    Reply(
                        index=0,
                        finish_reason="tool_calls" if tool_calls else "stop",
                        message=message,
                    )
                ],
                usage=Reply(
                    prompt_tokens=_tokens(json.dumps(sent, default=str)),
                    completion_tokens=_tokens(turn.content),
                ),
            )
        )

    def _responses_create(self, **kwargs: Any) -> Any:
        self.calls.append(dict(kwargs))
        sent = kwargs.get("input")
        previous = kwargs.get("previous_response_id")
        prefix = "resp_fake_"
        if isinstance(previous, str) and previous.startswith(prefix):
            try:
                index = int(previous[len(prefix) :]) + 1
            except ValueError:
                index = 0
        elif isinstance(sent, (list, tuple)):
            index = sum(
                1 for item in sent if _role(item) == "assistant" or _kind(item) == "function_call"
            )
        else:
            index = 0
        turn = self._turn(index)
        output = [
            Reply(
                type="function_call",
                call_id=call.call_id,
                name=call.name,
                arguments=call.arguments or "{}",
            )
            for call in turn.tool_calls
        ]
        if turn.content or not turn.tool_calls:
            output.append(
                Reply(
                    type="message",
                    role="assistant",
                    content=[Reply(type="output_text", text=turn.content)],
                )
            )
        return self._answer(
            Reply(
                id=f"{prefix}{index}",
                object="response",
                model=str(kwargs.get("model") or self.model),
                status="completed",
                incomplete_details=None,
                output=output,
                output_text=turn.content,
                usage=Reply(
                    input_tokens=_tokens(json.dumps(sent, default=str)),
                    output_tokens=_tokens(turn.content),
                ),
            )
        )


# A message is a dict in a caller's transcript, or an SDK object with ``role``.
def _kind(item: Any) -> str:
    if isinstance(item, Mapping):
        return str(item.get("type") or "")
    return str(getattr(item, "type", ""))


def _role(message: Any) -> str:
    if isinstance(message, Mapping):
        return str(message.get("role") or "")
    return str(getattr(message, "role", ""))


def _as_turns(script: StepScript) -> list[ScriptedTurn]:
    if isinstance(script, str):
        return [ScriptedTurn(content=script)]
    if isinstance(script, ScriptedTurn):
        return [script]
    return list(script)


def _tokens(text: str) -> int:
    """About four characters a token, and at least one, as a stand-in for a count."""

    return max(1, len(text) // 4)
