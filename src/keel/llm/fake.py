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

from keel.errors import ScriptExhausted as ScriptExhausted
from keel.llm.openai_models import GPT6_LUNA
from keel.llm.types import Completion, CompletionRequest, Message, Reply, ToolCall, reply_id
from keel.spend.pricing import FAKE, HAIKU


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
            raise _exhausted(len(turns), index)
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
        # run() names a step's calls "{step}:live:{hash}:{n}".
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

    Call order counts the turns a wrapper replayed too. A wrapped client shows the fake each
    request it answered from the store (``seen``), so a run started again in a new process,
    with a new fake and the same script, gets the turn after the replayed ones whatever
    its first live request holds.
    """

    def __init__(self, turns: int) -> None:
        self._turns = turns
        # The last request, as text per message, the assistant messages it held, the turn it
        # got, and the highest turn handed out.
        self._sent: list[str] | None = None
        self._held = 0
        self._index = 0
        self._last = -1
        # The turn each request got here, so one replayed to the same fake is not counted twice.
        self._given: dict[tuple[str, ...], int] = {}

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
        self._given[tuple(now)] = index
        return index

    def seen(self, sent: Sequence[Any], held: int) -> None:
        """Count a request a wrapper replayed from the store.

        A new fake gave it no turn, so it takes one in call order. The fake that answered it
        in an earlier start of the same test already counted it: it goes back to that turn.
        """

        now = [json.dumps(item, default=str, sort_keys=True) for item in sent]
        given = self._given.get(tuple(now))
        if given is None:
            self.pick(sent, held)
        else:
            self._sent, self._held, self._index = now, held, given


class FakeMessages:
    """Play back scripted turns as an Anthropic client would: ``client.messages.create(...)``.

    Pass it where a loop takes ``anthropic.Anthropic()``, such as ``wrap_messages``. ``turns``
    is the list ``FakeLLM`` takes for one transcript: the turn returned is chosen by how many
    assistant messages the request's ``messages`` hold, so a replayed or retried request gets
    the same turn again. A request that does not extend the one before it, such as a trimmed
    history or a helper call with a conversation of its own, gets the next turn in call
    order, so script the turns in the order the loop asks for them. Start a run again with
    a new fake and the same whole script: a wrapped client shows the fake the turns it
    replayed, so the first live request gets the turn after them. A turn's ``content``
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

    @staticmethod
    def _asked(kwargs: Mapping[str, Any]) -> tuple[list[Any], int]:
        sent = list(kwargs.get("messages") or ())
        held = sum(1 for message in sent if _role(message) == "assistant")
        # ``system`` is part of the conversation: a helper call often differs only there.
        return [kwargs.get("system"), *sent], held

    # A wrapped client replayed this request from the store (``keel.wrappers.byo``).
    def _keel_replayed(self, **kwargs: Any) -> None:
        self._order.seen(*self._asked(kwargs))

    # The Messages API takes dozens of keyword arguments; the fake reads ``messages`` only.
    def create(self, **kwargs: Any) -> Reply:
        """Return the scripted turn for this transcript, shaped like a Messages response."""

        self.calls.append(dict(kwargs))
        index = self._order.pick(*self._asked(kwargs))
        sent = list(kwargs.get("messages") or ())
        if index >= len(self._turns):
            raise _exhausted(len(self._turns), index)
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
                cache_creation_input_tokens=0,
                cache_read_input_tokens=0,
            ),
        )


class FakeOpenAI:
    """Play back scripted turns as an OpenAI client would, for Chat Completions and Responses.

    Pass it where a loop takes ``openai.OpenAI()``, such as ``wrap_openai``; ``FakeMessages``
    is the same thing for an Anthropic loop. ``client.chat.completions.create(...)`` returns
    the turn chosen by how many assistant messages the request's ``messages`` hold, so a
    replayed or retried request gets the same turn again; a request that does not extend the
    one before it (a trimmed history, a helper call with a conversation of its own) gets the
    next turn in call order. Start a run again with a new fake and the same whole script:
    the wrapped client shows the fake the turns it replayed. ``client.responses.create(...)``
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
        self, turns: Sequence[ScriptedTurn], *, model: str = GPT6_LUNA, awaitable: bool = False
    ) -> None:
        self._turns = list(turns)
        self._order = _CallOrder(len(self._turns))
        self.model = model
        self._awaitable = awaitable
        # A fake records what its caller sent, whatever the arguments were.
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                create=self._chat_create, _keel_replayed=self._chat_replayed
            )
        )
        self.responses = SimpleNamespace(create=self._responses_create)

    def _turn(self, index: int) -> ScriptedTurn:
        if index >= len(self._turns):
            raise _exhausted(len(self._turns), index)
        return self._turns[index]

    def _answer(self, response: Reply) -> Any:
        if not self._awaitable:
            return response

        async def later() -> Reply:
            return response

        return later()

    @staticmethod
    def _asked(kwargs: Mapping[str, Any]) -> tuple[list[Any], int]:
        sent = list(kwargs.get("messages") or ())
        return sent, sum(1 for message in sent if _role(message) == "assistant")

    # A wrapped client replayed this chat request from the store (``keel.wrappers.byo``). A
    # Responses turn is chosen by ``previous_response_id``, which needs no count.
    def _chat_replayed(self, **kwargs: Any) -> None:
        self._order.seen(*self._asked(kwargs))

    # The Chat Completions API takes dozens of keyword arguments; the fake reads ``messages``.
    def _chat_create(self, **kwargs: Any) -> Any:
        self.calls.append(dict(kwargs))
        sent, held = self._asked(kwargs)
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
        asked, made = _tokens(json.dumps(sent, default=str)), _tokens(turn.content)
        return self._answer(
            Reply(
                id=f"chatcmpl_fake_{index}",
                object="chat.completion",
                created=0,
                model=str(kwargs.get("model") or self.model),
                choices=[
                    Reply(
                        index=0,
                        finish_reason="tool_calls" if tool_calls else "stop",
                        message=message,
                    )
                ],
                usage=_chat_usage(asked, made),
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
        asked, made = _tokens(json.dumps(sent, default=str)), _tokens(turn.content)
        return self._answer(
            Reply(
                id=f"{prefix}{index}",
                object="response",
                created_at=0,
                model=str(kwargs.get("model") or self.model),
                status="completed",
                incomplete_details=None,
                output=output,
                output_text=turn.content,
                usage=_responses_usage(asked, made),
            )
        )


def _exhausted(turns: int, index: int) -> ScriptExhausted:
    """The error for a request past the end of a script of ``turns`` turns."""

    return ScriptExhausted(
        f"script has {turns} turns; transcript asked for index {index}. The loop asked the "
        f"fake for turn {index + 1}: add a ScriptedTurn for it, or end the script with a turn "
        "that has no tool_calls so the loop stops."
    )


def _chat_usage(asked: int | None, made: int | None) -> Reply:
    """A Chat Completions ``usage`` with the fields the SDK's has on an ordinary turn."""

    return Reply(
        prompt_tokens=asked,
        completion_tokens=made,
        total_tokens=(asked or 0) + (made or 0),
        prompt_tokens_details=Reply(cached_tokens=0),
        completion_tokens_details=Reply(reasoning_tokens=0),
    )


def _responses_usage(asked: int | None, made: int | None) -> Reply:
    """A Responses ``usage`` with the fields the SDK's has on an ordinary turn."""

    return Reply(
        input_tokens=asked,
        output_tokens=made,
        total_tokens=(asked or 0) + (made or 0),
        input_tokens_details=Reply(cached_tokens=0),
        output_tokens_details=Reply(reasoning_tokens=0),
    )


def chat_reply(completion: Completion, model: str) -> Reply:
    """``completion`` as a Chat Completions reply: what a wrapped client hands back for a turn
    that stored no SDK object (a fake's), with the fields a loop reads on the SDK's own."""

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
        id=completion.response_id or _turn_id("chatcmpl", completion, model),
        object="chat.completion",
        created=0,
        model=model,
        choices=[Reply(index=0, finish_reason=finish, message=message)],
        usage=_chat_usage(completion.input_tokens, completion.output_tokens),
    )


def responses_reply(completion: Completion, model: str) -> Reply:
    """``completion`` as a Responses reply, as ``chat_reply`` is for Chat Completions."""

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
        object="response",
        created_at=0,
        model=model,
        status=status,
        incomplete_details=details,
        output=output,
        output_text=completion.content or "",
        usage=_responses_usage(completion.input_tokens, completion.output_tokens),
    )


def messages_reply(completion: Completion, model: str) -> Reply:
    """``completion`` as an Anthropic Messages reply, as ``chat_reply`` is for OpenAI."""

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
        id=completion.response_id or _turn_id("msg", completion, model),
        type="message",
        role="assistant",
        stop_reason=stop,
        content=blocks,
        model=model,
        usage=Reply(
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        ),
    )


def _turn_id(prefix: str, completion: Completion, model: str) -> str:
    calls = [(call.call_id, call.name, call.arguments) for call in completion.tool_calls]
    return reply_id(prefix, model, completion.content, calls, completion.input_tokens)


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
