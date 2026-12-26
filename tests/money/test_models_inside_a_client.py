"""A second wrapped model, or a whole ``run()``, that a model's own client calls while its turn is
in flight. It is a call of its own, charged to its own run and held to its own cap; it was charged
to nobody. A reply the client only hands on is still charged once."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.support import store_case

import keel
from keel import Policy, Step, durable_tool, run, run_status
from keel.errors import BudgetExceeded, LoopLimit, RunSuspended
from keel.llm.factory import live_complete
from keel.llm.fake import FakeLLM
from keel.llm.types import Completion, CompletionRequest, Message, ToolCall
from keel.runtime.loop_limits import model_turns
from keel.spend.ledger import HoldLost, SpendLedger
from keel.store.db import Store
from keel.wrappers.middleware import RetryPolicy

QUESTION = CompletionRequest(messages=[Message(role="user", content="hi")])


class _Paid(FakeLLM):
    """Each reply costs ``price`` and says ``said``."""

    def __init__(self, price: float = 0.3, said: str = "", **more: Any) -> None:
        super().__init__([], call_cost=price)
        self.costs, self.said, self.more, self.sent = price, said, more, 0

    async def complete(self, request: Any) -> Completion:
        self.sent += 1
        more = {"input_tokens": 100, "output_tokens": 5, **self.more}
        said = self.said or f"reply {self.sent}"
        return Completion(content=said, priced_usd=self.costs, price_measured=True, **more)


class _Client:
    """A model client that answers with what ``answer`` gives for the request."""

    provider = "model"
    model = "gpt-4o-mini"

    def __init__(self, answer: Callable[[CompletionRequest], Awaitable[Completion]]) -> None:
        self.answer = answer

    async def complete(self, request: CompletionRequest) -> Completion:
        return await self.answer(request)


def _free(said: str = "x") -> Completion:
    return Completion(content=said, input_tokens=0, output_tokens=0)


def _wrap(model: Any, store: str, run_id: str, cap: float = 9.0, **more: Any) -> Any:
    return keel.wrap(model, spend_cap=cap, store=store, run_id=run_id, **more)


def _ask(model: Any, request: CompletionRequest = QUESTION) -> Completion:
    with model:
        done = asyncio.run(model.complete(request))
    assert isinstance(done, Completion)
    return done


def _charged(store: str, run_id: str) -> list[float]:
    with SpendLedger(store, policy=None) as ledger:
        rows = ledger.rows(run_id)
    return sorted(round(r.cost_usd, 6) for r in rows if r.status == "settled" and r.cost_usd)


@pytest.mark.parametrize("own_run", [False, True], ids=["one-run", "a-run-of-its-own"])
def test_a_guard_the_client_asks_first_is_charged_and_held_to_its_cap(
    tmp_path: Path, backend: str, own_run: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "inner-guard")
    guards = f"{run_id}-guard" if own_run else run_id
    paid, own = _Paid(), _Paid(0.02)
    refused: list[str] = []

    async def answer(request: CompletionRequest) -> Completion:
        with _wrap(paid, store, guards, cap=1.0) as guard:
            for _ in range(20):
                try:
                    await guard.complete(request)
                except BudgetExceeded as exc:
                    refused.append(str(exc))
        return await own.complete(request)

    _ask(_wrap(_Client(answer), store, run_id))
    assert paid.sent == 3
    assert len(refused) == 17
    assert _charged(store, guards) == ([0.3] * 3 if own_run else [0.02, 0.3, 0.3, 0.3])
    assert 0.02 in _charged(store, run_id)


def test_a_run_inside_the_client_is_charged_and_held_to_its_cap(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "inner-run")
    paid = _Paid()

    def start(cap: float) -> str:
        steps = [Step("go", prompt="Is it safe?")]
        inner = f"{run_id}-in"
        run(name="t", goal="g", store=store, run_id=inner, spend_cap=cap, steps=steps, model=paid)
        return "safe"

    async def answer(request: CompletionRequest) -> Completion:
        with pytest.raises(BudgetExceeded):
            start(0.1)
        assert paid.sent == 0
        return _free(start(0.5))

    assert _ask(_wrap(_Client(answer), store, run_id)).content == "safe"
    assert paid.sent == 1
    assert _charged(store, f"{run_id}-in") == [0.3]
    assert _charged(store, run_id) == []


async def _as_it_is(reply: Completion) -> Completion:
    return reply


async def _copied(reply: Completion) -> Completion:
    counts = {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens}
    calls = [replace(call) for call in reply.tool_calls]
    return Completion(
        content=reply.content, tool_calls=calls, priced_usd=reply.priced_usd, **counts
    )


@pytest.mark.parametrize("hands_on", [_as_it_is, _copied])
@pytest.mark.parametrize("own_run", [False, True], ids=["one-run", "a-run-of-its-own"])
def test_a_reply_the_client_hands_on_is_charged_once_to_each_run_it_went_through(
    tmp_path: Path, backend: str, own_run: bool, hands_on: Callable[..., Awaitable[Completion]]
) -> None:
    store, run_id = store_case(tmp_path, backend, "inner-router")
    routed = f"{run_id}-route" if own_run else run_id
    paid = _Paid(tool_calls=[ToolCall("c1", "send", "{}")])

    async def answer(request: CompletionRequest) -> Completion:
        with _wrap(paid, store, routed) as route:
            return await hands_on(await route.complete(request))

    _ask(_wrap(_Client(answer), store, run_id))
    assert paid.sent == 1
    assert _charged(store, run_id) == [0.3]
    assert _charged(store, routed) == [0.3]


def test_the_very_reply_covers_the_turn_also_without_a_usage(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "inner-object")
    paid = _Paid(input_tokens=None, output_tokens=None)

    async def answer(request: CompletionRequest) -> Completion:
        with _wrap(paid, store, run_id) as route:
            done = await route.complete(request)
        return done if isinstance(done, Completion) else _free()

    _ask(_wrap(_Client(answer), store, run_id))
    assert _charged(store, run_id) == [0.3]


def _other(**fields: Any) -> dict[str, Any]:
    return fields


@pytest.mark.parametrize(
    "other",
    [
        _other(content="another answer"),
        _other(tool_calls=[ToolCall("c1", "send", "{}")]),
        _other(input_tokens=101),
        _other(output_tokens=6),
        _other(priced_usd=0.31),
        _other(input_tokens=None, output_tokens=None),
    ],
    ids=["text", "tool-calls", "input", "output", "price", "no-counts"],
)
def test_a_reply_that_differs_in_anything_is_a_call_of_the_clients_own(
    tmp_path: Path, backend: str, other: dict[str, Any]
) -> None:
    # Two calls of one prompt can both end at ``max_tokens``, so equal counts are not enough. A
    # missing count says nothing, also when the inner reply has none.
    store, run_id = store_case(tmp_path, backend, "inner-differs")
    missing = other.keys() == {"input_tokens", "output_tokens"}
    paid = _Paid(said="same", **(other if missing else {}))
    same = {"content": "same", "input_tokens": 100, "output_tokens": 5, "priced_usd": 0.3}

    async def answer(request: CompletionRequest) -> Completion:
        with _wrap(paid, store, run_id) as guard:
            await guard.complete(request)
        return Completion(**{"price_measured": True, **same, **other})

    _ask(_wrap(_Client(answer), store, run_id))
    assert _charged(store, run_id) == [0.3, other.get("priced_usd", 0.3)]


def test_a_reply_covers_the_turn_it_was_got_in_and_no_later_one(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "inner-once")
    paid = _Paid()
    kept: list[Completion] = []

    async def answer(request: CompletionRequest) -> Completion:
        if not kept:
            with _wrap(paid, store, run_id) as route:
                kept.append(await route.complete(request))
        return kept[0]

    with _wrap(_Client(answer), store, run_id) as model:
        for _ in range(2):
            asyncio.run(model.complete(QUESTION))
    assert _charged(store, run_id) == [0.3, 0.3]


def test_a_wrapper_around_a_wrapper_around_a_wrapper_is_one_charge(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "inner-three")
    paid = _Paid()
    with _wrap(paid, store, f"{run_id}-a") as first, _wrap(first, store, f"{run_id}-b") as second:
        _ask(_wrap(second, store, run_id))
    assert paid.sent == 1
    assert _charged(store, run_id) == [0.3]
    assert _charged(store, f"{run_id}-a") == _charged(store, f"{run_id}-b") == []


def test_a_router_that_passes_the_step_on_shares_the_turns_charge_and_reply(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "inner-step")
    paid = _Paid()
    request = replace(QUESTION, step="ask", request_hash="h1")

    async def answer(asked: CompletionRequest) -> Completion:
        with _wrap(paid, store, run_id) as route:
            done = await route.complete(asked)
        return done if isinstance(done, Completion) else _free()

    for _ in range(2):
        assert _ask(_wrap(_Client(answer), store, run_id), request).content == "reply 1"
    assert paid.sent == 1
    assert _charged(store, run_id) == [0.3]


def test_a_call_in_another_ledger_does_not_cover_the_turn(tmp_path: Path) -> None:
    store, second = str(tmp_path / "s.sqlite"), str(tmp_path / "second.sqlite")
    for path in (store, second):
        Store(path, policy=None).close()
        SpendLedger(path).close()
    paid, apart = _Paid(), Policy(spend_cap=9.0, ledger=second)

    async def answer(request: CompletionRequest) -> Completion:
        with _wrap(paid, store, "r", policy=apart) as route:
            done = await route.complete(request)
        return done if isinstance(done, Completion) else _free()

    _ask(_wrap(_Client(answer), store, "r"))
    assert _charged(second, "r") == [0.3]
    assert _charged(store, "r") == [0.3]


def _sdk(said: str, tokens: int, before: Callable[[], object] = lambda: None) -> Any:
    """A Messages client that runs ``before`` and then answers ``said``."""

    def create(**asked: Any) -> SimpleNamespace:
        before()
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=said)],
            model=asked["model"],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=tokens, output_tokens=10),
        )

    return SimpleNamespace(messages=SimpleNamespace(create=create))


def _create(client: Any, question: str) -> str:
    asked = [{"role": "user", "content": question}]
    done = client.messages.create(model="claude-haiku-4-5", max_tokens=100, messages=asked)
    return str(done.content[0].text)


@pytest.mark.parametrize("own_run", [False, True], ids=["one-run", "a-run-of-its-own"])
def test_a_guard_inside_an_sdk_client_keeps_its_reply_apart(
    tmp_path: Path, backend: str, own_run: bool
) -> None:
    # Both are the first turn of the run. The guard's reply was stored as the turn's, and a
    # restart then raised ``StepMismatch``.
    store, run_id = store_case(tmp_path, backend, "inner-sdk")
    guards = f"{run_id}-guard" if own_run else run_id
    more: dict[str, Any] = {"spend_cap": 9.0, "store": store}
    guard = keel.wrap_messages(_sdk("safe", 100_000), run_id=guards, **more)
    client = _sdk("answer", 200_000, before=lambda: _create(guard, "is it safe?"))
    with guard, keel.wrap_messages(client, run_id=run_id, **more) as model:
        assert _create(model, "hi") == "answer"
    with keel.wrap_messages(_sdk("new", 1), run_id=run_id, **more) as model:
        assert _create(model, "hi") == "answer"
    both = [pytest.approx(0.1, abs=0.001), pytest.approx(0.2, abs=0.001)]
    assert _charged(store, guards) == (both[:1] if own_run else both)
    assert _charged(store, run_id) == (both[1:] if own_run else both)


def test_an_sdk_wrapper_in_a_step_has_a_run_id_per_step(tmp_path: Path, backend: str) -> None:
    # Under the run's own id the inner wrapper's turns are work of the run that no step has, and
    # a start after a stop raised ``TaskChanged`` for good.
    store, run_id = store_case(tmp_path, backend, "inner-adapter")
    sent: list[str] = []

    class Adapter:
        provider = "anthropic"
        model = "claude-haiku-4-5"

        async def complete(self, request: CompletionRequest) -> Completion:
            asked = str(request.messages[-1].content)
            inner = f"{run_id}-{'first' if 'One' in asked else 'second'}"
            sdk = _sdk("done", 100_000, before=lambda: sent.append(asked))
            with keel.wrap_messages(sdk, spend_cap=9.0, store=store, run_id=inner) as model:
                said = _create(model, asked)
            if stops and "Two" in asked:
                raise KeyboardInterrupt
            return Completion(content=said, input_tokens=0, output_tokens=0)

    def start() -> Any:
        steps = [Step("one", prompt="One."), Step("two", prompt="Two.")]
        more: dict[str, Any] = {"spend_cap": 9.0, "steps": steps, "model": Adapter()}
        return run(name="t", goal="g", store=store, run_id=run_id, lease_seconds=1.0, **more)

    stops = True
    with pytest.raises(KeyboardInterrupt):
        start()
    stops = False
    time.sleep(1.1)
    assert start()
    assert run_status(store, run_id).status == "done"
    assert len(sent) == 2
    for inner in ("first", "second"):
        assert _charged(store, f"{run_id}-{inner}") == [pytest.approx(0.1, abs=0.001)]


def _on_a_thread(call: Callable[[], str]) -> str:
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(call).result()


@pytest.mark.parametrize("where", ["loop", "thread of a loop", "step"])
def test_a_live_complete_reply_never_covers_the_clients_own_call(
    tmp_path: Path, backend: str, where: str
) -> None:
    # Two votes that agree, with the same counts and price: both were sent, and both are paid.
    store, run_id = store_case(tmp_path, backend, "inner-vote")
    paid = _Paid(said="yes")

    async def answer(request: CompletionRequest) -> Completion:
        ask = partial(live_complete, "Is it safe?", client=paid)
        assert (_on_a_thread(ask) if "thread" in where else ask()) == "yes"
        return await paid.complete(request)

    if where == "step":
        steps = [Step("go", prompt="Is it safe?")]
        more: dict[str, Any] = {"spend_cap": 9.0, "steps": steps, "model": _Client(answer)}
        run(name="t", goal="g", store=store, run_id=run_id, **more)
    else:
        with _wrap(_Client(answer), store, run_id).as_run() as model:
            asyncio.run(model.complete(QUESTION))
    assert paid.sent == 2
    assert _charged(store, run_id) == [0.3, 0.3]


def _openai(said: str, tokens: int) -> Any:
    """An OpenAI client that answers ``said`` on both of its resources."""

    def chat(**asked: Any) -> SimpleNamespace:
        message = SimpleNamespace(role="assistant", content=said, tool_calls=None, refusal=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(index=0, finish_reason="stop", message=message)],
            model=asked["model"],
            usage=SimpleNamespace(prompt_tokens=tokens, completion_tokens=10, total_tokens=0),
        )

    def respond(**asked: Any) -> SimpleNamespace:
        text = SimpleNamespace(type="output_text", text=said)
        return SimpleNamespace(
            id="resp_1",
            status="completed",
            model=asked["model"],
            output=[SimpleNamespace(type="message", role="assistant", content=[text])],
            usage=SimpleNamespace(input_tokens=tokens, output_tokens=10),
        )

    completions = SimpleNamespace(create=chat)
    return SimpleNamespace(
        chat=SimpleNamespace(completions=completions), responses=SimpleNamespace(create=respond)
    )


def _later(client: Any) -> Any:
    """``client`` with each ``create`` as a coroutine, as an async SDK client has it."""

    def awaited(create: Callable[..., Any]) -> SimpleNamespace:
        async def later(**asked: Any) -> Any:
            return create(**asked)

        return SimpleNamespace(create=later)

    if hasattr(client, "messages"):
        return SimpleNamespace(messages=awaited(client.messages.create))
    chat = SimpleNamespace(completions=awaited(client.chat.completions.create))
    return SimpleNamespace(chat=chat, responses=awaited(client.responses.create))


_SDK_CALLS: dict[str, tuple[Any, Any, Callable[[Any], Callable[..., Any]]]] = {
    "messages": (keel.wrap_messages, keel.wrap_async_messages, lambda c: c.messages.create),
    "chat": (keel.wrap_openai, keel.wrap_async_openai, lambda c: c.chat.completions.create),
    "responses": (keel.wrap_openai, keel.wrap_async_openai, lambda c: c.responses.create),
}


@pytest.mark.parametrize("later", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("seen_through", ["itself", "with_options"])
@pytest.mark.parametrize("kind", list(_SDK_CALLS))
def test_an_sdk_wrapper_directly_around_another_is_one_charge(
    tmp_path: Path, backend: str, kind: str, seen_through: str, later: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, f"inner-{kind}")
    plain, awaited, create = _SDK_CALLS[kind]
    wrap = awaited if later else plain
    name, tokens = ("claude-haiku-4-5", 100_000) if kind == "messages" else ("gpt-4o", 40_000)
    client = _sdk("done", tokens) if kind == "messages" else _openai("done", tokens)
    client = _later(client) if later else client
    made = []
    for one in ("a", "b", ""):
        run_of = f"{run_id}-{one}" if one else run_id
        made.append(wrap(client, spend_cap=9.0, store=store, run_id=run_of))
        client = made[-1] if seen_through == "itself" else made[-1].with_options(timeout=5)
    asked: Any = [{"role": "user", "content": "hi"}]
    body = {"input": "hi"} if kind == "responses" else {"messages": asked, "max_tokens": 100}
    done = create(made[-1])(model=name, **body)
    if later:

        async def wait() -> None:
            await done

        asyncio.run(wait())
    for wrapped in reversed(made):
        wrapped.close()
    assert _charged(store, run_id) == [pytest.approx(0.1, abs=0.001)]
    assert _charged(store, f"{run_id}-a") == _charged(store, f"{run_id}-b") == []


class _Refusal(TimeoutError):
    """A failed call that the provider bills."""

    billed_usd = 0.01


def _fails(request: CompletionRequest) -> Completion:
    raise TimeoutError("no answer")


def _bills(request: CompletionRequest) -> Completion:
    raise _Refusal("no answer, and a bill")


def _bills_past_the_cap(request: CompletionRequest) -> Completion:
    refused = _Refusal("no answer, and a large bill")
    refused.billed_usd = 5.0
    raise refused


async def _guard(store: str, run_id: str, kind: str, turn: int) -> None:
    """One guard call of ``kind`` under the run id of the loop."""

    paid = _Paid(0.02)
    if kind == "live_complete":
        live_complete(f"safe {turn}?", client=paid)
        return
    if kind == "sdk":
        limits = {"run_id": run_id, "max_turns": 1}
        with keel.wrap_messages(_sdk("safe", 100), spend_cap=9.0, store=store, **limits) as sdk:
            _create(sdk, "safe?")
        return
    if kind == "around another run":
        with _wrap(paid, store, run_id) as deep:

            async def ask(request: CompletionRequest) -> Completion:
                await deep.complete(request)
                return _free()

            with _wrap(_Client(ask), store, f"{run_id}-mid") as mid:
                await mid.complete(QUESTION)
        return
    step = {"step": f"guard-{turn}", "request_hash": f"g{turn}"} if kind.startswith("step") else {}
    model: Any = {"fails": _fails, "bills": _bills, "cap": _bills_past_the_cap}.get(
        kind.split()[-1], paid
    )
    retry = RetryPolicy(max_attempts=1)
    with _wrap(model, store, run_id, cap=4.0, max_turns=1, retry_policy=retry) as guard:
        try:
            await guard.complete(replace(QUESTION, **step))
        except (TimeoutError, BudgetExceeded):
            assert model is not paid


@pytest.mark.parametrize(
    "kind",
    [
        "live_complete",
        "sdk",
        "plain",
        "step",
        "plain fails",
        "step fails",
        "plain bills",
        "step bills",
        "plain bills past the cap",
        "step bills past the cap",
        "around another run",
    ],
)
def test_max_turns_counts_the_turns_of_the_loop_and_no_call_inside_one(
    tmp_path: Path, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "inner-turns")
    own = _Paid(0.01)

    def loop(turns: int) -> None:
        async def answer(request: CompletionRequest) -> Completion:
            await _guard(store, run_id, kind, own.sent)
            return await own.complete(request)

        with _wrap(_Client(answer), store, run_id, max_turns=3) as model:
            for turn in range(turns):
                asked = replace(QUESTION, step=f"t{turn}", request_hash=f"h{turn}")
                asyncio.run(model.complete(asked))

    loop(2)
    # The marks are in the store, so a new start counts the same.
    loop(3)
    with pytest.raises(LoopLimit) as refused:
        loop(4)
    assert (refused.value.count, own.sent) == (3, 3)


class _Limited(Exception):
    """A 429: the provider answered, and bills nothing."""

    status_code = 429


def _limited(request: CompletionRequest) -> Completion:
    raise _Limited("too many requests")


_DOWN: dict[str, Any] = {"429": _limited, "timeout": _fails, "bill": _bills}


@pytest.mark.parametrize("down", list(_DOWN))
@pytest.mark.parametrize("own_down", [None, "timeout", "bill"])
def test_a_guard_that_fails_at_the_position_of_the_next_turn_hides_no_turn(
    tmp_path: Path, backend: str, down: str, own_down: str | None
) -> None:
    # The guard asks about the transcript with the reply in it, which is where the next turn
    # stands. Its provider is down, and the client goes on without it. The guard's mark took the
    # whole step out of the count, so ``max_turns`` never stopped the loop.
    store, run_id = store_case(tmp_path, backend, "inner-down")
    own = _Paid(0.01)
    once = RetryPolicy(max_attempts=1)

    async def answer(request: CompletionRequest) -> Completion:
        done = await own.complete(request)
        turn = int(str(request.step)) + 1
        with _wrap(_DOWN[down], store, run_id, retry_policy=once) as guard:
            with pytest.raises((TimeoutError, _Limited)):
                await guard.complete(replace(QUESTION, step=str(turn), request_hash=f"g{turn}"))
        return _DOWN[own_down](request) if own_down else done

    with _wrap(_Client(answer), store, run_id, max_turns=3, retry_policy=once) as model:
        with pytest.raises(LoopLimit) as refused:
            for turn in range(6):
                try:
                    asked = replace(QUESTION, step=str(turn), request_hash=f"h{turn}")
                    asyncio.run(model.complete(asked))
                except TimeoutError:
                    assert own_down
    assert (refused.value.count, own.sent) == (3, 3)


@pytest.mark.parametrize("down", ["429", "timeout"])
def test_a_guard_that_fails_hides_no_turn_of_an_sdk_loop(
    tmp_path: Path, backend: str, down: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "inner-down-sdk")
    more: dict[str, Any] = {"spend_cap": 9.0, "store": store, "run_id": run_id}
    asked: list[Any] = []
    sent = 0

    def ask(client: Any, messages: list[Any]) -> None:
        client.messages.create(model="claude-haiku-4-5", max_tokens=100, messages=messages)

    def guard() -> None:
        nonlocal sent
        sent += 1
        replied = [{"role": "assistant", "content": "a"}, {"role": "user", "content": "safe?"}]
        with keel.wrap_messages(_sdk("", 0, lambda: _DOWN[down](QUESTION)), **more) as client:
            with pytest.raises((TimeoutError, _Limited)):
                ask(client, [*asked, *replied])

    with keel.wrap_messages(_sdk("a", 100, guard), max_turns=3, **more) as client:
        with pytest.raises(LoopLimit):
            for turn in range(6):
                asked.append({"role": "user", "content": f"go {turn}"})
                ask(client, asked)
                asked.append({"role": "assistant", "content": "a"})
    assert sent == 3


@pytest.mark.parametrize("in_a_step", [False, True], ids=["block", "run-step"])
@pytest.mark.parametrize("ending", ["answers", "times-out"])
def test_a_guard_whose_hold_was_lost_or_released_is_still_no_turn(
    tmp_path: Path, backend: str, ending: str, in_a_step: bool
) -> None:
    # The call is billed on a row of its own then, which has to say what it is as well.
    store, run_id = store_case(tmp_path, backend, "inner-lost")
    once = RetryPolicy(max_attempts=1)

    def lose(status: str, owner: str) -> None:
        with Store(store) as db, db.transaction() as conn:
            conn.execute(
                f"UPDATE spend SET status = ?, owner_token = {owner} "
                "WHERE run_id = ? AND status = 'reserved' AND owner_token LIKE ?",
                (status, run_id, "inside:%"),
            )

    async def answer(request: CompletionRequest) -> Completion:
        for step, status, owner in (
            ("guard", "reserved", "'inside:other'"),
            (None, "abandoned", "owner_token"),
        ):

            async def reply(request: CompletionRequest) -> Completion:
                lose(status, owner)  # noqa: B023
                return _fails(request) if ending == "times-out" else _free("safe")

            asked = replace(QUESTION, step=step, request_hash="g" if step else None)
            with _wrap(_Client(reply), store, run_id, retry_policy=once) as guard:
                try:
                    await guard.complete(asked)
                except (HoldLost, TimeoutError):
                    pass
        return _free()

    def loop() -> str:
        with _wrap(_Client(answer), store, run_id, max_turns=1) as model:
            asyncio.run(model.complete(replace(QUESTION, step="t0", request_hash="h0")))
        return "done"

    if in_a_step:
        run(
            name="n",
            goal="g",
            run_id=run_id,
            steps=[Step("loop", tool="loop", system="app")],
            tools=[keel.Tool("loop", loop)],
            tool_allow=("app",),
            store=store,
            spend_cap=9.0,
        )
    else:
        loop()
    with SpendLedger(store, policy=None) as ledger:
        turns = model_turns(ledger.rows(run_id), ledger.calls_inside(run_id))
        late = [row for row in ledger.rows(run_id) if row.late_billed]
    assert turns == ({f"{run_id}:t0"}, 0)
    assert len(late) == 2


def test_a_task_that_outlives_the_turn_it_was_started_in_makes_turns(
    tmp_path: Path, backend: str
) -> None:
    # The task keeps the context of the turn, and passed for a call inside it for good.
    store, run_id = store_case(tmp_path, backend, "inner-task")
    own = _Paid(0.01)
    tasks: list[asyncio.Task[None]] = []

    async def answer(request: CompletionRequest) -> Completion:
        if not tasks:
            tasks.append(asyncio.create_task(rest(ended)))
        return await own.complete(request)

    async def rest(ended: asyncio.Event) -> None:
        await ended.wait()
        for turn in range(1, 6):
            await model.complete(replace(QUESTION, step=f"t{turn}", request_hash=f"h{turn}"))

    async def loop() -> None:
        nonlocal ended
        ended = asyncio.Event()
        await model.complete(replace(QUESTION, step="t0", request_hash="h0"))
        ended.set()
        await tasks[0]

    ended: asyncio.Event
    with _wrap(_Client(answer), store, run_id, max_turns=3) as model:
        with pytest.raises(LoopLimit):
            asyncio.run(loop())
    assert own.sent == 3


@pytest.mark.parametrize("on_a_thread", [False, True], ids=["itself", "thread"])
def test_max_turns_does_not_count_live_complete_in_the_block(
    tmp_path: Path, backend: str, on_a_thread: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "inner-block")
    own = _Paid(0.01)
    with _wrap(own, store, run_id, max_turns=2).as_run() as model:
        for _ in range(2):
            ask = partial(live_complete, "safe?", client=_Paid(0.02))
            assert _on_a_thread(ask) if on_a_thread else ask()
            asyncio.run(model.complete(QUESTION))
        with pytest.raises(LoopLimit):
            asyncio.run(model.complete(QUESTION))
    assert own.sent == 2
    assert _charged(store, run_id) == [0.01, 0.01, 0.02, 0.02]


def test_a_wait_in_a_tool_inside_the_client_still_reaches_the_loop(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "inner-wait")

    async def answer(request: CompletionRequest) -> Completion:
        durable_tool(lambda: keel.wait_for("go"), name="ask")()
        return _free()

    with pytest.raises(RunSuspended):
        with _wrap(_Client(answer), store, run_id).as_run() as model:
            asyncio.run(model.complete(QUESTION))
    assert run_status(store, run_id).status == "waiting"
