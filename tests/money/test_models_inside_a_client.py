"""A second wrapped model, or a whole ``run()``, that a model's own client calls while its turn is
in flight. It is a call of its own, charged to its own run and held to its own cap; it was charged
to nobody. A reply the client only hands on is still charged once."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import Anthropic
from tests.support import store_case

import keel
from keel import Policy, Step, durable_tool, run, run_status
from keel.errors import BudgetExceeded, RunSuspended
from keel.llm.fake import FakeLLM
from keel.llm.types import Completion, CompletionRequest, Message, ToolCall
from keel.spend.ledger import SpendLedger
from keel.store.db import Store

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


def _sdk(said: str, tokens: int, before: Callable[[], object] = lambda: None) -> Anthropic:
    """An SDK client whose transport runs ``before`` and then answers ``said``."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        before()
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": said}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": tokens, "output_tokens": 10},
        }
        return httpx2.Response(200, json=body)

    http = httpx2.Client(transport=httpx2.MockTransport(handle))
    return Anthropic(api_key="test", http_client=http)


def _create(client: Any, question: str) -> str:
    asked = [{"role": "user", "content": question}]
    done = client.messages.create(model="claude-haiku-4-5", max_tokens=100, messages=asked)
    return str(done.content[0].text)


@pytest.mark.parametrize("own_run", [False, True], ids=["one-run", "a-run-of-its-own"])
def test_a_guard_in_the_transport_of_an_sdk_client_keeps_its_reply_apart(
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


def test_an_adapter_over_a_wrapped_sdk_client_in_a_step_is_charged_once(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "inner-adapter")
    inner = keel.wrap_messages(_sdk("done", 100_000), spend_cap=9.0, store=store, run_id=run_id)

    class Adapter:
        provider = "anthropic"
        model = "claude-haiku-4-5"

        async def complete(self, request: CompletionRequest) -> Completion:
            asked: list[Any] = [{"role": "user", "content": "hi"}]
            done = inner.messages.create(model=self.model, max_tokens=100, messages=asked)
            usage = {
                "input_tokens": done.usage.input_tokens,
                "output_tokens": done.usage.output_tokens,
            }
            return Completion(content=done.content[0].text, **usage)

    steps = [Step("go", prompt="Write.")]
    with inner:
        run(
            name="t",
            goal="g",
            store=store,
            run_id=run_id,
            spend_cap=9.0,
            steps=steps,
            model=Adapter(),
        )
    assert _charged(store, run_id) == [pytest.approx(0.1, abs=0.001)]
    assert run_status(store, run_id).charged_usd == pytest.approx(0.1, abs=0.001)


def test_a_wait_in_a_run_inside_the_client_still_reaches_the_loop(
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
