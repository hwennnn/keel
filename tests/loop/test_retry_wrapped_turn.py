"""A retry of a wrapped client's model turn sends it as a new call, and keeps every charge."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.serve_support import _bearer, _call, _start
from tests.support import store_case

import keel
from keel import (
    BudgetExceeded,
    LeaseHeld,
    Policy,
    RetryRefused,
    Step,
    StepMismatch,
    durable_tool,
    retry_from,
    run,
    run_report,
    run_status,
    wrap,
)
from keel.llm.types import Completion, CompletionRequest, Message
from keel.ops.cli import main as runs_main
from keel.runtime.drain import clear_drain
from keel.spend.ledger import SpendLedger
from keel.spend.pricing import cost_usd
from keel.store.db import Store
from keel.store.idempotency import put_completed

GPT6_LUNA, HAIKU = "gpt-6-luna", "claude-haiku-5-5"
KINDS = ("chat", "responses", "messages", "wrap")
# The step name each kind gives its first turn.
FIRST = {"chat": "chat:0", "responses": "responses:0", "messages": "0", "wrap": "turn-0"}
ONE = cost_usd(GPT6_LUNA, 10, 5)
PAY = 0.01


def _reply(kind: str, text: str) -> SimpleNamespace:
    if kind == "messages":
        block = SimpleNamespace(type="text", text=text)
        usage = SimpleNamespace(input_tokens=10, output_tokens=5)
        return SimpleNamespace(content=[block], usage=usage, stop_reason="end_turn", model=HAIKU)
    if kind == "responses":
        part = SimpleNamespace(type="output_text", text=text)
        item = SimpleNamespace(type="message", content=[part])
        usage = SimpleNamespace(input_tokens=10, output_tokens=5)
        return SimpleNamespace(
            id=f"resp-{text}", output=[item], usage=usage, status="completed", model=GPT6_LUNA
        )
    message = SimpleNamespace(role="assistant", content=text, tool_calls=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
    return SimpleNamespace(id=f"c-{text}", choices=[choice], usage=usage, model=GPT6_LUNA)


class _Loop:
    """A loop of ``turns`` model turns with a paid tool call after each. Every reply differs, as
    a real model's does, so a turn after a new reply asks something new."""

    def __init__(self, kind: str, store: str, run_id: str, turns: int = 1) -> None:
        self.kind, self.store, self.run_id, self.turns = kind, store, run_id, turns
        self.sent = 0
        self.paid = 0
        self.tool = False
        self.answer: Callable[[int], str] = lambda n: f"a{n}"
        self.cap = 1.0
        self.policy: Policy | None = None

    @property
    def one(self) -> float:
        return cost_usd(HAIKU, 10, 5) if self.kind == "messages" else ONE

    def _create(self, **_kwargs: Any) -> SimpleNamespace:
        self.sent += 1
        return _reply(self.kind, self.answer(self.sent))

    def _pay(self) -> str:
        self.paid += 1
        return "paid"

    def start(self) -> list[str]:
        common: dict[str, Any] = {
            "store": self.store,
            "run_id": self.run_id,
            "spend_cap": self.cap,
            "policy": self.policy,
        }
        create = SimpleNamespace(create=self._create)
        if self.kind == "messages":
            with keel.wrap_messages(SimpleNamespace(messages=create), **common) as client:
                return self._turns(
                    lambda said, _n: (
                        client.messages.create(model=HAIKU, max_tokens=64, messages=said)
                        .content[0]
                        .text
                    )
                )
        if self.kind == "wrap":

            class _Client:
                model = GPT6_LUNA

                async def complete(_self, request: CompletionRequest) -> Completion:
                    self.sent += 1
                    return Completion(self.answer(self.sent), [], 10, 5)

            with wrap(_Client(), **common).as_run() as model:
                return self._turns(
                    lambda said, n: (
                        asyncio.run(
                            model.complete(
                                CompletionRequest(
                                    [Message(one["role"], one["content"]) for one in said],
                                    step=f"turn-{n}",
                                    request_hash=str(said),
                                )
                            )
                        ).content
                    )
                )
        inner = SimpleNamespace(chat=SimpleNamespace(completions=create), responses=create)
        with keel.wrap_openai(inner, **common) as client:
            if self.kind == "chat":
                return self._turns(
                    lambda said, _n: (
                        client.chat.completions.create(
                            model=GPT6_LUNA, max_tokens=64, messages=said
                        )
                        .choices[0]
                        .message.content
                    )
                )
            return self._turns(
                lambda said, _n: (
                    client.responses.create(model=GPT6_LUNA, max_output_tokens=64, input=said)
                    .output[0]
                    .content[0]
                    .text
                )
            )

    def _turns(self, ask: Callable[[list[dict[str, str]], int], str]) -> list[str]:
        said = [{"role": "user", "content": "hi"}]
        got = []
        for number in range(self.turns):
            got.append(ask(said, number))
            result = durable_tool(self._pay, name="pay", cost=PAY)() if self.tool else "go on"
            said = [
                *said,
                {"role": "assistant", "content": got[-1]},
                {"role": "user", "content": result},
            ]
        return got

    def charged(self) -> float:
        return run_status(self.store, self.run_id).charged_usd


def _by_api(store: str, run_id: str, step: str) -> None:
    retry_from(store, run_id, step, by="sam")


def _by_cli(store: str, run_id: str, step: str) -> None:
    assert runs_main(["retry", run_id, step, "--by", "sam", "--store", store]) == 0


def _by_http(store: str, run_id: str, step: str) -> None:
    service, base = _start(Path(store).parent, token="secret", tasks={})
    try:
        body = json.dumps({"step": step, "by": "sam"}).encode()
        url = f"{base}/runs/{run_id}/retry"
        assert _call(url, body, timeout=10, headers=_bearer("secret"))[0] == 200
    finally:
        service.stop()
        clear_drain()


@pytest.mark.parametrize("kind", KINDS)
def test_a_retried_turn_is_sent_again_and_both_calls_count(
    tmp_path: Path, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"again-{kind}")
    loop = _Loop(kind, store, run_id)
    assert loop.start() == ["a1"]
    # Several in a row: each is one new call, and none of the money is lost or counted twice.
    for calls in (2, 3, 4):
        retry_from(store, run_id, FIRST[kind], by="sam")
        assert loop.charged() == pytest.approx((calls - 1) * loop.one)
        assert loop.start() == loop.start() == [f"a{calls}"]
        assert loop.sent == calls
        assert loop.charged() == pytest.approx(calls * loop.one)
        assert run_status(store, run_id).status == "done"
    with SpendLedger(store) as ledger:
        assert ledger.total(run_id) == pytest.approx(4 * loop.one)
    report = run_report(store, run_id)
    tried = [one["charge_usd"] for step in report["steps"] for one in step["attempts"]]
    assert sum(tried) == pytest.approx(4 * loop.one)


@pytest.mark.parametrize("ask", [_by_api, _by_cli, _by_http])
def test_every_way_to_ask_for_a_retry_frees_the_turn(
    tmp_path: Path, ask: Callable[[str, str, str], None]
) -> None:
    loop = _Loop("chat", str(tmp_path / "serve.sqlite"), "r")
    loop.start()
    ask(loop.store, "r", "chat:0")
    assert loop.start() == ["a2"]
    assert loop.charged() == pytest.approx(2 * ONE)


@pytest.mark.parametrize("kind", KINDS)
def test_a_retry_from_an_earlier_turn_sends_the_later_ones_again_too(
    tmp_path: Path, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"later-{kind}")
    loop = _Loop(kind, store, run_id, turns=3)
    assert loop.start() == ["a1", "a2", "a3"]
    retry_from(store, run_id, FIRST[kind], by="sam")
    assert loop.start() == loop.start() == ["a4", "a5", "a6"]
    assert loop.charged() == pytest.approx(6 * loop.one)


def test_a_retry_keeps_the_earlier_turns_and_every_tool_result(tmp_path: Path) -> None:
    loop = _Loop("chat", str(tmp_path / "s.sqlite"), "r", turns=3)
    loop.tool = True
    loop.start()
    retry_from(loop.store, "r", "chat:1", by="sam")
    assert loop.start() == ["a1", "a4", "a5"]
    assert loop.paid == 3
    assert loop.charged() == pytest.approx(5 * ONE + 3 * PAY)
    # A tool call runs again when it is the step named, with the turns that read its result.
    # The turn before it is kept, though the retry above stored it later than the call.
    retry_from(loop.store, "r", "chat:0", by="sam")
    assert loop.start() == ["a6", "a7", "a8"]
    retry_from(loop.store, "r", "tool:pay:1", by="sam")
    assert loop.start() == ["a6", "a7", "a9"]
    assert loop.paid == 4
    assert loop.charged() == pytest.approx(9 * ONE + 4 * PAY)


def test_only_keeps_the_later_turns(tmp_path: Path) -> None:
    loop = _Loop("chat", str(tmp_path / "s.sqlite"), "r", turns=3)
    loop.answer = lambda _n: "same"
    loop.start()
    retry_from(loop.store, "r", "chat:0", by="sam", only=())
    loop.start()
    assert loop.sent == 4
    retry_from(loop.store, "r", "chat:0", by="sam", only=["chat:2"])
    loop.start()
    assert loop.sent == 6
    assert loop.charged() == pytest.approx(6 * ONE)
    # A new reply that a kept turn does not follow stops the run; a retry of that turn goes on.
    loop.answer = lambda n: f"a{n}"
    retry_from(loop.store, "r", "chat:0", by="sam", only=())
    with pytest.raises(StepMismatch, match="chat:1"):
        loop.start()
    retry_from(loop.store, "r", "chat:1", by="sam")
    assert loop.start() == ["a7", "a8", "a9"]


def test_the_first_call_still_counts_toward_the_caps(tmp_path: Path) -> None:
    loop = _Loop("chat", str(tmp_path / "s.sqlite"), "r")
    loop.start()
    retry_from(loop.store, "r", "chat:0", by="sam")
    # Room for one call of this size, but not for one beside the call already paid for.
    loop.cap = ONE * 1.5
    with pytest.raises(BudgetExceeded):
        loop.start()
    assert loop.sent == 1 and loop.charged() == pytest.approx(ONE)
    loop.cap = 1.0
    assert loop.start() == ["a2"]


def test_a_run_an_earlier_retry_left_dead_can_be_retried(tmp_path: Path) -> None:
    """Keel 0.4.0 dropped the reply and left the charge under the turn's own key."""

    loop = _Loop("chat", str(tmp_path / "s.sqlite"), "r")
    loop.start()
    with Store(loop.store, policy=None) as db, db.transaction() as conn:
        conn.execute("DELETE FROM idempotency WHERE key = 'r:chat:0'")
    with pytest.raises(keel.WrapError, match="already charged"):
        loop.start()
    retry_from(loop.store, "r", "chat:0", by="sam")
    assert loop.start() == ["a2"]
    assert loop.charged() == pytest.approx(2 * ONE)


def test_a_retry_is_refused_while_a_call_of_the_run_is_in_flight(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "held")
    loop, other = _Loop("chat", store, run_id), _Loop("chat", store, run_id)
    loop.start()
    calling, answer = threading.Event(), threading.Event()

    def slow(_n: int) -> str:
        calling.set()
        assert answer.wait(30)
        return "late"

    # A second conversation of the same run is in its call when a third start fails.
    other.answer, other.turns = slow, 2
    late = threading.Thread(target=other.start)
    late.start()
    try:
        assert calling.wait(30)
        with pytest.raises(RetryRefused):
            retry_from(store, run_id, "chat:0", by="sam")
        nothing = SimpleNamespace(create=lambda **_kwargs: None)
        failing = SimpleNamespace(chat=SimpleNamespace(completions=nothing))
        with contextlib.suppress(LookupError, LeaseHeld):
            with keel.wrap_openai(failing, store=store, run_id=run_id, spend_cap=1.0):
                raise LookupError("the start failed")
        assert run_status(store, run_id).status == "failed"
        with pytest.raises(RetryRefused, match="still has a call in flight"):
            retry_from(store, run_id, "chat:0", by="sam")
    finally:
        answer.set()
        late.join(30)
    assert loop.start() == ["a1"] and loop.sent == 1
    retry_from(store, run_id, "chat:0", by="sam")
    assert loop.start() == ["a2"]
    assert loop.charged() == pytest.approx(3 * ONE)


def _two_databases(tmp_path: Path) -> tuple[str, Policy]:
    store, ledger = str(tmp_path / "s.sqlite"), str(tmp_path / "spend.sqlite")
    for path in (store, ledger):
        Store(path, policy=None).close()
    return store, Policy(
        ledger=ledger,
        spend_cap=1.0,
        account_cap=5.0,
        providers=frozenset({"openai", "anthropic", "model"}),
        models=frozenset({GPT6_LUNA, HAIKU}),
    )


@pytest.mark.parametrize("kind", KINDS)
def test_with_spend_in_a_second_database_the_retry_is_refused_and_the_run_lives(
    tmp_path: Path, kind: str
) -> None:
    store, policy = _two_databases(tmp_path)
    loop = _Loop(kind, store, "r", turns=2)
    loop.policy = policy
    assert loop.start() == ["a1", "a2"]
    with pytest.raises(RetryRefused, match="not in this store.*new run id"):
        retry_from(store, "r", FIRST[kind], by="sam")
    assert run_status(store, "r").status == "done"
    assert loop.start() == ["a1", "a2"] and loop.sent == 2


def test_a_step_list_with_spend_in_a_second_database_is_refused_too(tmp_path: Path) -> None:
    store, policy = _two_databases(tmp_path)
    sent: list[int] = []

    class _Client:
        provider, model = "model", GPT6_LUNA

        async def complete(self, request: CompletionRequest) -> Completion:
            sent.append(1)
            return Completion(f"a{len(sent)}", [], 10, 5)

    def start() -> str:
        return run(
            name="t",
            goal="g",
            steps=(Step("a"), Step("b")),
            store=store,
            run_id="r",
            model=_Client(),
            spend_cap=1.0,
            policy=policy,
        ).status

    assert start() == "done"
    with pytest.raises(RetryRefused, match="not in this store"):
        retry_from(store, "r", "a", by="sam")
    assert start() == "done" and len(sent) == 2


def test_a_wrapped_model_in_a_named_schema_is_freed_too(layout: tuple[str, str | None]) -> None:
    store, schema = layout
    Store(store, schema=schema, policy=None).close()
    sent: list[int] = []

    def model(_request: CompletionRequest) -> Completion:
        sent.append(1)
        return Completion(f"a{len(sent)}", [], 10, 5)

    def start() -> str:
        with wrap(model, store=store, run_id="r", spend_cap=1.0, schema=schema) as wrapped:
            asked = CompletionRequest([Message("user", "hi")], step="one")
            return asyncio.run(wrapped.complete(asked)).content

    assert start() == "a1"
    with Store(store, schema=schema, policy=None) as db, db.transaction() as conn:
        # ``as_run`` takes no schema=, so nothing else says that this run stopped.
        put_completed(conn, "r:done", {}, token="control", at=db.clock().isoformat())
    once = run_status(store, "r", schema=schema).charged_usd
    retry_from(store, "r", "one", by="sam", schema=schema)
    assert start() == "a2"
    assert run_status(store, "r", schema=schema).charged_usd == pytest.approx(2 * once)
