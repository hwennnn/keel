"""A retry of a wrapped client's model turn sends it as a new call, and keeps every charge."""

from __future__ import annotations

import asyncio
import contextlib
import json
import shlex
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest
from tests.serve_support import _bearer, _call, _start
from tests.support import store_case

import keel
from keel import (
    BudgetExceeded,
    LeaseHeld,
    Policy,
    RetryRefused,
    RunSuspended,
    Step,
    StepMismatch,
    approve,
    durable_tool,
    pending_approvals,
    retry_from,
    run,
    run_report,
    run_status,
    signal,
    wait_for,
    wait_for_approval,
    wrap,
)
from keel.llm.factory import live_complete
from keel.llm.fake import FakeLLM, ScriptedTurn
from keel.llm.types import Completion, CompletionRequest, Message, ToolCall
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
        # The tool call takes the id of the reply that asked for it, as under an agent SDK.
        self.by_id = False
        self.cost: float | None = PAY
        self.result: Callable[[int], str] = lambda _n: "paid"
        self.go_on = "go on"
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
        return self.result(self.paid)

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
            result = self._call(got[-1]) if self.tool else self.go_on
            said = [
                *said,
                {"role": "assistant", "content": got[-1]},
                {"role": "user", "content": result},
            ]
        return got

    def _call(self, reply: str) -> str:
        named: dict[str, Any] = {"call_id": lambda: reply} if self.by_id else {}
        if self.cost is not None:
            named["cost"] = self.cost
        return durable_tool(self._pay, name="pay", **named)()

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


def _refused(loop: _Loop, step: str, only: list[str] | None = None) -> RetryRefused:
    """The refusal of a retry, which changes nothing: the run still replays."""

    before = loop.sent, loop.paid, loop.charged(), run_status(loop.store, loop.run_id).status
    with pytest.raises(RetryRefused) as refused:
        retry_from(loop.store, loop.run_id, step, by="sam", only=only)
    after = loop.sent, loop.paid, loop.charged(), run_status(loop.store, loop.run_id).status
    assert after == before and "Nothing was changed" in str(refused.value)
    return refused.value


@pytest.mark.parametrize("kind", KINDS)
def test_an_earlier_turn_is_sent_again_only_with_all_that_came_after_it(
    tmp_path: Path, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"later-{kind}")
    loop = _Loop(kind, store, run_id, turns=3)
    assert loop.start() == ["a1", "a2", "a3"]
    refused = _refused(loop, FIRST[kind])
    first, last = refused.only
    if kind != "responses":  # Its later turns are named after what they ask.
        assert (first, last) == (FIRST[kind][:-1] + "1", FIRST[kind][:-1] + "2")
    assert "2 model turns came after the reply this retry replaces" in str(refused)
    assert _refused(loop, FIRST[kind], [last]).only == (last, first)
    assert loop.start() == ["a1", "a2", "a3"] and loop.sent == 3
    # Every later turn answers the new history, so it asks another request and is not refused.
    retry_from(store, run_id, FIRST[kind], by="sam", only=refused.only)
    assert loop.start() == loop.start() == ["a4", "a5", "a6"]
    assert loop.charged() == pytest.approx(6 * loop.one)


@pytest.mark.parametrize("by_id", [False, True], ids=["by position", "by id"])
def test_no_tool_acts_again_unless_the_retry_names_it(
    tmp_path: Path, backend: str, by_id: bool
) -> None:
    """An agent SDK gives each reply's tool calls new ids, so a kept result would not be found."""

    store, run_id = store_case(tmp_path, backend, f"tools-{by_id}")
    loop = _Loop("chat", store, run_id, turns=3)
    loop.tool, loop.by_id = True, by_id
    loop.start()
    assert loop.paid == 3
    calls = ["tool:pay:id-a2", "tool:pay:id-a3"] if by_id else ["tool:pay:1", "tool:pay:2"]
    refused = _refused(loop, "chat:1")
    assert refused.only == (calls[0], "chat:2", calls[1])
    assert "1 model turn and 2 tool calls came after" in str(refused)
    assert _refused(loop, "chat:1", ["chat:2"]).only == ("chat:2", *calls)
    # The last turn still has the call it asked for after it.
    assert _refused(loop, "chat:2").only == (calls[1],)
    retry_from(store, run_id, "chat:1", by="sam", only=refused.only)
    assert loop.start() == loop.start() == ["a1", "a4", "a5"]
    assert loop.paid == 5
    assert loop.charged() == pytest.approx(5 * ONE + 5 * PAY)


@pytest.mark.parametrize("cost", [None, PAY])
def test_a_tool_retried_again_and_again_goes_on_with_the_turn_that_read_it(
    tmp_path: Path, backend: str, cost: float | None
) -> None:
    store, run_id = store_case(tmp_path, backend, f"look-{cost}")
    loop = _Loop("chat", store, run_id, turns=2)
    loop.tool, loop.cost, loop.result = True, cost, lambda n: f"result {n}"
    loop.start()
    for sent in (3, 4, 5):
        # The turn after the call read its old result: alone, the run stops there.
        retry_from(store, run_id, "tool:pay:0", by="sam")
        with pytest.raises(StepMismatch, match="chat:1"):
            loop.start()
        refused = _refused(loop, "chat:1")
        assert set(refused.only) == {"tool:pay:0", "tool:pay:1"}
        retry_from(store, run_id, "chat:1", by="sam", only=refused.only)
        assert loop.start() == loop.start() == ["a1", f"a{sent}"]
        assert loop.charged() == pytest.approx(sent * ONE + (cost or 0) * loop.paid)


def _command(said: str) -> list[str]:
    (line,) = (line for line in said.splitlines() if line.startswith("  keel runs retry "))
    return shlex.split(line)[2:]


def test_the_refusal_prints_a_command_that_can_be_copied(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "my runs"
    folder.mkdir()
    loop = _Loop("chat", str(folder / "s.sqlite"), "run 7", turns=2)
    loop.tool = True
    loop.start()
    assert runs_main(["retry", "run 7", "chat:0", "--by", "Dana O", "--store", loop.store]) == 1
    said = capsys.readouterr().err
    assert "1 model turn and 2 tool calls" in said and "new run id" in said
    words = _command(said)
    assert words[words.index("--store") + 1] == loop.store and "Dana O" in words
    assert runs_main(words) == 0
    assert loop.start() == ["a3", "a4"] and loop.paid == 4


def test_the_refusal_prints_no_password(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "secret")
    if backend != "postgres":
        pytest.skip("only a server's URL holds a password")
    loop = _Loop("chat", store, run_id, turns=2)
    loop.start()
    url = urlsplit(store)
    given = urlunsplit(url._replace(netloc=f"{url.username}:hunter2@{url.netloc.split('@')[-1]}"))
    assert runs_main(["retry", run_id, "chat:0", "--by", "sam", "--store", given]) == 1
    said = capsys.readouterr().err
    assert "hunter2" not in said and "PGPASSWORD" in said
    assert runs_main(_command(said)) == 0


def test_after_a_long_loop_the_command_still_names_every_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    loop = _Loop("chat", str(tmp_path / "s.sqlite"), "r", turns=20)
    loop.start()
    assert runs_main(["retry", "r", "chat:0", "--by", "sam", "--store", loop.store]) == 1
    said = capsys.readouterr().err
    assert "19 model turns came after" in said and "Start the work under a new run id" in said
    assert runs_main(_command(said)) == 0
    assert loop.start()[-1] == "a40"


def test_the_retried_turn_can_ask_something_else(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "changed")
    loop = _Loop("chat", store, run_id, turns=2)
    loop.start()
    loop.go_on = "go on, in French"
    with pytest.raises(StepMismatch, match="chat:1"):
        loop.start()
    retry_from(store, run_id, "chat:1", by="sam")
    assert loop.start() == loop.start() == ["a1", "a3"]
    assert loop.charged() == pytest.approx(3 * ONE)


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


@pytest.mark.parametrize("turns", [1, 3])
def test_a_run_an_earlier_retry_left_dead_goes_on_after_one_retry(
    tmp_path: Path, backend: str, turns: int
) -> None:
    """Keel 0.5.0 and earlier dropped the reply and left the charge under the turn's own key."""

    store, run_id = store_case(tmp_path, backend, f"dead-{turns}")
    loop = _Loop("chat", store, run_id, turns=turns)
    loop.start()
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run_id}:chat:0",))
    with pytest.raises(keel.WrapError, match="already charged"):
        loop.start()
    only = None
    if turns > 1:
        only = _refused(loop, "chat:0").only
        assert only == ("chat:1", "chat:2")
    retry_from(store, run_id, "chat:0", by="sam", only=only)
    assert loop.start() == [f"a{turns + 1 + n}" for n in range(turns)]
    assert loop.charged() == pytest.approx(2 * turns * ONE)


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
    # The other conversation's turn is stored by now, and it came after this one.
    assert _refused(loop, "chat:0").only == ("chat:1",)
    retry_from(store, run_id, "chat:0", by="sam", only=["chat:1"])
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


def test_a_turn_named_as_a_call_in_a_step_is_refused_there_too(tmp_path: Path) -> None:
    store, policy = _two_databases(tmp_path)

    class _Client:
        model = GPT6_LUNA

        async def complete(self, request: CompletionRequest) -> Completion:
            return Completion("a", [], 10, 5)

    asked = CompletionRequest([Message("user", "hi")], step="news:live:1", request_hash="x")
    with wrap(_Client(), store=store, run_id="r", spend_cap=1.0, policy=policy).as_run() as model:
        asyncio.run(model.complete(asked))
    with pytest.raises(RetryRefused, match="not in this store.*new run id"):
        retry_from(store, "r", "news:live:1", by="sam")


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


def test_a_turn_whose_client_calls_live_complete_can_be_retried(
    tmp_path: Path, backend: str
) -> None:
    # Such a call is charged beside the turn. It is part of the turn, not a call that came later.
    store, run_id = store_case(tmp_path, backend, "retry-guarded")
    guard = FakeLLM([ScriptedTurn("safe")] * 9, call_cost=0.05)

    class _Guarded:
        model = GPT6_LUNA

        async def complete(self, request: CompletionRequest) -> Completion:
            return Completion(live_complete("is this safe?", client=guard), [], 10, 5)

    def start() -> None:
        with wrap(_Guarded(), store=store, run_id=run_id, spend_cap=1.0).as_run() as model:
            asked = CompletionRequest([Message("user", "hi")], step="turn-0", request_hash="hi")
            asyncio.run(model.complete(asked))

    start()
    once = run_status(store, run_id).charged_usd
    retry_from(store, run_id, "turn-0", by="sam")
    start()
    assert once is not None and once > ONE
    assert run_status(store, run_id).charged_usd == pytest.approx(2 * once)


def test_a_retry_can_name_a_tool_whose_name_holds_half_a_surrogate_pair(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "surrogate")

    class _Client:
        model = GPT6_LUNA

        async def complete(self, request: CompletionRequest) -> Completion:
            return Completion("a", [ToolCall("c1", "send\ud800", "{}")], 10, 5)

    with wrap(_Client(), store=store, run_id=run_id, spend_cap=1.0).as_run() as model:
        asked = CompletionRequest([Message("user", "hi")], step="turn-0", request_hash="hi")
        asyncio.run(model.complete(asked))
    with pytest.raises(RetryRefused, match="1 tool call") as refused:
        retry_from(store, run_id, "turn-0", by="sam")
    # As text a shell can hold: the command in the message can be copied.
    assert refused.value.only == ("tool:send\\ud800:id-c1",)
    with pytest.raises(RetryRefused, match="has no step"):
        retry_from(store, run_id, "gone\ud800", by="sam")
    # The name as the model wrote it is taken too.
    marked = retry_from(store, run_id, "turn-0", by="sam", only=["tool:send\ud800:id-c1"])
    assert marked["only"] == list(refused.value.only)


@pytest.mark.parametrize("first", ["approval", "turn"])
def test_a_retried_turn_with_the_name_of_an_approval(
    tmp_path: Path, backend: str, first: str
) -> None:
    """A yes given before the turn stands. One given on the turn's reply is asked again."""

    store, run_id = store_case(tmp_path, backend, f"named-{first}")
    asked: list[str] = []

    class _Client:
        model = GPT6_LUNA

        async def complete(self, request: CompletionRequest) -> Completion:
            asked.append("ship")
            return Completion(f"a{len(asked)}", [], 10, 5)

    def start() -> None:
        with wrap(_Client(), store=store, run_id=run_id, spend_cap=1.0).as_run() as model:
            request = CompletionRequest([Message("user", "hi")], step="ship", request_hash="hi")
            if first == "turn":
                asyncio.run(model.complete(request))
            wait_for_approval("ship")
            wait_for("address")
            if first == "approval":
                asyncio.run(model.complete(request))

    def approve_it() -> None:
        with pytest.raises(RunSuspended):
            start()
        (pending,) = pending_approvals(store, run_id)
        approve(store, run_id, "ship", by="ana", request=pending["request"])

    signal(store, run_id, "address", {})
    approve_it()
    start()
    assert run_status(store, run_id).status == "done" and len(asked) == 1
    retry_from(store, run_id, "ship", by="sam")
    if first == "turn":
        approve_it()
    start()
    assert run_status(store, run_id).status == "done" and len(asked) == 2


def test_a_retried_turn_keeps_the_signal_of_its_own_name(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "signalled")
    got: list[Any] = []

    class _Client:
        model = GPT6_LUNA

        async def complete(self, request: CompletionRequest) -> Completion:
            return Completion("a", [], 10, 5)

    def start() -> None:
        with wrap(_Client(), store=store, run_id=run_id, spend_cap=1.0).as_run() as model:
            request = CompletionRequest([Message("user", "hi")], step="reply", request_hash="hi")
            asyncio.run(model.complete(request))
            got.append(wait_for("reply"))

    signal(store, run_id, "reply", {"to": "ana"})
    start()
    retry_from(store, run_id, "reply", by="sam")
    start()
    assert got == [{"to": "ana"}] * 2
