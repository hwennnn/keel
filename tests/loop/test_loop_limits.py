"""A wrapped loop stops at its turn, tool and time limits, counted at admission."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.support import empty_store, request_of, store_case

from keel import (
    ApprovalDenied,
    BudgetExceeded,
    Cap,
    FakeLLM,
    FakeMessages,
    KeelError,
    LoopLimit,
    Policy,
    RunSuspended,
    ScriptedTurn,
    Step,
    ToolCall,
    deny,
    durable_tool,
    render_report,
    run,
    run_report,
    run_status,
    wrap,
    wrap_messages,
)
from keel._aio import run_sync
from keel.llm.types import CompletionRequest, Message
from keel.ops.overview import scan, tenant_rows
from keel.ops.prune import prune_runs
from keel.runtime.loop_limits import admit_tool, loop_limits, tool_calls, tools_head
from keel.serve.page import render_overview
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.readonly import open_readonly
from keel.telemetry import names as n


@pytest.fixture
def seen() -> Iterator:
    pytest.importorskip("opentelemetry.sdk")
    from tests.telemetry_support import provide

    yield from provide()


def _block(store: str, run_id: str, **limits: int):
    return wrap_messages(FakeMessages([]), store=store, run_id=run_id, spend_cap=1.0, **limits)


def test_spelling_a_default_out_is_the_same_call(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "repeat")
    paid: list[tuple[str, int]] = []

    @durable_tool(name="charge")
    def charge(card: str, amount: int = 5) -> str:
        paid.append((card, amount))
        return "ok"

    # A limit's refusal stops the block, so each spelling is tried by a start of its own.
    for again in (
        lambda: charge("4242", amount=5),
        lambda: charge("4242", amount=5.0),
        lambda: charge(card="4242"),
    ):
        with pytest.raises(LoopLimit, match="max_repeats"), _block(store, run_id, max_repeats=1):
            charge("4242")
            again()
    with _block(store, run_id, max_repeats=1):
        charge("4242")
        charge("4242", amount=6)  # a different call
    assert paid == [("4242", 5), ("4242", 6)]


def test_a_retry_tool_whose_nested_call_hit_the_cap_keeps_its_place(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "nested")
    charged: list[str] = []
    receipt = durable_tool(lambda card: "r", name="receipt", cost=0.9)

    @durable_tool(retry=True, name="charge")
    def charge(card: str) -> str:
        charged.append(card)
        return receipt(card)

    with _block(store, run_id, max_repeats=1):
        receipt("warm")  # $0.90 of the $1 cap
        with pytest.raises(BudgetExceeded):
            charge("4242")  # charged the card, then the receipt was refused
        # The call that ran keeps its place in the count, beside the receipt's.
        with open_readonly(store) as reader:
            assert len(tool_calls(reader, run_id)) == 2
        # The cap's refusal stopped the run: the same call again is not made.
        with pytest.raises(BudgetExceeded):
            charge("4242")
    assert charged == ["4242"]


def test_a_cap_refusal_before_the_function_ran_gives_the_place_back(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "before")
    ran: list[str] = []
    fetch = durable_tool(lambda q: ran.append(q) or q, name="fetch", cost=0.6)
    with _block(store, run_id, max_tool_calls=2):
        fetch("a")
        with pytest.raises(BudgetExceeded):
            fetch("b")  # another $0.60 passes the $1 cap: it never ran
        with open_readonly(store) as reader:
            assert len(tool_calls(reader, run_id)) == 1
    # The refusal stopped the run. The next start has the refused call's place to give.
    cheap = durable_tool(lambda q: q, name="lookup")
    with _block(store, run_id, max_tool_calls=2):
        fetch("a")
        assert cheap("c") == "c"
        with pytest.raises(LoopLimit):
            cheap("d")
    assert ran == ["a"]


def test_a_denial_keeps_the_place(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "denied")
    paid: list[int] = []
    pay = durable_tool(lambda amount: paid.append(amount) or "ok", name="pay", approval="review")
    other = durable_tool(lambda: paid.append(-1) or "ok", name="other")

    def start(call) -> None:
        with _block(store, run_id, max_tool_calls=1):
            call()

    with pytest.raises(RunSuspended):
        start(lambda: pay(0))
    deny(store, run_id, "review", by="sam", request=request_of(store, run_id, "review"))
    with pytest.raises(ApprovalDenied):
        start(lambda: pay(0))
    # The denied call still holds the run's one place.
    with pytest.raises(LoopLimit, match="max_tool_calls"):
        start(other)
    assert paid == []


def _counter_rows(store: str, run_id: str) -> list:
    # The run ids here hold no LIKE wildcard.
    with open_readonly(store) as reader:
        return reader.fetchall(
            "SELECT key FROM idempotency WHERE key LIKE ?", (tools_head(run_id) + "%",)
        )


def test_the_counter_rows_stay_out_of_the_report(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "rows")
    look = durable_tool(lambda q: q, name="look")
    with _block(store, run_id, max_tool_calls=3):
        look("a")
        look("b")
    # A run can keep its admitted keys in one row under the run.
    with Store(store) as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, 'keel', 'completed', ?, '')",
            (f"{run_id}:#tool_calls", json.dumps({"keys": {}})),
        )
    text = json.dumps(run_report(store, run_id), default=str)
    assert "#tool_calls" not in text and "keel|tools" not in text
    assert "look" in text
    assert _counter_rows(store, run_id)


def test_prune_removes_the_counter_rows(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    with _block(store, "r", max_repeats=2):
        durable_tool(lambda q: q, name="look")("a")
    assert _counter_rows(store, "r")
    pruned = prune_runs(
        store, older_than=timedelta(hours=1), now=datetime.now(UTC) + timedelta(days=1)
    )
    assert pruned.runs == ["r"], pruned
    assert not _counter_rows(store, "r")


def test_admission_costs_the_same_however_many_results_the_run_stored(tmp_path: Path) -> None:
    # Admission reads a counter row, not every stored result of the run.
    store = empty_store(tmp_path / "keel.sqlite")
    big = json.dumps({"ok": True, "args_hash": "h", "value": "x" * 20_000})
    limits = loop_limits(max_tool_calls=100_000)
    with Store(store) as db:
        with db.transaction() as conn:
            for i in range(3000):
                conn.execute(
                    "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                    "VALUES (?, 'k', 'completed', ?, '')",
                    (f"w:tool:fetch:{i}", big),
                )
        # The first admission counts the stored calls once, to start the counter row.
        assert admit_tool(db, "w", "w:tool:fetch:first", "fetch", ("h",), limits)
        # Counted in the steps of SQLite's own machine, not timed. One step per stored result
        # would already be 3,000.
        steps: list[None] = []
        db._conn.set_progress_handler(lambda: steps.append(None), 1)  # type: ignore[union-attr]
        for i in range(15):
            steps.clear()
            assert admit_tool(db, "w", f"w:tool:fetch:new{i}", "fetch", ("h",), limits)
            assert 0 < len(steps) < 1500
        db._conn.set_progress_handler(None, 0)  # type: ignore[union-attr]
    with open_readonly(store) as reader:
        assert len(tool_calls(reader, "w")) == 3016


def _searching(turns: int) -> FakeMessages:
    """A model that asks for one more search each turn, for ``turns`` turns."""

    return FakeMessages(
        [
            ScriptedTurn(tool_calls=(ToolCall(f"c{n}", "search", json.dumps({"q": f"q{n}"})),))
            for n in range(turns)
        ]
    )


def _loop(client: object, store: str, run_id: str, **limits: int) -> None:
    """A plain loop with no step limit of its own: it stops only when Keel says no."""

    with wrap_messages(
        client, store=store, spend_cap=1.0, run_id=run_id, rates=(0.0, 0.0), **limits
    ) as wrapped:
        messages: list[dict] = [{"role": "user", "content": "find it"}]
        while True:
            reply = wrapped.messages.create(model="x", max_tokens=64, messages=messages)
            messages.append({"role": "assistant", "content": reply.content})
            results = [
                {"type": "tool_result", "tool_use_id": block.id, "content": "nothing"}
                for block in reply.content
                if getattr(block, "type", "") == "tool_use"
            ]
            messages.append({"role": "user", "content": results})


def test_max_turns_refuses_the_next_call_before_it_is_sent(tmp_path: Path) -> None:
    store = str(tmp_path / "keel.sqlite")
    client = _searching(10)
    with pytest.raises(LoopLimit) as caught:
        _loop(client, store, "r", max_turns=3)
    assert isinstance(caught.value, KeelError)
    assert (caught.value.name, caught.value.limit, caught.value.count) == ("max_turns", 3, 3)
    assert "max_turns=3" in str(caught.value)
    # The fourth turn was never sent, and nothing was reserved for it.
    assert len(client.calls) == 3
    with SpendLedger(store, policy=None) as ledger:
        assert len(ledger.rows("r")) == 3
    status = run_status(store, "r")
    assert status.status == "failed"
    assert status.stopped_by_limit and not status.stopped_by_cap
    report = run_report(store, "r")
    assert report["stopped_by_limit"] is True
    assert report["failed"]["error"] == "LoopLimit"
    assert "max_turns=3" in report["failed"]["message"]
    assert "It stopped at a loop limit." in render_report(report)
    # The dashboard lists a loop limit like a cap refusal.
    with open_readonly(store) as reader:
        view = scan(reader)
    (line,) = [line for line in view.runs if line.run_id == "r"]
    assert line.problem_kind == "limit" and "max_turns=3" in line.problem
    assert "loop limit" in render_overview(view, tenant_rows(view.runs))

    # A restart keeps the count: the turns replay uncounted, and the fourth is refused again.
    with pytest.raises(LoopLimit) as again:
        _loop(client, store, "r", max_turns=3)
    assert again.value.count == 3 and len(client.calls) == 3
    # A higher limit lets exactly the turns it allows through.
    with pytest.raises(LoopLimit) as raised:
        _loop(client, store, "r", max_turns=5)
    assert raised.value.count == 5 and len(client.calls) == 5


def test_max_turns_counts_calls_with_no_step_on_a_plain_wrap(tmp_path: Path) -> None:
    model = FakeLLM([ScriptedTurn("hi")] * 5)
    request = CompletionRequest(messages=[Message("user", "hello")])
    store = str(tmp_path / "keel.sqlite")
    with wrap(model, store=store, spend_cap=1.0, run_id="plain", max_turns=2) as wrapped:
        run_sync(wrapped.complete(request))
        run_sync(wrapped.complete(request))
        with pytest.raises(LoopLimit):
            run_sync(wrapped.complete(request))
    assert len(model.requests) == 2


def test_max_tool_calls_refuses_a_tool_before_it_runs(tmp_path: Path) -> None:
    store = str(tmp_path / "keel.sqlite")
    ran: list[str] = []
    search = durable_tool(lambda q: ran.append(q) or f"found {q}", name="search")

    def loop() -> None:
        with _block(store, "t", max_tool_calls=2):
            for i in range(5):
                search(f"q{i}")

    with pytest.raises(LoopLimit) as caught:
        loop()
    assert (caught.value.name, caught.value.count) == ("max_tool_calls", 2)
    assert ran == ["q0", "q1"]
    assert run_status(store, "t").stopped_by_limit
    # A restart replays both calls and refuses the third again; nothing reruns.
    with pytest.raises(LoopLimit):
        loop()
    assert ran == ["q0", "q1"]


def test_max_repeats_refuses_the_same_call_once_too_often(tmp_path: Path, seen) -> None:
    seen.instrument()
    store = str(tmp_path / "keel.sqlite")
    ran: list[str] = []
    search = durable_tool(lambda q: ran.append(q) or f"found {q}", name="search")
    with pytest.raises(LoopLimit) as caught, _block(store, "p", max_repeats=2):
        for q in "ababa":
            search(q)
    assert (caught.value.name, caught.value.tool, caught.value.count) == (
        "max_repeats",
        "search",
        2,
    )
    assert "search" in str(caught.value)
    assert ran == ["a", "b", "a", "b"]
    points = seen.points(n.METRIC_LIMIT_REFUSALS)
    assert [(found[n.LIMIT_NAME], value) for found, value in points] == [("max_repeats", 1)]


def test_a_limit_must_be_a_whole_number_of_at_least_one(tmp_path: Path) -> None:
    store = str(tmp_path / "keel.sqlite")
    for bad in (0, -1, 1.5, True, "3"):
        with pytest.raises(ValueError, match="max_turns"):
            _block(store, "v", max_turns=bad)
    with pytest.raises(ValueError, match="max_repeats"):
        wrap(FakeLLM([]), store=store, spend_cap=1.0, run_id="v", max_repeats=0)


@pytest.mark.parametrize(
    ("limit", "args"),
    [
        pytest.param({"max_tool_calls": 2}, [f"q{n}" for n in range(6)], id="max_tool_calls"),
        pytest.param({"max_repeats": 1}, ["4242"] * 4 + ["1111"], id="max_repeats"),
    ],
)
def test_async_tool_calls_made_at_once_pass_each_limit_only_up_to_it(
    tmp_path: Path, limit: dict[str, int], args: list[str]
) -> None:
    store = str(tmp_path / "keel.sqlite")
    ran: list[str] = []

    @durable_tool
    async def search(q: str) -> str:
        await asyncio.sleep(0.05)
        ran.append(q)
        return q

    async def main() -> list:
        with _block(store, "p", **limit):
            return await asyncio.gather(*(search(q) for q in args), return_exceptions=True)

    out = asyncio.run(main())
    # Two calls got in, no two with the same arguments, and every other call was refused.
    assert sorted(ran) == sorted(o for o in out if isinstance(o, str))
    assert len(ran) == len(set(ran)) == 2
    refused = [o for o in out if isinstance(o, LoopLimit)]
    assert len(refused) == len(args) - 2
    assert all(o.name == next(iter(limit)) for o in refused)


def test_sync_tool_calls_from_threads_pass_max_tool_calls_only_up_to_the_limit(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "keel.sqlite")
    ran: list[str] = []
    lock = threading.Lock()
    inside = threading.Barrier(3, timeout=2)

    @durable_tool
    def search(q: str) -> str:
        with lock:
            ran.append(q)
        try:
            inside.wait()  # every admitted call is in its function at once
        except threading.BrokenBarrierError:
            pass
        return q

    async def main() -> list:
        with _block(store, "t", max_tool_calls=3):
            # ``to_thread`` runs each call on its own thread, with the block's context.
            calls = (asyncio.to_thread(search, f"q{n}") for n in range(8))
            return await asyncio.gather(*calls, return_exceptions=True)

    out = asyncio.run(main())
    assert len(ran) == 3
    assert sum(isinstance(o, LoopLimit) for o in out) == 5


def test_workers_on_their_own_connections_admit_only_up_to_the_limit(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    limits = loop_limits(max_tool_calls=4, max_repeats=2)
    admitted: list[str] = []
    refused: list[str] = []
    start = threading.Barrier(10, timeout=5)

    def worker(n: int) -> None:
        with Store(store) as db:  # each worker opens the store itself
            start.wait()
            key = f"w:tool:send:{n}"
            try:
                admit_tool(db, "w", key, "send", (f"same-{n % 2}",), limits)
            except LoopLimit:
                refused.append(key)
            else:
                admitted.append(key)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(admitted) == 4 and len(refused) == 6
    with open_readonly(store) as reader:
        calls = tool_calls(reader, "w")
    assert sorted(calls) == sorted(admitted)
    # No more than two calls with the same arguments got in.
    hashes = [digest for _name, digest in calls.values()]
    assert max(hashes.count(h) for h in set(hashes)) <= 2
    # The same call admitted again keeps its one place and takes no second.
    with Store(store) as db:
        again = int(admitted[0].rsplit(":", 1)[1])
        assert not admit_tool(db, "w", admitted[0], "send", (f"same-{again % 2}",), limits)
        with pytest.raises(LoopLimit):
            admit_tool(db, "w", "w:tool:send:new", "send", ("other",), limits)


def test_a_turn_past_max_turns_is_one_event_and_one_count(tmp_path: Path, seen) -> None:
    from tests.telemetry_support import event_names, events

    seen.instrument()
    with pytest.raises(LoopLimit):
        _loop(_searching(5), str(tmp_path / "keel.sqlite"), "busy", max_turns=1)
    refused = [span for span in seen.spans() if n.EVENT_LIMIT_REFUSED in event_names(span)]
    assert len(refused) == 1
    [(_name, said)] = [e for e in events(refused[0]) if e[0] == n.EVENT_LIMIT_REFUSED]
    assert said == {n.LIMIT_NAME: "max_turns", n.LIMIT_VALUE: 1, n.LIMIT_COUNT: 1}
    points = seen.points(n.METRIC_LIMIT_REFUSALS)
    assert [(found[n.LIMIT_NAME], value) for found, value in points] == [("max_turns", 1)]
    assert seen.points(n.METRIC_CAP_REFUSALS) == []


def test_a_daily_cap_s_refusal_names_its_window(tmp_path: Path, seen) -> None:
    from tests.telemetry_support import event_names, events

    seen.instrument()
    policy = Policy(spend_cap=1.0, tenant_caps={"north": Cap(0.05, per="day")})
    with pytest.raises(BudgetExceeded):
        run(
            name="note",
            goal="Write a note",
            steps=[Step("draft", prompt="Write it."), Step("again", prompt="Once more.")],
            model=lambda step: "text",
            call_cost=0.03,
            store=empty_store(tmp_path / "keel.sqlite"),
            run_id="daily",
            tenant_id="north",
            policy=policy,
        )
    refused = [span for span in seen.spans() if n.EVENT_CAP_REFUSED in event_names(span)]
    [(_name, said)] = [e for e in events(refused[0]) if e[0] == n.EVENT_CAP_REFUSED]
    assert said[n.CAP_NAME] == "the tenant cap ($0.05 a day (UTC))"
    points = seen.points(n.METRIC_CAP_REFUSALS)
    assert [(found[n.CAP_NAME], value) for found, value in points] == [("the tenant cap", 1)]
