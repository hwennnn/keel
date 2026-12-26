"""``tick`` starts a run that a spend cap stopped only when the refused call can fit.

The tools on the way to that call run again from their first line, so a start that only meets the
cap again repeats what they do. ``sent`` counts that: one mail for each time ``out`` runs.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.money.test_cap_stops import (
    _BY_0_4_1,
    _block,
    _ended,
    _go,
    _killed,
    _paid,
    _step_run,
    _stopped,
    _stored,
    _ticked,
)
from tests.support import FakeClock, empty_store, store_case

from keel import (
    Cap,
    Policy,
    Retry,
    RunSuspended,
    ScriptedTurn,
    Step,
    approve,
    durable_tool,
    note_tool_cost,
    pending_approvals,
    retry_from,
    run,
    signal,
    wait_for,
    wait_for_async,
)
from keel.errors import BudgetExceeded
from keel.llm.factory import live_complete
from keel.llm.fake import FakeLLM
from keel.llm.retry import CallError
from keel.llm.types import Completion
from keel.ops.tick import start_run, tick
from keel.runtime.control import view_run
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.idempotency import put_completed
from keel.store.readonly import open_readonly

_forks = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")


def _tick(task: Any, store: str, run_id: str) -> Any:
    """``tick``'s one line for the run. Another test's runs can be in the same database."""

    [one] = [one for one in tick({run_id: task}, store) if one.run_id == run_id]
    return one


class _Mailer:
    """A wrapped task whose tool ``out`` sends a mail and then calls the $0.60 tool ``in``."""

    def __init__(self, store: str, run_id: str, cap: Any, **more: Any) -> None:
        self.store, self.run_id, self.cap = store, run_id, cap
        self.sent = 0
        self.cost: float | None = more.pop("cost", 0.2)
        self.noted: float = more.pop("noted", 0.0)
        self.own: float | None = more.pop("own", None)
        self.retry: Any = more.pop("retry", None)
        self.more = more

    def out(self) -> Any:
        self.sent += 1
        if self.noted:
            note_tool_cost(self.noted)
        return durable_tool(lambda: "paid", name="in", cost=0.6, spend_cap=self.own, system="crm")()

    def task(self, call: Any) -> None:
        with _block(self.store, self.run_id, self.cap, task=self.run_id, **self.more):
            durable_tool(self.out, name="out", cost=self.cost, retry=self.retry, system="crm")()

    def start(self) -> Any:
        return start_run({self.run_id: self.task}, self.run_id, self.run_id, store=self.store)

    def ticks(self, times: int) -> set[str]:
        return {one for _ in range(times) for one in _ticked(self.task, self.store, self.run_id)}

    def why(self) -> str:
        one = _tick(self.task, self.store, self.run_id)
        assert one.outcome == "skipped"
        return one.detail


@pytest.mark.parametrize(
    "retry", [None, True, Retry(max_attempts=3)], ids=["once", "true", "retry"]
)
@pytest.mark.parametrize("noted", [0.0, 0.05], ids=["own-cost", "notes-more"])
def test_twenty_ticks_send_no_second_mail(
    tmp_path: Path, backend: str, noted: float, retry: Any
) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks")
    job = _Mailer(store, run_id, 0.7, noted=noted, retry=retry)
    with pytest.raises(BudgetExceeded):
        job.start()
    # A retry policy takes the same way, so a few ticks are enough there.
    assert job.ticks(20 if retry is None else 3) == {"skipped"}
    assert (job.sent, _paid(store, run_id)) == (1, noted)
    assert "$0.20 that its other calls hold meanwhile against a cap of $0.70" in job.why()
    # A start by hand always runs, and what it leaves is not started again either.
    with pytest.raises(BudgetExceeded):
        job.start()
    assert job.ticks(5) == {"skipped"}
    assert job.sent == 2
    job.cap = 5.0
    assert job.ticks(1) == {"done"}
    assert job.sent == 3
    assert _paid(store, run_id) == round(0.8 + 2 * noted + (0 if not noted else noted - 0.2), 6)


def test_the_runs_cap_is_seen_when_the_tool_has_a_higher_one(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-both")
    job = _Mailer(store, run_id, 0.7, own=5.0)
    with pytest.raises(BudgetExceeded):
        job.start()
    assert job.ticks(3) == {"skipped"}
    job.cap = 5.0
    assert (job.ticks(1), job.sent) == ({"done"}, 2)


def test_a_tools_own_cap_is_raised_by_hand(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-own")
    job = _Mailer(store, run_id, 5.0, cost=None, own=0.5)
    with pytest.raises(BudgetExceeded):
        job.start()
    assert job.ticks(20) == {"skipped"}
    assert job.sent == 1
    # ``tick`` has not run the code that holds this cap, so it cannot see it change.
    job.own = 1.0
    assert "start the run yourself" in job.why()
    job.start()
    assert (job.sent, _stopped(store, run_id)) == (2, ("done", False))


def test_a_tool_step_of_a_run_is_ticked_only_when_its_call_fits(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-step")
    job = _Mailer(store, run_id, 0.7)

    def task(call: Any) -> Any:
        step = durable_tool(job.out, name="out", cost=job.cost)
        return _step_run(store, run_id, job.cap, lambda: step(), name=run_id)

    with pytest.raises(BudgetExceeded):
        start_run({run_id: task}, run_id, run_id, store=store)
    assert [_ticked(task, store, run_id) for _ in range(20)] == [["skipped"]] * 20
    assert job.sent == 1
    job.cap = 0.8  # Exactly what the two calls hold together.
    assert _ticked(task, store, run_id) == ["done"]
    assert job.sent == 2


def test_a_failed_call_billed_past_the_cap_inside_two_paid_tools(
    tmp_path: Path, backend: str
) -> None:
    # The $0.60 bill fits $0.84 alone, and not beside the $0.25 the two tools hold.
    store, run_id = store_case(tmp_path, backend, "ticks-billed")
    sent: list[int] = []

    class Client(FakeLLM):
        async def complete(self, request: Any) -> Completion:
            raise CallError("no", status=500, kind="server", billed_usd=0.6)

    client = Client([], call_cost=0.1)
    pin: dict[str, Any] = {"store": store, "run_id": run_id, "spend_cap": 0.84}

    def out() -> Any:
        sent.append(1)
        ask = durable_tool(lambda: live_complete("hi", client=client), name="in", cost=0.05, **pin)
        return ask()

    def task(call: Any) -> Any:
        return run(
            name=run_id,
            goal="g",
            steps=[Step("s")],
            model=lambda step: durable_tool(out, name="out", cost=0.2, **pin)(),
            store=store,
            run_id=run_id,
            spend_cap=0.84,
            call_cost=0.0,
        )

    with pytest.raises(BudgetExceeded, match="billed"):
        start_run({run_id: task}, run_id, run_id, store=store)
    assert [_ticked(task, store, run_id) for _ in range(5)] == [["skipped"]] * 5
    assert (sent, _paid(store, run_id)) == ([1], 0.6)


@pytest.mark.parametrize("holder", ["account", "tenant"])
def test_a_day_cap_has_room_again_after_midnight(
    tmp_path: Path, backend: str, holder: str, clock: FakeClock
) -> None:
    store, run_id = store_case(tmp_path, backend, f"ticks-day-{holder}")
    clock.freeze()
    noon = clock.now().replace(hour=12, minute=0, second=0, microsecond=0)
    clock.advance((noon - clock.now()).total_seconds() + 86400)
    daily = Cap(0.9, per="day")
    caps: Any = {"tenant_caps": {"acme": daily}} if holder == "tenant" else {"account_cap": daily}
    more = {"policy": Policy(spend_cap=5.0, tools=["crm"], **caps), "tenant_id": "acme"}
    with _block(store, f"{run_id}-before", 5.0, **more):
        durable_tool(lambda: 1, name="early", cost=0.2, system="crm")()
    job = _Mailer(store, run_id, 5.0, **more)
    with pytest.raises(BudgetExceeded):
        job.start()
    assert job.ticks(20) == {"skipped"}
    clock.advance(11 * 3600)
    assert job.ticks(1) == {"skipped"}
    assert job.sent == 1
    clock.advance(2 * 3600)
    assert job.ticks(1) == {"done"}
    assert job.sent == 2


@pytest.mark.parametrize("ends", ["cheap", "broken"])
def test_calls_side_by_side_that_settle_for_less_finish_over_a_few_ticks(
    tmp_path: Path, backend: str, ends: str
) -> None:
    # Room for one $0.60 call at a time. Each start finishes one more: it settles at $0.05, or
    # its failure is stored and charged nothing.
    store, run_id = store_case(tmp_path, backend, f"ticks-beside-{ends}")
    ran: list[str] = []

    async def three() -> None:
        # The call that got the room keeps it until the other two have their answer. On a slow
        # machine they could reserve after it had settled, and one more would rightly fit.
        waiting, alone = set("abc"), asyncio.Event()

        async def one(name: str) -> Any:
            async def pay() -> str:
                ran.append(name)
                await asyncio.wait_for(alone.wait(), 30)
                if ends == "broken":
                    raise ValueError(name)
                note_tool_cost(0.05)
                return name

            try:
                return await durable_tool(pay, name=name, cost=0.6)()
            finally:
                waiting.discard(name)
                if len(waiting) == 1:
                    alone.set()

        found = await asyncio.gather(*map(one, "abc"), return_exceptions=True)
        for each in found:
            if isinstance(each, BudgetExceeded):
                raise each

    def task(call: Any) -> None:
        with _block(store, run_id, 0.8, task=run_id):
            asyncio.run(three())

    with pytest.raises(BudgetExceeded):
        start_run({run_id: task}, run_id, run_id, store=store)
    seen = [_ticked(task, store, run_id) for _ in range(3)]
    assert seen == [["failed"], ["done"], []]
    assert (sorted(ran), _paid(store, run_id)) == (["a", "b", "c"], 0.15 if ends == "cheap" else 0)


@_forks
def test_two_tick_processes_and_a_restart_send_no_second_mail(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-two")
    mails = tmp_path / "mails"
    job = _Mailer(store, run_id, 0.7)
    out = job.out

    def mail() -> Any:
        with mails.open("a") as file:
            file.write("x")
        return out()

    job.out = mail  # type: ignore[method-assign]
    with pytest.raises(BudgetExceeded):
        job.start()

    def process() -> int:
        child = os.fork()
        if not child:
            code = 1
            try:
                code = 9 if job.ticks(5) == {"skipped"} else 1
            finally:
                os._exit(code)
        return child

    for _ in range(2):
        both = [process(), process()]
        assert [os.WEXITSTATUS(os.waitpid(one, 0)[1]) for one in both] == [9, 9]
    assert mails.read_text() == "x"


@_forks
def test_a_hold_that_a_killed_process_left_gives_room_when_it_runs_out(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-dead")
    sent: list[int] = []
    dies = [True]

    def slow() -> str:
        if dies[0]:
            os._exit(9)
        return "slow"

    def task(call: Any) -> None:
        with _block(store, run_id, 1.0, task=run_id):
            if dies[0]:
                durable_tool(slow, name="slow", cost=0.6)()
            durable_tool(lambda: sent.append(1), name="mail")()
            durable_tool(lambda: "b", name="b", cost=0.6)()

    def start() -> object:
        return start_run({run_id: task}, run_id, run_id, store=store)

    _killed(start)
    dies[0] = False
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(
            "UPDATE idempotency SET lease_expires_at = ? WHERE key = ?",
            ("2020-01-01T00:00:00+00:00", f"{run_id}:open"),
        )
    with pytest.raises(BudgetExceeded):
        start()
    assert _ticked(task, store, run_id) == ["skipped"]
    _ended(store, run_id)
    assert _ticked(task, store, run_id) == ["done"]
    assert sent == [1]


def test_a_cap_on_spend_in_a_second_database_is_read_there(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-second")
    second = str(tmp_path / "spend.sqlite")
    empty_store(second)
    empty_store(store)
    more = {"policy": Policy(spend_cap=1.0, ledger=second, tools=["crm"])}
    ask = {"model": "claude-haiku-5-5", "max_tokens": 1000}
    sent: list[int] = []

    def start(name: str, cap: float) -> None:
        turns = [ScriptedTurn(content="ok")] * 2
        with _block(store, name, cap, turns, task=name, **more) as client:

            def out() -> str:
                sent.append(1)
                for text in ("one", "two"):
                    said = [{"role": "user", "content": text}]
                    client.messages.create(messages=said, **ask)
                return "ok"

            durable_tool(out, name="out", system="crm")()

    with pytest.raises(BudgetExceeded) as refused:
        start(f"{run_id}-ask", 0.000001)
    start(f"{run_id}-paid", 1.0)
    first = _paid(second, f"{run_id}-paid") / 2
    assert refused.value.amount is not None and first > 0
    cap = [refused.value.amount + first / 2]  # Room for the first call and not for both.
    sent.clear()

    def task(call: Any) -> None:
        start(run_id, cap[0])

    with pytest.raises(BudgetExceeded):
        start_run({run_id: task}, run_id, run_id, store=store)
    assert [_ticked(task, store, run_id) for _ in range(5)] == [["skipped"]] * 5
    assert sent == [1]
    cap[0] = 1.0
    assert _ticked(task, store, run_id) == ["done"]


def _lone(store: str, run_id: str, sent: list[int], cap: list[float | None], kind: str) -> Any:
    """A task whose tools name their run and open no block. It waits first, so tick starts it."""

    pin: dict[str, Any] = {"store": store, "run_id": run_id, "task": run_id}

    def pay() -> str:
        return "paid"

    async def pay_async() -> str:
        return "paid"

    def inner() -> Any:
        tool: Any = pay if kind == "sync" else pay_async
        return durable_tool(tool, name="in", cost=0.6, spend_cap=cap[0], **pin)()

    def out() -> Any:
        sent.append(1)
        return inner()

    async def out_async() -> Any:
        sent.append(1)
        return await inner()

    def task(call: Any) -> None:
        durable_tool(lambda: "first", name="first", **pin)()
        if not sent:
            sent.append(0)
            wait_for("go", store=store, run_id=run_id)
        _go(durable_tool(out if kind == "sync" else out_async, name="out", **pin))
        with _block(store, run_id, 5.0, task=run_id):
            wait_for("go")

    return task


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.parametrize("cap", [0.5, None], ids=["cap", "no-cap"])
def test_a_lone_tool_is_not_run_again_by_each_tick(
    tmp_path: Path, backend: str, kind: str, cap: float | None
) -> None:
    store, run_id = store_case(tmp_path, backend, f"ticks-lone-{kind}")
    sent: list[int] = []
    caps = [cap]
    task = _lone(store, run_id, sent, caps, kind)
    start_run({run_id: task}, run_id, run_id, store=store)
    signal(store, run_id, "go", {})
    # The first tick meets the cap, which is no error of the tick itself.
    assert [_ticked(task, store, run_id) for _ in range(6)] == [["failed"]] + [["skipped"]] * 5
    assert sum(sent) == 1
    with open_readonly(store) as reader:
        failed = view_run(reader, run_id).failed
    assert failed is not None and failed["error"] == "BudgetExceeded"
    assert ("gave the run that cap" in failed["message"]) is False
    # The cap is an argument of the tool inside, which tick would have to run ``out`` to see.
    caps[0] = 1.0
    skipped = _tick(task, store, run_id)
    assert skipped.outcome == "skipped" and "start the run yourself" in skipped.detail
    start_run({run_id: task}, run_id, run_id, store=store)
    assert (sum(sent), _stopped(store, run_id)) == (2, ("done", False))


def test_a_tool_that_a_run_step_gives_no_cap_is_left_to_a_person(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-step-no-cap")
    sent: list[int] = []
    own: list[float | None] = [None]

    def step() -> str:
        sent.append(1)
        pin = {"store": store, "run_id": run_id}  # So it is not the step's own tool.
        return durable_tool(lambda: "paid", name="in", cost=0.6, spend_cap=own[0], **pin)()

    def task(call: Any) -> Any:
        return _step_run(store, run_id, 5.0, step, name=run_id)

    with pytest.raises(BudgetExceeded, match="has no spend cap"):
        start_run({run_id: task}, run_id, run_id, store=store)
    for _ in range(5):
        one = _tick(task, store, run_id)
        assert one.outcome == "skipped" and "start the run yourself" in one.detail
    assert sent == [1]
    own[0] = 1.0
    assert start_run({run_id: task}, run_id, run_id, store=store).status == "done"


@pytest.mark.parametrize("first_cap", [0.7, 0.1, None], ids=["inside", "itself", "no-cap"])
def test_a_raised_cap_of_the_first_lone_tool_is_seen(
    tmp_path: Path, backend: str, first_cap: float | None
) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-lone-first")
    sent: list[int] = []
    cap = [first_cap]
    before = 1 if first_cap == 0.7 else 0  # Below $0.20 ``out`` itself is refused.
    pin: dict[str, Any] = {"store": store, "run_id": run_id, "task": run_id}

    def out() -> Any:
        sent.append(1)
        return durable_tool(lambda: "paid", name="in", cost=0.6, **pin)()

    def task(call: Any) -> None:
        durable_tool(lambda: "first", name="first", **pin)()
        if not sent:
            sent.append(0)
            wait_for("go", store=store, run_id=run_id)
        durable_tool(out, name="out", cost=0.2, spend_cap=cap[0], **pin)()
        with _block(store, run_id, 5.0, task=run_id):
            wait_for("go")

    def start() -> object:
        return start_run({run_id: task}, run_id, run_id, store=store)

    start()
    signal(store, run_id, "go", {})
    with pytest.raises(BudgetExceeded):
        start()
    assert [_ticked(task, store, run_id) for _ in range(5)] == [["skipped"]] * 5
    assert sum(sent) == before
    cap[0] = 5.0
    assert _ticked(task, store, run_id) == ["done"]
    assert sum(sent) == before + 1


def test_a_lone_call_refused_after_the_start_got_past_the_check_is_a_stop(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-lone-later")
    cap, starts = [0.7], [0]

    def task(call: Any) -> None:
        starts[0] += 1
        pin: dict[str, Any] = {"store": store, "run_id": run_id, "task": run_id}
        durable_tool(lambda: "first", name="first", cost=0.01, spend_cap=cap[0], **pin)()
        if starts[0] == 1:
            wait_for("go", store=store, run_id=run_id)
        if starts[0] == 3:  # New code, which the stored stop does not know.
            durable_tool(lambda: 1, name="new", cost=0.5, **pin)()
        durable_tool(lambda: 1, name="big", cost=0.8, **pin)()

    start_run({run_id: task}, run_id, run_id, store=store)
    signal(store, run_id, "go", {})
    assert _ticked(task, store, run_id) == ["failed"]
    cap[0] = 1.0
    one = _tick(task, store, run_id)
    assert (one.outcome, _paid(store, run_id)) == ("failed", 0.51)
    assert "Nothing was started or charged" not in one.detail


def test_a_tenant_cap_is_checked_before_a_lone_tool_that_names_no_tenant(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-lone-tenant")
    sent: list[int] = []
    cap = [0.7]

    def pin() -> dict[str, Any]:
        policy = Policy(spend_cap=5.0, tools=["crm"], tenant_caps={"acme": cap[0]})
        return {"store": store, "run_id": run_id, "policy": policy, "system": "crm"}

    def out() -> Any:
        sent.append(1)
        return durable_tool(lambda: "paid", name="in", cost=0.6, **pin())()

    def task(call: Any) -> None:
        more = {"spend_cap": 5.0, "tenant_id": "acme", "task": run_id}
        durable_tool(lambda: "first", name="first", cost=0.01, **more, **pin())()
        if not sent:
            sent.append(0)
            wait_for("go", store=store, run_id=run_id)
        durable_tool(out, name="out", cost=0.2, **pin())()
        with _block(store, run_id, 5.0, task=run_id):
            wait_for("go")

    start_run({run_id: task}, run_id, run_id, store=store)
    signal(store, run_id, "go", {})
    assert [_ticked(task, store, run_id) for _ in range(6)] == [["failed"]] + [["skipped"]] * 5
    assert sum(sent) == 1
    cap[0] = 5.0
    assert _ticked(task, store, run_id) == ["done"]


def test_what_a_child_run_held_counts_too(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-child")
    kid = _Mailer(store, f"{run_id}-kid", 0.7)
    empty_store(store)
    ledger = SpendLedger(store)
    ledger.link_parent(kid.run_id, run_id)
    ledger.close()

    def task(call: Any) -> None:
        with _block(store, run_id, 0.7, task=run_id):
            kid.task(call)

    with pytest.raises(BudgetExceeded):
        start_run({run_id: task}, run_id, run_id, store=store)
    assert [_ticked(task, store, run_id) for _ in range(5)] == [["skipped"]] * 5
    assert kid.sent == 1


def test_a_hold_whose_row_is_gone_still_counts(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-gone")
    job = _Mailer(store, run_id, 0.7)
    with pytest.raises(BudgetExceeded):
        job.start()
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute("DELETE FROM spend WHERE run_id = ?", (run_id,))
    assert (job.ticks(3), job.sent) == ({"skipped"}, 1)


def test_what_tick_needs_is_not_shown(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "ticks-shown")
    with pytest.raises(BudgetExceeded):
        _Mailer(store, run_id, 0.7).start()
    with Store(store, policy=None) as db:
        row = db.fetchone("SELECT result FROM idempotency WHERE key = ?", (f"{run_id}:failed",))
    assert row is not None
    assert json.loads(row["result"])["needs"] == {"held": [[f"{run_id}:tool:out:0", 0.2]]}
    with open_readonly(store) as reader:
        failed = view_run(reader, run_id).failed
    assert failed is not None and "needs" not in failed and failed["cap"] is not None
    assert set(failed["cap"]) == {"kind", "window", "spent", "amount", "limit"}


def _grouped(*calls: Callable[[], Any], kind: str = "group") -> Any:
    """The tool ``out``, which awaits ``calls`` side by side in an ``asyncio.TaskGroup``."""

    async def out() -> list[Any]:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(call()) for call in calls]
        return [task.result() for task in tasks]

    async def nested() -> Any:
        async with asyncio.TaskGroup() as group:
            task = group.create_task(out())
        return task.result()

    def in_a_loop() -> Any:
        return asyncio.run(out())

    fn: Any = {"group": out, "nested": nested, "sync": in_a_loop}[kind]
    return durable_tool(fn, name="out")


async def _paid_async() -> str:
    return "paid"


@pytest.mark.parametrize("kind", ["group", "nested", "sync"])
@pytest.mark.parametrize("stop", ["cap", "wait", "approval"])
def test_a_stop_in_a_task_group_stops_the_run(
    tmp_path: Path, backend: str, stop: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"group-{stop}-{kind}")

    def call() -> Any:
        if stop == "wait":
            return wait_for_async("go")
        approval = "review" if stop == "approval" else None
        return durable_tool(_paid_async, name="in", cost=0.6, approval=approval)()

    def start(cap: float) -> Any:
        with _block(store, run_id, cap):
            return _go(_grouped(call, kind=kind))

    with pytest.raises(BudgetExceeded if stop == "cap" else RunSuspended):
        start(0.5 if stop == "cap" else 5.0)
    assert _stored(store, run_id) == []
    assert _stopped(store, run_id) == (("failed", True) if stop == "cap" else ("waiting", False))
    if stop == "wait":
        signal(store, run_id, "go", {"ok": 1})
    for asked in pending_approvals(store, run_id):
        approve(store, run_id, asked["step"], by="ops", request=asked["request"])
    assert start(5.0) == [{"ok": 1} if stop == "wait" else "paid"]


def test_a_task_group_with_one_real_error_is_the_tools_own_failure(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "group-mixed")
    ran: list[int] = []

    async def breaks() -> None:
        ran.append(1)
        try:
            await asyncio.sleep(10)
        finally:
            raise ValueError("no")

    def start(cap: float) -> Any:
        with _block(store, run_id, cap):
            return _go(_grouped(breaks, durable_tool(_paid_async, name="in", cost=0.6)))

    for cap in (0.5, 5.0):
        with pytest.raises(ExceptionGroup):
            start(cap)
    assert (ran, _stored(store, run_id)) == ([1], ["out:0"])


@pytest.mark.parametrize("depth", [2, 3])
def test_one_retry_from_clears_what_an_earlier_version_stored_at_each_depth(
    tmp_path: Path, backend: str, depth: int
) -> None:
    store, run_id = store_case(tmp_path, backend, f"by-0-4-1-deep-{depth}")
    ran: list[str] = []

    def layer(name: str, inside: Callable[[], Any]) -> Any:
        return durable_tool(lambda: (ran.append(name), inside())[1], name=name)

    def start() -> Any:
        tool: Any = durable_tool(lambda: "paid", name="in", cost=0.6)
        for at in range(depth):
            tool = layer(f"out{at}", tool)
        with _block(store, run_id, 5.0):
            other = durable_tool(lambda: ran.append("other"), name="other")
            other()
            return tool()

    def put(name: str, message: str, at: str) -> None:
        kept = json.loads(json.dumps(_BY_0_4_1))
        kept |= {"error_message": message, "error_args": [message], "started_at": at}
        with Store(store, policy=None) as db, db.transaction() as conn:
            key = f"{run_id}:tool:{name}:0"
            put_completed(conn, key, kept, token="old", at=db.clock().isoformat())

    said = f"run {run_id} spend $0.00 plus $0.60 exceeds the spend cap $0.50"
    for at in range(depth):
        put(f"out{at}", said, f"2026-12-25T13:51:{30 - at}.000000+00:00")
    # Not from inside ``out``: the same refusal before it, and another refusal after it.
    put("before", said, "2026-12-25T13:51:01.000000+00:00")
    put("after", said.replace("$0.60", "$0.70"), "2026-12-25T13:51:40.000000+00:00")
    outer = f"tool:out{depth - 1}:0"
    with pytest.raises(BudgetExceeded) as stopped:
        start()
    inside = [f"tool:out{at}:0" for at in range(depth - 1)]
    advice = f'retry_from(store, run_id, "{outer}", only={json.dumps(inside)}, by=...)'
    assert advice in " ".join(stopped.value.__notes__)
    assert ran == ["other"]
    retry_from(store, run_id, outer, only=inside, by="ops")
    assert _stored(store, run_id) == ["after:0", "before:0", "other:0"]
    assert start() == "paid"
    assert ran == ["other", *(f"out{at}" for at in reversed(range(depth)))]


@_forks
@pytest.mark.parametrize("kind", ["block", "tool"])
def test_a_lower_cap_that_refuses_a_dead_process_hold_stores_nothing(
    tmp_path: Path, backend: str, kind: str
) -> None:
    # The start claims the hold again instead of reserving: that refusal is this run's too.
    store, run_id = store_case(tmp_path, backend, f"reclaim-{kind}")
    dies = [True]

    def pay() -> str:
        if dies[0]:
            os._exit(9)
        return "paid"

    def start(cap: float) -> Any:
        own = 0.5 if kind == "tool" and cap == 0.5 else None
        with _block(store, run_id, 5.0 if own else cap):
            inner = durable_tool(pay, name="in", cost=0.6, spend_cap=own)
            return durable_tool(lambda: inner(), name="out")()

    _killed(lambda: start(5.0))
    _ended(store, run_id)
    dies[0] = False
    with pytest.raises(BudgetExceeded):
        start(0.5)
    assert _stored(store, run_id) == []
    assert start(5.0) == "paid"
    assert _paid(store, run_id) == 0.6
