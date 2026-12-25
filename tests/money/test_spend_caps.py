"""Spend caps refuse a call before it is sent, per run, tenant and window."""

import asyncio
import contextvars
import copy
import json
import math
import pickle
import random
import re
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from scripts.smoke_live import opted_in
from tests.serve_support import _call, _start
from tests.support import empty_store, expire_spend, request_of, store_case

from keel import (
    App,
    BudgetExceeded,
    Cap,
    FakeLLM,
    FakeMessages,
    FakeOpenAI,
    Policy,
    Retry,
    ScriptedTurn,
    Step,
    StepInput,
    Ticked,
    Tool,
    ToolCall,
    ToolCost,
    approve,
    durable_tool,
    list_runs,
    note_tool_cost,
    pause_run,
    render_report,
    run,
    run_report,
    run_status,
    start_run,
    tick,
    wrap_messages,
    wrap_model,
    wrap_openai,
)
from keel._checks import as_dollars, dollars
from keel._clock import utcnow
from keel._money import usd, usd_over_cap
from keel.errors import PolicyError, WrapError
from keel.llm.factory import live_complete
from keel.llm.types import Completion, CompletionRequest, Message
from keel.ops.cli import main as runs_main
from keel.ops.health import check_health
from keel.ops.overview import scan, tenant_rows, window_spend
from keel.ops.prune import prune_runs
from keel.policy import operator_tenant_caps
from keel.runtime.cap_gate import stopped_by_provider_cap
from keel.runtime.control import view_run
from keel.serve.cli import _parser
from keel.serve.page import render_overview
from keel.spend.caps import (
    bind_tenant_cap,
    cap_parts,
    reset_tenant_cap,
    tenant_key,
    tightest,
    window_since,
    window_start,
)
from keel.spend.guard import DEFAULT_MAX_OUTPUT_TOKENS, SpendGuard, estimate_input_tokens
from keel.spend.ledger import LateBill, SpendLedger, bill_late
from keel.spend.pricing import (
    HAIKU,
    SONNET,
    UnknownPrice,
    cost_usd,
    known_model,
    priced_models,
    require_price,
)
from keel.store.db import Store
from keel.store.dialect import counted_since, utc_time
from keel.store.readonly import open_readonly
from keel.testing import fake_clock
from keel.wrappers.middleware import wrap

START = datetime(2027, 3, 1, 1, 0, tzinfo=UTC)
LATE = datetime(2027, 3, 1, 22, 0, tzinfo=UTC)
DAILY = Cap(1.0, per="day")
USER = [{"role": "user", "content": "hi"}]


def _capped(holder: str, cap: object) -> Policy:
    if holder == "tenant":
        return Policy(spend_cap=1.0, tenant_caps={"north": cap})  # type: ignore[dict-item]
    return Policy(spend_cap=1.0, account_cap=cap)  # type: ignore[arg-type]


def _note_app(store: str, policy: Policy, tenant: str | None = "north", **extra: Any) -> App:
    extra.setdefault("steps", [Step("draft", prompt="Write it.")])
    if tenant is not None:
        extra["tenant_id"] = tenant
    return App(
        name="note",
        goal="Write a note",
        model=lambda step: "text",
        call_cost=0.03,
        store=store,
        policy=policy,
        **extra,
    )


def _note(store: str, run_id: str, policy: Policy, tenant: str = "north", model: Any = None):
    """One $0.03 note; a client ``model`` prices its own call."""
    return run(
        name="note",
        goal="Write a note",
        steps=[Step("draft", prompt="Write it.")],
        model=model or (lambda step: "text"),
        call_cost=0.03 if model is None else 0.0,
        store=store,
        run_id=run_id,
        tenant_id=tenant,
        policy=policy,
    )


def _events(store: str) -> int:
    with open_readonly(store) as reader:
        return int(reader.fetchone("SELECT COUNT(*) AS n FROM events")["n"])


def _ticked(app: App) -> list[tuple[str, str]]:
    return [(t.run_id, t.outcome) for t in tick({"note": app})]


def _failed(store: str, run_id: str) -> dict:
    with open_readonly(store) as reader:
        failed = view_run(reader, run_id).failed
    assert failed is not None
    return failed


def _reserve(
    ledger: SpendLedger,
    cost: float,
    n: int = 0,
    *,
    account_cap: object = math.inf,
    spend_cap: float = math.inf,
    run_id: str = "r",
    lease: float = 30,
    **extra: Any,
) -> int:
    extra.setdefault("provider", "anthropic")
    return ledger.reserve_within(
        account_cap=account_cap,  # type: ignore[arg-type]
        spend_cap=spend_cap,
        run_id=run_id,
        model="m",
        input_tokens=1,
        output_tokens=1,
        cost_usd=cost,
        step_key=f"s{n}",
        owner_token=f"t{n}",
        lease_seconds=lease,
        **extra,
    )


@pytest.mark.parametrize("kind", ["tenant", "account"])
@pytest.mark.parametrize("per", ["lifetime", "day", "month"])
def test_tick_skips_a_capped_run_for_every_cap_kind_and_window(
    tmp_path: Path, kind: str, per: str
) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    app = _note_app(store, _capped(kind, Cap(0.05, per=per)))
    with fake_clock(START) as clock:
        app.run("a")
        with pytest.raises(BudgetExceeded):
            app.run("b")
        assert _failed(store, "b").get("cap") == {
            "kind": kind,
            "window": per,
            "spent": pytest.approx(0.03),
            "amount": pytest.approx(0.03),
            "limit": pytest.approx(0.05),
        }
        before = _events(store)
        for _ in range(3):
            assert _ticked(app) == [("b", "skipped")]
        assert _events(store) == before
        if per != "lifetime":
            clock.advance(days=31)
            assert _ticked(app) == [("b", "done")]


def test_tick_skips_a_run_its_own_spend_cap_stopped(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    steps = [Step("one", prompt="a"), Step("two", prompt="b")]
    two = _note_app(store, Policy(spend_cap=0.05), tenant=None, steps=steps)
    with fake_clock(START):
        with pytest.raises(BudgetExceeded):
            two.run("b")
        assert _failed(store, "b").get("cap", {}).get("kind") == "run"
        before = _events(store)
        assert _ticked(two) == [("b", "skipped")]
        assert _events(store) == before


def test_only_a_provider_cap_refusal_is_a_provider_cap_stop(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    with SpendLedger(store) as ledger, pytest.raises(BudgetExceeded) as refused:
        _reserve(ledger, 0.5, provider="openai", provider_cap=0.1)
    found = refused.value.refusal()
    assert found == {
        "kind": "provider",
        "window": "lifetime",
        "spent": 0.0,
        "amount": 0.5,
        "limit": 0.1,
    }

    def cap(kind: str) -> dict[str, object]:
        return {"kind": kind, "window": "lifetime", "spent": 0.5, "amount": 0.1, "limit": 0.5}

    said = "openai spend $0.50 plus $0.10 exceeds provider_caps.openai $0.50"
    # The refusal's fields decide, not the words of its message.
    for failed, provider_stop in [
        ({"error": "BudgetExceeded", "message": "x", "cap": found}, True),
        ({"error": "BudgetExceeded", "message": said, "cap": cap("provider")}, True),
        ({"error": "BudgetExceeded", "message": said, "cap": cap("run")}, False),
        ({"error": "BudgetExceeded", "message": said}, False),
        ({"error": "ValueError", "message": said, "cap": cap("provider")}, False),
        (None, False),
    ]:
        assert bool(stopped_by_provider_cap(failed)) is provider_stop, failed  # type: ignore[arg-type]


_PRICE = 0.20


class _PricedAboveItsEstimate:
    """A client whose every call the provider prices at $0.20, far above its estimate."""

    model = "claude-opus-4-1"

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, request: CompletionRequest) -> Completion:
        del request
        self.calls += 1
        return Completion(
            content="ok", input_tokens=10, output_tokens=10, priced_usd=_PRICE, price_measured=True
        )


def test_a_client_priced_above_its_estimate_passes_the_cap_by_at_most_that_call(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "overshoot")
    Store(store, policy=None).close()
    client = _PricedAboveItsEstimate()
    steps = tuple(Step(f"s{i}", prompt="Write.") for i in range(5))
    with pytest.raises(BudgetExceeded):
        run(
            name="t", goal="g", steps=steps, store=store, run_id=run_id, model=client, spend_cap=0.5
        )
    status = run_status(store, run_id)
    # Two calls settle $0.40; the third reserves its small estimate under the cap and
    # settles at $0.60; the fourth is refused before it is sent.
    assert client.calls == 3
    assert status.settled_usd == pytest.approx(0.60)
    assert 0 < status.settled_usd - 0.50 < _PRICE
    assert status.reserved_usd == 0


class _AllInFlight(_PricedAboveItsEstimate):
    """The same client, holding each call until ``count`` calls are in flight at once."""

    def __init__(self, count: int) -> None:
        super().__init__()
        self.count = count
        self.arrived = asyncio.Event()

    async def complete(self, request: CompletionRequest) -> Completion:
        if self.calls + 1 == self.count:
            self.arrived.set()
        reply = await super().complete(request)
        await asyncio.wait_for(self.arrived.wait(), 10)
        return reply


def test_calls_in_flight_at_once_each_pass_the_run_cap_by_their_own_difference(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "inflight")
    Store(store, policy=None).close()
    client = _AllInFlight(6)
    requests = [
        CompletionRequest(messages=[Message(role="user", content="hi")], step=f"turn-{i}")
        for i in range(6)
    ]
    estimate = cost_usd(client.model, estimate_input_tokens(requests[0]), DEFAULT_MAX_OUTPUT_TOKENS)

    async def main() -> list[Completion]:
        with wrap_model(client, spend_cap=0.50, store=store, run_id=run_id) as wrapped:
            return await asyncio.gather(*(wrapped.complete(r) for r in requests))

    assert len(asyncio.run(main())) == 6
    over = run_status(store, run_id).settled_usd - 0.50
    # Six estimates fit under the cap together, so all six were sent before any settled.
    assert 6 * estimate < 0.50
    assert client.calls == 6
    assert over == pytest.approx(6 * _PRICE - 0.50)
    assert _PRICE - estimate < over <= 6 * (_PRICE - estimate)


class _Case:
    """A four-step run whose $0.05 cap stops it after two $0.02 calls."""

    def __init__(self, store: str, run_id: str) -> None:
        self.store = store
        self.run_id = run_id
        self.calls: list[str] = []
        # A task name of this case's own, so tick in a shared database starts only its runs.
        self.name = f"capped-{run_id}"

    def _reply(self, step: StepInput) -> str:
        self.calls.append(step.step)
        return "text"

    def app(self, **caps: Any) -> App:
        caps.setdefault("spend_cap", 0.05)
        return App(
            name=self.name,
            goal="Write the welcome pack",
            steps=tuple(Step(name) for name in ("plan", "draft", "review", "send")),
            model=self._reply,
            store=self.store,
            call_cost=0.02,
            **caps,
        )

    def tick(self, app: App) -> list[Ticked]:
        return [t for t in tick({self.name: app}, self.store) if t.run_id == self.run_id]

    def rows(self) -> tuple[int, int, int]:
        """The run's spend rows, events and stored keys: what a start would add to."""
        head = self.run_id + ":"
        with open_readonly(self.store) as reader:
            spend = reader.fetchone(
                "SELECT COUNT(*) AS n FROM spend WHERE run_id = ?", (self.run_id,)
            )
            events = reader.fetchone(
                "SELECT COUNT(*) AS n FROM events WHERE entity LIKE ?", (f"%{self.run_id}%",)
            )
            keys = reader.fetchone(
                "SELECT COUNT(*) AS n FROM idempotency WHERE substr(key, 1, ?) = ?",
                (len(head), head),
            )
        return int(spend["n"]), int(events["n"]), int(keys["n"])

    def stop_at_the_cap(self) -> "_Case":
        with pytest.raises(BudgetExceeded):
            self.app().run(self.run_id)
        assert self.calls == ["plan", "draft"]
        return self


def test_a_run_stopped_by_a_cap_says_so_everywhere(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    case = _Case(*store_case(tmp_path, backend, "c1")).stop_at_the_cap()
    status = run_status(case.store, case.run_id)
    assert (status.status, status.stopped_by_cap, status.ready) == ("failed", True, False)
    listed = list_runs(case.store, name=case.name)
    assert [(row["run_id"], row["stopped_by_cap"]) for row in listed] == [(case.run_id, True)]
    capped = list_runs(case.store, name=case.name, stopped_by_cap=True)
    assert [row["run_id"] for row in capped] == [case.run_id]
    assert list_runs(case.store, name=case.name, stopped_by_cap=False) == []
    report = run_report(case.store, case.run_id)
    assert (report["stopped_by_cap"], report["stopped_by_provider_cap"]) == (True, False)
    said = render_report(report)
    assert "It stopped at a spend cap." in said
    assert "`keel runs tick` continues the run" in said
    # A provider cap stop does not promise that tick continues it.
    said = render_report(dict(report, stopped_by_provider_cap=True))  # type: ignore[arg-type]
    assert "provider cap" in said and "start it yourself" in said
    assert "`keel runs tick` continues the run" not in said

    capsys.readouterr()
    flags = ["--store", case.store, "--task", case.name]
    assert runs_main(["list", "--stopped-by-cap", "--json", *flags]) == 0
    rows = json.loads(capsys.readouterr().out)["runs"]
    assert [(row["run_id"], row["stopped_by_cap"]) for row in rows] == [(case.run_id, True)]
    assert runs_main(["list", *flags]) == 0
    assert f"{case.run_id}  failed (stopped by a spend cap)" in capsys.readouterr().out
    assert runs_main(["show", case.run_id, "--json", "--store", case.store]) == 0
    assert json.loads(capsys.readouterr().out)["stopped_by_cap"] is True


def test_a_run_that_failed_another_way_is_not_stopped_by_a_cap(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "c2")
    name = f"other-{run_id}"

    def boom() -> dict:
        raise RuntimeError("crm is down")

    app = App(
        name=name,
        goal="g",
        steps=(Step("call", tool="boom", system="crm"),),
        tools=(Tool("boom", boom),),
        store=store,
        tool_allow={"crm"},
    )
    with pytest.raises(RuntimeError):
        app.run(run_id)
    assert run_status(store, run_id).stopped_by_cap is False
    assert [row["stopped_by_cap"] for row in list_runs(store, name=name)] == [False]
    assert list_runs(store, name=name, stopped_by_cap=True) == []
    assert run_report(store, run_id)["stopped_by_cap"] is False
    capsys.readouterr()
    assert runs_main(["list", "--stopped-by-cap", "--store", store, "--task", name]) == 0
    assert run_id not in capsys.readouterr().out
    assert [t for t in tick({name: app}, store) if t.run_id == run_id] == []


def test_tick_leaves_the_run_alone_while_the_cap_is_full(tmp_path: Path, backend: str) -> None:
    case = _Case(*store_case(tmp_path, backend, "c3")).stop_at_the_cap()
    before = case.rows()
    assert all(before)
    for _ in range(3):
        ticked = case.tick(case.app())
        assert [(t.outcome, t.task) for t in ticked] == [("skipped", case.name)]
        assert "still stopped by a spend cap" in ticked[0].detail
        assert "$0.04 plus $0.02 against a cap of $0.05" in ticked[0].detail
    # Nothing was claimed, charged or recorded, and the model was not asked again.
    assert case.rows() == before
    assert case.calls == ["plan", "draft"]
    assert run_status(case.store, case.run_id).stopped_by_cap is True


def test_tick_resumes_the_run_once_its_cap_is_raised(tmp_path: Path, backend: str) -> None:
    case = _Case(*store_case(tmp_path, backend, "c4")).stop_at_the_cap()
    # $0.06 has room for the refused call, and not for the one after it: failed again.
    [again] = case.tick(case.app(spend_cap=0.06))
    assert again.outcome == "failed" and "stopped by a spend cap again" in again.detail
    assert case.calls == ["plan", "draft", "review"]
    assert run_status(case.store, case.run_id).stopped_by_cap is True
    assert [t.outcome for t in case.tick(case.app(spend_cap=0.06))] == ["skipped"]

    said = f"run {case.run_id} goes on under a run cap of $0.10, raised from the $0.06"
    [ticked] = case.tick(case.app(spend_cap=0.10))
    assert (ticked.run_id, ticked.task, ticked.outcome) == (case.run_id, case.name, "done")
    assert ticked.detail.startswith(said)
    assert case.calls == ["plan", "draft", "review", "send"]
    status = run_status(case.store, case.run_id)
    assert (status.status, status.stopped_by_cap) == ("done", False)
    assert status.charged_usd == pytest.approx(0.08)
    assert case.tick(case.app(spend_cap=0.10)) == []


def test_a_plain_start_is_not_held_back_by_the_gate(tmp_path: Path, backend: str) -> None:
    case = _Case(*store_case(tmp_path, backend, "c5")).stop_at_the_cap()
    # Only tick checks first. A start by hand tries the call, and the ledger refuses it.
    with pytest.raises(BudgetExceeded, match="exceeds"):
        case.app().run(case.run_id)
    assert case.app(spend_cap=0.10).run(case.run_id).status == "done"


def test_tick_waits_for_a_tenant_cap_and_an_account_cap(tmp_path: Path, backend: str) -> None:
    if backend == "postgres":
        pytest.skip("the account cap counts every run in the shared database")
    case = _Case(*store_case(tmp_path, backend, "c6"))
    empty_store(case.store)

    def app(tenant_cap: float, **caps: Any) -> App:
        policy = Policy(spend_cap=1.0, tenant_caps={"globex": tenant_cap})
        return case.app(spend_cap=1.0, tenant_id="globex", policy=policy, **caps)

    with pytest.raises(BudgetExceeded, match="tenant cap"):
        app(0.05).run(case.run_id)
    assert run_status(case.store, case.run_id).stopped_by_cap is True
    ticked = case.tick(app(0.05))
    assert [t.outcome for t in ticked] == ["skipped"]
    assert "tenant globex has spent $0.04 plus $0.02 against a cap of $0.05" in ticked[0].detail
    # The tenant cap now has room, and the account cap does not.
    ticked = case.tick(app(0.10, account_cap=0.05))
    assert [t.outcome for t in ticked] == ["skipped"]
    assert "the account has spent $0.04" in ticked[0].detail
    assert case.calls == ["plan", "draft"]
    [ticked] = case.tick(app(0.10, account_cap=0.10))
    assert (ticked.run_id, ticked.task, ticked.outcome) == (case.run_id, case.name, "done")
    assert "raised from" in ticked.detail


def test_a_reservation_claimed_back_after_a_crash_counts_in_todays_window(
    tmp_path: Path,
) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    with fake_clock(LATE) as clock, SpendLedger(store) as ledger:
        rows = []
        for n in range(10):
            rows.append(_reserve(ledger, 0.9, n, account_cap=DAILY))
            clock.advance(seconds=60)  # the worker crashed: the lease ran out
        clock.advance(days=1)
        caps = {"account_cap": DAILY, "spend_cap": 10.0, "run_id": "r"}
        assert ledger.claim(rows[0], "s0", "w2", 300, **caps)
        with pytest.raises(BudgetExceeded) as refused:
            ledger.claim(rows[1], "s1", "w2", 300, **caps)
        assert refused.value.kind == "account" and refused.value.window == "day"
        assert ledger._sum(since=window_since(DAILY)) == pytest.approx(0.9)


def test_a_late_bill_settled_by_update_counts_in_the_window_it_settled_in(
    tmp_path: Path,
) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    with (
        fake_clock(LATE.replace(hour=23, minute=59, second=50)) as clock,
        SpendLedger(store) as ledger,
    ):
        marked, taken, _ = (_reserve(ledger, 0.3, n, account_cap=DAILY, lease=5) for n in range(3))
        clock.advance(minutes=10)  # the next day; each call returns after its lease
        assert ledger.settle_late(marked, owner_token="t0", cost_usd=0.3)
        assert ledger.settle_stored(taken, owner_token="t1", cost_usd=0.3)
        bill_late(ledger, LateBill("r", "anthropic", "m", "s2#late", 0.3), None)
        today = ledger._sum(since=window_since(DAILY))
        assert today == pytest.approx(0.9)
        # The day before no longer counts them: each counts once, in the day it settled.
        day_before = (utcnow() - timedelta(days=1)).replace(hour=0, minute=0, second=0)
        assert ledger._sum(since=day_before.isoformat()) - today == pytest.approx(0.0)


def test_a_call_in_flight_at_midnight_counts_in_the_new_day(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    with (
        fake_clock(LATE.replace(hour=23, minute=59, second=59)) as clock,
        SpendLedger(store) as ledger,
    ):
        row = _reserve(ledger, 0.9, account_cap=DAILY, lease=600)
        clock.advance(seconds=5)  # midnight passed; the call is still in flight
        with pytest.raises(BudgetExceeded):
            _reserve(ledger, 0.9, 1, account_cap=DAILY)
        ledger.settle(row, input_tokens=1, output_tokens=1, cost_usd=0.9, owner_token="t0")
        with pytest.raises(BudgetExceeded):
            _reserve(ledger, 0.9, 1, account_cap=DAILY)


def test_a_row_settled_in_the_first_second_of_the_window_counts(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    with (
        fake_clock(datetime(2027, 3, 2, 0, 0, 0, 123000, tzinfo=UTC)),
        SpendLedger(store) as ledger,
    ):
        row = _reserve(ledger, 0.4, account_cap=DAILY)
        ledger.settle(row, input_tokens=1, output_tokens=1, cost_usd=0.4, owner_token="t0")
        assert ledger._sum(since=window_since(DAILY)) == pytest.approx(0.4)
    # Postgres orders text by the database's collation, so it compares timestamps there.
    assert f"{utc_time('at', True)} >= CAST(? AS timestamptz)" in counted_since(True)


@dataclass
class _Row:
    estimate: float
    token: str
    key: str
    lease_end: float
    state: str = "live"  # live, expired, settled, released
    cost: float = 0.0
    admitted: float = 0.0
    continuous: bool = True
    settled_at: datetime | None = None


def test_a_cap_reads_its_dollars_as_usd() -> None:
    cap = Cap(5.0, per="day")
    assert cap.usd == 5.0 == float(cap)
    assert type(cap.usd) is float
    assert copy.deepcopy(cap).usd == 5.0


def _window_property(tmp_path: Path, seed: int, per: str, holder: str) -> None:
    """One random history: reservations, settles above and below the estimate, crashes,
    claims after a crash, late bills, releases, and clock jumps across days and months."""
    rng = random.Random(seed)
    store = empty_store(tmp_path / f"{holder}-{per}-{seed}.sqlite")
    cap = Cap(1.0, per=per)
    with Store(store) as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, '', 'completed', '{}', '')",
            (tenant_key("north", "r"),),
        )
    account = cap if holder == "account" else math.inf
    token = bind_tenant_cap("north", cap) if holder == "tenant" else None
    rows: dict[int, _Row] = {}
    ops = ["reserve", "reserve", "settle", "late", "claim", "release", "tick", "jump"]
    try:
        with (
            fake_clock(datetime(2027, 1, 30, 23, 0, tzinfo=UTC)) as clock,
            SpendLedger(store) as ledger,
        ):
            for step in range(45):
                now = utcnow().timestamp()
                for row in rows.values():
                    if row.state == "live" and row.lease_end <= now:
                        row.state, row.continuous = "expired", False
                op = rng.choice(ops)
                live = [rid for rid, row in rows.items() if row.state == "live"]
                expired = [rid for rid, row in rows.items() if row.state == "expired"]
                if op == "reserve":
                    cost = round(rng.uniform(0.05, 0.6), 4)
                    lease = rng.choice([20, 90, 400])
                    try:
                        rid = _reserve(ledger, cost, step, account_cap=account, lease=lease)
                    except BudgetExceeded:
                        pass
                    else:
                        rows[rid] = _Row(cost, f"t{step}", f"s{step}", now + lease, cost=cost)
                        rows[rid].admitted = cost
                elif op in ("settle", "late") and (live if op == "settle" else expired):
                    rid = rng.choice(live if op == "settle" else expired)
                    row = rows[rid]
                    price = round(row.estimate * rng.uniform(0.3, 1.6), 4)
                    if op == "settle":
                        ledger.settle(
                            rid,
                            input_tokens=1,
                            output_tokens=1,
                            cost_usd=price,
                            owner_token=row.token,
                        )
                    else:
                        assert ledger.settle_late(rid, owner_token=row.token, cost_usd=price)
                    row.state, row.cost, row.settled_at = "settled", price, utcnow()
                elif op == "claim" and expired:
                    rid = rng.choice(expired)
                    row = rows[rid]
                    lease = rng.choice([20, 90, 400])
                    caps = {"account_cap": account, "spend_cap": math.inf, "run_id": "r"}
                    try:
                        owned = ledger.claim(rid, row.key, f"c{step}", lease, **caps)
                    except BudgetExceeded:
                        owned = False
                    if owned:
                        row.token, row.lease_end, row.state = f"c{step}", now + lease, "live"
                        row.cost, row.admitted, row.continuous = row.estimate, row.estimate, True
                elif op == "release" and live:
                    rid = rng.choice(live)
                    ledger.release(rid, owner_token=rows[rid].token)
                    rows[rid].state = "released"
                elif op == "tick":
                    clock.advance(seconds=rng.uniform(1, 200))
                else:
                    clock.advance(hours=rng.uniform(1, 60))
                _check(ledger, rows, cap, holder, f"seed {seed}, step {step}")
    finally:
        if token is not None:
            reset_tenant_cap(token)


def _check(ledger: SpendLedger, rows: dict[int, _Row], cap: Cap, holder: str, where: str) -> None:
    now = utcnow()
    begun = window_start(cap.per, now)
    assert begun is not None
    counted = [
        row
        for row in rows.values()
        if (row.state == "live" and row.lease_end > now.timestamp())
        or (row.state == "settled" and row.settled_at is not None and row.settled_at >= begun)
    ]
    live_now = sum(row.cost for row in counted)
    since = window_since(cap, now)
    found = ledger._sum(since=since) if holder == "account" else ledger._sum_tenant("north", since)
    # The window is what is live now plus what settled in it.
    assert found == pytest.approx(live_now, abs=1e-9), where
    # Past the cap only by each call's price over what it reserved, and by late bills.
    over = sum(max(0.0, row.cost - row.admitted) if row.continuous else row.cost for row in counted)
    assert live_now <= float(cap) + over + 1e-9, where


@pytest.mark.parametrize("holder", ["account", "tenant"])
@pytest.mark.parametrize("per", ["day", "month"])
def test_windowed_spend_never_passes_the_cap_by_more_than_the_in_flight_bound(
    tmp_path: Path, per: str, holder: str
) -> None:
    for seed in range(25):
        _window_property(tmp_path, seed, per, holder)


def test_prune_keeps_pruned_spend_in_the_window_it_was_charged_in(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    policy = _capped("tenant", Cap(0.05, per="day"))
    past = (datetime.now(UTC) - timedelta(days=13)).replace(hour=1, minute=0, second=0)
    with fake_clock(past) as clock:
        _note(store, "a", policy)  # $0.03 on day 1
        clock.advance(days=10)
        _note(store, "b", policy)  # $0.03 on day 11
        clock.advance(days=1)
        result = prune_runs(store, older_than=timedelta(days=5), now=utcnow())
        assert result.runs == ["a"]
        assert result.rolled_up_usd == pytest.approx(0.03)
        assert _note(store, "c", policy).status == "done"  # nothing was spent today
        with pytest.raises(BudgetExceeded):
            _note(store, "d", policy)  # c's $0.03 plus $0.03 passes $0.05
        # A second prune adds to the same day's kept row and does not move it.
        clock.advance(days=10)
        again = prune_runs(store, older_than=timedelta(days=5), now=utcnow())
        assert sorted(again.runs) == ["b", "c", "d"]
        assert _note(store, "e", policy).status == "done"
        with SpendLedger(store) as ledger:
            assert ledger.total() == pytest.approx(0.12)


def test_cap_checks_its_window_and_keeps_float_arithmetic() -> None:
    cap = Cap(5, per="day")
    assert cap + 1 == 6.0
    assert f"{cap:.2f}" == "5.00"
    with pytest.raises(ValueError, match="per='week'"):
        Cap(5, per="week")
    assert tightest([Cap(5, per="day"), 3.0, 4.0]) == 3.0
    assert Policy(spend_cap=1, tenant_caps={"a": Cap(5, per="day")}) != Policy(
        spend_cap=1, tenant_caps={"a": 5}
    )


def test_a_joined_cap_keeps_every_part_when_copied_or_pickled() -> None:
    def parts(cap: Any) -> list[tuple[float, str]]:
        return sorted((float(part), getattr(part, "per", "lifetime")) for part in cap_parts(cap))

    joined = tightest([Cap(5.0, per="day"), 100.0, Cap(50.0, per="month")])
    for kept in (copy.copy(joined), copy.deepcopy(joined), pickle.loads(pickle.dumps(joined))):
        assert parts(kept) == [(5.0, "day"), (50.0, "month"), (100.0, "lifetime")]
    # A joined cap given to tightest again keeps its parts too.
    again = tightest([joined, Cap(3.0, per="month")])
    assert parts(again) == [(3.0, "month"), (5.0, "day"), (100.0, "lifetime")]


def _two_notes(store: str, run_id: str, model: Any, call_cost: float, gate: bool = True) -> Any:
    middle = [Step("gate", approval=True)] if gate else []
    return run(
        name="note",
        goal="Write two notes",
        steps=[Step("a", prompt="One."), *middle, Step("b", prompt="Two.")],
        model=model,
        call_cost=call_cost,
        store=store,
        run_id=run_id,
        spend_cap=None,
        account_cap=Cap(0.05, per="day"),
    )


def _two_turns() -> FakeLLM:
    return FakeLLM([ScriptedTurn(content="x"), ScriptedTurn(content="y")], call_cost=0.03)


@pytest.mark.parametrize("kind", ["client", "function"])
def test_a_run_over_two_days_under_a_daily_account_cap(
    tmp_path: Path, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"days-{kind}")
    model, cost = (_two_turns(), 0.0) if kind == "client" else ((lambda step: "x"), 0.03)
    with fake_clock(datetime(2027, 3, 1, 10, 0, tzinfo=UTC)) as clock:
        assert _two_notes(store, run_id, model, cost).status == "waiting"
        approve(store, run_id, "gate", by="sam", request=request_of(store, run_id, "gate"))
        clock.advance(days=1)
        second = _two_notes(store, run_id, model, cost)
    assert second.status == "done", getattr(second, "failed", None)


def test_a_client_model_is_still_held_to_the_daily_account_cap(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "sameday")
    with fake_clock(datetime(2027, 3, 1, 10, 0, tzinfo=UTC)):
        with pytest.raises(BudgetExceeded, match="account_cap"):
            _two_notes(store, run_id, _two_turns(), 0.0, gate=False)


def test_a_window_is_refused_where_it_would_be_ignored(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    with pytest.raises(PolicyError, match="spend_cap has no window"):
        Policy(spend_cap=DAILY)
    with pytest.raises(PolicyError, match="provider_caps.openai has no window"):
        Policy(spend_cap=1.0, provider_caps={"openai": Cap(5.0, per="month")})
    with pytest.raises(ValueError, match="spend_cap has no window"):
        run(
            name="x",
            goal="g",
            steps=[Step("a", prompt="p")],
            model=lambda step: "x",
            store=store,
            run_id="r",
            spend_cap=DAILY,
        )
    with pytest.raises(ValueError, match="spend_cap has no window"):
        durable_tool(lambda q: q, name="t", spend_cap=DAILY)
    with pytest.raises(WrapError, match="spend_cap has no window"):
        wrap_messages(FakeMessages([]), store=store, run_id="r", spend_cap=DAILY)
    # Where a window holds, it is taken, and a lifetime cap is taken where a window is refused.
    Policy(spend_cap=1.0, account_cap=DAILY, tenant_caps={"acme": Cap(2.0, per="month")})
    Policy(spend_cap=Cap(1.0))
    tool = durable_tool(lambda q: q, name="t", cost=0.6, spend_cap=Cap(1.0, per="lifetime"))
    with wrap_messages(FakeMessages([]), store=store, run_id="r", spend_cap=Cap(5.0)):
        tool("a")
        with pytest.raises(BudgetExceeded):
            tool("b")


@pytest.mark.parametrize(
    ("holder", "per", "client", "start", "later"),
    [
        pytest.param("tenant", "day", False, LATE, timedelta(hours=3), id="daily-tenant-cap"),
        pytest.param(
            "account", "day", True, LATE, timedelta(days=3), id="daily-account-cap-client-model"
        ),
        pytest.param(
            "account",
            "month",
            False,
            datetime(2027, 3, 31, 12, tzinfo=UTC),
            timedelta(days=1),
            id="monthly-account-cap-on-the-first",
        ),
    ],
)
def test_a_run_a_windowed_cap_refused_goes_through_in_the_next_window(
    tmp_path: Path, holder: str, per: str, client: bool, start: datetime, later: timedelta
) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    policy = _capped(holder, Cap(0.05, per=per))
    words = f"a {per} (UTC)"

    def note(run_id: str) -> Any:
        model = FakeLLM([ScriptedTurn(content="ok")], call_cost=0.03) if client else None
        return _note(
            store, run_id, policy, tenant="north" if holder == "tenant" else "", model=model
        )

    with fake_clock(start) as clock:
        note("a")
        with pytest.raises(BudgetExceeded) as refused:
            note("b")
        assert words in str(refused.value)
        assert words in render_report(run_report(store, "b"))
        clock.advance(seconds=later.total_seconds())
        assert note("b").status == "done"


def test_a_cap_with_no_window_still_counts_every_day(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    policy = Policy(spend_cap=1.0, tenant_caps={"north": 0.05})
    with fake_clock(LATE) as clock:
        _note(store, "a", policy)
        clock.advance(days=2)
        with pytest.raises(BudgetExceeded):
            _note(store, "b", policy)


def _policy_file(tmp_path: Path, rules: dict) -> Path:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(rules), encoding="utf-8")
    return path


def test_a_daily_cap_under_a_lifetime_cap_stops_at_the_lifetime_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rules = {"spend_cap": 1, "tenants": {"north": {"tenant_cap": 0.08}}}
    monkeypatch.setenv("KEEL_POLICY", str(_policy_file(tmp_path, rules)))
    store = empty_store(tmp_path / "keel.sqlite")
    policy = _capped("tenant", Cap(0.05, per="day"))
    with fake_clock(LATE) as clock:
        _note(store, "a", policy)
        clock.advance(days=1)
        _note(store, "b", policy)
        clock.advance(days=1)
        with pytest.raises(BudgetExceeded) as refused:
            _note(store, "c", policy)
    assert "a day" not in str(refused.value)


def test_the_policy_file_sets_a_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rules = {
        "spend_cap": 1,
        "account_cap": 50,
        "account_cap_per": "month",
        "tenants": {"north": {"tenant_cap": 5, "tenant_cap_per": "day"}},
    }
    path = _policy_file(tmp_path, rules)
    monkeypatch.setenv("KEEL_POLICY", str(path))
    caps = operator_tenant_caps()
    assert caps is not None
    assert repr(caps["north"]) == "Cap(5.0, per='day')"
    assert repr(Policy.from_file(str(path)).account_cap) == "Cap(50.0, per='month')"


def test_the_dashboard_shows_the_window_and_what_it_counts(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    caps = {"north": Cap(0.05, per="day")}
    with fake_clock(LATE) as clock:
        _note(store, "a", Policy(spend_cap=1.0, tenant_caps=caps))
        clock.advance(hours=3)
        with open_readonly(store) as reader:
            found = scan(reader)
            windows = window_spend(reader, caps)
        (row,) = tenant_rows(found.runs, caps, found.tenant_totals, windows)
        assert (row.window_usd, row.full) == (0.0, False)
        assert row.total_usd == pytest.approx(0.03)
        html = render_overview(found, [row])
    assert "a day (UTC)" in html and "in all" in html


def test_the_server_shows_the_cap_from_the_same_policy_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rules = _policy_file(tmp_path, {"spend_cap": 1, "tenants": {"north": {"tenant_cap": 0.05}}})
    empty_store(tmp_path / "serve.sqlite")
    service, base = _start(tmp_path)
    try:
        with pytest.raises(BudgetExceeded):
            run(
                name="note",
                goal="Write a note",
                steps=[Step("draft", prompt="Write it."), Step("again", prompt="Once more.")],
                model=lambda step: "text",
                call_cost=0.03,
                store=service.store,
                run_id="n1",
                tenant_id="north",
                policy=Policy(spend_cap=1.0, tenant_caps={"north": 0.05}),
            )
        with open_readonly(service.store) as reader:
            found = scan(reader)
        (row,) = tenant_rows(found.runs, {}, found.tenant_totals)
        assert row.cap is None and row.capped_in_code
        assert "cap set in code" in render_overview(found, [row])
        _status, without = _call(base + "/")
        monkeypatch.setenv("KEEL_POLICY", str(rules))
        _status, with_file = _call(base + "/")
    finally:
        service.stop()
    assert b"cap set in code" in without
    assert b"cap set in code" not in with_file and b"$0.05" in with_file
    assert _parser().parse_args(["--store", "x", "--policy", str(rules)]).policy == str(rules)


_NOT_DOLLARS = [None, True, False, "5", math.nan, math.inf, -1, -0.01]


@pytest.mark.parametrize(
    ("value", "plain", "zero_ok"),
    [*((bad, None, None) for bad in _NOT_DOLLARS), (0, None, 0.0), (2, 2.0, 2.0)],
)
def test_only_a_finite_non_negative_int_or_float_is_dollars(
    value: object, plain: float | None, zero_ok: float | None
) -> None:
    for found, expected in ((as_dollars(value), plain), (as_dollars(value, zero_ok=True), zero_ok)):
        assert found == expected and type(found) is type(expected)


def test_every_entry_point_gives_the_same_wording(tmp_path: Path) -> None:
    with pytest.raises(
        KeyError, match=r"spend must be a finite number of dollars 0 or more, got -1\. Try 1\."
    ):
        dollars(-1, "spend", zero_ok=True, error=KeyError, hint="Try 1.")
    wording = "must be a finite number of dollars"
    with pytest.raises(ValueError, match=f"a tool cost {wording} 0 or more"):
        ToolCost("x", True)
    with pytest.raises(PolicyError, match=f"tenant_caps\\[acme\\] {wording} greater than 0"):
        Policy(spend_cap=1.0, tenant_caps={"acme": "5"})
    with pytest.raises(WrapError, match=f"spend_cap {wording} greater than 0"):
        wrap(object(), spend_cap=math.nan, store=str(tmp_path / "s.sqlite"))


@pytest.mark.parametrize(
    ("price", "model", "refused"),
    [
        pytest.param(("3000", "3000"), "claude-haiku-5-5", True, id="rate-above-the-table"),
        pytest.param(("0.10", "0.50"), "acme-1", False, id="cheap-rate-for-an-unpriced-model"),
    ],
)
def test_an_env_rate_is_reserved_before_it_passes_the_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    price: tuple[str, str],
    model: str,
    refused: bool,
) -> None:
    monkeypatch.setenv("KEEL_PRICE_IN_PER_MTOK", price[0])
    monkeypatch.setenv("KEEL_PRICE_OUT_PER_MTOK", price[1])
    store = str(tmp_path / "s.sqlite")
    client = FakeMessages([ScriptedTurn(content="ok")], model=model)
    with wrap_messages(client, store=store, run_id="r", spend_cap=0.01, model=model) as wrapped:
        try:
            wrapped.messages.create(model=model, max_tokens=1024, messages=USER)
        except BudgetExceeded:
            assert refused
        else:
            assert not refused
    status = run_status(store, "r")
    assert status.charged_usd <= 0.01
    assert (not status.over_cap) if refused else (status.charged_usd > 0)


@pytest.fixture
def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEEL_TICK_STALE_MINUTES", raising=False)


def _capped_waiting(store: str) -> App:
    app = _note_app(store, _capped("tenant", Cap(0.05, per="day")))
    tick({"note": app})  # the stamp exists
    app.run("a")
    with pytest.raises(BudgetExceeded):
        app.run("b")
    return app


@pytest.mark.usefixtures("_clean")
def test_a_capped_run_waiting_on_a_dead_tick_is_reported_and_is_not_a_fault(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    with fake_clock(datetime.now(UTC) - timedelta(days=3)) as clock:
        app = _capped_waiting(store)
        with open_readonly(store) as reader:
            assert check_health(reader).ok  # tick just ran
        clock.advance(days=2)
        with open_readonly(store) as reader:
            found = check_health(reader)
        # A tenant at its cap is that tenant's state: health counts and prints the run, and
        # no check or probe fails for it. A stale tick fails the check once a run is ready.
        assert found.ok and not found.tick_stale
        assert (found.ready, found.capped) == (0, 1)
        assert found.body()["capped_runs"] == 1
        assert "stopped by a spend cap" in found.words()
        assert runs_main(["health", "--store", store]) == 0
        assert "1 run(s) stopped by a spend cap" in capsys.readouterr().out
        # tick runs again and starts it: healthy.
        assert _ticked(app) == [("b", "done")]
        with open_readonly(store) as reader:
            assert check_health(reader).ok


@pytest.mark.usefixtures("_clean")
def test_a_paused_capped_run_is_not_work_for_tick(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    with fake_clock(datetime.now(UTC) - timedelta(days=3)) as clock:
        _capped_waiting(store)
        pause_run(store, "b", by="sam")
        clock.advance(days=2)
        with open_readonly(store) as reader:
            found = check_health(reader)
        assert found.ok and found.capped == 0


@pytest.mark.parametrize(
    ("spent", "added", "cap", "printed"),
    [
        pytest.param(5.0, 2.5, 6.0, ("$5.00", "$2.50", "$6.00"), id="cents-stay-cents"),
        pytest.param(0.06, 0.012, 0.07, ("$0.06", "$0.012", "$0.07"), id="more-places"),
        (0.0011, 0.0005, 0.0012, ("$0.0011", "$0.0005", "$0.0012")),
        (0.002, 0.001, 0.0025, ("$0.002", "$0.001", "$0.0025")),
        # These printed the cap as $0.001 and $0.003: below it, and above it.
        (0.0, 0.002, 0.0012, ("$0.00", "$0.002", "$0.0012")),
        (0.0, 0.004, 0.0025, ("$0.00", "$0.004", "$0.0025")),
        (0.06, 0.0051, 0.065, None),
        (0.0, 0.00051720, 0.0005, None),
        (1.0, 0.004, 1.0, None),
        (0.12, 0.03, 0.12, None),
    ],
)
def test_the_printed_sum_passes_the_printed_cap(
    spent: float, added: float, cap: float, printed: tuple[str, str, str] | None
) -> None:
    shown = usd_over_cap(spent, added, cap)
    if printed is not None:
        assert shown == printed
    numbers = [float(text.lstrip("$")) for text in shown]
    assert numbers[0] + numbers[1] > numbers[2], shown


@pytest.mark.parametrize(
    ("cap", "shown"),
    [
        (0.0012, "$0.0012"),
        (0.0025, "$0.0025"),
        (0.0001, "$0.0001"),
        (0.07, "$0.07"),
        (6.0, "$6.00"),
        (0.12345678, "$0.12345678"),
        # More than eight places: cut down, never rounded up.
        (0.123456789, "$0.12345678"),
    ],
)
def test_the_cap_is_printed_exactly_and_never_rounded_up(cap: float, shown: str) -> None:
    assert usd_over_cap(cap, 0.0001, cap)[2] == shown
    assert float(shown.lstrip("$")) <= cap


def test_random_refusals_always_add_up_past_the_exact_cap() -> None:
    rng = random.Random(16)
    for _ in range(5000):
        cap = round(rng.uniform(0, 2), rng.randint(2, 10))
        spent = rng.uniform(0, cap)
        added = cap - spent + rng.choice([1e-9, 1e-6, 1e-4, 0.01, rng.uniform(0, 1)])
        shown = [float(text.lstrip("$")) for text in usd_over_cap(spent, added, cap)]
        assert shown[2] <= cap + 1e-12, (spent, added, cap, shown)
        assert round(shown[0] + shown[1], 9) > round(shown[2], 9), (spent, added, cap, shown)


def test_one_amount_prints_the_same_however_it_was_added_up() -> None:
    assert usd(0.015) == usd(0.005 + 0.01) == "$0.02"
    assert usd(0.1 + 0.2) == usd(0.3) == "$0.30"
    assert usd(1.005) == "$1.01"
    assert usd(0.00025) == "$0.00025"


_DRAFT_AND_SEND = (Step("draft", prompt="Draft the note."), Step("send", prompt="Send it."))


def _uncapped(kind: str, store: str, run_id: str, **extra: Any) -> Any:
    """A run with no cap of its own; ``kind`` is function, client, or client run by an App."""
    extra.setdefault("steps", _DRAFT_AND_SEND)
    client = FakeLLM({"draft": "drafted", "send": "sent"}, call_cost=0.01)
    model = (lambda step: f"{step.step} done") if kind == "function" else client
    task = {"name": "note", "goal": "Send a note.", "store": store, "spend_cap": None}
    if kind == "app":
        return App(model=model, **task, **extra).run(run_id)
    return run(model=model, call_cost=0.01, run_id=run_id, **task, **extra)


@pytest.mark.parametrize("kind", ["function", "client", "app"])
def test_a_run_with_no_cap_of_its_own_finishes_and_is_charged(
    tmp_path: Path, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"uncapped-{kind}")
    result = _uncapped(kind, store, run_id)
    assert result.status == "done"
    assert result.charged_usd == pytest.approx(0.02)
    status = run_status(store, run_id)
    assert status.settled == 2 and status.spend_cap is None


@pytest.mark.parametrize("kind", ["function", "client"])
def test_the_account_cap_still_holds_a_run_with_no_cap(tmp_path: Path, kind: str) -> None:
    store = str(tmp_path / "account.sqlite")
    with pytest.raises(BudgetExceeded):
        _uncapped(kind, store, "r1", account_cap=0.015)
    # A client's call reserves its worst case before it is sent, so it may stop at the first.
    assert run_status(store, "r1").charged_usd <= 0.015


def test_the_tenant_cap_still_holds_a_client_run_with_no_cap(tmp_path: Path) -> None:
    store = str(tmp_path / "tenant.sqlite")
    one = {"steps": _DRAFT_AND_SEND[:1], "tenant_id": "tenant-a"}
    assert _uncapped("client", store, "r0", **one).status == "done"  # creates the store
    policy = Policy(spend_cap=1, tenant_caps={"tenant-a": 0.015})
    with pytest.raises(BudgetExceeded):
        _uncapped("client", store, "r1", policy=policy, **one)
    assert run_status(store, "r1").charged_usd == 0


def test_live_complete_inside_a_step_of_a_run_with_no_cap(tmp_path: Path) -> None:
    client = FakeLLM([ScriptedTurn("drafted")], call_cost=0.01)
    result = run(
        name="note",
        goal="Send a note.",
        steps=_DRAFT_AND_SEND[:1],
        store=str(tmp_path / "live.sqlite"),
        run_id="l1",
        model=lambda step: live_complete(f"{step.step}: {step.goal}", client=client),
        spend_cap=None,
    )
    assert result.status == "done"
    assert result.outputs["draft"] == {"text": "drafted"}


class _Live(FakeLLM):
    """Each reply costs $0.30 and is numbered; ``dies`` are the calls that end in that error."""

    def __init__(self, dies: dict[int, BaseException] | None = None) -> None:
        super().__init__([], call_cost=0.3)
        self.sent = 0
        self.dies = dies or {}

    async def complete(self, request: Any) -> Completion:
        self.sent += 1
        if self.sent in self.dies:
            raise self.dies[self.sent]
        return Completion(content=f"reply {self.sent}", priced_usd=0.3, price_measured=True)


@pytest.fixture
def elsewhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The store a ``live_complete`` outside a ``run()`` step is charged to."""

    path = tmp_path / "elsewhere.sqlite"
    monkeypatch.setenv("KEEL_LEDGER_PATH", str(path))
    return path


def _ask_in_tool(store: str, run_id: str, ask: Callable[[], object], **more: Any) -> Any:
    tool = Tool("ask", more.pop("fn", lambda: {"said": ask()}), reconcile=more.pop("found", None))
    step = Step("ask", tool="ask", system="web", access="write", retry=more.pop("retry", None))
    return run(
        name="ask",
        goal="g",
        steps=[step],
        tools=[tool],
        tool_allow="web",
        store=store,
        run_id=run_id,
        **more,
    )


def _charges(store: str, run_id: str) -> list[tuple[str, str, float]]:
    """Each row's key in the run, its status and its cost.

    A live call is named ``{step}:live:{hash of the question}:{n}``, given here without the hash.
    """

    with SpendLedger(store) as ledger:
        rows = ledger.rows(run_id)
    keys = [str(row.step_key).removeprefix(f"{run_id}:") for row in rows]
    keys = [re.sub(r":live:[0-9a-f]{12}:", ":live:", key) for key in keys]
    return [(key, row.status, row.cost_usd) for key, row in zip(keys, rows, strict=True)]


def _on_new_thread(ask: Callable[[], str]) -> str:
    """``ask`` on a thread that copies no context; its error is raised here."""

    told: Future[str] = Future()

    def work() -> None:
        try:
            told.set_result(ask())
        except BaseException as exc:
            told.set_exception(exc)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    return told.result()


def _in_pool(ask: Callable[[], str]) -> str:
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(ask).result()


@pytest.mark.parametrize(
    "way",
    [
        pytest.param(lambda ask: ask(), id="function"),
        pytest.param(_on_new_thread, id="thread"),
        pytest.param(_in_pool, id="pool"),
        pytest.param(lambda ask: asyncio.run(asyncio.to_thread(ask)), id="to-thread"),
        pytest.param(lambda ask: durable_tool(ask, name="inner")(), id="durable-tool"),
    ],
)
@pytest.mark.parametrize("found", [False, True], ids=["fn", "reconcile"])
def test_a_live_complete_in_a_tool_is_charged_to_the_run_and_held_to_its_cap(
    tmp_path: Path, backend: str, elsewhere: Path, way: Callable[..., str], found: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "live-tool")
    client = _Live()

    def ask() -> dict[str, str]:
        return {"said": way(lambda: live_complete("hi", client=client))}

    def start(cap: float) -> Any:
        more = {"found": ask, "fn": lambda: {"said": "not here"}} if found else {"fn": ask}
        return _ask_in_tool(store, run_id, ask, spend_cap=cap, **more)

    with pytest.raises(BudgetExceeded):
        start(0.2)
    assert client.sent == 0
    done = start(0.5)
    assert (done.status, done.outputs["ask"]) == ("done", {"said": "reply 1"})
    assert run_status(store, run_id).charged_usd == pytest.approx(0.3)
    assert [r for r in _charges(store, run_id) if r[1] == "settled"] == [
        ("ask:live:1", "settled", pytest.approx(0.3))
    ]
    assert not elsewhere.exists()


_FIRST_IMPORT = """
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from keel import FakeLLM, Step, Tool, durable_tool, run
from keel.errors import BudgetExceeded
from keel.llm.types import Completion

assert "keel.llm.factory" not in sys.modules
where, how, store, run_id = sys.argv[1:]
sent = []


class Live(FakeLLM):
    async def complete(self, request):
        sent.append(1)
        return Completion(content="reply", priced_usd=0.3, price_measured=True)


def load():
    import keel.llm.factory


def ask():
    from keel.llm.factory import live_complete

    live_complete("hi", client=Live([], call_cost=0.3))


def work():
    if where == "priced":
        durable_tool(load, name="look", cost=0.0)()
    elif where == "thread":
        # Its thread was started before anything wrapped ``threading``.
        loads = threading.Thread(target=load)
        loads.start()
        loads.join()
    else:
        load()
    for _ in range(3):
        if how == "pool":
            with ThreadPoolExecutor(1) as pool:
                pool.submit(ask).result()
        else:
            asks = threading.Thread(target=ask)
            asks.start()
            asks.join()
    return "done"


step = Step("ask", tool="ask", system="web")
threading.excepthook = lambda args: None
try:
    run(name="t", goal="g", steps=[step], tools=[Tool("ask", work)], tool_allow="web",
        store=store, run_id=run_id, spend_cap=0.5)
except BudgetExceeded:
    pass
print(len(sent))
"""


@pytest.mark.parametrize("how", ["pool", "thread"])
@pytest.mark.parametrize("where", ["function", "priced", "thread"])
def test_a_tool_that_is_the_first_to_import_live_complete_pays_for_its_threads(
    tmp_path: Path, backend: str, elsewhere: Path, where: str, how: str
) -> None:
    # The step was open before the import, when nothing had wrapped ``threading`` yet.
    store, run_id = store_case(tmp_path, backend, "live-first")
    done = subprocess.run(
        [sys.executable, "-c", _FIRST_IMPORT, where, how, store, run_id],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (done.returncode, done.stdout.strip()) == (0, "1"), done.stderr
    assert run_status(store, run_id).charged_usd == pytest.approx(0.3)
    assert not elsewhere.exists()


def test_a_tool_that_runs_again_calls_the_model_again_and_pays_for_each_call(
    tmp_path: Path, backend: str, elsewhere: Path
) -> None:
    # The function starts from its first line, so it may ask something else: a stored reply
    # would be the answer to another question.
    store, run_id = store_case(tmp_path, backend, "live-again")
    client = _Live()

    def ask() -> str:
        said = live_complete(f"try {client.sent}", client=client)
        if said == "reply 1":
            raise TimeoutError("not usable")
        return said

    more = {"retry": Retry(max_attempts=2, backoff=0), "found": lambda: None}
    done = _ask_in_tool(store, run_id, ask, spend_cap=1.0, **more)
    assert done.outputs["ask"] == {"said": "reply 2"}
    paid = pytest.approx(0.3)
    assert _charges(store, run_id) == [
        ("ask:live:1", "settled", paid),
        ("ask:live:2", "settled", paid),
    ]
    assert not elsewhere.exists()


def test_a_live_complete_a_dead_worker_left_in_a_tool_is_taken_over(
    tmp_path: Path, backend: str, elsewhere: Path
) -> None:
    store, run_id = store_case(tmp_path, backend, "live-dead")
    client = _Live(dies={2: KeyboardInterrupt()})

    def ask() -> str:
        return live_complete("one", client=client) + live_complete("two", client=client)

    with pytest.raises(KeyboardInterrupt):
        _ask_in_tool(store, run_id, ask, spend_cap=1.0)
    expire_spend(store, run_id)
    assert _ask_in_tool(store, run_id, ask, spend_cap=1.0).status == "done"
    # Two calls in each start, of which one had no answer: three charges, nothing reserved.
    assert client.sent == 4
    assert run_status(store, run_id).reserved == 0
    assert run_status(store, run_id).settled_usd == pytest.approx(0.9)
    assert not elsewhere.exists()


@pytest.mark.parametrize("way", [lambda ask: ask(), _on_new_thread], ids=["function", "thread"])
@pytest.mark.parametrize("threaded", [False, True], ids=["in-step", "in-thread"])
@pytest.mark.parametrize("notes", [False, True], ids=["estimate", "noted"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_priced_tool_in_a_tool_step_pays_for_its_live_complete_once(
    tmp_path: Path,
    backend: str,
    elsewhere: Path,
    is_async: bool,
    notes: bool,
    threaded: bool,
    way: Any,
) -> None:
    store, run_id = store_case(tmp_path, backend, "live-priced")
    client = _Live()

    def paid() -> str:
        said = way(lambda: live_complete("hi", client=client))
        if notes:
            note_tool_cost(0.3)
        return said

    async def apaid() -> str:
        return paid()

    def ask() -> str:
        if is_async:
            said = asyncio.run(durable_tool(apaid, name="paid", cost=0.3)())
        else:
            said = durable_tool(paid, name="paid", cost=0.3)()
        # Out of the priced tool, the run pays again.
        return said + live_complete("hi", client=client)

    def ask_on_a_thread() -> str:
        # The thread is the step's own, and it knows the step from its context as well.
        return _on_new_thread(partial(contextvars.copy_context().run, ask))

    ask_there = ask_on_a_thread if threaded else ask
    assert _ask_in_tool(store, run_id, ask_there, spend_cap=1.0).status == "done"
    assert _charges(store, run_id) == [
        ("ask:tool:paid:0", "settled", pytest.approx(0.3)),
        ("ask:live:1", "settled", pytest.approx(0.3)),
    ]
    assert [cost for _, _, cost in _charges(str(elsewhere), "live")] == [pytest.approx(0.3)]


_FOUR = tuple(Step(f"s{i}", prompt="Write.") for i in range(4))


@pytest.mark.parametrize("kind", ["function", "client"])
@pytest.mark.parametrize(
    ("held_by", "caps"),
    [
        pytest.param("spend_cap", {"spend_cap": None}, id="policy-spend-cap"),
        pytest.param("spend_cap", {"spend_cap": 1.0}, id="policy-spend-cap-under-its-own"),
        pytest.param(
            "account_cap", {"spend_cap": None, "account_cap": None}, id="policy-account-cap"
        ),
        pytest.param(
            "account_cap",
            {"spend_cap": None, "account_cap": 1.0},
            id="policy-account-cap-under-its-own",
        ),
        pytest.param(None, {"spend_cap": 0.3}, id="run-cap-below-the-policy"),
    ],
)
def test_the_policy_caps_hold_a_run_whatever_its_model(
    tmp_path: Path, backend: str, kind: str, held_by: str | None, caps: dict[str, float | None]
) -> None:
    # The policy caps ``held_by`` at $0.50 and the other at $100; with none, the run's own
    # $0.30 cap is below both.
    limits = {"spend_cap": 100.0, "account_cap": 100.0}
    if held_by:
        limits[held_by] = 0.5
    policy = Policy(**limits)  # type: ignore[arg-type]
    refusal, limit = (held_by, 0.5) if held_by else ("spend_cap", 0.3)
    # A store of its own, created: the account cap counts every run in it, and a run with a
    # policy does not create its store.
    if backend == "postgres":
        from postgres_dsn import require_postgres

        store, schema = require_postgres(), f"pc_{uuid.uuid4().hex[:10]}"
    else:
        store, schema = str(tmp_path / "caps.sqlite"), None
    Store(store, schema=schema, policy=None).close()
    model = (
        FakeLLM({step.name: "ok" for step in _FOUR}, call_cost=0.2)
        if kind == "client"
        else (lambda step: "ok")
    )
    with pytest.raises(BudgetExceeded, match=re.escape(f"{refusal} ${limit:.2f}")):
        run(
            name="t",
            goal="g",
            steps=_FOUR,
            store=store,
            schema=schema,
            run_id="r",
            model=model,
            call_cost=0.2,
            policy=policy,
            **caps,
        )
    # A function pays $0.20 a call, so it stops after the calls that fit; a client reserves an
    # estimate above its price before each call, so it may stop sooner, never later.
    settled = run_status(store, "r", schema=schema).settled_usd
    if kind == "function":
        assert settled == pytest.approx(0.2 * int(limit / 0.2))
    else:
        assert settled <= limit


def test_prices_match_the_providers_pages_read_on_2026_12_23() -> None:
    assert cost_usd(HAIKU, 1_000_000, 0) == pytest.approx(0.50)
    assert cost_usd(HAIKU, 10_000, 20_000) == pytest.approx((10_000 * 0.10 + 20_000 * 0.50) / 1e6)
    assert cost_usd(HAIKU, 100_001, 1_000) == pytest.approx((100_001 * 0.50 + 1_000 * 2.50) / 1e6)
    assert cost_usd(SONNET, 1_000_000, 1_000_000) == pytest.approx(12.0)
    assert cost_usd("claude-opus-5-5", 1_000_000, 0) == pytest.approx(4.0)
    # An unknown id pays the highest listed base rate, not zero.
    assert cost_usd("gpt-9-unheard-of", 1_000_000, 0) == pytest.approx(15.0)


def test_concurrent_callers_cannot_reserve_past_the_cap(tmp_path: Path) -> None:
    # Each thread opens its own connection, the way two processes would. The account cap fits
    # three calls of $1; a check outside the insert's transaction lets more than three land.
    path = tmp_path / "race.sqlite"
    SpendLedger(path).close()
    callers = 24

    def attempt(_index: int) -> str:
        with SpendLedger(path) as ledger:
            guard = SpendGuard(
                ledger, account_cap=3.0, spend_cap=100.0, max_output_tokens=2_000_000
            )
            try:
                guard.authorize(run_id="race", provider="anthropic", model=HAIKU, input_tokens=0)
            except BudgetExceeded:
                return "over"
            return "ok"

    with ThreadPoolExecutor(max_workers=callers) as pool:
        results = list(pool.map(attempt, range(callers)))
    assert (results.count("ok"), results.count("over")) == (3, callers - 3)
    with SpendLedger(path) as saved:
        assert saved.total() == pytest.approx(3.0)
        assert saved.total() <= 3.0


def test_a_cap_equal_to_the_sum_of_reservations_is_accepted(tmp_path: Path) -> None:
    # 0.1 + 0.07 + 0.04378 is 0.21378000000000003 in float and must not exceed 0.21378.
    with SpendLedger(tmp_path / "exact.sqlite") as ledger:
        for n, cost in enumerate((0.1, 0.07, 0.04378)):
            _reserve(ledger, cost, n, account_cap=1.0, spend_cap=0.21378, run_id="exact")
        cases = [(0.0, 1.5e-7), (0.01, 0.0100004), (math.nan, 0.01), (-math.inf, 0.01)]
        for n, (spend_cap, cost) in enumerate(cases):
            with pytest.raises(BudgetExceeded):
                _reserve(ledger, cost, n, account_cap=1.0, spend_cap=spend_cap, run_id=f"o{n}")


def test_a_spend_cap_trips_while_the_account_still_has_room(tmp_path: Path) -> None:
    with SpendLedger(tmp_path / "run.sqlite") as ledger:
        guard = SpendGuard(ledger, account_cap=150, spend_cap=0.0000001, max_output_tokens=1000)
        with pytest.raises(BudgetExceeded, match="the spend cap"):
            guard.authorize(run_id="one-run", provider="anthropic", model=HAIKU, input_tokens=10)
        assert guard.ledger.total() == 0.0


_NET = {"KEEL_ALLOW_NETWORK": "1"}


@pytest.mark.parametrize(
    ("env", "opted"),
    [
        ({}, False),
        ({"ANTHROPIC_API_KEY": "sk"}, False),
        ({"ANTHROPIC_API_KEY": "sk", **_NET}, True),
        ({"OPENAI_API_KEY": "sk", **_NET}, True),
        ({"KEEL_PROVIDER": "openai", "KEEL_API_KEY": "sk-ant", **_NET}, False),
        (
            {"KEEL_PROVIDER": "openai", "OPENAI_API_KEY": "sk", "KEEL_API_KEY": "sk-ant", **_NET},
            True,
        ),
    ],
)
def test_the_smoke_skip_rule(env: dict[str, str], opted: bool) -> None:
    assert opted_in(env) is opted


TINY = 0.000001


def _task(cap: float, clients: list[FakeMessages], *, swallow: bool = False) -> Callable:
    def research(call: Any) -> str | None:
        client = FakeMessages([ScriptedTurn(content="a summary")])
        clients.append(client)
        try:
            with wrap_messages(
                client, store=call.store, run_id=call.run_id, spend_cap=cap, task="research"
            ) as wrapped:
                reply = wrapped.messages.create(
                    model="claude-haiku-5-5",
                    max_tokens=50,
                    messages=[{"role": "user", "content": "research"}],
                )
        except BudgetExceeded:
            if swallow:
                return None
            raise
        return str(reply.content[0].text)

    return research


def _wrapped_run_over_its_cap(tmp_path: Path) -> str:
    store = str(tmp_path / "s.sqlite")
    clients: list[FakeMessages] = []
    with pytest.raises(BudgetExceeded):
        start_run({"research": _task(TINY, clients)}, "research", "c1", store=store)
    status = run_status(store, "c1")
    assert status.status == "failed" and status.stopped_by_cap
    assert sum(len(c.calls) for c in clients) == 0
    return store


@pytest.mark.parametrize("swallow", [False, True], ids=["raises", "catches-the-refusal"])
def test_tick_skips_a_wrapped_run_still_over_its_cap_and_exits_zero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    swallow: bool,
) -> None:
    store = _wrapped_run_over_its_cap(tmp_path)
    clients: list[FakeMessages] = []
    tasks = {"research": _task(TINY, clients, swallow=swallow)}
    for _ in range(3):
        ticked = tick(tasks, store)
        assert [(t.run_id, t.outcome) for t in ticked] == [("c1", "skipped")]
        assert "still stopped by a spend cap" in ticked[0].detail
    assert sum(len(c.calls) for c in clients) == 0
    assert run_status(store, "c1").status == "failed"

    # The CLI: one line that says why, and exit 0, so cron is not failing every minute.
    module = tmp_path / "capped_tasks.py"
    module.write_text(
        "from tests.money.test_spend_caps import TINY, _task\n"
        "TASKS = {'research': _task(TINY, [])}\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    capsys.readouterr()
    assert runs_main(["tick", "--store", store, "--app", "capped_tasks:TASKS"]) == 0
    out = capsys.readouterr().out
    assert "c1 research skipped" in out and "still stopped by a spend cap" in out

    # A larger cap continues the run, and tick says so.
    clients.clear()
    ticked = tick({"research": _task(1.0, clients)}, store)
    assert [(t.run_id, t.outcome) for t in ticked] == [("c1", "done")]
    assert "raised from" in ticked[0].detail and "$1.00" in ticked[0].detail
    assert sum(len(c.calls) for c in clients) == 1
    assert run_status(store, "c1").status == "done"


def test_the_table_lists_its_ids_and_one_env_price_alone_does_not_count() -> None:
    ids = priced_models()
    assert "claude-haiku-5-5" in ids and "gpt-5-mini" in ids
    assert list(ids) == sorted(ids)
    assert known_model("claude-haiku-5-5-20261001")
    assert not known_model("test")
    assert not known_model("")
    with pytest.raises(UnknownPrice):
        require_price("x", "Pass rates=.", env={"KEEL_PRICE_IN_PER_MTOK": "1"})
    require_price(
        "x", "Pass rates=.", env={"KEEL_PRICE_IN_PER_MTOK": "1", "KEEL_PRICE_OUT_PER_MTOK": "2"}
    )


def test_the_wrappers_refuse_an_unknown_model_before_the_call(tmp_path: Path) -> None:
    fake = FakeMessages([ScriptedTurn(content="hi")])
    with wrap_messages(fake, store=tmp_path / "s.sqlite", spend_cap=1.0, run_id="r") as client:
        with pytest.raises(UnknownPrice) as refused:
            client.messages.create(model="my-own-model", max_tokens=10, messages=USER)
    said = str(refused.value)
    assert "'my-own-model'" in said
    assert "rates=" in said and "wrap_messages" in said
    assert "claude-haiku-5-5" in said and "priced_models()" in said
    assert fake.calls == []

    chat = FakeOpenAI([ScriptedTurn(content="hi")], model="llama-local")
    with wrap_openai(
        chat, store=tmp_path / "o.sqlite", spend_cap=1.0, run_id="r", model="llama-local"
    ) as client:
        with pytest.raises(UnknownPrice, match="rates="):
            client.chat.completions.create(messages=USER)
        with pytest.raises(UnknownPrice, match="rates="):
            client.responses.create(input="hi")
    assert chat.calls == []


def test_rates_or_the_env_pair_price_an_unknown_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMessages([ScriptedTurn(content="hi")])
    with wrap_messages(
        fake, store=tmp_path / "m.sqlite", spend_cap=1.0, run_id="r", rates=(1.0, 2.0)
    ) as client:
        reply = client.messages.create(model="my-own-model", max_tokens=10, messages=USER)
    assert reply.content[0].text == "hi"
    assert len(fake.calls) == 1
    # A turn stored while a price was set replays after the price is gone: nothing is billed.
    replay = FakeMessages([])
    with wrap_messages(replay, store=tmp_path / "m.sqlite", spend_cap=1.0, run_id="r") as client:
        again = client.messages.create(model="my-own-model", max_tokens=10, messages=USER)
    assert again.content[0].text == "hi"
    assert replay.calls == []

    monkeypatch.setenv("KEEL_PRICE_IN_PER_MTOK", "1")
    monkeypatch.setenv("KEEL_PRICE_OUT_PER_MTOK", "2")
    chat = FakeOpenAI([ScriptedTurn(content="hi")])
    with wrap_openai(chat, store=tmp_path / "o.sqlite", spend_cap=1.0, run_id="r") as client:
        client.chat.completions.create(model="llama-local", messages=USER)
    assert len(chat.calls) == 1


def test_pydantic_ai_refuses_a_model_name_with_no_price(tmp_path: Path) -> None:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.models.test import TestModel

    from keel.integrations.pydantic_ai import guarded_model

    def guarded(**priced: str) -> Any:
        return guarded_model(
            TestModel(), store=tmp_path / "s.sqlite", run_id="r", spend_cap=1.0, **priced
        )

    with pytest.raises(UnknownPrice) as refused:
        guarded()
    said = str(refused.value)
    assert "priced_as=" in said and "'test'" in said and "claude-haiku-5-5" in said
    with pytest.raises(UnknownPrice, match="priced_as="):
        guarded(priced_as="not-a-model")
    guarded(priced_as="claude-haiku-5-5").close()


def test_langgraph_refuses_a_model_name_with_no_price(tmp_path: Path) -> None:
    pytest.importorskip("langgraph")
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from keel.integrations.langgraph import guarded_model

    with pytest.raises(UnknownPrice, match="priced_as="):
        guarded_model(
            FakeListChatModel(responses=["hi"]),
            store=tmp_path / "s.sqlite",
            run_id="r",
            spend_cap=1.0,
            priced_as="not-a-model",
        )


def test_openai_agents_refuses_a_model_name_with_no_price(tmp_path: Path) -> None:
    pytest.importorskip("agents")
    from keel.integrations.openai_agents import guarded_model

    inner = type("Inner", (), {"model": "not-a-model"})()
    with pytest.raises(UnknownPrice, match="priced_as="):
        guarded_model(inner, store=tmp_path / "s.sqlite", run_id="r", spend_cap=1.0)


def _chat_loop(client: Any) -> str:
    messages: list[object] = list(USER)
    while True:
        message = (
            client.chat.completions.create(model="gpt-5-mini", messages=messages).choices[0].message
        )
        if not message.tool_calls:
            return str(message.content)
        calls = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in message.tool_calls
        ]
        messages.append({"role": "assistant", "content": None, "tool_calls": calls})
        messages.append({"role": "tool", "tool_call_id": "call_1", "content": "ok"})


def test_fake_openai_plays_a_tool_loop_offline(tmp_path: Path) -> None:
    turns = [
        ScriptedTurn(tool_calls=(ToolCall("call_1", "look", '{"q": "x"}'),)),
        ScriptedTurn(content="done"),
    ]
    store = tmp_path / "s.sqlite"
    fake = FakeOpenAI(turns)
    with wrap_openai(fake, store=store, spend_cap=1.0, run_id="chat") as client:
        assert _chat_loop(client) == "done"
    assert len(fake.calls) == 2
    again = FakeOpenAI(turns)
    with wrap_openai(again, store=store, spend_cap=1.0, run_id="chat") as client:
        assert _chat_loop(client) == "done"
    assert again.calls == []

    fake = FakeOpenAI(turns)
    with wrap_openai(fake, store=store, spend_cap=1.0, run_id="resp") as client:
        first = client.responses.create(model="gpt-5-mini", input="hi")
        assert first.output[0].type == "function_call" and first.output[0].name == "look"
        second = client.responses.create(
            model="gpt-5-mini",
            previous_response_id=first.id,
            input=[{"type": "function_call_output", "call_id": "call_1", "output": "ok"}],
        )
    assert second.output[0].content[0].text == "done"
    assert [call.get("previous_response_id") for call in fake.calls] == [None, first.id]
