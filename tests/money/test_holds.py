"""A spend hold is leased, renewed while its call runs, and released or reclaimed once."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import gc
import json
import logging
import math
import os
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
import uuid
import warnings
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.chaos_run import expire_leases
from tests.left_by_0_1 import outcome_alone, store_reply
from tests.race import Killed
from tests.support import (
    FakeClock,
    empty_store,
    expire_spend,
    hold_deadline,
    outlive_lease,
    reserve_hold,
    store_case,
    wait_until,
)

from keel import (
    App,
    Cap,
    FakeMessages,
    Retry,
    RunSuspended,
    Step,
    approve,
    durable_tool,
    note_tool_cost,
    pending_approvals,
    run_status,
    signal,
    wait_for,
    wait_for_approval,
    wrap_messages,
)
from keel._clock import with_retry_clock
from keel.errors import BudgetExceeded, HoldLost, WaitTimedOut
from keel.llm.factory import live_complete
from keel.llm.types import Completion
from keel.ops.cli import main as runs_main
from keel.ops.health import check_health
from keel.ops.holds import release_stuck_hold, stuck_holds
from keel.ops.overview import scan
from keel.runtime import tool_hold
from keel.runtime.control import WRAPPED_CAP, record_cap
from keel.serve.page import render_overview
from keel.spend import hold_beat
from keel.spend import ledger as ledger_mod
from keel.spend.caps import window_since
from keel.spend.guard import SpendGuard
from keel.spend.hold_beat import HoldBeat, HoldBeats
from keel.spend.ledger import INSIDE, SpendLedger
from keel.store import renewal
from keel.store.db import Store
from keel.store.idempotency import Idempotency, renew_until, renewing
from keel.store.readonly import open_readonly
from keel.testing import fake_clock

NOON = datetime(2027, 3, 1, 12, 0, tzinfo=UTC)
LATE = datetime(2027, 3, 1, 23, 30, tzinfo=UTC)
DAILY = Cap(1.0, per="day")
LEASE = 1.5
_COST = 0.25


def _reserve(
    ledger: SpendLedger,
    cap: object,
    amount: float,
    run_id: str = "r",
    *,
    spend_cap: float = 100.0,
    **extra: Any,
) -> int:
    """A reservation with no step and no lease unless ``extra`` gives them."""
    extra.setdefault("provider", "anthropic")
    extra.setdefault("model", "m")
    return ledger.reserve_within(
        account_cap=cap,  # type: ignore[arg-type]
        spend_cap=spend_cap,
        run_id=run_id,
        input_tokens=1,
        output_tokens=1,
        cost_usd=amount,
        **extra,
    )


def _hold(ledger: SpendLedger, step: str = "r:a", lease: float = LEASE) -> int:
    return reserve_hold(
        ledger, run_id="r", model="m", step_key=step, owner_token="owner", lease_seconds=lease
    )


@contextmanager
def _running(*targets: Callable[[], object]) -> Iterator[None]:
    threads = [threading.Thread(target=target, daemon=True) for target in targets]
    for thread in threads:
        thread.start()
    try:
        yield
    finally:
        for thread in threads:
            thread.join(15)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_renews_its_own_holds_on_a_thread_of_its_own() -> None:
    # The parent's beat thread is running when it forks. The child's beat starts its own thread
    # for its first hold, and renews that hold alone. The alarm ends a child never renewed.
    script = """
        import os, signal, threading, time
        from keel.spend.hold_beat import HoldBeats

        renewed = []

        def renew(pairs, lease):
            renewed.append((os.getpid(), sorted(token for _row, token in pairs)))
            return set(pairs)

        beats = HoldBeats(renew)
        beats.at(0.06).add(1, "parent")
        while not renewed:
            time.sleep(0.005)
        pid = os.fork()
        if pid == 0:
            signal.signal(signal.SIGALRM, lambda *_: os._exit(3))
            signal.alarm(20)
            beats.at(0.06).add(2, "child")
            mine = lambda: [tokens for who, tokens in renewed if who == os.getpid()]
            while len(mine()) < 2:
                time.sleep(0.005)
            print("child renewed", mine()[:2], flush=True)
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        print("child exit", os.waitstatus_to_exitcode(status), flush=True)
        """
    done = subprocess.run(
        [sys.executable, "-W", "ignore::DeprecationWarning", "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.stdout.split("\n") == [
        "child renewed [['child'], ['child']]",
        "child exit 0",
        "",
    ], done.stderr


def _renewal_threads(before: set[threading.Thread]) -> int:
    return sum(
        thread.name == "keel-hold-renewal" and thread not in before
        for thread in threading.enumerate()
    )


class _Watched(threading.Condition):
    """A beat's condition that counts each time its thread starts to wait for the next beat."""

    def __init__(self, entered: threading.Semaphore) -> None:
        super().__init__()
        self.entered = entered

    def wait(self, timeout: float | None = None) -> bool:
        self.entered.release()
        return super().wait(timeout)


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> threading.Semaphore:
    """Released each time a beat thread starts to wait, so a test removes a hold only then."""
    entered = threading.Semaphore(0)
    real_init = HoldBeat.__init__

    def init(self: HoldBeat, *args: Any, **kwargs: Any) -> None:
        real_init(self, *args, **kwargs)
        self._cond = _Watched(entered)

    monkeypatch.setattr(HoldBeat, "__init__", init)
    return entered


def test_removing_the_last_hold_ends_the_thread_at_once(waits: threading.Semaphore) -> None:
    # A 300-second lease beats every 100 seconds: a thread that slept out its interval would
    # outlive the join's guard by far.
    beat = HoldBeats(lambda pairs, lease: set(pairs)).at(300.0)
    hold = beat.add(1, "only")
    thread = beat._thread
    assert thread is not None
    assert waits.acquire(timeout=30)
    beat.remove(hold)
    thread.join(30)
    assert not thread.is_alive()


def test_sequential_tool_calls_leave_no_renewal_thread_behind(
    tmp_path: Path, waits: threading.Semaphore
) -> None:
    alive_after_each: list[int] = []
    before = set(threading.enumerate())

    def work(i: int) -> int:
        # Return once this call's beat thread waits for its first beat.
        assert waits.acquire(timeout=30)
        return i

    tool = durable_tool(work, store=str(tmp_path / "linger.sqlite"), run_id="run", name="work")
    for i in range(40):
        assert tool(i) == i
        alive_after_each.append(_renewal_threads(before))
    # Each call opened a ledger and a beat thread of its own; none sleeps out its interval.
    assert max(alive_after_each) <= 1
    assert _renewal_threads(before) == 0


def test_closing_a_ledger_stops_its_beats(tmp_path: Path) -> None:
    ledger = SpendLedger(str(tmp_path / "close.sqlite"), policy=None)
    row = reserve_hold(
        ledger, run_id="run", model="tool", step_key="run:0", owner_token="t0", lease_seconds=300.0
    )
    with ledger.holding(row, "t0", 300.0):
        thread = ledger._beats.at(300.0)._thread
        assert thread is not None
        ledger.close()
        assert not thread.is_alive()


class _Counted:
    """A renew function that renews every pair and records the tokens of each beat."""

    def __init__(self) -> None:
        self.beats: list[list[str]] = []
        self.renewed = threading.Semaphore(0)

    def __call__(self, pairs: list[tuple[int, str]], lease: float) -> set[tuple[int, str]]:
        self.beats.append(sorted(token for _row, token in pairs))
        self.renewed.release()
        return set(pairs)


def test_a_thread_that_failed_to_start_is_started_by_the_next_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_start = threading.Thread.start
    refused: list[str] = []

    def start(self: threading.Thread) -> None:
        if self.name == "keel-hold-renewal" and not refused:
            refused.append(self.name)
            raise RuntimeError("can't start new thread")
        real_start(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    renew = _Counted()
    beat = HoldBeats(renew).at(0.06)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        beat.add(1, "first")
    # The failed add kept neither its hold nor the thread that never ran.
    assert beat._holds == [] and beat._thread is None
    second = beat.add(2, "second")
    assert renew.renewed.acquire(timeout=30)
    beat.remove(second)
    assert renew.beats[0] == ["second"]


def test_a_thread_that_died_is_started_again_by_the_next_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    died = threading.Event()
    real_next = hold_beat.next_renewal

    def next_renewal(held_until: float, interval: float) -> float:
        if not died.is_set():
            died.set()
            raise ValueError("beat bug")
        return real_next(held_until, interval)

    thread_errors: list[type[BaseException] | None] = []
    monkeypatch.setattr(threading, "excepthook", lambda args: thread_errors.append(args.exc_type))
    monkeypatch.setattr(hold_beat, "next_renewal", next_renewal)
    renew = _Counted()
    beat = HoldBeats(renew).at(0.06)
    first = beat.add(1, "first")
    thread = beat._thread
    assert thread is not None
    thread.join(30)
    assert thread_errors == [ValueError]
    assert beat._thread is None
    # The next hold starts a thread, which renews the hold the dead thread left as well.
    second = beat.add(2, "second")
    assert renew.renewed.acquire(timeout=30)
    beat.remove(first)
    beat.remove(second)
    assert renew.beats[0] == ["first", "second"]


def test_a_hold_keeps_its_lease_while_a_reserve_holds_the_ledger_lock_past_it(
    tmp_path: Path, clock: FakeClock
) -> None:
    path = tmp_path / "spend.sqlite"
    ledger = SpendLedger(path)
    row = _hold(ledger)
    real_execute = ledger._conn.execute
    slowed, go_on = threading.Event(), threading.Event()

    def slow_execute(sql: str, *args: Any, **kwargs: Any) -> Any:
        if threading.current_thread().name == "other-call" and not slowed.is_set():
            slowed.set()
            assert go_on.wait(60)
        return real_execute(sql, *args, **kwargs)

    ledger._conn.execute = slow_execute  # type: ignore[method-assign]

    def other_call() -> None:
        threading.current_thread().name = "other-call"
        _hold(ledger, "r:b")

    # Only a renewal moves the stored deadline, and the clock passes the first one.
    clock.freeze()
    with ledger.holding(row, "owner", LEASE) as lost, _running(other_call):
        try:
            assert slowed.wait(30)
            outlive_lease(clock, LEASE, lambda: hold_deadline(str(path), "r"))
            # The peer finds the lease live, so the owner still holds the row and settles it.
            with SpendLedger(path) as other:
                assert other.claim(row, "r:a", "peer", LEASE) is False
        finally:
            go_on.set()
        assert not lost.is_set()
    ledger.settle(row, input_tokens=0, output_tokens=0, cost_usd=0.0, owner_token="owner")
    ledger.close()


def test_renew_hold_waits_for_the_write_lock_no_longer_than_its_lease(tmp_path: Path) -> None:
    path = tmp_path / "spend.sqlite"
    ledger = SpendLedger(path)
    row = _hold(ledger, lease=30)
    other = sqlite3.connect(path, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    try:
        began = time.monotonic()
        # Not an error: a caller checking its hold after a paid call bills it as lost.
        assert ledger.renew_hold(row, "owner", 0.5) is False
        waited = time.monotonic() - began
    finally:
        other.execute("ROLLBACK")
        other.close()
    # Bounded by the 0.5-second lease it writes, less the margin; the flat wait is 5 seconds.
    assert waited < 4.5
    ledger.close()


@contextmanager
def _write_lock_held(
    path: Path, seconds: float, let_go: threading.Event | None = None
) -> Iterator[list[datetime]]:
    """Hold the file's write lock from another connection for ``seconds`` from entry, or until
    ``let_go``. Yields a list that gets the time just before the lock was free."""
    taken, freed = threading.Event(), []
    wait = (let_go or threading.Event()).wait

    def hold() -> None:
        conn = sqlite3.connect(path, isolation_level=None)
        conn.execute("BEGIN IMMEDIATE")
        taken.set()
        wait(seconds)
        freed.append(datetime.now(UTC))
        conn.execute("COMMIT")
        conn.close()

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert taken.wait(30)
    try:
        yield freed
    finally:
        thread.join(30)


@contextmanager
def _idempotency(path: Path) -> Iterator[Idempotency]:
    store = Store(path, migrate="create", policy=None)
    try:
        yield Idempotency(store)
    finally:
        store.close()


def test_sqlite_database_is_locked_counts_as_a_busy_lock() -> None:
    assert renewal.lock_busy(sqlite3.OperationalError("database is locked"))
    assert not renewal.lock_busy(sqlite3.OperationalError("no such table: spend"))
    assert not renewal.lock_busy(ValueError("database is locked"))


def test_a_renewal_write_waits_for_the_sqlite_lock_no_longer_than_its_bound(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bound.sqlite"
    with _idempotency(path) as idem:
        claim = idem.claim("k", timedelta(seconds=30))
        tried = threading.Event()
        with _write_lock_held(path, 30, tried):
            began = time.monotonic()
            with pytest.raises(sqlite3.OperationalError) as caught:
                with renewal.lock_wait_until(time.monotonic() + 0.3):
                    idem.renew("k", claim.token, timedelta(seconds=30))
            waited = time.monotonic() - began
            tried.set()
        # The flat busy timeout is 5 seconds; the renewal's bound is 0.3.
        assert waited < 4.5
        assert renewal.lock_busy(caught.value)
        # The connection's own busy timeout is back for every other write.
        assert idem.store.fetchone("PRAGMA busy_timeout")[0] == 5000


def test_a_renewal_that_finds_the_sqlite_lock_busy_asks_again_while_its_lease_lasts(
    tmp_path: Path,
) -> None:
    path = tmp_path / "again.sqlite"
    calls: list[tuple[float, float]] = []
    tried = threading.Event()
    with _idempotency(path) as idem:
        claim = idem.claim("k", timedelta(seconds=30))
        held_until = time.monotonic() + 30

        def renew() -> bool:
            began = time.monotonic()
            try:
                return idem.renew("k", claim.token, timedelta(seconds=1.0))
            finally:
                calls.append((began, time.monotonic()))
                tried.set()

        # The lock is held until the first try gave up.
        with _write_lock_held(path, 30, tried):
            kept, _written = renewal.renew_within(renew, 1.0, held_until)
    assert kept is True
    # The first try gave up at its bound (0.9 s, where the flat wait is 5) and a later one got
    # the lock once it was free.
    assert len(calls) >= 2
    first_began, first_ended = calls[0]
    assert first_ended - first_began < 4.5


def test_a_claim_that_waited_for_the_lock_counts_its_lease_from_when_it_got_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "claim.sqlite"
    with _idempotency(path) as idem:
        with _write_lock_held(path, 1.0) as freed:
            claim = idem.claim("k", timedelta(seconds=2))
        assert claim.owner
        conn = sqlite3.connect(path)
        try:
            names = [
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            ]
            table = next(name for name in names if name.endswith("idempotency"))
            sql = f"SELECT lease_expires_at FROM {table} WHERE key = ?"
            expires = datetime.fromisoformat(conn.execute(sql, ("k",)).fetchone()[0])
        finally:
            conn.close()
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=UTC)
    # Counted from before the wait, the lease would end about a second earlier than this.
    assert expires >= freed[0] + timedelta(seconds=2)


def test_a_resumed_priced_tool_row_is_checked_against_the_cap(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    record_cap(store, "r1", 1.0)
    # Worker 1: tool "a" reserves 0.6, then the process dies inside its function.
    with SpendLedger(store) as led:
        dead = {"step_key": "r1:tool:a:0", "owner_token": "dead", "lease_seconds": 30}
        _reserve(led, math.inf, 0.6, "r1", spend_cap=1.0, provider="tool", model="a", **dead)
    expire_spend(store, "r1")  # lease runs out; row stops counting
    # Another worker spends 0.6 on tool "b": it fits, as the expired row is no longer counted.
    calls: list[str] = []

    def tool(name: str, run_id: str = "r1", at: str = store) -> Callable[[], Any]:
        def work() -> str:
            calls.append(name)
            return name

        return durable_tool(work, store=at, run_id=run_id, name=name, cost=0.6)

    assert tool("b")() == "b"
    # Resume of tool "a": claiming its expired row would put the run over the cap.
    with pytest.raises(BudgetExceeded):
        tool("a")()
    assert calls == ["b"]
    with SpendLedger(store) as led:
        assert sum(r.cost_usd for r in led.rows("r1") if r.status == "settled") == pytest.approx(
            0.6
        )
    # A fresh reservation of that size, in a store of its own, is refused the same way.
    fresh = str(tmp_path / "fresh.sqlite")
    record_cap(fresh, "r2", 1.0)
    tool("b", "r2", fresh)()
    with pytest.raises(BudgetExceeded):
        tool("a", "r2", fresh)()


def test_a_negative_call_cost_is_refused(tmp_path: Path) -> None:
    store = str(tmp_path / "n.sqlite")
    for bad in (-5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="call_cost"):
            App(
                name="neg",
                goal="g",
                steps=(Step("one"),),
                spend_cap=10.0,
                tools=(),
                store=store,
                model=lambda step: "x",
                call_cost=bad,
            )
    with pytest.raises(ValueError, match="call_cost"):
        App(name="neg", goal="g", steps=(Step("one"),), tools=(), store=store, call_cost="1")


class _Kill(BaseException):
    pass


@pytest.mark.asyncio
async def test_a_wrapped_model_call_resumed_past_the_cap_is_refused(tmp_path: Path) -> None:
    from keel import wrap
    from keel.llm.types import CompletionRequest, Message
    from keel.spend.guard import estimate_input_tokens
    from keel.spend.pricing import cost_usd
    from keel.wrappers.middleware import _max_output, _reserved_output

    class _Model:
        provider = "openai"
        model = "gpt-5-mini"

        def __init__(self) -> None:
            self.calls = []
            self.big = (0, 0)

        async def complete(self, request):
            self.calls.append(request.step)
            if request.step == "plan" and self.calls.count("plan") == 1:
                raise _Kill("worker died")
            return Completion(content="ok", input_tokens=self.big[0], output_tokens=self.big[1])

    def req(step):
        return CompletionRequest(messages=[Message(role="user", content="hi")], step=step)

    model = _Model()
    est_in = estimate_input_tokens(req("plan"))
    est_out = _reserved_output(req("plan"), _max_output(model))
    e = cost_usd("gpt-5-mini", est_in, est_out)
    model.big = (est_in, est_out)
    cap = 1.5 * e
    with wrap(
        model, spend_cap=cap, store=tmp_path / "w.sqlite", run_id="job", lease_seconds=30
    ) as wrapped:
        with pytest.raises(_Kill):
            await wrapped.complete(req("plan"))
        wrapped.guard.ledger._conn.execute(
            "UPDATE spend SET lease_expires_at = '0' WHERE status='reserved'"
        )
        await wrapped.complete(req("draft"))  # fits: expired plan row not counted; settles e
        with pytest.raises(BudgetExceeded):
            await wrapped.complete(req("plan"))  # the resume no longer fits
        settled = sum(x.cost_usd for x in wrapped.guard.ledger.rows("job") if x.status == "settled")
        assert model.calls == ["plan", "draft"]
        assert settled == pytest.approx(e)
        assert settled <= cap


class _NoWait:
    def time(self) -> float:
        return 0.0

    def sleep(self, seconds: float) -> None:
        return None


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_retry_loop_keeps_a_settled_charge(
    tmp_path: Path, backend: str, asynchronous: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A worker of Keel 0.1 that lost its row stores its checkpoint all the same, then dies. The
    # attempt that holds the row replays the checkpoint and settles the row once, as its charge.
    store, run_id = store_case(tmp_path, backend, "f3")
    record_cap(store, run_id, 1.0)

    def dies() -> None:
        raise Killed

    outcome_alone(monkeypatch, dies)
    encoding, go, p_done = threading.Event(), threading.Event(), threading.Event()
    retry = with_retry_clock(Retry(max_attempts=3, backoff=0), _NoWait())

    def slow_encode(value):
        encoding.set()  # P passed its last renew and is about to save
        go.wait(5)
        return value

    common = {"store": store, "run_id": run_id, "name": "t", "cost": 0.25, "retry": retry}
    tool_p = durable_tool(lambda x: "v", encode=slow_encode, **common)

    def run_p():
        try:
            tool_p("x")
        except BaseException:  # noqa: BLE001
            pass
        finally:
            p_done.set()

    th = threading.Thread(target=run_p)
    th.start()
    assert encoding.wait(5)
    expire_spend(store, run_id)  # P stalls past its lease

    def fn_a(x):
        go.set()  # let P save its checkpoint now
        assert p_done.wait(5)
        raise TimeoutError("retryable")

    async def fn_a_async(x):
        fn_a(x)

    tool_a = durable_tool(fn_a_async if asynchronous else fn_a, **common)
    # A replays P's checkpoint.
    assert (asyncio.run(tool_a("x")) if asynchronous else tool_a("x")) == "v"
    th.join(5)
    with SpendLedger(store) as led:
        assert [(r.status, r.cost_usd) for r in led.rows(run_id)] == [("settled", 0.25)]


@pytest.mark.parametrize(
    ("crash", "total"),
    [
        pytest.param("before_settle", 0.60, id="only-settles-a-reply-0.1-stored"),
        pytest.param("before_reply", 0.30, id="must-call-again-over-the-cap"),
    ],
)
def test_a_resume_is_refused_by_the_cap_only_if_it_must_call_again(
    tmp_path: Path, crash: str, total: float
) -> None:
    from tests.run_cases import _expire_lease, _priced

    from keel.runtime.model_step import RunCrash, _crash_at

    path = str(tmp_path / f"{crash}.sqlite")
    calls = {"n": 0}

    def app():
        return _priced(path, spend_cap=1.0, account_cap=0.5, call_cost=0.30, calls=calls)

    with pytest.raises(RunCrash), _crash_at(crash):
        app().run("run-a")
    if crash == "before_settle":
        store_reply(path, "run-a:write", "Email Dana")
    _expire_lease(path)
    app().run("run-b")
    paid = calls["n"]
    if crash == "before_settle":
        assert app().run("run-a").outputs["write"]["text"] == "Email Dana"
    else:
        with pytest.raises(BudgetExceeded, match="account spend"):
            app().run("run-a")
    assert calls["n"] == paid
    with SpendLedger(path) as led:
        assert led.total() == pytest.approx(total)


class _Call:
    """Stands for a call in flight: its loose hold is renewed while this object lives."""


def _age(store: str, row: int, hours: float) -> None:
    old = (datetime.now(UTC) - timedelta(hours=hours)).isoformat()
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute("UPDATE spend SET at = ? WHERE id = ?", (old, row))


def _renewed(store: str, row: int) -> bool:
    with open_readonly(store) as reader:
        found = reader.fetchone("SELECT at FROM spend WHERE id = ?", (row,))
    return datetime.fromisoformat(found["at"]) > datetime.now(UTC) - timedelta(minutes=1)


def _stuck(store: str) -> list[int]:
    with open_readonly(store) as reader:
        return [hold.id for hold in stuck_holds(reader)]


@pytest.fixture
def fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ledger_mod, "LOOSE_RENEW_SECONDS", 0.05)


def _guard(store: str, cap: float = 100.0) -> SpendGuard:
    return SpendGuard(SpendLedger(store), account_cap=cap, spend_cap=cap, max_output_tokens=10)


def test_a_leaked_authorize_is_a_stuck_hold_an_operator_can_release(tmp_path: Path, fast) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    guard = _guard(store)
    # The caller's own code fails before it calls settle or release.
    row = guard.authorize(
        run_id="r", provider="anthropic", model="claude-haiku-4-5", input_tokens=10
    )
    _age(store, row, 30)
    time.sleep(0.5)  # renewals would have run several times by now
    assert _stuck(store) == [row]
    release_stuck_hold(store, row, by="ops")
    guard.ledger.close()


def test_a_call_that_ends_without_settling_stops_being_renewed(tmp_path: Path, fast) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    with SpendLedger(store) as ledger:
        alive: _Call | None = _Call()
        row = _reserve(ledger, 100.0, 0.9, keep_alive=alive)
        _age(store, row, 2)
        wait_until(lambda: _renewed(store, row), timeout=10)  # renewed while the call lives
        alive = None  # the call ended by a path that neither settled nor released
        gc.collect()
        time.sleep(0.3)
        _age(store, row, 72)
        time.sleep(0.5)
        assert not _renewed(store, row)
        assert _stuck(store) == [row]
        # Counted by its own time again, not in every window as a live call is.
        with ledger._lock:
            assert ledger._sum(since=window_since(Cap(10.0, per="day"))) == 0.0


def test_a_hung_call_stops_being_renewed_after_the_limit(
    tmp_path: Path, fast, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ledger_mod, "LOOSE_MAX_SECONDS", 0.3)
    store = empty_store(tmp_path / "keel.sqlite")
    with SpendLedger(store) as ledger:
        alive = _Call()  # held for the whole test: the call is still running
        row = _reserve(ledger, 100.0, 0.9, keep_alive=alive)
        time.sleep(0.6)
        _age(store, row, 2)
        time.sleep(0.5)
        assert not _renewed(store, row)
        assert _stuck(store) == [row]
        release_stuck_hold(store, row, by="ops")
        assert alive is not None


def test_authorized_renews_while_the_block_runs_and_settles_an_unknown_outcome(
    tmp_path: Path, fast
) -> None:
    class Stop(BaseException):
        pass

    store = empty_store(tmp_path / "keel.sqlite")
    guard = _guard(store)
    with guard.authorized(
        run_id="r", provider="anthropic", model="claude-haiku-4-5", input_tokens=10
    ) as row:
        _age(store, row, 2)
        wait_until(lambda: _renewed(store, row), timeout=10)
        guard.settle(row, model="m", input_tokens=10, output_tokens=10)
    with pytest.raises(Stop):
        with guard.authorized(
            run_id="r", provider="anthropic", model="claude-haiku-4-5", input_tokens=10
        ) as gone:
            raise Stop
    statuses = {spent.id: spent.status for spent in guard.ledger.rows("r")}
    # The block raised after the call may have been sent: its estimate is billed, not dropped.
    assert statuses == {row: "settled", gone: "settled"}
    assert guard.ledger._loose_held == {}
    guard.ledger.close()


def test_another_ledgers_settle_is_counted_by_its_own_time(tmp_path: Path, fast) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    with SpendLedger(store) as a, SpendLedger(store) as b:
        alive = _Call()
        row = _reserve(a, DAILY, 0.9, keep_alive=alive)
        b.settle(row, input_tokens=1, output_tokens=1, cost_usd=0.9)
        _age(store, row, 72)
        with a._lock:
            assert a._sum(since=window_since(DAILY)) == 0.0
        # a's beat finds the row settled and stops renewing it.
        wait_until(lambda: a._loose_held[row].ended(), timeout=30)
        assert alive is not None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_keeps_none_of_the_parents_loose_holds(tmp_path: Path, fast) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    with SpendLedger(store) as ledger:
        alive = _Call()
        _reserve(ledger, 100.0, 0.5, keep_alive=alive)
        wait_until(lambda: ledger._loose._thread is not None)
        read, write = os.pipe()
        pid = os.fork()
        if pid == 0:  # pragma: no cover - the child
            ok = ledger._loose._thread is None and ledger._loose_held == {}
            ok = ok and ledger._loose._holds == []
            os.write(write, b"1" if ok else b"0")
            os._exit(0)
        os.close(write)
        said = os.read(read, 1)
        os.close(read)
        os.waitpid(pid, 0)
        assert said == b"1"
        assert ledger._loose_held  # the parent keeps its own
        assert alive is not None


def _rows(store: str) -> list[dict]:
    with open_readonly(store) as reader:
        found = reader.fetchall("SELECT id, status, cost_usd, late_billed FROM spend ORDER BY id")
    return [dict(row) for row in found]


def test_a_release_of_a_live_call_still_bills_it_and_keeps_the_cap(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "slow")
    cap = Cap(1.0)
    with fake_clock(NOON) as clock, SpendLedger(store) as ledger:
        row = _reserve(ledger, cap, 0.9, run_id)
        clock.advance(minutes=61)
        # Another process sees it as stuck (no renewal reached it in this fake hour).
        assert row in _stuck(store)
        release_stuck_hold(store, row, by="ops", note="looked stuck")
        assert _rows(store)[0]["status"] == "abandoned"
        assert ledger._sum() == pytest.approx(0.0)  # released: it frees the cap room
        # The call answers after all: the charge is recorded, late, and counts again.
        ledger.settle(row, input_tokens=1000, output_tokens=1000, cost_usd=0.9)
        assert ledger._sum() == pytest.approx(0.9)
        with pytest.raises(BudgetExceeded):
            _reserve(ledger, cap, 0.9, f"{run_id}-next")
    first = _rows(store)[0]
    assert first["status"] == "settled" and int(first["late_billed"]) == 1


def test_a_release_whose_call_failed_bills_nothing(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "failed")
    with fake_clock(NOON) as clock, SpendLedger(store) as ledger:
        row = _reserve(ledger, Cap(1.0), 0.9, run_id)
        clock.advance(minutes=61)
        release_stuck_hold(store, row, by="ops")
        ledger.release(row)  # the call failed: nothing to bill
        assert ledger._sum() == pytest.approx(0.0)


@pytest.mark.parametrize("mark", [None, INSIDE], ids=["turn", "inside-a-turn"])
def test_a_live_loose_call_is_renewed_so_it_is_never_stuck(
    tmp_path: Path, backend: str, mark: str | None
) -> None:
    store, run_id = store_case(tmp_path, backend, "renewed")
    with fake_clock(NOON) as clock, SpendLedger(store) as ledger:
        call = _Call()
        row = _reserve(ledger, Cap(10.0), 0.9, run_id, owner_token=mark, keep_alive=call)
        assert row in ledger._loose_held
        for _ in range(4):  # two hours, renewed every half hour
            clock.advance(minutes=30)
            assert ledger._renew_loose([(row, "")]) == {(row, "")}
            assert _stuck(store) == []
            with pytest.raises(ValueError, match="not a stuck hold"):
                release_stuck_hold(store, row, by="ops")
        ledger.settle(row, input_tokens=1, output_tokens=1, cost_usd=0.9)
        assert ledger._renew_loose([(row, "")]) == set()  # settled: nothing left to renew


def test_a_live_loose_call_counts_in_the_next_days_window(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "midnight")
    with fake_clock(LATE) as clock, SpendLedger(store) as ledger:
        call = _Call()  # the call in flight; it lives until the test settles it
        row = _reserve(ledger, DAILY, 0.9, run_id, keep_alive=call)
        clock.advance(minutes=61)  # 00:31 the next day; the call has not returned
        assert ledger._sum(since=window_since(DAILY)) == pytest.approx(0.9)
        with pytest.raises(BudgetExceeded):
            _reserve(ledger, DAILY, 0.9, f"{run_id}-other")
        # Another worker sees it too once the call's process renewed it.
        ledger._renew_loose([(row, "")])
        with SpendLedger(store) as other:
            assert other._sum(since=window_since(DAILY)) == pytest.approx(0.9)
            with pytest.raises(BudgetExceeded):
                _reserve(other, DAILY, 0.9, f"{run_id}-other")
        ledger.settle(row, input_tokens=1, output_tokens=1, cost_usd=0.9)
        assert ledger._sum(since=window_since(DAILY)) == pytest.approx(0.9)
        del call


def test_the_renewal_runs_by_itself_while_the_call_runs(tmp_path: Path, backend: str, fast) -> None:
    store, run_id = store_case(tmp_path, backend, "beat")
    with fake_clock(NOON) as clock:
        guard = _guard(store, 10.0)
        # ``authorized`` keeps the hold alive while its block runs; ``authorize`` does not.
        with guard.authorized(
            run_id=run_id, provider="anthropic", model="claude-haiku-4-5", input_tokens=10
        ) as row:
            clock.advance(minutes=61)
            wait_until(lambda: _stuck(store) == [], timeout=10)
            guard.settle(row, model="m", input_tokens=10, output_tokens=10)
        clock.advance(minutes=61)
        assert guard.ledger._loose_held == {}
        guard.ledger.close()


def test_a_zero_lease_step_hold_is_never_listed_or_released(tmp_path: Path, backend: str):
    store, run_id = store_case(tmp_path, backend, "zero")
    with fake_clock(NOON) as clock, SpendLedger(store) as ledger:
        zero = {"step_key": f"{run_id}:draft", "owner_token": "tok", "lease_seconds": 0}
        row = _reserve(ledger, Cap(10.0), 0.5, run_id, **zero)
        assert ledger.renew_hold(row, "tok", 0)  # the zero-lease beat clears the deadline
        clock.advance(minutes=61)
        assert _stuck(store) == []
        with pytest.raises(ValueError, match="not a stuck hold"):
            release_stuck_hold(store, row, by="ops")


def test_release_says_plainly_what_it_does(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "words")
    with fake_clock(NOON) as clock, SpendLedger(store) as ledger:
        row = _reserve(ledger, Cap(10.0), 0.9, run_id)
        ledger.stop_loose(row)  # its process died
        clock.advance(hours=2)
        with open_readonly(store) as reader:
            page = render_overview(scan(reader), [])
        assert "still recorded and counts again" in page
        assert runs_main(["release-hold", str(row), "--store", store, "--by", "ops"]) == 0
        said = capsys.readouterr().out
        assert "no longer counts toward any cap" in said
        assert "the charge is recorded and counts again" in said


class _Busy(Exception):
    sqlstate = "55P03"


class _Stop:
    """A stop event whose waits return at once; it stops after ``rounds`` timed waits."""

    def __init__(self, rounds: int) -> None:
        self.rounds = rounds
        self.waits: list[float] = []

    def wait(self, timeout: float) -> bool:
        self.waits.append(timeout)
        return sum(1 for wait in self.waits if wait > 0) > self.rounds

    def set(self) -> None:
        return None


def test_a_busy_lock_is_asked_for_again_at_once_while_the_lease_lasts() -> None:
    deadlines: list[float | None] = []
    answers: list[object] = [_Busy(), _Busy(), True]

    def renew() -> bool:
        deadlines.append(renewal.lock_deadline())
        answer = answers.pop(0) if answers else True
        if isinstance(answer, Exception):
            raise answer
        return bool(answer)

    stop, lost = _Stop(rounds=1), threading.Event()
    before = time.monotonic()
    renew_until(stop, renew, lost, 10.0, 30.0)
    assert not lost.is_set()
    # Two busy answers and the renewal, all in the first round, with no wait between.
    assert len(deadlines) == 3
    assert stop.waits[0] == 10.0
    assert len(stop.waits) == 2
    # Each try waits as long as the lease it writes, less the margin, and no longer.
    for deadline in deadlines:
        assert deadline is not None
        assert before + 27.0 <= deadline <= time.monotonic() + 27.0
    assert renewal.lock_deadline() is None


def test_a_busy_lock_after_the_lease_ran_out_counts_as_a_failure() -> None:
    calls: list[float] = []

    def renew() -> bool:
        calls.append(time.monotonic())
        raise _Busy()

    stop, lost = _Stop(rounds=5), threading.Event()
    # A lease so short it has run out by the first renewal: nothing is asked for again at once.
    renew_until(stop, renew, lost, 0.01, 0.000001)
    assert lost.is_set()
    assert len(calls) == 3
    assert all(wait == 0.01 for wait in stop.waits)


def test_a_renewal_that_waited_long_is_followed_by_another_at_once() -> None:
    lease, asked = 0.6, []

    def renew() -> bool:
        asked.append(None)
        if len(asked) == 1:
            time.sleep(lease * 0.9)  # the lock came free late: the lease has a tenth left
        return True

    stop, lost = _Stop(rounds=1), threading.Event()
    renew_until(stop, renew, lost, lease / 3, lease)
    assert not lost.is_set() and len(asked) >= 2
    # The second renewal did not wait an interval after the slow one.
    assert stop.waits[:2] == [lease / 3, 0.0]


def test_no_lease_keeps_the_flat_wait() -> None:
    seen: list[float | None] = []

    def renew() -> bool:
        seen.append(renewal.lock_deadline())
        return True

    renew_until(_Stop(rounds=1), renew, threading.Event(), 0.01)
    assert seen == [None]


def _hold_pg_lock(dsn: str, args: Any, start: float, until: float, locked: Any = None) -> None:
    """From another session, take the advisory lock ``args`` at ``start`` and hold it with an
    active statement, as a long migration does, until ``until`` (monotonic times)."""
    import psycopg

    with psycopg.connect(dsn, autocommit=True) as conn:
        time.sleep(max(0.0, start - time.monotonic()))
        conn.execute("BEGIN")
        conn.execute("SELECT pg_advisory_xact_lock(%s, %s)", args)
        if locked is not None:
            locked.set()
        conn.execute("SELECT pg_sleep(%s)", (max(0.0, until - time.monotonic()),))
        conn.execute("COMMIT")


def _drop_schema(dsn: str, schema: str) -> None:
    import psycopg

    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


def _postgres(monkeypatch: pytest.MonkeyPatch, lock_wait: str) -> str:
    pytest.importorskip("psycopg")
    from postgres_dsn import require_postgres

    monkeypatch.setenv("KEEL_PG_LOCK_WAIT_SECONDS", lock_wait)
    return require_postgres()


def test_a_healthy_holder_keeps_its_step_past_a_long_lock_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from keel.store.pgconn import write_lock_args

    dsn = _postgres(monkeypatch, "4")
    schema = f"renew_{uuid.uuid4().hex[:8]}"
    holder_store, peer_store = Store(dsn, policy=None, schema=schema), None
    try:
        peer_store = Store(dsn, policy=None, schema=schema)
        holder, peer = Idempotency(holder_store), Idempotency(peer_store)
        lease = timedelta(seconds=6)
        began = time.monotonic()
        claim = holder.claim("run:step", lease)
        assert claim.owner
        raised: list[BaseException] = []

        def renew() -> bool:
            try:
                return holder.renew("run:step", claim.token, lease)
            except BaseException as exc:
                raised.append(exc)
                raise

        locked = threading.Event()
        lock = (dsn, write_lock_args(schema), began + 0.5, began + 7.0, locked)
        with _running(lambda: _hold_pg_lock(*lock)), renewing(renew, 2.0, lease=6.0) as lost:
            assert locked.wait(5)
            time.sleep(max(0.0, began + 6.5 - time.monotonic()))
            taken = peer.claim("run:step", lease)
            time.sleep(3.0)
            assert not lost.is_set()
        assert (taken.owner, taken.took_over) == (False, False)
        assert raised == []
        assert holder.renew("run:step", claim.token, lease)
    finally:
        holder_store.close()
        if peer_store is not None:
            peer_store.close()
        _drop_schema(dsn, schema)


def _count_renewals(
    monkeypatch: pytest.MonkeyPatch, *names: str, on_call: Callable[[], object] = lambda: None
) -> list[int]:
    """Patch the ledger's renewals ``names``; the list holds how many are in flight now."""
    in_flight = [0]

    def watched(real: Callable[..., object]) -> Callable[..., object]:
        def renew(self: SpendLedger, *args: object, **kwargs: object) -> object:
            in_flight[0] += 1
            on_call()
            try:
                return real(self, *args, **kwargs)
            finally:
                in_flight[0] -= 1

        return renew

    for name in names:
        monkeypatch.setattr(SpendLedger, name, watched(getattr(SpendLedger, name)))
    return in_flight


async def _ticking(
    start: Callable[[], Awaitable[Any]], period: float, counts: Callable[[], object]
) -> tuple[Any, int, int]:
    """Await ``start()`` while a ticker task on the same loop wakes every ``period``: its
    result, the ticks while ``counts()`` was true, and the longest gap between two ticks.

    The gap is counted in turns of a thread that wakes every ``period`` too. A machine that
    stands still stops both, so only a loop that stands still alone has a long one."""
    ticks, gap, beside, stop = [0], [0], [0], threading.Event()

    def turn() -> None:
        while not stop.wait(period):
            beside[0] += 1

    async def tick() -> None:
        last = beside[0]
        while not stop.is_set():
            await asyncio.sleep(period)
            now = beside[0]
            gap[0], last = max(gap[0], now - last), now
            if counts():
                ticks[0] += 1

    ticker = asyncio.create_task(tick())
    try:
        with _running(turn):
            try:
                result = await start()
            finally:
                stop.set()
    finally:
        await ticker
    return result, ticks[0], gap[0]


def test_an_async_durable_tool_keeps_its_hold_past_a_long_lock_hold_without_blocking_the_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A 12-second lease, timed from when the body begins. The beat at 4 s may wait until
    # 14.8 s; the lock frees at 13.4 s and the peer asks at 12.8 s. The body runs once, the peer
    # is refused, and a ticker task keeps getting turns while a renewal waits for the lock.
    dsn = _postgres(monkeypatch, "8")
    from keel._clock import override_clock
    from keel.errors import LeaseHeld
    from keel.store.pgconn import write_lock_args

    run_id = f"renew-async-{uuid.uuid4().hex[:8]}"
    bodies: list[str] = []
    renewing_now = _count_renewals(monkeypatch, "renew_holds")
    body_began = threading.Event()
    timeline = [0.0]

    async def work(who: str) -> str:
        bodies.append(who)
        if who == "holder":
            timeline[0] = time.monotonic()
            body_began.set()
        await asyncio.sleep(16.0 if who == "holder" else 0.1)
        return who

    def tool() -> Callable[[str], Awaitable[str]]:
        return durable_tool(work, store=dsn, run_id=run_id, name="work")

    with override_clock(tool_lease_seconds=12.0):
        # The store exists before the timeline, so no call migrates it inside it.
        asyncio.run(durable_tool(work, store=dsn, run_id=f"{run_id}-warm", name="warm")("warm"))
        bodies.clear()
        locked = threading.Event()
        peer: list[BaseException] = []

        def hold_the_write_lock() -> None:
            assert body_began.wait(30)
            began = timeline[0]
            _hold_pg_lock(dsn, write_lock_args("keel"), began + 1.0, began + 13.4, locked)

        def ask_as_the_peer() -> None:
            assert locked.wait(30)
            time.sleep(max(0.0, timeline[0] + 12.8 - time.monotonic()))
            try:
                asyncio.run(tool()("peer"))
            except BaseException as exc:
                peer.append(exc)

        with _running(hold_the_write_lock, ask_as_the_peer):
            returned, ticks, _gap = asyncio.run(
                _ticking(lambda: tool()("holder"), 0.05, lambda: renewing_now[0])
            )

    assert returned == "holder"
    assert bodies == ["holder"]
    assert [type(exc) for exc in peer] == [LeaseHeld]
    # The renewal that met the lock waited for it off the loop. On the loop it got no turn.
    assert ticks >= 10


@pytest.mark.parametrize("ending", ["returns", "cancelled"])
def test_an_async_durable_tool_ends_without_blocking_the_loop_while_a_renewal_waits(
    monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    # The lock is held from 0.5 to 7 s; the first beat asks at 2 s and the body ends 0.5 s
    # later. The tail (renewal, settle, release, close) waits for that beat on Keel's threads,
    # so a ticker task on the loop keeps getting turns.
    dsn = _postgres(monkeypatch, "4")
    from keel._clock import override_clock
    from keel.store.pgconn import write_lock_args

    run_id = f"renew-tail-{uuid.uuid4().hex[:8]}"
    locked, sent, tail = threading.Event(), threading.Event(), threading.Event()

    async def beat_sent() -> None:
        for _ in range(3000):
            if sent.is_set():
                await asyncio.sleep(0.5)
                return
            await asyncio.sleep(0.01)
        raise AssertionError("no beat asked for the lock")

    async def work(who: str) -> str:
        if who == "holder" and ending == "returns":
            await beat_sent()
            tail.set()
            return who
        await asyncio.sleep(30.0 if who == "holder" else 0)
        return who

    async def holder() -> object:
        tool = asyncio.create_task(
            durable_tool(work, store=dsn, run_id=run_id, name="work")("holder")
        )
        if ending == "cancelled":
            await beat_sent()
            tail.set()
            tool.cancel()
        try:
            return await tool
        except asyncio.CancelledError:
            return "cancelled"

    with override_clock(tool_lease_seconds=6.0):
        # The store exists before the timeline, so no call migrates it inside it.
        asyncio.run(durable_tool(work, store=dsn, run_id=f"{run_id}-warm", name="warm")("warm"))
        # A renewal of one hold or of all of them: either is a renewal in flight.
        in_flight = _count_renewals(
            monkeypatch,
            "still_held",
            "renew_holds",
            on_call=lambda: sent.set() if locked.is_set() else None,
        )
        began = time.monotonic()
        lock = (dsn, write_lock_args("keel"), began + 0.5, began + 7.0, locked)
        with _running(lambda: _hold_pg_lock(*lock)):
            outcome, ticks, longest = asyncio.run(
                _ticking(holder, 0.02, lambda: tail.is_set() and in_flight[0])
            )

    assert outcome == ("holder" if ending == "returns" else "cancelled")
    # The tail began half a second after the beat asked for the lock, which freed seconds
    # later. The loop never stalled for long (the tail on the loop stalled it 2 s and more,
    # some 100 turns), and it turned every 20 ms while a renewal was in flight in the tail.
    assert longest < 40
    assert ticks >= 25


# Reserved spend rows of the run whose lease the database clock has passed.
_PAST_LEASE = (
    "SELECT count(*) FROM \"{schema}\".spend WHERE run_id = %s AND status = 'reserved' "
    "AND lease_expires_at::float8 < extract(epoch from clock_timestamp())"
)


def _peer_reads_past_lease(
    dsn: str, schema: str, ready: threading.Event, locked: threading.Event, at: float
) -> int:
    """As a peer that queues behind the write lock ``at`` seconds after ``ready``: the rows of
    run "slow" past their lease once it gets the lock."""
    import psycopg

    from keel.store.pgconn import write_lock_args

    assert ready.wait(30)
    began = time.monotonic()
    assert locked.wait(5)
    time.sleep(max(0.0, began + at - time.monotonic()))
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("BEGIN")
        conn.execute("SELECT pg_advisory_xact_lock(%s, %s)", write_lock_args(schema))
        row = conn.execute(_PAST_LEASE.format(schema=schema), ("slow",)).fetchone()
        conn.execute("COMMIT")
    return int(row[0])


def _app(store: str, reply: Any, *, lease: float, schema: str | None = None) -> App:
    return App(
        name="note",
        goal="Email Dana",
        steps=(Step("draft"),),
        spend_cap=10.0,
        tools=(),
        store=store,
        schema=schema,
        model=reply,
        call_cost=0.01,
        lease_seconds=lease,
    )


def _slow_model(seconds: float) -> tuple[Callable[[Any], str], threading.Event]:
    """A model function (so only the step's row is held); the event is set once it is called."""
    calling = threading.Event()

    def slow(_inp: Any) -> str:
        calling.set()
        time.sleep(seconds)
        return "hello"

    return slow, calling


def test_a_model_call_keeps_its_spend_lease_while_another_session_holds_the_catalog_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The catalog lock is held past the lease, as by a long migration; the write lock stays
    # free, so the row never passes its lease. The heartbeat renews on the store the run has
    # open. A 12-second lease leaves each 4-second beat slack for a slow container.
    dsn = _postgres(monkeypatch, "4")
    import psycopg

    from keel.store.catalog import schema_lock_args

    schema = f"beat_{uuid.uuid4().hex[:8]}"
    slow, calling = _slow_model(15.0)
    try:
        assert (
            _app(dsn, lambda _inp: "warm", lease=12.0, schema=schema).run("warm").status == "done"
        )
        past: list[int] = []
        done = threading.Event()

        def hold_the_catalog_lock() -> None:
            assert calling.wait(30)
            now = time.monotonic()
            _hold_pg_lock(dsn, schema_lock_args(schema), now, now + 13)

        def watch() -> None:
            assert calling.wait(30)
            with psycopg.connect(dsn, autocommit=True) as conn:
                while not done.is_set():
                    row = conn.execute(_PAST_LEASE.format(schema=schema), ("slow",))
                    past.append(int(row.fetchone()[0]))
                    time.sleep(0.25)

        with _running(hold_the_catalog_lock, watch):
            try:
                status = _app(dsn, slow, lease=12.0, schema=schema).run("slow").status
            finally:
                done.set()
        assert status == "done"
        assert len(past) >= 20
        assert set(past) == {0}
    finally:
        _drop_schema(dsn, schema)


def test_a_model_call_renews_its_spend_hold_before_a_peer_queued_behind_the_write_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The write lock is held from 0.5 to 7 s, past the 6-second lease. The beat at 2 s is
    # served before a peer that asked at 6.5 s, so the peer reads the lease as live.
    from keel.store.pgconn import write_lock_args

    dsn = _postgres(monkeypatch, "4")
    schema = f"beat_{uuid.uuid4().hex[:8]}"
    slow, calling = _slow_model(9.0)
    try:
        assert _app(dsn, lambda _inp: "warm", lease=6.0, schema=schema).run("warm").status == "done"
        seen_by_peer: list[int] = []
        locked = threading.Event()

        def hold_the_write_lock() -> None:
            assert calling.wait(30)
            began = time.monotonic()
            _hold_pg_lock(dsn, write_lock_args(schema), began + 0.5, began + 7.0, locked)

        def peer() -> None:
            seen_by_peer.append(_peer_reads_past_lease(dsn, schema, calling, locked, 6.5))

        with _running(hold_the_write_lock, peer):
            status = _app(dsn, slow, lease=6.0, schema=schema).run("slow").status
        assert status == "done"
        assert seen_by_peer == [0]
    finally:
        _drop_schema(dsn, schema)


class _Slow:
    """A provider whose reply comes once ``ready`` is set, or after ``seconds``."""

    provider = "anthropic"
    model = "claude-opus-4-1"

    def __init__(self, seconds: float, ready: threading.Event | None = None) -> None:
        self.seconds = seconds
        self.ready = ready or threading.Event()
        self.settings = type("Settings", (), {"max_output_tokens": 1024})()
        self.calls = 0
        # Set once both calls have reserved their rows and reached the provider.
        self.both_calling = threading.Event()

    async def complete(self, request: object) -> Completion:
        del request
        self.calls += 1
        if self.calls >= 2:
            self.both_calling.set()
        began = time.monotonic()
        while not self.ready.is_set() and time.monotonic() - began < self.seconds:
            await asyncio.sleep(0.01)
        done = Completion(content="ok")
        done.input_tokens = 0
        done.output_tokens = 10
        return done


def _two_calls(client: _Slow) -> Any:
    def reply(step: object) -> str:
        del step
        pool = ThreadPoolExecutor(max_workers=2)
        try:
            futures = [pool.submit(live_complete, "Email Dana", client=client) for _ in range(2)]
            return "".join(future.result() for future in futures)
        finally:
            pool.shutdown(wait=True)

    return reply


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_one_renewal_keeps_the_holds_still_owned_and_names_the_rest(
    tmp_path: Path, clock: Any, backend: str
) -> None:
    # A row a peer took over is left out for its old owner and kept for the peer.
    store, run_id = store_case(tmp_path, backend, "renew-holds")
    with SpendLedger(store, policy=None) as owner, SpendLedger(store, policy=None) as peer:
        rows = {
            name: reserve_hold(
                owner,
                run_id=run_id,
                model="tool",
                step_key=f"{run_id}:{name}",
                owner_token=name,
                lease_seconds=30,
            )
            for name in ("a", "b", "c")
        }
        owner.release(rows["c"], owner_token="c")
        clock.advance(60)
        assert peer.claim(rows["b"], f"{run_id}:b", "peer", 30)
        held = owner.renew_holds([(rows[name], name) for name in ("a", "b", "c")], 30)
        by_peer = peer.renew_holds([(rows["b"], "peer")], 30)
    assert held == {(rows["a"], "a")}
    assert by_peer == {(rows["b"], "peer")}


def test_parallel_calls_in_a_model_step_keep_their_holds_past_a_long_lock_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A 12-second lease timed from when both calls reserved. The lock is held from 1 to
    # 13.4 s and the peer asks at 12.8 s: one beat renews every hold of the step's ledger before
    # the peer, which reads no row past its lease.
    from keel.store.pgconn import write_lock_args

    dsn = _postgres(monkeypatch, "8")
    schema = f"shared_{uuid.uuid4().hex[:8]}"
    client = _Slow(16.0)
    try:
        assert (
            _app(dsn, lambda _inp: "warm", lease=12.0, schema=schema).run("warm").status == "done"
        )
        seen_by_peer: list[int] = []
        locked = threading.Event()

        def hold_the_write_lock() -> None:
            assert client.both_calling.wait(30)
            began = time.monotonic()
            _hold_pg_lock(dsn, write_lock_args(schema), began + 1.0, began + 13.4, locked)

        def peer() -> None:
            seen = _peer_reads_past_lease(dsn, schema, client.both_calling, locked, 12.8)
            seen_by_peer.append(seen)

        with _running(hold_the_write_lock, peer):
            status = _app(dsn, _two_calls(client), lease=12.0, schema=schema).run("slow")
        assert status.status == "done"
        assert client.calls == 2
        assert seen_by_peer == [0]
    finally:
        _drop_schema(dsn, schema)


def test_parallel_calls_in_a_model_step_renew_their_holds_in_one_statement_a_beat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Any
) -> None:
    # On SQLite, counted, not timed: one statement renews the step's row and both calls' rows
    # each beat, and no hold is renewed on its own while the calls run.
    clock.freeze()
    beats: list[int] = []
    alone: list[int] = []
    full = threading.Event()
    real_holds, real_hold = SpendLedger.renew_holds, SpendLedger.renew_hold

    def renew_holds(self: SpendLedger, holds: list[tuple[int, str]], lease: float) -> Any:
        kept = real_holds(self, holds, lease)
        beats.append(len(kept))
        if beats.count(3) >= 3:
            full.set()
        return kept

    def renew_hold(self: SpendLedger, row_id: int, token: str, lease: float) -> bool:
        alone.append(row_id)
        return real_hold(self, row_id, token, lease)

    monkeypatch.setattr(SpendLedger, "renew_holds", renew_holds)
    monkeypatch.setattr(SpendLedger, "renew_hold", renew_hold)
    client = _Slow(60.0, full)
    result = _app(str(tmp_path / "s.sqlite"), _two_calls(client), lease=0.3).run("r")
    assert result.status == "done"
    assert client.calls == 2
    assert beats.count(3) >= 3
    # Until the third full beat let the calls answer, every beat found its rows. A later one can
    # find none: they can settle between the beat's list of holds and its statement.
    third = [at for at, kept in enumerate(beats) if kept == 3][2]
    assert set(beats[: third + 1]) <= {1, 2, 3}
    # The step's row and each call's row are renewed on their own only before the call: what
    # stores its reply checks the row.
    assert len(alone) == 3
    with SpendLedger(str(tmp_path / "s.sqlite"), policy=None) as ledger:
        rows = ledger.rows("r")
    # The step's own estimate is released: the calls carry the step's charge.
    assert sorted(row.status for row in rows) == ["released", "settled", "settled"]
    assert [row for row in rows if row.late_billed] == []


def _tool_rows(store: str, run_id: str) -> list:
    ledger = SpendLedger(store)
    try:
        return ledger.rows(run_id)
    finally:
        ledger.close()


def _tool_case(tmp_path: Path, backend: str, name: str) -> tuple[str, str]:
    """A store and run id whose store a wrapped client has opened."""
    store, run_id = store_case(tmp_path, backend, name)
    client = SimpleNamespace()
    client.messages = client
    with wrap_messages(client, store=store, spend_cap=5.0, run_id=run_id):
        pass
    return store, run_id


def _tool(store: str, run_id: str, fn: Callable[..., Any], name: str = "t", **extra: Any) -> Any:
    extra.setdefault("cost", _COST)
    return durable_tool(fn, store=store, run_id=run_id, name=name, **extra)


def _call(tool: Any, kind: str) -> Any:
    return tool() if kind == "sync" else asyncio.run(tool())


async def _cancel_self() -> None:
    task = asyncio.current_task()
    assert task is not None
    task.cancel()
    await asyncio.sleep(10)


def _by_key(store: str, run_id: str) -> list[tuple[str, str, float]]:
    return [
        (row.status, (row.step_key or "").rsplit(":", 1)[-1], round(row.cost_usd, 2))
        for row in _tool_rows(store, run_id)
    ]


class _Flaky(Exception):
    pass


class _InterruptedSleep(_NoWait):
    """A retry clock whose backoff sleep is cut short by Ctrl-C."""

    def sleep(self, seconds: float) -> None:
        raise KeyboardInterrupt


def test_a_keyboard_interrupt_during_the_backoff_releases_the_row(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "sync-backoff")
    calls: list[int] = []

    def lookup() -> str:
        calls.append(1)
        raise _Flaky("try again")

    retry = with_retry_clock(Retry(max_attempts=3, backoff=60), _InterruptedSleep())
    with pytest.raises(KeyboardInterrupt):
        _tool(store, run_id, lookup, retry=retry)()
    assert calls == [1]
    assert _by_key(store, run_id) == [("released", "0", 0.0)]


def test_a_cancel_during_the_backoff_releases_the_row(tmp_path: Path, backend: str) -> None:
    store, run_id = _tool_case(tmp_path, backend, "async-backoff")
    calls: list[int] = []

    async def lookup() -> str:
        calls.append(1)
        task = asyncio.current_task()
        assert task is not None
        # Lands once the failure is recorded and the backoff sleep has begun.
        asyncio.get_running_loop().call_later(0.2, task.cancel)
        raise _Flaky("try again")

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_tool(store, run_id, lookup, retry=Retry(max_attempts=3, backoff=60))())
    assert calls == [1]
    assert _by_key(store, run_id) == [("released", "0", 0.0)]


_ONCE_OR_RETRY = pytest.mark.parametrize(
    "retry", [None, Retry(max_attempts=2)], ids=["once", "retry"]
)


@_ONCE_OR_RETRY
def test_a_keyboard_interrupt_inside_the_function_keeps_the_row_reserved(
    tmp_path: Path, backend: str, retry: Retry | None
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "sync-body")

    def charge() -> str:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _tool(store, run_id, charge, retry=retry)()
    assert _by_key(store, run_id) == [("reserved", "0", _COST)]


@_ONCE_OR_RETRY
def test_a_cancel_inside_the_function_keeps_the_row_reserved(
    tmp_path: Path, backend: str, retry: Retry | None
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "async-body")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_tool(store, run_id, _cancel_self, retry=retry)())
    assert _by_key(store, run_id) == [("reserved", "0", _COST)]


@_ONCE_OR_RETRY
def test_a_stop_after_the_function_noted_its_cost_bills_it_and_releases_the_row(
    tmp_path: Path, backend: str, retry: Retry | None
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "noted")

    def sync_charge() -> str:
        note_tool_cost(0.1)
        raise KeyboardInterrupt

    async def async_charge() -> None:
        note_tool_cost(0.15)
        await _cancel_self()

    with pytest.raises(KeyboardInterrupt):
        _tool(store, run_id, sync_charge, "sync", retry=retry)()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_tool(store, run_id, async_charge, "async", retry=retry)())
    by_tool = sorted(
        (row.model, row.status, row.step_key.rsplit(":", 1)[-1], round(row.cost_usd, 2))
        for row in _tool_rows(store, run_id)
    )
    assert by_tool == [
        ("async", "released", "0", 0.0),
        ("async", "settled", "0#billed", 0.15),
        ("sync", "released", "0", 0.0),
        ("sync", "settled", "0#billed", 0.1),
    ]


def test_a_note_in_an_unpriced_tool_does_not_free_its_hold_on_a_stop(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "unpriced-noted")

    def charge() -> str:
        note_tool_cost(0.1)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _tool(store, run_id, charge, cost=None)()
    with Store(store) as db:
        rows = db.fetchall("SELECT provider, status FROM spend WHERE run_id = ?", (run_id,))
    assert [(row["provider"], row["status"]) for row in rows] == [("hold", "reserved")]


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.parametrize("retry", [None, Retry(max_attempts=1)], ids=["once", "retry"])
def test_a_function_that_noted_its_cost_and_then_raised_is_billed_that_cost(
    tmp_path: Path, backend: str, kind: str, retry: Retry | None
) -> None:
    store, run_id = _tool_case(tmp_path, backend, f"noted-raised-{kind}")

    def sync_charge() -> str:
        note_tool_cost(0.1)
        raise _Flaky("the provider charged, then the tool failed")

    async def async_charge() -> str:
        return sync_charge()

    fn = sync_charge if kind == "sync" else async_charge
    with pytest.raises(_Flaky):
        _call(_tool(store, run_id, fn, "charge", retry=retry), kind)
    assert _by_key(store, run_id) == [("released", "0", 0.0), ("settled", "0#billed", 0.1)]
    # The failure is stored, and a resume replays it without calling the function again.
    with pytest.raises(_Flaky):
        _call(_tool(store, run_id, fn, "charge", retry=retry), kind)
    assert len(_tool_rows(store, run_id)) == 2


def test_each_failed_attempt_that_noted_its_cost_is_billed_beside_the_one_that_returned(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "noted-retried")
    tries: list[int] = []

    def flaky() -> str:
        tries.append(1)
        note_tool_cost(0.1 * len(tries))
        if len(tries) < 3:
            raise _Flaky("charged, then failed")
        return "ok"

    assert _tool(store, run_id, flaky, retry=Retry(max_attempts=3, backoff=0))() == "ok"
    assert sorted(_by_key(store, run_id)) == [
        ("settled", "0", 0.3),
        ("settled", "0#billed", 0.1),
        ("settled", "0#billed", 0.2),
    ]


def _pay(cost: float) -> None:
    note_tool_cost(cost)


async def _pay_async(cost: float) -> None:
    note_tool_cost(cost)


async def _in_child_task() -> None:
    await asyncio.create_task(_pay_async(0.1))


async def _in_gather() -> None:
    await asyncio.gather(_pay_async(0.1), asyncio.sleep(0))


async def _in_a_thread_of_asyncio() -> None:
    await asyncio.to_thread(_pay, 0.1)


async def _in_a_copied_context() -> None:
    thread = threading.Thread(target=contextvars.copy_context().run, args=(_pay, 0.1))
    thread.start()
    thread.join()


@pytest.mark.parametrize(
    "pay", [_in_child_task, _in_gather, _in_a_thread_of_asyncio, _in_a_copied_context]
)
@pytest.mark.parametrize("end", ["returns", "waits", "raises"])
@pytest.mark.parametrize("kind", ["sync", "async"])
def test_a_cost_noted_in_a_child_task_or_thread_is_billed(
    tmp_path: Path, backend: str, kind: str, end: str, pay: Callable[[], Any]
) -> None:
    store, run_id = _tool_case(tmp_path, backend, f"child-note-{kind}-{end}-{pay.__name__}")

    def finish() -> str:
        if end == "waits":
            wait_for("go", store=store, run_id=run_id)
        if end == "raises":
            raise _Flaky("charged, then failed")
        return "ok"

    def sync() -> str:
        asyncio.run(pay())
        return finish()

    async def in_loop() -> str:
        await pay()
        return finish()

    call = _tool(store, run_id, sync if kind == "sync" else in_loop)
    try:
        _call(call, kind)
    except (RunSuspended, _Flaky):
        assert end != "returns"
    paid = "0" if end == "returns" else "0#billed"
    assert ("settled", paid, 0.1) in _by_key(store, run_id)
    assert _spent(store, run_id) == pytest.approx(0.1)


def _in_two_threads_of_a_pool() -> None:
    with ThreadPoolExecutor(1) as pool:  # One thread, used twice.
        for cost in (0.1, 0.2):
            pool.submit(contextvars.copy_context().run, _pay, cost).result()


async def _gathered() -> None:
    await asyncio.gather(_pay_async(0.1), _pay_async(0.2))


async def _one_thread_after_the_other() -> None:
    await asyncio.to_thread(_pay, 0.1)
    await asyncio.to_thread(_pay, 0.2)


@pytest.mark.parametrize(
    "pay",
    [_gathered, _one_thread_after_the_other, _in_two_threads_of_a_pool],
    ids=lambda pay: pay.__name__,
)
def test_the_notes_of_the_children_of_a_call_are_added_up(
    tmp_path: Path, backend: str, pay: Callable[[], Any]
) -> None:
    store, run_id = _tool_case(tmp_path, backend, f"sum-{pay.__name__}")

    def buy() -> str:
        note_tool_cost(0.7)
        note_tool_cost(0.4)  # The same task: this one counts.
        paid = pay()
        if paid is not None:
            asyncio.run(paid)
        return "ok"

    assert _tool(store, run_id, buy)() == "ok"
    assert _by_key(store, run_id) == [("settled", "0", 0.7)]


def test_children_that_paid_are_charged_when_another_one_fails(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "one-child-fails")

    async def fails() -> None:
        await asyncio.sleep(0.01)
        raise _Flaky("no answer")

    async def fan_out() -> None:
        await asyncio.gather(_pay_async(0.1), _pay_async(0.2), fails())

    with pytest.raises(_Flaky):
        asyncio.run(_tool(store, run_id, fan_out)())
    assert ("settled", "0#billed", 0.3) in _by_key(store, run_id)


def test_a_call_that_notes_again_after_an_inner_tool_replaces_its_own_note(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "note-around-inner")

    def outer() -> str:
        note_tool_cost(0.1)
        _tool(store, run_id, functools.partial(_pay, 0.2), "inner")()
        note_tool_cost(0.3)
        return "ok"

    assert _tool(store, run_id, outer, "outer")() == "ok"
    paid = {(row.model, round(row.cost_usd, 2)) for row in _tool_rows(store, run_id)}
    assert paid == {("outer", 0.3), ("inner", 0.2)}


def test_a_note_from_a_thread_that_does_not_know_its_call_is_logged(
    tmp_path: Path, backend: str, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "plain-thread")

    def in_a_pool() -> str:
        with ThreadPoolExecutor(1) as pool:
            # An empty context, as a plain thread has it. Some tracing packages, and an option
            # of Python 3.14, pass the caller's context on.
            pool.submit(contextvars.Context().run, note_tool_cost, 0.1).result()
        return "ok"

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Nothing may raise after the tool paid.
        assert _tool(store, run_id, in_a_pool)() == "ok"
    assert "ran outside a durable_tool call" in caplog.text


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_note_from_a_forked_process_is_logged_and_not_billed(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "forked-note")
    seen = tmp_path / "log"

    def forks() -> str:
        child = os.fork()
        if not child:
            try:
                logging.getLogger("keel").addHandler(logging.FileHandler(seen))
                note_tool_cost(0.3)
            finally:
                os._exit(0)
        os.waitpid(child, 0)
        note_tool_cost(0.2)
        return "ok"

    assert _tool(store, run_id, forks, "scan")() == "ok"
    assert f"tool 'scan' of run '{run_id}' in a forked process" in seen.read_text()
    assert _by_key(store, run_id) == [("settled", "0", 0.2)]


@pytest.mark.parametrize("cost", [_COST, None], ids=["priced", "no-cost"])
@pytest.mark.parametrize("fails", [False, True], ids=["returned", "failed"])
@pytest.mark.parametrize("retry", [None, Retry(max_attempts=1)], ids=["once", "retry"])
def test_a_note_made_after_its_call_ended_is_logged_and_not_billed(
    tmp_path: Path,
    backend: str,
    caplog: pytest.LogCaptureFixture,
    retry: Retry | None,
    fails: bool,
    cost: float | None,
) -> None:
    store, run_id = _tool_case(tmp_path, backend, f"late-{retry is None}-{fails}-{cost}")
    late: list[contextvars.Context] = []

    def leaves_work_behind() -> str:
        late.append(contextvars.copy_context())
        if fails:
            raise _Flaky("gone")
        return "ok"

    call = _tool(store, run_id, leaves_work_behind, "scan", retry=retry, cost=cost)
    with pytest.raises(_Flaky) if fails else contextlib.nullcontext():
        call()
    before = _by_key(store, run_id)
    late[0].run(note_tool_cost, 0.1)
    assert f"0.1 was noted for tool 'scan' of run '{run_id}' after that call" in caplog.text
    assert _by_key(store, run_id) == before


def _look_then(ask: Callable[[], Any], kind: str) -> Callable[[], Any]:
    def look() -> object:
        note_tool_cost(0.1)
        ask()
        return "ok"

    async def look_async() -> object:
        return look()

    return look if kind == "sync" else look_async


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.parametrize(
    "retry", [None, True, Retry(max_attempts=2)], ids=["once", "true", "retry"]
)
@pytest.mark.parametrize("asks", ["wait", "approval"])
def test_a_cost_noted_before_a_wait_is_billed_on_every_start_that_spent_it(
    tmp_path: Path, backend: str, kind: str, retry: Retry | bool | None, asks: str
) -> None:
    store, run_id = _tool_case(tmp_path, backend, f"noted-wait-{kind}-{asks}")

    def ask() -> object:
        if asks == "wait":
            return wait_for("go", store=store, run_id=run_id)
        return wait_for_approval("go", store=store, run_id=run_id)

    def start() -> object:
        return _call(_tool(store, run_id, _look_then(ask, kind), "look", retry=retry), kind)

    for starts in (1, 2):
        with pytest.raises(RunSuspended):
            start()
        assert _spent(store, run_id) == round(0.1 * starts, 2)
    if asks == "wait":
        signal(store, run_id, "go", {})
    else:
        (asked,) = pending_approvals(store, run_id)
        approve(store, run_id, asked["step"], by="sam", request=asked["request"])
    for _start_or_replay in range(2):
        assert start() == "ok"
        assert _spent(store, run_id) == 0.3
    assert not any(row.status == "reserved" for row in _tool_rows(store, run_id))


def _spent(store: str, run_id: str) -> float:
    return round(run_status(store, run_id).charged_usd, 2)


@_ONCE_OR_RETRY
def test_a_cap_stops_a_tool_that_spends_before_each_wait(
    tmp_path: Path, backend: str, retry: Retry | None
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "noted-wait-cap")
    calls: list[int] = []

    def look() -> object:
        calls.append(1)
        note_tool_cost(0.1)
        return wait_for("go", store=store, run_id=run_id)

    tool = _tool(store, run_id, look, cost=0.1, spend_cap=0.25, retry=retry)
    for _ in range(2):
        with pytest.raises(RunSuspended):
            tool()
    for _ in range(2):
        with pytest.raises(BudgetExceeded):
            tool()
    assert (len(calls), _spent(store, run_id)) == (2, 0.2)


@_ONCE_OR_RETRY
@pytest.mark.parametrize(("dies", "billed"), [("before", 0), ("inside", 0), ("after", 1)])
def test_a_kill_around_the_bill_of_a_call_that_waits_never_bills_its_note_twice(
    tmp_path: Path,
    backend: str,
    dies: str,
    billed: int,
    retry: Retry | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "noted-wait-kill")

    def start() -> object:
        look = _look_then(lambda: wait_for("go", store=store, run_id=run_id), "sync")
        return _tool(store, run_id, look, "look", retry=retry)()

    def die(*_: object, **__: object) -> None:
        os._exit(9)

    def bill_then_die(bill: tool_hold.Bill) -> None:
        tool_hold.release_noted(bill)
        os._exit(9)

    pid = os.fork()
    if pid == 0:
        if dies == "inside":  # after the bill's insert, before the row's release
            monkeypatch.setattr(SpendLedger, "_change", die)
        else:
            step = die if dies == "before" else bill_then_die
            monkeypatch.setattr("keel.runtime.tool_step.release_noted", step)
        try:
            start()
        finally:
            os._exit(1)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 9
    # One write: the note is billed and the row let go, or neither.
    held = [] if billed else [("reserved", "0", _COST)]
    settled = [row for row in _by_key(store, run_id) if row[0] != "released"]
    assert settled == held + [("settled", "0#billed", 0.1)] * billed
    expire_leases(store, run_id)  # The dead process's.
    signal(store, run_id, "go", {})
    assert start() == "ok"
    # This start's own note, and the dead call's when it was billed before the kill.
    assert _spent(store, run_id) == round(0.1 * (1 + billed), 2)


def test_a_run_a_cap_stops_after_its_wait_was_answered_reads_failed(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "noted-wait-status")

    def look() -> object:
        note_tool_cost(0.6)
        wait_for_approval("ok")
        return wait_for("go")

    def start(cap: float) -> object:
        with wrap_messages(FakeMessages([]), store=store, run_id=run_id, spend_cap=cap):
            return durable_tool(look, name="look", cost=0.6)()

    with pytest.raises(RunSuspended):
        start(1.0)
    with pytest.raises(BudgetExceeded):
        start(1.0)
    assert run_status(store, run_id).status == "waiting"  # Nobody has decided yet.
    (asked,) = pending_approvals(store, run_id)
    approve(store, run_id, asked["step"], by="sam", request=asked["request"])
    assert run_status(store, run_id).ready

    with pytest.raises(BudgetExceeded):
        start(1.0)
    stopped = run_status(store, run_id)
    assert (stopped.status, stopped.stopped_by_cap) == ("failed", True)
    assert (stopped.waiting, stopped.wait_name, stopped.ready) == (False, "", False)

    # With room again the run goes on. The next wait is what it stands at, not the old stop.
    with pytest.raises(RunSuspended):
        start(5.0)
    signal(store, run_id, "go", {})
    assert (run_status(store, run_id).status, run_status(store, run_id).ready) == ("waiting", True)
    start(5.0)
    assert (run_status(store, run_id).status, _spent(store, run_id)) == ("done", 1.8)


def _lone(store: str, run_id: str, name: str, cap: float | None, fn: Callable[[], Any]) -> Any:
    """A ``durable_tool`` outside a block that costs $0.30 a call."""
    return durable_tool(fn, name=name, store=store, run_id=run_id, cost=0.3, spend_cap=cap)


def _pays_and_waits(store: str, run_id: str) -> Callable[[], Any]:
    def pay() -> object:
        note_tool_cost(0.3)
        wait_for("go", store=store, run_id=run_id)
        return "paid"

    return pay


def _paid_and_answered(tmp_path: Path, backend: str, name: str) -> tuple[str, str]:
    """A run whose tool ``pay`` paid $0.30 of its cap of $0.50 and waits, with the answer in."""
    store, run_id = store_case(tmp_path, backend, name)
    with pytest.raises(RunSuspended):
        _lone(store, run_id, "pay", 0.5, _pays_and_waits(store, run_id))()
    signal(store, run_id, "go", {})
    return store, run_id


def test_a_tool_outside_a_block_goes_on_at_a_higher_cap_after_its_cap_stopped_it(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = _paid_and_answered(tmp_path, backend, "lone-raised")
    pay = _pays_and_waits(store, run_id)
    for _ in range(2):
        with pytest.raises(BudgetExceeded, match=r"exceeds the spend cap \$0.50$"):
            _lone(store, run_id, "pay", 0.5, pay)()
        now = run_status(store, run_id)
        assert (now.status, now.stopped_by_cap, now.ready) == ("failed", True, False)
    assert _lone(store, run_id, "pay", 5.0, pay)() == "paid"
    now = run_status(store, run_id)
    assert (now.stopped_by_cap, now.spend_cap, _spent(store, run_id)) == (False, 5.0, 0.6)


def _other_cap(store: str, run_id: str, who: str) -> None:
    """Someone else gives the run a cap of $0.50."""
    if who == "wrap":
        record_cap(store, run_id, 0.5, kind=WRAPPED_CAP)
    elif who in ("other tool", "same name"):

        def other() -> object:
            raise AssertionError("never called")

        with pytest.raises(BudgetExceeded):
            _lone(store, run_id, "pay" if who == "same name" else "look", 0.5, other)()
    else:  # Keel 0.4.0 or earlier wrote a lower cap, or the only one, and names nobody.
        with Store(store, policy=None) as db, db.transaction() as conn:
            conn.execute(
                "UPDATE idempotency SET result = ? WHERE key = ?",
                (json.dumps({"kind": WRAPPED_CAP, "cap": 0.5}), f"{run_id}:wrapped_cap"),
            )


@pytest.mark.parametrize("who", ["wrap", "other tool", "same name", "0.4.0"])
def test_a_higher_cap_does_not_lift_the_lower_cap_another_caller_gave(
    tmp_path: Path, backend: str, who: str
) -> None:
    store, run_id = _paid_and_answered(tmp_path, backend, f"lone-{who.replace(' ', '-')}")
    _other_cap(store, run_id, who)
    pay = _pays_and_waits(store, run_id)
    for cap in (5.0, None, 9.0):
        with pytest.raises(BudgetExceeded, match=r"\$0.50\. Another call .* wrap_messages"):
            _lone(store, run_id, "pay", cap, pay)()
        assert run_status(store, run_id).stopped_by_cap
    # The way out the refusal names.
    with wrap_messages(FakeMessages([]), store=store, run_id=run_id, spend_cap=5.0):
        assert _lone(store, run_id, "pay", 5.0, pay)() == "paid"


def test_a_start_without_a_cap_keeps_the_one_the_tool_gave(tmp_path: Path, backend: str) -> None:
    store, run_id = _paid_and_answered(tmp_path, backend, "lone-no-cap")
    pay = _pays_and_waits(store, run_id)
    with pytest.raises(BudgetExceeded, match=r"exceeds the spend cap \$0.50"):
        _lone(store, run_id, "pay", None, pay)()
    assert run_status(store, run_id).spend_cap == 0.5


def test_caps_given_at_the_same_moment_are_all_kept(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "caps-at-once")
    caps = [5.0, 0.5, 3.0, 2.0, 4.0, 1.0]

    def give(cap: float) -> None:
        record_cap(store, run_id, cap, kind=WRAPPED_CAP, by=f"tool-{cap}")

    with ThreadPoolExecutor(len(caps)) as pool:
        list(pool.map(give, caps))
    assert run_status(store, run_id).spend_cap == 0.5
    record_cap(store, run_id, 9.0, kind=WRAPPED_CAP, by="tool-0.5")
    assert run_status(store, run_id).spend_cap == 1.0


def test_a_cap_refusal_outside_a_block_leaves_no_stop_on_a_run_that_does_not_wait(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "lone-no-wait")
    with pytest.raises(BudgetExceeded):
        _lone(store, run_id, "pay", 0.1, lambda: "never")()
    assert not run_status(store, run_id).stopped_by_cap
    assert _lone(store, run_id, "pay", 1.0, lambda: "paid")() == "paid"


def _put_cap_stop(store: str, run_id: str, at: datetime) -> None:
    """The mark a spend cap's refusal leaves, written at ``at`` beside whatever is there."""
    body = {"kind": "failed", "error_type": "BudgetExceeded"}
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, 'test', 'completed', ?, ?)",
            (f"{run_id}:failed", json.dumps(body), at.isoformat()),
        )


def test_a_cap_stop_from_before_the_wait_does_not_hide_that_the_run_is_ready(
    tmp_path: Path, backend: str
) -> None:
    """Keel 0.4 left the mark of an earlier start beside a wait it opened later."""
    store, run_id = _tool_case(tmp_path, backend, "old-cap-stop")
    with pytest.raises(RunSuspended):
        _tool(store, run_id, lambda: wait_for("go", store=store, run_id=run_id))()
    signal(store, run_id, "go", {})
    _put_cap_stop(store, run_id, datetime.now(UTC) - timedelta(minutes=5))
    now = run_status(store, run_id)
    assert (now.status, now.ready, now.stopped_by_cap) == ("waiting", True, False)


@pytest.mark.parametrize("answered", [[], ["a"], ["b"], ["a", "b"]], ids="-".join)
def test_a_cap_stop_shows_only_once_every_wait_has_its_answer(
    tmp_path: Path, backend: str, answered: list[str]
) -> None:
    store, run_id = _tool_case(tmp_path, backend, f"open-waits-{'-'.join(answered)}")
    for name in ("a", "b"):
        ask = functools.partial(wait_for, name, store=store, run_id=run_id)
        with pytest.raises(RunSuspended):
            _tool(store, run_id, ask, name)()
    for name in answered:
        signal(store, run_id, name, {})
    _put_cap_stop(store, run_id, datetime.now(UTC) + timedelta(seconds=1))
    assert run_status(store, run_id).status == ("failed" if len(answered) == 2 else "waiting")


def test_a_start_that_got_past_the_cap_clears_the_stop_while_another_wait_is_open(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "two-waits-stop")

    def start(name: str, cap: float) -> object:
        def look() -> object:
            note_tool_cost(0.6)
            return wait_for(name)

        with wrap_messages(FakeMessages([]), store=store, run_id=run_id, spend_cap=cap):
            return durable_tool(look, name=name, cost=0.6)()

    for name in ("a", "b"):
        with pytest.raises(RunSuspended):
            start(name, 5.0)
        signal(store, run_id, name, {})
    with pytest.raises(BudgetExceeded):
        start("a", 1.0)
    assert run_status(store, run_id).stopped_by_cap
    start("a", 9.0)
    now = run_status(store, run_id)
    assert (now.status, now.ready, now.stopped_by_cap) == ("waiting", True, False)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("answer", ["signal", "timeout"])
def test_a_start_that_took_the_answer_and_died_does_not_read_as_the_old_cap_stop(
    tmp_path: Path, backend: str, answer: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"noted-wait-died-{answer}")
    limit = None if answer == "signal" else 0.05

    def look() -> object:
        note_tool_cost(0.6)
        try:
            return wait_for("go", timeout=limit)
        except WaitTimedOut:
            return "nobody answered"

    def start(cap: float, dies: bool = False) -> None:
        with wrap_messages(FakeMessages([]), store=store, run_id=run_id, spend_cap=cap):
            durable_tool(look, name="look", cost=0.6)()
            if dies:
                os._exit(0)

    with pytest.raises(RunSuspended):
        start(1.0)
    if answer == "signal":
        signal(store, run_id, "go", {})
    else:
        time.sleep(0.1)
    with pytest.raises(BudgetExceeded):
        start(1.0)
    assert run_status(store, run_id).stopped_by_cap

    child = os.fork()
    if not child:
        try:
            start(5.0, dies=True)
        finally:
            os._exit(1)
    assert os.waitpid(child, 0)[1] == 0
    after = run_status(store, run_id)
    assert (after.status, after.stopped_by_cap) != ("failed", True), after


@_ONCE_OR_RETRY
@pytest.mark.parametrize("ends", [KeyboardInterrupt, RunSuspended])
def test_a_call_that_ends_after_the_note_on_a_row_a_peer_took_bills_the_note_beside_it(
    tmp_path: Path, backend: str, ends: type[BaseException], retry: Retry | None
) -> None:
    store, run_id = _tool_case(tmp_path, backend, "noted-lost")

    def charge() -> str:
        note_tool_cost(0.1)
        with Store(store, policy=None) as db, db.transaction() as conn:
            conn.execute(
                "UPDATE spend SET owner_token = 'peer' WHERE run_id = ? AND status = ?",
                (run_id, "reserved"),
            )
        if ends is RunSuspended:
            wait_for("go", store=store, run_id=run_id)
        raise KeyboardInterrupt

    with pytest.raises(ends):
        _tool(store, run_id, charge, retry=retry)()
    assert _by_key(store, run_id) == [("reserved", "0", _COST), ("settled", "0#billed", 0.1)]


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.parametrize("ends", ["returns", "raises"])
def test_a_resume_after_a_stop_that_noted_its_cost_reserves_and_bills_again(
    tmp_path: Path, backend: str, kind: str, ends: str
) -> None:
    # The resume runs the function with a reservation, a lease and a cap check of its own, and
    # bills what it notes.
    store, run_id = _tool_case(tmp_path, backend, f"noted-resumed-{kind}-{ends}")
    calls: list[int] = []

    def sync_charge() -> str:
        calls.append(1)
        note_tool_cost(0.1 * len(calls))
        if len(calls) == 1:
            raise KeyboardInterrupt
        held = [row.status for row in _tool_rows(store, run_id) if row.step_key.endswith(":0")]
        assert held.count("reserved") == 1
        if ends == "raises":
            raise _Flaky("charged, then failed")
        return "ok"

    async def async_charge() -> str:
        return sync_charge()

    fn = sync_charge if kind == "sync" else async_charge
    with pytest.raises(KeyboardInterrupt):
        _call(_tool(store, run_id, fn), kind)
    if ends == "raises":
        with pytest.raises(_Flaky):
            _call(_tool(store, run_id, fn), kind)
        second = [("released", "0", 0.0), ("settled", "0#billed", 0.2)]
    else:
        assert _call(_tool(store, run_id, fn), kind) == "ok"
        second = [("settled", "0", 0.2)]
    assert sorted(_by_key(store, run_id)) == sorted(
        [("released", "0", 0.0), ("settled", "0#billed", 0.1), *second]
    )


def _crash(ledger: SpendLedger, run_id: str) -> int:
    """A loose $0.90 reservation whose process died: nothing renews or settles it."""
    row = _reserve(ledger, DAILY, 0.9, run_id, spend_cap=10.0)
    ledger.stop_loose(row)
    return row


def _reserve_leased(ledger: SpendLedger, run_id: str, cost: float) -> int:
    leased = {"step_key": f"{run_id}:s", "owner_token": "t", "lease_seconds": 60}
    return _reserve(ledger, DAILY, cost, run_id, spend_cap=10.0, **leased)


def test_a_crashed_reservation_does_not_fill_later_days(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "crashed")
    with fake_clock(LATE) as clock, SpendLedger(store) as ledger:
        _crash(ledger, run_id)
        clock.advance(days=30)
        assert ledger._sum(since=window_since(DAILY)) == pytest.approx(0.0)
        # A lifetime cap still counts it: the money may have been spent.
        assert ledger._sum() == pytest.approx(0.9)
        _reserve_leased(ledger, f"{run_id}-new", 0.5)  # the daily cap has room


def test_a_reservation_with_no_lease_counts_in_every_window_for_its_first_hour(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "young")
    with fake_clock(LATE) as clock, SpendLedger(store) as ledger:
        _crash(ledger, run_id)  # 23:30 on day 1
        clock.advance(minutes=40)  # 00:10 on day 2: the call may still be running
        assert ledger._sum(since=window_since(DAILY)) == pytest.approx(0.9)
        with pytest.raises(BudgetExceeded):
            _reserve_leased(ledger, f"{run_id}-new", 0.5)
        clock.advance(minutes=30)  # 00:40: an hour and ten minutes after it was made
        assert ledger._sum(since=window_since(DAILY)) == pytest.approx(0.0)
        _reserve_leased(ledger, f"{run_id}-new", 0.5)


def test_a_stuck_hold_counts_in_the_window_it_was_made_in(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "sameday")
    with fake_clock(datetime(2027, 3, 1, 9, 0, tzinfo=UTC)) as clock, SpendLedger(store) as ledger:
        _crash(ledger, run_id)
        clock.advance(hours=5)
        assert ledger._sum(since=window_since(DAILY)) == pytest.approx(0.9)


def test_health_lists_a_stuck_hold_and_release_hold_frees_it(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "stuck")
    with fake_clock(LATE) as clock, SpendLedger(store) as ledger:
        hold = _crash(ledger, run_id)
        leased = _reserve_leased(ledger, f"{run_id}-leased", 0.05)
        assert _stuck(store) == []  # under an hour old: its call may settle it
        with pytest.raises(ValueError, match="not a stuck hold"):
            release_stuck_hold(store, hold, by="ops")

        clock.advance(hours=2)
        with open_readonly(store) as reader:
            found = check_health(reader)
            page = render_overview(scan(reader), [])
        assert [one.id for one in found.stuck_holds] == [hold]
        assert not found.ok
        assert found.body()["stuck_holds"][0]["run_id"] == run_id
        assert "release-hold" in found.words()
        assert "stuck hold" in page and str(hold) in page
        assert runs_main(["health", "--store", store]) == 1
        # A leased reservation settles or expires by itself; it is never released by hand.
        with pytest.raises(ValueError, match="not a stuck hold"):
            release_stuck_hold(store, leased, by="ops")

        release = ["release-hold", str(hold), "--store", store, "--by", "ops"]
        assert runs_main([*release, "--note", "crash"]) == 0
        assert f"released hold {hold}" in capsys.readouterr().out
        assert ledger._sum(run_id) == pytest.approx(0.0)
        with open_readonly(store) as reader:
            assert check_health(reader).stuck_holds == ()
            events = reader.fetchall(
                "SELECT value FROM events WHERE entity = ? AND field = 'operator_action'",
                (run_id,),
            )
        action = json.loads(events[0]["value"])
        assert action["action"] == "release_hold" and action["by"] == "ops"
        assert action["note"] == "crash"
        assert action["hold"]["id"] == hold and action["hold"]["cost_usd"] == pytest.approx(0.9)
        # Released once: a second release finds nothing to release.
        assert runs_main(release) == 1


def _priced(ledger: SpendLedger, run_id: str, step: str, token: str, **more: Any) -> int:
    return ledger.reserve_within(
        account_cap=math.inf,
        spend_cap=math.inf,
        run_id=run_id,
        provider="openai",
        model="m",
        input_tokens=1,
        output_tokens=1,
        cost_usd=_COST,
        step_key=f"{run_id}:{step}",
        owner_token=token,
        lease_seconds=60,
        **more,
    )


def test_a_ledger_keeps_nothing_about_a_row_that_was_settled_or_released(
    tmp_path: Path, backend: str
) -> None:
    """A long process reserves without end, so what a ledger remembers of a row goes with it."""

    store, run_id = store_case(tmp_path, backend, "flat")
    empty_store(store)
    tokens = (1, 1)
    with SpendLedger(store) as ledger:

        def ends(at: int) -> None:
            step, token = f"s{at}", f"t{at}"
            row = _priced(ledger, run_id, step, token)
            way = at % 8
            if way == 0:
                ledger.settle(row, input_tokens=1, output_tokens=1, cost_usd=0.1, owner_token=token)
            elif way == 1:
                ledger.release(row, owner_token=token)
            elif way == 2:
                assert ledger.finish(
                    row, owner_token=token, lease_seconds=60, store=lambda conn: True, cost_usd=0.1
                )
            elif way == 3:
                assert ledger.finish(
                    row, owner_token=token, lease_seconds=60, store=lambda conn: True, cost_usd=None
                )
            elif way == 4:
                assert ledger.settle_stored(row, owner_token=token, cost_usd=0.1, tokens=tokens)
            elif way == 5:
                assert ledger.release_failed(row, owner_token=token)
            elif way == 6:
                assert ledger.bill_unknown(row, owner_token=token)
            else:
                # A row whose lease ran out, taken over and renewed, then billed late.
                expire_spend(store, run_id)
                assert ledger.claim(row, f"{run_id}:{step}", "next", 60, run_id=run_id)
                assert ledger.renew_hold(row, "next", 60)
                assert ledger.settle_late(row, cost_usd=0.1, owner_token="next")

        for at in range(8):
            ends(at)
        _priced(ledger, run_id, "billed", "t", settled=True)
        first = _priced(ledger, run_id, "again", "t")
        second = _priced(ledger, run_id, "again2", "t", replacing=(first, "t"))
        ledger.release(second, owner_token="t")
        kept = len(ledger._fences), len(ledger._caps), len(ledger._revived)
        assert kept == (0, 0, 0)
        for at in range(8, 16):
            ends(at)
        assert (len(ledger._fences), len(ledger._caps), len(ledger._revived)) == kept

        # A row still reserved keeps its fence and its caps: they are what a renewal asks.
        live = _priced(ledger, run_id, "live", "t")
        assert set(ledger._fences) == set(ledger._caps) == {live}


def test_a_second_settle_of_a_settled_row_is_still_refused(tmp_path: Path, backend: str) -> None:
    """The row says it is settled, so a late settle needs nothing the ledger remembered."""

    store, run_id = store_case(tmp_path, backend, "twice")
    empty_store(store)
    with SpendLedger(store) as ledger:
        row = _priced(ledger, run_id, "s", "t")
        ledger.settle(row, input_tokens=1, output_tokens=1, cost_usd=0.1, owner_token="t")
        with pytest.raises(HoldLost):
            ledger.settle(row, input_tokens=9, output_tokens=9, cost_usd=0.9, owner_token="t")
        # With no token a settle only takes a row an operator released, never a settled one.
        ledger.settle(row, input_tokens=9, output_tokens=9, cost_usd=0.9)
        with pytest.raises(HoldLost):
            ledger.finish(
                row, owner_token="t", lease_seconds=60, store=lambda conn: True, cost_usd=0.9
            )
        assert not ledger.settle_stored(row, owner_token="t", cost_usd=0.9)
        assert not ledger.bill_unknown(row, owner_token="t")
        assert not ledger.renew_hold(row, "t", 60)
        with pytest.raises(HoldLost):
            ledger.release(row, owner_token="other")
        ledger.release(row, owner_token="t")
        [charged] = ledger.rows(row_id=row)
        assert (charged.status, charged.cost_usd) == ("settled", pytest.approx(0.1))
        assert ledger.total(run_id) == pytest.approx(0.1)
