"""Another worker takes a step over while the first one, slow after its call, has yet to store it.

The first worker's lease runs out between two of its writes, and a second worker claims the step
and is in its own call when the first goes on. Whose the step is then is decided once, in the
transaction that stores the outcome: the first worker stores nothing, leaves the second one's row
alone, and is billed for the call it did make.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.paid_calls import CASES, PRICED, Call, sync_tool

from keel import HoldLost, StoreUnavailable, wrap
from keel.errors import Fenced
from keel.llm.retry import RetryPolicy
from keel.llm.types import Completion, CompletionRequest, Message
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.names import SqliteConnection
from keel.wrappers import store_layers
from postgres_dsn import require_postgres


@pytest.fixture(params=["sqlite", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> str:
    path = str(tmp_path / "store.sqlite") if request.param == "sqlite" else require_postgres()
    Store(path, policy=None).close()
    return path


class Gaps:
    """Runs ``then`` before the ``at``-th statement sent while no transaction is open.

    What opening a store sends is left out: other threads of the process wait for it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, store: str) -> None:
        self.seen: list[str] = []
        self._at = 0
        self._armed = False
        self._open: set[int] = set()
        self._then: Callable[[], None] = lambda: None
        self._opening = 0
        opened = Store.__init__

        def open_store(made: Store, *args: Any, **options: Any) -> None:
            self._opening += 1
            try:
                opened(made, *args, **options)
            finally:
                self._opening -= 1

        monkeypatch.setattr(Store, "__init__", open_store)
        kinds: list[Any] = [SqliteConnection]
        if store.startswith("postgres"):
            from keel.store.pgconn import PgConnection

            kinds = [PgConnection]
        for kind in kinds:
            real = kind.execute

            def execute(conn: Any, sql: str, params: Any = (), real: Any = real) -> Any:
                self._before(conn, sql)
                return real(conn, sql, params)

            monkeypatch.setattr(kind, "execute", execute)

    def arm(self, at: int, then: Callable[[], None]) -> None:
        self._at, self._then, self._armed, self.seen = at, then, True, []
        self._open.clear()

    def disarm(self) -> None:
        self._armed = False

    def _before(self, conn: Any, sql: str) -> None:
        word = sql.split(None, 1)[0].upper()
        if not self._armed or self._opening or word == "PRAGMA":
            return
        if not self._open:
            self.seen.append(sql)
            if len(self.seen) == self._at:
                self._armed = False
                self._then()
                return
        if word == "BEGIN":
            self._open.add(id(conn))
        elif word in ("COMMIT", "ROLLBACK"):
            self._open.discard(id(conn))


def _run_out(store: str, run_id: str) -> None:
    """End every lease the run holds, as the time a stopped process is away does."""

    old = "2000-01-01T00:00:00+00:00"
    marks = "WHERE status = 'in_progress' AND key LIKE"
    if store.startswith("postgres"):
        import psycopg

        with psycopg.connect(store, autocommit=True) as pg:
            pg.execute(
                "UPDATE keel.spend SET lease_expires_at = 1 "
                "WHERE run_id = %s AND status = 'reserved'",
                (run_id,),
            )
            pg.execute(
                f"UPDATE keel.idempotency SET lease_expires_at = %s {marks} %s",
                (old, run_id + ":%"),
            )
        return
    lite = sqlite3.connect(store, isolation_level=None, timeout=5)
    try:
        lite.execute(
            "UPDATE spend SET lease_expires_at = 1 WHERE run_id = ? AND status = 'reserved'",
            (run_id,),
        )
        lite.execute(f"UPDATE idempotency SET lease_expires_at = ? {marks} ?", (old, run_id + ":%"))
    finally:
        lite.close()


def _rows(store: str, run_id: str) -> list[tuple[str, str, float]]:
    with SpendLedger(store) as ledger:
        return sorted(
            (str(row.step_key).partition("#")[2], row.status, row.cost_usd)
            for row in ledger.rows(run_id)
            if row.status != "released"
        )


class Second(Call):
    """The second worker: it waits inside its call until the first worker has gone on."""

    def __init__(self, first: Call) -> None:
        super().__init__(first.store, lambda: None, first.lease)
        self.run_id = first.run_id
        self.entered, self.go = threading.Event(), threading.Event()
        self.said: Any = None

    def paid(self) -> None:
        self.calls += 1
        self.entered.set()
        assert self.go.wait(20)

    def begin(self, start: Callable[[Call], Any]) -> None:
        def work() -> None:
            try:
                self.said = start(self)
            except BaseException as exc:
                self.said = exc
            finally:
                self.entered.set()

        self.thread = threading.Thread(target=work)
        self.thread.start()
        assert self.entered.wait(20)


@pytest.mark.parametrize("case", CASES)
def test_a_worker_taken_over_after_its_call_stores_nothing_and_is_billed_apart(
    store: str, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    start, answer, charges = CASES[case]
    gaps = Gaps(monkeypatch, store)
    probe = Call(store, lambda: gaps.arm(0, lambda: None))
    start(probe)
    gaps.disarm()
    wrong: list[str] = []
    taken = 0
    for at in range(1, len(gaps.seen) + 1):
        first = Call(store, lambda: None)
        second = Second(first)

        def take(first: Call = first, second: Second = second) -> None:
            _run_out(store, first.run_id)
            second.begin(start)

        first.arm = lambda at=at, take=take: gaps.arm(at, take)
        try:
            said: Any = start(first)
        except (HoldLost, Fenced) as exc:
            said = exc
        gaps.disarm()
        place = f"{at}. before {gaps.seen[-1][:60]!r}"
        during = _rows(store, first.run_id)
        second.go.set()
        second.thread.join(20)
        after = _rows(store, first.run_id)
        if second.calls == 0:
            # The first worker's result was stored by then: it stands, and is charged once.
            if said != answer or len(after) != charges:
                wrong.append(f"{place}: {said!r}, {after}")
            continue
        taken += 1
        cost = after[0][2] if after else 0.0
        held = [("", "reserved"), ("late", "settled")][: 2 * charges]
        if charges and [row[:2] for row in during] != held:
            wrong.append(f"{place}: while the second ran {during}")
        if not isinstance(said, (HoldLost, Fenced)) or second.said != answer:
            wrong.append(f"{place}: first {said!r}, second {second.said!r}")
        if after != [("", "settled", cost), ("late", "settled", cost)][: 2 * charges]:
            wrong.append(f"{place}: at the end {after}")
    assert taken
    assert not wrong, "\n" + "\n".join(wrong)


def test_a_worker_taken_over_while_it_encodes_its_result_stores_nothing(store: str) -> None:
    """``encode`` is the caller's and can take any time, after the function has returned."""

    first = Call(store, lambda: None)
    second = Second(first)

    def tool(call: Call) -> Any:
        def encode(value: dict[str, str]) -> dict[str, str]:
            if call is first:
                _run_out(store, call.run_id)
                second.begin(tool)
            return {**value, "by": "second" if call is second else "first"}

        return sync_tool(call, **PRICED, encode=encode, decode=lambda value: value)

    with pytest.raises(HoldLost):
        tool(first)
    assert _rows(store, first.run_id) == [("", "reserved", 0.01), ("late", "settled", 0.01)]
    second.go.set()
    second.thread.join(20)
    assert _rows(store, first.run_id) == [("", "settled", 0.01), ("late", "settled", 0.01)]
    assert tool(first) == {"sent": "ana", "by": "second"}


@pytest.mark.parametrize("tool_cost", [2.0, None], ids=["repriced", "as it was"])
def test_a_reservation_that_runs_out_during_a_claim_is_not_taken_past_the_cap(
    store: str, monkeypatch: pytest.MonkeyPatch, tool_cost: float | None
) -> None:
    """The claim first looks at the row, then takes it. A lease that runs out in between was
    counted as live by the look, which checked no cap for it."""

    run_id = Call(store, lambda: None).run_id
    with SpendLedger(store) as ledger:
        row_id = ledger.reserve_within(
            account_cap=float("inf"),
            spend_cap=1.0 if tool_cost else 5.0,
            run_id=run_id,
            provider="tool",
            model="t",
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.5 if tool_cost else 2.0,
            step_key="s",
            owner_token="first",
            lease_seconds=60,
        )
        real = ledger._conn.execute
        looked: list[str] = []

        def execute(sql: str, params: Any = ()) -> Any:
            found = real(sql, params)
            if not looked and sql.startswith("SELECT") and "FROM spend WHERE id" in sql:
                looked.append(sql)
                real("UPDATE spend SET lease_expires_at = 1 WHERE id = ?", (row_id,))
            return found

        monkeypatch.setattr(ledger._conn, "execute", execute)
        owned = ledger.claim(
            row_id, "s", "second", 60, spend_cap=1.0, run_id=run_id, tool_cost=tool_cost
        )
        monkeypatch.undo()
        assert looked and not owned
        assert ledger.row_state(row_id)[:2] == ("reserved", "first")


def test_a_model_call_that_times_out_after_a_takeover_is_billed_at_its_estimate(store: str) -> None:
    """The provider may have billed it, whoever holds the step by then."""

    run_id = Call(store, lambda: None).run_id

    async def late(request: CompletionRequest) -> str:
        _run_out(store, run_id)
        with SpendLedger(store) as other:
            held = other.reserved(run_id, f"{run_id}:one")
            assert held is not None
            assert other.claim(held.id, f"{run_id}:one", "second", 60, spend_cap=5, run_id=run_id)
        raise TimeoutError

    request = CompletionRequest(messages=[Message(role="user", content="hi")], step="one")
    once = RetryPolicy(max_attempts=1)
    with wrap(late, spend_cap=5, store=store, run_id=run_id, retry_policy=once) as model:
        with pytest.raises(TimeoutError):
            asyncio.run(model.complete(request))
    with SpendLedger(store) as ledger:
        rows = sorted(ledger.rows(run_id), key=lambda row: row.id)
    assert len(rows) == 2, "the call that timed out is not billed"
    row, billed = rows
    assert (row.status, billed.status) == ("reserved", "settled")
    assert billed.cost_usd == row.cost_usd > 0


class _Overloaded(Exception):
    status_code = 529


def test_a_refused_call_that_replays_the_new_owners_reply_is_not_billed(store: str) -> None:
    """Its retry finds the step answered, so it made no call that a provider bills."""

    run_id = Call(store, lambda: None).run_id
    request = CompletionRequest(messages=[Message(role="user", content="hi")], step="one")
    asked: list[str] = []

    async def second(request: CompletionRequest) -> Completion:
        return Completion("the new owner's", input_tokens=8, output_tokens=9)

    def takes_over() -> None:
        with wrap(second, spend_cap=5, store=store, run_id=run_id) as model:
            asyncio.run(model.complete(request))

    async def first(request: CompletionRequest) -> Completion:
        asked.append("first")
        _run_out(store, run_id)
        # A thread, so it does not run inside this call's context.
        other = threading.Thread(target=takes_over)
        other.start()
        other.join(20)
        raise _Overloaded("529")

    twice = RetryPolicy(max_attempts=2, base_delay=0.0)
    with wrap(first, spend_cap=5, store=store, run_id=run_id, retry_policy=twice) as model:
        reply = asyncio.run(model.complete(request))
    assert (reply.content, asked) == ("the new owner's", ["first"])
    with SpendLedger(store) as ledger:
        rows = ledger.rows(run_id)
    assert [(row.status, row.step_key) for row in rows] == [("settled", f"{run_id}:one")]


@pytest.mark.parametrize("renewal", ["taken over", "gave up"])
def test_a_retry_whose_row_is_lost_sends_nothing(
    store: str, monkeypatch: pytest.MonkeyPatch, renewal: str
) -> None:
    """The new owner has not answered yet, so there is no reply to replay either."""

    run_id = Call(store, lambda: None).run_id
    key = f"{run_id}:one"
    asked: list[str] = []

    async def first(request: CompletionRequest) -> Completion:
        asked.append("first")
        if len(asked) > 1:
            return Completion("unreserved", input_tokens=8, output_tokens=9)
        if renewal == "gave up":
            monkeypatch.setattr(SpendLedger, "renew_hold", lambda *args: False)
        else:
            _run_out(store, run_id)
            with SpendLedger(store) as other:
                row = other.reserved(run_id, key)
                assert row is not None
                assert other.claim(row.id, key, "second", 60, spend_cap=5, run_id=run_id)
        raise _Overloaded("529")

    request = CompletionRequest(messages=[Message(role="user", content="hi")], step="one")
    thrice = RetryPolicy(max_attempts=3, base_delay=0.0)
    with wrap(first, spend_cap=5, store=store, run_id=run_id, retry_policy=thrice) as model:
        with pytest.raises(HoldLost, match="not called"):
            asyncio.run(model.complete(request))
        monkeypatch.undo()
    assert asked == ["first"]
    with SpendLedger(store) as ledger:
        rows = ledger.rows(run_id)
    left = "reserved" if renewal == "taken over" else "released"
    assert [(row.status, row.step_key) for row in rows] == [(left, key)]


@pytest.mark.parametrize("ends", ["taken over", "renewal gave up", "store away"])
def test_a_call_that_ends_before_the_model_is_called_is_not_billed(
    store: str, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    run_id = Call(store, lambda: None).run_id
    key = f"{run_id}:one"
    asked: list[str] = []
    renew = SpendLedger.renew_hold

    async def answer(request: CompletionRequest) -> Completion:
        asked.append("model")
        return Completion("hi", input_tokens=8, output_tokens=9)

    def lost(self: SpendLedger, row_id: int, token: str, lease_seconds: float) -> bool:
        if ends == "renewal gave up":
            return False
        _run_out(store, run_id)
        with SpendLedger(store) as other:
            assert other.claim(row_id, key, "second", 60, spend_cap=5, run_id=run_id)
        return renew(self, row_id, token, lease_seconds)

    def away(*args: object) -> None:
        raise StoreUnavailable("away")

    request = CompletionRequest(messages=[Message(role="user", content="hi")], step="one")
    once = RetryPolicy(max_attempts=1)
    with wrap(answer, spend_cap=5, store=store, run_id=run_id, retry_policy=once) as model:
        if ends == "store away":
            monkeypatch.setattr(store_layers, "read_checkpoint", away)
        else:
            monkeypatch.setattr(SpendLedger, "renew_hold", lost)
        with pytest.raises(StoreUnavailable if ends == "store away" else HoldLost):
            asyncio.run(model.complete(request))
        monkeypatch.undo()
    assert asked == []
    with SpendLedger(store) as ledger:
        rows = ledger.rows(run_id)
    left = "reserved" if ends == "taken over" else "released"
    assert [(row.status, row.step_key) for row in rows] == [(left, key)]
