"""A Postgres connection lost inside a transaction: whose write it was decides what follows.

A write of Keel's own runs again from its start. A caller's transaction raises, and nothing sent
after the loss is stored without what came before it. When no server can say whether a ``COMMIT``
landed, Keel says that too.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from typing import Any

import pytest

from keel import StoreUnavailable
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.events import Event, EventLog
from keel.store.idempotency import Idempotency
from keel.store.pgconn import PgConnection, write_lock_args
from keel.store.renewal import lock_wait_until
from postgres_dsn import require_postgres

psycopg = pytest.importorskip("psycopg")


@pytest.fixture
def store() -> Iterator[Store]:
    with Store(require_postgres(), policy=None) as opened:
        _sql("DROP TABLE IF EXISTS keel.mine")
        _sql("CREATE TABLE keel.mine (id integer PRIMARY KEY, v text)")
        _sql("INSERT INTO keel.mine VALUES (1, 'first')")
        yield opened
        _sql("DROP TABLE keel.mine")


def _sql(sql: str, params: Any = ()) -> list[tuple[Any, ...]]:
    with psycopg.connect(require_postgres(), autocommit=True) as conn:
        found = conn.execute(sql, params)
        return found.fetchall() if found.description else []


def _cut(conn: Any) -> None:
    _sql("SELECT pg_terminate_backend(%s, 5000)", (conn._conn.info.backend_pid,))


def _mine() -> list[tuple[Any, ...]]:
    return _sql("SELECT id, v FROM keel.mine ORDER BY id")


def _cut_once(monkeypatch: pytest.MonkeyPatch, at: Callable[[str], bool], sent: bool) -> list[str]:
    """Cut the session at the first statement ``at`` holds for: before it is sent, or after."""

    cut: list[str] = []
    real = PgConnection._dispatch

    def dispatch(self: PgConnection, text: str, params: Any = ()) -> Any:
        now = not cut and at(text)
        was = self._open
        if now:
            cut.append(text)
            if not sent:
                _cut(self)
        answer = real(self, text, params)
        if now and sent:
            _cut(self)
            # The statement was lost on the wire, so the connection never saw it end.
            self._open = was
            raise psycopg.OperationalError("the connection was lost")
        return answer

    monkeypatch.setattr(PgConnection, "_dispatch", dispatch)
    return cut


def test_nothing_after_a_loss_the_caller_caught_is_stored(store: Store) -> None:
    with pytest.raises(StoreUnavailable), store.transaction() as conn:
        conn.execute("INSERT INTO mine VALUES (2, 'before')")
        _cut(conn)
        for number in (3, 4):
            with pytest.raises(StoreUnavailable, match="nothing of it was"):
                conn.execute("INSERT INTO mine VALUES (?, 'after')", (number,))
    assert _mine() == [(1, "first")]
    with store.transaction() as conn:
        conn.execute("INSERT INTO mine VALUES (5, 'later')")
    assert _mine() == [(1, "first"), (5, "later")]


def test_a_block_that_raises_its_own_error_after_a_loss_stores_nothing(store: Store) -> None:
    with pytest.raises(KeyError), store.transaction() as conn:
        _cut(conn)
        with pytest.raises(StoreUnavailable):
            conn.execute("INSERT INTO mine VALUES (2, 'before')")
        with pytest.raises(StoreUnavailable):
            conn.execute("INSERT INTO mine VALUES (3, 'after')")
        raise KeyError("mine")
    assert _mine() == [(1, "first")]


def test_a_callers_update_is_not_sent_again_over_a_later_one(store: Store) -> None:
    with pytest.raises(StoreUnavailable), store.transaction() as conn:
        conn.execute("UPDATE mine SET v = 'ours' WHERE id = 1")
        _cut(conn)
        _sql("UPDATE keel.mine SET v = 'theirs' WHERE id = 1")
    assert _mine() == [(1, "theirs")]


def test_an_id_given_out_in_a_lost_transaction_names_no_row(store: Store) -> None:
    given: list[Any] = []
    with pytest.raises(StoreUnavailable), store.transaction() as conn:
        given.append(
            conn.execute(
                "INSERT INTO events(event_id, entity, field, value, effective_at, recorded_at, "
                "source) VALUES ('lost-id', 'a', 'b', 'c', 'd', 'e', 'f')"
            ).lastrowid
        )
        _cut(conn)
    assert given[0]
    assert _sql("SELECT seq FROM keel.events WHERE event_id = 'lost-id'") == []


@pytest.mark.parametrize("sent", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("word", ["INSERT", "COMMIT"])
def test_a_write_of_keels_own_runs_again_and_is_stored_once(
    store: Store, monkeypatch: pytest.MonkeyPatch, word: str, sent: bool
) -> None:
    event = Event(
        event_id=f"own-{word}-{sent}",
        entity="run",
        field="a",
        value="b",
        effective_at=store.clock(),
        recorded_at=store.clock(),
        source="test",
    )
    cut = _cut_once(monkeypatch, lambda text: text.startswith(word), sent)
    EventLog(store).append(event)
    assert cut
    assert len(_sql("SELECT 1 FROM keel.events WHERE event_id = %s", (event.event_id,))) == 1


def test_the_callback_of_once_is_never_called_twice(store: Store) -> None:
    calls: list[int] = []

    def pay(conn: Any) -> dict[str, int]:
        calls.append(1)
        conn.execute("INSERT INTO mine VALUES (2, 'paid')")
        _cut(conn)
        return {"n": len(calls)}

    key = f"once-{time.time_ns()}"
    with pytest.raises(StoreUnavailable):
        Idempotency(store).once(key, pay)
    assert calls == [1]
    assert _mine() == [(1, "first")]


@pytest.mark.parametrize("landed", [False, True], ids=["not landed", "landed"])
def test_another_server_cannot_say_whether_a_commit_landed(
    store: Store, monkeypatch: pytest.MonkeyPatch, landed: bool
) -> None:
    """A standby promoted meanwhile numbers transactions of its own with the same ids."""

    real = PgConnection._ask_server
    asked: list[Any] = []

    def ask(self: PgConnection) -> Any:
        answer = real(self)
        asked.append(answer)
        # The new session is on the same system, one timeline on.
        return answer if len(asked) == 1 else (answer[0], "0000000F")

    monkeypatch.setattr(PgConnection, "_ask_server", ask)
    cut = _cut_once(monkeypatch, lambda text: text == "COMMIT", landed)
    with pytest.raises(StoreUnavailable, match="landed is not known"):
        with store.transaction() as conn:
            conn.execute("INSERT INTO mine VALUES (2, 'which')")
    assert cut and len(asked) == 2 and asked[0][0]
    assert _mine() == ([(1, "first"), (2, "which")] if landed else [(1, "first")])


def test_a_write_whose_commit_no_server_can_answer_for_is_not_run_again(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    servers = iter([("one", "1"), ("two", "1")])
    monkeypatch.setattr(PgConnection, "_ask_server", lambda self: next(servers))
    _cut_once(monkeypatch, lambda text: text == "COMMIT", True)
    idem, key = Idempotency(store), f"kept-{time.time_ns()}"
    with pytest.raises(StoreUnavailable, match="landed is not known"):
        idem.keep(key, {"n": 1})


def _hold_the_write_lock() -> Any:
    holder = psycopg.connect(require_postgres())
    holder.execute("SELECT pg_advisory_xact_lock(%s, %s)", write_lock_args("keel"))
    return holder


def test_one_wait_covers_the_whole_recovery_with_its_locks(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "1")
    idem, holders = Idempotency(store), []

    def lock_it(text: str) -> bool:
        if not text.startswith("INSERT INTO idempotency"):
            return False
        holders.append(None)
        return len(holders) == 1

    _cut_once(monkeypatch, lock_it, False)
    real = PgConnection._reconnect

    def reconnect(self: PgConnection) -> None:
        if holders == [None]:
            holders[0] = _hold_the_write_lock()
        real(self)

    monkeypatch.setattr(PgConnection, "_reconnect", reconnect)
    began = time.monotonic()
    try:
        with pytest.raises(StoreUnavailable):
            idem.keep(f"late-{time.time_ns()}", {"n": 1})
        # The lock is held for good, and its own limit is 20 seconds.
        assert time.monotonic() - began < 5
    finally:
        holders[0].close()


def test_a_connection_attempt_gets_only_the_time_that_is_left(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "3")
    allowed: list[int] = []

    def refused(*args: Any, **options: Any) -> Any:
        allowed.append(options["connect_timeout"])
        raise psycopg.OperationalError("connection refused")

    with store.transaction() as conn:
        pass
    monkeypatch.setattr(conn, "_connect", refused)
    _cut(conn)
    with pytest.raises(StoreUnavailable):
        store.fetchall("SELECT 1 AS one")
    assert allowed and max(allowed) <= 3 and allowed[-1] == 1


def test_a_renewal_gives_up_within_its_lease_while_the_server_is_away(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = f"renew-{time.time_ns()}"
    with SpendLedger(store.path) as ledger:
        row = ledger.reserve_within(
            account_cap=float("inf"),
            spend_cap=1.0,
            run_id=run_id,
            provider="tool",
            model="t",
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.1,
            step_key=f"{run_id}:s",
            owner_token="me",
            lease_seconds=1.5,
        )

        def refused(*args: Any, **options: Any) -> Any:
            raise psycopg.OperationalError("connection refused")

        monkeypatch.setattr(ledger._conn, "_connect", refused)
        _cut(ledger._conn)
        ended = threading.Event()

        def renew() -> None:
            try:
                ledger.renew_hold(row, "me", 1.5)
            except StoreUnavailable:
                pass
            ended.set()

        # The store's own wait is 30 seconds.
        threading.Thread(target=renew, daemon=True).start()
        assert ended.wait(4)


@pytest.mark.parametrize("sql", ["SAVEPOINT a", "savepoint a", "ROLLBACK TO a", "RELEASE a"])
def test_a_callers_savepoint_is_refused(store: Store, sql: str) -> None:
    """Keel's own savepoint around each statement would undo it, or be undone by it."""

    with store.transaction() as conn:
        conn.execute("INSERT INTO mine VALUES (2, 'kept')")
        with pytest.raises(ValueError, match="does not work in a Keel transaction"):
            conn.execute(sql)
    assert _mine() == [(1, "first"), (2, "kept")]


def test_a_server_that_crashed_cannot_say_whether_a_commit_landed(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a crash restart the server gives the id of a transaction that never reached the
    disk to another one. Its system id and timeline stay the same, and its statistics are
    reset; here a view of the new session's own says so."""

    real = PgConnection._reconnect

    def reconnect(self: PgConnection) -> None:
        real(self)
        self._conn.execute(
            "CREATE TEMP VIEW pg_stat_bgwriter AS SELECT clock_timestamp() AS stats_reset"
        )

    monkeypatch.setattr(PgConnection, "_reconnect", reconnect)
    _cut_once(monkeypatch, lambda text: text == "COMMIT", True)
    with pytest.raises(StoreUnavailable, match="landed is not known"):
        Idempotency(store).keep(f"crash-{time.time_ns()}", {"n": 1})


class _Standby:
    """A session on a standby: reads work, and a transaction that writes is refused."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw

    def execute(self, sql: Any, *args: Any, **options: Any) -> Any:
        if "txid_current" in str(sql):
            raise psycopg.errors.ReadOnlySqlTransaction("cannot assign a transaction id")
        return self._raw.execute(sql, *args, **options)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


def _promoted_after(monkeypatch: pytest.MonkeyPatch, sessions: float) -> list[int]:
    """The first ``sessions`` new sessions are on a standby that is not promoted yet."""

    real, opened = PgConnection._reconnect, []

    def reconnect(self: PgConnection) -> None:
        real(self)
        opened.append(1)
        if len(opened) <= sessions:
            self._conn = _Standby(self._conn)  # type: ignore[assignment]

    monkeypatch.setattr(PgConnection, "_reconnect", reconnect)
    return opened


@pytest.mark.parametrize("read_first", [False, True], ids=["a write", "a read, then a write"])
def test_a_write_waits_for_a_standby_that_is_not_promoted_yet(
    store: Store, monkeypatch: pytest.MonkeyPatch, read_first: bool
) -> None:
    opened = _promoted_after(monkeypatch, 3)
    idem, key = Idempotency(store), f"standby-{time.time_ns()}"
    _cut(store._conn)
    if read_first:
        assert store.fetchall("SELECT 1 AS one")
    idem.keep(key, {"n": 1})
    assert len(opened) == 4
    assert idem.keep(key, {"n": 2}).value == {"n": 1}


def test_a_commit_lost_to_a_standby_has_an_unknown_outcome(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "1")
    _promoted_after(monkeypatch, float("inf"))
    _cut_once(monkeypatch, lambda text: text == "COMMIT", True)
    with pytest.raises(StoreUnavailable, match="landed is not known"):
        Idempotency(store).keep(f"standby-{time.time_ns()}", {"n": 1})


def test_a_read_only_server_met_without_a_loss_raises_at_once(store: Store) -> None:
    store._conn._conn = _Standby(store._conn._conn)
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        Idempotency(store).keep(f"standby-{time.time_ns()}", {"n": 1})


@pytest.mark.parametrize("bounded", [False, True])
def test_a_lost_commit_behind_a_held_lock_does_not_say_that_nothing_was_written(
    store: Store, monkeypatch: pytest.MonkeyPatch, bounded: bool
) -> None:
    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "1")
    _cut_once(monkeypatch, lambda text: text == "COMMIT", True)
    real, holders = PgConnection._reconnect, []

    def reconnect(self: PgConnection) -> None:
        if not holders:
            holders.append(_hold_the_write_lock())
        real(self)

    monkeypatch.setattr(PgConnection, "_reconnect", reconnect)
    until = lock_wait_until(time.monotonic() + 1) if bounded else nullcontext()
    try:
        with pytest.raises(StoreUnavailable) as told, until:
            Idempotency(store).keep(f"held-{time.time_ns()}", {"n": 1})
    finally:
        holders[0].close()
    assert "landed is not known" in str(told.value)
    assert "Nothing" not in str(told.value)
