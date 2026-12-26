"""Postgres-only store behaviour: sessions, locks, schemas, roles and an unavailable server.

What a run or a server does on any store is tested once per backend in the files for that
behaviour; this file keeps what only Postgres has.
"""

import asyncio
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest
from examples.serve_tasks import note_task
from psycopg.conninfo import conninfo_to_dict
from tests.serve_cases import _cancel
from tests.serve_support import (
    _APP,
    _call,
    _closed_port,
    _exchange,
    _free_port,
    _hold_claims,
    _pool,
    _popen_serve,
    _post,
    _serve_env,
    _stop_proc,
    _until,
    _wait_ready,
)
from tests.serve_tasks import DemoService as Service
from tests.support import request_of

from keel import (
    App,
    FakeLLM,
    MissingExtra,
    ScriptedTurn,
    Step,
    StoreUnavailable,
    Tool,
    approve,
    cli,
    due_waits,
    list_runs,
    run,
    run_report,
    run_status,
)
from keel import signal as send_signal
from keel.errors import BudgetExceeded
from keel.ops.readmodel import load_graph
from keel.runtime.drain import clear_drain
from keel.runtime.queue import job_key
from keel.spend.ledger import SpendLedger
from keel.store.catalog import TABLES, SchemaMismatch
from keel.store.db import Store
from keel.store.dialect import store_failure
from keel.store.events import Event, EventLog
from keel.store.idempotency import Idempotency
from keel.store.pgconn import PgConnection
from keel.store.readonly import open_readonly
from keel.store.traces import TraceLog
from postgres_dsn import require_postgres

psycopg = pytest.importorskip("psycopg")

_SETTINGS = ("keepalives", "keepalives_idle", "keepalives_interval", "keepalives_count")
_SETTINGS = (*_SETTINGS, "tcp_user_timeout")
_DEFAULT_SETTINGS = {
    "keepalives": "1",
    "keepalives_idle": "10",
    "keepalives_interval": "3",
    "keepalives_count": "3",
    "tcp_user_timeout": "20000",
}
_NOWHERE = "postgresql://keel@127.0.0.1/nope"


class _Refused(Exception):
    pass


def _refusing(seen: list[str]):
    def connect(conninfo: str, **kwargs: object) -> object:
        seen.append(conninfo)
        raise _Refused

    return connect


def _asked(conninfo: str) -> dict[str, str]:
    sent = conninfo_to_dict(conninfo)
    return {name: str(sent[name]) for name in _SETTINGS if name in sent}


@pytest.mark.parametrize(
    ("seconds", "url", "expected"),
    [
        pytest.param(None, _NOWHERE, _DEFAULT_SETTINGS, id="default-inside-the-lease"),
        pytest.param(
            "6",
            _NOWHERE,
            {
                "keepalives": "1",
                "keepalives_idle": "3",
                "keepalives_interval": "1",
                "keepalives_count": "3",
                "tcp_user_timeout": "6000",
            },
            id="follows-the-variable",
        ),
        pytest.param("0", _NOWHERE, {}, id="zero-sets-nothing"),
        pytest.param(
            None,
            f"{_NOWHERE}?keepalives=0&tcp_user_timeout=0",
            {**_DEFAULT_SETTINGS, "keepalives": "0", "tcp_user_timeout": "0"},
            id="the-url-keeps-what-it-names",
        ),
    ],
)
def test_a_session_asks_for_keepalives_and_a_user_timeout(
    seconds: str | None, url: str, expected: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    if seconds is None:
        monkeypatch.delenv("KEEL_PG_DEAD_PEER_SECONDS", raising=False)
    else:
        monkeypatch.setenv("KEEL_PG_DEAD_PEER_SECONDS", seconds)
    seen: list[str] = []
    with pytest.raises(_Refused):
        PgConnection(url, connect=_refusing(seen), retry_sleep=0)
    assert _asked(seen[0]) == expected


def test_a_bad_dead_peer_time_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KEEL_PG_DEAD_PEER_SECONDS", "soon")
    with pytest.raises(ValueError, match="KEEL_PG_DEAD_PEER_SECONDS must be zero or more"):
        PgConnection(_NOWHERE, connect=_refusing([]), retry_sleep=0)


@pytest.mark.parametrize("opener", ["grants --apply", "serve store probe"])
def test_the_grants_and_the_serve_probe_sessions_carry_the_settings(
    opener: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from keel.serve.options import probe_postgres
    from keel.store.migrate import _apply

    monkeypatch.delenv("KEEL_PG_DEAD_PEER_SECONDS", raising=False)
    seen: list[str] = []
    monkeypatch.setattr(psycopg, "connect", _refusing(seen))
    if opener == "grants --apply":
        with pytest.raises(_Refused):
            _apply(_NOWHERE, ["SELECT 1"])
    else:
        # The probe turns any connect error into one line of its own.
        with pytest.raises(Exception, match="cannot connect to the store"):
            probe_postgres(_NOWHERE)
    assert _asked(seen[0]) == _DEFAULT_SETTINGS


@pytest.fixture
def pg_db() -> Iterator[str]:
    """A database of its own, dropped afterwards."""

    admin_dsn = require_postgres()
    name = f"keel_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    try:
        yield f"{admin_dsn.rpartition('/')[0]}/{name}"
    finally:
        with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_the_store_ledger_and_reader_sessions_carry_the_settings(
    pg_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KEEL_PG_DEAD_PEER_SECONDS", raising=False)
    store = Store(pg_db)
    ledger = SpendLedger(pg_db, policy=None)
    reader = open_readonly(pg_db)
    try:
        sessions = {
            "store": store._conn._conn,
            "ledger": ledger._conn._conn,
            "reader": reader._conn,
        }
        seen = {
            name: {k: conn.info.get_parameters().get(k) for k in _SETTINGS}
            for name, conn in sessions.items()
        }
    finally:
        reader.close()
        ledger.close()
        store.close()
    assert seen == dict.fromkeys(("store", "ledger", "reader"), _DEFAULT_SETTINGS)


_ROLE_PASSWORD = "search-path-test"


@pytest.fixture
def role_store() -> Iterator[tuple[str, str]]:
    """A database owned by a new login role that has a decoy schema named after itself."""

    admin_dsn = require_postgres()
    name = f"keel_sp_{uuid.uuid4().hex[:10]}"
    admin = psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2)
    admin.execute(f"CREATE ROLE \"{name}\" LOGIN PASSWORD '{_ROLE_PASSWORD}'")
    admin.execute(f'CREATE DATABASE "{name}" OWNER "{name}"')
    parts = urlsplit(admin_dsn)
    netloc = f"{name}:{_ROLE_PASSWORD}@{parts.hostname or '127.0.0.1'}"
    store = urlunsplit(
        (parts.scheme, netloc + (f":{parts.port}" if parts.port else ""), f"/{name}", "", "")
    )
    try:
        with psycopg.connect(store, autocommit=True, connect_timeout=2) as conn:
            conn.execute(f'CREATE SCHEMA "{name}"')
            for table in (*TABLES, "schema_migrations"):
                conn.execute(f'CREATE TABLE "{name}"."{table}" (decoy INTEGER)')
            assert conn.execute("SHOW search_path").fetchone()[0] == '"$user", public'
        yield store, name
    finally:
        admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.execute(f'DROP ROLE "{name}"')
        admin.close()


@pytest.mark.parametrize("schema", [None, "work"])
def test_the_role_schema_is_never_read_or_written(
    role_store: tuple[str, str], schema: str | None
) -> None:
    store, role = role_store
    app = App(
        name="ship",
        goal="Ship the laptop",
        steps=(
            Step("look", tool="look", system="crm", access="read"),
            Step("plan"),
            Step("shipped", wait=True, timeout=3600),
            Step("ok", approval=True),
            Step("write"),
        ),
        tools=(Tool("look", lambda: "in stock"),),
        store=store,
        model=lambda step: f"{step.step} after {sorted(step.prior)}",
        schema=schema,
        call_cost=0.01,
        tool_allow={"crm:read"},
    )
    assert app.run("r-1").status == "waiting"
    send_signal(store, "r-1", "shipped", {"tracking": "1Z"}, schema=schema)
    assert app.run("r-1").waiting_on.step == "ok"
    assert due_waits(store, schema=schema) == []
    request = request_of(store, "r-1", "ok", schema=schema)
    approve(store, "r-1", "ok", by="lead", schema=schema, request=request)
    done = app.run("r-1")
    assert done.status == "done"
    assert done.outputs["write"]["text"] == "write after ['look', 'ok', 'plan', 'shipped']"
    status = run_status(store, "r-1", schema=schema)
    assert (status.status, status.settled) == ("done", 2)
    assert run_report(store, "r-1", schema=schema)["status"] == "done"
    with psycopg.connect(store, autocommit=True, connect_timeout=2) as conn:
        for table in (*TABLES, "schema_migrations"):
            assert conn.execute(f'SELECT count(*) FROM "{role}"."{table}"').fetchone()[0] == 0


def _reserve(ledger: SpendLedger, cost: float = 0.25) -> int:
    return ledger.reserve(
        run_id="r", provider="fake", model="m", input_tokens=1, output_tokens=1, cost_usd=cost
    )


def _insert(conn, run_id: str, parent: str | None = "1") -> None:
    conn.execute("INSERT INTO run_parent(run_id, parent_run_id) VALUES (?, ?)", (run_id, parent))


def _parents(store: Store) -> list[str]:
    return [row["run_id"] for row in store.fetchall("SELECT run_id FROM run_parent ORDER BY 1")]


def test_two_stores_share_spans_events_and_ledger(pg_db: str) -> None:
    with Store(pg_db) as one, Store(pg_db) as two:
        TraceLog(one).open(trace_id="t", span_id="s", parent_id="", kind="run", name="run")
        assert [span.span_id for span in TraceLog(two).spans("t")] == ["s"]
        recorded = Event(
            event_id="ev1",
            entity="contact:c_1",
            field="name",
            value="Dana",
            effective_at=one.clock(),
            recorded_at=one.clock(),
            source="test",
        )
        assert EventLog(one).append(recorded) is True
        assert EventLog(two).append(recorded) is False
        assert two.fetchone("SELECT MAX(seq) AS head FROM events")["head"] == 1
    left, right = SpendLedger(pg_db), SpendLedger(pg_db)
    try:
        row_id = _reserve(left)
        assert right.total() == 0.25
        assert right.rows("r")[0].id == row_id
    finally:
        left.close()
        right.close()


def test_a_failed_statement_or_a_rollback_leaves_nothing_and_the_transaction_usable(
    pg_db: str,
) -> None:
    with Store(pg_db) as one, Store(pg_db) as two:
        with pytest.raises(RuntimeError, match="nope"), one.transaction() as conn:
            _insert(conn, "e2")
            raise RuntimeError("nope")
        with pytest.raises(psycopg.Error), one.transaction() as conn:
            _insert(conn, "gone")
            _insert(conn, "bad", None)
        with one.transaction() as conn:
            _insert(conn, "kept")
            with pytest.raises(psycopg.Error):
                _insert(conn, "bad", None)
            _insert(conn, "also", "2")
        assert _parents(two) == ["also", "kept"]


def test_reserve_within_lets_one_of_two_connections_past_the_cap(pg_db: str) -> None:
    def once(_: int) -> int | None:
        ledger = SpendLedger(pg_db)
        try:
            return ledger.reserve_within(
                account_cap=1.0,
                spend_cap=1.0,
                run_id="r",
                provider="fake",
                model="m",
                input_tokens=1,
                output_tokens=1,
                cost_usd=0.6,
            )
        except BudgetExceeded:
            return None
        finally:
            ledger.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(once, (1, 2)))
    assert sorted(item is None for item in results) == [False, True]


def test_a_bare_write_waits_for_an_open_transaction(pg_db: str) -> None:
    holder, other = SpendLedger(pg_db), SpendLedger(pg_db)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def hold() -> None:
        holder._conn.execute("BEGIN IMMEDIATE")
        started.set()
        assert release.wait(timeout=5)
        holder._conn.execute("COMMIT")

    def sneak() -> None:
        started.wait(timeout=5)
        _reserve(other, 0.6)
        finished.set()

    threads = [threading.Thread(target=hold), threading.Thread(target=sneak)]
    for thread in threads:
        thread.start()
    assert started.wait(timeout=5)
    assert not finished.wait(timeout=0.3)
    release.set()
    for thread in threads:
        thread.join(timeout=5)
    try:
        assert finished.is_set()
        assert other.total() == 0.6
    finally:
        holder.close()
        other.close()


def test_the_core_store_queries_run_on_postgres(pg_db: str) -> None:
    when = datetime(2026, 1, 5, tzinfo=UTC)
    store = Store(pg_db, clock=lambda: when)
    ledger = SpendLedger(pg_db)
    try:
        EventLog(store).append(
            Event(
                event_id="meet",
                entity="run-1",
                field="approval",
                value="yes",
                effective_at=when,
                recorded_at=when,
                source="test",
            )
        )
        first = Idempotency(store).once("t:page", lambda conn: {"n": 1})
        replay = Idempotency(store).once("t:page", lambda conn: {"n": 2})
        assert (first.replayed, replay.replayed, replay.value) == (False, True, {"n": 1})
        row_id = _reserve(ledger, 0.2)
        ledger.settle(row_id, input_tokens=2, output_tokens=3, cost_usd=0.1)
        assert ledger.total() == 0.1
        # A settled charge is never zeroed; a reserved one that failed is.
        ledger.release(row_id)
        assert ledger.total() == 0.1
        failed = _reserve(ledger, 0.2)
        assert ledger.total() == pytest.approx(0.3)
        ledger.release(failed)
        assert ledger.total() == 0.1
    finally:
        store.close()
        ledger.close()


def test_reservation_leases_seconds_apart_read_exactly(pg_db: str) -> None:
    # Postgres REAL is float4: an epoch rounds to 128-second steps, so one of a live lease 3s
    # ahead and an expired one 3s back reads wrong, unless now sits near a rounding midpoint.
    # Step off the midpoint so the float4 reading is wrong for at least one row.
    def float4(value: float) -> float:
        return struct.unpack("f", struct.pack("f", value))[0]

    for _ in range(10):
        now = time.time()
        if float4(now + 3) <= now or float4(now - 3) > now + 2:
            break
        time.sleep(1)
    with Store(pg_db) as store, store.transaction() as conn:
        for cost, lease in ((1.0, now + 3), (10.0, now - 3)):
            conn.execute(
                "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
                "cost_usd, status, step_key, lease_expires_at) "
                "VALUES ('t', 'lease', 'fake', 'm', 0, 0, ?, 'reserved', ?, ?)",
                (cost, f"lease:{cost}", repr(lease)),
            )
    with open_readonly(pg_db) as reader:
        spend = load_graph(reader, "lease").spend
    assert (spend.reserved, spend.reserved_usd) == (1, 1.0)


def _auth_failure() -> psycopg.OperationalError:
    err = psycopg.OperationalError("password authentication failed for user keel")
    err.sqlstate = "28P01"
    return err


@pytest.mark.parametrize(
    ("error", "tries"),
    [
        pytest.param(lambda: psycopg.OperationalError("connection refused"), 3, id="refused"),
        pytest.param(_auth_failure, 1, id="auth-failure"),
    ],
)
def test_connect_retries_a_refused_session_but_not_an_auth_failure(error, tries: int) -> None:
    calls = {"n": 0}

    def boom(dsn: str, **kwargs: object) -> object:
        calls["n"] += 1
        raise error()

    with pytest.raises(psycopg.OperationalError, match=str(error())):
        PgConnection("postgresql://keel@127.0.0.1:1/nope", connect=boom, retry_sleep=0)
    assert calls["n"] == tries


@pytest.mark.asyncio
async def test_a_connect_retry_does_not_sleep_on_the_event_loop() -> None:
    def boom(dsn: str, **kwargs: object) -> object:
        raise psycopg.OperationalError("connection refused")

    started = asyncio.get_running_loop().time()
    with pytest.raises(RuntimeError, match="event loop"):
        PgConnection("postgresql://postgres@127.0.0.1/nope", connect=boom, retry_sleep=10)
    assert asyncio.get_running_loop().time() - started < 5


def _fail_once(conn, marker: str, error: BaseException):
    """Make the next statement holding ``marker`` raise ``error`` instead of running."""

    calls = {"n": 0}
    original = conn._conn.execute

    def wrapped(statement, params=None, **kwargs):
        if marker in str(statement):
            calls["n"] += 1
            raise error
        return original(statement, params, **kwargs)

    conn._conn.execute = wrapped
    return calls, original


_LOST = psycopg.errors.ConnectionFailure


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param("SELECT 1 AS n", id="a-lost-read"),
        pytest.param(
            "INSERT INTO run_parent(run_id, parent_run_id) VALUES ('a', '1')", id="a-lost-write"
        ),
    ],
)
def test_a_lone_statement_whose_session_is_lost_is_answered_by_a_new_one(
    pg_db: str, statement: str
) -> None:
    with Store(pg_db) as store:
        calls, _original = _fail_once(store._conn, statement.split("(")[0], _LOST("lost"))
        store._conn.execute(statement)
        assert calls["n"] == 1
        assert _parents(store) == ["a"] * statement.startswith("INSERT")


@pytest.mark.parametrize("statement", ["SELECT 1 AS n", "COMMIT", "ROLLBACK"])
def test_a_transaction_whose_session_is_lost_stores_nothing_and_says_so(
    pg_db: str, statement: str
) -> None:
    with Store(pg_db) as store:
        conn = store._conn
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO run_parent(run_id, parent_run_id) VALUES ('b', '1')")
        calls, _original = _fail_once(conn, statement, _LOST("lost"))
        if statement == "ROLLBACK":
            conn.execute(statement)
        else:
            with pytest.raises(StoreUnavailable):
                conn.execute(statement)
        assert calls["n"] == 1
        # Nothing more goes into the block until it is ended.
        conn.execute("ROLLBACK")
        assert _parents(store) == []
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("COMMIT")


def test_a_canceled_statement_is_not_a_lost_session(pg_db: str) -> None:
    with Store(pg_db) as store:
        calls, _original = _fail_once(store._conn, "SELECT 1", psycopg.errors.QueryCanceled("no"))
        with pytest.raises(psycopg.errors.QueryCanceled):
            store._conn.execute("SELECT 1 AS n")
        assert calls["n"] == 1


def test_a_reserve_whose_commit_landed_is_not_sent_again(pg_db: str) -> None:
    ledger = SpendLedger(pg_db)
    original = ledger._conn._conn.execute
    calls = {"inserts": 0, "armed": False}

    def wrapped(statement, params=None, **kwargs):
        text = str(statement)
        if "INSERT INTO spend" in text:
            calls["inserts"] += 1
            calls["armed"] = True
        if text == "COMMIT" and calls["armed"]:
            # The server commits and the reply never comes back.
            original(statement, params, **kwargs)
            calls["armed"] = False
            raise psycopg.OperationalError("connection lost")
        return original(statement, params, **kwargs)

    ledger._conn._conn.execute = wrapped
    try:
        row_id = _reserve(ledger)
        assert calls["inserts"] == 1
        assert ledger.total() == 0.25
        assert [(row.id, row.status) for row in ledger.rows("r")] == [(row_id, "reserved")]
    finally:
        ledger.close()


def test_a_reserve_made_again_returns_the_id_of_the_row_that_is_there(pg_db: str) -> None:
    """The lost insert took a number from the sequence too."""

    with SpendLedger(pg_db) as ledger:
        calls, _original = _fail_once(ledger._conn, "COMMIT", _LOST("lost"))
        first = _reserve(ledger)
        assert calls["n"] == 1
        assert [row.id for row in ledger.rows("r")] == [first]
        assert _reserve(ledger) > first


def test_a_lost_transaction_another_writer_overtook_writes_nothing(pg_db: str) -> None:
    """What it read changed while its session was down."""

    with Store(pg_db) as store, Store(pg_db) as other:
        conn = store._conn
        conn.execute("BEGIN IMMEDIATE")
        read = "SELECT COUNT(*) AS n FROM run_parent"
        assert conn.execute(read).fetchone()["n"] == 0
        conn.execute(_INSERT_A)
        conn._conn.close()
        with other.transaction() as theirs:
            _insert(theirs, "other")
        with pytest.raises(StoreUnavailable):
            conn.execute("COMMIT")
        conn.execute("ROLLBACK")
        assert conn._open is False
        assert _parents(store) == ["other"]


_INSERT_A = "INSERT INTO run_parent(run_id, parent_run_id) VALUES ('a', '1')"


def _writer_can_begin(path: str) -> None:
    with Store(path) as reader:
        reader._conn._conn.execute("SET lock_timeout = '500ms'")
        reader._conn.execute("BEGIN IMMEDIATE")
        reader._conn.execute("ROLLBACK")


@pytest.mark.parametrize(
    "error", [psycopg.errors.CheckViolation("bad row"), KeyboardInterrupt()], ids=type
)
def test_a_write_that_fails_leaves_no_row_and_frees_the_lock(
    pg_db: str, error: BaseException
) -> None:
    with Store(pg_db) as store:
        original = store._conn._conn.execute

        def wrapped(statement, params=None, **kwargs):
            answer = original(statement, params, **kwargs)
            if "INSERT INTO run_parent" in str(statement):
                raise error
            return answer

        store._conn._conn.execute = wrapped
        with pytest.raises(type(error)):
            store._conn.execute(_INSERT_A)
        store._conn._conn.execute = original
        assert _parents(store) == []
        locks = store._conn.execute(
            "SELECT count(*) AS n FROM pg_locks "
            "WHERE locktype = 'advisory' AND classid = 841394007 AND granted "
            "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
        ).fetchone()
        assert int(locks["n"]) == 0
        _writer_can_begin(pg_db)


def test_a_write_whose_commit_fails_leaves_no_row_and_frees_the_lock(pg_db: str) -> None:
    ledger = SpendLedger(pg_db)
    original = ledger._conn._conn.execute

    def wrapped(statement, params=None, **kwargs):
        if str(statement) == "COMMIT":
            raise psycopg.errors.QueryCanceled("cancel")
        return original(statement, params, **kwargs)

    ledger._conn._conn.execute = wrapped
    try:
        with pytest.raises(psycopg.errors.QueryCanceled):
            _reserve(ledger)
        ledger._conn._conn.execute = original
        assert ledger.rows("r") == []
        assert ledger.total() == 0
        _writer_can_begin(pg_db)
    finally:
        ledger.close()


@pytest.mark.parametrize("wakes_into", ["a statement", "the commit"])
def test_a_writer_paused_inside_its_transaction_is_cut_off_and_others_write(
    pg_db: str, monkeypatch: pytest.MonkeyPatch, wakes_into: str
) -> None:
    monkeypatch.setenv("KEEL_PG_IDLE_TRANSACTION_SECONDS", "0.5")
    monkeypatch.setenv("KEEL_PG_LOCK_WAIT_SECONDS", "20")
    paused, other = Store(pg_db), Store(pg_db)
    inside, wake = threading.Event(), threading.Event()
    raised: list[BaseException] = []

    def writer() -> None:
        try:
            with paused.transaction() as conn:
                _insert(conn, "paused")
                inside.set()
                # The process stops here holding the write lock, as SIGSTOP or a long pause
                # would leave it.
                assert wake.wait(30)
                if wakes_into == "a statement":
                    _insert(conn, "paused-2")
        except BaseException as exc:  # noqa: BLE001 - the test reads it below
            raised.append(exc)

    def other_writes() -> None:
        # Both wait for the lock until the server ends the idle transaction, then write.
        other._conn.execute("INSERT INTO run_parent(run_id, parent_run_id) VALUES ('other', '1')")
        with other.transaction() as conn:
            _insert(conn, "other-2")

    thread = threading.Thread(target=writer)
    thread.start()
    assert inside.wait(10)
    others = threading.Thread(target=other_writes)
    others.start()
    others.join(10)
    blocked = others.is_alive()
    wake.set()
    thread.join(10)
    others.join(10)
    try:
        assert not blocked, "the other writer was still waiting for the lock"
        [error] = raised
        assert isinstance(error, StoreUnavailable)
        assert paused._conn._open is False
        # Nothing the paused writer sent was committed.
        assert _parents(other) == ["other", "other-2"]
        # Its store opens a new session for the next write.
        paused._conn.execute("INSERT INTO run_parent(run_id, parent_run_id) VALUES ('after', '1')")
        assert _parents(other) == ["after", "other", "other-2"]
    finally:
        paused.close()
        other.close()


def test_a_writer_that_waits_too_long_for_the_lock_gets_a_retryable_error(
    pg_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_PG_IDLE_TRANSACTION_SECONDS", "0")
    monkeypatch.setenv("KEEL_PG_LOCK_WAIT_SECONDS", "0.3")
    holder, waiter = Store(pg_db), Store(pg_db)
    raised: list[BaseException] = []

    def waits() -> None:
        try:
            waiter._conn.execute("INSERT INTO run_parent(run_id, parent_run_id) VALUES ('w', '1')")
        except psycopg.Error as exc:
            raised.append(exc)
        try:
            with waiter.transaction():
                pass
        except psycopg.Error as exc:
            raised.append(exc)

    try:
        holder._conn.execute("BEGIN IMMEDIATE")
        thread = threading.Thread(target=waits)
        thread.start()
        thread.join(10)
        blocked = thread.is_alive()
        if blocked:
            holder._conn.execute("ROLLBACK")
            thread.join(10)
        assert not blocked, "the waiter was still waiting for the lock"
        assert len(raised) == 2
        for exc in raised:
            # Keel's error, so a step waits for its next start, and still the driver's.
            assert isinstance(exc, StoreUnavailable)
            assert isinstance(exc, psycopg.errors.LockNotAvailable)
        assert "Nothing was written; try again" in str(raised[0])
        # The waiter's session is not left inside a failed transaction.
        assert waiter._conn._open is False
        assert _parents(waiter) == []
        holder._conn.execute("ROLLBACK")
        waiter._conn.execute("INSERT INTO run_parent(run_id, parent_run_id) VALUES ('w', '1')")
        assert _parents(holder) == ["w"]
    finally:
        holder.close()
        waiter.close()


def _stop_inside_the_catalog(monkeypatch: pytest.MonkeyPatch) -> tuple[threading.Event, ...]:
    """Make the next store opened on a thread named ``frozen`` stop inside its catalog
    transaction, holding the catalog's locks, until the returned ``wake`` is set. It does not
    take the quick look that spares a whole store that transaction."""

    import keel.store.catalog as catalog

    inside, wake = threading.Event(), threading.Event()
    applied = catalog._applied

    def stop_here(conn):
        if threading.current_thread().name == "frozen":
            inside.set()
            wake.wait(30)
        return applied(conn)

    looks = catalog._is_whole
    monkeypatch.setattr(
        catalog,
        "_is_whole",
        lambda *args: threading.current_thread().name != "frozen" and looks(*args),
    )
    monkeypatch.setattr(catalog, "_applied", stop_here)
    return inside, wake


def _open_on(name: str, opener, outcome: list[BaseException | None]) -> threading.Thread:
    """Call ``opener`` on a thread named ``name``; append None or what it raised to ``outcome``."""

    def open_store() -> None:
        try:
            opener()
            outcome.append(None)
        except BaseException as exc:  # noqa: BLE001 - the test reads it below
            outcome.append(exc)

    thread = threading.Thread(target=open_store, name=name, daemon=True)
    thread.start()
    return thread


def _while_an_opener_is_frozen(dsn: str, monkeypatch, opener) -> tuple[list, list, float, bool]:
    """Open ``dsn`` on a thread that stops inside the catalog, then run ``opener`` beside it.

    Returns what the frozen and the other opener raised, how long the other took, and whether
    it was still waiting after ten seconds.
    """

    Store(dsn).close()
    inside, wake = _stop_inside_the_catalog(monkeypatch)
    frozen_outcome: list[BaseException | None] = []
    other_outcome: list[BaseException | None] = []
    frozen = _open_on("frozen", lambda: Store(dsn).close(), frozen_outcome)
    try:
        assert inside.wait(10)
        began = time.monotonic()
        other = _open_on("other", opener, other_outcome)
        other.join(10)
        waited = time.monotonic() - began
        still_waiting = other.is_alive()
        assert not wake.is_set()
    finally:
        wake.set()
        frozen.join(10)
    return frozen_outcome, other_outcome, waited, still_waiting


def test_an_opener_stopped_inside_the_catalog_blocks_another_only_up_to_the_wait(
    pg_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_PG_IDLE_TRANSACTION_SECONDS", "0")
    monkeypatch.setenv("KEEL_PG_SCHEMA_LOCK_WAIT_SECONDS", "1")
    frozen, [error], waited, still_waiting = _while_an_opener_is_frozen(
        pg_db, monkeypatch, lambda: Store(pg_db).close()
    )
    assert not still_waiting, "the second opener had no limit on its wait"
    assert isinstance(error, psycopg.errors.LockNotAvailable)
    assert "A migration (keel migrate) may be running" in str(error)
    assert "KEEL_PG_SCHEMA_LOCK_WAIT_SECONDS" in str(error)
    assert 0.9 <= waited < 5
    assert frozen == [None]
    # Nothing is left held: the next open goes straight through.
    Store(pg_db).close()


def test_an_open_inside_a_lock_deadline_waits_for_the_catalog_no_longer_than_the_deadline(
    pg_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lease renewal that opens a store bounds the catalog wait by its own deadline."""

    from keel.store.renewal import lock_wait_until

    monkeypatch.setenv("KEEL_PG_IDLE_TRANSACTION_SECONDS", "0")
    monkeypatch.setenv("KEEL_PG_SCHEMA_LOCK_WAIT_SECONDS", "60")

    def open_within_a_deadline() -> None:
        with lock_wait_until(time.monotonic() + 0.5):
            Store(pg_db).close()

    frozen, [error], _waited, still_waiting = _while_an_opener_is_frozen(
        pg_db, monkeypatch, open_within_a_deadline
    )
    assert not still_waiting, "the opener waited past its deadline"
    assert isinstance(error, psycopg.errors.LockNotAvailable)
    assert frozen == [None]


def test_an_opener_stopped_inside_a_routine_open_lets_others_open_and_then_opens(
    pg_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_PG_IDLE_TRANSACTION_SECONDS", "0.5")
    frozen, opened, _waited, still_waiting = _while_an_opener_is_frozen(
        pg_db, monkeypatch, lambda: Store(pg_db).close()
    )
    assert not still_waiting
    assert opened == [None]
    assert frozen == [None]


@pytest.mark.parametrize("value", ["-1", "soon", "inf"])
def test_a_bad_timeout_setting_is_refused(
    pg_db: str, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("KEEL_PG_LOCK_WAIT_SECONDS", value)
    with pytest.raises(ValueError, match="KEEL_PG_LOCK_WAIT_SECONDS must be zero or more"):
        Store(pg_db)


def test_a_dropped_session_is_reopened_for_the_next_statement(pg_db: str) -> None:
    with Store(pg_db) as store:
        store._conn._conn.close()
        assert int(store.fetchone("SELECT 1 AS n")["n"]) == 1
        store._conn.execute("BEGIN IMMEDIATE")
        store._conn._conn.close()
        with pytest.raises(StoreUnavailable):
            store._conn.execute("SELECT 1 AS n")
        store._conn.execute("ROLLBACK")
        assert store._conn._open is False
        assert int(store.fetchone("SELECT 1 AS n")["n"]) == 1


def _snapshot(path, when: datetime) -> dict[str, object]:
    """Write one of each kind of row, roll back, replay and lease, then read what was kept."""

    store, ledger = Store(path, clock=lambda: when), SpendLedger(path)
    try:
        EventLog(store).append(
            Event(
                event_id="e1",
                entity="c_1",
                field="name",
                value="Dana",
                effective_at=when,
                recorded_at=when,
                source="test",
            )
        )
        TraceLog(store).open(trace_id="t", span_id="s", parent_id="", kind="run", name="run")
        row_id = _reserve(ledger, 0.2)
        ledger.settle(row_id, input_tokens=2, output_tokens=3, cost_usd=0.1)
        with pytest.raises(RuntimeError), store.transaction() as conn:
            _insert(conn, "gone")
            raise RuntimeError("boom")
        with store.transaction() as conn:
            try:
                _insert(conn, "bad", None)
                rejected = False
            except Exception:
                rejected = True
            _insert(conn, "kept")
        idem = Idempotency(store)
        first = idem.once("k", lambda conn: {"n": 1})

        def boom(conn):
            _insert(conn, "rolled")
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            idem.once("bad", boom)
        second = idem.once("k", lambda conn: {"n": 9})
        claim = idem.claim("lease", timedelta(minutes=5))
        blocked = idem.claim("lease", timedelta(minutes=5))
        idem.finish("lease", claim.token, {"ok": True})
        done = idem.claim("lease", timedelta(minutes=5))
        return {
            "events": [
                (row["field"], row["value"])
                for row in store.fetchall("SELECT field, value FROM events ORDER BY seq")
            ],
            "span": TraceLog(store).spans("t")[0].name,
            "spend": ledger.total(),
            "status": ledger.rows("r")[0].status,
            "parents": _parents(store),
            "rejected": rejected,
            "once": (first.value, first.replayed, second.value, second.replayed),
            "lease": (claim.owner, blocked.owner, done.completed, done.result),
        }
    finally:
        store.close()
        ledger.close()


def test_a_fresh_database_migrates_and_matches_sqlite(pg_db: str, tmp_path: Path) -> None:
    when = datetime(2026, 1, 5, tzinfo=UTC)
    with Store(pg_db) as postgres:
        index = "SELECT 1 AS n FROM pg_indexes WHERE indexname = 'events_entity_seq'"
        assert postgres.fetchone(index) is not None
    Store(pg_db).close()
    assert _snapshot(tmp_path / "agent.sqlite", when) == _snapshot(pg_db, when)


PASSWORD = "s3cret-pw"
INSTALL = 'pip install "keel-runtime[postgres]"'
COMMANDS = [
    ["migrate"],
    ["runs", "list"],
    ["runs", "show", "r1"],
    ["runs", "cancel", "r1", "--by", "sam"],
    ["traces", "r1"],
    ["grants", "--apply"],
    ["serve", "--app", "examples.serve_tasks:TASKS"],
]


@pytest.fixture
def no_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import psycopg`` fail, as it does in an install without the postgres extra."""

    monkeypatch.setitem(sys.modules, "psycopg", None)
    # The next import of the Postgres module runs it again, and finds no driver.
    monkeypatch.delitem(sys.modules, "keel.store.pgconn", raising=False)


@pytest.fixture
def refused() -> str:
    """A URL whose port nothing listens on, with a password in it."""

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    return f"postgresql://keel:{PASSWORD}@127.0.0.1:{port}/app"


@pytest.mark.parametrize("command", COMMANDS, ids=" ".join)
def test_command_without_the_driver_prints_the_install_line(
    command: list[str], no_driver: None, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main([*command, "--store", f"postgresql://keel:{PASSWORD}@127.0.0.1:1/app"])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err.count("\n") == 1
    assert captured.err.startswith(f"keel {command[0]}: ")
    # ``keel serve`` checks its store before it starts and words the line itself.
    assert ("keel-runtime[postgres]" if command[0] == "serve" else INSTALL) in captured.err
    assert "Traceback" not in captured.err
    assert PASSWORD not in captured.err


def test_library_calls_without_the_driver_raise_missing_extra(
    no_driver: None, tmp_path: Path
) -> None:
    url = "postgresql://keel@127.0.0.1:1/app"
    calls = {
        "run": lambda: run(
            name="n",
            goal="g",
            steps=(Step("plan", prompt="p"),),
            store=url,
            run_id="r1",
            model=FakeLLM([ScriptedTurn(content="x")]),
        ),
        "run_status": lambda: run_status(url, "r1"),
        "list_runs": lambda: list_runs(url),
        "Store": lambda: Store(url),
        "open_readonly": lambda: open_readonly(url),
    }
    for name, call in calls.items():
        with pytest.raises(MissingExtra) as raised:
            call()
        assert INSTALL in str(raised.value), name
        assert raised.value.extra == "postgres"
        # ``except ImportError`` written before this class existed still matches.
        assert isinstance(raised.value, ImportError)
    # A SQLite store needs no driver.
    Store(tmp_path / "s.sqlite").close()
    assert cli.main(["runs", "list", "--store", str(tmp_path / "s.sqlite")]) == 0


@pytest.mark.parametrize("command", COMMANDS, ids=" ".join)
def test_command_on_a_closed_port_prints_one_line_without_the_password(
    command: list[str], refused: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main([*command, "--store", refused])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.err.count("\n") == 1
    assert captured.err.startswith(f"keel {command[0]}: cannot connect to the store ")
    assert refused.replace(PASSWORD, "***") in captured.err
    assert "Traceback" not in captured.err
    assert PASSWORD not in captured.out + captured.err


def test_store_from_the_environment_is_named_with_its_password_hidden(
    refused: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("KEEL_STORE", refused)
    code = cli.main(["runs", "list"])
    err = capsys.readouterr().err
    assert code == 1
    assert refused.replace(PASSWORD, "***") in err
    assert PASSWORD not in err


@pytest.mark.parametrize(
    "url",
    [
        f"postgresql://keel:{PASSWORD}@127.0.0.1:99999/app",
        f"postgresql://keel:{PASSWORD}@127.0.0.1:nope/app",
        # The driver quotes this password in its own error text.
        "postgresql://keel@127.0.0.1:1/app?password=s3cret pw",
    ],
    ids=["port-out-of-range", "port-not-a-number", "password-with-a-space"],
)
def test_url_the_driver_refuses_prints_one_line_without_the_password(
    url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["migrate", "--store", url])
    err = capsys.readouterr().err
    assert code == 1
    assert err.count("\n") == 1
    assert err.startswith("keel migrate: ")
    assert "Traceback" not in err
    assert "s3cret" not in err


def test_only_a_store_failure_becomes_a_line(refused: str, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = psycopg.errors.LockNotAvailable("the driver text")
    assert store_failure(refused, ValueError("a bug")) is None
    # A statement the driver could not send is a bug in Keel: it keeps its traceback.
    assert store_failure(refused, psycopg.ProgrammingError("two placeholders")) is None
    assert store_failure(None, psycopg.OperationalError("connection failed: refused")) == (
        "cannot connect to the store the Postgres store: OperationalError"
    )
    assert "stopped the command: LockNotAvailable" in str(store_failure(refused, lock))
    assert PASSWORD not in str(store_failure(refused, lock))

    def broken(argv: list[str]) -> int:
        raise ZeroDivisionError("a bug")

    monkeypatch.setitem(cli.COMMANDS, "runs", (broken, "x"))
    with pytest.raises(ZeroDivisionError):
        cli.main(["runs", "list"])


_INSERT_KEY = (
    "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
    "VALUES (?, '', 'completed', NULL, '')"
)


@pytest.fixture
def schemas():
    """Two schema names in the session database, dropped afterwards."""

    dsn = require_postgres()
    names = [f"lock_{uuid.uuid4().hex[:8]}" for _ in range(2)]
    try:
        yield dsn, names
    finally:
        with psycopg.connect(dsn, autocommit=True, connect_timeout=5) as conn:
            for name in names:
                conn.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')


def _write(store: Store, key: str) -> None:
    with store.transaction() as conn:
        conn.execute(_INSERT_KEY, (key,))


def test_the_write_lock_is_per_schema(schemas, monkeypatch) -> None:
    dsn, (one, two) = schemas
    monkeypatch.setenv("KEEL_PG_LOCK_WAIT_SECONDS", "0.5")
    with (
        Store(dsn, policy=None, schema=one) as first,
        Store(dsn, policy=None, schema=one) as second,
        Store(dsn, policy=None, schema=two) as elsewhere,
    ):
        with first.transaction() as held:
            held.execute(_INSERT_KEY, ("first",))
            # Another schema in the same database does not wait: this lock is not let go, so a
            # wait for it would end as the one below does.
            _write(elsewhere, "elsewhere")
            with pytest.raises(psycopg.errors.LockNotAvailable, match="write lock was not free"):
                _write(second, "second")
        # Once the first commits, the second writes and sees its row.
        _write(second, "second")
        keys = [row["key"] for row in second.fetchall("SELECT key FROM idempotency ORDER BY key")]
        assert keys == ["first", "second"]


_SECRET = "serve-secret-pw"


def _with_password(dsn: str, password: str) -> str:
    scheme, rest = dsn.split("://", 1)
    if "@" in rest:
        userinfo, host = rest.rsplit("@", 1)
        return f"{scheme}://{userinfo.split(':', 1)[0]}:{password}@{host}"
    return f"{scheme}://:{password}@{rest}"


@pytest.fixture
def pg_url() -> str:
    """The session database with a password in its URL, which no answer may show."""

    return _with_password(require_postgres(), _SECRET)


def _schema() -> str:
    return "sv" + uuid.uuid4().hex[:8]


def _status(store: str, schema: str, run_id: str):
    return run_status(store, run_id, schema=schema, spend_cap=1.0)


def _no_secret(*blobs: bytes | str, secret: str = _SECRET) -> None:
    for blob in blobs:
        assert secret.encode() not in (blob if isinstance(blob, bytes) else blob.encode())


def _serve(store: str, schema: str, **kwargs) -> tuple[subprocess.Popen, str]:
    port = _free_port()
    return _popen_serve(store, port, schema=schema, **kwargs), f"http://127.0.0.1:{port}"


def _stop(proc: subprocess.Popen) -> bytes:
    out, err = _stop_proc(proc)
    return out + err


def _in_background(
    base: str, payload: dict, box: dict, timeout: float = 15, key: str | None = None
) -> threading.Thread:
    """POST ``payload`` on a thread; ``box[key or run_id]`` gets the answer or what was raised."""

    def post() -> None:
        try:
            box[key or payload["run_id"]] = _post(base, payload, timeout=timeout)
        except Exception as exc:
            box[key or payload["run_id"]] = exc

    thread = threading.Thread(target=post)
    thread.start()
    return thread


def test_postgres_post_get_replay_page_schema_and_cap(pg_url: str) -> None:
    schema = _schema()
    service = Service(pg_url, schema=schema)
    _host, port = service.start()
    base = f"http://127.0.0.1:{port}"
    try:
        status, body = _post(base, {"task": "note", "run_id": "note-1", "input": {}})
        assert (status, body["status"]) == (200, "done")
        assert body["outputs"]["answer"]["text"] == "Noted: Write a one-line note"
        code, raw = _call(base + "/runs/note-1")
        assert (code, json.loads(raw)["settled"]) == (200, 1)
        again, replay = _post(base, {"task": "note", "run_id": "note-1", "input": {}})
        assert (again, replay["replayed"]) == (200, ["answer"])
        calendar, digest = _post(base, {"task": "calendar", "run_id": "cal-1", "input": {}})
        assert calendar == 200
        assert digest["outputs"]["summarise"]["text"] == "Digest: Standup"
        page_code, page = _call(base + "/")
        assert page_code == 200
        assert b"note-1" in page
        assert _status(pg_url, schema, "note-1").settled == 1
        _no_secret(page)
    finally:
        service.stop()
        clear_drain()
    # The same run id in another schema is another run.
    other = _schema()
    second = Service(pg_url, schema=other)
    _host, other_port = second.start()
    try:
        payload = {"task": "note", "run_id": "note-1", "input": {}}
        status, body = _post(f"http://127.0.0.1:{other_port}", payload)
        assert (status, body["replayed"]) == (200, [])
        assert _status(pg_url, other, "note-1").settled == 1
        assert _status(pg_url, schema, "note-1").settled == 1
    finally:
        second.stop()
        clear_drain()
    capped = Service(pg_url, schema=_schema(), account_cap=0.001)
    _host, capped_port = capped.start()
    try:
        payload = {"task": "note", "run_id": "capped", "input": {}}
        status, body = _post(f"http://127.0.0.1:{capped_port}", payload)
        assert (status, body["error"]) == (402, "BudgetExceeded")
        _no_secret(json.dumps(body))
    finally:
        capped.stop()
        clear_drain()


def test_postgres_concurrent_posts_execute_once(pg_url: str) -> None:
    started, release = threading.Event(), threading.Event()
    calls = {"n": 0}

    def model(step) -> str:
        calls["n"] += 1
        started.set()
        assert release.wait(5)
        return step.goal

    service = Service(pg_url, schema=_schema(), tasks={"note": note_task(model)})
    _host, port = service.start()
    base = f"http://127.0.0.1:{port}"
    box: dict = {}
    thread = _in_background(base, {"task": "note", "run_id": "once"}, box, timeout=5)
    try:
        assert started.wait(5)
        status, body = _post(base, {"task": "note", "run_id": "once"})
        assert (status, body["error"]) == (409, "LeaseHeld")
        release.set()
        thread.join(5)
        assert not thread.is_alive()
        assert box["once"][0] == 200
        assert calls["n"] == 1
        assert _status(pg_url, service.schema, "once").settled == 1
    finally:
        release.set()
        service.stop()
        clear_drain()


def test_postgres_auth_still_gates_every_route_except_healthz(pg_url: str) -> None:
    token = "pg-token-7f3a"
    service = Service(pg_url, schema=_schema(), token=token)
    _host, port = service.start()
    base = f"http://127.0.0.1:{port}"
    note = {"task": "note", "run_id": "auth-1", "input": {}}
    auth = {"Authorization": f"Bearer {token}"}
    try:
        health, health_body = _call(base + "/healthz")
        assert (health, json.loads(health_body)) == (200, {"ok": True})
        for url, body in (
            (base + "/runs", json.dumps(note).encode()),
            (base + "/runs/auth-1", None),
            (base + "/", None),
        ):
            status, raw, headers = _exchange(url, body)
            assert (status, json.loads(raw)) == (401, {"error": "Unauthorized"})
            assert (headers["WWW-Authenticate"], headers["Connection"]) == ("Bearer", "close")
            _no_secret(raw)
        status, body = _post(base, note, headers=auth)
        assert (status, body["status"]) == (200, "done")
        code, raw = _call(base + "/runs/auth-1", headers=auth)
        assert (code, json.loads(raw)["settled"]) == (200, 1)
    finally:
        service.stop()
        clear_drain()


def test_two_servers_share_one_postgres_database(pg_url: str) -> None:
    schema = _schema()
    left, left_base = _serve(pg_url, schema)
    right, right_base = _serve(pg_url, schema)
    box: dict = {}
    thread = None
    try:
        banners = (_wait_ready(left), _wait_ready(right))
        assert all(banners)
        _no_secret(*banners)
        assert b"***" in banners[0]
        slow = {"task": "slow", "run_id": "shared", "input": {"sleep": 3}}
        thread = _in_background(left_base, slow, box)
        assert _until(lambda: _status(pg_url, schema, "shared").reserved == 1, 8)
        note = {"task": "note", "run_id": "shared", "input": {}}
        status, body = _post(right_base, note, timeout=2)
        assert (status, body["error"]) == (409, "LeaseHeld")
        assert _status(pg_url, schema, "shared").reserved == 1
        thread.join(15)
        assert box["shared"][0] == 200
        settled = _status(pg_url, schema, "shared").settled
        assert settled >= 1
        code, raw = _call(f"{right_base}/runs/shared")
        assert (code, json.loads(raw)["settled"]) == (200, settled)
        page_code, page = _call(f"{right_base}/")
        assert page_code == 200
        assert b"shared" in page
        _no_secret(page, raw, json.dumps(body))
        # The run's own task replays it. The note task leaves out its finished step next, so
        # a start of it would be refused with TaskChanged.
        again, replay = _post(right_base, slow)
        assert again == 200
        assert {"answer", "next"} <= set(replay["replayed"])
        assert _status(pg_url, schema, "shared").settled == settled
    finally:
        if thread is not None:
            thread.join(2)
        logs = _stop(left) + _stop(right)
        clear_drain()
    _no_secret(logs)


def test_two_one_worker_servers_answer_busy_and_let_one_racer_start(pg_url: str) -> None:
    schema = _schema()
    left, left_base = _serve(pg_url, schema, workers=1)
    right, right_base = _serve(pg_url, schema, workers=1)
    box: dict = {}
    threads: list[threading.Thread] = []
    try:
        assert _wait_ready(left) and _wait_ready(right)
        for base, name in ((left_base, "a-hold"), (right_base, "b-hold")):
            payload = {"task": "slow", "run_id": name, "input": {"sleep": 2}}
            threads.append(_in_background(base, payload, box))
        for base in (left_base, right_base):
            assert _until(lambda base=base: _pool(base)[1].get("busy") == 1, 8)
        note = json.dumps({"task": "note", "run_id": "third", "input": {}}).encode()
        status, raw, headers = _exchange(left_base + "/runs", note)
        assert (status, json.loads(raw)["error"], headers["Retry-After"]) == (503, "Busy", "1")
        assert _status(pg_url, schema, "third").settled == 0
        for thread in threads:
            thread.join(15)
        # Both slots are free again before the race, or a racer would get 503.
        assert {name: box[name][0] for name in box} == {"a-hold": 200, "b-hold": 200}
        raced: dict = {}
        note = {"task": "note", "run_id": "shared", "input": {}}
        racers = [_in_background(base, note, raced, key=base) for base in (left_base, right_base)]
        for racer in racers:
            racer.join(20)
        # One start holds the step and finishes; the other finds it held.
        outcomes = sorted(
            (code, body.get("status") or body.get("error")) for code, body in raced.values()
        )
        assert outcomes == [(200, "done"), (409, "LeaseHeld")], raced
        assert _status(pg_url, schema, "shared").settled == 1
    finally:
        for thread in threads:
            thread.join(1)
        _stop_proc(left)
        _stop_proc(right)
        clear_drain()


@pytest.mark.parametrize("posts", [1, 2], ids=["one-run", "two-runs"])
def test_sigterm_drains_postgres_posts_and_a_restart_replays(pg_url: str, posts: int) -> None:
    schema = _schema()
    proc, base = _serve(pg_url, schema, workers=2)
    names = [f"sig-{n}" for n in range(posts)]
    box: dict = {}
    threads: list[threading.Thread] = []
    try:
        banner = _wait_ready(proc)
        assert banner and b"***" in banner
        _no_secret(banner)
        for name in names:
            payload = {"task": "slow", "run_id": name, "input": {"sleep": 4}}
            threads.append(_in_background(base, payload, box))
        assert _until(lambda: all(_status(pg_url, schema, n).reserved == 1 for n in names), 8)
        signaled = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        for thread in threads:
            thread.join(15)
        assert time.monotonic() - signaled >= 2.0
        assert proc.wait(timeout=15) == 0
        for name in names:
            status, body = box[name]
            assert (status, body["status"]) == (503, "interrupted")
            assert "answer" not in body["replayed"]
            found = _status(pg_url, schema, name)
            assert (found.settled, found.reserved) == (1, 0)
            _no_secret(json.dumps(body))
    finally:
        for thread in threads:
            thread.join(2)
        log = _stop(proc)
        clear_drain()
    _no_secret(log)
    resumed, again = _serve(pg_url, schema)
    try:
        assert _wait_ready(resumed)
        status, body = _post(again, {"task": "note", "run_id": "sig-0", "input": {}}, timeout=10)
        assert status == 200
        assert "answer" in body["replayed"]
        assert _status(pg_url, schema, "sig-0").settled == 1
    finally:
        _stop(resumed)
        clear_drain()


def _blocked_driver(tmp_path: Path) -> dict[str, str]:
    blocker = tmp_path / "nopsycopg"
    blocker.mkdir()
    (blocker / "psycopg.py").write_text("raise ImportError('psycopg is not installed')\n")
    env = _serve_env()
    env["PYTHONPATH"] = os.pathsep.join([str(blocker), env["PYTHONPATH"]])
    return env


_NO_SERVER = f"postgresql://postgres:{_SECRET}@127.0.0.1:1/postgres"


@pytest.mark.parametrize(
    ("store", "needle", "no_driver"),
    [
        pytest.param("", b"store path is required", False, id="empty"),
        pytest.param("postgresql://", b"store URI is empty", False, id="bare-scheme"),
        pytest.param("POSTGRES://", b"store URI is empty", False, id="upper-case-scheme"),
        pytest.param(_NO_SERVER, b"cannot connect", False, id="no-server"),
        pytest.param("wrong-database", b"", False, id="wrong-database"),
        pytest.param(_NO_SERVER, b'pip install "keel-runtime[postgres]"', True, id="no-driver"),
    ],
)
def test_a_bad_postgres_store_does_not_listen(
    tmp_path: Path, store: str, needle: bytes, no_driver: bool
) -> None:
    if store == "wrong-database":
        admin = require_postgres()
        store = _with_password(admin.rpartition("/")[0] + "/no_such_serve_db", _SECRET)
    port = _free_port()
    proc = subprocess.run(
        [sys.executable, "-m", "keel", "serve", *_APP, "--store", store, "--port", str(port)],
        capture_output=True,
        timeout=10,
        check=False,
        env=_blocked_driver(tmp_path) if no_driver else _serve_env(),
    )
    assert proc.returncode == 1
    assert proc.stderr.endswith(b"\n") and proc.stderr.count(b"\n") == 1, proc.stderr
    assert b"Traceback" not in proc.stderr
    assert needle in proc.stderr
    assert b"keel serve http://" not in proc.stdout
    _no_secret(proc.stdout + proc.stderr)
    _closed_port(port)


def _query_password_url(dsn: str, password: str) -> str:
    scheme, rest = dsn.split("://", 1)
    user, host = rest.rsplit("@", 1) if "@" in rest else ("", rest)
    return f"{scheme}://{user.split(':', 1)[0]}@{host.split('?', 1)[0]}?password={password}"


def test_a_real_password_in_any_spelling_is_redacted(pg_url: str) -> None:
    admin = require_postgres()
    escaped = _with_password(admin, "p%40ss")
    queried = _query_password_url(admin, "sekret")
    upper = "POSTGRESQL://" + admin.split("://", 1)[1]
    for url, secret in (
        (escaped, "p%40ss"),
        (escaped, "p@ss"),
        (queried, "sekret"),
        (upper, "POSTGRESQL://"),
    ):
        proc, _base = _serve(url, _schema())
        try:
            banner = _wait_ready(proc)
            assert banner
            text = banner.decode()
            assert secret not in text
            assert "POSTGRESQL://" not in text
            assert "postgresql://" in text
            assert secret == "POSTGRESQL://" or "***" in text
        finally:
            blob = _stop(proc).decode()
        assert secret not in blob
        assert "\n" not in blob or "Traceback" not in blob


def _idempotency_result(store: str, schema: str, key: str) -> str | None:
    """The row's result, or None while it or its table is missing."""

    with Store(store, migrate="off", schema=schema, policy=None) as db:
        try:
            row = db.fetchone("SELECT result FROM idempotency WHERE key = ?", (key,))
        except psycopg.errors.UndefinedTable:
            return None
    return None if row is None else str(row["result"] or "")


def _reserved(store: str, schema: str, run_id: str) -> bool:
    with Store(store, migrate="off", schema=schema, policy=None) as db:
        try:
            row = db.fetchone(
                "SELECT 1 FROM spend WHERE run_id = ? AND status = 'reserved'", (run_id,)
            )
        except psycopg.errors.UndefinedTable:
            return False
    return row is not None


def test_a_pool_server_keeps_the_password_out_of_every_answer(pg_url: str) -> None:
    secret = "pool-secret-pw"
    url = _with_password(require_postgres(), secret)
    schema = _schema()
    proc, base = _serve(url, schema, workers=1)
    box: dict = {}
    thread = None
    try:
        banner = _wait_ready(proc)
        assert banner
        status, body, _headers = _pool(base)
        assert status == 200
        page_code, page = _call(base + "/")
        assert page_code == 200
        _no_secret(banner, json.dumps(body), page, secret=secret)
        held = {"task": "slow", "run_id": "held", "input": {"sleep": 4}}
        thread = _in_background(base, held, box)
        assert _until(lambda: _pool(base)[1].get("busy") == 1, 8)
        # Its model call is on its way: a run that is only open hands itself on at the signal, and
        # the server is gone before the requests below.
        assert _until(lambda: _reserved(url, schema, "held"), 8)
        other = json.dumps({"task": "note", "run_id": "other", "input": {}}).encode()
        status, raw, _headers = _exchange(base + "/runs", other)
        assert status == 503
        _no_secret(raw, secret=secret)
        proc.send_signal(signal.SIGTERM)
        drained = None
        deadline = time.monotonic() + 2
        while drained is None and time.monotonic() < deadline:
            try:
                status, body, _headers = _pool(base)
            except Exception:
                break
            if status == 200 and body.get("draining") is True:
                drained = body
            time.sleep(0.02)
        assert drained is not None
        page_code, page = _call(base + "/")
        assert page_code == 200
        late, late_body = _post(base, {"task": "note", "run_id": "late", "input": {}}, timeout=10)
        assert late == 503
        _no_secret(json.dumps(drained), page, json.dumps(late_body), secret=secret)
        thread.join(15)
    finally:
        if thread is not None:
            thread.join(1)
        logs = _stop(proc)
        clear_drain()
    _no_secret(logs, secret=secret)


def test_a_queue_server_keeps_the_password_out_of_answers_jobs_and_cancels(
    pg_url: str, tmp_path: Path
) -> None:
    secret = "queue-secret-pw"
    url = _with_password(require_postgres(), secret)
    schema = _schema()
    gate = tmp_path / "secret-gate"
    proc, base = _serve(url, schema, workers=1, queue=True, queue_size=1, hold=str(gate))
    try:
        banner = _wait_ready(proc)
        assert banner
        status, body = _post(base, {"task": "gate", "run_id": "sec", "input": {"gate": str(gate)}})
        assert status == 202
        stored = _idempotency_result(url, schema, job_key("sec"))
        assert stored is not None
        page_code, page = _call(base + "/")
        assert page_code == 200
        full = json.dumps({"task": "note", "run_id": "other", "input": {}}).encode()
        refused, refused_raw, _headers = _exchange(base + "/runs", full)
        assert refused == 503
        reason = json.dumps({"by": "dana", "note": "stop"}).encode()
        cancelled, cancelled_body = _cancel(base, "sec", reason)
        assert cancelled == 200
        mark = _idempotency_result(url, schema, "sec:cancel")
        assert json.loads(mark or "{}").get("note") == "stop"
        _no_secret(
            banner,
            json.dumps(body),
            stored,
            json.dumps(_pool(base)[1]),
            page,
            refused_raw,
            json.dumps(cancelled_body),
            mark or "",
            secret=secret,
        )
    finally:
        logs = _stop(proc)
        clear_drain()
    _no_secret(logs, secret=secret)


def test_a_cancel_in_one_schema_leaves_the_same_id_in_another(pg_url: str, tmp_path) -> None:
    from tests.serve_cases import _job_row, _post_status

    _hold_claims(str(tmp_path / "hold"))
    one, two = _schema(), _schema()
    owner = Service(pg_url, queue=True, workers=1, schema=one)
    other = Service(pg_url, queue=True, workers=1, schema=two)
    _host, owner_port = owner.start()
    _host, other_port = other.start()
    owner_base = f"http://127.0.0.1:{owner_port}"
    other_base = f"http://127.0.0.1:{other_port}"
    try:
        for base in (owner_base, other_base):
            assert _post(base, {"task": "note", "run_id": "same", "input": {}})[0] == 202
            assert _until(lambda base=base: _pool(base)[1].get("queued") == 1, 8)
        status, body = _cancel(owner_base, "same")
        assert (status, body["status"]) == (200, "cancelled")
        assert _job_row(pg_url, "same", one) is None
        assert _post_status(other_base, "/runs/same")[1]["status"] == "queued"
        assert _job_row(pg_url, "same", two) is not None
    finally:
        owner.stop()
        other.stop()
        clear_drain()
        _hold_claims(None)


def test_a_store_kept_in_public_is_not_hidden_behind_a_new_empty_one(pg_db: str) -> None:
    Store(pg_db, schema="public").close()
    # Opened without schema=, Keel does not make an empty store in "keel" beside it.
    with pytest.raises(SchemaMismatch, match="schema 'public' holds one"):
        Store(pg_db)
    with psycopg.connect(pg_db, autocommit=True, connect_timeout=2) as conn:
        made = conn.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'keel'").fetchone()
    assert made is None
    # A "keel" schema made on purpose is used as it is.
    with psycopg.connect(pg_db, autocommit=True, connect_timeout=2) as conn:
        conn.execute("CREATE SCHEMA keel")
    Store(pg_db).close()


@pytest.mark.parametrize("granted", ["run-tables", "nothing"])
def test_a_role_that_may_not_read_the_catalog_gets_the_error_that_names_the_right(
    granted: str,
) -> None:
    """A store that is there, read by a role without the right to: not an empty store, and
    not one to replace."""

    admin_dsn = require_postgres()
    name = f"keel_few_{uuid.uuid4().hex[:10]}"
    Store(admin_dsn, schema=name).close()
    admin = psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2)
    admin.execute(f"CREATE ROLE \"{name}\" LOGIN PASSWORD '{_ROLE_PASSWORD}'")
    parts = urlsplit(admin_dsn)
    netloc = f"{name}:{_ROLE_PASSWORD}@{parts.hostname or '127.0.0.1'}"
    port = f":{parts.port}" if parts.port else ""
    store = urlunsplit((parts.scheme, netloc + port, parts.path, "", ""))
    try:
        if granted == "run-tables":
            admin.execute(f'GRANT USAGE ON SCHEMA "{name}" TO "{name}"')
            for table in ("idempotency", "events", "spend", "run_fence"):
                admin.execute(f'GRANT SELECT ON "{name}"."{table}" TO "{name}"')
        missing = "table schema_migrations" if granted == "run-tables" else f"schema {name}"
        for read in (list_runs, due_waits):
            with pytest.raises(psycopg.errors.InsufficientPrivilege, match=missing):
                read(store, schema=name)
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match=missing):
            run_status(store, "r-1", schema=name)
    finally:
        admin.execute(f'DROP SCHEMA "{name}" CASCADE')
        admin.execute(f'DROP OWNED BY "{name}"')
        admin.execute(f'DROP ROLE "{name}"')
        admin.close()
