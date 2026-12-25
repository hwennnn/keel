"""Keel's guards on a Postgres whose default isolation is not ``read committed``.

A database or a role may set ``default_transaction_isolation``. In ``repeatable read`` and
``serializable`` a transaction sees the store as it was at its first statement, which in Keel's
is the wait for the write lock: it would then decide on what was there before the wait. So
Keel names the isolation of each transaction it begins. Here the workers are real processes,
and all of them wait for the write lock before any may go on.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from tests.postgres_dsn import require_postgres

from keel import RunSuspended, durable_tool
from keel.ops.approval import approve, pending_approvals
from keel.spend.caps import tenant_key
from keel.spend.ledger import SpendLedger
from keel.store.catalog import LATEST, schema_lock_args
from keel.store.db import Store
from keel.store.pgconn import write_lock_args
from keel.store.readonly import open_readonly

ROOT = Path(__file__).resolve().parents[2]
WORKERS = 3
_PASSWORD = "isolation-test"


@pytest.fixture(
    scope="module",
    params=[
        ("database", "repeatable read"),
        ("database", "serializable"),
        ("role", "repeatable read"),
        ("role", "serializable"),
    ],
    ids=lambda param: "-".join(param).replace(" ", "-"),
)
def dsn(request: pytest.FixtureRequest) -> Iterator[str]:
    """A database of its own whose default isolation, or whose role's, was changed."""

    where, isolation = request.param
    admin_dsn = require_postgres()
    name = f"keel_iso_{uuid.uuid4().hex[:10]}"
    parts = urlsplit(admin_dsn)
    host = parts.netloc.rpartition("@")[2]
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2) as admin:
        admin.execute(f"CREATE ROLE {name} LOGIN PASSWORD '{_PASSWORD}'")
        admin.execute(f"CREATE DATABASE {name} OWNER {name}")
        admin.execute(f"ALTER {where} {name} SET default_transaction_isolation TO '{isolation}'")
        try:
            yield urlunsplit(parts._replace(netloc=f"{name}:{_PASSWORD}@{host}", path=f"/{name}"))
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")
            admin.execute(f"DROP ROLE {name}")


class Workers:
    """``WORKERS`` processes that do one job each, at the same moment."""

    def __init__(self) -> None:
        self.start()

    def start(self) -> None:
        self.midway = False
        self.procs = [
            subprocess.Popen(
                [sys.executable, "-m", "tests.isolation_worker"],
                cwd=ROOT,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            for _ in range(WORKERS)
        ]

    def tell(self, proc: subprocess.Popen[str], line: str) -> None:
        assert proc.stdin is not None
        proc.stdin.write(line + "\n")
        proc.stdin.flush()

    def said(self, proc: subprocess.Popen[str]) -> str:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        assert line, "a worker ended"
        return line.strip()

    def open(self, what: str, dsn: str, schema: str, file: str = "") -> None:
        if self.midway:
            # The test before this one failed with the workers inside their jobs.
            self.close()
            self.start()
        self.midway = True
        for me, proc in enumerate(self.procs):
            job = {"what": what, "path": dsn, "schema": schema, "me": str(me), "file": file}
            self.tell(proc, json.dumps(job))
        for proc in self.procs:
            assert self.said(proc) == "open"

    def answers(self, dsn: str, holder: psycopg.Connection) -> Counter[str]:
        """What each worker answers, all let go at once when ``holder`` commits."""

        for proc in self.procs:
            self.tell(proc, "go")
        waiting = (
            "SELECT count(*) FROM pg_locks JOIN pg_database ON pg_database.oid = database "
            "WHERE datname = current_database() AND locktype = 'advisory' AND NOT granted"
        )
        until = time.monotonic() + 20
        with psycopg.connect(dsn, autocommit=True) as conn:
            while conn.execute(waiting).fetchone() != (WORKERS,):
                assert time.monotonic() < until, "the workers do not wait for the lock"
                time.sleep(0.01)
        holder.commit()
        said = [json.loads(self.said(proc)).partition(":")[0] for proc in self.procs]
        self.midway = False
        return Counter(said)

    def close(self) -> None:
        for proc in self.procs:
            proc.kill()
        for proc in self.procs:
            proc.communicate()


@pytest.fixture(scope="module")
def workers() -> Iterator[Workers]:
    require_postgres()
    started = Workers()
    try:
        yield started
    finally:
        started.close()


@pytest.fixture
def schema() -> str:
    return f"own_{uuid.uuid4().hex[:8]}"


@contextmanager
def _locked(dsn: str, schema: str, *more: tuple[int, int]) -> Iterator[psycopg.Connection]:
    """A session that holds the store's write lock until it commits."""

    with psycopg.connect(dsn) as conn:
        for args in (*more, write_lock_args(schema)):
            conn.execute("SELECT pg_advisory_xact_lock(%s, %s)", args)
        yield conn


def _together(workers: Workers, what: str, dsn: str, schema: str, file: str = "") -> Counter[str]:
    workers.open(what, dsn, schema, file)
    with _locked(dsn, schema) as holder:
        return workers.answers(dsn, holder)


@pytest.mark.parametrize("cap", ["account", "tenant", "run"])
def test_a_cap_with_room_for_one_call_lets_one_through(
    workers: Workers, dsn: str, schema: str, cap: str
) -> None:
    with Store(dsn, schema=schema) as store, store.transaction() as conn:
        for me in range(WORKERS):
            conn.execute(
                "INSERT INTO idempotency(key, token, status, lease_expires_at) "
                "VALUES (?, '', 'completed', '')",
                (tenant_key("acme", f"tenant-{me}"),),
            )
    answers = _together(workers, cap, dsn, schema)
    assert answers == {"reserved": 1, "BudgetExceeded": WORKERS - 1}


def test_calls_that_all_fit_all_go_through(workers: Workers, dsn: str, schema: str) -> None:
    Store(dsn, schema=schema).close()
    assert _together(workers, "room", dsn, schema) == {"reserved": WORKERS}


def test_a_write_that_must_happen_once_does_and_the_others_read_it(
    workers: Workers, dsn: str, schema: str
) -> None:
    with Store(dsn, schema=schema) as store:
        with store.transaction() as conn:
            conn.execute("CREATE TABLE paid (who text)")
        answers = _together(workers, "once", dsn, schema)
        assert len(store.fetchall("SELECT who FROM paid")) == 1
    assert answers == {"wrote": 1, "replayed": WORKERS - 1}


@pytest.mark.parametrize("lease", ["lease", "expired lease"])
def test_a_lease_has_one_owner_and_the_others_are_told(
    workers: Workers, dsn: str, schema: str, lease: str
) -> None:
    with Store(dsn, schema=schema) as store, store.transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, lease_expires_at) "
            "VALUES ('old', '1:gone', 'in_progress', '2020-01-01T00:00:00+00:00')"
        )
    answers = _together(workers, lease, dsn, schema)
    assert answers == {"owner": 1, "not the owner": WORKERS - 1}


def test_starts_of_one_run_each_get_a_fence_of_their_own(
    workers: Workers, dsn: str, schema: str
) -> None:
    Store(dsn, schema=schema).close()
    assert _together(workers, "attempt", dsn, schema) == {
        f"fence {number}": 1 for number in range(1, WORKERS + 1)
    }


def _asked(dsn: str, run_id: str) -> dict:
    tool = durable_tool(
        lambda amount: "never", name="pay", approval="review", run_id=run_id, store=dsn
    )
    with pytest.raises(RunSuspended):
        tool(5)
    (asked,) = pending_approvals(dsn, run_id)
    return asked


def test_an_approval_takes_one_decision(workers: Workers, dsn: str) -> None:
    _asked(dsn, "decided")
    answers = _together(workers, "decide", dsn, "keel")
    assert answers == {"decided": 1, "ApprovalRefused": WORKERS - 1}


def test_an_approved_call_runs_once(workers: Workers, dsn: str, tmp_path: Path) -> None:
    asked = _asked(dsn, "bought")
    approve(dsn, "bought", asked["step"], request=asked["request"], by="them")
    calls = tmp_path / "calls"
    answers = _together(workers, "tool", dsn, "keel", str(calls))
    assert len(calls.read_text().splitlines()) == 1
    # One that comes while the call runs is refused, and one that comes after it reads its result.
    assert answers["paid"] >= 1 and set(answers) <= {"paid", "LeaseHeld"}


def test_an_open_that_waited_for_an_upgrade_sees_it(
    workers: Workers, dsn: str, schema: str
) -> None:
    Store(dsn, schema=schema).close()
    workers.open("upgrade", dsn, schema)
    with _locked(dsn, schema, schema_lock_args(schema)) as upgrade:
        upgrade.execute(f"UPDATE {schema}.schema_migrations SET version = %s", (LATEST + 1,))
        answers = workers.answers(dsn, upgrade)
    assert answers == {"SchemaMismatch": WORKERS}


def test_each_transaction_names_its_isolation(dsn: str, schema: str) -> None:
    """Also on a caller's connection, whatever that session asks for."""

    shown = "SELECT current_setting('transaction_isolation') AS now"

    def mine() -> psycopg.Connection:
        conn = psycopg.connect(dsn)
        conn.isolation_level = psycopg.IsolationLevel.SERIALIZABLE
        conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL SERIALIZABLE")
        conn.commit()
        return conn

    seen = {}
    with Store(dsn, schema=schema) as store, store.transaction() as conn:
        seen["store"] = conn.execute(shown).fetchone()[0]
    made = []

    def another() -> psycopg.Connection:
        made.append(mine())
        return made[-1]

    with mine() as borrowed, Store(dsn, connection=borrowed, schema=schema) as store:
        with store.transaction() as conn:
            seen["borrowed"] = conn.execute(shown).fetchone()[0]
        store._conn.begin_catalog(schema_lock_args(schema))
        seen["catalog"] = store._conn.execute(shown).fetchone()[0]
        store._conn.execute("ROLLBACK")
    with Store(dsn, connection=another, schema=schema) as store, store.transaction() as conn:
        seen["function"] = conn.execute(shown).fetchone()[0]
    with SpendLedger(dsn, schema=schema) as ledger:
        ledger._conn.execute("BEGIN IMMEDIATE")
        seen["ledger"] = ledger._conn.execute(shown).fetchone()[0]
        ledger._conn.execute("ROLLBACK")
    for conn in made:
        conn.close()
    assert set(seen.values()) == {"read committed"}, seen
    with open_readonly(dsn, schema=schema) as reader:
        at_once = reader.at_one_moment(lambda: reader.fetchone(shown))
    assert at_once["now"] == "repeatable read"
