"""Opening a Postgres store that is as it should be takes no lock; anything else is settled or
refused by the locked check, as if the quick look had not been there."""

import multiprocessing
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext

import pytest
from tests.cut_postgres import WHEN, Cutter
from tests.store.test_catalog_migrate import _as, _open_fresh, _pg, pg_db, roles  # noqa: F401

import keel.store.catalog as catalog
from keel.spend.ledger import SpendLedger
from keel.store.catalog import LATEST
from keel.store.db import Store
from keel.store.migrate import main as migrate
from keel.store.pgconn import PgConnection, write_lock_args
from keel.store.renewal import lock_wait_until

psycopg = pytest.importorskip("psycopg")


@pytest.fixture
def locked(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The schema of each locked catalog check, in order."""

    seen: list[str] = []
    begin = PgConnection.begin_catalog

    def spy(self, schema_lock):
        seen.append(self.schema)
        begin(self, schema_lock)

    monkeypatch.setattr(PgConnection, "begin_catalog", spy)
    return seen


def _shape(dsn: str, schema: str) -> str:
    with Store(dsn, schema=schema, migrate="off") as store:
        row = store.fetchone(catalog._SHAPE_SQL, (schema,))
        assert row is not None
        return str(row[0])


def test_the_hash_is_that_of_a_new_store(pg_db: str) -> None:  # noqa: F811
    Store(pg_db).close()
    now = _shape(pg_db, "keel")
    assert now == catalog._SHAPE, f"the catalog changed: set catalog._SHAPE to {now}"


@pytest.mark.parametrize("schema", ["keel", "team_a"])
def test_a_whole_store_opens_while_another_session_writes(
    pg_db: str,  # noqa: F811
    schema: str,
    locked: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Store(pg_db, schema=schema).close()
    assert locked == [schema]
    monkeypatch.setenv("KEEL_PG_SCHEMA_LOCK_WAIT_SECONDS", "1")
    with psycopg.connect(pg_db) as writer:
        writer.execute("SELECT pg_advisory_xact_lock(%s, %s)", write_lock_args(schema))
        Store(pg_db, schema=schema).close()
        SpendLedger(pg_db, schema=schema).close()
    assert locked == [schema]
    # The look leaves no lock behind that would hold an upgrade up.
    with Store(pg_db, schema=schema), psycopg.connect(pg_db) as migrator:
        args = catalog.schema_lock_args(schema)
        assert migrator.execute("SELECT pg_try_advisory_xact_lock(%s, %s)", args).fetchone()[0]


_VERSION = "INSERT INTO {s}.schema_migrations(version, applied_at) VALUES ({v}, 't')"
CHANGED = {
    "table missing": "DROP TABLE {s}.run_parent",
    "table with row security": "ALTER TABLE {s}.spend ENABLE ROW LEVEL SECURITY",
    "view for a table": "ALTER TABLE {s}.run_fence RENAME TO moved; "
    "CREATE VIEW {s}.run_fence AS SELECT * FROM {s}.moved",
    "table not kept on a crash": "ALTER TABLE {s}.run_parent SET UNLOGGED",
    "column missing": "ALTER TABLE {s}.spans DROP COLUMN detail",
    "column of another type": "ALTER TABLE {s}.spans ALTER COLUMN ordinal TYPE bigint",
    "column that may be null": "ALTER TABLE {s}.spend ALTER COLUMN run_id DROP NOT NULL",
    "column with another default": "ALTER TABLE {s}.spend ALTER COLUMN fence SET DEFAULT 1",
    "column numbered another way": "ALTER TABLE {s}.spend ALTER COLUMN id SET GENERATED ALWAYS",
    "column added": "ALTER TABLE {s}.events ADD COLUMN mine text",
    "index missing": "DROP INDEX {s}.one_reserved_step",
    "index on other columns": "DROP INDEX {s}.spend_run_step; "
    "CREATE INDEX spend_run_step ON {s}.spend(step_key, run_id)",
    "index no longer unique": "DROP INDEX {s}.one_reserved_step; "
    "CREATE INDEX one_reserved_step ON {s}.spend (run_id, step_key) "
    "WHERE status = 'reserved' AND step_key IS NOT NULL AND step_key <> ''",
    "index over other rows": "DROP INDEX {s}.one_reserved_step; CREATE UNIQUE INDEX "
    "one_reserved_step ON {s}.spend (run_id, step_key) WHERE status = 'reserved'",
    "index not ready": "UPDATE pg_index SET indisready = false "
    "WHERE indexrelid = '{s}.spans_parent'::regclass",
    "index a stopped build left": "UPDATE pg_index SET indisvalid = false "
    "WHERE indexrelid = '{s}.spans_parent'::regclass",
    "constraint missing": "ALTER TABLE {s}.events DROP CONSTRAINT events_event_id_key",
    "constraint of another kind": "ALTER TABLE {s}.events DROP CONSTRAINT events_event_id_key, "
    "ADD CONSTRAINT events_event_id_key UNIQUE (event_id) DEFERRABLE",
    "constraint added": "ALTER TABLE {s}.spend ADD CONSTRAINT mine CHECK (cost_usd < 5)",
    "trigger missing": "DROP TRIGGER spend_total_v1_row ON {s}.spend",
    "trigger off": "ALTER TABLE {s}.spend DISABLE TRIGGER spend_total_v1_row",
    "trigger of an older version": "ALTER TRIGGER spend_total_v1_row ON {s}.spend "
    "RENAME TO spend_total_v0_row",
    "trigger of a newer version": "ALTER TRIGGER spend_total_v1_row ON {s}.spend "
    "RENAME TO spend_total_v2_row",
    "trigger with another function": "CREATE OR REPLACE FUNCTION {s}.spend_total_count() "
    "RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RETURN NULL; END'",
    "trigger function with another body": "CREATE OR REPLACE FUNCTION {s}.spend_total_count() "
    "RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp "
    "AS 'BEGIN RETURN NULL; END'",
    "trigger function with the caller's rights": "ALTER FUNCTION {s}.spend_total_count() "
    "SECURITY INVOKER",
    "trigger function with another path": "ALTER FUNCTION {s}.spend_total_count() "
    "SET search_path = public",
    "totals missing": "DROP TABLE {s}.spend_total",
    "older version": "UPDATE {s}.schema_migrations SET version = 18",
    "newer version": f"UPDATE {{s}}.schema_migrations SET version = {LATEST + 1}",
    "upgrade recorded beside it": _VERSION.replace("{v}", str(LATEST + 1)),
    "no version recorded": "DELETE FROM {s}.schema_migrations",
    "no catalog table": "DROP TABLE {s}.schema_migrations",
    "another tool's catalog table": "ALTER TABLE {s}.schema_migrations DROP COLUMN applied_at",
    "prefixed catalog beside it": "CREATE TABLE {s}.keel_schema_migrations (version int)",
}


def _outcome(open_store: Callable[[], object], schema: str) -> str:
    """What opening the store came to: ``opened``, or the error with the schema's name out."""

    try:
        opened = open_store()
    except Exception as err:
        return f"{type(err).__name__}: {err}".replace(schema, "SCHEMA")
    opened.close()  # type: ignore[attr-defined]
    return "opened"


@pytest.mark.parametrize("change", CHANGED)
def test_a_store_changed_since_the_last_open_gets_the_locked_check(
    pg_db: str,  # noqa: F811
    change: str,
    locked: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same change in two schemas: one opened as it is, one with the quick look taken out."""

    outcomes, shapes = [], []
    for schema, looks in (("quick", True), ("slow", False)):
        Store(pg_db, schema=schema).close()
        Store(pg_db, schema=schema).close()
        _pg(pg_db, CHANGED[change].replace("{s}", schema))
        locked.clear()
        with monkeypatch.context() as patch:
            if not looks:
                patch.setattr(catalog, "_is_whole", lambda conn, schema: False)
            open_store = lambda schema=schema: Store(pg_db, schema=schema)  # noqa: E731
            outcomes.append(_outcome(open_store, schema))
        assert locked == [schema]
        shapes.append(_shape(pg_db, schema))
    assert outcomes[0] == outcomes[1]
    assert shapes[0] == shapes[1]


GRANTS = {
    "nothing": (),
    "the schema alone": ("USAGE ON SCHEMA keel",),
    "the version alone": ("USAGE ON SCHEMA keel", "SELECT (version) ON keel.schema_migrations"),
    "the catalog table alone": ("USAGE ON SCHEMA keel", "SELECT ON keel.schema_migrations"),
    "no totals": ("USAGE ON SCHEMA keel", "SELECT ON keel.schema_migrations, keel.spend"),
    "everything": ("USAGE ON SCHEMA keel", "SELECT ON ALL TABLES IN SCHEMA keel"),
}


@pytest.mark.parametrize("change", [None, "newer version", "trigger missing", "index missing"])
@pytest.mark.parametrize("granted", GRANTS)
def test_a_role_with_fewer_rights_gets_the_answer_of_the_locked_check(
    pg_db: str,  # noqa: F811
    roles,  # noqa: F811
    granted: str,
    change: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Store(pg_db).close()
    [role] = roles("reader")
    for right in GRANTS[granted]:
        roles.admin.execute(f'GRANT {right} TO "{role}"')
    if change is not None:
        _pg(pg_db, CHANGED[change].replace("{s}", "keel"))
    dsn = _as(pg_db, role)
    quick = [_outcome(lambda kind=kind: kind(dsn), role) for kind in (Store, SpendLedger)]
    monkeypatch.setattr(catalog, "_is_whole", lambda conn, schema: False)
    slow = [_outcome(lambda kind=kind: kind(dsn), role) for kind in (Store, SpendLedger)]
    assert quick == slow


# Another process that takes the locks an upgrade takes (or none, as a DBA would), changes a
# table, and commits once it is told to.
_OTHER_SESSION = """
import sys
import psycopg
from keel.store.catalog import LATEST, schema_lock_args
from keel.store.pgconn import write_lock_args

dsn, upgrade, change = sys.argv[1:]
with psycopg.connect(dsn) as conn:
    if upgrade == "upgrade":
        for args in (schema_lock_args("keel"), write_lock_args("keel")):
            conn.execute("SELECT pg_advisory_xact_lock(%s, %s)", args)
        conn.execute("UPDATE keel.schema_migrations SET version = %s", (LATEST + 1,))
    conn.execute(change)
    print("ready", flush=True)
    sys.stdin.readline()
"""


@contextmanager
def _another_session(dsn: str, *args: str) -> Iterator[Callable[[], None]]:
    """Run ``_OTHER_SESSION`` until the block ends; the function given makes it commit."""

    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    command = [sys.executable, "-c", _OTHER_SESSION, dsn, *args]
    with subprocess.Popen(
        command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        stdin = proc.stdin

        def commit() -> None:
            stdin.write("\n")
            stdin.flush()

        try:
            assert proc.stdout.readline() == "ready\n"
            yield commit
        finally:
            proc.kill()


@pytest.mark.parametrize("isolation", ["read committed", "repeatable read"])
@pytest.mark.parametrize(
    "change",
    [
        "ALTER TABLE keel.spend ADD COLUMN later int",
        "ALTER TABLE keel.events ALTER COLUMN field DROP NOT NULL",
        "DROP INDEX keel.spans_parent",
        "CREATE TABLE keel.later (a int)",
    ],
)
def test_an_open_that_begins_during_an_upgrade_is_refused_when_it_commits(
    pg_db: str,  # noqa: F811
    change: str,
    isolation: str,
) -> None:
    """The upgrade is another process, and changes a table that the quick look reads. The
    database's own default may be an isolation level that would still see the store before it."""

    Store(pg_db).close()
    name = pg_db.rsplit("/", 1)[1].split("?")[0]
    _pg(pg_db, f"ALTER DATABASE \"{name}\" SET default_transaction_isolation TO '{isolation}'")
    kinds = [Store, SpendLedger] * 2
    with _another_session(pg_db, "upgrade", change) as commit, ThreadPoolExecutor(4) as pool:
        opens = [pool.submit(_outcome, lambda kind=kind: kind(pg_db), "-") for kind in kinds]
        time.sleep(0.6)
        assert not any(one.done() for one in opens)
        commit()
        outcomes = {one.result(20).split(":")[0] for one in opens}
    assert outcomes == {"SchemaMismatch"}


def test_an_open_waits_for_a_stopped_upgrade_no_longer_than_it_may(
    pg_db: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    locked: list[str],
) -> None:
    """Once, whichever is shorter: the limit for the lock, or what a lease renewal leaves."""

    def waited(bound: AbstractContextManager[None]) -> float:
        with bound:
            began = time.monotonic()
            assert "A migration (keel migrate) may be running" in _outcome(
                lambda: Store(pg_db), "-"
            )
            return time.monotonic() - began

    Store(pg_db).close()
    locked.clear()
    with _another_session(pg_db, "upgrade", "ALTER TABLE keel.spend ADD COLUMN later int"):
        monkeypatch.setenv("KEEL_PG_SCHEMA_LOCK_WAIT_SECONDS", "3")
        # Waiting twice would take 6 seconds.
        assert 3 <= waited(nullcontext()) < 5.5
        assert waited(lock_wait_until(time.monotonic() + 0.3)) < 2.5
        monkeypatch.setenv("KEEL_PG_SCHEMA_LOCK_WAIT_SECONDS", "0")
        assert waited(lock_wait_until(time.monotonic() + 0.3)) < 2.5
    assert locked == []


def test_without_a_limit_an_open_waits_until_the_upgrade_ends(
    pg_db: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Store(pg_db).close()
    monkeypatch.setenv("KEEL_PG_SCHEMA_LOCK_WAIT_SECONDS", "0")
    change = "ALTER TABLE keel.spend ADD COLUMN later int"
    with _another_session(pg_db, "upgrade", change) as commit, ThreadPoolExecutor(1) as pool:
        one = pool.submit(_outcome, lambda: Store(pg_db), "-")
        time.sleep(1)
        assert not one.done()
        commit()
        assert one.result(20).startswith("SchemaMismatch")


def test_opens_that_overlap_take_the_quick_way_again_after_a_locked_check(
    pg_db: str,  # noqa: F811
    locked: list[str],
) -> None:
    """If one that finds the lock taken went to the locked check itself, it would take the lock
    in turn, and eight openers without a pause would keep each other there for good."""

    Store(pg_db).close()
    until = time.monotonic() + 2.5
    opened = []

    def opener() -> None:
        while time.monotonic() < until:
            Store(pg_db).close()
            opened.append(time.monotonic())

    with ThreadPoolExecutor(8) as pool:
        openers = [pool.submit(opener) for _ in range(8)]
        time.sleep(0.5)
        locked.clear()
        migrate(["migrate", "--store", pg_db])
        ended = time.monotonic()
        for one in openers:
            one.result(30)
    # `keel migrate` checks under the locks, and none of the opens beside and after it.
    assert locked == ["keel"]
    assert sum(at > ended for at in opened) > 8


def test_the_quick_look_is_refused_in_an_open_transaction(pg_db: str) -> None:  # noqa: F811
    """Its COMMIT would store what the transaction wrote so far."""

    with Store(pg_db) as store:
        conn = store._conn
        with pytest.raises(ZeroDivisionError), store.transaction() as own:
            own.execute("INSERT INTO run_parent(run_id, parent_run_id) VALUES ('a', 'p')")
            with pytest.raises(RuntimeError, match="transaction already open"):
                conn.look(catalog.schema_lock_args("keel"), "SELECT 1")  # type: ignore[attr-defined]
            raise ZeroDivisionError
        assert store.fetchall("SELECT run_id FROM run_parent") == []


@pytest.mark.parametrize("limit", ["60", "0.1", "0"])
def test_an_open_does_not_wait_for_a_table_someone_alters(
    pg_db: str,  # noqa: F811
    locked: list[str],
    limit: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As the locked check, which reads no table of Keel's but the version. The time limit of
    the quick look is gone from the session after it. The limit for the schema lock, which is
    free here, does not matter, even when it is shorter than the wait for the table."""

    Store(pg_db).close()
    monkeypatch.setenv("KEEL_PG_SCHEMA_LOCK_WAIT_SECONDS", limit)
    change = "ALTER TABLE keel.spend ADD COLUMN later int"
    with psycopg.connect(pg_db, autocommit=True) as mine:
        mine.execute("SET lock_timeout = '7s'")
        locked.clear()
        with _another_session(pg_db, "by hand", change), ThreadPoolExecutor(1) as pool:
            opens = pool.submit(_outcome, lambda: Store(pg_db, connection=mine), "-")
            assert opens.result(8) == "opened"
        assert locked == ["keel"]
        assert mine.execute("SHOW lock_timeout").fetchone() == ("7s",)
        Store(pg_db, connection=mine).close()
        assert locked == ["keel"]
        assert mine.execute("SHOW lock_timeout").fetchone() == ("7s",)
        assert mine.info.transaction_status == psycopg.pq.TransactionStatus.IDLE


@pytest.mark.parametrize("when", WHEN)
def test_an_open_whose_session_ends_at_the_quick_look_opens_on_a_new_one(
    pg_db: str,  # noqa: F811
    when: str,
    locked: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Store(pg_db).close()
    locked.clear()
    cutter = Cutter(pg_db)
    monkeypatch.setattr(psycopg, "connect", cutter.connect)
    statements = []
    for at in range(1, 4):
        cutter.arm(at, when)
        Store(pg_db).close()
        statements.append(str(cutter.cut))
    cutter.disarm()
    assert sum("pg_advisory_xact_lock_shared" in one for one in statements) == 1, statements
    # Only the cut look is asked again under the locks.
    assert locked == ["keel"]


def test_migrate_says_when_the_tables_have_parts_of_someone_elses(
    pg_db: str,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    def said(*mode: str) -> str:
        migrate(["migrate", "--store", pg_db, *mode])
        return capsys.readouterr().out

    note = "not quite as Keel makes them"
    assert note not in said()
    assert note not in said("--mode", "verify")
    _pg(pg_db, "CREATE INDEX mine ON keel.spend(model)")
    assert note in said()
    assert note in said("--mode", "verify")
    assert note not in said("--mode", "off")


def test_processes_that_open_one_empty_database_at_once_make_one_catalog(pg_db: str) -> None:  # noqa: F811
    ctx = multiprocessing.get_context("spawn")
    kinds = ["store", "ledger"] * 4
    procs = [ctx.Process(target=_open_fresh, args=(pg_db, kind)) for kind in kinds]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(60)
    assert [proc.exitcode for proc in procs] == [0] * len(procs)
    assert _shape(pg_db, "keel") == catalog._SHAPE
    assert _pg(pg_db, "SELECT version FROM keel.schema_migrations") == [(LATEST,)]
