"""The catalog: one version, roles, migrate and the version gate."""

import json
import multiprocessing
import re
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest
from tests.serve_support import _call, _get, _post
from tests.serve_tasks import DemoService as Service
from tests.support import at_catalog, store_rows

import keel.store.catalog as catalog
from keel import (
    Step,
    UnknownStore,
    cancel_run,
    due_waits,
    list_runs,
    pending_approvals,
    run,
    run_report,
    signal,
)
from keel.errors import PolicyError
from keel.llm.types import Completion, CompletionRequest, Message
from keel.ops.cli import main as runs_main
from keel.policy import Policy
from keel.runtime.control import mark_failed
from keel.runtime.drain import clear_drain
from keel.runtime.status import run_status
from keel.serve.queue import job_key
from keel.spend.ledger import SpendLedger
from keel.store.catalog import LATEST, TABLES, SchemaMismatch, columns, ddl, index_statements
from keel.store.db import Store
from keel.store.grants import WRITER_DELETE, grants_sql
from keel.store.migrate import main
from keel.store.readonly import open_readonly
from keel.store.traces import main as traces_main
from keel.wrappers.middleware import wrap

_NEWER = f"written by a newer version of Keel \\(catalog {LATEST + 1}; this Keel knows up to"
_OTHER = f"this Keel opens only catalog {LATEST}"
_PRE_RELEASE = (
    f"records catalog versions 1, 18, and this Keel opens only catalog {LATEST}.*"
    "Nothing was changed. Point Keel at a new store"
)


def _tables(schema: str | None) -> list[str]:
    return ["--schema", schema] if schema else []


def _migrate(store: str, schema: str | None, mode: str = "create") -> None:
    main(["migrate", "--store", store, "--mode", mode, *_tables(schema)])


def _start(
    store: str, schema: str | None, run_id: str = "r", *, drafts: tuple[str, ...] = ("draft",)
):
    """Start a run that waits on ``shipped`` after a model step for each of ``drafts``."""

    return run(
        name="welcome",
        goal="g",
        steps=(*(Step(name) for name in drafts), Step("shipped", wait=True)),
        store=store,
        run_id=run_id,
        model=lambda step: "ok",
        call_cost=0.01,
        schema=schema,
    )


def _versions(store: str, schema: str | None) -> list[int]:
    return sorted(int(row[0]) for row in store_rows(store, schema)["schema_migrations"])


def _record(store: str, schema: str | None, version: int) -> None:
    with Store(store, policy=None, schema=schema, migrate="off") as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO schema_migrations(version, applied_at) VALUES (?, 't')", (version,)
        )


def _execute(store: str, schema: str | None, *statements: str) -> None:
    with Store(store, policy=None, schema=schema, migrate="off") as db, db.transaction() as conn:
        for statement in statements:
            conn.execute(statement)


def _indexes(store: str, schema: str | None) -> set[str]:
    with open_readonly(store, schema=schema) as reader:
        if schema is None:
            rows = reader.fetchall("SELECT name FROM sqlite_master WHERE type = 'index'")
        else:
            rows = reader.fetchall(
                "SELECT indexname AS name FROM pg_indexes WHERE schemaname = ?", (schema,)
            )
        return {str(row["name"]) for row in rows}


def _catalog_indexes(schema: str | None) -> set[str]:
    """The names of the catalog's indexes on this backend: Postgres has one more."""

    return set(index_statements(postgres=schema is not None))


def _sqlite_tables(path: Path | str) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()


def _sqlite(path: Path, *statements: str) -> None:
    conn = sqlite3.connect(path)
    for statement in statements:
        conn.execute(statement)
    conn.commit()
    conn.close()


@pytest.fixture
def populated(layout: tuple[str, str | None]) -> tuple[str, str | None]:
    """A store holding run ``r``, which waits on ``shipped``."""

    store, schema = layout
    assert _start(store, schema).status == "waiting"
    return layout


def test_a_new_store_has_exactly_the_core_catalog(tmp_path: Path) -> None:
    path = tmp_path / "all.sqlite"
    Store(path).close()
    conn = sqlite3.connect(path)
    try:
        objects = {
            (row[0], row[1])
            for row in conn.execute("SELECT type, name FROM sqlite_master")
            if not row[1].startswith("sqlite_")
        }
    finally:
        conn.close()
    totals = {"spend_total", "spend_total_replaced"}
    assert {name for kind, name in objects if kind == "table"} == {
        "schema_migrations",
        *TABLES,
        *totals,
    }
    indexes = {name for kind, name in objects if kind == "index"}
    assert indexes == _catalog_indexes(None) | {"spend_reserved"}
    assert _versions(str(path), None) == [LATEST]
    Store(path, migrate="verify").close()


def test_the_first_run_creates_a_store_of_the_expected_shape(layout) -> None:
    store, schema = layout
    assert _start(store, schema).status == "waiting"
    assert _versions(store, schema) == [LATEST]
    assert set(columns()) == {"schema_migrations", *TABLES}
    with open_readonly(store, schema=schema) as reader:
        for table, names in columns().items():
            row = reader.fetchone(f"SELECT * FROM {table} LIMIT 1")
            assert row is None or set(row.keys()) == set(names)
    assert columns()["spend"][:3] == ("id", "at", "run_id")
    assert "fence" in columns()["spend"]
    assert _catalog_indexes(schema) <= _indexes(store, schema)
    _migrate(store, schema, "verify")


def test_the_postgres_ddl_differs_only_in_two_types_and_one_index() -> None:
    sqlites, postgreses = ddl(postgres=False), ddl(postgres=True)
    assert postgreses[len(sqlites) :] == catalog.POSTGRES_DDL
    for sqlite, postgres in zip(sqlites, postgreses[: len(sqlites)], strict=True):
        assert postgres == sqlite.replace(
            "INTEGER PRIMARY KEY AUTOINCREMENT",
            "BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY",
        ).replace(" REAL ", " DOUBLE PRECISION ")
    assert _catalog_indexes("postgres") - _catalog_indexes(None) == {"idempotency_key_c"}


def test_verify_requires_the_recorded_version(tmp_path: Path) -> None:
    path = tmp_path / "partial.sqlite"
    Store(path).close()
    _sqlite(path, "DELETE FROM schema_migrations")
    with pytest.raises(SchemaMismatch, match=f"missing schema version {LATEST}"):
        Store(path, migrate="verify")
    assert _versions(str(path), None) == []


@pytest.mark.parametrize("mode", ["off", "verify"])
def test_off_and_verify_do_not_create_a_missing_sqlite_file(tmp_path: Path, mode: str) -> None:
    path = tmp_path / "missing.sqlite"
    with pytest.raises(SchemaMismatch, match="does not exist"):
        Store(path, migrate=mode)
    with pytest.raises(SystemExit, match="does not exist"):
        main(["migrate", "--store", str(path), "--mode", mode])
    with pytest.raises(UnknownStore):
        run_status(str(path), "missing", spend_cap=0.5)
    assert not path.exists()


@pytest.mark.parametrize("mode", ["create", "verify"])
def test_a_store_from_a_pre_release_catalog_is_refused(tmp_path: Path, mode: str) -> None:
    path = tmp_path / "v17.sqlite"
    Store(path).close()
    _sqlite(
        path,
        *(
            f"INSERT INTO schema_migrations(version, applied_at) VALUES ({v}, 't')"
            for v in range(2, 18)
        ),
        "CREATE TABLE keel_busy_slot (tenant_id TEXT, slot TEXT)",
    )
    with pytest.raises(SchemaMismatch, match=_OTHER):
        Store(path, migrate=mode)
    with pytest.raises(SchemaMismatch, match=_OTHER):
        SpendLedger(path)
    with pytest.raises(SystemExit, match=_OTHER):
        main(["migrate", "--store", str(path), "--mode", mode])


def test_no_refusal_tells_the_operator_to_recreate_a_store_that_holds_data() -> None:
    lowered = catalog._NEW_STORE.lower()
    assert "delete" not in lowered
    assert "recreate" not in lowered
    assert "fresh store" not in lowered


def test_a_spend_table_from_before_the_catalog_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite"
    _sqlite(
        path,
        "CREATE TABLE spend (id INTEGER PRIMARY KEY, at TEXT, run_id TEXT, provider TEXT, "
        "model TEXT, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, status TEXT)",
        "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
        "cost_usd, status) VALUES ('t', 'r', 'p', 'm', 1, 1, 0.4, 'settled')",
    )
    for mode in ("create", "verify"):
        with pytest.raises(SchemaMismatch, match="not a Keel catalog"):
            Store(path, migrate=mode)
    assert _sqlite_tables(path) == {"spend"}


def test_the_migrate_command_verifies_a_created_store(tmp_path: Path, capsys) -> None:
    path = tmp_path / "cmd.sqlite"
    main(["migrate", "--store", str(path)])
    printed = capsys.readouterr().out
    assert "created tables" in printed and "grants" not in printed
    main(["migrate", "--store", str(path), "--mode", "verify"])
    assert path.is_file()


def _open_fresh(path: str, kind: str) -> None:
    (Store if kind == "store" else SpendLedger)(path).close()


def test_many_threads_and_processes_open_one_fresh_file(tmp_path: Path) -> None:
    threads = str(tmp_path / "threads.sqlite")
    kinds = [("store" if i % 2 == 0 else "ledger") for i in range(24)]
    with ThreadPoolExecutor(max_workers=24) as pool:
        list(pool.map(lambda kind: _open_fresh(threads, kind), kinds))
    Store(threads, migrate="verify").close()
    procs_path = str(tmp_path / "procs.sqlite")
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_open_fresh, args=(procs_path, kind)) for kind in kinds[:16]]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(60)
    assert [proc.exitcode for proc in procs] == [0] * 16
    Store(procs_path, migrate="verify").close()


def test_a_lone_jobs_table_is_not_a_sqlite_catalog(tmp_path: Path) -> None:
    path = tmp_path / "jobs.sqlite"
    _sqlite(path, "CREATE TABLE jobs (id TEXT)", "INSERT INTO jobs(id) VALUES ('kept')")
    Store(path).close()
    assert _sqlite_tables(path) >= {"jobs", "spend", "events"}
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("SELECT id FROM jobs").fetchone()[0] == "kept"
    finally:
        conn.close()


@pytest.mark.parametrize(
    ("foreign", "said"),
    [
        ("CREATE TABLE schema_migrations (version TEXT PRIMARY KEY)", "not a Keel catalog"),
        ("CREATE TABLE events (id TEXT)", "not a Keel catalog"),
        (
            "CREATE TABLE keel_schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT)",
            "not a catalog this Keel opens",
        ),
    ],
)
def test_another_tools_table_of_a_catalog_name_is_refused(
    tmp_path: Path, foreign: str, said: str
) -> None:
    path = tmp_path / "app.sqlite"
    _sqlite(path, foreign)
    before = _sqlite_tables(path)
    for mode in ("create", "verify"):
        with pytest.raises(SchemaMismatch, match=said):
            Store(path, migrate=mode)
    assert _sqlite_tables(path) == before


def test_schema_locks_are_separate_from_the_write_lock() -> None:
    pytest.importorskip("psycopg")
    from keel.store.catalog import _INDEX_BUILD_NS, _SCHEMA_LOCK_NS, schema_lock_key
    from keel.store.pgconn import _WRITE_LOCK_NS, write_lock_args

    assert len({_SCHEMA_LOCK_NS, _INDEX_BUILD_NS, _WRITE_LOCK_NS}) == 3
    assert write_lock_args("keel") != write_lock_args("public")
    assert schema_lock_key("public") != schema_lock_key("keel")


def test_a_schema_name_must_be_one_identifier() -> None:
    with pytest.raises(ValueError, match="invalid schema"):
        Store("postgresql://keel@127.0.0.1/db", schema="public; DROP TABLE spend")


def test_an_injected_connection_is_used_and_not_closed(tmp_path: Path) -> None:
    path = tmp_path / "borrowed.sqlite"
    raw = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    made = {}

    def factory():
        made["conn"] = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        return made["conn"]

    with Store(path, connection=raw) as store:
        store.fetchone("SELECT 1 AS n")
    raw.execute("SELECT 1")
    assert "spend" in _sqlite_tables(path)
    Store(path, connection=factory).close()
    made["conn"].execute("SELECT 1")
    raw.close()
    made["conn"].close()


@pytest.fixture
def pg_db():
    """A Postgres database of its own, dropped afterwards."""

    psycopg = pytest.importorskip("psycopg")
    from postgres_dsn import require_postgres

    admin_dsn = require_postgres()
    name = f"keel_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    try:
        yield f"{admin_dsn.rpartition('/')[0]}/{name}"
    finally:
        with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def _pg(dsn: str, statement: str, params: tuple = ()) -> list[tuple]:
    import psycopg

    with psycopg.connect(dsn, autocommit=True, connect_timeout=2) as conn:
        cursor = conn.execute(statement, params)
        return cursor.fetchall() if cursor.description else []


def _pg_tables(dsn: str, schema: str) -> set[str]:
    return {
        row[0]
        for row in _pg(dsn, "SELECT tablename FROM pg_tables WHERE schemaname = %s", (schema,))
    }


def _keel_schema_exists(dsn: str) -> bool:
    return bool(_pg(dsn, "SELECT nspname FROM pg_namespace WHERE nspname = 'keel'"))


def test_verify_creates_nothing_on_an_empty_postgres_and_passes_once_migrated(pg_db) -> None:
    with pytest.raises(SchemaMismatch, match="missing table"):
        Store(pg_db, migrate="verify")
    assert _pg_tables(pg_db, "public") == set()
    assert not _keel_schema_exists(pg_db)
    Store(pg_db).close()
    Store(pg_db, migrate="verify").close()
    main(["migrate", "--store", pg_db, "--mode", "verify"])


def test_postgres_schemas_do_not_share_spend_rows(pg_db) -> None:
    with SpendLedger(pg_db) as dedicated, SpendLedger(pg_db, schema="public") as public:
        dedicated.reserve(
            run_id="run",
            provider="fake",
            model="scripted",
            input_tokens=1,
            output_tokens=1,
            cost_usd=0.2,
        )
        assert dedicated.total("run") == pytest.approx(0.2)
        assert public.total("run") == pytest.approx(0.0)
    assert "spend" in _pg_tables(pg_db, "keel")
    assert "spend" in _pg_tables(pg_db, "public")


def test_a_public_spend_table_from_before_the_catalog_is_refused(pg_db) -> None:
    _pg(
        pg_db,
        "CREATE TABLE spend (id integer GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY, "
        "at text NOT NULL, run_id text NOT NULL, provider text NOT NULL, model text NOT NULL, "
        "input_tokens integer NOT NULL, output_tokens integer NOT NULL, "
        "cost_usd double precision NOT NULL, status text NOT NULL)",
    )
    _pg(
        pg_db,
        "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
        "cost_usd, status) VALUES ('t', 'r', 'p', 'm', 1, 1, 0.4, 'settled')",
    )
    with pytest.raises(SchemaMismatch, match="not a Keel catalog"):
        SpendLedger(pg_db, schema="public")
    assert not _keel_schema_exists(pg_db)


@pytest.mark.parametrize("table", ["jobs", "events"])
def test_a_lone_public_table_of_any_name_stays_in_public(pg_db, table: str) -> None:
    _pg(pg_db, f"CREATE TABLE {table} (id text)")
    _pg(pg_db, f"INSERT INTO {table}(id) VALUES ('kept')")
    Store(pg_db).close()
    assert _pg(pg_db, f"SELECT id FROM {table}") == [("kept",)]
    found = _pg(
        pg_db,
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = %s ORDER BY ordinal_position",
        (table,),
    )
    assert found == [("id",)]
    assert _pg_tables(pg_db, "public") == {table}
    assert "spend" in _pg_tables(pg_db, "keel")


def test_a_catalog_in_public_is_used_only_when_named(pg_db) -> None:
    Store(pg_db, schema="public").close()
    Store(pg_db, schema="public", migrate="verify").close()
    assert {"spend", "schema_migrations"} <= _pg_tables(pg_db, "public")
    assert not _keel_schema_exists(pg_db)


def _spy_close(conn):
    conn.spy_closes = closes = {"n": 0}
    real = conn.close

    def spy():
        closes["n"] += 1
        return real()

    conn.close = spy
    return conn


def test_a_borrowed_postgres_session_is_never_closed_or_replaced(pg_db) -> None:
    import psycopg

    def session(autocommit: bool = True):
        return psycopg.connect(pg_db, autocommit=autocommit, connect_timeout=2)

    plain = session()
    Store(pg_db, connection=plain).close()
    plain.execute("SELECT 1")
    plain.close()

    admin = session()
    raw = _spy_close(session())
    store = Store(pg_db, connection=raw)
    pid = raw.execute("SELECT pg_backend_pid()").fetchone()[0]
    admin.execute("SELECT pg_terminate_backend(%s)", (pid,))
    with pytest.raises(psycopg.OperationalError):
        store.fetchone("SELECT 1")
    store.close()
    assert raw.spy_closes["n"] == 0

    made = []

    def factory():
        made.append(_spy_close(session()))
        return made[-1]

    store = Store(pg_db, connection=factory)
    assert len(made) == 1
    pid = made[0].execute("SELECT pg_backend_pid()").fetchone()[0]
    admin.execute("SELECT pg_terminate_backend(%s)", (pid,))
    store.fetchone("SELECT 1")
    assert len(made) == 2
    replacement = made[1].execute("SELECT pg_backend_pid()").fetchone()[0]
    store.close()
    assert (made[0].spy_closes["n"], made[1].spy_closes["n"]) == (0, 1)
    # pg_stat_activity can still list the backend for a moment after close.
    deadline = time.monotonic() + 2.0
    left = True
    while left and time.monotonic() < deadline:
        query = "SELECT pid FROM pg_stat_activity WHERE pid = %s"
        left = admin.execute(query, (replacement,)).fetchone() is not None
        time.sleep(0.05)
    assert not left
    admin.close()


def test_a_borrowed_session_keeps_its_settings_and_its_transaction(pg_db) -> None:
    import psycopg

    raw = psycopg.connect(pg_db, autocommit=False, connect_timeout=2)
    raw.execute("SET search_path TO public")
    raw.execute("SET idle_in_transaction_session_timeout = '3min'")
    before = raw.execute("SHOW search_path").fetchone()[0]
    raw.commit()
    store = Store(pg_db, connection=raw, schema="public")
    shown = store._conn._conn.execute("SHOW idle_in_transaction_session_timeout").fetchone()
    assert shown == ("10s",)
    store.close()
    assert raw.autocommit is False
    assert raw.execute("SHOW search_path").fetchone()[0] == before
    assert raw.execute("SHOW idle_in_transaction_session_timeout").fetchone()[0] == "3min"
    raw.commit()
    with raw.transaction():
        raw.execute("CREATE TEMP TABLE mid_tx (n int)")
        with pytest.raises(RuntimeError, match="transaction"):
            Store(pg_db, connection=raw)
        raw.execute("INSERT INTO mid_tx VALUES (1)")
        assert raw.execute("SELECT n FROM mid_tx").fetchone()[0] == 1
    raw.close()


def test_verify_names_every_missing_index_and_column(populated) -> None:
    store, schema = populated
    _execute(
        store,
        schema,
        "DROP INDEX one_reserved_step",
        "DROP INDEX events_entity_seq",
        "ALTER TABLE spend DROP COLUMN fence",
    )
    before = store_rows(store, schema)
    with pytest.raises(SystemExit) as refused:
        _migrate(store, schema, "verify")
    said = str(refused.value)
    assert f"this store does not match catalog {LATEST}" in said
    for part in (
        "missing column spend.fence",
        "missing index one_reserved_step",
        "missing index events_entity_seq",
        "does not put a table or a column back",
    ):
        assert part in said
    with pytest.raises(SchemaMismatch, match="missing column spend.fence"):
        Store(store, policy=None, schema=schema, migrate="verify")
    with pytest.raises(SystemExit) as refused:
        _migrate(store, schema, "create")
    assert "missing column spend.fence" in str(refused.value)
    assert "Restore the store from a backup" in str(refused.value)
    # It does not build the indexes either: the store is left exactly as it was found.
    assert store_rows(store, schema) == before
    assert not {"one_reserved_step", "events_entity_seq"} & _indexes(store, schema)


def test_create_refuses_a_store_that_lost_a_table(populated) -> None:
    store, schema = populated
    _execute(store, schema, "DROP TABLE run_fence")
    for mode in ("verify", "create"):
        with pytest.raises(SystemExit, match="missing table run_fence"):
            _migrate(store, schema, mode)
    with open_readonly(store, schema=schema) as reader:
        tables = {
            str(row["name"])
            for row in reader.fetchall(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
                if schema is None
                else "SELECT table_name AS name FROM information_schema.tables "
                f"WHERE table_schema = '{schema}'"
            )
        }
    assert not any(name.endswith("run_fence") for name in tables)


def test_create_builds_missing_indexes_again_and_says_so(populated, capsys) -> None:
    store, schema = populated
    _execute(store, schema, "DROP INDEX one_reserved_step", "DROP INDEX spans_parent")
    before = store_rows(store, schema)
    # A worker's open (``init``) checks versions only, so it neither notices nor builds them.
    Store(store, policy=None, schema=schema).close()
    assert not {"one_reserved_step", "spans_parent"} & _indexes(store, schema)
    with pytest.raises(SystemExit) as refused:
        _migrate(store, schema, "verify")
    said = str(refused.value)
    assert "missing index spans_parent; missing index one_reserved_step" in said
    assert "Run `keel migrate --mode create`" in said
    capsys.readouterr()

    _migrate(store, schema, "create")

    printed = capsys.readouterr().out
    assert printed == "built missing indexes again: spans_parent, one_reserved_step\n"
    assert {"one_reserved_step", "spans_parent"} <= _indexes(store, schema)
    assert store_rows(store, schema) == before
    _migrate(store, schema, "verify")
    assert _start(store, schema).status == "waiting"
    # The rebuilt index is the unique one: a second reservation for a step is refused again.
    insert = (
        "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
        "cost_usd, status, step_key) VALUES ('t', 'x', 'p', 'm', 0, 0, 0, 'reserved', 'x:s')"
    )
    _execute(store, schema, insert)
    with pytest.raises(Exception, match="(?i)unique"):
        _execute(store, schema, insert)
    _migrate(store, schema, "create")
    assert capsys.readouterr().out.splitlines()[-1] == f"catalog {LATEST}, nothing to do"


def test_keel_migrate_says_what_it_created_and_then_nothing(layout, capsys) -> None:
    store, schema = layout
    _migrate(store, schema)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "created tables: " + ", ".join(("schema_migrations", *TABLES))
    assert lines[1] == f"created catalog version {LATEST}"
    # Only a Postgres store has roles to grant the new tables to.
    assert ("Run `keel grants --apply` on this store again" in "\n".join(lines)) is bool(schema)
    # A repeat says it ran and changed nothing, so it is told from a command that failed.
    _migrate(store, schema, "create")
    _migrate(store, schema, "verify")
    assert capsys.readouterr().out.splitlines() == [
        f"catalog {LATEST}, nothing to do",
        f"catalog {LATEST} verified, nothing changed",
    ]


def _reads(store: str, schema: str | None):
    """Each read path, by name."""

    tables = _tables(schema)
    return {
        "run_status": lambda: run_status(store, "r", schema=schema),
        "list_runs": lambda: list_runs(store, schema=schema),
        "run_report": lambda: run_report(store, "r", schema=schema),
        "pending_approvals": lambda: pending_approvals(store, "r", schema=schema),
        "due_waits": lambda: due_waits(store, schema=schema),
        "open_readonly": lambda: open_readonly(store, schema=schema).close(),
        "keel runs list": lambda: runs_main(["list", "--store", store, *tables]),
        "keel runs due": lambda: runs_main(["due", "--store", store, *tables]),
        "keel runs health": lambda: runs_main(["health", "--store", store, *tables]),
        "keel runs show": lambda: runs_main(["show", "r", "--store", store, *tables]),
        "keel runs report": lambda: runs_main(["report", "r", "--store", store, *tables]),
    }


def test_a_newer_store_is_refused_by_every_write_and_read_with_one_message(
    populated, capsys
) -> None:
    store, schema = populated
    _record(store, schema, LATEST + 1)
    before = store_rows(store, schema)
    with pytest.raises(SchemaMismatch) as write:
        Store(store, policy=None, schema=schema)
    said = str(write.value)
    assert re.search(_NEWER, said)
    assert "Upgrade Keel; do not recreate the store." in said
    for mode in ("create", "init", "verify"):
        with pytest.raises(SchemaMismatch) as refused:
            Store(store, policy=None, schema=schema, migrate=mode)
        assert str(refused.value) == said
    with pytest.raises(SchemaMismatch, match=_NEWER):
        SpendLedger(store, policy=None, schema=schema)
    with pytest.raises(SystemExit, match=_NEWER):
        _migrate(store, schema)
    for name, read in _reads(store, schema).items():
        if name.startswith("keel "):
            capsys.readouterr()
            assert read() == 1, name
            got = capsys.readouterr()
            assert (got.err.strip(), got.out) == (said, ""), name
        else:
            with pytest.raises(SchemaMismatch) as refused:
                read()
            assert str(refused.value) == said, name
    assert store_rows(store, schema) == before
    # A tool can still open it to inspect it.
    with open_readonly(store, schema=schema, any_catalog=True) as reader:
        rows = reader.fetchall("SELECT version FROM schema_migrations")
    assert max(int(row["version"]) for row in rows) == LATEST + 1


def _foreign(store: str, schema: str | None, *statements: str) -> None:
    """Run ``statements`` in a layout Keel has not created: a new file, or a new schema."""

    if schema is None:
        _sqlite(Path(store), *statements)
        return
    _pg(store, f"CREATE SCHEMA {schema}")
    for statement in statements:
        _pg(store, f"SET search_path TO {schema}; {statement}")


_NOT_OPENED = {
    "prefixed": (
        "CREATE TABLE keel_schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT)",
        "CREATE TABLE keel_idempotency (key TEXT PRIMARY KEY, result TEXT)",
    ),
    "no-catalog": ("CREATE TABLE idempotency (key TEXT PRIMARY KEY, result TEXT)",),
    "another-catalog": ("CREATE TABLE schema_migrations (version TEXT PRIMARY KEY)",),
}


@pytest.mark.parametrize("kind", list(_NOT_OPENED))
def test_a_store_no_write_opens_is_refused_by_every_read_with_the_same_message(
    layout, capsys, kind: str
) -> None:
    store, schema = layout
    _foreign(store, schema, *_NOT_OPENED[kind])
    with pytest.raises(SchemaMismatch) as write:
        Store(store, policy=None, schema=schema)
    said = str(write.value)
    for name, read in _reads(store, schema).items():
        if name.startswith("keel "):
            capsys.readouterr()
            assert read() == 1, name
            got = capsys.readouterr()
            assert (got.err.strip(), got.out) == (said, ""), name
        else:
            with pytest.raises(SchemaMismatch) as refused:
                read()
            assert str(refused.value) == said, name
    service = Service(store, schema=schema, tasks={})
    _host, port = service.start()
    try:
        answers = [_call(f"http://127.0.0.1:{port}{path}") for path in ("/runs/r", "/ui/runs")]
    finally:
        service.stop()
        clear_drain()
    for status, body in answers:
        assert status == 503
        assert json.loads(body) == {"error": "SchemaMismatch", "detail": said}


def test_a_default_layout_beside_a_store_in_public_is_refused_on_read(pg_db) -> None:
    Store(pg_db, policy=None, schema="public").close()
    with pytest.raises(SchemaMismatch) as write:
        Store(pg_db, policy=None)
    said = str(write.value)
    assert "schema 'public' holds one" in said
    for name, read in _reads(pg_db, None).items():
        if name.startswith("keel "):
            assert read() == 1, name
        else:
            with pytest.raises(SchemaMismatch) as refused:
                read()
            assert str(refused.value) == said, name
    assert not _keel_schema_exists(pg_db)


def test_a_file_that_is_not_there_and_an_empty_one_do_not_read_as_another_catalog(
    tmp_path: Path, capsys
) -> None:
    missing = str(tmp_path / "missing.sqlite")
    for name, read in _reads(missing, None).items():
        if name.startswith("keel "):
            capsys.readouterr()
            assert read() == 1, name
            assert capsys.readouterr().err.strip() == f"no such store: {missing}", name
        else:
            with pytest.raises(UnknownStore, match="no such store"):
                read()
    assert not Path(missing).exists()

    empty = tmp_path / "empty.sqlite"
    empty.touch()
    store = str(empty)
    assert list_runs(store) == []
    assert pending_approvals(store, "r") == []
    assert due_waits(store) == []
    assert run_status(store, "r").status is None
    open_readonly(store).close()
    for command in ("list", "due", "health"):
        capsys.readouterr()
        assert runs_main([command, "--store", store]) == 1
        assert capsys.readouterr().err.startswith(f"no Keel tables in {store}: nothing was read")
    assert empty.stat().st_size == 0
    # Its first run creates the catalog, as in a file that was not there.
    Store(store).close()


def test_keel_traces_refuses_a_newer_store(layout, capsys) -> None:
    # ``keel traces`` takes no schema, so the run lives in the database's default layout. On
    # Postgres other tests share that layout: the run id is this test's own, and the version
    # row is taken out again whatever happens.
    store, _schema = layout
    run_id = f"gate-{uuid.uuid4().hex[:8]}"
    done = run(
        name="welcome",
        goal="g",
        steps=(Step("draft"),),
        store=store,
        run_id=run_id,
        model=lambda step: "ok",
        call_cost=0.01,
    )
    assert done.status == "done"
    assert traces_main([run_id, "--store", store]) == 0
    assert f"run {run_id} [ok]" in capsys.readouterr().out
    _record(store, None, LATEST + 1)
    try:
        assert traces_main([run_id, "--store", store]) == 1
    finally:
        _execute(store, None, f"DELETE FROM schema_migrations WHERE version >= {LATEST + 1}")
    got = capsys.readouterr()
    assert got.out == ""
    assert "written by a newer version of Keel" in got.err
    assert got.err.count("\n") == 1
    assert traces_main([run_id, "--store", store]) == 0


def test_a_pre_release_version_beside_this_one_is_refused_on_read(populated) -> None:
    store, schema = populated
    _record(store, schema, 7)
    with pytest.raises(SchemaMismatch, match="pre-release|new store"):
        run_status(store, "r", schema=schema)


def test_a_database_with_no_catalog_still_reads_as_empty(layout) -> None:
    store, schema = layout
    if schema is None:
        sqlite3.connect(store).close()
        open(store, "ab").close()
    with open_readonly(store, schema=schema) as reader:
        assert reader.schema == schema


_ROOT = Path(__file__).resolve().parents[2]
_GOLDEN = (_ROOT / "tests" / "golden_grants.sql").read_text()


def test_the_grants_sql_matches_the_golden_file() -> None:
    sql = grants_sql()
    assert sql == _GOLDEN
    assert "ALL TABLES" not in sql
    assert "public" not in sql
    assert sql.count('ON SCHEMA "keel"') == 3
    reader = [line for line in sql.splitlines() if line.endswith('TO "keel_reader";')]
    assert reader[0].startswith("GRANT USAGE ON SCHEMA")
    assert reader[1].startswith("GRANT SELECT ON TABLE")
    assert "INSERT" not in reader[1]
    writer = [line for line in sql.splitlines() if line.endswith('TO "keel_writer";')]
    assert "INSERT, UPDATE" in writer[1]
    assert writer[2].startswith("GRANT DELETE ON TABLE")
    assert '"spend"' in writer[2]
    assert "CREATE ON SCHEMA" not in " ".join(writer)
    migrator = [line for line in sql.splitlines() if "keel_migrator" in line]
    assert migrator[0] == 'GRANT USAGE, CREATE ON SCHEMA "keel" TO "keel_migrator";'
    assert any(line.startswith("ALTER TABLE") and "OWNER TO" in line for line in migrator)
    # The writer reads the version table and nothing lets it write a version row.
    assert '"schema_migrations"' not in writer[1]
    # The same goes for the spend totals: the triggers on ``spend`` keep them as their owner.
    assert '"spend_total"' not in writer[1] + writer[2]
    assert writer[3] == (
        'GRANT SELECT ON TABLE "keel"."schema_migrations", "keel"."spend_total" TO "keel_writer";'
    )
    # No default privileges are granted: they would cover every table in the schema.
    defaults = [line for line in sql.splitlines() if "DEFAULT PRIVILEGES" in line]
    assert len(defaults) == 2 and all(" REVOKE ALL ON TABLES FROM " in line for line in defaults)
    assert not [line for line in sql.splitlines() if "GRANT" in line and "DEFAULT" in line]


def test_every_runtime_delete_is_granted_to_the_writer() -> None:
    names = set()
    for path in (_ROOT / "src" / "keel").rglob("*.py"):
        names.update(re.findall(r"DELETE\s+FROM\s+([A-Za-z_][A-Za-z0-9_]*)", path.read_text()))
    assert names
    # Only a migration and the triggers on ``spend``, which run as their owner, clear totals.
    names -= {"spend_total", "spend_total_replaced"}
    assert set(WRITER_DELETE) == names
    lines = grants_sql().splitlines()
    for name in names:
        assert any(
            line.startswith("GRANT DELETE ON TABLE") and f'"{name}"' in line for line in lines
        ), name


def test_the_grants_command_prints_one_role_and_does_not_apply(capsys) -> None:
    sql = grants_sql(roles=frozenset({"reader"}), schema="app")
    assert "keel_reader" in sql
    assert "keel_writer" not in sql and "keel_migrator" not in sql
    assert '"app"."spend"' in sql
    assert '"keel"' not in sql
    main(["grants", "--schema", "keel"])
    assert capsys.readouterr().out == _GOLDEN
    main(["grants", "--role", "reader"])
    assert '"keel"."spend"' in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--apply needs --store"):
        main(["grants", "--apply"])
    with pytest.raises(SystemExit, match="invalid schema"):
        main(["grants", "--schema", "a;b"])
    with pytest.raises(SystemExit, match="invalid role"):
        main(["grants", "--reader", 'r"ole'])


def _reserve(ledger: SpendLedger) -> int:
    return ledger.reserve(
        run_id="r",
        provider="openai",
        model="gpt-5-mini",
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.01,
    )


def _untouched(store: str, schema: str | None) -> bool:
    """Nothing of the catalog exists: no SQLite file, or no such Postgres schema."""

    if schema is None:
        return not Path(store).exists()
    query = "SELECT 1 FROM information_schema.schemata WHERE schema_name = %s"
    return not _pg(store, query, (schema,))


def test_a_writer_cannot_create_and_a_reader_cannot_write(layout, tmp_path: Path) -> None:
    store, schema = layout
    writer = Policy(spend_cap=1, role="writer")
    with pytest.raises(PolicyError, match="role 'writer' cannot migrate") as refused:
        Store(store, migrate="create", policy=writer, schema=schema)
    assert "migrator" in str(refused.value)
    assert _untouched(store, schema)
    # A writer's ledger only verifies: it does not make the catalog either.
    with pytest.raises(SchemaMismatch):
        SpendLedger(store, policy=writer, schema=schema)
    if schema is None and Path(store).exists():
        assert "spend" not in _sqlite_tables(store)

    Store(store, schema=schema).close()
    verified = Store(store, migrate="verify", policy=writer, schema=schema)
    with pytest.raises(PolicyError, match="role 'writer' cannot migrate"):
        verified.migrate("create")
    verified.close()
    with SpendLedger(store, policy=Policy.dashboard(), schema=schema) as ledger:
        with pytest.raises(PolicyError, match="role 'reader' cannot write") as write:
            _reserve(ledger)
        assert "writer" in str(write.value)
    with SpendLedger(store, policy=Policy(spend_cap=1, role="migrator"), schema=schema) as owned:
        with pytest.raises(PolicyError, match="role 'migrator' cannot write"):
            _reserve(owned)
    reader = Store(store, migrate="off", policy=Policy.dashboard(), schema=schema)
    with pytest.raises(PolicyError, match="role 'reader' cannot write"), reader.transaction():
        pass
    reader.close()

    missing = tmp_path / "cli.sqlite"
    for role in ("writer", "reader"):
        with pytest.raises(SystemExit, match=f"role '{role}' cannot migrate"):
            main(["migrate", "--store", str(missing), "--mode", "create", "--role", role])


class _Echo:
    provider = "openai"
    model = "gpt-5-mini"

    async def complete(self, request: CompletionRequest) -> Completion:
        del request
        return Completion(content="ok", input_tokens=1, output_tokens=1)


@pytest.mark.asyncio
async def test_a_reader_wrap_does_not_reserve(tmp_path: Path) -> None:
    path = tmp_path / "read.sqlite"
    Store(path).close()
    with wrap(
        _Echo(), spend_cap=1, store=path, policy=Policy.dashboard(), run_id="read"
    ) as wrapped:
        with pytest.raises(PolicyError, match="role 'reader' cannot write"):
            await wrapped.complete(CompletionRequest(messages=[Message(role="user", content="hi")]))


def _as(dsn: str, user: str) -> str:
    """``dsn`` with its user replaced, keeping any password."""

    parts = urlsplit(dsn)
    host = (parts.hostname or "") + (f":{parts.port}" if parts.port is not None else "")
    auth = user if parts.password is None else f"{user}:{parts.password}"
    swapped = urlunsplit((parts.scheme, f"{auth}@{host}", parts.path, parts.query, parts.fragment))
    assert urlsplit(swapped).username == user
    return swapped


def test_the_user_swap_replaces_any_username_and_keeps_the_password() -> None:
    swapped = _as("postgresql://pg@127.0.0.1:54329/postgres", "keel_reader")
    assert swapped == "postgresql://keel_reader@127.0.0.1:54329/postgres"
    secret = _as("postgresql://pg:secret@127.0.0.1:5432/db", "keel_reader")
    assert secret == "postgresql://keel_reader:secret@127.0.0.1:5432/db"


@pytest.fixture
def roles(pg_db: str):
    """Make login roles in ``pg_db`` with ``roles(*kinds)``; they are dropped afterwards."""

    psycopg = pytest.importorskip("psycopg")
    suffix = uuid.uuid4().hex[:10]
    admin = psycopg.connect(pg_db, autocommit=True)
    made: list[str] = []

    def make(*kinds: str) -> list[str]:
        names = [f"keel_{kind[0]}_{suffix}" for kind in kinds]
        try:
            for name in names:
                admin.execute(f'CREATE ROLE "{name}" LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE')
                made.append(name)
        except psycopg.Error as err:
            pytest.skip(f"could not create roles ({err})")
        return names

    make.admin = admin
    try:
        yield make
    finally:
        for name in made:
            admin.execute(f'DROP OWNED BY "{name}"')
            admin.execute(f'DROP ROLE "{name}"')
        admin.close()


_INSERT_SPEND = (
    'INSERT INTO "keel"."spend" '
    "(id, at, run_id, provider, model, input_tokens, output_tokens, cost_usd, status) "
    "VALUES (1, 't', 'r', 'openai', 'gpt-5-mini', 0, 0, 0, 'reserved')"
)


def test_a_reader_role_cannot_write_and_a_writer_cannot_migrate(pg_db: str, roles) -> None:
    import psycopg

    Store(pg_db, schema="keel").close()
    reader, writer = roles("reader", "writer")
    admin = roles.admin
    admin.execute(
        f'GRANT CONNECT ON DATABASE "{pg_db.rpartition("/")[2]}" TO "{reader}", "{writer}"'
    )
    sql = grants_sql(
        schema="keel", reader=reader, writer=writer, roles=frozenset({"reader", "writer"})
    )
    for statement in sql.split(";"):
        if statement.strip():
            admin.execute(statement)
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        _pg(_as(pg_db, reader), _INSERT_SPEND)
    with psycopg.connect(_as(pg_db, writer), autocommit=True) as conn:
        conn.execute(_INSERT_SPEND)
        conn.execute('DELETE FROM "keel"."spend"')
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute('CREATE TABLE "keel"."keel_not_catalog" (id int)')
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        _pg(_as(pg_db, reader), 'DELETE FROM "keel"."spend"')


_OLD_GRANTS = (
    'GRANT SELECT, INSERT, UPDATE ON TABLE "keel"."schema_migrations" TO "{writer}"',
    'ALTER DEFAULT PRIVILEGES FOR ROLE "{migrator}" IN SCHEMA "keel" '
    'GRANT SELECT ON TABLES TO "{reader}"',
    'ALTER DEFAULT PRIVILEGES FOR ROLE "{migrator}" IN SCHEMA "keel" '
    'GRANT SELECT, INSERT, UPDATE ON TABLES TO "{writer}"',
)
_VERSION_ROW = 'INSERT INTO "keel"."schema_migrations"(version, applied_at) VALUES (99, 1)'


@pytest.mark.parametrize("set_up_by", ["this release", "a release before catalog 19"])
def test_grants_stop_at_the_catalog_and_the_writer_cannot_record_a_version(
    pg_db: str, roles, set_up_by: str
) -> None:
    """Real roles: the migrator alters, the writer writes rows but no version, and a table
    another tool makes in the schema later is nobody's. Running the grants on a store an older
    release set up takes its wider grants back."""

    import psycopg

    from keel.store.grants import grant_statements

    Store(pg_db, schema="keel").close()
    reader, writer, migrator = roles("reader", "writer", "migrator")
    admin = roles.admin
    names = f'"{reader}", "{writer}", "{migrator}"'
    admin.execute(f'GRANT CONNECT ON DATABASE "{pg_db.rpartition("/")[2]}" TO {names}')
    admin.execute(f'GRANT USAGE ON SCHEMA "keel" TO "{migrator}"')
    as_migrator, as_writer = _as(pg_db, migrator), _as(pg_db, writer)
    with pytest.raises(psycopg.Error, match="must be owner"):
        _pg(as_migrator, 'ALTER TABLE "keel"."spend" ADD COLUMN keel_probe int')
    if set_up_by != "this release":
        for statement in _OLD_GRANTS:
            admin.execute(statement.format(reader=reader, writer=writer, migrator=migrator))
        admin.execute(f'GRANT USAGE ON SCHEMA "keel" TO "{writer}"')
        _pg(as_writer, _VERSION_ROW)
        admin.execute('DELETE FROM "keel"."schema_migrations" WHERE version = 99')
    for statement in grant_statements(
        schema="keel", reader=reader, writer=writer, migrator=migrator
    ):
        admin.execute(statement)
    with psycopg.connect(as_migrator, autocommit=True) as conn:
        conn.execute('ALTER TABLE "keel"."spend" ADD COLUMN keel_probe int')
        conn.execute('ALTER TABLE "keel"."spend" DROP COLUMN keel_probe')
        # Another tool's table in the same schema, made after the grants.
        conn.execute('CREATE TABLE "keel"."other_spend" (id int)')
        conn.execute('INSERT INTO "keel"."schema_migrations" VALUES (98, 1)')
        conn.execute('DELETE FROM "keel"."schema_migrations" WHERE version = 98')
    with psycopg.connect(_as(pg_db, reader), autocommit=True) as conn:
        conn.execute('SELECT version FROM "keel"."schema_migrations"')
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute('SELECT id FROM "keel"."other_spend"')
    with psycopg.connect(as_writer, autocommit=True) as conn:
        assert conn.execute('SELECT count(*) FROM "keel"."schema_migrations"').fetchone() == (1,)
        for refused in (
            _VERSION_ROW,
            'UPDATE "keel"."schema_migrations" SET version = 99',
            'DELETE FROM "keel"."schema_migrations"',
            'SELECT id FROM "keel"."other_spend"',
            'INSERT INTO "keel"."other_spend"(id) VALUES (1)',
        ):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(refused)
        conn.execute('DELETE FROM "keel"."spend"')
    # The writer still opens the store and runs: it only reads the version rows.
    Store(as_writer, schema="keel").close()
    writer_policy = Policy(spend_cap=1, role="writer")
    Store(as_writer, migrate="verify", policy=writer_policy, schema="keel").close()


def test_grants_apply_commits_the_reader_grants_and_rolls_back_a_failed_set(
    pg_db: str, roles, capsys
) -> None:
    import psycopg

    from keel.store.migrate import _apply

    main(["migrate", "--store", pg_db])
    assert "Run `keel grants --apply` on this store again" in capsys.readouterr().out
    (role,) = roles("reader")
    main(["grants", "--apply", "--store", pg_db, "--role", "reader", "--reader", role])
    printed = capsys.readouterr().out
    assert '"keel"."spend"' in printed and "GRANT SELECT ON TABLE" in printed

    def has(privilege: str, on: str = "TABLE", name: str = "keel.spend") -> bool:
        query = f"SELECT has_{on.lower()}_privilege(%s, %s, %s)"
        return _pg(pg_db, query, (role, name, privilege))[0][0]

    assert (has("SELECT"), has("INSERT")) == (True, False)
    with pytest.raises(psycopg.Error):
        _apply(
            pg_db,
            [
                f'GRANT CREATE ON SCHEMA "keel" TO "{role}"',
                f'GRANT SELECT ON TABLE "keel"."keel_missing" TO "{role}"',
            ],
        )
    assert has("CREATE", "SCHEMA", "keel") is False


@pytest.fixture
def guide_roles(pg_db: str, roles) -> tuple[str, str, str]:
    """The Postgres guide's setup: the migrator migrates and applies the default grants.

    Returns the store URL as the reader, the writer and the migrator.
    """

    reader, writer, migrator = roles("reader", "writer", "migrator")
    roles.admin.execute(f'GRANT CREATE ON DATABASE "{pg_db.rpartition("/")[2]}" TO "{migrator}"')
    as_migrator = _as(pg_db, migrator)
    main(["migrate", "--store", as_migrator, "--mode", "create", "--role", "migrator"])
    names = ["--reader", reader, "--writer", writer, "--migrator", migrator]
    main(["grants", *names, "--apply", "--store", as_migrator])
    result = run(
        name="greet",
        goal="Welcome Dana",
        steps=(Step("answer"),),
        store=_as(pg_db, writer),
        model=lambda step: f"Hello: {step.goal}",
        run_id="greet-1",
        call_cost=0.01,
    )
    assert (result.status, result.charged_usd) == ("done", 0.01)
    return _as(pg_db, reader), _as(pg_db, writer), as_migrator


def test_the_postgres_guide_runs_as_written(guide_roles) -> None:
    import psycopg

    as_reader, as_writer, _as_migrator = guide_roles
    assert run_status(as_reader, "greet-1").status == "done"
    assert [found["run_id"] for found in list_runs(as_reader)] == ["greet-1"]
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        _pg(as_writer, 'CREATE TABLE "keel"."not_catalog" (id int)')


def test_prune_is_the_migrators_work_and_the_writer_cannot_do_it(guide_roles) -> None:
    """The writer may delete only where a running step must, so it cannot remove a run."""

    import psycopg

    from keel.ops.prune import prune_runs

    as_reader, as_writer, as_migrator = guide_roles
    later = datetime.now(UTC) + timedelta(days=40)
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        prune_runs(as_writer, older_than=timedelta(days=30), now=later)
    assert run_status(as_reader, "greet-1").status == "done"
    result = prune_runs(as_migrator, older_than=timedelta(days=30), now=later)
    assert result.runs == ["greet-1"]
    assert run_status(as_reader, "greet-1").status is None
    # The writer's cap sums still see the dollar the pruned run spent.
    with SpendLedger(as_writer) as ledger:
        assert ledger.total() == pytest.approx(0.01)


@pytest.fixture
def old(populated: tuple[str, str | None]) -> tuple[str, str | None]:
    """A store recording a pre-release catalog, holding a run that waits on ``shipped``."""

    store, schema = populated
    at_catalog(store, schema, 1, 18)
    return populated


def _refused_and_unchanged(old, call, match: str = _PRE_RELEASE) -> None:
    store, schema = old
    before = store_rows(store, schema)
    with pytest.raises(SchemaMismatch, match=match):
        call(store, schema)
    assert store_rows(store, schema) == before


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(_start, id="run"),
        pytest.param(
            lambda store, schema: mark_failed(
                store, "r", "PolicyError", schema=schema, message="refused"
            ),
            id="mark-failed",
        ),
        pytest.param(
            lambda store, schema: SpendLedger(store, policy=None, schema=schema), id="ledger"
        ),
        pytest.param(
            lambda store, schema: Store(
                store,
                policy=Policy(role="migrator", spend_cap=1.0),
                schema=schema,
                migrate="create",
            ),
            id="a-migrator-policy",
        ),
        *(
            pytest.param(
                lambda store, schema, mode=mode: Store(
                    store, policy=None, schema=schema, migrate=mode
                ),
                id=f"store-{mode}",
            )
            for mode in ("create", "init", "verify")
        ),
    ],
)
def test_every_writer_on_an_old_catalog_is_refused_and_changes_nothing(old, call) -> None:
    _refused_and_unchanged(old, call)


def test_signal_on_an_old_catalog_is_refused_and_changes_nothing(old) -> None:
    _refused_and_unchanged(
        old, lambda store, schema: signal(store, "r", "shipped", {"x": 1}, schema=schema)
    )


def test_cancel_run_on_an_old_catalog_is_refused_and_changes_nothing(old) -> None:
    _refused_and_unchanged(
        old, lambda store, schema: cancel_run(store, "r", by="ops", schema=schema)
    )


def test_keel_migrate_refuses_an_old_catalog_and_changes_nothing(old) -> None:
    store, schema = old
    before = store_rows(store, schema)
    with pytest.raises(SystemExit, match=_PRE_RELEASE):
        _migrate(store, schema)
    assert store_rows(store, schema) == before
    assert _versions(store, schema) == [1, 18]


@pytest.mark.parametrize(
    "args",
    [("signal", "r", "shipped", "--payload", "{}"), ("cancel", "r", "--by", "ops")],
    ids=["signal", "cancel"],
)
def test_keel_runs_as_a_writer_on_an_old_catalog_is_refused_and_changes_nothing(
    old, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args
) -> None:
    store, schema = old
    monkeypatch.setenv("KEEL_ROLE", "writer")
    monkeypatch.setenv("KEEL_SPEND_CAP", "1")
    before = store_rows(store, schema)
    assert runs_main([*args, "--store", store, *_tables(schema)]) == 1
    assert _OTHER in capsys.readouterr().err
    assert store_rows(store, schema) == before


def test_every_read_path_refuses_a_pre_release_store(old, capsys) -> None:
    store, schema = old
    before = store_rows(store, schema)
    for name, read in _reads(store, schema).items():
        if name.startswith("keel "):
            assert read() == 1, name
            assert re.search(_PRE_RELEASE, capsys.readouterr().err), name
        else:
            with pytest.raises(SchemaMismatch, match=_PRE_RELEASE):
                read()
    assert store_rows(store, schema) == before


def _refused_before_the_run(call):
    raise PolicyError("refused before the run opened")


def test_serve_queue_on_an_old_catalog_refuses_a_post_and_keeps_a_queued_job(
    old, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, schema = old
    monkeypatch.setenv("KEEL_ROLE", "writer")
    # A job accepted before the store's catalog changed.
    job = {"enqueued_at": "2026-01-01T00:00:00+00:00", "input": {}, "run_id": "queued"}
    with Store(store, policy=None, schema=schema, migrate="off") as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, '', 'waiting', ?, '1970-01-01T00:00:00+00:00')",
            (job_key("queued"), json.dumps({**job, "task": "push"})),
        )
    before = store_rows(store, schema)
    service = Service(store, schema=schema, queue=True, tasks={"push": _refused_before_the_run})
    _host, port = service.start()
    base = f"http://127.0.0.1:{port}"
    try:
        posted, body = _post(base, {"task": "push", "run_id": "new", "input": {}})
        cancelled, cancel_body = _call(f"{base}/runs/r/cancel", json.dumps({"by": "ops"}).encode())
        # The dispatcher polls every 50 ms: ten chances at the queued job.
        time.sleep(0.5)
        looked, _status = _get(base + "/runs/queued")
    finally:
        service.stop()
        clear_drain()
    assert (posted, body["error"]) == (503, "SchemaMismatch")
    assert _OTHER in body["detail"]
    assert (cancelled, json.loads(cancel_body)["error"]) == (503, "SchemaMismatch")
    # Reads are refused too: the store's rows may not be in this Keel's form.
    assert looked == 503
    assert store_rows(store, schema) == before


@pytest.fixture
def unindexed(layout: tuple[str, str | None]) -> tuple[str, str | None]:
    """A store with two waiting runs whose indexes were dropped, as a restore may leave it.

    Each run spent on two steps, so run ids repeat in ``spend``.
    """

    store, schema = layout
    for run_id in ("r1", "r2"):
        assert _start(store, schema, run_id, drafts=("draft", "review")).status == "waiting"
    _execute(store, schema, *(f"DROP INDEX {name}" for name in _catalog_indexes(schema)))
    assert not _indexes(store, schema) & _catalog_indexes(schema)
    return layout


def test_a_repair_that_stops_part_way_is_run_again(unindexed, monkeypatch, capsys) -> None:
    store, schema = unindexed
    before = store_rows(store, schema)
    with pytest.raises(SchemaMismatch, match="missing index"):
        Store(store, policy=None, schema=schema, migrate="verify")
    broken = tuple(
        statement.replace("(parent_run_id)", "(no_such_column)") for statement in catalog.DDL
    )
    monkeypatch.setattr(catalog, "DDL", broken)
    with pytest.raises(Exception, match="no_such_column"):
        Store(store, policy=None, schema=schema, migrate="create")
    assert store_rows(store, schema) == before
    if schema is None:
        assert not _indexes(store, schema) & _catalog_indexes(schema)
    monkeypatch.undo()
    capsys.readouterr()
    _migrate(store, schema)
    assert "built missing indexes again" in capsys.readouterr().out
    assert store_rows(store, schema) == before
    assert _versions(store, schema) == [LATEST]
    assert _catalog_indexes(schema) <= _indexes(store, schema)
    _migrate(store, schema, "verify")
    assert _start(store, schema, "r1", drafts=("draft", "review")).status == "waiting"


def _index_rows(store: str, schema: str) -> dict[str, tuple[bool, str]]:
    with open_readonly(store, schema=schema) as reader:
        rows = reader.fetchall(
            "SELECT c.relname AS name, i.indisvalid AS valid, pg_get_indexdef(c.oid) AS ddl "
            "FROM pg_index AS i JOIN pg_class AS c ON c.oid = i.indexrelid "
            "JOIN pg_namespace AS n ON n.oid = c.relnamespace WHERE n.nspname = ?",
            (schema,),
        )
    return {str(row["name"]): (bool(row["valid"]), str(row["ddl"])) for row in rows}


@pytest.mark.parametrize("backend", ["postgres"])
def test_postgres_rebuilds_an_index_a_stopped_build_left_invalid(unindexed) -> None:
    import psycopg
    from psycopg import sql

    store, schema = unindexed
    # A concurrent build that fails leaves its index behind, marked invalid: here a unique
    # one over run ids that repeat.
    with psycopg.connect(store, autocommit=True) as conn:
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute(
                sql.SQL(
                    "CREATE UNIQUE INDEX CONCURRENTLY spend_run_step ON {}.spend(run_id)"
                ).format(sql.Identifier(schema))
            )
    assert _index_rows(store, schema)["spend_run_step"][0] is False
    _migrate(store, schema)
    valid, ddl_text = _index_rows(store, schema)["spend_run_step"]
    assert valid and "UNIQUE" not in ddl_text and "(run_id, step_key)" in ddl_text
    assert all(_index_rows(store, schema)[name][0] for name in _catalog_indexes(schema))
    assert _versions(store, schema) == [LATEST]


@pytest.mark.parametrize("backend", ["postgres"])
def test_postgres_builds_the_indexes_while_a_worker_writes(unindexed, monkeypatch) -> None:
    from keel.store.pgconn import PgConnection

    store, schema = unindexed
    monkeypatch.setenv("KEEL_PG_LOCK_WAIT_SECONDS", "1")
    built: list[str] = []
    unlocked = PgConnection.execute_unlocked

    def build(self, statement, params=()):
        # A worker writes while the migrator is building. It holds the store's write lock for
        # its transaction, which the migrator must not be holding.
        with Store(store, schema=schema, migrate="off") as worker, worker.transaction() as conn:
            conn.execute(
                "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                "VALUES (?, '', 'completed', NULL, '')",
                (f"during:{len(built)}",),
            )
        built.append(statement)
        return unlocked(self, statement, params)

    monkeypatch.setattr(PgConnection, "execute_unlocked", build)
    _migrate(store, schema)
    assert len(built) == len(_catalog_indexes(schema))
    assert all(" INDEX CONCURRENTLY " in statement for statement in built)
    assert all(_index_rows(store, schema)[name][0] for name in _catalog_indexes(schema))
    written = [row for row in store_rows(store, schema)["idempotency"] if "during:" in row[0]]
    assert len(written) == len(_catalog_indexes(schema))
