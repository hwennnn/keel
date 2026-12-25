"""Opening a Postgres store that is as it should be takes no lock; anything else is settled or
refused by the locked check, as if the quick look had not been there."""

import multiprocessing
from collections.abc import Callable

import pytest
from tests.store.test_catalog_migrate import _as, _open_fresh, _pg, pg_db, roles  # noqa: F401

import keel.store.catalog as catalog
from keel.spend.ledger import SpendLedger
from keel.store.catalog import LATEST
from keel.store.db import Store
from keel.store.pgconn import PgConnection, write_lock_args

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
    "table not kept on a crash": "ALTER TABLE {s}.run_parent SET UNLOGGED",
    "column missing": "ALTER TABLE {s}.spans DROP COLUMN detail",
    "column of another type": "ALTER TABLE {s}.spans ALTER COLUMN ordinal TYPE bigint",
    "column that may be null": "ALTER TABLE {s}.spend ALTER COLUMN run_id DROP NOT NULL",
    "column with another default": "ALTER TABLE {s}.spend ALTER COLUMN fence SET DEFAULT 1",
    "column added": "ALTER TABLE {s}.events ADD COLUMN mine text",
    "index missing": "DROP INDEX {s}.one_reserved_step",
    "index on other columns": "DROP INDEX {s}.spend_run_step; "
    "CREATE INDEX spend_run_step ON {s}.spend(step_key, run_id)",
    "index no longer unique": "DROP INDEX {s}.one_reserved_step; "
    "CREATE INDEX one_reserved_step ON {s}.spend (run_id, step_key) "
    "WHERE status = 'reserved' AND step_key IS NOT NULL AND step_key <> ''",
    "index over other rows": "DROP INDEX {s}.one_reserved_step; CREATE UNIQUE INDEX "
    "one_reserved_step ON {s}.spend (run_id, step_key) WHERE status = 'reserved'",
    "index a stopped build left": "UPDATE pg_index SET indisvalid = false "
    "WHERE indexrelid = '{s}.spans_parent'::regclass",
    "constraint missing": "ALTER TABLE {s}.events DROP CONSTRAINT events_event_id_key",
    "constraint added": "ALTER TABLE {s}.spend ADD CONSTRAINT mine CHECK (cost_usd < 5)",
    "trigger missing": "DROP TRIGGER spend_total_v1_row ON {s}.spend",
    "trigger off": "ALTER TABLE {s}.spend DISABLE TRIGGER spend_total_v1_row",
    "trigger of an older version": "ALTER TRIGGER spend_total_v1_row ON {s}.spend "
    "RENAME TO spend_total_v0_row",
    "trigger of a newer version": "ALTER TRIGGER spend_total_v1_row ON {s}.spend "
    "RENAME TO spend_total_v2_row",
    "trigger with another function": "CREATE OR REPLACE FUNCTION {s}.spend_total_count() "
    "RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RETURN NULL; END'",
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
