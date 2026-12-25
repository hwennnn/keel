"""The versioned catalog: every table the runtime writes, and its DDL.

``Store`` and ``SpendLedger`` apply it on open. ``create`` and ``init`` create the catalog
in a store that has none; ``create`` also builds a missing index again. ``verify`` checks the
version, tables, columns and indexes and runs no DDL, and ``off`` does not look. Only
``keel migrate`` and a migrator policy open with ``create``.

The catalog has one version, ``LATEST``: the tables and indexes in ``DDL`` (and, on Postgres,
``POSTGRES_DDL``).
A store records it in ``schema_migrations`` when it is created. A store that records any
other version is refused with ``SchemaMismatch`` and left as it is: one a newer Keel wrote
with a message to upgrade Keel, any other with a message to use a new store.
"""

import hashlib
import re
import sqlite3
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from keel.errors import NoCatalog as NoCatalog
from keel.errors import SchemaMismatch as SchemaMismatch
from keel.errors import StoreUnavailable
from keel.store.dialect import units_sql, utc_day
from keel.store.names import check_ident, quote_ident
from keel.store.patience import busy_wait_ms
from keel.store.types import Conn, Cursor, Params, RawConn, Row

# The catalog lock's first key. The write lock in ``pgconn`` has another.
_SCHEMA_LOCK_NS = 841394003
# Held by the one migrator that builds a store's indexes before its upgrade transaction.
_INDEX_BUILD_NS = 841394005
# The write lock's first key (``pgconn``); its second is ``schema_lock_key``. The totals triggers
# take the same lock, so neither number can change while a store has triggers that name it.
WRITE_LOCK_NS = 841394007


@runtime_checkable
class CatalogConn(Conn, Protocol):
    """A Postgres connection that can open the transaction a catalog check or upgrade runs in."""

    def begin_catalog(self, schema_lock: tuple[int, int]) -> None: ...

    def look(self, schema_lock: tuple[int, int], statement: str) -> list[Row]: ...

    def execute_unlocked(self, statement: str, params: Params = (), /) -> Cursor: ...


def schema_lock_key(schema: str) -> int:
    """A lock id for one schema. It is not the write lock."""

    digest = hashlib.sha256(schema.encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def schema_lock_args(schema: str) -> tuple[int, int]:
    return (_SCHEMA_LOCK_NS, schema_lock_key(schema))


# The catalog version a store records.
LATEST = 19

# The catalog's tables, in the order the store schema page lists them.
TABLES = ("events", "idempotency", "spans", "spend", "run_parent", "run_fence")

# The whole catalog: each table, then its indexes. ``{identity}`` and ``{real}`` are the two
# column types the dialects spell differently. Each index beside a primary key or unique column
# serves a statement that would read its whole table: a run's spend rows and its reserved step,
# a trace's spans in order, a span's children, a run's child runs, and the newest label of
# every run.
DDL = (
    """
    CREATE TABLE IF NOT EXISTS events (
        seq {identity},
        event_id TEXT NOT NULL UNIQUE,
        entity TEXT NOT NULL,
        field TEXT NOT NULL,
        value TEXT NOT NULL,
        effective_at TEXT NOT NULL,
        recorded_at TEXT NOT NULL,
        source TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS events_entity_seq ON events(entity, seq)",
    "CREATE INDEX IF NOT EXISTS events_field_seq ON events(field, seq)",
    """
    CREATE TABLE IF NOT EXISTS idempotency (
        key TEXT PRIMARY KEY,
        token TEXT NOT NULL,
        status TEXT NOT NULL,
        result TEXT,
        lease_expires_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS spans (
        span_id TEXT PRIMARY KEY,
        trace_id TEXT NOT NULL,
        parent_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        name TEXT NOT NULL,
        status TEXT NOT NULL,
        detail TEXT NOT NULL,
        ordinal INTEGER NOT NULL,
        started_ns BIGINT,
        ended_ns BIGINT
    )
    """,
    "CREATE INDEX IF NOT EXISTS spans_trace_ord ON spans(trace_id, ordinal)",
    "CREATE INDEX IF NOT EXISTS spans_parent ON spans(parent_id)",
    """
    CREATE TABLE IF NOT EXISTS spend (
        id {identity},
        at TEXT NOT NULL,
        run_id TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        input_tokens INTEGER NOT NULL,
        output_tokens INTEGER NOT NULL,
        cost_usd {real} NOT NULL,
        status TEXT NOT NULL,
        step_key TEXT,
        owner_token TEXT,
        lease_expires_at TEXT,
        late_billed INTEGER NOT NULL DEFAULT 0,
        claims INTEGER NOT NULL DEFAULT 0,
        fence INTEGER NOT NULL DEFAULT 0
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS one_reserved_step ON spend (run_id, step_key) "
    "WHERE status = 'reserved' AND step_key IS NOT NULL AND step_key <> ''",
    "CREATE INDEX IF NOT EXISTS spend_run_step ON spend(run_id, step_key)",
    """
    CREATE TABLE IF NOT EXISTS run_parent (
        run_id TEXT PRIMARY KEY,
        parent_run_id TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS run_parent_up ON run_parent(parent_run_id)",
    """
    CREATE TABLE IF NOT EXISTS run_fence (
        run_id TEXT PRIMARY KEY,
        owner TEXT,
        fence INTEGER NOT NULL
    )
    """,
)

# Postgres only. A run's rows are read as a range of keys (``dialect.KEY_STARTS``), which is only
# that run's rows when keys are ordered by their bytes. SQLite's primary key is; a Postgres
# primary key follows the database's collation, which is rarely "C", so the range is asked in
# "C" and this index answers it.
POSTGRES_DDL = ('CREATE INDEX IF NOT EXISTS idempotency_key_c ON idempotency(key COLLATE "C")',)

# What the settled rows of ``spend`` add up to, one row for each provider and UTC day, kept by
# triggers on ``spend``: a cap over the whole store reads these few rows and the live
# reservations (``spend_reserved``), not the ledger. The database keeps them, so they are right
# whichever Keel version or person writes a spend row, in the transaction that writes it.
#
# They count whole units (``units_sql``) by the UTC day (``utc_day``), as a read of every row
# does, so the two never differ.
#
# They are not part of what the catalog version promises: a store without them still opens, and
# its caps read the whole ledger until they are built. ``create`` builds them, and so does
# ``init`` for whoever owns the store.
TOTALS_TABLE = "spend_total"
TOTALS_FUNCTION = "spend_total_count"
# The version of the triggers, the function and the table, written in each trigger's name:
# ``spend_total_v1_insert``. Raise it with any change to them, and a store with older ones has
# them rebuilt. One with newer ones is left as it is, and its rows are read instead.
TOTALS_VERSION = 1
_TOTALS_PREFIX = "spend_total"
_TOTALS_NAME = re.compile(r"spend_total_v(\d+)_")
_UNSETTLED = "('reserved', 'released', 'abandoned')"
_BUCKET = "PRIMARY KEY (provider, day)"
# ``schema_lock_key`` of the table's schema, inside the trigger function.
_LOCK_KEY_SQL = (
    "('x' || encode(substr(sha256(convert_to(TG_TABLE_SCHEMA::text, 'UTF8')), 1, 4), 'hex'))"
    "::bit(32)::int & 2147483647"
)


def _count(rows: str) -> str:
    """Add ``rows`` (provider, day, units), which may be negative, to the totals."""

    return (
        f"INSERT INTO spend_total(provider, day, units) {rows} "
        "ON CONFLICT(provider, day) DO UPDATE SET units = spend_total.units + excluded.units;"
    )


def _amount(row: str, sign: str, postgres: bool) -> str:
    """What a trigger's ``OLD`` or ``NEW`` row counts: its provider, day and units."""

    cost, day = units_sql(f"{row}.cost_usd", postgres), utc_day(f"{row}.at", postgres)
    return f"{row}.provider, {day}, {sign}{cost}"


def _sqlite_triggers() -> dict[str, str]:
    """The body of each SQLite trigger, by the last part of its name.

    ``INSERT OR REPLACE`` deletes the row it replaces, and no delete trigger runs for it unless
    the connection set ``recursive_triggers``, which another program need not have. So before
    a row takes an id, what the row with that id counted is noted in ``spend_total_replaced``,
    and taken out once the new row is there. A delete trigger that did run clears the note.
    The note is made afresh before each row, so one left by an insert that was ignored is never
    read. The store's other unique index covers reserved rows, which are not in the totals.
    """

    note = (
        "DELETE FROM spend_total_replaced; "
        "INSERT INTO spend_total_replaced(id, provider, day, units) "
        f"SELECT id, provider, {utc_day('at', False)}, {units_sql('cost_usd', False)} "
        f"FROM spend WHERE id = NEW.id AND status NOT IN {_UNSETTLED};"
    )
    take_noted = _count("SELECT provider, day, -units FROM spend_total_replaced WHERE id = NEW.id")
    add = _count(f"SELECT {_amount('NEW', '', False)} WHERE NEW.status NOT IN {_UNSETTLED}")
    take = _count(f"SELECT {_amount('OLD', '-', False)} WHERE OLD.status NOT IN {_UNSETTLED}")
    counted = f"(OLD.status NOT IN {_UNSETTLED} OR NEW.status NOT IN {_UNSETTLED})"
    return {
        "before_insert": f"BEFORE INSERT ON spend BEGIN {note} END",
        "insert": f"AFTER INSERT ON spend BEGIN {take_noted} "
        f"DELETE FROM spend_total_replaced; {add} END",
        "before_move": f"BEFORE UPDATE ON spend WHEN NEW.id <> OLD.id BEGIN {note} END",
        "move": f"AFTER UPDATE ON spend WHEN NEW.id <> OLD.id BEGIN {take_noted} "
        "DELETE FROM spend_total_replaced; END",
        "update": "AFTER UPDATE OF status, cost_usd, provider, at ON spend "
        f"WHEN {counted} BEGIN {take} {add} END",
        "delete": f"AFTER DELETE ON spend BEGIN {take} "
        "DELETE FROM spend_total_replaced WHERE id = OLD.id; END",
    }


_WRITES = "INSERT OR DELETE OR UPDATE OF status, cost_usd, provider, at ON spend"
_POSTGRES_TRIGGERS = {
    "lock": f"BEFORE {_WRITES} FOR EACH STATEMENT",
    "row": f"AFTER {_WRITES} FOR EACH ROW",
    "truncate": "AFTER TRUNCATE ON spend FOR EACH STATEMENT",
}


def _postgres_function() -> str:
    """The function behind the Postgres triggers.

    It runs as its owner, so a role that may write ``spend`` needs no right to write the totals,
    and a store whose grants are older than the table keeps working. So it is nobody else's to
    use (``REVOKE`` in ``totals_ddl``), and it refuses every table but the ``spend`` beside it.

    Before a statement that moves money locks any row, it takes the store's write lock, the one
    every Keel write holds. Two transactions of another program that touch the same totals in
    opposite order then wait for each other in turn, where they would deadlock on the totals.
    """

    return f"""
    CREATE OR REPLACE FUNCTION {TOTALS_FUNCTION}() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $keel$
    DECLARE
        kept text := 'INSERT INTO ' || quote_ident(TG_TABLE_SCHEMA) || '.spend_total AS kept '
            '(provider, day, units) VALUES ($1, $2, $3) ON CONFLICT (provider, day) '
            'DO UPDATE SET units = kept.units + excluded.units';
    BEGIN
        IF NOT EXISTS (
            SELECT 1 FROM pg_trigger AS t JOIN pg_proc AS p ON p.oid = t.tgfoid
            JOIN pg_class AS c ON c.oid = t.tgrelid
            WHERE t.tgrelid = TG_RELID AND t.tgname = TG_NAME
            AND c.relname = 'spend' AND c.relnamespace = p.pronamespace
        ) THEN
            RAISE EXCEPTION 'this function only counts the spend table of its own Keel store';
        END IF;
        IF TG_OP = 'TRUNCATE' THEN
            EXECUTE 'DELETE FROM ' || quote_ident(TG_TABLE_SCHEMA) || '.spend_total';
            RETURN NULL;
        END IF;
        IF TG_LEVEL = 'STATEMENT' THEN
            PERFORM pg_advisory_xact_lock({WRITE_LOCK_NS}, {_LOCK_KEY_SQL});
            RETURN NULL;
        END IF;
        IF TG_OP <> 'INSERT' THEN
            IF OLD.status NOT IN {_UNSETTLED} THEN
                EXECUTE kept USING {_amount("OLD", "-", True)};
            END IF;
        END IF;
        IF TG_OP <> 'DELETE' THEN
            IF NEW.status NOT IN {_UNSETTLED} THEN
                EXECUTE kept USING {_amount("NEW", "", True)};
            END IF;
        END IF;
        RETURN NULL;
    END
    $keel$
    """


def totals_ddl(*, postgres: bool, drop: Iterable[str] = ()) -> tuple[str, ...]:
    """The statements that build the spend totals for one dialect, from the rows there are.

    Run them in one transaction that holds the store's write lock. ``drop`` names the triggers
    that are there now. The new triggers come before the sum, so on Postgres, where creating
    one also locks ``spend``, no row is missed.
    """

    body = "provider TEXT NOT NULL, day TEXT NOT NULL, units"
    name = f"{_TOTALS_PREFIX}_v{TOTALS_VERSION}_"
    if postgres:
        # NUMERIC, so that no sum is too large to store. A table that is there is kept, with
        # what was granted on it, unless it is from before the triggers had a version.
        old = any(_TOTALS_NAME.match(found) is None for found in drop)
        tables = [
            *(["DROP TABLE IF EXISTS spend_total"] if old else []),
            f"CREATE TABLE IF NOT EXISTS spend_total ({body} NUMERIC NOT NULL, {_BUCKET})",
        ]
        made = [
            _postgres_function(),
            f"REVOKE ALL ON FUNCTION {TOTALS_FUNCTION}() FROM PUBLIC",
            *(
                f"CREATE TRIGGER {name}{part} {when} EXECUTE FUNCTION {TOTALS_FUNCTION}()"
                for part, when in _POSTGRES_TRIGGERS.items()
            ),
        ]
    else:
        tables = [
            "DROP TABLE IF EXISTS spend_total",
            "DROP TABLE IF EXISTS spend_total_replaced",
            f"CREATE TABLE spend_total ({body} INTEGER NOT NULL, {_BUCKET})",
            f"CREATE TABLE spend_total_replaced (id INTEGER PRIMARY KEY, {body} INTEGER NOT NULL)",
        ]
        made = [f"CREATE TRIGGER {name}{part} {what}" for part, what in _sqlite_triggers().items()]
    on = " ON spend" if postgres else ""
    return (
        *(f"DROP TRIGGER IF EXISTS {found}{on}" for found in drop),
        *tables,
        "CREATE INDEX IF NOT EXISTS spend_reserved ON spend(id) WHERE status = 'reserved'",
        *(statement.strip() for statement in made),
        "DELETE FROM spend_total",
        "INSERT INTO spend_total(provider, day, units) "
        f"SELECT provider, {utc_day('at', postgres)}, SUM({units_sql('cost_usd', postgres)}) "
        f"FROM spend WHERE status NOT IN {_UNSETTLED} GROUP BY 1, 2",
    )


def _totals_triggers(conn: Conn, *, postgres: bool, schema: str) -> dict[str, bool]:
    """The totals triggers a store has, of any version, by name: True when it runs."""

    if postgres:
        rows = conn.execute(
            "SELECT t.tgname AS name, t.tgenabled IN ('O', 'A') AS runs FROM pg_trigger AS t "
            "JOIN pg_class AS c ON c.oid = t.tgrelid JOIN pg_namespace AS n "
            "ON n.oid = c.relnamespace WHERE n.nspname = ? AND c.relname = 'spend' "
            "AND NOT t.tgisinternal",
            (schema,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT name, 1 AS runs FROM sqlite_master WHERE type = 'trigger' "
            "AND tbl_name = 'spend'"
        ).fetchall()
    return {
        str(row["name"]): bool(row["runs"])
        for row in rows
        if str(row["name"]).startswith(_TOTALS_PREFIX)
    }


def totals_state(
    conn: Conn, *, postgres: bool, schema: str = "keel"
) -> Literal["kept", "missing", "unreadable", "newer"]:
    """What this release can do with the store's spend totals.

    ``kept``: they are there with the triggers of this version, and this role may read them.
    ``unreadable``: only the right to read them is missing. ``newer``: a later release built
    them, and they are its to change. ``missing``: none, older ones, or a trigger is gone or
    turned off, so they are to be built.
    """

    found = _totals_triggers(conn, postgres=postgres, schema=schema)
    versions = [int(name[1]) for name in map(_TOTALS_NAME.match, found) if name]
    if any(version > TOTALS_VERSION for version in versions):
        return "newer"
    parts = _POSTGRES_TRIGGERS if postgres else _sqlite_triggers()
    expected = {f"{_TOTALS_PREFIX}_v{TOTALS_VERSION}_{part}" for part in parts}
    if set(found) != expected or not all(found.values()):
        return "missing"
    if not postgres:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM sqlite_master WHERE type = 'table' "
            "AND name IN ('spend_total', 'spend_total_replaced')"
        ).fetchone()
        return "kept" if row is not None and int(row["n"]) == 2 else "missing"
    row = conn.execute(
        "SELECT has_table_privilege(c.oid, 'SELECT') AS readable FROM pg_class AS c "
        "JOIN pg_namespace AS n ON n.oid = c.relnamespace "
        "WHERE n.nspname = ? AND c.relname = ?",
        (schema, TOTALS_TABLE),
    ).fetchone()
    if row is None:
        return "missing"
    return "kept" if row["readable"] else "unreadable"


def _may_build_totals(conn: Conn, *, postgres: bool, schema: str) -> bool:
    """True when this role may add the totals to a store it opened: on Postgres, when it owns
    ``spend`` and any totals and function there are, and may create in the schema."""

    if not postgres:
        return True
    row = conn.execute(
        "SELECT bool_and(pg_has_role(c.relowner, 'MEMBER')) "
        "AND bool_and(has_schema_privilege(n.oid, 'CREATE')) "
        "AND NOT EXISTS (SELECT 1 FROM pg_proc AS p JOIN pg_namespace AS s "
        "ON s.oid = p.pronamespace WHERE s.nspname = ? AND p.proname = ? "
        "AND NOT pg_has_role(p.proowner, 'MEMBER')) AS ok "
        "FROM pg_class AS c JOIN pg_namespace AS n ON n.oid = c.relnamespace "
        "WHERE n.nspname = ? AND c.relname IN ('spend', ?)",
        (schema, TOTALS_FUNCTION, schema, TOTALS_TABLE),
    ).fetchone()
    return row is not None and bool(row["ok"])


# Created first, so it can record the version.
MIGRATIONS_DDL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
)
""".strip()

_SQLITE_TYPES = {"identity": "INTEGER PRIMARY KEY AUTOINCREMENT", "real": "REAL"}
_POSTGRES_TYPES = {
    "identity": "BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY",
    "real": "DOUBLE PRECISION",
}

_NEW_STORE = (
    "Point Keel at a new store (a new SQLite file, or a new Postgres schema); "
    "this one is left as it is."
)


# One read: the statement and its parameters in, every row out.
_Fetch = Callable[[str, Params], Sequence[Any]]


def _fetch(conn: Conn) -> _Fetch:
    """``conn`` as the one read the catalog checks make."""

    return lambda sql, params: conn.execute(sql, params).fetchall()


def _has_catalog(fetch: _Fetch, postgres: bool, schema: str, tables: set[str]) -> bool:
    """Return whether the store has Keel's ``schema_migrations`` table.

    Raises ``SchemaMismatch`` for one that holds a table of the catalog's name that is not
    Keel's: another tool's ``schema_migrations`` (it has no ``applied_at``), or a catalog table
    beside no ``schema_migrations`` at all. A store whose catalog table is named
    ``keel_schema_migrations`` is refused too, so it is left as it is.
    """

    if "keel_schema_migrations" in tables:
        raise SchemaMismatch(
            "This store has a keel_schema_migrations table: its tables carry the keel_ prefix, "
            "which is not a catalog this Keel opens. Nothing was changed. " + _NEW_STORE
        )

    if "schema_migrations" in tables:
        if postgres:
            rows = fetch(
                "SELECT column_name AS name FROM information_schema.columns "
                "WHERE table_schema = ? AND table_name = 'schema_migrations'",
                (schema,),
            )
        else:
            rows = fetch("PRAGMA table_info(schema_migrations)", ())
        if "applied_at" in {str(row["name"]) for row in rows}:
            return True
        taken = ["schema_migrations"]
    else:
        taken = [name for name in TABLES if name in tables]
        if not taken:
            return False
    raise SchemaMismatch(
        f"This store has tables named {', '.join(taken)} that are not a Keel catalog, so "
        "this Keel does not open it. " + _NEW_STORE
    )


# Threads in one process fail SQLite's busy wait against a lock held by
# that same process, so every SQLite create takes this lock first. A forked child replaces it
# when it was held at the fork (``keel.store.forks``).
SQLITE_MIGRATE = threading.Lock()


def ddl(*, postgres: bool) -> tuple[str, ...]:
    """The catalog's statements for one dialect."""

    if not postgres:
        return tuple(statement.format(**_SQLITE_TYPES).strip() for statement in DDL)
    return (*(statement.format(**_POSTGRES_TYPES).strip() for statement in DDL), *POSTGRES_DDL)


_CREATE_TABLE = re.compile(r"CREATE TABLE IF NOT EXISTS (\w+) \((.*)\)\s*$", re.DOTALL)
_CREATE_INDEX = re.compile(r"CREATE (?:UNIQUE )?INDEX IF NOT EXISTS (\w+) ON (\w+)")


def columns() -> dict[str, tuple[str, ...]]:
    """Each catalog table's column names, as its ``CREATE TABLE`` statement lists them."""

    found: dict[str, tuple[str, ...]] = {}
    for statement in (MIGRATIONS_DDL, *DDL):
        table = _CREATE_TABLE.match(statement.strip())
        if table is not None:
            parts = (part.split() for part in table.group(2).split(","))
            found[table.group(1)] = tuple(part[0] for part in parts if part)
    return found


def index_statements(*, postgres: bool) -> dict[str, tuple[str, str]]:
    """Each index one dialect has, by name: its table and the statement that creates it."""

    found: dict[str, tuple[str, str]] = {}
    for statement in ddl(postgres=postgres):
        index = _CREATE_INDEX.match(statement)
        if index is not None:
            found[index.group(1)] = (index.group(2), statement)
    return found


@dataclass
class Changes:
    """What one ``create`` or ``init`` changed in a store. ``keel migrate`` prints it.

    ``versions`` is ``[LATEST]`` when it created the catalog and ``tables`` the tables it
    created, by name. ``indexes`` are indexes the store should have had and that were
    missing or invalid, so it built them again. ``totals`` is True when it added the spend
    totals to a store that had none, or built them again.
    """

    versions: list[int] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    indexes: list[str] = field(default_factory=list)
    totals: bool = False


def migrate_conn(
    conn: Conn,
    *,
    mode: str,
    postgres: bool,
    schema: str = "keel",
    clock: Callable[[], datetime] | None = None,
) -> Changes:
    """Apply or check the catalog on an open connection, and return what it changed.

    ``verify`` checks the recorded version and then the store's shape: every table, column
    and index the catalog has. ``create`` builds a missing index again and refuses a store
    that lost a table or a column. ``init`` checks the version only, as every worker's open
    does. ``create`` and ``init`` create the catalog in a store that has none, and add the
    spend totals (``totals_ddl``) to one without them, ``init`` only as the store's
    owner. ``existing`` is ``init`` for a call that has nothing to do in a new store: one with
    no catalog raises ``NoCatalog`` and is left as it is. ``clock`` is accepted for callers
    that pass the store clock; nothing reads it.

    Raises:
        SchemaMismatch: The store records a catalog version other than this one; in
            ``verify`` and ``create``, a table or column is missing, and in ``verify`` an
            index.
    """

    del clock
    changes = Changes()
    if mode == "off":
        return changes
    if postgres:
        check_ident(schema, "schema")
    if mode == "verify":
        _verify(conn, postgres, schema)
        return changes
    if mode not in {"create", "init", "existing"}:
        raise ValueError(f"unknown migrate mode {mode}")
    repair = mode == "create"
    # Other processes wait on the BEGIN IMMEDIATE itself. Exclusive locking mode is not used:
    # it would stay on the connection Store keeps open.
    thread_lock = None if postgres else SQLITE_MIGRATE
    if thread_lock is not None:
        thread_lock.acquire()
    try:
        if postgres:
            _create_postgres(conn, schema, changes, repair=repair, new=mode != "existing")
        else:
            _create_sqlite(conn, changes, repair=repair, new=mode != "existing")
    finally:
        if thread_lock is not None:
            thread_lock.release()
    return changes


def _create_sqlite(conn: Conn, changes: Changes, *, repair: bool, new: bool) -> None:
    timeout = _sqlite_busy_timeout(conn)
    wait = busy_wait_ms(30000)
    if timeout < wait:
        conn.execute(f"PRAGMA busy_timeout = {wait}").fetchone()
    conn.execute("BEGIN IMMEDIATE")
    try:
        _apply(conn, changes=changes, postgres=False, schema="", repair=repair, new=new)
        conn.execute("COMMIT")
    except BaseException:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.execute(f"PRAGMA busy_timeout = {timeout}").fetchone()


def _create_postgres(conn: Conn, schema: str, changes: Changes, *, repair: bool, new: bool) -> None:
    if not isinstance(conn, CatalogConn):
        raise TypeError("a Postgres catalog is applied on a keel.store.pgconn.PgConnection")
    if not repair and _is_whole(conn, schema):
        return
    built = _build_indexes_first(conn, schema) if repair else []
    # One transaction holds the schema lock and the store's write lock, as on SQLite: every
    # Keel writer waits for the whole change, a failure leaves nothing half made, and both
    # locks end with the transaction however its session ends.
    conn.begin_catalog(schema_lock_args(schema))
    try:
        quoted = quote_ident(schema, "schema")
        # Postgres checks CREATE on the database before it looks for the schema, so even IF NOT
        # EXISTS fails for a writer or reader role, which has only USAGE on the schema.
        found = conn.execute("SELECT 1 FROM pg_namespace WHERE nspname = ?", (schema,))
        if found.fetchone() is None:
            _refuse_catalog_elsewhere(_fetch(conn), schema)
            if not new:
                raise NoCatalog(_NO_CATALOG)
            conn.execute(f"CREATE SCHEMA IF NOT EXISTS {quoted}")
        conn.execute(f"SET search_path TO {quoted}")
        _apply(conn, changes=changes, postgres=True, schema=schema, repair=repair, new=new)
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")
    changes.indexes[:0] = built


# The parts of the catalog in one Postgres schema, a line for each, as one hash: tables, columns,
# indexes, constraints, and triggers with the function behind them. The schema's name is taken
# out, and so are the constraints Postgres 18 lists for NOT NULL, which the columns' lines say. It
# reads Postgres's own tables only, which every role may.
# Neither this nor the locked check sees a rule on a table, the collation of a column, or the
# owner and the volatility of the trigger's function. Keel sets none of them.
_SHAPE_SQL = f"""
WITH mine AS (
    SELECT c.oid, c.relname, quote_ident(n.nspname) || '.' AS prefix,
        concat_ws(' ', c.relkind, c.relpersistence, c.relrowsecurity) AS kind
    FROM pg_class AS c JOIN pg_namespace AS n ON n.oid = c.relnamespace
    WHERE n.nspname = ? AND c.relname IN
        ({", ".join(f"'{name}'" for name in ("schema_migrations", *TABLES, TOTALS_TABLE))})
), part(line) AS (
    SELECT concat_ws(' ', relname, kind) FROM mine
    UNION ALL
    SELECT concat_ws(' ', m.relname, a.attname, format_type(a.atttypid, a.atttypmod),
        a.attnotnull, a.attidentity, a.attgenerated, pg_get_expr(d.adbin, d.adrelid))
    FROM mine AS m JOIN pg_attribute AS a ON a.attrelid = m.oid
    LEFT JOIN pg_attrdef AS d ON d.adrelid = m.oid AND d.adnum = a.attnum
    WHERE a.attnum > 0 AND NOT a.attisdropped
    UNION ALL
    SELECT concat_ws(' ', replace(pg_get_indexdef(i.indexrelid), m.prefix, ''),
        i.indisvalid AND i.indisready)
    FROM mine AS m JOIN pg_index AS i ON i.indrelid = m.oid
    UNION ALL
    SELECT concat_ws(' ', m.relname, k.conname, pg_get_constraintdef(k.oid))
    FROM mine AS m JOIN pg_constraint AS k ON k.conrelid = m.oid WHERE k.contype <> 'n'
    UNION ALL
    SELECT concat_ws(' ', replace(pg_get_triggerdef(t.oid), m.prefix, ''), t.tgenabled,
        p.prosecdef, p.proconfig, p.prosrc)
    FROM mine AS m JOIN pg_trigger AS t ON t.tgrelid = m.oid
    JOIN pg_proc AS p ON p.oid = t.tgfoid WHERE NOT t.tgisinternal
)
SELECT encode(sha256(convert_to(
    string_agg(line, chr(10) ORDER BY line COLLATE "C"), 'UTF8')), 'hex')
FROM part
"""
# What it answers for the catalog of this version with its totals. A test makes a new store and
# compares, so a change to either shows there and prints the new value.
_SHAPE = "f776efee1a51f4d6b2ce57ca3a31ac189a706b11a31ab866c31598316d60d9f6"


def _is_whole(conn: CatalogConn, schema: str) -> bool:
    """True when this Postgres store has the catalog of this version, asked in one round trip.

    A worker opens a store for every tool call, and nearly every open finds it so. The check
    that can change the store holds its write lock for a dozen round trips, and every other
    writer waits for them; this takes only a share of the schema lock, which writers never hold.
    False for anything else, which that check then settles or refuses as if this had not been
    asked: a part that is missing, changed or not Keel's, another version, a store this role may
    not read, and a table another session keeps locked. It waits for an upgrade that is running.
    """

    return _looked(conn, schema) == [(LATEST, True, _SHAPE)]


def has_other_parts(conn: CatalogConn, schema: str) -> bool:
    """True when the tables of an up-to-date store are not as this version makes them, such as
    with an index of the operator's own, so every open takes the locked check."""

    try:
        found = _looked(conn, schema)
    except StoreUnavailable:
        return False
    return bool(found) and found != [(LATEST, True, _SHAPE)]


def _looked(conn: CatalogConn, schema: str) -> list[tuple[Any, Any, Any]]:
    """Each recorded version, whether no prefixed catalog is beside it, and the shape. Nothing
    when it could not be read."""

    quoted = quote_ident(schema, "schema")
    shape = _SHAPE_SQL.replace("?", f"'{check_ident(schema, 'schema')}'")
    rows = conn.look(
        schema_lock_args(schema),
        "SELECT version, applied_at, "
        f"to_regclass('{quoted}.keel_schema_migrations') IS NULL AS alone, ({shape}) AS shape "
        f"FROM {quoted}.schema_migrations",
    )
    return [(row["version"], row["alone"], row["shape"]) for row in rows]


def _apply(
    conn: Conn, *, changes: Changes, postgres: bool, schema: str, repair: bool, new: bool
) -> None:
    tables = _tables(_fetch(conn), postgres, schema)
    if not _has_catalog(_fetch(conn), postgres, schema, tables):
        if not new:
            raise NoCatalog(_NO_CATALOG)
        conn.execute(MIGRATIONS_DDL)
    applied = _applied(conn)
    _refuse_unknown(applied)
    made = index_statements(postgres=postgres)
    if applied and repair:
        # Before any statement: one that named a lost table or column would fail with the
        # database's own error. An index that is gone, as after a restore that left indexes
        # out, is built again.
        _refuse_lost(_table_problems(conn, postgres, schema))
        changes.indexes += _create_indexes(conn, made, postgres=postgres, schema=schema)
    if not applied:
        for statement in ddl(postgres=postgres):
            conn.execute(statement)
        conn.execute(
            "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
            (LATEST, datetime.now(UTC).isoformat()),
        )
        changes.versions.append(LATEST)
    if totals_state(conn, postgres=postgres, schema=schema) == "missing" and (
        not applied or repair or _may_build_totals(conn, postgres=postgres, schema=schema)
    ):
        there = _totals_triggers(conn, postgres=postgres, schema=schema)
        for statement in totals_ddl(postgres=postgres, drop=there):
            conn.execute(statement)
        changes.totals = bool(applied)
    expected = ("schema_migrations", *TABLES)
    changes.tables += [name for name in expected if name not in tables]


def _create_indexes(
    conn: Conn,
    indexes: dict[str, tuple[str, str]],
    *,
    postgres: bool,
    schema: str,
) -> list[str]:
    """Create each of ``indexes`` that is missing, inside the caller's transaction.

    Returns the names it created. On Postgres an index that a stopped ``CREATE INDEX
    CONCURRENTLY`` left invalid has the name but serves no query, and ``IF NOT EXISTS`` would
    keep it, so it is dropped and built again.
    """

    stored = _stored_indexes(conn, postgres, schema)
    created = []
    for name, (_table, statement) in indexes.items():
        usable = stored.get(name)
        if usable:
            continue
        if usable is False:
            conn.execute(f"DROP INDEX IF EXISTS {name}")
        conn.execute(statement)
        created.append(name)
    return created


def _stored_indexes(conn: Conn, postgres: bool, schema: str) -> dict[str, bool]:
    """Every index in the store by stored name: True when queries can use it.

    A Postgres index is not usable while it is invalid, as a ``CREATE INDEX CONCURRENTLY``
    that stopped leaves it.
    """

    if not postgres:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
        return {str(row["name"]): True for row in rows}
    rows = conn.execute(
        "SELECT c.relname AS name, (i.indisvalid AND i.indisready) AS valid "
        "FROM pg_index AS i JOIN pg_class AS c ON c.oid = i.indexrelid "
        "JOIN pg_namespace AS n ON n.oid = c.relnamespace WHERE n.nspname = ?",
        (schema,),
    ).fetchall()
    return {str(row["name"]): bool(row["valid"]) for row in rows}


def _stored_columns(conn: Conn, postgres: bool, schema: str) -> dict[str, set[str]]:
    """Every table in the store by stored name, with its column names. One statement."""

    if postgres:
        rows = conn.execute(
            "SELECT table_name AS tbl, column_name AS col FROM information_schema.columns "
            "WHERE table_schema = ?",
            (schema,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT m.name AS tbl, p.name AS col FROM sqlite_master AS m "
            "JOIN pragma_table_info(m.name) AS p WHERE m.type = 'table'"
        ).fetchall()
    found: dict[str, set[str]] = {}
    for row in rows:
        found.setdefault(str(row["tbl"]), set()).add(str(row["col"]))
    return found


def _table_problems(conn: Conn, postgres: bool, schema: str) -> list[str]:
    """Each catalog table or column the store lacks, as ``missing table spans``."""

    stored = _stored_columns(conn, postgres, schema)
    problems = []
    for table, names in columns().items():
        have = stored.get(table)
        if have is None:
            problems.append(f"missing table {table}")
            continue
        problems += [f"missing column {table}.{name}" for name in names if name not in have]
    return problems


def _index_problems(conn: Conn, postgres: bool, schema: str) -> list[str]:
    """Each catalog index the store lacks or cannot use, as ``missing index spans_parent``."""

    stored = _stored_indexes(conn, postgres, schema)
    problems = []
    for name in index_statements(postgres=postgres):
        usable = stored.get(name)
        if not usable:
            problems.append(f"{'missing' if usable is None else 'invalid'} index {name}")
    return problems


def _refuse_lost(problems: list[str]) -> None:
    """Raise for a store that lost part of its catalog, naming each part."""

    if not problems:
        return
    if all(" index " in problem for problem in problems):
        remedy = "Run `keel migrate --mode create` on this store as its migrator to build it again"
    else:
        remedy = (
            "`keel migrate` does not put a table or a column back, because the rows it held "
            "are gone. Nothing was changed. Restore the store from a backup, or point Keel at "
            "a new store"
        )
    raise SchemaMismatch(
        f"this store does not match catalog {LATEST}: {'; '.join(problems)}. {remedy}."
    )


def _build_indexes_first(conn: CatalogConn, schema: str) -> list[str]:
    """Postgres: build the indexes a repair adds before its transaction opens.

    The transaction holds the store's write lock, and a plain ``CREATE INDEX`` in it would
    also lock its table against writes for the whole build. ``CREATE INDEX CONCURRENTLY``
    cannot run in a transaction, so it runs here, with no Keel lock held: workers keep writing
    while a large table is indexed, and the transaction then finds each index in place. It
    creates any index this step did not, so a store still gets every index when this step
    does nothing. Returns the names built here.

    Only a store at this catalog is touched: a new store builds its indexes
    on empty tables, and a store this Keel refuses is left as it is. A build that was stopped
    leaves an invalid index, which the next run drops and builds again. One migrator builds at
    a time, behind a session advisory lock that ends with the session.
    """

    indexes = index_statements(postgres=True)
    stored = _stored_indexes(conn, True, schema)
    if all(stored.get(name) for name in indexes):
        return []
    if _table_problems(conn, True, schema):
        return []
    if _applied(conn) != {LATEST}:
        return []
    built = []
    lock = (_INDEX_BUILD_NS, schema_lock_key(schema))
    conn.execute("SELECT pg_advisory_lock(?, ?)", lock)
    try:
        stored = _stored_indexes(conn, True, schema)
        for name, (_table, statement) in indexes.items():
            usable = stored.get(name)
            if usable:
                continue
            if usable is False:
                conn.execute_unlocked(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
            conn.execute_unlocked(statement.replace(" INDEX IF ", " INDEX CONCURRENTLY IF ", 1))
            built.append(name)
    finally:
        conn.execute("SELECT pg_advisory_unlock(?, ?)", lock)
    return built


class _Fetches(Protocol):
    def fetchall(self, sql: str, params: Params = ()) -> Any: ...


def refuse_unreadable(reader: _Fetches, *, postgres: bool, schema: str | None) -> bool:
    """Refuse to read a store this Keel would not write, with the error a write gets. True
    when the store has a catalog, False when it reads as empty.

    A read path calls it once after it opens the store. A store at another catalog version
    may keep its rows in a form this one would misread, and tables that are not this
    catalog (the ``keel_`` prefix, a catalog table with no ``schema_migrations``, another
    tool's ``schema_migrations``) hold nothing this Keel reads: both raise the
    ``SchemaMismatch`` a write raises. So does the default Postgres schema while it does not
    exist and ``public`` holds a store. A database with no table of the catalog's names
    reads as empty.

    On Postgres a role sees only the tables it has a right on. A catalog that is there and
    hidden from this role is read all the same, so the database's own error names the right
    that is missing: the store is neither empty nor another tool's.
    """

    fetch = reader.fetchall
    where = schema or "keel"
    tables = _tables(fetch, postgres, where)
    if postgres and "schema_migrations" not in tables:
        hidden = fetch(
            "SELECT 1 FROM pg_class AS c JOIN pg_namespace AS n ON n.oid = c.relnamespace "
            "WHERE n.nspname = ? AND c.relname = 'schema_migrations' AND c.relkind = 'r'",
            (where,),
        )
        if hidden:
            fetch(f"SELECT version FROM {quote_ident(where, 'schema')}.schema_migrations", ())
    if _has_catalog(fetch, postgres, where, tables):
        rows = fetch("SELECT version FROM schema_migrations", ())
        _refuse_unknown({int(row["version"]) for row in rows})
        return True
    if postgres and not fetch("SELECT 1 FROM pg_namespace WHERE nspname = ?", (where,)):
        _refuse_catalog_elsewhere(fetch, where)
    return False


def _refuse_unknown(applied: set[int]) -> None:
    """Refuse a store that records anything but this catalog's version, or nothing."""

    if not applied or applied == {LATEST}:
        return
    newer = max(applied)
    if newer > LATEST:
        raise SchemaMismatch(
            f"This store was written by a newer version of Keel (catalog {newer}; this Keel "
            f"knows up to {LATEST}). Upgrade Keel; do not recreate the store."
        )
    shown = ", ".join(str(version) for version in sorted(applied))
    raise SchemaMismatch(
        f"This store records catalog versions {shown}, and this Keel opens only catalog "
        f"{LATEST}: another build of Keel wrote it, or its schema_migrations table was changed. "
        "Nothing was changed. " + _NEW_STORE
    )


_NO_CATALOG = (
    "missing table schema_migrations: this store has no catalog yet. "
    "Run `keel migrate --mode create` on it as its migrator to create one."
)


def _verify(conn: Conn, postgres: bool, schema: str) -> None:
    tables = _tables(_fetch(conn), postgres, schema)
    if not _has_catalog(_fetch(conn), postgres, schema, tables):
        raise NoCatalog(_NO_CATALOG)
    applied = _applied(conn)
    _refuse_unknown(applied)
    if not applied:
        raise SchemaMismatch(
            f"missing schema version {LATEST}: run `keel migrate --mode create` on this store "
            "as its migrator to create the catalog"
        )
    _refuse_lost(_table_problems(conn, postgres, schema) + _index_problems(conn, postgres, schema))


def _sqlite_busy_timeout(conn: RawConn) -> int:
    row = conn.execute("PRAGMA busy_timeout").fetchone()
    return int(row[0]) if row is not None else 0


def _applied(conn: Conn) -> set[int]:
    rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
    return {int(row["version"]) for row in rows}


def _refuse_catalog_elsewhere(fetch: _Fetch, schema: str) -> None:
    """Refuse to create the default ``keel`` catalog while ``public`` holds a Keel store.

    A store kept in ``public`` (or under ``keel_`` table names) and opened without
    ``schema=`` would otherwise get a new, empty catalog in ``keel``, and its runs would look
    gone. It runs only when the default schema does not exist yet: a ``keel`` schema someone
    made on purpose is used as it is.
    """

    if schema != "keel":
        return
    rows = fetch(
        "SELECT DISTINCT table_schema FROM information_schema.tables "
        "WHERE table_name IN ('run_fence', 'keel_run_fence') AND table_schema = 'public'",
        (),
    )
    found = sorted(str(row["table_schema"]) for row in rows)
    if found:
        raise SchemaMismatch(
            f"No Keel store in schema {schema!r}, but schema {found[0]!r} holds one. Pass "
            f"schema={found[0]!r} (keel ... --schema {found[0]}) to open it. To make a new "
            f"store in {schema!r} anyway, create the schema first."
        )


def _tables(fetch: _Fetch, postgres: bool, schema: str) -> set[str]:
    if postgres:
        rows = fetch(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = ? AND table_type = 'BASE TABLE'",
            (schema,),
        )
        return {str(row["table_name"]) for row in rows}
    rows = fetch("SELECT name FROM sqlite_master WHERE type = 'table'", ())
    return {str(row["name"]) for row in rows}
