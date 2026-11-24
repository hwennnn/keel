"""The versioned catalog: every table the runtime writes, and its DDL.

``Store`` and ``SpendLedger`` apply it on open. ``create`` and ``init`` create the catalog
in a store that has none; ``create`` also builds a missing index again. ``verify`` checks the
version, tables, columns and indexes and runs no DDL, and ``off`` does not look. Only
``keel migrate`` and a migrator policy open with ``create``.

The catalog has one version, ``LATEST``: the tables and indexes in ``DDL`` (and, on Postgres,
``POSTGRES_DDL``).
A store records it in ``schema_migrations`` when it is created. A store that records any
other version is refused with ``SchemaMismatch`` and left as it is: one a newer Keel wrote
with a message to upgrade Keel, any other (such as one a pre-release Keel wrote) with a
message to use a new store.
"""

import hashlib
import re
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from keel.errors import KeelError
from keel.store.dialect import missing_relation
from keel.store.names import check_ident, quote_ident
from keel.store.types import Conn, Cursor, Params, RawConn

# The catalog lock's first key. The write lock in ``pgconn`` has another.
_SCHEMA_LOCK_NS = 841394003
# Held by the one migrator that builds a store's indexes before its upgrade transaction.
_INDEX_BUILD_NS = 841394005


@runtime_checkable
class CatalogConn(Conn, Protocol):
    """A Postgres connection that can open the transaction a catalog check or upgrade runs in."""

    def begin_catalog(self, schema_lock: tuple[int, int]) -> None: ...

    def execute_unlocked(self, statement: str, params: Params = (), /) -> Cursor: ...


def schema_lock_key(schema: str) -> int:
    """A lock id for one schema. It is not the write lock."""

    digest = hashlib.sha256(schema.encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def schema_lock_args(schema: str) -> tuple[int, int]:
    return (_SCHEMA_LOCK_NS, schema_lock_key(schema))


# The catalog version a store records. Pre-release catalogs used 1 to 18.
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


def _has_catalog(conn: Conn, postgres: bool, schema: str, tables: set[str]) -> bool:
    """Return whether the store has Keel's ``schema_migrations`` table.

    Raises ``SchemaMismatch`` for one that holds a table of the catalog's name that is not
    Keel's: another tool's ``schema_migrations`` (it has no ``applied_at``), or a catalog table
    beside no ``schema_migrations`` at all. A store a pre-release Keel made under the names
    ``keel_*`` is refused too, so it is left as it is.
    """

    if "keel_schema_migrations" in tables:
        raise SchemaMismatch(
            "This store has a keel_schema_migrations table: a pre-release Keel made it, and "
            "this Keel does not open it. " + _NEW_STORE
        )

    if "schema_migrations" in tables:
        if postgres:
            rows = conn.execute(
                "SELECT column_name AS name FROM information_schema.columns "
                "WHERE table_schema = ? AND table_name = 'schema_migrations'",
                (schema,),
            ).fetchall()
        else:
            rows = conn.execute("PRAGMA table_info(schema_migrations)").fetchall()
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


class SchemaMismatch(KeelError, RuntimeError):
    """The database is not at the catalog version, or predates it.

    ``verify`` raises this and does not create or alter anything.
    """


class NoCatalog(SchemaMismatch):
    """``verify`` found no catalog at all: a store nothing has created yet."""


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
    missing or invalid, so it built them again.
    """

    versions: list[int] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    indexes: list[str] = field(default_factory=list)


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
    does. ``create`` and ``init`` create the catalog in a store that has none. ``clock`` is
    accepted for callers that pass the store clock; nothing reads it.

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
    if mode not in {"create", "init"}:
        raise ValueError(f"unknown migrate mode {mode}")
    repair = mode == "create"
    # Other processes wait on the BEGIN IMMEDIATE itself. Exclusive locking mode is not used:
    # it would stay on the connection Store keeps open.
    thread_lock = None if postgres else SQLITE_MIGRATE
    if thread_lock is not None:
        thread_lock.acquire()
    try:
        if postgres:
            _create_postgres(conn, schema, changes, repair=repair)
        else:
            _create_sqlite(conn, changes, repair=repair)
    finally:
        if thread_lock is not None:
            thread_lock.release()
    return changes


def _create_sqlite(conn: Conn, changes: Changes, *, repair: bool) -> None:
    timeout = _sqlite_busy_timeout(conn)
    if timeout < 30000:
        conn.execute("PRAGMA busy_timeout = 30000").fetchone()
    conn.execute("BEGIN IMMEDIATE")
    try:
        _apply(conn, changes=changes, postgres=False, schema="", repair=repair)
        conn.execute("COMMIT")
    except BaseException:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.execute(f"PRAGMA busy_timeout = {timeout}").fetchone()


def _create_postgres(conn: Conn, schema: str, changes: Changes, *, repair: bool) -> None:
    if not isinstance(conn, CatalogConn):
        raise TypeError("a Postgres catalog is applied on a keel.store.pgconn.PgConnection")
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
            _refuse_catalog_elsewhere(conn, schema)
            conn.execute(f"CREATE SCHEMA IF NOT EXISTS {quoted}")
        conn.execute(f"SET search_path TO {quoted}")
        _apply(conn, changes=changes, postgres=True, schema=schema, repair=repair)
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")
    changes.indexes[:0] = built


def _apply(conn: Conn, *, changes: Changes, postgres: bool, schema: str, repair: bool) -> None:
    tables = _tables(conn, postgres, schema)
    if not _has_catalog(conn, postgres, schema, tables):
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
    def fetchall(self, sql: str) -> Any: ...


def refuse_unreadable(reader: _Fetches) -> None:
    """Refuse to read a store whose catalog this Keel does not know, as a write would.

    A read path calls it once after it opens the store. A store at another catalog version
    may keep its rows in a form this one would misread, so it raises the same
    ``SchemaMismatch`` a write gets. A database with no catalog table reads as empty.
    """

    try:
        rows = reader.fetchall("SELECT version FROM schema_migrations")
    except Exception as err:
        if missing_relation(err):
            return
        raise
    _refuse_unknown({int(row["version"]) for row in rows})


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
        f"{LATEST}: a pre-release Keel wrote it, or its schema_migrations table was changed. "
        "Nothing was changed. " + _NEW_STORE
    )


def _verify(conn: Conn, postgres: bool, schema: str) -> None:
    tables = _tables(conn, postgres, schema)
    if not _has_catalog(conn, postgres, schema, tables):
        raise NoCatalog(
            "missing table schema_migrations: this store has no catalog yet. "
            "Run `keel migrate --mode create` on it as its migrator to create one."
        )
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


def _refuse_catalog_elsewhere(conn: Conn, schema: str) -> None:
    """Refuse to create the default ``keel`` catalog while ``public`` holds a Keel store.

    A store kept in ``public`` (or under the pre-release ``keel_`` names) and opened without
    ``schema=`` would otherwise get a new, empty catalog in ``keel``, and its runs would look
    gone. It runs only when the default schema does not exist yet: a ``keel`` schema someone
    made on purpose is used as it is.
    """

    if schema != "keel":
        return
    rows = conn.execute(
        "SELECT DISTINCT table_schema FROM information_schema.tables "
        "WHERE table_name IN ('run_fence', 'keel_run_fence') AND table_schema = 'public'"
    ).fetchall()
    found = sorted(str(row["table_schema"]) for row in rows)
    if found:
        raise SchemaMismatch(
            f"No Keel store in schema {schema!r}, but schema {found[0]!r} holds one. Pass "
            f"schema={found[0]!r} (keel ... --schema {found[0]}) to open it. To make a new "
            f"store in {schema!r} anyway, create the schema first."
        )


def _tables(conn: Conn, postgres: bool, schema: str) -> set[str]:
    if postgres:
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = ? AND table_type = 'BASE TABLE'",
            (schema,),
        ).fetchall()
        return {str(row["table_name"]) for row in rows}
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {str(row["name"]) for row in rows}
