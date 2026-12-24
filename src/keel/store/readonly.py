"""Open a store for reading without creating tables or migrating, unlike ``Store``.

SQLite uses ``mode=ro`` and refuses a path that is not already a file; Postgres sets the
session read-only and never runs DDL. A SQLite file in WAL mode, which Keel does not use,
reads as usual unless this process cannot write its directory; then the ``OperationalError``
says so.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from keel.store.catalog import refuse_unreadable
from keel.store.dialect import adapt_sql, existing_store, is_postgres, redact_dsn
from keel.store.forks import StoreLock, keep_copied, refuse_fork_locked
from keel.store.names import quote_ident, resolve_schema
from keel.store.owned import OwnsConnection
from keel.store.types import Params, Row

if TYPE_CHECKING:
    import psycopg

    # Postgres rows come back as dicts (``dict_row``), read by column name like ``sqlite3.Row``.
    _PgReader = psycopg.Connection[dict[str, Any]]


_T = TypeVar("_T")

# How many reads in all ``at_one_moment`` tries on SQLite, the last holding a lock.
_SQLITE_READS = 4


class ReadStore(OwnsConnection):
    """The fetch-only surface ``readmodel`` uses."""

    def __init__(
        self,
        path: str,
        conn: sqlite3.Connection | _PgReader,
        *,
        schema: str | None,
        lock: StoreLock,
    ) -> None:
        self.path = path
        self._conn = conn
        self.schema = schema
        self._postgres = is_postgres(path)
        self._lock = lock
        self._owns_open = True
        lock.reopen_with(self._reopen)

    def _reopen(self) -> None:
        """Open a connection of this process's own in a child forked from a quiet parent."""

        keep_copied(self._conn)
        if self._postgres:
            self._conn = _postgres(self.path, self.schema or "keel")
        else:
            self._conn = _sqlite(self.path)

    def __repr__(self) -> str:
        return f"ReadStore({redact_dsn(self.path)!r})"

    def __enter__(self) -> ReadStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _close_connection(self) -> None:
        self._owns_open = False
        self._conn.close()

    def at_one_moment(self, read: Callable[[], _T]) -> _T:
        """Call ``read``, whose statements then all see the store as it was at one moment.

        Elsewhere every statement reads its own moment. On Postgres ``read`` runs in one
        ``REPEATABLE READ`` transaction, which no writer waits on. On SQLite a read transaction
        would hold the file's shared lock, and a writer in another process could not commit
        until it ended; so ``read`` runs with none open, and runs again when ``PRAGMA
        data_version`` says another connection committed meanwhile. After
        ``_SQLITE_READS - 1`` reads that each saw a commit, one more runs in a read transaction,
        and a writer waits that one read.
        """

        if self._postgres:
            with self._held("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY"):
                return read()
        for _ in range(_SQLITE_READS - 1):
            before = self._data_version()
            answer = read()
            if self._data_version() == before:
                return answer
        with self._held("BEGIN"):
            return read()

    def _data_version(self) -> int:
        # The pragma answers with one row.
        return int(self.fetchall("PRAGMA data_version")[0]["data_version"])

    @contextmanager
    def _held(self, begin: str) -> Iterator[None]:
        with self._lock:
            self._conn.execute(begin)
        try:
            yield
        finally:
            with self._lock:
                self._conn.execute("ROLLBACK")

    def fetchone(self, sql: str, params: Params = ()) -> Row | None:
        with self._lock:
            return self._execute(sql, params).fetchone()

    def fetchall(self, sql: str, params: Params = ()) -> list[Row]:
        with self._lock:
            return list(self._execute(sql, params).fetchall())

    def _execute(self, sql: str, params: Params) -> sqlite3.Cursor | psycopg.Cursor[dict[str, Any]]:
        if self._postgres:
            sql, _identity = adapt_sql(sql)
        return self._conn.execute(sql, params)


def open_readonly(
    path: str | os.PathLike[str],
    *,
    schema: str | None = None,
    any_catalog: bool = False,
) -> ReadStore:
    """Open ``path`` for queries; a missing SQLite file raises ``UnknownStore``.

    A store a write would refuse raises the same ``SchemaMismatch`` here: one that records
    any catalog version but this Keel's, whose rows may not mean what this version would
    read, and one whose tables are not this catalog. A database with no Keel table reads as
    empty. ``any_catalog=True`` skips that check, for a tool that inspects such a store.
    """

    reader = _open(path, schema)
    if not any_catalog:
        try:
            refuse_unreadable(reader, postgres=reader._postgres, schema=reader.schema)
        except BaseException:
            reader.close()
            raise
    return reader


def _open(path: str | os.PathLike[str], schema: str | None) -> ReadStore:
    path = existing_store(path, "open_readonly")
    lock = StoreLock(path)
    if is_postgres(path):
        chosen = resolve_schema(schema)
        return ReadStore(path, _postgres(path, chosen), schema=chosen, lock=lock)
    # Held while the file is first read, so a fork meanwhile refuses this file in the child.
    with lock:
        conn = _sqlite(path)
        try:
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
        except sqlite3.OperationalError as err:
            conn.close()
            if _in_wal_mode(path):
                raise sqlite3.OperationalError(_WAL_UNREADABLE.format(path=path)) from err
            raise
        except Exception:
            conn.close()
            raise
    return ReadStore(path, conn, schema=None, lock=lock)


_WAL_UNREADABLE = (
    "store {path} is in SQLite's WAL journal mode, which Keel does not support, and this "
    "process cannot write the directory to create the {path}-shm file a WAL reader needs. "
    "As the file's owner, run: sqlite3 {path} 'PRAGMA journal_mode=DELETE'"
)


def _in_wal_mode(path: str) -> bool:
    """True when the file's header marks it WAL: read and write versions 2, at bytes 18 and 19."""

    with open(path, "rb") as file:
        return file.read(20)[18:20] == b"\x02\x02"


def _sqlite(path: str) -> sqlite3.Connection:
    refuse_fork_locked(path)
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _postgres(dsn: str, schema: str) -> _PgReader:
    # The Keel module goes first: without the driver it raises ``MissingExtra``.
    from keel.store.pgconn import open_session  # isort: skip
    from psycopg.rows import dict_row

    conn = open_session(dsn, autocommit=True, connect_timeout=5, row_factory=dict_row)
    try:
        conn.execute(f"SET search_path TO {quote_ident(schema, 'schema')}")
        conn.execute("SET default_transaction_read_only TO on")
    except Exception:
        conn.close()
        raise
    return conn
