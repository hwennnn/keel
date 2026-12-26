"""Open a store for reading without creating tables or migrating, unlike ``Store``.

SQLite uses ``mode=ro`` and refuses a path that is not already a file; Postgres sets the
session read-only and never runs DDL. A SQLite file in WAL mode, which Keel does not use,
reads as usual unless this process cannot write its directory; then the ``StoreUnavailable``
says so.

A process killed while SQLite writes the file leaves ``<file>-journal``, and until that is
rolled back nobody can read the store. SQLite does it by itself on a connection that may write,
so a read that meets one opens such a connection for that alone (``_roll_back``).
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
from keel.store.names import SqliteRefused, quote_ident, resolve_schema, worded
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
        # Set by ``open_readonly`` for a store that has no Keel tables.
        self._empty = False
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

        A Postgres database with no Keel tables is read with no transaction: there the first
        query, which finds no table, would end it and fail every one after it.
        """

        if self._postgres and self._empty:
            return read()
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
        assert isinstance(self._conn, sqlite3.Connection)
        return _read(self._conn, self.path, sql, params)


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
            found = refuse_unreadable(reader, postgres=reader._postgres, schema=reader.schema)
            reader._empty = not found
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
        conn = open_file(path)
    return ReadStore(path, conn, schema=None, lock=lock)


def open_file(path: str) -> sqlite3.Connection:
    """A connection to a SQLite file that may only read, after one read that shows it can.

    A file that cannot be opened raises ``StoreUnavailable``, which says what to do.
    """

    conn = _sqlite(path)
    try:
        _read(conn, path, "SELECT 1 FROM sqlite_master LIMIT 1", ()).fetchall()
    except sqlite3.OperationalError as err:
        conn.close()
        if isinstance(err, SqliteRefused):
            raise
        # Not for a locked file: closing it here would drop this process's own locks on it.
        if not _busy(err) and _in_wal_mode(path):
            words = _WAL_UNREADABLE.format(path=path, file=_real(path))
            raise SqliteRefused(path, words, err) from err
        told = worded(path, err)
        if told is err:
            raise
        raise told from err
    except BaseException:
        conn.close()
        raise
    return conn


def _read(conn: sqlite3.Connection, path: str, sql: str, params: Params) -> sqlite3.Cursor:
    """Run a query, after rolling back what a killed writer left when there is any.

    Any read can meet it, not only the first: the writer may die while a reader is open.
    """

    try:
        return conn.execute(sql, params)
    except sqlite3.OperationalError as err:
        if not _left_half_written(err):
            raise
    _roll_back(conn, path)
    try:
        return conn.execute(sql, params)
    except sqlite3.OperationalError as err:
        if not _left_half_written(err):
            raise
        raise _half_written(path, err) from err


def _roll_back(conn: sqlite3.Connection, path: str) -> None:
    """Let SQLite undo the write a killed process left half done in ``conn``'s file.

    SQLite does so before the first read of a connection that may write, and only when no
    living process holds the write lock: the journal of a writer at work is left alone.
    ``mode=rw`` never creates the file and ``query_only`` refuses every statement that writes.
    """

    refuse_fork_locked(path)
    # The file as it was opened: ``path`` may be relative, and the process may have moved since.
    file = conn.execute("PRAGMA database_list").fetchone()["file"]
    try:
        writer = sqlite3.connect(Path(file).as_uri() + "?mode=rw", uri=True)
        try:
            writer.execute("PRAGMA query_only = ON")
            writer.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
        finally:
            writer.close()
    except sqlite3.OperationalError as err:
        if _busy(err):
            raise
        if _may_not_write(err):
            raise _half_written(path, err) from err
        raise worded(path, err) from err


def _left_half_written(err: sqlite3.OperationalError) -> bool:
    return getattr(err, "sqlite_errorname", None) == "SQLITE_READONLY_ROLLBACK"


def _busy(err: sqlite3.OperationalError) -> bool:
    return str(getattr(err, "sqlite_errorname", "")).startswith("SQLITE_BUSY")


def _may_not_write(err: sqlite3.OperationalError) -> bool:
    """True for a file, a journal or a folder this user may not write or delete from."""

    return str(getattr(err, "sqlite_errorname", "")).startswith(
        ("SQLITE_READONLY", "SQLITE_CANTOPEN", "SQLITE_IOERR_DELETE", "SQLITE_PERM")
    )


def _half_written(path: str, err: sqlite3.OperationalError) -> SqliteRefused:
    words = _HALF_WRITTEN.format(path=path, file=_real(path))
    return SqliteRefused(path, words, err, _HALF_WRITTEN_PUBLIC)


def _real(path: str) -> str:
    """The file ``path`` names. SQLite keeps the journal beside that one, not beside a link."""

    return os.path.realpath(path) if os.path.islink(path) else path


_HALF_WRITTEN = (
    "store {path} cannot be read yet: a process was killed while it wrote to it, and that "
    "write must be undone from {file}-journal first. Keel does so by itself for a user who "
    "may write the file, its folder and the journal; this one may not. Give this user write "
    "access, or run keel runs list --store {path} once as a user who has it. Do not delete "
    "the journal: without it the store is damaged."
)
_HALF_WRITTEN_PUBLIC = (
    "the store cannot be read yet: a process was killed while it wrote to it, and that write "
    "must be undone from the store's -journal file first. The user this server runs as may not "
    "do that: give it write access to the file, its folder and the journal. Do not delete the "
    "journal: without it the store is damaged."
)

_WAL_UNREADABLE = (
    "store {path} is in SQLite's WAL journal mode, which Keel does not support, and this "
    "process cannot write the directory to create the {file}-shm file a WAL reader needs. "
    "As the file's owner, run: sqlite3 {path} 'PRAGMA journal_mode=DELETE'"
)


def _in_wal_mode(path: str) -> bool:
    """True when the file's header marks it WAL: read and write versions 2, at bytes 18 and 19."""

    with open(path, "rb") as file:
        return file.read(20)[18:20] == b"\x02\x02"


def _sqlite(path: str) -> sqlite3.Connection:
    refuse_fork_locked(path)
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    except sqlite3.OperationalError as err:
        raise worded(path, err) from err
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
