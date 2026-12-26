"""Postgres schema names and the SQLite connection the store wraps.

Tables keep the names the catalog gives them. A Postgres store lives in a schema, ``keel``
unless ``schema=`` names another; a SQLite store is the whole file.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from typing import Any
from urllib.parse import parse_qs, unquote_to_bytes

from keel.errors import StoreUnavailable
from keel.store.patience import STORE_WAIT_ENV, Patience, busy_wait_ms
from keel.store.renewal import lock_busy, lock_deadline
from keel.store.types import Conn, Cursor, Params

DEFAULT_SCHEMA = "keel"

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MAX_IDENT_BYTES = 63


def check_ident(value: str, label: str) -> str:
    """Reject a schema that is not a single identifier."""

    if not _IDENT.fullmatch(value) or len(value.encode()) > _MAX_IDENT_BYTES:
        raise ValueError(
            f"invalid {label} {value!r}: use letters, digits and underscores, starting with a "
            f"letter or underscore, at most {_MAX_IDENT_BYTES} bytes"
        )
    return value


def quote_ident(value: str, label: str) -> str:
    return '"' + check_ident(value, label) + '"'


def resolve_schema(schema: str | None) -> str:
    """Validate a Postgres schema; ``None`` is ``keel``."""

    return DEFAULT_SCHEMA if schema is None else check_ident(schema, "schema")


def bind_sqlite(raw: sqlite3.Connection | SqliteConnection, *, owned: bool) -> SqliteConnection:
    """Wrap a SQLite connection; one already wrapped is returned as it is."""

    if isinstance(raw, SqliteConnection):
        return raw
    raw.row_factory = sqlite3.Row
    return SqliteConnection(raw, owned=owned)


def reopen_sqlite(path: str) -> SqliteConnection:
    """A new owned connection to ``path``, for a store a child forked from a quiet parent
    opens again (``keel.store.forks``)."""

    from keel.store.forks import refuse_fork_locked

    refuse_fork_locked(path)
    raw = connect_sqlite(path)
    conn = bind_sqlite(raw, owned=True)
    conn.execute(f"PRAGMA busy_timeout = {busy_wait_ms(5000)}")
    return conn


# The caller's connection is a ``sqlite3`` or psycopg connection, or a function that returns
# one. psycopg is an optional extra, so neither can be named here.
def take_connection(connection: Any) -> tuple[Callable[[], Any] | None, Any, bool]:
    """Return ``(factory, connection, owned)``; ``owned`` only when the store opens a URL.

    A factory is kept so a lost Postgres session can be replaced, but its first connection is
    still the caller's and ``close`` leaves it open.
    """

    if connection is None:
        return None, None, True
    if callable(connection) and not hasattr(connection, "execute"):
        return connection, connection(), False
    return None, connection, False


class SqliteUnavailable(StoreUnavailable, sqlite3.OperationalError):
    """``StoreUnavailable`` for a SQLite file that stayed locked: also the driver's error."""

    def __init__(self, store: str, waited: float, cause: BaseException) -> None:
        self.store = store
        self.waited = waited
        super().__init__(
            f"store {store or '(SQLite)'} stayed locked for {waited:.0f} seconds ({cause}): "
            "another connection holds the file, such as a sqlite3 shell, a database browser, "
            "a backup or a long read. Nothing more was stored. Close that connection and "
            "start the run again: a step that ran without storing its result has no outcome "
            "on record, and is run again after its tool's reconcile, when it has one. "
            f"{STORE_WAIT_ENV} sets how long Keel waits."
        )


class SqliteRefused(StoreUnavailable, sqlite3.OperationalError):
    """``StoreUnavailable`` for a SQLite file that cannot be opened or written: a full disk, a
    read-only file or folder, a failing disk. Also the driver's error, with its result code.
    Waiting does not help, so it is raised at once.

    ``public`` says the same without the file's path, for ``keel serve``'s answer to a client;
    None when the cause's own words do."""

    def __init__(
        self, store: str, words: str, cause: BaseException, public: str | None = None
    ) -> None:
        self.store = store
        self.public = public
        for name in ("sqlite_errorcode", "sqlite_errorname"):
            if hasattr(cause, name):
                setattr(self, name, getattr(cause, name))
        super().__init__(words)


# Shown, stored and matched by the name every caller knows.
SqliteUnavailable.__name__ = SqliteUnavailable.__qualname__ = "StoreUnavailable"
SqliteRefused.__name__ = SqliteRefused.__qualname__ = "StoreUnavailable"


def worded(store: str, err: sqlite3.OperationalError) -> sqlite3.OperationalError:
    """``err`` as a ``SqliteRefused`` that names the file and what to do, or ``err`` itself
    when it is not about the file, such as a mistake in the statement."""

    from keel.store.dialect import sqlite_refusal

    words = sqlite_refusal(f"store {store or '(SQLite)'}", err)
    return err if words is None else SqliteRefused(store, words, err)


@cache
def _reads_uris() -> bool:
    """Whether this SQLite reads a ``file:`` name as a URI. A build that does not makes a file
    of that very name."""

    conn = sqlite3.connect(":memory:")
    try:
        return any(row[0].startswith("USE_URI") for row in conn.execute("PRAGMA compile_options"))
    finally:
        conn.close()


def sqlite_file(path: str) -> tuple[str | None, bool]:
    """The file SQLite opens for ``path``, and whether Keel may create a missing one first.

    The file is None for a database in memory. A ``file:`` URI Keel may create is a plain one:
    this host's, with no ``vfs`` and no ``mode`` but ``rwc``. SQLite refuses most others.
    """

    if path == ":memory:":
        return None, False
    if not path.startswith("file:") or not _reads_uris():
        return named_file(path), True
    name, _, query = path.removeprefix("file:").partition("#")[0].partition("?")
    host = ""
    if name.startswith("//"):
        host, _, rest = name[2:].partition("/")
        name = "/" + rest
    raw = unquote_to_bytes(name)
    name = named_file(os.fsdecode(raw))
    given = parse_qs(query, keep_blank_values=True)
    modes = set(given.get("mode", ["rwc"]))
    if modes == {"memory"} or name in {"", ":memory:"}:
        return None, False
    plain = host in {"", "localhost"} and "vfs" not in given and modes == {"rwc"}
    return name, plain and _is_utf8(raw)


def named_file(file: str) -> str:
    """``file``, or ``ValueError`` for a name no file can have."""

    if "\0" in file:
        raise ValueError("the store's file name holds a null character. Nothing was created.")
    return file


def _is_utf8(name: bytes) -> bool:
    try:
        name.decode()
    except UnicodeDecodeError:
        return False
    return True


def _create_private(path: str) -> None:
    """Create the SQLite file for its owner only (``0600``) when it does not exist yet.

    The store holds every step's input and result unmasked, and ``sqlite3.connect`` would
    create it with the process umask, world-readable by default. SQLite gives its journal
    the mode of the database file, and a WAL file and its index too. A file that exists keeps
    its mode: it may be shared with a group on purpose.
    """

    file, creates = sqlite_file(path)
    if file is None or not creates:
        return
    try:
        # SQLite follows a link to a missing file and creates that; ``O_EXCL`` alone would not.
        os.close(os.open(os.path.realpath(file), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except OSError:
        # The file is there, or ``sqlite3.connect`` says why it cannot be created.
        pass


def connect_sqlite(path: str) -> sqlite3.Connection:
    """Open the file as every store connection of Keel's is opened. A missing one is created
    for its owner only."""

    _create_private(path)
    try:
        return sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    except sqlite3.OperationalError as err:
        raise worded(path, err) from err


class SqliteConnection:
    """A SQLite connection whose ``close`` acts only on an owned handle, and whose write lock
    wait inside a lease renewal is the time the renewal has left."""

    def __init__(self, raw: sqlite3.Connection, *, owned: bool) -> None:
        self._raw = raw
        self.schema = None
        self._owned = owned
        self._patience = Patience()

    def _locked(self, err: BaseException, waited: float) -> BaseException:
        return SqliteUnavailable(self._path(), waited, err)

    def _path(self) -> str:
        try:
            row = self._raw.execute("PRAGMA database_list").fetchone()
        except sqlite3.Error:
            return ""
        return str(row[2] or ":memory:") if row is not None else ""

    def execute(self, sql: str, params: Params = ()) -> Cursor:
        deadline = lock_deadline()
        if sql.lstrip()[:6].upper() == "PRAGMA":
            return self._raw.execute(sql, params)
        if deadline is None:
            # A statement SQLite refused as busy changed nothing, a ``COMMIT`` included (its
            # transaction stays open), so it is sent again while the store's wait lasts.
            try:
                return self._patience.retry(
                    lambda: self._raw.execute(sql, params), lock_busy, self._locked
                )
            except StoreUnavailable:
                raise
            except sqlite3.OperationalError as err:
                if (said := worded(self._path(), err)) is err:
                    raise
                raise said from err
        # Inside a lease renewal the wait for SQLite's write lock is the time the renewal has
        # left, not the flat busy timeout, so ``renew_within`` can ask again while the lease
        # it holds lasts.
        before = self._raw.execute("PRAGMA busy_timeout").fetchone()[0]
        began = time.monotonic()
        left = max(1, int((deadline - began) * 1000))
        self._raw.execute(f"PRAGMA busy_timeout = {left}")
        try:
            return self._raw.execute(sql, params)
        except sqlite3.OperationalError as err:
            if lock_busy(err):
                raise self._locked(err, time.monotonic() - began) from err
            if (said := worded(self._path(), err)) is err:
                raise
            raise said from err
        finally:
            self._raw.execute(f"PRAGMA busy_timeout = {int(before)}")

    def close(self) -> None:
        if self._owned:
            self._raw.close()

    # Every other attribute is the raw connection's own, whatever its type.
    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


@contextmanager
def write_transaction(conn: Conn) -> Iterator[None]:
    """The block as one ``BEGIN IMMEDIATE`` transaction on ``conn``, stored when it ends or
    returns and rolled back when it raises. The caller holds the connection's lock."""

    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        # A SQLite COMMIT that fails, behind a reader past the busy timeout, leaves the
        # transaction open with the file's write lock, so it is rolled back too.
        conn.execute("COMMIT")
    except BaseException:
        rollback(conn)
        raise


def rollback(conn: Conn) -> None:
    """End a write transaction after an error, so that error stays the one raised.

    SQLite ends the transaction itself on some errors, such as a full disk, and a ``ROLLBACK``
    then would raise "no transaction is active" in its place.
    """

    if isinstance(conn, SqliteConnection) and not conn.in_transaction:
        return
    conn.execute("ROLLBACK")
