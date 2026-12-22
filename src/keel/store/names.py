"""Postgres schema names and the SQLite connection the store wraps.

Tables keep the names the catalog gives them. A Postgres store lives in a schema, ``keel``
unless ``schema=`` names another; a SQLite store is the whole file.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Callable, Iterable
from typing import Any

from keel.store.renewal import lock_deadline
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
    raw = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    conn = bind_sqlite(raw, owned=True)
    conn.execute("PRAGMA busy_timeout = 5000")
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


class SqliteConnection:
    """A SQLite connection whose ``close`` acts only on an owned handle, and whose write lock
    wait inside a lease renewal is the time the renewal has left."""

    def __init__(self, raw: sqlite3.Connection, *, owned: bool) -> None:
        self._raw = raw
        self.schema = None
        self._owned = owned

    def execute(self, sql: str, params: Params = ()) -> Cursor:
        deadline = lock_deadline()
        if deadline is None or sql.lstrip()[:6].upper() == "PRAGMA":
            return self._raw.execute(sql, params)
        # Inside a lease renewal the wait for SQLite's write lock is the time the renewal has
        # left, not the flat busy timeout, so ``renew_within`` can ask again while the lease
        # it holds lasts.
        before = self._raw.execute("PRAGMA busy_timeout").fetchone()[0]
        left = max(1, int((deadline - time.monotonic()) * 1000))
        self._raw.execute(f"PRAGMA busy_timeout = {left}")
        try:
            return self._raw.execute(sql, params)
        finally:
            self._raw.execute(f"PRAGMA busy_timeout = {int(before)}")

    def executemany(self, sql: str, params: Iterable[Params]) -> Cursor:
        return self._raw.executemany(sql, params)

    def executescript(self, sql: str) -> Cursor:
        return self._raw.executescript(sql)

    def close(self) -> None:
        if self._owned:
            self._raw.close()

    # Every other attribute is the raw connection's own, whatever its type.
    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


def rollback(conn: Conn) -> None:
    """End a write transaction after an error, so that error stays the one raised.

    SQLite ends the transaction itself on some errors, such as a full disk, and a ``ROLLBACK``
    then would raise "no transaction is active" in its place.
    """

    if isinstance(conn, SqliteConnection) and not conn.in_transaction:
        return
    conn.execute("ROLLBACK")
