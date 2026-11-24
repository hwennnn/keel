"""The connection shape the store modules are written against.

SQLite's ``sqlite3.Connection``, ``SqliteConnection`` and the Postgres ``PgConnection`` all fit
it, so a function that takes a ``Conn`` runs on either backend.
"""

from collections.abc import Sequence
from typing import Any, Protocol

# Bound values are whatever the driver accepts (text, numbers, bytes, None), so ``Any``.
Params = Sequence[Any]


class Row(Protocol):
    """One result row, read by column name."""

    # A column holds whatever type the driver decoded, so the value is ``Any``.
    def __getitem__(self, key: str, /) -> Any: ...


class Cursor(Protocol):
    """The result of one statement."""

    @property
    def rowcount(self) -> int: ...

    @property
    def lastrowid(self) -> int | None: ...

    def fetchone(self) -> Row | None: ...

    def fetchall(self) -> list[Row]: ...


class Conn(Protocol):
    """A connection that runs one SQLite-shaped statement at a time."""

    def execute(self, sql: str, params: Params = ..., /) -> Cursor: ...


class Rows(Protocol):
    """The rows of one read."""

    def fetchone(self) -> Row | None: ...

    def fetchall(self) -> list[Row]: ...


class Query(Protocol):
    """What a read needs: a ``Conn``, or a reader behind ``keel.runtime.status.ReaderQuery``."""

    def execute(self, sql: str, params: Params = ..., /) -> Rows: ...


class RawCursor(Protocol):
    """Rows as the driver hands them over, before a row factory is set."""

    # A row is a tuple or a mapping, depending on the driver and its row factory.
    def fetchone(self) -> Any: ...

    def fetchall(self) -> list[Any]: ...


class RawConn(Protocol):
    """Any connection with ``execute``: a ``Conn``, or a bare ``sqlite3`` or psycopg one."""

    def execute(self, sql: str, params: Params = ..., /) -> RawCursor: ...
