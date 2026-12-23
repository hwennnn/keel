"""The shared database: SQLite for a file path or ``:memory:``, Postgres for a URL.

A ``Store`` holds one connection behind one lock, which keeps a transaction atomic when two
threads share it. ``:memory:`` is private to the connection; processes on one file or one
Postgres database share committed rows. The tables come from ``store/catalog.py``.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from keel._clock import utcnow
from keel.policy import Policy
from keel.store.catalog import Changes, SchemaMismatch, migrate_conn
from keel.store.dialect import is_postgres, redact_dsn, refuse_keyword_dsn
from keel.store.forks import StoreLock, keep_copied, refuse_fork_locked
from keel.store.names import (
    SqliteConnection,
    bind_sqlite,
    reopen_sqlite,
    resolve_schema,
    rollback,
    take_connection,
)
from keel.store.owned import OwnsConnection
from keel.store.types import Conn, Params, Row

if TYPE_CHECKING:
    # psycopg is an optional extra, so the Postgres module is imported only when a URL asks.
    from keel.store.pgconn import PgConnection


class Store(OwnsConnection):
    """One database, and a clock the durable modules can replace in tests.

    Pass one as ``store=`` where a path or URL is taken, and ``close`` it when done. Its SQL
    methods are internal: the tables they read change between catalog versions.

    Args:
        path: A SQLite file, ``:memory:``, or a ``postgresql://`` URL.
        migrate: ``init`` (the default) creates the catalog in a store that has none and
            refuses one at another catalog version. ``create`` also builds a missing index
            again; it is for ``keel migrate`` and a migrator policy. ``verify`` checks the
            catalog, ``off`` does not look. Only ``init`` and ``create`` make a missing SQLite file.
        schema: Postgres schema, ``keel`` when omitted. Ignored on SQLite.
        policy: A ``Policy`` whose role must allow ``migrate``.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] = ":memory:",
        clock: Callable[[], datetime] | None = None,
        *,
        migrate: str = "init",
        schema: str | None = None,
        # A ``sqlite3`` or psycopg connection, or a function that returns one; psycopg is an
        # optional extra, so its type cannot be named here.
        connection: Any = None,
        policy: Policy | None = None,
    ) -> None:
        raw = path if isinstance(path, str) else os.fspath(path)
        self.clock: Callable[[], datetime] = clock or utcnow
        self._lock = StoreLock(raw)
        self.policy = policy
        self._conn: SqliteConnection | PgConnection
        self.schema: str | None
        # What the last catalog step changed in the store, for ``keel migrate`` to print.
        self.catalog_changes = Changes()
        if policy is not None:
            policy.require_migrate(migrate)
        postgres = is_postgres(raw)
        factory, connection, owned = take_connection(connection)
        if postgres:
            # Path() would collapse the URL's double slash, so keep the string.
            # The driver is imported here so a SQLite store does not need it.
            from keel.store.pgconn import open_postgres

            self.path = raw
            self._conn = open_postgres(
                raw,
                migrate=migrate,
                schema=resolve_schema(schema),
                connection=connection,
                owned=owned,
                factory=factory,
                clock=self.clock,
            )
            self.schema = self._conn.schema
            self.catalog_changes = self._conn.catalog_changes
            self._owns_open = owned
            if owned:
                self._lock.reopen_with(self._reopen)
            return
        # verify and off must not create a missing file. create still does.
        # An injected connection already exists, so it is not checked here.
        if (
            connection is None
            and migrate in {"verify", "off"}
            and raw != ":memory:"
            and not Path(raw).is_file()
        ):
            if policy is not None:
                raise SchemaMismatch(
                    f"store {raw} does not exist. With a policy, Keel does not create stores: "
                    f"run keel migrate --store {raw} once as the migrator."
                )
            raise SchemaMismatch(f"database file does not exist: {raw}")
        refuse_keyword_dsn(raw)
        self.path = raw
        refuse_fork_locked(raw)
        # Held while the catalog is read or created, so a fork meanwhile refuses this file in
        # the child (``keel.store.forks``).
        with self._lock:
            if connection is None:
                _create_private(self.path)
                connection = sqlite3.connect(
                    self.path, check_same_thread=False, isolation_level=None
                )
            try:
                self._conn = bind_sqlite(connection, owned=owned)
                self.schema = None
                # A second process waits for this connection's write lock instead
                # of failing the call.
                self._conn.execute("PRAGMA busy_timeout = 5000")
                self._migrate(migrate)
            except Exception:
                if owned:
                    connection.close()
                raise
        self._owns_open = owned
        if owned and raw != ":memory:":
            self._lock.reopen_with(self._reopen)

    def migrate(self, mode: str = "create") -> None:
        """Apply or check the catalog in ``mode``, as the constructor's ``migrate`` says."""

        with self._lock:
            self._migrate(mode)

    def _reopen(self) -> None:
        """Open a connection of this process's own in a child forked from a quiet parent.

        The copied connection is dropped, not closed (``keel.store.forks``).
        """

        if isinstance(self._conn, SqliteConnection):
            copied = self._conn
            self._conn = reopen_sqlite(self.path)
            keep_copied(copied)
        else:
            self._conn.reopen()

    def _migrate(self, mode: str) -> None:
        if self.policy is not None:
            self.policy.require_migrate(mode)
        self.catalog_changes = migrate_conn(
            self._conn,
            mode=mode,
            postgres=is_postgres(str(self.path)),
            schema=self.schema or "keel",
            clock=self.clock,
        )

    def __repr__(self) -> str:
        return f"Store({redact_dsn(self.path)!r})"

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _close_connection(self) -> None:
        with self._lock:
            self._owns_open = False
            self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[Conn]:
        """Run a block as one ``BEGIN IMMEDIATE`` transaction, on either backend.

        On Postgres an advisory lock makes the next writer wait and then see this commit. A
        connection lost inside the block raises ``StoreUnavailable``, as does every statement
        after it, and the block is not run again.

        The lock is not re-entrant, so do not start another transaction on this store inside the
        block, and do not ``await`` there: the connection stays checked out until it returns.
        """

        if self.policy is not None:
            self.policy.require_write()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                # A SQLite COMMIT that fails, behind a reader past the busy timeout, leaves the
                # transaction open with the file's write lock, so it is rolled back too.
                self._conn.execute("COMMIT")
            except BaseException:
                rollback(self._conn)
                raise

    def fetchone(self, sql: str, params: Params = ()) -> Row | None:
        """One row from a read. This does not take a write lock."""

        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def fetchall(self, sql: str, params: Params = ()) -> list[Row]:
        """Every row from a read. This does not take a write lock."""

        with self._lock:
            return self._conn.execute(sql, params).fetchall()


def open_store(
    path: str | os.PathLike[str],
    *,
    policy: Policy | None = None,
    schema: str | None = None,
) -> Store:
    """Open a catalog in the migrate mode the policy's role allows.

    A migrator creates or repairs the catalog. With no policy a store that has no catalog gets one,
    and one at another catalog version is refused. A writer verifies, and a reader does not look
    (the policy on the store refuses its writes). ``schema`` selects a Postgres schema.
    """

    return Store(path, migrate=open_mode(policy), policy=policy, schema=schema)


def open_mode(policy: Policy | None) -> str:
    """The migrate mode ``open_store`` uses for ``policy``."""

    if policy is None:
        return "init"
    if policy.role == "migrator":
        return "create"
    if policy.role == "writer":
        return "verify"
    return "off"


def _create_private(path: str) -> None:
    """Create the SQLite file for its owner only (``0600``) when it does not exist yet.

    The store holds every step's input and result unmasked, and ``sqlite3.connect`` would
    create it with the process umask, world-readable by default. SQLite gives its journal
    the mode of the database file. A file that exists keeps its mode: it may be shared with
    a group on purpose.
    """

    if path == ":memory:" or path.startswith("file:"):
        return
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        pass
    except OSError:
        # ``sqlite3.connect`` says why the file cannot be created.
        pass
