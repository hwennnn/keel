"""The shared database: SQLite for a file path or ``:memory:``, Postgres for a URL.

A ``Store`` holds one connection behind one lock, which keeps a transaction atomic when two
threads share it. ``:memory:`` is private to the connection; processes on one file or one
Postgres database share committed rows. The tables come from ``store/catalog.py``.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Any

from keel._clock import utcnow
from keel.errors import StoreUnavailable, UnknownStore
from keel.policy import Policy
from keel.store.catalog import Changes, NoCatalog, migrate_conn
from keel.store.dialect import (
    has_file,
    is_postgres,
    redact_dsn,
    refuse_keyword_dsn,
    shown_store,
)
from keel.store.forks import StoreLock, keep_copied, refuse_fork_locked
from keel.store.names import (
    SqliteConnection,
    bind_sqlite,
    connect_sqlite,
    reopen_sqlite,
    resolve_schema,
    sqlite_file,
    take_connection,
    write_transaction,
)
from keel.store.owned import OwnsConnection
from keel.store.patience import busy_wait_ms
from keel.store.types import Conn, Params, Row

if TYPE_CHECKING:
    # psycopg is an optional extra, so the Postgres module is imported only when a URL asks.
    from keel.store.pgconn import PgConnection

# Seconds the end of a step waits for a renewal still on its way.
_LAST_RENEWAL = 1.0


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
        # ``beside``, once it was asked for, the steps that may ask, and whether ``close`` ran.
        self._beside: Store | None = None
        self._beside_users = 0
        self._users_lock = threading.Lock()
        self._beside_lock = threading.Lock()
        self._closed = False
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
                factory=factory,
            )
            self.schema = self._conn.schema
            self.catalog_changes = self._conn.catalog_changes
            self._owns_open = owned
            if owned:
                self._lock.reopen_with(self._reopen)
            return
        refuse_keyword_dsn(raw)
        # An injected connection already exists, so its file is not checked here.
        if connection is None:
            refuse_missing(raw, migrate, policy)
        self.path = raw
        refuse_fork_locked(raw)
        # Held while the catalog is read or created, so a fork meanwhile refuses this file in
        # the child (``keel.store.forks``).
        with self._lock:
            if connection is None:
                connection = connect_sqlite(self.path)
            try:
                self._conn = bind_sqlite(connection, owned=owned)
                self.schema = None
                # A second process waits for this connection's write lock instead
                # of failing the call.
                self._conn.execute(f"PRAGMA busy_timeout = {busy_wait_ms(5000)}")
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
        )

    def __repr__(self) -> str:
        return f"Store({redact_dsn(self.path)!r})"

    def beside(self) -> Store:
        """The store for a write Keel makes while the caller's code runs, as a renewal is.

        It is this one, unless this one is on a Postgres connection the caller gave. Then it is
        a store on a connection of Keel's own, opened by ``path`` when first asked for inside
        ``lending`` and closed at its end. When that cannot be opened this raises, and does not
        go back to the caller's connection (``keel.store.pgconn.open_beside``).
        """

        handed = self._conn
        if isinstance(handed, SqliteConnection) or not handed.handed:
            return self
        from keel.store.pgconn import open_beside

        with self._beside_lock:
            if self._closed or not self._beside_users:
                raise RuntimeError("the store is closed, or the step that asks is over")
            if self._beside is None:
                own = open_beside(handed, self.path)
                if self._closed or not self._beside_users:
                    # The server was away until after the step.
                    own.close()
                    raise RuntimeError("the step that asks is over")
                self._beside = Store(
                    self.path,
                    self.clock,
                    migrate="off",
                    schema=self.schema,
                    connection=own,
                    policy=self.policy,
                )
            return self._beside

    @contextmanager
    def lending(self) -> Iterator[None]:
        """Let ``beside`` be asked for in this block, and close what it opened at the end.

        Steps that run at once share one. A database has few sessions, and the run itself opens
        one by the URL between two steps, so none is kept for the next step.
        """

        with self._users_lock:
            self._beside_users += 1
        try:
            yield
        finally:
            # In a child forked inside the block both are the parent's.
            if not self.forked():
                with self._users_lock:
                    self._beside_users -= 1
                self._return_beside()

    def _return_beside(self) -> None:
        """Close ``beside`` unless a step uses it. A renewal still waiting for the server keeps
        it until the next step's end, or this store's: the step waits no longer than
        ``_LAST_RENEWAL``."""

        if self._beside is None and not self._beside_lock.locked():
            return
        if not self._beside_lock.acquire(timeout=_LAST_RENEWAL):
            return
        try:
            beside = self._beside
            if beside is None or self._beside_users:
                return
            with beside._lock.within(_LAST_RENEWAL) as quiet:
                if quiet and not isinstance(beside._conn, SqliteConnection):
                    beside._conn.shut()
            if quiet:
                self._beside = None
                beside.close()
        finally:
            self._beside_lock.release()

    def no_such_lease(self, what: str) -> StoreUnavailable:
        """The error for a renewal over ``beside`` that found no row of ``what``. A warning says
        so once: the URL may lead to a copy of the database, which calls itself the same."""

        if not isinstance(self._conn, SqliteConnection):
            self._conn.tell(
                "no such lease",
                "Keel found no lease of %s at %s, where it renews leases while your code runs. "
                "Unless the step was reset or cancelled meanwhile, that is not the database of "
                "the connection you gave Keel, but perhaps a copy of it, and a step that takes "
                "longer than its lease may be started again elsewhere. Check the store's URL.",
                what,
                redact_dsn(self.path),
            )
        return StoreUnavailable(f"no lease of {what} at {redact_dsn(self.path)}")

    def require_free(self) -> None:
        """Raise ``CallersTransaction`` when the caller left a transaction open on the Postgres
        connection they gave."""

        if not isinstance(self._conn, SqliteConnection) and self._conn.handed:
            with self._lock:
                self._conn.require_free()

    def _close_connection(self) -> None:
        # An open still waiting for its server sees this, and keeps nothing.
        self._closed = True
        if self._beside_lock.acquire(timeout=_LAST_RENEWAL):
            beside, self._beside = self._beside, None
            self._beside_lock.release()
            if beside is not None:
                beside.close()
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
        with self._lock, write_transaction(self._conn):
            yield self._conn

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


def open_made(path: str, schema: str | None) -> Store:
    """Open a store for a call that has nothing to do in a new one. One with no Keel tables, such
    as a Postgres schema with a typing mistake, raises ``UnknownStore`` and is left as it is."""

    try:
        return Store(path, migrate="existing", schema=schema, policy=None)
    except NoCatalog:
        if not is_postgres(path):
            raise UnknownStore(path) from None
        named = f"schema {resolve_schema(schema)} of {shown_store(path)}"
        raise UnknownStore(named) from None


def refuse_missing(path: str, migrate: str, policy: Policy | None) -> None:
    """Raise ``NoCatalog`` for a SQLite file that is not there when ``migrate`` only looks at
    the store: ``verify`` and ``off`` must not create it."""

    file, _ = sqlite_file(path)
    if migrate not in {"verify", "off"} or file is None or has_file(file):
        return
    if policy is not None:
        raise NoCatalog(
            f"store {path} does not exist. With a policy, Keel does not create stores: "
            f"run keel migrate --store {path} once as the migrator."
        )
    raise NoCatalog(f"database file does not exist: {path}")
