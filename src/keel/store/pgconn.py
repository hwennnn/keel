"""A Postgres connection that runs the SQLite-shaped statements ``Store`` sends.

``BEGIN IMMEDIATE`` takes a transaction advisory lock, as SQLite takes its reserved lock, so a
second connection waits and then sees the first commit. The lock is keyed by the store's schema,
so two stores in one database write without waiting for each other. Rows index by
column name, and an insert's identity comes back as ``lastrowid``.

A writer that stops inside its transaction (a stopped process, a long pause, a frozen VM)
would hold that lock with no end, and every other writer would wait for it. So each session
sets ``idle_in_transaction_session_timeout``: Postgres ends a transaction left idle that long
and frees the lock, and the stalled writer finds its session gone when it wakes. A writer
waits for the lock at most ``lock_timeout`` and then gets ``LockNotAvailable``, which it can
retry. The catalog's lock is a transaction lock too (``begin_catalog``), so it ends the same
way.

A server that stops answering, its host gone or the route to it dropped, would leave a
statement waiting for a reply with no end: no statement timeout is set, since a lock wait has a
bound of its own. Each connection Keel opens sends TCP keepalives and sets ``tcp_user_timeout``
(``with_dead_peer``), so such a connection is dropped and the call raises as after any lost
connection. A peer whose TCP stack still answers, such as a proxy that stopped forwarding, is
not seen this way.
"""

import asyncio
import logging
import math
import os
import time
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
from typing import Any

from keel.errors import MissingExtra

try:
    import psycopg
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
except ModuleNotFoundError as missing:
    # Every Postgres store is opened through this module, so this is the one place a missing
    # driver is named. Another import failure, such as no libpq, keeps the driver's own text.
    if (missing.name or "").split(".")[0] != "psycopg":
        raise
    raise MissingExtra("postgres", "A Postgres store") from None

from keel.store.catalog import Changes, migrate_conn, schema_lock_key
from keel.store.dialect import adapt_sql
from keel.store.names import quote_ident
from keel.store.renewal import lock_deadline
from keel.store.types import Params, Row

logger = logging.getLogger(__name__)

# The write lock's first key. Its second is ``schema_lock_key(schema)``: the statements assume
# a single writer per store, and two stores in one database (two schemas) do not wait for
# each other.
_WRITE_LOCK_NS = 841394007
_CONNECT_ATTEMPTS = 3
# A run's lease is 30 seconds unless the task sets another, and a worker renews it every third
# of that. A transaction idle for one renewal interval is ended, so the writers it held up
# still renew before their leases run out. A waiter outlasts that by as much again.
IDLE_TRANSACTION_SECONDS = 10.0
LOCK_WAIT_SECONDS = 20.0
# Opening a store waits for the catalog's locks, which an upgrade holds from start to commit.
SCHEMA_LOCK_WAIT_SECONDS = 120.0
# A server that answers nothing for this long, keepalives or data sent, is taken for gone. It
# is under the default 30-second lease, so a worker cut off from its store raises before a
# peer could take its lease over.
DEAD_PEER_SECONDS = 20.0
_IDLE_ENV = "KEEL_PG_IDLE_TRANSACTION_SECONDS"
_LOCK_WAIT_ENV = "KEEL_PG_LOCK_WAIT_SECONDS"
_SCHEMA_LOCK_WAIT_ENV = "KEEL_PG_SCHEMA_LOCK_WAIT_SECONDS"
_DEAD_PEER_ENV = "KEEL_PG_DEAD_PEER_SECONDS"
# The session's own end: Postgres closes it after the message, as a dropped connection.
_SESSION_ENDED = {"25P03", "57P05"}


def write_lock_args(schema: str) -> tuple[int, int]:
    """The two advisory lock keys of the write lock of the store in ``schema``."""

    return (_WRITE_LOCK_NS, schema_lock_key(schema))


def _env_seconds(name: str, default: float) -> float:
    """Seconds from ``name``, ``default`` when unset; zero turns the limit off."""

    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if value < 0 or not math.isfinite(value):
        raise ValueError(f"{name} must be zero or more seconds. Got {raw!r}.")
    return value


def _ms(seconds: float) -> str:
    return f"{math.ceil(seconds * 1000)}ms"


def with_dead_peer(dsn: str) -> str:
    """``dsn`` with the libpq settings that drop a connection to a server silent too long.

    The time is ``KEEL_PG_DEAD_PEER_SECONDS``, 20 when unset; zero sets nothing. Keepalives
    start after half of it and three unanswered probes end the connection within it, and
    ``tcp_user_timeout`` ends one whose sent data goes unacknowledged that long (Linux only;
    elsewhere libpq ignores it). A setting the URL already names is left to the URL.
    """

    seconds = _env_seconds(_DEAD_PEER_ENV, DEAD_PEER_SECONDS)
    if seconds <= 0:
        return dsn
    options = {
        "keepalives": 1,
        "keepalives_idle": max(1, int(seconds / 2)),
        "keepalives_interval": max(1, int(seconds / 6)),
        "keepalives_count": 3,
        "tcp_user_timeout": math.ceil(seconds * 1000),
    }
    named = conninfo_to_dict(dsn)
    return make_conninfo(
        dsn, **{name: value for name, value in options.items() if name not in named}
    )


def open_session(dsn: str, **kwargs: Any) -> psycopg.Connection[Any]:
    """``psycopg.connect(dsn, **kwargs)`` with the settings that drop a silent server.

    For a session Keel opens outside a store, so that it gives up on a server gone quiet as a
    store's session does (``with_dead_peer``).
    """

    return psycopg.connect(with_dead_peer(dsn), **kwargs)


def _pause(delay: float) -> None:
    """Wait between connect attempts, or raise when the caller is on a running event loop.

    ``time.sleep`` there would stall every other task, so a coroutine that opens Postgres during
    an outage gets an error instead.
    """

    if delay <= 0:
        return
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        time.sleep(delay)
        return
    raise RuntimeError(
        "Postgres connect retry would block the event loop. "
        "Open the store before the loop starts, or from a worker thread."
    )


# A column holds whatever type the driver decoded, so a row's values are ``Any``.
class PgRow(Mapping[str, Any]):
    """One result row. ``row["name"]`` and ``row[0]`` both work."""

    def __init__(self, columns: list[str], values: tuple[Any, ...]) -> None:
        self._columns = columns
        self._values = values

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, int):
            return self._values[key]
        return self._values[self._columns.index(key)]

    def __iter__(self) -> Iterator[str]:
        return iter(self._columns)

    def __len__(self) -> int:
        return len(self._columns)


class PgCursor:
    """The rows from one statement, already fetched."""

    def __init__(self, raw: psycopg.Cursor[Any], identity: str | None) -> None:
        self.rowcount = raw.rowcount
        self.lastrowid: int | None = None
        description = raw.description
        columns = [column.name for column in description] if description else []
        fetched = raw.fetchall() if description else []
        self._rows = [PgRow(columns, tuple(row)) for row in fetched]
        self._index = 0
        if identity and self._rows:
            self.lastrowid = self._rows[0][identity]

    @classmethod
    def empty(cls) -> "PgCursor":
        cursor = cls.__new__(cls)
        cursor.rowcount = -1
        cursor.lastrowid = None
        cursor._rows = []
        cursor._index = 0
        return cursor

    def fetchone(self) -> Row | None:
        if self._index >= len(self._rows):
            return None
        row = self._rows[self._index]
        self._index += 1
        return row

    def fetchall(self) -> list[Row]:
        rows: list[Row] = list(self._rows[self._index :])
        self._index = len(self._rows)
        return rows


def _is_write(sql: str) -> bool:
    """True for a statement that changes rows and so takes the write lock.

    ``BEGIN`` changes no rows, so a lost ``BEGIN`` can be sent again on a new session.
    """

    head = sql.lstrip().split(None, 1)[0].upper()
    if head in {"SELECT", "EXPLAIN", "SHOW", "VALUES", "BEGIN"}:
        return False
    if head == "WITH":
        upper = sql.upper()
        return any(word in upper for word in ("INSERT", "UPDATE", "DELETE"))
    return True


def _auth_failed(err: BaseException) -> bool:
    """A bad password is not a transient connection error."""

    if getattr(err, "sqlstate", None) == "28P01":
        return True
    return "password authentication failed" in str(err).lower()


def _connection_lost(err: BaseException) -> bool:
    """True when the session is gone and a new one can be opened.

    That is SQLSTATE class 08, the admin-shutdown codes, a session the server ended for an
    idle transaction or idle session (``25P03``, ``57P05``), and an ``OperationalError`` or
    ``InterfaceError`` with no SQLSTATE (a client-side connection or protocol failure).
    ``statement_timeout`` raises ``QueryCanceled`` (``57014``) and ``lock_timeout``
    ``LockNotAvailable`` (``55P03``); neither is a lost connection.
    """

    sqlstate = getattr(err, "sqlstate", None)
    if isinstance(err, psycopg.Error) and sqlstate in _SESSION_ENDED:
        return True
    if not isinstance(err, (psycopg.OperationalError, psycopg.InterfaceError)):
        return False
    if not sqlstate:
        return True
    text = str(sqlstate)
    return text.startswith("08") or text in {"57P01", "57P02", "57P03"}


class PgConnection:
    """One Postgres session whose ``execute`` takes SQLite-shaped statements.

    A write outside a transaction runs in a transaction of its own that takes the
    ``BEGIN IMMEDIATE`` advisory lock, so the lock ends with that transaction however the
    session ends. Inside a transaction, a failed statement rolls back to a savepoint, so the
    transaction stays open as SQLite leaves it.

    Opening the session retries a dropped connection. Outside a transaction, a lost read,
    ``BEGIN``, or write whose statement was not yet sent is tried once more on a new session,
    but a lost write is re-raised once its statement was sent, because the server may already
    have committed it. Inside a transaction nothing is retried, and the open flag is cleared.
    A transaction the server ended for sitting idle is a lost connection too: its writes are
    rolled back, and none of them commits.

    ``idle_seconds`` and ``lock_wait_seconds`` default to ``KEEL_PG_IDLE_TRANSACTION_SECONDS``
    and ``KEEL_PG_LOCK_WAIT_SECONDS``, or 10 and 20 seconds when those are unset; zero turns
    the limit off. ``begin_catalog`` waits ``KEEL_PG_SCHEMA_LOCK_WAIT_SECONDS``, 120 unset. A
    session this object opens itself drops a silent server (``with_dead_peer``); a borrowed
    one keeps the caller's settings.
    """

    def __init__(
        self,
        dsn: str,
        *,
        connect: Callable[..., psycopg.Connection[Any]] | None = None,
        retry_sleep: float = 0.05,
        raw: psycopg.Connection[Any] | None = None,
        owned: bool = True,
        schema: str = "keel",
        factory: Callable[[], psycopg.Connection[Any]] | None = None,
        defer_search_path: bool = False,
        idle_seconds: float | None = None,
        lock_wait_seconds: float | None = None,
    ) -> None:
        self._dsn = dsn
        self._connect = connect or psycopg.connect
        self._retry_sleep = retry_sleep
        self._owned = owned
        self._factory = factory
        self._borrowed: psycopg.Connection[Any] | None = None
        self._saved: tuple[bool, str, str] | None = None
        if idle_seconds is None:
            idle_seconds = _env_seconds(_IDLE_ENV, IDLE_TRANSACTION_SECONDS)
        if lock_wait_seconds is None:
            lock_wait_seconds = _env_seconds(_LOCK_WAIT_ENV, LOCK_WAIT_SECONDS)
        self._idle = _ms(idle_seconds)
        self._lock_wait_seconds = lock_wait_seconds
        self._schema_wait_seconds = _env_seconds(_SCHEMA_LOCK_WAIT_ENV, SCHEMA_LOCK_WAIT_SECONDS)
        # Set once a write outside a transaction has sent its statement.
        self._sent = False
        self.schema = schema
        # What the catalog step of ``open_postgres`` changed, for ``keel migrate`` to print.
        self.catalog_changes = Changes()
        if raw is None:
            self._conn = self._open_conn()
        else:
            self._adopt(raw)
        self._open = False
        if not defer_search_path:
            self._apply_search_path()

    def _open_conn(self) -> psycopg.Connection[Any]:
        delay = self._retry_sleep
        last: BaseException | None = None
        for attempt in range(_CONNECT_ATTEMPTS):
            try:
                return self._connect(with_dead_peer(self._dsn), autocommit=True, connect_timeout=5)
            except psycopg.OperationalError as err:
                last = err
                if _auth_failed(err) or attempt + 1 == _CONNECT_ATTEMPTS:
                    break
                _pause(delay)
                delay *= 2
        assert last is not None
        raise last

    def _adopt(self, raw: psycopg.Connection[Any]) -> None:
        """Use a caller's session without dropping a transaction they started."""

        status = raw.info.transaction_status
        if status != psycopg.pq.TransactionStatus.IDLE:
            raise RuntimeError("borrowed connection is in a transaction")
        shown = raw.execute("SHOW search_path").fetchone()
        idle = raw.execute("SHOW idle_in_transaction_session_timeout").fetchone()
        # SHOW starts a transaction when autocommit is off. That read is ours.
        if not raw.autocommit:
            raw.commit()
        self._borrowed = raw
        assert shown is not None
        assert idle is not None
        self._saved = (bool(raw.autocommit), str(shown[0]), str(idle[0]))
        raw.autocommit = True
        self._conn = raw

    def _restore(self) -> None:
        if self._borrowed is None or self._saved is None:
            return
        autocommit, search_path, idle = self._saved
        try:
            if self._borrowed.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
                self._borrowed.rollback()
            self._borrowed.autocommit = autocommit
            self._borrowed.execute(f"SET search_path TO {search_path}")
            self._borrowed.execute(
                "SELECT set_config('idle_in_transaction_session_timeout', %s, false)", (idle,)
            )
            if not autocommit:
                self._borrowed.commit()
        except Exception:
            logger.warning("could not restore a borrowed postgres session", exc_info=True)

    def _reconnect(self) -> None:
        """Replace a session this store owns. A borrowed session stays the caller's."""

        self._open = False
        if self._borrowed is not None and self._conn is self._borrowed:
            if self._factory is None:
                raise psycopg.OperationalError("borrowed postgres connection lost")
            self._conn = self._factory()
            self._conn.autocommit = True
            self._apply_search_path()
            return
        if self._borrowed is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            if self._factory is None:
                raise psycopg.OperationalError("borrowed postgres connection lost")
            self._conn = self._factory()
            self._conn.autocommit = True
            self._apply_search_path()
            return
        try:
            self._conn.close()
        except Exception:
            pass
        self._conn = self._open_conn()
        self._apply_search_path()

    def _apply_search_path(self) -> None:
        """Point unqualified table names at the store's schema for this session, and set how
        long a transaction may sit idle before the server ends it.

        Statements name tables without a schema, and the server default ``"$user", public``
        would send them to a schema named after the login role when one exists.
        """

        self._conn.execute(f"SET search_path TO {quote_ident(self.schema, 'schema')}")
        self._conn.execute(f"SET idle_in_transaction_session_timeout = '{self._idle}'")

    def reopen(self) -> None:
        """Open a session of this process's own in a forked child, keeping the copied one.

        Closing the copy would end the parent's session, and psycopg does not close a
        connection finalized in another process. Only a session this object opened itself is
        opened again; ``Store`` asks for nothing else.
        """

        from keel.store.forks import keep_copied

        keep_copied(self._conn)
        self._open = False
        self._sent = False
        self._conn = self._open_conn()
        self._apply_search_path()

    def close(self) -> None:
        self._restore()
        if self._conn is not self._borrowed:
            try:
                self._conn.close()
            except Exception:
                pass

    def execute(self, statement: str, params: Params = ()) -> PgCursor:
        was_open = self._open
        self._sent = False
        try:
            return self._dispatch(statement, params)
        except Exception as err:
            if not _connection_lost(err):
                raise
            if was_open:
                # ROLLBACK clears this in its own finally. COMMIT does not
                # if the server never answers, so clear it here too. The
                # statement is not retried: that transaction is gone.
                self._open = False
                raise
            if self._sent:
                # The reply was lost. The row may already be committed.
                raise
            self._reconnect()
            return self._dispatch(statement, params)

    def _begin_locked(self, schema_lock: tuple[int, int] | None = None) -> None:
        """Open a transaction that holds the write lock, or raise with none left open.

        The wait for the lock is ``lock_wait_seconds``, or, inside a lease renewal, the time
        ``keel.store.renewal`` leaves it. With ``schema_lock`` the transaction takes that lock
        first, and the wait for both is the schema lock wait, or the renewal's time when that
        is shorter.
        """

        write_ns, write_key = write_lock_args(self.schema)
        locks = f"SELECT pg_advisory_xact_lock({write_ns}, {write_key})"
        wait = self._lock_wait_seconds
        deadline = lock_deadline()
        if schema_lock is not None:
            namespace, key = schema_lock
            locks = f"SELECT pg_advisory_xact_lock({int(namespace)}, {int(key)}); {locks}"
            wait = self._schema_wait_seconds
        if deadline is not None:
            # A millisecond still asks once: a lock that is free is taken.
            left = max(deadline - time.monotonic(), 0.001)
            # A zero schema wait is no limit, so the renewal's time is the shorter.
            wait = left if schema_lock is None or wait <= 0 else min(wait, left)
        try:
            # One round trip: the wait is bounded for the locks only, not the statements after.
            self._conn.execute(
                f"BEGIN; SET LOCAL lock_timeout = '{_ms(wait)}'; {locks}; "
                "SET LOCAL lock_timeout TO DEFAULT"
            )
        except psycopg.errors.LockNotAvailable as err:
            self._rollback_quietly()
            if schema_lock is not None:
                raise psycopg.errors.LockNotAvailable(
                    f"the store could not be opened: its catalog lock was not free after "
                    f"{wait:g} seconds. A migration (keel migrate) may be running, another "
                    "process stopped while it opened this store. Nothing was written; try "
                    f"again, or wait longer with {_SCHEMA_LOCK_WAIT_ENV}."
                ) from err
            raise psycopg.errors.LockNotAvailable(
                f"the store's write lock was not free after {wait:g} "
                "seconds: another session held it that long. Nothing was written; try again."
            ) from err
        except BaseException:
            self._rollback_quietly()
            raise

    def begin_catalog(self, schema_lock: tuple[int, int]) -> None:
        """Open the transaction a catalog check or upgrade runs in.

        It holds ``schema_lock`` and the write lock until it ends, and waits for them at most
        ``KEEL_PG_SCHEMA_LOCK_WAIT_SECONDS``, since an upgrade holds them from its start to
        its commit; inside ``lock_wait_until`` it waits no longer than that bound. Past that it
        raises ``LockNotAvailable``, saying a migration may be running, with no transaction
        left open. Both locks end with the transaction, so a process that stops inside it
        holds them no longer than the session lives.
        """

        if self._open:
            raise RuntimeError("transaction already open")
        try:
            self._begin_locked(schema_lock)
        except Exception as err:
            if not _connection_lost(err):
                raise
            self._reconnect()
            self._begin_locked(schema_lock)
        self._open = True

    def execute_unlocked(self, statement: str, params: Params = ()) -> PgCursor:
        """Run one statement outside a transaction and without the write lock.

        It is for ``CREATE INDEX CONCURRENTLY``, which Postgres refuses inside a transaction
        block. A lost connection is not retried: the caller's next run starts the work again.
        """

        if self._open:
            raise RuntimeError("transaction already open")
        return self._run(statement.strip().rstrip(";"), params)

    def _rollback_quietly(self) -> None:
        """Roll back after an error; the error raised is the one that came first."""

        try:
            self._conn.execute("ROLLBACK")
        except psycopg.Error:
            logger.debug("rollback after a failed write failed", exc_info=True)

    def _dispatch(self, statement: str, params: Params = ()) -> PgCursor:
        text = statement.strip().rstrip(";")
        command = " ".join(text.split()).upper()
        if command in {"BEGIN IMMEDIATE", "BEGIN"}:
            if self._open:
                raise RuntimeError("transaction already open")
            self._begin_locked()
            self._open = True
            return PgCursor.empty()
        if command == "COMMIT":
            if not self._open:
                return PgCursor.empty()
            self._conn.execute("COMMIT")
            self._open = False
            return PgCursor.empty()
        if command == "ROLLBACK":
            if not self._open:
                return PgCursor.empty()
            try:
                self._conn.execute("ROLLBACK")
            finally:
                # A dead connection must not leave the next BEGIN wedged.
                self._open = False
            return PgCursor.empty()
        if _is_write(text) and not self._open:
            self._begin_locked()
            try:
                self._sent = True
                cursor = self._run(text, params)
                self._conn.execute("COMMIT")
            except BaseException:
                self._rollback_quietly()
                raise
            return cursor
        return self._run(text, params)

    def _run(self, text: str, params: Params) -> PgCursor:
        adapted, identity = adapt_sql(text)
        if not self._open:
            raw = self._conn.execute(adapted, params)
            return PgCursor(raw, identity)
        self._conn.execute("SAVEPOINT keel_stmt")
        try:
            raw = self._conn.execute(adapted, params)
            cursor = PgCursor(raw, identity)
        except Exception:
            self._conn.execute("ROLLBACK TO SAVEPOINT keel_stmt")
            self._conn.execute("RELEASE SAVEPOINT keel_stmt")
            raise
        self._conn.execute("RELEASE SAVEPOINT keel_stmt")
        return cursor


def open_postgres(
    dsn: str,
    *,
    migrate: str = "init",
    schema: str = "keel",
    connection: psycopg.Connection[Any] | PgConnection | None = None,
    owned: bool = True,
    factory: Callable[[], psycopg.Connection[Any]] | None = None,
    clock: Callable[[], datetime] | None = None,
) -> PgConnection:
    """Connect and, unless ``migrate`` is ``off``, apply or check the catalog.

    ``init`` and ``create`` give a new database every catalog table in ``schema``, and only
    ``create`` builds a missing index again; ``verify`` raises ``SchemaMismatch`` and leaves an
    empty database empty. An injected connection is not closed here.
    """

    if isinstance(connection, PgConnection):
        opened = connection
        opened.schema = schema
    else:
        opened = PgConnection(
            dsn,
            raw=connection,
            owned=owned if connection is not None else True,
            schema=schema,
            factory=factory if connection is not None else None,
            defer_search_path=True,
        )
    try:
        opened._apply_search_path()
        if migrate != "off":
            opened.catalog_changes = migrate_conn(
                opened, mode=migrate, postgres=True, schema=schema, clock=clock
            )
    except Exception:
        if not isinstance(connection, PgConnection):
            opened.close()
        raise
    return opened
