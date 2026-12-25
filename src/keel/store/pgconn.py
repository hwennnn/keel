"""A Postgres connection that runs the SQLite-shaped statements ``Store`` sends.

``BEGIN IMMEDIATE`` takes a transaction advisory lock, as SQLite takes its reserved lock, so a
second connection waits and then sees the first commit. The lock is keyed by the store's schema,
so two stores in one database write without waiting for each other. Rows index by
column name, and an insert's identity comes back as ``lastrowid``.

Each transaction names its isolation, ``read committed``, so that its statements see what was
committed while it waited for the lock. In ``repeatable read`` or ``serializable``, which a
database, a role or a caller's session may have as its default, they would see the store as it
was before the wait, and a cap would not count what others reserved meanwhile.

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

A connection lost inside a transaction does not say whether a ``COMMIT`` landed, and the caller
may hold the result of a call that was made and paid for. So a lost ``COMMIT`` is asked about on
a new session, and a transaction that did not land raises ``PgWriteLost``: Keel's own writes are
then run again from their start (``keel.store.patience.rerun``), a caller's never are.
"""

import asyncio
import logging
import math
import os
import socket
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from typing import Any

from keel.errors import MissingExtra, StoreUnavailable

try:
    import psycopg
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
except ModuleNotFoundError as missing:
    # Every Postgres store is opened through this module, so this is the one place a missing
    # driver is named. Another import failure, such as no libpq, keeps the driver's own text.
    if (missing.name or "").split(".")[0] != "psycopg":
        raise
    raise MissingExtra("postgres", "A Postgres store") from None

from keel.store.catalog import WRITE_LOCK_NS, Changes, migrate_conn, schema_lock_key
from keel.store.dialect import adapt_sql, redact_dsn
from keel.store.names import quote_ident
from keel.store.patience import (
    STORE_WAIT_ENV,
    CallersTransaction,
    Patience,
    WriteLost,
    opening_waits,
    opens_wait,
    rerun,
)
from keel.store.renewal import lock_busy, lock_deadline
from keel.store.types import Params, Row

logger = logging.getLogger(__name__)

# The write lock's first key. Its second is ``schema_lock_key(schema)``: the statements assume
# a single writer per store, and two stores in one database (two schemas) do not wait for
# each other.
_WRITE_LOCK_NS = WRITE_LOCK_NS
_CONNECT_ATTEMPTS = 3
# Seconds one attempt to connect may take. The driver takes any time under two as two.
_CONNECT_SECONDS = 5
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
# The store URLs this process has opened a session with (``keel.store.patience.opens_wait``).
_REACHED: set[str] = set()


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
    """``seconds`` as a Postgres timeout, which is at most 2**31 - 1 ms (24.8 days)."""

    return f"{min(math.ceil(seconds * 1000), 2**31 - 1)}ms"


def _time_left() -> float | None:
    """The seconds a lease renewal leaves for a lock, or None outside one."""

    deadline = lock_deadline()
    # A millisecond still asks once: a lock that is free is taken.
    return None if deadline is None else max(deadline - time.monotonic(), 0.001)


def _catalog_busy(waited: float) -> "PgLockBusy":
    return PgLockBusy(
        f"the store could not be opened: its catalog lock was not free after {waited:g} seconds. "
        "A migration (keel migrate) may be running, another process stopped while it opened this "
        f"store. Nothing was written; try again, or wait longer with {_SCHEMA_LOCK_WAIT_ENV}."
    )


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


def _command(statement: str) -> str:
    """The statement in one line and capitals, ``BEGIN IMMEDIATE`` as ``BEGIN``."""

    command = " ".join(statement.strip().rstrip(";").split()).upper()
    return "BEGIN" if command == "BEGIN IMMEDIATE" else command


# The seconds ``look`` waits for a table, such as one another session alters.
_LOOK_TABLE_WAIT = 0.2

# The driver waits this long at least for a host, whatever ``connect_timeout`` asks for.
_DRIVER_SHORTEST = 2.0


def _answers(params: dict[str, Any], seconds: float) -> None:
    """Raise unless one of the URL's hosts takes a TCP connection within ``seconds``.

    A host that does not answer would be waited for until the driver's own shortest wait is
    over, past the bound of the wait this attempt is part of. With a list of hosts each gets
    an even share of the time; when a later one answers, the driver still waits its shortest
    for each silent host before it. A socket path is left to the driver, and so is a URL
    whose address a service or ``PGHOSTADDR`` can give: the URL does not say where it dials.
    """

    env = os.environ.get
    if (
        params.get("service")
        or env("PGSERVICE")
        or (env("PGHOSTADDR") and not params.get("hostaddr"))
    ):
        return
    host = str(params.get("hostaddr") or params.get("host") or os.environ.get("PGHOST", ""))
    port = str(params.get("port") or os.environ.get("PGPORT") or "5432")
    hosts, ports = host.split(","), port.split(",")
    if len(ports) == 1:
        ports = ports * len(hosts)
    if (
        len(ports) != len(hosts)
        or not all(name and not name.startswith(("/", "@")) for name in hosts)
        or not all(number.isdecimal() for number in ports)
    ):
        return
    until = time.monotonic() + max(seconds, 0.05)
    said: OSError | None = None
    for at, (name, number) in enumerate(zip(hosts, ports, strict=True)):
        share = (until - time.monotonic()) / (len(hosts) - at)
        try:
            socket.create_connection((name, int(number)), timeout=max(share, 0.05)).close()
            return
        except OSError as err:
            said = err
    raise psycopg.OperationalError(
        f"connection failed: {host} port {port} did not answer in the time left: {said}"
    ) from said


def _auth_failed(err: BaseException) -> bool:
    """A bad password is not a transient connection error."""

    if getattr(err, "sqlstate", None) == "28P01":
        return True
    return "password authentication failed" in str(err).lower()


def connection_lost(err: BaseException) -> bool:
    """True when the session is gone and a new one can be opened.

    That is SQLSTATE class 08, the admin-shutdown codes, a session the server ended for an
    idle transaction or idle session (``25P03``, ``57P05``), and an ``OperationalError`` or
    ``InterfaceError`` with no SQLSTATE (a client-side connection or protocol failure).
    ``statement_timeout`` raises ``QueryCanceled`` (``57014``) and ``lock_timeout``
    ``LockNotAvailable`` (``55P03``); neither is a lost connection.
    """

    sqlstate = getattr(err, "sqlstate", None)
    if isinstance(err, StoreUnavailable):
        # Keel's own answer about the store, given once its waiting is over.
        return False
    if isinstance(err, psycopg.Error) and sqlstate in _SESSION_ENDED:
        return True
    if not isinstance(err, (psycopg.OperationalError, psycopg.InterfaceError)):
        return False
    if not sqlstate:
        return True
    text = str(sqlstate)
    return text.startswith("08") or text in {"57P01", "57P02", "57P03"}


def _refused(err: BaseException) -> bool:
    """True when no session could be opened, for a reason that may pass."""

    return connection_lost(err) and not _auth_failed(err)


def _away(err: BaseException) -> bool:
    """True when a lost transaction may still be finished: the server is not back yet, or the
    session that was lost still holds the write lock there."""

    return connection_lost(err) or lock_busy(err)


def _catalog_cut(err: BaseException) -> bool:
    """True when a store's opening was cut off, also inside its catalog transaction."""

    cause = err.__cause__ if isinstance(err, PgUnavailable) else err
    return cause is not None and connection_lost(cause)


class PgUnavailable(StoreUnavailable, psycopg.OperationalError):
    """``StoreUnavailable`` for a Postgres server that stayed out of reach: also the driver's
    error, so code that caught ``psycopg.OperationalError`` still does."""

    def __init__(
        self, store: str, waited: float, cause: BaseException, *, committing: bool = False
    ) -> None:
        self.store = store
        self.waited = waited
        said = " ".join(str(cause).split()) or type(cause).__name__
        if committing and lock_busy(cause):
            # That error's own words are about a write that was never begun.
            said = "another session held its write lock"
        stored = (
            "It was lost while a write was being stored, and whether that write landed is not known"
            if committing
            else "Nothing more was stored"
        )
        super().__init__(
            f"store {store} could not be reached for {waited:.0f} seconds ({said}). "
            f"{stored}. When the database is back, start the run again: a "
            "step that ran without storing its result has no outcome on record, and is run "
            "again after its tool's reconcile, when it has one. "
            f"{STORE_WAIT_ENV} sets how long Keel waits."
        )


class PgLockBusy(StoreUnavailable, psycopg.errors.LockNotAvailable):
    """``StoreUnavailable`` for a lock another session held past the wait: also the driver's
    ``LockNotAvailable``, with its SQLSTATE. Nothing of the transaction was written."""


class PgWriteLost(WriteLost, psycopg.OperationalError):
    """``WriteLost`` on Postgres: also the driver's error, as ``PgUnavailable`` is."""

    def __init__(self, store: str) -> None:
        self.lost_at = time.monotonic()
        super().__init__(
            f"store {store}: the connection was lost inside a transaction, and nothing of it was "
            "stored. Start the run again, or the transaction, if it is your own."
        )


class PgNotCommitted(WriteLost, psycopg.OperationalError):
    """``WriteLost`` for a ``COMMIT`` that Postgres answered with ``ROLLBACK``: a statement of
    the transaction had failed that this connection did not send, so nothing undid it."""

    def __init__(self, store: str, answer: str | None) -> None:
        self.lost_at = time.monotonic()
        super().__init__(
            f"store {store}: Postgres answered COMMIT with {answer or 'nothing'}, and nothing of "
            "the transaction was stored. A statement in it had failed, such as one that another "
            "store or thread sent on the same connection. Start the run again, or the "
            "transaction, if it is your own."
        )


class PgOutcomeUnknown(StoreUnavailable, psycopg.OperationalError):
    """``StoreUnavailable`` for a lost ``COMMIT`` no server can answer for: also the driver's
    error, as ``PgUnavailable`` is."""

    def __init__(self, store: str) -> None:
        super().__init__(
            f"store {store}: the connection was lost while a write was being stored, and the "
            "server that answers now cannot be shown to be the one it was sent to, as after a "
            "failover or a crash. Whether the write landed is not known. Start the run again: it "
            "goes on from what this server holds."
        )


# Shown, stored and matched by the name every caller knows.
for _shown in (PgUnavailable, PgLockBusy, PgWriteLost, PgNotCommitted, PgOutcomeUnknown):
    _shown.__name__ = _shown.__qualname__ = "StoreUnavailable"
del _shown

# The system a session is on, its timeline, which a promoted standby begins anew, and when its
# statistics were reset, which crash recovery does. A crash takes back the ids of transactions
# that never reached the disk and gives them out again, on the same timeline. Any role may read
# all three; a server that is in recovery, or that is not quite Postgres, may refuse.
_SERVER = (
    "SELECT system_identifier::text, left(pg_walfile_name(pg_current_wal_lsn()), 8), "
    "(SELECT extract(epoch FROM stats_reset)::text FROM pg_stat_bgwriter) "
    "FROM pg_control_system()"
)

# Which database a session is on, whatever its URL calls it. A promoted standby says the same.
_HOME = (
    "SELECT system_identifier::text, "
    "(SELECT oid::text FROM pg_database WHERE datname = current_database()) "
    "FROM pg_control_system()"
)


def _answer(raw: psycopg.Connection[Any], question: str) -> tuple[str, ...]:
    """What the server says to ``_SERVER`` or ``_HOME``, or nothing when it does not say."""

    try:
        shown = raw.execute(question).fetchone()
    except psycopg.Error as err:
        if connection_lost(err):
            raise
        return ()
    return () if shown is None else tuple(shown)


_CALLERS = (
    "the connection you gave Keel is in a transaction of yours. Keel's own COMMIT would store your "
    "rows with it, so Keel wrote nothing. End your transaction first, or give Keel a connection "
    "of its own."
)
_NESTED = (
    "Keel is already writing on the connection you gave it, in this thread: this write is inside "
    "another store's or ledger's transaction, and its COMMIT would store half of that one. "
    "Nothing of it was written. End the other transaction first, or give each a connection of "
    "its own."
)


class _Turn:
    """Whose transaction is open on one handed connection.

    A run given ``connection=`` has a store and a spend ledger on it, and a caller may share it
    between stores in several threads. Without turns the ``COMMIT`` of one would end the other's
    transaction, and neither could be told from the caller's.

    The caller's is seen by the session's status, just before Keel's ``BEGIN``. Another thread
    of theirs can begin one in between, which nothing here sees. So whatever Keel writes while
    the caller's code runs goes over a connection of its own (``open_beside``).
    """

    def __init__(self, session: object) -> None:
        # Held so that its id is given to no other session while this turn is known by it.
        self._session = session
        self._lock = threading.RLock()
        self._depth = 0

    def take(self, raw: psycopg.Connection[Any], wait: float) -> None:
        """Wait for Keel's other transactions on ``raw``, and refuse the caller's."""

        if not self._lock.acquire(timeout=wait if 0 < wait < threading.TIMEOUT_MAX else -1):
            raise PgLockBusy(
                f"the connection you gave Keel was not free after {wait:g} seconds: another "
                "thread of Keel's was writing on it that long. Nothing was written; try again."
            )
        try:
            if self._depth:
                # The lock lets its own thread in again, and one PgConnection takes one turn.
                raise RuntimeError(_NESTED)
            # While another thread's statement runs the session reads ACTIVE, in a transaction or
            # not, so this waits for its end, as the BEGIN would. A lost session reads UNKNOWN.
            with raw.lock:
                status = raw.info.transaction_status
            if status in _IN_TRANSACTION:
                raise CallersTransaction(_CALLERS)
        except BaseException:
            self._lock.release()
            raise
        self._depth = 1

    def give_back(self) -> None:
        self._depth = 0
        self._lock.release()

    @contextmanager
    def alone(self) -> Iterator[None]:
        """No turn of another thread begins in the block. One of this thread may be open."""

        with self._lock:
            yield


_IN_TRANSACTION = (psycopg.pq.TransactionStatus.INTRANS, psycopg.pq.TransactionStatus.INERROR)
# By the id of the driver's own session, which every proxy of a connection answers with. The
# connection object itself may have no hash, or allow no weak reference.
_TURNS: weakref.WeakValueDictionary[int, _Turn] = weakref.WeakValueDictionary()
_turns_lock = threading.Lock()


def _turn_of(raw: psycopg.Connection[Any]) -> _Turn:
    session = getattr(raw, "pgconn", raw)
    with _turns_lock:
        turn = _TURNS.get(id(session))
        if turn is None:
            turn = _TURNS[id(session)] = _Turn(session)
        return turn


class PgConnection:
    """One Postgres session whose ``execute`` takes SQLite-shaped statements.

    A write outside a transaction runs in a transaction of its own that takes the
    ``BEGIN IMMEDIATE`` advisory lock, so the lock ends with that transaction however the
    session ends. Inside a transaction, a failed statement rolls back to a savepoint, so the
    transaction stays open as SQLite leaves it.

    A lost connection is replaced, for up to ``KEEL_STORE_WAIT_SECONDS`` while the server
    cannot be reached, and then ``StoreUnavailable`` is raised. A statement sent outside a
    transaction, and a ``BEGIN``, is sent again. Inside a transaction:

    - a lost ``COMMIT`` is asked about on the new session (``txid_status``), once the write lock
      shows that the old transaction has ended. One that landed is done. An answer counts only
      from the server the transaction began on, by its system id and timeline, and only if it
      did not crash meanwhile (``_SERVER``): a promoted standby and a server that recovered from
      a crash give the same ids to other transactions. Else ``PgOutcomeUnknown`` is raised.
    - a transaction that did not land raises ``PgWriteLost``, and so does every statement after
      it until its ``ROLLBACK``: none may be stored without the ones before it. Nothing is sent
      again here; ``rerun`` runs Keel's own writes again from their start.

    A server that refuses writes right after a lost connection is a standby that is not promoted
    yet, and is waited for as one that is away. Met without a loss, its error is raised.

    A transaction the server ended for sitting idle is a lost connection too. A borrowed session
    with no factory cannot be replaced, so it raises.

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
        # A caller's own connect may not go to the URL's host at all.
        self._dials_url = connect is None
        self._retry_sleep = retry_sleep
        self._owned = owned
        self._factory = factory
        self._borrowed: psycopg.Connection[Any] | None = None
        self._saved: tuple[bool, str, str] | None = None
        # Shared by every store and ledger on one handed connection, and whether this holds it.
        self._turn: _Turn | None = None
        self._in_turn = False
        # Whether the caller's code turned autocommit off on it, and Keel on for its own write.
        self._turned_on = False
        # Set by ``shut``: a session lost from then on is not replaced.
        self._shut = False
        # The database of a handed connection (``_HOME``), and what ``tell`` has said of the
        # connection beside it.
        self._home: tuple[str, ...] = ()
        self._told: set[str] = set()
        if idle_seconds is None:
            idle_seconds = _env_seconds(_IDLE_ENV, IDLE_TRANSACTION_SECONDS)
        if lock_wait_seconds is None:
            lock_wait_seconds = _env_seconds(_LOCK_WAIT_ENV, LOCK_WAIT_SECONDS)
        self._idle = _ms(idle_seconds)
        self._lock_wait_seconds = lock_wait_seconds
        self._schema_wait_seconds = _env_seconds(_SCHEMA_LOCK_WAIT_ENV, SCHEMA_LOCK_WAIT_SECONDS)
        self._patience = Patience()
        self.schema = schema
        # What the catalog step of ``open_postgres`` changed, for ``keel migrate`` to print.
        self.catalog_changes = Changes()
        if raw is None:
            if opening_waits() and dsn in _REACHED:
                self._conn = self._patience.retry(self._open_conn, _refused, self._gone)
            else:
                self._conn = self._open_conn()
            _REACHED.add(dsn)
        else:
            self._adopt(raw)
        self._open = False
        # The open transaction's id on the server, or None for a catalog transaction.
        self._xid: str | None = None
        # One write that is a transaction of its own; it needs no savepoint.
        self._single = False
        # True while nothing ran in the open transaction since its savepoint was set.
        self._marked = False
        # Why the open transaction can only be rolled back, once its connection was lost.
        self._lost: StoreUnavailable | None = None
        # True from a session opened after a loss until a transaction begins on it.
        self._recovering = False
        # What ``_SERVER`` answered on this session: None until its first write, and empty
        # when the server does not say.
        self._server: tuple[str, ...] | None = None
        if not defer_search_path:
            self._apply_search_path()

    def _open_conn(self) -> psycopg.Connection[Any]:
        """A new session, in three attempts; in one inside a bounded wait
        (``keel.store.renewal``), which asks again itself and gives each host of the URL a
        share of the time it has left. With less left than the driver's shortest wait, the
        host is first asked whether it answers at all (``_answers``)."""

        delay = self._retry_sleep
        attempts, timeout = _CONNECT_ATTEMPTS, _CONNECT_SECONDS
        until = lock_deadline()
        if until is not None:
            params = conninfo_to_dict(self._dsn)
            hosts = str(params.get("host") or "").count(",") + 1
            left = (until - time.monotonic()) / hosts
            attempts, timeout = 1, max(1, min(timeout, int(left)))
            if left < _DRIVER_SHORTEST and self._dials_url:
                _answers(params, left)
        for attempt in range(1, attempts + 1):
            try:
                return self._connect(
                    with_dead_peer(self._dsn), autocommit=True, connect_timeout=timeout
                )
            except psycopg.OperationalError as err:
                if _auth_failed(err) or attempt == attempts:
                    raise
            _pause(delay)
            delay *= 2
        raise AssertionError("unreachable")

    def _adopt(self, raw: psycopg.Connection[Any]) -> None:
        """Use a caller's session without dropping a transaction they started."""

        turn = _turn_of(raw)
        turn.take(raw, self._lock_wait_seconds)
        try:
            self._look_at(raw)
        finally:
            turn.give_back()
        self._turn = turn

    def _look_at(self, raw: psycopg.Connection[Any]) -> None:
        """Note the settings ``close`` puts back, and turn autocommit on."""

        shown = raw.execute("SHOW search_path").fetchone()
        idle = raw.execute("SHOW idle_in_transaction_session_timeout").fetchone()
        self._home = _answer(raw, _HOME)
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
            self._take_turn(self._borrowed, self._lock_wait_seconds)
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
            # The caller's own transaction too: it stays as it is, and so does the session.
            logger.warning("could not restore a borrowed postgres session", exc_info=True)
        finally:
            self._end_turn()

    @property
    def handed(self) -> bool:
        """Whether this is on a connection the caller gave, or was until that one was lost."""

        return self._borrowed is not None

    def require_free(self) -> None:
        """Raise ``CallersTransaction`` when the caller left a transaction open on their
        connection."""

        self._take_turn(self._conn, self._lock_wait_seconds)
        self._end_turn()

    def _take_turn(self, raw: psycopg.Connection[Any], wait: float) -> None:
        if self._turn is not None and not self._in_turn:
            self._turn.take(raw, wait)
            self._in_turn = True

    def _end_turn(self) -> None:
        if self._turn is not None and self._in_turn:
            self._autocommit_back()
            self._in_turn = False
            self._turn.give_back()

    def _autocommit_on(self) -> None:
        """Turn autocommit on when the caller's code turned it off on their connection.

        With it off the driver opens a transaction for any statement, also one of Keel's own,
        and Keel's next write would take that transaction for the caller's.
        ``_autocommit_back`` turns it off again: their next step may count on it to undo.
        """

        raw = self._conn
        idle = psycopg.pq.TransactionStatus.IDLE
        if raw is self._borrowed and not raw.autocommit and raw.info.transaction_status == idle:
            raw.autocommit = True
            self._turned_on = True

    def _autocommit_back(self) -> None:
        if not self._turned_on:
            return
        self._turned_on = False
        try:
            self._conn.autocommit = False
        except psycopg.Error:
            logger.debug("autocommit of a lost session is not put back", exc_info=True)

    def _alone(self, statement: str, params: Params = (), **options: Any) -> psycopg.Cursor[Any]:
        """Send one statement outside a transaction, and leave none open."""

        if self._turn is None or self._conn is not self._borrowed or self._conn.autocommit:
            return self._conn.execute(statement, params, **options)
        with self._turn.alone():
            self._autocommit_on()
            try:
                return self._conn.execute(statement, params, **options)
            finally:
                self._autocommit_back()

    def tell(self, what: str, message: str, *args: object) -> None:
        """Log a warning about the connection beside this one, once for each ``what``."""

        if what not in self._told:
            self._told.add(what)
            logger.warning(message, *args)

    def _reconnect(self) -> None:
        """Replace a session this store owns. A borrowed session stays the caller's."""

        self._open, self._server, self._recovering = False, None, True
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

    def set_up(self, migrate: str, clock: Callable[[], datetime] | None = None) -> None:
        """Point the session at the schema and apply or check the catalog, as ``open_postgres``
        says. A connection lost meanwhile starts it over, but not for ``create``: ``keel
        migrate`` prints what it changed, so it says that it was cut off."""

        def attempt() -> None:
            self._apply_search_path()
            if migrate != "off":
                self.catalog_changes = migrate_conn(
                    self, mode=migrate, postgres=True, schema=self.schema, clock=clock
                )

        def again() -> None:
            self._lost = None
            self._reconnect()
            attempt()

        try:
            attempt()
        except Exception as err:
            if not _catalog_cut(err) or migrate == "create" or not self._reopens():
                raise
            self._patience.retry(again, _catalog_cut, self._gone, _pause)

    def reopen(self) -> None:
        """Open a session of this process's own in a forked child, keeping the copied one.

        Closing the copy would end the parent's session, and psycopg does not close a
        connection finalized in another process. Only a session this object opened itself is
        opened again; ``Store`` asks for nothing else.
        """

        from keel.store.forks import keep_copied

        keep_copied(self._conn)
        self._open, self._lost, self._server = False, None, None
        self._conn = self._open_conn()
        self._apply_search_path()

    def shut(self) -> None:
        """Close for good: a renewal still on its way gets an error, and no new session."""

        self._shut = True
        self.close()

    def close(self) -> None:
        self._restore()
        if self._conn is not self._borrowed:
            try:
                self._conn.close()
            except Exception:
                pass

    def execute(self, statement: str, params: Params = ()) -> PgCursor:
        if self._lost is not None:
            lost = self._lost
            if _command(statement) != "ROLLBACK":
                raise lost
            self._lost = None
            return PgCursor.empty()
        try:
            return self._dispatch(statement, params)
        except Exception as err:
            if self._shut or not (connection_lost(err) or self._standby(err)):
                raise
            return self._after_loss(err, statement, params)

    def _standby(self, err: BaseException) -> bool:
        """True when a session opened after a loss is on a server that takes no writes yet."""

        return self._recovering and getattr(err, "sqlstate", None) == "25006"

    def _after_loss(self, err: Exception, statement: str, params: Params) -> PgCursor:
        """Answer ``statement`` on a new session, or raise what became of its transaction."""

        opened, self._open = self._open, False
        xid, server = self._xid, self._server
        committing = opened and xid is not None and _command(statement) == "COMMIT"
        # The session may live on at the server, inside its transaction, which must not commit.
        if self._conn is self._borrowed:
            self._rollback_quietly()
        else:
            self._conn.close()
        self._end_turn()
        if opened and _command(statement) == "ROLLBACK":
            return PgCursor.empty()

        def again() -> PgCursor:
            self._reconnect()
            if committing:
                return self._landed(xid, server)
            return self._dispatch(statement, params)

        gone = partial(self._gone, committing=committing)
        began = time.monotonic()

        try:
            if not self._reopens() or (opened and xid is None):
                raise gone(err, 0.0) from err
            if opened and not committing:
                raise PgWriteLost(redact_dsn(self._dsn)) from err
            # It waits on a running event loop too, as it does for a lock: the caller may hold
            # the reply of a call that was paid for, and an error here would lose it.
            return self._patience.retry(
                again, lambda err: _away(err) or self._standby(err), gone, time.sleep
            )
        except StoreUnavailable as raised:
            self._open, told = False, raised
            if committing and lock_busy(raised):
                # Within a bound the lock's own error comes back, and says nothing was written.
                told = gone(raised, time.monotonic() - began)
            self._lost = told if opened else None
            if told is raised:
                raise
            raise told from raised

    def _landed(self, xid: str | None, server: tuple[str, ...] | None) -> PgCursor:
        """Return once this new session says that the transaction ``xid`` was committed."""

        # The write lock is ours, so the old transaction has ended one way or the other.
        self._begin_locked()
        try:
            if not server or server != self._server:
                raise PgOutcomeUnknown(redact_dsn(self._dsn))
            shown = self._conn.execute("SELECT txid_status(%s::bigint)", (xid,)).fetchone()
        finally:
            self._rollback_quietly()
        status = None if shown is None else shown[0]
        if status == "aborted":
            raise PgWriteLost(redact_dsn(self._dsn))
        if status != "committed":
            raise psycopg.OperationalError(f"a lost commit reads {status}")
        return PgCursor.empty()

    def _reopens(self) -> bool:
        """False for a caller's own session with no factory to open the next one."""

        return self._borrowed is None or self._factory is not None

    def _gone(
        self, err: BaseException, waited: float, *, committing: bool = False
    ) -> StoreUnavailable:
        return PgUnavailable(redact_dsn(self._dsn), waited, err, committing=committing)

    def _begin_locked(self, schema_lock: tuple[int, int] | None = None) -> str | None:
        """Open a transaction that holds the write lock, or raise with none left open.

        Returns the transaction's id, by which a lost ``COMMIT`` is asked about, or None with
        ``schema_lock``: opening a store mostly reads, and an id would be used up each time.

        The wait for the lock is ``lock_wait_seconds``, or, inside a lease renewal, the time
        ``keel.store.renewal`` leaves it. With ``schema_lock`` the transaction takes that lock
        first, and the wait for both is the schema lock wait, or the renewal's time when that
        is shorter.
        """

        write_ns, write_key = write_lock_args(self.schema)
        locks = f"SELECT pg_advisory_xact_lock({write_ns}, {write_key})"
        if schema_lock is not None:
            namespace, key = schema_lock
            locks = f"SELECT pg_advisory_xact_lock({int(namespace)}, {int(key)}); {locks}"
            wait = self._schema_lock_wait()
        else:
            left = _time_left()
            wait = self._lock_wait_seconds if left is None else left
        self._take_turn(self._conn, wait)
        try:
            self._autocommit_on()
            if schema_lock is None and self._server is None:
                self._server = self._ask_server()
            # One round trip: the wait is bounded for the locks only, not the statements after.
            opened = self._conn.execute(
                "BEGIN ISOLATION LEVEL READ COMMITTED; "
                f"SET LOCAL lock_timeout = '{_ms(wait)}'; {locks}; "
                "SET LOCAL lock_timeout TO DEFAULT; SAVEPOINT keel_stmt"
                + ("" if schema_lock is not None else "; SELECT txid_current()::text")
            )
            self._marked = True
            if schema_lock is not None:
                return None
            while opened.nextset():
                pass
            shown = opened.fetchone()
            assert shown is not None
            return str(shown[0])
        except psycopg.errors.LockNotAvailable as err:
            self._rollback_quietly()
            if schema_lock is not None:
                raise _catalog_busy(wait) from err
            raise PgLockBusy(
                f"the store's write lock was not free after {wait:g} "
                "seconds: another session held it that long. Nothing was written; try again."
            ) from err
        except BaseException:
            self._rollback_quietly()
            raise

    def _schema_lock_wait(self) -> float:
        """The seconds one wait for the schema lock may take. Zero is no limit."""

        wait, left = self._schema_wait_seconds, _time_left()
        if left is None:
            return wait
        return left if wait <= 0 else min(wait, left)

    def _ask_server(self) -> tuple[str, ...]:
        return _answer(self._conn, _SERVER)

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
            if not connection_lost(err):
                raise
            self._reconnect()
            self._begin_locked(schema_lock)
        self._xid, self._single, self._open = None, False, True

    def look(self, schema_lock: tuple[int, int], statement: str) -> list[Row]:
        """The rows of one read made while no upgrade runs, in one round trip.

        It waits for its share of ``schema_lock`` as long as ``begin_catalog`` waits for the
        lock, and past that raises the same error. It must wait: if it went to the locked check
        when it found another one there, that check would send the next opens there too, and
        opens that overlap would never look again.

        No rows when the database gives another error, or when a table the read needs stays
        locked for ``_LOOK_TABLE_WAIT``: the caller then asks under the locks. A lost connection is
        such an error too, and ``begin_catalog`` replaces it.

        The share of the lock is taken in a statement before the read, and each statement of a
        READ COMMITTED transaction sees what was committed when it began. So the read sees the
        upgrade that held the lock last, which a single statement, or a stricter isolation level
        the database has as its default, would not. Transaction, lock and timeouts end with the
        message.
        """

        if self._open:
            raise RuntimeError("transaction already open")
        args = f"{int(schema_lock[0])}, {int(schema_lock[1])}"
        wait, began = self._schema_lock_wait(), time.monotonic()
        table_wait = min(wait, _LOOK_TABLE_WAIT) if wait > 0 else _LOOK_TABLE_WAIT
        # Its COMMIT would end a transaction that another thread has open on a handed connection.
        self._take_turn(self._conn, wait)
        try:
            found = self._conn.execute(
                "BEGIN ISOLATION LEVEL READ COMMITTED READ ONLY; "
                f"SET LOCAL lock_timeout = '{_ms(wait)}'; "
                f"SELECT pg_advisory_xact_lock_shared({args}); "
                f"SET LOCAL lock_timeout = '{_ms(table_wait)}'; "
                f"{statement}; COMMIT",
                prepare=False,
            )
        except BaseException as err:
            self._rollback_quietly()
            if not isinstance(err, psycopg.Error):
                raise
            # A wait for a table ends with the same error, so the lock is asked once more.
            timed_out = isinstance(err, psycopg.errors.LockNotAvailable)
            if timed_out and 0 < wait <= time.monotonic() - began and not self._shares(args):
                raise _catalog_busy(wait) from err
            return []
        self._end_turn()
        for _skipped in range(4):
            found.nextset()
        return PgCursor(found, None).fetchall()

    def _shares(self, args: str) -> bool:
        """False when another session holds the advisory lock ``args`` alone at this moment."""

        try:
            shown = self._alone(
                f"SELECT pg_try_advisory_xact_lock_shared({args})", prepare=False
            ).fetchone()
        except psycopg.Error:
            return True
        return shown is None or bool(shown[0])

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
        finally:
            self._end_turn()

    def _dispatch(self, statement: str, params: Params = ()) -> PgCursor:
        text = statement.strip().rstrip(";")
        command = _command(statement)
        if command == "BEGIN":
            if self._open:
                raise RuntimeError("transaction already open")
            self._xid, self._single, self._open = self._begin_locked(), False, True
            self._recovering = False
            return PgCursor.empty()
        if command in {"COMMIT", "ROLLBACK"}:
            if self._open:
                try:
                    ended = self._conn.execute(command)
                except BaseException as err:
                    # A Ctrl-C here must not leave the transaction open, and the turn taken: no
                    # statement of Keel's comes after a ROLLBACK to end them.
                    if command == "ROLLBACK" and not connection_lost(err):
                        self._open = False
                        self._rollback_quietly()
                    raise
                self._open = False
                self._end_turn()
                if command == "COMMIT" and ended.statusmessage != "COMMIT":
                    self._lost = PgNotCommitted(redact_dsn(self._dsn), ended.statusmessage)
                    raise self._lost
            return PgCursor.empty()
        if command.startswith(("SAVEPOINT ", "RELEASE ", "ROLLBACK TO ")):
            # Each statement runs in a savepoint of Keel's own, whose release would end one the
            # caller opened, so rolling back to it later would fail.
            raise ValueError(
                f"{command.split()[0]} does not work in a Keel transaction on Postgres. A "
                "statement that fails there is undone on its own already: catch its error and "
                "go on, or let it end the transaction."
            )
        if _is_write(text) and not self._open:
            return self._write(text, params)
        return self._run(text, params)

    @rerun
    def _write(self, text: str, params: Params) -> PgCursor:
        """One write in a transaction of its own."""

        self.execute("BEGIN")
        self._single = True
        try:
            cursor = self.execute(text, params)
            self.execute("COMMIT")
        except BaseException:
            self.execute("ROLLBACK")
            raise
        return cursor

    def _run(self, text: str, params: Params) -> PgCursor:
        adapted, identity = adapt_sql(text)
        if not self._open:
            return PgCursor(self._alone(adapted, params), identity)
        if self._single:
            return PgCursor(self._conn.execute(adapted, params), identity)
        if not self._marked:
            self._conn.execute("RELEASE SAVEPOINT keel_stmt; SAVEPOINT keel_stmt")
        self._marked = False
        try:
            return PgCursor(self._conn.execute(adapted, params), identity)
        except Exception as err:
            if not connection_lost(err):
                self._conn.execute("ROLLBACK TO SAVEPOINT keel_stmt")
                self._marked = True
            raise


def open_beside(handed: PgConnection, dsn: str) -> PgConnection:
    """A connection of Keel's own to the store that ``handed`` is on, by the store's URL.

    Keel writes on it while the caller's code runs, as a lease renewal does: that code may be
    inside a transaction on the connection it gave Keel, or begin one at any moment, and no look
    at the session is quick enough to tell. There is no way back to the caller's connection:
    when this one cannot be opened, or reaches another database, it raises, and a warning says
    once what that means. A server that does not say which database it is gets a warning too.

    A server that is away is waited for (``opens_wait``), in a renewal no longer than the lease
    it writes leaves it.
    """

    try:
        with opens_wait():
            own = open_postgres(dsn, migrate="off", schema=handed.schema)
        try:
            home = _answer(own._conn, _HOME)
            if not (handed._home and home):
                handed.tell(
                    "unchecked",
                    "Keel renews leases over a connection of its own to %s while your code runs, "
                    "and could not check that this is the database of the connection you gave it: "
                    "a role there may not call pg_control_system(). If it is another database, a "
                    "step that takes longer than its lease may be started again elsewhere. Check "
                    "the store's URL, or grant EXECUTE on that function.",
                    redact_dsn(dsn),
                )
            elif home != handed._home:
                raise StoreUnavailable("it is another database than the connection you gave Keel")
        except BaseException:
            own.close()
            raise
    except Exception as err:
        handed.tell(
            "not opened",
            "Keel could not open a connection of its own to %s (%s). It renews leases over "
            "one while your code runs, never over the connection you gave it, so a step that "
            "takes longer than its lease may be started again elsewhere. Correct the store's "
            "URL, or set a longer lease_seconds.",
            redact_dsn(dsn),
            " ".join(str(err).split()) or type(err).__name__,
        )
        raise
    return own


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
        opened.set_up(migrate, clock)
    except Exception:
        if not isinstance(connection, PgConnection):
            opened.close()
        raise
    return opened
