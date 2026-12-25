"""Idempotency: doing the same effect twice is a no-op.

Two patterns cover two crash windows. ``once`` is for work that fits in one transaction: the
work's rows and the "key done" row commit together, so a crash leaves nothing and a retry
returns the stored result.

``claim`` / ``finish`` is for work that calls outside the transaction, such as a ticket API.
The lease is short on purpose: a lease that never expires can wedge a webhook for the whole
dedupe window after a crash, while one that expires turns that into a bounded duplicate the
external idempotency key (the same stable key) collapses. ``finish`` needs the fencing token
from ``claim``, so a holder whose lease was taken over cannot write the result.

Keys come from what the effect is (``run_id:commit``), never the clock or a fresh random value.
"""

import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, NoReturn

from keel.errors import KeelError
from keel.store.db import Store
from keel.store.patience import rerun
from keel.store.renewal import next_renewal, renew_within
from keel.store.types import Conn, Row


class LeaseHeld(KeelError, RuntimeError):
    """Another holder still owns this key."""

    retryable = True


class StaleToken(KeelError, RuntimeError):
    """This fencing token is no longer the owner of the key."""

    retryable = True


@dataclass(frozen=True)
class OnceResult:
    """``replayed`` is true when a previous attempt already committed."""

    value: dict[str, Any]
    replayed: bool


@dataclass(frozen=True)
class WriteGuard:
    """A condition a write must meet, checked by the write's own statement.

    ``clause`` is SQL that is true while the write may go ahead, with ``params`` for its
    placeholders. A guarded insert or update carries it in its ``WHERE``, so the check costs
    no read of its own; when the write finds it false, ``refuse`` raises.
    """

    clause: str
    params: tuple[object, ...]
    refuse: Callable[[], NoReturn]

    def holds(self, conn: Conn) -> bool:
        return conn.execute("SELECT 1 WHERE " + self.clause, self.params).fetchone() is not None


@dataclass(frozen=True)
class Claim:
    """The outcome of trying to own a key.

    ``owner`` may do the external work, then ``finish`` with ``token``; ``completed`` carries
    the winner's ``result``; ``took_over`` means the previous lease had expired.
    """

    owner: bool
    completed: bool
    token: str
    result: Any = None
    took_over: bool = False
    fence: int = 0


class Idempotency:
    """Leased claims and transactional exactly-once helpers.

    ``guard`` is checked by each statement that would write a claim or a result; when it does
    not hold, nothing is written and ``guard.refuse`` raises. A completed key is read back
    without it.
    """

    def __init__(self, store: Store, guard: WriteGuard | None = None) -> None:
        self.store = store
        self._guard = guard

    def beside(self) -> "Idempotency":
        """The same claims for a thread of Keel's own (``Store.beside``)."""

        beside = self.store.beside()
        return self if beside is self.store else Idempotency(beside, self._guard)

    def renew_beside(self, key: str, token: str, lease: timedelta) -> bool:
        """``renew`` while the caller's code runs (``Store.beside``). A store there that has no
        such key raises: it says nothing of who holds the lease."""

        beside = self.beside()
        if beside.renew(key, token, lease):
            return True
        if beside is not self:
            found = "SELECT 1 FROM idempotency WHERE key = ?"
            if beside.store.fetchone(found, (key,)) is None:
                raise self.store.no_such_lease(f"step {key}")
        return False

    def _where(self) -> tuple[str, tuple[object, ...]]:
        if self._guard is None:
            return "", ()
        return " AND " + self._guard.clause, self._guard.params

    def _refuse_if_guarded(self, conn: Conn) -> None:
        """After a guarded write changed nothing, raise when the guard is why."""

        if self._guard is not None and not self._guard.holds(conn):
            self._guard.refuse()

    def _insert(self, conn: Conn, row: tuple[object, ...]) -> None:
        """Insert ``(key, token, status, result, lease_expires_at)``, or refuse under the guard."""

        insert = "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
        if self._guard is None:
            conn.execute(insert + "VALUES (?, ?, ?, ?, ?)", row)
            return
        cursor = conn.execute(
            insert + "SELECT ?, ?, ?, ?, ? WHERE " + self._guard.clause,
            (*row, *self._guard.params),
        )
        if cursor.rowcount != 1:
            self._guard.refuse()

    def once(
        self,
        key: str,
        fn: Callable[[Any], dict[str, Any]],
    ) -> OnceResult:
        """Run ``fn`` once per ``key`` and store its return value as JSON, in one transaction.

        ``fn`` gets the open connection and must write on it without committing or calling
        back into the store. It is called at most once: when the connection is lost before its
        rows are stored, ``StoreUnavailable`` is raised and nothing is.
        """

        with self.store.transaction() as conn:
            return self.once_in(conn, key, fn)

    @rerun
    def keep(self, key: str, value: dict[str, Any]) -> OnceResult:
        """``once`` for a value the caller has already, which a lost connection does not cost."""

        with self.store.transaction() as conn:
            return self.once_in(conn, key, lambda conn: value)

    def once_in(self, conn: Conn, key: str, fn: Callable[[Any], dict[str, Any]]) -> OnceResult:
        """``once`` in the transaction open on ``conn``."""

        row = conn.execute(
            "SELECT status, result FROM idempotency WHERE key = ?",
            (key,),
        ).fetchone()
        if row is not None and row["status"] == "completed":
            return OnceResult(value=json.loads(row["result"]), replayed=True)
        if row is not None and row["status"] == "in_progress":
            raise LeaseHeld(key)
        value = fn(conn)
        # A refusal raises inside the transaction, so what ``fn`` wrote rolls back with it.
        at = self.store.clock().isoformat()
        self._insert(conn, (key, "txn", "completed", json.dumps(value), at))
        return OnceResult(value=value, replayed=False)

    @rerun
    def completed(self, key: str) -> dict[str, Any] | None:
        """The stored result when ``key`` is already done, else None."""

        with self.store.transaction() as conn:
            row = conn.execute(COMPLETED, (key,)).fetchone()
        stored: dict[str, Any] | None = completed_result(row)
        return stored

    @rerun
    def claim(self, key: str, lease: timedelta) -> Claim:
        """Try to own ``key`` for ``lease``; an expired lease is taken over with a new token.

        A completed key returns its stored result, and a live lease returns a non-owner claim.
        """

        with self.store.transaction() as conn:
            # Read inside the transaction: a claim that waited for the write lock counts its
            # lease from when it got the lock, so it is not written already run out.
            now = self.store.clock()
            row = conn.execute(
                "SELECT token, status, result, lease_expires_at FROM idempotency WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                token = _token(1)
                self._insert(conn, (key, token, "in_progress", None, (now + lease).isoformat()))
                return Claim(owner=True, completed=False, token=token, fence=1)
            if row["status"] == "completed":
                return Claim(
                    owner=False,
                    completed=True,
                    token=row["token"],
                    result=json.loads(row["result"]) if row["result"] else None,
                )
            expires = datetime.fromisoformat(row["lease_expires_at"])
            if expires > now:
                return Claim(owner=False, completed=False, token="")
            fence = _fence_of(row["token"]) + 1
            token = _token(fence)
            where, params = self._where()
            cursor = conn.execute(
                "UPDATE idempotency SET token = ?, status = 'in_progress', "
                "lease_expires_at = ? WHERE key = ? AND token = ?" + where,
                (token, (now + lease).isoformat(), key, row["token"], *params),
            )
            if cursor.rowcount != 1:
                self._refuse_if_guarded(conn)
                return Claim(owner=False, completed=False, token="")
            return Claim(owner=True, completed=False, token=token, took_over=True, fence=fence)

    @rerun
    def renew(self, key: str, token: str, lease: timedelta) -> bool:
        """Extend the lease while ``token`` owns the in-progress row; after False, store nothing."""

        with self.store.transaction() as conn:
            expires = (self.store.clock() + lease).isoformat()
            cursor = conn.execute(
                "UPDATE idempotency SET lease_expires_at = ? "
                "WHERE key = ? AND token = ? AND status = 'in_progress'",
                (expires, key, token),
            )
            return cursor.rowcount == 1

    @rerun
    def finish(self, key: str, token: str, result: Any) -> None:
        """Record success. A token that lost the lease raises ``StaleToken``."""

        with self.store.transaction() as conn:
            where, params = self._where()
            cursor = conn.execute(
                "UPDATE idempotency SET status = 'completed', result = ? "
                "WHERE key = ? AND token = ? AND status = 'in_progress'" + where,
                (json.dumps(result), key, token, *params),
            )
            if cursor.rowcount != 1:
                self._refuse_if_guarded(conn)
                raise StaleToken(key)


# Reads a row for ``completed_result``.
COMPLETED = "SELECT status, result FROM idempotency WHERE key = ?"


# The stored JSON value, so ``Any``.
def completed_result(row: Row | None) -> Any:
    """What a finished call stored: the JSON result of a row read with ``COMPLETED``.

    None unless the row is completed and holds a result. Every replay of a finished step,
    tool call or model turn reads its row through here.
    """

    if row is None or row["status"] != "completed" or not row["result"]:
        return None
    return json.loads(row["result"])


def put_completed(
    conn: Conn, key: str, result: object, *, token: str, at: str, keep: bool = False
) -> bool:
    """Store ``result`` as JSON in the completed row for ``key``, inside ``conn``'s transaction.

    A new row gets ``token`` and ``at`` as its lease time. An existing row is overwritten
    unless ``keep`` is set and it is already completed, in which case the first result stands
    and this returns False.
    """

    row = conn.execute("SELECT status FROM idempotency WHERE key = ?", (key,)).fetchone()
    encoded = json.dumps(result)
    if row is None:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, ?, 'completed', ?, ?)",
            (key, token, encoded, at),
        )
    elif keep and row["status"] == "completed":
        return False
    else:
        conn.execute(
            "UPDATE idempotency SET status = 'completed', result = ? WHERE key = ?",
            (encoded, key),
        )
    return True


@contextmanager
def renewing(
    renew: Callable[[], bool],
    interval: float,
    *,
    name: str | None = None,
    lease: float | None = None,
) -> Iterator[threading.Event]:
    """Call ``renew`` every ``interval`` seconds on a daemon thread while the block runs.

    The yielded event is set once ``renew`` returns False or raises three times in a row. With
    ``lease``, the seconds each renewal extends the lease by, a renewal's wait for the store's
    write lock is bounded by that lease instead of ``KEEL_PG_LOCK_WAIT_SECONDS``, and a lock
    still busy is asked for again at once while the lease held has time left
    (``keel.store.renewal``). A zero ``interval`` starts no thread; leaving the block joins it
    for up to a second.
    """

    lost = threading.Event()
    stop = threading.Event()
    thread = None
    if interval > 0:
        thread = threading.Thread(
            target=renew_until,
            args=(stop, renew, lost, interval, lease),
            daemon=True,
            name=name,
        )
        thread.start()
    try:
        yield lost
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=1)


def renew_until(
    stop: threading.Event,
    renew: Callable[[], bool],
    lost: threading.Event,
    interval: float,
    lease: float | None = None,
) -> None:
    failures = 0
    # The claim was made just before the thread started, so its lease runs out by then.
    held_until = time.monotonic() + (lease or 0.0)
    wait = interval
    while not stop.wait(wait):
        wait = interval
        try:
            if lease is None:
                kept = renew()
            else:
                kept, written = renew_within(renew, lease, held_until)
        except Exception:
            failures += 1
            if failures >= 3:
                lost.set()
                return
            continue
        if not kept:
            lost.set()
            return
        failures = 0
        if lease is not None:
            held_until = written
            wait = next_renewal(held_until, interval)


def _token(fence: int = 0) -> str:
    # Minted where the step runs, never in Temporal workflow code, where replay would mint a
    # different token than history. The fence is the integer prefix, and ``finish`` matches
    # the whole token, so owner and fence are one predicate; a bare-hex token without a fence
    # still matches exactly.
    if fence:
        return f"{int(fence)}:{uuid.uuid4().hex}"
    return uuid.uuid4().hex


def _fence_of(token: str | None) -> int:
    if not token or ":" not in token:
        return 0
    head, _rest = token.split(":", 1)
    return int(head) if head.isdigit() else 0
