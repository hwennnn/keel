"""How long a lease renewal waits for the store's write lock.

A write waits ``KEEL_PG_LOCK_WAIT_SECONDS`` for the Postgres write lock and then gives up. For a
renewal that flat wait is wrong both ways: it can end while the lease still has time, and a
renewal that gave up does not try again until its next interval, by which time a peer queued
behind the same lock has taken the step over from a worker that was never unhealthy.

So a renewal waits as long as the lease it is about to write has time left, less a margin, and
one that finds the lock still busy asks again at once while the lease it holds has time left.
Waiters on a Postgres lock are served in the order they asked, so a renewal that asked before
its lease ran out is served before a peer that saw the lease run out. ``renew_within`` does
this; the Postgres connection reads the bound from ``lock_deadline`` when it takes the lock,
and a SQLite connection sets its busy timeout to it for each statement. SQLite does not serve
waiters in order, so there a renewal is only as safe as its lease is long next to the longest
write another connection makes.
"""

import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TypeVar

T = TypeVar("T")

# The share of the lease a renewal keeps in hand: one that gets the lock later than this leaves
# too little lease for the next renewal to land in time.
RENEW_MARGIN = 0.1
# Postgres's lock_not_available, which ``lock_timeout`` raises.
_LOCK_NOT_AVAILABLE = "55P03"

_deadline: ContextVar[float | None] = ContextVar("keel_renewal_lock_deadline", default=None)


@contextmanager
def lock_wait_until(deadline: float) -> Iterator[None]:
    """Bound the write-lock waits in this block by ``deadline``, a ``time.monotonic()`` value."""

    token = _deadline.set(deadline)
    try:
        yield
    finally:
        _deadline.reset(token)


def lock_deadline() -> float | None:
    """The bound ``lock_wait_until`` set for this thread, or None for the flat wait."""

    return _deadline.get()


def lock_busy(exc: BaseException) -> bool:
    """True when ``exc`` is a write lock that was still held when the wait ran out: Postgres's
    ``lock_timeout``, or SQLite's "database is locked" once its busy wait ends."""

    if getattr(exc, "sqlstate", None) == _LOCK_NOT_AVAILABLE:
        return True
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    code = getattr(exc, "sqlite_errorcode", None)
    return code == sqlite3.SQLITE_BUSY or "database is locked" in str(exc)


def renew_within(renew: Callable[[], T], lease: float, held_until: float) -> tuple[T, float]:
    """Call ``renew`` with its lock wait bounded by the lease it writes, ``lease`` seconds.

    A busy lock is asked for again at once while ``held_until``, the ``time.monotonic()`` at
    which the lease held now runs out, is ahead; after that, and on any other error, the error
    is raised. Returns what ``renew`` returned and when the lease it wrote runs out, counted
    from before the call, as the store counts it.
    """

    while True:
        began = time.monotonic()
        try:
            with lock_wait_until(began + lease * (1 - RENEW_MARGIN)):
                return renew(), began + lease
        except Exception as exc:
            if not lock_busy(exc) or time.monotonic() >= held_until:
                raise


def next_renewal(held_until: float, interval: float) -> float:
    """Seconds to wait before the next renewal: ``interval``, or less once the lease held has
    no more than two intervals left, as after a renewal that waited long for the lock."""

    return min(interval, max(0.0, held_until - time.monotonic() - 2 * interval))
