"""How long a store call waits out a store that is briefly away.

A SQLite file another connection keeps locked (a ``sqlite3`` shell, a database browser, a
backup, a slow read) and a Postgres server that is restarting or failing over both come back
by themselves. A step that has just run its tool and cannot store the result must not give up
in the meantime: the result would be lost and the next start would run the tool again. So a
call that fails this way, and that is safe to send again, is sent again with a growing pause
between tries for up to ``KEEL_STORE_WAIT_SECONDS`` (30 unset, zero for one try). After that
it raises ``StoreUnavailable``.

Once a wait has run out, the calls that follow on the same connection are tried once each
until one succeeds: the code handling the failure writes too, and must not wait as long again
for each of its writes.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import ParamSpec, TypeVar

from keel.errors import KeelError, StoreUnavailable
from keel.store.renewal import lock_busy, lock_deadline, lock_wait_until

_T = TypeVar("_T")
_P = ParamSpec("_P")

STORE_WAIT_SECONDS = 30.0
STORE_WAIT_ENV = "KEEL_STORE_WAIT_SECONDS"
_FIRST_PAUSE = 0.05
_LONGEST_PAUSE = 1.0
_opens_wait: ContextVar[bool] = ContextVar("keel_opens_wait", default=False)


def env_seconds(name: str, default: float) -> float:
    """Seconds from the environment variable ``name``, ``default`` when it is unset."""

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


def store_wait() -> float:
    """Seconds a store call waits for a store that is away: ``KEEL_STORE_WAIT_SECONDS``."""

    return env_seconds(STORE_WAIT_ENV, STORE_WAIT_SECONDS)


def busy_wait_ms(longest: int) -> int:
    """How long one SQLite statement waits for a lock, in milliseconds: ``longest``, or
    ``store_wait()`` when that is shorter. Never under a second, which is ample for the short
    commits of Keel's own workers: they are not a store that is away."""

    return min(longest, max(1000, int(store_wait() * 1000)))


class CallersTransaction(KeelError, RuntimeError):
    """A write was refused: the connection the caller gave Keel is inside a transaction of
    theirs, which Keel's own ``COMMIT`` would end."""


class WriteLost(StoreUnavailable):
    """``StoreUnavailable`` for a transaction whose connection was lost before it was stored.
    Nothing of it was written, so Keel runs a write of its own again (``rerun``)."""

    # When the connection was lost, a ``time.monotonic()`` value.
    lost_at = 0.0
    # Set once the time to run the write again is over.
    final = False


@contextmanager
def opens_wait() -> Iterator[None]:
    """A store opened in the block waits for a server that is away as a write does, if this
    process has reached that server before. A call in the middle of a run opens stores of its
    own, and the outage is the same one. The first open of a process fails at once: its URL may
    be wrong."""

    token = _opens_wait.set(True)
    try:
        yield
    finally:
        _opens_wait.reset(token)


def opening_waits() -> bool:
    return _opens_wait.get()


@contextmanager
def recovering(since: float) -> Iterator[None]:
    """Bound every wait in the block, for a connection as for a lock, by ``store_wait()``
    seconds from ``since``, unless a renewal has set a bound already."""

    wait = store_wait()
    if lock_deadline() is not None or wait <= 0:
        yield
        return
    with lock_wait_until(since + wait):
        yield


def rerun(write: Callable[_P, _T]) -> Callable[_P, _T]:
    """Run ``write``, one whole transaction of Keel's own, again when its connection was lost.

    Each run starts from the beginning on a new connection and decides on what the store holds
    then, as if it had begun after the loss: a claim another worker took meanwhile is seen as
    taken, and a result it stored stands. All of them end within one ``store_wait()`` of the
    first loss. A run that cannot open its connection yet, since the server is still away, is
    tried again after a pause within that time. ``write`` must call nothing the caller gave,
    since that would run twice. One given the caller's own ``conn=`` is only part of a
    transaction and is not run again.
    """

    @wraps(write)
    def again(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        try:
            return write(*args, **kwargs)
        except WriteLost as lost:
            if lost.final or kwargs.get("conn") is not None:
                raise
            first = lost
        delay = _FIRST_PAUSE
        with recovering(first.lost_at):
            while True:
                try:
                    return write(*args, **kwargs)
                except WriteLost as lost:
                    until = lock_deadline()
                    # The same loss again is that of a transaction the caller has open.
                    if lost is first or until is None or time.monotonic() >= until:
                        lost.final = True
                    if lost.final:
                        raise
                except Exception as err:
                    until = lock_deadline()
                    if until is None or not _not_back(err) or time.monotonic() + delay > until:
                        raise
                    time.sleep(delay)
                    delay = min(delay * 2, _LONGEST_PAUSE)

    return again


def _not_back(err: BaseException) -> bool:
    """True when a write that is run again could not open its connection: the server it
    lost is not back yet. Only a Postgres store has a server to lose."""

    from keel.store.pgconn import connection_lost

    return connection_lost(err)


class Patience:
    """One connection's waits. ``retry`` calls until the call works or the wait runs out."""

    def __init__(self) -> None:
        # True from a wait that ran out until the next call that works.
        self._spent = False

    def retry(
        self,
        call: Callable[[], _T],
        away: Callable[[BaseException], bool],
        gave_up: Callable[[BaseException, float], BaseException],
        pause: Callable[[float], None] = time.sleep,
    ) -> _T:
        """``call()``, tried again while it raises an error ``away`` is true of.

        The tries end ``store_wait()`` seconds after the first began, or at the bound of the
        block it is in, a renewal's (``keel.store.renewal``) or a write's that is run again.
        ``call`` waits for a connection and a lock no longer than that either. Then
        ``gave_up(error, seconds waited)`` is raised, or a busy lock's own error when the
        block set the bound, which asks again itself. Any other error is raised at once.
        """

        began = time.monotonic()
        bound = lock_deadline()
        delay = _FIRST_PAUSE
        while True:
            try:
                with recovering(began):
                    answer = call()
            except Exception as err:
                if not away(err):
                    raise
                now = time.monotonic()
                until = began + store_wait() if bound is None else bound
                if self._spent or now + delay > until:
                    if bound is not None and lock_busy(err):
                        raise
                    self._spent = True
                    raise gave_up(err, now - began) from err
                pause(delay)
                delay = min(delay * 2, _LONGEST_PAUSE)
                continue
            self._spent = False
            return answer
