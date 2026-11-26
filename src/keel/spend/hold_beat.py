"""One renewal thread per ledger and lease, renewing every live hold in one statement a beat.

Calls that share a ledger (concurrent calls on one ``wrap_messages`` client, parallel
completes in one model step) share its connection and its lock. One renewal thread per hold
would queue each renewal behind the others' waits for the store's write lock, and a hold
whose renewal waited behind another's long enough could be taken over by a peer while its
owner was healthy. A beat sends one statement for all of them, so every hold asks for the
lock at once and none waits behind another.
"""

from __future__ import annotations

import os
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field

from keel.store.renewal import next_renewal, renew_within

# Renews the ``(row_id, owner_token)`` pairs given and returns the ones still held.
RenewHolds = Callable[[list[tuple[int, str]]], set[tuple[int, str]]]
# The same, for holds written at the lease given in seconds.
RenewAt = Callable[[list[tuple[int, str]], float], set[tuple[int, str]]]
# Seconds a closing ledger waits for each renewal thread. A thread in the middle of a renewal
# can outlast it; the close then waits for that renewal on the ledger's lock.
_STOP_WAIT = 1.0


@dataclass(eq=False)
class Hold:
    """One live hold on a beat. ``lost`` is set once the store says another owner has it.

    ``owner``, when set, is a weak reference to what the hold's call holds while it runs:
    once that is gone the call is no longer alive, and the hold is renewed no more.
    ``until`` is the ``time.monotonic()`` after which it is renewed no more either.
    """

    row_id: int
    token: str
    held_until: float
    lost: threading.Event = field(default_factory=threading.Event)
    owner: Callable[[], object] | None = None
    until: float | None = None

    def ended(self) -> bool:
        """Whether the hold is renewed no more: lost, its call gone, or past ``until``."""

        if self.lost.is_set():
            return True
        if self.owner is not None and self.owner() is None:
            return True
        return self.until is not None and time.monotonic() >= self.until

    def in_flight(self) -> bool:
        """Whether the hold's call still runs here: not lost, and its call not gone.

        Unlike ``ended``, ``until`` does not stop this: a call that hangs past it is still in
        flight, though its hold is renewed no more.
        """

        if self.lost.is_set():
            return False
        return self.owner is None or self.owner() is not None


class HoldBeat:
    """Renew every hold added here, ``lease`` seconds at a time, every third of the lease.

    Each beat's wait for the write lock is bounded by the lease it writes, and a busy lock is
    asked for again while any hold's lease has time left (``keel.store.renewal``). A failed
    beat is tried again an interval later; only a beat that finds a hold no longer owned sets
    its ``lost``. The thread starts with the first hold and ends as the last is removed.
    """

    def __init__(
        self,
        renew: RenewHolds,
        lease: float,
        *,
        name: str,
        ended: Callable[[Hold], None] | None = None,
    ) -> None:
        self._renew = renew
        # Told of each hold the beat stops renewing because its call ended or ran too long.
        self._ended = ended
        self._lease = lease
        self._interval = max(lease / 3, 0.01)
        self._name = name
        self._holds: list[Hold] = []
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._not_before = 0.0

    def _forget_threads(self) -> None:
        # In a forked child: the parent's renewal thread and the callers whose holds it renewed
        # are not there, and a lock one of them held stays held.
        self._cond = threading.Condition()
        self._thread = None
        self._holds = []

    def add(
        self,
        row_id: int,
        token: str,
        *,
        owner: Callable[[], object] | None = None,
        until: float | None = None,
    ) -> Hold:
        """Start renewing a hold whose lease was written just now, while ``owner`` lives and
        until ``until`` (see ``Hold``)."""

        hold = Hold(row_id, token, time.monotonic() + self._lease, owner=owner, until=until)
        with self._cond:
            self._holds.append(hold)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True, name=self._name)
                try:
                    self._thread.start()
                except BaseException:
                    # The caller gets the error and no hold; the next add starts a thread.
                    self._thread = None
                    self._holds.remove(hold)
                    raise
        return hold

    def remove(self, hold: Hold) -> None:
        """Stop renewing ``hold``. A beat already sent may still renew it once."""

        with self._cond:
            if hold in self._holds:
                self._holds.remove(hold)
            if not self._holds:
                # The thread ends now rather than at its next beat.
                self._cond.notify_all()

    def stop(self, wait: float) -> None:
        """Stop renewing every hold, and wait up to ``wait`` seconds for the thread to end."""

        with self._cond:
            self._holds.clear()
            self._cond.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join(wait)

    def _run(self) -> None:
        try:
            while True:
                with self._cond:
                    if not self._holds:
                        self._thread = None
                        return
                    now = time.monotonic()
                    wait = min(
                        next_renewal(hold.held_until, self._interval) for hold in self._holds
                    )
                    wait = max(wait, self._not_before - now)
                    if wait > 0:
                        self._cond.wait(wait)
                        continue
                    holds = list(self._holds)
                self._beat(holds)
        finally:
            # A thread that died of an error leaves no thread behind for the next add to count
            # on: that add starts another.
            with self._cond:
                if self._thread is threading.current_thread():
                    self._thread = None

    def _beat(self, holds: list[Hold]) -> None:
        ended = [hold for hold in holds if hold.ended()]
        if ended:
            with self._cond:
                for hold in ended:
                    if hold in self._holds:
                        self._holds.remove(hold)
            for hold in ended:
                if self._ended is not None and not hold.lost.is_set():
                    self._ended(hold)
            holds = [hold for hold in holds if hold not in ended]
            if not holds:
                return
        pairs = [(hold.row_id, hold.token) for hold in holds]
        try:
            kept, written = renew_within(
                lambda: self._renew(pairs),
                self._lease,
                max(hold.held_until for hold in holds),
            )
        except Exception:
            self._not_before = time.monotonic() + self._interval
            return
        lost = [hold for hold in holds if (hold.row_id, hold.token) not in kept]
        with self._cond:
            for hold in holds:
                hold.held_until = written
            for hold in lost:
                hold.lost.set()
                if hold in self._holds:
                    self._holds.remove(hold)


class HoldBeats:
    """The beats of one spend ledger, one per lease length."""

    def __init__(
        self,
        renew: RenewAt,
        *,
        also: tuple[HoldBeat, ...] = (),
        forked: Callable[[], None] | None = None,
    ) -> None:
        self._renew = renew
        # Beats of the same ledger kept outside the table (its loose beat), and what the
        # ledger forgets in a forked child, reset with the rest after a fork.
        self._also = also
        self._forked = forked
        self._beats: dict[float, HoldBeat] = {}
        self._lock = threading.Lock()
        _every.add(self)
        _watch_forks()

    def at(self, lease: float) -> HoldBeat:
        with self._lock:
            beat = self._beats.get(lease)
            if beat is None:
                beat = HoldBeat(
                    lambda pairs: self._renew(pairs, lease), lease, name="keel-hold-renewal"
                )
                self._beats[lease] = beat
            return beat

    def stop(self) -> None:
        """Stop every beat, waiting a moment for each thread to end, as the ledger closes."""

        with self._lock:
            beats = list(self._beats.values())
        for beat in beats:
            beat.stop(_STOP_WAIT)

    def _forget_threads(self) -> None:
        self._lock = threading.Lock()
        for beat in (*self._beats.values(), *self._also):
            beat._forget_threads()
        if self._forked is not None:
            self._forked()


_every: weakref.WeakSet[HoldBeats] = weakref.WeakSet()
# Whether _forget_threads is registered to run after a fork. It is, with the first ledger, so
# that importing Keel registers nothing.
_fork_hook = False


def _watch_forks() -> None:
    global _fork_hook
    if not _fork_hook and hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_forget_threads)
        _fork_hook = True


def _forget_threads() -> None:
    for beats in list(_every):
        beats._forget_threads()
