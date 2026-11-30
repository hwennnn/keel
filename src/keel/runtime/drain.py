"""Ask a worker to drain, then stop between steps.

Importing this module installs no signal handler; call ``install_term_stop`` for that. The
in-flight step may finish and settle within ``KEEL_DRAIN_SECONDS`` (default 25), and
at the next step boundary the worker drops its lease and hold so another worker takes the job
without waiting for expiry. A call still running when the grace ends is billed when it
returns, if the process is still alive: the provider was paid. A model step's row is settled
with the reply and the next worker replays it; a ``durable_tool`` stores its result and settles
its row. The call then raises ``Drained`` and nothing further starts. A process killed before
the call returns leaves the reservation, and the next worker waits out the lease, as after a
crash.
"""

from __future__ import annotations

import math
import os
import signal
import threading
import time
from collections.abc import Callable
from types import FrameType

_STOP = threading.Event()
_DRAIN = threading.Event()
_EXIT = threading.Event()
_DEADLINE: float | None = None
_DEFAULT_DRAIN_SECONDS = 25.0


class Drained(BaseException):
    """This process gave the step back, which is neither a failure nor a cancel.

    ``abandon`` means the grace had ended: the worker keeps its lease for the crash path and
    releases nothing more. A call that returned by then is already billed.
    """

    def __init__(self, run_id: str = "", *, abandon: bool = False) -> None:
        self.run_id = run_id
        self.abandon = abandon
        super().__init__(run_id)


def drain_seconds() -> float:
    """Seconds a drain waits for the in-flight step; raises ``ValueError`` for a bad env value."""

    raw = os.environ.get("KEEL_DRAIN_SECONDS", "").strip()
    if not raw:
        return _DEFAULT_DRAIN_SECONDS
    try:
        value = float(raw)
    except ValueError as err:
        raise ValueError(f"KEEL_DRAIN_SECONDS must be zero or more seconds. Got {raw!r}.") from err
    if value < 0 or not math.isfinite(value):
        raise ValueError(f"KEEL_DRAIN_SECONDS must be zero or more seconds. Got {raw!r}.")
    return value


def stop_requested() -> bool:
    """True after ``request_stop`` or a drain."""

    return _STOP.is_set()


def draining() -> bool:
    """True after the first SIGTERM or SIGINT."""

    return _DRAIN.is_set()


def exit_requested() -> bool:
    """True after a second signal."""

    return _EXIT.is_set()


def grace_expired() -> bool:
    if not _DRAIN.is_set() or _DEADLINE is None:
        return False
    return time.monotonic() >= _DEADLINE


def request_stop() -> None:
    """Ask the runner not to start another step, without draining."""

    _STOP.set()


def request_drain() -> None:
    """Stop claiming new work and start the grace clock once."""

    global _DEADLINE
    if not _DRAIN.is_set():
        _DEADLINE = time.monotonic() + drain_seconds()
        _DRAIN.set()
    request_stop()


def request_exit() -> None:
    """Flag the second signal; the handler then exits, while tests only set the flag."""

    _EXIT.set()
    request_drain()


def clear_stop() -> None:
    """Forget a one-shot stop. A drain stays until ``clear_drain``."""

    _STOP.clear()


def clear_drain() -> None:
    """Forget a drain, for tests; a new process starts clear."""

    global _DEADLINE
    _DRAIN.clear()
    _EXIT.clear()
    _DEADLINE = None
    _STOP.clear()


def install_term_stop() -> Callable[[], None]:
    """Drain on SIGTERM or SIGINT, and exit with ``128 + signum`` on a second signal.

    Call from the main thread; another thread raises ``ValueError``. The first signal also
    calls a previous Python-function handler, but never ``SIG_DFL``, which would exit. The
    returned function restores both handlers.
    """

    previous_term = signal.getsignal(signal.SIGTERM)
    previous_int = signal.getsignal(signal.SIGINT)

    def _handler(signum: int, frame: FrameType | None) -> None:
        if draining():
            request_exit()
            os._exit(128 + int(signum))
        request_drain()
        previous = previous_term if signum == signal.SIGTERM else previous_int
        if callable(previous):
            previous(signum, frame)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)

    def uninstall() -> None:
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)

    return uninstall
