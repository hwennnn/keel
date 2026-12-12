"""The few points where the runtime tells telemetry what it is doing.

This module imports nothing but the standard library. With no observer installed, ``start``
returns one shared scope that does nothing and ``event`` returns at once, so a run pays one
global read per call. ``keel.telemetry.instrument`` installs the observer that turns these
calls into OpenTelemetry spans and metrics.

Nothing here raises into the runtime: an observer that fails is logged once and the run
goes on. Telemetry never decides what a run does.
"""

from __future__ import annotations

import logging
import os
import threading
from types import TracebackType
from typing import Any, Literal, Protocol

_log = logging.getLogger("keel.telemetry")

ENV = "KEEL_TELEMETRY"
_OFF = {"", "0", "false", "off", "no", "none"}


class Scope:
    """One thing in flight: a run, a model call or a tool call.

    ``set`` adds what became known, ``end`` closes it, and a ``with`` block ends it with the
    error that left the block. The base class does nothing, which is what ``start`` hands out
    while telemetry is off.
    """

    __slots__ = ()

    def set(self, **fields: Any) -> None:
        try:
            self._set(fields)
        except Exception:
            _failed()

    def end(self, exc: BaseException | None = None) -> None:
        try:
            self._end(exc)
        except Exception:
            _failed()

    def __enter__(self) -> Scope:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        self.end(exc)
        return False

    def _set(self, fields: dict[str, Any]) -> None:
        return None

    def _end(self, exc: BaseException | None) -> None:
        return None


class Observer(Protocol):
    """What ``install`` takes. ``start`` may return None for a scope it does not follow."""

    def start(self, kind: str, fields: dict[str, Any]) -> Scope | None: ...

    def event(self, name: str, fields: dict[str, Any]) -> None: ...


_NOTHING = Scope()
_observer: Observer | None = None
# True until the first call has looked at KEEL_TELEMETRY, when that variable turns telemetry on.
_pending = os.environ.get(ENV, "").strip().lower() not in _OFF
_lock = threading.Lock()
_warned = False


def install(observer: Observer | None) -> None:
    """Make ``observer`` the one the runtime reports to; None turns reporting off."""

    global _observer, _pending
    _observer = observer
    _pending = False


def installed() -> Observer | None:
    return _observer


def start(kind: str, **fields: Any) -> Scope:
    """Open a scope of ``kind``: ``run``, ``step``, ``model`` or ``tool``."""

    observer = _observer
    if observer is None:
        if not _pending:
            return _NOTHING
        observer = _from_env()
        if observer is None:
            return _NOTHING
    try:
        return observer.start(kind, fields) or _NOTHING
    except Exception:
        _failed()
        return _NOTHING


def event(name: str, **fields: Any) -> None:
    """Report one fact: a reservation, a settlement, an audit event, a replayed step."""

    observer = _observer
    if observer is None:
        if not _pending:
            return
        observer = _from_env()
        if observer is None:
            return
    try:
        observer.event(name, fields)
    except Exception:
        _failed()


def _from_env() -> Observer | None:
    """Turn telemetry on once, as ``KEEL_TELEMETRY`` asks. A failure leaves it off."""

    global _pending
    with _lock:
        if not _pending:
            return _observer
        _pending = False
        value = os.environ.get(ENV, "").strip().lower()
        try:
            from keel.telemetry import instrument

            instrument()
        except Exception as err:
            _log.warning("%s=%s is set but telemetry did not start: %s", ENV, value, err)
        return _observer


def _failed() -> None:
    """Log the first failure with its traceback and the rest at debug level."""

    global _warned
    if _warned:
        _log.debug("telemetry failed", exc_info=True)
        return
    _warned = True
    _log.warning("telemetry failed; the run goes on without it", exc_info=True)
