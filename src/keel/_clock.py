"""The clock and the tool lease that every lease is written and read with.

The implementation behind ``keel.testing.fake_clock``, which is the public way to move the
clock in a test. ``override_clock`` itself is not API: Keel's own tests call it.

Without an override ``utcnow`` is the wall clock, ``epoch`` is None (the spend ledger then
compares leases on the database clock, so two workers agree whatever their own clocks say),
and a durable tool's lease is 30 seconds.

A test replaces them for the whole process, so a lease written at the test's time T reads as due
at T plus its length in whichever module reads it: ``Store.clock``, the spend ledger, the run's
open and draining marks, the ``keel serve`` queue, and ``run_status``. The replacement is
process-wide, not a context variable, because renewal threads and ``keel serve`` workers do not
run in the caller's context. A subprocess takes one by calling ``override_clock`` around its own
entry point; no environment variable sets it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from keel.runtime.tool_step import Retry
    from keel.wrappers.middleware import RetryLayer


_Retrying = TypeVar("_Retrying", "Retry", "RetryLayer")

TOOL_LEASE_SECONDS = 30.0

_now: Callable[[], datetime] | None = None
_tool_lease = TOOL_LEASE_SECONDS


def utcnow() -> datetime:
    """The time a lease is stamped and compared with: UTC wall time, or the test's clock."""

    if _now is None:
        return datetime.now(UTC)
    now = _now()
    # A test's clock may be in another zone. Stored times are UTC, whoever wrote them.
    return now if now.tzinfo is None else now.astimezone(UTC)


def epoch() -> float | None:
    """The test's clock as epoch seconds, or None for the database clock."""

    return None if _now is None else _now().timestamp()


def tool_lease_seconds() -> float:
    """How long a ``durable_tool`` hold lasts between renewals."""

    return _tool_lease


@contextmanager
def override_clock(
    now: Callable[[], datetime] | None = None, *, tool_lease_seconds: float | None = None
) -> Iterator[None]:
    """Replace the clock, the durable tool lease, or both, until the block ends.

    ``now`` returns an aware UTC ``datetime``. A ``Store(clock=)`` or ``SpendLedger(clock=)``
    given its own clock keeps it.
    """

    global _now, _tool_lease
    before = (_now, _tool_lease)
    if now is not None:
        _now = now
    if tool_lease_seconds is not None:
        _tool_lease = tool_lease_seconds
    try:
        yield
    finally:
        _now, _tool_lease = before


def with_retry_clock(retrying: _Retrying, clock: Any) -> _Retrying:
    """Give a ``Retry`` or a ``retry()`` layer a clock with ``time()`` and ``sleep(seconds)``.

    The backoff then calls ``clock.sleep`` and does not wait. Returns ``retrying``.
    """

    retrying._clock = clock
    return retrying
