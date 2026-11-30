"""Say what to do about a ``LeaseHeld``: when the lease runs out, and how to go on.

A step raises ``LeaseHeld`` with only its key. ``run()`` and ``durable_tool`` pass the error
through ``explain_lease`` before it leaves, which reads when the holder's lease runs out and
puts that, and the two ways on, into the message. A wrapped model call builds the same message
with ``held_step``. The store keeps a lease's token and its expiry and no name for the process
that holds it, so the message cannot say who holds it.
"""

from __future__ import annotations

from datetime import UTC, datetime

from keel.errors import LeaseHeld
from keel.store.db import Store


def explain_lease(
    held: LeaseHeld, store: Store, lease_seconds: float, *, own_code: bool = False
) -> None:
    """Rewrite ``held`` in place to say when its lease runs out and what to do.

    ``own_code`` is for a run with no task name, which ``keel runs tick`` cannot start: the
    message then says to start it again from the code that drives it.

    Only an error whose text is a bare step key is rewritten; one that already explains
    itself is left alone. ``held.key`` and ``held.expires_at`` are set. A store that cannot
    be read leaves the time out: the lookup never replaces the error.
    """

    key = str(held)
    if not key or " " in key or held.key is not None:
        return
    try:
        expires = _expiry(store, key)
    except Exception:
        # The lease is still held, whatever went wrong reading its row.
        expires = None
    held.key = key
    held.expires_at = expires
    then = _FROM_YOUR_CODE if own_code else _RUN_AGAIN
    held.args = (_message(key, expires, lease_seconds, then),)


_RUN_AGAIN = "start the run again, or run keel runs tick, which starts the run once it is free."
_FROM_YOUR_CODE = (
    "start it again from your code, with the same store and run_id: the run has no task "
    "name, so keel runs tick cannot start it."
)
_CALL_AGAIN = (
    "make the call again with the same run_id, which takes the step over once it is free. "
    "Workers that must not share a run need a run_id each: for a live client that is "
    "KEEL_RUN_ID, which is live when unset."
)


def held_step(key: str, expires: datetime | None, lease_seconds: float) -> LeaseHeld:
    """The ``LeaseHeld`` a wrapped model call raises for a step another call still holds.

    ``expires`` is when that call's lease runs out, or None when it could not be read.
    """

    held = LeaseHeld(_message(key, expires, lease_seconds, _CALL_AGAIN))
    held.key = key
    held.expires_at = expires
    return held


def moment(raw: object) -> datetime | None:
    """A stored lease expiry as a UTC ``datetime``, or None when it cannot be read."""

    return _moment(raw)


def _message(key: str, expires: datetime | None, lease_seconds: float, then: str) -> str:
    if expires is None:
        until = (
            f"A lease lasts {lease_seconds:g} seconds from the holder's last renewal "
            "(lease_seconds)."
        )
        wait = "Wait that long"
    else:
        until = (
            f"Its lease runs out at {expires.strftime('%Y-%m-%d %H:%M:%S UTC')}, unless the "
            "holder is still working and renews it."
        )
        wait = "Wait until then"
    return (
        f"{key} is held by another process, or by one that died less than a lease ago, so "
        f"it was not run here and nothing was changed. {until} {wait} and {then}"
    )


def _expiry(store: Store, key: str) -> datetime | None:
    """When the live claim or reservation on ``key`` runs out, or None when none is found."""

    row = store.fetchone(
        "SELECT lease_expires_at FROM idempotency WHERE key = ? AND status = 'in_progress'",
        (key,),
    )
    found = _moment(row["lease_expires_at"]) if row is not None else None
    if found is not None:
        return found
    row = store.fetchone(
        "SELECT lease_expires_at FROM spend WHERE step_key = ? AND status = 'reserved' "
        "AND lease_expires_at IS NOT NULL ORDER BY id DESC",
        (key,),
    )
    return _moment(row["lease_expires_at"]) if row is not None else None


def _moment(raw: object) -> datetime | None:
    """A stored lease expiry: ISO text on a step claim, epoch seconds on a spend row."""

    if raw is None or raw == "":
        return None
    try:
        return datetime.fromtimestamp(float(str(raw)), UTC)
    except ValueError:
        pass
    try:
        stamp = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    return stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp.astimezone(UTC)
