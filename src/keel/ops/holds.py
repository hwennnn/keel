"""Reservations left with no lease, and the operator action that releases one.

A model call reserves its estimate before it is sent. A call with a step holds a lease, and a
reservation whose lease ran out stops counting. A loose call (a wrapped client used with no
step) and ``SpendGuard.authorize`` reserve with no lease: a crash between the reservation and
its settle leaves the row reserved for good.

While its call runs, the process marks such a reservation live every few minutes
(``SpendLedger.keep_loose``). It counts in every cap window for an hour after it was last
marked (``UNLEASED_HOLD``), and after that as a charge made then: in that window, and in
lifetime caps until it is settled or released. Past that hour it is *stuck*: the process that
made it is gone. ``keel runs health``, ``GET /health`` and the dashboard list stuck holds,
and ``release_stuck_hold`` (``keel runs release-hold``) releases one, with an
``operator_action`` event that says who released it, when, why, and the amount.

Releasing frees the cap room the hold took. If its call was in fact still running and
answers later, the charge is still recorded, marked late, and counts again: a release never
loses a charge.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from keel._checks import as_utc, require_text
from keel.ops.actions import open_existing
from keel.spend.caps import stuck_since
from keel.spend.ledger import ABANDONED, BILLED_TAIL, ESTIMATE_TAIL, HOLD_PROVIDER
from keel.store.dialect import is_postgres, missing_relation
from keel.store.events import Event, EventLog
from keel.store.patience import rerun
from keel.store.types import Params, Row


class _Reader(Protocol):
    path: str

    def fetchall(self, sql: str, params: Params = ..., /) -> list[Row]: ...


@dataclass(frozen=True)
class StuckHold:
    """A reservation with no lease made more than an hour ago: its spend row ``id``, its run,
    the dollars it holds, and when it was reserved."""

    id: int
    run_id: str
    cost_usd: float
    at: datetime | None
    provider: str
    model: str

    def body(self) -> dict[str, object]:
        """The JSON object ``GET /health`` and ``keel runs health --json`` list."""

        return {
            "id": self.id,
            "run_id": self.run_id,
            "cost_usd": round(self.cost_usd, 8),
            "at": None if self.at is None else self.at.isoformat(),
            "provider": self.provider,
            "model": self.model,
        }


def _stuck_sql(postgres: bool) -> str:
    before = "CAST(at AS timestamptz) < CAST(? AS timestamptz)" if postgres else "at < ?"
    return (
        "SELECT id, run_id, cost_usd, at, provider, model FROM spend "
        "WHERE status = 'reserved' AND lease_expires_at IS NULL AND step_key IS NULL "
        "AND provider <> ? AND " + before
    )


def stuck_holds(reader: _Reader, *, now: datetime | None = None) -> list[StuckHold]:
    """Every reservation with no lease made over an hour before ``now``, oldest first."""

    try:
        rows = reader.fetchall(
            _stuck_sql(is_postgres(str(reader.path))) + " ORDER BY id",
            (HOLD_PROVIDER, stuck_since(now)),
        )
    except Exception as err:
        if missing_relation(err):
            return []
        raise
    return [
        StuckHold(
            int(row["id"]),
            str(row["run_id"]),
            float(row["cost_usd"]),
            as_utc(row["at"]),
            str(row["provider"]),
            str(row["model"]),
        )
        for row in rows
    ]


@rerun
def release_stuck_hold(
    store: str | os.PathLike[str],
    hold_id: int,
    *,
    by: str,
    note: str | None = None,
    schema: str | None = None,
) -> StuckHold:
    """Release the stuck reservation ``hold_id`` (a spend row id) and return what it held.

    The row reads ``abandoned`` and keeps its amount, so it counts toward no cap and no total
    from then on. If its call was in fact still running and settles later, the settle records
    the charge anyway, marked ``late_billed``, and it counts again: releasing frees cap room
    but never loses a charge. One ``operator_action`` event, under the hold's run, records
    ``by``, the time, ``note``, the row and its amount, in the same transaction.

    Raises ``ValueError`` when the row is not a stuck hold: not in the store, settled or
    released already, holding a lease (a step's call, which settles or expires by itself),
    or made less than an hour ago (``UNLEASED_HOLD``), when its call may still be running
    and would settle it.
    """

    if isinstance(hold_id, bool) or not isinstance(hold_id, int):
        raise ValueError(f"hold_id must be a spend row id, a whole number, not {hold_id!r}")
    who = require_text(by, "by")
    if note is not None and not isinstance(note, str):
        raise ValueError("note must be text")
    with open_existing(store, schema) as db, db.transaction() as conn:
        postgres = is_postgres(db.path)
        row = conn.execute(
            _stuck_sql(postgres) + " AND id = ?", (HOLD_PROVIDER, stuck_since(), hold_id)
        ).fetchone()
        if row is None:
            raise ValueError(
                f"spend row {hold_id} is not a stuck hold: it is not in this store, it is "
                "settled or released already, it holds a lease, or it was reserved less than "
                "an hour ago and its call may still settle it. Nothing was released."
            )
        conn.execute(
            "UPDATE spend SET status = ? WHERE id = ? AND status = 'reserved'",
            (ABANDONED, hold_id),
        )
        hold = StuckHold(
            hold_id,
            str(row["run_id"]),
            float(row["cost_usd"]),
            as_utc(row["at"]),
            str(row["provider"]),
            str(row["model"]),
        )
        now = db.clock()
        action = {
            "action": "release_hold",
            "by": who,
            "at": now.isoformat(),
            "step": None,
            "note": note,
            "hold": hold.body(),
        }
        EventLog(db).append(
            Event(
                event_id=f"{hold.run_id}:operator:release_hold:{now.isoformat()}:"
                f"{uuid.uuid4().hex[:8]}",
                entity=hold.run_id,
                field="operator_action",
                value=json.dumps(action),
                effective_at=now,
                recorded_at=now,
                source="operator",
            ),
            conn=conn,
        )
    return hold


@dataclass(frozen=True)
class VoidedCharge:
    """Keel's estimate for a failed call that an operator voided: its spend row ``id``, its run,
    the dollars it held, its key (ending in ``#est#billed``), and when it was charged."""

    id: int
    run_id: str
    cost_usd: float
    step_key: str
    at: datetime | None

    def body(self) -> dict[str, object]:
        return {
            "id": self.id,
            "run_id": self.run_id,
            "cost_usd": round(self.cost_usd, 8),
            "step_key": self.step_key,
            "at": None if self.at is None else self.at.isoformat(),
        }


@rerun
def void_billed_charge(
    store: str | os.PathLike[str],
    row_id: int,
    *,
    by: str,
    note: str,
    schema: str | None = None,
) -> VoidedCharge:
    """Void Keel's estimate ``row_id`` (a spend row id) for a failed call; return what it held.

    A failed call that may have been billed (sent, then timed out or lost its connection) is
    charged at Keel's estimate on a settled row of its own, keyed ``{step}#est#billed``, or
    ``loose:{row}#est#billed`` for a call with no step (``SpendGuard.authorized``). Keel
    cannot tell from the error whether the provider did bill it, so
    it counts the money. When the provider's usage shows it did not (a connection that never
    opened, whose error Keel did not recognise), this takes the estimate back out: the row reads
    ``abandoned`` and keeps its amount, so it counts toward no cap and no total from then on.
    One ``operator_action`` event, under the row's run, records ``by``, the time, ``note``, the
    row and its amount, in the same transaction.

    Only an estimate is voided. A bill the provider reported for a failed call
    (``{step}#billed``, its ``billed_usd``), a tool's noted cost and a call's own charge are
    what was billed, and are refused.

    ``note`` is required: say what shows the call was not billed. Raises ``ValueError``, saying
    why, when the row is not in the store, is not settled (voided already, or still reserved),
    or is not one of Keel's estimates, or ``by`` or ``note`` is empty.
    """

    if isinstance(row_id, bool) or not isinstance(row_id, int):
        raise ValueError(f"row_id must be a spend row id, a whole number, not {row_id!r}")
    who = require_text(by, "by")
    why = require_text(note, "note")
    with open_existing(store, schema) as db, db.transaction() as conn:
        row = conn.execute(
            "SELECT id, run_id, cost_usd, step_key, status, at FROM spend WHERE id = ?",
            (row_id,),
        ).fetchone()
        refused = _not_voidable(row_id, row)
        if row is None or refused is not None:
            raise ValueError(f"{refused} Nothing was voided.")
        conn.execute(
            "UPDATE spend SET status = ? WHERE id = ? AND status = 'settled'",
            (ABANDONED, row_id),
        )
        voided = VoidedCharge(
            row_id,
            str(row["run_id"]),
            float(row["cost_usd"]),
            str(row["step_key"]),
            as_utc(row["at"]),
        )
        now = db.clock()
        action = {
            "action": "void_charge",
            "by": who,
            "at": now.isoformat(),
            "step": None,
            "note": why,
            "charge": voided.body(),
        }
        EventLog(db).append(
            Event(
                event_id=f"{voided.run_id}:operator:void_charge:{now.isoformat()}:"
                f"{uuid.uuid4().hex[:8]}",
                entity=voided.run_id,
                field="operator_action",
                value=json.dumps(action),
                effective_at=now,
                recorded_at=now,
                source="operator",
            ),
            conn=conn,
        )
    return voided


def _not_voidable(row_id: int, row: Any) -> str | None:
    """Why spend row ``row_id`` cannot be voided, or None when it is one of Keel's estimates."""

    if row is None:
        return f"spend row {row_id} is not in this store."
    key = str(row["step_key"] or "")
    status = str(row["status"])
    if status == ABANDONED:
        return f"spend row {row_id} was voided or released already."
    if status != "settled":
        return f"spend row {row_id} is {status}, not a settled charge."
    if key.endswith(ESTIMATE_TAIL):
        return None
    if key.endswith(BILLED_TAIL):
        return (
            f"spend row {row_id} ({key}) is a bill the provider reported for a failed call, "
            "not Keel's estimate: the provider billed it, so it stays counted."
        )
    return (
        f"spend row {row_id} is a call's own charge, not Keel's estimate for a failed call "
        f"(a key ending in {ESTIMATE_TAIL}): it was billed, so it stays counted."
    )
