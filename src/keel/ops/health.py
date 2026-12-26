"""Whether the store's background work is moving: when ``tick`` last ran, and stuck runs.

``tick`` stamps the store each time it reads it (``record_tick``). ``check_health`` reads
that stamp and the runs. The store is unhealthy when either holds:

- the stamp is older than ``stale_after`` minutes (or ``tick`` never ran) while a run is
  ready (``run_status(...).ready``): work only a start moves on. A paused run is not ready.
- a run's lease ran out more than ``stale_after`` minutes ago and nothing started it again.
- a reservation with no lease is stuck (``keel.ops.holds``): a crash left it reserved over an
  hour ago, and it holds lifetime cap room until ``keel runs release-hold`` releases it.
- a run ``keel serve --queue`` accepted is still queued and no queue server has served the
  store for a minute (``keel.runtime.queue.unserved``).

A run a spend cap stopped is counted (``capped``) and does not make the store unhealthy: a
tenant at its cap is that tenant's state, not a fault of the service.

Otherwise it is healthy. ``keel runs health``, ``GET /health`` on ``keel serve`` and the
dashboard's overview all read it.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from keel._checks import as_utc
from keel._clock import utcnow
from keel._money import usd
from keel.ops.all_views import all_views
from keel.ops.holds import StuckHold, stuck_holds
from keel.runtime.cap_gate import stopped_by_provider_cap
from keel.runtime.control import RunView, stopped_by_cap
from keel.runtime.queue import UNSERVED_SECONDS, queued_in, unserved
from keel.runtime.stored_refusal import to_go_on, with_stored
from keel.store.db import Store
from keel.store.dialect import missing_relation
from keel.store.patience import rerun
from keel.store.readonly import ReadStore

# One row in ``idempotency``. It has no ``:``, so no view reads it as a run.
TICK_KEY = "keel|tick|last"
# Ten minutes: a tick every minute or five from cron passes, one that stopped an hour ago not.
DEFAULT_STALE_MINUTES = 10.0
STALE_ENV = "KEEL_TICK_STALE_MINUTES"


@dataclass(frozen=True)
class Health:
    """What ``check_health`` found.

    ``last_tick`` is when ``tick`` last read the store, None when it never has. ``ready`` counts
    the runs that are ready to continue, and ``capped`` the runs a spend cap stopped that
    ``tick`` starts again once the cap has room (not paused, not stopped by a provider cap).
    ``tick_stale`` is True when the last tick is longer ago than ``stale_after`` minutes, or
    ``tick`` never ran, while ``ready`` is above 0. ``capped`` never makes it stale: a tenant
    at its cap is not a fault, and whether the cap has room yet is not read here. ``stuck``
    lists runs whose lease ran out more than ``stale_after`` minutes ago and that nothing
    started again. ``stuck_holds`` lists the reservations with no lease made over an hour ago
    (``keel.ops.holds``). ``queued`` counts the runs ``keel serve --queue`` accepted that no
    worker has finished with, and ``unserved`` names those that no queue server is serving
    (``keel.runtime.queue.unserved``). ``store`` is ``ok``, or from a server ``missing``, ``no
    catalog`` or ``read-only``, with ``store_detail`` saying what to do. ``ok`` is True when
    ``tick_stale`` is False and ``stuck``, ``stuck_holds`` and ``unserved`` are empty, and the
    server found no fault with its store.
    """

    ok: bool
    last_tick: datetime | None
    tick_age_minutes: float | None
    tick_stale: bool
    stale_after: float
    ready: int = 0
    stuck: tuple[str, ...] = field(default_factory=tuple)
    capped: int = 0
    stuck_holds: tuple[StuckHold, ...] = field(default_factory=tuple)
    queued: int = 0
    unserved: tuple[str, ...] = field(default_factory=tuple)
    store: str = "ok"
    store_detail: str | None = None

    def body(self) -> dict[str, object]:
        """The JSON object ``GET /health`` and ``keel runs health --json`` print."""

        return {
            "ok": self.ok,
            "store": self.store,
            "store_detail": self.store_detail,
            "last_tick": None if self.last_tick is None else self.last_tick.isoformat(),
            "tick_age_minutes": None
            if self.tick_age_minutes is None
            else round(self.tick_age_minutes, 2),
            "tick_stale": self.tick_stale,
            "stale_after_minutes": self.stale_after,
            "ready_runs": self.ready,
            "capped_runs": self.capped,
            "stuck_runs": list(self.stuck),
            "stuck_holds": [hold.body() for hold in self.stuck_holds],
            "queued_runs": self.queued,
            "unserved_runs": list(self.unserved),
        }

    def words(self) -> str:
        """One line or two for a person, as ``keel runs health`` prints them."""

        lines = []
        if self.last_tick is None:
            lines.append("last tick: never")
        else:
            lines.append(f"last tick: {_age(self.tick_age_minutes or 0.0)} ago")
        if self.tick_stale:
            since = (
                "it never ran on this store"
                if self.last_tick is None
                else f"nothing ran it for over {_age(self.stale_after)}"
            )
            lines.append(
                f"tick is stale: {since}, and {self.ready} run(s) are ready. Check the cron job "
                "or worker that runs keel runs tick."
            )
        if self.capped:
            lines.append(
                f"{self.capped} run(s) stopped by a spend cap wait for it to have room; "
                "keel runs tick starts each again once it has."
            )
        if self.unserved:
            lines.append(
                f"{len(self.unserved)} queued run(s) have no server (no keel serve --queue "
                f"has served this store for over {_age(UNSERVED_SECONDS / 60)}): "
                + ", ".join(self.unserved[:10])
                + ". Start keel serve --queue on this store, or run keel runs tick, which "
                "starts them."
            )
        if self.stuck:
            lines.append(
                f"{len(self.stuck)} run(s) lost their worker over {_age(self.stale_after)} ago "
                "and were not started again: " + ", ".join(self.stuck[:10])
            )
        if self.stuck_holds:
            held = sum(hold.cost_usd for hold in self.stuck_holds)
            ids = ", ".join(str(hold.id) for hold in self.stuck_holds[:10])
            lines.append(
                f"{len(self.stuck_holds)} reservation(s) with no lease were left by a crash "
                f"over an hour ago and hold {usd(held)} of lifetime cap room (spend rows {ids}). "
                "Release one with keel runs release-hold ID --by NAME."
            )
        lines.append("ok" if self.ok else "not ok")
        return "\n".join(lines)


def stale_minutes(env: Mapping[str, str] | None = None) -> float:
    """``KEEL_TICK_STALE_MINUTES``, or 10. Raises ``ValueError`` for a value that is not a
    positive number."""

    raw = (os.environ if env is None else env).get(STALE_ENV, "").strip()
    if not raw:
        return DEFAULT_STALE_MINUTES
    return check_minutes(raw, STALE_ENV)


def check_minutes(raw: object, name: str) -> float:
    """``raw`` as a positive, finite number of minutes, or ``ValueError`` naming ``name``."""

    try:
        value = float(str(raw))
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number of minutes, got {raw!r}.")
    return value


@rerun
def record_tick(store: str, *, schema: str | None = None, started: int = 0) -> None:
    """Stamp ``store`` with the time ``tick`` read it and how many runs it started."""

    body = json.dumps({"kind": "tick", "started": started})
    with Store(store, policy=None, schema=schema) as db, db.transaction() as conn:
        now = utcnow().isoformat()
        row = conn.execute("SELECT key FROM idempotency WHERE key = ?", (TICK_KEY,)).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                "VALUES (?, ?, 'completed', ?, ?)",
                (TICK_KEY, "keel", body, now),
            )
        else:
            conn.execute(
                "UPDATE idempotency SET result = ?, lease_expires_at = ? WHERE key = ?",
                (body, now, TICK_KEY),
            )


def last_tick(reader: ReadStore) -> datetime | None:
    """When ``tick`` last read the store, or None when it never has."""

    try:
        row = reader.fetchone("SELECT lease_expires_at FROM idempotency WHERE key = ?", (TICK_KEY,))
    except Exception as err:
        if missing_relation(err):
            return None
        raise
    return None if row is None else as_utc(row["lease_expires_at"])


def check_health(
    reader: ReadStore, *, stale_after: float | None = None, now: datetime | None = None
) -> Health:
    """Read the tick stamp and every run, and say whether background work is moving.

    ``stale_after`` is in minutes, ``KEEL_TICK_STALE_MINUTES`` or 10 when None. The rules are
    the module's: unhealthy when the tick is stale while a run is ready, when a run lost its
    worker longer ago than ``stale_after``, when a reservation with no lease is stuck, or when
    a queued run has no server.
    """

    minutes = stale_minutes() if stale_after is None else check_minutes(stale_after, "stale_after")
    moment = now or utcnow()
    limit = timedelta(minutes=minutes)
    ticked = last_tick(reader)
    age = None if ticked is None else max((moment - ticked).total_seconds() / 60.0, 0.0)
    ready = 0
    capped = 0
    stuck: list[str] = []
    for run_id, (view, _task, _waits) in all_views(reader).items():
        if view.ready:
            ready += 1
        elif tick_retries_cap_stop(view):
            stop = with_stored(reader, run_id, view.failed)
            capped += stop is not None and not to_go_on(stop["message"])
        lost = view.marked_at
        if view.status == "interrupted" and view.ready and lost is not None:
            if moment - lost > limit:
                stuck.append(run_id)
    late = ticked is None or moment - ticked > limit
    stale = late and ready > 0
    holds = tuple(stuck_holds(reader, now=moment))
    nobody = tuple(job.run_id for job in unserved(reader, now=moment))
    return Health(
        not stale and not stuck and not holds and not nobody,
        ticked,
        age,
        stale,
        minutes,
        ready,
        tuple(stuck),
        capped,
        holds,
        len(queued_in(reader)),
        nobody,
    )


def tick_retries_cap_stop(view: RunView) -> bool:
    """True for a run a spend cap stopped that ``tick`` starts again once the cap has room.

    That is ``tick``'s own rule (``_startable``): failed with a ``BudgetExceeded``, not
    paused. A run a provider cap stopped is left for a person, so it is not counted. Nor is
    one whose refusal is stored (``keel.runtime.stored_refusal``), which its caller looks up.
    """

    return (
        view.status == "failed"
        and stopped_by_cap(view.failed)
        and not view.paused
        and not view.held_by_pause
        and not stopped_by_provider_cap(view.failed)
    )


def _age(minutes: float) -> str:
    if minutes < 1:
        return f"{int(minutes * 60)} s"
    if minutes < 120:
        return f"{int(minutes)} min"
    return f"{minutes / 60:.1f} h"
