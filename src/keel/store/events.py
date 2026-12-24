"""Event log: the audit rows of a run. Each row has an id that makes a repeated write a no-op.

A row keeps its source, when it became true (``effective_at``) and when it was stored
(``recorded_at``). One write changes a row in place: a step's try events are amended as the
try ends.
Rows are removed only when ``keel runs prune`` deletes a run. The provisional event of a
late-billed try, folded into the event a replaying start already wrote for that try, is kept
as a ``step_attempt_folded`` row naming that event (``steps._Tries``).

``event_id`` is the dedupe key, so a write repeated with the same id is stored once. Derive
it from what the row records (the run id, the step, the try), never from ``random()`` at
insert time, which would store the repeat as a second row.
"""

from dataclasses import dataclass
from datetime import datetime

from keel.store.db import Store
from keel.store.patience import rerun
from keel.store.types import Conn, Params
from keel.telemetry import hooks as telemetry


@dataclass(frozen=True)
class Event:
    event_id: str
    entity: str
    field: str
    value: str
    effective_at: datetime
    recorded_at: datetime
    source: str


class EventLog:
    """Append events; never update them."""

    def __init__(self, store: Store) -> None:
        self.store = store

    def append(self, event: Event, conn: Conn | None = None) -> bool:
        """Insert ``event``, returning False when ``event_id`` was already stored.

        Pass ``conn`` to join the caller's transaction (so a business row and its audit event
        commit together); without it the insert commits on its own.

        A telemetry observer hears the event when the row is written, not when it is stored:
        a transaction that is lost and run again reports it again. At least once.
        """

        sql = (
            "INSERT OR IGNORE INTO events("
            "event_id, entity, field, value, effective_at, recorded_at, source"
            ") VALUES (?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            event.event_id,
            event.entity,
            event.field,
            event.value,
            event.effective_at.isoformat(),
            event.recorded_at.isoformat(),
            event.source,
        )
        if conn is not None:
            stored = conn.execute(sql, params).rowcount == 1
        else:
            stored = _insert(self.store, sql, params)
        if stored:
            telemetry.event("audit", event=event)
        return stored


@rerun
def _insert(store: Store, sql: str, params: Params) -> bool:
    with store.transaction() as conn:
        return conn.execute(sql, params).rowcount == 1
