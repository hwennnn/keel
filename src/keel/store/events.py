"""Event log: rows are appended, never deleted.

Customer facts change, arrive twice and arrive late, and updating a row in place would keep
only the latest write. The log keeps every observation with its source, when it became true
(``effective_at``) and when it was stored (``recorded_at``); deciding the current value is
the projector's job. One write changes a row in place: a step's try events are amended as the
try ends.
No row is deleted: the provisional event of a late-billed try, folded into the event a
replaying start already wrote for that try, becomes a ``step_attempt_folded`` row naming
that event (``steps._Tries``).

``event_id`` is the dedupe key, so a webhook retry with the same id is stored once. Derive it
from the source event or from the workflow id plus tool call id, never from ``random()`` at
insert time, which would store the retry as a second fact.
"""

from dataclasses import dataclass
from datetime import datetime

from keel.store.db import Store
from keel.store.types import Conn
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


@dataclass(frozen=True)
class Observation:
    """A fact a tool saw, before the activity derives its event id.

    Tools never invent ids: the activity builds one from ``run_id``, call id and field, so a
    retried activity appends the same event and the log ignores the copy.
    """

    entity: str
    field: str
    value: str
    effective_at: datetime
    source: str


class EventLog:
    """Append events; never update them."""

    def __init__(self, store: Store) -> None:
        self.store = store

    def append(self, event: Event, conn: Conn | None = None) -> bool:
        """Insert ``event``, returning False when ``event_id`` was already stored.

        Pass ``conn`` to join the caller's transaction (so a business row and its audit event
        commit together); without it the insert commits on its own.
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
            with self.store.transaction() as own:
                stored = own.execute(sql, params).rowcount == 1
        if stored:
            telemetry.event("audit", event=event)
        return stored
