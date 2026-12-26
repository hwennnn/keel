"""The status of every run of a store, or of the runs of a page, read together.

``view_run`` reads one run. A caller that looks at each run (``keel.list_runs``, ``tick``, the
health check, the overview) would send a statement or more for each, so ``all_views`` and
``views_of`` read the rows of all of them in one statement and give each run the view it would
have had.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any, NamedTuple

from keel._clock import utcnow
from keel.runtime.control import RunView, TaskView, _view, task_view
from keel.runtime.keys import RESERVED_RUN_HEAD
from keel.runtime.keys import body as _row_body
from keel.runtime.pause_marks import TENANT_PAUSE_HEAD, tenant_pause_key
from keel.spend.ledger import HOLD_PROVIDER
from keel.store.dialect import KEY_STARTS, missing_relation, prefix_range
from keel.store.readonly import ReadStore

# The marks whose body a status reads (``control._status_rows``); a step's stored result can
# be large and no rule reads it. ``LIKE`` may match more, and ``_grouped`` drops those. One
# statement, as for one run, so each view is its run at one moment.
_MARKS = (
    "SELECT 'mark' AS source, key, status, CASE WHEN key LIKE ? OR key LIKE ? OR key LIKE ? "
    "OR key LIKE ? OR key LIKE ? OR key LIKE ? OR key LIKE ? THEN result END AS result, "
    "lease_expires_at AS at FROM idempotency"
)
_SPANS = (
    "SELECT 'span' AS source, span_id AS key, status, NULL AS result, "
    "CAST(ended_ns AS TEXT) AS at FROM spans WHERE span_id"
)
_HOLDS = (
    "SELECT 'hold' AS source, run_id AS key, status, NULL AS result, "
    "lease_expires_at AS at FROM spend "
    "WHERE status = 'reserved' AND lease_expires_at IS NOT NULL"
)
_ALL_ROWS = f"{_MARKS} UNION ALL {_SPANS} LIKE ? UNION ALL {_HOLDS}"
_LIKE = (
    "%:wait:%",
    "%:signal:%",
    "%:failed",
    "%:task",
    "%:open",
    "%:paused",
    TENANT_PAUSE_HEAD + "%",
    "%:run",
)
_BODY_MARKS = ("failed", "task", "open", "paused")


class Viewed(NamedTuple):
    """One run's ``view_run``, its task mark, and the body of each of its wait rows by key."""

    view: RunView
    task: TaskView
    waits: Mapping[str, dict[str, Any]]


def all_views(reader: ReadStore, now: datetime | None = None) -> dict[str, Viewed]:
    """What ``view_run`` and ``stored_task`` say of every run, by run id, in id order.

    The runs are those of ``all_run_ids``. One with no mark (only a span or a spend row) has a
    view with no status.
    """

    rows, pauses, listed = _grouped(_rows(reader, _ALL_ROWS, _LIKE))
    for row in _rows(
        reader,
        "SELECT trace_id AS id FROM spans UNION SELECT run_id AS id FROM spend WHERE provider <> ?",
        (HOLD_PROVIDER,),
    ):
        listed.add(str(row["id"]))
    runs = sorted(run for run in listed if not run.startswith(RESERVED_RUN_HEAD))
    return _viewed(runs, rows, pauses, now or utcnow())


def views_of(
    reader: ReadStore, runs: Sequence[str], now: datetime | None = None
) -> dict[str, Viewed]:
    """``all_views`` of ``runs`` alone. The statement names each run, so a caller asks for a
    hundred at a time."""

    if not runs:
        return {}
    ranges = [prefix_range(TENANT_PAUSE_HEAD), *(prefix_range(f"{run}:") for run in runs)]
    marks = ", ".join("?" for _ in runs)
    found = _rows(
        reader,
        f"{_MARKS} WHERE {' OR '.join(KEY_STARTS for _ in ranges)} "
        f"UNION ALL {_SPANS} IN ({marks}) UNION ALL {_HOLDS} AND run_id IN ({marks})",
        (
            *_LIKE[:-1],
            *(end for pair in ranges for end in pair),
            *(f"{run}:run" for run in runs),
            *runs,
        ),
    )
    rows, pauses, _listed = _grouped(found)
    return _viewed(runs, rows, pauses, now or utcnow())


def _grouped(found: Iterable[Any]) -> tuple[dict[str, list[Any]], dict[str, Any], set[str]]:
    """The rows of each run, the tenants' pause marks by key, and the runs that have a mark."""

    rows: dict[str, list[Any]] = {}
    pauses: dict[str, Any] = {}
    listed: set[str] = set()
    for row in found:
        source, key = row["source"], str(row["key"])
        if source == "hold":
            rows.setdefault(key, []).append(_as_row(row, "hold"))
            continue
        if source == "span":
            rows.setdefault(key[: -len(":run")], []).append(_as_row(row, "span"))
            continue
        if key.startswith(TENANT_PAUSE_HEAD):
            pauses[key] = _as_row(row, "tenant_pause")
            continue
        run, sep, tail = key.partition(":")
        if not sep:
            continue
        read = tail.startswith(("wait:", "signal:")) or tail in _BODY_MARKS
        rows.setdefault(run, []).append(_as_row(row, "mark", read=read))
        # A signal stored ahead of a run is not the run: it is listed once it starts.
        if not tail.startswith("signal:"):
            listed.add(run)
    return rows, pauses, listed


def _viewed(
    runs: Iterable[str],
    rows: Mapping[str, list[Any]],
    pauses: Mapping[str, Any],
    moment: datetime,
) -> dict[str, Viewed]:
    found = {}
    for run in runs:
        marks = rows.get(run, [])
        bodies = {str(row["key"]): row["result"] for row in marks if row["source"] == "mark"}
        task = task_view(_row_body(bodies.get(f"{run}:task")))
        pause = pauses.get(tenant_pause_key(task["tenant"])) if task["tenant"] else None
        if pause is not None:
            marks = [*marks, pause]
        waits = {
            key: _row_body(body) or {}
            for key, body in bodies.items()
            if key.startswith(f"{run}:wait:")
        }
        found[run] = Viewed(_view(run, marks, moment), task, waits)
    return found


def _as_row(row: Any, source: str, *, read: bool = True) -> dict[str, Any]:
    return {
        "source": source,
        "key": row["key"],
        "status": row["status"],
        "result": row["result"] if read else None,
        "at": row["at"],
    }


def _rows(reader: ReadStore, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
    """The rows, or none from a store that has no tables yet."""

    try:
        return list(reader.fetchall(sql, params))
    except Exception as err:
        if not missing_relation(err):
            raise
        return []
