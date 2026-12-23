"""Read every run of a store once: the one run-list model every surface lists runs from.

``run_lines`` gives one ``RunLine`` per run: its status, tenant, spend, what it waits on and
why it stopped. ``keel runs list``, ``keel.list_runs``, the dashboard's run list and its
sidebar, and the overview all read it. ``scan`` adds what the overview shows beside the runs,
and ``tenant_rows`` adds the runs up per tenant. All of them only read.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from keel._clock import utcnow
from keel.api import SpendTotal
from keel.ops.health import last_tick
from keel.ops.holds import StuckHold, stuck_holds
from keel.ops.readmodel import (
    all_run_ids,
    redact_shown,
    run_money,
    run_outcome,
    waiting_on_listed,
)
from keel.runtime.cap_gate import _tenant_spend
from keel.runtime.control import (
    OPERATOR_STATUSES,
    TENANT_CAP_HEAD,
    FailedView,
    RunView,
    TaskView,
    _view,
    stopped_by_cap,
    stopped_by_limit,
    stored_task,
    task_view,
    view_run,
)
from keel.runtime.keys import RESERVED_RUN_HEAD
from keel.runtime.pause_marks import TENANT_PAUSE_HEAD, tenant_pause_key
from keel.runtime.queue import queued_in
from keel.runtime.secret_names import MASK, mask_secrets
from keel.runtime.status import RunTotals, expired_reservation, run_totals
from keel.spend.caps import Cap, window_since
from keel.spend.ledger import HOLD_PROVIDER
from keel.store.dialect import KEY_STARTS, missing_relation, prefix_range
from keel.store.readonly import ReadStore
from keel.store.types import Row

# The cap a scan had before 0.2.0, kept for code that imports it. ``scan`` reads every run:
# a count, an approval or a tenant's spend read from part of the store is wrong.
SCAN_CAP = 2000

# The run id head of the spend rows a prune keeps.
PRUNED_SPEND = "keel|pruned"
_EVENT_FIELDS = ("permission_denied", "approval")


@dataclass(frozen=True)
class RunLine:
    """One run, as the overview and the run list show it.

    ``status`` is the operator word (``done``, ``waiting``, ...) and ``paused`` says who
    paused the run, ``""`` when nobody did. ``today_usd`` is what its steps were charged
    since midnight UTC. ``waiting_step`` is the wait or approval a ``waiting`` run is on, and
    ``waiting_call`` the call that approval decides on (``tool``, ``arguments``, ``shows``),
    masked broadly as every list of runs masks it (``waiting_on_listed``), or None.
    ``waiting_on`` is the whole ``waiting_on_listed`` (``{step, kind, deadline, request,
    call}``) of a ``waiting`` run, as ``keel runs list`` prints it.
    ``problem_kind`` is ``cap``, ``limit`` (a loop limit), ``failed``, ``refused`` or
    ``denied`` for a run that stopped, with ``problem`` saying why in words; both are ``""``
    for any other run. ``ready`` is True when a start now would move the run on, and
    ``totals`` is its own spend and its spend with every run below it.

    ``brief`` is True for a line ``scan(brief=True)`` read with the whole store in a few
    statements: it has everything a count, a filter or a sort reads, and not ``title``,
    ``input``, ``spend_cap``, ``waiting_call``, ``waiting_on`` and ``totals``, which
    ``detail`` reads for the lines a page shows.
    """

    run_id: str
    task: str = ""
    tenant: str = ""
    title: str = ""
    status: str = ""
    paused: str = ""
    input: Mapping[str, Any] = field(default_factory=dict)
    opened: datetime | None = None
    last: datetime | None = None
    settled_usd: float = 0.0
    reserved_usd: float = 0.0
    spend_cap: float | None = None
    today_usd: float = 0.0
    waiting_step: str = ""
    waiting_kind: str = ""
    waiting_call: Mapping[str, Any] | None = None
    deadline: datetime | None = None
    problem_kind: str = ""
    problem: str = ""
    problem_at: datetime | None = None
    ready: bool = False
    waiting_on: Mapping[str, Any] | None = None
    totals: RunTotals = field(default_factory=lambda: RunTotals(SpendTotal(), SpendTotal(), 0))
    brief: bool = False

    @property
    def charged_usd(self) -> float:
        return self.settled_usd + self.reserved_usd

    @property
    def stopped_by_cap(self) -> bool:
        return self.problem_kind == "cap"

    @property
    def stopped_by_limit(self) -> bool:
        return self.problem_kind == "limit"


@dataclass(frozen=True)
class Scan:
    """Every run of the store, newest activity first, and how many the store holds.

    ``runs`` is all of them unless ``scan(limit=)`` cut it, so a count by status, the
    approvals that wait and a tenant's spend are those of the store, whatever its size.
    ``texts`` is, for a brief scan, each run's id, goal, task, tenant and input as stored:
    ``search`` reads it to find the runs worth reading in full, and nothing shows it.

    ``tenant_totals`` is each tenant's spend as its cap counts it: every run of the tenant,
    the totals ``keel runs prune`` kept for the runs it removed included. ``tenant_caps`` is
    the cap each tenant's latest wrapped or SDK run was held to, as that run recorded it.
    ``last_tick`` is when ``tick`` last read the store (``keel.ops.health``), None for never.
    ``tenant_today`` is what each tenant's pruned runs were charged today, from the totals
    ``keel runs prune`` kept: the runs are gone, so no run line counts it.
    ``stuck_holds`` are the reservations a crash left with no lease over an hour ago
    (``keel.ops.holds``).
    """

    runs: tuple[RunLine, ...] = ()
    total: int = 0
    tenant_totals: Mapping[str, float] = field(default_factory=dict)
    tenant_caps: Mapping[str, float] = field(default_factory=dict)
    last_tick: datetime | None = None
    stuck_holds: tuple[StuckHold, ...] = ()
    tenant_today: Mapping[str, float] = field(default_factory=dict)
    texts: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class TenantRow:
    """One tenant's runs added up. ``cap`` is None when no cap is known for it.

    ``window_usd`` is what the tenant spent in the cap's current window, for a cap with one
    (``Cap(per="day")``), and None for a cap on all spend: ``counted_usd`` is the figure the
    cap is checked against either way. ``capped_in_code`` is True for a tenant with no cap
    known here that a tenant cap stopped: the cap was set in code this server does not run.
    """

    tenant: str
    runs: int
    today_usd: float
    total_usd: float
    cap: float | None = None
    window_usd: float | None = None
    capped_in_code: bool = False

    @property
    def counted_usd(self) -> float:
        return self.total_usd if self.window_usd is None else self.window_usd

    @property
    def full(self) -> bool:
        return self.cap is not None and self.counted_usd >= self.cap - 1e-9


def scan(
    reader: ReadStore,
    *,
    now: datetime | None = None,
    limit: int | None = None,
    brief: bool = False,
) -> Scan:
    """Read every run. ``now`` decides which charges count as today's.

    ``limit`` keeps only that many runs, the ones with the newest activity; ``Scan.total``
    still counts them all. ``brief=True`` reads the store in a few statements for all runs
    instead of several for each (``RunLine.brief``), which is what a page over a store of
    thousands of runs needs: it then calls ``detail`` for the lines it shows.
    """

    moment = now or utcnow()
    texts: dict[str, str] = {}
    if brief:
        lines = _brief_lines(reader, moment, texts)
    else:
        lines = run_lines(reader, all_run_ids(reader), now=moment)
    lines.sort(key=lambda line: (-(line.last.timestamp() if line.last else 0.0), line.run_id))
    total = len(lines)
    today = _today(reader, _midnight(moment))
    tenants = {line.tenant for line in lines if line.tenant} | _pruned_tenants(reader)
    totals = {tenant: _tenant_spend(reader, tenant) for tenant in sorted(tenants)}
    caps = recorded_tenant_caps(reader)
    holds = tuple(stuck_holds(reader, now=moment))
    kept = {
        _pruned_tenant(run_id): spent
        for run_id, spent in today.items()
        if run_id == PRUNED_SPEND or run_id.startswith(PRUNED_SPEND + "|")
    }
    if limit is not None:
        lines = lines[: max(0, limit)]
    return Scan(tuple(lines), total, totals, caps, last_tick(reader), holds, kept, texts)


def detail(
    reader: ReadStore,
    lines: Sequence[RunLine],
    *,
    now: datetime | None = None,
) -> list[RunLine]:
    """``lines`` with each brief one read in full, in the order given.

    A run that went meanwhile (a prune) keeps its brief line.
    """

    wanted = [line.run_id for line in lines if line.brief]
    if not wanted:
        return list(lines)
    full = {line.run_id: line for line in run_lines(reader, wanted, now=now)}
    return [
        full[line.run_id] if line.brief and full[line.run_id].status else line for line in lines
    ]


def detailed(
    reader: ReadStore,
    found: Scan,
    lines: Sequence[RunLine],
    *,
    now: datetime | None = None,
) -> Scan:
    """``found`` with ``lines`` read in full (``detail``) in place of their brief lines."""

    full = {line.run_id: line for line in detail(reader, lines, now=now)}
    if not full:
        return found
    return replace(found, runs=tuple(full.get(line.run_id, line) for line in found.runs))


def search(
    reader: ReadStore,
    found: Scan,
    lines: Sequence[RunLine],
    query: str,
    *,
    now: datetime | None = None,
) -> list[RunLine]:
    """The runs of ``lines`` that ``filter_runs(query=)`` finds, read in full.

    What is searched is what a page shows, with secrets masked. Only the runs whose stored
    text holds the query are read in full to check, unless the query holds the mask's own
    character, which stored text need not.
    """

    needle = query.strip().casefold()
    if not needle:
        return list(lines)
    if MASK[0] not in needle:
        lines = [
            line
            for line in lines
            if not line.brief or needle in found.texts.get(line.run_id, needle)
        ]
    return filter_runs(detail(reader, lines, now=now), query=query)


def run_lines(
    reader: ReadStore, ids: list[str] | None = None, *, now: datetime | None = None
) -> list[RunLine]:
    """One ``RunLine`` for each run in ``ids`` (every run when None), in the order given.

    A run id the store holds no status for (``run_outcome`` None) reads with status ``""``.
    A run ``keel serve --queue`` accepted reads ``queued`` while its job is in the queue, as
    in ``run_view``. With ``ids`` None, the runs that have only their job, which nothing has
    started yet, follow the others, oldest first.
    """

    chosen = all_run_ids(reader) if ids is None else ids
    bounds = _bounds(reader)
    events = _events(reader)
    today = _today(reader, _midnight(now or utcnow()))
    jobs = {job.run_id: job for job in queued_in(reader)}
    lines = []
    for run_id in chosen:
        line = _line(reader, run_id, bounds, events.get(run_id, []), today.get(run_id, 0.0))
        if run_id in jobs and line.status not in ("running", "cancelled", "denied"):
            job = jobs[run_id]
            line = replace(
                line,
                status="queued",
                task=line.task or job.task,
                tenant=line.tenant or job.tenant,
            )
        lines.append(line)
    if ids is None:
        known = set(chosen)
        for job in jobs.values():
            if job.run_id in known:
                continue
            queued_at = _when(job.enqueued_at)
            lines.append(
                RunLine(
                    run_id=job.run_id,
                    task=job.task,
                    tenant=job.tenant,
                    status="queued",
                    input=redact_shown(job.payload),
                    opened=queued_at,
                    last=queued_at,
                )
            )
    return lines


def _midnight(moment: datetime) -> datetime:
    return moment.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


def _pruned_tenant(run_id: str) -> str:
    """The tenant a kept row ``keel|pruned|TENANT`` counts for; ``""`` for ``keel|pruned``."""

    return run_id[len(PRUNED_SPEND) + 1 :]


def tenant_rows(
    runs: tuple[RunLine, ...] | list[RunLine],
    caps: Mapping[str, float] | None = None,
    totals: Mapping[str, float] | None = None,
    windows: Mapping[str, float] | None = None,
    pruned_today: Mapping[str, float] | None = None,
) -> list[TenantRow]:
    """Each tenant's run count and spend, with its cap from ``caps``, by tenant name.

    A tenant ``caps`` names is listed even with no runs. The spend is what the cap counts
    for these runs: settled charges and live reservations. ``totals`` is ``Scan.tenant_totals``
    and replaces the sum over ``runs`` for each tenant it names, so the spend of runs a prune
    removed still shows; a tenant only it names is listed too. ``windows`` is each tenant's
    spend in its cap's current window (``window_spend``), for caps with a window.
    ``pruned_today`` is ``Scan.tenant_today``, added to each tenant's spend today.
    """

    known = dict(caps or {})
    stopped = {
        line.tenant
        for line in runs
        if line.problem_kind == "cap" and f"tenant {line.tenant} " in line.problem
    }
    count: dict[str, int] = dict.fromkeys(known, 0)
    today: dict[str, float] = dict.fromkeys(known, 0.0)
    total: dict[str, float] = dict.fromkeys(known, 0.0)
    for line in runs:
        count[line.tenant] = count.get(line.tenant, 0) + 1
        today[line.tenant] = today.get(line.tenant, 0.0) + line.today_usd
        total[line.tenant] = total.get(line.tenant, 0.0) + line.charged_usd
    for tenant, spent in (totals or {}).items():
        count.setdefault(tenant, 0)
        today.setdefault(tenant, 0.0)
        total[tenant] = float(spent)
    for tenant, spent in (pruned_today or {}).items():
        count.setdefault(tenant, 0)
        total.setdefault(tenant, 0.0)
        today[tenant] = today.get(tenant, 0.0) + float(spent)
    return [
        TenantRow(
            tenant,
            count[tenant],
            today[tenant],
            total[tenant],
            known.get(tenant),
            (windows or {}).get(tenant),
            tenant in stopped and tenant not in known,
        )
        for tenant in sorted(count)
    ]


def window_spend(reader: ReadStore, caps: Mapping[str, float]) -> dict[str, float]:
    """Each tenant's spend in its cap's current window, for the caps in ``caps`` with one.

    Counted as the cap counts it: every live reservation, and the charges settled since
    midnight UTC (``per="day"``) or the first of the month (``per="month"``).
    """

    return {
        tenant: _tenant_spend(reader, tenant, window_since(cap))
        for tenant, cap in caps.items()
        if window_since(cap) is not None
    }


def filter_runs(
    runs: tuple[RunLine, ...] | list[RunLine],
    *,
    status: str = "",
    tenant: str | None = None,
    query: str = "",
) -> list[RunLine]:
    """The runs that match every filter given. ``status`` is a status word, or ``paused``.

    ``tenant`` matches exactly, ``""`` meaning runs with no tenant and None any tenant.
    ``query`` is looked for, case ignored, in the run id, goal, task, tenant and input.
    """

    needle = query.strip().casefold()
    found = []
    for line in runs:
        if status == "paused":
            if not line.paused:
                continue
        elif status and line.status != status:
            continue
        if tenant is not None and line.tenant != tenant:
            continue
        if needle:
            hay = " ".join(
                (
                    line.run_id,
                    line.title,
                    line.task,
                    line.tenant,
                    # As written, so a name in another script is found by typing it.
                    json.dumps(line.input, ensure_ascii=False),
                )
            ).casefold()
            if needle not in hay:
                continue
        found.append(line)
    return found


def opened_at(reader: ReadStore, run_id: str) -> datetime | None:
    """When ``run_id`` was first opened, from its task mark; None when it has none."""

    rows = _rows(
        reader,
        "SELECT lease_expires_at FROM idempotency WHERE key = ?",
        (f"{run_id}:task",),
    )
    return _when(rows[0]["lease_expires_at"]) if rows else None


def _line(
    reader: ReadStore,
    run_id: str,
    bounds: Mapping[str, tuple[int | None, int | None, str]],
    events: list[tuple[str, dict[str, Any], str]],
    today_usd: float,
) -> RunLine:
    view = view_run(reader, run_id)
    status, failed, ready = view.status, view.failed, view.ready
    if status not in OPERATOR_STATUSES:
        status, failed, ready = run_outcome(reader, run_id)
    task = stored_task(reader, run_id)
    money = run_money(reader, run_id)
    first, last, title = bounds.get(run_id, (None, None, ""))
    kind, problem, problem_at = _problem(status, failed, view.marked_at, events)
    waiting = status == "waiting" and bool(view.wait_name)
    kind_waiting = _wait_kind(reader, run_id, view.wait_name) if waiting else ""
    # A list masks the call broadly; ``keel runs show`` is the approver's view.
    listed = waiting_on_listed(reader, run_id) if status == "waiting" else None
    found = listed.get("call") if listed is not None else None
    call = found if kind_waiting == "approval" and isinstance(found, Mapping) else None
    return RunLine(
        run_id=run_id,
        task=task["name"],
        tenant=task["tenant"],
        title=mask_secrets(title),
        status=str(status or ""),
        paused=view.paused,
        input=redact_shown(task["input"]),
        opened=_ns(first),
        last=_ns(last),
        settled_usd=money.settled_usd,
        reserved_usd=money.reserved_usd,
        spend_cap=money.spend_cap,
        today_usd=today_usd,
        waiting_step=view.wait_name if waiting else "",
        waiting_kind=kind_waiting,
        waiting_call=call,
        deadline=view.wait_deadline if waiting else None,
        problem_kind=kind,
        problem=mask_secrets(problem),
        problem_at=problem_at or _ns(last),
        ready=ready,
        waiting_on=listed,
        totals=run_totals(reader, run_id),
    )


def _problem(
    status: object,
    failed: FailedView | None,
    marked_at: datetime | None,
    events: list[tuple[str, dict[str, Any], str]],
) -> tuple[str, str, datetime | None]:
    """``(problem_kind, problem, problem_at)`` of a run that stopped; the words unmasked."""

    kind, problem, problem_at = "", "", None
    if status == "failed" and failed is not None:
        kind = (
            "cap" if stopped_by_cap(failed) else "limit" if stopped_by_limit(failed) else "failed"
        )
        where = f"{failed['step']}: " if failed.get("step") else ""
        words = ": ".join(part for part in (failed.get("error"), failed["message"]) if part)
        problem, problem_at = f"{where}{words}", marked_at
    refused = [item for item in events if item[0] == "permission_denied"]
    denied = [
        item for item in events if item[0] == "approval" and item[1].get("decision") == "deny"
    ]
    if status in ("denied", "queued") and refused:
        _field, body, at = refused[-1]
        kind, problem_at = "refused", _when(at)
        problem = "; ".join(
            f"{item[1].get('step')}: {item[1].get('reason')}" for item in refused[-4:]
        )
    elif status == "denied" and denied:
        _field, body, at = denied[-1]
        note = f": {body['note']}" if body.get("note") else ""
        kind, problem_at = "denied", _when(at)
        problem = f"{body.get('step')}: denied by {body.get('by')}{note}"
    return kind, problem, problem_at


# The marks whose body a status reads (``control._status_rows``); a step's stored result can
# be large and no rule reads it. ``LIKE`` may match more, and ``_all_views`` drops those.
_ALL_MARKS = (
    "SELECT key, status, CASE WHEN key LIKE ? OR key LIKE ? OR key LIKE ? OR key LIKE ? "
    "OR key LIKE ? OR key LIKE ? OR key LIKE ? THEN result END AS result, "
    "lease_expires_at AS at "
    "FROM idempotency"
)
_MARK_LIKE = (
    "%:wait:%",
    "%:signal:%",
    "%:failed",
    "%:task",
    "%:open",
    "%:paused",
    TENANT_PAUSE_HEAD + "%",
)
_BODY_MARKS = ("failed", "task", "open", "paused")


def _all_views(
    reader: ReadStore, now: datetime
) -> dict[str, tuple[RunView, TaskView, dict[str, dict[str, Any]]]]:
    """Every run's ``view_run``, its task mark and its wait rows, from one read of each table.

    The rows each run gets are the rows ``view_run`` reads for it, so the status is the same.
    A run with no mark (only a span or a spend row) is here too, with a view of no status.
    """

    rows: dict[str, list[Any]] = {}
    pauses: dict[str, Any] = {}
    for row in _rows(reader, _ALL_MARKS, _MARK_LIKE):
        key = str(row["key"])
        if key.startswith(TENANT_PAUSE_HEAD):
            pauses[key] = row
            continue
        run, sep, tail = key.partition(":")
        if not sep or run.startswith(RESERVED_RUN_HEAD):
            continue
        read = tail.startswith(("wait:", "signal:")) or tail in _BODY_MARKS
        rows.setdefault(run, []).append(
            {
                "source": "mark",
                "key": key,
                "status": row["status"],
                "result": row["result"] if read else None,
                "at": row["at"],
            }
        )
    listed = {run for run, marks in rows.items() if _has_run_mark(run, marks)}
    for row in _rows(reader, "SELECT DISTINCT trace_id AS id FROM spans"):
        listed.add(str(row["id"]))
    for row in _rows(
        reader, "SELECT DISTINCT run_id AS id FROM spend WHERE provider <> ?", (HOLD_PROVIDER,)
    ):
        listed.add(str(row["id"]))
    for row in _rows(
        reader,
        "SELECT span_id, status, CAST(ended_ns AS TEXT) AS at FROM spans WHERE span_id LIKE ?",
        ("%:run",),
    ):
        run = str(row["span_id"])[: -len(":run")]
        rows.setdefault(run, []).append(
            {
                "source": "span",
                "key": row["span_id"],
                "status": row["status"],
                "result": None,
                "at": row["at"],
            }
        )
    for row in _rows(
        reader,
        "SELECT run_id, status, lease_expires_at AS at FROM spend "
        "WHERE status = 'reserved' AND lease_expires_at IS NOT NULL",
    ):
        rows.setdefault(str(row["run_id"]), []).append(
            {
                "source": "hold",
                "key": None,
                "status": row["status"],
                "result": None,
                "at": row["at"],
            }
        )
    found = {}
    for run in listed:
        if run.startswith(RESERVED_RUN_HEAD):
            continue
        marks = rows.get(run, [])
        task_row = next(
            (row for row in marks if row["source"] == "mark" and row["key"] == f"{run}:task"),
            None,
        )
        task = task_view(_json(task_row["result"]) if task_row is not None else None)
        pause = pauses.get(tenant_pause_key(task["tenant"])) if task["tenant"] else None
        if pause is not None:
            marks = [
                *marks,
                {
                    "source": "tenant_pause",
                    "key": pause["key"],
                    "status": pause["status"],
                    "result": pause["result"],
                    "at": pause["at"],
                },
            ]
        waits = {
            str(row["key"]): _json(row["result"])
            for row in marks
            if row["source"] == "mark" and str(row["key"]).startswith(f"{run}:wait:")
        }
        found[run] = (_view(run, marks, now), task, waits)
    return found


def _has_run_mark(run: str, marks: list[Any]) -> bool:
    """True when a mark makes ``run`` a run: any but a signal stored ahead of it."""

    head = f"{run}:signal:"
    return any(not str(row["key"]).startswith(head) for row in marks)


def _all_money(reader: ReadStore) -> dict[str, tuple[float, float]]:
    """Each run's ``(reserved, settled)`` spend, as ``run_money`` sums one run's."""

    expired, clock = expired_reservation("?")
    found: dict[str, tuple[float, float]] = {}
    for row in _rows(
        reader,
        "SELECT run_id, status, SUM(cost_usd) AS cost FROM spend "
        f"WHERE provider <> ? AND NOT ({expired}) GROUP BY run_id, status",
        (HOLD_PROVIDER, *clock),
    ):
        reserved, settled = found.get(str(row["run_id"]), (0.0, 0.0))
        amount = float(row["cost"] or 0.0)
        if row["status"] == "reserved":
            reserved += amount
        elif row["status"] == "settled":
            settled += amount
        found[str(row["run_id"])] = (reserved, settled)
    return found


def _brief_lines(reader: ReadStore, now: datetime, texts: dict[str, str]) -> list[RunLine]:
    """A brief ``RunLine`` for every run, and into ``texts`` what ``search`` reads of each."""

    bounds = _bounds(reader)
    events = _events(reader)
    today = _today(reader, _midnight(now))
    money = _all_money(reader)
    jobs = {job.run_id: job for job in queued_in(reader)}
    lines = []
    for run_id, (view, task, waits) in _all_views(reader, now).items():
        status, failed, ready = view.status, view.failed, view.ready
        if status not in OPERATOR_STATUSES:
            status, failed, ready = run_outcome(reader, run_id)
        first, last, title = bounds.get(run_id, (None, None, ""))
        kind, problem, problem_at = _problem(status, failed, view.marked_at, events.get(run_id, []))
        waiting = status == "waiting" and bool(view.wait_name)
        asked = waits.get(f"{run_id}:wait:{view.wait_name}:0", {}) if waiting else {}
        name, tenant = task["name"], task["tenant"]
        if run_id in jobs and status not in ("running", "cancelled", "denied"):
            status = "queued"
            name, tenant = name or jobs[run_id].task, tenant or jobs[run_id].tenant
        reserved, settled = money.get(run_id, (0.0, 0.0))
        texts[run_id] = " ".join(
            (run_id, title, name, tenant, json.dumps(task["input"], ensure_ascii=False))
        ).casefold()
        lines.append(
            RunLine(
                run_id=run_id,
                task=name,
                tenant=tenant,
                status=str(status or ""),
                paused=view.paused,
                opened=_ns(first),
                last=_ns(last),
                settled_usd=settled,
                reserved_usd=reserved,
                today_usd=today.get(run_id, 0.0),
                waiting_step=view.wait_name if waiting else "",
                waiting_kind=("approval" if asked.get("approval") else "wait") if waiting else "",
                deadline=view.wait_deadline if waiting else None,
                problem_kind=kind,
                problem=mask_secrets(problem) if problem else "",
                problem_at=problem_at or _ns(last),
                ready=ready,
                brief=True,
            )
        )
    known = {line.run_id for line in lines}
    for job in jobs.values():
        if job.run_id in known:
            continue
        queued_at = _when(job.enqueued_at)
        texts[job.run_id] = " ".join(
            (job.run_id, "", job.task, job.tenant, json.dumps(job.payload, ensure_ascii=False))
        ).casefold()
        lines.append(
            RunLine(
                run_id=job.run_id,
                task=job.task,
                tenant=job.tenant,
                status="queued",
                opened=queued_at,
                last=queued_at,
                brief=True,
            )
        )
    return lines


def _wait_kind(reader: ReadStore, run_id: str, name: str) -> str:
    rows = _rows(
        reader,
        "SELECT result FROM idempotency WHERE key = ?",
        (f"{run_id}:wait:{name}:0",),
    )
    body = _json(rows[0]["result"]) if rows else {}
    return "approval" if body.get("approval") else "wait"


def _bounds(reader: ReadStore) -> dict[str, tuple[int | None, int | None, str]]:
    """Each run's first and last span time, and the goal its run span names."""

    found: dict[str, tuple[int | None, int | None, str]] = {}
    for row in _rows(
        reader,
        "SELECT trace_id, MIN(started_ns) AS first, "
        "MAX(COALESCE(ended_ns, started_ns)) AS last FROM spans GROUP BY trace_id",
    ):
        found[str(row["trace_id"])] = (_int(row["first"]), _int(row["last"]), "")
    for row in _rows(reader, "SELECT trace_id, name FROM spans WHERE kind = 'run'"):
        first, last, _title = found.get(str(row["trace_id"]), (None, None, ""))
        found[str(row["trace_id"])] = (first, last, str(row["name"] or ""))
    return found


def _events(reader: ReadStore) -> dict[str, list[tuple[str, dict[str, Any], str]]]:
    """Every refusal and approval decision, by run, oldest first."""

    marks = ", ".join("?" for _ in _EVENT_FIELDS)
    found: dict[str, list[tuple[str, dict[str, Any], str]]] = {}
    for row in _rows(
        reader,
        f"SELECT entity, field, value, recorded_at FROM events WHERE field IN ({marks}) "
        "ORDER BY seq",
        _EVENT_FIELDS,
    ):
        found.setdefault(str(row["entity"]), []).append(
            (str(row["field"]), _json(row["value"]), str(row["recorded_at"]))
        )
    return found


def _today(reader: ReadStore, midnight: datetime) -> dict[str, float]:
    """What each run was charged since ``midnight``: its settled spend rows from then on.

    Read from the ledger, not from the tries a ``run()`` step records, so a wrapped loop's
    and an agent SDK run's spend counts too.
    """

    found: dict[str, float] = {}
    for row in _rows(
        reader,
        "SELECT run_id, cost_usd, at FROM spend WHERE status = 'settled' AND provider <> ?",
        (HOLD_PROVIDER,),
    ):
        at = _when(row["at"])
        if at is None or at < midnight:
            continue
        try:
            amount = float(row["cost_usd"] or 0.0)
        except (TypeError, ValueError):
            continue
        found[str(row["run_id"])] = found.get(str(row["run_id"]), 0.0) + amount
    return found


def _pruned_tenants(reader: ReadStore) -> set[str]:
    """The tenants ``keel runs prune`` keeps a total for: rows under ``keel|pruned|TENANT``."""

    head = PRUNED_SPEND + "|"
    return {
        str(row["run_id"])[len(head) :]
        for row in _rows(reader, "SELECT DISTINCT run_id FROM spend")
        if str(row["run_id"]).startswith(head)
    }


def recorded_tenant_caps(reader: ReadStore) -> dict[str, float]:
    """Each tenant's cap as its latest wrapped or SDK run recorded it (``record_cap``).

    That is the cap the run's code set, in a ``Policy`` or the policy file, which a server
    started without that code cannot read anywhere else. A cap with a window comes back as a
    ``Cap`` with its ``per``.
    """

    found: dict[str, float] = {}
    for row in _rows(
        reader,
        f"SELECT key, result FROM idempotency WHERE {KEY_STARTS}",
        prefix_range(TENANT_CAP_HEAD),
    ):
        body = _json(row["result"])
        cap = body.get("cap")
        if isinstance(cap, int | float) and not isinstance(cap, bool) and cap > 0:
            per = body.get("per")
            found[str(row["key"])[len(TENANT_CAP_HEAD) :]] = (
                Cap(float(cap), per=per) if per in ("day", "month") else float(cap)
            )
    return found


def _rows(reader: ReadStore, sql: str, params: tuple[object, ...] = ()) -> list[Row]:
    try:
        return reader.fetchall(sql, params)
    except Exception as err:
        if missing_relation(err):
            return []
        raise


def _json(raw: object) -> dict[str, Any]:
    try:
        loaded = json.loads(str(raw or ""))
    except ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _int(value: object) -> int | None:
    return int(value) if isinstance(value, int | float) else None


def _ns(value: int | None) -> datetime | None:
    return None if value is None else datetime.fromtimestamp(value / 1e9, UTC)


def _when(value: object) -> datetime | None:
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)
