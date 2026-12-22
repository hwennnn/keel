"""Render the dashboard: an overview, a run list and a page per run.

Each page is one HTML document with its own style and script and nothing from another host.
The markup is in the templates of ``keel.serve.ui`` (``layout``), which escape every value
from the store and place nothing with a style attribute, so the policy ``page_headers`` sends
names the page's one script and one style and no more.

The overview and the run list are here. The page for one run, with its trace, is in
``keel.serve.ui``; the names below keep their old import path.
"""

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from urllib.parse import urlencode

from keel._clock import utcnow
from keel.ops.health import DEFAULT_STALE_MINUTES
from keel.ops.overview import RunLine, Scan, TenantRow, filter_runs
from keel.serve.ui.layout import OVERVIEW_PAGE, RUN_PAGE, RUNS_PAGE, document, page_headers
from keel.serve.ui.parts import _clip, _redact, _relative
from keel.serve.ui.trace import step_title
from keel.spend.caps import window_words

__all__ = [
    "LIST_LIMIT",
    "OVERVIEW_PAGE",
    "RUNS_PAGE",
    "RUN_PAGE",
    "page_headers",
    "render_overview",
    "render_runs",
    "tenant_filter",
]

# How many runs one page of the run list shows.
LIST_LIMIT = 50


def render_overview(
    scan: Scan,
    tenants: Sequence[TenantRow],
    *,
    now: datetime | None = None,
    stale_after: float = DEFAULT_STALE_MINUTES,
) -> str:
    """The overview: counts by status, approvals a person owes, spend per tenant against
    its cap, and the runs that were refused or failed lately.

    The head says when ``keel runs tick`` last read the store. Past ``stale_after`` minutes
    it is a warning, as ``keel runs health`` would fail."""

    moment = now or utcnow()
    asked = [line for line in scan.runs if line.waiting_kind == "approval"]
    asked.sort(key=lambda line: (line.deadline or datetime.max.replace(tzinfo=UTC), line.run_id))
    # A run whose approval was decided, or whose deadline passed, moves at its next start
    # (``RunLine.ready``): nobody is owed a decision on it.
    waiting = [line for line in asked if not line.ready]
    decided = [line for line in asked if line.ready]
    stopped = [line for line in scan.runs if line.problem_kind]
    stopped.sort(key=lambda line: line.problem_at or datetime.min.replace(tzinfo=UTC), reverse=True)
    return document(
        "overview.html",
        "Overview",
        "overview",
        scan=scan,
        now=moment,
        counted=_scan_notice(scan),
        tick=_tick(scan.last_tick, moment, stale_after),
        stale_after=stale_after,
        holds=scan.stuck_holds,
        held=sum(hold.cost_usd for hold in scan.stuck_holds),
        runs=scan.runs,
        tiles=_tiles(scan.runs),
        waiting=[(line, _asked(line), _call_summary(line.waiting_call)) for line in waiting],
        STATUS_HINTS=_STATUS_HINTS,
        decided=decided,
        tenants=tenants,
        stopped=stopped[:12],
        lines=_lines(scan.runs[:8], moment),
        list_href=_list_href,
        window_words=window_words,
        PROBLEM_WORDS=_PROBLEM_WORDS,
        NO_TENANT=_NO_TENANT_VALUE,
    )


def render_runs(
    scan: Scan,
    *,
    status: str = "",
    tenant: str | None = None,
    query: str = "",
    offset: int = 0,
    limit: int = LIST_LIMIT,
    now: datetime | None = None,
) -> str:
    """The run list, filtered by status, tenant and text, one page of ``limit`` runs."""

    moment = now or utcnow()
    found = filter_runs(scan.runs, status=status, tenant=tenant, query=query)
    offset = max(0, offset)
    shown = found[offset : offset + limit]
    statuses = sorted({line.status for line in scan.runs if line.status} | {status} - {""})
    if any(line.paused for line in scan.runs) and "paused" not in statuses:
        statuses.append("paused")
    names = sorted(
        {line.tenant for line in scan.runs} | ({tenant} if tenant is not None else set())
    )
    kept = {"status": status, "tenant": _tenant_value(tenant), "q": query}
    links = []
    if offset > 0:
        links.append(("Previous", _list_href(kept, max(0, offset - limit))))
    if offset + len(shown) < len(found):
        links.append(("Next", _list_href(kept, offset + len(shown))))
    return document(
        "runs.html",
        "Runs",
        "runs",
        scan=scan,
        now=moment,
        status=status,
        tenant=tenant,
        query=query,
        statuses=statuses,
        names=names,
        lines=_lines(shown, moment),
        first=offset + 1 if shown else 0,
        last=offset + len(shown),
        found=len(found),
        counted=_scan_notice(scan),
        links=links,
        NO_TENANT=_NO_TENANT_VALUE,
    )


# The ``tenant`` query value for runs that have no tenant; a tenant id cannot hold a slash.
_NO_TENANT_VALUE = "/none"


def tenant_filter(value: str) -> str | None:
    """The tenant a ``?tenant=`` value names: None for any, ``""`` for runs with none."""

    if not value:
        return None
    return "" if value == _NO_TENANT_VALUE else value


def _tenant_value(tenant: str | None) -> str:
    if tenant is None:
        return ""
    return tenant or _NO_TENANT_VALUE


def _list_href(kept: Mapping[str, str], offset: int = 0) -> str:
    params = {name: value for name, value in kept.items() if value}
    if offset:
        params["offset"] = str(offset)
    return RUNS_PAGE + ("?" + urlencode(params) if params else "")


# The overview and the run list.


_TILE_ORDER = (
    "waiting",
    "running",
    "queued",
    "interrupted",
    "failed",
    "denied",
    "cancelled",
    "done",
)
_ALWAYS = ("waiting", "failed", "done")


def _tiles(runs: Sequence[RunLine]) -> list[tuple[str, int, int]]:
    """One tile per status, ``(status, runs, paused)``, so the tiles add up to the runs. A
    paused run keeps its status: the tile of that status says how many of its runs are paused."""

    counts: dict[str, int] = {}
    paused: dict[str, int] = {}
    for line in runs:
        counts[line.status] = counts.get(line.status, 0) + 1
        if line.paused:
            paused[line.status] = paused.get(line.status, 0) + 1
    words = [word for word in _TILE_ORDER if counts.get(word) or word in _ALWAYS]
    words += sorted(word for word in counts if word and word not in _TILE_ORDER)
    return [(word, counts.get(word, 0), paused.get(word, 0)) for word in words]


# What each status means, shown when the pointer is on its tile.
_STATUS_HINTS = {
    "waiting": "Waiting for a person to approve or deny, for a signal, or for a time.",
    "running": "A program is running it now.",
    "queued": "Set to start again and not started yet.",
    "interrupted": "The program running it stopped part-way. It continues from where it "
    "stopped the next time it is started.",
    "failed": "It stopped on an error, a spend cap or a loop limit, and is not done.",
    "denied": "A person denied an approval, or the allow list refused a call, so it stopped.",
    "cancelled": "Someone cancelled it. It makes no further call.",
    "done": "Every step finished.",
}


def _asked(line: RunLine) -> str:
    """The approval a run waits on as its run page names it: a wrapped loop's
    ``review.send.0`` reads ``review of send``, and a step list's step keeps its name."""

    title, what = step_title(line.waiting_step, "approval", loop=not line.task)
    return " ".join(part for part in (title, what) if part)


def _call_summary(call: Mapping[str, object] | None) -> list[tuple[str | None, str]]:
    """The tool and a short form of its arguments, or what ``shows=`` gave, under a request
    in the overview, as ``(tool, text)``. The call is already masked broadly
    (``RunLine.waiting_call``)."""

    parts: list[tuple[str | None, str]] = []
    if call and isinstance(call.get("tool"), str):
        # Text as it was written: a name in another script is not shown as ``\u`` codes.
        arguments = json.dumps(
            call.get("arguments") or {}, sort_keys=True, default=str, ensure_ascii=False
        )
        parts.append((str(call["tool"]), " " + _clip(arguments, 90)))
    if call and isinstance(call.get("shows"), dict):
        shown = json.dumps(call["shows"], sort_keys=True, default=str, ensure_ascii=False)
        parts.append((None, "shows " + _clip(shown, 90)))
    return parts


_PROBLEM_WORDS = {
    "cap": "spend cap",
    "limit": "loop limit",
    "failed": "failed",
    "refused": "refused by the allow list",
    "denied": "denied by a person",
}


def _lines(lines: Sequence[RunLine], now: datetime) -> list[tuple[RunLine, str, str]]:
    """Each run of a run table, with what it was given (masked broadly) and a note."""

    rows = []
    for line in lines:
        given = ", ".join(f"{name}: {value}" for name, value in line.input.items())
        note = ""
        if line.waiting_step and line.ready and line.waiting_kind == "approval":
            note = "decided, goes on at its next start"
        elif line.waiting_step:
            note = "on " + line.waiting_step
            if line.deadline is not None:
                note += ", due " + _relative(line.deadline, now)
        elif line.problem:
            note = _clip(line.problem, 90)
        rows.append((line, _clip(_redact(given) or line.title, 80), note))
    return rows


def _tick(ticked: datetime | None, now: datetime, stale_after: float) -> dict[str, object] | None:
    """``Last tick 3 min ago``, and whether it is stale: older than ``stale_after`` minutes."""

    if ticked is None:
        return None
    minutes = max((now - ticked).total_seconds() / 60.0, 0.0)
    said = f"Last tick {int(minutes)} min ago" if minutes >= 1 else "Last tick under a minute ago"
    return {"said": said, "stale": minutes > stale_after}


def _scan_notice(scan: Scan) -> str:
    if scan.total <= len(scan.runs):
        return ""
    return f" · reading the first {len(scan.runs)}"
