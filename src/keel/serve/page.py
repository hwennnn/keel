"""Render the dashboard: an overview, a run list and a page per run.

Each page is one HTML document with its own style and script and nothing from another host.
The markup is in the templates of ``keel.serve.ui`` (``layout``), which escape every value
from the store and place nothing with a style attribute, so the policy ``page_headers`` sends
names the page's one script and one style and no more.

The overview and the run list are here. The page for one run, with its trace, is in
``keel.serve.ui``; the names below keep their old import path.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode

from keel._clock import utcnow
from keel.ops.health import DEFAULT_STALE_MINUTES
from keel.ops.overview import RunLine, Scan, TenantRow, filter_runs
from keel.serve.ui.layout import OVERVIEW_PAGE, RUN_PAGE, RUNS_PAGE, document, page_headers
from keel.serve.ui.parts import _clip, _first_line, _redact, _relative
from keel.serve.ui.trace import step_title
from keel.spend.caps import window_words

__all__ = [
    "LIST_LIMIT",
    "bare_failure",
    "bare_failures",
    "overview_lines",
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
# How many stopped runs, and how many of the latest runs, the overview lists.
STOPPED = 8
LATEST = 10
# An approval's summary in the overview: this many values, each one line this long at most.
_ARGS = 4
_ARG_CHARS = 140


def render_overview(
    scan: Scan,
    tenants: Sequence[TenantRow],
    *,
    now: datetime | None = None,
    stale_after: float = DEFAULT_STALE_MINUTES,
    why: Mapping[str, str] | None = None,
    store_notice: str | None = None,
    unread: str = "",
) -> str:
    """The overview: counts by status, approvals a person owes, spend per tenant against
    its cap, the runs that were refused or failed lately with the reason, and the latest
    runs by status alone.

    The head says when ``keel runs tick`` last read the store. Past ``stale_after`` minutes
    it is a warning, as ``keel runs health`` would fail. ``why`` gives, by run id, the words
    for a stopped run whose ``RunLine.problem`` is only an error's name (``failed_words``).
    ``store_notice`` is a fault of the store itself, shown above everything else. ``unread``
    says why no store was read, and stands where the count of runs would: a store that is
    not there has no runs to count."""

    moment = now or utcnow()
    waiting, decided = _approvals(scan)
    stopped = _stopped(scan)
    return document(
        "overview.html",
        "Overview",
        "overview",
        scan=scan,
        now=moment,
        store_notice=store_notice,
        unread=unread,
        counted=_scan_notice(scan),
        tick=_tick(scan.last_tick, moment, stale_after),
        stale_after=stale_after,
        holds=scan.stuck_holds,
        held=sum(hold.cost_usd for hold in scan.stuck_holds),
        runs=scan.runs,
        tiles=_tiles(scan.runs),
        waiting=[(line, _asked(line), _call_lines(line.waiting_call)) for line in waiting],
        STATUS_HINTS=_STATUS_HINTS,
        decided=decided,
        tenants=tenants,
        stopped=[
            (line, (why or {}).get(line.run_id) or line.problem) for line in stopped[:STOPPED]
        ],
        more_stopped=max(0, len(stopped) - STOPPED),
        latest=scan.runs[:LATEST],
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
    why: Callable[[RunLine], str] | None = None,
    search: Callable[[list[RunLine], str], list[RunLine]] | None = None,
    detail: Callable[[list[RunLine]], list[RunLine]] | None = None,
) -> str:
    """The run list, filtered by status, tenant and text, one page of ``limit`` runs.

    ``why`` gives the words for a shown run that ``bare_failure`` is true of. For a brief
    scan (``scan(brief=True)``), ``search`` finds the runs a text matches and ``detail`` reads
    the shown page in full (``keel.ops.overview.search`` and ``detail``)."""

    moment = now or utcnow()
    if search is not None and query.strip():
        found = search(filter_runs(scan.runs, status=status, tenant=tenant), query)
    else:
        found = filter_runs(scan.runs, status=status, tenant=tenant, query=query)
    offset = max(0, offset)
    shown = found[offset : offset + limit]
    if detail is not None:
        shown = detail(shown)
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
        lines=_lines(shown, moment, why),
        first=offset + 1 if shown else 0,
        last=offset + len(shown),
        found=len(found),
        counted=_scan_notice(scan),
        links=links,
        NO_TENANT=_NO_TENANT_VALUE,
    )


def _approvals(scan: Scan) -> tuple[list[RunLine], list[RunLine]]:
    """The runs that wait on an approval: those a person owes a decision, then those whose
    decision is stored or whose deadline passed, which move at their next start
    (``RunLine.ready``). Soonest deadline first."""

    asked = [line for line in scan.runs if line.waiting_kind == "approval"]
    asked.sort(key=lambda line: (line.deadline or datetime.max.replace(tzinfo=UTC), line.run_id))
    return [line for line in asked if not line.ready], [line for line in asked if line.ready]


def overview_lines(scan: Scan) -> list[RunLine]:
    """The runs ``render_overview`` shows more of than a brief line has: every approval that
    waits, the stopped runs it lists and the latest runs. A caller that scanned briefly reads
    these in full first (``keel.ops.overview.detailed``)."""

    waiting, decided = _approvals(scan)
    shown = {
        line.run_id: line
        for line in (*waiting, *decided, *_stopped(scan)[:STOPPED], *scan.runs[:LATEST])
    }
    return list(shown.values())


def bare_failures(scan: Scan) -> list[RunLine]:
    """The failed runs the overview lists whose ``problem`` is only an error's name: a
    wrapped run keeps the words of an error its own code raised on the failed try. Their
    report has them (``keel.serve.ui.run.failed_words``), for ``render_overview(why=)``."""

    return [line for line in _stopped(scan)[:STOPPED] if bare_failure(line)]


def bare_failure(line: RunLine) -> bool:
    """True for a failed run whose ``problem`` is an error's name and nothing more."""

    return line.problem_kind == "failed" and ": " not in line.problem


def _stopped(scan: Scan) -> list[RunLine]:
    """The runs that were refused or failed, the newest stop first."""

    stopped = [line for line in scan.runs if line.problem_kind]
    stopped.sort(key=lambda line: line.problem_at or datetime.min.replace(tzinfo=UTC), reverse=True)
    return stopped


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


def _asked(line: RunLine) -> tuple[str, str]:
    """The approval a run waits on, as ``(name, of)``: a wrapped loop's ``review.send.0`` is
    ``("review", "of send")`` as its run page names it, and a step list's step keeps its
    name. A step list's approval has no call of its own, so ``of`` says whose step it is."""

    title, what = step_title(line.waiting_step, "approval", loop=not line.task)
    if line.task and not what:
        given = ", ".join(f"{name}: {value}" for name, value in line.input.items())
        what = f"a step of {line.task}" + (f" · {_clip(_redact(given), 60)}" if given else "")
    return title, what


def _call_lines(call: Mapping[str, object] | None) -> dict[str, Any] | None:
    """The call an approval decides on, for a request in the overview: its ``tool``, then its
    arguments and what ``shows=`` gave as ``(name, value)`` lines, in the order they were
    given. Each value is one line, cut at a word. Past ``_ARGS`` lines, ``more`` counts the
    rest. None when there is no call. The call is already masked broadly
    (``RunLine.waiting_call``): this only lays it out."""

    if not call:
        return None
    tool = str(call["tool"]) if isinstance(call.get("tool"), str) else None
    arguments = call.get("arguments") if tool is not None else None
    shows = call.get("shows")
    if tool is None and not isinstance(shows, dict):
        return None
    args = _value_lines(arguments)
    shown = _value_lines(shows)
    kept = args[:_ARGS]
    kept_shown = shown[: _ARGS - len(kept)]
    return {
        "tool": tool,
        "args": kept,
        "shows": kept_shown,
        # ``shows=`` was given, even when no line of it fits.
        "has_shows": isinstance(shows, dict),
        "more": len(args) + len(shown) - len(kept) - len(kept_shown),
    }


def _value_lines(values: object) -> list[tuple[str, str]]:
    if not isinstance(values, Mapping):
        return []
    lines = []
    for name, value in values.items():
        if isinstance(value, str):
            text = value
        else:
            # Text as it was written: a name in another script is not shown as ``\u`` codes.
            text = json.dumps(value, default=str, ensure_ascii=False)
        lines.append((str(name), _first_line(text, _ARG_CHARS)))
    return lines


_PROBLEM_WORDS = {
    "cap": "spend cap",
    "limit": "loop limit",
    "failed": "failed",
    "refused": "refused by the allow list",
    "denied": "denied by a person",
}


def _lines(
    lines: Sequence[RunLine], now: datetime, why: Callable[[RunLine], str] | None = None
) -> list[tuple[RunLine, str, str]]:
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
            said = why(line) if why is not None and bare_failure(line) else ""
            note = _clip(said or line.problem, 90)
        rows.append((line, _clip(_redact(given) or line.title, 80), note))
    return rows


def _tick(ticked: datetime | None, now: datetime, stale_after: float) -> dict[str, object] | None:
    """``Last tick 3 min ago``, and whether it is stale: older than ``stale_after`` minutes."""

    if ticked is None:
        return None
    minutes = max((now - ticked).total_seconds() / 60.0, 0.0)
    said = f"Last tick {int(minutes)} min ago" if minutes >= 1 else "Last tick under a minute ago"
    return {"said": said, "stale": minutes > stale_after, "at": ticked}


def _scan_notice(scan: Scan) -> str:
    """Words for a scan that ``scan(limit=)`` cut; the dashboard reads every run."""

    if scan.total <= len(scan.runs):
        return ""
    return f" · reading the newest {len(scan.runs)}"
