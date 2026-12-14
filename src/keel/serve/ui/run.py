"""The page for one run: what it is, what it waits on, what to do, and its trace.

Under the head and the actions, four tabs: Trace (the tree beside a waterfall, with a panel
for the selected node), Events (everything that happened, in order), Report (the text of
``keel runs report``) and JSON (the run's records). While the run is live the page checks
``GET /runs/<id>/cursor`` and redraws itself when the run changes.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, ClassVar
from urllib.parse import quote

from keel._clock import utcnow
from keel._money import usd
from keel.api import SpendMeasure
from keel.ops.overview import RunLine
from keel.ops.readmodel import RunGraph, redact_shown
from keel.ops.report import RunReport, render_report
from keel.runtime.secret_names import ApprovalView
from keel.runtime.status import child_runs_words
from keel.serve.ui.detail import render_panels
from keel.serve.ui.events import render_events
from keel.serve.ui.layout import RUN_PAGE, RUNS_PAGE, document
from keel.serve.ui.parts import _clip, _parse, _redact, _stamp, report_html, took
from keel.serve.ui.trace import (
    _STEP_TONE,
    _STEP_WORDS,
    LIVE,
    build_trace,
    not_a_step,
    step_rows,
)
from keel.serve.ui.waterfall import render_trace
from keel.spend.caps import cap_window

__all__ = ["RunPage", "render_page", "run_actions", "step_rows"]


@dataclass(frozen=True)
class RunPage:
    """One page of the run list beside a run: ``lines`` from ``offset``, of ``total`` runs."""

    lines: tuple[RunLine, ...] = ()
    total: int = 0
    offset: int = 0
    # How many runs one page of the list holds.
    limit: ClassVar[int] = 100


def render_page(
    runs: RunPage,
    graph: RunGraph | None,
    *,
    missing: bool = False,
    report: RunReport | None = None,
    tenant: str = "",
    task: str = "",
    opened: datetime | None = None,
    tenant_spend: float | None = None,
    tenant_cap: float | None = None,
    now: datetime | None = None,
    spend: Sequence[Mapping[str, Any]] = (),
    step_list: bool | None = None,
    cursor: str = "",
    approvals: Mapping[str, Any] | None = None,
    targets: Sequence[tuple[str, str]] | None = None,
) -> str:
    """The page for one run, with the run list beside it.

    Each run in the list opens ``/ui/runs/<id>``, and the pager keeps the selected run and
    moves the list by ``?offset=``. ``report`` is the run's ``run_report``: with it the page
    shows the trace, the events, approvals, refusals, operator actions and the report
    text; without it, the stored blocks and the spend. ``opened`` is when the run first
    started. ``tenant_spend`` and ``tenant_cap`` are what the run's tenant has spent across
    its runs and the cap on that, each None when unknown. ``spend`` is the run's spend rows,
    for tokens and the Spend tab of each step. ``step_list`` is False for a wrapped loop or an
    agent SDK run; None reads it from ``task`` (a run with a task name has a step list).
    ``cursor`` is the run's ``GET /runs/<id>/cursor`` value when the page was drawn.
    ``approvals`` holds each approval request's call as the approver sees it
    (``keel.ops.readmodel.approval_calls``, ``mask_for_approval``): the approval panel and an
    approval's Input tab show those arguments and reads, and everything else on the page is
    masked broadly (``mask_secrets``). Without it, the calls are shown as the report masks
    them, broadly. ``targets`` is each ``(step, request)`` the run waits on for a decision, as
    stored (``keel.ops.readmodel.decision_targets``): the Approve and Deny buttons send these,
    never a step name the page shows masked.
    """

    moment = now or utcnow()
    run_id = graph.run_id if graph is not None else ""
    values: dict[str, Any] = {}
    payload = "null"
    if graph is not None:
        payload = json.dumps(redact_shown(graph.as_dict())).replace("<", "\\u003c")
        if not missing:
            values = _run_main(
                graph,
                report,
                tenant,
                task,
                opened,
                moment,
                tenant_spend,
                tenant_cap,
                spend=spend,
                step_list=bool(task) if step_list is None else step_list,
                cursor=cursor,
                approvals=approvals,
                targets=targets,
            )
    return document(
        "run.html",
        run_id or "Runs",
        "runs",
        payload,
        runs=runs,
        run_id=run_id,
        pager=_pager(runs, run_id),
        missing=missing,
        graph=graph,
        **values,
    )


def _run_main(
    graph: RunGraph,
    report: RunReport | None,
    tenant: str,
    task: str,
    opened: datetime | None,
    now: datetime,
    tenant_spend: float | None = None,
    tenant_cap: float | None = None,
    *,
    spend: Sequence[Mapping[str, Any]] = (),
    step_list: bool = True,
    cursor: str = "",
    approvals: Mapping[str, Any] | None = None,
    targets: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """What the page of a run shows, for ``run.html``."""

    root = graph.nodes[0] if graph.nodes else None
    status = str(report["status"]) if report is not None else (root.status if root else "")
    given = ""
    if report is not None and report["input"]:
        given = _clip(_redact(", ".join(f"{k}: {v}" for k, v in report["input"].items())), 120)
    charged = graph.spend.reserved_usd + graph.spend.settled_usd
    values: dict[str, Any] = {
        "report": report,
        "trace": None,
        "status": status,
        "live": status in LIVE and report is not None,
        "paused": report["paused"] if report is not None else "",
        "tenant": tenant,
        "task": task,
        "step_list": step_list,
        "opened": opened,
        "now": now,
        "given": given,
        "cursor": cursor,
        "charged": charged,
        "tenant_spend": tenant_spend,
        "tenant_cap": tenant_cap,
        "in_code": _tenant_stopped(report, tenant),
        "window_note": _window_note(tenant_cap) if tenant_cap is not None else "",
        "ledger": _spend_line(graph.spend),
        "blocks": [(node, _block_meta(node)) for node in graph.nodes],
    }
    if report is None:
        return values
    trace = build_trace(report, graph, opened=opened, now=now, spend=spend, step_list=step_list)
    values.update(_actions(report, trace, step_list, targets))
    values.update(_banners(report, approvals))
    values.update(
        trace=trace,
        stats=_stats(trace, report),
        trace_html=render_trace(trace),
        panels=render_panels(
            trace, report, spend, input_value=report["input"], approvals=approvals
        ),
        events=render_events(report, trace),
        approvals=_approval_rows(report, approvals),
        refusals=_refusals(report),
        audit=_audit(report),
        report_html=report_html(_redact(render_report(report))),
    )
    return values


def _stats(trace: Mapping[str, Any], report: RunReport) -> list[tuple[str, str, str]]:
    """The run at a glance: how long, what it cost of its cap, tokens, steps and tries."""

    root = trace["nodes"][0]
    steps = [node for node in trace["nodes"] if node["depth"] == 1]
    cap = report["spend"]["spend_cap"]
    failed = sum(1 for node in steps if node["tone"] in ("error", "denied", "timed_out"))
    replayed = sum(1 for node in steps if "replayed" in node["marks"])
    waited = sum(
        float(node["took"] or 0.0) for node in steps if node["kind"] in ("approval", "wait")
    )
    tries = int(root["tries"])
    steps_note = f"{tries} {'try' if tries == 1 else 'tries'}"
    if failed:
        steps_note += f" · {failed} failed or refused"
    if replayed:
        steps_note += f" · {replayed} replayed"
    tokens = "—"
    tokens_note = "none reported"
    if root["tokens_in"] is not None:
        tokens = f"{root['tokens_in'] + root['tokens_out']:,}"
        tokens_note = f"{root['tokens_in']:,} in · {root['tokens_out']:,} out"
    return [
        (
            "Took",
            took(root["took"], estimated=bool(root["estimated"])),
            ("waiting on a person " + took(waited)) if waited else "",
        ),
        (
            "Cost",
            usd(float(root["cost"])),
            ("of " + usd(cap) + " cap") if cap is not None else "no cap on this run",
        ),
        ("Tokens", tokens, tokens_note),
        ("Steps", str(len(steps)), steps_note),
    ]


def run_actions(
    report: RunReport, trace: Mapping[str, Any], step_list: bool
) -> tuple[list[tuple[str, bool, str]], list[tuple[str, str]], str]:
    """What an operator can do to the run: ``([(verb, enabled, why not)], retry steps,
    pending approval)``.

    The rules are the routes' own: an approval is decided only while the run waits on it,
    and only a failed or denied run is retried from a step.
    """

    status = str(report["status"])
    paused = bool(report["paused"])
    pending = [
        str(step["name"])
        for step in report["steps"]
        if step.get("kind") == "approval" and step.get("status") == "pending"
    ]
    over = status in ("done", "cancelled")
    out: list[tuple[str, bool, str]] = []
    decide = status == "waiting" and bool(pending)
    nothing = (
        "The run waits on a signal, not on a person."
        if status == "waiting"
        else "Nothing is waiting on an approval."
    )
    out.append(("approve", decide, "" if decide else nothing))
    out.append(("deny", decide, "" if decide else nothing))
    if paused:
        out.append(("pause", False, "Already paused."))
    elif over:
        out.append(("pause", False, f"The run is {status}: there is no next step to stop."))
    else:
        out.append(("pause", True, ""))
    out.append(("resume", paused, "" if paused else "The run is not paused."))
    if over:
        out.append(("cancel", False, f"The run is already {status}."))
    else:
        out.append(("cancel", True, ""))
    steps = _retry_steps(report, trace, step_list)
    if status not in ("failed", "denied"):
        why = f"Only a failed or denied run is retried from a step. This run is {status}."
        out.append(("retry", False, why))
    elif not steps:
        out.append(("retry", False, "No step of this run can be run again."))
    else:
        out.append(("retry", True, ""))
    return out, steps, pending[0] if pending else ""


def _retry_steps(
    report: RunReport, trace: Mapping[str, Any], step_list: bool
) -> list[tuple[str, str]]:
    """``(stored name, what the page calls it)`` for each step a retry can start from."""

    titles = {str(node["key"]): node for node in trace["nodes"] if node["depth"] == 1}
    found = []
    for step in report["steps"]:
        name = str(step["name"])
        kind = str(step.get("kind") or "")
        if not_a_step(step) or step.get("status") in (None, "", "started", "skipped"):
            continue
        if not step_list and kind in ("approval", "wait"):
            # A loop's approval is asked again when its tool call runs again.
            continue
        node = titles.get(name)
        title = str(node["name"]) if node is not None else name
        found.append((name, title if step_list else f"{title} ({kind})"))
    return found


_ACT_LABEL = {
    "approve": "Approve",
    "deny": "Deny",
    "pause": "Pause",
    "resume": "Resume",
    "cancel": "Cancel",
    "retry": "Retry from",
}
_ACT_TONE = {"approve": "go", "cancel": "stop"}
_ACT_ASK = {
    "deny": "Deny this approval? The run stops.",
    "cancel": "Cancel this run?",
}


def _actions(
    report: RunReport,
    trace: Mapping[str, Any],
    step_list: bool,
    targets: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """The buttons of the Actions card, the steps a retry can start from, and whether the run
    waits on a request a person can decide now (its Approve and Deny then show in the banner
    too)."""

    rules, steps, pending = run_actions(report, trace, step_list)
    failed = report["failed"]
    first = str(failed["step"]) if failed is not None and failed.get("step") else ""
    if not first:
        refused = [
            str(item["name"])
            for item in report["steps"]
            if item.get("status") in ("denied", "error")
        ]
        first = refused[0] if refused else ""
    allowed = {verb: (enabled, why) for verb, enabled, why in rules}
    asked = next(
        (
            str(item.get("request") or "")
            for item in report["steps"]
            if item.get("name") == pending and item.get("status") == "pending"
        ),
        "",
    )
    if targets is not None:
        # The step and request as stored, never the step name the report shows: broad masking
        # may have changed it, and a decision on that name is refused. The page's request id
        # picks the one it shows, when the run waits on more than one.
        pending, asked = next(
            (target for target in targets if target[1] == asked),
            targets[0] if targets else ("", ""),
        )
    acts = {}
    for verb, label in _ACT_LABEL.items():
        enabled, why = allowed[verb]
        decides = verb in ("approve", "deny")
        acts[verb] = {
            "verb": verb,
            "label": label,
            "enabled": enabled,
            "why": why,
            # The request id an approve or deny sends: refused if the request was asked again
            # since the page was drawn.
            "step": pending if decides else "",
            "request": asked if decides else "",
            "tone": _ACT_TONE.get(verb, ""),
            "ask": _ACT_ASK.get(verb, ""),
            "tip": "" if enabled or not why else why,
        }
    return {
        "acts": acts,
        "decide": allowed["approve"][0] and bool(asked),
        "retry_steps": steps,
        "retry_first": first,
    }


def call_line(asked: Mapping[str, Any], limit: int | None = None) -> dict[str, str | None] | None:
    """An approval request's call, for ``Call: tool {arguments}`` and ``Shows: {...}`` (what
    ``shows=`` gave), or None when it has neither. The approver's view (``ApprovalView``) is
    shown as it is; a call from the report is masked broadly. ``limit`` cuts each part to that
    many characters.
    """

    view = isinstance(asked, ApprovalView)

    def text(value: object) -> str:
        said = json.dumps(value, sort_keys=True, default=str)
        said = said if view else _redact(said)
        return said if limit is None else _clip(said, limit)

    tool = None if asked.get("tool") is None else str(asked.get("tool"))
    shows = text(asked["shows"]) if isinstance(asked.get("shows"), dict) else None
    if tool is None and shows is None:
        return None
    return {"tool": tool, "arguments": text(asked.get("arguments")), "shows": shows}


def _banners(report: RunReport, approvals: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """What the banners above the run say: why it is paused, what it waits on, why it failed
    and why its last queued start was refused."""

    out: dict[str, Any] = {
        "paused_why": _redact(str(report["paused"])) if report["paused"] else "",
        "waiting": None,
        "failed": None,
        "refusal": "",
    }
    status = report["status"]
    pending = [step for step in report["steps"] if step.get("status") == "pending"]
    if status == "waiting" and pending:
        step = pending[0]
        asked = (approvals or {}).get(str(step["name"]), step.get("call"))
        out["waiting"] = {
            "name": str(step["name"]),
            "wait": str(step.get("wait") or ""),
            "call": call_line(asked, limit=600) if isinstance(asked, dict) else None,
        }
    failed = report["failed"]
    if status == "failed" and failed is not None:
        where = f"{failed['step']} raised " if failed.get("step") else ""
        # A wrapped run keeps the text of an error its own code raised to itself: the
        # failed step's try below has it. Then only the error's name is shown here.
        words = ": ".join(part for part in (failed.get("error"), failed["message"]) if part)
        said = _redact(f"{where}{words}")
        headline = "Failed."
        if report["stopped_by_cap"]:
            said = said.rstrip(".") + ". Nothing more is charged while the cap is full."
            headline = "Stopped at a spend cap."
        elif report.get("stopped_by_limit"):
            headline = "Stopped at a loop limit."
        out["failed"] = {"headline": headline, "said": said}
    refusal = report["last_refusal"]
    if refusal is not None:
        out["refusal"] = _redact(f"{refusal['error']}: {refusal['message']}")
    return out


def _tenant_stopped(report: RunReport | None, tenant: str) -> bool:
    """True when the run stopped at its tenant's cap: the cap exists, set somewhere."""

    if report is None or not tenant or not report["stopped_by_cap"]:
        return False
    failed = report["failed"]
    return failed is not None and f"tenant {tenant} " in failed["message"]


def _window_note(cap: float) -> str:
    """How a cap counts: ``" a day (UTC), spent today"``, or across all runs for no window."""

    per = cap_window(cap)
    if per == "day":
        return " a day (UTC) · spent today across its runs"
    if per == "month":
        return " a month (UTC) · spent this month across its runs"
    return " across its runs"


def _spend_line(spend: SpendMeasure) -> str:
    cap = "no cap" if spend.spend_cap is None else f"cap {usd(spend.spend_cap)}"
    parts = [f"reserved {usd(spend.reserved_usd)}", f"settled {usd(spend.settled_usd)}", cap]
    if spend.child_runs:
        words = child_runs_words(
            spend.own.charged_usd, spend.with_children.charged_usd, spend.child_runs
        )
        parts.append(f"total {words}")
    # A bill that came after its worker lost the claim, and calls fenced off: rare, so they
    # are shown only when they happened.
    if spend.late_billed:
        parts.append(f"late bills {spend.late_billed}")
    if spend.fenced:
        parts.append(f"fenced calls {spend.fenced}")
    if spend.over_cap:
        parts.append("over cap")
    return " · ".join(parts)


def _approval_rows(
    report: RunReport, approvals: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    """The run's approvals: who decided, when, and the call each decides on. ``approvals`` are
    the calls as the approver sees them (``keel.ops.readmodel.approval_calls``); the rest of
    the card is masked broadly."""

    rows = []
    for step in report["steps"]:
        if step.get("kind") != "approval":
            continue
        name = str(step["name"])
        status = str(step.get("status") or "")
        decision = next(
            (
                event["value"]
                for event in report["events"]
                if event["field"] == "approval"
                and isinstance(event["value"], dict)
                and event["value"].get("step") == name
            ),
            None,
        )
        decided = None
        if decision is not None:
            decided = {
                "word": "approved" if decision.get("decision") == "approve" else "denied",
                "by": str(decision.get("by")),
                "at": _stamp(_parse(decision.get("at"))),
                "note": _redact(str(decision["note"])) if decision.get("note") else "",
            }
        # What the request asks for: the approver's view (``mask_for_approval``) when the
        # page has it, and else the report's, masked broadly.
        asked = (approvals or {}).get(name, step.get("call"))
        rows.append(
            {
                "name": name,
                "at": _stamp(_parse(step.get("at"))),
                "decision": decided,
                "status": status,
                "tone": _STEP_TONE.get(status, status),
                "word": _STEP_WORDS.get(status, status),
                "wait": str(step.get("wait") or ""),
                "call": call_line(asked) if isinstance(asked, dict) else None,
            }
        )
    return rows


def _refusals(report: RunReport) -> list[tuple[str, str, str]]:
    """Each refused call: ``(step, system and access, why)``."""

    rows = []
    for step in report["steps"]:
        denied = step.get("denied")
        if not denied or step.get("kind") == "approval":
            continue
        where = " ".join(str(part) for part in (denied.get("system"), denied.get("access")) if part)
        rows.append((str(step["name"]), where, _redact(str(denied.get("reason") or ""))))
    return rows


_ACTION_WORDS = {
    "approve": "approved",
    "deny": "denied",
    "cancel": "cancelled the run",
    "pause": "paused the run",
    "resume": "resumed the run",
    "retry": "asked to run again from",
}


def _audit(report: RunReport) -> list[tuple[datetime | None, str, str, str]]:
    """Each operator action: ``(when, who, what they did, note)``."""

    rows = []
    for event in report["events"]:
        value = event["value"] if isinstance(event["value"], dict) else {}
        if event["field"] != "operator_action":
            continue
        action = str(value.get("action"))
        step = f" {value.get('step')}" if value.get("step") else ""
        did = _ACTION_WORDS.get(action, action) + step
        note = _redact(str(value.get("note") or ""))
        rows.append((_parse(event["at"]), str(value.get("by")), did, note))
    return rows


def _block_meta(node: Any) -> str:
    cost = "" if node.cost_usd is None else usd(node.cost_usd)
    ms = node.duration_ms()
    timing = "" if ms is None else f"{ms:.0f} ms"
    return " · ".join(part for part in (node.status, cost, timing) if part)


def _pager(runs: RunPage, run_id: str) -> list[tuple[str, str]] | None:
    """The run list's Previous and Next links, or None when it shows every run."""

    shown = len(runs.lines)
    if runs.total <= shown and runs.offset == 0:
        return None
    links = []
    if runs.offset > 0:
        # Past the end, Previous opens the last page, not the one just before ``offset``.
        last = ((runs.total - 1) // runs.limit) * runs.limit if runs.total > 0 else 0
        back = max(0, min(runs.offset - runs.limit, last))
        links.append(("Previous", _href(run_id, back)))
    if runs.offset + shown < runs.total:
        links.append(("Next", _href(run_id, runs.offset + shown)))
    return links


def _href(run_id: str, offset: int) -> str:
    """The page that shows ``run_id`` with the run list starting at ``offset``."""

    path = RUN_PAGE + quote(run_id, safe="") if run_id else RUNS_PAGE
    if offset or run_id:
        return path + "?offset=" + str(offset)
    return path
