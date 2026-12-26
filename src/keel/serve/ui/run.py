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
from keel._printed import one_line
from keel.api import SpendMeasure
from keel.ops.approval import cut_note, hidden_note
from keel.ops.approval_view import masked_note
from keel.ops.overview import RunLine
from keel.ops.readmodel import RunGraph
from keel.ops.report import RunReport, also_words, full_stop, render_report, was_words
from keel.runtime.secret_names import ApprovalView
from keel.runtime.status import child_runs_words
from keel.runtime.stored_refusal import to_go_on
from keel.serve.ui.detail import Body, _pre, render_panels
from keel.serve.ui.events import render_events
from keel.serve.ui.layout import RUN_PAGE, RUNS_PAGE, document
from keel.serve.ui.parts import _clip, _parse, _redact, _stamp, report_html, took
from keel.serve.ui.trace import (
    _STEP_TONE,
    _STEP_WORDS,
    LIVE,
    build_trace,
    not_a_step,
    step_title,
    stored_decisions,
)
from keel.serve.ui.waterfall import render_trace
from keel.spend.caps import cap_window

__all__ = ["RunPage", "render_page", "run_actions"]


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
    pruned: datetime | None = None,
    queued: str = "",
    report: RunReport | None = None,
    tenant: str = "",
    task: str = "",
    opened: datetime | None = None,
    tenant_spend: float | None = None,
    tenant_cap: float | None = None,
    now: datetime | None = None,
    spend: Sequence[Mapping[str, Any]] = (),
    beside: Sequence[Mapping[str, Any]] = (),
    step_list: bool | None = None,
    cursor: str = "",
    approvals: Mapping[str, Any] | None = None,
    targets: Sequence[tuple[str, str]] | None = None,
) -> str:
    """The page for one run, with the run list beside it.

    Each run in the list opens ``/ui/runs/<id>``, and the pager keeps the selected run and
    moves the list by ``?offset=``. ``missing`` is a run the store does not hold, and
    ``pruned`` is when it was pruned. ``queued`` says that the run is in the queue, and why it
    waits when the store failed under it. ``report`` is the run's ``run_report``: with it the page
    shows the trace, the events, approvals, refusals, operator actions and the report
    text; without it, the stored blocks and the spend. ``opened`` is when the run first
    started. ``tenant_spend`` and ``tenant_cap`` are what the run's tenant has spent across
    its runs and the cap on that, each None when unknown. ``spend`` is the run's spend rows,
    for tokens and the Spend tab of each step. ``beside`` are those of ``report``'s
    ``other_calls``, as ``keel.ops.report.page_report`` gives them. ``step_list`` is False for a
    wrapped loop or an agent SDK run; None reads it from ``task`` (a run with a task name has a
    step list).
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
        payload = json.dumps(_redact(graph.as_dict())).replace("<", "\\u003c")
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
                beside=beside,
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
        pruned=pruned,
        queued=queued,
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
    beside: Sequence[Mapping[str, Any]] = (),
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
    values.update(_banners(report, approvals, step_list=step_list, targets=targets))
    values.update(
        trace=trace,
        stats=_stats(trace, report),
        trace_html=render_trace(trace),
        panels=render_panels(
            trace,
            report,
            spend,
            beside=beside,
            input_value=report["input"],
            approvals=approvals,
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
    # A failure from before a retry is a record, not a step of the run as it is now.
    steps = [n for n in trace["nodes"] if n["depth"] == 1 and n["kind"] != "earlier"]
    cap = report["spend"]["spend_cap"]
    failed = sum(1 for node in steps if node["tone"] in ("error", "denied", "timed_out"))
    replayed = sum(1 for node in steps if "replayed" in node["marks"])
    waited = sum(
        float(node["took"] or 0.0) for node in steps if node["kind"] in ("approval", "wait")
    )
    tries = int(root["tries"])
    steps_note = f"tried {tries} {'time' if tries == 1 else 'times'} in all"
    if failed:
        steps_note += f" · {failed} failed or refused"
    if replayed:
        steps_note += f" · {replayed} read back, not run again"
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


def open_decisions(
    report: RunReport, targets: Sequence[tuple[str, str]] | None = None
) -> dict[str, dict[str, Any]]:
    """Each approval of the run that a person has decided and the run has not taken yet, by
    step name (``stored_decisions``). ``targets`` is what the store says still waits for a
    decision: a request it names is not decided, whatever the events say."""

    asked = {request for _step, request in targets or ()}
    requests = {str(step["name"]): str(step.get("request") or "") for step in report["steps"]}
    return {
        name: decided
        for name, decided in stored_decisions(report).items()
        if requests.get(name, "") not in asked
    }


def _decided_words(decided: Mapping[str, Any]) -> str:
    """``Approved by Dana (ops) on Dec 22, 11:46 UTC``."""

    word = "Approved" if decided["decision"] == "approve" else "Denied"
    return f"{word} by {decided['by']} on {_stamp(_parse(decided['at']))}"


def _next_start(report: RunReport, step_list: bool) -> str:
    """Who starts the run again, for a banner: a run needs a start to move on, and a wrapped
    loop or an agent SDK run is started only by the program that owns it."""

    if report["task"] or step_list:
        # Only these two start it: a queue server's workers take new requests, not a run
        # that waits.
        return (
            "The scheduled job that runs keel runs tick starts it, or a POST /runs with "
            "this run id."
        )
    return (
        "Only the program that owns this run starts it: no button here does, and "
        "keel runs tick skips it. If it does not move, tell the developer who runs it."
    )


def run_actions(
    report: RunReport,
    trace: Mapping[str, Any],
    step_list: bool,
    targets: Sequence[tuple[str, str]] | None = None,
) -> tuple[list[tuple[str, bool, str]], list[tuple[str, str]], str]:
    """What an operator can do to the run: ``([(verb, enabled, why not)], retry steps,
    pending approval)``.

    The rules are the routes' own: an approval is decided only while the run waits on it
    and nobody has decided it, and only a failed or denied run is retried from a step.
    ``targets`` is each ``(step, request)`` the store still waits on a decision for.
    """

    status = str(report["status"])
    paused = bool(report["paused"])
    decided = open_decisions(report, targets)
    pending = [
        str(step["name"])
        for step in report["steps"]
        if step.get("kind") == "approval"
        and step.get("status") == "pending"
        and str(step["name"]) not in decided
    ]
    over = status in ("done", "cancelled")
    out: list[tuple[str, bool, str]] = []
    decide = status == "waiting" and bool(pending)
    nothing = (
        "The run waits on a signal, not on a person."
        if status == "waiting"
        else "Nothing is waiting on an approval."
    )
    if status == "waiting" and decided and not pending:
        # Decided already: the run reads the decision at its next start.
        nothing = (
            f"{_decided_words(next(iter(decided.values())))}. Nothing is left to decide: "
            "the run takes the decision the next time it is started."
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
# Retry asks too, naming the step picked in the list beside it (``{step}``, filled by the
# page's script). What runs again differs: a step list runs every later step again.
_RETRY_ASK = (
    "Run this run again from {step}? That step and every step after it run again, tool "
    "calls included. What happened so far, with the error, stays on record under Events."
)
_RETRY_ASK_LOOP = (
    "Run this run again from {step}? That call is made again the next time the run's "
    "program starts it, and both calls count toward its cap. What happened so far, with the "
    "error, stays on record under Events."
)


def _actions(
    report: RunReport,
    trace: Mapping[str, Any],
    step_list: bool,
    targets: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """The buttons of the Actions card, the steps a retry can start from, and whether the run
    waits on a request a person can decide now (its Approve and Deny then show in the banner
    too)."""

    rules, steps, pending = run_actions(report, trace, step_list, targets)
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
    if targets is not None and pending:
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
    acts["retry"]["ask"] = _RETRY_ASK if step_list else _RETRY_ASK_LOOP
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
        # Text as it was written: a name or a letter in another script is not a ``\u`` code.
        said = json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
        said = said if view else _redact(said)
        # A control character JSON leaves as it is (a right-to-left override, ``0x9b``) is
        # written out, so it cannot reorder what the approver reads.
        said = one_line(said)
        return said if limit is None else _clip(said, limit)

    tool = None if asked.get("tool") is None else str(asked.get("tool"))
    shows = text(asked["shows"]) if isinstance(asked.get("shows"), dict) else None
    if tool is None and shows is None:
        return None
    return {
        "tool": tool,
        "arguments": text(asked.get("arguments")),
        "shows": shows,
        # A value too long to show whole is named before anything clipped (``cut_note``).
        "cut": cut_note(asked),
        # Then where a value's own type keeps it back (``hidden_note``).
        "hidden": hidden_note(asked),
        # And how many values the approval view hid, by argument (``masked_note``).
        "masked": masked_note(asked),
    }


# How much of a waiting call the banner shows before it offers the whole of it.
_CALL_LIMIT = 600


def _banners(
    report: RunReport,
    approvals: Mapping[str, Any] | None = None,
    *,
    step_list: bool = True,
    targets: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """What the banners above the run say: why it is paused, what it waits on, what was
    decided and waits for the next start, why it failed, why it is not running (interrupted,
    queued, denied, cancelled) and why its last queued start was refused."""

    # A run that is over does not go on after a resume, whatever pause it or its tenant has.
    held = report["paused"] and report["status"] not in ("done", "cancelled")
    paused = _redact(full_stop(str(report["paused"]))) if held else ""
    out: dict[str, Any] = {
        # ``Paused by ops-oncall: why``; a tenant's pause reads ``Paused: tenant T paused by``.
        "paused_head": "Paused" if paused.startswith("paused by ") else "Paused:",
        "paused_why": paused.removeprefix("paused ") if paused.startswith("paused by ") else paused,
        "waiting": None,
        "decided": [],
        "failed": None,
        "state": None,
        "refusal": "",
    }
    status = report["status"]
    loop = not step_list
    start = _next_start(report, step_list)
    decided = open_decisions(report, targets) if status == "waiting" else {}
    for name, one in decided.items():
        title, what = step_title(name, "approval", loop=loop)
        approved = one["decision"] == "approve"
        out["decided"].append(
            {
                "tone": "approved" if approved else "denied",
                "headline": f"{_decided_words(one)}.",
                "name": " ".join(part for part in (title, what) if part),
                "note": _redact(one["note"]),
                "next": (
                    "The run goes on the next time it is started."
                    if approved
                    else "The run stops as denied the next time it is started."
                )
                + " "
                + start,
            }
        )
    pending = [
        step
        for step in report["steps"]
        if step.get("status") == "pending" and str(step["name"]) not in decided
    ]
    if status == "waiting" and pending:
        step = pending[0]
        name = str(step["name"])
        asked = (approvals or {}).get(name, step.get("call"))
        person = step.get("kind") == "approval"
        title, what = step_title(name, "approval" if person else "wait", loop=loop)
        call = call_line(asked, limit=_CALL_LIMIT) if isinstance(asked, dict) else None
        whole: list[tuple[str, Body]] = []
        if call is not None and call != call_line(asked):
            # The line above is cut: the whole call, as the Input tab of the approval has it.
            if asked.get("tool") is not None:
                whole.append(("Arguments", _pre(asked.get("arguments"))))
            if isinstance(asked.get("shows"), dict):
                whole.append(("Shows", _pre(asked.get("shows"))))
        out["waiting"] = {
            "name": name,
            "title": " ".join(part for part in (title, what) if part),
            "person": person,
            "wait": str(step.get("wait") or ""),
            "call": call,
            "whole": whole,
        }
    failed = report["failed"]
    if status == "failed" and failed is not None:
        said = failed_words(report, step_list=step_list)
        headline = "Failed."
        if report["stopped_by_cap"]:
            if not to_go_on(failed["message"]):
                said = said.rstrip(".") + ". Nothing more is charged while the cap is full."
            headline = "Stopped at a spend cap."
        elif report.get("stopped_by_limit"):
            headline = "Stopped at a loop limit."
        out["failed"] = {"headline": headline, "said": said}
    out["state"] = _state(report, start)
    refusal = report["last_refusal"]
    if refusal is not None:
        # The words first, then the error's name, as the failed banner reads.
        said = str(refusal["message"]).rstrip(".")
        out["refusal"] = _redact(f"{said} ({refusal['error']}).")
    return out


def failed_words(report: RunReport, *, step_list: bool = True) -> str:
    """Why a failed run failed, as its banner and the overview say it: the step and the
    words, then the error's name for whoever looks it up, as ``send failed: the mail server
    answered 503 (MailDown).`` ``""`` for a run that has not failed."""

    failed = report["failed"]
    if failed is None:
        return ""
    error, message, where = failed.get("error"), failed["message"], failed.get("step")
    if not message:
        # A wrapped run keeps the text of an error its own code raised on the failed
        # step's try, not on the run: the last failed try with that error has it.
        for step in report["steps"]:
            for item in step.get("attempts") or []:
                if item.get("outcome") == "error" and item.get("error") == error:
                    where = where or str(step["name"])
                    message = str(item.get("message") or "")
    if where:
        where = step_title(
            str(where), "tool" if str(where).startswith("tool:") else "model", loop=not step_list
        )[0]
    said = ": ".join(part for part in (f"{where} failed" if where else "", message) if part)
    said = f"{said.rstrip('.')} ({error})." if said and error else (said or str(error or ""))
    return str(_redact(said))


def _state(report: RunReport, start: str) -> dict[str, str] | None:
    """Why a run that is not failed, waiting or done is not moving, for its banner:
    ``{tone, headline, said}``. None for a status that has a banner of its own or needs none.
    """

    status = str(report["status"])
    actions = [
        event["value"]
        for event in report["events"]
        if event["field"] == "operator_action" and isinstance(event["value"], dict)
    ]
    if status == "interrupted":
        return {
            "tone": "interrupted",
            "headline": "Interrupted.",
            "said": "The program running it stopped part-way: a crash, a restart or a deploy. "
            "What it finished is kept, and it continues from there the next time it is "
            "started. " + start,
        }
    if status == "queued":
        retry = next((one for one in reversed(actions) if one.get("action") == "retry"), None)
        if retry is None:
            return {
                "tone": "queued",
                "headline": "Queued.",
                "said": "It waits for a worker to start it.",
            }
        before = was_words(retry.get("was"))
        said = (
            f"{retry.get('by')} asked on {_stamp(_parse(retry.get('at')))} to run it again "
            f"from {retry.get('step')}."
        )
        if before:
            said += f" Until then {before}."
        return {
            "tone": "queued",
            "headline": "Set to run again, not started yet.",
            "said": _redact(said) + " " + start,
        }
    if status == "cancelled":
        cancel = report["cancel"] if isinstance(report["cancel"], dict) else {}
        said = f"By {cancel.get('by')} on {_stamp(_parse(cancel.get('at')))}."
        note = cancel.get("reason") or cancel.get("note")
        if note:
            said += f" Note: {full_stop(str(note))}"
        said += " It makes no further call."
        return {"tone": "cancelled", "headline": "Cancelled.", "said": _redact(said)}
    if status == "denied":
        for step in report["steps"]:
            denied = step.get("denied")
            if step.get("status") != "denied" or not isinstance(denied, dict):
                continue
            if step.get("kind") == "approval":
                when = _stamp(_parse(denied.get("at")))
                said = f"By {denied.get('by')} on {when}, at {step['name']}."
                if denied.get("note"):
                    said += f" Note: {full_stop(str(denied['note']))}"
                said += " The call it was asked about was not made."
                return {"tone": "denied", "headline": "Denied by a person.", "said": _redact(said)}
            said = (
                f"{step['name']}: {full_stop(str(denied.get('reason')))} The call was not made. "
                "No person decided this: the allow list does not grant it. Grant the system "
                "there, then retry from the step."
            )
            return {
                "tone": "denied",
                "headline": "Refused by the allow list.",
                "said": _redact(said),
            }
    return None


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
    # Reserved is money set aside for a call still in flight; settled is what calls cost.
    parts = [
        f"held for calls in flight {usd(spend.reserved_usd)}",
        f"charged {usd(spend.settled_usd)}",
        cap,
    ]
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
    taken = stored_decisions(report)
    for step in report["steps"]:
        if step.get("kind") != "approval":
            continue
        name = str(step["name"])
        status = str(step.get("status") or "")
        decision = next(
            (
                event["value"]
                for event in reversed(report["events"])
                if event["field"] == "approval"
                and isinstance(event["value"], dict)
                and event["value"].get("step") == name
            ),
            None,
        )
        if decision is None and status == "pending":
            # Decided, and the run has not started since: its event comes at the next start.
            decision = taken.get(name)
        decided = None
        if decision is not None:
            decided = {
                "word": "approved" if decision.get("decision") == "approve" else "denied",
                "by": str(decision.get("by")),
                "at": _stamp(_parse(decision.get("at"))),
                "note": _redact(str(decision["note"])) if decision.get("note") else "",
                "taken": status != "pending",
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
        did = _ACTION_WORDS.get(action, action) + step + also_words(value)
        before = was_words(value.get("was"))
        if before:
            # A retry dropped the failed step's rows: its event kept why the run had stopped.
            did += _redact(f". Until then {before}.")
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
