"""The panel beside the trace: everything the store holds about the selected node.

What is shown is what Keel stored. A model call's request is not stored (only its hash), so
the Input tab says what the step could see, or, for a wrapped loop's tool call, the arguments
the model asked for, as its turn stored them. Stored values were scrubbed of known secrets
before they were written; text here also goes through the dashboard's own redaction.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from markupsafe import Markup

from keel._money import usd
from keel._printed import printable
from keel.ops.approval import ASKED_AGAIN, cut_note, hidden_note
from keel.ops.approval_view import masked_note
from keel.ops.readmodel import redact_shown
from keel.ops.report import RunReport, full_stop
from keel.runtime.keys import is_tool_call
from keel.runtime.secret_names import ApprovalView
from keel.serve.ui.layout import render
from keel.serve.ui.parts import _clip, _parse, _plural, _redact, _stamp, tokens, took
from keel.serve.ui.trace import spend_owner, step_title, stored_decisions
from keel.serve.ui.waterfall import _ICON

# Longest body shown in a panel; the JSON tab has the rest.
BODY_LIMIT = 6000

_MARK_SENTENCES = {
    "replayed": "Replayed: a later start read this step from the store and did not run it again.",
    "reconciled": "Reconciled: the write was found already made in the real system, so it was "
    "not made again.",
    "retried": "Retried: it took more than one try. Each try is under Tries.",
    "late bill": "A late bill: a call returned after its worker lost the step, and was charged "
    "once, to one try.",
    "skipped": "Skipped: its rule passed it over, so nothing ran.",
    "before a retry": "A record from before a retry. This is what had failed when the run was "
    "set to run again; the step's own record was cleared so that it could run again. Events "
    "says who retried it and when.",
    "not started since": "Decided, and the run has not been started since. It reads the "
    "decision the next time it is started.",
}


# How many of the steps before it a step's Input tab lists: the last ones.
_SEEN = 10


class Body(NamedTuple):
    """A stored value as a panel shows it: as text, masked, cut at ``limit`` characters."""

    text: str
    limit: int
    clipped: bool
    scrubbed: bool


def render_panels(
    trace: Mapping[str, Any],
    report: RunReport,
    spend: Sequence[Mapping[str, Any]],
    *,
    input_value: Mapping[str, Any] | None = None,
    approvals: Mapping[str, Any] | None = None,
) -> Markup:
    """One panel per node of ``trace``. The page shows the one selected.

    ``approvals`` holds each approval request's call as the approver sees it
    (``keel.ops.readmodel.approval_calls``): an approval's Input tab shows those arguments and
    reads. Everything else is masked broadly, as the report is."""

    run = report["run_id"]
    steps: dict[str, Mapping[str, Any]] = {str(step["name"]): step for step in report["steps"]}
    for name, call in (approvals or {}).items():
        if name in steps and steps[name].get("kind") == "approval":
            steps[name] = {**steps[name], "call": call}
    nodes = list(trace["nodes"])
    # A failure from before a retry (``earlier``) is a record, not a step a later one saw.
    now = [node for node in nodes if node["depth"] == 1 and node["kind"] != "earlier"]
    names = [str(node["key"]) for node in now]
    own_calls = frozenset() if trace.get("loop") else frozenset(filter(is_tool_call, names))
    seen: list[str] = []
    # How many of ``seen`` each step comes after.
    before: dict[str, int] = {}
    for name in names:
        before.setdefault(name, len(seen))
        if name not in own_calls:
            seen.append(name)
    ids = {str(node["key"]): str(node["id"]) for node in now}
    paid: dict[str, list[Mapping[str, Any]]] = {}
    for row in spend:
        owner = spend_owner(str(row.get("step_key") or ""), run, names)
        if owner is not None:
            paid.setdefault(owner, []).append(row)
    calls = _loop_calls(report) if trace.get("loop") else {}
    labels = {label.get("step"): label for label in report["labels"] if isinstance(label, dict)}
    panels = []
    for node in nodes:
        if node["depth"] == 0:
            panel = _run_panel(trace, report, labels.get(None))
        elif node["kind"] == "try":
            panel = _try_panel(node, steps.get(str(node["key"]), {}))
        else:
            name = str(node["key"])
            # No step reads a call the run's own code made between two starts, nor it them.
            earlier = [] if name in own_calls else seen[: before.get(name, 0)]
            panel = _step_panel(
                node,
                steps.get(name, {}),
                paid.get(name, []),
                report,
                earlier=earlier,
                ids=ids,
                loop=bool(trace.get("loop")) or name in own_calls,
                call=calls.get(name),
                given=input_value,
                label=labels.get(name),
            )
        panels.append({"node": node, "icon": _ICON.get(str(node["kind"]), "·"), **panel})
    return render("panels.html", panels=panels)


def _text(value: object) -> str:
    """A stored value as readable text: text as text, anything else as indented JSON."""

    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        if isinstance(parsed, (dict, list)):
            return json.dumps(parsed, ensure_ascii=False, indent=2)
        return value
    if isinstance(value, dict) and set(value) == {"text"}:
        return _text(value["text"])
    try:
        return json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        return str(value)


def _pre(value: object, *, limit: int = BODY_LIMIT) -> Body:
    if isinstance(value, ApprovalView):
        # The approver's view of a request (``mask_for_approval``): shown as it is.
        text = _text(value)
    else:
        # By name first, through the value's structure, then by pattern over the text.
        text = _redact(_text(redact_shown(value)))
    # A control character other than a newline or a tab is written out (``keel._printed``):
    # a right-to-left override cannot reorder what the page shows.
    text = printable(text)
    scrubbed = "[redacted]" in text or "***" in text
    return Body(_clip(text, limit), limit, len(text) > limit, scrubbed)


def _marks(node: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    said = [_MARK_SENTENCES[mark] for mark in node["marks"] if mark in _MARK_SENTENCES]
    if node["kind"] != "try" and node.get("status") == "skipped":
        said.append(_MARK_SENTENCES["skipped"])
    if node.get("estimated"):
        said.append(
            "The start was not recorded, so the duration is estimated from the run's previous "
            "recorded moment."
        )
    if node.get("open") and node["kind"] not in ("approval", "wait", "run"):
        said.append("Started, no outcome yet.")
    return [("said", "", line) for line in said]


def _label(current: Mapping[str, Any] | None) -> dict[str, str] | None:
    if not current:
        return None
    return {
        "verdict": str(current.get("verdict")),
        "by": str(current.get("by")),
        "at": _stamp(_parse(current.get("at"))),
        "note": _redact(str(current["note"])) if current.get("note") else "",
    }


def _run_panel(
    trace: Mapping[str, Any], report: RunReport, label: Mapping[str, Any] | None
) -> dict[str, Any]:
    root = trace["nodes"][0]
    steps = [n for n in trace["nodes"] if n["depth"] == 1 and n["kind"] != "earlier"]
    replayed = sum(1 for node in steps if "replayed" in node["marks"])
    cap = report["spend"]["spend_cap"]
    facts = [
        ("Status", str(root["word"])),
        ("Took", took(root["took"], estimated=bool(root["estimated"]))),
        ("Cost", usd(float(root["cost"])) + ("" if cap is None else " of " + usd(cap))),
        ("Tokens", tokens(root)),
        ("Steps", str(len(steps))),
        ("Times tried", str(root["tries"])),
        ("Replayed", _plural(replayed, "step") if replayed else ""),
        ("Started", _stamp(_parse(root["start"]))),
        ("Ended", "" if root["open"] else _stamp(_parse(root["end"]))),
    ]
    return {
        "type": "run",
        "what": "the whole run" + (f" · task {report['task']}" if report["task"] else ""),
        "facts": facts,
        "given": _pre(report["input"]) if report["input"] else None,
        "label": _label(label),
    }


def _try_panel(node: Mapping[str, Any], step: Mapping[str, Any]) -> dict[str, Any]:
    number = int(node.get("try") or 0)
    tries = step.get("attempts") or []
    item = tries[number - 1] if 0 < number <= len(tries) else {}
    facts = [
        ("Cause", str(node.get("what") or "")),
        ("Outcome", str(node["word"])),
        ("Took", took(node["took"], estimated=bool(node["estimated"]))),
        ("Charged", usd(float(node["cost"])) if node["cost"] else ""),
        ("Model", str(item.get("model") or "")),
        ("Started", "" if node["estimated"] else _stamp(_parse(node["start"]))),
        ("Ended", _stamp(_parse(node["end"]))),
    ]
    error = []
    if item.get("error"):
        error.append(("said bad", str(item["error"]), _redact(str(item.get("message") or ""))))
    after = []
    if item.get("outcome") == "reconciled":
        after.append(("said", "", _MARK_SENTENCES["reconciled"]))
    if item.get("warning"):
        after.append(("said bad", "", _redact(str(item["warning"]))))
    after += [("said bad", "", _redact(str(reason))) for reason in item.get("reasons") or ()]
    return {
        "type": "try",
        "what": f"try {number} of {step.get('name', '')}",
        "facts": facts,
        "error": error,
        "provider": (
            _pre(item["provider_error"], limit=2000)
            if item.get("error") and item.get("provider_error")
            else None
        ),
        "after": after,
        "raw": _pre(item, limit=3000),
    }


def _step_panel(
    node: Mapping[str, Any],
    step: Mapping[str, Any],
    paid: Sequence[Mapping[str, Any]],
    report: RunReport,
    *,
    earlier: Sequence[str],
    ids: Mapping[str, str],
    loop: bool,
    call: Mapping[str, Any] | None,
    given: Mapping[str, Any] | None,
    label: Mapping[str, Any] | None,
) -> dict[str, Any]:
    kind = str(node["kind"])
    name = str(node["key"])
    tries = step.get("attempts") or []
    what = {
        "model": "model call",
        "tool": "tool call",
        "approval": "approval",
        "wait": "wait",
        "earlier": "a failure from before a retry",
    }
    sub = what.get(kind, kind)
    if node.get("model") and node["model"] != "scripted":
        sub += " · " + str(node["model"])
    if node.get("tool"):
        sub += " · " + str(node["tool"])
    if name and name != node["name"]:
        sub += " · stored as " + name
    ran = ""
    if kind in ("model", "tool") and tries:
        ran = "read back from the record, not run again" if "replayed" in node["marks"] else ""
    denied = step.get("denied") if isinstance(step.get("denied"), dict) else None
    facts = [
        ("Took", took(node["took"], estimated=bool(node["estimated"]))),
        ("Cost", usd(float(node["cost"])) if node["cost"] else ""),
        ("Held", usd(float(node["held"])) if node.get("held") else ""),
        ("Tokens", tokens(node)),
        ("Times tried", str(len(tries)) if tries else ""),
        ("Replayed", ran),
        (
            "System",
            " ".join(str(denied.get(k)) for k in ("system", "access") if denied and denied.get(k)),
        ),
        ("Started", "" if node["estimated"] else _stamp(_parse(node["start"]))),
        ("Ended", _stamp(_parse(node["end"])) if node["end"] else ""),
    ]
    said = _marks(node)
    if denied and kind != "approval":
        reason = _redact(full_stop(str(denied.get("reason") or "")))
        said.append(("said bad", "Refused.", reason + " The call was not made."))
    if kind == "earlier" and (node.get("error") or node.get("message")):
        # The failure a retry sent back, as the retry's event kept it.
        said.append(
            ("said bad", str(node.get("error") or ""), _redact(str(node.get("message") or "")))
        )
    failed = [item for item in tries if item.get("error")]
    if failed and node["status"] == "error":
        last = failed[-1]
        said.append(("said bad", str(last.get("error")), _redact(str(last.get("message") or ""))))
    # A single try that went well has no panel of its own to say it.
    said += [
        ("said bad", "", _redact(str(item["warning"]))) for item in tries if item.get("warning")
    ]
    return {
        "type": "step",
        "what": sub,
        "facts": facts,
        "said": said,
        "output": _output(kind, step, report),
        "input": _input(kind, step, earlier, ids, loop, call, given),
        "tries_title": f"Tries {len(tries)}" if tries else "Tries",
        "tries": [_try_row(item) for item in tries],
        "spend": [_spend_row(row) for row in paid],
        "raw": _pre(step, limit=BODY_LIMIT),
        "key": name,
        "labels": kind in ("model", "tool"),
        "label": _label(label),
    }


def _output(kind: str, step: Mapping[str, Any], report: RunReport) -> dict[str, Any] | None:
    if kind in ("approval", "wait"):
        return _decision(step, report)
    if "result" not in step:
        return None
    result = step["result"]
    if kind == "model" and isinstance(result, dict) and "tool_calls" in result:
        content = str(result.get("content") or "")
        return {
            "content": _pre(content) if content else None,
            "calls": [
                (str(item.get("name")), _pre(item.get("arguments"), limit=3000))
                for item in result.get("tool_calls") or []
                if isinstance(item, dict)
            ],
            "stop": str(result.get("stop_reason") or ""),
        }
    return {"result": _pre(result)}


def _decision(step: Mapping[str, Any], report: RunReport) -> dict[str, Any]:
    name = str(step.get("name"))
    out: list[dict[str, Any]] = []
    for event in report["events"]:
        value = event["value"] if isinstance(event["value"], dict) else {}
        if event["field"] == "approval" and value.get("step") == name:
            out.append(
                {
                    "again": False,
                    "word": "Approved" if value.get("decision") == "approve" else "Denied",
                    "by": str(value.get("by")),
                    "at": _stamp(_parse(value.get("at"))),
                    "note": _redact(str(value["note"])) if value.get("note") else "",
                }
            )
        elif event["field"] == ASKED_AGAIN and value.get("step") == name:
            why = f": {value['reason']}" if value.get("reason") else ""
            out.append({"again": True, "at": _stamp(_parse(event["at"])), "why": _redact(why)})
    wait = _redact(str(step["wait"])) if step.get("wait") else ""
    taken = stored_decisions(report).get(name)
    if taken is not None:
        # Decided, and the run has not read it yet: its ``approval`` event comes at the start.
        out.append(
            {
                "again": False,
                "word": "Approved" if taken["decision"] == "approve" else "Denied",
                "by": taken["by"],
                "at": _stamp(_parse(taken["at"])),
                "note": _redact(taken["note"]),
            }
        )
        wait = "The run has not been started since. It reads this decision at its next start."
    return {"decisions": out, "wait": wait}


def _input(
    kind: str,
    step: Mapping[str, Any],
    earlier: Sequence[str],
    ids: Mapping[str, str],
    loop: bool,
    call: Mapping[str, Any] | None,
    given: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    asked = step.get("call")
    if kind in ("approval", "wait") and isinstance(asked, dict):
        reads, shows = asked.get("reads"), asked.get("shows")
        return {
            "type": "asked",
            "cut": cut_note(asked),
            "hidden": hidden_note(asked),
            "masked": masked_note(asked),
            "tool": None if asked.get("tool") is None else str(asked.get("tool")),
            "arguments": _pre(asked.get("arguments"), limit=3000),
            "shows": _pre(shows, limit=3000) if isinstance(shows, dict) else None,
            "reads": _pre(reads, limit=3000) if isinstance(reads, dict) and reads else None,
        }
    if kind == "tool" and call is not None:
        return {"type": "call", "arguments": _pre(call.get("arguments"), limit=3000)}
    if kind not in ("model", "tool"):
        return None
    if loop:
        head = (
            "The exact request is not stored, only its hash. Before this turn the run had the "
            "results of:"
            if kind == "model"
            else "No arguments are stored for this call."
        )
    else:
        head = "What this step could see. The exact request is not stored."
    # Every step of a run listing every step before it would make the page grow with the square
    # of the run. The trace beside the panel has them all.
    more = len(earlier) - _SEEN if len(earlier) > _SEEN + 1 else 0

    def link(name: str) -> tuple[str, str]:
        return ids[name], step_title(name, "", loop=loop)[0]

    return {
        "type": "seen",
        "head": head,
        "given": _pre(dict(given), limit=2000) if given and not loop else None,
        "before": not loop and bool(earlier),
        "more": more,
        "first": link(earlier[0]) if more else None,
        "links": [link(name) for name in earlier[more:]],
    }


def _try_row(item: Mapping[str, Any]) -> dict[str, Any]:
    began, ended = _parse(item.get("started_at")), _parse(item.get("at"))
    length = (ended - began).total_seconds() if began and ended else None
    error = ""
    if item.get("error"):
        error = str(item["error"]) + ": " + _redact(str(item.get("message") or ""))
    outcome = str(item.get("outcome"))
    return {
        "cause": str(item.get("cause") or ""),
        "tone": {"error": "error", "check_failed": "error", "unrecorded": "pending"}.get(
            outcome, outcome
        ),
        "outcome": outcome,
        "error": error,
        "took": took(length) if length is not None else "—",
        "charged": usd(float(item["charge_usd"])) if item.get("charge_usd") else "—",
        "ended": ended,
    }


def _spend_row(row: Mapping[str, Any]) -> dict[str, Any]:
    notes = []
    if int(row.get("late_billed") or 0):
        notes.append("late bill")
    if int(row.get("fence") or 0):
        notes.append(f"fence {row['fence']}")
    if int(row.get("claims") or 0) > 1:
        notes.append(f"{row['claims']} claims")
    counted = ""
    if int(row.get("input_tokens") or 0) or int(row.get("output_tokens") or 0):
        counted = f"{int(row['input_tokens']):,} in · {int(row['output_tokens']):,} out"
    return {
        "status": str(row.get("status")),
        "call": str(row.get("provider")) + " " + str(row.get("model")),
        "notes": " · ".join([counted, *notes]).strip(" ·"),
        "cost": float(row.get("cost_usd") or 0.0),
        "at": _parse(row.get("at")),
    }


def _loop_calls(report: RunReport) -> dict[str, Mapping[str, Any]]:
    """Each wrapped tool call's step name, with the call its model turn asked for.

    The n-th call of a tool across the turns, in order, is step ``tool:{name}:{n}``.
    """

    seen: dict[str, int] = {}
    found: dict[str, Mapping[str, Any]] = {}
    for step in report["steps"]:
        result = step.get("result")
        if step.get("kind") != "model" or not isinstance(result, dict):
            continue
        for item in result.get("tool_calls") or []:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            tool = str(item["name"])
            index = seen.get(tool, 0)
            seen[tool] = index + 1
            found.setdefault(f"tool:{tool}:{index}", item)
    return found
