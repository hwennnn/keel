"""The run's history, one line per thing that happened, in time order.

Each start, each try of each step, each approval reached and decided, each refusal, check
and operator action, and each label. Compact mode
folds the tries of a step into one line; with no script the full list shows.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from markupsafe import Markup

from keel._money import usd
from keel.ops.actions import APPROVAL_KEPT
from keel.ops.approval import ASKED_AGAIN
from keel.ops.report import RunReport, _event_line
from keel.serve.ui.layout import render
from keel.serve.ui.parts import _parse, _redact, took
from keel.serve.ui.trace import not_a_step

_KIND = {
    "approval": ("decision", "approved"),
    ASKED_AGAIN: ("asked again", "pending"),
    APPROVAL_KEPT: ("decision kept", "approved"),
    "operator_action": ("operator", "running"),
    "permission_denied": ("refused", "denied"),
    "check_failed": ("check", "failed"),
    "run_reopened": ("reopened", "paused"),
    "start_refused": ("start refused", "denied"),
}


def render_events(report: RunReport, trace: Mapping[str, Any]) -> Markup:
    """The Events tab: every event of the run as one list, oldest first."""

    steps = [node for node in trace["nodes"] if node["depth"] == 1]
    ids = {str(node["key"]): (str(node["id"]), str(node["name"])) for node in steps}
    start = _parse(trace.get("start"))
    lines: list[tuple[datetime, int, dict[str, Any]]] = []

    def add(
        at: datetime | None,
        order: int,
        kind: str,
        tone: str,
        text: str,
        *,
        step: tuple[str, str] | None = None,
        cls: str = "",
    ) -> None:
        if at is None:
            return
        offset = "" if start is None else "+" + took(max(0.0, (at - start).total_seconds()))
        when = f"{at:%b} {at.day}, {at:%H:%M:%S}"
        line = {"when": when, "offset": offset, "kind": kind, "tone": tone, "cls": cls}
        lines.append((at, order, {**line, "step": step, "text": text}))

    for marker in trace.get("markers") or []:
        if marker.get("kind") == "start":
            add(_parse(marker.get("at")), 0, "start", "queued", str(marker.get("label")))
    for node in trace["nodes"]:
        if node["depth"] == 1 and node["kind"] == "approval":
            add(
                _parse(node["start"]),
                1,
                "approval",
                "pending",
                " waits for a person",
                step=_link(ids, str(node["key"])),
            )
    for step in report["steps"]:
        if not_a_step(step):
            continue
        name = str(step["name"])
        kind = str(step.get("kind") or "")
        tries = step.get("attempts") or []
        link = _link(ids, name)
        for number, item in enumerate(tries, 1):
            outcome = str(item.get("outcome"))
            said = f" try {number} ({item.get('cause')}): {outcome}"
            if item.get("error"):
                said += _redact(f" {item.get('error')}: {item.get('message') or ''}")
            if item.get("charge_usd"):
                said += ", charged " + usd(float(item["charge_usd"]))
            tone = {"error": "failed", "check_failed": "failed"}.get(outcome, outcome)
            add(_parse(item.get("at")), 2, kind or "step", tone, said, step=link, cls="ev-try")
        if len(tries) > 1:
            last = tries[-1]
            said = f" {len(tries)} tries, last {last.get('outcome')}"
            add(
                _parse(last.get("at")),
                2,
                kind or "step",
                str(last.get("outcome")),
                said,
                step=link,
                cls="ev-sum",
            )
        if step.get("status") == "skipped":
            add(
                _parse(step.get("at")),
                2,
                "skipped",
                "skipped",
                " passed over by its rule",
                step=link,
            )
    for event in report["events"]:
        field = str(event["field"])
        kind, tone = _KIND.get(field, (field.replace("_", " "), "gray"))
        if field == "approval":
            value = event["value"] if isinstance(event["value"], dict) else {}
            tone = "approved" if value.get("decision") == "approve" else "denied"
        line = _event_line(event)
        said = line.split(": ", 1)[1] if line.startswith("- ") and ": " in line else line
        add(_parse(event["at"]), 3, kind, tone, _redact(said))
    for label in report["labels"]:
        if isinstance(label, dict):
            where = f" on {label.get('step')}" if label.get("step") else " on the run"
            note = f": {label.get('note')}" if label.get("note") else ""
            add(
                _parse(label.get("at")),
                4,
                "label",
                "approved" if label.get("verdict") == "hit" else "failed",
                _redact(f"{label.get('by')} labelled it {label.get('verdict')}{where}{note}"),
            )
    failed = report["failed"]
    if failed is not None:
        words = ": ".join(part for part in (failed.get("error"), failed.get("message")) if part)
        add(
            _parse(failed.get("at")) or _parse(trace.get("end")),
            5,
            "stopped",
            "failed",
            _redact(words or "failed"),
        )
    lines.sort(key=lambda item: (item[0], item[1]))
    return render("events.html", lines=[line for _at, _order, line in lines])


def _link(ids: Mapping[str, tuple[str, str]], name: str) -> tuple[str, str]:
    """``(node id, name)`` of a step, or ``("", name)`` for one the trace does not hold."""

    return ids.get(name, ("", name))
