"""The trace of one run: its steps, the tries of each step and its waits, on one time axis.

``build_trace`` returns plain data. The run page draws it as a tree beside a waterfall, and
``GET /runs/<id>/trace`` returns it as JSON, so both show the same tree.

Times come from what the store recorded. A try with ``started_at`` and a span opened when it
began has a measured bar. A try with only its end has a bar from the run's previous recorded
moment, marked estimated.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from keel.ops.approval import ASKED_AGAIN
from keel.ops.readmodel import RunGraph
from keel.ops.report import RunReport, also_words, was_words
from keel.serve.ui.parts import _parse

# Run statuses whose page keeps checking for changes.
LIVE = ("running", "waiting", "queued")

_STEP_WORDS = {
    "done": "done",
    "error": "failed",
    "denied": "refused",
    "skipped": "skipped",
    "pending": "waiting",
    "signaled": "done",
    "timed_out": "timed out",
    "removed": "removed",
    "started": "started",
}
_STEP_TONE = {
    "done": "done",
    "error": "error",
    "denied": "denied",
    "pending": "pending",
    "signaled": "done",
    "timed_out": "timed_out",
}
# A try's outcome, as the tree says it.
_TRY_WORDS = {
    "done": "done",
    "reconciled": "reconciled",
    "error": "failed",
    "check_failed": "check failed",
    "skipped": "skipped",
    "unrecorded": "no outcome",
}
_TRY_TONE = {
    "done": "done",
    "reconciled": "reconciled",
    "error": "error",
    "check_failed": "error",
    "skipped": "skipped",
    "unrecorded": "pending",
}
_CAUSE_WORDS = {
    "first": "first",
    "retry": "retry",
    "run_again": "run again",
    "retry_from": "after a retry from",
    "lost_call": "lost call",
}


def _step_word(row: Mapping[str, Any]) -> str:
    """The status word of one step. A person denies an approval; the allow list refuses a call."""

    status = str(row["status"])
    if status == "denied" and row["kind"] == "approval":
        return "denied"
    return _STEP_WORDS.get(status, status)


def _is_pause_mark(step: Any) -> bool:
    result = step.get("result")
    return (
        step.get("name") == "paused"
        and not step.get("attempts")
        and isinstance(result, dict)
        and result.get("kind") == "paused"
    )


def not_a_step(step: Any) -> bool:
    """A row the report lists with the steps that is no step: the stored pause, shown as a
    banner, and the run's own bookkeeping, such as the loop limit's ``#tool_calls`` count."""

    return _is_pause_mark(step) or str(step.get("name") or "").startswith("#")


def step_rows(
    report: RunReport, graph: RunGraph | None = None, opened: datetime | None = None
) -> list[dict[str, Any]]:
    """Each step of ``report`` with how long it took, what it cost and whether it replayed.

    ``took`` is seconds, or None when the store cannot say. A try that recorded when it began
    took from then to its end. A try with only its end has the step take
    the time from the run's previous recorded moment (the run opening, another step's try, a
    replay, an approval) to its last try. An approval or a wait took the time from
    when the run reached it to its decision. ``measured`` says which. ``cost`` is what its
    tries were charged and ``tries`` how many there were. ``replayed`` is True when a later
    start of a step list read the step from the store and then went on to run another step: a
    start that only read the run and waited again, as every start of a waiting run does,
    leaves its steps as ``ran``.
    """

    run = report["run_id"]
    replays: dict[str, datetime] = {}
    marks: list[tuple[datetime, str]] = []
    if opened is not None:
        marks.append((opened, ""))
    for node in graph.nodes if graph is not None else ():
        if not node.id.startswith(f"span:{run}:"):
            continue
        name, _, suffix = node.id[len(f"span:{run}:") :].partition(":")
        if name == "wrap":
            # A model client's own span for one call, stamped when the call returned: it is
            # not a step's, and it is no earlier moment for the turn that call was.
            continue
        at = None
        if node.started_ns is not None:
            at = datetime.fromtimestamp(node.started_ns / 1e9, UTC)
            marks.append((at, name))
        if suffix == "replay" and at is not None:
            replays[name] = min(at, replays.get(name, at))
    decided: dict[str, datetime] = {}
    for event in report["events"]:
        at = _parse(event["at"])
        if at is None:
            continue
        marks.append((at, ""))
        value = event["value"] if isinstance(event["value"], dict) else {}
        if event["field"] == "approval" and value.get("step"):
            decided[str(value["step"])] = _parse(value.get("at")) or at
    for step in report["steps"]:
        for item in step.get("attempts") or []:
            at = _parse(item.get("at"))
            if at is not None:
                marks.append((at, str(step["name"])))
    worked = [
        (at, str(step["name"]))
        for step in report["steps"]
        for at in (_parse(item.get("at")) for item in step.get("attempts") or [])
        if at is not None
    ]
    rows = []
    for step in report["steps"]:
        name = str(step["name"])
        tries = step.get("attempts") or []
        if not_a_step(step):
            # The stored pause is a banner, and a count the loop limit keeps is no step.
            continue
        ends = [at for at in (_parse(item.get("at")) for item in tries) if at is not None]
        began = _parse(tries[0].get("started_at")) if tries else None
        took: float | None = None
        measured = False
        if ends and began is not None:
            took = max(0.0, (ends[-1] - began).total_seconds())
            measured = True
        elif ends:
            before = [at for at, owner in marks if owner != name and at <= ends[0]]
            if before:
                took = max(0.0, (ends[-1] - max(before)).total_seconds())
        elif step.get("kind") in ("approval", "wait"):
            reached = _parse(step.get("at"))
            if reached is not None and name in decided:
                took = max(0.0, (decided[name] - reached).total_seconds())
                measured = True
        rows.append(
            {
                "name": name,
                "kind": str(step.get("kind") or ""),
                "label": _kind_label(step),
                "status": str(step.get("status") or "started"),
                "took": took,
                "measured": measured,
                "cost": float(sum(float(item.get("charge_usd") or 0.0) for item in tries)),
                "tries": len(tries),
                "replayed": name in replays
                and any(at > replays[name] and owner != name for at, owner in worked),
                "step": step,
            }
        )
    return rows


def _kind_label(step: Mapping[str, object]) -> str:
    kind = step.get("kind")
    if kind in ("approval", "wait"):
        return str(kind)
    if kind == "model":
        model = step.get("model")
        return "model" if model in (None, "scripted") else f"model {model}"
    return f"tool {step.get('tool') or ''}".strip()


# Names a wrapped loop gives its steps.
_TURN = re.compile(r"(?:chat:)?(\d+)\Z")
# A second, different model call at a turn's place in the conversation, stored as a turn of
# its own: ``2~1f0c`` under ``wrap_messages``, ``chat:2~1f0c`` under ``wrap_openai``.
_SIDE_TURN = re.compile(r"(?:chat:)?(\d+)~[0-9a-f]+\Z")
_TOOL_CALL = re.compile(r"tool:(.+):(\d+)\Z")
_TOOL_APPROVAL = re.compile(r"(.+)\.(.+)\.(\d+)\Z")
# An agent SDK names a tool call by the model's call id: ``tool:read:id-c_1``, and its
# approval ``review.read.c_1``. ``turn-0`` is an SDK model turn.
_SDK_TOOL_CALL = re.compile(r"tool:(.+):id-(.+)\Z")
_SDK_TURN = re.compile(r"turn-(\d+)\Z")


def step_title(name: str, kind: str, *, loop: bool) -> tuple[str, str]:
    """``(title, what)`` for a step: a wrapped loop's ``0`` reads ``turn 1``, its
    ``tool:send:1`` reads ``send #2`` and its ``review.send.0`` reads ``review``. An agent
    SDK's ``turn-0`` reads ``turn 1``, its ``tool:send:id-c_1`` reads ``send (call c_1)``,
    and its ``review.send.c_1`` reads ``review``. A model call that did not go on from the
    conversation so far, ``2~1f0c`` or ``chat:2~1f0c``, reads ``model call 3 (separate
    conversation)``.

    A step list's names are the author's own and stay as they are.
    """

    if not loop:
        return name, ""
    if kind == "model":
        turn = _TURN.match(name)
        if turn is not None:
            return f"turn {int(turn.group(1)) + 1}", ""
        side = _SIDE_TURN.match(name)
        if side is not None:
            return f"model call {int(side.group(1)) + 1} (separate conversation)", ""
        sdk_turn = _SDK_TURN.match(name)
        if sdk_turn is not None:
            return f"turn {int(sdk_turn.group(1)) + 1}", ""
        return name.replace("-", " "), ""
    call = _TOOL_CALL.match(name)
    if call is not None:
        tool, index = call.group(1), int(call.group(2))
        return (tool if index == 0 else f"{tool} #{index + 1}"), ""
    sdk_call = _SDK_TOOL_CALL.match(name)
    if sdk_call is not None:
        return f"{sdk_call.group(1)} (call {sdk_call.group(2)})", ""
    asked = _TOOL_APPROVAL.match(name)
    if kind in ("approval", "wait") and asked is not None:
        index = int(asked.group(3))
        call_name = asked.group(2) if index == 0 else f"{asked.group(2)} #{index + 1}"
        return asked.group(1), f"of {call_name}"
    sdk_asked = re.fullmatch(r"(.+?)\.([^.]+)\.([^.]+)", name)
    if kind in ("approval", "wait") and sdk_asked is not None:
        return sdk_asked.group(1), f"of {sdk_asked.group(2)} (call {sdk_asked.group(3)})"
    return name, ""


def node_id(name: str, used: set[str]) -> str:
    """A fragment-safe id for a step named ``name``, unique among ``used``."""

    base = "n-" + (re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-") or "step")
    found, n = base, 2
    while found in used:
        found, n = f"{base}-{n}", n + 1
    used.add(found)
    return found


def _unique(found: str, used: set[str]) -> str:
    """``found``, or ``found`` with a number after it, unique among ``used``: a try's id must
    not take a step's, such as step ``read t1`` beside the first try of step ``read``."""

    base, n = found, 2
    while found in used:
        found, n = f"{base}-{n}", n + 1
    used.add(found)
    return found


def _iso(moment: datetime | None) -> str | None:
    return None if moment is None else moment.astimezone(UTC).isoformat()


def _seconds(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    return max(0.0, (end - start).total_seconds())


def _span_times(graph: RunGraph | None, run: str, name: str) -> tuple[datetime, datetime] | None:
    """The start and end of the step's own span, when it was opened before the step ran."""

    if graph is None:
        return None
    node = graph.node(f"span:{run}:{name}")
    if node is None or node.started_ns is None or node.ended_ns is None:
        return None
    if node.ended_ns <= node.started_ns:
        return None  # written once, after the work: the start is the end
    return (
        datetime.fromtimestamp(node.started_ns / 1e9, UTC),
        datetime.fromtimestamp(node.ended_ns / 1e9, UTC),
    )


def _decisions(report: RunReport) -> dict[str, datetime]:
    found: dict[str, datetime] = {}
    for event in report["events"]:
        value = event["value"] if isinstance(event["value"], dict) else {}
        if event["field"] == "approval" and value.get("step"):
            at = _parse(value.get("at")) or _parse(event["at"])
            if at is not None:
                found[str(value["step"])] = at
    return found


def stored_decisions(report: RunReport) -> dict[str, dict[str, Any]]:
    """Each approval a person has decided that the run has not taken yet, by step name:
    ``{decision, by, at, note}``.

    A decision is stored at once and the run reads it at its next start, so until then the
    step still reads ``pending``. The decision is the step's latest approve or deny among the
    operator actions, unless the approval was asked again after it or the run reached the
    approval after it (a retry asked it anew): then nobody has decided this request.
    """

    latest: dict[str, dict[str, Any]] = {}
    for event in report["events"]:
        value = event["value"] if isinstance(event["value"], dict) else {}
        step = str(value.get("step") or "")
        if event["field"] == "operator_action" and value.get("action") in ("approve", "deny"):
            latest[step] = {
                "decision": str(value["action"]),
                "by": str(value.get("by")),
                "at": value.get("at") or event["at"],
                "note": str(value.get("note") or ""),
            }
        elif event["field"] == ASKED_AGAIN:
            latest.pop(step, None)
    found: dict[str, dict[str, Any]] = {}
    for item in report["steps"]:
        name = str(item["name"])
        if item.get("kind") != "approval" or item.get("status") != "pending":
            continue
        decided, reached = latest.get(name), _parse(item.get("at"))
        if decided is None:
            continue
        at = _parse(decided["at"])
        if reached is None or at is None or at >= reached:
            found[name] = decided
    return found


def asked_again(report: RunReport) -> dict[str, list[dict[str, Any]]]:
    """Each approval that was asked again, with when and why, oldest first.

    An approval is asked again when what it decides on changed after it was asked (a default,
    an earlier output it reads, the run's input) or a rerun ran past it: the earlier request
    and any decision on it no longer hold (``keel.ops.approval.ask_again``).
    """

    found: dict[str, list[dict[str, Any]]] = {}
    for event in report["events"]:
        value = event["value"] if isinstance(event["value"], dict) else {}
        if event["field"] == ASKED_AGAIN and value.get("step"):
            found.setdefault(str(value["step"]), []).append(
                {"at": event["at"], "reason": value.get("reason")}
            )
    return found


def spend_owner(key: str, run: str, names: Sequence[str]) -> str | None:
    """The step a spend row keyed ``key`` belongs to: the longest step name that fits."""

    head = run + ":"
    if not key.startswith(head):
        return None
    tail = key[len(head) :]
    best = None
    for name in names:
        if tail == name or tail.startswith(name + ":") or tail.startswith(name + "#"):
            if best is None or len(name) > len(best):
                best = name
    return best


def build_trace(
    report: RunReport,
    graph: RunGraph | None,
    *,
    opened: datetime | None = None,
    now: datetime | None = None,
    spend: Sequence[Mapping[str, Any]] = (),
    step_list: bool = True,
) -> dict[str, Any]:
    """The run as a tree on one time axis: the run, its steps in order, and the tries of a
    step that took more than one or did not simply finish.

    Each node has ``start`` and ``end`` (ISO text, ``end`` None while open), ``took`` in
    seconds, ``estimated`` when the start was not recorded, ``cost``, tokens when known, and
    ``marks``: what Keel did that a plain trace would not say (replayed, reconciled, refused,
    retried, skipped, late bill, labelled). ``spend`` is the run's spend rows, for
    tokens and late bills. ``step_list`` is False for a wrapped loop or an agent SDK run,
    whose steps are its model turns and tool calls.
    """

    moment = now or datetime.now(UTC)
    run = report["run_id"]
    loop = not step_list
    status = str(report["status"] or "")
    live = status in LIVE
    rows = step_rows(report, graph, opened)
    decided = _decisions(report)
    taken = stored_decisions(report)
    again_asked = asked_again(report)
    names = [row["name"] for row in rows]
    by_step: dict[str, list[Mapping[str, Any]]] = {}
    for item in spend:
        owner = spend_owner(str(item.get("step_key") or ""), run, names)
        if owner is not None:
            by_step.setdefault(owner, []).append(item)
    labels: dict[str | None, str] = {
        label.get("step"): str(label.get("verdict")) for label in report["labels"]
    }

    used: set[str] = {"n-run"}
    steps: list[dict[str, Any]] = []
    previous_end: datetime | None = opened
    for row in rows:
        step = row["step"]
        name, kind = row["name"], row["kind"]
        tries = step.get("attempts") or []
        title, what = step_title(name, kind, loop=loop)
        start: datetime | None = None
        end: datetime | None = None
        estimated = False
        is_open = False
        if kind in ("approval", "wait"):
            start = _parse(step.get("at"))
            end = decided.get(name)
            if row["status"] == "pending" and name in taken:
                # Decided, and the run has not started since: the wait for a person is over.
                end = _parse(taken[name]["at"])
            elif row["status"] == "pending":
                end, is_open = None, True
        elif tries:
            ends = [_parse(item.get("at")) for item in tries]
            end = ends[-1]
            start = _parse(tries[0].get("started_at"))
            if start is None:
                span = _span_times(graph, run, name)
                if span is not None:
                    start = span[0]
            if start is None and end is not None and row["took"] is not None:
                start = datetime.fromtimestamp(end.timestamp() - row["took"], UTC)
                estimated = True
            if start is None:
                start, estimated = end, True
        else:
            start = _parse(step.get("at"))
            if row["status"] in ("started", "None", ""):
                is_open = True
            else:
                end = start
        if start is None:
            start = previous_end
            estimated = True
        if end is not None and start is not None and end < start:
            start = end
        if end is not None:
            previous_end = end
        paid = by_step.get(name, [])
        tokens_in = tokens_out = None
        result = step.get("result")
        if kind == "model" and isinstance(result, dict) and "input_tokens" in result:
            tokens_in = int(result.get("input_tokens") or 0)
            tokens_out = int(result.get("output_tokens") or 0)
        elif paid and any(int(item.get("input_tokens") or 0) for item in paid):
            tokens_in = sum(int(item.get("input_tokens") or 0) for item in paid)
            tokens_out = sum(int(item.get("output_tokens") or 0) for item in paid)
        marks: list[str] = []
        outcomes = {str(item.get("outcome")) for item in tries}
        if row["replayed"]:
            marks.append("replayed")
        if "reconciled" in outcomes:
            marks.append("reconciled")
        if row["status"] == "denied" and kind != "approval":
            marks.append("refused")
        if len(tries) > 1:
            marks.append("retried")
        if any(int(item.get("late_billed") or 0) for item in paid):
            marks.append("late bill")
        if name in again_asked:
            marks.append("asked again")
        word, tone = _step_word(row), _STEP_TONE.get(row["status"], row["status"])
        if kind == "approval":
            word, tone = _approval_word(row["status"]), _approval_tone(row["status"])
        if name in taken:
            word = tone = "approved" if taken[name]["decision"] == "approve" else "denied"
            marks.append("not started since")
        if name in labels:
            marks.append(labels[name])
        held = sum(
            float(item.get("cost_usd") or 0.0) for item in paid if item.get("status") == "reserved"
        )
        node: dict[str, Any] = {
            "id": node_id(name, used),
            "parent": "n-run",
            "depth": 1,
            "kind": kind or "step",
            "name": title,
            "what": what,
            "key": name,
            "status": row["status"],
            "word": word,
            "tone": tone,
            "start": _iso(start),
            "end": _iso(end),
            "took": _seconds(start, end if end is not None else (moment if is_open else None)),
            "estimated": estimated,
            "open": is_open,
            "cost": row["cost"],
            "held": held,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "tries": len(tries),
            "marks": marks,
            "model": step.get("model"),
            "tool": step.get("tool"),
        }
        steps.append(node)
        shown = len(tries) > 1 or any(
            item.get("outcome") not in ("done", "skipped") for item in tries
        )
        if shown:
            before = start
            for number, item in enumerate(tries, 1):
                ended = _parse(item.get("at"))
                began = _parse(item.get("started_at"))
                guessed = began is None
                if began is None:
                    began = before if before is not None else ended
                if began is not None and ended is not None and began > ended:
                    began = ended
                outcome = str(item.get("outcome"))
                cause = str(item.get("cause") or "")
                steps.append(
                    {
                        "id": _unique(f"{node['id']}-t{number}", used),
                        "parent": node["id"],
                        "depth": 2,
                        "kind": "try",
                        "name": f"try {number}",
                        "what": _CAUSE_WORDS.get(cause, cause),
                        "key": name,
                        "try": number,
                        "status": outcome,
                        "word": _TRY_WORDS.get(outcome, outcome),
                        "tone": _TRY_TONE.get(outcome, outcome),
                        "start": _iso(began),
                        "end": _iso(ended),
                        "took": _seconds(began, ended),
                        "estimated": guessed,
                        "open": False,
                        "cost": float(item.get("charge_usd") or 0.0),
                        "held": 0.0,
                        "tokens_in": None,
                        "tokens_out": None,
                        "tries": 0,
                        "marks": [],
                        "error": item.get("error"),
                        "model": item.get("model"),
                        "tool": step.get("tool"),
                    }
                )
                before = ended

    steps.extend(_before_retries(report, used, loop))
    again: list[datetime] = []
    if loop:
        _mark_loop_replays(report, steps, decided)
        again = later_starts(report, steps, decided)

    starts = [_parse(node["start"]) for node in steps if node["start"]]
    ends = [_parse(node["end"]) for node in steps if node["end"]]
    first = opened or (min(item for item in starts if item) if any(starts) else None)
    last = max((item for item in ends if item), default=first)
    if live or any(node["open"] for node in steps):
        last = max(last or moment, moment)
    if first is not None and last is not None and last < first:
        last = first
    root_word = status or "unknown"
    root = {
        "id": "n-run",
        "parent": None,
        "depth": 0,
        "kind": "run",
        "name": run,
        "what": report["task"] or "",
        "key": "",
        "status": status,
        "word": root_word,
        "tone": status,
        "start": _iso(first),
        "end": None if live else _iso(last),
        "took": _seconds(first, last),
        "estimated": any(node["estimated"] for node in steps if node["depth"] == 1),
        "open": live,
        "cost": float(report["spend"]["own"]["charged_usd"]),
        "held": float(report["spend"]["reserved_usd"]),
        "tokens_in": _total(steps, "tokens_in"),
        "tokens_out": _total(steps, "tokens_out"),
        "tries": sum(node["tries"] for node in steps if node["depth"] == 1),
        "marks": [labels[None]] if None in labels else [],
        "model": None,
        "tool": None,
    }
    return {
        "run_id": run,
        "status": status,
        "live": live,
        "loop": loop,
        "start": _iso(first),
        "end": _iso(last),
        "took": _seconds(first, last),
        "measured": not root["estimated"],
        "cap": report["spend"]["spend_cap"],
        "nodes": [root, *steps],
        "markers": _markers(report, opened)
        + [
            {"at": _iso(moment) or "", "kind": "start", "label": "started again"}
            for moment in again
        ],
    }


def _before_retries(report: RunReport, used: set[str], loop: bool) -> list[dict[str, Any]]:
    """A row for each failure a retry sent back: the step that had failed, with its error.

    ``retry_from`` drops the failed step's rows so that the step can run again, and its event
    keeps why the run had stopped (``was``). Without this row the trace of a retried run
    would show no sign that anything had failed. Its ``kind`` is ``earlier``: it is a record,
    not a step of the run as it is now, so it has no tries, no cost and no label.
    """

    found: list[dict[str, Any]] = []
    for event in report["events"]:
        value = event["value"] if isinstance(event["value"], dict) else {}
        was = value.get("was")
        if event["field"] != "operator_action" or value.get("action") != "retry":
            continue
        if not isinstance(was, dict) or was.get("status") != "failed":
            # A denial stays in the run's events, where the trace's approval shows it.
            continue
        name = str(was.get("step") or "")
        kind = "tool" if name.startswith("tool:") else "model"
        at = _iso(_parse(was.get("at")) or _parse(event["at"]))
        found.append(
            {
                "id": _unique("n-before-retry", used),
                "parent": "n-run",
                "depth": 1,
                "kind": "earlier",
                "name": step_title(name, kind, loop=loop)[0] if name else "the run",
                "what": f"failed before {value.get('by')} retried it",
                "key": "",
                "status": "error",
                "word": "failed",
                "tone": "error",
                "start": at,
                "end": at,
                "took": None,
                "estimated": False,
                "open": False,
                "cost": 0.0,
                "held": 0.0,
                "tokens_in": None,
                "tokens_out": None,
                "tries": 0,
                "marks": ["before a retry"],
                "error": was.get("error"),
                "message": str(was.get("message") or ""),
                "model": None,
                "tool": None,
            }
        )
    return found


def _approval_word(status: str) -> str:
    return {"done": "approved", "denied": "denied", "pending": "waiting"}.get(
        status, _STEP_WORDS.get(status, status)
    )


def _approval_tone(status: str) -> str:
    return {"done": "approved", "denied": "denied", "pending": "pending"}.get(
        status, _STEP_TONE.get(status, status)
    )


def _total(nodes: Sequence[Mapping[str, Any]], field: str) -> int | None:
    found = [int(node[field]) for node in nodes if node["depth"] == 1 and node[field] is not None]
    return sum(found) if found else None


def later_starts(
    report: RunReport, steps: Sequence[Mapping[str, Any]], decided: Mapping[str, datetime]
) -> list[datetime]:
    """When a wrapped loop was started again: the first work after a decision, a resume or a
    retry. A loop runs from its first line on every start and reads back each finished step.
    """

    moments = sorted(decided.values())
    for event in report["events"]:
        value = event["value"] if isinstance(event["value"], dict) else {}
        if event["field"] == "operator_action" and value.get("action") in ("resume", "retry"):
            at = _parse(event["at"])
            if at is not None:
                moments.append(at)
    work = sorted(
        moment
        for node in steps
        if node["depth"] == 1 and node["kind"] in ("model", "tool")
        for moment in (_parse(node["start"]),)
        if moment is not None
    )
    found: list[datetime] = []
    for moment in sorted(moments):
        after = next((at for at in work if at >= moment), None)
        if after is not None and after not in found:
            found.append(after)
    return found


def _mark_loop_replays(
    report: RunReport, steps: list[dict[str, Any]], decided: Mapping[str, datetime]
) -> None:
    """Mark each step a later start of a wrapped loop read back from the store."""

    starts = later_starts(report, steps, decided)
    if not starts:
        return
    for node in steps:
        if node["depth"] != 1 or node["kind"] not in ("model", "tool") or not node["tries"]:
            continue
        ended = _parse(node["end"])
        if ended is not None and any(start > ended for start in starts):
            if "replayed" not in node["marks"]:
                node["marks"].insert(0, "replayed")


def _markers(report: RunReport, opened: datetime | None) -> list[dict[str, str]]:
    """Moments to mark on the time axis: each start, each operator action, each approval
    asked again."""

    found: list[dict[str, str]] = []
    if opened is not None:
        found.append({"at": _iso(opened) or "", "kind": "start", "label": "run started"})
    for event in report["events"]:
        value = event["value"] if isinstance(event["value"], dict) else {}
        at = _iso(_parse(event["at"]))
        if at is None:
            continue
        if event["field"] == "operator_action":
            action = str(value.get("action") or "")
            step = f" {value.get('step')}" if value.get("step") else ""
            step += also_words(value)
            label = f"{value.get('by')}: {action}{step}"
            # A retry dropped the failed step's rows: its event kept why the run had stopped.
            before = was_words(value.get("was"))
            if before:
                label += f". Until then {before}"
            found.append({"at": at, "kind": "action", "label": label})
        elif event["field"] == ASKED_AGAIN:
            found.append({"at": at, "kind": "asked", "label": f"asked again ({value.get('step')})"})
    return found
