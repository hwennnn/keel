"""The calls of a run with no step list, read from every trace one can leave in the store.

A wrapped loop, or a ``durable_tool`` with no ``run()``, stores no list of what it did. A retry
that replaces the reply of a model turn has to know what came after it (``calls_after``), also
when the process died before the call stored a result.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from keel.integrations._guard import key_safe
from keel.runtime.keys import approval_label, body, charged_name, is_tool_call, wait_name
from keel.store.dialect import KEY_STARTS, prefix_range
from keel.store.types import Conn


@dataclass
class LoopCalls:
    """The calls of one run by name, each with when its last trace was written.

    ``turns`` are the model turns that got a reply, also one whose reply a retry by Keel 0.5.0
    or earlier dropped while its charge stayed. A turn that only failed, or that a dead process left
    reserved, has no reply that a later call was made from.

    ``tools`` are the ``durable_tool`` calls with any trace at all, since each may have acted: a
    result, a counted try, a denial, an approval that was asked, and a spend row in any state (the
    hold a killed call leaves, one given back after a failure, a charge). ``asked`` are the tool
    calls a stored reply asks for that have none, as when a ``retry=True`` tool raised. Those are
    named by the id the reply gives them.

    ``approvals`` are the approvals the loop asked for outside a tool.
    """

    turns: dict[str, str] = field(default_factory=dict)
    tools: dict[str, str] = field(default_factory=dict)
    asked: dict[str, str] = field(default_factory=dict)
    approvals: dict[str, str] = field(default_factory=dict)

    def all(self) -> dict[str, str]:
        return {**self.approvals, **self.asked, **self.tools, **self.turns}


def loop_calls(conn: Conn, run: str) -> LoopCalls:
    """Every call ``run`` has a trace of. The one place that says what a trace is."""

    found = LoopCalls()
    replies: list[tuple[str, dict[str, Any]]] = []

    def tool(name: str, at: str) -> None:
        found.tools[name] = max(at, found.tools.get(name, ""))

    for row in conn.execute(
        f"SELECT key, token, status, result, lease_expires_at FROM idempotency WHERE {KEY_STARTS}",
        prefix_range(f"{run}:"),
    ).fetchall():
        key, at = str(row["key"]), str(row["lease_expires_at"])
        tail = key[len(run) + 1 :]
        kept = body(row["result"]) or {}
        if tail.startswith("tool:"):
            # ``tool:{name}:{n}`` itself, or a row of it: ``:attempts``, ``:denied``.
            name = tail if is_tool_call(tail) else tail.rpartition(":")[0]
            if is_tool_call(name):
                tool(name, at)
        elif (label := wait_name(run, key)) is not None:
            if (call := _asking_tool(label, kept)) is not None:
                tool(call, at)
            elif kept.get("approval"):
                found.approvals[label] = at
        elif row["token"] == "wrap" and row["status"] == "completed" and ":live:" not in tail:
            # A run() that Keel 0.2.0 began stored no step list: the calls inside its steps
            # (``:live:``) go with them.
            found.turns[tail] = at
            replies.append((at, kept))
    for row in conn.execute(
        "SELECT step_key, status, at FROM spend WHERE run_id = ?",
        (run,),
    ).fetchall():
        key = str(row["step_key"] or "")
        tail = key[len(run) + 1 :]
        # ``#retried-``: a charge an earlier retry set aside.
        if not key.startswith(f"{run}:") or "#retried-" in tail.rpartition(":")[2]:
            continue
        name = charged_name(tail)
        if name.startswith("tool:") and is_tool_call(name):
            tool(name, str(row["at"]))
        elif name == tail and row["status"] == "settled" and not is_tool_call(name):
            if ":live:" not in name:
                found.turns.setdefault(name, str(row["at"]))
    found.asked = _untraced(replies, found.tools)
    return found


def _untraced(replies: list[tuple[str, dict[str, Any]]], tools: dict[str, str]) -> dict[str, str]:
    """The tool calls the stored replies ask for that left no trace.

    A call keyed by its id is found by it. One keyed by its place cannot be matched to an id, so
    the first replies' calls count as the ones that did leave a trace.
    """

    asked: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    for at, reply in sorted(replies, key=lambda one: one[0]):
        for call in reply.get("tool_calls") or ():
            safe = key_safe(call.get("call_id")) if isinstance(call, dict) else None
            if safe is not None and f"tool:{call.get('name')}:id-{safe}" not in tools:
                asked[str(call.get("name"))].append((f"tool:{call.get('name')}:id-{safe}", at))
    placed: defaultdict[str, int] = defaultdict(int)
    for name in tools:
        head, _, last = name.removeprefix("tool:").rpartition(":")
        placed[head] += last.isdigit()
    return {name: at for tool, calls in asked.items() for name, at in calls[placed[tool] :]}


def _asking_tool(label: str, wait: dict[str, Any]) -> str | None:
    """The ``durable_tool`` call approval ``label`` was asked for or in, else None."""

    call = wait.get("call")
    # ``step``: the approval of a run() tool step (``Tool(approval=)``).
    if not isinstance(call, dict) or "step" in call or not wait.get("approval"):
        return None
    head, _, last = label.rpartition(f".{call.get('tool')}.")
    if not head:
        return None
    # As ``approval_label`` writes it: an id keeps its ``id-`` only when it is all digits.
    place = last if last.removeprefix("id-").isdigit() else f"id-{last}"
    return f"tool:{call.get('tool')}:{place}"


def approvals_asked_by(waits: Iterable[Any], run: str, calls: set[str]) -> dict[str, str]:
    """The approvals in ``waits``, rows of ``key`` and ``result``, that a tool step or a
    ``durable_tool`` call in ``calls`` asked for: each name, by its row's key."""

    ends: defaultdict[str, tuple[str, ...]] = defaultdict(tuple)
    for call in filter(is_tool_call, calls):
        tool, _, last = call.partition("tool:")[2].rpartition(":")
        ends[tool] += (approval_label("", tool, last),)
    found: dict[str, str] = {}
    for row in waits:
        key = str(row["key"])
        label, asked = wait_name(run, key), (body(row["result"]) or {}).get("call")
        if label is None or not isinstance(asked, dict):
            continue
        # The approval of a run() tool step keeps the step, a ``durable_tool`` call's name ends
        # in the call.
        ending = ends.get(str(asked.get("tool")), ())
        if asked["step"] in calls if "step" in asked else label.endswith(ending):
            found[key] = label
    return found


def calls_after(calls: LoopCalls, redone: set[str]) -> list[str]:
    """The calls made after a reply the retry of ``redone`` replaces, that it keeps.

    They came from that reply. After another one a kept turn stops the run with
    ``StepMismatch``, and a tool acts a second time when its call gets a new id, as each agent
    SDK gives it. A wait for a signal or a timer is not one: its answer came from outside.
    """

    since = [calls.turns[one] for one in redone if one in calls.turns]
    if not since:
        return []
    listed = sorted((at, one) for one, at in calls.all().items())
    return [one for at, one in listed if at >= min(since) and one not in redone]
