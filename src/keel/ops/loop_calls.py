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

from keel.ops.asked_calls import asked_calls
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
    hold a killed call leaves, one given back after a failure, a charge). ``finished`` are those
    with a result, which replay it.

    ``asked`` are the tool calls the stored replies ask for, each with the turns that did. They
    are named by the id the reply gives them, also when a call of that tool is in ``tools`` by
    its place: nothing says that the two are one call, and a ``retry=True`` tool that acted and
    raised leaves nothing.

    ``approvals`` are the approvals the loop asked for outside a tool. ``rows`` holds the number
    of the last spend row of a turn or a tool: the database gives them out in order, so they say
    which came first when two machines' clocks do not agree. ``first_rows`` holds the number of
    the first one, whatever became of it: given back, billed late, or set aside by a retry.
    ``paid_before`` holds the number of the newest one when an approval was asked or decided, by
    the approval or by the tool that asked it. An approval of Keel 0.6.0 or earlier has none.
    ``approved`` are all that asked for one, by the same names.
    """

    turns: dict[str, str] = field(default_factory=dict)
    tools: dict[str, str] = field(default_factory=dict)
    finished: set[str] = field(default_factory=set)
    asked: defaultdict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    approvals: dict[str, str] = field(default_factory=dict)
    rows: dict[str, int] = field(default_factory=dict)
    first_rows: dict[str, int] = field(default_factory=dict)
    paid_before: dict[str, int] = field(default_factory=dict)
    approved: set[str] = field(default_factory=set)

    def all(self) -> dict[str, str]:
        """Each call with its time. One that only a reply asks for has that of the last reply."""

        asked = {one: max(self.turns[turn] for turn in turns) for one, turns in self.asked.items()}
        return {**self.approvals, **asked, **self.tools, **self.turns}


def loop_calls(conn: Conn, run: str) -> LoopCalls:
    """Every call ``run`` has a trace of. The one place that says what a trace is."""

    found = LoopCalls()

    def tool(name: str, at: str) -> None:
        found.tools[name] = max(at, found.tools.get(name, ""))

    for row in conn.execute(
        f"SELECT key, token, status, result, lease_expires_at FROM idempotency WHERE {KEY_STARTS}",
        prefix_range(f"{run}:"),
    ).fetchall():
        key, at = str(row["key"]), str(row["lease_expires_at"])
        tail = key[len(run) + 1 :]
        kept = body(row["result"]) or {}
        if row["token"] == "wrap" and row["status"] == "completed":
            # Read first, since a ``wrap()`` step can have any name, also one shaped as a tool
            # call or as a model call inside a ``run()`` step (``{step}:live:...``). The latter
            # are not in here: every release stored the step list of a ``run()`` before its work.
            found.turns[tail] = at
            for asked in asked_calls(tail, kept):
                found.asked[asked].add(tail)
        elif tail.startswith("tool:"):
            # ``tool:{name}:{n}`` itself, or a row of it: ``:attempts``, ``:denied``.
            called = tail if is_tool_call(tail) else tail.rpartition(":")[0]
            if is_tool_call(called):
                tool(called, at)
                if called == tail and row["status"] == "completed":
                    found.finished.add(called)
        elif (label := wait_name(run, key)) is not None:
            if (call := _asking_tool(label, kept)) is not None:
                tool(call, at)
            elif kept.get("approval"):
                found.approvals[label] = at
            if kept.get("approval"):
                found.approved.add(call or label)
                if isinstance(kept.get("last_charge"), int):
                    found.paid_before[call or label] = kept["last_charge"]
    for row in conn.execute(
        "SELECT id, step_key, status, at FROM spend WHERE run_id = ? ORDER BY id",
        (run,),
    ).fetchall():
        key = str(row["step_key"] or "")
        tail = key[len(run) + 1 :]
        if not key.startswith(f"{run}:"):
            continue
        name = charged_name(tail)
        found.first_rows.setdefault(name, int(row["id"]))
        # A charge an earlier retry set aside.
        if "#retried-" in tail.rpartition(":")[2]:
            continue
        if name.startswith("tool:") and is_tool_call(name) and name not in found.turns:
            tool(name, str(row["at"]))
            found.rows[name] = int(row["id"])
        elif name == tail and row["status"] == "settled":
            found.turns.setdefault(name, str(row["at"]))
            found.rows[name] = int(row["id"])
    return found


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


def unplaced(calls: LoopCalls, redone: set[str]) -> set[str]:
    """The approvals that no spend row says came before the replies ``redone`` replaces.

    One of Keel 0.6.0 or earlier keeps no number, and a reply that was charged to another store
    has none. Only a clock is left then, and it can have been set back. The approval of a tool
    call that finished is not one: the call replays its result, so it allows nothing more.
    """

    if not all(one in calls.rows for one in redone if one in calls.turns):
        return calls.approved - calls.finished
    return calls.approved - calls.finished - calls.paid_before.keys()


def calls_after(calls: LoopCalls, redone: set[str]) -> list[str]:
    """The calls made after a reply the retry of ``redone`` replaces, that it keeps.

    They came from that reply. After another one a kept turn stops the run with
    ``StepMismatch``, and a tool acts a second time when its call gets a new id, as each agent
    SDK gives it. A wait for a signal or a timer is not one: its answer came from outside.

    A call is later when its time or its spend row says so, and when such a reply asked for it. A
    call that only may be later is named: the person who retries can then look. So is an approval
    that the spend rows do not place (``unplaced``), whatever its time says.
    """

    replaced = [one for one in redone if one in calls.turns]
    if not replaced:
        return []
    since = min(calls.turns[one] for one in replaced)
    first = min((calls.rows[one] for one in replaced if one in calls.rows), default=None)
    everything = calls.all()
    unknown = unplaced(calls, redone)

    def later(one: str) -> bool:
        if one in calls.asked and one not in calls.tools:
            return False
        if one in unknown:
            return True
        row, before = calls.rows.get(one), calls.paid_before.get(one)
        return everything[one] >= since or (
            first is not None
            and ((row is not None and row > first) or (before is not None and before >= first))
        )

    after = {one for one in everything if later(one)}
    gone = after | redone
    for one, turns in calls.asked.items():
        # One id in two replies, as some providers give: the finished call of a kept reply
        # stands, and the later one read its result.
        if turns & gone and not (one in calls.finished and turns - gone):
            after.add(one)
    return sorted(after - redone, key=lambda one: (everything[one], one))
