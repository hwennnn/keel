"""Check what a soak left behind: one ``Check`` per invariant, each read only from what a person
could read after an incident (the store, ``run_status``, ``run_report``, the external systems'
record, the statuses the driver polled and the times of its actions), never from a worker."""

from __future__ import annotations

import base64
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from tests.soak.external import External, credential
from tests.soak.workflow import (
    APPROVAL_STEP,
    CALL_COST,
    CHECK_STEPS,
    CHILD_COST,
    CHILD_OP,
    CHILD_STEP,
    GATED_STEP,
    HOLD_OP,
    MODEL_STEPS,
    ONCE,
    PAID_OPS,
    STEP_MODEL,
    STEP_NAMES,
    TURNS,
    WAIT_STEP,
    WHEN_STEPS,
    child_id,
    digest,
    loop_id,
)

from keel import render_report, run_report, run_status
from keel.api import RunStatus
from keel.spend.ledger import HOLD_PROVIDER
from keel.store.dialect import is_postgres
from keel.store.readonly import open_readonly

_CENT = 1e-9
# A call is billed milliseconds after its reply, so its process may have died before billing it
# only when it was killed, drained or lost its connections this soon after the call.
_BILL_SECONDS = 2.0
_SYSTEMS = ("hr", "accounts", "tickets", "chat", "search")
_FINAL = ("done", "cancelled", "denied")  # ``failed`` and ``waiting`` need a reason
_AFTER_GATE = STEP_NAMES[STEP_NAMES.index(APPROVAL_STEP) + 1 :]
# What a poller may read after a final word with no retry_from: a done run started again reads
# done while it replays.
_MAY_FOLLOW = {"done": ("done",), "denied": ("denied", "cancelled")}
_PRICED_TOOLS = tuple(f"tool:{name}:" for name in PAID_OPS if name != "turn")


@dataclass(frozen=True)
class Action:
    """One thing the driver did, in wall-clock seconds: an operator action on ``run_id``; a
    ``stall`` of ``pid`` (``ok``: longer than the lease); a ``kill`` or ``term`` sent to
    ``pid``; the ``exit`` of a drained ``pid``; a ``drop_connections``; or a ``lock_held``, a
    time one Postgres session (``detail``) was seen to hold the store's write lock."""

    kind: str
    run_id: str
    began: float
    ended: float
    ok: bool
    detail: str = ""
    pid: int | None = None


@dataclass
class RunRecord:
    """One run's plan and every status word the driver saw. A ``history`` entry is ``(first,
    last, word)``: the store held ``word`` by ``first`` and still at ``last``."""

    run_id: str
    tenant: str
    input: dict[str, Any]
    leave_waiting: bool = False
    history: list[tuple[float, float, str | None]] = field(default_factory=list)


@dataclass(frozen=True)
class Evidence:
    store: str
    schema: str | None
    external: External
    runs: Sequence[RunRecord]
    actions: Sequence[Action]
    spend_cap: float
    tenant_caps: Mapping[str, float]
    account_cap: float
    lease_seconds: float
    logs: Sequence[Path] = ()


@dataclass
class Check:
    """One invariant's verdict. ``run_ids`` are the runs that break it."""

    name: str
    claim: str
    ok: bool = True
    note: str = ""
    problems: list[str] = field(default_factory=list)
    run_ids: list[str] = field(default_factory=list)

    def fail(self, run_id: str | None, problem: str) -> None:
        self.ok = False
        self.problems.append(problem if run_id is None else f"{run_id}: {problem}")
        if run_id is not None and run_id not in self.run_ids:
            self.run_ids.append(run_id)


@dataclass
class _Stored:
    """Everything the store holds for the soak's runs, read once after the workers stopped."""

    rows: dict[str, dict[str, dict[str, Any]]]
    spend: dict[str, list[dict[str, Any]]]
    events: dict[str, list[dict[str, Any]]]
    status: dict[str, RunStatus]
    reports: dict[str, Any]
    report_errors: dict[str, str]
    text: str
    done_at: dict[str, float] = field(default_factory=dict)  # when run() last stored done
    parents: dict[str, str] = field(default_factory=dict)

    def tries(self, run: str) -> list[dict[str, Any]]:
        """The bodies of ``run``'s ``step_attempt`` events, each with its time as ``_at``."""

        return [
            {**event["body"], "_at": event["at"], "_seq": event["seq"]}
            for event in self.events[run]
            if event["field"] == "step_attempt" and isinstance(event["body"], dict)
        ]


def audit(evidence: Evidence) -> tuple[list[Check], dict[str, int]]:
    """Every invariant's verdict, in a fixed order, and counts of the cases the soak exists for,
    so a pass that never killed a worker inside a call can be told from one that did."""

    stored = _read_store(evidence)
    calls = evidence.external.calls()
    effects = evidence.external.effects()
    tries = [body for run in evidence.runs for body in stored.tries(run.run_id)]
    stalls = _stalls(evidence)
    hits = {
        "died_in_a_call": sum(1 for c in calls if c["outcome"] == "started"),
        "died_after_a_write": sum(
            1 for c in calls if c["outcome"] == "committed" and c["ended"] is None
        ),
        "replies_lost_after_a_write": sum(
            1 for c in calls if c["outcome"] == "committed" and c["fault"] == "lost_reply"
        ),
        "writes_found_by_reconcile": sum(1 for t in tries if t.get("outcome") == "reconciled"),
        "tries_that_raised": sum(1 for t in tries if t.get("outcome") == "error"),
        "tries_recorded_by_the_next_start": sum(1 for t in tries if t.get("recovered")),
        "steps_skipped_by_their_when": sum(1 for t in tries if t.get("outcome") == "skipped"),
        "steps_sent_back_by_retry_from": sum(
            len(_retried(stored, r.run_id)) for r in evidence.runs
        ),
        "workers_stalled_past_the_lease": sum(1 for stall in stalls if stall.ok),
        "calls_open_through_a_stall": sum(
            1 for call in calls if _stall_over(stalls, call, call["ended"] or float("inf"))
        ),
        "writes_sent_after_a_stall": len(_sent_after_a_stall(evidence, calls, effects)),
        "late_billed_calls": sum(stored.status[r.run_id].late_billed for r in evidence.runs),
        "fenced_steps": sum(stored.status[r.run_id].fenced for r in evidence.runs),
        "paid_loop_calls_answered": sum(
            1 for c in calls if c["op"] in PAID_OPS and c["outcome"] == "ok"
        ),
        "paid_loop_calls_billed_late": sum(
            1
            for r in evidence.runs
            for row in stored.spend[loop_id(r.run_id)]
            if row["status"] == "settled" and row["late"]
        ),
        "unpriced_tool_calls_answered": sum(
            1 for c in calls if c["op"] == HOLD_OP and c["outcome"] == "ok"
        ),
        "child_runs_started": sum(1 for r in evidence.runs if child_id(r.run_id) in stored.parents),
        "child_run_calls_answered": sum(
            1 for c in calls if c["op"] == CHILD_OP and c["outcome"] == "ok"
        ),
    }
    checks: list[Callable[..., Check]] = [
        _settled,
        _exactly_once,
        _outputs_seen,
        _spend,
        _paid_calls,
        _holds,
        _child_runs,
        _models,
        _replies,
        _decisions,
        _caps,
        _cancelled,
        _denied,
        _status_order,
        _credentials,
        _reports,
        _tenants,
    ]
    return [check(evidence, stored, calls, effects) for check in checks], hits


def _stalls(evidence: Evidence) -> list[Action]:
    return [action for action in evidence.actions if action.kind == "stall"]


def _stall_over(stalls: Sequence[Action], call: Mapping[str, Any], by: float) -> Action | None:
    """The stall of ``call``'s process that began after the call did and ended before ``by``."""

    for stall in stalls:
        if call["pid"] == stall.pid and call["at"] < stall.began and stall.ended < by:
            return stall
    return None


def _sent_after_a_stall(evidence: Evidence, calls: Any, effects: Any) -> set[str]:
    """The ids of writes a takeover during their worker's stall explains.

    A stopped process does not see its lease run out; it wakes and finishes the call it was in,
    after another worker ran the step. Such a write is excused when its worker was stopped
    longer than the lease between starting the call and writing, and another write of the same
    record comes from a different process whose call began at least one lease after the stalled
    call began (the stalled worker renewed just before its call). Writes are read in the order
    the system holds them, and an excused write does not excuse another.
    """

    stalls = [stall for stall in _stalls(evidence) if stall.ok]
    by_id = {call["id"]: call for call in calls}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for effect in effects:
        if effect["call_id"] in by_id:
            groups[(effect["kind"], effect["key"])].append(effect)
    excused: set[str] = set()
    for found in groups.values():
        for effect in found:
            call = by_id[effect["call_id"]]
            stall = _stall_over(stalls, call, effect["at"])
            if stall is None:
                continue
            taken_over_at = call["at"] + evidence.lease_seconds
            if any(
                other is not effect
                and other["id"] not in excused
                and by_id[other["call_id"]]["pid"] != call["pid"]
                and by_id[other["call_id"]]["at"] >= taken_over_at
                for other in found
            ):
                excused.add(effect["id"])
    return excused


def _deaths(evidence: Evidence, calls: Any, kinds: tuple[str, ...]) -> dict[Any, list[float]]:
    """When each pid may have died: the driver's actions of ``kinds`` (a ``drop_connections``
    under None, for every pid), and each fault that killed its caller."""

    ends: dict[int | None, list[float]] = defaultdict(list)
    for action in evidence.actions:
        if action.kind in kinds:
            ends[None if action.kind == "drop_connections" else action.pid].append(action.began)
    for call in calls:
        if call["fault"] in ("die_before", "die_after"):
            # The kill comes after the fault's pause, so the system notes when.
            died = call.get("died")
            ends[call["pid"]].append(float(died) if died is not None else float(call["at"]))
    return ends


def _killed_before_saving(evidence: Evidence, calls: Any) -> set[int]:
    """The write calls whose process never ended them, drew ``die_after``, or may have died
    from the call's start to ``_BILL_SECONDS`` after its end."""

    ends = _deaths(evidence, calls, ("kill", "term"))
    found = set()
    for call in calls:
        if call["outcome"] != "committed":
            continue
        if call["ended"] is None or call["fault"] == "die_after":
            found.add(call["id"])
            continue
        until = call["ended"] + _BILL_SECONDS
        if any(call["at"] <= at <= until for at in ends[call["pid"]]):
            found.add(call["id"])
    return found


def _adopted(stored: _Stored, run: str, step: str) -> bool:
    """Whether the try that stored ``step`` was a reconcile that found the record there."""

    stored_by = [
        body["outcome"]
        for body in stored.tries(run)
        if body.get("step") == step and body.get("outcome") in ("done", "reconciled")
    ]
    return stored_by[-1:] == ["reconciled"]


def _maybe_unbilled(
    evidence: Evidence, calls: Any, ops: tuple[str, ...] = ("complete",)
) -> set[int]:
    """The answered calls of ``ops`` whose process may have died, or lost its connections,
    from the call's start to ``_BILL_SECONDS`` after its end, a stall in that time moving the
    end, and so does a session seen to hold the write lock then: the bill waits for it. A
    SIGTERM alone excuses nothing: a drained process bills what returns until it exits.
    """

    stalls = _stalls(evidence)
    held = sorted((a.began, a.ended) for a in evidence.actions if a.kind == "lock_held")
    ends = _deaths(evidence, calls, ("kill", "exit", "drop_connections"))
    found = set()
    for call in calls:
        if call["op"] not in ops or call["outcome"] != "ok":
            continue
        until = call["ended"] + _BILL_SECONDS
        for stall in stalls:
            if stall.pid == call["pid"] and call["at"] < stall.began < until:
                until = max(until, stall.ended + _BILL_SECONDS)
        for began, ended in held:
            if began < until and ended > call["ended"]:
                until = max(until, ended + _BILL_SECONDS)
        if any(call["at"] <= at <= until for at in ends[call["pid"]] + ends[None]):
            found.add(call["id"])
    return found


def _repeated_after_a_stall(evidence: Evidence, calls: Any, effects: Any) -> set[str]:
    """The runs that hold a second account, grant or ticket because a stalled worker woke."""

    late = _sent_after_a_stall(evidence, calls, effects)
    kinds = set(ONCE.values())
    seen: Counter[tuple[str, str]] = Counter(
        (effect["kind"], effect["key"]) for effect in effects if effect["kind"] in kinds
    )
    return {
        effect["run_id"]
        for effect in effects
        if effect["id"] in late and seen[(effect["kind"], effect["key"])] > 1
    }


def _read_store(evidence: Evidence) -> _Stored:
    # The research loop and its child run each bill and checkpoint under a run id of their own.
    ids = [run.run_id for run in evidence.runs] + [loop_id(run.run_id) for run in evidence.runs]
    ids += [child_id(run.run_id) for run in evidence.runs]
    wanted = set(ids)
    rows: dict[str, dict[str, dict[str, Any]]] = {run: {} for run in ids}
    spend: dict[str, list[dict[str, Any]]] = {run: [] for run in ids}
    events: dict[str, list[dict[str, Any]]] = {run: [] for run in ids}
    dump: list[str] = []
    done_at: dict[str, float] = {}
    parents: dict[str, str] = {}
    with open_readonly(evidence.store, schema=evidence.schema) as reader:
        for row in reader.fetchall("SELECT run_id, parent_run_id FROM run_parent"):
            if row["run_id"] in wanted or row["parent_run_id"] in wanted:
                parents[str(row["run_id"])] = str(row["parent_run_id"])
        for row in reader.fetchall(
            "SELECT key, token, status, result, lease_expires_at FROM idempotency"
        ):
            dump.append(json.dumps([str(row[name]) for name in ("key", "token", "result")]))
            run, _, tail = str(row["key"]).partition(":")
            if run in wanted:
                rows[run][tail] = {
                    "status": row["status"],
                    "at": row["lease_expires_at"],
                    "body": _json(row["result"]),
                }
        for row in reader.fetchall(
            "SELECT id, at, run_id, step_key, status, cost_usd, late_billed, "
            "lease_expires_at, provider FROM spend ORDER BY id"
        ):
            dump.append(json.dumps([str(row["step_key"])]))
            if row["run_id"] in wanted:
                spend[row["run_id"]].append(
                    {
                        "id": int(row["id"]),
                        "at": _time(row["at"]),
                        "step_key": str(row["step_key"] or ""),
                        "status": row["status"],
                        "cost": float(row["cost_usd"]),
                        "late": bool(row["late_billed"]),
                        "hold": row["provider"] == HOLD_PROVIDER,
                    }
                )
        for row in reader.fetchall(
            "SELECT seq, entity, field, value, recorded_at FROM events ORDER BY seq"
        ):
            dump.append(json.dumps([str(row["entity"]), str(row["value"])]))
            if row["entity"] in wanted:
                events[row["entity"]].append(
                    {
                        "seq": row["seq"],
                        "field": row["field"],
                        "at": str(row["recorded_at"]),
                        "body": _json(row["value"]),
                    }
                )
        for row in reader.fetchall("SELECT span_id, name, status, detail, ended_ns FROM spans"):
            dump.append(json.dumps([str(row[name]) for name in ("span_id", "name", "detail")]))
            run, _, tail = str(row["span_id"]).partition(":")
            if run in wanted and tail == "run" and row["status"] == "ok":
                done_at[run] = int(row["ended_ns"]) / 1e9
    status = {run: run_status(evidence.store, run, schema=evidence.schema) for run in ids}
    reports: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for run in (run.run_id for run in evidence.runs):
        try:
            reports[run] = run_report(evidence.store, run, schema=evidence.schema)
            dump.append(render_report(reports[run]))
        except Exception as exc:  # the finding: the report must render for every run
            errors[run] = f"{type(exc).__name__}: {exc}"
    return _Stored(rows, spend, events, status, reports, errors, "\n".join(dump), done_at, parents)


def _json(raw: object) -> Any:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _retried(stored: _Stored, run: str) -> set[str]:
    """The steps a ``retry_from`` sent back at least once."""

    steps: set[str] = set()
    for event in stored.events[run]:
        if event["field"] == "retry_started" and isinstance(event["body"], dict):
            steps.update(event["body"].get("steps") or ())
    return steps


def _sent_back(stored: _Stored, run: str) -> set[str]:
    """The steps whose checkpoint a ``retry_from`` dropped, whether or not a start took it up:
    a mark no start took up leaves no ``retry_started``, only the operator ``retry`` action."""

    steps = _retried(stored, run)
    for event in stored.events[run]:
        body = event["body"]
        if (
            event["field"] == "operator_action"
            and isinstance(body, dict)
            and body.get("action") == "retry"
        ):
            steps.add(str(body.get("step")))
    return steps


def _retried_at(stored: _Stored, run: str, step: str) -> float:
    """When the latest ``retry_from`` that sent ``step`` back was stored; 0.0 if none did."""

    times = [
        _time(event["at"])
        for event in stored.events[run]
        if event["field"] == "retry_started"
        and isinstance(event["body"], dict)
        and step in (event["body"].get("steps") or ())
    ]
    return max(times, default=0.0)


def _settled(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "settled",
        "every run ended, or waits on a signal nobody sent; none is stuck running, queued "
        "or interrupted (a run whose check found the write a stalled worker repeated fails, "
        "and that is the check doing its job)",
    )
    words: Counter[str] = Counter()
    repeated = _repeated_after_a_stall(evidence, calls, effects)
    # The account cap counts the research loops' rows too.
    account_spent = sum(
        _charged(stored, run.run_id) + _charged(stored, loop_id(run.run_id))
        for run in evidence.runs
    )
    tenant_spent: dict[str, float] = defaultdict(float)
    for run in evidence.runs:
        tenant_spent[run.tenant] += _charged(stored, run.run_id)
    for run in evidence.runs:
        status = stored.status[run.run_id]
        word = status.status
        if word in _FINAL:
            words[str(word)] += 1
        elif word == "waiting":
            signalled = f"signal:{status.wait_name}:0" in stored.rows[run.run_id]
            if run.leave_waiting and status.wait_name == WAIT_STEP and not signalled:
                words["waiting"] += 1
            else:
                check.fail(run.run_id, f"still waiting on {status.wait_name} after the drain")
        elif word == "failed":
            failed = (stored.reports.get(run.run_id) or {}).get("failed") or {}
            room = min(
                evidence.spend_cap - _charged(stored, run.run_id),
                evidence.tenant_caps[run.tenant] - tenant_spent[run.tenant],
                evidence.account_cap - account_spent,
            )
            if failed.get("error") == "BudgetExceeded" and room < CALL_COST - _CENT:
                words["failed (over a cap)"] += 1
            elif failed.get("error") == "CheckFailed" and run.run_id in repeated:
                words["failed (a check caught a write repeated after a stall)"] += 1
            else:
                check.fail(
                    run.run_id,
                    f"failed at {failed.get('step')} with {failed.get('error')}: "
                    f"{str(failed.get('message'))[:160]}",
                )
        else:
            check.fail(run.run_id, f"status is {word} after the drain")
    check.note = ", ".join(f"{count} {word}" for word, count in sorted(words.items()))
    return check


def _charged(stored: _Stored, run: str) -> float:
    return float(stored.status[run].charged_usd)


def _exactly_once(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "exactly_once",
        "a write step with a reconcile, or whose system dedupes on the key, wrote once per "
        "step key, and a stored result names a write that exists, the one no stall excused "
        "unless a reconcile adopted a record or that write's process died before storing it "
        "(a write a worker sent when it woke from a stall longer than the lease, after "
        "another process took the step over, is the documented exception)",
    )
    late = _sent_after_a_stall(evidence, calls, effects)
    killed = _killed_before_saving(evidence, calls)
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for effect in effects:
        by_key[(effect["kind"], effect["key"])].append(effect)
    kinds = set(ONCE.values())
    excused = 0
    for (kind, key), found in sorted(by_key.items()):
        if kind not in kinds:
            continue
        counted = [effect for effect in found if effect["id"] not in late]
        excused += len(found) - len(counted)
        if len(counted) > 1:
            ids = ", ".join(str(effect["id"]) for effect in counted)
            check.fail(found[0]["run_id"], f"{kind} written {len(counted)} times for {key} ({ids})")
    finished = 0
    for run in evidence.runs:
        for step, kind in ONCE.items():
            row = stored.rows[run.run_id].get(step)
            if row is None or row["status"] != "completed":
                continue
            finished += 1
            found = by_key.get((kind, f"{run.run_id}:{step}"), [])
            if not found:
                check.fail(run.run_id, f"{step} is checkpointed and the system holds no {kind}")
                continue
            if not isinstance(row["body"], dict):
                continue
            named = row["body"].get("id")
            if named not in {effect["id"] for effect in found}:
                check.fail(run.run_id, f"{step} stored {named}, which the system does not hold")
                continue
            counted = [effect for effect in found if effect["id"] not in late]
            # The write no stall excuses is the one stored, unless a reconcile adopted a record
            # already there or that write's process died before storing it.
            if (
                len(counted) == 1
                and named != counted[0]["id"]
                and not _adopted(stored, run.run_id, step)
                and counted[0]["call_id"] not in killed
            ):
                check.fail(
                    run.run_id,
                    f"{step} stored {named}, not {counted[0]['id']}, the write no stall excuses",
                )
    repeats = sum(
        len(found) - 1 for (kind, _), found in by_key.items() if kind == "message" and found
    )
    check.note = (
        f"{finished} finished write steps; {repeats} repeated chat messages "
        "(notify_manager has no reconcile, so a repeat is the documented limit); "
        f"{excused} writes repeated by a worker that woke after a stall"
    )
    return check


def _outputs_seen(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "outputs_seen",
        "every output a step was given for an earlier step is that step's stored checkpoint, "
        "unless a retry_from replaced or dropped it",
    )
    compared = 0
    for run in evidence.runs:
        rows = stored.rows[run.run_id]
        redone = _sent_back(stored, run.run_id)
        expected: dict[str, str | None] = {}
        for step in STEP_NAMES:
            if step in CHECK_STEPS:
                continue
            row = (
                rows.get(f"wait:{step}:0") if step in (WAIT_STEP, APPROVAL_STEP) else rows.get(step)
            )
            if row is None or row["status"] != "completed" or not isinstance(row["body"], dict):
                expected[step] = None
            elif step in (WAIT_STEP, APPROVAL_STEP):
                payload = row["body"].get("payload")
                expected[step] = digest(
                    payload if isinstance(payload, dict) else {"value": payload}
                )
            else:
                expected[step] = digest(row["body"])
        for call in calls:
            if call["run_id"] != run.run_id:
                continue
            for step, seen in (call["detail"].get("saw") or {}).items():
                if step in redone or step in CHECK_STEPS:
                    continue
                compared += 1
                if expected.get(step) != seen:
                    check.fail(
                        run.run_id,
                        f"{call['step']} (call {call['id']}) was given an output of {step} "
                        "that is not its checkpoint",
                    )
    check.note = f"{compared} outputs compared"
    return check


def _spend(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "spend",
        "recorded spend is the sum of the settled model calls, each step is billed once per "
        "time it ran, each model call that answered is billed once (late bills included) unless "
        "its process died before it could bill, each settled row is charged to one try (the "
        "report's unrecorded try, for a row whose worker died before it recorded the try in a "
        "run cancelled before any start replayed the step), and no "
        "reservation is still held (a call that returned after its lease was lost is billed "
        "late: on the step's own row when no other worker took the step or when its reply is "
        "the one stored, which is then the step's charge, and otherwise on a row of its own; "
        "a call whose settle found the row taken is billed too)",
    )
    completions: Counter[tuple[str, str]] = Counter()
    owed: Counter[tuple[str, str]] = Counter()  # answered calls whose process lived to bill
    at_risk = _maybe_unbilled(evidence, calls)
    for call in calls:
        if call["op"] == "complete" and call["outcome"] == "ok":
            completions[(call["run_id"], call["step"])] += 1
            owed[(call["run_id"], call["step"])] += call["id"] not in at_risk
    total = 0.0
    late_bills = 0
    for run in evidence.runs:
        status = stored.status[run.run_id]
        rows = stored.spend[run.run_id]
        settled = [row for row in rows if row["status"] == "settled"]
        total += sum(row["cost"] for row in settled)
        late = [row for row in settled if row["late"]]
        late_bills += len(late)
        answered = sum(n for (name, _step), n in completions.items() if name == run.run_id)
        if len(settled) > answered:
            check.fail(
                run.run_id, f"{len(settled)} settled rows and the model answered {answered} times"
            )
        if status.late_billed != len(late):
            check.fail(run.run_id, f"run_status counts {status.late_billed} late bills")
        if abs(status.settled_usd - sum(row["cost"] for row in settled)) > _CENT:
            check.fail(run.run_id, "run_status settled_usd is not the sum of the settled rows")
        if abs(status.settled_usd - CALL_COST * len(settled)) > _CENT:
            check.fail(run.run_id, f"{len(settled)} settled rows cost {status.settled_usd:.4f}")
        if status.reserved or status.reserved_usd > _CENT:
            check.fail(run.run_id, f"{status.reserved} reservation still held after the drain")
        redone = Counter(
            step
            for event in stored.events[run.run_id]
            if event["field"] == "retry_started" and isinstance(event["body"], dict)
            for step in event["body"].get("steps") or ()
        )
        billed: Counter[str] = Counter()
        current: Counter[str] = Counter()
        bills: Counter[str] = Counter(  # every bill of a step, late ones included
            row["step_key"].partition(":")[2].partition("#")[0]
            for row in settled
            if row["cost"] > 0
        )
        for row in settled:
            # A late bill on the step's own key is its charge; one keyed ``#late`` is a call
            # whose reply is not the step's.
            if row["late"] and "#" in row["step_key"]:
                continue
            step = row["step_key"].partition(":")[2].partition("#")[0]
            billed[step] += 1
            current[row["step_key"]] += 1
        for key, count in current.items():
            if count > 1:
                check.fail(run.run_id, f"{count} settled rows share the step key {key}")
        for step, count in billed.items():
            if step not in MODEL_STEPS:
                check.fail(run.run_id, f"a settled row names {step}, which is not a model step")
            if count > 1 + redone[step]:
                check.fail(
                    run.run_id,
                    f"{step} is billed {count} times after {redone[step]} retries",
                )
        for step in MODEL_STEPS:
            answered, lived = completions[(run.run_id, step)], owed[(run.run_id, step)]
            if bills[step] > answered:
                check.fail(
                    run.run_id,
                    f"{step} has {bills[step]} bills and the model answered {answered} times",
                )
            elif bills[step] < lived:
                check.fail(
                    run.run_id,
                    f"{step} has {bills[step]} bills and the model answered {lived} calls whose "
                    "process lived to bill them",
                )
        if status.status == "done":
            for step in MODEL_STEPS:
                if _answer(stored, run.run_id, step) is False:
                    continue
                if current[f"{run.run_id}:{step}"] != 1:
                    check.fail(run.run_id, f"done, and {step} has no settled row of its own")
        report = stored.reports.get(run.run_id)
        if report is not None:
            tries = sum(
                float(attempt.get("charge_usd") or 0.0)
                for step in report["steps"]
                for attempt in step["attempts"]
            )
            if abs(tries - status.settled_usd) > _CENT:
                check.fail(
                    run.run_id,
                    f"the report's tries charge {tries:.4f} and the run settled "
                    f"{status.settled_usd:.4f}",
                )
        _charged_once(
            check,
            run.run_id,
            settled,
            stored.events[run.run_id],
            report if status.status == "cancelled" else None,
        )
    check.note = (
        f"${total:.2f} settled over {sum(completions.values())} model calls, "
        f"{late_bills} of them billed late, {len(at_risk)} answered just before their process died"
    )
    return check


def _bill_counts(check: Check, run_id: str, key: str, bills: list, answered: list, lived: list):
    """A key's bills are no more than its answered calls, and no fewer than those whose process
    lived to bill them."""

    if len(bills) > len(answered):
        check.fail(run_id, f"{key} has {len(bills)} bills and {len(answered)} calls answered")
    elif len(bills) < len(lived):
        check.fail(
            run_id,
            f"{key} has {len(bills)} bills and {len(lived)} calls answered whose "
            "process lived to bill them",
        )


def _paid_calls(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    """Each wrapped turn and paid search, keyed ``{loop}:{turn}`` or ``{loop}:tool:{name}:{i}``,
    is billed on its key or ``{key}#late``; at most one row is the key's own, and in a done run
    each stored result is charged on its own key once (a replay settles a dead worker's row).
    """

    check = Check(
        "paid_calls",
        "every wrapped model turn and priced durable_tool call (sync and async) that answered "
        "is billed once, on its key or its #late row, unless its process died or lost its "
        "store connections before it could bill; no key has two rows of its own; in "
        "a done run each stored turn and search result is charged on its own key; and no "
        "research loop still holds a reservation",
    )
    at_risk = _maybe_unbilled(evidence, calls, PAID_OPS)
    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for call in calls:
        if call["op"] in PAID_OPS:
            by_key[call["key"]].append(call)
    keys = bills_total = taken = 0
    for run in evidence.runs:
        loop = loop_id(run.run_id)
        settled = [row for row in stored.spend[loop] if row["status"] == "settled"]
        named = {row["step_key"].partition("#")[0] for row in settled}
        named |= {c["key"] for c in calls if c["run_id"] == run.run_id and c["op"] in PAID_OPS}
        for key in sorted(named):
            keys += 1
            answered = [c for c in by_key.get(key, []) if c["outcome"] == "ok"]
            lived = [c for c in answered if c["id"] not in at_risk]
            own = [row for row in settled if row["step_key"] == key]
            bills = [
                row
                for row in settled
                if row["step_key"] in (key, f"{key}#late") and row["cost"] > 0
            ]
            odd = sorted(
                {
                    row["step_key"]
                    for row in settled
                    if row["step_key"].startswith(f"{key}#") and row["step_key"] != f"{key}#late"
                }
            )
            bills_total += len(bills)
            taken += sum(1 for row in own if row["late"])
            _bill_counts(check, run.run_id, key, bills, answered, lived)
            if len(own) > 1:
                check.fail(run.run_id, f"{key} has {len(own)} settled rows of its own")
            if odd:
                check.fail(run.run_id, f"{key} has rows keyed {odd}")
        loop_status = stored.status[loop]
        if loop_status.reserved or loop_status.reserved_usd > _CENT:
            check.fail(run.run_id, f"{loop} still holds {loop_status.reserved} reservations")
        if stored.status[run.run_id].status != "done":
            continue
        for tail, row in stored.rows[loop].items():
            body = row["body"] if isinstance(row["body"], dict) else {}
            turn = tail.isdigit()
            tool = tail.startswith(_PRICED_TOOLS) and not tail.endswith(":attempts")
            if row["status"] != "completed" or not (turn or (tool and body.get("ok") is True)):
                continue
            own = [r for r in settled if r["step_key"] == f"{loop}:{tail}" and r["cost"] > 0]
            if len(own) != 1:
                check.fail(
                    run.run_id, f"{loop}:{tail} is stored and has {len(own)} charges of its own"
                )
    check.note = (
        f"{keys} turn and search keys, {bills_total} bills, {taken} taken on the key's own row "
        f"late, {len(at_risk)} answered just before their process died"
    )
    return check


def _holds(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    """An unpriced ``durable_tool`` holds a row while it runs, and the replay after a dead
    worker drops it, so a done run has every result stored and no hold left. A run that is not
    done is not judged: the next start takes its hold over."""

    check = Check(
        "holds",
        "a done run has a stored result for every unpriced durable_tool call of its research "
        "loop, and no hold row is left under the run, its loop or its child run",
    )
    done = stored_results = 0
    for run in evidence.runs:
        if stored.status[run.run_id].status != "done":
            continue
        done += 1
        loop = loop_id(run.run_id)
        for owner in (run.run_id, loop, child_id(run.run_id)):
            for row in stored.spend[owner]:
                if row["hold"]:
                    check.fail(
                        run.run_id,
                        f"{row['step_key']} still has a hold row ({row['status']}) and the "
                        "run is done",
                    )
        for index in range(TURNS):
            tail = f"tool:{HOLD_OP}:{index}"
            row = stored.rows[loop].get(tail)
            body = row["body"] if row is not None and isinstance(row["body"], dict) else {}
            if row is None or row["status"] != "completed" or body.get("ok") is not True:
                check.fail(run.run_id, f"done, and {loop}:{tail} has no stored result")
            else:
                stored_results += 1
    check.note = f"{done} done runs, {stored_results} unpriced tool results stored"
    return check


def _child_runs(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    """The loop's child run is its only link, the loop's ``own``, ``with_children`` and
    ``settled_usd`` totals add up, each bill costs ``CHILD_COST`` on its key or ``#late``, and a
    done run's child is done with one row of its own."""

    check = Check(
        "child_runs",
        "the research loop's total with children is the sum of its own bills and its child "
        "run's, the store links the child to the loop and to nothing else, each answered "
        "model call of the child is billed once unless its process died or lost its store "
        "connections before it could bill, and a done run's child is done and charged once",
    )
    at_risk = _maybe_unbilled(evidence, calls, (CHILD_OP,))
    linked = total_bills = 0
    for run in evidence.runs:
        loop, child = loop_id(run.run_id), child_id(run.run_id)
        key = f"{child}:{CHILD_STEP}"
        links = sorted(name for name, parent in stored.parents.items() if parent == loop)
        linked += child in links
        if [name for name in links if name != child]:
            check.fail(run.run_id, f"{loop} is the parent of {links}")
        if stored.parents.get(child, loop) != loop:
            check.fail(run.run_id, f"{child} is linked to {stored.parents[child]}")
        for name in (run.run_id, loop):
            if name in stored.parents:
                check.fail(run.run_id, f"{name} is linked to the parent {stored.parents[name]}")
        loop_status, child_status = stored.status[loop], stored.status[child]
        if loop_status.child_runs != len(links):
            check.fail(
                run.run_id,
                f"{loop} counts {loop_status.child_runs} child runs and the store links "
                f"{len(links)}",
            )
        own = _settled_sum(stored, loop)
        below = _settled_sum(stored, child) if child in links else 0.0
        figures = (
            (f"{loop} own", loop_status.own.settled_usd, own),
            (f"{loop} with children", loop_status.with_children.settled_usd, own + below),
            (f"{loop} settled_usd", loop_status.settled_usd, own + below),
            (f"{child} own", child_status.own.settled_usd, _settled_sum(stored, child)),
            (
                f"{child} with children",
                child_status.with_children.settled_usd,
                _settled_sum(stored, child),
            ),
        )
        for label, shown, summed in figures:
            if abs(shown - summed) > _CENT:
                check.fail(
                    run.run_id,
                    f"{label} reads {shown:.4f} and its settled rows sum to {summed:.4f}",
                )
        settled = [row for row in stored.spend[child] if row["status"] == "settled"]
        bills = [row for row in settled if row["cost"] > 0]
        total_bills += len(bills)
        answered = [
            c for c in calls if c["op"] == CHILD_OP and c["key"] == key and c["outcome"] == "ok"
        ]
        lived = [c for c in answered if c["id"] not in at_risk]
        odd = sorted({row["step_key"] for row in bills} - {key, f"{key}#late"})
        if odd:
            check.fail(run.run_id, f"{child} has bills keyed {odd}")
        if any(abs(row["cost"] - CHILD_COST) > _CENT for row in bills):
            check.fail(run.run_id, f"a bill of {child} does not cost {CHILD_COST}")
        _bill_counts(check, run.run_id, key, bills, answered, lived)
        if child_status.reserved or child_status.reserved_usd > _CENT:
            check.fail(run.run_id, f"{child} still holds {child_status.reserved} reservations")
        if stored.status[run.run_id].status != "done":
            continue
        if child not in links:
            check.fail(run.run_id, f"done, and {child} is not linked to {loop}")
        if child_status.status != "done":
            check.fail(run.run_id, f"done, and {child} is {child_status.status}")
        own_rows = [row for row in bills if row["step_key"] == key]
        if len(own_rows) != 1:
            check.fail(run.run_id, f"done, and {key} has {len(own_rows)} charges of its own")
    check.note = f"{linked} child runs linked, {total_bills} bills"
    return check


def _settled_sum(stored: _Stored, run: str) -> float:
    return float(sum(row["cost"] for row in stored.spend[run] if row["status"] == "settled"))


def _charged_once(
    check: Check,
    run: str,
    settled: list[dict[str, Any]],
    events: list[dict[str, Any]],
    cancelled: dict[str, Any] | None,
) -> None:
    """Each settled row that cost something is listed by one try, and a try charges what its
    rows cost. In a cancelled run (``cancelled`` is its report) a row settled after the step's
    last try, by a worker killed before recording it, is the report's ``unrecorded`` try."""

    cost = {row["id"]: row["cost"] for row in settled if row["cost"] > 0}
    listed: Counter[int] = Counter()
    last_try: dict[str, float] = {}
    for event in events:
        body = event["body"]
        if event["field"] != "step_attempt" or not isinstance(body, dict):
            continue
        rows = [int(row_id) for row_id in body.get("spend_rows") or ()]
        listed.update(rows)
        last_try[str(body.get("step"))] = _time(event["at"])
        charge = float(body.get("charge_usd") or 0.0)
        if abs(charge - sum(cost.get(row_id, 0.0) for row_id in rows)) > _CENT:
            check.fail(run, f"a try of {body.get('step')} charges {charge:.4f} for rows {rows}")
    unrecorded: Counter[str] = Counter()
    for row in settled:
        step = row["step_key"].partition(":")[2].partition("#")[0]
        if (
            cancelled is not None
            and row["id"] in cost
            and not listed[row["id"]]
            and last_try.get(step, 0.0) < row["at"]
        ):
            unrecorded[step] += row["cost"]
            listed[row["id"]] = 1
    for row_id in sorted(set(cost) | set(listed)):
        if listed[row_id] != 1:
            check.fail(run, f"settled row {row_id} is charged by {listed[row_id]} tries")
    shown: Counter[str] = Counter()
    for step in (cancelled or {}).get("steps") or ():
        for attempt in step["attempts"]:
            if attempt.get("outcome") == "unrecorded":
                shown[step["name"]] += float(attempt["charge_usd"])
    for step in sorted(set(unrecorded) | set(shown)):
        if abs(unrecorded[step] - shown[step]) > _CENT:
            check.fail(
                run,
                f"the report's unrecorded tries of {step} charge {shown[step]:.4f} and its rows "
                f"no try lists cost {unrecorded[step]:.4f}",
            )


def _answer(stored: _Stored, run: str, step: str) -> bool | None:
    """What the store holds as the answer of ``step``'s ``when``; None when it holds none."""

    row = stored.rows[run].get(f"{step}:when")
    if row is None or not isinstance(row["body"], dict):
        return None
    return bool(row["body"].get("run"))


def _models(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "models",
        "every model step asked the model it names, on its first try and on every later one, "
        "and its tries name that model",
    )
    asked: Counter[str] = Counter()
    for call in calls:
        if call["op"] != "complete":
            continue
        model = call["detail"].get("model")
        asked[str(model)] += 1
        if model != STEP_MODEL.get(call["step"]):
            check.fail(call["run_id"], f"{call['step']} asked {model} (call {call['id']})")
    for run in evidence.runs:
        for body in stored.tries(run.run_id):
            step = str(body.get("step"))
            # A skipped step asked no model, so its try names none.
            expected = None if body.get("outcome") == "skipped" else STEP_MODEL.get(step)
            if body.get("model") != expected:
                check.fail(run.run_id, f"a try of {step} names the model {body.get('model')}")
    check.note = ", ".join(f"{count} calls to {name}" for name, count in sorted(asked.items()))
    return check


def _replies(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "replies",
        "every model step's checkpoint holds the model's reply: none replays without its text, "
        "and none is empty where the model answered",
    )
    answered = {(call["run_id"], call["step"]) for call in calls if call["op"] == "complete"}
    kept = 0
    for run in evidence.runs:
        rows = stored.rows[run.run_id]
        for step in MODEL_STEPS:
            row = rows.get(step)
            if row is None or row["status"] != "completed":
                continue
            body = row["body"] if isinstance(row["body"], dict) else {}
            kept += 1
            if body.get("replayed_without_text"):
                check.fail(run.run_id, f"{step} replayed without its reply text")
            elif not body.get("text") and (run.run_id, step) in answered:
                check.fail(run.run_id, f"{step} stored an empty reply though the model answered")
    check.note = f"{kept} model checkpoints read"
    return check


def _decisions(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "decisions",
        "a step with a when is decided once: the stored answer does not change across tries, "
        "a skipped step is never called, checkpointed, reserved or charged, and a step is "
        "not called before its answer is stored (a retry_from decides it again)",
    )
    answers: Counter[str] = Counter()
    for run in evidence.runs:
        rows = stored.rows[run.run_id]
        redone = _retried(stored, run.run_id)
        for step in WHEN_STEPS:
            answer = _answer(stored, run.run_id, step)
            tries = [body for body in stored.tries(run.run_id) if body.get("step") == step]
            outcomes = [str(body.get("outcome")) for body in tries]
            called = [c["id"] for c in calls if c["run_id"] == run.run_id and c["step"] == step]
            key = f"{run.run_id}:{step}"
            # A row written before a retry_from's new answer belongs to the answer it replaced.
            spend = [row for row in stored.spend[run.run_id] if row["step_key"] == key]
            if answer is not None and step in redone:
                answered_at = _time(rows[f"{step}:when"]["at"])
                spend = [row for row in spend if row["at"] >= answered_at]
            if answer is None:
                if step not in redone and (called or outcomes or spend):
                    check.fail(run.run_id, f"{step} was tried and the store holds no answer")
                continue
            answers["run" if answer else "skipped"] += 1
            if answer is False:
                if step in rows:
                    check.fail(run.run_id, f"{step} is skipped and has a checkpoint")
                if spend:
                    check.fail(run.run_id, f"{step} is skipped and has {len(spend)} spend rows")
            if answer is True:
                # Calls before the latest retry_from of the step belong to the answer it replaced.
                answered = _time(rows[f"{step}:when"]["at"])
                retried_at = _retried_at(stored, run.run_id, step)
                early = [
                    c["id"]
                    for c in calls
                    if c["run_id"] == run.run_id
                    and c["step"] == step
                    and retried_at <= c["at"] < answered
                ]
                if early:
                    check.fail(
                        run.run_id, f"{step} was called before its answer was stored ({early})"
                    )
            if step in redone:
                continue
            if answer is False and called:
                check.fail(run.run_id, f"{step} is skipped and called the model ({called})")
            if answer is False and set(outcomes) - {"skipped"}:
                check.fail(run.run_id, f"{step} is skipped and its tries are {outcomes}")
            if answer is True and "skipped" in outcomes:
                check.fail(run.run_id, f"{step} was told to run and a try skipped it")
            if outcomes.count("skipped") > 1:
                check.fail(
                    run.run_id, f"{step} was recorded as skipped {outcomes.count('skipped')} times"
                )
    check.note = ", ".join(f"{count} {word}" for word, count in sorted(answers.items()))
    return check


def _caps(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "caps",
        "no run is charged past its spend_cap, no tenant past its cap, and the account cap "
        "holds (a late-billed call is the documented exception)",
    )
    tenant: dict[str, float] = defaultdict(float)
    late = 0.0
    for run in evidence.runs:
        status = stored.status[run.run_id]
        tenant[run.tenant] += status.charged_usd - status.late_billed_usd
        late += status.late_billed_usd
        if status.charged_usd - status.late_billed_usd > evidence.spend_cap + _CENT:
            check.fail(
                run.run_id,
                f"charged {status.charged_usd:.4f} against a spend_cap of {evidence.spend_cap}",
            )
    for name, spent in sorted(tenant.items()):
        if spent > evidence.tenant_caps[name] + _CENT:
            check.fail(None, f"tenant {name} charged {spent:.4f}, cap {evidence.tenant_caps[name]}")
    account = sum(tenant.values())
    if account > evidence.account_cap + _CENT:
        check.fail(None, f"the account is charged {account:.4f}, cap {evidence.account_cap}")
    spent = ", ".join(
        f"{name} ${tenant[name]:.2f}/{evidence.tenant_caps[name]:.2f}" for name in sorted(tenant)
    )
    check.note = f"{spent}; account ${account:.2f}/{evidence.account_cap:.2f}; late ${late:.2f}"
    return check


def _cancelled(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "cancelled",
        "a cancelled run stays cancelled, is not recorded done after the cancel was stored, "
        "and does no work after the cancel was stored, beyond "
        "the one step that was in flight (and the stalled process's own try of the step it "
        "was inside when the cancel was stored, matched by its calls and recorded after it woke)",
    )
    count = excused = 0
    stalls = _stalls(evidence)
    for run in evidence.runs:
        mark = stored.rows[run.run_id].get("cancel")
        if mark is None:
            continue
        count += 1
        if stored.status[run.run_id].status != "cancelled":
            check.fail(
                run.run_id, f"has a cancel mark and reads {stored.status[run.run_id].status}"
            )
        stored_at = _time(mark["at"])
        if stored.done_at.get(run.run_id, 0.0) > stored_at:
            check.fail(run.run_id, "was recorded done after the cancel was stored")
        # A stopped worker holds its step open across the cancel while the worker that took
        # the run over is inside another. Each stopped process, matched by its calls' (pid,
        # step), is excused its own try of that step if recorded after it woke; a try carries
        # no pid, so one recorded while it was still stopped is another worker's.
        woke: dict[tuple[int, str], float] = {}
        for call in calls:
            if call["run_id"] != run.run_id or call["at"] >= stored_at:
                continue
            stall = _stall_over(stalls, call, float("inf"))
            if stall is not None and stall.ended > stored_at:
                woke[(call["pid"], call["step"])] = stall.ended
        held = set(woke)
        excused += len(held)
        waking = sorted(woke.items(), key=lambda item: item[1])
        later: set[str] = set()
        for body in sorted(stored.tries(run.run_id), key=lambda body: _time(body["_at"])):
            at = _time(body["_at"])
            if at <= stored_at:
                continue
            step = body["step"]
            mine = next((i for i, (k, w) in enumerate(waking) if k[1] == step and w <= at), None)
            if mine is None:
                later.add(step)
            else:
                waking.pop(mine)
        if len(later) > 1:
            check.fail(run.run_id, f"tried {sorted(later)} after the cancel was stored")
        returned = [
            action.ended
            for action in evidence.actions
            if action.kind == "cancel" and action.ok and action.run_id == run.run_id
        ]
        if returned:
            after = {
                call["step"]
                for call in calls
                if call["run_id"] == run.run_id
                and call["at"] > min(returned)
                and (call["pid"], call["step"]) not in held
            }
            if len(after) > 1:
                check.fail(run.run_id, f"called out from {sorted(after)} after the cancel returned")
    check.note = f"{count} cancelled runs; {excused} steps held open by a stalled worker"
    return check


def _time(text: object) -> float:
    return datetime.fromisoformat(str(text)).timestamp()


def _denied(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "denied",
        "the gated step ran only with an approval the store holds, and a denied run did "
        "nothing after the denial",
    )
    grants = denied = 0
    for run in evidence.runs:
        approvals = {
            (event["body"].get("by"), event["body"].get("at"))
            for event in stored.events[run.run_id]
            if event["field"] == "approval" and event["body"].get("decision") == "approve"
        }
        for effect in effects:
            if effect["kind"] != "grant" or effect["run_id"] != run.run_id:
                continue
            grants += 1
            held = effect.get("evidence") or {}
            if (
                held.get("decision") != "approve"
                or (held.get("by"), held.get("at")) not in approvals
            ):
                check.fail(
                    run.run_id, f"{effect['id']} was granted on {held}, not a stored approval"
                )
        if not approvals and any(
            call["run_id"] == run.run_id and call["step"] == GATED_STEP for call in calls
        ):
            check.fail(run.run_id, f"{GATED_STEP} called out and the run has no approval")
        if stored.status[run.run_id].status != "denied":
            continue
        denied += 1
        denials = [
            event["seq"]
            for event in stored.events[run.run_id]
            if event["field"] == "approval" and event["body"].get("decision") == "deny"
        ]
        if not denials:
            check.fail(run.run_id, "reads denied and the store holds no denial")
            continue
        after = sorted(
            {
                body["step"]
                for body in stored.tries(run.run_id)
                if body["_seq"] > denials[-1] and body["step"] in _AFTER_GATE
            }
        )
        if after:
            check.fail(run.run_id, f"tried {after} after the denial")
    check.note = f"{grants} grants, {denied} denied runs"
    return check


def _status_order(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "status_order",
        "the status a poller reads never goes backwards: cancelled is final, and done or "
        "denied change only after a retry_from (a done run started again reads done while it "
        "replays, and a stalled worker that wakes after it changes nothing); and run() "
        "returns done only when every step is done or skipped, with no wait or approval open",
    )
    seen = 0
    for run in evidence.runs:
        retries = [
            action
            for action in evidence.actions
            if action.kind.startswith("retry") and action.ok and action.run_id == run.run_id
        ]
        seen += len(run.history)
        held: str | None = None  # the final word the run last read
        since = 0.0  # when it was last seen
        for first, last, word in run.history:
            if word is None and since:
                check.fail(run.run_id, "the store lost the run")
            if held == "cancelled":
                if word != "cancelled":
                    check.fail(run.run_id, f"a cancelled run changed to {word}")
            elif held is not None:
                if any(a.began <= first and a.ended >= since for a in retries):
                    held = None
                elif word not in _MAY_FOLLOW[held]:
                    check.fail(run.run_id, f"a {held} run changed to {word} with no retry_from")
                    held = None
            if word in _MAY_FOLLOW or word == "cancelled":
                held = word
            since = last
        if held == "done" and run.history[-1][2] != "done":
            word = run.history[-1][2]
            check.fail(run.run_id, f"a done run ended as {word} with no retry_from")
    # When run() said done every step must be done or skipped, unless a retry_from reopened
    # steps between that return and the read.
    returned = evidence.external.returns()
    for item in returned:
        if not item["open"]:
            continue
        reopened = any(
            action.kind.startswith("retry")
            and action.ok
            and action.run_id == item["run_id"]
            and action.ended >= item["at"]
            and action.began <= item["read"]
            for action in evidence.actions
        )
        if not reopened:
            check.fail(
                item["run_id"],
                f"run() returned done while the store shows {', '.join(item['open'])}",
            )
    check.note = f"{seen} status changes seen; {len(returned)} done returns checked"
    return check


def _credentials(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "credentials",
        "no tenant credential is in the store, a run report or a worker's log, as given or "
        "in base64 or hex",
    )
    secrets = {credential(tenant, system) for tenant in evidence.tenant_caps for system in _SYSTEMS}
    forms: dict[str, str] = {}
    for secret in secrets:
        forms[secret] = "as given"
        forms[base64.b64encode(secret.encode()).decode()] = "in base64"
        forms[secret.encode().hex()] = "in hex"
    places = {"the store's tables and reports": stored.text}
    if not is_postgres(evidence.store):
        for suffix in ("", "-wal"):
            path = Path(evidence.store + suffix)
            if path.is_file():
                places[f"the file {path.name}"] = path.read_bytes().decode("latin-1")
    for log in evidence.logs:
        if log.is_file():
            places[f"the log {log.name}"] = log.read_text(errors="replace")
    for place, text in places.items():
        for form, how in forms.items():
            if form in text:
                check.fail(None, f"a credential is in {place}, {how}")
    used = sum(1 for call in calls if call["auth"] == "ok")
    check.note = f"{len(secrets)} credentials used on {used} calls, {len(places)} places searched"
    return check


def _reports(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "reports",
        "run_report renders for every run, agrees with run_status, and lists each step's "
        "tries in time order",
    )
    tries = 0
    for run in evidence.runs:
        if run.run_id in stored.report_errors:
            check.fail(run.run_id, f"run_report raised {stored.report_errors[run.run_id]}")
            continue
        report = stored.reports[run.run_id]
        if report["status"] != stored.status[run.run_id].status:
            check.fail(
                run.run_id,
                f"the report says {report['status']} and run_status says "
                f"{stored.status[run.run_id].status}",
            )
        if report["input"] != run.input:
            check.fail(run.run_id, f"the report's input is {report['input']}")
        for step in report["steps"]:
            times = [_time(attempt["at"]) for attempt in step["attempts"]]
            tries += len(times)
            if times != sorted(times):
                check.fail(run.run_id, f"the tries of {step['name']} are out of time order")
            if step["name"] not in STEP_NAMES:
                check.fail(run.run_id, f"the report lists a step {step['name']!r} the task lacks")
    check.note = f"{len(stored.reports)} reports, {tries} tries"
    return check


def _tenants(evidence: Evidence, stored: _Stored, calls: Any, effects: Any) -> Check:
    check = Check(
        "tenants",
        "every call to a system carried its own tenant's credential, and every run kept the "
        "input and tenant it started with",
    )
    plan = {run.run_id: run for run in evidence.runs}
    for call in calls:
        run = plan.get(call["run_id"])
        if run is None:
            check.fail(None, f"call {call['id']} names an unknown run {call['run_id']}")
        elif call["auth"] == "bad":
            check.fail(run.run_id, f"{call['op']} was sent another tenant's credential")
        elif call["op"] == "read_hire" and call["detail"].get("hire_id") != run.input["hire_id"]:
            check.fail(run.run_id, f"read hire {call['detail'].get('hire_id')}")
    for run in evidence.runs:
        task = stored.rows[run.run_id].get("task")
        if task is None:
            continue
        body = task["body"] if isinstance(task["body"], dict) else {}
        if body.get("tenant") != run.tenant or body.get("input") != run.input:
            check.fail(run.run_id, f"the stored task is {body}")
    check.note = f"{len(calls)} calls"
    return check
