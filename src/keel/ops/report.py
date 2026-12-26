"""One run's evidence, as data or as a page a non-engineer can read.

Tool results and error messages are shown as stored, and a secret from ``current_credential``
was replaced with ``[redacted]`` before storage, so the report cannot leak it.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any, NamedTuple, Required, TypedDict, cast

from keel._checks import as_utc, json_or_raw
from keel._money import usd
from keel._printed import one_line, one_line_each
from keel.api import OperatorState, SpendMeasure, Stored
from keel.ops.actions import APPROVAL_KEPT, RETRY_STARTED
from keel.ops.approval import ASKED_AGAIN, is_decision
from keel.ops.readmodel import (
    Outcome,
    RunMoney,
    last_refusal,
    pending_wait,
    run_money,
    run_outcome,
    waiting_on,
)
from keel.ops.readmodel import stored_rows as _rows
from keel.runtime.cap_gate import stopped_by_provider_cap
from keel.runtime.control import (
    RUN_REOPENED,
    START_REFUSED,
    WRAPPED_CAP,
    TaskView,
    stopped_by_cap,
    stopped_by_limit,
    task_view,
    unknown_run,
)
from keel.runtime.keys import charged_name, check_run_id, is_tool_call, wait_name
from keel.runtime.loop_tries import (
    call_tries,
    calls_beside,
    is_model_turn,
    loop_tries,
    outside_call,
    own_charge,
)
from keel.runtime.queue import Job, queued_in
from keel.runtime.secret_names import mask_secrets
from keel.runtime.status import RunTotals, child_runs_words, run_spend
from keel.runtime.stored_refusal import to_go_on
from keel.runtime.task_steps import spend_owner
from keel.runtime.waits import request_id
from keel.spend.ledger import ESTIMATE_TAIL, HOLD_PROVIDER
from keel.store.dialect import KEY_STARTS, prefix_range
from keel.store.readonly import ReadStore, open_readonly
from keel.store.types import Row

_LIMIT = 300
_ATTEMPT = "step_attempt"
# A late bill's event folded into the try a replaying start recorded, which lists its rows.
_FOLDED = "step_attempt_folded"
# Fields of a try's event the report leaves out: the step it is listed under, and the ids of
# the spend rows its charge adds up, which mean nothing to a reader without the ledger.
_NOT_SHOWN = ("step", "kind", "spend_rows")
# The cause and outcome of a try that paid for a call and was never recorded.
_UNRECORDED = "unrecorded"
_MARKS = {
    "cancel",
    "failed",
    "done",
    "wrap_cap",
    "open",
    "drain",
    "draining",
    "spend_cap",
    "fence",
    "retry_from",
    "task",
    # ``{run}:paused``, an operator's pause: it shows in ``paused`` and the timeline.
    "paused",
    WRAPPED_CAP,
}


class ReportTotal(TypedDict):
    """One way of counting a run's spend: ``settled_usd``, and ``charged_usd`` with what a live
    lease holds, as the cap check counts it."""

    settled_usd: float
    charged_usd: float


class ReportSpend(TypedDict):
    """What the run has been charged; ``spend_cap`` is None for a run with no cap.

    ``settled_usd`` and ``reserved_usd`` are the run's own rows; a reservation counts while its
    lease is live, as in every view. ``own`` is the run's own spend, ``with_children`` adds
    every run below it, and ``child_runs`` counts those runs.
    """

    settled_usd: float
    reserved_usd: float
    spend_cap: float | None
    own: ReportTotal
    with_children: ReportTotal
    child_runs: int


class ReportStep(TypedDict, total=False):
    """One step of a run report.

    ``kind`` is ``model``, ``tool``, ``wait`` or ``approval``. ``status`` is ``skipped`` for a
    step whose ``Step(when=...)`` answered ``False``; such a step has no ``result``. Only a
    tool step has
    ``tool``, the tool's name, and only a model step has ``model``, the name of the model its
    latest try called. ``status`` is ``started`` for a step
    that started and wrote no outcome: it is running now, or its worker stopped inside it.
    ``result`` is the stored checkpoint, ``wait`` says in words what a wait or approval is
    waiting for or got, ``call`` is ``{tool, arguments}``
    for the approval of one tool call (``durable_tool(approval=)``), ``request`` is the id of
    a pending approval's request (``approve(request=...)``), and ``denied`` is
    ``{system, access, reason, by, at, note}`` for a refused step. A ``durable_tool`` call a
    wrapped loop made is a tool step named ``tool:{name}:{n}``: ``done`` with the value it
    returned as ``result``, or ``error``. So is one your own code made for a ``run()`` between
    two starts: it stands after the last step that began before it, with its own cost. Each of
    ``attempts`` is ``{at, cause, outcome, charge_usd}`` plus what that try stored (``model``,
    ``error`` and ``message``, ``reasons``, or ``from`` and ``by``). A try stopped because a
    provider's bill for a failed call passed a cap also has ``provider_error``, ``{error, message}``
    of the provider's own error with credentials redacted. A try charged at Keel's estimate for a
    failed call that may have been billed has ``estimate_rows``, the ids of those spend rows: ``keel
    runs void-charge ID`` takes one out when the provider did not bill it. A try whose stored result
    lost a value, as two dict keys are one in JSON, has ``warning``, which names the key. A model
    turn that settled at its estimate because the provider's token counts were not usable has
    ``usage_problem``, which says what the provider reported.

    A settled spend row no try lists is shown on a try too, so the tries add up to the run's settled
    spend. A late bill no try lists is added to the step's last try when that try failed, and
    otherwise listed as a try of its own with ``cause`` ``lost_call``, ``outcome`` ``error`` and
    ``error`` ``Fenced``. Any other such row was paid by a try its worker has not recorded: the
    worker died first, or is still inside the step. It goes on a try with ``cause`` and ``outcome``
    ``unrecorded``, one per step, after the step's recorded tries; a row of no step goes to the last
    step the run reached. When a later try of the step is recorded it lists the row and the
    ``unrecorded`` try is gone. A run cancelled before any start replayed the step keeps it.
    """

    name: Required[str]
    kind: Required[str]
    at: Required[str | None]
    tool: str
    model: str
    status: str
    result: Any
    wait: str
    call: Stored
    request: str
    denied: Stored
    attempts: list[Stored]


class ReportCall(TypedDict):
    """A paid model call of a wrapped loop that is on no step: when it was charged, the model it
    called and what it cost."""

    at: str
    model: str
    charge_usd: float


class ReportEvent(TypedDict):
    """One event the run recorded; ``value`` is the event's stored JSON."""

    at: str
    field: str
    value: Any


class ReportCheck(TypedDict):
    """One failed check and the reasons it gave."""

    step: str | None
    reasons: list[str]


class ReportFailed(TypedDict):
    """Why a run reads ``failed``.

    ``error`` is the error's type name. ``step`` is None when a wrapped block failed, which
    has no step list. ``checks`` is empty when the run stopped for another cause.
    """

    step: str | None
    error: str | None
    message: str
    reasons: list[str]
    checks: list[ReportCheck]


class RunReport(TypedDict):
    """The result of ``run_report``.

    ``input`` is the run's input, ``task`` the task name it was started under (``""`` for a
    run started from code that named none), ``labels`` the latest label for each step, and
    ``cancel``
    the stored cancel request. ``events`` holds each ``run_reopened`` event, ``{step}``: a
    start of a ``done`` run that ran ``step``, a step the run never ran, so the run ran again.
    ``last_refusal`` is the one ``GET /runs/<id>`` and ``keel runs show`` give.
    ``stopped_by_cap`` is True for a ``failed`` run that stopped because a call did not fit a
    spend cap, as ``RunStatus.stopped_by_cap`` says. ``paused`` says who paused the run or its
    tenant (``pause_run``), ``""`` when neither is.
    ``stopped_by_provider_cap`` is True when
    that cap was a provider cap, which ``tick`` cannot continue. ``stopped_by_limit`` is True
    for a ``failed`` run that stopped at a loop limit, as ``RunStatus.stopped_by_limit`` says.
    ``other_calls`` are the settled model calls of a wrapped loop that are on no step: a
    ``live_complete`` in the ``with`` block or in a ``durable_tool``, Keel's estimate for one
    that failed and may have been billed, and a turn that a retry sent back and that has not run
    again. With the tries of the steps they add up to the settled spend. It is empty for a
    ``run()``, where a step's try pays. A report that Keel 0.6.0 or earlier made has no such key.
    """

    run_id: str
    status: OperatorState
    input: Stored
    task: str
    spend: ReportSpend
    steps: list[ReportStep]
    other_calls: list[ReportCall]
    events: list[ReportEvent]
    labels: list[Stored]
    cancel: Stored | None
    failed: ReportFailed | None
    last_refusal: dict[str, str] | None
    stopped_by_cap: bool
    paused: str
    stopped_by_provider_cap: bool
    stopped_by_limit: bool


def run_report(
    store: str | os.PathLike[str],
    run_id: str,
    *,
    schema: str | None = None,
) -> RunReport:
    """Collect every step, wait, approval, check, denial, cost and error for one run.

    Each step carries ``attempts``: every try of the step in the order it happened, with its
    ``cause`` (``first``, ``retry``, ``run_again``, ``retry_from``, or ``lost_call`` and
    ``unrecorded`` as ``ReportStep`` says), ``outcome``, error and ``charge_usd``. ``input``
    is the run's input. ``failed`` is ``{step, error, message, reasons, checks}`` while
    ``status`` is ``failed`` (a step raised, a check failed or a wait timed out), else None;
    ``checks`` lists every check that failed, with each check's first 20 reasons cut to 500
    characters. Reads spans, stored step results, wait rows, control marks, events and spend
    as they were at one moment (``ReadStore.at_one_moment``), without writing anything, and
    without holding up a writer on SQLite unless the store keeps changing under the read.
    Every secret is masked as on every other surface (``mask_secrets``): a value under a
    secret's name (``db_password``, ``api_key``, ``x-auth-token`` ...) is shown as ``***``
    whatever its type, also inside text that holds JSON or a Python repr, and every text goes
    through the text patterns (``password=...``, a URL's password, provider keys). A tool's
    output is stored as the tool returned it, for the steps after it, and is cut here.
    Raises ``UnknownRun`` when the store has no evidence that the run started (a signal stored
    ahead of a run is not evidence), with the date in ``pruned_at`` when the run was pruned, and
    ``UnknownStore`` for a missing SQLite file.
    """

    return page_report(store, run_id, schema=schema)[0]


def page_report(
    store: str | os.PathLike[str], run_id: str, *, schema: str | None = None
) -> tuple[RunReport, list[dict[str, Any]]]:
    """``run_report``, and for the run page the spend row of each of its ``other_calls``.

    The rows are chosen here, by the keys as stored: a masked name matches no key. They go out
    masked as the report is, and without their key. ``id`` tells the page which rows they are.
    """

    run = check_run_id(run_id)
    # One moment: a retry that drops a step, or a try recorded meanwhile, would otherwise
    # leave the spans, the stored rows, the tries and the spend from different moments.
    with open_readonly(store, schema=schema) as reader:
        read = reader.at_one_moment(lambda: _read(reader, run))
        if read.outcome.status is None:
            raise unknown_run(reader, run)
    # Every secret is masked before anything shows it, by name whatever its shape and by
    # pattern in every text (``mask_secrets``), the whole report at once: a tool's output is
    # stored as it returned it, and a pause reason or a refusal is free text.
    report, beside = _report(run, read, read.outcome.status)
    rows = [{name: row[name] for name in _PAGE_COLUMNS} for row in beside]
    shown: tuple[RunReport, list[dict[str, Any]]] = (mask_secrets(report), mask_secrets(rows))
    return shown


def _report(run: str, read: _Read, status: OperatorState) -> tuple[RunReport, list[Row]]:
    """The report of a run that started, from the rows ``read``, and the spend rows of its
    ``other_calls``. Nothing in them is masked."""

    spans, rows, events, held, paid, outcome, money, _spent, totals, refusal = read
    _status, failed, _ready, paused = outcome
    reserved, _settled, cap = money
    prefix = run + ":"
    # From the rows the tries are charged from, so the tries add up to the total.
    settled = float(sum(float(row["cost_usd"]) for row in paid))

    stored = {str(row["key"])[len(prefix) :]: row for row in rows}
    # Task order, from the step list the run stored. A step the list does not name (a
    # wrapped loop's, or one a later start removed) follows, by when it was reached.
    task = _task(run, read)
    order = task["steps"]
    steps: dict[str, ReportStep] = {}
    for span in spans:
        tail = str(span["span_id"])[len(prefix) :]
        if tail == "run" or not str(span["span_id"]).startswith(prefix):
            continue
        name, _, suffix = tail.partition(":")
        if name == "wrap" and suffix.isdigit():
            # A model client's own span for one call (``{run}:wrap:{n}``), not a step's.
            continue
        first: ReportStep = {"name": name, "kind": span["kind"], "at": _ns(span)}
        if span["kind"] == "tool":
            first["tool"] = span["name"]
        step = steps.setdefault(name, first)
        if suffix == "when" and span["status"] == "error":
            # The step's ``when`` raised, so the step stopped the run before it began.
            step["status"] = "error"
        if suffix not in ("", "retry", "replay"):
            continue
        if span["status"] in ("ok", "error"):
            step["status"] = "done" if span["status"] == "ok" else "error"
    for key, row in stored.items():
        body = json_or_raw(row["result"])
        if wait_name(run, prefix + key) is not None:
            _wait_step(steps, key, body, row)
        elif ":" not in key and key not in _MARKS and row["status"] == "completed":
            # A checkpoint no span names is a wrapped model call's, which ``keel runs show``
            # lists too: the call's span is the client's own (``{run}:wrap:{n}``).
            at = str(row["lease_expires_at"] or "") or None
            step = steps.setdefault(key, {"name": key, "kind": "model", "at": at})
            step["status"] = "done"
            step["result"] = _turn_result(body)
        elif row["status"] == "completed" and (not order or key.startswith("tool:")):
            _loop_step(steps, key, body, row)
    for key, row in stored.items():
        name, _, tail = key.partition(":")
        body = json_or_raw(row["result"])
        if key.endswith(":denied") and is_tool_call(key[: -len(":denied")]):
            # A refused ``durable_tool`` call is listed under its own name, ``tool:{name}:{n}``.
            name, tail = key[: -len(":denied")], "denied"
        if tail == "denied" and isinstance(body, dict) and body.get("kind") == "denied":
            # Refused at ``at``, so the step is listed where the run reached it.
            refused_at = str(body.get("at") or row["lease_expires_at"] or "") or None
            step = steps.setdefault(name, {"name": name, "kind": "tool", "at": refused_at})
            if step.get("at") is None:
                step["at"] = refused_at
            if is_tool_call(name) and name.startswith("tool:"):
                step.setdefault("tool", name[len("tool:") :].rpartition(":")[0])
            step["status"] = "denied"
            step["denied"] = {
                k: body.get(k) for k in ("system", "access", "reason", "by", "at", "note")
            }
        if tail == "when" and isinstance(body, dict) and body.get("run") is False:
            kind = str(body.get("step_kind") or "model")
            step = steps.setdefault(name, {"name": name, "kind": kind, "at": body.get("at")})
            if body.get("tool"):
                step["tool"] = str(body["tool"])
            step["status"] = "skipped"

    # Keel's estimates for failed calls: the rows ``keel runs void-charge`` takes.
    estimates = {
        int(row["id"]) for row in paid if str(row["step_key"] or "").endswith(ESTIMATE_TAIL)
    }
    # What each ``durable_tool`` call outside the steps cost, by spend row: it is on the call's
    # own line, not on the try of the step that ran next.
    calls = {
        int(row["id"]): float(row["cost_usd"])
        for row in paid
        if outside_call(run, row["step_key"]) is not None
    }
    for row in events:
        body = json_or_raw(row["value"])
        if row["field"] == _ATTEMPT and isinstance(body, dict) and body.get("step") in steps:
            body = own_charge(body, calls)
            tries = steps[body["step"]].setdefault("attempts", [])
            one = {
                "at": row["recorded_at"],
                **{k: v for k, v in body.items() if k not in _NOT_SHOWN},
            }
            voidable = [
                int(row_id) for row_id in body.get("spend_rows") or () if row_id in estimates
            ]
            if voidable:
                one["estimate_rows"] = voidable
            tries.append(one)
    if not order:
        # A wrapped loop or an agent SDK run: it stores no try events, so its tries are
        # read from its checkpoints, its tool rows and its spend rows (``loop_tries``).
        for name, found in loop_tries(run, rows, paid, marks=_MARKS).items():
            if name in steps and not steps[name].get("attempts"):
                steps[name]["attempts"] = found
            elif name not in steps and found and all(one["outcome"] == "error" for one in found):
                # A model turn whose every try failed stored no reply, only its failures.
                steps[name] = {
                    "name": name,
                    "kind": "model",
                    "status": "error",
                    "at": found[0]["at"],
                    "attempts": found,
                }
            elif found and found[0]["outcome"] == _UNRECORDED and name.startswith("tool:"):
                # A paid tool call that stored no outcome.
                steps[name] = {**_call_line(name, found[0]["at"]), "attempts": found}
    else:
        for name, found in call_tries(run, rows, paid).items():
            steps.setdefault(name, _call_line(name, found[0]["at"]))["attempts"] = found
    _add_unfinished(steps, stored, held, prefix, loop=not order)
    place = {name: index for index, name in enumerate(order)}
    unplaced = [row for row in paid if int(row["id"]) not in calls]
    on_tries = _add_unlisted(steps, events, unplaced, prefix, place)
    for step in steps.values():
        named = [item["model"] for item in step.setdefault("attempts", []) if item.get("model")]
        if named:
            step["model"] = named[-1]
    # A ``retry_from`` is on the timeline as its operator action.
    timeline: list[ReportEvent] = [
        {"at": row["recorded_at"], "field": row["field"], "value": json_or_raw(row["value"])}
        for row in events
        if row["field"] not in ("label", _ATTEMPT, _FOLDED, RETRY_STARTED)
    ]
    latest: dict[str | None, Stored] = {}
    for row in events:
        body = json_or_raw(row["value"])
        if row["field"] == "label" and isinstance(body, dict):
            latest.pop(body.get("step"), None)
            latest[body.get("step")] = body
    cancel = json_or_raw(stored["cancel"]["result"]) if "cancel" in stored else None
    for row in held:
        name = str(row["step_key"] or "")[len(prefix) :].partition(":")[0]
        if name in place and name not in steps:
            # Started, no outcome yet.
            steps[name] = {"name": name, "kind": "model", "at": str(row["at"]), "attempts": []}
    for step in steps.values():
        # Every step has a status: one with no outcome yet has started, and no more is known.
        step.setdefault("status", "started")
    ordered = _in_order(steps.values(), place)
    tried = {step["name"] for step in ordered if step["attempts"]}
    beside = [] if on_tries else calls_beside(run, paid, tried)
    other_calls: list[ReportCall] = [
        {"at": str(row["at"]), "model": str(row["model"]), "charge_usd": float(row["cost_usd"])}
        for row in beside
    ]
    report: RunReport = {
        "run_id": run,
        "status": status,
        "input": task["input"],
        "task": task["name"],
        "spend": {
            "settled_usd": settled,
            "reserved_usd": reserved,
            "spend_cap": cap,
            "own": {
                "settled_usd": totals.own.settled_usd,
                "charged_usd": totals.own.charged_usd,
            },
            "with_children": {
                "settled_usd": totals.with_children.settled_usd,
                "charged_usd": totals.with_children.charged_usd,
            },
            "child_runs": totals.child_runs,
        },
        "steps": ordered,
        "other_calls": other_calls,
        "events": timeline,
        "labels": list(latest.values()),
        "cancel": cancel,
        # A cancel or a denial after the failure wins the status, and then says why.
        "failed": failed,
        "last_refusal": refusal,
        "stopped_by_cap": stopped_by_cap(failed),
        "paused": paused,
        "stopped_by_provider_cap": stopped_by_provider_cap(failed),
        "stopped_by_limit": stopped_by_limit(failed),
    }
    return report, beside


class RunView(TypedDict):
    """One run as ``keel runs show --json`` and ``GET /runs/<id>`` give it: ``run_view``.

    ``steps``, ``other_calls``, ``failed``, ``input``, the spend and ``last_refusal`` are the
    report's (``run_report``). ``settled`` counts settled spend rows and ``charged_usd`` is what
    the run counts against its cap (``RunStatus``). ``waiting_on`` is what a ``waiting`` run waits
    on, as the person who decides it sees it, and ``wait`` the open wait as stored, with the row
    key ``keel runs signal --step`` takes. ``reopened`` is each start that reopened a ``done``
    run, and the step it ran anew. ``task`` is the task name the run started under and
    ``tenant`` the tenant it runs for, each ``""`` when it has none.
    """

    run_id: str
    task: str
    tenant: str
    status: str
    ready: bool
    paused: str
    stopped_by_cap: bool
    stopped_by_limit: bool
    settled: int
    charged_usd: float
    reserved_usd: float
    settled_usd: float
    spend_cap: float | None
    own: ReportTotal
    with_children: ReportTotal
    child_runs: int
    input: Stored
    waiting_on: dict[str, object] | None
    wait: dict[str, object] | None
    failed: ReportFailed | None
    last_refusal: dict[str, str] | None
    reopened: list[dict[str, str]]
    steps: list[ReportStep]
    other_calls: list[ReportCall]


def run_view(
    store: str | os.PathLike[str],
    run_id: str,
    *,
    schema: str | None = None,
    held: bool = False,
    over: Job | None = None,
    token: str = "",
) -> RunView:
    """One run's status, spend, open wait and steps: the body of ``GET /runs/<id>`` and of
    ``keel runs show --json``, so the two always agree.

    A run ``keel serve --queue`` accepted reads ``queued`` while its job is in the queue
    (``keel.runtime.queue``), from the moment it was accepted: a run nothing has started yet
    has only its job, and an older stopped start reads ``queued`` again. A run that is
    ``running``, ``cancelled`` or ``denied`` keeps that word. A job that a server has claimed
    reads ``running`` too: the server may be in the task's own code before ``run()``. ``held``
    and ``token`` are for the server that asks. ``held`` is True when one of its own workers
    holds the run, and ``over`` the job whose start has ended there: the run reads as it ended
    while the worker drops that job. ``token`` is its ``Claims.token``: it keeps the claim for
    a while on a job that waits for the store.

    Masked as the report is (``mask_secrets``), but ``waiting_on.call``, the approver's view
    (``keel.ops.approval_view``). Raises ``UnknownRun`` and ``UnknownStore`` as
    ``run_report`` does.
    """

    run = check_run_id(run_id)

    def look() -> tuple[_Read, list[Job], tuple[Stored | None, Stored | None]]:
        read = _read(reader, run)
        waits: tuple[Stored | None, Stored | None] = (None, None)
        if read.outcome.status == "waiting":
            waits = waiting_on(reader, run, "waiting"), pending_wait(reader, run)
        return read, [job for job in queued_in(reader) if job.run_id == run], waits

    # One moment, as in ``run_report``. A worker drops a run's job only once the run is on
    # record, so a run it starts now is in the one or the other.
    with open_readonly(store, schema=schema) as reader:
        read, jobs, (on, wait) = reader.at_one_moment(look)
        status = read.outcome.status
        if status is None and not jobs:
            raise unknown_run(reader, run)
    claimed = any(job.claimed_by not in ("", token) for job in jobs)
    if status is None:
        job = jobs[0]
        # Masked as every other view is: the input is the caller's, as it was posted.
        accepted: RunView = mask_secrets(
            _queued_view(job.run_id, job.task, job.tenant, job.payload, held or claimed)
        )
        return accepted
    report, _beside = _report(run, read, status)
    word: str = status
    if any(job != over for job in jobs) and word not in ("running", "cancelled", "denied"):
        word = "running" if held or claimed else "queued"
    spend = report["spend"]
    view: RunView = {
        "run_id": run,
        "task": report["task"],
        "tenant": _task(run, read)["tenant"],
        "status": word,
        "ready": read.outcome.ready,
        "paused": report["paused"],
        "stopped_by_cap": report["stopped_by_cap"],
        "stopped_by_limit": report["stopped_by_limit"],
        "settled": read.spent.settled,
        "charged_usd": read.spent.charged_usd,
        "reserved_usd": spend["reserved_usd"],
        "settled_usd": spend["settled_usd"],
        "spend_cap": spend["spend_cap"],
        "own": spend["own"],
        "with_children": spend["with_children"],
        "child_runs": spend["child_runs"],
        "input": report["input"],
        "waiting_on": on,
        "wait": wait,
        "failed": report["failed"],
        "last_refusal": report["last_refusal"],
        "reopened": [
            {"step": str(event["value"].get("step")), "at": str(event["at"])}
            for event in report["events"]
            if event["field"] == RUN_REOPENED and isinstance(event["value"], dict)
        ],
        "steps": report["steps"],
        "other_calls": report["other_calls"],
    }
    # Masked at once, as ``run_report`` is. What waits for a decision is the approver's view,
    # which ``mask_secrets`` leaves as it is.
    shown: RunView = mask_secrets(view)
    return shown


def _queued_view(run: str, task: str, tenant: str, given: Stored, held: bool) -> RunView:
    """The view of a run that has only its queued job: nothing has started it yet. ``held``:
    a worker of some server has taken the job and not opened the run yet."""

    return {
        "run_id": run,
        "task": task,
        "tenant": tenant,
        "status": "running" if held else "queued",
        "ready": False,
        "paused": "",
        "stopped_by_cap": False,
        "stopped_by_limit": False,
        "settled": 0,
        "charged_usd": 0.0,
        "reserved_usd": 0.0,
        "settled_usd": 0.0,
        "spend_cap": None,
        "own": {"settled_usd": 0.0, "charged_usd": 0.0},
        "with_children": {"settled_usd": 0.0, "charged_usd": 0.0},
        "child_runs": 0,
        "input": given,
        "waiting_on": None,
        "wait": None,
        "failed": None,
        "last_refusal": None,
        "reopened": [],
        "steps": [],
        "other_calls": [],
    }


def _total_lines(spend: ReportSpend) -> list[str]:
    if not spend["child_runs"]:
        return []
    words = child_runs_words(
        spend["own"]["charged_usd"],
        spend["with_children"]["charged_usd"],
        spend["child_runs"],
    )
    return [f"Total: {words}."]


def _place(step: ReportStep, place: dict[str, int]) -> tuple[int, str]:
    return place.get(step["name"], len(place)), step.get("at") or ""


def _in_order(steps: Iterable[ReportStep], place: dict[str, int]) -> list[ReportStep]:
    """The steps in task order, each ``durable_tool`` call the run's own code made between two
    starts after the last step or call that began before it, and first when none did. A step
    the list does not name goes last, and a run with no step list is in the order its steps
    were reached."""

    ordered = sorted(steps, key=lambda step: _place(step, place))
    if not place:
        return ordered
    listed = [(as_utc(step.get("at")), step) for step in ordered if not is_tool_call(step["name"])]
    calls = [(as_utc(step.get("at")), step) for step in ordered if is_tool_call(step["name"])]
    for at, call in calls:
        after = 0 if at is not None else len(listed)
        for number, (began, _step) in enumerate(listed, 1):
            if at is not None and began is not None and began <= at:
                after = number
        listed.insert(after, (at, call))
    return [step for _at, step in listed]


def _add_unlisted(
    steps: dict[str, ReportStep],
    events: list[Row],
    paid: list[Row],
    prefix: str,
    place: dict[str, int],
) -> bool:
    """Charge each settled row in ``paid`` that no try lists to a try, as ``ReportStep`` says.

    False for a run with neither a step list nor a try, a wrapped loop's: it has no tries to
    charge, so ``other_calls`` lists the rows that are on no step.
    """

    listed: set[int] = set()
    tried = False
    for row in events:
        body = json_or_raw(row["value"])
        if row["field"] != _ATTEMPT or not isinstance(body, dict):
            continue
        listed.update(int(row_id) for row_id in body.get("spend_rows") or ())
        tried = True
    if not tried and not place:
        return False
    for row in paid:
        cost = float(row["cost_usd"])
        if int(row["id"]) in listed or not cost:
            continue
        key = str(row["step_key"] or "")
        name = spend_owner(key[len(prefix) :], {*steps, *place}) if key.startswith(prefix) else ""
        if name in place and name not in steps:
            # Settled before the step stored anything else: it reads ``started``.
            steps[name] = {"name": name, "kind": "model", "at": str(row["at"]), "attempts": []}
        if name not in steps:
            if not steps:
                continue
            # A row of no step goes where the next recorded try would have taken it.
            name = max(steps.values(), key=lambda step: _place(step, place))["name"]
        tries = steps[name].setdefault("attempts", [])
        if key.endswith("#late"):
            if tries and tries[-1].get("outcome") == "error":
                tries[-1]["charge_usd"] = round(float(tries[-1].get("charge_usd") or 0) + cost, 8)
                continue
            tries.append(
                {
                    "at": str(row["at"]),
                    "cause": "lost_call",
                    "outcome": "error",
                    "error": "Fenced",
                    "message": "the call returned after another start took the step over, "
                    "and was billed late",
                    "charge_usd": cost,
                }
            )
        elif tries and tries[-1].get("outcome") == _UNRECORDED:
            tries[-1]["charge_usd"] = round(float(tries[-1]["charge_usd"]) + cost, 8)
        else:
            tries.append(
                {
                    "at": str(row["at"]),
                    "cause": _UNRECORDED,
                    "outcome": _UNRECORDED,
                    "charge_usd": cost,
                }
            )
    return True


def render_report(report: RunReport) -> str:
    """Render a ``run_report`` result as plain-language Markdown.

    Every line is one Keel wrote. Text the run stored (a model's reply, a tool's arguments and
    result, an error's message, a note) is printed inside its line with each control character
    written out (``\\n``, ``\\u001b``: ``keel._printed``), so a reply that holds a newline and
    ``## Approvals`` cannot add a section to the report, and an escape sequence cannot erase
    or hide a line in a terminal. Letters of every script print as written.
    """

    report = cast(RunReport, one_line_each(report))
    spend = report["spend"]
    cap = "no cap" if spend["spend_cap"] is None else f"{usd(spend['spend_cap'])} cap"
    lines = [
        f"# Run {report['run_id']}",
        "",
        f"Status: **{report['status']}**. {_STATUS_WORDS.get(report['status'], '')}".rstrip(),
        *_capped_lines(report),
        *(
            [f"Paused: {full_stop(str(report['paused']))} The run goes on after a resume."]
            if report.get("paused") and report["status"] not in ("done", "cancelled")
            else []
        ),
        f"Spend: {usd(spend['settled_usd'])} settled, "
        f"{usd(spend['reserved_usd'])} reserved, {cap}.",
        *_total_lines(spend),
        *([f"Input: {_flat(report['input'])}"] if report.get("input") else []),
        *_refusal_lines(report.get("last_refusal")),
        "",
        "## Steps",
        "",
    ]
    if not report["steps"]:
        lines.append("No step has run.")
    for index, step in enumerate(report["steps"], 1):
        lines.extend(_step_lines(index, step))
    # A report that Keel 0.6.0 or earlier made has none.
    if beside := report.get("other_calls"):
        lines += ["", "## Model calls beside the steps", ""]
        for call in beside:
            lines.append(
                f"- {_when(call['at'])}: {call['model']}, charged {usd(call['charge_usd'])}."
            )
    if report.get("labels"):
        lines += ["", "## Labels", ""]
        for item in report["labels"]:
            where = item.get("step") or "whole run"
            note = f" Note: {_sentence(item['note'])}" if item.get("note") else ""
            lines.append(f"- {where}: **{item.get('verdict')}** by {item.get('by')}.{note}")
    failed = report.get("failed")
    if isinstance(failed, dict):
        lines += ["", "## Why the run is not done", ""]
        lines += [f"- {reason}" for reason in _why_failed(failed)]
    cancel = report.get("cancel")
    if isinstance(cancel, dict):
        reason = cancel.get("reason") or cancel.get("note") or "no reason given"
        lines += ["", "## Cancelled", "", f"- {reason}"]
    if report["events"]:
        lines += ["", "## Decisions and problems", ""]
        decided = {
            (e["value"].get("step"), e["value"].get("action"))
            for e in report["events"]
            if e["field"] == "operator_action" and isinstance(e["value"], dict)
        }
        for event in report["events"]:
            value = event["value"] if isinstance(event["value"], dict) else {}
            if (
                event["field"] == "approval"
                and (value.get("step"), value.get("decision")) in decided
            ):
                continue
            lines.append(_event_line(event))
    return "\n".join(lines) + "\n"


_CAPPED_WORDS = (
    "It stopped at a spend cap. Nothing more is charged while the cap is full, and "
    "`keel runs tick` continues the run once the cap has room."
)
# A run with no task name: a wrapped loop or an SDK agent started from the user's own code.
_CAPPED_WORDS_OWN_CODE = (
    "It stopped at a spend cap. Nothing more is charged while the cap is full. Once the cap "
    "has room, start it again from your code, with the same store and run_id: the run has "
    "no task name, so `keel runs tick` cannot start it."
)
# A refusal a tool call stored (``keel.runtime.stored_refusal``).
_STORED_WORDS = (
    "It stopped at a spend cap, and a tool call stored that refusal. A higher cap does not "
    "change it, and `keel runs tick` does not continue the run. To go on, "
)
_PROVIDER_CAPPED_WORDS = (
    "It stopped at a provider cap. Nothing more is charged while the cap is full. "
    "`keel runs tick` cannot check a provider cap, so it does not continue this run: "
    "start it yourself once the cap has room."
)


_LIMIT_WORDS = (
    "It stopped at a loop limit. No further model or tool call is made under that limit, "
    "and `keel runs tick` does not start it again. Raise the limit and start it from your "
    "code, with the same store and run_id."
)


def _capped_lines(report: RunReport) -> list[str]:
    if report.get("stopped_by_limit"):
        return [_LIMIT_WORDS]
    if not report.get("stopped_by_cap"):
        return []
    stored = to_go_on(report["failed"]["message"]) if report["failed"] is not None else ""
    if stored:
        return [_STORED_WORDS + stored]
    if report.get("stopped_by_provider_cap"):
        return [_PROVIDER_CAPPED_WORDS]
    return [_CAPPED_WORDS if report.get("task") else _CAPPED_WORDS_OWN_CODE]


_STATUS_WORDS = {
    "done": "Every step finished.",
    "waiting": "The run is waiting and will continue when it is started again.",
    "denied": "The allow list refused a call, or a person denied an approval, so the run stopped.",
    "failed": "The run stopped and is not done.",
    "cancelled": "Someone cancelled the run.",
    "interrupted": "The run stopped between steps and continues when it is started again.",
    "queued": "It is set to start again and waits for a worker.",
    "running": "A worker is running it now.",
}


def _step_lines(index: int, step: ReportStep) -> list[str]:
    label = _kind_label(step)
    status = step.get("status") or "started"
    # A person denies an approval; the allow list refuses a call.
    word = "denied" if status == "denied" and label == "approval" else None
    said = word or _STEP_STATUS_WORDS.get(status, status)
    out = [f"{index}. **{step['name']}** ({label}): {said}."]
    wait = step.get("wait")
    if wait:
        out.append(f"   - Waited: {wait}")
    if step.get("request"):
        out.append(
            f"   - Request: {step['request']} (approve or deny with request={step['request']})"
        )
    call = step.get("call")
    if isinstance(call, dict):
        # What the approver decides on: the tool and every argument it runs with, secrets
        # masked.
        if call.get("tool") is not None:
            out.append(f"   - Call: {call.get('tool')} with {_flat(call.get('arguments') or {})}")
        if call.get("reads"):
            out.append(f"   - Reads: {_flat(call['reads'])}")
        if isinstance(call.get("shows"), dict):
            out.append(f"   - Shows: {_flat(call['shows'])}")
    tries = step.get("attempts") or []
    plain = ([("first", "done")], [("first", "skipped")])
    if [(t.get("cause"), t.get("outcome")) for t in tries] not in plain:
        out += [f"   - {_try_line(number, item)}" for number, item in enumerate(tries, 1)]
    elif tries and tries[0].get("charge_usd"):
        # One plain try: its line is left out, and what it cost goes on the step's own.
        out[0] += _charged(tries[0])
    out += [f"   - Warning: {_short(item['warning'])}" for item in tries if item.get("warning")]
    denied = step.get("denied")
    if denied:
        out.append(f"   - Refused: {_short(denied.get('reason'))}")
        if denied.get("note"):
            out.append(f"   - Note: {_short(denied['note'])}")
    if "result" in step:
        out.append(f"   - Result: {_flat(step['result'])}")
    return out


def _why_failed(failed: ReportFailed) -> list[str]:
    checks = failed["checks"]
    error, message = failed["error"], _short(failed["message"])
    lines = []
    if error == "WaitTimedOut" and message:
        lines.append(message)
    elif error != "CheckFailed" or not checks:
        said = f": {message}" if message else ""
        lines.append(f"{failed['step'] or 'the run'} raised {error}{said}")
    if len(checks) == 1 and not lines:
        return [str(reason) for reason in checks[0]["reasons"]]
    return lines + [f"{check['step']}: {reason}" for check in checks for reason in check["reasons"]]


def _try_line(number: int, item: Stored) -> str:
    cause = item.get("cause")
    if cause == "retry_from":
        how = f", run again from {item.get('from')} by {item.get('by')}"
    else:
        how = _CAUSE_WORDS.get(str(cause), "")
    outcome = item.get("outcome")
    if outcome == "error":
        said = f": {_short(item['message'])}" if item.get("message") else ""
        what = f"failed with {item.get('error')}{said}"
        if item.get("in") == "when":
            what = f"its when {what}"
        provider = item.get("provider_error")
        if isinstance(provider, dict):
            what += (
                f". The provider said {provider.get('error')}: {_short(provider.get('message'))}"
            )
    elif outcome == "check_failed":
        what = "check failed: " + _short("; ".join(str(r) for r in item.get("reasons") or []))
    else:
        what = _OUTCOME_WORDS.get(str(outcome), str(outcome))
    return f"Try {number}{how}: {what}.{_charged(item)}"


def _charged(item: Stored) -> str:
    """`` Charged $0.002.`` for a try that was charged, and why when it was an estimate."""

    charge = item.get("charge_usd") or 0
    if not charge:
        return ""
    said = f" Charged {usd(charge)}"
    rows = [int(row_id) for row_id in item.get("estimate_rows") or ()]
    if rows:
        ids = ", ".join(str(row_id) for row_id in rows)
        return (
            f"{said} at Keel's estimate, as the call may have been billed (spend row "
            f"{ids}). If the provider did not bill it: keel runs void-charge {rows[0]} "
            "--by NAME --note WHY."
        )
    if item.get("usage_problem"):
        return f"{said} at Keel's estimate: {_short(item['usage_problem'])}."
    return said + "."


_CAUSE_WORDS = {
    "first": "",
    "retry": ", retried",
    "run_again": ", run again",
    "lost_call": ", a call that recorded no try",
}
_OUTCOME_WORDS = {
    "done": "done",
    "reconciled": "found already done in the system, so it was not done again",
    "skipped": "skipped, its when returned False",
    _UNRECORDED: "no outcome recorded, as its worker stopped or is still in the step",
}

_STEP_STATUS_WORDS = {
    "done": "done",
    "error": "failed",
    "denied": "refused",
    "skipped": "skipped, its when returned False",
    "pending": "waiting",
    "signaled": "done",
    "timed_out": "ran out of time",
    "removed": "removed from the task while it waited",
    "started": "started, not finished",
}


def _kind_label(step: ReportStep) -> str:
    if step.get("kind") == "approval":
        return "approval"
    if step.get("kind") == "wait":
        return "wait"
    if step.get("kind") == "model":
        # A function passed as the model has no name of its own, so the page names none.
        model = step.get("model")
        return "model" if model in (None, "scripted") else f"model {model}"
    return f"tool {step.get('tool') or ''}".strip()


def _event_line(event: ReportEvent) -> str:
    value = event["value"] if isinstance(event["value"], dict) else {}
    at = _when(event["at"])
    field = event["field"]
    if field == "approval":
        word = "approved" if value.get("decision") == "approve" else "denied"
        note = f" Note: {_sentence(value['note'])}" if value.get("note") else ""
        return f"- {at}: {value.get('step')} {word} by {value.get('by')}.{note}"
    if field == ASKED_AGAIN:
        why = f": {_short(value['reason'])}" if value.get("reason") else ""
        return (
            f"- {at}: {value.get('step')} was asked again{why}. The earlier request and any "
            "decision on it no longer hold."
        )
    if field == APPROVAL_KEPT:
        after = ", ".join(str(name) for name in value.get("after") or [])
        return (
            f"- {at}: {value.get('step')} kept its decision: every step after it was kept, so "
            f"it was not asked again. The decision was made before {after} ran again."
        )
    if field == "check_failed":
        reasons = "; ".join(str(r) for r in value.get("reasons") or [])
        return f"- {at}: check {value.get('step')} failed: {_sentence(reasons)}"
    if field == "operator_action":
        verb = _ACTION_WORDS.get(str(value.get("action")), str(value.get("action")))
        step = f" {value.get('step')}" if value.get("step") else ""
        note = f" Note: {_sentence(value['note'])}" if value.get("note") else ""
        # A retry dropped the rows that said why the run had stopped: its event kept it.
        step += also_words(value)
        before = was_words(value.get("was"))
        before = f" Until then {before}." if before else ""
        return f"- {at}: {value.get('by')} {verb}{step}.{before}{note}"
    if field == "permission_denied":
        return f"- {at}: {value.get('step')} refused: {_sentence(value.get('reason'))}"
    if field == RUN_REOPENED:
        return (
            f"- {at}: the run was done and was started again with {value.get('step')}, "
            "a step it never ran, so it ran again."
        )
    if field == START_REFUSED:
        return (
            f"- {at}: a start was refused and changed nothing: "
            f"{value.get('error')}: {_sentence(value.get('message'))}"
        )
    return f"- {at}: {field}: {_flat(event['value'])}"


def also_words(action: Mapping[str, Any]) -> str:
    """The steps an operator's retry named beside its first one (``only=``), as words."""

    named = action.get("only")
    also = [str(s) for s in named if s != action.get("step")] if isinstance(named, list) else []
    return f" and {', '.join(also)}" if also else ""


_WAS_WORDS = {
    "failed": "had failed",
    "denied": "had been denied",
    "cancelled": "had been cancelled",
    "done": "was done",
}


def was_words(was: object) -> str:
    """What a run was before a retry, from the ``was`` its event kept (``retry_from``):
    ``the run had failed at send with MailDown: the mail server answered 503``. ``""`` for an
    event that kept none, as every retry stored before Keel 0.1.1."""

    if not isinstance(was, dict) or not was.get("status"):
        return ""
    status = str(was["status"])
    said = "the run " + _WAS_WORDS.get(status, f"was {status}")
    if was.get("step"):
        said += f" at {was['step']}"
    error = str(was.get("error") or "")
    message = _short(was.get("message") or "").rstrip(".")
    if error:
        said += f" with {error}" + (f": {message}" if message else "")
    elif message:
        said += f": {message}"
    return said


def _refusal_lines(refusal: dict[str, str] | None) -> list[str]:
    if refusal is None:
        return []
    return [
        f"Last start refused at {_when(refusal['at'])}, and nothing changed: "
        f"{refusal['error']}: {_short(refusal['message']).rstrip('.')}."
    ]


_ACTION_WORDS = {
    "approve": "approved",
    "deny": "denied",
    "cancel": "cancelled the run",
    "pause": "paused the run",
    "resume": "resumed the run",
    "retry": "asked to run again from",
    "release_hold": "released a stuck spend hold",
    "void_charge": "voided an estimated charge for a failed call",
}


# A turn ``wrap_openai`` stored: ``chat:{n}``, or ``responses:{the reply it continues}``. A
# turn stored beside the first at its position ends ``~{start of its request hash}``.
_OPENAI_TURN = re.compile(r"(?:chat:\d+(?:~[0-9a-f]+)?|responses:[^:]+)\Z")


# What a wrapped turn's checkpoint holds for Keel's own use: the hash a replay is matched by,
# the kind of answer it was asked for, and the token of the hold that paid for the call. None is
# part of what the model said.
_TURN_INTERNALS = frozenset({"request_hash", "answer_kind", "owner_token", "started_at"})


def _turn_result(body: object) -> object:
    """A wrapped model turn's stored reply, without the fields Keel keeps for itself."""

    if not isinstance(body, dict):
        return body
    shown = {name: value for name, value in body.items() if name not in _TURN_INTERNALS}
    text = _pydantic_ai_text(shown.get("content"))
    if text is not None:
        shown["content"] = text
    return shown


def _pydantic_ai_text(content: object) -> str | None:
    """The text of a Pydantic AI turn, whose stored content is its ``ModelResponse`` as JSON.

    The adapter stores the whole response, so a replay hands the agent back the same object.
    The report shows what the model said, as for an Anthropic or OpenAI turn: its text
    parts, joined. Its tool calls are on the turn already (``tool_calls``). None for content
    that is not one.
    """

    if not isinstance(content, str) or not content.startswith('[{"parts"'):
        return None
    try:
        loaded = json.loads(content)
    except ValueError:
        return None
    if not isinstance(loaded, list) or not all(isinstance(item, dict) for item in loaded):
        return None
    texts = []
    for message in loaded:
        parts = message.get("parts")
        if not isinstance(parts, list):
            return None
        for part in parts:
            if not isinstance(part, dict) or "part_kind" not in part:
                return None
            if part["part_kind"] == "text" and isinstance(part.get("content"), str):
                texts.append(part["content"])
    return "\n".join(texts)


def _add_unfinished(
    steps: dict[str, ReportStep],
    stored: Mapping[str, Row],
    held: Iterable[Row],
    prefix: str,
    *,
    loop: bool,
) -> None:
    """List each call of a wrapped loop that began and stored no outcome: ``started``.

    For a run with a step list (``loop`` False), only the ``durable_tool`` calls its own code
    made outside the steps. A ``durable_tool`` call holds its step while its
    function runs, by its own row or by a reserved spend row under its key, and a model turn
    by its reserved spend row. A worker that died inside the call leaves that hold and nothing
    else, so without this the record would not show a write that may already be out. A held
    row whose lease ran out is listed too: only the next start can say how the call ended.
    """

    begun: dict[str, str | None] = {}
    for key, row in stored.items():
        if row["status"] == "in_progress" and key.startswith("tool:") and is_tool_call(key):
            begun.setdefault(key, None)
    for row in held:
        key = str(row["step_key"] or "")
        if not key.startswith(prefix):
            continue
        tail = charged_name(key[len(prefix) :])
        if tail and tail not in _MARKS:
            begun[tail] = str(row["at"] or "") or begun.get(tail)
    for tail, at in begun.items():
        if tail in steps:
            continue
        if tail.startswith("tool:") and is_tool_call(tail):
            steps[tail] = _call_line(tail, at)
        elif loop and is_model_turn(tail):
            steps[tail] = {"name": tail, "kind": "model", "at": at, "attempts": []}


def _call_line(name: str, at: str | None) -> ReportStep:
    """The line of a ``durable_tool`` call, ``tool:{name}:{n}``, that stored no outcome."""

    tool = name[len("tool:") :].rpartition(":")[0]
    return {"name": name, "kind": "tool", "tool": tool, "at": at, "attempts": []}


def _loop_step(steps: dict[str, ReportStep], key: str, body: object, row: Row) -> None:
    """List what a wrapped loop finished: a ``wrap_openai`` turn, or a ``durable_tool`` call.

    For a run with a step list, only a ``durable_tool`` call made outside its steps. A
    ``wrap_messages`` turn has a key with no ``:``, so ``run_report`` lists it already. A
    refused call is listed from its denial.
    """

    at = str(row["lease_expires_at"] or "") or None
    if _OPENAI_TURN.match(key):
        step = steps.setdefault(key, {"name": key, "kind": "model", "at": at})
        step["status"] = "done"
        step["result"] = _turn_result(body)
    elif key.startswith("tool:") and is_tool_call(key) and isinstance(body, dict) and "ok" in body:
        step = steps.setdefault(key, {"name": key, "kind": "tool", "at": at})
        step["tool"] = key[len("tool:") :].rpartition(":")[0]
        if body["ok"] is True:
            step["status"] = "done"
            step["result"] = body.get("value")
        else:
            step["status"] = "error"


def _wait_step(steps: dict[str, ReportStep], key: str, body: object, row: Row) -> None:
    if not isinstance(body, dict) or body.get("kind") != "wait":
        return
    name = str(body.get("name") or key.split(":")[1])
    step = steps.setdefault(
        name,
        {
            "name": name,
            "kind": "approval" if body.get("approval") else "wait",
            "at": str(row["lease_expires_at"] or ""),
        },
    )
    step["kind"] = "approval" if body.get("approval") else "wait"
    if isinstance(body.get("call"), dict):
        step["call"] = body["call"]
    status = str(body.get("status") or "")
    step["status"] = status
    payload = body.get("payload")
    if body.get("approval") and status == "signaled" and not is_decision(payload):
        # Neither approve nor deny: nobody decided, so the step stops with an error.
        step["wait"] = f"a signal that is not a decision: {_flat(payload)}"
        step["status"] = "error"
    elif body.get("approval") and isinstance(payload, dict):
        word = "approved" if payload.get("decision") == "approve" else "denied"
        step["wait"] = f"{word} by {payload.get('by')} at {_when(payload.get('at'))}"
        step["status"] = "done" if word == "approved" else "denied"
    elif status == "signaled":
        step["wait"] = f"signal received: {_flat(payload)}"
    elif status == "pending":
        deadline = body.get("deadline")
        until = "until approved or denied" if body.get("approval") else "until a signal"
        step["wait"] = f"{until} or {_when(deadline, seconds=True)}" if deadline else until
        asked = request_id(body)
        if asked is not None:
            step["request"] = asked
    elif status == "timed_out":
        moved = "and moved on" if body.get("on_timeout") == "continue" else "and the run stopped"
        step["wait"] = f"no signal by {_when(body.get('deadline'), seconds=True)}, {moved}"
        if body.get("on_timeout") == "continue":
            step["status"] = "done"


def _flat(value: object) -> str:
    if isinstance(value, dict):
        text = "; ".join(f"{key}: {_flat_item(key, item)}" for key, item in value.items())
    elif isinstance(value, list):
        text = ", ".join(_flat(item) for item in value)
    else:
        text = str(value)
    return _short(text)


def _flat_item(key: object, item: object) -> str:
    """``item`` as ``_flat`` prints it; a number under a key ending ``_usd`` is money."""

    if (
        isinstance(key, str)
        and key.endswith("_usd")
        and isinstance(item, (int, float))
        and not isinstance(item, bool)
    ):
        return usd(float(item))
    if key == "arguments" and isinstance(item, str) and "\\u" in item:
        # A model's tool call keeps its arguments as JSON text, where a letter of another
        # script may be a ``\\u`` code: print the text as it was written.
        try:
            return _short(one_line(json.dumps(json.loads(item), ensure_ascii=False)))
        except ValueError:
            return _flat(item)
    return _flat(item)


def _short(value: object) -> str:
    text = str(value if value is not None else "")
    return text if len(text) <= _LIMIT else text[: _LIMIT - 1] + "…"


def _sentence(value: object) -> str:
    return full_stop(_short(value))


def full_stop(text: str) -> str:
    """``text`` as a sentence: it ends in one full stop, whether or not its writer put one."""

    return text if text.endswith((".", "!", "?", "…")) else text + "."


def _when(value: object, *, seconds: bool = False) -> str:
    """Format an ISO time as ``2026-12-08 17:12 UTC``, passing anything else through.

    ``seconds`` adds them, as ``2026-12-08 17:12:30 UTC``. A deadline is printed that way: a
    reader acts on it, and one that says 17:12 reads as passed half a minute before it has.
    """

    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return str(value)
    if moment.tzinfo is not None:
        moment = moment.astimezone(UTC)
    return moment.strftime("%Y-%m-%d %H:%M:%S UTC" if seconds else "%Y-%m-%d %H:%M UTC")


def _ns(span: Row) -> str | None:
    started = span["started_ns"]
    if started is None:
        return None
    return datetime.fromtimestamp(int(started) / 1e9, UTC).isoformat()


# What the run page shows of a charge. Not its ``step_key``, which has the raw names.
_PAGE_COLUMNS = (
    "id", "at", "provider", "model", "input_tokens", "output_tokens", "cost_usd", "status",
    "late_billed", "claims", "fence",
)  # fmt: skip


class _Read(NamedTuple):
    spans: list[Row]
    rows: list[Row]
    events: list[Row]
    held: list[Row]
    paid: list[Row]
    outcome: Outcome
    money: RunMoney
    # What ``run_status`` counts, and the totals from the same rows.
    spent: SpendMeasure
    totals: RunTotals
    refusal: dict[str, str] | None


def _task(run: str, read: _Read) -> TaskView:
    key = f"{run}:task"
    return task_view(json_or_raw(next((r["result"] for r in read.rows if r["key"] == key), None)))


def _read(reader: ReadStore, run: str) -> _Read:
    """Every row the report is built from; nothing here but the reads."""

    prefix = run + ":"
    spent, totals = run_spend(reader, run)
    return _Read(
        spans=_rows(
            reader,
            "SELECT span_id, kind, name, status, detail, ordinal, started_ns "
            "FROM spans WHERE trace_id = ? ORDER BY ordinal",
            (run,),
        ),
        # A key whose tail starts with ``#`` is Keel's own mark, never a step: Keel 0.2 kept
        # a run's admitted tool calls in ``{run}:#tool_calls``.
        rows=[
            row
            for row in _rows(
                reader,
                "SELECT key, status, result, lease_expires_at FROM idempotency "
                f"WHERE {KEY_STARTS} ORDER BY key",
                prefix_range(prefix),
            )
            if not str(row["key"])[len(prefix) :].startswith("#")
        ],
        events=_rows(
            reader,
            "SELECT field, value, recorded_at FROM events WHERE entity = ? ORDER BY seq",
            (run,),
        ),
        # A model call in flight has a reserved spend row and no span yet.
        held=_rows(
            reader,
            "SELECT step_key, at FROM spend WHERE run_id = ? AND status = 'reserved' ORDER BY id",
            (run,),
        ),
        paid=_rows(
            reader,
            f"SELECT step_key, {', '.join(_PAGE_COLUMNS)} FROM spend "
            "WHERE run_id = ? AND status = 'settled' AND provider <> ? ORDER BY id",
            (run, HOLD_PROVIDER),
        ),
        outcome=run_outcome(reader, run),
        money=run_money(reader, run),
        spent=spent,
        totals=totals,
        refusal=last_refusal(reader, run),
    )
