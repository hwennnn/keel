"""Walk a run's steps in order: replay the finished ones and run the next.

Each step is a model step, a tool step, a wait or an approval. A tool step claims a lease, runs
the function, then stores the result, so a crash inside the function leaves the lease behind and
the next start waits it out and runs the function again. The loop stops at a wait, a denial, a
failed check, a cancel, or a drain, and only between steps or between two tries of one step, so
the call in flight settles or is fenced first.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
import math
import os
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from keel._aio import awaited
from keel._checks import signature_of
from keel.api import (
    JSON,
    RunResult,
    RunState,
    Step,
    StepInput,
    Stored,
    Tool,
    ToolFn,
    Waiting,
    WhenFn,
)
from keel.errors import (
    ApprovalDenied,
    BudgetExceeded,
    CheckFailed,
    CheckVerdictError,
    Fenced,
    KeelError,
    LeaseHeld,
    PermissionDenied,
    RunCancelled,
    RunSuspended,
    StoreUnavailable,
    ToolResultError,
    UnknownPrice,
    WaitTimedOut,
    not_undone,
)
from keel.llm.step_bind import (
    LateTry,
    LiveStep,
    bind_late_try,
    current_late_try,
    live_calls_loaded,
    reset_late_try,
)
from keel.llm.step_bind import bind as bind_live
from keel.llm.step_bind import reset as reset_live
from keel.ops.actions import RETRY_STARTED, decision_stands
from keel.ops.approval import ask_approval, record_decision, tool_call_asked
from keel.ops.pause import paused_reason
from keel.runtime.control import (
    MESSAGE_LIMIT,
    ConnReader,
    append_reopened,
    clear_failed,
    control_kwargs,
    done_fence_key,
    done_guard,
    fence_done_run,
    fence_for,
    mark_failed,
    mark_queued,
    outcome_done,
    reopen_done_run,
    stamp_done,
    unfinished_steps,
    unstamp_done,
    write_failed,
)
from keel.runtime.credentials import (
    known_secrets,
    scrub_error,
    scrub_result,
    store_text,
    tool_credential,
)
from keel.runtime.drain import Drained, draining, grace_expired, stop_requested
from keel.runtime.keys import body as row_body
from keel.runtime.keys import json_form, step_approval_label, wait_key, when_key
from keel.runtime.model_step import run_model_step, settle_orphan
from keel.runtime.pause_marks import run_pause_key, tenant_pause_key
from keel.runtime.permissions import (
    denial_stored,
    permission_denied,
    require_tool_allowed,
    system_id,
)
from keel.runtime.task_steps import spend_owner, step_names
from keel.runtime.tool_hold import retry_clock
from keel.runtime.tool_run import RunScope, ToolRun, paying_place, tool_run
from keel.runtime.tool_step import Retry, calling, current_step_key, in_tool_step
from keel.runtime.waits import request_id, step_wait
from keel.spend.caps import bound_tenant_cap, inner_cap
from keel.spend.ledger import (
    HOLD_PROVIDER,
    HoldLost,
    LateBill,
    RecordLate,
    SpendLedger,
    forget_holds,
    held_holds,
)
from keel.store.catalog import SchemaMismatch
from keel.store.db import Store, open_store
from keel.store.events import Event, EventLog
from keel.store.idempotency import (
    COMPLETED,
    Idempotency,
    OnceResult,
    StaleToken,
    completed_result,
    renewing,
)
from keel.store.patience import CallersTransaction, rerun
from keel.store.traces import TraceLog
from keel.store.types import Conn
from keel.telemetry import hooks as telemetry

if TYPE_CHECKING:
    from keel.policy import Policy
    from keel.runtime.run import RunConfig

_log = logging.getLogger(__name__)


# Set by async_run: once its awaiting task is cancelled, the run stops at the next step boundary.
abandoned_run: ContextVar[threading.Event | None] = ContextVar("keel_run_abandoned", default=None)


@dataclass(frozen=True)
class _Claimed:
    """A step claim this start holds: ``token`` owns the in-progress row at ``key``."""

    key: str
    token: str

    def require(self, conn: Conn) -> None:
        """Raise ``Fenced`` in ``conn`` unless the claim is still this start's."""

        row = conn.execute(
            "SELECT 1 FROM idempotency WHERE key = ? AND token = ? AND status = 'in_progress'",
            (self.key, self.token),
        ).fetchone()
        if row is None:
            raise Fenced(self.key)


class _HeldCheckFailed(CheckFailed):
    """A check failed, and its start holds the step's claim until the failure is stored.

    While the claim is held no other start can pass the check, so the failure cannot land over
    a pass. A start that stalled until another took the claim over stores nothing.
    """

    def __init__(self, failed: CheckFailed, claimed: _Claimed) -> None:
        super().__init__(failed.run_id, failed.step, failed.reasons)
        self.claimed = claimed


class _Stopped(Exception):
    """A cancel, a drain or a stop request arrived between two tries of a step.

    ``status`` is the word the run ends with, as ``_boundary_stop`` gave it.
    """

    def __init__(self, status: RunState) -> None:
        self.status = status
        super().__init__(status)


def _step_input(
    goal: str, step: Step, prior: Mapping[str, Stored], given: Mapping[str, Any]
) -> StepInput:
    # The JSON round trip gives a live run the same values a resume reads from the store.
    stored = json.loads(json.dumps(dict(prior), default=str))
    return StepInput(
        goal, step.name, step.prompt, MappingProxyType(stored), MappingProxyType(dict(given))
    )


def run_steps(app: RunConfig, store: Store, ledger: SpendLedger, start: Start) -> RunResult:
    run_id = start.run_id
    if app.parent_run_id:
        ledger.link_parent(run_id, app.parent_run_id)
    traces = TraceLog(store)
    replay = start.replay
    tries = _Tries(app, store, ledger, run_id)
    # A checkpoint or a claim is a write too: a start a later one overtook and finished stores
    # neither (``fence_done_run``). Each claim and checkpoint statement checks it itself.
    idem = Idempotency(store, guard=done_guard(run_id))
    tools = {tool.name: tool for tool in app.tools}
    outputs: dict[str, Stored] = {}
    restored: list[str] = []
    skipped: list[str] = []
    status: RunState
    status, waiting, reason, detail = "done", None, "", ""
    failed_steps: tuple[str, ...] = ()
    failed_checks: list[dict[str, Any]] = []
    closing = _closing_checks(app.task.steps)
    for step in app.task.steps:
        # Only between steps, so the in-flight step settles or fences first.
        stop = _boundary_stop(app, run_id, replay=replay)
        if stop is not None:
            status = stop
            break
        try:
            if step.when is not None and not _wanted(
                app, store, traces, tries, run_id, step, step.when, outputs, start.input, ledger
            ):
                skipped.append(step.name)
                continue
            if (
                (replay.done or replay.stored_done)
                and not _reached(store, run_id, step)
                and reopen_done_run(
                    store,
                    run_id,
                    step.name,
                    functools.partial(_reached_on, run_id=run_id, step=step),
                )
            ):
                # A step the done run never reached, and wants, is new work: the run is open
                # again before the step's first call, so a cancel is taken and a drain hands
                # the run on. A start that opened before another finished the run reads the
                # outcome here too.
                replay.done = False
                stop = _boundary_stop(app, run_id, replay=replay)
                if stop is not None:
                    status = stop
                    break
            value, replayed = _step(
                app,
                store,
                ledger,
                traces,
                idem,
                tools,
                run_id,
                step,
                outputs,
                tries,
                start.input,
                keep=not failed_checks,
            )
        except Drained as drained:
            if not replay.done:
                _on_drained(app, run_id, drained)
            status = "interrupted"
            break
        except RunCancelled:
            status = "cancelled"
            break
        except _Stopped as stopped:
            status = stopped.status
            break
        except RunSuspended as parked:
            status, waiting = "waiting", _waiting_on(store, step, parked.step)
            detail = "RunSuspended"
            break
        except ApprovalDenied as denied:
            status, detail = "denied", "ApprovalDenied"
            note = f": {denied.note}" if denied.note else ""
            reason = f"{step.name} denied by {denied.by}{note}{not_undone(denied.ran_before)}"
            break
        except _HeldCheckFailed as failed:
            failed_checks.append({"step": step.name, "reasons": failed.reasons})
            try:
                if step.name in closing:
                    # Checks only read, so the ones that end the task all run: the operator
                    # sees every problem after one run. The passes go first, so a crash after
                    # this failure is stored cannot leave one for the next start to replay.
                    _forget_passes(store, run_id, closing, failed.claimed)
                _record_check_failure(store, run_id, failed_checks, failed.claimed)
            finally:
                _drop_claim(idem, failed.claimed.key, failed.claimed.token)
            if step.name not in closing:
                break
            continue
        except WaitTimedOut:
            status, detail, reason = "failed", "WaitTimedOut", f"{step.name} timed out"
            failed_steps = (step.name,)
            _mark_step_failed(app, run_id, step, "WaitTimedOut", reason)
            break
        except Exception as exc:
            if not replay.done and not store.forked():
                _stopped_at(app, run_id, step, exc, failed_checks)
            raise
        outputs[step.name] = value
        if replayed:
            restored.append(step.name)
    # A cancel or a drain between the last checks keeps its own status.
    if failed_checks and status == "done" and _passed_since(store, run_id, failed_checks, closing):
        # This worker stalled after its check failed, and another worker has read every
        # closing check again and stored its pass. The store holds the newer verdict.
        failed_checks = []
    if failed_checks and status == "done":
        status, detail = "failed", "CheckFailed"
        reason = "; ".join(
            f"{check['step']} failed: " + "; ".join(check["reasons"]) for check in failed_checks
        )
        failed_steps = tuple(check["step"] for check in failed_checks)
    if not replay.done:
        # A start that only replays a done run stores no outcome: the one stored stands, with
        # the fence that stored it (``stamp_done``).
        passed = functools.partial(_passes_stored, run_id=run_id, closing=closing)
        status = _record_outcome(
            store,
            traces,
            run_id,
            app.task.goal,
            status,
            detail,
            passed=passed
            if detail == "CheckFailed" and _all_closing(failed_checks, closing)
            else None,
        )
        if status == "done":
            # Another start passed every closing check after this one's failed: its pass is
            # the newer read, and the run is done.
            reason, failed_steps = "", ()
    if status == "interrupted" and not reason:
        reason = paused_reason(store, run_id, app.task.tenant_id.strip())
    if status == "cancelled":
        # A cancel stored before the outcome replaced it; a cancelled run has no reason.
        waiting, reason, failed_steps = None, "", ()
        if not store.forked():
            # A cancelled run is never started again: a span still open (a call inside the
            # step that stopped) ends now as cancelled, not open for good.
            traces.cancel_run(run_id)
    if status == "done" and replay.done:
        # ``_record_outcome`` drops the failed mark in the write that stores done. A replay
        # stores no outcome, so it drops here a mark another start stored while it ran.
        clear_failed(app.store, run_id, **control_kwargs(app))
    return RunResult(
        run_id,
        status,
        outputs,
        tuple(restored),
        tuple(skipped),
        waiting_on=waiting,
        reason=reason,
        failed_steps=failed_steps,
    )


@rerun
def _record_outcome(
    store: Store,
    traces: TraceLog,
    run_id: str,
    goal: str,
    status: RunState,
    detail: str,
    *,
    passed: Callable[[Conn], bool] | None = None,
) -> RunState:
    """Store the run's outcome, unless a cancel is stored; return the status that was stored.

    A cancel can be stored while the last step runs, after the last look between steps. The
    look and the write share one transaction here, and ``cancel_run`` reads the run's status
    in the transaction that stores its mark, so one of the two always sees the other: whatever
    the outcome, the status ``run()`` returns is the one the store reads. A start that a later
    start overtook and finished stores no other outcome and raises ``Fenced``
    (``fence_done_run``).

    The newest start's step list decides what done means (``unfinished_steps``). A start whose
    steps all ran stores done only when that list has nothing left either; otherwise a newer
    start with a longer list, or one a retry sent back, owns the run, and this start raises
    ``Fenced`` and stores nothing. A start that stopped (a drain or a stop request) stores
    nothing over a done outcome that stands, even one an older start stored after this one
    opened: like a drained replay, it returns ``interrupted`` and the run reads done. Over a
    done outcome with a step left it stores its own and appends ``run_reopened``. An outcome
    that turns the run done records this start's fence as the one that stored it; any other
    outcome drops that record (``stamp_done``). A done outcome drops the failed mark in the same
    transaction. ``passed`` is for a start whose closing checks failed: when it reads true in the
    transaction, another start passed every one since, and this start stores done instead.
    """

    with store.transaction() as conn:
        reader = ConnReader(conn)
        if status == "failed" and passed is not None and passed(conn):
            status = "done"
        if status != "done":
            fence_done_run(conn, run_id)
        was_done = status != "done" and outcome_done(reader, run_id)
        left = unfinished_steps(reader, run_id) if status == "done" or was_done else []
        if status == "interrupted" and was_done and not left:
            return status
        mark = conn.execute(
            "SELECT key FROM idempotency WHERE key = ?", (f"{run_id}:cancel",)
        ).fetchone()
        if mark is not None and status != "cancelled":
            status, detail = "cancelled", ""
        if status == "done" and left:
            raise Fenced(f"{run_id}:run")
        if was_done and left:
            # The span below replaces the run span's verdict; a wrapped block's mark goes too.
            conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run_id}:done",))
            append_reopened(store, conn, run_id, left[0])
        span = _RUN_SPANS[status]
        if span != "ok":
            unstamp_done(conn, run_id)
        else:
            # A failed mark outranks done, such as one this start's closing check stored before
            # another start passed it. It goes in the same write, so a connection lost after
            # this commit cannot leave the run failed.
            conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run_id}:failed",))
            if not outcome_done(reader, run_id):
                stamp_done(conn, run_id)
        run_span(traces, run_id, goal, span, detail, conn=conn)
    return status


# The run span status each outcome records, which ``operator_status`` and the report read.
_RUN_SPANS = {
    "done": "ok",
    "waiting": "stopped",
    "denied": "error",
    "failed": "error",
    "cancelled": "stopped",
    "interrupted": "stopped",
}


def _waiting_on(store: Store, step: Step, wait_key: str) -> Waiting:
    row = store.fetchone("SELECT result FROM idempotency WHERE key = ?", (wait_key,))
    body = json.loads(row["result"]) if row is not None else {}
    deadline = body.get("deadline")
    due = None
    if deadline:
        due = datetime.fromisoformat(deadline)
        due = due.replace(tzinfo=UTC) if due.tzinfo is None else due.astimezone(UTC)
    # A tool step's own approval (``Tool(approval=)``) is named for the call, not the step.
    named = body.get("name") if not (step.wait or step.approval) else None
    shown = named if isinstance(named, str) and named else step.name
    if step.approval or body.get("approval"):
        return Waiting(shown, "approval", due, request_id(body))
    return Waiting(shown, "wait", due)


def _wait_step(
    store: Store,
    run_id: str,
    step: Step,
    prior: Mapping[str, Stored],
    given: Mapping[str, Any],
    tenant: str = "",
    behind: Sequence[str] = (),
    *,
    charging: _Charging,
) -> tuple[Stored, bool]:
    until = step.until

    def asked(fn: ToolFn) -> Any:
        with charging():
            return _invoke(fn, {}, prior, given)

    call, stands = None, False
    if step.approval and step.shows is not None:
        from keel.ops.approval import check_asked_arguments, shows_call

        shows = step.shows
        value = shows if isinstance(shows, Mapping) else asked(shows)
        call = shows_call(value, tenant, f"step {step.name} shows")
        # What the approver is shown is part of the request: when it changed, ask again.
        # Not once it is approved and all the work behind it is finished: a no could stop
        # nothing then, so the decision stands.
        stands = decision_stands(store, run_id, step.name, behind)
        if not stands:
            check_asked_arguments(store, run_id, step.name, call["args_hash"])
    outcome, payload, replayed = step_wait(
        store,
        run_id,
        step.name,
        timeout=step.timeout,
        on_timeout=step.on_timeout,
        approval=step.approval,
        call=call,
        stands=stands,
        # Asked only by the start that opens the wait: the deadline is then on its row.
        until=None if until is None else lambda: asked(until),
    )
    if outcome == "elapsed":
        return {"timed_out": True}, replayed
    if step.approval:
        denied = isinstance(payload, Mapping) and payload.get("decision") == "deny"
        ran = _ran(store, run_id, behind) if denied else ()
        return record_decision(store, run_id, step.name, payload, ran_before=ran), replayed
    return _as_dict(payload), replayed


def _work_behind(app: RunConfig, step: Step) -> list[str]:
    """The steps after ``step`` that are neither checks nor approvals: what a no keeps from
    running."""

    later = app.task.steps[[one.name for one in app.task.steps].index(step.name) + 1 :]
    return [one.name for one in later if not one.check and not one.approval]


def _ran(store: Store, run_id: str, names: Sequence[str]) -> list[str]:
    """Those of ``names`` with a finished try on record, as after a retry that asked an
    approval again: they ran on its earlier decision."""

    rows = store.fetchall(
        "SELECT value FROM events WHERE entity = ? AND field = ?", (run_id, ATTEMPT_EVENT)
    )
    done = {
        found.get("step")
        for found in (json.loads(row["value"]) for row in rows)
        if found.get("outcome") == "done"
    }
    return [name for name in names if name in done]


def _check_reasons(raw: Any, name: str) -> list[str]:
    """Reasons the check says the work is not done; empty means done."""

    if raw is None or raw is True:
        return []
    if raw is False:
        return ["the check returned False"]
    if isinstance(raw, str):
        return [raw.strip() or "unnamed reason"]
    if isinstance(raw, (list, tuple)) and all(isinstance(item, str) for item in raw):
        return [item.strip() or "unnamed reason" for item in raw]
    raise CheckVerdictError(
        f"check step {name} must return None, True, False, a reason, or a list of reasons"
    )


def _closing_checks(steps: tuple[Step, ...]) -> tuple[str, ...]:
    """Names of the checks that end the task: the checks no other kind of step follows."""

    names: list[str] = []
    for step in reversed(steps):
        if not step.check:
            break
        names.append(step.name)
    return tuple(reversed(names))


@rerun
def _forget_passes(store: Store, run_id: str, checks: tuple[str, ...], claimed: _Claimed) -> None:
    """Drop the stored passes of ``checks``, so the next start reads each system again.

    A pass is only true for the moment it was read: the fix for a failed check can break
    what another check saw. A start that a later one overtook and finished drops nothing
    (``fence_done_run``): the passes there now are what the done run stands on. Nor does a
    start that lost the failed check's claim (``Fenced``): the start that took the check over
    read it later, and may have passed it and finished the run.
    """

    with store.transaction() as conn:
        fence_done_run(conn, run_id)
        claimed.require(conn)
        for name in checks:
            conn.execute(
                "DELETE FROM idempotency WHERE key = ? AND status = 'completed'",
                (f"{run_id}:{name}",),
            )


@rerun
def _passed_since(
    store: Store, run_id: str, failed: list[dict[str, Any]], closing: tuple[str, ...]
) -> bool:
    """True when every check in ``failed`` closes the task and every closing check has a pass.

    The worker whose check failed dropped every closing pass and stores none itself, so a
    pass that is there now was read by another worker after the failure. Every closing check
    counts, not only the ones that failed: a check this worker read after the failure stored
    no pass, and a run that reads done with one missing would read it again when started. A
    failed check that does not close the task stopped this worker before the steps after it.
    """

    if not _all_closing(failed, closing):
        return False
    with store.transaction() as conn:
        return _passes_stored(conn, run_id=run_id, closing=closing)


def _all_closing(failed: list[dict[str, Any]], closing: tuple[str, ...]) -> bool:
    return all(check["step"] in closing for check in failed)


def _passes_stored(conn: Conn, *, run_id: str, closing: tuple[str, ...]) -> bool:
    return all(
        conn.execute(
            "SELECT 1 FROM idempotency WHERE key = ? AND status = 'completed'",
            (f"{run_id}:{name}",),
        ).fetchone()
        is not None
        for name in closing
    )


@rerun
def _record_check_failure(
    store: Store, run_id: str, failed: list[dict[str, Any]], claimed: _Claimed
) -> None:
    """Append the newest failure as an event and store every failure so far on the mark.

    One transaction writes both. A start that a later one overtook and finished stores
    neither (``fence_done_run``), nor does one that lost the failed check's claim (``Fenced``).
    """

    latest = failed[-1]
    now = store.clock()
    with store.transaction() as conn:
        fence_done_run(conn, run_id)
        claimed.require(conn)
        EventLog(store).append(
            Event(
                # Two failures on one clock tick must each keep their event.
                event_id=(
                    f"{run_id}:{latest['step']}:check_failed:{now.isoformat()}:{uuid.uuid4().hex}"
                ),
                entity=run_id,
                field="check_failed",
                value=json.dumps(latest),
                effective_at=now,
                recorded_at=now,
                source="check",
            ),
            conn=conn,
        )
        write_failed(
            conn,
            run_id,
            "CheckFailed",
            now.isoformat(),
            step=failed[0]["step"],
            message="; ".join(
                f"{check['step']} failed: " + "; ".join(check["reasons"]) for check in failed
            ),
            reasons=[reason for check in failed for reason in check["reasons"]],
            checks=failed if len(failed) > 1 else None,
        )


def _decided(store: Store, run_id: str, step: Step) -> bool | None:
    """What ``step``'s ``when`` answered, or None when it has not been asked."""

    row = store.fetchone(
        "SELECT result FROM idempotency WHERE key = ?", (when_key(run_id, step.name),)
    )
    answer = row_body(row["result"]) if row is not None else None
    return None if answer is None else bool(answer.get("run"))


def _reached(store: Store, run_id: str, step: Step) -> bool:
    """True when ``step`` finished, or its wait began.

    A step reached before it had a ``when`` is not asked, and a step a done run never reached
    is new work.
    """

    if step.wait or step.approval:
        key = wait_key(run_id, step.name, 0)
        return store.fetchone("SELECT 1 FROM idempotency WHERE key = ?", (key,)) is not None
    return _completed(store, f"{run_id}:{step.name}") is not None


def _reached_on(conn: Conn, run_id: str, step: Step) -> bool:
    """``_reached``, read inside the caller's transaction."""

    key = wait_key(run_id, step.name, 0) if step.wait or step.approval else f"{run_id}:{step.name}"
    row = conn.execute("SELECT status FROM idempotency WHERE key = ?", (key,)).fetchone()
    if row is None:
        return False
    return bool(step.wait or step.approval or row["status"] == "completed")


def _wanted(
    app: RunConfig,
    store: Store,
    traces: TraceLog,
    tries: _Tries,
    run_id: str,
    step: Step,
    when: WhenFn,
    prior: Mapping[str, Stored],
    given: Mapping[str, Any],
    ledger: SpendLedger,
) -> bool:
    """Whether ``step`` runs: what its ``when`` answered the first time the run reached it.

    The answer is stored before the step starts and read back on every later start, so a
    resume cannot decide differently. Two workers that both ask keep the one stored first.
    ``when`` gets copies of ``prior`` and the input, no credential and no tool scope.
    """

    answer = _decided(store, run_id, step)
    if answer is None:
        if _reached(store, run_id, step):
            return True
        try:
            before = json.loads(json.dumps(dict(prior), default=str))
            with _charging(app, store, ledger, run_id, step):
                said = _invoke(when, {}, before, given)
            if not isinstance(said, bool):
                raise TypeError(
                    f"step {step.name} when must return True or False, not {type(said).__name__}"
                )
        except Exception as exc:
            if store.forked():
                # A child os.fork made inside ``when``: the step and its trace are the parent's.
                raise
            _span_ended(
                traces, run_id, when_key(run_id, step.name), step, "error", _error_name(app, exc)
            )
            tries.when_raised(step, _error_detail(app, exc))
            raise
        now = store.clock().isoformat()
        mark = {"kind": "when", "run": said, "step_kind": _kind(step), "at": now}
        if step.tool is not None:
            mark["tool"] = step.tool
        _keep_answer(store, run_id, step, mark, now)
        answer = _decided(store, run_id, step)
        if answer:
            _when_span(traces, run_id, step, "ok")
    if not answer:
        tries.skipped(step, traces)
    return bool(answer)


@rerun
def _keep_answer(store: Store, run_id: str, step: Step, mark: dict[str, Any], now: str) -> None:
    with store.transaction() as conn:
        stored = conn.execute(
            "INSERT OR IGNORE INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, 'control', 'completed', ?, ?)",
            (when_key(run_id, step.name), json.dumps(mark), now),
        ).rowcount
        if stored:
            # A first answer is a decision; one another worker stored first is only read.
            fence_done_run(conn, run_id)


def _when_span(traces: TraceLog, run_id: str, step: Step, status: str) -> None:
    traces.record(
        trace_id=run_id,
        span_id=when_key(run_id, step.name),
        parent_id=f"{run_id}:run",
        kind=_kind(step),
        name=step.tool or step.name,
        status=status,
        detail="when",
    )


def _kind(step: Step) -> str:
    if step.approval:
        return "approval"
    if step.wait:
        return "wait"
    return "model" if step.tool is None else "tool"


def _step(
    app: RunConfig,
    store: Store,
    ledger: SpendLedger,
    traces: TraceLog,
    idem: Idempotency,
    tools: Mapping[str, Tool],
    run_id: str,
    step: Step,
    prior: Mapping[str, Stored],
    tries: _Tries,
    given: Mapping[str, Any],
    *,
    keep: bool = True,
) -> tuple[Stored, bool]:
    """Run or replay one step; ``keep=False`` leaves a check's pass out of the store."""

    charging = functools.partial(_charging, app, store, ledger, run_id, step)
    if step.wait or step.approval:
        behind = _work_behind(app, step)
        return _wait_step(
            store, run_id, step, prior, given, app.task.tenant_id, behind, charging=charging
        )
    key = f"{run_id}:{step.name}"
    # A recorded denial stays denied even if a later allow list would permit the step.
    if step.tool is not None and denial_stored(store, run_id, step.name):
        raise permission_denied(run_id, step)
    # Nothing between this read and the first try can stop the step unless a person must
    # approve the tool first, so the first try's span opens in the read's transaction.
    gated = step.tool is not None and not step.check and bool(tools[step.tool].approval)
    done = _completed(store, key, None if gated else (traces, run_id, step))
    opened = not gated and done is None
    if done is not None:
        if step.tool is None:
            settle_orphan(ledger, run_id, key)
        _span_ended(traces, run_id, f"{key}:replay", step)
        tries.recover(step, key)
        telemetry.event("step.replayed", run_id=run_id, step=step, app=app)
        return done, True

    if step.tool is not None and not step.check:
        # Asked before the first try, outside the retries: a person decides once.
        _tool_approval(
            store, run_id, step, tools[step.tool], prior, given, app.task.tenant_id, charging
        )

    def attempt(
        span_id: str, number: int, found: list[bool], warned: list[str]
    ) -> tuple[Stored, bool]:
        if step.tool is None:
            inp = _step_input(app.task.goal, step, prior, given)
            result = run_model_step(app, ledger, traces, idem, run_id, key, step, inp)
        else:
            require_tool_allowed(app, store, run_id, step)

            def reconciled() -> None:
                found.append(True)
                _span_ended(traces, run_id, f"{key}:reconciled", step)

            result = _tool_step(
                app,
                ledger,
                idem,
                tools[step.tool],
                step,
                prior,
                key,
                reconciled,
                warned=warned,
                check_run=run_id if step.check else None,
                attempt=number,
                given=given,
                keep=keep or not step.check,
                run_id=run_id,
            )
        _span_ended(traces, run_id, span_id, step)
        return result.value, result.replayed

    retry = step.retry
    number = 0
    while True:
        number += 1
        span_id = key if number == 1 else f"{key}:retry"
        cause = tries.cause(step.name, number)
        found: list[bool] = []
        warned: list[str] = []
        tries.begin()
        if number > 1 or not opened:
            _open(traces, run_id, span_id, step)
        try:
            late = bind_late_try(LateTry(run_id, ledger, tries.lost_call(step, key, cause)))
            try:
                with telemetry.start(
                    "step", run_id=run_id, step=step, app=app, attempt=number
                ) as seen:
                    value, replayed = attempt(span_id, number, found, warned)
                    seen.set(replayed=replayed, found=bool(found), value=value)
            finally:
                reset_late_try(late)
        except RunCancelled:
            if not store.forked():
                # A cancelled run is never started again, so no later start would close the
                # try's span: it ends here, as cancelled.
                traces.close(
                    trace_id=run_id, span_id=span_id, status="cancelled", move_parents=False
                )
            raise
        except _HeldCheckFailed as failed:
            if store.forked():
                # A child os.fork made inside the step: the step and the run are the parent's.
                raise
            _span_ended(traces, run_id, span_id, step, "error", "CheckFailed")
            tries.record(step, cause, "check_failed", reasons=list(failed.reasons))
            # Stored under the claim (``_Claimed.require``): a start that lost it raises
            # ``Fenced`` there, since the start that took the check over read it later.
            raise
        except LeaseHeld:
            # Another process holds the step, so this one tried nothing. The step's span is
            # that process's: an error written over it after it finished would read as a
            # failed step.
            raise
        except CallersTransaction as exc:
            # Nothing can be stored on the run's own connection now, and no try could be either.
            if not store.forked():
                with store.lending():
                    beside = TraceLog(store.beside())
                    _span_ended(beside, run_id, span_id, step, "error", _error_name(app, exc))
            raise
        except Exception as exc:
            if store.forked():
                raise
            _span_ended(traces, run_id, span_id, step, "error", _error_name(app, exc))
            tries.record(step, cause, "error", **_error_detail(app, exc))
            if isinstance(exc, _NEVER_RETRIED):
                raise
            done = _completed(store, key)
            if done is not None:
                if step.tool is None:
                    settle_orphan(ledger, run_id, key)
                _span_ended(traces, run_id, f"{key}:replay", step)
                return done, False
            if retry is None or number >= retry.max_attempts or not retry.retries(exc):
                if step.check and not isinstance(exc, KeelError):
                    # A check that could not read the system has not shown the work is done.
                    # The failed try dropped its claim; the failure is stored under a new one,
                    # so it cannot land over a pass another start stored meanwhile.
                    claim = idem.claim(key, timedelta(seconds=app.lease_seconds))
                    if claim.completed:
                        _span_ended(traces, run_id, f"{key}:replay", step)
                        stored: Stored = claim.result
                        return stored, False
                    if not claim.owner:
                        raise Fenced(key) from exc
                    said = f"raised {type(exc).__name__}: {_error_detail(app, exc)['message']}"
                    raise _HeldCheckFailed(
                        CheckFailed(run_id, step.name, [said.rstrip(": ")]),
                        _Claimed(key, claim.token),
                    ) from exc
                raise
            # The check the step loop makes between steps, before the sleep and after it:
            # a cancel, a drain or a stop request starts no further try.
            stop = _boundary_stop(app, run_id)
            if stop is None:
                _sleep_before_retry(retry, number)
                stop = _boundary_stop(app, run_id)
            if stop is not None:
                raise _Stopped(stop) from None
            continue
        if not replayed or tries.billed_late():
            outcome = "reconciled" if found else "done"
            tries.finished(step, key, cause, outcome, warned[0] if warned else None)
        return value, replayed


def _tool_approval(
    store: Store,
    run_id: str,
    step: Step,
    tool: Tool,
    prior: Mapping[str, Stored],
    given: Mapping[str, Any],
    tenant: str,
    charging: _Charging,
) -> None:
    """Return once a person approved this tool step; else leave the run waiting, or denied.

    ``Tool(approval=, approval_when=)``: the request is named ``{approval}.{tool}.{step}`` and
    shows the step's arguments as ``durable_tool(approval=)`` shows a call's
    (``tool_call_asked``), and its decision holds only for what the tool runs with. A tool that
    takes ``prior`` or ``input`` runs on them too, so the hash covers them, and the request
    shows them under ``reads``. When they change (an operator reran an earlier step), the old
    decision does not hold and the call is asked again. Raises
    ``RunSuspended`` until a decision is stored, and ``ApprovalDenied`` for a denial.
    """

    name = tool.approval
    if not name:
        return
    if tool.approval_when is not None:
        with charging():
            needed = _invoke(tool.approval_when, step.args, prior, given)
        if not isinstance(needed, bool):
            raise TypeError(
                f"Tool {tool.name!r} approval_when returned {type(needed).__name__}, not a "
                "bool. Return True for a call that needs the approval, else False."
            )
        if not needed:
            return
    asked = tool_call_asked(
        tool.fn,
        (),
        dict(step.args),
        tool.name,
        injected=_INJECTED,
        secrets=known_secrets(tenant),
        step=step.name,
        reads=_as_stored(_reads(tool.fn, prior, given)),
    )
    ask_approval(store, run_id, step_approval_label(name, tool.name, step.name), asked)


def _bind_live(
    app: RunConfig, store: Store, ledger: SpendLedger, run_id: str, name: str
) -> Token[LiveStep | None]:
    """Charge a ``live_complete`` in the function that runs next to this run, under ``name``.

    Give the token to ``reset_live``.
    """

    step = LiveStep(
        store=app.store,
        run_id=run_id,
        step_name=name,
        spend_cap=math.inf if app.run_cap is None else app.run_cap,
        lease_seconds=app.lease_seconds,
        account_cap=app.operator_cap,
        schema=app.schema,
        policy=app.policy,
        tenant_cap=bound_tenant_cap(),
        db=store,
        ledger=ledger,
        inherit=app.thread_hook,
        fence=fence_for(run_id),
        late_try=current_late_try(),
        tool=True,
        place=paying_place(),
    )
    return bind_live(step, install=live_calls_loaded())


_Charging = Callable[[], AbstractContextManager[None]]


@contextmanager
def _charging(
    app: RunConfig, store: Store, ledger: SpendLedger, run_id: str, step: Step
) -> Iterator[None]:
    """While the step's ``when``, ``until``, ``shows`` or ``approval_when`` runs, a
    ``live_complete`` in it is charged to this run.

    Its name is not one of the model step's own calls, ``{step}:live:{n}``: those replay, and
    the model step would get the answer to another question.
    """

    name = when_key(run_id, step.name).removeprefix(f"{run_id}:")
    live = _bind_live(app, store, ledger, run_id, name)
    try:
        yield
    finally:
        reset_live(live)


def _tool_step(
    app: RunConfig,
    ledger: SpendLedger,
    idem: Idempotency,
    tool: Tool,
    step: Step,
    prior: Mapping[str, Stored],
    key: str,
    reconciled: Callable[[], None],
    *,
    warned: list[str],
    check_run: str | None,
    attempt: int,
    given: Mapping[str, Any],
    keep: bool,
    run_id: str,
) -> OnceResult:
    """Run one tool outside the write transaction, under a committed claim.

    A heartbeat renews the lease every third of its length, so a long call keeps the step. A
    kill leaves the lease (nothing here runs on ``os._exit``): a resume inside it raises
    ``LeaseHeld`` without calling the function, and after expiry the key runs again. An
    exception drops the claim so the step can be tried again, with no rollback of the side
    effect, and a renew that finds the token lost stores nothing. ``tool.reconcile`` runs under
    the claim first (not on check steps); its value replaces the call and ``reconciled`` fires.
    ``keep=False`` drops the claim instead of storing the result, so the next start calls again.

    ``warned`` gets what the stored form lost, in words (``json_form``), once it is stored.

    A ``durable_tool`` the function calls takes this step's store, run,
    tenant, policy and credentials, and is keyed under the step's key (``_inner_run``). A
    ``live_complete`` it calls is charged to this run too (``LiveStep``).
    """

    claim = idem.claim(key, timedelta(seconds=app.lease_seconds))
    if claim.completed:
        return OnceResult(value=claim.result, replayed=True)
    if not claim.owner:
        raise LeaseHeld(key)
    lease = timedelta(seconds=app.lease_seconds)
    interval = app.lease_seconds / 3 if app.lease_seconds > 0 else 0.0
    # Every secret the tenant's runs resolved in this process, not only this call's: a tool
    # may raise with a token it fetched in an earlier step.
    seen = known_secrets(app.task.tenant_id)
    replaced: BaseException | None = None
    scope = tool_credential.set((app.credentials, app.task.tenant_id, system_id(step.system), seen))
    inner = tool_run.set(_inner_run(app, run_id, key))
    live = _bind_live(app, idem.store, ledger, run_id, step.name)
    try:
        with (
            idem.store.lending(),
            renewing(
                lambda: idem.renew_beside(key, claim.token, lease),
                interval,
                name="keel-tool-lease",
                lease=app.lease_seconds,
            ) as lost,
            calling(key, attempt),
        ):

            def still_held() -> None:
                if lost.is_set() or not idem.renew(key, claim.token, lease):
                    raise Fenced(key)

            try:
                value, found, warning = _call_tool(
                    tool, step, (prior, given), seen, check_run, still_held
                )
            except Exception as failed:
                _refuse_left_open(idem, step, failed)
                raise
            _refuse_left_open(idem, step)
    except CheckFailed as failed:
        # The claim stays until the failure is stored (``_HeldCheckFailed``).
        raise _HeldCheckFailed(failed, _Claimed(key, claim.token)) from None
    except BaseException as exc:
        # Scrubbed before the claim is dropped: an error the store raises there carries this
        # one as its context, and a log prints the whole chain.
        replaced = scrub_error(exc, seen, step.name) if seen else exc
        try:
            # In a child os.fork made inside the tool the claim is the parent's.
            if not idem.store.forked():
                with idem.store.lending():
                    _drop_claim(_usable(idem), key, claim.token)
        except Exception as dropped:
            if replaced is exc:
                raise
            raise dropped from None
        if replaced is exc:
            raise
    finally:
        reset_live(live)
        tool_run.reset(inner)
        tool_credential.reset(scope)
    if replaced is not None:
        # Raised outside the handler so the unscrubbed original is not its context.
        raise replaced
    if not keep:
        _drop_claim(idem, key, claim.token)
        return OnceResult(value=value, replayed=False)
    # The tool has run, so only the claim itself says whether another start took the step over. A
    # renewal that failed meanwhile, as behind a busy write lock, is no reason to drop the result.
    if not idem.renew(key, claim.token, lease):
        raise Fenced(key)
    try:
        idem.finish(key, claim.token, value)
    except StaleToken:
        raise Fenced(key) from None
    except BaseException:
        _drop_claim(idem, key, claim.token)
        raise
    if found is not None:
        reconciled()
    if warning is not None:
        warning = store_text(warning, seen, MESSAGE_LIMIT)
        _log.warning("run %s: the result of step %s: %s", run_id, step.name, warning)
        warned.append(warning)
    return OnceResult(value=value, replayed=False)


def _parameters(fn: Callable[..., Any]) -> Mapping[str, inspect.Parameter]:
    """``fn``'s parameters by name. A function with no signature Python can read (some
    built-in and C callables) has none: it is called with its arguments alone."""

    try:
        return signature_of(fn).parameters
    except (TypeError, ValueError):
        return {}


def _inner_run(app: RunConfig, run_id: str, key: str) -> ToolRun | None:
    """The run a ``durable_tool`` called inside this step's function uses, or None.

    Its calls are keyed under ``key``, the step's checkpoint key, and counted from zero on
    every try of the step, so a try after a crash replays the calls the last one stored. None
    for a run given ``connection=``: the tool opens the store by its path, and that
    connection is the only way into this one.
    """

    if app.connection is not None:
        return None
    return ToolRun(
        os.fspath(app.store),
        run_id,
        scope=RunScope(
            app.task.tenant_id.strip(), app.policy, app.credentials, tool_allow=app.tool_allow
        ),
        parent=key,
        schema=app.schema,
    )


def _call_tool(
    tool: Tool,
    step: Step,
    injected: tuple[Mapping[str, Stored], Mapping[str, Any]],
    seen: list[str],
    check_run: str | None,
    still_held: Callable[[], None],
) -> tuple[Stored, object, str | None]:
    """Return the tool's value, what ``reconcile`` found (None for nothing), and what the
    stored form of the value lost (``json_form``).

    ``injected`` is ``(prior, input)``. ``still_held`` raises when the step is no longer this
    start's; it runs after a reconcile that found nothing, before the write. A check's failed
    verdict is raised without it: the transaction that stores the failure checks the claim
    (``_Claimed.require``), so a start that stalled in the check until another took it over
    raises ``Fenced`` there, and a store error cannot stand in for the verdict.
    """

    found = None
    # A check's verdict must come from a fresh read, never from reconcile.
    if tool.reconcile is not None and check_run is None:
        found = scrub_result(_invoke(tool.reconcile, step.args, *injected), seen)
        if found is None:
            # A pause after the read can outlast the lease: another start then reads nothing
            # too and writes, and this one must not write after it.
            still_held()
    raw = found if found is not None else _invoke(tool.fn, step.args, *injected)
    # By value only, tenant secrets and provider keys: a pattern could take real data.
    raw = scrub_result(raw, seen)
    if check_run is not None:
        reasons = [store_text(reason, seen) for reason in _check_reasons(raw, step.name)]
        if reasons:
            raise CheckFailed(check_run, step.name, reasons)
        raw = {"verified": True}
    formed, lost = _stored_form(raw, step.name)
    return formed, found, lost


def _stored_form(raw: object, step: str) -> tuple[Stored, str | None]:
    """The step's output as the store gives it back (``json_form``), so the steps after it read
    the same value in this start as in a later one, and what was lost by that."""

    value = _as_dict(raw)
    try:
        return json_form(value)
    except TypeError as exc:
        # The same call returns it again, so a scheduler must not run the step again.
        raise ToolResultError(
            f"tool step {step} returned a value that cannot be stored: {exc}. "
            "Return JSON: a dict, list, string, number, bool or None."
        ) from exc


def _refuse_left_open(idem: Idempotency, step: Step, failed: Exception | None = None) -> None:
    """Raise when the step's tool ended inside a transaction it began on the connection given to
    the run: nothing can be stored there without storing the tool's rows with it."""

    if idem.store.forked():
        return
    try:
        idem.store.require_free()
    except CallersTransaction:
        raise CallersTransaction(
            f"the tool of step {step.name!r} ran and left a transaction open on the connection "
            "you gave Keel. Keel's own COMMIT would store your rows with it, so the step's "
            "result is not stored, and the next start runs the tool again. End the transaction "
            "inside the tool, or give Keel a connection of its own."
        ) from failed


def _usable(idem: Idempotency) -> Idempotency:
    """``idem``, or the one beside it while the caller's transaction is open on its connection."""

    try:
        idem.store.require_free()
    except CallersTransaction:
        return idem.beside()
    return idem


@rerun
def _drop_claim(idem: Idempotency, key: str, token: str) -> None:
    with idem.store.transaction() as conn:
        conn.execute(
            "DELETE FROM idempotency WHERE key = ? AND token = ? AND status = 'in_progress'",
            (key, token),
        )


def _boundary_stop(app: RunConfig, run_id: str, *, replay: Replay | None = None) -> RunState | None:
    """Return the status to stop with before the next step, or None to go on.

    A drain hands the job on; a cancel does not. ``replay`` is the start's, between steps. A
    start that only replays a done run changes nothing the status is read from, so it stores
    no drain mark. A start that a later start overtook and finished is from here on such a
    replay: it replays the steps the run finished and raises ``Fenced`` before the first
    write of any other (``fence_done_run``). Between two tries of a step (no ``replay``) it
    raises ``Fenced`` at once, since the next try would be new work.
    """

    replaying = replay is not None and replay.done
    cancel, done_by, paused = _boundary_marks(app, run_id)
    bound = fence_for(run_id)
    if not replaying and done_by is not None and bound is not None and done_by > bound[1]:
        # A later start overtook this one and finished the run (``done_by_later_start``).
        if replay is None:
            raise Fenced(f"{run_id}:run")
        replay.done = replaying = True
    if replay is not None:
        replay.stored_done = bool(done_by)
    if cancel:
        return "cancelled"
    if paused and not replaying:
        # ``keel.ops.pause``: stops like a cancel, but the next start after a resume goes on.
        return "interrupted"
    abandoned = abandoned_run.get()
    if abandoned is not None and abandoned.is_set():
        return "interrupted"
    if not stop_requested() and not draining():
        return None
    if draining() and not replaying:
        if grace_expired():
            mark_queued(app.store, run_id, **control_kwargs(app))
        else:
            _hand_off(app.store, run_id, **control_kwargs(app))
    return "interrupted"


def _boundary_marks(app: RunConfig, run_id: str) -> tuple[bool, int | None, bool]:
    """Whether a cancel is stored, and the fence that stored the done outcome, in one read.

    The fence is None for a run with no done outcome, and 0 once it was reopened
    (``stamp_done``). Reads only, without creating the store file: each write after this checks
    the fence again in its own statement or transaction.
    """

    try:
        db = Store(
            app.store,
            migrate="off",
            schema=app.schema,
            policy=app.policy,
        )
    except (FileNotFoundError, SchemaMismatch, OSError):
        return False, None, False
    tenant = app.task.tenant_id.strip()
    with db:
        rows = db.fetchall(
            "SELECT 'cancel' AS mark, 0 AS fence FROM idempotency WHERE key = ? "
            "UNION ALL SELECT 'done' AS mark, fence FROM run_fence WHERE run_id = ? "
            "UNION ALL SELECT 'paused' AS mark, 0 AS fence FROM idempotency WHERE key IN (?, ?)",
            (
                f"{run_id}:cancel",
                done_fence_key(run_id),
                run_pause_key(run_id),
                tenant_pause_key(tenant) if tenant else run_pause_key(run_id),
            ),
        )
    marks = {str(row["mark"]): int(row["fence"]) for row in rows}
    return "cancel" in marks, marks.get("done"), "paused" in marks


def _on_drained(app: RunConfig, run_id: str, drained: Drained) -> None:
    if drained.abandon or grace_expired():
        mark_queued(app.store, run_id, **control_kwargs(app))
        return
    _hand_off(app.store, run_id, **control_kwargs(app))


@rerun
def _hand_off(
    store_path: str,
    run_id: str,
    *,
    schema: str | None = None,
    policy: Policy | None = None,
) -> None:
    """Release the holds this worker owns, leaving the run resumable.

    Holds go only where token and fence both match.
    """

    mark_queued(store_path, run_id, schema=schema, policy=policy)
    with open_store(store_path, schema=schema, policy=policy) as db:
        with db.transaction() as conn:
            for token, fence in held_holds(store_path, run_id):
                conn.execute(
                    "DELETE FROM spend WHERE run_id = ? AND provider = ? AND status = 'reserved' "
                    "AND owner_token = ? AND COALESCE(fence, 0) = ?",
                    (run_id, HOLD_PROVIDER, token, fence),
                )
        forget_holds(store_path, run_id)


@rerun
def _completed(
    store: Store, key: str, first_try: tuple[TraceLog, str, Step] | None = None
) -> Stored | None:
    """The step's stored result, or None when it has none yet.

    ``first_try`` is ``(traces, run_id, step)`` to open the first try's span (keyed ``key``)
    in the same transaction when the step is not done, as ``_open`` would.
    """

    with store.transaction() as conn:
        row = conn.execute(COMPLETED, (key,)).fetchone()
        done: Stored | None = completed_result(row)
        if first_try is not None and done is None:
            traces, run_id, step = first_try
            traces.begin(
                conn,
                trace_id=run_id,
                span_id=key,
                parent_id=f"{run_id}:run",
                kind="model" if step.tool is None else "tool",
                name=step.tool or step.name,
            )
    return done


def run_span(
    traces: TraceLog,
    run_id: str,
    name: str,
    status: str,
    detail: str,
    *,
    conn: Conn | None = None,
) -> None:
    traces.record(
        trace_id=run_id,
        span_id=f"{run_id}:run",
        parent_id="",
        kind="run",
        name=name,
        status=status,
        detail=detail,
        conn=conn,
    )


def _span_ended(
    traces: TraceLog, run_id: str, span_id: str, step: Step, status: str = "ok", detail: str = ""
) -> None:
    traces.record(
        trace_id=run_id,
        span_id=span_id,
        parent_id=f"{run_id}:run",
        kind=_kind(step),
        name=step.tool or step.name,
        status=status,
        detail=detail,
    )


def _open(traces: TraceLog, run_id: str, span_id: str, step: Step) -> None:
    """Open the span of a try before its work, so the span starts when the try did.

    ``_span_ended`` closes it. A span another start already wrote keeps its start.
    """

    traces.open(
        trace_id=run_id,
        span_id=span_id,
        parent_id=f"{run_id}:run",
        kind="model" if step.tool is None else "tool",
        name=step.tool or step.name,
    )


# The parameters ``_invoke`` passes itself, so an approval does not show them as arguments.
# ``prior`` and ``input`` are hashed and shown as what the tool reads (``_reads``).
_INJECTED = ("prior", "input", "idempotency_key")


def _reads(fn: ToolFn, prior: Mapping[str, Stored], given: Mapping[str, Any]) -> dict[str, Any]:
    """What a tool step's function reads besides its arguments: the earlier steps' outputs
    (``prior``) and the run's input (``input``), for each it takes."""

    wanted = _parameters(fn)
    reads: dict[str, Any] = {}
    if "prior" in wanted:
        reads["prior"] = dict(prior)
    if "input" in wanted:
        reads["input"] = dict(given)
    return reads


def _as_stored(reads: dict[str, Any]) -> dict[str, Any]:
    """``reads`` as a later start reads them back from the store: through JSON.

    The start that asks has the earlier outputs as the steps returned them (a tuple, a dict
    with int keys); a later start has them decoded from their stored JSON. Hashed in that one
    form, the request is the same on every start, so its decision holds.
    """

    try:
        decoded: dict[str, Any] = json.loads(json.dumps(reads))
    except (TypeError, ValueError):
        return reads
    return decoded


def _invoke(
    fn: ToolFn, args: Mapping[str, JSON], prior: Mapping[str, Stored], given: Mapping[str, Any]
) -> Any:
    kwargs: dict[str, Any] = dict(args)
    wanted = _parameters(fn)
    if "prior" in wanted:
        # Through JSON, so the first start reads what a resume reads back from the store (a
        # tuple is a list, an int key is text), and a tool that edits it edits its own copy.
        kwargs["prior"] = json.loads(json.dumps(dict(prior), default=str))
    if "input" in wanted:
        # A copy, so a tool that edits its input does not change what the next step gets.
        kwargs["input"] = json.loads(json.dumps(given))
    if "idempotency_key" in wanted and "idempotency_key" not in kwargs and in_tool_step():
        # The step's stable key, as ``current_step_key()`` gives it, for the external call.
        kwargs["idempotency_key"] = current_step_key()
    # An ``async def`` function is awaited under ``async_run`` and refused under ``run()``.
    return awaited(fn(**kwargs), f"function {getattr(fn, '__name__', 'of a step')!r}")


def _as_dict(value: Any) -> Stored:
    if isinstance(value, dict):
        return value
    return {"value": value}


@dataclass
class Replay:
    """Whether this start is only replaying a run that already read ``done``.

    Such a start changes nothing the status is read from: a drain or a store error in it
    leaves the run ``done``. A start whose step list has a step the done run never reached
    is not one: ``open_attempt`` reopens the run for it. ``done`` turns False at the first
    step the run never reached that runs (no ``when``, or one that answers True), and that
    step reopens the run before its first call if another start finished it meanwhile. It
    turns True at a step boundary where a later start has overtaken this one and finished
    the run.
    """

    done: bool = False
    # The stored outcome read done at the last step boundary (``_boundary_marks``). A start that
    # opened before another start finished the run reopens it for a step the run never reached.
    stored_done: bool = False


@dataclass(frozen=True)
class Start:
    """What one start of a run was given: the retry mark it consumed and the run's input."""

    run_id: str
    retried: dict[str, Any] | None
    input: dict[str, Any]
    replay: Replay = field(default_factory=Replay)


# The denial mark already says why a refused step stopped, and after these three another
# process may own the run, so none of them marks it failed.
_NOT_A_FAILURE = (PermissionDenied, LeaseHeld, Fenced, HoldLost)


def _stopped_at(
    app: RunConfig, run_id: str, step: Step, exc: Exception, failed_checks: list[dict[str, Any]]
) -> None:
    """Name the step on the error a run raises, and store why the run stopped.

    The mark keeps the checks that failed before the error.
    """

    exc.add_note(f"Keel: step {step.name!r} of run {run_id!r} raised this error.")
    if isinstance(exc, BudgetExceeded):
        inner_cap(exc, app.run_cap)
    if not isinstance(exc, _NOT_A_FAILURE):
        detail = _error_detail(app, exc)
        refused = exc._stop() if isinstance(exc, BudgetExceeded) else None
        _mark_step_failed(
            app, run_id, step, detail["error"], detail["message"], failed_checks, cap=refused
        )


def _mark_step_failed(
    app: RunConfig,
    run_id: str,
    step: Step,
    error: str,
    message: str,
    failed_checks: list[dict[str, Any]] | None = None,
    *,
    cap: dict[str, Any] | None = None,
) -> None:
    # A start that opened before an older start finished the run holds the newest fence, so no
    # fence refuses it: an error it meets after that outcome, replaying a step the outcome
    # covers, must not mark the done run failed.
    mark_failed(
        app.store,
        run_id,
        error,
        step=step.name,
        message=message,
        checks=failed_checks or None,
        keep_done=True,
        cap=cap,
        **control_kwargs(app),
    )


# Errors another try of the same step cannot fix; a bad check verdict would only repeat.
# A store that stayed away is one too: the tool may have run, and its ``reconcile`` is asked
# by the next start, when the store is back.
_NEVER_RETRIED = (
    BudgetExceeded,
    HoldLost,
    Fenced,
    PermissionDenied,
    CheckVerdictError,
    StoreUnavailable,
    UnknownPrice,
)


ATTEMPT_EVENT = "step_attempt"
# The field a late bill's event takes when its try folds into the event a replaying start
# wrote for it: the row stays, as the writer role cannot delete events, and is no longer a try.
FOLDED_EVENT = "step_attempt_folded"
# When a try began. The event's ``recorded_at`` is when it ended.
STARTED_AT = "started_at"
# The ids of the settled spend rows a try's ``charge_usd`` adds up.
SPEND_ROWS = "spend_rows"
# The outcomes of a try that stored the step's checkpoint.
_FINISHED = ("done", "reconciled")
# The id tail of a late bill's event until its try ends, and the key ``recover`` notes the id
# of a late event it adopted under.
_LATE = "late:"
_ADOPTED = "adopted"
_TRY = ":attempt:"


def _late_event(event_id: str) -> bool:
    """True for the id of a late bill's event whose try has not ended."""

    return event_id.rpartition(_TRY)[2].startswith(_LATE)


def _ended(event_id: str) -> str:
    """``event_id`` without the ``late:`` its tail had."""

    head, sep, tail = event_id.rpartition(_TRY)
    return head + sep + tail.removeprefix(_LATE)


# The outcome recorded for a step its ``when`` passed over: nothing was tried.
_SKIPPED = "skipped"


class _Tries:
    """Append one ``step_attempt`` event per try of a step, with what caused the try.

    The events are the run's history of tries: a span id is reused by a later try, an event is
    not. A model step's try has ``model``, the name the task gave the model it called: a
    ``models=`` key, or a client's model id when the client was passed itself. A try that
    stored a reply an earlier try had already paid for names the model the task named when
    that reply was paid for, since that is the model that wrote it.

    ``charge_usd`` is the sum of the settled spend rows the try charges, and ``spend_rows``
    lists their ids. Each row is charged to one try: the event is written in the transaction
    that reads which rows earlier events already list, under the store's write lock, so two
    tries recorded at once cannot both take a row. A row charged to a step of the task, by
    its key, goes to a try of that step; that includes rows a worker settled and then died
    before it recorded its try, and a stalled worker's late bill. Until such a try is recorded
    ``run_report`` shows the row on an ``unrecorded`` try, which is where a run cancelled first
    keeps it: no start replays a cancelled run's steps. Any other row, such as a durable
    tool's, goes to the first try recorded after it settled. A reservation still held when the
    try ends is not a charge: the next start settles it or replaces it, and the try recorded
    after that charges it.

    A start that a later start overtook and finished still records its tries: a try that lost
    its step to that start can owe a late bill, and the run's tries add up to its spend.

    A late bill, for a call that returned after its step was taken over, is inserted in the
    transaction that writes its try's ``error`` event (``lost_call``): the step can be finished
    by the start that took it over, so no later try of it may come to list the bill. How the
    try then ends, raised, failed its check or finished, is written into that event, not a
    second one, also when threads the step started bill late at the same moment.

    A step's checkpoint and the event for the try that wrote it are two commits. A worker that
    dies between them leaves a finished step with no try, so ``recover`` writes the missing
    event when the step is next replayed, with ``recovered: true``. It reads the step's events
    again in the transaction that writes, so a try the other worker recorded meanwhile is not
    written twice, and a late-billed try that has not ended is adopted rather than doubled.
    ``retry_started`` events say which steps a ``retry_from`` sent back, so a try owed after
    one keeps that cause.
    """

    def __init__(self, app: RunConfig, store: Store, ledger: SpendLedger, run_id: str) -> None:
        self._app = app
        self._store = store
        self._ledger = ledger
        self._run_id = run_id
        self._tried: set[str] = set()
        # Steps whose stored checkpoint has its try recorded.
        self._settled: set[str] = set()
        # Steps a retry_from sent back and that have not been tried since, with the cause.
        self._owed: dict[str, dict[str, Any]] = {}
        # Per step: how often a retry sent it back.
        self._round: dict[str, int] = {}
        self._head = f"{run_id}:"
        self._steps = frozenset(step.name for step in app.task.steps)
        # The names a spend row can go to. Those an older step list used join on the first
        # write, since a row of an old step ``draft#1`` must not read as ``draft``'s.
        self._names: frozenset[str] | None = None
        rows = store.fetchall(
            "SELECT field, value FROM events WHERE entity = ? AND field IN (?, ?) ORDER BY seq",
            (run_id, ATTEMPT_EVENT, RETRY_STARTED),
        )
        for row in rows:
            body = json.loads(row["value"])
            if row["field"] == ATTEMPT_EVENT:
                self._note(body["step"], body.get("outcome"))
                continue
            cause = {"cause": "retry_from", "by": body.get("by"), "from": body.get("step")}
            self.sent_back(body.get("steps") or (), cause)
        # The step keys of the rows settled before the current try began.
        self._paid: frozenset[str] = frozenset()
        # When the current try began, as ISO text: each try's event says when it started as
        # well as when it was recorded, so a try's duration is measured, not guessed.
        self._began: str | None = None
        # The id of the current try's error event once it was written with a late bill.
        self._lost: str | None = None
        # The step can share its try with threads it starts: two late bills at once must not
        # each find no event and write one.
        self._lost_lock = threading.Lock()

    def sent_back(self, names: Iterable[str], cause: dict[str, Any]) -> None:
        """Note that an event sent ``names`` back: each now owes a try with ``cause``."""

        for name in names:
            self._owed[name] = cause
            self._settled.discard(name)
            self._round[name] = self._round.get(name, 0) + 1

    def _note(self, step: str, outcome: Any) -> None:
        self._tried.add(step)
        self._owed.pop(step, None)
        if outcome in _FINISHED or outcome == _SKIPPED:
            self._settled.add(step)

    def begin(self) -> None:
        self._paid = self._settled_keys()
        self._began = self._store.clock().isoformat()
        with self._lost_lock:
            self._lost = None

    def _start(self) -> dict[str, Any]:
        """``{"started_at": ...}`` for the current try, or nothing before the first."""

        return {} if self._began is None else {STARTED_AT: self._began}

    def _settled_keys(self) -> frozenset[str]:
        return frozenset(
            row.step_key
            for row in self._ledger.rows(self._run_id)
            if row.status == "settled" and row.step_key
        )

    def _model(self, step: Step, key: str | None, paid: frozenset[str]) -> str | None:
        """The name a try of ``step`` gives its model, or None for a step that calls no model.

        ``paid`` holds the step keys settled before the try: a reply one of them paid for was
        written by the model the task named then, whatever it names for the step now. The
        step's own row under ``key`` was reserved with that name; a client's calls are billed
        under ``{key}:live:...`` with its provider id, which is not the name.
        """

        if step.tool is not None or step.wait or step.approval:
            return None
        name = self._app.model_for(step).name
        if key is not None and any(_charged_to(row_key, key) for row_key in paid):
            reserved = [row for row in self._ledger.rows(self._run_id) if row.step_key == key]
            name = reserved[-1].model if reserved else name
        return store_text(name, known_secrets(self._app.task.tenant_id), MESSAGE_LIMIT)

    def cause(self, step: str, number: int) -> dict[str, Any]:
        if number > 1:
            return {"cause": "retry"}
        if step in self._owed:
            return dict(self._owed[step])
        return {"cause": "run_again" if step in self._tried else "first"}

    def record(self, step: Step, cause: dict[str, Any], outcome: str, **detail: Any) -> None:
        if self._store.forked():
            # A child os.fork made inside the step: the run's history is the parent's.
            return
        with self._lost_lock:
            if self._lost is not None:
                # The try's event was written with its late bill; it now says how the try ended.
                self._lost = self._amend(step, self._lost, None, outcome, detail)
                return
            model = self._model(step, None, frozenset())
            self._append(step, cause, outcome, {**self._start(), **detail}, model)

    def billed_late(self) -> bool:
        """True once a late bill wrote the current try's event."""

        return self._lost is not None

    def lost_call(self, step: Step, key: str, cause: dict[str, Any]) -> RecordLate:
        """Return the writer of a late bill in the current try of ``step``, keyed ``key``.

        The event says ``Fenced``, what the step raises after a late bill, until ``record`` or
        ``finished`` writes how the try ended, and the bill's row is among those it lists. A
        second late bill in the same try, such as a client's call and then the step's own, is
        added to it.
        """

        def record(bill: LateBill) -> None:
            with self._lost_lock:
                if self._lost is not None:
                    self._lost = self._amend(step, self._lost, bill, None, {})
                    return
                detail = {**self._start(), **_error_detail(self._app, Fenced(key))}
                model = self._model(step, None, frozenset())
                self._lost = self._append(step, cause, "error", detail, model, late=bill)

        return record

    @rerun
    def _amend(
        self,
        step: Step,
        event_id: str,
        bill: LateBill | None,
        outcome: str | None,
        detail: dict[str, Any],
        *,
        key: str | None = None,
    ) -> str:
        """Insert ``bill``, if any, and add it to the try's event with any other row the try
        may take, and return the event's id. A given ``outcome`` and ``detail`` replace what
        the event said of how the try ended; the rows it lists stay.

        The event of a late bill has a ``late:`` id until the try ends. A finished try takes
        the id ``_append`` gives one, so a start that replays the step meanwhile writes no
        second event for it; any other end drops the ``late:``. A start that replayed the
        step after its checkpoint was stored may have adopted the event (``recover``) and
        renamed it: it is found by the id it had, and a try that then ends in an error keeps
        the ``done`` the checkpoint gave it. One that replayed it before the bill wrote its own
        ``recovered`` event for this try under the finished id: a finished try folds the bill's
        event into that one, which then lists both events' rows, and the bill's event becomes
        a ``FOLDED_EVENT`` row that names the event it folded into and lists no rows.
        """

        tail = self._finished_tail(step, key) if outcome in _FINISHED else None
        with self._store.transaction() as conn:
            if bill is not None:
                bill.insert(conn)
            taken = self._charges(conn, step)
            row = conn.execute("SELECT value FROM events WHERE event_id = ?", (event_id,))
            stored = row.fetchone()
            if stored is None:
                current, body = self._adopted(conn, step, event_id)
                renamed = current
                if outcome in _FINISHED:
                    body.pop("recovered", None)
                    body["outcome"] = outcome
                    body.update(detail)
            else:
                current = renamed = event_id
                body = json.loads(stored["value"])
                if outcome is not None:
                    for name in ("error", "message", "provider_error"):
                        body.pop(name, None)
                    body["outcome"] = outcome
                    if _late_event(event_id):
                        free = self._free_id(conn, step, tail)
                        renamed = free or _ended(event_id)
                        # ``tail`` is set for a finished try only.
                        stand_in = self._stand_in(conn, step, tail) if tail and not free else None
                        if stand_in is not None:
                            # A start replayed the step after this try stored its checkpoint
                            # and before the bill, and recorded this try for it. The bill's
                            # event folds into that one: one checkpoint, one finished try.
                            conn.execute(
                                "UPDATE events SET field = ?, value = ? WHERE event_id = ?",
                                (
                                    FOLDED_EVENT,
                                    json.dumps({"step": step.name, "folded_into": stand_in[0]}),
                                    event_id,
                                ),
                            )
                            current = renamed = stand_in[0]
                            body[SPEND_ROWS] = [*stand_in[1][SPEND_ROWS], *body[SPEND_ROWS]]
                            body["charge_usd"] = round(
                                stand_in[1]["charge_usd"] + body["charge_usd"], 8
                            )
                body.update(detail)
            body[SPEND_ROWS] = [*body[SPEND_ROWS], *(row_id for row_id, _cost in taken)]
            body["charge_usd"] = round(body["charge_usd"] + sum(c for _id, c in taken), 8)
            conn.execute(
                "UPDATE events SET event_id = ?, value = ? WHERE event_id = ?",
                (renamed, json.dumps(body, default=str), current),
            )
        if outcome is not None:
            self._note(step.name, body["outcome"])
        return renamed

    def _finished_tail(self, step: Step, key: str | None) -> str | None:
        """The id tail of the one event a finished try of ``step`` has, or None for a check
        whose pass is no longer stored.

        Read outside a transaction: ``_stored_pass`` reads the store on its own.
        """

        if not step.check:
            return f"finished:{self._round.get(step.name, 0)}"
        # A check's pass can be dropped and read again with no retry between, so its event is
        # named after the stored pass and not after the round.
        stored = self._stored_pass(key)
        return f"passed:{stored}" if stored else None

    def _free_id(self, conn: Conn, step: Step, tail: str | None) -> str | None:
        """The event id ``tail`` names for ``step``, or None when no tail is given or another
        event already has the id."""

        if tail is None:
            return None
        event_id = f"{self._run_id}:{step.name}:attempt:{tail}"
        taken = conn.execute("SELECT 1 FROM events WHERE event_id = ?", (event_id,)).fetchone()
        return None if taken else event_id

    def _stand_in(self, conn: Conn, step: Step, tail: str) -> tuple[str, dict[str, Any]] | None:
        """The id and body of the event ``recover`` wrote under ``tail`` for a try it found
        missing, or None when that id is free or names a try its own worker recorded."""

        event_id = f"{self._run_id}:{step.name}:attempt:{tail}"
        row = conn.execute("SELECT value FROM events WHERE event_id = ?", (event_id,)).fetchone()
        if row is None:
            return None
        body = json.loads(row["value"])
        if not body.get("recovered") or _ADOPTED in body:
            return None
        return event_id, body

    def _adopted(self, conn: Conn, step: Step, event_id: str) -> tuple[str, dict[str, Any]]:
        """The id and body of the event ``recover`` made of the late event ``event_id``."""

        for row in conn.execute(
            "SELECT event_id, value FROM events WHERE entity = ? AND field = ? ORDER BY seq",
            (self._run_id, ATTEMPT_EVENT),
        ).fetchall():
            body = json.loads(row["value"])
            if body.get("step") == step.name and body.get(_ADOPTED) == event_id:
                return str(row["event_id"]), body
        # This try committed the event before it came back here, and events are not deleted.
        raise AssertionError(f"event {event_id} is gone. This is a bug in Keel; please report it.")

    def when_raised(self, step: Step, detail: dict[str, Any]) -> None:
        """Record that ``step``'s ``when`` raised; nothing of the step itself was tried."""

        cause = self.cause(step.name, 1)
        self._append(step, cause, "error", {**detail, "in": "when"}, None, charges=False)

    def skipped(self, step: Step, traces: TraceLog) -> None:
        """Record once per answer that ``step``'s ``when`` passed it over, with no charge.

        Called on every start that passes the step over, so a worker that died after it
        stored the answer and before it wrote this leaves the next one to write it.
        """

        if step.name in self._settled:
            return
        _when_span(traces, self._run_id, step, _SKIPPED)
        self._append(step, self.cause(step.name, 1), _SKIPPED, {}, None, charges=False)

    def finished(
        self,
        step: Step,
        key: str,
        cause: dict[str, Any],
        outcome: str,
        warning: str | None = None,
    ) -> None:
        """Record the try that stored ``step``'s checkpoint under ``key``, or that read it
        after a late bill. ``warning`` is what the stored result lost."""

        said = {} if warning is None else {"warning": warning}
        model = self._model(step, key, self._paid)
        with self._lost_lock:
            if self._lost is not None:
                detail = said if model is None else {**said, "model": model}
                self._lost = self._amend(step, self._lost, None, outcome, detail, key=key)
                return
            self._append(step, cause, outcome, {**self._start(), **said}, model, key=key)

    @rerun
    def recover(self, step: Step, key: str) -> None:
        """Record the try that wrote ``step``'s checkpoint if the worker died before it could.

        The events this start read when it began can be out of date: the worker that stored
        the checkpoint may have recorded its try since, or be about to. So they are read again
        in the transaction that writes. A finished try since the step was last sent back means
        there is nothing to write. A try that billed late and has not ended yet (its event's
        id is ``late:``) is the one the checkpoint finished: its event is adopted, marked
        ``done`` and ``recovered`` and given the finished id, so the worker that owns it, if
        it is still running, amends that event and does not write a second.
        """

        if step.name in self._settled:
            return
        model = self._model(step, key, self._settled_keys())
        cause = self.cause(step.name, 1)
        tail = self._finished_tail(step, key)
        detail = {"recovered": True}
        with self._store.transaction() as conn:
            pending: tuple[str, dict[str, Any]] | None = None
            for event_id, body in self._this_round(conn, step):
                if body.get("outcome") in _FINISHED:
                    self._note(step.name, body["outcome"])
                    return
                if _late_event(event_id):
                    pending = (event_id, body)
            taken = self._charges(conn, step)
            if pending is None:
                self._insert(conn, step, cause, "done", detail, model, tail, taken)
            else:
                late_id, body = pending
                for name in ("error", "message", "provider_error"):
                    body.pop(name, None)
                body.update(
                    {
                        **({} if model is None else {"model": model}),
                        "outcome": "done",
                        **detail,
                        _ADOPTED: late_id,
                    }
                )
                body[SPEND_ROWS] = [*body[SPEND_ROWS], *(row_id for row_id, _cost in taken)]
                body["charge_usd"] = round(body["charge_usd"] + sum(c for _id, c in taken), 8)
                renamed = self._free_id(conn, step, tail) or _ended(late_id)
                conn.execute(
                    "UPDATE events SET event_id = ?, value = ? WHERE event_id = ?",
                    (renamed, json.dumps(body, default=str), late_id),
                )
        self._note(step.name, "done")

    def _this_round(self, conn: Conn, step: Step) -> list[tuple[str, dict[str, Any]]]:
        """``step``'s try events since a ``retry_from`` last sent it back, oldest first."""

        found: list[tuple[str, dict[str, Any]]] = []
        for row in conn.execute(
            "SELECT event_id, field, value FROM events WHERE entity = ? AND field IN (?, ?) "
            "ORDER BY seq",
            (self._run_id, ATTEMPT_EVENT, RETRY_STARTED),
        ).fetchall():
            body = json.loads(row["value"])
            if row["field"] == RETRY_STARTED:
                if step.name in (body.get("steps") or ()):
                    found = []
            elif body.get("step") == step.name:
                found.append((str(row["event_id"]), body))
        return found

    def _stored_pass(self, key: str | None) -> str | None:
        """The token of the checkpoint stored under ``key``; each stored pass has its own."""

        if key is None:
            return None
        row = self._store.fetchone(
            "SELECT token FROM idempotency WHERE key = ? AND status = 'completed'", (key,)
        )
        return None if row is None else str(row["token"])

    def _owner(self, names: frozenset[str], row_key: str) -> str | None:
        """The step a spend row under ``row_key`` is charged to, or None for no step.

        A step's rows are keyed ``{key}``, ``{key}:...`` (a client's calls inside it) or
        ``{key}#...`` (a charge a retry sent back, a late bill); ``spend_owner`` picks the
        longest of ``names`` that fits.
        """

        if not row_key.startswith(self._head):
            return None
        owner = spend_owner(row_key[len(self._head) :], names)
        return owner if owner in names else None

    def _known(self, conn: Conn) -> frozenset[str]:
        if self._names is None:
            self._names = step_names(conn, self._run_id, sorted(self._steps))
        return self._names

    def _charges(self, conn: Conn, step: Step) -> list[tuple[int, float]]:
        """The settled rows, as ``(id, cost)``, that no recorded try charges and a try of
        ``step`` may: the step's own and those charged to no step.

        Read inside the transaction that writes the try, so no other try takes them meanwhile.
        """

        rows = conn.execute(
            "SELECT id, step_key, cost_usd, at FROM spend "
            "WHERE run_id = ? AND status = 'settled' AND provider <> ? ORDER BY id",
            (self._run_id, HOLD_PROVIDER),
        ).fetchall()
        taken: set[int] = set()
        for row in conn.execute(
            "SELECT value FROM events WHERE entity = ? AND field = ?",
            (self._run_id, ATTEMPT_EVENT),
        ).fetchall():
            tried = row_body(row["value"]) or {}
            taken.update(int(row_id) for row_id in tried.get(SPEND_ROWS) or ())
        names = self._known(conn)
        mine = (None, step.name)
        return [
            (int(row["id"]), float(row["cost_usd"]))
            for row in rows
            if int(row["id"]) not in taken and self._owner(names, row["step_key"] or "") in mine
        ]

    @rerun
    def _append(
        self,
        step: Step,
        cause: dict[str, Any],
        outcome: str,
        detail: dict[str, Any],
        model: str | None,
        *,
        key: str | None = None,
        charges: bool = True,
        late: LateBill | None = None,
    ) -> str:
        """Write the try's event, charged with the rows it takes, unless ``charges`` is False,
        and return its id.

        ``late`` is inserted first, in the same transaction, so the event lists it.
        """

        tail: str | None = None
        if outcome == _SKIPPED:
            # One answer, one event, whichever workers pass the step over.
            tail = f"skipped:{self._round.get(step.name, 0)}"
        elif outcome in _FINISHED:
            # One checkpoint, one event: the worker that finished the step and another that
            # replays it before the first has recorded the try write the same id.
            tail = self._finished_tail(step, key)
        elif late is not None:
            # Until the try ends, its event says ``Fenced``; ``recover`` reads the marker.
            tail = f"{_LATE}{uuid.uuid4().hex}"
        with self._store.transaction() as conn:
            if late is not None:
                late.insert(conn)
            taken = self._charges(conn, step) if charges else []
            event_id = self._insert(conn, step, cause, outcome, detail, model, tail, taken)
        self._note(step.name, outcome)
        return event_id

    def _insert(
        self,
        conn: Conn,
        step: Step,
        cause: dict[str, Any],
        outcome: str,
        detail: dict[str, Any],
        model: str | None,
        tail: str | None,
        taken: list[tuple[int, float]],
    ) -> str:
        """Insert a try's event charged with ``taken``, named by ``tail`` or a new id, and
        return its id.

        The time is read here, with the write lock held, so events in insertion order are in
        time order too: two workers that record a try at once each read the clock after the
        other's insert, not before it.
        """

        now = self._store.clock()

        body = {
            "step": step.name,
            "kind": _kind(step),
            **({} if model is None else {"model": model}),
            **cause,
            "outcome": outcome,
            "charge_usd": round(sum(cost for _id, cost in taken), 8),
            SPEND_ROWS: [row_id for row_id, _cost in taken],
            **detail,
        }
        event_id = f"{self._run_id}:{step.name}:attempt:{tail or uuid.uuid4().hex}"
        # A second event for the same checkpoint is ignored, and the rows it listed with it.
        EventLog(self._store).append(
            Event(
                event_id=event_id,
                entity=self._run_id,
                field=ATTEMPT_EVENT,
                value=json.dumps(body, default=str),
                effective_at=now,
                recorded_at=now,
                source="run",
            ),
            conn=conn,
        )
        return event_id


def _charged_to(row_key: str, key: str) -> bool:
    """True when a spend row under ``row_key`` paid for a reply of the step whose key is ``key``.

    A client bills each call it makes inside the step under ``{key}:live:...``. A key with a
    ``#`` tail paid for no reply this step returns: a retry renames a charge it sent back to
    ``...#retried-{id}``, and a provider's bill for a failed call is ``...#billed``.
    """

    return row_key == key or (row_key.startswith(f"{key}:live:") and "#" not in row_key)


def _error_detail(app: RunConfig, exc: BaseException) -> dict[str, Any]:
    """The error's type and its message as stored: as the step raised it, less exact known
    secrets (``store_text``), cut to ``MESSAGE_LIMIT``. Every way out masks it for display.

    A provider's bill for a failed call that passed a cap adds ``provider_error``, the
    provider's own error, stored the same way, since the cap's message names neither its
    text nor what went wrong.
    """

    text = exc._reason() if isinstance(exc, BudgetExceeded) else str(exc)
    message = store_text(text, known_secrets(app.task.tenant_id), MESSAGE_LIMIT)
    detail: dict[str, Any] = {"error": _error_name(app, exc), "message": message[:MESSAGE_LIMIT]}
    if isinstance(exc, BudgetExceeded) and exc.provider_error is not None:
        said = store_text(str(exc.provider_error), known_secrets(app.task.tenant_id), MESSAGE_LIMIT)
        detail["provider_error"] = {
            "error": _error_name(app, exc.provider_error),
            "message": said[:MESSAGE_LIMIT],
        }
    return detail


def _error_name(app: RunConfig, exc: BaseException) -> str:
    """The error's class name as stored: a class can be named after a secret."""

    return str(scrub_result(type(exc).__name__, known_secrets(app.task.tenant_id)))


def _sleep_before_retry(retry: Retry, failed: int) -> None:
    retry_clock(retry).sleep(retry.delay_for(failed))
