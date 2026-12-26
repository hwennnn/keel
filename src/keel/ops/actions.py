"""Operator actions that change a run, each recorded with who and when.

``retry_from`` drops the step's checkpoint, wait, signal, attempt, and denial rows and the
run's failed and done marks, then stores ``{run}:retry_from``. A settled charge is renamed, so
the step is called again and both calls count. Rows are matched by exact key shape
(``keel.runtime.keys``), so step ``a`` never takes step ``abc``'s rows.

An approval is asked again when work behind it will run, and only then. Each step a retry
runs again loses the approval of its own tool call (``Tool(approval=)``) with that approval's
decision. An approval step (``Step(approval=True)``) from the earliest step the retry runs
again on is run again when a step after it will run: one the retry runs again, or one that
never finished. Checks only read and later approvals only ask, so neither counts. When every
step after it is finished and kept, the approval keeps its decision, and an
``approval_kept`` event says which steps ran again before it (``_asked``).

The rows a retry drops are the only record of a wrapped loop's failed call, so the retry's
``operator_action`` event keeps what the run was: ``was`` is ``{status, step, error,
message, at}``, the step that stopped the run, the error it gave and when.

``cancel_run`` stores ``{run}:cancel``. Every action here, ``approve`` and ``deny`` appends one
``operator_action`` event in the transaction that makes the change. ``by`` is the name the
operator gave; the HTTP token says the caller may act, not who they are.
"""

from __future__ import annotations

import json
import os
import shlex
import uuid
from collections.abc import Collection, Iterable, Mapping
from typing import Any, Final, Literal, TypedDict

from keel._checks import require_text
from keel.errors import CancelRefused, RetryRefused
from keel.ops.asked_calls import storable
from keel.ops.loop_calls import LoopCalls, approvals_asked_by, calls_after, loop_calls
from keel.runtime.control import (
    ConnReader,
    failed_view,
    operator_status,
    reopen_run,
    run_finished,
    run_known,
    stored_task,
    view_run,
    write_cancel,
)
from keel.runtime.keys import (
    QUEUED_HEAD,
    body,
    check_run_id,
    is_tool_call,
    wait_key,
    wait_name,
    when_key,
)
from keel.runtime.loop_tries import loop_tries
from keel.runtime.task_steps import step_rows
from keel.store.db import Store, open_made
from keel.store.dialect import KEY_STARTS, existing_store, prefix_range
from keel.store.events import Event, EventLog
from keel.store.patience import rerun
from keel.store.types import Conn

RETRY_MARK: Final = "retry_from"


class RetryMark(TypedDict):
    """The stored request to run again from ``step``; ``only`` is None for every later step."""

    kind: Literal["retry_from"]
    step: str
    by: str
    at: str
    note: str | None
    only: list[str] | None


class Cancel(TypedDict):
    """A stored cancel request: who asked, when (ISO 8601, the store clock), and why."""

    by: str
    at: str
    note: str | None


@rerun
def cancel_run(
    store: str | os.PathLike[str],
    run_id: str,
    *,
    by: str,
    note: str | None = None,
    allow_unknown: bool = False,
    schema: str | None = None,
) -> Cancel:
    """Record a cancel request and return the stored one; a second call keeps the first.

    Any run that is not ``done`` takes it and then reads ``cancelled``: a ``failed`` or
    ``denied`` run too, so a run a scheduler would start again can be stopped between
    attempts. A running step is not interrupted: the run stops before its next model call,
    tool call or wait. Each call appends an ``operator_action`` event, a repeat included.

    A run ``keel serve --queue`` holds and has not started is taken off the queue in the same
    transaction, so no worker starts it.

    Raises ``CancelRefused`` for a ``done`` run, or for a run the store has no evidence of
    unless ``allow_unknown``. A run with a pending wait is not done, even if it finished every
    step or an older process wrote ``{run}:done``. A run is done from the moment its outcome
    is stored, so a cancel that arrives while the worker is still returning, or while a later
    start replays the finished run, is refused too. A later start whose step list has a step
    the run never ran, such as one a new deploy adds, reopens the run when it opens, and a
    cancel is then taken.
    """

    run = check_run_id(run_id)
    who = require_text(by, "by")
    if note is not None and not isinstance(note, str):
        raise ValueError("note must be text")
    with open_existing(store, schema) as db, db.transaction() as conn:
        # The status word, not the done mark: run() records done with its run span. The
        # worker that wrote the span still holds the run open for a moment and reads running.
        # A retry_from waiting for its start has reopened the run, which reads queued.
        word = view_run(db, run, conn=conn).status
        # A finished run that reads waiting is held open by a request nothing will answer,
        # such as one an earlier Keel asked under another name. A cancel is what ends it.
        if word == "done" or (word not in ("queued", "waiting") and _recorded_done(conn, run)):
            raise CancelRefused(run)
        if not allow_unknown and not run_known(ConnReader(conn), run):
            raise CancelRefused(run, f"run {run} is not in this store. It was not cancelled.")
        stored = store_cancel(db, conn, run, who, note)
        conn.execute("DELETE FROM idempotency WHERE key = ?", (QUEUED_HEAD + run,))
    return {"by": stored.get("by") or who, "at": stored.get("at") or "", "note": stored.get("note")}


def store_cancel(db: Store, conn: Conn, run: str, by: str, note: str | None) -> dict[str, Any]:
    """Store a cancel inside the caller's transaction: the one path every cancel takes.

    ``cancel_run``, ``keel runs cancel``, ``POST /runs/<id>/cancel`` and the dashboard's
    Cancel button all end here. It keeps the first cancel and appends an ``operator_action``
    event.
    """

    stored = write_cancel(conn, run, by, note, db.clock().isoformat())
    append_action(db, run, "cancel", by, note, None, conn=conn)
    return stored


def retry_from(
    store: str | os.PathLike[str],
    run_id: str,
    step: str,
    *,
    by: str,
    note: str | None = None,
    only: Iterable[str] | None = None,
    schema: str | None = None,
) -> RetryMark:
    """Mark a stopped run to run again from ``step`` and return the stored mark.

    The run reads ``queued`` until started again; ``run()`` then reruns ``step`` and every
    later step, tool bodies included, so give a tool step a ``reconcile`` when the external
    system cannot dedupe.

    ``only`` narrows that: ``step`` and the steps ``only`` names run again, every check
    after the earliest of them runs again, and the other steps keep their checkpoints.
    ``only=()`` reruns ``step`` and those checks. An approval step after the earliest of them
    is asked again when a step after it will run: one this retry runs again, or one that
    never finished. When it was approved and every step after it is finished and kept, it
    keeps its decision, also when what it shows changed, and an ``approval_kept`` event
    records that the decision was made before the steps ahead of it ran again. One the
    retry names that was denied, timed out or never decided is asked. A tool step that runs
    again asks for its approval again (``Tool(approval=)``): the earlier decision was for
    what the tool ran with then. A kept step is not rerun even when it used the output of a rerun
    one, so name every step whose output must change. A step that stopped the run with a
    stored decision (a denied approval, a refused tool step, a wait that timed out) keeps that
    decision unless it is rerun, so ``only`` must name it.

    In a wrapped loop (``wrap_openai``, ``wrap_messages``, ``wrap``, an agent SDK adapter)
    ``step`` is a model turn or a ``durable_tool`` call. It is made again as a new call, and what
    the first one cost still counts toward every cap. The other calls keep their results, but a
    new reply replaces what every later call was made from. So a model turn that has later calls
    is refused until ``only`` names them all: their turns are then sent and paid again, and their
    tools run again and ask for their approval again. A tool call counts as made when it left any
    trace, also when its process was killed, and when a stored reply asked for it: it may have
    acted. One call cannot be named, as nothing says it was made: one that stored nothing and
    that no stored reply asks for, such as a ``retry=True`` tool the loop chose itself and that
    raised.

    The ``operator_action`` event this appends keeps why the run had stopped, as ``was``:
    ``{status, step, error, message, at}``. The rows that said so are dropped here, so the event
    is where the report, the dashboard and ``keel runs report`` read the earlier failure.

    Raises ``RetryRefused`` when the run is not stopped, has no such step, ``only`` leaves
    out the step whose denial or timeout stopped it, or ``only`` names an approval step that
    stands approved while keeping every finished step after it: a no could then stop nothing.
    Also when a call of a wrapped run is still in flight, when calls came after a model turn and
    ``only`` does not name them (the error's ``only`` does), and when a model call to make again
    was charged in a second database (``Policy.ledger``), where a retry cannot free it, or is
    a turn of a wrapped loop that shares its run id with a ``run()``.
    """

    return ask_retry(store, run_id, step, by=by, note=note, only=only, schema=schema)


def ask_retry(
    store: str | os.PathLike[str],
    run_id: str,
    step: str,
    *,
    by: str,
    note: str | None = None,
    only: Iterable[str] | None = None,
    schema: str | None = None,
    where: str = "",
) -> RetryMark:
    """``retry_from``. ``where`` is the shell-quoted ``--store`` and ``--schema`` of the command
    that asks, for the command a refusal prints."""

    run = check_run_id(run_id)
    name = storable(require_text(step, "step"))
    who = require_text(by, "by")
    if note is not None and not isinstance(note, str):
        raise ValueError("note must be text")
    if isinstance(only, str):
        raise TypeError("only must be a list of step names, not one string")
    others = None
    if only is not None:
        others = sorted({storable(require_text(one, "only")) for one in only} - {name})
    return _mark_retry(store, schema, run, name, others, who, note, where)


@rerun
def _mark_retry(
    store: str | os.PathLike[str],
    schema: str | None,
    run: str,
    name: str,
    others: list[str] | None,
    who: str,
    note: str | None,
    where: str,
) -> RetryMark:
    """``retry_from``'s one transaction, its arguments checked."""

    with open_existing(store, schema) as db, db.transaction() as conn:
        word = operator_status(db, run, conn=conn)
        # A stopped run: its last attempt is over, or a person denied it.
        if word != "denied" and not run_finished(db, run, conn=conn):
            raise RetryRefused(f"run {run} is {word or 'not in this store'}; it is not retried")
        named = {name, *(others or ())}
        # No step list: a wrapped loop, or tools with no ``run()``. No start reads what to drop.
        listed = stored_task(ConnReader(conn), run)["steps"]
        loop = not listed
        calls = loop_calls(conn, run) if loop else LoopCalls()
        for wanted in (name, *(others or ())):
            if wanted not in calls.all() and not _step_seen(conn, run, wanted):
                raise RetryRefused(f"run {run} has no step {wanted}")
        turns = _model_replies(conn, run)
        if not loop:
            _refuse_a_loops_turn(run, named & set(turns) - set(listed))
        if others is not None:
            asked = set(approvals_asked_by(_waits(conn, run), run, named).values())
            for stopped, why in _stored_stops(conn, run):
                if stopped not in named | asked:
                    raise RetryRefused(
                        f"run {run} stopped at step {stopped}, which {why}. only= would keep "
                        f"that outcome and the run would stop there again. Name {stopped} in "
                        "the retry, or omit only= to run every later step again."
                    )
        asked_now = [] if others is None else _refuse_idle_approval(conn, run, {name, *others})
        redone = _redone_now(conn, run, name, others)
        if loop and view_run(db, run, conn=conn).leased:
            raise RetryRefused(
                f"run {run} still has a call in flight, which would store its result after the "
                "retry. Nothing was changed. Retry once it ends, or its lease runs out."
            )
        _refuse_charged_elsewhere(conn, run, redone, turns)
        if loop:
            _refuse_kept_after_a_turn(run, name, who, redone, calls, where)
        # Read before anything is dropped: these rows are what said why the run stopped.
        was = _stopped_as(conn, run, name, word or "")
        # In a loop, ``news:live:1`` is no call inside ``news`` but another turn: it is kept.
        spared = {*(calls.turns.keys() - redone), *_not_of_a_turn(conn, run, redone, calls)}
        for approval in asked_now:
            _drop_step_rows(conn, run, approval, spared)
        # ``consume_retry`` drops the other steps of a ``run()``. No start drops a tool call, or
        # a turn of a wrapped loop.
        now = (name, *(one for one in others or () if loop or is_tool_call(one)))
        for key in (f"{run}:failed", f"{run}:done", *(f"{run}:{one}" for one in now)):
            conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))
        for one in now:
            _drop_step_rows(conn, run, one, spared)
            if loop:
                _retire_charge(conn, run, one, inside=False)
                _settle_lost_hold(conn, run, one)
        # A tool's own approval (``Tool(approval=)``, ``durable_tool(approval=)``) is named for
        # the call, not the step. The steps that run again lose it now, with any denial on it, so
        # the next start finds no work under a name its step list lacks, and asks again.
        _drop_call_approvals(conn, run, redone)
        mark: RetryMark = {
            "kind": RETRY_MARK,
            "step": name,
            "by": who,
            "at": db.clock().isoformat(),
            "note": note,
            "only": others,
        }
        key = f"{run}:retry_from"
        conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, '', 'completed', ?, ?)",
            (key, json.dumps(mark), mark["at"]),
        )
        append_action(db, run, "retry", who, note, name, conn=conn, was=was, only=others)
    return mark


@rerun
def consume_retry(
    store: Store,
    run_id: str,
    names: list[str],
    checks: Collection[str] = (),
    approvals: Collection[str] = (),
) -> dict[str, Any] | None:
    """Drop the checkpoints the retry mark asks for and return the mark, or None.

    ``run()`` calls this at the start of each attempt with its step names in order, the
    names of its check steps and of its approval steps. Without ``only`` the marked step and
    every later one are dropped; with it, the marked step, the ``only`` steps, each check
    after the earliest of them, and each approval step from there on that has work behind it
    to run (``_asked``). The returned mark gains ``steps``, the
    names whose checkpoints were dropped. A mark for a step the run does not have is dropped
    and nothing else changes.
    """

    key = f"{run_id}:retry_from"
    with store.transaction() as conn:
        row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        try:
            mark = json.loads(row["result"] or "{}")
        except json.JSONDecodeError:
            mark = {}
        conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))
        step = mark.get("step") if isinstance(mark, dict) else None
        if step not in names:
            return None
        only = mark.get("only")
        if only is None:
            redone = names[names.index(step) :]
        else:
            wanted = {step, *only}
            first = min(names.index(name) for name in wanted if name in names)
            asked = _asked(conn, run_id, names, wanted, checks, approvals)
            # The marked step's own rows went with the mark. A check read before the rerun
            # says nothing about the system after it.
            redone = [
                name
                for at, name in enumerate(names)
                if name == step
                or name in asked
                or (name in wanted and name not in approvals)
                or (at > first and name in checks)
            ]
            for at, name in enumerate(names):
                if at > first and name in approvals and name not in redone:
                    ahead = [one for one in names[first:at] if one in redone and one not in checks]
                    _note_kept(store, conn, run_id, name, ahead, mark.get("by"))
        reopen_run(conn, run_id)
        send_back(
            store, conn, run_id, redone, {"step": step, "by": mark.get("by"), "steps": redone}
        )
        return {**mark, "steps": redone}


def _one(source: Conn | Store, sql: str, key: str) -> Any:
    if isinstance(source, Store):
        return source.fetchone(sql, (key,))
    return source.execute(sql, (key,)).fetchone()


def _wait_state(source: Conn | Store, run: str, name: str) -> dict[str, Any]:
    """The stored wait of step ``name``, an approval's request included; ``{}`` with none."""

    row = _one(source, "SELECT result FROM idempotency WHERE key = ?", wait_key(run, name, 0))
    return (body(row["result"]) or {}) if row is not None else {}


def _finished(source: Conn | Store, run: str, name: str) -> bool:
    """True when a start replays step ``name``: it finished, its ``when`` said not to run, or
    it is a wait that got its signal or timed out and went on."""

    row = _one(source, "SELECT status FROM idempotency WHERE key = ?", f"{run}:{name}")
    if row is not None and row["status"] == "completed":
        return True
    row = _one(source, "SELECT result FROM idempotency WHERE key = ?", when_key(run, name))
    if row is not None and (body(row["result"]) or {}).get("run") is False:
        return True
    wait = _wait_state(source, run, name)
    return wait.get("status") == "signaled" or (
        wait.get("status") == "timed_out" and wait.get("on_timeout") == "continue"
    )


def _stands_approved(source: Conn | Store, run: str, name: str) -> bool:
    """True when approval ``name`` holds a yes. Denied, timed out or not decided is False."""

    wait = _wait_state(source, run, name)
    decision = wait.get("payload")
    return (
        bool(wait.get("approval"))
        and wait.get("status") == "signaled"
        and isinstance(decision, dict)
        and decision.get("decision") == "approve"
    )


def decision_stands(store: Store, run: str, name: str, behind: Collection[str]) -> bool:
    """True when approval ``name`` stands approved and every step in ``behind``, the work
    after it, is finished. Nothing is left for the decision to stop, so it holds whatever
    the request would show now."""

    return _stands_approved(store, run, name) and all(_finished(store, run, one) for one in behind)


def _asked(
    conn: Conn,
    run: str,
    names: list[str],
    wanted: Collection[str],
    checks: Collection[str],
    approvals: Collection[str],
) -> set[str]:
    """The approval steps a retry of ``wanted`` asks again: those with work behind them to run.

    Work is a step that is neither a check, which only reads, nor an approval, which only
    asks. It runs when the retry names it or when it never finished. An approval the retry
    names is asked too when it does not stand approved (denied, timed out, never decided),
    or when no work is behind it at all: its decision is all there is to redo.
    Approvals before the earliest named step keep their decisions, as every step there does.
    """

    first = min(names.index(name) for name in wanted if name in names)
    asked = set()
    for at, name in enumerate(names):
        if at < first or name not in approvals:
            continue
        behind = [one for one in names[at + 1 :] if one not in checks and one not in approvals]
        runs = any(one in wanted or not _finished(conn, run, one) for one in behind)
        if runs or (name in wanted and not (behind and _stands_approved(conn, run, name))):
            asked.add(name)
    return asked


def _refuse_idle_approval(conn: Conn, run: str, wanted: set[str]) -> list[str]:
    """Refuse a retry that names an approval step which stands approved, and keeps every
    finished step behind it.

    The start would not ask it (``_asked``), so the retry would change nothing. Only the step
    list the run stored can say so. A run 0.2.0 started stored none: the approvals the retry
    names there are returned, for the caller to drop their requests, so the next start asks
    them as 0.2.0 did.
    """

    task = stored_task(ConnReader(conn), run)
    names, checks, approvals = task["steps"], task.get("checks"), task.get("approvals")
    if checks is None or approvals is None:
        return [name for name in sorted(wanted) if _wait_state(conn, run, name).get("approval")]
    if not all(name in names for name in wanted):
        return []
    asked = _asked(conn, run, names, wanted, checks, approvals)
    for name in sorted(wanted & set(approvals) - asked, key=names.index):
        raise RetryRefused(
            f"run {run}: every step after approval {name} is finished and this retry keeps "
            f"it, so a decision on {name} could stop nothing and it is not asked again. Name "
            "the steps to run again in only=, or omit only= to run every later step again."
        )
    return []


def _note_kept(store: Store, conn: Conn, run: str, name: str, after: list[str], by: object) -> None:
    """Append ``approval_kept``: approval ``name`` keeps its decision though ``after``, steps
    ahead of it, run again. The decision was made on what they gave before."""

    if not after or not _stands_approved(conn, run, name):
        return
    now = store.clock()
    EventLog(store).append(
        Event(
            event_id=f"{run}:{name}:kept:{now.isoformat()}:{uuid.uuid4().hex[:8]}",
            entity=run,
            field=APPROVAL_KEPT,
            value=json.dumps({"step": name, "after": after, "by": by}),
            effective_at=now,
            recorded_at=now,
            source="run",
        ),
        conn=conn,
    )


# The event ``_note_kept`` appends: ``{step, after, by}``.
APPROVAL_KEPT = "approval_kept"


def send_back(
    store: Store, conn: Conn, run_id: str, redone: list[str], started: dict[str, Any]
) -> None:
    """Drop the checkpoints of ``redone`` in ``conn`` and append ``started`` as the event.

    Each step loses its checkpoint and its own rows, and a settled charge is renamed so it
    stops replaying while it still counts toward the cap. A tool step also loses its tool
    call's approval and any decision on it (``Tool(approval=)``), so it is asked again.
    The ``retry_started`` event is stored with the dropped checkpoints: a worker that dies
    before it records a redone step's try leaves the next one able to tell that try is owed,
    and why. ``consume_retry`` calls this for a ``retry_from``.
    """

    for name in redone:
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run_id}:{name}",))
        _drop_step_rows(conn, run_id, name)
        _retire_charge(conn, run_id, name)
    _drop_call_approvals(conn, run_id, set(redone))
    now = store.clock()
    EventLog(store).append(
        Event(
            event_id=f"{run_id}:retry_started:{now.isoformat()}:{uuid.uuid4().hex[:8]}",
            entity=run_id,
            field=RETRY_STARTED,
            value=json.dumps(started),
            effective_at=now,
            recorded_at=now,
            source="run",
        ),
        conn=conn,
    )


# The event ``send_back`` appends: ``{step, by, steps}``, the checkpoints it dropped.
RETRY_STARTED = "retry_started"


def _recorded_done(conn: Conn, run: str) -> bool:
    """True when the run's last attempt stored that every step finished."""

    row = conn.execute("SELECT status FROM spans WHERE span_id = ?", (f"{run}:run",)).fetchone()
    return row is not None and row["status"] == "ok"


def _retire_charge(conn: Conn, run: str, name: str, *, inside: bool = True) -> None:
    """Rename a settled charge to ``<key>#retried-<id>`` so it stops replaying.

    The next attempt then calls the model again, while the earlier cost still counts toward
    the run's cap. ``inside`` takes the charges of the calls made inside a ``run()`` step along.
    """

    key = f"{run}:{name}"
    if not inside:
        conn.execute(
            "UPDATE spend SET step_key = step_key || '#retried-' || id "
            "WHERE run_id = ? AND status = 'settled' AND step_key = ?",
            (run, key),
        )
        return
    live = f"{key}:live:"
    tools = f"{key}:tool:"
    # A model client bills each call of the step under ``<key>:live:...``, and a priced
    # ``durable_tool`` the step's function called under ``<key>:tool:<name>:<n>``.
    conn.execute(
        "UPDATE spend SET step_key = step_key || '#retried-' || id "
        "WHERE run_id = ? AND status = 'settled' "
        "AND (step_key = ? OR ((substr(step_key, 1, ?) = ? OR substr(step_key, 1, ?) = ?) "
        "AND step_key NOT LIKE ?))",
        (run, key, len(live), live, len(tools), tools, "%#retried-%"),
    )


def _not_of_a_turn(conn: Conn, run: str, redone: set[str], calls: LoopCalls) -> list[str]:
    """The wait and signal rows a loop's retry keeps, though a turn it asks again has the wait's
    name: any wait for a signal or a timer, and an approval given before all that runs again."""

    kept = []
    for one in redone & calls.turns.keys():
        wait = _wait_state(conn, run, one)
        if wait.get("approval") and not (
            _stands_approved(conn, run, one) and _decided_before(conn, run, wait, redone, calls)
        ):
            continue
        head = (f"{run}:wait:{one}:", f"{run}:signal:{one}:")
        kept += [key for key in step_rows(conn, run, one) if key.startswith(head)]
    return [key[len(run) + 1 :] for key in kept]


def _decided_before(
    conn: Conn, run: str, wait: Mapping[str, Any], redone: set[str], calls: LoopCalls
) -> bool:
    """True when the run took the decision on ``wait`` before anything in ``redone`` was paid.

    By the ids of the spend rows, not by a clock: two machines' clocks may not agree, and one can
    be set back. False when they cannot say: an approval of Keel 0.6.0 or earlier, or a call with
    no spend row in this store. A tool call that only a turn after the decision asked for came
    after it too.
    """

    decided = wait.get("last_charge")
    if not isinstance(decided, int):
        return False

    def paid_later(one: str) -> bool:
        key = f"{run}:{one}"
        row = conn.execute(
            "SELECT MIN(id) AS id FROM spend WHERE run_id = ? "
            "AND (step_key = ? OR substr(step_key, 1, ?) = ?)",
            (run, key, len(key) + 1, f"{key}#"),
        ).fetchone()
        return row is not None and row["id"] is not None and int(row["id"]) > decided

    def later(one: str) -> bool:
        turns = calls.asked.get(one) if one not in calls.turns else None
        return all(map(paid_later, turns)) if turns else paid_later(one)

    # Another approval that is asked again is nothing this decision was made on.
    others = calls.approvals.keys() - calls.turns.keys()
    return all(later(one) for one in redone - others)


def _drop_step_rows(conn: Conn, run: str, name: str, spared: Collection[str] = ()) -> None:
    """Delete this step's own tail, wait, and signal rows by exact key, not prefix. ``spared``
    names rows that stay, by their key after ``{run}:``."""

    for key in step_rows(conn, run, name):
        if key[len(run) + 1 :] in spared:
            continue
        conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))


def _settle_lost_hold(conn: Conn, run: str, name: str) -> None:
    """Close the hold a ``durable_tool`` call left when its process died: it runs again, under
    another key when an SDK gives it a new id, and nothing else would take that hold over.

    The call may have acted, so a priced one is charged at its price, as a failed model call that
    may have been billed is (``keel runs void-charge`` takes it back out).
    """

    if is_tool_call(name):
        conn.execute(
            "UPDATE spend SET status = CASE WHEN cost_usd > 0 THEN 'settled' ELSE 'released' END, "
            "step_key = step_key || '#est#billed', lease_expires_at = NULL "
            "WHERE run_id = ? AND step_key = ? AND status = 'reserved'",
            (run, f"{run}:{name}"),
        )


def _waits(conn: Conn, run: str) -> list[Any]:
    return conn.execute(
        f"SELECT key, result FROM idempotency WHERE {KEY_STARTS}", prefix_range(f"{run}:wait:")
    ).fetchall()


def _drop_call_approvals(conn: Conn, run: str, steps: set[str]) -> None:
    """Delete the approval of each tool step in ``steps`` (``Tool(approval=)``) and of each
    ``durable_tool`` call in it, with its decision: the wait, its signals and its denial mark.
    """

    if not steps:
        return
    for key, label in approvals_asked_by(_waits(conn, run), run, steps).items():
        found = conn.execute(
            f"SELECT key FROM idempotency WHERE {KEY_STARTS}",
            prefix_range(f"{run}:signal:{label}:"),
        ).fetchall()
        keys = [key, f"{run}:{label}:denied", *(str(one["key"]) for one in found)]
        for gone in keys:
            conn.execute("DELETE FROM idempotency WHERE key = ?", (gone,))


# The longest error text a retry's event keeps.
_WAS_LIMIT = 500


def _stopped_as(conn: Conn, run: str, name: str, word: str) -> dict[str, Any]:
    """What the run was when a retry from ``name`` was asked for: ``{status, step, error,
    message, at}``, for the retry's event.

    ``step`` is the step that stopped the run, ``error`` its error's type name and ``at``
    when it stopped (ISO 8601), each None when the store does not say. A step list's failure
    is read from the run's failed mark. A wrapped loop's mark keeps only the error's name,
    and the text is on the failed call's own row, which this retry drops when it starts from
    that call. A denied run names the step whose denial or timeout stopped it, with the
    reason.
    """

    rows = conn.execute(
        "SELECT key, status, result, lease_expires_at FROM idempotency "
        f"WHERE {KEY_STARTS} ORDER BY key",
        prefix_range(f"{run}:"),
    ).fetchall()
    stored = {str(row["key"]): body(row["result"]) for row in rows}
    stamped = {str(row["key"]): str(row["lease_expires_at"] or "") or None for row in rows}
    was: dict[str, Any] = {
        "status": word,
        "step": None,
        "error": None,
        "message": "",
        "at": None,
    }
    failed = failed_view(stored.get(f"{run}:failed"))
    if failed is not None:
        was.update(step=failed["step"], error=failed["error"], message=failed["message"])
        was["at"] = stamped.get(f"{run}:failed")
    lost = [one for one in loop_tries(run, rows, ()).get(name, []) if one["outcome"] == "error"]
    if lost and not was["message"] and was["step"] in (None, name):
        last = lost[-1]
        if was["error"] in (None, last.get("error")):
            was.update(step=name, error=last.get("error"), message=str(last.get("message") or ""))
            was["at"] = last.get("at") or was["at"]
    if failed is None:
        # A refused ``durable_tool`` call keeps its denial under ``tool:{name}:{n}:denied``,
        # which ``_stored_stops`` reads as no step: the denial rows are read here by their tail.
        denials = [
            (key[len(run) + 1 : -len(":denied")], str(held.get("reason") or "was denied"), key)
            for key, held in stored.items()
            if key.endswith(":denied") and held is not None and held.get("kind") == "denied"
        ]
        stops = denials or [(step, why, "") for step, why in _stored_stops(conn, run)]
        for stopped, why, key in stops:
            was.update(step=stopped, message=why, at=stamped.get(key))
            break
    was["message"] = str(was["message"])[:_WAS_LIMIT]
    return was


def _stored_stops(conn: Conn, run: str) -> list[tuple[str, str]]:
    """Each step whose stored decision stops the run again on replay, with what it was."""

    head = f"{run}:"
    rows = conn.execute(
        f"SELECT key, result FROM idempotency WHERE {KEY_STARTS} ORDER BY key",
        prefix_range(head),
    ).fetchall()
    stops = []
    for row in rows:
        key = str(row["key"])
        step, _, tail = key[len(head) :].partition(":")
        if tail == "denied":
            stops.append((step, "was denied"))
        waited = wait_name(run, key)
        state = body(row["result"]) or {}
        if waited and state.get("status") == "timed_out" and state.get("on_timeout") != "continue":
            stops.append((waited, "timed out"))
    return stops


def _redone_now(conn: Conn, run: str, name: str, others: list[str] | None) -> set[str]:
    """The steps a retry from ``name`` runs again, from the step list the run stored: ``name``
    and every later step, or with ``only`` just ``name`` and ``others``."""

    if others is not None:
        return {name, *others}
    listed = stored_task(ConnReader(conn), run)["steps"]
    return {name, *listed[listed.index(name) :]} if name in listed else {name}


def _model_replies(conn: Conn, run: str) -> dict[str, tuple[str, bool]]:
    """Each model reply a client wrapper stored for the run, by its key after ``{run}:``: when it
    was stored, and whether a cap layer charged it (``owner_token``)."""

    rows = conn.execute(
        "SELECT key, result, lease_expires_at FROM idempotency "
        f"WHERE {KEY_STARTS} AND token = 'wrap' AND status = 'completed'",
        prefix_range(f"{run}:"),
    ).fetchall()
    return {
        str(row["key"])[len(run) + 1 :]: (
            str(row["lease_expires_at"]),
            bool((body(row["result"]) or {}).get("owner_token")),
        )
        for row in rows
    }


def _refuse_charged_elsewhere(
    conn: Conn, run: str, redone: set[str], turns: dict[str, tuple[str, bool]]
) -> None:
    """Refuse a retry that would drop a paid reply whose charge is in a second database.

    The charge could not be renamed (``_retire_charge``), and the next start would find the call
    charged with no reply, and stop there for good.
    """

    for turn, (_at, charged) in turns.items():
        if not charged or not redone & {turn, turn.partition(":live:")[0]}:
            continue
        paid = "SELECT 1 FROM spend WHERE run_id = ? AND step_key = ?"
        if conn.execute(paid, (run, f"{run}:{turn}")).fetchone() is None:
            raise RetryRefused(
                f"run {run}: the charge of {turn} is not in this store, so a retry cannot free "
                "it and every later start would stop there. Nothing was changed. Spend is in a "
                "second database (Policy.ledger). Start the work under a new run id."
            )


def _refuse_kept_after_a_turn(
    run: str, name: str, who: str, redone: set[str], calls: LoopCalls, where: str
) -> None:
    """Refuse to replace the reply of a model turn while calls that came after it are kept."""

    kept = calls_after(calls, redone)
    if not kept:
        return
    unsure = sum(one in calls.asked and one not in calls.tools for one in kept)
    counted = (
        (sum(one in calls.turns for one in kept), "model turn", ""),
        (sum(one in calls.tools for one in kept), "tool call", ""),
        (unsure, "tool call", " with no stored result"),
        (sum(one in calls.approvals for one in kept), "approval", ""),
    )
    said = [f"{n} {what}{'s' if n > 1 else ''}{how}" for n, what, how in counted if n]
    listed = " and ".join(filter(None, (", ".join(said[:-1]), said[-1])))
    head = f"run {run}: {listed} came after the reply this retry replaces. Nothing was changed. "
    if unsure:
        head += (
            "A tool call with no stored result is one the model asked for. It never started, it "
            "acted and raised, it is a function that is no durable_tool, or it is one of the "
            "stored calls, keyed by its place or under another name. "
        )
    only = (*sorted(redone - {name}), *kept)
    refused = RetryRefused(
        f"{head}Start the work under a new run id, or name them all. Every model turn is then paid "
        f"again, and every tool runs again:\n  {retry_command(run, name, who, only, where)}"
    )
    refused.only = only
    raise refused


def retry_command(run: str, name: str, who: str, only: Collection[str], where: str = "") -> str:
    """The ``keel runs retry`` command for this retry, ready to copy into a shell. ``where`` is
    its ``--store`` and ``--schema``, quoted already."""

    plain = [one for one in only if not one.startswith("-")]
    # A value that starts with a dash is read as a flag, unless it is behind a ``=`` or ``--``.
    dashed = [f"--only={one}" for one in only if one.startswith("-")]
    given = ["--only", *plain, *dashed] if plain else dashed
    by = [f"--by={who}"] if who.startswith("-") else ["--by", who]
    words = [
        shlex.join(["keel", "runs", "retry", *by]),
        where,
        shlex.join([*given, "--", run, name]),
    ]
    return " ".join(filter(None, words))


def _refuse_a_loops_turn(run: str, turns: set[str]) -> None:
    """Refuse a retry of a wrapped loop's turn in a run that ``run()`` keeps a step list for."""

    if turns:
        raise RetryRefused(
            f"run {run}: {', '.join(sorted(turns))} was made by a wrapped loop that shares its "
            "run id with run(), so a retry could not free it and the loop would stop there at "
            "every start. Nothing was changed. Start the work under a new run id, and give the "
            "loop one of its own."
        )


def _charged_at(conn: Conn, run: str, name: str) -> str | None:
    """When the settled charge under step ``name``'s own key was made, or None."""

    row = conn.execute(
        "SELECT at FROM spend WHERE run_id = ? AND step_key = ? AND status = 'settled'",
        (run, f"{run}:{name}"),
    ).fetchone()
    return None if row is None else str(row["at"])


def _step_seen(conn: Conn, run: str, name: str) -> bool:
    """True when the run has a row or a span for exactly step ``name``.

    Rows count only in the shapes ``run`` writes, so step ``a`` is not seen through step
    ``abc``. A tool step that stopped at its own approval (``Tool(approval=)``) is seen by
    that approval's wait.
    """

    exact = f"{run}:{name}"
    if conn.execute("SELECT 1 FROM idempotency WHERE key = ?", (exact,)).fetchone() is not None:
        return True
    if step_rows(conn, run, name):
        return True
    if _charged_at(conn, run, name) is not None:
        return True
    waits = conn.execute(
        f"SELECT result FROM idempotency WHERE {KEY_STARTS}", prefix_range(f"{run}:wait:")
    ).fetchall()
    for row in waits:
        call = (body(row["result"]) or {}).get("call")
        if isinstance(call, dict) and call.get("step") == name:
            return True
    head = f"{run}:{name}"
    found = conn.execute(
        "SELECT 1 FROM spans WHERE trace_id = ? AND (span_id = ? OR substr(span_id, 1, ?) = ?) "
        "LIMIT 1",
        (run, head, len(head) + 1, head + ":"),
    ).fetchone()
    return found is not None


def append_action(
    db: Store,
    run: str,
    action: str,
    by: str,
    note: str | None,
    step: str | None,
    *,
    conn: Conn | None = None,
    was: dict[str, Any] | None = None,
    only: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Append the ``operator_action`` event; ``extra`` keys follow the ones each action has."""

    now = db.clock()
    body: dict[str, Any] = {
        "action": action,
        "by": by,
        "at": now.isoformat(),
        "step": step,
        "note": note,
    }
    if was is not None:
        # A retry keeps why the run had stopped: the rows that said so are dropped with it.
        body["was"] = was
    if only is not None:
        # The steps it names besides ``step``: they run again, and their results are dropped.
        body["only"] = only
    body.update(extra or {})
    EventLog(db).append(
        Event(
            event_id=f"{run}:operator:{action}:{now.isoformat()}:{uuid.uuid4().hex[:8]}",
            entity=run,
            field="operator_action",
            value=json.dumps(body),
            effective_at=now,
            recorded_at=now,
            source="operator",
        ),
        conn=conn,
    )


def open_existing(store: str | os.PathLike[str], schema: str | None = None) -> Store:
    """Open a store for an operator action, which has nothing to do in a new one (``open_made``)."""

    return open_made(existing_store(store, "operator action"), schema)
