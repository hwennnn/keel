"""Operator actions that change a run, each recorded with who and when.

``retry_from`` drops the step's checkpoint, wait, signal, attempt, and denial rows and the
run's failed and done marks, then stores ``{run}:retry_from``. Rows are matched by exact key
shape (``keel.runtime.keys``), so step ``a`` never takes step ``abc``'s rows.

An approval holds only for what its approver was shown, so a rerun asks again for every
approval it runs past: each step it runs again loses the approval of its own tool call
(``Tool(approval=)``) with that approval's decision, and every approval step
(``Step(approval=True)``) after the earliest step it runs again is run again too.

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
import uuid
from collections.abc import Collection, Iterable
from typing import Any, Final, Literal, TypedDict

from keel._checks import require_text
from keel.errors import CancelRefused, RetryRefused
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
from keel.runtime.keys import QUEUED_HEAD, body, check_run_id, wait_name
from keel.runtime.loop_tries import loop_tries
from keel.runtime.task_steps import step_rows
from keel.store.db import Store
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
    unless ``allow_unknown``. A run with a pending wait is not done, even if an older process
    wrote ``{run}:done``. A run is done from the moment its outcome is stored, so a cancel
    that arrives while the worker is still returning, or while a later start replays the
    finished run, is refused too. A later start whose step list has a step the run never ran,
    such as one a new deploy adds, reopens the run when it opens, and a cancel is then taken.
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
        if word == "done" or (word != "queued" and _recorded_done(conn, run)):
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

    ``only`` narrows that: ``step`` and the steps ``only`` names run again, every check and
    every approval step after the earliest of them runs again, and the other steps keep their
    checkpoints. ``only=()`` reruns ``step`` and those. A tool step that runs again asks for
    its approval again (``Tool(approval=)``): the earlier decision was for what the tool ran
    with then. A kept step is not rerun even when it used the output of a rerun
    one, so name every step whose output must change. A step that stopped the run with a
    stored decision (a denied approval, a refused tool step, a wait that timed out) keeps that
    decision unless it is rerun, so ``only`` must name it.

    The ``operator_action`` event this appends keeps why the run had stopped, as ``was``:
    ``{status, step, error, message, at}``. The rows that said so are dropped here, so the event
    is where the report, the dashboard and ``keel runs report`` read the earlier failure.

    Raises ``RetryRefused`` when the run is not stopped, has no such step, or ``only`` leaves
    out the step whose denial or timeout stopped it.
    """

    run = check_run_id(run_id)
    name = require_text(step, "step")
    who = require_text(by, "by")
    if note is not None and not isinstance(note, str):
        raise ValueError("note must be text")
    if isinstance(only, str):
        raise TypeError("only must be a list of step names, not one string")
    others = None if only is None else sorted({require_text(o, "only") for o in only} - {name})
    return _mark_retry(store, schema, run, name, others, who, note)


@rerun
def _mark_retry(
    store: str | os.PathLike[str],
    schema: str | None,
    run: str,
    name: str,
    others: list[str] | None,
    who: str,
    note: str | None,
) -> RetryMark:
    """``retry_from``'s one transaction, its arguments checked."""

    with open_existing(store, schema) as db, db.transaction() as conn:
        word = operator_status(db, run, conn=conn)
        # A stopped run: its last attempt is over, or a person denied it.
        if word != "denied" and not run_finished(db, run, conn=conn):
            raise RetryRefused(f"run {run} is {word or 'not in this store'}; it is not retried")
        for wanted in (name, *(others or ())):
            if not _step_seen(conn, run, wanted):
                raise RetryRefused(f"run {run} has no step {wanted}")
        if others is not None:
            for stopped, why in _stored_stops(conn, run):
                if stopped not in (name, *others):
                    raise RetryRefused(
                        f"run {run} stopped at step {stopped}, which {why}. only= would keep "
                        f"that outcome and the run would stop there again. Name {stopped} in "
                        "the retry, or omit only= to run every later step again."
                    )
        # Read before anything is dropped: these rows are what said why the run stopped.
        was = _stopped_as(conn, run, name, word or "")
        for key in (f"{run}:failed", f"{run}:done", f"{run}:{name}"):
            conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))
        _drop_step_rows(conn, run, name)
        # A tool step's own approval (``Tool(approval=)``) is named for the call, not the
        # step. The steps that run again lose it now, with any denial on it, so the next start
        # finds no work under a name its step list lacks, and asks again.
        _drop_call_approvals(conn, run, _redone_now(conn, run, name, others))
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
        append_action(db, run, "retry", who, note, name, conn=conn, was=was)
    return mark


def record_action(
    store: str | os.PathLike[str],
    run_id: str,
    action: str,
    *,
    by: str,
    note: str | None = None,
    step: str | None = None,
    schema: str | None = None,
    conn: Conn | None = None,
) -> None:
    """Append one ``operator_action`` event for this run.

    Pass ``conn`` to append inside the caller's transaction, so change and audit commit together.
    """

    with open_existing(store, schema) as db:
        append_action(
            db,
            check_run_id(run_id),
            action,
            require_text(by, "by"),
            note,
            step,
            conn=conn,
        )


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
    every later one are dropped; with it, the marked step, the ``only`` steps and each check
    and approval step after the earliest of them. The returned mark gains ``steps``, the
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
            # A check read before the rerun says nothing about the system after it, and an
            # approval was for what its approver saw before it.
            redone = [
                name
                for at, name in enumerate(names)
                if name in wanted or (at > first and (name in checks or name in approvals))
            ]
        reopen_run(conn, run_id)
        send_back(
            store, conn, run_id, redone, {"step": step, "by": mark.get("by"), "steps": redone}
        )
        return {**mark, "steps": redone}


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


def _retire_charge(conn: Conn, run: str, name: str) -> None:
    """Rename a settled charge to ``<key>#retried-<id>`` so it stops replaying.

    The next attempt then calls the model again, while the earlier cost still counts toward
    the run's cap.
    """

    key = f"{run}:{name}"
    live = f"{key}:live:"
    tools = f"{key}:tool:"
    # A model client bills each call of the step under ``<key>:live:<n>``, and a priced
    # ``durable_tool`` the step's function called under ``<key>:tool:<name>:<n>``.
    conn.execute(
        "UPDATE spend SET step_key = step_key || '#retried-' || id "
        "WHERE run_id = ? AND status = 'settled' "
        "AND (step_key = ? OR ((substr(step_key, 1, ?) = ? OR substr(step_key, 1, ?) = ?) "
        "AND step_key NOT LIKE ?))",
        (run, key, len(live), live, len(tools), tools, "%#retried-%"),
    )


def _drop_step_rows(conn: Conn, run: str, name: str) -> None:
    """Delete this step's own tail, wait, and signal rows by exact key, not prefix."""

    for key in step_rows(conn, run, name):
        conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))


def _drop_call_approvals(conn: Conn, run: str, steps: set[str]) -> None:
    """Delete the approval of each tool step in ``steps`` (``Tool(approval=)``) with its
    decision: the wait, its signals and its denial mark.

    Such an approval is named ``{approval}.{tool}.{step}``, and its wait row keeps the step
    it was asked for (``call.step``).
    """

    if not steps:
        return
    head = f"{run}:wait:"
    rows = conn.execute(
        f"SELECT key, result FROM idempotency WHERE {KEY_STARTS}", prefix_range(head)
    ).fetchall()
    for row in rows:
        key = str(row["key"])
        label = wait_name(run, key)
        call = (body(row["result"]) or {}).get("call")
        if label is None or not isinstance(call, dict) or call.get("step") not in steps:
            continue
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
) -> None:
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
    """Open a store for an operator action; a missing SQLite file raises ``UnknownStore``."""

    path = existing_store(store, "operator action")
    return Store(path, schema=schema, policy=None)
