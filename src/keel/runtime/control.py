"""Operator controls for a wrapped run: cancel, drain, the done and failed marks, and status.

Marks are idempotency rows such as ``{run}:cancel``, ``{run}:done`` and ``{run}:wrap_cap`` (the cap
recorded when the block last opened), never tool or wait keys. ``{run}:wrapped_cap`` is the smallest
cap a plain ``wrap`` charging the run was given; no status rule reads it.
"""

from __future__ import annotations

import functools
import json
import math
import os
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, NoReturn, NotRequired, Protocol, TypedDict

from keel._checks import as_utc
from keel._clock import utcnow
from keel._scope import local_table
from keel.api import OperatorState, Stored
from keel.errors import (
    BudgetExceeded,
    Fenced,
    InputMismatch,
    RunCancelled,
    RunPruned,
    UnknownRun,
    UnknownStore,
    WrapError,
)
from keel.llm.step_bind import current as current_live_step
from keel.policy import Policy
from keel.runtime.credentials import scrub_result, store_text
from keel.runtime.keys import (
    DOT_IDS,
    check_run_id,
    is_tool_call,
    pruned_key,
    refuse_dots,
    wait_key,
    wait_name,
    when_key,
)
from keel.runtime.keys import body as _row_body
from keel.runtime.pause_marks import Pause, as_pause, pause_words, run_pause_key, tenant_pause_key
from keel.runtime.task_steps import admit_steps
from keel.spend.caps import TENANT_HEAD, cap_window, tenant_key
from keel.spend.ledger import OldStop
from keel.store.db import Store, open_store
from keel.store.dialect import (
    KEY_STARTS,
    existing_store,
    missing_relation,
    prefix_range,
    store_path,
)
from keel.store.events import Event, EventLog
from keel.store.idempotency import WriteGuard
from keel.store.patience import rerun
from keel.store.readonly import ReadStore, open_readonly
from keel.store.types import Conn, Params, Row

_TOKEN = "control"
WRAPPED_CAP = "wrapped_cap"
# Characters of an error message kept on the failed mark and on a step's attempt.
MESSAGE_LIMIT = 1000
# What the failed mark keeps of a check's reasons, and how many checks it lists.
REASON_LIMIT = 500
REASONS_KEPT = 20
CHECKS_KEPT = 20

# The one status vocabulary: run_status().status, operator_status, the runs CLI, GET /runs/<id>,
# the run report and the dashboard. The first six are RunResult.status, with the same meaning.
# run() cannot return the last two, because it only returns once the run has stopped:
# ``queued`` is a run set to start again and not started yet (a retry_from mark, or a job the
# HTTP queue accepted), and ``running`` is an attempt that holds the run now.
OPERATOR_STATUSES: tuple[OperatorState, ...] = (
    "done",
    "waiting",
    "denied",
    "failed",
    "cancelled",
    "interrupted",
    "queued",
    "running",
)


class Reader(Protocol):
    """The two reads a ``Store``, a ``ReadStore`` and an open transaction all offer."""

    def fetchone(self, sql: str, params: Params = ..., /) -> Row | None: ...

    def fetchall(self, sql: str, params: Params = ..., /) -> list[Row]: ...


# A ``Store``, a ``ReadStore``, or a database path that is opened read-only for the call.
StoreLike = Store | ReadStore | str | os.PathLike[str]


class FailedCheck(TypedDict):
    step: str | None
    reasons: list[str]


class FailedView(TypedDict):
    """Why a run reads ``failed``; see ``failed_view``."""

    step: str | None
    error: str | None
    message: str
    reasons: list[str]
    checks: list[FailedCheck]
    cap: NotRequired[dict[str, Any]]


class TaskView(TypedDict):
    """A run's ``{run}:task`` mark; see ``task_view``.

    ``steps`` is the step list of the run's last start, in order, and ``waits`` names its
    ``Step(wait=True)`` steps. ``checks`` and ``approvals`` name its check and approval
    steps, or are None in a mark that 0.2.0 or an earlier version stored, which kept neither.
    ``host`` is what starts the run's attempts: ``HOST_TEMPORAL``
    once a Temporal worker has started one, else ``""`` (the caller's own process, ``tick``
    or ``keel serve``). ``task_view`` always gives it; the stored mark has it only when set.
    """

    name: str
    tenant: str
    input: Stored
    steps: list[str]
    waits: list[str]
    checks: NotRequired[list[str] | None]
    approvals: NotRequired[list[str] | None]
    host: NotRequired[str]


# ``TaskView.host`` of a run a Temporal workflow drives: its worker starts every attempt, so
# ``tick`` leaves the run alone and the CLI says to send the workflow its ``resume`` signal.
HOST_TEMPORAL = "temporal"
# The host of the attempt this context is starting; a Temporal worker sets it around ``run()``.
run_host: ContextVar[str] = ContextVar("keel_run_host", default="")


class ControlKwargs(TypedDict):
    schema: str | None
    policy: Policy | None


class _Settings(Protocol):
    @property
    def schema(self) -> str | None: ...

    @property
    def policy(self) -> Policy | None: ...


def write_cancel(conn: Conn, run: str, by: str, note: str | None, at: str) -> dict[str, Any]:
    """Insert ``{run}:cancel`` unless one is stored; return the stored request either way."""

    row = conn.execute(
        "SELECT result FROM idempotency WHERE key = ?", (f"{run}:cancel",)
    ).fetchone()
    if row is not None:
        return _row_body(row["result"]) or {}
    body = {"kind": "cancel", "by": by, "at": at, "note": note}
    _insert(conn, f"{run}:cancel", body, at)
    return body


def operator_status(
    store: StoreLike,
    run_id: str,
    *,
    fallback: str | None = None,
    conn: Conn | None = None,
) -> OperatorState | None:
    """Return the run's status: one of ``OPERATOR_STATUSES``, the words ``RunResult`` uses.

    The first rule that matches wins:

    1. ``{run}:cancel`` is ``cancelled``.
    2. ``{run}:retry_from`` is ``queued`` until the run starts again.
    3. A ``{run}:{step}:denied`` mark is ``denied``: a refused step or a denied approval.
       A refused ``durable_tool`` call (``{run}:tool:{name}:{n}:denied``) is rule 11.
    4. A pending wait is ``waiting``. When every pending wait has its answer and a spend cap
       stopped the start that came for it, rule 5 comes first.
    5. ``{run}:failed`` is ``failed``.
    6. A timed-out wait is ``failed``, unless the wait continues on timeout.
    7. ``{run}:done`` (a wrapped block returned) is ``done``.
    8. ``{run}:drain`` is ``interrupted``: the worker drained and handed the run on. A
       successful run span outranks it, so a drain mark that a start stored before another
       start finished the run cannot make the done run read ``interrupted``.
    9. A step whose lease is still ahead of the wall clock (a tool step's claim, or a model
       step's reserved spend row) is ``running``: a worker holds it, even after a second
       start found the step held, raised ``LeaseHeld`` and removed the open mark. Rule 11
       comes first once the wrapped block of a refused ``durable_tool`` call has ended (its
       open mark expired): the step is a tool call the agent SDK ran beside the refused one
       and did not wait for, and its checkpoint and bill land when it ends.
    10. A successful run span is ``done`` (``run()`` finished every step). A start that only
        replays the done run leaves it ``done``; one that runs a step the run never reached
        drops the span's verdict first.
    11. A refused ``durable_tool`` call is ``denied`` when nothing above says how the run
        ended: the refusal left the loop or the step and stopped the run. A loop that caught
        the refusal and went on ends ``done`` or ``failed`` by rules 5 to 10, and the report
        still lists the refused call.
    12. ``{run}:draining`` whose lease is still ahead of the wall clock is ``running``: the
        worker is finishing its in-flight step inside the grace.
    13. A live ``{run}:open`` is ``running``: a ``run()`` attempt or a wrapped block holds
        the run and renews the mark.
    14. A run span with error status is ``failed`` (the attempt raised).
    15. An ``open`` or ``draining`` mark whose lease expired is ``interrupted``: the process
        died mid-attempt, or inside a wrapped block, and running again continues from the
        checkpoints.
    16. ``{run}:spend_cap``, which every run attempt stores even with no cap, is
        ``interrupted`` when the run span says the attempt stopped between steps, else
        ``failed``: the attempt removed its open mark and left no run span, so it raised
        before it could write one.
    17. Otherwise ``fallback`` if it is one of the words, else None.

    One statement reads every row the rules use, so they judge the run at one moment. An
    attempt writes ``{run}:spend_cap`` and ``{run}:open`` in one transaction, and a read that
    saw the first without the second would take rule 16 for a run that had only just started.

    ``store`` is a ``Store`` or a database path opened read-only; pass ``conn`` to read an open
    transaction instead. A missing SQLite file raises ``UnknownStore``, a missing table reads
    as no mark, and any other read error propagates.
    """

    word = view_run(store, run_id, conn=conn).status
    if word is None and fallback in OPERATOR_STATUSES:
        return fallback
    return word


def run_finished(store: StoreLike, run_id: str, *, conn: Conn | None = None) -> bool:
    """True when the run's last attempt is over and will not continue by itself.

    That is a ``done`` or ``failed`` run, and an ``interrupted`` one whose attempt died or
    stopped (rules 15 and 16 of ``operator_status``). A drained run (rule 8) is not finished:
    another worker takes it.
    """

    return view_run(store, run_id, conn=conn).finished


@dataclass(frozen=True)
class RunView:
    """A run's status and the marks that explain it, as one statement read them.

    ``marked_at`` is when the mark that decided ``status`` was written. ``failed`` is the
    ``{run}:failed`` mark as ``failed_view`` gives it, and is set only while ``status`` is
    ``failed``. ``wait_name`` is the first pending wait, or ``""``, and ``wait_deadline`` is
    that wait's deadline, None when it has none. ``ready`` is True when a start now would
    move the run on, as ``RunStatus.ready`` says. ``leased`` is True while a
    worker holds a live lease on the run: a step, a spend hold, or the open mark. ``paused``
    says who paused the run or its tenant (``keel.ops.pause``), ``""`` when neither is.
    """

    status: OperatorState | None = None
    marked_at: datetime | None = None
    finished: bool = False
    failed: FailedView | None = None
    wait_name: str = ""
    cancelled: bool = False
    ready: bool = False
    wait_deadline: datetime | None = None
    leased: bool = False
    paused: str = ""
    held_by_pause: bool = False


def wait_due(
    wait: Mapping[str, Any],
    signal: Mapping[str, Any] | None,
    now: datetime,
) -> bool:
    """True when a pending wait's signal or decision is stored, or its deadline has passed.

    A plain signal does not decide an approval, so it does not make one due.
    """

    arrived = (
        signal is not None
        and signal.get("kind") == "signal"
        and not (wait.get("approval") and not signal.get("decision"))
    )
    if arrived:
        return True
    deadline = wait.get("deadline")
    if not isinstance(deadline, str) or not deadline:
        return False
    due = datetime.fromisoformat(deadline)
    if due.tzinfo is None and now.tzinfo is not None:
        due = due.replace(tzinfo=now.tzinfo)
    return now >= due


def _signal_of(run: str, key: str) -> str:
    """The key of the signal or decision that answers the wait stored under ``key``."""

    return f"{run}:signal:{key.removeprefix(f'{run}:wait:')}"


def in_task_order(
    waits: list[tuple[str, dict[str, Any]]], steps: Sequence[str]
) -> list[tuple[str, dict[str, Any]]]:
    """``(key, body)`` wait rows in the order ``steps`` lists their names, then by occurrence.

    A wait whose name is not a step (a ``wait_for`` inside a step) sorts last. Every reader of
    what a run waits on picks the first, as ``run()`` stops at the first open wait it reaches.
    """

    place = {name: at for at, name in enumerate(steps)}

    def order(wait: tuple[str, dict[str, Any]]) -> tuple[int, int, str]:
        key, saved = wait
        tail = key.rsplit(":", 1)[-1]
        named = place.get(str(saved.get("name") or ""), len(place))
        return named, int(tail) if tail.isdigit() else 0, key

    return sorted(waits, key=order)


def view_run(store: StoreLike, run_id: str, *, conn: Conn | None = None) -> RunView:
    """Read ``run_id``'s status per ``operator_status``, with the marks behind it.

    One statement fetches every row the rules read, so the view is the run at one moment: a
    writer that commits during the call is seen whole or not at all. ``store`` and ``conn``
    are as in ``operator_status``.
    """

    if not isinstance(run_id, str) or not run_id.strip():
        return RunView()
    run = run_id.strip()
    if conn is not None:
        reader_ = ConnReader(conn)
        found = _status_rows(reader_, run)
        return _view(run, found + _tenant_pause_rows(reader_, run, found), _now())
    reader, owned = _borrow(store, who="operator_status")
    try:
        rows = _status_rows(reader, run)
        rows = rows + _tenant_pause_rows(reader, run, rows)
    finally:
        if owned:
            reader.close()
    return _view(run, rows, _now())


_MARK_ROWS = (
    "SELECT 'mark' AS source, key, status, "
    "CASE WHEN substr(key, 1, ?) = ? OR substr(key, 1, ?) = ? OR key IN (?, ?, ?, ?) "
    "THEN result END "
    "AS result, "
    f"lease_expires_at AS at FROM idempotency WHERE {KEY_STARTS}"
)
_SPAN_ROW = (
    "SELECT 'span' AS source, span_id AS key, status, NULL AS result, "
    "CAST(ended_ns AS TEXT) AS at FROM spans WHERE span_id = ?"
)
_HOLD_ROWS = (
    "SELECT 'hold' AS source, NULL AS key, status, NULL AS result, "
    "lease_expires_at AS at FROM spend "
    "WHERE run_id = ? AND status = 'reserved' AND lease_expires_at IS NOT NULL"
)


def _status_rows(reader: Reader, run: str) -> list[Row]:
    """The run's marks, its run span and its live spend holds, from one statement.

    The body of a mark comes back only for a wait, a signal, the failed, task, open and pause
    marks; a step's stored result can be large and no rule reads it.
    """

    head = f"{run}:"
    waits = f"{run}:wait:"
    signals = f"{run}:signal:"
    named = (f"{run}:failed", f"{run}:task", f"{run}:open", run_pause_key(run))
    parts = (
        (_MARK_ROWS, (len(waits), waits, len(signals), signals, *named, *prefix_range(head))),
        (_SPAN_ROW, (f"{run}:run",)),
        (_HOLD_ROWS, (run,)),
    )
    try:
        return list(
            reader.fetchall(
                " UNION ALL ".join(sql for sql, _params in parts),
                tuple(value for _sql, params in parts for value in params),
            )
        )
    except Exception as err:
        if not missing_relation(err):
            raise
    # A store with no tables yet has no rows for any run.
    return []


def _tenant_pause_rows(reader: Reader, run: str, rows: list[Row]) -> list[Row]:
    """The pause mark of the run's tenant, as a ``tenant_pause`` row; none without one."""

    task = next(
        (row for row in rows if row["source"] == "mark" and row["key"] == f"{run}:task"), None
    )
    tenant = task_view(_row_body(task["result"]) if task is not None else None)["tenant"]
    if not tenant:
        return []
    try:
        return list(
            reader.fetchall(
                "SELECT 'tenant_pause' AS source, key, status, result, lease_expires_at AS at "
                "FROM idempotency WHERE key = ?",
                (tenant_pause_key(tenant),),
            )
        )
    except Exception as err:
        if missing_relation(err):
            return []
        raise


def _view(run: str, rows: list[Row], now: datetime) -> RunView:
    head = f"{run}:"
    marks: dict[str, Row] = {}
    # The third item is the row's ``lease_expires_at`` as the driver decoded it.
    waits: list[tuple[str, dict[str, Any], Any]] = []
    signals: dict[str, dict[str, Any]] = {}
    denied_at: list[datetime | None] = []
    tenant_pause: Pause | None = None
    # Refused ``durable_tool`` calls: they stop the run only when nothing else ended it.
    tool_denied_at: list[datetime | None] = []
    held = False
    span: str | None = None
    ended: datetime | None = None
    for row in rows:
        source, at = row["source"], row["at"]
        if source == "span":
            if row["status"]:
                span = str(row["status"])
                if at is not None:
                    ended = datetime.fromtimestamp(int(at) / 1_000_000_000, UTC)
            continue
        if source == "hold":
            held = held or float(at) > now.timestamp()
            continue
        if source == "tenant_pause":
            tenant_pause = as_pause(_row_body(row["result"]))
            continue
        key = str(row["key"])
        tail = key[len(head) :]
        if row["status"] == "in_progress":
            expires = as_utc(at)
            held = held or (expires is not None and expires > now)
        if ":" not in tail:
            marks[tail] = row
            continue
        step, _, last = tail.rpartition(":")
        if last == "denied" and step and ":" not in step:
            denied_at.append(as_utc(at))
        elif last == "denied" and is_tool_call(step):
            # A refused ``durable_tool`` call (``tool:{name}:{n}``), in a loop or a step.
            tool_denied_at.append(as_utc(at))
        payload = _row_body(row["result"])
        if payload is not None and tail.startswith("signal:"):
            signals[key] = payload
        elif payload is not None and wait_name(run, key) is not None:
            waits.append((key, payload, at))
    waits.sort(key=lambda wait: wait[0])

    def written(kind: str) -> datetime | None:
        return as_utc(marks[kind]["at"])

    def live(kind: str) -> bool:
        """A lease still ahead of the wall clock; a naive timestamp is never live."""

        if kind not in marks or not marks[kind]["at"]:
            return False
        try:
            expires = datetime.fromisoformat(str(marks[kind]["at"]))
        except ValueError:
            return False
        return expires.tzinfo is not None and expires > now

    task = task_view(_row_body(marks["task"]["result"]) if "task" in marks else None)
    pending = in_task_order(
        [(key, body) for key, body, _at in waits if body.get("status") == "pending"],
        task["steps"],
    )
    wait: str | None = ""
    wait_deadline: datetime | None = None
    if pending:
        key, body = pending[0]
        named = body.get("name")
        wait = named.strip() if isinstance(named, str) and named.strip() else wait_name(run, key)
        wait_deadline = as_utc(body.get("deadline"))
    # A timer step that continues past its deadline did not fail.
    timed_out = [
        at
        for _key, body, at in waits
        if body.get("status") == "timed_out" and body.get("on_timeout") != "continue"
    ]

    own_pause = as_pause(_row_body(marks["paused"]["result"])) if "paused" in marks else None
    pause = own_pause or tenant_pause
    paused = pause_words(pause) if pause is not None else ""

    def view(
        status: OperatorState | None, marked_at: datetime | None = None, finished: bool = False
    ) -> RunView:
        failed = None
        if status == "failed" and "failed" in marks:
            failed = failed_view(_row_body(marks["failed"]["result"]))
        movable = status in ("queued", "interrupted") or (
            status == "waiting"
            and any(wait_due(body, signals.get(_signal_of(run, key)), now) for key, body in pending)
        )
        # A paused run is never ready. ``held_by_pause``: a start would move it but for the pause.
        ready = movable and not paused
        leased = held or live("open") or live("draining")
        return RunView(
            status,
            marked_at,
            finished,
            failed,
            wait or "",
            "cancel" in marks,
            ready,
            wait_deadline,
            leased,
            paused,
            movable and bool(paused),
        )

    if "cancel" in marks:
        return view("cancelled", written("cancel"))
    if "retry_from" in marks:
        return view("queued")
    if denied_at:
        return view("denied", max((at for at in denied_at if at is not None), default=None))
    if pending:
        mark = failed_view(_row_body(marks["failed"]["result"])) if "failed" in marks else None
        opened = [as_utc(at) for _key, body, at in waits if body.get("status") == "pending"]
        stopped = written("failed") if stopped_by_cap(mark) else None
        # A mark older than a wait is from a start before it: Keel 0.4 and earlier left it there.
        if (
            stopped is None
            or any(at is not None and at > stopped for at in opened)
            or not all(
                wait_due(body, signals.get(_signal_of(run, key)), now) for key, body in pending
            )
        ):
            return view("waiting")
        wait, wait_deadline = "", None  # Answered: nobody is waited for.
    if "failed" in marks:
        return view("failed", written("failed"), True)
    if timed_out:
        return view("failed", as_utc(timed_out[0]), True)
    if "done" in marks:
        return view("done", written("done"), True)
    # A drain mark is a hand-off, and a run whose outcome is done has nothing left to hand on.
    if "drain" in marks and span != "ok":
        return view("interrupted")
    refused_at = max((at for at in tool_denied_at if at is not None), default=None)
    # A wrapped block that a refusal left has ended the run, though a tool call an agent SDK
    # started beside the refused one, and did not wait for, may still hold its step.
    block = _row_body(marks["open"]["result"]) if "open" in marks else None
    block_ended = bool(block and block.get("block")) and not (live("open") or live("draining"))
    if tool_denied_at and block_ended:
        return view("denied", refused_at)
    if held:
        return view("running")
    if span == "ok":
        # A start that runs a step the done run never reached drops this verdict before the
        # step's first call (``reopen_run``), so a live open mark here is a start that only
        # replays the run, which changes nothing.
        return view("done", ended, True)
    if tool_denied_at:
        return view("denied", refused_at)
    # A wrapped block keeps an open mark while its process lives (``open_block``).
    if live("draining") or live("open"):
        return view("running")
    if span == "error":
        return view("failed", ended, True)
    for kind in ("open", "draining"):
        if kind in marks:
            return view("interrupted", written(kind), True)
    if "spend_cap" in marks:
        return view("interrupted" if span == "stopped" else "failed", written("spend_cap"), True)
    return view(None)


def cancelled(store: Store, run_id: str) -> bool:
    run = check_run_id(run_id)
    row = store.fetchone(
        "SELECT key FROM idempotency WHERE key = ?",
        (f"{run}:cancel",),
    )
    return row is not None


def ensure_running(store: Store, run_id: str) -> OldStop | None:
    """Raise ``RunCancelled`` before a new step when the run was cancelled. Return the cap stop
    on the run's failed mark, read in the same statement, or None."""

    run = check_run_id(run_id)
    rows = store.fetchall(
        "SELECT key, result, lease_expires_at FROM idempotency WHERE key IN (?, ?)",
        (f"{run}:cancel", f"{run}:failed"),
    )
    if any(row["key"] == f"{run}:cancel" for row in rows):
        raise RunCancelled(run)
    return _as_cap_stop(rows[0]) if rows else None


def stored_cap(store: StoreLike, run_id: str) -> float | None:
    """The spend cap the CLI, the dashboard, and ``run_status`` share. Read-only.

    The first of these cap marks (``record_cap``) that holds a number wins: ``{run}:wrap_cap``,
    the run's ``{run}:spend_cap``, then ``{run}:wrapped_cap`` (the smallest cap a plain ``wrap``
    was checked against) for a run ``run()`` never started. None means the run was given no
    cap.
    A missing table is no cap, a missing SQLite file raises ``UnknownStore``, and any other read
    error propagates.
    """

    if not isinstance(run_id, str) or not run_id.strip():
        return None
    run = run_id.strip()
    reader, owned = _borrow(store, who="stored_cap")
    try:
        return stored_caps(reader, (run,))[run]
    finally:
        if owned:
            reader.close()


def stored_caps(reader: Reader, runs: Sequence[str]) -> dict[str, float | None]:
    """``stored_cap`` of each of ``runs``, from one statement."""

    keys = [
        key for run in runs for key in (f"{run}:wrap_cap", f"{run}:spend_cap", f"{run}:wrapped_cap")
    ]
    marks = ", ".join("?" for _ in keys)
    sql = f"SELECT key, result FROM idempotency WHERE key IN ({marks})"
    caps = {
        str(row["key"]): _cap_amount(_row_body(row["result"]) or {})
        for row in _many(reader, sql, tuple(keys))
    }

    def of(run: str) -> float | None:
        for key in (f"{run}:wrap_cap", f"{run}:spend_cap"):
            if caps.get(key) is not None:
                return caps[key]
        # Every run() start stores {run}:spend_cap, a run given no cap included, and that cap
        # stands: a plain wrapper charging the same run holds only its own calls to its cap.
        return None if f"{run}:spend_cap" in caps else caps.get(f"{run}:wrapped_cap")

    return {run: of(run) for run in runs}


_RESULT = "SELECT result FROM idempotency WHERE key = ?"


def cap_mark(reader: Reader, key: str) -> float | None:
    """The cap the cap mark at ``key`` holds, or None for no mark or one without a number.

    A missing table is no mark.
    """

    row = _one(reader, _RESULT, (key,))
    return None if row is None else _cap_amount(_row_body(row["result"]) or {})


# The cap marks, each ``{"kind": kind, "cap": amount}``: ``{run}:wrap_cap``, the cap a wrapped
# block last opened with; ``{run}:spend_cap``, the cap a ``run()`` start passed (stored without a
# ``cap`` when it passed none); ``{run}:wrapped_cap``, the smallest cap a plain ``wrap`` or a
# ``durable_tool`` outside a block gave the run, with ``by``, the cap each of them gave; and
# ``{head}{tenant}``, the cap a tenant's latest wrapped run was held to, which also keeps
# ``tenant`` and a window's ``per``.
WRAP_CAP = "wrap_cap"
TENANT_CAP = "tenant_cap"
TENANT_CAP_HEAD = "keel|cap|tenant|"


@rerun
def record_cap(
    store: str | os.PathLike[str],
    owner: str,
    cap: float | None,
    *,
    kind: str = WRAP_CAP,
    schema: str | None = None,
    policy: Policy | None = None,
    by: str = "",
) -> None:
    """Store ``cap`` on the ``kind`` cap mark of ``owner``: a run id, or a tenant for
    ``TENANT_CAP``.

    ``WRAP_CAP``: the cap this opening of the wrapped block passed, over any earlier one. A
    restart with a higher or lower ``spend_cap`` holds the run to that cap, as a ``run()``
    start does: model calls use the wrapper's cap, and priced tools read this row.

    ``WRAPPED_CAP``: the smallest cap given to the run (``_smallest_cap``). ``by`` names the
    tool call that gives this one, and a later start of that call replaces its own cap only.
    A plain ``wrap`` names nothing: two wrappers with different caps store the same one
    whichever charges first.

    ``TENANT_CAP``: the cap a wrapped run of the tenant is held to, for the dashboard to show.
    The cap is set in the run's code (a ``Policy``) or the policy file, and a server started
    without that code reads it nowhere else. One row per tenant, written again only when the
    cap changed; None says the tenant's latest run had no cap. Enforcement never reads it.
    """

    if kind == TENANT_CAP:
        owner = owner.strip()
        if not owner:
            return
        key = TENANT_CAP_HEAD + owner
    else:
        run = check_run_id(owner)
        key = f"{run}:wrapped_cap" if kind == WRAPPED_CAP else f"{run}:wrap_cap"
    with (
        open_store(store_path(store, "wrap"), policy=policy, schema=schema) as db,
        db.transaction() as conn,
    ):
        # The transaction holds every other writer off, so the read and the write cannot race.
        _put_cap(conn, key, kind, cap, db.clock().isoformat(), tenant=owner, by=by)


def _put_cap(
    conn: Conn,
    key: str,
    kind: str,
    cap: float | None,
    clock_iso: str,
    *,
    tenant: str = "",
    by: str = "",
) -> None:
    """Write the cap mark at ``key`` in the caller's transaction, as ``record_cap`` says.

    No row is made for a None cap, and a stored one is replaced only when the new one differs.
    """

    amount = None if cap is None else float(cap)
    body: dict[str, object] = {"kind": kind, "cap": amount}
    if kind == TENANT_CAP:
        body["tenant"] = tenant
        if cap is not None and cap_window(cap) != "lifetime":
            body["per"] = cap_window(cap)
    row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
    stored = {} if row is None else _row_body(row["result"]) or {}
    if kind == WRAPPED_CAP and amount is not None:
        body.update(_smallest_cap(stored, amount, by))
    if row is None:
        if cap is not None:
            _insert(conn, key, body, clock_iso)
        return
    held = _cap_amount(stored)
    if kind == WRAPPED_CAP:
        replace = amount is not None and stored != body
    else:
        replace = (held, stored.get("per")) != (amount, body.get("per"))
    if replace:
        conn.execute("UPDATE idempotency SET result = ? WHERE key = ?", (json.dumps(body), key))


def _smallest_cap(stored: Mapping[str, Any], amount: float, by: str) -> dict[str, object]:
    """The ``cap`` and ``by`` of a ``WRAPPED_CAP`` mark once ``by`` has given ``amount``.

    The caps nobody is named for share the entry ``""``, which only goes down: a plain
    ``wrap``'s, and the number of a mark without ``by``, which Keel 0.4.0 and earlier wrote.
    """

    held, given = _cap_amount(stored), stored.get("by")
    caps: dict[str, float] = given if isinstance(given, dict) else {}
    if not caps and held is not None:
        caps = {"": held}
    caps = {**caps, by: amount if by else min(amount, caps.get("", amount))}
    return {"cap": min(caps.values()), "by": caps}


def _cap_amount(body: Mapping[str, Any]) -> float | None:
    """The ``cap`` a stored cap mark holds, or None for one without a number."""

    amount = body.get("cap")
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        return None
    return float(amount)


# ``(run id, input)`` while ``call_task`` runs a task function: the input the request gave,
# which a wrapper the function opens with ``task=`` stores as the run's input.
starting_input: ContextVar[tuple[str, Stored] | None] = ContextVar(
    "keel_starting_input", default=None
)

# The Postgres schema ``call_task`` started a task function in, when it is not the default.
starting_schema: ContextVar[str | None] = ContextVar("keel_starting_schema", default=None)


def refuse_other_schema(what: str) -> None:
    """Refuse a run outside ``run()`` in a task that was started in a named schema.

    A wrapped loop, a ``durable_tool`` and a wait outside ``run()`` take no ``schema=``: they
    store the run in the default schema. Started with ``--schema two`` such a task would
    call and charge the model there, and then nothing that reads schema ``two`` would find
    the run. So it stops before anything is sent or stored.
    """

    named = starting_schema.get()
    if named is not None:
        raise WrapError(
            f"this task was started in schema {named} (--schema, or schema= on the server), "
            f"and {what} stores its run only in the default schema: nothing was sent or "
            "stored. Start the task without a schema, or keep its runs in a database of "
            "their own. Only run() takes schema=call.schema."
        )


@rerun
def record_loop_run(
    store: str,
    run_id: str,
    *,
    tenant: str = "",
    task: str = "",
    input: Mapping[str, Any] | None = None,
    schema: str | None = None,
) -> None:
    """Record the tenant, the task name and the input of a run the loop surface drives.

    They go where ``run()`` records its own: the ``{run}:task`` mark, and for a tenant the
    row that counts the run's spend toward the tenant's cap. ``list_runs``, ``keel runs
    list`` and ``tick`` read the mark. With neither given nothing is written, so a run that
    names no tenant and no task leaves the rows it always did.

    A run keeps the tenant it first recorded: another one raises ``InputMismatch`` and
    changes nothing, as a ``run()`` start with another tenant does. A task name is stored
    once; a later call may leave it out, and one that names another task does not replace it.

    ``input`` is what the run was started with: ``wrap(input=)``, or the input of the request
    a task function is answering (``starting_input``). It is stored once, for a run with a
    task name, so ``tick`` and a later request with no input hand it back in ``Call.input``.
    A later start with another input raises ``InputMismatch``, as ``run()`` does. A run a
    step list drives keeps the input ``run()`` stored.
    """

    tenant, task = tenant.strip(), task.strip()
    run = check_run_id(run_id)
    given: Stored = dict(input) if input else {}
    if not given:
        current = starting_input.get()
        if current is not None and current[0] == run:
            given = dict(current[1])
    if not task:
        given = {}
    if not tenant and not task:
        return
    with Store(store, policy=None, schema=schema) as db, db.transaction() as conn:
        key = f"{run}:task"
        row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
        mark = _row_body(row["result"]) if row is not None else None
        now = db.clock().isoformat()
        if row is None:
            had = _marked_tenant(conn, run)
            if tenant and had is not None and had != tenant:
                raise InputMismatch(run, tenants=(had, tenant))
            body = {
                **{field: value for field, value in task_view(None).items() if field != "host"},
                "kind": "task",
                "name": task,
                "tenant": tenant or had or "",
                "input": given,
            }
            _insert(conn, key, body, now)
        else:
            stored = task_view(mark)
            if tenant and stored["tenant"] != tenant:
                raise InputMismatch(run, tenants=(stored["tenant"], tenant))
            change: dict[str, Any] = {}
            if task and not stored["name"]:
                change["name"] = task
            if given and not stored["steps"]:
                if stored["input"] and stored["input"] != given:
                    raise InputMismatch(run, had_input=True)
                if not stored["input"]:
                    change["input"] = given
            if change and isinstance(mark, dict):
                conn.execute(
                    "UPDATE idempotency SET result = ? WHERE key = ?",
                    (json.dumps({**mark, **change}), key),
                )
        if tenant:
            mark_tenant(conn, tenant, run, now)


def mark_tenant(conn: Conn, tenant: str, run: str, now: str) -> None:
    """Record once that ``run``'s spend counts toward ``tenant``; a later mark changes nothing."""

    key = tenant_key(tenant, run)
    if not _exists(conn, key):
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, '', 'completed', ?, ?)",
            (key, json.dumps({"kind": "tenant", "tenant": tenant}), now),
        )


@rerun
def loop_run_tenant(store: str, run_id: str) -> str:
    """The tenant ``run_id`` is recorded under, or ``""`` when it names none or is new.

    Unlike ``recorded_tenant`` a failed read raises: a tool must not run as no tenant because
    the store was briefly away.
    """

    run = check_run_id(run_id)
    with Store(store, policy=None) as db, db.transaction() as conn:
        row = conn.execute(
            "SELECT result FROM idempotency WHERE key = ?", (f"{run}:task",)
        ).fetchone()
        if row is not None:
            return str(task_view(_row_body(row["result"]))["tenant"] or "")
        return _marked_tenant(conn, run) or ""


@rerun
def open_attempt(
    store: str,
    run_id: str,
    cap: float | None,
    lease_seconds: float = 30.0,
    *,
    task: TaskView | None = None,
    schema: str | None = None,
    policy: Policy | None = None,
) -> tuple[str, int]:
    """Start one run attempt and return its ``(owner, fence)``.

    One transaction drops the drain, draining, failed and open marks, stores this attempt's cap
    (even if lower than the last), moves the run fence, and writes ``{run}:open`` for the new
    owner until ``lease_seconds`` from now. A ``None`` cap keeps any stored number, or else
    writes ``{run}:spend_cap`` without one so the run stays listed. The failed mark is gone
    until this attempt stores its own.

    ``task`` is ``{name, tenant, input, steps}`` for a ``run()`` start. Its input and its step
    list are checked first, in the same transaction (``admit_input``, ``admit_steps``), so a
    start with a different input raises ``InputMismatch``, one that drops a step with stored
    work raises ``TaskChanged``, and none of the above happens. The first start stores the task
    as ``{run}:task``, and each later start stores its step list there. When the run's outcome
    is done and that list has a step left (``unfinished_steps``), the same transaction reopens
    the run (``reopen_run``) and appends ``run_reopened``, so the run reads ``running`` and
    then whatever this start stores, a failure before it reaches the step included.
    """

    run = check_run_id(run_id)
    with (
        open_store(store, policy=policy, schema=schema) as db,
        db.transaction() as conn,
    ):
        _refuse_pruned(conn, run)
        if task is not None:
            _admit_task(conn, run, task, db.clock())
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run}:drain",))
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run}:failed",))
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run}:draining",))
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run}:open",))
        if cap is not None:
            _put_cap(conn, f"{run}:spend_cap", "spend_cap", cap, db.clock().isoformat())
        elif not _exists(conn, f"{run}:spend_cap"):
            _insert(
                conn,
                f"{run}:spend_cap",
                {"kind": "spend_cap"},
                db.clock().isoformat(),
            )
        owner, fence = _bump_fence(conn, run, db.clock().isoformat())
        owner = owner or uuid.uuid4().hex
        if task is not None:
            _reopen_if_listed_step_left(db, conn, run)
        _write_lease(
            conn,
            f"{run}:open",
            owner,
            {"kind": "open", "owner": owner, "fence": fence},
            _expires(db, lease_seconds),
        )
        return owner, fence


def _reopen_if_listed_step_left(db: Store, conn: Conn, run: str) -> None:
    # A start whose list adds a step to a done run may fail before it reaches that step, and
    # then no step reopens the run: it would read done with a step left, and keep the done
    # outcome over the failure this start stores. A start the done outcome refused stays
    # refused: it is older than this one and stalled inside a finished run.
    # A retry mark's steps are left because the retry dropped them, and the start that takes
    # the mark reopens the run (``consume_retry``).
    reader = ConnReader(conn)
    if not outcome_done(reader, run) or _exists(conn, f"{run}:retry_from"):
        return
    left = unfinished_steps(reader, run)
    if left and reopen_run(conn, run, unstamp=False):
        append_reopened(db, conn, run, left[0])


def _admit_task(conn: Conn, run: str, task: TaskView, now: datetime) -> None:
    """Check a start's input, tenant and step list, and store the task mark.

    A run no ``run()`` started before has nothing to check: rows a ``wrap`` or a queue wrote
    under its id are not its steps' work.
    """

    row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (f"{run}:task",)).fetchone()
    mark = (_row_body(row["result"]) if row is not None else None) or {}
    if mark.get(UNTOUCHED):
        given, had = task["input"], task_view(mark)
        if (given and given != had["input"]) or task["tenant"] != had["tenant"]:
            # The first start was refused when it opened and did nothing: this one is first.
            _forget_refused_start(conn, run, mark)
    first = admit_input(conn, run, task["input"])
    row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (f"{run}:task",)).fetchone()
    mark = (_row_body(row["result"]) if row is not None else None) or {}
    stored = task_view(mark)
    tenant = stored["tenant"] if row is not None else _marked_tenant(conn, run)
    if tenant is not None and tenant != task["tenant"]:
        raise InputMismatch(run, tenants=(tenant, task["tenant"]))
    if tenant is not None:
        admit_steps(conn, run, stored["steps"], task["steps"])
    listed: dict[str, Any] = {"steps": list(task["steps"]), "waits": task["waits"]}
    for kind in ("checks", "approvals"):
        if task.get(kind) is not None:
            listed[kind] = task[kind]
    if task.get("host"):
        # Kept from then on: a later start from another host does not take the run back.
        listed["host"] = task["host"]
    if first is not None:
        _insert(
            conn,
            f"{run}:task",
            {"kind": "task", **task, "input": first, **listed, UNTOUCHED: True},
            now.isoformat(),
        )
    elif any(mark.get(field) != value for field, value in listed.items()):
        conn.execute(
            "UPDATE idempotency SET result = ? WHERE key = ?",
            (json.dumps({**mark, **listed}), f"{run}:task"),
        )


def _refuse_pruned(conn: Conn, run: str) -> None:
    """Raise ``RunPruned`` when ``keel runs prune`` removed ``run``: its tombstone is kept."""

    row = conn.execute(_TOMBSTONE, (pruned_key(run),)).fetchone()
    if row is not None:
        raise RunPruned(f"run {run} was pruned{_pruned_on(_buried(row))}; use a new run id")


_TOMBSTONE = "SELECT result FROM idempotency WHERE key = ?"


def _buried(row: Row) -> datetime | None:
    """The moment a tombstone gives, in UTC; None when it cannot be read."""

    try:
        stamp = json.loads(row["result"] or "{}").get("pruned_at")
    except (ValueError, AttributeError):
        return None
    at = as_utc(stamp) if isinstance(stamp, str) else None
    return at.astimezone(UTC) if at is not None else None


def _pruned_on(at: datetime | None) -> str:
    return f" on {at.date()}" if at is not None else ""


def pruned_at(reader: Reader, run: str) -> datetime | None:
    """When ``keel runs prune`` removed ``run``, in UTC; None for a run that was not pruned."""

    row = _one(reader, _TOMBSTONE, (pruned_key(run),))
    return _buried(row) if row is not None else None


def unknown_run(reader: Reader, run: str, but: str = "") -> UnknownRun:
    """The error for a run the store does not hold: that it was pruned and when, or that the
    store never held it. ``but`` is what was not done (``"no label was stored"``)."""

    row = _one(reader, _TOMBSTONE, (pruned_key(run),))
    also = f"; {but}" if but else ""
    if row is None:
        return UnknownRun(f"run {run} is not in this store{also}")
    at = _buried(row)
    err = UnknownRun(f"run {run} was pruned{_pruned_on(at)}; its steps and results are gone{also}")
    err.pruned_at = at
    return err


def _marked_tenant(conn: Conn, run: str) -> str | None:
    """The tenant a run with no task mark recorded, ``""`` for none, or None for a new run.

    Such a run was started before task marks were stored, or was never started: a start
    always writes ``{run}:spend_cap``. Its tenant marks say which tenant it counts toward.
    """

    if not _exists(conn, f"{run}:spend_cap"):
        return None
    rows = conn.execute(
        f"SELECT key FROM idempotency WHERE {KEY_STARTS}", prefix_range(TENANT_HEAD)
    ).fetchall()
    tail = "|" + run
    found = [str(row["key"]) for row in rows if str(row["key"]).endswith(tail)]
    return found[0][len(TENANT_HEAD) : -len(tail)] if found else ""


def admit_input(conn: Conn, run: str, given: Stored) -> Stored | None:
    """Check a start's ``given`` input against the run's; return the input a first start stores.

    None means the run already has its task mark and ``given`` fits it: it is empty (a resume)
    or equal to the stored input. Raises ``InputMismatch`` otherwise. A run with a
    ``{run}:spend_cap`` mark but no task mark was started before inputs were stored: its steps
    saw no input, so it stores ``{}`` and takes none later.
    """

    row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (f"{run}:task",)).fetchone()
    if row is None:
        if not _exists(conn, f"{run}:spend_cap"):
            return given
        stored: Stored = {}
    else:
        mark = _row_body(row["result"]) or {}
        if mark.get(UNTOUCHED):
            # Refused when it opened, before any step ran: the next start replaces the task.
            return None
        stored = task_view(mark)["input"]
    if given and given != stored:
        raise InputMismatch(run, had_input=bool(stored))
    return stored if row is None else None


# On a run's task mark from its first start until a start gets past the grant check and runs
# a step: a run refused when it opened did nothing, so a start with another input or tenant
# replaces it (``_admit_task``) instead of being refused with ``InputMismatch``.
UNTOUCHED = "untouched"


def refuse_new_dots(store: object, run: str, *, schema: str | None = None) -> None:
    """Raise ``ValueError`` when ``run`` is ``.`` or ``..`` and the store holds no such run.

    Every start asks: ``run()``, ``wrap``, and a ``durable_tool`` or a wait outside both. A
    run stored under such a name before the rule starts again, so a retry of it still runs.
    ``store`` is a path or a URL, read without creating it; anything else holds no run.
    """

    if run not in DOT_IDS:
        return
    known = False
    if isinstance(store, (str, os.PathLike)) and store not in ("", ":memory:"):
        try:
            reader = open_readonly(existing_store(store, "run"), schema=schema)
        except UnknownStore:
            reader = None
        if reader is not None:
            try:
                known = run_known(reader, run)
            finally:
                reader.close()
    if not known:
        refuse_dots(run)


def untouched(store: Reader, run_id: str) -> bool:
    """True while the run's task mark says no start has got past the grant check yet."""

    row = _one(store, "SELECT result FROM idempotency WHERE key = ?", (f"{run_id}:task",))
    mark = (_row_body(row["result"]) if row is not None else None) or {}
    return bool(mark.get(UNTOUCHED))


def mark_touched(conn: Conn, run: str) -> None:
    """Drop ``untouched`` from the run's task mark: a start is about to run its steps."""

    row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (f"{run}:task",)).fetchone()
    mark = (_row_body(row["result"]) if row is not None else None) or {}
    if mark.pop(UNTOUCHED, None) is not None:
        conn.execute(
            "UPDATE idempotency SET result = ? WHERE key = ?", (json.dumps(mark), f"{run}:task")
        )


def _forget_refused_start(conn: Conn, run: str, mark: Mapping[str, Any]) -> None:
    """Remove what a start refused when it opened left: its task mark, its denials, its tenant.

    Nothing ran, nothing was charged and no tool was called, so nothing else is stored. The
    ``permission_denied`` events stay in the run's history.
    """

    keys = [f"{run}:task", f"{run}:spend_cap"]
    keys += [f"{run}:{step}:denied" for step in task_view(dict(mark))["steps"]]
    tenant = str(mark.get("tenant") or "")
    if tenant:
        keys.append(tenant_key(tenant, run))
    for key in keys:
        conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))


# The event a start appends when it reopens a done run: ``{step}``, the step it runs anew.
RUN_REOPENED = "run_reopened"

# The event a queue worker appends when a run refused the job's start: ``{error, message}``.
START_REFUSED = "start_refused"


def record_refusal(
    store: str,
    run: str,
    error: str,
    message: str,
    *,
    fence: int,
    schema: str | None = None,
) -> None:
    """Append ``start_refused`` to a run that refused a start it was sent and changed nothing.

    ``message`` must already be scrubbed, and ``fence`` is the run's fence when the start was
    refused. The run's status stays what it was, so this event is the only place the refusal
    is kept.
    """

    with open_store(store, schema=schema) as db:
        now = db.clock()
        EventLog(db).append(
            Event(
                event_id=f"{run}:{START_REFUSED}:{now.isoformat()}:{uuid.uuid4().hex[:8]}",
                entity=run,
                field=START_REFUSED,
                value=json.dumps({"error": error, "message": message, "fence": fence}),
                effective_at=now,
                recorded_at=now,
                source="queue",
            )
        )


@rerun
def refuse_on_done_run(store: str, run_id: str, error: str, message: str) -> bool:
    """Keep a done run done when a later start of it was refused; False for a run not done.

    For a wrapped block that ended with a refusal that called nothing, such as a
    ``StepMismatch`` because the start sent another input. The run's outcome stands, and the
    refusal is appended as ``start_refused``, which the run report lists. ``message`` must
    already be scrubbed.
    """

    run = check_run_id(run_id)
    with Store(store, policy=None) as db, db.transaction() as conn:
        reader = ConnReader(conn)
        if not outcome_stands(reader, run):
            return False
        fence = fence_number(reader, run)
    record_refusal(store, run, error, message, fence=fence)
    return True


def reopen_run(conn: Conn, run: str, *, unstamp: bool = True) -> bool:
    """Drop the run's stored outcome: its failed and done marks, and its run span's verdict.

    A retry that drops checkpoints, and a start that runs a step a done run never ran, call it
    before that step's first call; ``open_attempt`` calls it for a start whose step list has a
    step the done run never ran. The span said the run finished or failed, which is no
    longer true, and a worker that dies in the new attempt never writes another, so without
    this the run would read ``done`` with steps still to run, and a cancel would be refused.
    The record of which start stored the done outcome goes with it (``unstamp_done``), unless
    ``unstamp`` is False: then a start that outcome refused stays refused. Returns whether
    there was an outcome to drop.
    """

    if unstamp:
        unstamp_done(conn, run)
    dropped = 0
    for key in (f"{run}:failed", f"{run}:done"):
        dropped += conn.execute("DELETE FROM idempotency WHERE key = ?", (key,)).rowcount
    try:
        dropped += conn.execute(
            "UPDATE spans SET status = 'stopped' WHERE span_id = ? AND status IN ('ok', 'error')",
            (f"{run}:run",),
        ).rowcount
    except Exception as err:
        if not missing_relation(err):
            raise
    return dropped > 0


@rerun
def reopen_done_run(store: Store, run: str, step: str, reached: Callable[[Conn], bool]) -> bool:
    """Reopen a done run for ``step``, a step it never ran, and append ``run_reopened``.

    One transaction, so the report never shows a reopened run without the step that caused it.
    Two starts can both read the run as done at once. Inside the transaction, ``reached``
    tells whether another start has run ``step`` since: then nothing changes and this returns
    False, and the caller replays it. Otherwise this returns True, and appends the event only
    if it dropped the outcome, which another start may have done already. A start that a later
    start overtook raises ``Fenced`` (``fence_done_run``): the newer start reopens the run if
    its step list wants the step.
    """

    with store.transaction() as conn:
        if reached(conn):
            return False
        fence_done_run(conn, run)
        if not reopen_run(conn, run):
            return True
        append_reopened(store, conn, run, step)
    return True


def append_reopened(store: Store, conn: Conn, run: str, step: str) -> None:
    """Append ``run_reopened`` for ``step`` in ``conn``, the write that ends the done outcome."""

    now = store.clock()
    EventLog(store).append(
        Event(
            event_id=f"{run}:{RUN_REOPENED}:{now.isoformat()}:{uuid.uuid4().hex[:8]}",
            entity=run,
            field=RUN_REOPENED,
            value=json.dumps({"step": step}),
            effective_at=now,
            recorded_at=now,
            source="run",
        ),
        conn=conn,
    )


@rerun
def clear_failed(
    store: str,
    run_id: str,
    *,
    schema: str | None = None,
    policy: Policy | None = None,
) -> None:
    run = check_run_id(run_id)
    with (
        open_store(store, policy=policy, schema=schema) as db,
        db.transaction() as conn,
    ):
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run}:failed",))


@rerun
def mark_failed(
    store: str,
    run_id: str,
    error_type: str,
    *,
    schema: str | None = None,
    policy: Policy | None = None,
    reasons: list[str] | None = None,
    step: str | None = None,
    message: str | None = None,
    checks: list[dict[str, Any]] | None = None,
    keep_done: bool = False,
    cap: dict[str, Any] | None = None,
) -> None:
    """Record why the run stopped, unless a pending wait or a cancel wins. A spend cap's refusal
    is recorded beside a pending wait too, once that wait has its answer.

    Stores the error's type name, and for a ``run()`` step also ``step``, the error
    ``message`` and a failed check's ``reasons``. The caller redacts the credentials it knows
    first; ``store_text`` runs here on every message and reason, whoever the caller is: exact
    known secrets only, no pattern. Every way out masks the mark for display.
    ``checks`` is ``[{step, reasons}]`` for the checks that failed in this attempt. The mark
    keeps the first ``CHECKS_KEPT`` checks, and of each list of reasons the first
    ``REASONS_KEPT``, each cut to ``REASON_LIMIT`` characters. A call that names no step keeps
    a stored mark of the same type, which says more. ``cap`` is a spend cap's refusal as
    fields (``BudgetExceeded.refusal``), which ``tick`` reads instead of the message.

    A ``run()`` start that a later start has overtaken and finished stores nothing
    (``done_by_later_start``): a failure the stalled start read must not mark a done run.
    ``keep_done`` stores nothing when the run's done outcome stands (``outcome_stands``): for a
    caller that holds no fence, such as a queue worker whose task raised after the run
    finished, and for a start whose error came after another start finished the run.
    """

    run = check_run_id(run_id)
    with (
        open_store(store, policy=policy, schema=schema) as db,
        db.transaction() as conn,
    ):
        write_failed(
            conn,
            run,
            error_type,
            db.clock().isoformat(),
            reasons=reasons,
            step=step,
            message=message,
            checks=checks,
            keep_done=keep_done,
            cap=cap,
        )


def write_cap_stop(conn: Conn, run: str, over: BudgetExceeded, now: str, message: str) -> None:
    """Store a cap's refusal of a call outside a block, if the run waited, as for an approval.

    Nothing else says why such a run stopped. The start that takes the answer drops the mark, and
    so does the first paid call that fits the cap (``OldStop``).
    """

    if _wait_rows(ConnReader(conn), run):
        write_failed(conn, run, type(over).__name__, now, message=message, cap=over._stop())


def write_failed(
    conn: Conn,
    run: str,
    error_type: str,
    now: str,
    *,
    reasons: list[str] | None = None,
    step: str | None = None,
    message: str | None = None,
    checks: list[dict[str, Any]] | None = None,
    keep_done: bool = False,
    cap: dict[str, Any] | None = None,
) -> None:
    """Store ``mark_failed``'s mark in the caller's transaction; ``now`` is an ISO time."""

    # A class can be named after a provider key; the caller redacts its tenant's secrets.
    named = str(scrub_result(error_type, []))
    label = "".join(ch for ch in named if ch.isalnum() or ch == "_") or "Exception"
    reader = ConnReader(conn)
    if done_by_later_start(reader, run) or (keep_done and outcome_stands(reader, run)):
        return
    if _exists(conn, f"{run}:cancel"):
        return
    if _pending_wait(conn, run) and (cap is None or _unanswered(conn, run, now)):
        return
    body: dict[str, Any] = {"kind": "failed", "error_type": label[:80]}
    if step is not None:
        body["step"] = step
    if message is not None:
        body["message"] = store_text(message, [], MESSAGE_LIMIT)
    if reasons:
        body["reasons"] = _kept_reasons(reasons)
    if checks:
        body["checks"] = [
            {"step": check["step"], "reasons": _kept_reasons(check["reasons"])}
            for check in checks[:CHECKS_KEPT]
        ]
    kept_cap = _kept_cap(cap)
    if kept_cap is not None:
        body["cap"] = kept_cap
        needs = _cap_needs(cap or {})
        if needs:
            body["needs"] = needs
    payload = json.dumps(body)
    key = f"{run}:failed"
    if step is None:
        row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
        stored = _row_body(row["result"]) if row is not None else None
        if stored and stored.get("error_type") == body["error_type"] and stored.get("step"):
            return
    if _exists(conn, key):
        conn.execute(
            "UPDATE idempotency SET status = 'completed', result = ?, "
            "lease_expires_at = ? WHERE key = ?",
            (payload, now, key),
        )
        return
    conn.execute(
        "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
        "VALUES (?, ?, 'completed', ?, ?)",
        (key, _TOKEN, payload, now),
    )


# The fields of a spend cap's refusal a failed mark keeps, and the words each may hold.
_CAP_KINDS = ("account", "run", "tenant", "provider")
_CAP_WINDOWS = ("lifetime", "day", "month")


def _cap_needs(cap: Mapping[str, Any]) -> dict[str, Any]:
    """What the refused call needs beside its amount, for ``cap_gate``. It is stored beside
    ``cap``, where ``failed_view`` does not show it and an earlier version does not read it.

    ``held`` is what the run's own calls held then, which a new start holds again. ``own`` says
    that code inside a tool gave the cap, and that it is lower than the run's. ``apart`` says
    that the spend is in a second database. ``keep_cap_stop`` adds ``inside``.
    """

    needs = {
        "held": [[str(key), float(cost)] for key, cost in cap.get("held") or ()],
        "own": bool(cap.get("own")),
        "apart": bool(cap.get("apart")),
    }
    return {name: value for name, value in needs.items() if value}


@rerun
def keep_cap_stop(store: str, run_id: str) -> None:
    """Note on the run's cap stop that ``tick`` met the cap again only inside a tool.

    The caps ``tick`` reads before it calls that tool had room, so it would call it on every
    tick. With ``inside`` stored it does not, until a start by hand gets past the cap or stores
    another reason. The reason the run stopped stays as it is.
    """

    key = f"{check_run_id(run_id)}:failed"
    with Store(store, policy=None) as db, db.transaction() as conn:
        row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
        body = _row_body(row["result"]) if row is not None else None
        if body is not None:
            body["needs"] = {**(body.get("needs") or {}), "inside": True}
            conn.execute("UPDATE idempotency SET result = ? WHERE key = ?", (json.dumps(body), key))


def cap_needs(reader: Reader, run: str) -> dict[str, Any]:
    """``_cap_needs`` as the run's failed mark holds it; ``{}`` when it has none."""

    row = reader.fetchone("SELECT result FROM idempotency WHERE key = ?", (f"{run}:failed",))
    needs = (_row_body(row["result"]) or {}).get("needs") if row is not None else None
    return needs if isinstance(needs, dict) else {}


def _kept_cap(cap: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A refusal's fields as stored: a known kind and window, and numbers or None."""

    if not cap or cap.get("kind") not in _CAP_KINDS:
        return None
    window = cap.get("window")
    kept: dict[str, Any] = {
        "kind": cap["kind"],
        "window": window if window in _CAP_WINDOWS else "lifetime",
    }
    for name in ("spent", "amount", "limit"):
        value = cap.get(name)
        number = (
            float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None
        )
        kept[name] = number if number is not None and math.isfinite(number) else None
    return kept


def _kept_reasons(reasons: list[Any]) -> list[str]:
    return [store_text(str(reason), [], REASON_LIMIT) for reason in reasons[:REASONS_KEPT]]


def failed_view(mark: object) -> FailedView | None:
    """The ``{run}:failed`` mark as ``{step, error, message, reasons, checks}``, or None.

    ``error`` is the error's type name, the name a step's ``attempts`` use for it. ``step``
    is None when the mark came from a wrapped
    block, which has no step list. ``checks`` is ``[{step, reasons}]``, one entry per check
    that failed, and empty when the run stopped for another cause. ``cap`` is there for a
    run a spend cap stopped: the refusal's ``{kind, window, spent, amount, limit}``.
    """

    if not isinstance(mark, dict) or mark.get("kind") != "failed":
        return None
    reasons = list(mark.get("reasons") or [])
    one: list[FailedCheck] = [{"step": mark.get("step"), "reasons": reasons}] if reasons else []
    view: FailedView = {
        "step": mark.get("step"),
        "error": mark.get("error_type"),
        "message": mark.get("message") or "",
        "reasons": reasons,
        "checks": list(mark.get("checks") or one),
    }
    cap = _kept_cap(mark.get("cap")) if isinstance(mark.get("cap"), dict) else None
    if cap is not None:
        view["cap"] = cap
    return view


def stopped_by_cap(failed: FailedView | None) -> bool:
    """True for the stored failure of a run that stopped because a call did not fit a spend cap.

    That is a ``BudgetExceeded`` on the failed mark. ``tick`` starts such a run again once
    the cap has room (``keel.runtime.cap_gate``).
    """

    return failed is not None and failed["error"] == "BudgetExceeded"


def stopped_by_limit(failed: FailedView | None) -> bool:
    """True for the stored failure of a run that stopped at a loop limit (``LoopLimit``).

    ``tick`` does not start such a run again: its counts are stored, so the next call would
    be refused too. Raise the limit and start it yourself.
    """

    return failed is not None and failed["error"] == "LoopLimit"


def task_view(mark: object) -> TaskView:
    """The ``{run}:task`` mark as a ``TaskView``; a run without one has no input and no steps."""

    if not isinstance(mark, dict) or mark.get("kind") != "task":
        return {"name": "", "tenant": "", "input": {}, "steps": [], "waits": [], "host": ""}
    given, steps = mark.get("input"), mark.get("steps")
    waits, checks, approvals = mark.get("waits"), mark.get("checks"), mark.get("approvals")
    return {
        "name": str(mark.get("name") or ""),
        "tenant": str(mark.get("tenant") or ""),
        "input": given if isinstance(given, dict) else {},
        "steps": [str(step) for step in steps] if isinstance(steps, list) else [],
        "waits": [str(step) for step in waits] if isinstance(waits, list) else [],
        "checks": [str(step) for step in checks] if isinstance(checks, list) else None,
        "approvals": [str(step) for step in approvals] if isinstance(approvals, list) else None,
        "host": str(mark.get("host") or ""),
    }


def stored_task(reader: Reader, run_id: str) -> TaskView:
    """Read ``run_id``'s task name, tenant and input from ``reader``, as ``task_view`` gives it."""

    row = _one(reader, "SELECT result FROM idempotency WHERE key = ?", (f"{run_id}:task",))
    return task_view(_row_body(row["result"]) if row is not None else None)


def recorded_tenant(store: str, run_id: str, *, schema: str | None = None) -> str | None:
    """The tenant ``run_id``'s first start recorded, or None when no tenant can be read.

    Called while answering another error, to scrub that error with the run's own tenant's
    secrets. A store that is missing, unreachable or refuses the read gives None: the caller
    then applies only Keel's own patterns, and the error it is answering is not replaced.
    """

    view = recorded_task(store, run_id, schema=schema)
    return None if view is None else view["tenant"]


def recorded_task(store: str, run_id: str, *, schema: str | None = None) -> TaskView | None:
    """What ``run_id``'s first start recorded (name, tenant, input), or None.

    None when the run has no task row, or the store is missing, unreachable or refuses the
    read: the same rule as ``recorded_tenant``, which reads its tenant from here.
    """

    try:
        with open_readonly(store, schema=schema) as reader:
            row = _one(reader, "SELECT result FROM idempotency WHERE key = ?", (f"{run_id}:task",))
    except Exception:
        return None
    mark = _row_body(row["result"]) if row is not None else None
    if not isinstance(mark, dict) or mark.get("kind") != "task":
        return None
    return task_view(mark)


# Test seam: pauses after the caller decided to drain and before the write.
_before_mark_queued: Callable[[], None] | None = None
# run id -> (owner, fence); a single slot would let the latest bind win.
_RUN_FENCES: ContextVar[dict[str, tuple[str, int]] | None] = ContextVar(
    "keel_run_fences", default=None
)
_FENCE_STAMP: ContextVar[object | None] = ContextVar("keel_run_fences_stamp", default=None)


class _FenceToken:
    """Restores one run's fence without touching another run's."""

    def __init__(self, run_id: str, previous: tuple[str, int] | None) -> None:
        self.run_id = run_id
        self.previous = previous


def bind_fence(owner: str, fence: int, run_id: str | None = None) -> _FenceToken:
    """Remember this task's fence for ``run_id`` (per run) for ``mark_queued`` to check."""

    key = run_id or ""
    table = local_table(_RUN_FENCES, _FENCE_STAMP)
    previous = table.get(key)
    table[key] = (owner, int(fence))
    return _FenceToken(key, previous)


def reset_fence(token: _FenceToken | None) -> None:
    if token is None:
        return
    table = local_table(_RUN_FENCES, _FENCE_STAMP)
    if token.previous is None:
        table.pop(token.run_id, None)
    else:
        table[token.run_id] = token.previous


def fence_for(run_id: str) -> tuple[str, int] | None:
    return local_table(_RUN_FENCES, _FENCE_STAMP).get(run_id)


def outcome_done(reader: Reader, run: str) -> bool:
    """True when the run's stored outcome is done.

    That is a run span with status ``ok``, which ``run()`` writes when every step finished, or
    the ``{run}:done`` mark a wrapped block writes when it returns. The status a reader derives
    is not used: a live open mark of a start that only replays the run, or a row a stale
    worker wrote, can change it while the outcome stands. ``reopen_run`` drops both, so a
    ``retry_from`` that the next start takes, and a start that runs a step the done run never
    reached, end it.
    """

    if _one(reader, "SELECT 1 FROM idempotency WHERE key = ?", (f"{run}:done",)) is not None:
        return True
    row = _one(reader, "SELECT status FROM spans WHERE span_id = ?", (f"{run}:run",))
    return row is not None and row["status"] == "ok"


def unfinished_steps(reader: Reader, run: str) -> list[str]:
    """The steps of the run's newest step list that have not run, in list order.

    The list is the one the newest start stored on ``{run}:task`` (``open_attempt``), which may
    be longer than an older start's. A step has run when its checkpoint is stored, its wait
    began, or its ``when`` answered False. A run with no step list, such as a wrapped block,
    has none. One statement.
    """

    head = f"{run}:"
    task = f"{run}:task"
    rows = _many(
        reader,
        "SELECT key, status, CASE WHEN key = ? OR substr(key, length(key) - 4) = ':when' "
        f"THEN result END AS result FROM idempotency WHERE {KEY_STARTS}",
        (task, *prefix_range(head)),
    )
    found = {str(row["key"]): row for row in rows}
    steps = task_view(_row_body(found[task]["result"]) if task in found else None)["steps"]
    left: list[str] = []
    for name in steps:
        checkpoint = found.get(f"{head}{name}")
        if checkpoint is not None and checkpoint["status"] == "completed":
            continue
        if wait_key(run, name, 0) in found:
            continue
        when = found.get(when_key(run, name))
        answer = _row_body(when["result"]) if when is not None else None
        if answer is not None and not answer.get("run"):
            continue
        left.append(name)
    return left


def outcome_stands(reader: Reader, run: str) -> bool:
    """True when the run's stored outcome is done and its newest step list has nothing left.

    A done outcome with a step left is one an older start stored over a newer start's longer
    list, or one stored before a retry sent a step back: a drain hands such a run on.
    """

    return outcome_done(reader, run) and not unfinished_steps(reader, run)


def done_by_later_start(reader: Reader, run_id: str) -> bool:
    """True when a later start has overtaken this thread's start of ``run_id`` and finished it.

    That is a done outcome stored by a fence newer than the one this thread holds
    (``stamp_done``). A start that only replays the done run moves the fence but stores no
    outcome, so it overtakes nobody, and a start whose step list has a step the run never
    reached reopens it when it opens (``open_attempt``). A writer reads this inside its own
    transaction, and both stores serialize write transactions, so the write that follows
    cannot land after the later start records done.
    Code with no fence bound for the run is never overtaken.
    """

    bound = fence_for(run_id)
    if bound is None:
        return False
    newer = _one(
        reader,
        "SELECT 1 FROM run_fence WHERE run_id = ? AND fence > ?",
        (done_fence_key(run_id), bound[1]),
    )
    return newer is not None


def done_fence_key(run: str) -> str:
    """The ``run_fence`` row that holds the fence which stored ``run``'s done outcome.

    A run id has no ``:`` (``check_run_id``), so this key is never a run's own row.
    """

    return f"{run}:done"


def stamp_done(conn: Conn, run: str) -> None:
    """Record in ``conn`` that this thread's fence stored ``run``'s done outcome.

    Call it only where the outcome is written or changes to done: a start that replays a done
    run writes no outcome and leaves the record as it is. With no fence bound, the run's
    current fence is recorded.
    """

    bound = fence_for(run)
    owner, fence = bound if bound is not None else _read_fence(conn, run)
    key = done_fence_key(run)
    updated = conn.execute(
        "UPDATE run_fence SET owner = ?, fence = ? WHERE run_id = ?", (owner, fence, key)
    ).rowcount
    if not updated:
        conn.execute(
            "INSERT INTO run_fence (run_id, owner, fence) VALUES (?, ?, ?)", (key, owner, fence)
        )


def unstamp_done(conn: Conn, run: str) -> None:
    """Clear the record of who stored ``run``'s done outcome, in the write that ends it.

    Fence 0 is older than every start's (``open_attempt`` gives the first start fence 1), so a
    cleared record refuses nobody. The row stays: the writer role may not delete from
    ``run_fence``.
    """

    conn.execute(
        "UPDATE run_fence SET owner = NULL, fence = 0 WHERE run_id = ?", (done_fence_key(run),)
    )


def fence_done_run(conn: Conn, run_id: str) -> None:
    """Raise ``Fenced`` when a later start overtook this one and finished the run, in ``conn``.

    Every write a ``run()`` start makes after its steps begin calls this in the write's own
    transaction: what this start read before it stalled must not drop the passes the later
    start stored, open a wait, store a decision, a checkpoint or a failure, or replace the
    outcome. A run that reads done stays done until an operator sends it back. An error this
    start was handling becomes the cause, so the failure it found stays on the exception.
    """

    if done_by_later_start(ConnReader(conn), run_id):
        _refuse_overtaken(run_id)


def done_guard(run_id: str) -> WriteGuard | None:
    """``fence_done_run`` as a condition a write's own statement checks, or None with no fence.

    Bound to the fence this thread holds now: a start's fence does not change while it runs.
    A model call on a thread or event loop the step started holds none of its own, and uses the
    fence its live step carries.
    """

    bound = fence_for(run_id)
    if bound is None:
        live = current_live_step()
        if live is not None and live.run_id == run_id:
            bound = live.fence
    if bound is None:
        return None
    return WriteGuard(
        _NOT_OVERTAKEN,
        (done_fence_key(run_id), bound[1]),
        functools.partial(_refuse_overtaken, run_id),
    )


_NOT_OVERTAKEN = "NOT EXISTS (SELECT 1 FROM run_fence WHERE run_id = ? AND fence > ?)"


def _refuse_overtaken(run_id: str) -> NoReturn:
    raise Fenced(f"{run_id}:run") from sys.exception()


@rerun
def clear_queued(store: str, run_id: str) -> tuple[str, int]:
    """Drop the drain marks and move the run fence in one transaction; return the new owner."""

    run = check_run_id(run_id)
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run}:drain",))
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run}:draining",))
        owner, fence = _bump_fence(conn, run, db.clock().isoformat())
        return owner or uuid.uuid4().hex, fence


@rerun
def mark_draining(
    store: str,
    run_id: str,
    *,
    owner: str,
    fence: int,
    lease_seconds: float,
    schema: str | None = None,
    policy: Policy | None = None,
) -> None:
    """Mark this run as inside a SIGTERM or SIGINT grace for ``lease_seconds``.

    Only the current fence holder writes, and a cancelled, failed or queued run, or one whose
    done outcome stands (``outcome_stands``), is left alone. ``mark_queued`` later replaces the
    mark.
    """

    store = _require_path(store, who="mark_draining")
    run = check_run_id(run_id)
    with (
        open_store(store, policy=policy, schema=schema) as db,
        db.transaction() as conn,
    ):
        if not _holds_fence(conn, run, owner, fence):
            return
        if (
            _exists(conn, f"{run}:cancel")
            or _exists(conn, f"{run}:failed")
            or outcome_stands(ConnReader(conn), run)
            or _exists(conn, f"{run}:drain")
        ):
            return
        _write_lease(
            conn,
            f"{run}:draining",
            owner,
            {"kind": "draining", "owner": owner, "fence": fence},
            _expires(db, lease_seconds),
        )


def renew_open(
    store: str,
    run_id: str,
    *,
    owner: str,
    fence: int,
    lease_seconds: float,
    schema: str | None = None,
    policy: Policy | None = None,
) -> None:
    """Extend this fence holder's existing open and draining marks when their leases are short.

    A fresh lease is left alone so a poll does not rewrite the row.
    """

    store = _require_path(store, who="renew_open")
    if float(lease_seconds) <= 0:
        return
    with open_store(store, policy=policy, schema=schema) as db:
        renew_open_in(db, run_id, owner=owner, fence=fence, lease_seconds=lease_seconds)


@rerun
def renew_open_in(db: Store, run_id: str, *, owner: str, fence: int, lease_seconds: float) -> None:
    """``renew_open`` on a store the caller has open, such as the run's own.

    Opening a store checks its catalog, which waits for the catalog lock; a heartbeat that
    renews a lease must not wait behind that.
    """

    run = check_run_id(run_id)
    if float(lease_seconds) <= 0:
        return
    threshold = max(float(lease_seconds) / 3, 0.05)
    with db.transaction() as conn:
        if not _holds_fence(conn, run, owner, fence):
            return
        now = _now()
        for kind in ("open", "draining"):
            key = f"{run}:{kind}"
            row = conn.execute(
                "SELECT token, lease_expires_at FROM idempotency WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None or str(row["token"] or "") != owner:
                continue
            if not _lease_is_short(row["lease_expires_at"], now, threshold):
                continue
            _write_lease(
                conn,
                key,
                owner,
                {"kind": kind, "owner": owner, "fence": fence},
                _expires(db, lease_seconds),
            )


@rerun
def clear_open(
    store: str,
    run_id: str,
    *,
    owner: str,
    fence: int,
    schema: str | None = None,
    policy: Policy | None = None,
    refused: bool = False,
) -> None:
    """Drop this attempt's open mark only while it holds the fence, so a stale ``finally`` cannot
    remove a later attempt's mark.

    ``refused`` is for a start that found a step held (``LeaseHeld``) and ran nothing. Its
    open mark took the place of the holder's, so it is left in place, expired, instead of
    dropped: when the holder is dead, the run reads ``interrupted`` once the step's lease
    runs out, as it would have with no second start, and ``tick`` continues it.
    """

    store = _require_path(store, who="clear_open")
    run = check_run_id(run_id)
    with (
        open_store(store, policy=policy, schema=schema) as db,
        db.transaction() as conn,
    ):
        if not _holds_fence(conn, run, owner, fence):
            return
        if refused:
            conn.execute(
                "UPDATE idempotency SET lease_expires_at = ? WHERE key = ?",
                (_now().isoformat(), f"{run}:open"),
            )
            return
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run}:open",))


@rerun
def open_block(
    store: str, run_id: str, lease_seconds: float, *, cap: float | None = None
) -> tuple[str, OldStop | None]:
    """Write ``{run}:open`` for a wrapped block that is starting; return its owner token and the
    cap stop an earlier start left on the run, or None.

    The mark says a process is driving the run, until ``lease_seconds`` from now; the block
    renews it (``renew_block``) and expires it as it ends (``close_block``). A process that
    dies leaves it to run out, and the run then reads ``interrupted`` instead of ``running``.
    A mark another block still holds is left alone and the token is ``""``: that block's
    process owns the run's status, and this one is about to find its step held.

    ``cap`` is the cap this opening passed (``record_cap`` with ``WRAP_CAP``). It is stored in
    the same transaction as the open mark, so a process killed while the block opens leaves
    either no run or one that reads ``running`` and then ``interrupted``, never a cap mark
    alone. A ``retry_from`` mark is taken here too (``take_retry``): the block opening is the
    run starting again.
    """

    run = check_run_id(run_id)
    owner = uuid.uuid4().hex
    with Store(store, policy=None) as db, db.transaction() as conn:
        stop = _cap_stop(conn, run)
        if cap is not None:
            _put_cap(conn, f"{run}:wrap_cap", WRAP_CAP, cap, db.clock().isoformat())
        key = f"{run}:open"
        row = conn.execute(
            "SELECT token, lease_expires_at FROM idempotency WHERE key = ?", (key,)
        ).fetchone()
        if row is not None:
            expires = as_utc(row["lease_expires_at"])
            if expires is not None and expires > _now():
                return "", stop
        take_retry(conn, run)
        # A drain handed the run on, and this block is the start that takes it.
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run}:drain",))
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run}:draining",))
        _write_lease(
            conn,
            key,
            owner,
            {"kind": "open", "owner": owner, "block": True},
            _expires(db, lease_seconds),
        )
    return owner, stop


def _cap_stop(conn: Conn, run: str) -> OldStop | None:
    """The run's failed mark when a spend cap's refusal is on it, else None."""

    row = conn.execute(
        "SELECT key, result, lease_expires_at FROM idempotency WHERE key = ?", (f"{run}:failed",)
    ).fetchone()
    return None if row is None else _as_cap_stop(row)


def _as_cap_stop(row: Row) -> OldStop | None:
    failed = failed_view(_row_body(row["result"]))
    if failed is None or not stopped_by_cap(failed):
        return None
    refused = failed.get("cap") or {}
    amount = None if refused.get("kind") == "provider" else refused.get("amount")
    return OldStop(
        str(row["key"]),
        str(row["result"]),
        str(row["lease_expires_at"]),
        float(amount) if isinstance(amount, int | float) else None,
    )


def take_retry(conn: Conn, run: str) -> bool:
    """Drop the ``{run}:retry_from`` mark of a run no step list drives; True when one went.

    ``retry_from`` on a wrapped loop's run has already dropped the call's own rows, so the
    mark only says the run has not started again yet. A wrapped block that opens, or a
    ``durable_tool`` that starts the run with no block, is that start. A run that stores a
    step list keeps its mark for ``run()``, which reads which steps to drop from it
    (``consume_retry``).
    """

    key = f"{run}:retry_from"
    if not _exists(conn, key) or stored_task(ConnReader(conn), run)["steps"]:
        return False
    conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))
    return True


@rerun
def start_loop_run(store: str, run_id: str, *, schema: str | None = None) -> None:
    """``take_retry`` for a run a ``durable_tool`` drives outside any block."""

    run = check_run_id(run_id)
    with Store(store, policy=None, schema=schema) as db:
        if db.fetchone("SELECT 1 FROM idempotency WHERE key = ?", (f"{run}:retry_from",)) is None:
            return
        with db.transaction() as conn:
            take_retry(conn, run)


@rerun
def renew_block(store: str, run_id: str, owner: str, lease_seconds: float) -> None:
    """Extend a wrapped block's open mark while ``owner`` still holds it."""

    run = check_run_id(run_id)
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(
            "UPDATE idempotency SET lease_expires_at = ? WHERE key = ? AND token = ?",
            (_expires(db, lease_seconds), f"{run}:open", owner),
        )


@rerun
def close_block(store: str, run_id: str, owner: str) -> None:
    """Expire a wrapped block's open mark as the block ends, while ``owner`` still holds it.

    The mark stays, expired: a block that stored how the run ended reads by that, and one
    that stored nothing (its step was held by another process) reads ``interrupted`` once no
    step is held.
    """

    run = check_run_id(run_id)
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(
            "UPDATE idempotency SET lease_expires_at = ? WHERE key = ? AND token = ?",
            (_now().isoformat(), f"{run}:open", owner),
        )


@rerun
def mark_queued(
    store: str,
    run_id: str,
    *,
    owner: str | None = None,
    fence: int | None = None,
    schema: str | None = None,
    policy: Policy | None = None,
) -> None:
    """Mark that the worker drained so another worker can take the run (not a cancel or failure).

    A cancelled or failed run keeps its mark, and a run whose done outcome stands
    (``outcome_stands``) gets none: the current fence holder may be a start that opened before
    an older one finished the run. A done outcome with a step of the newest step list left
    does not stand, so the mark is stored and the run is handed on. With ``owner`` and
    ``fence`` (passed or bound by ``bind_fence``), the fence check, the draining-mark delete and
    the insert share one transaction, so a stale drainer writes nothing.
    """

    store = _require_path(store, who="mark_queued")
    hook = _before_mark_queued
    if hook is not None:
        hook()
    run = check_run_id(run_id)
    if owner is None and fence is None:
        bound = fence_for(run)
        if bound is not None:
            owner, fence = bound
    with (
        open_store(store, policy=policy, schema=schema) as db,
        db.transaction() as conn,
    ):
        if owner is not None or fence is not None:
            current_owner, current_fence = _read_fence(conn, run)
            if current_owner != owner or current_fence != fence:
                return
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run}:draining",))
        if (
            _exists(conn, f"{run}:cancel")
            or _exists(conn, f"{run}:failed")
            or outcome_stands(ConnReader(conn), run)
            or _exists(conn, f"{run}:drain")
        ):
            return
        _insert(
            conn,
            f"{run}:drain",
            {"kind": "drain", "owner": owner, "fence": fence},
            db.clock().isoformat(),
        )


def _read_fence(conn: Conn, run: str) -> tuple[str | None, int]:
    row = conn.execute(
        "SELECT owner, fence FROM run_fence WHERE run_id = ?",
        (run,),
    ).fetchone()
    if row is None:
        return None, 0
    owner = row["owner"]
    return (str(owner) if owner else None), int(row["fence"] or 0)


def _bump_fence(conn: Conn, run: str, clock_iso: str) -> tuple[str | None, int]:
    del clock_iso
    _owner, fence = _read_fence(conn, run)
    owner = uuid.uuid4().hex
    fence = int(fence) + 1
    if _owner is None and fence == 1:
        conn.execute(
            "INSERT INTO run_fence (run_id, owner, fence) VALUES (?, ?, ?)",
            (run, owner, fence),
        )
    else:
        conn.execute(
            "UPDATE run_fence SET owner = ?, fence = ? WHERE run_id = ?",
            (owner, fence, run),
        )
    return owner, fence


@rerun
def mark_done(store: str, run_id: str) -> None:
    """Mark the block returned and drop any failed mark, unless a cancel or pending wait wins.

    A new done mark records the fence that stored it (``stamp_done``).
    """

    run = check_run_id(run_id)
    with Store(store, policy=None) as db, db.transaction() as conn:
        if _exists(conn, f"{run}:cancel") or _pending_wait(conn, run):
            return
        if not _exists(conn, f"{run}:done"):
            _insert(
                conn,
                f"{run}:done",
                {"kind": "done"},
                db.clock().isoformat(),
            )
            stamp_done(conn, run)
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run}:failed",))


def _pending_wait(conn: Conn, run: str) -> bool:
    return any(
        payload.get("status") == "pending" for payload, _at in _wait_rows(ConnReader(conn), run)
    )


def _unanswered(conn: Conn, run: str, now: str) -> bool:
    """True while a pending wait has no answer and its deadline has not passed."""

    rows = _status_rows(ConnReader(conn), run)
    bodies = {str(row["key"]): _row_body(row["result"]) for row in rows if row["result"]}
    return any(
        body.get("status") == "pending"
        and not wait_due(body, bodies.get(_signal_of(run, key)), datetime.fromisoformat(now))
        for key, body in bodies.items()
        if body is not None and wait_name(run, key) is not None
    )


def run_known(reader: Reader, run: str) -> bool:
    """True when the store holds evidence that ``run`` started.

    Evidence is a row, span, spend row or event of the run's own. A signal stored ahead
    of the run and a label are not: neither shows that the run ever started.
    """

    head, early = f"{run}:", f"{run}:signal:"
    checks: tuple[tuple[str, Params], ...] = (
        (
            f"SELECT 1 FROM idempotency WHERE {KEY_STARTS} AND substr(key, 1, ?) <> ? LIMIT 1",
            (*prefix_range(head), len(early), early),
        ),
        ("SELECT 1 FROM spans WHERE trace_id = ? LIMIT 1", (run,)),
        ("SELECT 1 FROM spend WHERE run_id = ? LIMIT 1", (run,)),
        ("SELECT 1 FROM events WHERE entity = ? AND field <> 'label' LIMIT 1", (run,)),
    )
    return any(_one(reader, sql, params) is not None for sql, params in checks)


def fence_number(reader: Reader, run: str) -> int:
    """The run's fence, 0 for a run with none: every start ``open_attempt`` admits moves it."""

    row = _one(reader, "SELECT fence FROM run_fence WHERE run_id = ?", (run,))
    return 0 if row is None else int(row["fence"])


def refusal_stands(reader: Reader, run: str, seq: int, refusal: Mapping[str, Any]) -> bool:
    """False once a start was admitted after the ``start_refused`` event at ``seq``.

    A start was admitted when the run fence moved past the one ``refusal`` recorded, a try
    was recorded after it, or the run's open mark is live. A refusal stored before refusals
    kept the fence is judged by the last two.
    """

    fence = refusal.get("fence")
    if isinstance(fence, int) and fence_number(reader, run) > fence:
        return False
    tried = _one(
        reader,
        "SELECT 1 FROM events WHERE entity = ? AND field = ? AND seq > ? LIMIT 1",
        (run, "step_attempt", seq),
    )
    if tried is not None:
        return False
    row = _one(reader, "SELECT lease_expires_at FROM idempotency WHERE key = ?", (f"{run}:open",))
    expires = as_utc(row["lease_expires_at"]) if row is not None else None
    return expires is None or expires <= _now()


def _wait_rows(store: Reader, run: str) -> list[tuple[dict[str, Any], object]]:
    """This run's ``(body, lease_expires_at)`` wait rows, by key."""

    head = run + ":wait:"
    rows = _many(
        store,
        f"SELECT key, result, lease_expires_at FROM idempotency WHERE {KEY_STARTS} ORDER BY key",
        prefix_range(head),
    )
    found = []
    for row in rows:
        payload = _row_body(row["result"])
        if payload is not None and wait_name(run, str(row["key"])) is not None:
            found.append((payload, row["lease_expires_at"]))
    return found


def _exists(conn: Conn, key: str) -> bool:
    return conn.execute("SELECT key FROM idempotency WHERE key = ?", (key,)).fetchone() is not None


def _insert(conn: Conn, key: str, payload: dict[str, Any], clock_iso: str) -> None:
    conn.execute(
        "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
        "VALUES (?, ?, 'completed', ?, ?)",
        (key, _TOKEN, json.dumps(payload), clock_iso),
    )


def _write_lease(conn: Conn, key: str, owner: str, payload: dict[str, Any], expires: str) -> None:
    body = json.dumps(payload)
    row = conn.execute("SELECT key FROM idempotency WHERE key = ?", (key,)).fetchone()
    if row is None:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, ?, 'completed', ?, ?)",
            (key, owner, body, expires),
        )
        return
    conn.execute(
        "UPDATE idempotency SET token = ?, result = ?, lease_expires_at = ? WHERE key = ?",
        (owner, body, expires, key),
    )


def _expires(db: Store, lease_seconds: float) -> str:
    seconds = float(lease_seconds)
    if seconds < 0:
        seconds = 0.0
    del db
    return (_now() + timedelta(seconds=seconds)).isoformat()


def _now() -> datetime:
    """The clock open and draining leases are stamped and read with."""

    return utcnow()


def _lease_is_short(raw: object, now: datetime, threshold: float) -> bool:
    if not raw:
        return True
    try:
        expires = datetime.fromisoformat(str(raw))
    except ValueError:
        return True
    if expires.tzinfo is None:
        return True
    return expires - now <= timedelta(seconds=threshold)


def _holds_fence(conn: Conn, run: str, owner: str, fence: int) -> bool:
    current_owner, current_fence = _read_fence(conn, run)
    return current_owner == owner and current_fence == int(fence)


def _require_path(store: object, *, who: str) -> str:
    """Writers open their own connection, so a ``Store`` is refused."""

    return store_path(store, who)


class ConnReader:
    def __init__(self, conn: Conn) -> None:
        self._conn = conn

    def fetchone(self, sql: str, params: Params = ()) -> Row | None:
        return self._conn.execute(sql, params).fetchone()

    def fetchall(self, sql: str, params: Params = ()) -> list[Row]:
        return self._conn.execute(sql, params).fetchall()


def _borrow(store: StoreLike, *, who: str) -> tuple[Store | ReadStore, bool]:
    """A reader, and True when this call opened a path read-only and the caller must close it."""

    if isinstance(store, (Store, ReadStore)):
        return store, False
    if store == ":memory:":
        raise TypeError(f"{who} store must be a Store or a database path, not {store!r}")
    return open_readonly(existing_store(store, who)), True


def _one(store: Reader, sql: str, params: Params) -> Row | None:
    try:
        return store.fetchone(sql, params)
    except Exception as err:
        if missing_relation(err):
            return None
        raise


def _many(store: Reader, sql: str, params: Params) -> list[Row]:
    try:
        return list(store.fetchall(sql, params))
    except Exception as err:
        if missing_relation(err):
            return []
        raise


def reads_done(
    store: str,
    run_id: str,
    *,
    schema: str | None = None,
    policy: Policy | None = None,
) -> bool:
    """Return True when the run reads ``done`` now; a store that cannot be read is False."""

    try:
        with open_store(store, policy=policy, schema=schema) as db:
            return view_run(db, check_run_id(run_id)).status == "done"
    except Exception:
        return False


def control_kwargs(app: _Settings) -> ControlKwargs:
    """The store arguments every mark below takes, read off a run's settings."""

    return {"schema": app.schema, "policy": app.policy}
