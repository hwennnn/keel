"""Pause a wrapped run until another process signals it.

``wait_for`` is a checkpoint on the tool-step idempotency table. The first time a run reaches an
occurrence it writes a pending row and raises ``RunSuspended`` without polling, so the process can
exit. ``signal`` appends a JSON payload to the name's queue; the n-th wait of a name binds the n-th
signal and records the binding, so a replay returns the same payload.

Each start without a signal raises ``RunSuspended`` again. Once the deadline passes with no
signal, the timeout is recorded and ``WaitTimedOut`` raised. The signal read and that write share
one write transaction, so a signal that commits first beats the deadline, and a later one is
refused for that occurrence only. Model and ``durable_tool`` calls before the wait replay, but
uncheckpointed work runs at least once. A wait reserves no spend.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, TypeGuard, TypeVar, overload

from keel._clock import utcnow
from keel.api import JSON, Step
from keel.errors import (
    RunCancelled,
    RunSuspended,
    SignalConflict,
    ToolResultError,
    WaitTimedOut,
)
from keel.runtime.control import (
    ConnReader,
    expired,
    fence_done_run,
    refuse_new_dots,
    refuse_other_schema,
    stored_task,
    view_run,
    wait_due,
)
from keel.runtime.keys import check_name, check_run_id, packed, signal_key, wait_key
from keel.runtime.tool_run import ToolRun, stopping, tool_run
from keel.store.db import Store, open_made
from keel.store.dialect import KEY_STARTS, is_postgres, missing_relation, prefix_range, store_path
from keel.store.idempotency import put_completed
from keel.store.patience import rerun
from keel.store.readonly import open_readonly
from keel.store.types import Conn, Row

_TOKEN = "wait"
T = TypeVar("T")

# Test seam: runs inside the outcome transaction, after the rows lock and before the write.
before_outcome: Callable[[object], None] | None = None


# A payload read back is the JSON ``signal`` stored: the caller knows its shape, so ``Any``.
@overload
def wait_for(
    name: str,
    *,
    timeout: float | None = None,
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    decode: None = None,
) -> Any: ...
@overload
def wait_for(
    name: str,
    *,
    timeout: float | None = None,
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    decode: Callable[[Any], T],
) -> T: ...
def wait_for(
    name: str,
    *,
    timeout: float | None = None,
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    decode: Callable[[Any], Any] | None = None,
) -> Any:
    """Return the payload bound to the next ``name`` occurrence, or make the run wait for one.

    Each call inside one ``wrap_messages`` / ``wrap_openai`` block is the next occurrence; a new
    block, or ``store`` and ``run_id`` with no open run, restarts at the first occurrence as a new
    process would. Reaching an occurrence the first time records a pending row and raises
    ``RunSuspended`` instead of sleeping; ``timeout`` counts seconds from that moment.

    A wait and an approval of one run need two names: the name of an approval raises
    ``SignalConflict``, and its decision is not returned.
    """

    return _wait(name, timeout=timeout, store=store, run_id=run_id, decode=decode)


@overload
async def wait_for_async(
    name: str,
    *,
    timeout: float | None = None,
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    decode: None = None,
) -> Any: ...
@overload
async def wait_for_async(
    name: str,
    *,
    timeout: float | None = None,
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    decode: Callable[[Any], T],
) -> T: ...
async def wait_for_async(
    name: str,
    *,
    timeout: float | None = None,
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    decode: Callable[[Any], Any] | None = None,
) -> Any:
    """Await the same wait as ``wait_for`` from a coroutine."""

    return _wait(name, timeout=timeout, store=store, run_id=run_id, decode=decode)


@overload
def signal(
    store: str | os.PathLike[str],
    run_id: str,
    name: str,
    payload: JSON,
    *,
    encode: None = None,
    occurrence: int | None = None,
    step: str | None = None,
    signal_id: str | None = None,
    schema: str | None = None,
) -> None: ...
@overload
def signal(
    store: str | os.PathLike[str],
    run_id: str,
    name: str,
    payload: T,
    *,
    encode: Callable[[T], JSON],
    occurrence: int | None = None,
    step: str | None = None,
    signal_id: str | None = None,
    schema: str | None = None,
) -> None: ...
def signal(
    store: str | os.PathLike[str],
    run_id: str,
    name: str,
    payload: object,
    *,
    encode: Callable[[Any], JSON] | None = None,
    occurrence: int | None = None,
    step: str | None = None,
    signal_id: str | None = None,
    schema: str | None = None,
) -> None:
    """Store a payload for the next open occurrence of ``name``, or for one chosen occurrence.

    The next open slot is the first with no signal that is not signaled or timed out.
    ``occurrence`` picks a zero-based slot, or ``step`` picks one by the wait key from
    ``RunSuspended.step`` (``{run}:wait:{name}:{index}`` or ``wait:{name}:{index}``).
    ``signal_id`` dedupes retries: the same id and payload, or the payload already stored for the
    occurrence, is a no-op. ``SignalConflict`` is raised, storing nothing, for the same id with a
    different payload, a different payload for a filled occurrence, a timed-out occurrence, a
    cancelled run, or an approval step the run waits on (``Step(approval=True)`` takes only
    ``approve`` or ``deny``, and a signal stored before the run reaches it is never read as a
    decision).

    A ``Step(wait=True)`` has one occurrence. Once it timed out, or holds a signal, another
    payload for it is refused rather than stored for a second occurrence the step never reads;
    the message says to ``retry_from`` the wait step, which opens it again. That holds before
    the run reaches the wait too, once a start of the run has listed the step.

    A signal may be stored before the run reaches the wait, or before the run starts: the
    wait takes it when the run gets there. Until then the run id has no status and is not
    listed. Because a signal may come first, it creates a missing store, as a run does. A
    Postgres schema named with ``schema=`` that has no Keel tables raises ``UnknownStore``.
    """

    store_signal(
        store,
        run_id,
        name,
        payload,
        encode=encode,
        occurrence=occurrence,
        step=step,
        signal_id=signal_id,
        schema=schema,
        decision=False,
    )


def store_signal(
    store: str | os.PathLike[str],
    run_id: str,
    name: str,
    payload: object,
    *,
    encode: Callable[[Any], JSON] | None,
    occurrence: int | None,
    step: str | None,
    signal_id: str | None,
    decision: bool,
    schema: str | None = None,
    also: Callable[[Conn, Store], None] | None = None,
    call_hash: str | None = None,
    request: str | None = None,
) -> None:
    """``signal``, with ``decision`` set only by ``approve`` and ``deny``.

    ``also(conn, store)`` runs in the same transaction, so a failure there stores nothing.
    ``call_hash`` is the hash of the tool call the decider was shown, and ``request`` the id of
    the request (``request_id``): the decision is stored only while the approval still waits
    on that request, so a request asked again meanwhile (``ask_again``) is not decided by
    someone who saw the old one.
    """

    run = check_run_id(run_id)
    label = _clean_name(name)
    slot = _asked_occurrence(occurrence, step, run, label)
    ident = signal_id.strip() if isinstance(signal_id, str) and signal_id.strip() else None
    stored, lost = packed(
        payload,
        encode,
        f"{label} is not JSON. Pass encode to signal and decode to wait_for, or pass a JSON value.",
    )
    if lost is not None:
        # Nothing has run: the sender can still name each value.
        raise ToolResultError(f"{label}: {lost} Nothing was stored.")
    path = store_path(store, "signal")
    _keep_signal(path, schema, run, label, slot, ident, stored, decision, call_hash, request, also)


@rerun
def _keep_signal(
    path: str,
    schema: str | None,
    run: str,
    label: str,
    slot: int | None,
    ident: str | None,
    stored: Any,
    decision: bool,
    call_hash: str | None,
    request: str | None,
    also: Callable[[Conn, Store], None] | None,
) -> None:
    """``store_signal``'s one transaction. ``also`` is Keel's own and only writes on ``conn``."""

    canonical = _canonical(stored)
    # A schema named here is one the run's own start made, or a typing mistake.
    named = schema is not None and is_postgres(path)
    opened = open_made(path, schema) if named else Store(path, schema=schema, policy=None)
    with opened as db, db.transaction() as conn:
        if _cancel_row(conn, run):
            what = "signal"
            if decision:
                said = stored.get("decision") if isinstance(stored, dict) else None
                what = "approval" if said == "approve" else "denial"
            raise SignalConflict(
                run,
                label,
                f"run {run} is cancelled. The {what} was not stored.",
            )
        if ident is not None:
            prior = _signal_by_id(conn, run, label, ident)
            if prior is not None:
                _same_or_conflict(prior, canonical, run, label, slot)
                return
        # A step wait has one occurrence, also before the run reaches it and writes its row.
        one_slot = _is_step_wait(_load_conn(conn, wait_key(run, label, 0))) or (
            label in stored_task(ConnReader(conn), run)["waits"]
        )
        if slot is None and one_slot:
            seq = 0
        else:
            seq = slot if slot is not None else _next_open_seq(conn, run, label)
        waiting = _load_conn(conn, wait_key(run, label, seq))
        # An approval has one occurrence, but a raw signal stored before it parked holds slot 0
        # and pushes the next one to slot 1, so check slot 0 too.
        first = waiting if seq == 0 else _load_conn(conn, wait_key(run, label, 0))
        parked = [row for row in (waiting, first) if row is not None]
        if not decision and any(row.get("approval") for row in parked):
            raise SignalConflict(
                run,
                label,
                f"run {run} {label} is an approval. It takes approve or deny, not a signal.",
            )
        stale_request = request is not None and request_id(first) != request
        if decision and (
            stale_request or (call_hash is not None and (first or {}).get("call_hash") != call_hash)
        ):
            raise SignalConflict(
                run,
                label,
                f"run {run} approval {label} was asked again after you read it. Nothing was "
                "stored. Look at the request again and decide on what it shows now.",
            )
        _refuse_closed_wait(conn, run, label, seq, canonical)
        existing = _signal_record(conn, run, label, seq)
        if existing is not None and (existing.get("decision") or not decision):
            if one_slot and seq == 0 and existing.get("canonical") != canonical:
                raise SignalConflict(
                    run,
                    label,
                    f"run {run} wait {label} already has a signal the run has not read. "
                    "The signal was not stored. Start the run to read it.",
                )
            _same_or_conflict(existing, canonical, run, label, seq)
            return
        _put_signal(
            conn,
            db.clock().isoformat(),
            run,
            label,
            seq,
            stored,
            canonical,
            ident,
            decision=decision,
        )
        if also is not None:
            also(conn, db)


def _wait(
    name: str,
    *,
    timeout: float | None,
    store: str | os.PathLike[str] | None,
    run_id: str | None,
    decode: Callable[[Any], Any] | None,
) -> Any:
    label = _clean_name(name)
    run = resolve_run(store, run_id)
    with stopping(run.store, run.run_id):
        with run.in_use() as state:
            index = state.take_index(f"wait:{label}")
            key = wait_key(state.run_id, label, index)
            db = state.db()
            saved = load_row(db, key)
            # An approval's row is ``_decide``'s to refuse.
            if _no_approval(saved) and saved.get("status") == "signaled":
                return _unwrap(saved.get("payload"), decode)
            if _no_approval(saved) and saved.get("status") == "timed_out":
                raise WaitTimedOut(state.run_id, key, label)
            action, payload = _decide(db, key, state.run_id, label, index, timeout)
        if action == "return":
            return _unwrap(payload, decode)
        if action == "timeout":
            raise WaitTimedOut(state.run_id, key, label)
        if action == "cancelled":
            raise RunCancelled(state.run_id)
        raise RunSuspended(state.run_id, key, label)


def _drop_old_stop(conn: Conn, run_id: str) -> None:
    """Drop why an earlier start stopped: this one got past it, to open or take a wait."""

    conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run_id}:failed",))


@rerun
def _decide(
    db: Store,
    key: str,
    run_id: str,
    name: str,
    index: int,
    timeout: float | None,
    *,
    carry: dict[str, Any] | None = None,
    due: str | None = None,
) -> tuple[str, Any]:
    """Store one outcome under the write lock ``signal`` also takes, so it cannot commit between.

    ``due`` is the deadline a wait opened here gets, in place of one counted from ``timeout``;
    a wait that is already open keeps the deadline on its row.
    A wait for a signal raises ``SignalConflict`` where the name is an approval's, asked or
    decided, and changes nothing: a decision is no signal, and a denial must stay.
    ``carry`` fields go on the pending row and survive onto the row that replaces it. Raises
    ``Fenced``, storing nothing, when a later start overtook this one and finished the run
    (``fence_done_run``).
    """

    action = "suspend"
    payload = None
    with db.transaction() as conn:
        saved = _load_conn(conn, key)
        if saved is None or saved.get("status") == "pending":
            if before_outcome is not None:
                before_outcome(conn)
            saved = _load_conn(conn, key)
        approval = bool(carry and carry.get("approval"))
        # What a wait for a signal took is no decision, whatever it looks like.
        other = approval and _no_approval(saved)
        if other:
            saved = None
        arrived = _signal_record(conn, run_id, name, index)
        if not approval and ((saved or {}).get("approval") or (arrived or {}).get("decision")):
            if _cancel_row(conn, run_id):
                return "cancelled", None
            raise _no_signal(run_id, name)
        if saved is not None and saved.get("status") == "signaled":
            return "return", saved.get("payload")
        if saved is not None and saved.get("status") == "timed_out":
            return "timeout", None
        if _cancel_row(conn, run_id):
            return "cancelled", None
        # Each write below opens the wait, takes its signal or times it out. A start that a
        # later one overtook and finished makes none of them.
        fence_done_run(conn, run_id)
        kept = _carried(saved, carry)
        if kept.get("approval"):
            if other or (arrived is not None and not arrived.get("decision")):
                arrived = None
            kept["last_charge"] = _last_charge(conn)
        if arrived is not None:
            if kept.get("approval") and arrived.get("signal_id"):
                # Names this decision, so its approval event is its own.
                kept["signal_id"] = arrived["signal_id"]
            body = _body(
                name,
                "signaled",
                deadline=None if saved is None else saved.get("deadline"),
                payload=arrived.get("payload"),
                signal_seq=index,
                **kept,
            )
            _drop_old_stop(conn, run_id)
            put_completed(conn, key, body, token=_TOKEN, at=db.clock().isoformat())
            return "return", arrived.get("payload")
        deadline = None if saved is None else saved.get("deadline")
        if saved is not None and expired(deadline, db.clock()):
            _drop_old_stop(conn, run_id)
            put_completed(
                conn,
                key,
                _body(name, "timed_out", deadline=deadline, payload=None, signal_seq=None, **kept),
                token=_TOKEN,
                at=db.clock().isoformat(),
            )
            return "timeout", None
        if saved is None:
            if other:
                for row in [key, *signal_rows(conn, run_id, name)]:
                    conn.execute("DELETE FROM idempotency WHERE key = ?", (row,))
            if kept.get("approval"):
                # A new id for each request a person is asked: a decision names the one it
                # was made on, so it never lands on a request asked again since.
                kept["request"] = new_request_id()
            _drop_old_stop(conn, run_id)
            put_completed(
                conn,
                key,
                _body(
                    name,
                    "pending",
                    deadline=due if due is not None else _deadline(timeout, db.clock),
                    payload=None,
                    signal_seq=None,
                    **kept,
                ),
                token=_TOKEN,
                at=db.clock().isoformat(),
            )
    return action, payload


def _no_signal(run_id: str, name: str) -> SignalConflict:
    """What a wait for a signal raises where its name is an approval's."""

    return SignalConflict(
        run_id,
        name,
        f"run {run_id} {name} is an approval, and its decision is no signal. The wait "
        "read nothing, and the approval stays as it is. Give the wait_for or the wait "
        "step a name of its own, and start the run again.",
    )


def step_wait(
    db: Store,
    run_id: str,
    name: str,
    *,
    timeout: float | None,
    on_timeout: str,
    approval: bool = False,
    until: Callable[[], object] | None = None,
    call: dict[str, Any] | None = None,
    stands: bool = False,
) -> tuple[str, Any, bool]:
    """The single-occurrence wait for one ``run()`` step named ``name``.

    ``until`` returns the deadline as an aware ``datetime``. It is called only by the start
    that opens the wait, before any row is written, and what it returns is stored; a start
    that finds the wait open reads the stored deadline. When it raises or returns anything
    else, nothing is stored and the next start asks again.

    With ``approval`` a stored wait of this name that was for a signal is dropped with its
    signals, open or not, and the approval is asked. Without it, the name of an approval raises
    ``SignalConflict``.

    Returns ``("signaled", payload, replayed)`` once a signal is stored, or ``("elapsed", None,
    replayed)`` past the deadline with ``on_timeout="continue"``; ``replayed`` means an earlier
    start settled it. Raises ``RunSuspended`` while pending, ``WaitTimedOut`` on timeout with
    ``on_timeout="stop"``, and ``RunCancelled`` after a cancel. A deadline already past on first
    reach (``timeout=0``) times out on that start instead of suspending first.

    ``call`` is ``{tool, arguments, args_hash}`` for the approval of one tool call
    (``durable_tool(approval=)``). The tool and arguments are stored on the wait's row, for
    whoever decides, and the hash as ``call_hash``, which the decision is bound to. A decision on
    another call is not returned, unless ``stands`` (``decision_stands``).

    The row is read again once the outcome is stored, as another start may have opened the wait
    again by then. Only the outcome this start stored is returned; anything else suspends.
    """

    key = wait_key(run_id, name, 0)
    saved = load_row(db, key)
    if approval and _no_approval(saved):
        saved = None
    # An approval's row is ``_decide``'s to refuse to a wait for a signal.
    settled = (
        saved is not None
        and bool(saved.get("approval")) == approval
        and saved.get("status") in {"signaled", "timed_out"}
    )
    if not settled:
        carry: dict[str, Any] = {"on_timeout": on_timeout, "approval": approval}
        if call is not None:
            shown = dict(call)
            # The hash of the arguments the approver is shown: the decision holds for those.
            hashed = shown.pop("args_hash", None)
            given = shown.pop("given_hash", None)
            carry["call"] = shown
            if isinstance(hashed, str):
                carry["call_hash"] = hashed
            if isinstance(given, str):
                # The passed arguments alone: a call that differs only in a default or in
                # what it reads is asked again, one with other arguments refused.
                carry["given_hash"] = given
        due = None
        if until is not None and saved is None:
            due = until_deadline(name, until())
        action, payload = _decide(db, key, run_id, name, 0, timeout, carry=carry, due=due)
        if action == "suspend":
            parked = load_row(db, key)
            if parked is not None and expired(parked.get("deadline"), db.clock()):
                action, payload = _decide(db, key, run_id, name, 0, timeout, carry=carry)
        if action == "cancelled":
            raise RunCancelled(run_id)
        saved = load_row(db, key)
        if saved is not None and saved.get("approval") and not approval:
            raise _no_signal(run_id, name)
        if action == "suspend" or not _holds(saved, approval, action, payload):
            # ``retry_from`` can drop the row after the outcome was stored, once this attempt's
            # lease has lapsed. The wait is open again, and the next start decides.
            raise RunSuspended(run_id, key, name, approval=approval)
    assert saved is not None
    bound = saved.get("call_hash")
    if call is not None and not stands and isinstance(bound, str) and bound != call["args_hash"]:
        # Another start asked for another call since ``check_asked_arguments`` looked. The next
        # start looks again.
        raise RunSuspended(run_id, key, name, approval=approval)
    if saved.get("status") == "signaled":
        return "signaled", saved.get("payload"), settled
    if saved.get("on_timeout") == "continue":
        return "elapsed", None, settled
    raise WaitTimedOut(run_id, key, name)


def due_waits(
    store: str | os.PathLike[str],
    *,
    now: datetime | None = None,
    schema: str | None = None,
) -> list[str]:
    """List run ids waiting on a wait whose signal arrived or deadline passed, reading only.

    Nothing else wakes a waiting run: start each one again to take the signal or the timeout.
    A paused run is not due. A
    cancelled run is never due, a store with no Keel tables yet has none, and a missing
    SQLite file raises ``UnknownStore``. ``now``
    defaults to the UTC wall clock; ``schema`` names the Postgres schema, as in ``run()``.
    """

    with open_readonly(store, schema=schema) as reader:
        try:
            rows = reader.fetchall(
                "SELECT key, status, result, lease_expires_at FROM idempotency "
                "WHERE key LIKE ? OR key LIKE ? OR key LIKE ?",
                ("%:wait:%", "%:signal:%", "%:cancel"),
            )
        except Exception as err:
            if not missing_relation(err):
                raise
            return []
    bodies = {row["key"]: _parse_quietly(row) for row in rows}
    now = now or utcnow()
    due: set[str] = set()
    for key, body in bodies.items():
        if body is None or body.get("kind") != "wait" or body.get("status") != "pending":
            continue
        run, _, rest = key.partition(":")
        label, _, index = rest.removeprefix("wait:").rpartition(":")
        if not rest.startswith("wait:") or not index.isdigit() or f"{run}:cancel" in bodies:
            continue
        if wait_due(body, bodies.get(signal_key(run, label, index)), now):
            due.add(run)
    if due:
        # A paused run (``keel.ops.pause``) is not due: a start would stop before its wait.
        with open_readonly(store, schema=schema) as reader:
            due = {run for run in due if not view_run(reader, run).paused}
    return sorted(due)


def resolve_run(
    store: str | os.PathLike[str] | None, run_id: str | None, who: str = "wait_for"
) -> ToolRun:
    """The run a ``wait_for`` or ``wait_for_approval`` call is for."""

    current = tool_run.get()
    if current is not None and current.parent:
        raise ValueError(
            f"{who} does not work inside a run() tool step: the step would never finish. "
            "Make the wait a step of its own, Step(name, wait=True) or Step(name, "
            "approval=True)."
        )
    path = None if store is None else store_path(store, "wait_for")
    run = check_run_id(run_id) if isinstance(run_id, str) and run_id.strip() else None
    if path is None or run is None:
        if current is None:
            raise ValueError(
                f"{who} needs a store and a run_id, or a wrapped run. "
                "Pass store= and run_id=, or call it inside with wrap_messages(...), "
                "with wrap_openai(...) or with guarded_model(...)."
            )
        path = path or current.store
        run = run or current.run_id
    if current is not None and path == current.store and run == current.run_id:
        return current
    # Not remembered: the next call starts at the index a new process would, so a resume finds
    # the stored row.
    refuse_other_schema("a wait outside run()")
    refuse_new_dots(path, run)
    return ToolRun(path, run)


def _asked_occurrence(occurrence: int | None, step: str | None, run: str, name: str) -> int | None:
    parsed = _occurrence_from_step(step, run, name) if step is not None else None
    if occurrence is not None and (
        isinstance(occurrence, bool) or not isinstance(occurrence, int) or occurrence < 0
    ):
        raise ValueError(
            f"occurrence is a zero-based index, not {occurrence!r} (wait {name!r} of run {run})"
        )
    if parsed is not None and occurrence is not None and parsed != occurrence:
        raise ValueError(
            f"occurrence={occurrence} and step={step!r} name different waits of run {run}; "
            "pass one of them"
        )
    if occurrence is not None:
        return occurrence
    return parsed


def _occurrence_from_step(step: str, run: str, name: str) -> int:
    if not isinstance(step, str) or not step.strip():
        raise ValueError(f"step must name the wait, as wait:{name}:0 does; got {step!r}")
    text = step.strip()
    full = f"{run}:wait:{name}:"
    short = f"wait:{name}:"
    if text.startswith(full) and text[len(full) :].isdigit():
        return int(text[len(full) :])
    if text.startswith(short) and text[len(short) :].isdigit():
        return int(text[len(short) :])
    raise ValueError(
        f"step {step!r} does not name wait {name!r} of run {run}; "
        f"its steps read wait:{name}:0, wait:{name}:1 and so on"
    )


def _clean_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("a wait needs a name")
    return check_name(name)


# Past any real wait yet inside ``datetime``'s range for ``clock() + timedelta``; NaN/inf fail.
MAX_WAIT_SECONDS = 100 * 365 * 86400


def _deadline(timeout: float | None, clock: Callable[[], datetime]) -> str | None:
    if timeout is None:
        return None
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0 <= timeout <= MAX_WAIT_SECONDS
    ):
        raise ValueError("timeout is seconds, zero or more, or None")
    moment = clock() + timedelta(seconds=float(timeout))
    return moment.isoformat()


def until_deadline(step: str, moment: object) -> str:
    """The deadline a ``Step(until=...)`` function returned, as the UTC text a wait row stores.

    Raises ``TypeError`` for anything but a ``datetime`` and ``ValueError`` for one with no
    timezone: read as UTC it would be hours off for a caller who meant local time.
    """

    if not isinstance(moment, datetime):
        raise TypeError(
            f"wait step {step} until must return a datetime with a timezone, not {moment!r}"
        )
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(
            f"wait step {step} until returned {moment.isoformat()}, which has no timezone, so "
            "it does not name one moment. Return an aware datetime, such as "
            "datetime(2027, 3, 1, 9, tzinfo=timezone.utc) or one with a ZoneInfo."
        )
    return moment.astimezone(UTC).isoformat()


def _body(
    name: str,
    status: str,
    *,
    deadline: object,
    payload: object,
    signal_seq: int | None,
    **extra: object,
) -> dict[str, object]:
    return {
        "kind": "wait",
        "status": status,
        "name": name,
        "deadline": deadline,
        "payload": payload,
        "signal_seq": signal_seq,
        **extra,
    }


def _no_approval(saved: dict[str, Any] | None) -> TypeGuard[dict[str, Any]]:
    """True for the row of a wait that a signal answers, not ``approve`` or ``deny``."""

    return saved is not None and not saved.get("approval")


def _holds(saved: dict[str, Any] | None, approval: bool, action: str, payload: object) -> bool:
    """True when the row still holds the outcome that ``_decide`` stored or found."""

    if saved is None or bool(saved.get("approval")) != approval:
        return False
    if action == "timeout":
        return saved.get("status") == "timed_out"
    return saved.get("status") == "signaled" and saved.get("payload") == payload


def _last_charge(conn: Conn) -> int:
    """The id of the newest spend row in the store. An approval keeps it, from when it was asked
    and then from when the run took the decision: the database gives the ids out in order, so
    they say what came first when two machines' clocks do not agree (``loop_calls``)."""

    row = conn.execute("SELECT MAX(id) AS id FROM spend").fetchone()
    return int(row["id"] or 0) if row is not None else 0


def signal_rows(conn: Conn, run: str, name: str) -> list[str]:
    """The keys of the signals stored for wait ``name``."""

    rows = conn.execute(
        f"SELECT key FROM idempotency WHERE {KEY_STARTS}", prefix_range(f"{run}:signal:{name}:")
    ).fetchall()
    return [str(row["key"]) for row in rows]


def _carried(saved: dict[str, Any] | None, carry: dict[str, Any] | None) -> dict[str, Any]:
    if saved is not None and "on_timeout" in saved:
        kept = (
            "on_timeout",
            "approval",
            "call",
            "call_hash",
            "given_hash",
            "request",
        )
        return {key: saved[key] for key in kept if key in saved}
    return dict(carry or {})


def new_request_id() -> str:
    """A fresh id for one approval request: 12 hex characters."""

    return uuid.uuid4().hex[:12]


def request_id(body: Mapping[str, Any] | None) -> str | None:
    """The id of the approval request ``body`` (a wait row) holds, or None for no approval.

    Each request gets its own id when it is asked, and ``approve`` and ``deny`` take it as
    ``request=``, so a decision binds to the request its person saw. A request an earlier
    Keel asked has no stored id: it gets one derived from what it shows, which stays the same
    until the request is asked again.
    """

    if not isinstance(body, Mapping) or not body.get("approval"):
        return None
    given = body.get("request")
    if isinstance(given, str) and given:
        return given
    seed = json.dumps(
        [body.get("name"), body.get("call_hash"), body.get("deadline"), body.get("call")],
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(seed.encode()).hexdigest()[:12]


def _unwrap(payload: Any, decode: Callable[[Any], Any] | None) -> Any:
    if decode is None:
        return payload
    return decode(payload)


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _same_or_conflict(
    existing: dict[str, Any], canonical: str, run: str, name: str, seq: int | None
) -> None:
    if existing.get("canonical") == canonical:
        if seq is not None and existing.get("seq") not in (None, seq):
            raise SignalConflict(run, name)
        return
    raise SignalConflict(run, name)


def _refuse_closed_wait(conn: Conn, run: str, name: str, seq: int, canonical: str) -> None:
    saved = _load_conn(conn, wait_key(run, name, seq))
    if saved is None:
        return
    status = saved.get("status")
    if status == "signaled" and _canonical(saved.get("payload")) == canonical:
        return
    if status not in ("signaled", "timed_out"):
        return
    if not _is_step_wait(saved):
        raise SignalConflict(run, name)
    if status == "timed_out":
        happened = f"timed out at {saved.get('deadline')}"
    else:
        # A signal row's lease time is when it was stored.
        row = conn.execute(
            "SELECT lease_expires_at FROM idempotency WHERE key = ?",
            (signal_key(run, name, seq),),
        ).fetchone()
        happened = f"already took a signal at {row['lease_expires_at']}" if row else "is signaled"
    raise SignalConflict(
        run,
        name,
        f"run {run} wait {name} {happened}. The signal was not stored. To send one, open the "
        f"wait again with retry_from(store, {run!r}, {name!r}, by=...) or keel runs retry "
        f"{run} {name} --by NAME, then signal.",
    )


def _is_step_wait(saved: dict[str, Any] | None) -> bool:
    """True for a ``Step(wait=True)`` row: one occurrence. Its row carries ``on_timeout``."""

    return saved is not None and "on_timeout" in saved


def _next_open_seq(conn: Conn, run: str, name: str) -> int:
    seq = 0
    while _signal_record(conn, run, name, seq) is not None or _closed(conn, run, name, seq):
        seq += 1
    return seq


def _closed(conn: Conn, run: str, name: str, seq: int) -> bool:
    saved = _load_conn(conn, wait_key(run, name, seq))
    return saved is not None and saved.get("status") in {"signaled", "timed_out"}


def _cancel_row(conn: Conn, run_id: str) -> bool:
    row = conn.execute(
        "SELECT key FROM idempotency WHERE key = ?",
        (f"{run_id}:cancel",),
    ).fetchone()
    return row is not None


def _signal_by_id(conn: Conn, run: str, name: str, signal_id: str) -> dict[str, Any] | None:
    prefix = f"{run}:signal:{name}:"
    rows = conn.execute(
        f"SELECT result FROM idempotency WHERE {KEY_STARTS}",
        prefix_range(prefix),
    ).fetchall()
    for row in rows:
        if not row["result"]:
            continue
        payload = json.loads(row["result"])
        if isinstance(payload, dict) and payload.get("signal_id") == signal_id:
            return payload
    return None


def _signal_record(conn: Conn, run: str, name: str, seq: int) -> dict[str, Any] | None:
    found = _load_conn(conn, signal_key(run, name, seq))
    if found is None or found.get("kind") != "signal":
        return None
    return found


def _put_signal(
    conn: Conn,
    clock_iso: str,
    run: str,
    name: str,
    seq: int,
    stored: object,
    canonical: str,
    signal_id: str | None,
    *,
    decision: bool = False,
) -> None:
    key = signal_key(run, name, seq)
    body: dict[str, object] = {
        "kind": "signal",
        "name": name,
        "seq": seq,
        "payload": stored,
        "canonical": canonical,
        "signal_id": signal_id,
    }
    if decision:
        body["decision"] = True
    put_completed(conn, key, body, token=_TOKEN, at=clock_iso)


def load_row(store: Store, key: str) -> dict[str, Any] | None:
    row = store.fetchone("SELECT result FROM idempotency WHERE key = ?", (key,))
    return _parse_row(row)


def _load_conn(conn: Conn, key: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
    return _parse_row(row)


def _parse_quietly(row: Row | None) -> dict[str, Any] | None:
    try:
        return _parse_row(row)
    except json.JSONDecodeError:
        return None


def _parse_row(row: Row | None) -> dict[str, Any] | None:
    if row is None or not row["result"]:
        return None
    payload = json.loads(row["result"])
    if not isinstance(payload, dict):
        return None
    return payload


def check_wait_step(step: Step) -> None:
    """Refuse a step whose wait, approval, timeout or check settings do not fit together."""

    if step.check and step.tool is None:
        raise ValueError(f"check step {step.name} must name a tool: a check is code, not a model")
    waits = step.wait or step.approval
    if waits and step.tool is not None:
        raise ValueError(f"wait step {step.name} must not name a tool")
    if step.approval and step.on_timeout != "stop":
        raise ValueError(f"approval step {step.name} must stop when it expires")
    if not waits and (step.timeout is not None or step.on_timeout != "stop"):
        raise ValueError(f"step {step.name} sets a timeout but is not a wait step")
    if step.until is not None and not waits:
        raise ValueError(f"step {step.name} sets until but is not a wait or approval step")
    if step.until is not None and step.timeout is not None:
        raise ValueError(
            f"wait step {step.name} sets both timeout and until. Give one: timeout counts "
            "seconds from when the run reaches the step, until returns the moment itself."
        )
    if step.on_timeout not in ("stop", "continue"):
        raise ValueError(f"wait step {step.name} on_timeout must be 'stop' or 'continue'")
    timeout = step.timeout
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0 <= timeout <= MAX_WAIT_SECONDS
    ):
        raise ValueError(f"wait step {step.name} timeout must be seconds, zero or more")
    if step.on_timeout == "continue" and timeout is None and step.until is None:
        raise ValueError(f"wait step {step.name} continues on a timeout, so it needs one")
