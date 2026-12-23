"""Pause and resume a run, or every run of a tenant.

A pause is a mark in the store, so every worker sees it: ``{run}:paused`` for one run and
``keel|pause|{tenant}`` for a tenant. A running run stops at the next step boundary, as a
cancel does, and reads ``interrupted``; a waiting run keeps its status. Either way the pause
reads ``paused by NAME``, and a start returns ``interrupted``. It is not final: once the
mark is gone, the next start goes on from where it stopped. While paused, ``run()``, ``tick``
and the queue do not move it.

A wait keeps the deadline it opened with. A deadline that passed while the run was paused is
handled on resume, as if it had just passed. A signal or a decision sent while paused is
stored as usual, and the run takes it on resume. A pause charges and releases nothing beyond
what stopping at a step boundary already does.
"""

from __future__ import annotations

import json
import os
from typing import Any

from keel._checks import either, require_text
from keel.errors import PauseRefused, UnknownStore
from keel.ops.actions import _recorded_done, append_action, open_existing
from keel.runtime.control import ConnReader, run_known, view_run
from keel.runtime.keys import body, check_run_id
from keel.runtime.pause_marks import (
    PAUSED,
    Pause,
    _pause,
    as_pause,
    pause_words,
    run_pause_key,
    tenant_pause_key,
)
from keel.store.events import Event, EventLog
from keel.store.patience import rerun
from keel.store.readonly import open_readonly
from keel.store.types import Conn


@rerun
def pause_run(
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    *,
    by: str,
    note: str | None = None,
    tenant: str | None = None,
    schema: str | None = None,
    tenant_id: str | None = None,
) -> Pause:
    """Pause one run, or with ``tenant=`` every run of that tenant; return the stored pause.

    ``tenant_id=`` is another spelling of ``tenant=``, the one ``run``, ``list_runs`` and the
    wrappers use.

    A running run stops at its next step boundary and reads ``interrupted``; a waiting run
    keeps its status. Either way ``paused`` is set in ``run_status``. A second pause keeps the
    first. Each call appends an ``operator_action`` event. A tenant pause also stops each new
    start for the tenant before its first step.
    Raises ``PauseRefused`` for a run that is done or cancelled, or that the store has no
    evidence of.
    """

    who = require_text(by, "by")
    if note is not None and not isinstance(note, str):
        raise ValueError("note must be text")
    tenant = either(tenant, tenant_id, "tenant", "tenant_id")
    if (run_id is None) == (tenant is None):
        raise ValueError("pause one run or one tenant: pass run_id or tenant=, not both")
    if store is None:
        raise ValueError("pause_run needs a store")
    with open_existing(store, schema) as db, db.transaction() as conn:
        now = db.clock().isoformat()
        if tenant is not None:
            name = _tenant(tenant)
            stored = _write(conn, tenant_pause_key(name), who, note, now, name)
            _audit(db, conn, name, "pause", who, note)
            return stored
        run = check_run_id(run_id)
        word = view_run(db, run, conn=conn).status
        if word == "done" or (word != "queued" and _recorded_done(conn, run)):
            raise PauseRefused(run, f"run {run} is finished. It was not paused.")
        if word == "cancelled":
            raise PauseRefused(run, f"run {run} is cancelled. It was not paused.")
        if not run_known(ConnReader(conn), run):
            raise PauseRefused(run, f"run {run} is not in this store. It was not paused.")
        stored = _write(conn, run_pause_key(run), who, note, now, "")
        append_action(db, run, "pause", who, note, None, conn=conn)
    return stored


@rerun
def resume_run(
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    *,
    by: str,
    note: str | None = None,
    tenant: str | None = None,
    schema: str | None = None,
    tenant_id: str | None = None,
) -> Pause:
    """Lift a pause on one run, or with ``tenant=`` on a tenant; return the pause it lifted.

    ``tenant_id=`` is another spelling of ``tenant=``.

    The run is not started here: the next ``tick``, queue pass or ``run()`` goes on from where
    it stopped. Resuming one run does not lift a pause on its tenant. Raises ``PauseRefused``
    when no such pause is stored.
    """

    who = require_text(by, "by")
    if note is not None and not isinstance(note, str):
        raise ValueError("note must be text")
    tenant = either(tenant, tenant_id, "tenant", "tenant_id")
    if (run_id is None) == (tenant is None):
        raise ValueError("resume one run or one tenant: pass run_id or tenant=, not both")
    if store is None:
        raise ValueError("resume_run needs a store")
    with open_existing(store, schema) as db, db.transaction() as conn:
        if tenant is not None:
            name = _tenant(tenant)
            lifted = _drop(conn, tenant_pause_key(name))
            if lifted is None:
                raise PauseRefused(name, f"tenant {name} is not paused. Nothing changed.")
            _audit(db, conn, name, "resume", who, note)
            return lifted
        run = check_run_id(run_id)
        lifted = _drop(conn, run_pause_key(run))
        if lifted is None:
            raise PauseRefused(run, f"run {run} is not paused. Nothing changed.")
        append_action(db, run, "resume", who, note, None, conn=conn)
    return lifted


def paused_reason(store: Any, run: str, tenant: str) -> str:
    """``pause_words`` for the pause that holds ``run`` in ``store``, or ``""``."""

    keys = (run_pause_key(run), tenant_pause_key(tenant) if tenant else run_pause_key(run))
    rows = store.fetchall("SELECT key, result FROM idempotency WHERE key IN (?, ?)", keys)
    marks = {str(row["key"]): as_pause(body(row["result"])) for row in rows}
    pause = marks.get(keys[0]) or marks.get(keys[1])
    return "" if pause is None else pause_words(pause)


def is_paused(store: str | os.PathLike[str], run_id: str, *, schema: str | None = None) -> bool:
    """True while a pause holds ``run_id`` or its tenant, reading only. No store is false."""

    try:
        with open_readonly(store, schema=schema) as reader:
            return bool(view_run(reader, run_id).paused)
    except (UnknownStore, FileNotFoundError):
        return False


def _write(conn: Conn, key: str, by: str, note: str | None, at: str, tenant: str) -> Pause:
    row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
    if row is not None:
        kept = as_pause(body(row["result"]))
        if kept is not None:
            return kept
        conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))
    mark = {"kind": PAUSED, "by": by, "at": at, "note": note, "tenant": tenant}
    conn.execute(
        "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
        "VALUES (?, 'control', 'completed', ?, ?)",
        (key, json.dumps(mark), at),
    )
    return _pause(mark)


def _drop(conn: Conn, key: str) -> Pause | None:
    row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
    lifted = as_pause(body(row["result"])) if row is not None else None
    if lifted is not None:
        conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))
    return lifted


def _tenant(tenant: str) -> str:
    name = require_text(tenant, "tenant")
    if "|" in name or any(ord(ch) < 32 for ch in name):
        raise ValueError(f"tenant {name!r} must not contain '|' or a control character")
    return name


def _audit(db: Any, conn: Conn, tenant: str, action: str, by: str, note: str | None) -> None:
    now = db.clock()
    import uuid

    EventLog(db).append(
        Event(
            event_id=f"{tenant_pause_key(tenant)}:{action}:{uuid.uuid4().hex}",
            entity=tenant_pause_key(tenant),
            field="operator_action",
            value=json.dumps(
                {"action": action, "by": by, "at": now.isoformat(), "tenant": tenant, "note": note}
            ),
            effective_at=now,
            recorded_at=now,
            source="operator",
        ),
        conn=conn,
    )
