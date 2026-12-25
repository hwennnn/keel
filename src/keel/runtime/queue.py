"""The inbox of ``keel serve --queue``: each accepted ``POST /runs``, until a worker starts it.

A job is one ``idempotency`` row keyed ``keel|serve|{run_id}`` (``QUEUED_HEAD``), holding the
task, run id, input, enqueue time and, when the request named one, the tenant. No run id
starts with ``keel|``, so no step checkpoint (``{run_id}:{step}``) shares the prefix, and a
scan matches it with a key range rather than ``LIKE``, so ``_`` is never a wildcard.

The inbox does not decide who runs a job. A worker on any server that shares the store lists
the jobs oldest first and starts the run; the run's own lease and fence refuse a second
start (``LeaseHeld``, ``Fenced``), so a job two servers both pick is started once and the
other start changes nothing. The worker drops the job once its run stopped somewhere a new
start would not move it on. A cancel goes through ``cancel_run``, which drops the job in the
transaction that stores the cancel.

A queue server stamps the store while it takes jobs (``stamp_served``). ``keel runs show`` and
``list`` read a job as a ``queued`` run, ``keel runs health`` reports jobs no server has
served for ``UNSERVED_SECONDS`` (``unserved``), and ``keel runs tick`` starts those.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from keel._checks import as_utc
from keel._clock import utcnow
from keel.errors import (
    BudgetExceeded,
    InputMismatch,
    PermissionDenied,
    PolicyError,
    StoreUnavailable,
    TaskChanged,
)
from keel.runtime.control import (
    admit_input,
    fence_number,
    mark_failed,
    record_refusal,
    run_known,
    stored_task,
    view_run,
)
from keel.runtime.credentials import public_message
from keel.runtime.keys import QUEUED_HEAD
from keel.store.catalog import NoCatalog
from keel.store.db import Store
from keel.store.dialect import KEY_STARTS, is_postgres, missing_relation, prefix_range
from keel.store.identity import StoreName
from keel.store.patience import rerun
from keel.store.readonly import ReadStore, open_readonly
from keel.store.types import Conn

# A job row's lease column holds nothing; the epoch keeps it from reading as a live lease.
_NO_LEASE = "1970-01-01T00:00:00+00:00"
_ROWS = f"SELECT key, result FROM idempotency WHERE {KEY_STARTS}"

# One row in ``idempotency``, stamped by each queue server while it takes jobs. It has no
# ``:`` and is not under ``QUEUED_HEAD``, so no view reads it as a run or as a job.
SERVED_KEY = "keel|queue|served"
# A queue server stamps at most this often, and a store whose stamp is older than
# ``UNSERVED_SECONDS`` has no queue server taking jobs.
STAMP_SECONDS = 10.0
UNSERVED_SECONDS = 60.0

# What a task raises to refuse a queued start: ``run()`` stored why, or changed nothing.
REFUSALS = (BudgetExceeded, PolicyError, PermissionDenied, InputMismatch, TaskChanged)


@dataclass(frozen=True)
class Job:
    """One queued ``POST /runs``: the task to start, the run, its input and its tenant
    (``""`` when the request named none)."""

    run_id: str
    task: str
    payload: dict[str, Any]
    enqueued_at: str = ""
    tenant: str = ""


def job_key(run_id: str) -> str:
    return QUEUED_HEAD + run_id.strip()


@rerun
def enqueue(
    store: str,
    *,
    task: str,
    run_id: str,
    data: dict[str, Any],
    schema: str | None = None,
    limit: int,
    tenant: str = "",
    again: bool = False,
) -> str:
    """Store one job, or find it stored; returns ``accepted``, ``conflict`` or ``busy``.

    The same job again is ``accepted`` and stored once. ``again`` is for a job whose run a
    worker holds now: the stored job gets a new enqueue time, so the worker's ``drop`` leaves
    it and the run is started once more after this start, which may be past the point the
    caller posted for (a decision stored since). ``conflict`` is a cancelled run, or a
    different job queued for the run. ``busy`` is a queue that holds ``limit`` jobs. Raises
    ``InputMismatch`` for an input the run was not first started with (``admit_input``), so
    the caller is not told ``accepted`` for a job that could only be refused. The count and
    the insert share a transaction, so two servers cannot push the queue past ``limit``.
    """

    with Store(store, migrate="init", schema=schema, policy=None) as db, db.transaction() as conn:
        if _one(conn, f"{run_id}:cancel") is not None:
            return "conflict"
        admit_input(conn, run_id, data)
        row = _one(conn, job_key(run_id))
        if row is not None:
            found = _job(job_key(run_id), row["result"])
            same = found is not None and (found.task, found.payload, found.tenant) == (
                task,
                data,
                tenant,
            )
            if same and again:
                body = {**json.loads(str(row["result"])), "enqueued_at": utcnow().isoformat()}
                conn.execute(
                    "UPDATE idempotency SET result = ? WHERE key = ?",
                    (json.dumps(body, sort_keys=True), job_key(run_id)),
                )
            return "accepted" if same else "conflict"
        if len(_jobs(conn.execute(_ROWS, prefix_range(QUEUED_HEAD)).fetchall())) >= limit:
            return "busy"
        body = {"enqueued_at": utcnow().isoformat(), "input": data, "run_id": run_id, "task": task}
        if tenant:
            body["tenant"] = tenant
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, '', 'waiting', ?, ?)",
            (job_key(run_id), json.dumps(body, sort_keys=True), _NO_LEASE),
        )
        return "accepted"


def queued(store: str, *, schema: str | None = None) -> list[Job]:
    """Every job in the queue, oldest first. Empty for a missing SQLite file, catalog or
    table, and nothing is created; any other error raises, so a broken store, or one at
    another catalog version, does not read as empty."""

    if not is_postgres(store) and not Path(store).is_file():
        return []
    try:
        # ``verify``: a store at another catalog version raises, so no job is started there.
        with Store(store, migrate="verify", schema=schema, policy=None) as db:
            return _jobs(db.fetchall(_ROWS, prefix_range(QUEUED_HEAD)))
    except NoCatalog:
        return []
    except Exception as err:
        if missing_relation(err):
            return []
        raise


def queued_in(reader: ReadStore) -> list[Job]:
    """Every job in the store ``reader`` has open, oldest first; none for a store with no
    tables yet. It reads only."""

    try:
        return _jobs(reader.fetchall(_ROWS, prefix_range(QUEUED_HEAD)))
    except Exception as err:
        if missing_relation(err):
            return []
        raise


@rerun
def stamp_served(store: str, *, schema: str | None = None) -> bool:
    """Stamp ``store`` with the time a queue server last took jobs from it.

    False, and nothing is created, for a store that does not exist yet: it holds no job.
    """

    if not is_postgres(store) and not Path(store).is_file():
        return False
    try:
        with (
            Store(store, migrate="verify", schema=schema, policy=None) as db,
            db.transaction() as conn,
        ):
            now = utcnow().isoformat()
            if _one(conn, SERVED_KEY) is None:
                conn.execute(
                    "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                    "VALUES (?, 'keel', 'completed', ?, ?)",
                    (SERVED_KEY, json.dumps({"kind": "queue_served"}), now),
                )
            else:
                conn.execute(
                    "UPDATE idempotency SET lease_expires_at = ? WHERE key = ?", (now, SERVED_KEY)
                )
    except NoCatalog:
        return False
    return True


def served_at(reader: ReadStore) -> datetime | None:
    """When a queue server last stamped the store, or None when none ever has."""

    try:
        row = reader.fetchone(
            "SELECT lease_expires_at FROM idempotency WHERE key = ?", (SERVED_KEY,)
        )
    except Exception as err:
        if missing_relation(err):
            return None
        raise
    return None if row is None else as_utc(row["lease_expires_at"])


def unserved(reader: ReadStore, *, now: datetime | None = None) -> list[Job]:
    """The jobs nobody is serving, oldest first.

    Those are the jobs queued over ``UNSERVED_SECONDS`` ago, when no queue server stamped the
    store in that time: every ``keel serve --queue`` on it has stopped, or was killed. A job a
    live server has not reached yet is not one, however long it has waited.
    """

    jobs = queued_in(reader)
    if not jobs:
        return []
    moment = now or utcnow()
    limit = timedelta(seconds=UNSERVED_SECONDS)
    stamped = served_at(reader)
    if stamped is not None and moment - stamped <= limit:
        return []
    late = []
    for job in jobs:
        since = as_utc(job.enqueued_at) if job.enqueued_at else None
        if since is None or moment - since > limit:
            late.append(job)
    return late


def store_refusal(
    store: str,
    job: Job,
    exc: BaseException,
    fence: int,
    *,
    tenant: str | None,
    schema: str | None = None,
) -> None:
    """Keep why the run refused ``job``, where ``GET /runs/<id>`` and ``keel runs show`` read it.

    ``fence`` is the run's fence before the task was called. When it moved, the run
    admitted the start and then stopped, such as at its spend cap: ``run()`` stored that
    as the run's failure, so nothing is added. A run that did not exist yet is marked failed,
    or the finished job would read as no run at all. A known run keeps its status, since a
    refusal such as ``TaskChanged`` or ``InputMismatch`` changed nothing in it, and gets a
    ``start_refused`` event that ``last_refusal`` shows. ``tenant`` is the tenant whose
    secrets scrub the message.
    """

    with open_readonly(store, schema=schema) as reader:
        if fence_number(reader, job.run_id) != fence:
            return
        known = run_known(reader, job.run_id)
    said = public_message(str(exc), tenant, echoed=(job.run_id,))
    if known:
        record_refusal(store, job.run_id, type(exc).__name__, said, fence=fence, schema=schema)
        return
    mark_failed(store, job.run_id, type(exc).__name__, schema=schema, message=said)


def run_state(reader: ReadStore, run_id: str) -> tuple[object, ...]:
    """What ``run_id`` holds now, its fence first: a start that did anything Keel records in
    the run (a claim, a stored step, an event, a span, a spend row) leaves another value."""

    run = run_id.strip()
    held: list[object] = [fence_number(reader, run)]
    for columns, rest, params in (
        (
            "key token status lease_expires_at size",
            "FROM (SELECT key, token, status, lease_expires_at, length(result) AS size "
            f"FROM idempotency WHERE {KEY_STARTS}) AS marks ORDER BY key",
            prefix_range(f"{run}:"),
        ),
        ("seq", "FROM events WHERE entity = ? ORDER BY seq DESC LIMIT 1", (run,)),
        ("span_id status", "FROM spans WHERE trace_id = ? ORDER BY span_id", (run,)),
        ("id status cost_usd claims", "FROM spend WHERE run_id = ? ORDER BY id", (run,)),
    ):
        names = columns.split()
        try:
            rows = reader.fetchall(f"SELECT {', '.join(names)} {rest}", params)
        except Exception as err:
            if not missing_relation(err):
                raise
            rows = []
        held += [tuple(row[name] for name in names) for row in rows]
    return tuple(held)


def never_opened(
    store: str,
    job: Job,
    exc: BaseException,
    before: tuple[object, ...],
    *,
    app: bool,
    schema: str | None = None,
) -> bool:
    """True when the store failed (``exc``) and ``job``'s start changed nothing in its run, so
    the job stays queued and is started again.

    ``before`` is the run's ``run_state`` before the task was called. Only what Keel records
    is compared: code of a task function that ran before its ``run()`` or its wrapper runs
    again. For a function (``app`` False) the error must name this store: one about a store
    of its own is the task's failure. Raises when the store cannot be read, which tells
    neither.
    """

    if not isinstance(exc, StoreUnavailable):
        return False
    if not app:
        named = getattr(exc, "store", None)
        if not named or not StoreName.of(named, schema).same(StoreName.of(store, schema)):
            return False
    with open_readonly(store, schema=schema) as reader:
        return run_state(reader, job.run_id) == before


def store_end(
    store: str,
    job: Job,
    exc: BaseException,
    before: tuple[object, ...],
    *,
    tenant: str | None,
    schema: str | None = None,
) -> None:
    """Store in the run why ``job``'s start ended, so the job may be dropped. Raises when the
    store cannot take it: the job must then stay.

    A refusal is kept as ``store_refusal`` says and any other error as the run's failure. A
    run that waits takes no failure, and one that is done keeps its outcome (``mark_failed``):
    the waiting run gets a ``start_refused`` event instead, which ``last_refusal`` shows.
    ``tenant`` None is the one the run recorded.
    """

    if tenant is None:
        with open_readonly(store, schema=schema) as reader:
            tenant = stored_task(reader, job.run_id)["tenant"] or job.tenant or None
    if isinstance(exc, REFUSALS):
        fence = int(str(before[0]))
        store_refusal(store, job, exc, fence, tenant=tenant, schema=schema)
        return
    error = type(exc).__name__
    # A run whose outcome is done keeps it: the task may have raised after its run finished,
    # or after a later start finished it while this one stalled.
    mark_failed(store, job.run_id, error, schema=schema, keep_done=True)
    with open_readonly(store, schema=schema) as reader:
        status = view_run(reader, job.run_id).status
        marked = reader.fetchone(
            "SELECT 1 FROM idempotency WHERE key = ?", (f"{job.run_id.strip()}:failed",)
        )
        fence = fence_number(reader, job.run_id)
    if marked is None and status not in ("done", "cancelled", "denied"):
        said = public_message(str(exc), tenant, echoed=(job.run_id,))
        record_refusal(store, job.run_id, error, said, fence=fence, schema=schema)


def job_view(store: str, run_id: str, *, schema: str | None = None) -> Job | None:
    """The job queued for ``run_id``, or None. Does not create a SQLite file."""

    return next((job for job in queued(store, schema=schema) if job.run_id == run_id), None)


@rerun
def drop(store: str, job: Job, *, schema: str | None = None) -> None:
    """Take ``job`` off the queue; a job queued again since, with another time, stays."""

    with Store(store, migrate="verify", schema=schema, policy=None) as db, db.transaction() as conn:
        row = _one(conn, job_key(job.run_id))
        found = _job(job_key(job.run_id), row["result"]) if row is not None else None
        if found is not None and found.enqueued_at == job.enqueued_at:
            conn.execute("DELETE FROM idempotency WHERE key = ?", (job_key(job.run_id),))


def _one(conn: Conn, key: str) -> Any:
    return conn.execute("SELECT key, result FROM idempotency WHERE key = ?", (key,)).fetchone()


def _jobs(rows: Any) -> list[Job]:
    found = [job for row in rows if (job := _job(str(row["key"]), row["result"])) is not None]
    found.sort(key=lambda job: job.enqueued_at)
    return found


def _job(key: str, raw: object) -> Job | None:
    """The job a row under ``key`` holds, or None for a row that is not one."""

    try:
        body = json.loads(str(raw or ""))
    except ValueError:
        return None
    if not isinstance(body, dict) or not isinstance(body.get("input"), dict):
        return None
    run_id, task = body.get("run_id"), body.get("task")
    if not isinstance(run_id, str) or not isinstance(task, str) or job_key(run_id) != key:
        return None
    tenant = body.get("tenant")
    return Job(
        run_id,
        task,
        body["input"],
        str(body.get("enqueued_at") or ""),
        tenant if isinstance(tenant, str) else "",
    )
