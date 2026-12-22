"""The inbox of ``keel serve --queue``: each accepted ``POST /runs``, until a worker starts it.

A job is one ``idempotency`` row keyed ``keel|serve|{run_id}`` (``QUEUED_HEAD``), holding the
task, run id, input and enqueue time. No run id starts with ``keel|``, so no step checkpoint
(``{run_id}:{step}``) shares the prefix, and a scan matches it with a key range rather than
``LIKE``, so ``_`` is never a wildcard.

The inbox does not decide who runs a job. A worker on any server that shares the store lists
the jobs oldest first and starts the run; the run's own lease and fence refuse a second
start (``LeaseHeld``, ``Fenced``), so a job two servers both pick is started once and the
other start changes nothing. The worker drops the job once its run stopped somewhere a new
start would not move it on. A cancel goes through ``cancel_run``, which drops the job in the
transaction that stores the cancel.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from keel._clock import utcnow
from keel.runtime.control import admit_input
from keel.runtime.keys import QUEUED_HEAD
from keel.store.catalog import NoCatalog
from keel.store.db import Store
from keel.store.dialect import KEY_STARTS, is_postgres, missing_relation, prefix_range
from keel.store.types import Conn

# A job row's lease column holds nothing; the epoch keeps it from reading as a live lease.
_NO_LEASE = "1970-01-01T00:00:00+00:00"
_ROWS = f"SELECT key, result FROM idempotency WHERE {KEY_STARTS}"


@dataclass(frozen=True)
class Job:
    """One queued ``POST /runs``: the task to start, the run and its input."""

    run_id: str
    task: str
    payload: dict[str, Any]
    enqueued_at: str = ""


def job_key(run_id: str) -> str:
    return QUEUED_HEAD + run_id.strip()


def enqueue(
    store: str,
    *,
    task: str,
    run_id: str,
    data: dict[str, Any],
    schema: str | None = None,
    limit: int,
) -> str:
    """Store one job, or find it stored; returns ``accepted``, ``conflict`` or ``busy``.

    The same job again is ``accepted`` and stored once. ``conflict`` is a cancelled run, or a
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
            same = found is not None and (found.task, found.payload) == (task, data)
            return "accepted" if same else "conflict"
        if len(_jobs(conn.execute(_ROWS, prefix_range(QUEUED_HEAD)).fetchall())) >= limit:
            return "busy"
        body = {"enqueued_at": utcnow().isoformat(), "input": data, "run_id": run_id, "task": task}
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


def job_view(store: str, run_id: str, *, schema: str | None = None) -> Job | None:
    """The job queued for ``run_id``, or None. Does not create a SQLite file."""

    return next((job for job in queued(store, schema=schema) if job.run_id == run_id), None)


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
    return Job(run_id, task, body["input"], str(body.get("enqueued_at") or ""))
