"""The inbox of ``keel serve --queue``: each accepted ``POST /runs``, until a worker starts it.

A job is one ``idempotency`` row keyed ``keel|serve|{run_id}`` (``QUEUED_HEAD``), holding the
task, run id, input, enqueue time and, when the request named one, the tenant. No run id
starts with ``keel|``, so no step checkpoint (``{run_id}:{step}``) shares the prefix, and a
scan matches it with a key range rather than ``LIKE``, so ``_`` is never a wildcard.

A worker on any server that shares the store lists the jobs oldest first and claims one before
it calls the job's task (``Claims``), so a task function's own code before its ``run()`` runs in
one server. The claim is the job row's ``token`` and lease, renewed while the task runs: it ends
by itself ``CLAIM_SECONDS`` after its server died. The run's own lease and fence still decide who
runs its steps (``LeaseHeld``, ``Fenced``). The worker drops the job once its run stopped
somewhere a new start would not move it on. A cancel goes through ``cancel_run``, which drops the
job in the transaction that stores the cancel.

A queue server stamps the store while it takes jobs (``stamp_served``). ``keel runs show`` and
``list`` read a job as a ``queued`` run, ``keel runs health`` reports jobs no server has
served for ``UNSERVED_SECONDS`` (``unserved``), and ``keel runs tick`` starts those.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from keel._checks import as_utc
from keel._clock import utcnow
from keel.errors import (
    BudgetExceeded,
    InputMismatch,
    KeelError,
    PermissionDenied,
    PolicyError,
    StoreUnavailable,
    TaskChanged,
)
from keel.runtime.control import (
    START_REFUSED,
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
from keel.store.dialect import (
    KEY_STARTS,
    is_postgres,
    missing_relation,
    prefix_range,
    store_away,
)
from keel.store.patience import rerun
from keel.store.readonly import ReadStore, open_readonly
from keel.store.renewal import lock_wait_until
from keel.store.types import Conn

# The lease of a job nobody has claimed: long over.
_NO_LEASE = "1970-01-01T00:00:00+00:00"
_JOB = "SELECT key, result, token, lease_expires_at FROM idempotency WHERE "
_ROWS = _JOB + KEY_STARTS
# How long a claim outlives its server, at most. Short, since no other server calls the task
# meanwhile. A server that is only stalled for longer may lose it: then the task can be called
# twice, and the run's own lease keeps its steps to one start.
CLAIM_SECONDS = 5.0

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
    (``""`` when the request named none). ``claimed_by`` is the ``Claims.token`` whose claim
    on it had not run out as it was read, or ``""``."""

    run_id: str
    task: str
    payload: dict[str, Any]
    enqueued_at: str = ""
    tenant: str = ""
    claimed_by: str = field(default="", compare=False)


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
    token: str = "",
) -> str:
    """Store one job, or find it stored; returns ``accepted``, ``claimed``, ``conflict`` or
    ``busy``.

    The same job again is ``accepted`` and stored once. ``again`` is for a job whose run a
    worker holds now: the stored job gets a new enqueue time, so the worker's ``drop`` leaves
    it and the run is started once more after this start, which may be past the point the
    caller posted for (a decision stored since). A job whose start has ended, but which could
    not be taken off the queue yet, is treated so too (``_ended_since``). So is a job another
    process has claimed, also when that claim has run out: the process may only be stalled, and
    drop the job later. Such a claim is ended here, so the same job posted once more keeps its
    place in the queue. ``token`` is the caller's own ``Claims.token``. ``claimed`` is accepted
    too, while such a claim holds: another process runs the job now. ``conflict`` is a
    cancelled run, or a different job queued for the run. ``busy`` is a queue that holds
    ``limit`` jobs. Raises ``InputMismatch`` for an input the run was not first started with
    (``admit_input``), so the caller is not told ``accepted`` for a job that could only be
    refused. The count and the insert share a transaction, so two servers cannot push the
    queue past ``limit``.
    """

    with Store(store, migrate="init", schema=schema, policy=None) as db, db.transaction() as conn:
        if _one(conn, f"{run_id}:cancel") is not None:
            return "conflict"
        admit_input(conn, run_id, data)
        row = _one(conn, job_key(run_id))
        if row is not None:
            found = _job(row)
            same = found is not None and (found.task, found.payload, found.tenant) == (
                task,
                data,
                tenant,
            )
            elsewhere = str(row["token"] or "") not in ("", token)
            if found is not None and same and (again or elsewhere or _ended_since(conn, found)):
                body = {**json.loads(str(row["result"])), "enqueued_at": utcnow().isoformat()}
                conn.execute(
                    "UPDATE idempotency SET result = ? WHERE key = ?",
                    (json.dumps(body, sort_keys=True), job_key(run_id)),
                )
                if elsewhere and found.claimed_by:
                    return "claimed"
                if elsewhere:
                    _unclaim(conn, found, str(row["token"]))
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


def _ended_since(conn: Conn, job: Job) -> bool:
    """True when ``job``'s run holds something written after ``job`` was queued and nobody runs
    it now: a start ended, on this server or another, and only the drop of its job is left."""

    run, since = job.run_id.strip(), as_utc(job.enqueued_at)
    if since is None or view_run("", run, conn=conn).leased:
        return False
    written = conn.execute(
        f"SELECT lease_expires_at AS at FROM idempotency WHERE {KEY_STARTS} UNION ALL "
        "SELECT recorded_at FROM events WHERE entity = ? AND field = ?",
        (*prefix_range(f"{run}:"), run, START_REFUSED),
    ).fetchall()
    return any(at is not None and at > since for row in written for at in (as_utc(row["at"]),))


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


_SEE_LOG = (
    "The error's own words are not stored. They are in the log of the server, or the output of "
    "the tick, that started the run."
)
_FUNCTION_LOST_STORE = (
    "The store failed while the task function ran. Its code before run() or a wrapper may have "
    "run, and Keel has no record of that code, so the queue does not repeat this start. Check "
    "what that code did, then send the same POST /runs again. That runs the function from its "
    "first line; finished steps are not repeated."
)


def _said(job: Job, exc: BaseException, *, app: bool, tenant: str | None) -> str:
    """Why a start ended, for everyone who may read the run. Only Keel's own words are shown:
    a user's error can quote a path, an address or a key, and a store's says where it is."""

    if isinstance(exc, StoreUnavailable):
        if not app:
            return _FUNCTION_LOST_STORE
    elif isinstance(exc, KeelError) and type(exc).__module__.partition(".")[0] == "keel":
        return public_message(str(exc), tenant, echoed=(job.run_id,))
    return _SEE_LOG


def never_opened(
    store: str,
    job: Job,
    exc: BaseException,
    fence: int,
    *,
    app: bool,
    schema: str | None = None,
) -> bool:
    """True when the store failed (``exc``) and ``job``'s start never opened its run, so
    the job stays queued and is started again.

    ``fence`` is the run's fence before the task was called. Only an ``App`` (``app``) is
    started again: it does nothing before its run opens, and that moves the fence. A task
    function that was called may have acted before its ``run()`` or its wrapper, and nothing
    in the store tells. Raises when the store cannot be read, which tells neither.
    """

    if not app or not store_away(exc):
        return False
    with open_readonly(store, schema=schema) as reader:
        return fence_number(reader, job.run_id) == fence


def store_end(
    store: str,
    job: Job,
    exc: BaseException,
    fence: int,
    *,
    app: bool,
    tenant: str | None,
    schema: str | None = None,
) -> None:
    """Store in the run why ``job``'s start ended, so the job may be dropped. Raises when the
    store cannot take it: the job must then stay.

    A refusal is kept as ``store_refusal`` says and any other error as the run's failure, with
    the words ``_said`` allows. A
    run that waits takes no failure, and one that is done keeps its outcome (``mark_failed``):
    the waiting run gets a ``start_refused`` event instead, which ``last_refusal`` shows.
    ``tenant`` None is the one the run recorded. A store error that ended a task function
    (``app`` False) says how to start the run again, since nothing does so by itself.
    """

    if tenant is None:
        with open_readonly(store, schema=schema) as reader:
            tenant = stored_task(reader, job.run_id)["tenant"] or job.tenant or None
    if isinstance(exc, REFUSALS):
        store_refusal(store, job, exc, fence, tenant=tenant, schema=schema)
        return
    error = type(exc).__name__
    said = _said(job, exc, app=app, tenant=tenant)
    # A run whose outcome is done keeps it: the task may have raised after its run finished,
    # or after a later start finished it while this one stalled.
    mark_failed(store, job.run_id, error, schema=schema, keep_done=True, message=said)
    with open_readonly(store, schema=schema) as reader:
        status = view_run(reader, job.run_id).status
        marked = reader.fetchone(
            "SELECT 1 FROM idempotency WHERE key = ?", (f"{job.run_id.strip()}:failed",)
        )
        fence = fence_number(reader, job.run_id)
    if marked is None and status not in ("done", "cancelled", "denied"):
        record_refusal(store, job.run_id, error, said, fence=fence, schema=schema)


def job_view(store: str, run_id: str, *, schema: str | None = None) -> Job | None:
    """The job queued for ``run_id``, or None. Does not create a SQLite file."""

    return next((job for job in queued(store, schema=schema) if job.run_id == run_id), None)


@rerun
def drop(store: str, job: Job, *, schema: str | None = None, token: str = "") -> None:
    """Take ``job`` off the queue; a job queued again since, with another time, stays, and the
    claim of ``token`` on it ends."""

    with Store(store, migrate="verify", schema=schema, policy=None) as db, db.transaction() as conn:
        found = _job(_one(conn, job_key(job.run_id)))
        if found is not None and found.enqueued_at == job.enqueued_at:
            conn.execute("DELETE FROM idempotency WHERE key = ?", (job_key(job.run_id),))
        elif found is not None and token:
            _unclaim(conn, job, token)


def _unclaim(conn: Conn, job: Job, token: str) -> None:
    conn.execute(
        "UPDATE idempotency SET token = '', lease_expires_at = ? WHERE key = ? AND token = ?",
        (_NO_LEASE, job_key(job.run_id), token),
    )


class Claims:
    """The jobs one process has claimed on one store, and the thread that renews them.

    A claim that cannot be renewed ends by itself. The process does not stop its task for that:
    the run's own lease and fence refuse whichever start comes second.
    """

    def __init__(self, store: str, schema: str | None, lease_seconds: float) -> None:
        self.token = uuid.uuid4().hex
        self.store = store
        self._schema = schema
        self._seconds = min(CLAIM_SECONDS, lease_seconds) if lease_seconds > 0 else CLAIM_SECONDS
        self._guard = threading.Lock()
        self._keys: set[str] = set()
        self._renewing = False

    def take(self, job: Job) -> bool | None:
        """Claim ``job``. None when it is off the queue, or was queued anew. False while another
        process has it: its claim, or its lease on a step or a tool of the run, has not
        run out."""

        taken = self._take(job)
        if taken:
            with self._guard:
                self._keys.add(job_key(job.run_id))
                if self._renewing:
                    return True
                self._renewing = True
            threading.Thread(target=self._renew, name="keel-queue-claims", daemon=True).start()
        return taken

    @rerun
    def _take(self, job: Job) -> bool | None:
        with self._open() as db, db.transaction() as conn:
            found = _job(_one(conn, job_key(job.run_id)))
            if found is None or found != job:
                return None
            if found.claimed_by not in ("", self.token):
                return False
            # A start that comes to the held step or tool would be refused (``LeaseHeld``), after
            # the task's own code had run once more. Nothing here says whether this one would
            # come to it, so a run that would not waits too.
            if view_run("", job.run_id.strip(), conn=conn).held:
                return False
            conn.execute(
                "UPDATE idempotency SET token = ?, lease_expires_at = ? WHERE key = ?",
                (self.token, self._until(), job_key(job.run_id)),
            )
            return True

    def let_go(self, job: Job) -> None:
        """Renew the claim on ``job`` no more: it was dropped with the job, or it runs out."""

        with self._guard:
            self._keys.discard(job_key(job.run_id))

    def release(self, job: Job) -> None:
        """End the claim on a job that stays queued, so that any server can start it at once.
        If the store fails, it runs out."""

        self.let_go(job)
        try:
            with (
                lock_wait_until(time.monotonic() + self._seconds),
                self._open() as db,
                db.transaction() as conn,
            ):
                _unclaim(conn, job, self.token)
        except Exception:
            return

    def _open(self) -> Store:
        return Store(self.store, migrate="verify", schema=self._schema, policy=None)

    def _until(self) -> str:
        return (utcnow() + timedelta(seconds=self._seconds)).isoformat()

    def _renew(self) -> None:
        """Renew every claim in one transaction three times a lease, while there is one."""

        while True:
            time.sleep(self._seconds / 3)
            with self._guard:
                keys = sorted(self._keys)
                if not keys:
                    self._renewing = False
                    return
            try:
                with (
                    lock_wait_until(time.monotonic() + self._seconds / 2),
                    self._open() as db,
                    db.transaction() as conn,
                ):
                    for key in keys:
                        conn.execute(
                            "UPDATE idempotency SET lease_expires_at = ? "
                            "WHERE key = ? AND token = ?",
                            (self._until(), key, self.token),
                        )
            except Exception:
                # Tried again at the next beat.
                continue


def _one(conn: Conn, key: str) -> Any:
    return conn.execute(_JOB + "key = ?", (key,)).fetchone()


def _jobs(rows: Any) -> list[Job]:
    found = [job for row in rows if (job := _job(row)) is not None]
    found.sort(key=lambda job: job.enqueued_at)
    return found


def _job(row: Any) -> Job | None:
    """The job ``row`` holds, or None for no row or one that is not a job."""

    if row is None:
        return None
    key, until = str(row["key"]), as_utc(row["lease_expires_at"])
    try:
        body = json.loads(str(row["result"] or ""))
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
        str(row["token"] or "") if until is not None and until > utcnow() else "",
    )
