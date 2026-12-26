"""Loopback HTTP runner for registered tasks (``keel serve``).

Serves the task table that ``--app MODULE:ATTR`` names (``examples/serve_tasks.py`` is an
offline one). It binds ``127.0.0.1`` by
default, and any other host needs a bearer token (ASCII, no whitespace or control characters)
that every route except ``GET /healthz`` checks, and the ``Host`` names clients will send
(``allowed_hosts``): a request under any other name is ``403``. Without ``--queue`` a
``POST /runs`` runs on the request thread; with it the request is stored as
``keel|serve|{run}`` (``keel.runtime.queue``) and answered ``202``, and a worker on any server
sharing the store starts it.

A ``POST`` for a run already executing here is ``409`` and never starts a second execution; a
later ``POST`` of that id replays without billing again. Cancel writes ``{run}:cancel``, the
row ``runs cancel`` writes, and does not interrupt the in-flight model call. ``SIGINT`` or
``SIGTERM`` drains (the current step finishes or is fenced, queued jobs stay in the store);
a second signal exits at once. A client has ``request_seconds`` to send a whole request, at
most ``max_requests`` connections are served at once, and a drain closes a connection that is
still sending its request when the grace ends. The banner redacts a store password.

This module holds ``Service``, which owns the server, its workers and the queue loop. The
routes are in ``handler.py``, flag and store checks in ``options.py``, and the command in
``cli.py``. The HTTP API page on the documentation site lists every route and status code.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterable
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, NamedTuple

from keel._checks import dollars
from keel._clock import utcnow
from keel.errors import Fenced, HoldLost, LeaseHeld
from keel.ops.pause import is_paused
from keel.runtime.control import fence_number, recorded_tenant, view_run
from keel.runtime.drain import Drained, clear_drain, drain_seconds, draining, request_drain
from keel.runtime.queue import (
    REFUSALS,
    STAMP_SECONDS,
    Claims,
    Job,
    never_opened,
    queued,
    stamp_served,
    store_end,
)
from keel.runtime.queue import drop as drop_job
from keel.runtime.run import App
from keel.runtime.tasks import Call as Call
from keel.runtime.tasks import Task, TaskTable, call_task, check_app_stores, fill_call
from keel.runtime.tasks import TaskFn as TaskFn
from keel.serve.handler import Handler, RequestTable, bind, status_of
from keel.serve.options import (
    accept_store,
    allowed_hosts_value,
    lease_value,
    log_internal,
    log_store_error,
    max_requests_value,
    probe_postgres,
    queue_flag,
    queue_size_value,
    request_seconds_value,
    require_public,
    workers_value,
)
from keel.store.dialect import is_postgres
from keel.store.readonly import open_readonly

# How often the dispatcher looks for a job while there may be one, and at most while the
# queue is empty. With no free worker slot it waits for one instead (``_no_room``).
_BUSY_POLL_SECONDS = 0.05
_IDLE_POLL_SECONDS = 0.8
# How often the listener and its watchdog look whether to stop. ``serve_forever`` takes half a
# second when it is given none, and every stop waits for up to one.
_STOP_POLL_SECONDS = 0.05
# How long a job waits after the store failed under it: the first pause, doubled each time up
# to the longest. The log says so each time, and that the queue cannot be read this often.
_STORE_PAUSE_SECONDS = 0.5
_LONGEST_STORE_PAUSE_SECONDS = 30.0


def _claims_held() -> bool:
    """Test seam: tests hold the queue so a 202 can be observed before a worker starts the job."""

    return False


class _Ended(NamedTuple):
    """A start that ended while its job could not be dropped. ``error`` is what it raised and
    the store could not take yet, and None when only the drop is left. ``fence`` is the run's
    before the start."""

    job: Job
    error: Exception | None
    fence: int


class Service:
    """The loopback server. ``start`` binds, ``stop`` drains and closes."""

    def __init__(
        self,
        store: str,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        schema: str | None = None,
        spend_cap: float = 1.0,
        account_cap: float | None = None,
        token: str | None = None,
        allowed_hosts: Iterable[str] = (),
        workers: int = 8,
        lease_seconds: float = 30.0,
        queue: bool = False,
        queue_size: int = 256,
        request_seconds: float = 10.0,
        max_requests: int | None = None,
        tasks: TaskTable,
    ) -> None:
        check_app_stores(tasks, store, schema)
        self.store = store
        self.host = host
        self.port = port
        self.schema = schema
        self.spend_cap = dollars(
            spend_cap, "spend_cap", zero_ok=True, hint="Use a value such as 1 or 0.50."
        )
        if account_cap is not None:
            dollars(account_cap, "account_cap", hint="Pass None for no account cap.")
        self.account_cap = account_cap
        self.token = token
        # Host names the service answers besides the loopback ones, as a Host header has them.
        self.allowed_hosts = frozenset(allowed_hosts_value(allowed_hosts, None))
        self.workers = workers_value(workers)
        self.lease_seconds = lease_value(lease_seconds)
        self.queue = queue_flag(queue)
        self.queue_size = queue_size_value(queue_size)
        # How long a client has to send one whole request, and how many connections are
        # served at once. Together they bound what slow clients can hold.
        self.request_seconds = request_seconds_value(request_seconds)
        self.max_requests = max_requests_value(max_requests, self.workers)
        self._requests = RequestTable(self.max_requests)
        self._slots = threading.Lock()
        self._busy = 0
        self._queue_wake = threading.Event()
        self._queue_stop = threading.Event()
        self._dispatcher: threading.Thread | None = None
        self._worker_guard = threading.Lock()
        self._workers: set[threading.Thread] = set()
        self._worker_join_seconds = 30.0
        self._skip_guard = threading.Lock()
        self._skipped_tasks: set[str] = set()
        # Runs not to start here yet, until when: another process held the run at its last
        # start here, or the store failed under it (``_wait_for_store``).
        self._not_before: dict[str, float] = {}
        # The last pause of each run the store failed under, and when the log last said that
        # the queue cannot be read, monotonic.
        self._store_pauses: dict[str, float] = {}
        # Why each of those waits: the error, for ``store_wait``.
        self._store_errors: dict[str, BaseException] = {}
        # Starts that ended here while the store could not take the end or drop the job.
        self._ended: dict[str, _Ended] = {}
        self._claims = Claims(store, schema, self.lease_seconds)
        self._unread_logged: float | None = None
        # When this server last stamped the store as served (``stamp_served``), monotonic.
        self._stamped: float | None = None
        # True once this server has read its store's catalog, so a store that then goes
        # missing is told from one that the first run has yet to create.
        self._store_seen = False
        self.tasks = tasks
        self._guards = threading.Lock()
        # The runs executing here.
        self._runs: set[str] = set()
        self.httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> tuple[str, int]:
        """Bind and serve on a background thread. Returns host and port."""

        self._open_store()
        require_public(self.host, self.token, self.allowed_hosts)
        self.httpd = bind(self.host, self.port, self._handler(), self)
        self._start_dispatcher()
        self._thread = threading.Thread(
            target=self.httpd.serve_forever, args=(_STOP_POLL_SECONDS,), daemon=True
        )
        self._thread.start()
        bound = self.httpd.server_address
        return str(bound[0]), int(bound[1])

    def serve_forever(self) -> None:
        """Serve on this thread until ``stop`` or a drain signal."""

        if self.httpd is None:
            self._open_store()
            require_public(self.host, self.token, self.allowed_hosts)
            self.httpd = bind(self.host, self.port, self._handler(), self)
        self._start_dispatcher()
        watchdog = threading.Thread(target=self._stop_when_draining, daemon=True)
        watchdog.start()
        try:
            self.httpd.serve_forever(_STOP_POLL_SECONDS)
        finally:
            self._stop_dispatcher()

    def _open_store(self) -> None:
        """Fold ``store`` and probe Postgres, keeping the folded URL even when the probe fails.

        Keeping it means a later log line cannot put the original secret back.
        """

        checked = accept_store(self.store)
        self.store = checked
        self._claims.store = checked
        if is_postgres(checked):
            probe_postgres(checked)

    def stop(self) -> None:
        """Drain, then close the listening socket.

        Clears only a drain this call started, and only once every worker has exited, so a
        prior signal or a worker that outlives the join keeps the process draining.
        """

        was_draining = draining()
        request_drain()
        self._stop_dispatcher()
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        with self._worker_guard:
            alive = any(worker.is_alive() for worker in self._workers)
        if not was_draining and not alive:
            clear_drain()

    def _stop_when_draining(self) -> None:
        while not draining():
            time.sleep(_STOP_POLL_SECONDS)
        # Reads stay up until in-flight runs finish; then the listener closes so the process exits.
        # ``server_close`` gives a request still being read until the grace ends, then closes it.
        deadline = time.monotonic() + drain_seconds()
        while time.monotonic() < deadline:
            with self._slots:
                busy = self._busy
            if busy == 0:
                break
            time.sleep(_STOP_POLL_SECONDS)
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()

    def _try_lock(self, run_id: str) -> bool:
        """Take this run's lock, or return False when it is already held.

        The check and the add happen under ``_guards``, as the release does, so a finisher
        and a new caller cannot both believe they own the run.
        """

        with self._guards:
            if run_id in self._runs:
                return False
            self._runs.add(run_id)
            return True

    def _unlock(self, run_id: str) -> None:
        with self._guards:
            self._runs.discard(run_id)

    def _acquire_slot(self) -> bool:
        """Take a worker slot, or return False; check and increment share one lock."""

        with self._slots:
            if self._busy >= self.workers:
                return False
            self._busy += 1
            return True

    def _release_slot(self) -> None:
        with self._slots:
            was_full = self._busy >= self.workers
            self._busy -= 1
        if was_full:
            # The dispatcher waits for this while no slot is free.
            self._queue_wake.set()

    def pool_view(self) -> dict[str, object]:
        """The ``GET /pool`` body; ``queued`` counts the jobs on this store that this process
        is not running."""

        with self._slots:
            busy = self._busy
        view: dict[str, object] = {"workers": self.workers, "busy": busy, "draining": draining()}
        if self.queue:
            jobs = queued(self.store, schema=self.schema)
            view["queued"] = sum(1 for job in jobs if not self._held(job.run_id))
        return view

    def _held(self, run_id: str) -> bool:
        with self._guards:
            return run_id in self._runs

    def _start_dispatcher(self) -> None:
        if not self.queue or self._dispatcher is not None:
            return
        self._queue_stop.clear()
        self._dispatcher = threading.Thread(target=self._dispatch_loop, name="serve-queue")
        self._dispatcher.start()

    def _stop_dispatcher(self) -> None:
        self._queue_stop.set()
        self._queue_wake.set()
        dispatcher = self._dispatcher
        if dispatcher is not None and dispatcher is not threading.current_thread():
            dispatcher.join(timeout=5)
        with self._worker_guard:
            workers = list(self._workers)
        for worker in workers:
            worker.join(timeout=self._worker_join_seconds)

    def _dispatch_loop(self) -> None:
        # An empty queue is polled less often, up to _IDLE_POLL_SECONDS; an enqueue on this
        # server wakes the loop at once, and so does a slot that comes free on a full one.
        wait = _BUSY_POLL_SECONDS
        while not self._queue_stop.is_set():
            self._queue_wake.wait(self._until_stamp() if self._no_room() else wait)
            woken = self._queue_wake.is_set()
            self._queue_wake.clear()
            if self._queue_stop.is_set():
                return
            if self._pump() or woken:
                wait = _BUSY_POLL_SECONDS
            else:
                wait = min(wait * 2, _IDLE_POLL_SECONDS)

    def _no_room(self) -> bool:
        """Whether a look at the queue could change nothing: every slot is taken, and no job
        here has a store error whose note must go when the job is cancelled or a peer ends it."""

        with self._slots:
            if self._busy < self.workers:
                return False
        with self._skip_guard:
            return not self._store_pauses and not self._ended

    def _until_stamp(self) -> float:
        """Seconds until the store is to be stamped again, or tried again after a failure."""

        left = 0.0 if self._stamped is None else self._stamped + STAMP_SECONDS - time.monotonic()
        return max(left, _IDLE_POLL_SECONDS)

    def _claims_allowed(self) -> bool:
        return not draining() and not _claims_held()

    def _pump(self) -> bool:
        """Start queued jobs while slots are free. False when there was nothing to start.
        The queue is not read while none is free (``_no_room``).

        A job this process runs is skipped, and so is one a peer has claimed: the peer drops
        it when it is done, or its claim runs out. So is, for a while, one whose run another
        process held at its last start here, and one the store failed under
        (``_wait_for_store``).
        """

        if self._queue_stop.is_set() or not self._claims_allowed():
            return True
        now = time.monotonic()
        try:
            # ``keel runs health`` and ``tick`` read the stamp: a queue server takes jobs here.
            if self._stamped is None or now - self._stamped >= STAMP_SECONDS:
                if stamp_served(self.store, schema=self.schema):
                    self._stamped = now
            if self._no_room():
                return True
            jobs = queued(self.store, schema=self.schema)
        except Exception as exc:
            # A store that will not open, or is at another catalog version: look again later.
            said = self._unread_logged
            if said is None or now - said >= _LONGEST_STORE_PAUSE_SECONDS:
                self._unread_logged = now
                headline = (
                    "keel serve: the queue cannot be read, so queued runs wait and stay "
                    f"queued. This server keeps trying. {type(exc).__name__}: {exc}"
                )
                log_store_error(exc, self.store, headline)
            return False
        started = False
        with self._skip_guard:
            skipped = frozenset(self._skipped_tasks)
            self._not_before = {
                run: until for run, until in self._not_before.items() if until > now
            }
            later = set(self._not_before)
            # A job cancelled, or finished by a peer, takes its pause with it.
            listed = {job.run_id for job in jobs}
            for run in self._store_pauses.keys() - listed:
                self._forget(run)
            for run in self._ended.keys() - listed:
                self._forget(run)
        for job in jobs:
            if self._queue_stop.is_set() or not self._claims_allowed():
                return True
            if job.task in skipped or job.run_id in later or self._held(job.run_id):
                continue
            if job.claimed_by not in ("", self._claims.token):
                continue
            if not self._acquire_slot():
                return True
            if not self._try_lock(job.run_id):
                self._release_slot()
                continue
            worker = threading.Thread(target=self._run_job, args=(job,))
            with self._worker_guard:
                self._workers.add(worker)
            worker.start()
            started = True
        return started

    def _run_job(self, job: Job) -> None:
        """Claim ``job`` and start its run, holding a slot and the run's lock, and drop the job
        once the run stopped where a new start would not move it on. A job the store failed
        under before the task started stays queued and waits (``_wait_for_store``)."""

        # A child os.fork made inside the task unwinds through here with the parent's job:
        # the job and the run are the parent's, so the child writes neither and gets its error
        # as it raised it. It leaves the slot, the run's lock and the worker set alone too: a
        # lock another thread of the parent held at the fork is held for good in the child.
        parent = os.getpid()
        done = False
        claimed = False
        store_failed = False
        try:
            task = self.tasks.get(job.task)
            if task is None:
                # A peer that has this task can still run it. This process will not.
                with self._skip_guard:
                    self._skipped_tasks.add(job.task)
                return
            if draining():
                return
            try:
                taken = self._claims.take(job)
                if taken is None:
                    # Cancelled (``cancel_run`` drops it) or done since the list was read.
                    return
                claimed = taken
                with self._skip_guard:
                    ended = self._ended.get(job.run_id)
                if ended is not None and ended.job == job:
                    if ended.error is not None and (not claimed or self._running(job.run_id)):
                        # Another process started it, or the mark of the start that failed has
                        # not run out: its outcome is not known yet.
                        store_failed = True
                        self._wait_for_store(job, ended.error)
                        return
                    done = self._store_end(task, ended)
                    if done:
                        return
                if not claimed:
                    # A run whose worker died is still leased for a while: look again soon.
                    with self._skip_guard:
                        self._not_before[job.run_id] = time.monotonic() + 1.0
                    return
                # Every store read before the task is here: a store that fails now says
                # nothing about the job, which was accepted and must not be dropped for it.
                fence = self._fence(job.run_id)
                call = self._call(job.run_id, job.payload, job.tenant)
                fill_call(task, call)
            except Exception as exc:
                store_failed = True
                self._wait_for_store(job, exc)
                return
            try:
                word = status_of(call_task(task, call))
            except (LeaseHeld, Fenced, HoldLost, Drained) as exc:
                if os.getpid() != parent:
                    raise
                # Another process holds the run, or took it over while this one was stalled:
                # its outcome is that process's to store. ``Drained`` comes from a durable_tool
                # the task called outside ``run()``: the drain gave the step back. The job stays.
                if isinstance(exc, LeaseHeld):
                    with self._skip_guard:
                        self._not_before[job.run_id] = time.monotonic() + self.lease_seconds
                return
            except Exception as exc:
                if os.getpid() != parent:
                    raise
                ended = _Ended(job, exc, fence)
                try:
                    done = self._store_end(task, ended)
                except Exception as err:
                    # Why it ended is not in the run yet, and the task may have acted: the job
                    # stays, and its next turn stores that before anything is started.
                    with self._skip_guard:
                        self._ended[job.run_id] = ended
                    log_internal(
                        exc, self.store, self.tenant_of(task, job.run_id), run_id=job.run_id
                    )
                    store_failed = True
                    self._wait_for_store(job, err)
                else:
                    if not done:
                        store_failed = True
                        self._wait_for_store(job, exc)
                return
            if os.getpid() != parent:
                return
            # A waiting, denied or failed run stored why it stopped and continues when posted
            # again; keeping the job would start it again at once, in a loop. A paused run is
            # dropped too: after a resume, tick or a new POST /runs continues it.
            done = word != "interrupted" or is_paused(self.store, job.run_id, schema=self.schema)
        finally:
            if os.getpid() == parent:
                if done:
                    # Marked first, so a read of the run says how it ended (``dropping``).
                    with self._skip_guard:
                        self._ended[job.run_id] = _Ended(job, None, 0)
                    try:
                        drop_job(self.store, job, schema=self.schema, token=self._claims.token)
                    except Exception as exc:
                        # The job stays, and its next turn here only drops it: the task may
                        # have acted before its ``run()``.
                        store_failed = True
                        self._wait_for_store(job, exc)
                if claimed and (done or store_failed):
                    self._claims.let_go(job)
                elif claimed:
                    self._claims.release(job)
                    # It stays queued, and the slot it frees is looked at right away: without
                    # a pause a start that gives up at once would be made again without end.
                    with self._skip_guard:
                        soon = time.monotonic() + _BUSY_POLL_SECONDS
                        until = self._not_before.get(job.run_id, 0.0)
                        self._not_before[job.run_id] = max(until, soon)
                if not store_failed:
                    with self._skip_guard:
                        self._forget(job.run_id)
                self._unlock(job.run_id)
                self._release_slot()
                with self._worker_guard:
                    self._workers.discard(threading.current_thread())

    def _wait_for_store(self, job: Job, exc: BaseException) -> None:
        """Leave ``job`` queued for a pause that doubles each time, and log why it waits."""

        with self._skip_guard:
            last = self._store_pauses.get(job.run_id)
            pause = _STORE_PAUSE_SECONDS if last is None else last * 2
            pause = min(pause, _LONGEST_STORE_PAUSE_SECONDS)
            self._store_pauses[job.run_id] = pause
            self._not_before[job.run_id] = time.monotonic() + pause
            self._store_errors[job.run_id] = exc
        headline = (
            f"keel serve: run {job.run_id} stays queued: the store failed "
            f"({type(exc).__name__}: {exc}). This server tries it again in {pause:g} seconds."
        )
        log_store_error(exc, self.store, headline)
        # Kept for ``store_wait``, without the frames of the start it ended.
        exc.__traceback__ = None

    def _forget(self, run_id: str) -> None:
        self._store_pauses.pop(run_id, None)
        self._store_errors.pop(run_id, None)
        self._ended.pop(run_id, None)

    def ended(self, run_id: str) -> bool:
        """Whether a start of ``run_id`` ended here and its job could not be dropped yet."""

        with self._skip_guard:
            return run_id in self._ended

    def dropping(self, run_id: str) -> Job | None:
        """The job of ``run_id`` whose start ended here, with its end on record."""

        with self._skip_guard:
            ended = self._ended.get(run_id)
        return ended.job if ended is not None and ended.error is None else None

    def store_wait(self, run_id: str) -> tuple[BaseException, datetime] | None:
        """The store error a queued run waits for on this server, and when it is tried next."""

        with self._skip_guard:
            exc = self._store_errors.get(run_id)
            left = self._not_before.get(run_id, 0.0) - time.monotonic()
        return None if exc is None else (exc, utcnow() + timedelta(seconds=max(left, 0.0)))

    def _fence(self, run_id: str) -> int:
        with open_readonly(self.store, schema=self.schema) as reader:
            return fence_number(reader, run_id)

    def _running(self, run_id: str) -> bool:
        with open_readonly(self.store, schema=self.schema) as reader:
            return view_run(reader, run_id).status == "running"

    def _store_end(self, task: Task, ended: _Ended) -> bool:
        """Store why a start ended, so its job may be dropped. False when the store failed
        before the start opened the run: it is to be started again."""

        job, exc, fence = ended
        if exc is None:
            return True
        app = isinstance(task, App)
        if never_opened(self.store, job, exc, fence, app=app, schema=self.schema):
            return False
        tenant = task.tenant_id if isinstance(task, App) else None
        store_end(self.store, job, exc, fence, app=app, tenant=tenant, schema=self.schema)
        if not isinstance(exc, REFUSALS):
            log_internal(exc, self.store, self.tenant_of(task, job.run_id), run_id=job.run_id)
        return True

    def tenant_of(self, task: Task, run_id: str) -> str | None:
        """The tenant whose secrets scrub an error of ``task``'s run, or None when unknown.

        An ``App`` names its tenant; a task function's is the one its run recorded. None for a
        run that recorded none, or when the store cannot be read. ``public_message`` then uses
        no tenant's secrets and ``log_internal`` every tenant's.
        """

        if isinstance(task, App):
            return task.tenant_id
        return recorded_tenant(self.store, run_id, schema=self.schema)

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        return type("Handler", (Handler,), {"service": self})

    def _call(self, run_id: str, given: dict[str, Any], tenant: str = "") -> Call:
        return Call(
            store=self.store,
            run_id=run_id,
            input=given,
            spend_cap=self.spend_cap,
            account_cap=self.account_cap,
            schema=self.schema,
            lease_seconds=self.lease_seconds,
            tenant=tenant,
        )
