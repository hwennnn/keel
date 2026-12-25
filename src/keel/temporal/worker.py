"""The activities behind ``RunWorkflow``, the worker that hosts them, and ``start_task``."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import functools
import importlib
import json
import logging
import os
import pkgutil
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar

from temporalio import activity
from temporalio.client import Client, WorkflowExecutionStatus, WorkflowHandle
from temporalio.exceptions import ApplicationError
from temporalio.worker import Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from keel.api import RunResult
from keel.errors import (
    ApprovalRefused,
    CancelRefused,
    KeelError,
    LeaseHeld,
    SignalConflict,
    UnknownStore,
)
from keel.ops.actions import cancel_run
from keel.ops.approval import approve, deny, missing_request
from keel.ops.pause import is_paused
from keel.runtime.control import HOST_TEMPORAL, refuse_new_dots, run_host, view_run
from keel.runtime.credentials import (
    SCRUB_HEAD,
    known_secrets,
    public_head,
    public_message,
    scrub_result,
)
from keel.runtime.drain import drain_seconds, draining
from keel.runtime.keys import check_run_id, wait_key
from keel.runtime.run import App
from keel.runtime.status import run_status
from keel.runtime.steps import abandoned_run
from keel.runtime.waits import signal
from keel.spend.ledger import StepHeld
from keel.store.dialect import is_postgres, missing_relation
from keel.store.idempotency import LeaseHeld as KeyHeld
from keel.store.patience import store_wait
from keel.store.readonly import open_readonly
from keel.temporal.workflow import (
    ATTEMPT,
    DELIVER,
    DELIVERY_DEFERRED,
    EARLY_DECISION,
    INVALID_DELIVERY,
    TASK_QUEUE,
    Delivery,
    RunOutcome,
    RunRequest,
    RunWorkflow,
)

HEARTBEAT_EVERY = 5.0
# Activities a worker runs at once, Temporal's own default. Each running attempt holds a thread
# for the whole attempt, so the attempt pool has this many.
MAX_ACTIVITIES = 100
# Threads for deliveries: each is one short store write. They are apart from the attempt
# threads so a cancel or an approval never waits for a step to finish.
DELIVERY_THREADS = 4
# Tries of one delivery that fails with an error that does not mean "the store is away". After
# this many the activity gives up with ``DELIVERY_DEFERRED`` and the workflow moves the item
# behind the others, so it never blocks them.
DELIVERY_TRIES = 8
# An attempt whose activity was cancelled waits for its step thread this long past the drain
# grace (``KEEL_DRAIN_SECONDS``, 25 by default) before it gives the activity back.
STOP_MARGIN = 5.0
# How long a cancelled attempt waits to learn from the server how its workflow ended.
_DESCRIBE_SECONDS = 10.0
# A workflow in one of these states will run no more attempts of the run and has stored no
# cancel mark itself, or may not have: the run has to be told to stop.
_STOPPED = frozenset(
    {
        WorkflowExecutionStatus.TERMINATED,
        WorkflowExecutionStatus.TIMED_OUT,
        WorkflowExecutionStatus.CANCELED,
        WorkflowExecutionStatus.FAILED,
    }
)
# An attempt that finds a step held by another worker waits for it this long past the app's
# ``lease_seconds``. A holder that died stops renewing, so its lease is over by then. One that
# is alive keeps the step, and the attempt gives the run back to the workflow as ``held``.
LEASE_MARGIN = 5.0
# How often a waiting attempt looks whether the run is free.
LEASE_POLL = 1.0
# How long one look at a run's lease may go unanswered before its attempt is given up, in
# seconds the worker was awake. A look ends by itself in far less: a connection is tried for 5
# seconds, a server that went silent is dropped after 20, a statement waits 20 for a lock and a
# store that is away is waited for 30 (``KEEL_STORE_WAIT_SECONDS``; the limit is twice that when
# it is set longer). All of them one after the other, and a wait for a free thread before them,
# stay well under five minutes, so only a look that will not come back reaches it.
LOOK_LIMIT = 300.0
# The error type of a run id ``run()`` refuses, such as one with ``:`` or the ``keel|`` head.
INVALID_RUN_ID = "InvalidRunId"
# The error type of an attempt whose run stopped holding any lease while its thread ran.
LEASE_LOST = "LeaseLost"
# The errors that mean another worker holds the step: nothing was tried.
_HELD = (LeaseHeld, KeyHeld, StepHeld)
_log = logging.getLogger(__name__)
_T = TypeVar("_T")
# A wait whose deadline is past or near is checked again after this long,
# so a store clock a little behind the worker's cannot spin the workflow.
_MIN_WAKE = 1.0
# How often a paused run looks again whether it was resumed, without a resume signal.
PAUSED_LOOK = 60.0


class Activities:
    """The attempt and delivery activities over one table of apps.

    ``attempts`` is how many attempts run at once: give it the worker's
    ``max_concurrent_activities``, as ``build_worker`` does. Attempts and deliveries run on
    thread pools of their own, not on the event loop's default one, which is smaller than the
    worker's activity limit and would make a delivery queue behind running attempts.
    """

    def __init__(
        self,
        apps: Mapping[str, App],
        *,
        attempts: int = MAX_ACTIVITIES,
    ) -> None:
        if not apps:
            raise ValueError("the worker needs at least one app")
        for name, app in apps.items():
            if not isinstance(app, App):
                raise TypeError(f"app {name!r} is a {type(app).__name__}, not an App")
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        self.apps = dict(apps)
        # Threads start on first use and end when the pool is collected or the process exits.
        self._attempts = ThreadPoolExecutor(attempts, thread_name_prefix="keel-attempt")
        self._deliveries = ThreadPoolExecutor(DELIVERY_THREADS, thread_name_prefix="keel-deliver")

    def _app(self, task: str) -> App:
        try:
            return self.apps[task]
        except KeyError:
            raise ApplicationError(
                public_message(f"this worker has no task {task!r}"),
                type="UnknownTask",
                non_retryable=True,
            ) from None

    @activity.defn(name=ATTEMPT)
    async def attempt(self, req: RunRequest) -> RunOutcome:
        """Run the task once and report its status. An interruption or a held lease is
        retried; an error that another attempt would meet again (``KeelError.retryable``) is
        not, nor is an error from a write step whose tool has no ``reconcile``
        (``_write_not_to_repeat``).

        The steps run on a thread, and this coroutine heartbeats for them. When Temporal
        cancels the activity, the thread is told to stop too (``_cancelled``): it would
        otherwise run, and bill, every step the task has left.

        The heartbeat says "this run is held", not only "this process is up". A running step
        renews its lease, and the run's open mark, from the step's own threads. If the run
        holds no live lease for the app's ``lease_seconds`` plus ``LEASE_MARGIN``, the step
        thread is not doing its work: the attempt stops heartbeating and fails as
        ``LEASE_LOST``, and Temporal starts another, which the store lets take the run over.
        So does a store that leaves one look at the lease unanswered for ``LOOK_LIMIT``.
        """

        app = self._app(req.task)
        started = os.getpid()
        # Set to stop the thread at its next step boundary, with the run left resumable.
        stop = threading.Event()
        work = _in_thread(self._attempts, _attempt, app, req.run_id, req.input, stop)
        lease = _LeaseWatch(self._deliveries, app, req.run_id)
        try:
            while True:
                _same_process(started)
                if not lease.live():
                    stop.set()
                    work.add_done_callback(_forget)
                    raise ApplicationError(
                        public_message(
                            f"run {req.run_id}: {lease.lost_why} while the attempt ran",
                            app.tenant_id or None,
                        ),
                        type=LEASE_LOST,
                    )
                activity.heartbeat()
                done, _ = await asyncio.wait({work}, timeout=HEARTBEAT_EVERY)
                _same_process(started)
                if done:
                    return _numbered(work.result(), app.tenant_id or None)
        except asyncio.CancelledError:
            _same_process(started)
            return await self._cancelled(app, req.run_id, work, stop)

    async def _cancelled(
        self, app: App, run_id: str, work: asyncio.Future[RunOutcome], stop: threading.Event
    ) -> RunOutcome:
        """Stop the step thread of an attempt whose activity Temporal cancelled, and wait for it.

        Why the activity was cancelled decides what the run is told:

        - The workflow is gone: terminated, timed out, cancelled or failed. Nothing will run
          another attempt, so the run's cancel mark is stored and the run reads ``cancelled``.
          Temporal tells a terminated workflow's activity nothing; the activity learns of it
          from the answer to its next heartbeat, as "not found". The same answer comes for an
          attempt Temporal timed out and is trying again, so the workflow is asked for.
        - The worker is shutting down. The run stays resumable, with no cancel mark: the
          thread stops at its next step boundary and the attempt is retried elsewhere.
        - Anything else (this attempt was timed out, paused or reset). Another attempt owns
          the run now. The thread stops at its next step boundary, with no cancel mark.

        Either way the thread finishes the step it is in: a tool call cannot be interrupted.
        The activity waits for it, heartbeating, for the drain grace plus ``STOP_MARGIN``, so
        a shutdown reports how the attempt ended and a slot is not reused under a live step.
        """

        details = activity.cancellation_details()
        shutdown = details is not None and details.worker_shutdown
        gone = details is not None and (
            details.cancel_requested or (details.not_found and await _workflow_stopped())
        )
        if gone:
            marking = _in_thread(self._deliveries, _stop_run, app, run_id)
            await _despite_cancels(marking)
            if marking.exception() is not None:
                _log.warning("run %s: the cancel mark was not stored", run_id, exc_info=True)
        # A drain already stops the thread at its next step boundary and hands the run on.
        if not (shutdown and draining()):
            stop.set()
        ended = await _despite_cancels(work, seconds=drain_seconds() + STOP_MARGIN, beat=shutdown)
        if not ended:
            # The step outlived the wait. The thread still stops at its boundary.
            work.add_done_callback(_forget)
            if shutdown:
                return _numbered(
                    RunOutcome(
                        run_id,
                        "interrupted",
                        reason="the worker shut down while a step was running",
                    ),
                    app.tenant_id or None,
                )
            raise asyncio.CancelledError
        if shutdown:
            return _numbered(work.result(), app.tenant_id or None)
        _forget(work)
        raise asyncio.CancelledError

    @activity.defn(name=DELIVER)
    async def deliver(self, item: Delivery) -> None:
        """Store a signal, a decision, or the cancel mark through the runtime."""

        app = self._app(item.task)
        started = os.getpid()
        await _in_thread(self._deliveries, _deliver, app, item, activity.info().attempt)
        _same_process(started)


class _LeaseWatch:
    """Whether the run of a running attempt still holds a lease, looked up off the event loop.

    A look is one read of the store on ``pool``, at most every third of the lease and never
    more often than the heartbeat. ``live`` never waits for it: it answers from the last look.
    The lease is lost once looks have read none for ``grace`` seconds, counted from the first
    that did. Time alone says nothing: a look that waits for a thread of ``pool`` or is still
    reading, and a process that stood still for longer than the grace, have read no loss. A
    store that cannot be read counts as held, so an outage does not fail the attempt here. An
    app with no lease (``lease_seconds`` of 0 or less) is always live.

    A look that never returns would keep a dead attempt for ever, so one with no answer for
    ``LOOK_LIMIT`` counts as lost too. Only time this process was awake adds to it: a gap
    between two calls of ``live`` counts for two heartbeats at most. ``lost_why`` says which of
    the two it was.

    This decides when Temporal may try again, not who may write. A run another worker took over
    has a live lease, so it reads as held here. The store refuses the first worker where it
    writes (``Fenced``), whatever this answers.
    """

    def __init__(self, pool: ThreadPoolExecutor, app: App, run_id: str) -> None:
        self._pool, self._app, self._run_id = pool, app, run_id
        seconds = float(app.lease_seconds)
        self._on = seconds > 0
        self.grace = max(0.0, seconds) + LEASE_MARGIN
        self._every = max(HEARTBEAT_EVERY, seconds / 3)
        self._next = time.monotonic() + self._every
        self._look: asyncio.Future[bool] | None = None
        # When the first of the looks in a row that read no lease was answered.
        self._none_since: float | None = None
        self._lost = False
        self.lost_why = f"no lease was renewed for {self.grace:g} s"
        # Seconds awake since the look in flight was sent, and when ``live`` was last called.
        self._unanswered = 0.0
        self._called = time.monotonic()
        self._patience = max(LOOK_LIMIT, 2 * store_wait())

    def live(self) -> bool:
        if not self._on:
            return True
        now = time.monotonic()
        awake, self._called = min(now - self._called, 2 * HEARTBEAT_EVERY), now
        if self._look is not None and not self._look.done():
            self._unanswered += awake
            if self._unanswered > self._patience:
                self._lost = True
                self.lost_why = (
                    f"the store did not answer a look at its lease for {self._patience:g} s"
                )
        if self._look is not None and self._look.done():
            if self._look.cancelled() or self._look.exception() is not None or self._look.result():
                self._none_since = None
            elif self._none_since is None:
                self._none_since = now
            self._lost = self._none_since is not None and now - self._none_since > self.grace
            self._look = None
            self._next = now + self._every
        if self._look is None and now >= self._next:
            self._look = _in_thread(self._pool, _held_now, self._app, self._run_id)
            self._unanswered = 0.0
        return not self._lost


def _in_thread(pool: ThreadPoolExecutor, fn: Callable[..., _T], *args: Any) -> asyncio.Future[_T]:
    """Run ``fn`` on ``pool`` with the caller's context, as ``asyncio.to_thread`` would."""

    call = functools.partial(contextvars.copy_context().run, fn, *args)
    return asyncio.get_running_loop().run_in_executor(pool, call)


def _numbered(outcome: RunOutcome, tenant: str | None) -> RunOutcome:
    """``outcome`` as the activity returns it to Temporal's history: masked
    (``_public_outcome``), with the activity's attempt number for the workflow's count of
    failures. Every return of the ``attempt`` activity goes through here."""

    shown = _public_outcome(outcome, tenant)
    return dataclasses.replace(shown, attempt=activity.info().attempt)


def _public_outcome(outcome: RunOutcome, tenant: str | None) -> RunOutcome:
    """``outcome`` with every text in it masked as every way out masks it (``public_message``,
    which runs ``mask_secrets``): the reason a check or a refusal gave, and the step
    names. ``wait`` is kept as it is: the workflow matches it against the step a decision
    names, which the sender wrote into the history already."""

    return dataclasses.replace(
        outcome,
        reason=public_message(outcome.reason, tenant) if outcome.reason else outcome.reason,
        steps=[public_message(name, tenant) for name in outcome.steps],
        replayed=[public_message(name, tenant) for name in outcome.replayed],
        skipped=[public_message(name, tenant) for name in outcome.skipped],
    )


async def _despite_cancels(
    work: asyncio.Future[Any], *, seconds: float | None = None, beat: bool = False
) -> bool:
    """Wait for ``work`` to end, up to ``seconds``, through any further cancel of this task.

    A cancelled activity can be cancelled again, by a failed heartbeat for one. The wait is
    what lets the step thread stop cleanly, so it goes on. True when ``work`` ended.
    """

    loop = asyncio.get_running_loop()
    end = None if seconds is None else loop.time() + seconds
    while not work.done():
        left = HEARTBEAT_EVERY if end is None else min(HEARTBEAT_EVERY, end - loop.time())
        if left <= 0:
            return False
        if beat:
            with contextlib.suppress(Exception):
                activity.heartbeat()
        try:
            await asyncio.wait({work}, timeout=left)
        except asyncio.CancelledError:
            continue
    return True


def _forget(work: asyncio.Future[Any]) -> None:
    """Read the outcome of a thread no one waits for, so asyncio does not warn about it."""

    if not work.cancelled():
        work.exception()


async def _workflow_stopped() -> bool:
    """Whether the workflow this activity belongs to has ended without finishing its run.

    False when it is still running, which means only this attempt was given up, and when the
    server cannot be asked: the thread is stopped either way, and a cancel mark is for good.
    """

    info = activity.info()
    workflow_id = getattr(info, "workflow_id", None)
    if not workflow_id:
        return False
    try:
        handle = activity.client().get_workflow_handle(
            workflow_id, run_id=getattr(info, "workflow_run_id", None)
        )
        look = asyncio.ensure_future(handle.describe())
    except Exception:
        return False
    if not await _despite_cancels(look, seconds=_DESCRIBE_SECONDS):
        look.cancel()
        return False
    if look.exception() is not None:
        return False
    return look.result().status in _STOPPED


def _stop_run(app: App, run_id: str) -> None:
    """Store the run's cancel mark, unless it has one or has nothing left to stop."""

    store = os.fspath(app.store)
    try:
        if run_status(store, run_id, schema=app.schema).cancelled:
            # The workflow stored it when it was cancelled.
            return
        cancel_run(
            store,
            run_id,
            by="temporal",
            note="the workflow closed while an attempt was running",
            allow_unknown=True,
            schema=app.schema,
        )
    except (CancelRefused, UnknownStore):
        # The run finished, or never started.
        return


def _same_process(started: int) -> None:
    """Refuse to go on with an activity in a child ``os.fork`` made on the worker's loop thread.

    The activity, its heartbeats and its outcome are the parent's. Keel sends nothing for it
    from the child; temporalio may still report the error raised here from the child's copy of
    its loop, which Keel cannot stop.
    """

    if os.getpid() != started:
        raise RuntimeError(
            "this Temporal activity was copied into a child of os.fork; the child reports "
            "nothing for it, the parent does"
        )


def _attempt(
    app: App,
    run_id: str,
    given: dict[str, Any] | None,
    stop: threading.Event | None = None,
) -> RunOutcome:
    """Run one attempt; a failure reaches Temporal as an ``ApplicationError`` with scrubbed text.

    ``stop``, once set, ends the attempt at its next step boundary with the run
    ``interrupted``, as cancelling ``App.async_run`` does.

    Two ends are neither a result nor a failure, and are returned as an outcome the workflow
    answers with another attempt: ``interrupted``, when a drain or ``stop`` gave the run back,
    and ``held``, when another worker still held a step after the wait in ``_run_when_free``.
    Raising for them would spend the tries ``max_attempts`` allows for real failures.

    Temporal keeps an activity's error message, cause chain and traceback in the workflow
    history, outside Keel's store, so the raw error is not chained: a step error that echoes a
    provider key or a tenant's secret would stay there. A step's own ``ApplicationError`` keeps
    its type, retry settings and category, and its details as one masked JSON text (``_public``).
    A child ``os.fork`` made inside a step gets its own error as raised, with nothing converted
    for Temporal: the attempt is the parent's.
    """

    tenant = app.tenant_id or None
    started = os.getpid()
    # This thread runs in a copy of the activity's context, so the mark is this attempt's.
    abandoned_run.set(stop)
    try:
        # The validator ``run()`` uses: an id it refuses fails the same way on every try.
        refuse_new_dots(app.store, check_run_id(run_id), schema=app.schema)
    except ValueError as invalid:
        raise ApplicationError(
            public_message(str(invalid), tenant), type=INVALID_RUN_ID, non_retryable=True
        ) from None
    try:
        # Stored with the run: Temporal starts its attempts, so ``tick`` leaves it alone.
        hosted = run_host.set(HOST_TEMPORAL)
        try:
            result = _run_when_free(app, run_id, given, stop)
        finally:
            run_host.reset(hosted)
    except ApplicationError as exc:
        if os.getpid() != started:
            raise
        raise ApplicationError(
            public_message(exc.message, tenant),
            *_public_details(exc.details, tenant),
            type=exc.type,
            non_retryable=exc.non_retryable,
            next_retry_delay=exc.next_retry_delay,
            category=exc.category,
        ) from None
    except Exception as exc:
        if os.getpid() != started:
            raise
        said = str(exc)
        once = _write_not_to_repeat(app, run_id, exc)
        if once:
            said = (
                f"{said} (not retried: step {once} writes and its tool has no reconcile, so "
                "another attempt could write twice)"
            )
        raise ApplicationError(
            public_message(said, tenant),
            # A class can be named after a secret.
            type=scrub_result(type(exc).__name__, known_secrets(tenant) if tenant else []),
            non_retryable=bool(once) or (isinstance(exc, KeelError) and not exc.retryable),
        ) from None
    _same_process(started)
    if isinstance(result, RunOutcome):
        return result
    if result.status == "interrupted" and is_paused(app.store, run_id, schema=app.schema):
        # ``pause_run`` holds the run: park it, as a wait, until a resume signal or the next
        # look, instead of handing it back to run again at once.
        reason = public_message(result.reason, tenant)
        return RunOutcome(run_id, "waiting", reason=reason, wake_in=PAUSED_LOOK)
    if result.status == "interrupted":
        # A drain gave the step back. Another worker picks the run up.
        said = public_message(f"run {run_id} was interrupted", tenant)
        return RunOutcome(run_id, "interrupted", reason=said)
    return _outcome(result, tenant)


def _write_not_to_repeat(app: App, run_id: str, exc: Exception) -> str:
    """The step ``exc`` failed, when another attempt must not call its tool again; else ``""``.

    That is a tool step that writes and whose ``Tool`` has no ``reconcile``: the rule that
    refuses ``Step(retry=)`` on such a step when the ``App`` is built. The error may have come
    after the system took the write, and nothing can ask the system, so a second call could
    write twice. Without Temporal one start calls the tool once and raises; so does this.
    A read, a check, a model step and a write with a ``reconcile`` are retried as before.

    The step is read from the run's ``failed`` mark, and only when the mark names this error:
    an error from somewhere else (the store is away) says nothing about a step.
    """

    try:
        with open_readonly(os.fspath(app.store), schema=app.schema) as reader:
            failed = view_run(reader, run_id).failed
    except Exception:
        return ""
    if not failed or failed.get("error") != type(exc).__name__:
        return ""
    step = next((one for one in app.steps if one.name == failed.get("step")), None)
    if step is None or step.tool is None or step.access != "write" or step.check:
        return ""
    if any(tool.name == step.tool and tool.reconcile is not None for tool in app.tools):
        return ""
    return str(step.name)


def _run_when_free(
    app: App,
    run_id: str,
    given: dict[str, Any] | None,
    stop: threading.Event | None,
) -> RunResult | RunOutcome:
    """``app.run``, waiting out a lease that another worker holds on a step.

    A start inside a live lease raises ``LeaseHeld`` and tries nothing. The holder may be an
    attempt Temporal gave up on whose thread is still in a step, a draining worker finishing
    one, or a holder that died. The wait looks every ``LEASE_POLL`` seconds for the run to be
    free and then starts it again. It is bounded by the app's ``lease_seconds`` plus
    ``LEASE_MARGIN``: a dead holder's lease has run out by then. A live holder renews, so past
    the bound the run is returned as ``held``, and the workflow tries again later.
    """

    started = os.getpid()
    deadline: float | None = None
    while True:
        try:
            return app.run(run_id, input=given)
        except _HELD as held:
            if os.getpid() != started:
                raise
            now = time.monotonic()
            if deadline is None:
                deadline = now + max(0.0, float(app.lease_seconds)) + LEASE_MARGIN
            stopping = (stop is not None and stop.is_set()) or draining()
            if stopping or now >= deadline:
                said = public_message(f"another worker holds {held}", app.tenant_id or None)
                return RunOutcome(run_id, "held", reason=said)
        # Look until the run is free, then start it again. A stop or a drain ends the wait.
        while time.monotonic() < deadline and not draining():
            if stop is None:
                time.sleep(LEASE_POLL)
            elif stop.wait(LEASE_POLL):
                break
            if not _held_now(app, run_id):
                break


def _held_now(app: App, run_id: str) -> bool:
    """Whether a worker holds a live lease on the run. True when the store cannot say."""

    try:
        return _leased(app, run_id)
    except Exception:
        return True


def _leased(app: App, run_id: str) -> bool:
    """Whether a worker holds a live lease on the run: a step, a spend hold or its open mark."""

    with open_readonly(os.fspath(app.store), schema=app.schema) as reader:
        return view_run(reader, run_id).leased


def _public_details(details: Sequence[Any], tenant: str | None) -> list[Any]:
    """An ``ApplicationError``'s details as one masked JSON text (``_public``)."""

    return [_public(list(details), tenant)]


def _public(value: Any, tenant: str | None) -> str:
    """``value`` as JSON text, masked as every way out masks it, and cut to one size.

    Temporal keeps an error's details in the workflow history, and its converter would write a
    dataclass, bytes or any other object there without asking Keel. So the value is written as
    JSON first, with a value JSON cannot hold (bytes, a dataclass) as its ``repr``; a value JSON
    cannot write at all (one inside itself, a dict with a key that is not text) is its whole
    ``repr``. The text then goes through ``public_message``, broad masking: the history is a way
    out of Keel, so it gets what a person is shown. Past ``SCRUB_HEAD`` characters the rest is
    cut unread, with a note of how many characters were cut. This never raises.
    """

    try:
        text = json.dumps(value, default=_repr, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        text = _repr(value)
    clean, unread = public_head(text, tenant)
    if unread:
        clean += f"[{unread} more characters cut: details are kept to {SCRUB_HEAD} characters]"
    return clean


def _repr(value: Any) -> str:
    try:
        return repr(value)
    except Exception:
        return f"<{type(value).__name__} with no repr>"


def _outcome(result: RunResult, tenant: str | None = None) -> RunOutcome:
    waiting = result.waiting_on
    # Names only: the outputs can be any size, and the history holds 2 MB a payload.
    return RunOutcome(
        result.run_id,
        result.status,
        steps=list(result.outputs),
        replayed=list(result.replayed),
        skipped=list(result.skipped),
        wait="" if waiting is None else waiting.step,
        wake_in=None if waiting is None else _wake_in(waiting.deadline),
        reason=public_message(result.reason, tenant),
    )


def _wake_in(deadline: datetime | None) -> float | None:
    if deadline is None:
        return None
    return max(_MIN_WAKE, (deadline - datetime.now(UTC)).total_seconds())


def _store_away(exc: BaseException) -> bool:
    """Whether ``exc`` means the store cannot be reached for now: a connection or operational
    error. Only these are retried without a limit."""

    import sqlite3

    if isinstance(exc, (OSError, UnknownStore, sqlite3.OperationalError)):
        return True
    psycopg = sys.modules.get("psycopg")
    return psycopg is not None and isinstance(exc, psycopg.OperationalError)


def _cannot_hold(exc: BaseException) -> bool:
    """Whether the store refused a value it cannot hold, which fails the same way every time."""

    import sqlite3

    if isinstance(exc, (UnicodeError, sqlite3.DataError)):
        return True
    psycopg = sys.modules.get("psycopg")
    return psycopg is not None and isinstance(exc, psycopg.DataError)


def _deliver(app: App, item: Delivery, attempt: int = 1) -> None:
    """Store one delivery, or raise what the workflow should do about it.

    A refusal that can never apply is non-retryable, and the workflow drops the item: the
    runtime's own (``SignalConflict``, ``ApprovalRefused``, ``CancelRefused``) and a delivery
    it cannot read or the store cannot hold (``INVALID_DELIVERY``). A cancel for a store that
    does not exist yet has nothing to stop. A store that is away is retried without a limit: it
    must not lose an approval or a cancel. Any other error is retried ``DELIVERY_TRIES`` times,
    then raised as ``DELIVERY_DEFERRED``: the workflow moves the item behind the others.

    An approve or deny must name the request its person saw (``Decision.request``). One that
    names none is refused like any refusal and dropped, so a decision sent before the run asked
    anything never lands on a request nobody saw. An approve or deny with an id for one of the
    task's approval steps that the run has no wait for yet is ``EARLY_DECISION``: the workflow
    keeps it and delivers it again when the run waits on that step, where the id decides.
    """

    store = os.fspath(app.store)
    tenant = app.tenant_id or None

    def failure(exc: BaseException, kind: str = "", *, final: bool = True) -> ApplicationError:
        # Temporal keeps the message, the cause chain and the traceback in the history, so
        # the text is scrubbed and the raw error is not chained, as in ``_attempt``.
        return ApplicationError(
            public_message(str(exc), tenant),
            type=kind or type(exc).__name__,
            non_retryable=final,
        )

    try:
        if item.kind == "signal":
            signal(
                store,
                item.run_id,
                item.name,
                item.payload,
                schema=app.schema,
            )
        elif item.kind in ("approve", "deny"):
            _decide(app, item)
        elif item.kind == "cancel":
            try:
                cancel_run(
                    store,
                    item.run_id,
                    by=item.by,
                    note=item.note,
                    allow_unknown=True,
                    schema=app.schema,
                )
            except UnknownStore:
                # No attempt has started, so there is no run to stop.
                return
        else:
            raise ValueError(f"unknown delivery {item.kind!r}")
    except ApplicationError:
        # ``_decide`` raised it, already scrubbed.
        raise
    except (SignalConflict, ApprovalRefused, CancelRefused) as refused:
        raise failure(refused) from None
    except UnknownStore as missing:
        if item.kind in ("approve", "deny"):
            # A decision for a step the task does not have, sent before any attempt.
            raise failure(missing, "ApprovalRefused") from None
        raise failure(missing, final=False) from None
    except (ValueError, TypeError) as invalid:
        # An empty name, a payload that is not JSON: the same delivery fails the same way.
        raise failure(invalid, INVALID_DELIVERY) from None
    except Exception as exc:
        if _cannot_hold(exc):
            # Postgres refuses a NUL in text, for one: the same delivery fails the same way.
            raise failure(exc, INVALID_DELIVERY) from None
        if _store_away(exc):
            # Retried without a limit, with nothing raw in the history.
            raise failure(exc, final=False) from None
        if attempt >= DELIVERY_TRIES:
            raise failure(exc, DELIVERY_DEFERRED) from None
        raise failure(exc, final=False) from None


def _decide(app: App, item: Delivery) -> None:
    """Store an approve or deny, or raise ``EARLY_DECISION`` when the run is not there yet."""

    store = os.fspath(app.store)
    decide = approve if item.kind == "approve" else deny
    if item.request is None or not str(item.request).strip():
        # A decision must name the request its person saw. One sent before the run asked
        # anything names none, so it is refused and dropped, not kept for later.
        raise ApprovalRefused(str(missing_request(item.run_id, item.name)))

    def send() -> None:
        decide(
            store,
            item.run_id,
            item.name,
            by=item.by,
            note=item.note,
            schema=app.schema,
            request=item.request,
        )

    try:
        send()
    except (ApprovalRefused, UnknownStore):
        if not _ahead_of_the_run(app, item):
            raise
    else:
        return
    # The run may have reached the step between the refusal and the read: ask once more.
    try:
        send()
    except (ApprovalRefused, UnknownStore) as early:
        if not _ahead_of_the_run(app, item):
            raise
        raise ApplicationError(
            public_message(str(early), app.tenant_id or None),
            type=EARLY_DECISION,
            non_retryable=True,
        ) from None


def _ahead_of_the_run(app: App, item: Delivery) -> bool:
    """Whether ``item`` names an approval step of the task that the run has no wait for yet."""

    if not any(step.name == item.name and step.approval for step in app.steps):
        return False
    try:
        with open_readonly(os.fspath(app.store), schema=app.schema) as reader:
            row = reader.fetchone(
                "SELECT 1 FROM idempotency WHERE key = ?", (wait_key(item.run_id, item.name, 0),)
            )
    except UnknownStore:
        # No attempt has created the store yet.
        return True
    except Exception as err:
        if missing_relation(err):
            return True
        raise
    return row is None


def workflow_runner() -> SandboxedWorkflowRunner:
    """The sandbox ``RunWorkflow`` runs in: every ``keel`` module but the workflow's own is
    passed through to it.

    The sandbox imports the workflow module afresh for each workflow run, and with it the
    packages above it: ``keel`` and ``keel.temporal``, whose ``__init__`` import the whole
    runtime. Passed through, those modules are the worker's own, imported once, and no code of
    theirs runs inside the sandbox. ``keel.temporal.workflow`` is left out of the list on
    purpose, so the workflow code itself is still loaded under the sandbox's determinism
    checks. Passing ``keel`` through whole would take those away, because a passed-through
    package takes every module under it along. Give this to your own ``Worker`` when you do
    not use ``build_worker``.
    """

    import keel
    import keel.temporal

    names = [f"keel.{m.name}" for m in pkgutil.iter_modules(keel.__path__) if m.name != "temporal"]
    names += [
        f"keel.temporal.{m.name}"
        for m in pkgutil.iter_modules(keel.temporal.__path__)
        if m.name != "workflow"
    ]
    return SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(*names)
    )


def build_worker(
    client: Client,
    apps: Mapping[str, App],
    *,
    task_queue: str = TASK_QUEUE,
    max_concurrent_activities: int = MAX_ACTIVITIES,
) -> Worker:
    """A worker that runs ``RunWorkflow`` for the apps in ``apps``, keyed by task name.

    Every worker on ``task_queue`` needs the same table and the same
    stores: any of them may take any attempt. ``max_concurrent_activities`` is how many
    attempts and deliveries the worker runs at once; each running attempt holds one thread.

    ``client`` is yours, so its options are too: connect it with Temporal's
    ``TracingInterceptor``, a data converter or payload codec, TLS or an API key before you
    pass it. ``keel temporal worker`` connects with the address and namespace only.

    Raises ``MissingExtra`` when an app's store is a Postgres URL and the ``postgres`` extra
    is not installed: the worker would start and every run would fail.
    """

    acts = Activities(apps, attempts=max_concurrent_activities)
    need_store_drivers(acts.apps)
    return Worker(
        client,
        task_queue=task_queue,
        workflows=[RunWorkflow],
        activities=[acts.attempt, acts.deliver],
        workflow_runner=workflow_runner(),
        max_concurrent_activities=max_concurrent_activities,
        # The SDK sends a heartbeat on at most every 0.8 of the heartbeat timeout, 24 s here.
        # A terminated workflow's attempt learns of it only from a heartbeat's answer, so
        # heartbeats go out as often as the attempt makes them.
        max_heartbeat_throttle_interval=timedelta(seconds=HEARTBEAT_EVERY),
    )


def need_store_drivers(apps: Mapping[str, App]) -> None:
    """Raise ``MissingExtra`` when an app's store is Postgres and its driver is not installed.

    Nothing is connected to: a store that is away when the worker starts may be back for the
    first run.
    """

    if any(is_postgres(os.fspath(app.store)) for app in apps.values()):
        # The one module every Postgres store is opened through; importing it names the extra.
        importlib.import_module("keel.store.pgconn")


async def start_task(
    client: Client,
    task: str,
    run_id: str,
    *,
    max_attempts: int = 10,
    task_queue: str = TASK_QUEUE,
    input: dict[str, Any] | None = None,
) -> WorkflowHandle[RunWorkflow, RunOutcome]:
    """Start ``RunWorkflow`` for the worker's task ``task``, with ``run_id`` as the workflow id.

    Starting an id again after its workflow closed replays the store: finished steps are replayed
    and not billed. ``input`` is the run's input, as in ``App.run``; it travels in the workflow
    history, so never put a credential in it.

    The handle's result is a ``RunOutcome``: the run's status and step names. The outputs stay
    in the store, since the history holds 2 MB a payload; read them with ``run_report`` or by
    starting the finished run again with ``App.run``, which replays it.

    Raises:
        ValueError: ``run()`` refuses ``run_id`` (empty, ``:`` in it, or the ``keel|`` head). A
            new run named ``.`` or ``..`` starts and its workflow fails with ``InvalidRunId``:
            the worker, which has the store, refuses it.
        WorkflowAlreadyStartedError: The workflow for ``run_id`` is still open.
    """

    check_run_id(run_id)
    return await client.start_workflow(
        RunWorkflow.run,
        RunRequest(task, run_id, max_attempts, input),
        id=run_id,
        task_queue=task_queue,
    )
