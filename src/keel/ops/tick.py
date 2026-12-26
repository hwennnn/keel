"""Start runs from a task table: one by name and id, or every run that is ready to continue.

Nothing in Keel wakes a run. A run that waits on a signal, an approval or a timer continues
only when something starts it again. ``tick`` is that something for a setup with no server:
call it from cron or a loop and each ready run is started once.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from keel.api import RunResult
from keel.errors import BudgetExceeded, Fenced, ForkedStore, HoldLost, LeaseHeld
from keel.ops.all_views import all_views
from keel.ops.health import record_tick
from keel.ops.pause import is_paused
from keel.runtime.cap_gate import probing
from keel.runtime.control import (
    HOST_TEMPORAL,
    RunView,
    TaskView,
    fence_number,
    recorded_tenant,
    stopped_by_cap,
    stored_task,
    view_run,
)
from keel.runtime.credentials import public_message
from keel.runtime.drain import Drained
from keel.runtime.keys import check_run_id
from keel.runtime.queue import Claims, Job, job_view, never_opened, store_end, unserved
from keel.runtime.queue import drop as drop_job
from keel.runtime.run import App
from keel.runtime.tasks import (
    Call,
    Task,
    TaskTable,
    call_task,
    check_app_stores,
    check_tasks,
    fill_call,
    same_store,
)
from keel.store.dialect import existing_store
from keel.store.readonly import open_readonly


@dataclass(frozen=True)
class Ticked:
    """What ``tick`` did with one ready run.

    ``outcome`` is the word the start returned (``done``, ``waiting``, ``denied``, ``failed``,
    ``cancelled`` or ``interrupted``), ``skipped`` when the run was not started or another
    process holds, owns or has finished it, or ``error`` when the start raised anything else.
    ``detail`` says why for the last two, and for a run a cap stopped. A run a spend cap
    stopped is ``skipped`` while the cap still has no room for its next call, and ``detail``
    names the cap. A wrapped or SDK run's cap is the one its code passes on this start: when
    that cap was raised, the run goes on and ``detail`` says from which cap. When a cap stops
    the start, also of a run no cap had stopped before, it is ``failed`` and ``detail`` names
    the cap. A run ``keel serve --queue`` accepted that no queue server is serving is started
    too, with the input it was queued with.
    """

    run_id: str
    task: str
    outcome: str
    detail: str = ""


def ready_runs(
    store: str | os.PathLike[str], *, schema: str | None = None
) -> list[tuple[str, str]]:
    """List ``(run_id, task name)`` for every run a start would move on, reading only.

    Those are the runs whose ``run_status(...).ready`` is True. The task name is the ``name=``
    the run started with, ``""`` for a run that stored none.
    """

    found: list[tuple[str, str]] = []
    with open_readonly(store, schema=schema) as reader:
        for run_id, (view, task, _waits) in all_views(reader).items():
            if view.ready:
                found.append((run_id, task["name"]))
    return found


# Why ``tick`` leaves a run a Temporal workflow drives: a start here would finish the run in
# this process, outside Temporal's retries and timeouts, and the workflow would stay RUNNING.
_TEMPORAL_OWNS = (
    "a Temporal workflow runs this run, so tick does not start it. Send the workflow its "
    "resume signal (temporal workflow signal --workflow-id {run} --name resume) and its "
    "worker continues the run."
)


def _startable(
    store: str | os.PathLike[str], schema: str | None
) -> list[tuple[str, str, bool, str]]:
    """``(run_id, task name, capped, held)`` for each run ``tick`` starts, in one read.

    ``held`` is set, and the run is not started, when a run that would otherwise be ready is
    held by a pause, or is one a Temporal workflow drives (``TaskView.host``): it says which.

    ``capped`` is False for a ready run. It is True for a run that is not ready and that a
    spend cap stopped: ``tick`` starts it only if the cap has room now.
    """

    found: list[tuple[str, str, bool, str]] = []
    with open_readonly(store, schema=schema) as reader:
        for run_id, (view, task, _waits) in all_views(reader).items():
            if view.held_by_pause:
                # Listed so tick says why it did not start the run (``keel.ops.pause``).
                found.append((run_id, task["name"], False, view.paused))
                continue
            if view.ready or _capped(view):
                owned = _TEMPORAL_OWNS.format(run=run_id) if _temporal(task) else ""
                found.append((run_id, task["name"], not view.ready, owned))
    return found


def _capped(view: RunView) -> bool:
    return view.status == "failed" and stopped_by_cap(view.failed) and not view.paused


def _temporal(task: TaskView) -> bool:
    return task.get("host") == HOST_TEMPORAL


def start_run(
    tasks: TaskTable,
    task: str,
    run_id: str,
    *,
    store: str | os.PathLike[str] | None = None,
    input: Mapping[str, Any] | None = None,
    spend_cap: float = 1.0,
    schema: str | None = None,
    lease_seconds: float = 30.0,
) -> RunResult:
    """Start or continue ``run_id`` with the task named ``task`` and return its result.

    ``tasks`` is a task table: a dict from task name to an ``App`` or to a task function, the
    same table ``tick``, ``keel runs tick --app`` and ``keel serve --app`` take. This is what
    ``keel runs start TASK RUN_ID`` calls, so a web handler or a job can start a run by name
    and leave it to ``tick`` to continue: ``start_run(TASKS, "onboard", "hire-1",
    input={"name": "Sam"})``. ``input`` is stored with the run by its first start; a later
    start may leave it out.

    An ``App`` runs with the store and caps it was built with. A function task gets a ``Call``
    built from the arguments here, so it needs ``store``. Raises ``ValueError`` for a task the
    table does not hold, and whatever the task's ``run()`` raises.
    """

    tasks = check_tasks(tasks, "the task table")
    entry = tasks.get(task)
    if entry is None:
        raise ValueError(f"no task named {task!r}. The table has: {', '.join(sorted(tasks))}")
    where = _store_of(entry, task, store, schema)
    call = Call(
        store=where,
        run_id=check_run_id(run_id),
        input=dict(input or {}),
        spend_cap=spend_cap,
        account_cap=None,
        schema=schema,
        lease_seconds=lease_seconds,
    )
    return call_task(entry, call)


def tick(
    tasks: TaskTable,
    store: str | os.PathLike[str] | None = None,
    *,
    schema: str | None = None,
    spend_cap: float = 1.0,
    lease_seconds: float = 30.0,
) -> list[Ticked]:
    """Start every ready run once and say what happened to each.

    A run is ready when a start now would move it on: it is ``waiting`` and its signal or
    approval decision is stored or its deadline has passed, it is ``queued`` by
    ``retry_from``, or it is ``interrupted`` and its lease has expired. Each is started with
    the task in ``tasks`` that has the name the run began with.

    A run that stopped because a call did not fit a spend cap (``RunStatus.stopped_by_cap``)
    is picked up too, once the cap has room. Before such a run is claimed, the refused check
    is made again, reading only, with the caps its task has now and what has been spent
    since. While the call still does not fit, the run is ``skipped``: nothing is started,
    charged or written, however often ``tick`` runs. Raise the cap where the task sets it
    (``spend_cap``, the policy, or the tenant's cap in the policy file) and the next ``tick``
    continues the run from its checkpoints. A run a provider cap stopped is not started, nor
    one whose tool call stored the refusal: ``detail`` says how that one goes on.

    A run that ``keel serve --queue`` accepted and no queue server is serving is started as
    well, with the task, input and tenant it was queued with: every queue server on the store
    stopped, or was killed, over a minute ago (``keel.runtime.queue.unserved``). While a queue
    server is alive its queue is left to its workers. A queued run whose task the table does
    not hold is ``skipped`` and stays queued.

    ``tasks`` maps task name to an ``App`` or a task function. Leave ``store`` out when every
    task is an ``App``: each App's own store is read. A function task needs ``store``, and
    gets ``spend_cap`` and ``lease_seconds`` in its ``Call``.

    Safe to call from cron and from two places at once. A run another process holds, owns
    or has finished (``LeaseHeld`` or ``Fenced``) is ``skipped``, a run that a spend cap
    stops is ``failed``, and a run that raises anything else is ``error``. None of them stops
    the others. A run a Temporal workflow
    drives is ``skipped`` too, and ``detail`` says to send the workflow its ``resume``
    signal: its worker starts every attempt, and a start here would leave the workflow
    ``RUNNING``. A child process that a task forks and that leaves the task gets its own
    error, or ``ForkedStore`` when it has none: it starts no other run. A store that does not
    exist yet has no ready runs. Each store read is stamped with the time, for ``keel runs
    health`` and the dashboard to tell a stalled ``tick``.
    """

    tasks = check_tasks(tasks, "the task table")
    done: list[Ticked] = []
    for where, where_schema in _stores(tasks, store, schema):
        try:
            existing_store(where, "tick")
        except FileNotFoundError:
            continue
        before = len(done)
        # First the runs a queue server accepted and no server is left to start.
        with open_readonly(where, schema=where_schema) as reader:
            orphans = unserved(reader)
        for job in orphans:
            done.append(_start_queued(tasks, job, where, where_schema, spend_cap, lease_seconds))
        taken = {job.run_id for job in orphans}
        for run_id, name, capped, paused in _startable(where, where_schema):
            if run_id in taken:
                continue
            if paused:
                done.append(Ticked(run_id, name, "skipped", paused))
                continue
            done.append(
                _start_ready(
                    tasks,
                    run_id,
                    name,
                    where,
                    where_schema,
                    spend_cap,
                    lease_seconds,
                    capped=capped,
                )
            )
        # For ``keel runs health`` and the dashboard: when this store was last ticked.
        started = sum(1 for one in done[before:] if one.outcome != "skipped")
        record_tick(where, schema=where_schema, started=started)
    return done


def _forked(parent: int) -> tuple[type[BaseException], ...]:
    """What an ``except`` in ``parent``'s start catches first: everything in a child, else nothing.

    A child ``os.fork`` made inside a task unwinds through the start with the parent's run and
    job. Both are the parent's, so the child writes neither and gets its error as it raised it.
    """

    return () if os.getpid() == parent else (BaseException,)


def _start(entry: Task, call: Call, parent: int) -> RunResult:
    """``call_task``, which only ``parent`` comes back from: a child would go on as ``tick``."""

    result = call_task(entry, call)
    if os.getpid() != parent:
        raise ForkedStore(
            "this process was forked inside a task that tick started, and came back from that "
            "task. The run and the rest of the tick are the parent's, so tick stops here and "
            "wrote nothing for the run. End the child inside the task, with os._exit(), or "
            'start it with multiprocessing\'s "spawn" or "forkserver" method.'
        )
    return result


def _start_ready(
    tasks: TaskTable,
    run_id: str,
    name: str,
    store: str,
    schema: str | None,
    spend_cap: float,
    lease_seconds: float,
    *,
    capped: bool = False,
) -> Ticked:
    if not name:
        # A wrapped loop or a ``durable_tool`` drives it, and it was given no ``task=``.
        return Ticked(
            run_id,
            name,
            "skipped",
            f"run {run_id} has no task name, so tick cannot start it. Its own code drives "
            "it: run that code again with the same store and run_id to continue it. To have "
            "tick start it, pass task= to wrap_messages, wrap_openai, wrap or durable_tool, "
            "with the name of a function in the task table that runs the loop.",
        )
    entry = tasks.get(name)
    if entry is None:
        return Ticked(run_id, name, "skipped", f"the task table has no task named {name!r}")
    if isinstance(entry, App) and not same_store(entry, store, schema):
        return Ticked(run_id, name, "skipped", f"task {name!r} stores its runs elsewhere")
    call = Call(
        store=store,
        run_id=run_id,
        input={},
        spend_cap=spend_cap,
        account_cap=None,
        schema=schema,
        lease_seconds=lease_seconds,
    )
    # A queue server accepted this run and died in it, under a minute ago: the run is ready
    # (``interrupted``) while its job is not yet one ``unserved`` lists. This start is that
    # job's, so the job goes with it once the run has stopped for good, as a worker drops it.
    try:
        job = job_view(store, run_id, schema=schema)
        if job is None:
            # A server may have finished the run since ``tick`` listed it. It drops the job only
            # after it stored the end, so this look, after the one for the job, sees that end.
            with open_readonly(store, schema=schema) as reader:
                view = view_run(reader, run_id)
            if not (_capped(view) if capped else view.ready):
                said = "another process has changed this run since tick listed it"
                return Ticked(run_id, name, "skipped", said)
    except Exception as exc:
        return _not_started(run_id, name, exc)
    if job is None:
        return _run_ready(entry, call, name, None, capped)
    return _claimed(job, call, lambda: _run_ready(entry, call, name, job, capped))


def _claimed(job: Job, call: Call, start: Callable[[], Ticked]) -> Ticked:
    """``start()`` with ``job`` claimed, as a worker of a queue server claims it: neither one
    nor another ``tick`` calls the task meanwhile."""

    claims = Claims(call.store, call.schema, call.lease_seconds)
    try:
        taken = claims.take(job)
    except Exception as exc:
        return _not_started(job.run_id, job.task, exc)
    if not taken:
        return Ticked(job.run_id, job.task, "skipped", "another process holds this run")
    parent = os.getpid()
    try:
        return start()
    finally:
        if os.getpid() == parent:
            claims.release(job)


def _run_ready(entry: Task, call: Call, name: str, job: Job | None, capped: bool) -> Ticked:
    run_id, store, schema = call.run_id, call.store, call.schema
    note = ""
    parent = os.getpid()
    try:
        if capped:
            # The task's run(), or the block of the wrapper a task function opens, checks the
            # caps before it claims the run (``cap_gate``).
            with probing(run_id) as probe:
                try:
                    result = _start(entry, call, parent)
                except _forked(parent):
                    raise
                except BudgetExceeded as over:
                    if probe.refused:
                        # ``passed``: a block inside a tool refused it, so code did run.
                        word = "failed" if probe.passed else "skipped"
                        return Ticked(run_id, name, word, probe.refused)
                    # It went on and a cap stopped it again: ``failed``, as its status reads,
                    # not an error, so a cron ``tick`` does not exit 1 for it.
                    return Ticked(run_id, name, "failed", _over_again(over))
            if probe.refused:
                # The task function caught the gate's StillOverCap and returned.
                return Ticked(run_id, name, "skipped", probe.refused)
            note = probe.note
        else:
            try:
                result = _start(entry, call, parent)
            except _forked(parent):
                raise
            except BudgetExceeded as over:
                return Ticked(run_id, name, "failed", _over_again(over))
    except _forked(parent):
        raise
    except LeaseHeld:
        return Ticked(run_id, name, "skipped", "another process holds this run")
    except Fenced:
        return Ticked(run_id, name, "skipped", "another process owns or has finished this run")
    except Exception as exc:
        # A task function's error is scrubbed with the secrets of the tenant its run recorded.
        if isinstance(entry, App):
            tenant: str | None = entry.tenant_id
        else:
            tenant = recorded_tenant(store, run_id, schema=schema)
        said = public_message(f"{type(exc).__name__}: {exc}", tenant, echoed=(run_id,))
        return Ticked(run_id, name, "error", said.splitlines()[0])
    if job is not None and (
        result.status != "interrupted" or is_paused(store, run_id, schema=schema)
    ):
        left = _dropped(store, job, schema)
        if left:
            return Ticked(run_id, name, "error", f"the run is {result.status}. {left}")
    said = " ".join(part for part in (note, result.reason) if part)
    return Ticked(run_id, name, result.status, said)


def _start_queued(
    tasks: TaskTable,
    job: Job,
    store: str,
    schema: str | None,
    spend_cap: float,
    lease_seconds: float,
) -> Ticked:
    """Start a run a queue server accepted, as one of its workers would, and take the job
    off the queue once the run stopped where a new start would not move it on. The job stays
    when the store failed before the task started."""

    run_id, name = job.run_id, job.task
    try:
        with open_readonly(store, schema=schema) as reader:
            fence = fence_number(reader, run_id)
            owned = _temporal(stored_task(reader, run_id))
    except Exception as exc:
        return _not_started(run_id, name, exc)
    if owned:
        return Ticked(run_id, name, "skipped", _TEMPORAL_OWNS.format(run=run_id))
    entry = tasks.get(name)
    if entry is None:
        return Ticked(run_id, name, "skipped", f"the task table has no task named {name!r}")
    if isinstance(entry, App) and not same_store(entry, store, schema):
        return Ticked(run_id, name, "skipped", f"task {name!r} stores its runs elsewhere")
    call = Call(
        store=store,
        run_id=run_id,
        input=dict(job.payload),
        spend_cap=spend_cap,
        account_cap=None,
        schema=schema,
        lease_seconds=lease_seconds,
        tenant=job.tenant,
    )

    try:
        fill_call(entry, call)
    except Exception as exc:
        return _not_started(run_id, name, exc)
    return _claimed(job, call, lambda: _run_queued(entry, call, job, fence))


def _run_queued(entry: Task, call: Call, job: Job, fence: int) -> Ticked:
    run_id, name, store, schema = job.run_id, job.task, call.store, call.schema

    def tenant() -> str | None:
        if isinstance(entry, App):
            return entry.tenant_id
        return recorded_tenant(store, run_id, schema=schema)

    parent = os.getpid()
    try:
        result = _start(entry, call, parent)
    except _forked(parent):
        raise
    except LeaseHeld:
        return Ticked(run_id, name, "skipped", "another process holds this run")
    except (Fenced, HoldLost, Drained):
        return Ticked(run_id, name, "skipped", "another process owns or has finished this run")
    except Exception as exc:
        said = public_message(f"{type(exc).__name__}: {exc}", tenant(), echoed=(run_id,))
        said = said.splitlines()[0]
        ended = f"{said.rstrip('.')}."
        app = isinstance(entry, App)
        try:
            if never_opened(store, job, exc, fence, app=app, schema=schema):
                return _not_started(run_id, name, exc)
            mine = entry.tenant_id if isinstance(entry, App) else None
            store_end(store, job, exc, fence, app=app, tenant=mine, schema=schema)
        except Exception as err:
            why = f"the store failed before that was stored ({type(err).__name__})"
            return Ticked(run_id, name, "error", f"{ended} The run stays queued: {why}.")
        left = _dropped(store, job, schema)
        return Ticked(run_id, name, "error", f"{ended} {left}" if left else said)
    if result.status != "interrupted" or is_paused(store, run_id, schema=schema):
        left = _dropped(store, job, schema)
        if left:
            return Ticked(run_id, name, "error", f"the run is {result.status}. {left}")
    return Ticked(run_id, name, result.status, result.reason)


def _dropped(store: str, job: Job, schema: str | None) -> str:
    """Take ``job`` off the queue. A store that fails now must not keep ``tick`` from the
    other runs: the job stays, and the words say so."""

    try:
        drop_job(store, job, schema=schema)
    except Exception as exc:
        failed = f"The store failed ({type(exc).__name__})"
        return f"{failed}, so the run is still queued and the next tick starts it again."
    return ""


def _not_started(run_id: str, name: str, exc: Exception) -> Ticked:
    """The store failed before the task started: nothing changed, and the next tick tries it."""

    said = public_message(f"{type(exc).__name__}: {exc}", echoed=(run_id,)).splitlines()[0]
    why = f"the store failed before the run started, so the next tick tries it again: {said}"
    return Ticked(run_id, name, "error", why)


def _over_again(over: BudgetExceeded) -> str:
    first = public_message(str(over)).splitlines()[0] if str(over) else "BudgetExceeded"
    return f"stopped by a spend cap again: {first}"


def _store_of(
    entry: object,
    name: str,
    store: str | os.PathLike[str] | None,
    schema: str | None,
) -> str:
    if isinstance(entry, App):
        if store is not None:
            check_app_stores({name: entry}, store, schema)
        return str(entry.store)
    if store is None:
        raise ValueError(
            f"task {name!r} is a function, so the store is not known. "
            "Pass store= (--store on the command line)."
        )
    return os.fspath(store)


def _stores(
    tasks: TaskTable, store: str | os.PathLike[str] | None, schema: str | None
) -> list[tuple[str, str | None]]:
    """The stores to read: the one given, or each App's own."""

    if store is not None:
        check_app_stores(tasks, store, schema)
        return [(os.fspath(store), schema)]
    found: list[tuple[str, str | None]] = []
    for name, entry in tasks.items():
        where = (_store_of(entry, name, None, None), _app(entry).schema)
        if where not in found:
            found.append(where)
    return found


def _app(entry: object) -> App:
    assert isinstance(entry, App)
    return entry
