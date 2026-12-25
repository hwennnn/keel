"""The task table that ``--app MODULE:ATTR`` names: a dict from task name to a task.

A task is an ``App``, or a function that takes a ``Call`` and returns ``run()``'s result.
``keel serve``, ``keel runs start`` and ``keel runs tick`` take either kind; ``keel temporal
worker`` takes ``App`` only. The name a run is found under is its key here, so use the key as
the task's ``name=`` too.

A function may also drive a wrapped loop or an agent SDK: its own loop under
``wrap_messages`` or ``wrap_openai``, an SDK agent under ``guarded_model``, or ``durable_tool``
calls, given ``task=`` with the function's key. Such a function has no ``RunResult`` to
return. It returns nothing, or the loop's own answer (any value), or lets ``RunSuspended``,
``RunCancelled`` or ``ApprovalDenied`` out, and the result is read from what the run stored
(``call_task``). A ``PermissionDenied`` is raised to the caller, as from ``run()``.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from keel._checks import dollars
from keel.api import RunResult, RunState, Waiting
from keel.errors import ApprovalDenied, RunCancelled, RunSuspended
from keel.runtime.control import (
    TaskView,
    recorded_tenant,
    starting_input,
    starting_schema,
    stored_task,
    task_view,
    view_run,
)
from keel.runtime.credentials import known_secrets, scrub_result
from keel.runtime.drain import Drained
from keel.runtime.run import App
from keel.runtime.secret_names import mask_secrets
from keel.spend.caps import FROM_SERVER, holding_account_cap
from keel.store.catalog import NoCatalog
from keel.store.db import Store
from keel.store.dialect import is_postgres, missing_relation
from keel.store.names import resolve_schema
from keel.store.readonly import open_readonly


class Call:
    """One request to start or continue a run, as a task function receives it.

    ``input`` is the request's ``input`` object. A request with none gets the run's stored
    input, so a run continued by ``keel runs tick``, ``keel runs start`` or a ``POST`` without
    ``input`` sees what it was started with; ``{}`` for a new run. Pass it to
    ``run(input=call.input)``. ``tenant`` is the tenant the request named (``"tenant"`` in the
    body of ``POST /runs``), or else the tenant the run was started for; ``""`` for a new run
    whose request named none. Pass it to ``run(tenant_id=call.tenant)``: a request that names
    another tenant than the run started with is then refused, as any start is.
    """

    def __init__(
        self,
        *,
        store: str,
        run_id: str,
        input: dict[str, Any],
        spend_cap: float,
        account_cap: float | None,
        schema: str | None = None,
        lease_seconds: float = 30.0,
        tenant: str = "",
    ) -> None:
        self.store = store
        self.run_id = run_id
        self.input = input
        # What ``keel runs start --spend-cap``, ``tick``, ``start_run`` and ``keel serve`` were
        # given: ``nan``, ``inf`` or a negative amount is no cap a run can be held to.
        self.spend_cap = dollars(
            spend_cap, "spend_cap", zero_ok=True, hint="Use a value such as 1 or 0.50."
        )
        self.account_cap = account_cap
        self.schema = schema
        self.lease_seconds = lease_seconds
        self.tenant = tenant
        # True once ``fill_call`` has read what the run was started with.
        self._filled = False


# A function that drives a wrapped loop or an SDK agent returns nothing or the loop's own
# answer: the result is read from the store, and the answer goes in its outputs.
TaskFn = Callable[[Call], Any]
Task = App | TaskFn
TaskTable = Mapping[str, Task]


def import_spec(spec: str, option: str) -> Any:
    """Import ``MODULE:ATTR`` and return the attribute; a dotted ``ATTR`` walks attributes.

    The current directory goes on ``sys.path`` first, as with ``python -m``. Raises
    ``ValueError`` naming ``option`` for a malformed spec, a failed import, or a missing
    attribute; an exception raised by the module body propagates.
    """

    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name.strip() or not attr.strip():
        raise ValueError(f"{option} must be MODULE:ATTR, got {spec!r}")
    here = os.getcwd()
    if here not in sys.path and "" not in sys.path:
        sys.path.insert(0, here)
    try:
        target: Any = importlib.import_module(module_name.strip())
    except ImportError as exc:
        raise ValueError(f"{option} cannot import {module_name.strip()!r}: {exc}") from exc
    for part in attr.strip().split("."):
        if not hasattr(target, part):
            raise ValueError(f"{option}: {module_name.strip()!r} has no attribute {attr.strip()!r}")
        target = getattr(target, part)
    return target


def load_tasks(spec: str, *, apps_only: str = "", allow_empty: bool = False) -> dict[str, Task]:
    """Import ``MODULE:ATTR`` as a task table.

    Raises ``ValueError`` as ``import_spec`` does, or when the attribute is not a non-empty
    dict of task name to ``App`` or function. ``apps_only`` names a command that cannot run a
    function task; with it a function is refused, and the message says which commands take it.
    ``allow_empty`` takes an empty dict, for ``keel serve``, which then starts no run.
    """

    target = import_spec(spec, "--app")
    if allow_empty and isinstance(target, Mapping) and not target:
        return {}
    return check_tasks(target, f"--app: {spec!r}", apps_only=apps_only)


def check_tasks(target: object, where: str, *, apps_only: str = "") -> dict[str, Task]:
    """Return ``target`` as a task table, or raise ``ValueError`` starting with ``where``."""

    if not isinstance(target, Mapping) or not target:
        raise ValueError(f"{where} is not a non-empty dict of task name to App or function")
    for name, task in target.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where} has the key {name!r}, which is not a task name")
        if isinstance(task, App):
            if task.name != name:
                raise ValueError(
                    f"{where} maps {name!r} to an App named {task.name!r}. "
                    "Use the App's name as its key: a stored run is found by that name."
                )
            continue
        if not callable(task):
            raise ValueError(f"{where} maps {name!r} to something that is not a task")
        if apps_only:
            raise ValueError(
                f"{where} maps {name!r} to a function, and {apps_only} needs an App. "
                "A function task works with keel serve, keel runs start and keel runs tick."
            )
    return dict(target)


def same_store(app: App, store: str | os.PathLike[str], schema: str | None) -> bool:
    """True when ``app`` keeps its runs in ``store`` under the same tables."""

    mine, theirs = str(app.store), os.fspath(store)
    postgres = is_postgres(mine)
    if postgres != is_postgres(theirs):
        return False
    if not postgres:
        mine, theirs = os.path.abspath(mine), os.path.abspath(theirs)
    return mine == theirs and (not postgres or (app.schema or "") == (schema or ""))


def check_app_stores(tasks: TaskTable, store: str | os.PathLike[str], schema: str | None) -> None:
    """Raise ``ValueError`` when an ``App`` in ``tasks`` keeps its runs somewhere else.

    A command that reads one store cannot start an ``App`` that writes another: the run would
    never show up where the command looks.
    """

    for name, task in tasks.items():
        if isinstance(task, App) and not same_store(task, store, schema):
            raise ValueError(
                f"task {name!r} is an App that stores its runs in {task.store!r}"
                f"{_tables_text(task.schema)}, not in the store this command "
                "was given. Pass the App's store and schema, or leave --store out."
            )


def _tables_text(schema: str | None) -> str:
    return f" (schema {schema!r})" if schema else ""


def _named_schema(call: Call) -> str | None:
    """The Postgres schema the call names when it is not the default one, else None."""

    if not is_postgres(os.fspath(call.store)) or call.schema is None:
        return None
    named = resolve_schema(call.schema)
    return None if named == resolve_schema(None) else named


def fill_call(task: Task, call: Call) -> None:
    """Give ``call`` the run's stored input and tenant where the request has none.

    ``call_task`` does this before it calls a function. A queue worker does it first, so a
    store that cannot be read is told from a task that failed. An ``App`` reads its own.
    """

    if call._filled or isinstance(task, App):
        return
    stored = _stored(call)
    if not call.input:
        call.input = dict(stored["input"])
    call.tenant = call.tenant or stored["tenant"]
    call._filled = True


def call_task(task: Task, call: Call) -> RunResult:
    """Start or continue ``call.run_id`` with ``task``.

    An ``App`` runs with the store and caps it was built with; ``call`` gives it the run id,
    and the input. ``call.account_cap`` (``keel serve --account-cap``) holds either kind of
    task, beside any account cap the task sets itself. A function gets the whole ``call``,
    with the run's stored input when the request has none, and its stored tenant when the
    request names none.

    A function that drives a wrapped loop or an agent SDK returns nothing or its own answer,
    or stops on the error that left the run waiting or refused it: ``RunSuspended``,
    ``RunCancelled`` or ``ApprovalDenied``. Each of those stored why, so the result is the
    run's stored status. An answer goes in the result's outputs as ``{"result": answer}``,
    as JSON when it is JSON and as its ``repr`` when it is not, so a caller is never
    answered with an error after the run finished. Any other error is raised:
    ``PermissionDenied`` too, which ``run()`` raises and every caller handles.

    While the function runs, a wrapper it opens with ``task=`` stores ``call.input`` as the
    run's input, so a later start with no input gets it back in ``call.input``.
    """

    with holding_account_cap(call.store, call.schema, call.account_cap, FROM_SERVER):
        return _call_task(task, call)


def _call_task(task: Task, call: Call) -> RunResult:
    if isinstance(task, App):
        return task.run(call.run_id, input=call.input)
    fill_call(task, call)
    token = starting_input.set((call.run_id, dict(call.input)))
    named = _named_schema(call)
    schema_token = starting_schema.set(named)
    try:
        result = task(call)
    except (RunSuspended, RunCancelled, ApprovalDenied) as stopped:
        return _stored_result(call, str(stopped))
    except Drained:
        # The process is draining and the wrapped loop gave the run back: ``interrupted``,
        # as a step list's result says. With no stored run there is nothing to report.
        try:
            handed_on = _stored_result(call, "")
        except TypeError:
            handed_on = None
        if handed_on is None or handed_on.status != "interrupted":
            raise
        return handed_on
    finally:
        starting_schema.reset(schema_token)
        starting_input.reset(token)
    if inspect.iscoroutine(result):
        # Nothing ran: the function only made the coroutine. Closed, so Python does not warn
        # that it was never awaited.
        result.close()
        raise TypeError(
            f"task function {getattr(task, '__name__', 'task')!r} is async, and a task function "
            "is called, not awaited, so nothing ran. Make it a plain def and run the coroutine "
            "inside it, such as asyncio.run(run_agent(agent, prompt))."
        )
    if isinstance(result, RunResult):
        return result
    return _stored_result(call, "", result)


# The words ``RunResult.status`` takes. A loop that returned left its run ``done``; one that
# stopped on a wait, a cancel or a refusal left one of the others.
_RESULT_WORDS: tuple[RunState, ...] = (
    "done",
    "waiting",
    "denied",
    "failed",
    "cancelled",
    "interrupted",
)


def _stored_result(call: Call, reason: str, answer: object = None) -> RunResult:
    """A wrapped loop's result, from the status its run stored.

    A run still marked ``running`` after its function came back was stopped between its
    marks, so it reads ``interrupted``: starting it again continues it. ``answer`` is what
    the function returned. Raises ``TypeError`` when the store has no such run: the function
    drove nothing under the run id it was called with.
    """

    from keel.ops.readmodel import run_money, waiting_step

    waiting, charged = None, 0.0
    try:
        with open_readonly(call.store, schema=call.schema) as reader:
            word = view_run(reader, call.run_id).status
            if word is not None:
                # What a run() start's result says too: what it waits on and what it cost.
                money = run_money(reader, call.run_id)
                charged = money.settled_usd + money.reserved_usd
                waiting = _waiting(waiting_step(reader, call.run_id)) if word == "waiting" else None
    except FileNotFoundError:
        word = None
    if word is None:
        raise TypeError(
            "a task must return run()'s RunResult, or drive a wrapped run under the run id "
            f"it was called with. It returned {type(answer).__name__} and run {call.run_id} "
            "has no stored status: pass store=call.store and run_id=call.run_id to the wrapper."
        )
    status: RunState = "interrupted"
    for known in _RESULT_WORDS:
        if word == known:
            status = known
    outputs: dict[str, Any] = {}
    if answer is not None and not _is_record(answer):
        # Scrubbed as a step's result is: the tenant's secrets this process resolved, the
        # provider keys and Keel's patterns. A value the function returned can hold either.
        tenant = recorded_tenant(call.store, call.run_id, schema=call.schema)
        outputs = {
            "result": scrub_result(_as_json(answer), known_secrets(tenant) if tenant else [])
        }
    return RunResult(
        call.run_id,
        status,
        outputs,
        (),
        (),
        charged_usd=charged,
        waiting_on=waiting,
        reason="" if status == "done" else reason,
    )


def _waiting(on: Mapping[str, object] | None) -> Waiting | None:
    """``waiting_step``'s answer as ``RunResult.waiting_on``."""

    if on is None:
        return None
    deadline = on.get("deadline")
    due = None
    if isinstance(deadline, str) and deadline:
        due = datetime.fromisoformat(deadline)
        due = due.replace(tzinfo=UTC) if due.tzinfo is None else due.astimezone(UTC)
    request = on.get("request")
    return Waiting(
        str(on.get("step") or ""),
        "approval" if on.get("kind") == "approval" else "wait",
        due,
        request=request if isinstance(request, str) else None,
    )


def _is_record(answer: object) -> bool:
    """True for a ``run_status`` or a report a function handed back: the store says the same."""

    return type(answer).__module__.startswith("keel.") and not isinstance(answer, (str, bytes))


def _as_json(answer: object) -> Any:
    try:
        return json.loads(json.dumps(answer))
    except (TypeError, ValueError):
        return repr(answer)


def _stored(call: Call) -> TaskView:
    # A store that is not there yet gives nothing. One that cannot be read is waited for, as
    # ``run()`` waits, and then raises: the function must not start with an empty input.
    store = os.fspath(call.store)
    if not is_postgres(store) and not Path(store).is_file():
        return task_view(None)
    try:
        with Store(store, migrate="verify", schema=call.schema, policy=None) as db:
            return stored_task(db, call.run_id)
    except NoCatalog:
        return task_view(None)
    except Exception as err:
        if missing_relation(err):
            return task_view(None)
        raise


def result_body(result: RunResult) -> dict[str, object]:
    """A ``RunResult`` as the JSON object ``POST /runs`` and ``keel runs start`` print.

    Its outputs and reason are shown as on every other surface (``mask_secrets``). The
    ``RunResult`` itself, which the starting code gets, keeps them as they are.
    """

    waiting = result.waiting_on
    body: dict[str, object] = {
        "run_id": result.run_id,
        "status": result.status,
        "outputs": result.outputs,
        "replayed": list(result.replayed),
        "skipped": list(result.skipped),
        "charged_usd": result.charged_usd,
        "waiting_on": None
        if waiting is None
        else {
            "step": waiting.step,
            "kind": waiting.kind,
            "deadline": None if waiting.deadline is None else waiting.deadline.isoformat(),
            **({"request": waiting.request} if waiting.request is not None else {}),
        },
        "reason": result.reason,
        "failed_steps": list(result.failed_steps),
    }
    shown: dict[str, object] = mask_secrets(body)
    return shown
