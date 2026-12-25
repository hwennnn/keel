"""The Temporal backend."""

import asyncio
import base64
import contextlib
import dataclasses
import functools
import importlib
import inspect
import json
import multiprocessing
import os
import pkgutil
import random
import re
import signal as signals
import sqlite3
import string
import subprocess
import sys
import textwrap
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import psycopg
import pytest
from examples.production_quickstart import TASKS, main
from temporalio.activity import ActivityCancellationDetails
from temporalio.client import WorkflowExecutionStatus, WorkflowFailureError, WorkflowHistory
from temporalio.exceptions import ApplicationError, CancelledError
from temporalio.testing import ActivityEnvironment, WorkflowEnvironment
from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
from temporalio.workflow import NondeterminismError
from tests.support import request_of, store_case
from tests.temporal_sandbox_probe import Probe
from tests.temporal_support import (
    Model,
    attempt_in_a_process,
    attempts_of,
    make_app,
    outcome_of,
    parked,
    queue,
    taken_app,
    until,
)

import keel
from keel import App, BudgetExceeded, Step, Tool, approve, run_report, run_status, signal
from keel.errors import KeelError, MissingExtra, SignalConflict
from keel.llm.retry import CallError
from keel.ops.cli import main as runs_main
from keel.runtime.credentials import REDACTED, SCRUB_HEAD, remember_key
from keel.runtime.drain import clear_drain, request_drain
from keel.temporal import Decision, RunWorkflow, WaitSignal, build_worker, start_task, worker
from keel.temporal import workflow as workflow_module
from keel.temporal.cli import load_apps
from keel.temporal.cli import main as main_temporal
from keel.temporal.worker import Activities, _deliver, _public, _public_details
from keel.temporal.workflow import REFUSED_KEPT, Delivery, RunRequest

pytest.importorskip("temporalio")


@contextlib.asynccontextmanager
async def _started(app: App, run_id: str, *, task: str = "greet", **start):
    """A fresh time-skipping server and worker for ``app``, and the handle of ``run_id``."""

    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        async with build_worker(env.client, {task: app}, task_queue=task_queue):
            yield await start_task(env.client, "greet", run_id, task_queue=task_queue, **start)


async def _finish(app: App, run_id: str, before=None, **start):
    """Start ``run_id``, optionally act on the handle, and return the workflow's result."""

    async with _started(app, run_id, **start) as handle:
        if before is not None:
            await before(handle)
        return await handle.result()


async def _cause(app: App, run_id: str, before=None, **start) -> BaseException:
    """The error the workflow of ``run_id`` fails with."""

    with pytest.raises(WorkflowFailureError) as failed:
        await _finish(app, run_id, before, **start)
    return failed.value.cause


def _outputs(app: App, run_id: str) -> dict[str, Any]:
    """The run's step outputs. Starting a done run again replays it and bills nothing."""

    return dict(app.run(run_id).outputs)


class _Slow:
    """A tool step that says when it is running and returns when the test lets it."""

    def __init__(self) -> None:
        self.inside, self.release = threading.Event(), threading.Event()
        self.calls = 0

    def __call__(self) -> dict:
        self.calls += 1
        self.inside.set()
        self.release.wait(30)
        return {"sent": True}


def _slow_app(store, slow: _Slow, model=None, *, drafts=("draft",), **more) -> App:
    """A slow tool step ``send``, then a model step per name in ``drafts``."""

    steps = (Step("send", tool="send", system="crm"), *(Step(name) for name in drafts))
    return make_app(store, steps, tools=(Tool("send", slow),), model=model, **more)


def _unsandboxed(env, app: App, task_queue: str, **more) -> Worker:
    """A worker whose workflow reads module limits a test has patched."""

    acts = Activities({"greet": app})
    return Worker(
        env.client,
        task_queue=task_queue,
        workflows=[RunWorkflow],
        activities=[acts.attempt, acts.deliver],
        workflow_runner=UnsandboxedWorkflowRunner(),
        **more,
    )


def test_main_prints_the_documented_lines(capsys) -> None:
    assert main() == 0
    assert capsys.readouterr().out.splitlines() == [
        "contact:  {'name': 'Ana', 'company': 'Oakline'}",
        "approved: by sam",
        "draft:    Draft: Write a one-line follow-up to Ana at Oakline",
        "status:   done, settled $0.01",
    ]
    assert list(TASKS) == ["follow_up"] and isinstance(TASKS["follow_up"], App)


@pytest.mark.asyncio
async def test_a_task_finishes_and_a_second_start_replays_without_billing(tmp_path) -> None:
    store, model = tmp_path / "run.sqlite", Model()
    app = make_app(
        store,
        (Step("lookup", tool="lookup", system="crm", access="read"), Step("draft")),
        tools=(Tool("lookup", lambda: {"name": "Ana"}),),
        model=model,
    )
    first = await _finish(app, "r-1")
    assert (first.status, first.steps, first.replayed) == ("done", ["lookup", "draft"], [])
    assert not hasattr(first, "outputs")
    assert _outputs(app, "r-1")["lookup"] == {"name": "Ana"}
    second = await _finish(app, "r-1")
    assert second.replayed == ["lookup", "draft"]
    assert model.calls == 1
    assert run_status(str(store), "r-1").settled == 1


@pytest.mark.asyncio
async def test_a_failed_attempt_is_retried_and_finished_steps_are_skipped(tmp_path) -> None:
    model, calls = Model(), []

    def flaky() -> dict:
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("crm is down")
        return {"sent": True}

    # ``reconcile`` is what lets Temporal try a write again: it reads the system first.
    app = make_app(
        tmp_path / "run.sqlite",
        (Step("draft"), Step("send", tool="send", system="crm")),
        tools=(Tool("send", flaky, reconcile=lambda: None),),
        model=model,
    )
    assert (await _finish(app, "r-retry")).status == "done"
    assert _outputs(app, "r-retry")["send"] == {"sent": True}
    assert (len(calls), model.calls) == (2, 1)


@pytest.mark.asyncio
async def test_a_write_that_raised_with_no_reconcile_is_not_called_again(tmp_path) -> None:
    """Without Temporal one start calls the tool once and raises. An attempt retry would call
    a write that may have landed again, so the workflow fails after one call, as a ``Retry``
    on such a step is refused when the App is built. A read is retried."""

    calls: dict[str, int] = {}

    def down(name: str):
        def call() -> dict:
            calls[name] = calls.get(name, 0) + 1
            raise ConnectionError("crm is down")

        return call

    seen: dict[str, tuple[str, int, int]] = {}
    async with await WorkflowEnvironment.start_time_skipping() as env:
        for name, access in (("write", "write"), ("read", "read")):
            step = Step("send", tool="send", system="crm", access=access)
            app = make_app(tmp_path / f"{name}.sqlite", (step,), tools=(Tool("send", down(name)),))
            task_queue = queue()
            async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
                handle = await start_task(
                    env.client, "greet", f"r-{name}", task_queue=task_queue, max_attempts=3
                )
                with pytest.raises(WorkflowFailureError) as failed:
                    await handle.result()
                seen[name] = (failed.value.cause.type, await attempts_of(handle), calls[name])
                if name == "write":
                    assert "not retried: step send writes and its tool has no reconcile" in str(
                        failed.value.cause
                    )
    assert seen == {"write": ("ConnectionError", 1, 1), "read": ("ConnectionError", 3, 3)}
    assert run_status(str(tmp_path / "write.sqlite"), "r-write").status == "failed"


@pytest.mark.asyncio
async def test_a_temporal_signal_wakes_a_parked_wait(tmp_path) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("reply", wait=True), Step("draft")))

    async def answer(handle) -> None:
        await parked(handle, store)
        await handle.signal(RunWorkflow.signal, WaitSignal("reply", {"text": "yes"}))

    assert (await _finish(app, "r-wait", answer)).status == "done"
    outputs = _outputs(app, "r-wait")
    assert outputs["reply"] == {"text": "yes"}
    assert outputs["draft"] == {"text": "Draft: Greet Ana"}


@pytest.mark.asyncio
async def test_a_tool_outside_the_allow_list_fails_the_workflow_and_never_runs(tmp_path) -> None:
    store, writes = tmp_path / "run.sqlite", []
    app = make_app(
        store,
        (Step("grant", tool="grant", system="hr"), Step("draft")),
        tools=(Tool("grant", lambda: writes.append("hr")),),
    )
    cause = await _cause(app, "r-denied-tool")
    assert isinstance(cause, ApplicationError)
    assert cause.type == "PermissionDenied"
    assert writes == []
    status = run_status(str(store), "r-denied-tool")
    assert (status.status, status.charged_usd) == ("denied", 0)


@pytest.mark.asyncio
async def test_resume_picks_up_a_decision_stored_outside_temporal(tmp_path) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("ship_ok", approval=True),))

    async def decide(handle) -> None:
        await parked(handle, store)
        asked = request_of(str(store), "r-resume", "ship_ok")
        approve(str(store), "r-resume", "ship_ok", by="cli", request=asked)
        await handle.signal(RunWorkflow.resume)

    assert (await _finish(app, "r-resume", decide)).status == "done"
    assert _outputs(app, "r-resume")["ship_ok"]["by"] == "cli"


@pytest.mark.asyncio
async def test_tick_leaves_a_temporal_run_alone_and_the_cli_says_to_send_resume(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    store, model = tmp_path / "run.sqlite", Model()
    app = make_app(store, (Step("ship_ok", approval=True), Step("draft")), model=model)
    run_id, where = "r-owned", ["--store", str(store)]

    async def decide(handle) -> None:
        await parked(handle, store)
        asked = request_of(str(store), run_id, "ship_ok")
        capsys.readouterr()
        assert (
            runs_main(["approve", run_id, "ship_ok", "--request", asked, "--by", "sam", *where])
            == 0
        )
        said = capsys.readouterr().out
        # The run names its host, so the line names the one way on.
        assert "A Temporal workflow runs this run" in said
        assert f"temporal workflow signal --workflow-id {run_id} --name resume" in said
        assert "run `keel runs tick" not in said
        # The run is ready, and tick does not finish it outside the workflow.
        assert run_status(str(store), run_id).ready
        (ticked,) = keel.tick({"greet": app}, str(store))
        assert (ticked.run_id, ticked.outcome) == (run_id, "skipped")
        assert "a Temporal workflow runs this run" in ticked.detail
        assert "resume" in ticked.detail
        assert run_status(str(store), run_id).status == "waiting" and model.calls == 0
        description = await handle.describe()
        assert description.status == WorkflowExecutionStatus.RUNNING
        await handle.signal(RunWorkflow.resume)

    assert (await _finish(app, run_id, decide)).status == "done"
    assert model.calls == 1
    # A run no Temporal worker started keeps the line that names tick.
    plain = make_app(tmp_path / "plain.sqlite", (Step("ship_ok", approval=True),))
    assert plain.run("p1").status == "waiting"
    there = ["--store", str(tmp_path / "plain.sqlite")]
    asked = request_of(there[1], "p1", "ship_ok")
    capsys.readouterr()
    assert runs_main(["approve", "p1", "ship_ok", "--request", asked, "--by", "sam", *there]) == 0
    assert "run `keel runs tick --app MODULE:ATTR`" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_cancel_and_retry_of_a_temporal_run_say_to_send_resume(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("reply", wait=True, timeout=1), Step("draft")))
    where = ["--store", str(store)]
    hint = "temporal workflow signal --workflow-id {run} --name resume"

    # The wait times out: the run is failed, and a retry stored with the CLI needs a resume.
    cause = await _cause(app, "r-late")
    assert isinstance(cause, ApplicationError) and cause.type == "RunFailed"
    capsys.readouterr()
    assert runs_main(["retry", "r-late", "reply", "--by", "sam", *where]) == 0
    said = capsys.readouterr().out
    assert "queued r-late from reply by sam" in said and hint.format(run="r-late") in said
    (ticked,) = keel.tick({"greet": app}, str(store))
    assert (ticked.outcome, run_status(str(store), "r-late").status) == ("skipped", "queued")

    async def cancel(handle) -> None:
        await parked(handle, store)
        capsys.readouterr()
        assert runs_main(["cancel", "r-stop", "--by", "sam", *where]) == 0
        said = capsys.readouterr().out
        assert "cancelled r-stop" in said and hint.format(run="r-stop") in said
        await handle.signal(RunWorkflow.resume)

    stopped = await _cause(make_app(store, (Step("reply", wait=True),)), "r-stop", cancel)
    assert isinstance(stopped, ApplicationError) and stopped.type == "RunCancelled"


@pytest.mark.asyncio
async def test_a_wait_deadline_wakes_the_run_without_a_signal(tmp_path) -> None:
    wait = Step("reply", wait=True, timeout=1, on_timeout="continue")
    app = make_app(tmp_path / "run.sqlite", (wait, Step("draft")))
    assert (await _finish(app, "r-timer")).status == "done"
    assert _outputs(app, "r-timer")["reply"] == {"timed_out": True}


@pytest.mark.asyncio
async def test_cancelling_the_workflow_stores_the_cancel_mark(tmp_path) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("reply", wait=True), Step("draft")))

    async def cancel(handle) -> None:
        await parked(handle, store)
        await handle.cancel()

    assert isinstance(await _cause(app, "r-cancel", cancel), CancelledError)
    assert run_status(str(store), "r-cancel").cancelled


@pytest.mark.asyncio
async def test_a_cancel_during_a_step_stops_the_run_before_the_next_step(tmp_path) -> None:
    store, slow, model = tmp_path / "run.sqlite", _Slow(), Model()
    app = _slow_app(store, slow, model)
    requested: list[int] = []

    async def cancel(handle) -> None:
        await asyncio.to_thread(slow.inside.wait, 10)
        await handle.cancel()
        await until(lambda: run_status(str(store), handle.id).cancelled, seconds=10)
        # The cancel mark stops the attempt, so the workflow abandons the activity rather than
        # asking Temporal to cancel it: that request races the attempt's own completion, and
        # the time-skipping server hangs the workflow when the completion wins.
        history = await handle.fetch_history()
        requested.extend(
            event.event_id
            for event in history.events
            if event.HasField("activity_task_cancel_requested_event_attributes")
        )
        slow.release.set()

    assert isinstance(await _cause(app, "r-cancel-step", cancel), CancelledError)
    assert run_status(str(store), "r-cancel-step").cancelled
    assert (model.calls, requested) == (0, [])


@pytest.mark.asyncio
async def test_a_failed_check_fails_the_workflow_with_its_reasons(tmp_path) -> None:
    app = make_app(
        tmp_path / "run.sqlite",
        (Step("verify", tool="verify", system="crm", access="read", check=True),),
        tools=(Tool("verify", lambda: ["no mail in the outbox"]),),
    )
    cause = await _cause(app, "r-check")
    assert (cause.type, cause.message) == ("RunFailed", "verify failed: no mail in the outbox")


@pytest.mark.asyncio
async def test_a_task_the_worker_does_not_have_fails_without_retrying(tmp_path) -> None:
    app = make_app(tmp_path / "run.sqlite", (Step("draft"),))
    assert (await _cause(app, "r-unknown", task="other")).type == "UnknownTask"


def test_build_worker_refuses_a_table_that_is_not_apps() -> None:
    with pytest.raises(TypeError, match="not an App"):
        build_worker(None, {"greet": lambda call: None})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one app"):
        build_worker(None, {})  # type: ignore[arg-type]


def test_a_worker_with_a_postgres_store_and_no_driver_does_not_start(
    tmp_path, monkeypatch, capsys
) -> None:
    """It would start, print its tasks, and fail every run with ``MissingExtra``."""

    # ``import psycopg`` fails, as in an install without the postgres extra.
    monkeypatch.setitem(sys.modules, "psycopg", None)
    monkeypatch.delitem(sys.modules, "keel.store.pgconn", raising=False)
    (tmp_path / "pg_apps.py").write_text(
        "from keel import App, Step\n"
        "TASKS = {'greet': App(name='greet', goal='g', steps=(Step('draft'),),\n"
        "                      model=lambda step: 'hi',\n"
        "                      store='postgresql://keel@127.0.0.1:1/app')}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    apps = load_apps("pg_apps:TASKS")
    with pytest.raises(MissingExtra, match=r"keel-runtime\[postgres\]"):
        build_worker(None, apps)  # type: ignore[arg-type]
    assert main_temporal(["worker", "--app", "pg_apps:TASKS"]) == 1
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err.startswith("keel temporal: ") and "keel-runtime[postgres]" in said.err


def test_a_worker_with_no_server_says_so_in_one_line(tmp_path, monkeypatch, capsys) -> None:
    (tmp_path / "lost_apps.py").write_text(
        "from keel import App, Step\n"
        "TASKS = {'greet': App(name='greet', goal='g', steps=(Step('draft'),),\n"
        "                      model=lambda step: 'hi', store='s.sqlite')}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("TEMPORAL_ADDRESS", "127.0.0.1:1")
    assert main_temporal(["worker", "--app", "lost_apps:TASKS"]) == 1
    said = capsys.readouterr()
    assert said.out == "" and said.err.count("\n") == 1
    assert said.err.startswith("keel temporal: cannot connect to the Temporal server 127.0.0.1:1")
    assert "TEMPORAL_ADDRESS" in said.err


def test_a_worker_refuses_a_drain_setting_it_cannot_read(tmp_path, monkeypatch, capsys) -> None:
    """Read only on SIGTERM, a bad value would fail the drain."""

    (tmp_path / "drain_apps.py").write_text(
        "from keel import App, Step\n"
        "TASKS = {'greet': App(name='greet', goal='g', steps=(Step('draft'),),\n"
        "                      model=lambda step: 'hi', store='s.sqlite')}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    async def no_worker(*args: object) -> None:
        raise AssertionError("the worker was about to start")

    monkeypatch.setattr("keel.temporal.cli._serve", no_worker)
    monkeypatch.setenv("KEEL_DRAIN_SECONDS", "abc")
    assert main_temporal(["worker", "--app", "drain_apps:TASKS"]) == 1
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err.startswith("keel temporal: KEEL_DRAIN_SECONDS must be ")


def test_load_apps_reads_a_module_attribute_and_refuses_anything_else(
    tmp_path, monkeypatch, capsys
) -> None:
    (tmp_path / "my_apps.py").write_text(
        "from keel import App, Step\n"
        f"APPS = {{'greet': App(name='greet', goal='Hi', steps=(Step('draft'),), "
        f"store={str(tmp_path / 'run.sqlite')!r}, model=repr)}}\n"
        "EMPTY = {}\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    assert list(load_apps("my_apps:APPS")) == ["greet"]
    with pytest.raises(ValueError, match="not a non-empty dict"):
        load_apps("my_apps:EMPTY")
    with pytest.raises(ValueError, match="must be MODULE:ATTR"):
        load_apps("my_apps")
    # The worker command exits 1 on a bad app.
    assert main_temporal(["worker", "--app", "keel.temporal:TASK_QUEUE"]) == 1
    assert "not a non-empty dict" in capsys.readouterr().err


def test_deliveries_reach_the_apps_postgres_schema() -> None:
    from keel import run
    from keel.store.names import quote_ident
    from postgres_dsn import require_postgres

    dsn = require_postgres()
    schema = "tmp" + uuid.uuid4().hex[:8]
    steps = (Step("ok", approval=True), Step("note", wait=True))
    app = App(name="greet", goal="Hi", steps=steps, tools=(), store=dsn, model=repr, schema=schema)
    where = {"store": dsn, "model": str, "run_id": "t-pg", "schema": schema}
    try:
        assert run(name="greet", goal="Hi", steps=steps, **where).status == "waiting"
        asked = request_of(dsn, "t-pg", "ok", schema=schema)
        _deliver(app, Delivery("greet", "t-pg", "approve", name="ok", by="ann", request=asked))
        assert run(name="greet", goal="Hi", steps=steps, **where).status == "waiting"
        _deliver(app, Delivery("greet", "t-pg", "signal", name="note", payload={"a": 1}))
        _deliver(app, Delivery("greet", "t-pg", "cancel", by="ann"))
        assert run_status(dsn, "t-pg", schema=schema).status == "cancelled"
    finally:
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {quote_ident(schema, 'schema')} CASCADE")


def _history_text(history: str) -> str:
    """The history JSON with every payload's base64 ``data`` decoded, so a leak shows."""

    found: list[str] = [history]

    def walk(node: object) -> None:
        if isinstance(node, dict):
            data = node.get("data")
            if isinstance(data, str):
                found.append(base64.b64decode(data).decode("utf-8", "replace"))
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(json.loads(history))
    return "\n".join(found)


async def _failure_and_history(app: App, run_id: str, **start) -> tuple[Any, str]:
    async with _started(app, run_id, **start) as handle:
        with pytest.raises(WorkflowFailureError) as failed:
            await handle.result()
        return failed.value.cause, (await handle.fetch_history()).to_json()


@dataclasses.dataclass
class _Declined:
    reason: str
    header: str


class _Opaque:
    def __repr__(self) -> str:
        raise RuntimeError("no repr")


@pytest.mark.asyncio
async def test_a_step_error_that_echoes_a_key_reaches_temporal_history_redacted(
    tmp_path, backend
) -> None:
    key = "sk-ant-api03-" + "T3w" * 15
    remember_key(key)
    store, run_id = store_case(tmp_path, backend, "t-leak")
    calls = []

    def lookup() -> dict:
        calls.append(1)
        raise RuntimeError(f"401 invalid x-api-key: {key}")

    step = Step("lookup", tool="lookup", system="crm", access="read")
    app = make_app(store, (step,), tools=(Tool("lookup", lookup),))
    cause, history = await _failure_and_history(app, run_id, max_attempts=2)

    # Each attempt failed as a retryable error of the step's own type, with its text scrubbed.
    assert len(calls) == 2
    assert cause.type == "RuntimeError"
    assert cause.message == f"401 invalid x-api-key: {REDACTED}"
    assert "401 invalid x-api-key" in history
    assert key not in _history_text(history)


@pytest.mark.asyncio
async def test_a_steps_own_application_error_keeps_its_type_details_and_retry_choice(
    tmp_path, backend
) -> None:
    key = "sk-ant-api03-" + "D3t" * 15
    remember_key(key)
    store, run_id = store_case(tmp_path, backend, "t-declined")
    calls = []

    def charge() -> dict:
        calls.append(1)
        raise ApplicationError(
            f"card declined for {key}",
            {"code": 402, "echo": [f"x-api-key: {key}"], key: "header", ("hdr", key): "tuple"},
            "retry later",
            _Declined("card", f"Authorization: Bearer {key}"),
            f"raw {key}".encode(),
            type="CardDeclined",
            non_retryable=True,
        )

    app = make_app(
        store, (Step("charge", tool="charge", system="crm"),), tools=(Tool("charge", charge),)
    )
    cause, history = await _failure_and_history(app, run_id, max_attempts=4)

    assert len(calls) == 1
    assert isinstance(cause, ApplicationError)
    assert (cause.type, cause.non_retryable) == ("CardDeclined", True)
    assert cause.message == f"card declined for {REDACTED}"
    # The details are one masked text: here their repr, since JSON has no tuple key.
    [shown] = cause.details
    assert "'code': 402" in shown and "'retry later'" in shown
    assert f"x-api-key: {REDACTED}" in shown and f"b'raw {REDACTED}'" in shown
    assert key not in shown
    assert key not in _history_text(history)


def test_a_detail_json_cannot_hold_is_sent_as_its_masked_repr() -> None:
    key = "sk-ant-api03-" + "L0p" * 15
    remember_key(key)
    looped: list[object] = [f"loop {key}"]
    looped.append(looped)

    assert _public(_Opaque(), None) == '"<_Opaque with no repr>"'
    assert _public({"inner": [_Opaque()]}, None) == '{"inner": ["<_Opaque with no repr>"]}'
    shown = _public(looped, None)
    assert key not in shown and f"loop {REDACTED}" in shown


@pytest.mark.parametrize("before", [10, 60, 200])
def test_a_long_detail_is_cut_with_a_note_and_a_key_the_cut_splits_is_dropped_whole(
    before: int,
) -> None:
    rng = random.Random(f"cut-{before}")
    key = "s" + "k-proj-" + base64.urlsafe_b64encode(rng.randbytes(90)).decode().rstrip("=")
    text = "y " * ((SCRUB_HEAD - before) // 2) + key + " tail" * 20_000

    [converted] = _public_details([text], None)

    found = re.search(
        r"\[(\d+) more characters cut: details are kept to (\d+) characters\]$", converted
    )
    assert found is not None and int(found[2]) == SCRUB_HEAD
    body = key[len("sk-proj-") :]
    assert not any(body[at : at + 12] in converted for at in range(len(body) - 11))


def test_compact_json_details_show_no_part_of_a_key() -> None:
    rng = random.Random("compact")
    alphabet = string.ascii_letters + string.digits
    keys: list[dict[str, object]] = []
    for at in range(200):
        body = [rng.choice(kind) for kind in (string.ascii_uppercase, string.ascii_lowercase)]
        body += [rng.choice(string.digits), *(rng.choice(alphabet) for _ in range(45))]
        rng.shuffle(body)
        keys.append({"id": at, "auth": "s" + "k-proj-" + "".join(body)})

    [converted] = _public_details([keys], None)

    assert not re.search(r"sk-proj-[A-Za-z0-9]{4,}", converted)


@pytest.mark.asyncio
async def test_a_steps_own_retryable_application_error_is_retried(tmp_path) -> None:
    calls = []

    def charge() -> dict:
        calls.append(1)
        if len(calls) == 1:
            raise ApplicationError("gateway busy", type="Busy")
        return {"charged": True}

    step = Step("charge", tool="charge", system="crm")
    app = make_app(tmp_path / "run.sqlite", (step,), tools=(Tool("charge", charge),))
    assert (await _finish(app, "r-busy")).steps == ["charge"]
    assert len(calls) == 2


_FORK_SCRIPT = """
import asyncio, os, selectors, signal, sys, threading
from temporalio.testing import ActivityEnvironment
from keel import App, Step, Tool
from keel.temporal import worker
from keel.temporal.workflow import RunRequest

STORE, RUN, WHERE = sys.argv[1:4]
PARENT = os.getpid()
release = threading.Event()

class ChildFailed(Exception):
    pass

def send():
    if WHERE == "step":
        pid = os.fork()
        if pid == 0:
            raise ChildFailed("the child's own error")
        os.waitpid(pid, 0)
    else:
        release.wait(30)
    return {"sent": True}

app = App(
    name="notify",
    goal="Tell the team",
    steps=(Step("send", tool="send", system="chat"),),
    tools=(Tool("send", send),),
    store=STORE,
    model=lambda step: "unused",
    tool_allow=frozenset({"chat"}),
)

if WHERE == "step":
    try:
        out = worker._attempt(app, RUN, None)
    except BaseException as exc:
        if os.getpid() == PARENT:
            raise
        print(f"child: {type(exc).__name__}: {exc}", flush=True)
        os._exit(0)
    print("parent:", out.status, flush=True)
    sys.exit(0)

worker.HEARTBEAT_EVERY = 0.2
env = ActivityEnvironment()
beats = []
env.on_heartbeat = lambda *details: beats.append(os.getpid())
activities = worker.Activities({"notify": app})

async def main():
    attempt = asyncio.ensure_future(env.run(activities.attempt, RunRequest("notify", RUN, None)))
    await asyncio.sleep(0.5)
    loop = asyncio.get_running_loop()
    # Another coroutine on the worker's loop forks while the attempt waits on its step.
    pid = os.fork()
    if pid == 0:
        signal.alarm(10)
        # Python clears the running loop in a forked child, but the loop still runs what is
        # ready, so the attempt's task wakes from its wait in the child.
        later = loop.create_future()
        loop.call_later(2, lambda: later.done() or later.set_result(None))
        attempt.add_done_callback(lambda _: later.done() or later.set_result(None))
        await later
        try:
            attempt.result()
            print("child: returned", flush=True)
        except BaseException as exc:
            print(f"child: {type(exc).__name__}: {exc}", flush=True)
        print("child heartbeats:", sum(1 for pid in beats if pid != PARENT), flush=True)
        os._exit(0)
    await asyncio.to_thread(os.waitpid, pid, 0)
    release.set()
    out = await attempt
    print("parent:", out.status, flush=True)

# macOS closes a kqueue across fork, so the loop runs on select() to live on in the child.
asyncio.SelectorEventLoop(selectors.SelectSelector()).run_until_complete(main())
"""


@pytest.mark.parametrize("where", ["step", "loop"])
def test_a_child_forked_under_an_activity_reports_nothing_for_it(
    tmp_path: Path, backend: str, where: str
) -> None:
    if where == "loop" and sys.version_info >= (3, 14):
        # Python 3.14 refuses to wake a task on a loop copied by fork, so the copied
        # activity cannot run in the child at all.
        pytest.skip("Python 3.14 does not run a forked copy of a running event loop")
    store, run_id = store_case(tmp_path, backend, f"fork-{where}")
    done = subprocess.run(
        [sys.executable, "-W", "ignore::DeprecationWarning", "-c"]
        + [textwrap.dedent(_FORK_SCRIPT), store, run_id, where],
        capture_output=True,
        text=True,
        timeout=120,
    )
    copied = (
        "child: RuntimeError: this Temporal activity was copied into a child of os.fork; "
        "the child reports nothing for it, the parent does"
    )
    expected = {
        "step": ["child: ChildFailed: the child's own error", "parent: done"],
        "loop": [copied, "child heartbeats: 0", "parent: done"],
    }
    assert done.stdout.splitlines() == expected[where], done.stderr


@pytest.mark.asyncio
async def test_an_approval_outlives_a_store_outage_longer_than_five_tries(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("ship_ok", approval=True), Step("draft")))
    real, failed = worker._deliver, []

    def flaky(app, item, *rest) -> None:
        if item.kind == "approve" and len(failed) < 12:
            failed.append(1)
            raise sqlite3.OperationalError("database is locked")
        real(app, item, *rest)

    monkeypatch.setattr(worker, "_deliver", flaky)

    async def decide(handle) -> None:
        await parked(handle, store)
        asked = request_of(store, "r-outage", "ship_ok")
        await handle.signal(RunWorkflow.approve, Decision("ship_ok", by="ana", request=asked))

    assert (await _finish(app, "r-outage", decide)).status == "done"
    # More than DELIVERY_TRIES: an away store is retried without a limit.
    assert len(failed) == 12
    assert app.run("r-outage").outputs["ship_ok"]["by"] == "ana"


@pytest.mark.asyncio
async def test_a_cancel_that_lands_during_a_delivery_still_cancels_the_run(
    tmp_path, monkeypatch
) -> None:
    store, model = tmp_path / "run.sqlite", Model()
    app = make_app(store, (Step("reply", wait=True), Step("draft"), Step("more")), model=model)
    real = worker._deliver
    inside, release = threading.Event(), threading.Event()

    def slow(app, item, *rest) -> None:
        if item.kind == "signal":
            inside.set()
            release.wait(20)
        real(app, item, *rest)

    monkeypatch.setattr(worker, "_deliver", slow)
    async with _started(app, "r-midway") as handle:
        await parked(handle, store)
        await handle.signal(RunWorkflow.signal, WaitSignal("reply", {"text": "yes"}))
        await asyncio.to_thread(inside.wait, 10)
        await handle.cancel()
        try:
            with pytest.raises(WorkflowFailureError) as failed:
                await asyncio.wait_for(handle.result(), 20)
        finally:
            release.set()
    assert isinstance(failed.value.cause, CancelledError)
    assert run_status(str(store), "r-midway").cancelled
    assert model.calls == 0


@pytest.mark.asyncio
async def test_a_cancel_is_stored_while_every_default_thread_is_in_an_attempt(tmp_path) -> None:
    # One default thread stands in for a pool that attempts have filled.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
    store, slow, model = tmp_path / "run.sqlite", _Slow(), Model()

    async def cancel(handle) -> None:
        await until(slow.inside.is_set, what="the tool step starting")
        await handle.cancel()
        try:
            await until(
                lambda: run_status(str(store), "r-busy").cancelled,
                seconds=10,
                what="the cancel mark being stored while the step runs",
            )
        finally:
            slow.release.set()

    await _cause(_slow_app(store, slow, model), "r-busy", cancel)
    assert model.calls == 0


@pytest.mark.asyncio
async def test_the_attempt_pool_is_as_large_as_the_workers_activity_limit(tmp_path) -> None:
    app = make_app(tmp_path / "run.sqlite", (Step("draft"),))
    acts = Activities({"greet": app}, attempts=7)
    assert acts._attempts._max_workers == 7
    assert acts._deliveries is not acts._attempts
    with pytest.raises(ValueError, match="at least 1"):
        Activities({"greet": app}, attempts=0)
    async with await WorkflowEnvironment.start_time_skipping() as env:
        config = build_worker(env.client, {"greet": app}, max_concurrent_activities=9).config()
    assert config["max_concurrent_activities"] == 9
    attempt = next(fn for fn in config["activities"] if fn.__name__ == "attempt")
    assert attempt.__self__._attempts._max_workers == 9


@pytest.mark.parametrize(
    ("kind", "name", "by", "expected"),
    [
        pytest.param("approve", "ship_ok", "", "InvalidDelivery", id="no-name-of-who"),
        pytest.param("approve", "other", "ana", "ApprovalRefused", id="another-step"),
        pytest.param("signal", "bad\x00name", "", "InvalidDelivery", id="control-character"),
        pytest.param("deny", "ship_ok", "bo", "ApprovalRefused", id="deny-after-approve"),
    ],
)
def test_a_delivery_that_can_never_apply_is_refused_for_good_and_scrubbed(
    tmp_path, kind: str, name: str, by: str, expected: str
) -> None:
    store = str(tmp_path / "run.sqlite")
    app = make_app(store, (Step("ship_ok", approval=True), Step("draft")))
    assert app.run("r-bad").status == "waiting"
    asked = request_of(store, "r-bad", "ship_ok")
    if kind == "deny":
        approve(store, "r-bad", "ship_ok", by="ana", request=asked)
    with pytest.raises(ApplicationError) as refused:
        _deliver(app, Delivery("greet", "r-bad", kind, name=name, by=by, request=asked))
    error = refused.value
    assert (error.type, error.non_retryable) == (expected, True)
    assert error.__cause__ is None and error.__suppress_context__


def test_names_with_control_characters_are_refused_where_they_enter(tmp_path) -> None:
    store = str(tmp_path / "run.sqlite")
    assert make_app(store, (Step("ship_ok", approval=True),)).run("r-ctl").status == "waiting"
    with pytest.raises(ValueError, match="control characters"):
        signal(store, "r-ctl", "bad\x00name", {})
    with pytest.raises(ValueError, match="control characters"):
        asked = request_of(store, "r-ctl", "ship\x07ok")
        approve(store, "r-ctl", "ship\x07ok", by="ana", request=asked)


def test_a_cancel_for_a_store_that_does_not_exist_yet_has_nothing_to_stop(tmp_path) -> None:
    app = make_app(tmp_path / "none.sqlite", (Step("draft"),))
    _deliver(app, Delivery("greet", "r-none", "cancel", by="temporal"))
    assert not (tmp_path / "none.sqlite").exists()


_NUL = psycopg.DataError("PostgreSQL text fields cannot contain NUL (0x00) bytes")
_AWAY = sqlite3.OperationalError("database is locked")
_PASSWORD = ConnectionError("could not connect to postgresql://keel:hunter2@db.internal/keel")


@pytest.mark.parametrize(
    ("raised", "attempt", "expected"),
    [
        pytest.param(_NUL, 1, ("InvalidDelivery", True), id="store-cannot-hold-never-retried"),
        pytest.param(RuntimeError("odd"), 1, ("RuntimeError", False), id="other-error-retried"),
        pytest.param(
            RuntimeError("odd"), worker.DELIVERY_TRIES, ("DeliveryDeferred", True), id="deferred"
        ),
        pytest.param(
            _AWAY, worker.DELIVERY_TRIES * 10, ("OperationalError", False), id="store-away-retried"
        ),
        pytest.param(_PASSWORD, 1, ("ConnectionError", False), id="password-scrubbed"),
    ],
)
def test_a_delivery_error_is_retried_only_while_a_try_can_clear_it_and_is_scrubbed(
    tmp_path, monkeypatch, raised: Exception, attempt: int, expected: tuple[str, bool]
) -> None:
    def broken(*args, **kwargs) -> None:
        raise raised

    monkeypatch.setattr(worker, "signal", broken)
    app = make_app(tmp_path / "run.sqlite", (Step("go", wait=True),))
    with pytest.raises(ApplicationError) as failed:
        _deliver(app, Delivery("greet", "r-odd", "signal", "go", {"ok": True}), attempt)
    error = failed.value
    assert (error.type, error.non_retryable) == expected
    assert error.__cause__ is None and error.__suppress_context__
    if "hunter2" in str(raised):
        assert "hunter2" not in error.message and "db.internal" in error.message


@pytest.mark.asyncio
async def test_a_failing_delivery_does_not_block_the_next_one(tmp_path, monkeypatch) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("go", wait=True), Step("draft")))
    real, tries = worker.signal, []

    def store_breaks_on_bad(store, run_id, name, *args, **kwargs):
        if name == "bad":
            tries.append(1)
            raise RuntimeError("the store broke on this one")
        return real(store, run_id, name, *args, **kwargs)

    monkeypatch.setattr(worker, "signal", store_breaks_on_bad)
    async with _started(app, "r-poison") as handle:
        await parked(handle, store)
        await handle.signal(RunWorkflow.signal, WaitSignal("bad", {}))
        await handle.signal(RunWorkflow.signal, WaitSignal("go", {}))
        outcome = await asyncio.wait_for(handle.result(), 120)
    assert outcome.status == "done"
    assert run_status(str(store), "r-poison").status == "done"
    assert tries, "the bad delivery was tried"


@pytest.mark.asyncio
async def test_a_run_with_outputs_over_the_payload_limit_finishes(tmp_path) -> None:
    store, big = tmp_path / "run.sqlite", "x" * (3 * 1024 * 1024)
    app = make_app(
        store,
        (Step("fetch", tool="fetch", system="crm", access="read"), Step("draft")),
        tools=(Tool("fetch", lambda: {"doc": big}),),
    )
    async with _started(app, "r-big", max_attempts=2) as handle:
        outcome = await handle.result()
        history = await handle.fetch_history()
    assert (outcome.status, outcome.steps) == ("done", ["fetch", "draft"])
    assert len(history.to_json()) < 20_000
    report = {step["name"]: step.get("result") for step in run_report(str(store), "r-big")["steps"]}
    assert report["fetch"] == {"doc": big}
    assert app.run("r-big").outputs["fetch"] == {"doc": big}


@pytest.mark.asyncio
async def test_a_large_history_continues_as_new_before_the_event_count(
    tmp_path, monkeypatch
) -> None:
    # About 300 bytes at the start and 2,000 after one wait and its signal.
    monkeypatch.setattr(workflow_module, "HISTORY_BYTES", 1_000)
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("reply", wait=True), Step("draft")))
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        async with _unsandboxed(env, app, task_queue):
            handle = await start_task(env.client, "greet", "r-long", task_queue=task_queue)
            await parked(handle, store)
            await handle.signal(RunWorkflow.signal, WaitSignal("reply", {"text": "yes"}))
            outcome = await handle.result()
            first = env.client.get_workflow_handle("r-long", run_id=handle.first_execution_run_id)
            described = await first.describe()
    assert outcome.status == "done"
    assert described.status == WorkflowExecutionStatus.CONTINUED_AS_NEW


@pytest.mark.asyncio
async def test_a_history_this_code_wrote_replays_with_no_version_marker(tmp_path) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("reply", wait=True), Step("draft")))
    async with _started(app, "r-new") as handle:
        await parked(handle, store)
        await handle.signal(RunWorkflow.signal, WaitSignal("reply", {"text": "yes"}))
        assert (await handle.result()).status == "done"
        history = await handle.fetch_history()
    markers = [
        str(event.marker_recorded_event_attributes.marker_name)
        for event in history.events
        if event.HasField("marker_recorded_event_attributes")
    ]
    assert markers == []
    await Replayer(workflows=[RunWorkflow]).replay_workflow(history)


_EARLY_THEN_ASKED = (Step("reply", wait=True), Step("ship_ok", approval=True))


def _fail_deliveries(
    monkeypatch, store, by: str, kind: str, times: int, *, on: str = "ship_ok"
) -> list[str]:
    """Fail the first ``times`` deliveries of ``by``'s decision while the run waits on ``on``.

    ``kind`` is the error type the workflow gets. Returns who each delivery that reached the
    store was from. Every request is ``req-1``, so a test can name it before the run asks it.
    """

    monkeypatch.setattr("keel.runtime.waits.new_request_id", lambda: "req-1")
    real, left, stored = worker._deliver, [1] * times, []

    def deliver(app, item, *rest) -> None:
        if item.by == by and left and run_status(str(store), item.run_id).wait_name == on:
            left.pop()
            raise ApplicationError("odd", type=kind, non_retryable=True)
        real(app, item, *rest)
        if item.by:
            stored.append(item.by)

    monkeypatch.setattr(worker, "_deliver", deliver)
    return stored


async def _keep_early(handle, store, *decisions: tuple[str, str]) -> None:
    """Send ``(verb, by)`` decisions for ``ship_ok`` while the run waits on ``reply``, then
    answer ``reply``. Signals are delivered in order, so the decisions are kept by then."""

    await parked(handle, store, on="reply")
    for verb, by in decisions:
        await handle.signal(getattr(RunWorkflow, verb), Decision("ship_ok", by=by, request="req-1"))
    await handle.signal(RunWorkflow.signal, WaitSignal("reply", {}))


@pytest.mark.parametrize("long_history", [False, True], ids=["one-run", "continued-as-new"])
@pytest.mark.asyncio
async def test_a_kept_decision_whose_delivery_failed_is_delivered_once_later(
    tmp_path, monkeypatch, long_history: bool
) -> None:
    if long_history:
        monkeypatch.setattr(workflow_module, "HISTORY_BYTES", 1_000)
    store = tmp_path / "run.sqlite"
    app = make_app(store, _EARLY_THEN_ASKED)
    stored = _fail_deliveries(monkeypatch, store, "ana", workflow_module.DELIVERY_DEFERRED, 2)
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        async with _unsandboxed(env, app, task_queue):
            handle = await start_task(env.client, "greet", "r-kept", task_queue=task_queue)
            await _keep_early(env.client.get_workflow_handle("r-kept"), store, ("approve", "ana"))
            assert (await asyncio.wait_for(handle.result(), 60)).status == "done"
            latest = env.client.get_workflow_handle("r-kept")
            assert await latest.query(RunWorkflow.refused_decisions) == []
            first = env.client.get_workflow_handle("r-kept", run_id=handle.first_execution_run_id)
            continued = (await first.describe()).status == WorkflowExecutionStatus.CONTINUED_AS_NEW
            await Replayer(workflows=[RunWorkflow]).replay_workflow(await latest.fetch_history())
    assert continued == long_history
    assert stored == ["ana"]
    assert _outputs(app, "r-kept")["ship_ok"]["by"] == "ana"


@pytest.mark.asyncio
async def test_a_kept_deny_that_failed_once_still_comes_before_a_later_approve(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, _EARLY_THEN_ASKED)
    _fail_deliveries(monkeypatch, store, "ana", workflow_module.DELIVERY_DEFERRED, 2)
    async with _started(app, "r-first") as handle:
        await _keep_early(handle, store, ("deny", "ana"), ("approve", "bo"))
        with pytest.raises(WorkflowFailureError) as failed:
            await asyncio.wait_for(handle.result(), 60)
        refused = await handle.query(RunWorkflow.refused_decisions)
    assert failed.value.cause.message == "ship_ok denied by ana"
    assert [r["by"] for r in refused] == ["bo"]


@pytest.mark.asyncio
async def test_a_kept_decision_that_keeps_failing_is_listed_and_the_run_waits_on(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, _EARLY_THEN_ASKED)
    stored = _fail_deliveries(monkeypatch, store, "ana", workflow_module.DELIVERY_DEFERRED, 99)
    async with _started(app, "r-given-up") as handle:
        await _keep_early(handle, store, ("approve", "ana"))
        for _ in range(400):
            if refused := await handle.query(RunWorkflow.refused_decisions):
                break
            await asyncio.sleep(0.05)
        assert [(r["by"], r["why"]) for r in refused] == [("ana", "kept failing")]
        await handle.signal(RunWorkflow.approve, Decision("ship_ok", by="bo", request="req-1"))
        assert (await asyncio.wait_for(handle.result(), 60)).status == "done"
    assert stored == ["bo"]


@pytest.mark.asyncio
async def test_a_kept_decision_that_is_still_early_stays_kept(tmp_path, monkeypatch) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, _EARLY_THEN_ASKED)
    stored = _fail_deliveries(monkeypatch, store, "ana", workflow_module.EARLY_DECISION, 1)
    async with _started(app, "r-still-early") as handle:
        await _keep_early(handle, store, ("approve", "ana"))
        await parked(handle, store, on="ship_ok")
        # The next attempt returns waiting on the step again, and the decision goes in.
        await handle.signal(RunWorkflow.resume)
        assert (await asyncio.wait_for(handle.result(), 60)).status == "done"
    assert stored == ["ana"]


@pytest.mark.asyncio
async def test_a_deny_that_failed_once_is_not_passed_by_an_approve_sent_after_it(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("ship_ok", approval=True),))
    _fail_deliveries(monkeypatch, store, "ana", workflow_module.DELIVERY_DEFERRED, 1)
    assert app.run("r-order").status == "waiting"
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        # Both signals are in the history before a worker polls, so one turn reads both.
        handle = await start_task(env.client, "greet", "r-order", task_queue=task_queue)
        for verb, by in (("deny", "ana"), ("approve", "bo")):
            decision = Decision("ship_ok", by=by, request="req-1")
            await handle.signal(getattr(RunWorkflow, verb), decision)
        async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
            with pytest.raises(WorkflowFailureError) as failed:
                await asyncio.wait_for(handle.result(), 60)
            history = await handle.fetch_history()
    assert failed.value.cause.message == "ship_ok denied by ana"
    await Replayer(workflows=[RunWorkflow]).replay_workflow(history)


@pytest.mark.asyncio
async def test_a_signal_that_failed_once_does_not_hold_up_one_for_another_step(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("reply", wait=True), Step("second", wait=True)))
    real, tried = worker._deliver, []

    def deliver(app, item, *rest) -> None:
        tried.append(item.name)
        if tried == ["reply"]:
            raise ApplicationError("odd", type=_DEFERRED, non_retryable=True)
        real(app, item, *rest)

    monkeypatch.setattr(worker, "_deliver", deliver)
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        handle = await start_task(env.client, "greet", "r-two", task_queue=task_queue)
        for name in ("reply", "second"):
            await handle.signal(RunWorkflow.signal, WaitSignal(name, {}))
        async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
            assert (await asyncio.wait_for(handle.result(), 60)).status == "done"
    # Neither names a request, which does not make them belong together.
    assert tried == ["reply", "second", "reply"]


_DEFERRED = workflow_module.DELIVERY_DEFERRED
_HELD = workflow_module._DENIED_BEFORE


async def _refusals(handle, count: int) -> list[tuple[str, str]]:
    """Who sent each refused decision and why, once there are ``count``."""

    for _ in range(400):
        refused = await handle.query(RunWorkflow.refused_decisions)
        if len(refused) >= count:
            break
        await asyncio.sleep(0.05)
    return [(r["by"], r["why"]) for r in refused]


async def _decide(handle, verb: str, by: str, step: str = "ship_ok") -> None:
    await handle.signal(getattr(RunWorkflow, verb), Decision(step, by=by, request="req-1"))


async def _only_a_deny_goes_in(handle, store) -> None:
    """The run waits on ``ship_ok``. A new approve is refused, and a new deny ends the run."""

    before = len(await handle.query(RunWorkflow.refused_decisions))
    await _decide(handle, "approve", "cy")
    assert (await _refusals(handle, before + 1))[before:] == [("cy", _HELD)]
    await parked(handle, store, on="ship_ok")
    await _decide(handle, "deny", "ana2")
    with pytest.raises(WorkflowFailureError) as failed:
        await asyncio.wait_for(handle.result(), 60)
    assert failed.value.cause.message == "ship_ok denied by ana2"


@pytest.mark.asyncio
async def test_a_deny_given_up_holds_back_every_approve_and_nothing_else(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    steps = (Step("ship_ok", approval=True), Step("pay_ok", approval=True), Step("go", wait=True))
    app = make_app(store, steps)
    stored = _fail_deliveries(monkeypatch, store, "ana", _DEFERRED, 99)
    assert app.run("r-both").status == "waiting"
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        # In the history before a worker polls, so all of them wait in the inbox together.
        handle = await start_task(env.client, "greet", "r-both", task_queue=task_queue)
        await _decide(handle, "deny", "ana")
        await _decide(handle, "approve", "bo")
        # Its request id is another one, so ana's deny says nothing about it.
        later = Decision("pay_ok", by="dan", request="req-2")
        await handle.signal(RunWorkflow.approve, later)
        await handle.signal(RunWorkflow.signal, WaitSignal("go", {"text": "yes"}))
        async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
            assert await _refusals(handle, 2) == [("ana", "kept failing"), ("bo", _HELD)]
            await _only_a_deny_goes_in(handle, store)
            history = await handle.fetch_history()
    assert stored == ["ana2"]
    # The signal for another step went in as sent, so another payload conflicts with it.
    with pytest.raises(SignalConflict):
        signal(str(store), "r-both", "go", {"text": "no"})
    await Replayer(workflows=[RunWorkflow]).replay_workflow(history)


@pytest.mark.asyncio
async def test_a_deny_behind_an_approve_that_is_given_up_still_goes_in(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("ship_ok", approval=True),))
    stored = _fail_deliveries(monkeypatch, store, "ana", _DEFERRED, 99)
    assert app.run("r-behind").status == "waiting"
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        handle = await start_task(env.client, "greet", "r-behind", task_queue=task_queue)
        await _decide(handle, "approve", "ana")
        await _decide(handle, "deny", "bo")
        async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
            with pytest.raises(WorkflowFailureError) as failed:
                await asyncio.wait_for(handle.result(), 60)
    assert failed.value.cause.message == "ship_ok denied by bo"
    assert stored == ["bo"]


@pytest.mark.asyncio
async def test_an_approve_sent_during_the_last_try_of_a_deny_is_held_back(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("ship_ok", approval=True),))
    stored = _fail_deliveries(monkeypatch, store, "ana", _DEFERRED, 99)
    failing, tries = worker._deliver, []
    inside, release = threading.Event(), threading.Event()

    def last_try_is_slow(app, item, *rest) -> None:
        if item.by == "ana":
            tries.append(1)
            if len(tries) == workflow_module.DEFER_LIMIT:
                inside.set()
                release.wait(20)
        failing(app, item, *rest)

    monkeypatch.setattr(worker, "_deliver", last_try_is_slow)
    async with _started(app, "r-last") as handle:
        await parked(handle, store)
        await _decide(handle, "deny", "ana")
        try:
            assert await asyncio.to_thread(inside.wait, 20)
            await _decide(handle, "approve", "bo")
        finally:
            release.set()
        assert await _refusals(handle, 2) == [("ana", "kept failing"), ("bo", _HELD)]
        await _only_a_deny_goes_in(handle, store)
    assert stored == ["ana2"]


@pytest.mark.parametrize("on", ["ship_ok", "reply"], ids=["both-kept", "one-kept-one-in-inbox"])
@pytest.mark.asyncio
async def test_a_kept_approve_is_held_back_by_a_deny_given_up_for_its_step(
    tmp_path, monkeypatch, on: str
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, _EARLY_THEN_ASKED)
    stored = _fail_deliveries(monkeypatch, store, "ana", _DEFERRED, 99, on=on)
    # On ``ship_ok`` the deny is kept first and fails there. On ``reply`` the approve is
    # already kept when the deny fails.
    sent = [("deny", "ana"), ("approve", "bo")]
    async with _started(app, "r-kept-both") as handle:
        await _keep_early(handle, store, *(sent if on == "ship_ok" else reversed(sent)))
        assert await _refusals(handle, 2) == [("ana", "kept failing"), ("bo", _HELD)]
        await _only_a_deny_goes_in(handle, store)
    assert stored == ["ana2"]


@pytest.mark.parametrize("long_history", [False, True], ids=["one-run", "continued-as-new"])
@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"step": "ship_ok", "by": "ana"}, id="no-request"),
        pytest.param({"by": "ana"}, id="no-step"),
        pytest.param({"step": "ship_ok", "by": "", "request": "req-1"}, id="no-name"),
        pytest.param({"step": "shp_ok", "by": "ana", "request": " req-1"}, id="misspelled-step"),
    ],
)
@pytest.mark.asyncio
async def test_a_deny_keel_cannot_store_still_holds_back_a_later_approve(
    tmp_path, monkeypatch, payload: dict[str, str], long_history: bool
) -> None:
    if long_history:
        # Continue as new once, right after the deny was refused.
        full = lambda self: bool(self._refused) and not self._req.refused  # noqa: E731
        monkeypatch.setattr(RunWorkflow, "_history_full", full)
    monkeypatch.setattr("keel.runtime.waits.new_request_id", lambda: "req-1")
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("ship_ok", approval=True), Step("draft")))
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        async with _unsandboxed(env, app, task_queue):
            handle = await start_task(env.client, "greet", "r-unread", task_queue=task_queue)
            latest = env.client.get_workflow_handle("r-unread")
            await parked(latest, store, on="ship_ok")
            await latest.signal("deny", payload)
            assert len(await _refusals(latest, 1)) == 1
            await _only_a_deny_goes_in(latest, store)
            await Replayer(workflows=[RunWorkflow]).replay_workflow(await latest.fetch_history())
            first = env.client.get_workflow_handle("r-unread", run_id=handle.first_execution_run_id)
            continued = (await first.describe()).status == WorkflowExecutionStatus.CONTINUED_AS_NEW
    assert continued == long_history


@pytest.mark.parametrize("asked", [True, False], ids=["after-the-ask", "before-the-ask"])
@pytest.mark.parametrize("given_up", [False, True], ids=["kept", "tried-again"])
@pytest.mark.asyncio
async def test_a_deny_with_the_name_of_a_later_step_holds_back_the_approve_of_its_request(
    tmp_path, monkeypatch, asked: bool, given_up: bool
) -> None:
    """A request belongs to one step, so the deny is of ``ship_ok`` whatever step it names."""

    store = tmp_path / "run.sqlite"
    app = make_app(store, (*_EARLY_THEN_ASKED, Step("pay_ok", approval=True)))
    on = "ship_ok" if asked else "reply"
    failures = 99 if given_up else 0
    _fail_deliveries(monkeypatch, store, "ana", _DEFERRED, failures, on=on)
    async with _started(app, "r-other-step") as handle:
        await parked(handle, store, on="reply")
        if asked:
            await handle.signal(RunWorkflow.signal, WaitSignal("reply", {}))
            await parked(handle, store, on="ship_ok")
        await _decide(handle, "deny", "ana", "pay_ok")
        await _decide(handle, "approve", "bo")
        if not asked:
            await handle.signal(RunWorkflow.signal, WaitSignal("reply", {}))
        refused = await _refusals(handle, 2 if given_up else 1)
        assert refused[-1] == ("bo", _HELD)
        await parked(handle, store, on="ship_ok")
        await _only_a_deny_goes_in(handle, store)
        await Replayer(workflows=[RunWorkflow]).replay_workflow(await handle.fetch_history())


@pytest.mark.asyncio
async def test_an_approve_sent_while_a_kept_deny_fails_once_does_not_pass_it(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, _EARLY_THEN_ASKED)
    stored = _fail_deliveries(monkeypatch, store, "ana", _DEFERRED, 1)
    failing, inside, release = worker._deliver, threading.Event(), threading.Event()

    def first_try_is_slow(app, item, *rest) -> None:
        waits = run_status(str(store), item.run_id).wait_name
        if item.by == "ana" and waits == "ship_ok" and not inside.is_set():
            inside.set()
            release.wait(20)
        failing(app, item, *rest)

    monkeypatch.setattr(worker, "_deliver", first_try_is_slow)
    async with _started(app, "r-during") as handle:
        await _keep_early(handle, store, ("deny", "ana"))
        try:
            assert await asyncio.to_thread(inside.wait, 20)
            await _decide(handle, "approve", "bo")
        finally:
            release.set()
        with pytest.raises(WorkflowFailureError) as failed:
            await asyncio.wait_for(handle.result(), 60)
    assert failed.value.cause.message == "ship_ok denied by ana"
    assert stored[0] == "ana"


@pytest.mark.parametrize("verb", ["approve", "deny"])
@pytest.mark.asyncio
async def test_a_decision_signal_with_no_payload_is_refused_and_the_run_goes_on(
    tmp_path, verb: str
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("ship_ok", approval=True),))
    async with _started(app, "r-empty") as handle:
        await parked(handle, store, on="ship_ok")
        await handle.signal(verb)
        assert [by for by, _why in await _refusals(handle, 1)] == [""]
        asked = request_of(store, "r-empty", "ship_ok")
        if verb == "deny":  # It names nothing, so it holds back every approve of the run.
            await handle.signal(RunWorkflow.approve, Decision("ship_ok", by="bo", request=asked))
            assert (await _refusals(handle, 2))[1] == ("bo", _HELD)
            approve(str(store), "r-empty", "ship_ok", by="cy", request=asked)
            await handle.signal(RunWorkflow.resume)
        else:
            await handle.signal(RunWorkflow.approve, Decision("ship_ok", by="bo", request=asked))
        assert (await asyncio.wait_for(handle.result(), 60)).status == "done"


@pytest.mark.asyncio
async def test_a_wait_signal_with_no_payload_is_dropped_and_the_run_waits_on(tmp_path) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("reply", wait=True),))
    async with _started(app, "r-no-item") as handle:
        await parked(handle, store, on="reply")
        await handle.signal("signal")
        await handle.signal(RunWorkflow.signal, WaitSignal("reply", {"text": "yes"}))
        done = await asyncio.wait_for(handle.result(), 60)
    assert done.status == "done"


@pytest.mark.asyncio
async def test_a_deny_past_the_early_ones_kept_still_holds_back_a_later_approve(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr("keel.runtime.waits.new_request_id", lambda: "req-1")
    store = tmp_path / "run.sqlite"
    app = make_app(store, (*_EARLY_THEN_ASKED, Step("later", approval=True)))
    async with _started(app, "r-full") as handle:
        await parked(handle, store, on="reply")
        for n in range(workflow_module.KEPT_LIMIT):
            await _decide(handle, "approve", f"p{n}", "later")
        await _decide(handle, "deny", "ana")
        assert await _refusals(handle, 1) == [("ana", "too many early decisions")]
        await handle.signal(RunWorkflow.signal, WaitSignal("reply", {}))
        await parked(handle, store, on="ship_ok")
        await _only_a_deny_goes_in(handle, store)


@pytest.mark.asyncio
async def test_a_deny_of_a_request_asked_again_since_does_not_hold_back_the_new_one(
    tmp_path,
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("ship_ok", approval=True),))
    async with _started(app, "r-old-ask") as handle:
        await parked(handle, store, on="ship_ok")
        await handle.signal(RunWorkflow.deny, Decision("ship_ok", by="ana", request="gone"))
        assert "StaleApproval" in (await _refusals(handle, 1))[0][1]
        asked = request_of(store, "r-old-ask", "ship_ok")
        await handle.signal(RunWorkflow.approve, Decision("ship_ok", by="bo", request=asked))
        assert (await asyncio.wait_for(handle.result(), 60)).status == "done"


@pytest.mark.parametrize(
    ("recorded", "refused"),
    [
        pytest.param("kept_deferred", [("ana", "not delivered")], id="kept-deferred"),
        pytest.param("kept_early", [("ana", "not delivered")], id="kept-early"),
        # Keel 0.4 let bo's approve pass ana's deny, and a replay must not say otherwise.
        pytest.param("inbox_order", [("ana", "ApprovalRefused")], id="inbox-order"),
        # Keel 0.4 stored the approve that arrived during the deny's last try.
        pytest.param("given_up", [("ana", "kept failing")], id="given-up"),
    ],
)
@pytest.mark.asyncio
async def test_a_history_keel_0_4_wrote_replays_and_lists_the_decision_it_lost(
    monkeypatch, recorded: str, refused: list[tuple[str, str]]
) -> None:
    """The files are histories the 0.4.0 workflow wrote on the test server, with the worker's
    identity and the stack traces taken out."""

    path = Path(__file__).parents[1] / "data" / f"temporal_0_4_{recorded}.json"
    history = WorkflowHistory.from_json("r-old", path.read_text(encoding="utf-8"))
    real, seen = RunWorkflow._refuse, []

    def refuse(self, item, why: str) -> None:
        seen.append((item.by, why.split(":")[0]))
        real(self, item, why)

    monkeypatch.setattr(RunWorkflow, "_refuse", refuse)
    replayer = Replayer(workflows=[RunWorkflow], workflow_runner=UnsandboxedWorkflowRunner())
    await replayer.replay_workflow(history)
    assert seen == refused


_THREE = tuple(Step(name, approval=True) for name in ("ship_ok", "pay_ok", "last_ok"))


async def _over_an_upgrade(env, app, store, monkeypatch, before, after, *, lost=0) -> Any:
    """Send ``before`` to a worker that decides as Keel 0.4 did, until the run waits on
    ``pay_ok`` and that worker has refused ``lost`` decisions. Then stop it, send ``after`` and
    start a worker of this Keel, which replays."""

    asked = iter(f"req-{n}" for n in range(1, 9))
    monkeypatch.setattr("keel.runtime.waits.new_request_id", lambda: next(asked))
    assert app.run("r-open").status == "waiting"
    task_queue = queue()
    handle = await start_task(env.client, "greet", "r-open", task_queue=task_queue)
    for verb, decision in before:
        await handle.signal(verb, decision)
    with monkeypatch.context() as earlier:
        # Every question is answered as in a history with no marker, and none is written.
        earlier.setattr(RunWorkflow, "_as_now", lambda self: False)
        # With no cache the server does not go on asking this worker once it is gone.
        async with _unsandboxed(env, app, task_queue, max_cached_workflows=0):
            await parked(handle, store, on="pay_ok")
            await _refusals(handle, lost)
    for verb, decision in after:
        await handle.signal(verb, decision)
    return handle, _unsandboxed(env, app, task_queue)


def _named(step: str, by: str, request: str) -> dict[str, str]:
    return {"step": step, "by": by, "request": request}


@pytest.mark.asyncio
async def test_an_open_workflow_in_which_an_approve_passed_a_deny_holds_the_next_one(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, _THREE)
    before = [
        ("deny", {"step": "ship_ok", "by": "ana"}),
        ("approve", _named("ship_ok", "bo", "req-1")),
    ]
    after = [
        ("deny", {"step": "pay_ok", "by": "dee"}),
        ("approve", _named("pay_ok", "eve", "req-2")),
    ]
    async with await WorkflowEnvironment.start_time_skipping() as env:
        handle, new = await _over_an_upgrade(env, app, store, monkeypatch, before, after)
        async with new:
            assert (await _refusals(handle, 3))[2] == ("eve", _HELD)
            assert run_status(str(store), "r-open").wait_name == "pay_ok"
            await Replayer(workflows=[RunWorkflow]).replay_workflow(await handle.fetch_history())


@pytest.mark.asyncio
async def test_an_open_workflow_in_which_an_approve_passed_a_try_keeps_the_next_order(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, _THREE)
    _fail_deliveries(monkeypatch, store, "ana", _DEFERRED, 1)
    stored = _fail_deliveries(monkeypatch, store, "dee", _DEFERRED, 1, on="pay_ok")
    before = [(v, _named("ship_ok", by, "req-1")) for v, by in (("deny", "ana"), ("approve", "bo"))]
    after = [(v, _named("pay_ok", by, "req-2")) for v, by in (("deny", "dee"), ("approve", "eve"))]
    async with await WorkflowEnvironment.start_time_skipping() as env:
        handle, new = await _over_an_upgrade(env, app, store, monkeypatch, before, after)
        assert stored == ["bo"]
        async with new:
            with pytest.raises(WorkflowFailureError) as failed:
                await asyncio.wait_for(handle.result(), 60)
            await Replayer(workflows=[RunWorkflow]).replay_workflow(await handle.fetch_history())
    assert failed.value.cause.message == "pay_ok denied by dee"


@pytest.mark.asyncio
async def test_an_open_workflow_that_lost_a_kept_decision_does_not_lose_the_next_one(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, _THREE)
    _fail_deliveries(monkeypatch, store, "ana", _DEFERRED, 1, on="pay_ok")
    stored = _fail_deliveries(monkeypatch, store, "dee", _DEFERRED, 1, on="last_ok")
    before = [
        ("approve", _named("pay_ok", "ana", "req-2")),
        ("approve", _named("last_ok", "dee", "req-3")),
        ("approve", _named("ship_ok", "bo", "req-1")),
    ]
    after = [("approve", _named("pay_ok", "eve", "req-2"))]
    async with await WorkflowEnvironment.start_time_skipping() as env:
        handle, new = await _over_an_upgrade(env, app, store, monkeypatch, before, after, lost=1)
        async with new:
            assert (await asyncio.wait_for(handle.result(), 60)).status == "done"
            assert await _refusals(handle, 1) == [("ana", "not delivered")]
            await Replayer(workflows=[RunWorkflow]).replay_workflow(await handle.fetch_history())
    assert stored == ["bo", "eve", "dee"]


@pytest.mark.asyncio
async def test_a_refused_deny_leaves_a_marker_that_an_earlier_keel_cannot_replay(
    tmp_path, monkeypatch
) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("ship_ok", approval=True),))
    async with _started(app, "r-marked") as handle:
        await parked(handle, store, on="ship_ok")
        await handle.signal("deny", {"step": "ship_ok", "by": "ana"})
        assert len(await _refusals(handle, 1)) == 1
        history = await handle.fetch_history()
    await Replayer(workflows=[RunWorkflow]).replay_workflow(history)
    monkeypatch.setattr(RunWorkflow, "_as_now", lambda self: False)
    replayer = Replayer(workflows=[RunWorkflow], workflow_runner=UnsandboxedWorkflowRunner())
    with pytest.raises(NondeterminismError):
        await replayer.replay_workflow(history)


@pytest.mark.asyncio
async def test_a_refused_deny_marks_the_workflow_that_continues_as_new_too(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(workflow_module, "HISTORY_BYTES", 1_000)
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("ship_ok", approval=True),))
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        handle = await start_task(env.client, "greet", "r-carried", task_queue=task_queue)
        await handle.signal("deny", {"step": "ship_ok", "by": "ana"})
        async with _unsandboxed(env, app, task_queue):
            await parked(handle, store, on="ship_ok")
            latest = env.client.get_workflow_handle("r-carried")
            assert (await latest.describe()).run_id != handle.first_execution_run_id
            assert len(await _refusals(latest, 1)) == 1
            history = await latest.fetch_history()
    replayer = Replayer(workflows=[RunWorkflow], workflow_runner=UnsandboxedWorkflowRunner())
    await replayer.replay_workflow(history)
    monkeypatch.setattr(RunWorkflow, "_as_now", lambda self: False)
    with pytest.raises(NondeterminismError):
        await replayer.replay_workflow(history)


def _watch(monkeypatch: pytest.MonkeyPatch, pool: ThreadPoolExecutor, now: list[float]) -> Any:
    """A lease watch on the clock ``now``: a grace of 35 seconds and a look every 10."""

    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return worker._LeaseWatch(pool, SimpleNamespace(lease_seconds=30), "run")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_lease_is_lost_only_once_looks_have_read_it_lost_for_the_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now, held = [0.0], [True]
    monkeypatch.setattr(worker, "_held_now", lambda app, run_id: held[0])
    with ThreadPoolExecutor(1) as pool:
        watch = _watch(monkeypatch, pool, now)

        async def looks(later: float) -> bool:
            now[0] += later
            assert watch.live(), "it answered before it looked"
            await asyncio.wait({watch._look})
            return watch.live()

        assert await looks(10)
        # The whole process stood still for an hour (a laptop asleep, a machine with no time for
        # it). The last look read a lease, and nothing has read otherwise since.
        assert await looks(3600)
        # It stood still again and its lease ran out; the step's own thread then renews it.
        held[0] = False
        assert await looks(3600)
        held[0] = True
        assert await looks(10)
        # Lost for good: the grace runs from the first look that read no lease.
        held[0] = False
        assert [await looks(10) for _ in range(5)] == [True, True, True, True, False]


@pytest.mark.parametrize("queued", [True, False], ids=["look-still-queued", "look-still-reading"])
@pytest.mark.asyncio
async def test_a_lease_look_with_no_answer_yet_does_not_fail_the_attempt(
    monkeypatch: pytest.MonkeyPatch, queued: bool
) -> None:
    now, answer, reading = [0.0], threading.Event(), threading.Event()

    def held_now(app: object, run_id: str) -> bool:
        reading.set()
        answer.wait(30)
        return False

    monkeypatch.setattr(worker, "_held_now", held_now)
    with ThreadPoolExecutor(1) as pool:
        if queued:
            pool.submit(answer.wait, 30)
        try:
            watch = _watch(monkeypatch, pool, now)
            for _ in range(20):
                now[0] += 10
                assert watch.live()
                if not queued:
                    assert reading.wait(30)
            assert reading.is_set() is not queued
            # Minutes with no answer, awake, are the store's or the worker's fault.
            assert [watch.live() for now[0] in range(210, 331, 10)] == [True] * 11 + [False] * 2
            assert watch.lost_why == "the store did not answer a look at its lease for 300 s"
        finally:
            answer.set()


@pytest.mark.asyncio
async def test_a_look_with_no_answer_does_not_count_the_time_the_process_stood_still(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "400")
    now, answer = [0.0], threading.Event()

    def held_now(app: object, run_id: str) -> bool:
        answer.wait(30)
        return True

    monkeypatch.setattr(worker, "_held_now", held_now)
    with ThreadPoolExecutor(1) as pool:
        try:
            watch = _watch(monkeypatch, pool, now)
            # Asleep for an hour at a time, and awake for one heartbeat between.
            for _ in range(20):
                now[0] += 3600
                assert watch.live()
            # A look waits for a store that is away as long as it is told to, and is given
            # twice that.
            for _ in range(60):
                now[0] += 10
                assert watch.live()
            answer.set()
            await asyncio.wait({watch._look})
            assert watch.live()
        finally:
            answer.set()


@pytest.mark.asyncio
async def test_a_refused_decision_is_still_listed_after_continue_as_new(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(workflow_module, "HISTORY_BYTES", 1_000)
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("reply", wait=True), Step("ship_ok", approval=True)))
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        handle = await start_task(env.client, "greet", "r-carry", task_queue=task_queue)
        # An older client's payload, in the history before the first attempt: no request,
        # so the workflow refuses it on its first turn.
        await handle.signal("approve", {"step": "ship_ok", "by": "ana"})
        async with _unsandboxed(env, app, task_queue):
            await parked(handle, store, on="reply")
            first = env.client.get_workflow_handle("r-carry", run_id=handle.first_execution_run_id)
            latest = env.client.get_workflow_handle("r-carry")
            # The refusal and its delivery fill the history, so the workflow goes on as a new
            # run before it waits.
            for _ in range(400):
                if (await first.describe()).status == WorkflowExecutionStatus.CONTINUED_AS_NEW:
                    break
                await asyncio.sleep(0.05)
            else:
                raise AssertionError("continue-as-new did not happen")
            refused = await latest.query(RunWorkflow.refused_decisions)
            assert [(r["kind"], r["step"], r["by"], r["request"]) for r in refused] == [
                ("approve", "ship_ok", "ana", None)
            ]
            await latest.signal(RunWorkflow.signal, WaitSignal("reply", {"text": "yes"}))
            await parked(handle, store, on="ship_ok")
            assert len(await latest.query(RunWorkflow.refused_decisions)) == 1
            asked = request_of(store, "r-carry", "ship_ok")
            await latest.signal(RunWorkflow.approve, Decision("ship_ok", by="ana", request=asked))
            assert (await handle.result()).status == "done"


def test_the_request_keeps_only_the_latest_refusals() -> None:
    many = [
        {"kind": "approve", "step": f"s{n}", "by": "", "request": None, "why": "x"}
        for n in range(80)
    ]
    workflow = RunWorkflow(RunRequest(task="greet", run_id="r", refused=many))
    assert workflow.refused_decisions() == many[-REFUSED_KEPT:]
    # A deny is never forgotten, since it holds back an approve. Sent again, it is listed once.
    denies = [{**many[0], "kind": "deny", "by": by} for by in ("ana", "ana", "bo")]
    workflow = RunWorkflow(RunRequest(task="greet", run_id="r", refused=[*denies, *many]))
    workflow._refuse(Delivery("greet", "r", "approve", "s0"), "y")
    assert workflow.refused_decisions()[0] == denies[-1]
    assert len(workflow.refused_decisions()) == REFUSED_KEPT + 1
    assert workflow._denied(Delivery("greet", "r", "approve", "s0", request="any"))
    assert not workflow._denied(Delivery("greet", "r", "approve", "s1", request="any"))


def test_every_old_deny_of_a_step_is_remembered_with_its_own_request() -> None:
    row = {"kind": "deny", "step": "s", "by": "ana", "why": "x"}
    denies = [{**row, "request": f"req-{n}"} for n in range(REFUSED_KEPT + 3)]
    workflow = RunWorkflow(RunRequest(task="greet", run_id="r", refused=denies))
    for n in range(REFUSED_KEPT + 3):
        # A request with a space around it is the same one to the store too.
        assert workflow._denied(Delivery("greet", "r", "approve", "s", request=f" req-{n} "))
    assert not workflow._denied(Delivery("greet", "r", "approve", "s", request="req-x"))


_SPACED = "a" * 299 + " b"


@pytest.mark.parametrize(
    ("step", "deny"),
    [
        pytest.param(_SPACED, {"name": _SPACED}, id="a-space-at-the-cut"),
        pytest.param("ship_ok", {"name": "x", "request": " " * 296 + "req-1"}, id="request"),
        pytest.param("ship_ok", {"name": " " * 296 + "ship_ok"}, id="step"),
    ],
)
def test_spaces_around_the_cut_do_not_let_an_approve_pass_a_deny(
    step: str, deny: dict[str, str]
) -> None:
    workflow = RunWorkflow(RunRequest(task="greet", run_id="r"))
    workflow._marked = True
    workflow._refuse(Delivery("greet", "r", "deny", **deny), "x")
    assert workflow._denied(Delivery("greet", "r", "approve", step, request="req-1"))
    # As it is after it was carried to a new workflow.
    carried = RunWorkflow(
        RunRequest(task="greet", run_id="r", refused=workflow.refused_decisions())
    )
    assert carried._denied(Delivery("greet", "r", "approve", step, request="req-1"))


@pytest.mark.parametrize("named", ["step", "request"])
def test_a_deny_with_a_text_past_the_cut_holds_back_its_approve(named: str) -> None:
    long = "n" * 310
    workflow = RunWorkflow(RunRequest(task="greet", run_id="r"))
    workflow._marked = True
    deny = {"name": long} if named == "step" else {"name": "x", "request": long}
    workflow._refuse(Delivery("greet", "r", "deny", **deny), "x")
    step, request = (long, "req-1") if named == "step" else ("ship_ok", long)
    assert workflow._denied(Delivery("greet", "r", "approve", step, request=request))


def test_a_kept_deny_holds_back_only_an_approve_of_its_own_request() -> None:
    kept = [Delivery("greet", "r", "deny", "later_ok", by="ana", request="req-2")]
    workflow = RunWorkflow(RunRequest(task="greet", run_id="r", kept=kept))
    assert workflow._denied(Delivery("greet", "r", "approve", "ship_ok", request="req-2"))
    assert not workflow._denied(Delivery("greet", "r", "approve", "ship_ok", request="req-1"))


@pytest.mark.parametrize(
    ("step", "request_id", "together"),
    [("ship_ok", "req-9", True), ("x", "req-1", True), ("x", "req-9", False), ("x", None, False)],
)
def test_two_decisions_keep_their_order_when_the_step_or_the_request_is_the_same(
    step: str, request_id: str | None, together: bool
) -> None:
    one = Delivery("greet", "r", "deny", "ship_ok", request="req-1" if request_id else None)
    other = Delivery("greet", "r", "approve", step, request=request_id)
    assert workflow_module._go_together(one, other) is together


def test_a_refused_decision_keeps_a_bounded_length_of_each_text() -> None:
    workflow, long = RunWorkflow(RunRequest(task="greet", run_id="r")), "n" * 60_000
    workflow._refuse(Delivery("greet", "r", "approve", long, by=long, request=long), long)
    [kept] = workflow.refused_decisions()
    assert {name: len(text) for name, text in kept.items() if name != "kind"} == dict.fromkeys(
        ("step", "by", "request", "why"), workflow_module.REFUSED_TEXT
    )


def _keel_errors() -> dict[str, type[Exception]]:
    """Every exception class a keel module defines, by class name."""

    found: dict[str, type[Exception]] = {}
    for info in pkgutil.walk_packages(keel.__path__, "keel."):
        try:
            module = importlib.import_module(info.name)
        except MissingExtra:
            continue  # an agent SDK adapter whose SDK is not installed here
        except ModuleNotFoundError as missing:
            # The otel module or the dashboard without their extras: neither defines an error.
            if (missing.name or "").split(".")[0] not in ("opentelemetry", "jinja2"):
                raise
            continue
        for name, value in vars(module).items():
            if (
                inspect.isclass(value)
                and issubclass(value, Exception)
                and value.__module__ == info.name
            ):
                found[name] = value
    return found


def test_only_the_errors_another_worker_or_attempt_can_clear_are_retried() -> None:
    # A KeelError is not retried unless its class says ``retryable = True``.
    retried = {
        name
        for name, cls in _keel_errors().items()
        if issubclass(cls, KeelError) and cls is not CallError and cls.retryable
    }
    # A store that stayed away is retried too: the next attempt asks the tool's reconcile first.
    assert retried == {
        "LeaseHeld",
        "StepHeld",
        "Fenced",
        "HoldLost",
        "StaleToken",
        "NotSent",
        "StoreUnavailable",
        "SqliteUnavailable",
        "SqliteRefused",
        "PgUnavailable",
        "PgLockBusy",
        "WriteLost",
        "PgWriteLost",
        "PgNotCommitted",
        "PgOutcomeUnknown",
    }

    class OverBudget(BudgetExceeded):
        pass

    # A subclass inherits its parent's decision, and a provider error decides by its kind.
    assert not OverBudget("too much").retryable
    assert CallError("slow down", kind="rate_limit").retryable
    assert not CallError("bad key", kind="auth").retryable


@pytest.mark.asyncio
async def test_an_error_another_attempt_would_meet_again_runs_the_step_once(tmp_path) -> None:
    ran: dict[str, int] = {}

    def counted(name: str, fn):
        def call():
            ran[name] = ran.get(name, 0) + 1
            return fn()

        return Tool("t", call)

    def broken() -> dict:
        raise KeyError("always")

    cases = {
        "unstorable": (Step("t", tool="t", system="crm"), lambda: {1, 2}),
        "no-verdict": (Step("t", tool="t", system="crm", access="read", check=True), lambda: 42),
        "own-error": (Step("t", tool="t", system="crm", access="read"), broken),
    }
    seen: dict[str, tuple[str, int, int]] = {}
    async with await WorkflowEnvironment.start_time_skipping() as env:
        for name, (step, fn) in cases.items():
            app = make_app(tmp_path / f"{name}.sqlite", (step,), tools=(counted(name, fn),))
            task_queue = queue()
            async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
                handle = await start_task(
                    env.client, "greet", f"r-{name}", task_queue=task_queue, max_attempts=3
                )
                seen[name] = (await outcome_of(handle), await attempts_of(handle), ran[name])
    assert seen == {
        "unstorable": ("ToolResultError", 1, 1),
        "no-verdict": ("CheckVerdictError", 1, 1),
        "own-error": ("KeyError", 3, 3),
    }
    assert run_status(str(tmp_path / "unstorable.sqlite"), "r-unstorable").status == "failed"


def test_the_attempt_refuses_a_new_run_named_dot_dot_once_and_starts_a_stored_one(
    tmp_path,
) -> None:
    app = make_app(tmp_path / "run.sqlite", (Step("draft"),))
    with pytest.raises(ApplicationError) as refused:
        worker._attempt(app, "..", None)
    assert (refused.value.type, refused.value.non_retryable) == ("InvalidRunId", True)
    assert not (tmp_path / "run.sqlite").exists()
    # A run stored under the name before the rule still starts.
    with patch("keel.runtime.control.DOT_IDS", ()):
        assert app.run("..").status == "done"
    assert worker._attempt(app, "..", None).status == "done"


@pytest.mark.parametrize("run_id", ["keel|pruned", "a:b"])
@pytest.mark.asyncio
async def test_a_bad_run_id_is_refused_by_start_task_the_attempt_and_the_workflow(
    tmp_path, run_id: str
) -> None:
    app = make_app(tmp_path / "run.sqlite", (Step("draft"),))
    with pytest.raises(ApplicationError) as refused:
        worker._attempt(app, run_id, None)
    assert (refused.value.type, refused.value.non_retryable) == ("InvalidRunId", True)
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
            with pytest.raises(ValueError, match="run id"):
                await start_task(env.client, "greet", run_id, task_queue=task_queue)
            # A workflow started without start_task, as another client would, fails on its
            # first try.
            handle = await env.client.start_workflow(
                RunWorkflow.run,
                RunRequest("greet", run_id, 10, None),
                id=f"bad-{uuid.uuid4().hex[:8]}",
                task_queue=task_queue,
            )
            with pytest.raises(WorkflowFailureError):
                await handle.result()
            assert await attempts_of(handle) == 1


@pytest.fixture
def fast_heartbeats(monkeypatch):
    monkeypatch.setattr(worker, "HEARTBEAT_EVERY", 0.2)
    monkeypatch.setattr(worker, "STOP_MARGIN", 5.0, raising=False)
    monkeypatch.setenv("KEEL_DRAIN_SECONDS", "5")


@pytest.mark.usefixtures("fast_heartbeats")
@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["terminate", "time-out", "cancel"])
async def test_stopping_the_workflow_mid_step_stops_the_run_before_its_next_step(
    tmp_path, how: str
) -> None:
    store, slow, model = tmp_path / "run.sqlite", _Slow(), Model()
    app = _slow_app(store, slow, model, drafts=("d1", "d2", "d3"))

    def marked() -> bool:
        return run_status(str(store), "r-stop").cancelled

    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
            if how == "time-out":
                handle = await env.client.start_workflow(
                    RunWorkflow.run,
                    RunRequest("greet", "r-stop"),
                    id="r-stop",
                    task_queue=task_queue,
                    execution_timeout=timedelta(seconds=2),
                )
            else:
                handle = await start_task(env.client, "greet", "r-stop", task_queue=task_queue)
            await until(slow.inside.is_set, what="the tool step starting")
            try:
                if how == "terminate":
                    await handle.terminate(reason="operator stop")
                    # The attempt hears of it from a heartbeat, within about a second here.
                    await until(marked, seconds=15, what="the cancel mark")
                elif how == "time-out":
                    await until(marked, seconds=20, what="the cancel mark")
                else:
                    # The attempt gives the activity back while its thread is still in the step.
                    await handle.cancel()
                    with pytest.raises(WorkflowFailureError) as failed:
                        await asyncio.wait_for(handle.result(), 30)
                    assert isinstance(failed.value.cause, CancelledError)
            finally:
                slow.release.set()
    # The worker has shut down, so the attempt's thread has ended.
    status = run_status(str(store), "r-stop")
    assert (status.status, status.cancelled) == ("cancelled", True)
    assert (model.calls, status.charged_usd, slow.calls) == (0, 0, 1)


@pytest.mark.usefixtures("fast_heartbeats")
@pytest.mark.asyncio
@pytest.mark.parametrize("drain", [False, True], ids=["shutdown", "drain"])
async def test_a_worker_shutdown_or_drain_hands_the_run_on_with_no_cancel_mark(
    tmp_path, monkeypatch, drain: bool
) -> None:
    # No sticky queue: the time-skipping server never hands a workflow task from the first
    # worker's sticky queue to the second worker. A real server does after a few seconds.
    monkeypatch.setattr(worker, "Worker", functools.partial(Worker, max_cached_workflows=0))
    store, slow, model = tmp_path / "run.sqlite", _Slow(), Model()
    app = _slow_app(store, slow, model, drafts=("d1", "d2", "d3"))
    try:
        async with await WorkflowEnvironment.start_time_skipping() as env:
            task_queue = queue()
            first = build_worker(env.client, {"greet": app}, task_queue=task_queue)
            running = asyncio.ensure_future(first.run())
            handle = await start_task(env.client, "greet", "r-hand", task_queue=task_queue)
            await until(slow.inside.is_set, what="the tool step starting")
            if drain:
                # What ``keel temporal worker`` does on SIGTERM: drain, then shut down.
                request_drain()
            stopping = asyncio.ensure_future(first.shutdown())
            await asyncio.sleep(0.5)
            slow.release.set()
            await stopping
            await running
            # The thread stopped after the step it was in. Nothing says the run was cancelled.
            status = run_status(str(store), "r-hand")
            assert (status.status, status.cancelled) == ("interrupted", False)
            assert model.calls == 0
            if drain:
                await handle.terminate()
            else:
                async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
                    outcome = await asyncio.wait_for(handle.result(), 30)
                assert (outcome.status, outcome.replayed) == ("done", ["send"])
                assert (slow.calls, model.calls) == (1, 3)
    finally:
        clear_drain()


def _attempt_alone(app: App, run_id: str, status: WorkflowExecutionStatus | None):
    """An attempt on a test activity environment whose workflow reads ``status``.

    ``None`` stands for a server that cannot be reached.
    """

    async def describe() -> SimpleNamespace:
        if status is None:
            raise ConnectionError("the server is away")
        return SimpleNamespace(status=status)

    client = SimpleNamespace(
        get_workflow_handle=lambda workflow_id, run_id=None: SimpleNamespace(describe=describe)
    )
    env = ActivityEnvironment(client=client)  # type: ignore[arg-type]
    attempt = env.run(Activities({"greet": app}).attempt, RunRequest("greet", run_id))
    return env, asyncio.ensure_future(attempt)


@pytest.mark.usefixtures("fast_heartbeats")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("details", "workflow", "marked"),
    [
        # Terminated or timed out: nothing will run the run again.
        ({"not_found": True}, WorkflowExecutionStatus.TERMINATED, True),
        ({"not_found": True}, WorkflowExecutionStatus.TIMED_OUT, True),
        # Temporal gave this attempt up and is trying again: the run goes on.
        ({"not_found": True}, WorkflowExecutionStatus.RUNNING, False),
        # The server cannot say: stop the thread, but do not cancel for good.
        ({"not_found": True}, None, False),
        ({"cancel_requested": True}, WorkflowExecutionStatus.RUNNING, True),
        ({"timed_out": True}, WorkflowExecutionStatus.RUNNING, False),
        ({"worker_shutdown": True}, WorkflowExecutionStatus.RUNNING, False),
    ],
)
async def test_why_the_activity_was_cancelled_decides_whether_the_run_is_cancelled(
    tmp_path, details: dict, workflow: WorkflowExecutionStatus | None, marked: bool
) -> None:
    store, slow, model = tmp_path / "run.sqlite", _Slow(), Model()
    env, attempt = _attempt_alone(
        _slow_app(store, slow, model, drafts=("d1", "d2", "d3")), "r-why", workflow
    )
    await until(slow.inside.is_set, what="the tool step starting")
    env.cancel(ActivityCancellationDetails(**details))
    await asyncio.sleep(0.3)
    assert not attempt.done(), "the activity returned while its step was still running"
    slow.release.set()
    if details.get("worker_shutdown"):
        # A shutdown reports how the attempt ended, so the workflow runs another at once.
        assert (await attempt).status == "interrupted"
    else:
        with pytest.raises(asyncio.CancelledError):
            await attempt
    status = run_status(str(store), "r-why")
    assert status.cancelled is marked
    assert status.status == ("cancelled" if marked else "interrupted")
    # In every case the thread stopped at the step boundary: no model step ran.
    assert model.calls == 0


@pytest.mark.usefixtures("fast_heartbeats")
@pytest.mark.asyncio
async def test_a_step_that_outlives_the_wait_gives_the_activity_back(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("KEEL_DRAIN_SECONDS", "0")
    monkeypatch.setattr(worker, "STOP_MARGIN", 0.5)
    store, slow, model = tmp_path / "run.sqlite", _Slow(), Model()
    app = _slow_app(store, slow, model, drafts=("d1", "d2", "d3"))
    env, attempt = _attempt_alone(app, "r-long", WorkflowExecutionStatus.TERMINATED)
    await until(slow.inside.is_set, what="the tool step starting")
    env.cancel(ActivityCancellationDetails(not_found=True))
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(attempt, 5)
    assert run_status(str(store), "r-long").cancelled
    slow.release.set()
    await until(lambda: run_status(str(store), "r-long").status == "cancelled")
    await asyncio.sleep(0.3)
    assert model.calls == 0


@pytest.mark.asyncio
async def test_the_sandbox_gets_the_workers_keel_and_its_own_copy_of_the_workflow() -> None:
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

    runner = getattr(worker, "workflow_runner", SandboxedWorkflowRunner)()
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        async with Worker(
            env.client, task_queue=task_queue, workflows=[Probe], workflow_runner=runner
        ):
            seen = await env.client.execute_workflow(Probe.run, id=queue(), task_queue=task_queue)
    assert "keel.runtime.run" in seen and "keel.temporal.worker" in seen
    copied = {name for name, ident in seen.items() if ident != id(sys.modules[name])}
    # The packages are namespaces the sandbox has to build itself; nothing else is run again.
    assert copied == {"keel", "keel.temporal", "keel.temporal.workflow"}


def test_build_worker_uses_that_sandbox(tmp_path, monkeypatch) -> None:
    made = {}
    monkeypatch.setattr(worker, "Worker", lambda client, **options: made.update(options))
    build_worker(object(), {"greet": make_app(tmp_path / "run.sqlite", (Step("draft"),))})  # type: ignore[arg-type]
    passed = made["workflow_runner"].restrictions.passthrough_modules
    assert {"keel.runtime", "keel.api", "keel._cli", "keel.temporal.worker"} <= passed
    assert not {"keel", "keel.temporal", "keel.temporal.workflow"} & passed


@pytest.mark.asyncio
async def test_an_attempt_whose_run_holds_no_lease_stops_heartbeating_and_fails(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(worker, "HEARTBEAT_EVERY", 0.1)
    monkeypatch.setattr(worker, "LEASE_MARGIN", 0.2)
    store, slow, model = tmp_path / "run.sqlite", _Slow(), Model()
    app = _slow_app(store, slow, model, lease_seconds=0.3)
    lost, held_now = threading.Event(), worker._held_now
    monkeypatch.setattr(
        worker, "_held_now", lambda app, run_id: not lost.is_set() and held_now(app, run_id)
    )
    beats: list[float] = []
    env = ActivityEnvironment()
    env.on_heartbeat = lambda *details: beats.append(asyncio.get_running_loop().time())
    attempt = asyncio.ensure_future(
        env.run(Activities({"greet": app}).attempt, RunRequest("greet", "r-lost"))
    )
    await until(slow.inside.is_set, what="the tool step starting")
    # While the step renews its lease, the attempt heartbeats for longer than the grace.
    await until(lambda: len(beats) >= 5 and beats[-1] - beats[0] > 1.0, what="its heartbeats")
    assert not attempt.done()
    lost.set()
    with pytest.raises(ApplicationError) as failed:
        await asyncio.wait_for(attempt, 10)
    assert (failed.value.type, failed.value.non_retryable) == ("LeaseLost", False)
    count = len(beats)
    await asyncio.sleep(0.4)
    assert len(beats) == count
    # The thread was told to stop: it ends after the step it is in.
    slow.release.set()
    await until(lambda: run_status(str(store), "r-lost").status == "interrupted")
    assert model.calls == 0


@pytest.mark.parametrize("look_hangs", [False, True], ids=["looks", "look-hangs"])
@pytest.mark.parametrize("still_running", [False, True], ids=["other-done", "other-running"])
@pytest.mark.asyncio
async def test_a_stopped_worker_whose_run_was_taken_over_is_fenced_where_it_writes(
    tmp_path: Path, backend: str, look_hangs: bool, still_running: bool
) -> None:
    """The lease watch cannot be what protects the store: while the other worker runs, the run
    has a live lease, and a look may not answer. The write itself is refused."""

    store, run_id = store_case(tmp_path, backend, "taken")
    inside, let_go, sent = threading.Event(), threading.Event(), []

    def reply(step: Step) -> str:
        inside.set()
        assert let_go.wait(60)
        return "from the second worker"

    if not still_running:
        let_go.set()
    first = multiprocessing.get_context("spawn").Process(
        target=attempt_in_a_process, args=(store, run_id, str(tmp_path), look_hangs)
    )
    first.start()
    with ThreadPoolExecutor(1) as pool:
        try:
            await until((tmp_path / "entered").exists, what="the first worker's model call")
            assert first.pid is not None
            os.kill(first.pid, signals.SIGSTOP)
            other = taken_app(store, reply, lambda: sent.append(1) or True)
            await until(lambda: not worker._leased(other, run_id), what="its lease's end")
            second = pool.submit(other.run, run_id)
            await until(inside.is_set, what="the second worker's model call")
            if not still_running:
                await until(second.done, what="the second worker's end")
            (tmp_path / "go").write_text("1")
            os.kill(first.pid, signals.SIGCONT)
            await until((tmp_path / "outcome").exists, what="the first worker's end")
            assert (tmp_path / "outcome").read_text() == "Fenced"
        finally:
            let_go.set()
            if first.is_alive():
                first.kill()
            first.join(10)
        result = second.result(30)
    # One result, the second worker's, and the first went on to no other step.
    assert result.status == "done"
    assert result.outputs["draft"] == {"text": "from the second worker"}
    assert (len(sent), (tmp_path / "sent").exists()) == (1, False)
    # Both model calls were made, so both are billed, the first one on a row of its own.
    status = run_status(store, run_id)
    assert (status.reserved, status.late_billed, status.late_billed_usd) == (0, 1, 0.01)


@pytest.mark.asyncio
async def test_a_step_longer_than_its_lease_is_not_taken_for_lost(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(worker, "HEARTBEAT_EVERY", 0.1)
    monkeypatch.setattr(worker, "LEASE_MARGIN", 0.5)
    slow = _Slow()
    app = _slow_app(tmp_path / "run.sqlite", slow, lease_seconds=0.5)
    async with _started(app, "r-long-step") as handle:
        await until(slow.inside.is_set, what="the tool step starting")
        await asyncio.sleep(3.0)  # three times the lease plus its margin
        slow.release.set()
        outcome = await asyncio.wait_for(handle.result(), 30)
        tries = await attempts_of(handle)
    assert (outcome.status, tries) == ("done", 1)
