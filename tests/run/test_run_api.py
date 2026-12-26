"""keel.run and keel.aio.run: inputs, results, stores, run ids and status words."""

import asyncio
import dataclasses
import importlib
import importlib.util
import io
import json
import multiprocessing
import os
import pkgutil
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
import types
import uuid
import warnings
from contextlib import nullcontext, redirect_stdout
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from signal import SIGCONT, SIGKILL
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from tests.fake_systems import FakeHR, FakeTickets
from tests.left_by_0_1 import outcome_alone, store_reply
from tests.race import Worker
from tests.run_cases import _REFUSED, _expire_lease, _fence_owner, _priced, _process_spend
from tests.serve_support import _call, _get, _post, _start
from tests.support import (
    empty_store,
    expire_spend,
    request_of,
    stop_between_writes,
    store_case,
    wait_until,
    without_hash,
)

import keel
import keel.testing
import keel.wrappers.middleware as middleware
from keel import (
    App,
    BudgetExceeded,
    CancelRefused,
    FakeLLM,
    FakeMessages,
    KeelError,
    LeaseHeld,
    PermissionDenied,
    Policy,
    RunResult,
    ScriptedTurn,
    Step,
    Ticked,
    Tool,
    ToolCall,
    UnknownRun,
    Waiting,
    approve,
    async_run,
    cancel_run,
    deny,
    due_waits,
    durable_tool,
    label,
    labels,
    list_runs,
    render_report,
    replay,
    retry_from,
    run,
    run_report,
    run_status,
    signal,
    tick,
    wait_for,
    wrap,
    wrap_messages,
    wrap_model,
    wrap_openai,
)
from keel._aio import run_sync
from keel._clock import utcnow
from keel.api import RUN_STATUSES, RunStatus
from keel.errors import Fenced, MissingExtra, PolicyError, RunSuspended, UnknownStore
from keel.llm.factory import live_complete
from keel.llm.fake import ScriptExhausted
from keel.llm.types import Completion, CompletionRequest, Message
from keel.llm.types import ToolCall as TypesToolCall
from keel.ops.cli import main as runs_main
from keel.ops.learning import recording
from keel.ops.overview import run_lines
from keel.ops.prune import prune_runs
from keel.ops.readmodel import load_graph
from keel.ops.tick import start_run
from keel.runtime.control import OPERATOR_STATUSES
from keel.runtime.drain import clear_drain
from keel.runtime.keys import KEY_NAMESPACES, STEP_TAILS, check_run_id
from keel.runtime.model_step import RunCrash, _crash_at
from keel.runtime.run import SpendLedger as RunLedger
from keel.runtime.run import Store as RunStore
from keel.runtime.run import Task
from keel.runtime.tasks import Call
from keel.runtime.tool_step import Retry
from keel.serve.app import Service
from keel.spend.guard import SpendGuard
from keel.spend.ledger import HoldLost, SpendLedger, StepHeld
from keel.store.catalog import SchemaMismatch
from keel.store.db import Store
from keel.store.readonly import open_readonly
from keel.testing import FakeClock, fake_clock
from keel.wrappers.middleware import (
    REQUIRED,
    Required,
    cap,
    checkpoint,
    retry,
    trace,
    wrap_step,
)


def _model(step) -> str:
    return f"{step.step} for {step.goal}"


def _reply(step) -> str:
    return f"Noted: {step.goal}"


def _app(store, *steps: Step, **extra) -> App:
    return App(
        steps=steps, store=store, **{"name": "t", "goal": "Ship it", "model": _model, **extra}
    )


def _note(store, run_id: str = "run-a", **extra) -> RunResult:
    extra.setdefault("model", _reply)
    steps = (Step("answer"),)
    return run(name="note", goal="Write a note.", steps=steps, store=store, run_id=run_id, **extra)


def _priced_llm(content: str = "Noted") -> FakeLLM:
    return FakeLLM([ScriptedTurn(content=content)], call_cost=0.08)


def _in_threads(fn, count: int = 8) -> tuple[list, list[BaseException]]:
    workers = [Worker(fn) for _ in range(count)]
    for worker in workers:
        worker.join()
    found = [worker.returned for worker in workers if worker.raised is None]
    return found, [worker.raised for worker in workers if worker.raised is not None]


def test_async_run_returns_what_run_returns_and_waits_resumes_and_raises(tmp_path: Path) -> None:
    async def value() -> int:
        return 7

    async def busy() -> None:
        raise LookupError("the store's write lock was not free")

    assert run_sync(value()) == 7
    with pytest.raises(LookupError) as caught:
        run_sync(busy())
    assert caught.value.__context__ is None

    kwargs = {"name": "t", "goal": "Ship it", "steps": (Step("plan"), Step("write"))}
    kwargs |= {"model": _model, "call_cost": 0.01}
    awaited = asyncio.run(async_run(store=str(tmp_path / "a.sqlite"), run_id="r-1", **kwargs))
    plain = run(store=str(tmp_path / "b.sqlite"), run_id="r-1", **kwargs)
    assert awaited == plain
    assert (awaited.status, awaited.charged_usd) == ("done", pytest.approx(0.02))

    store = str(tmp_path / "r.sqlite")
    app = _app(store, Step("ok", approval=True), Step("write"))
    first = asyncio.run(app.async_run("r-1"))
    assert (first.status, first.waiting_on.step) == ("waiting", "ok")
    approve(store, "r-1", "ok", by="lead", request=request_of(store, "r-1", "ok"))
    assert asyncio.run(app.async_run("r-1")).status == "done"

    capped = _app(tmp_path / "c.sqlite", Step("plan"), spend_cap=0.01, call_cost=0.05)
    with pytest.raises(BudgetExceeded):
        asyncio.run(capped.async_run("r-1"))


def test_the_event_loop_keeps_running_during_a_slow_step(tmp_path: Path) -> None:
    both_blocked = threading.Event()
    arrive = threading.Barrier(2, action=both_blocked.set)
    release = threading.Event()

    def slow(step) -> str:
        arrive.wait(10)
        assert release.wait(10)
        return step.step

    async def main() -> tuple[list[RunResult], int]:
        ticks = 0

        async def tick() -> None:
            nonlocal ticks
            while not both_blocked.is_set():
                await asyncio.sleep(0.001)
            for _ in range(10):
                ticks += 1
                await asyncio.sleep(0)
            release.set()

        ticker = asyncio.create_task(tick())
        given = {"name": "t", "goal": "g", "steps": (Step("one"),), "model": slow}
        stores = {name: str(tmp_path / f"{name}.sqlite") for name in ("a", "b")}
        both = await asyncio.gather(
            *(async_run(run_id=name, store=store, **given) for name, store in stores.items())
        )
        await ticker
        return list(both), ticks

    both, ticks = asyncio.run(main())
    assert [result.status for result in both] == ["done", "done"]
    assert ticks == 10


def test_a_cancelled_await_stops_the_run_after_the_step_in_flight(tmp_path: Path) -> None:
    entered, release = threading.Event(), threading.Event()
    calls: list[str] = []

    def model(step) -> str:
        calls.append(step.step)
        if step.step == "one":
            entered.set()
            assert release.wait(5)
        return step.step

    app = _app(str(tmp_path / "r.sqlite"), Step("one"), Step("two"), model=model)

    async def main() -> None:
        task = asyncio.create_task(app.async_run("r-1"))
        while not entered.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()

    asyncio.run(main())
    assert calls == ["one"]
    resumed = app.run("r-1")
    assert (resumed.status, resumed.replayed, calls) == ("done", ("one",), ["one", "two"])


async def _async_model(step) -> str:
    await asyncio.sleep(0)
    return f"reply to {step.step}"


async def _async_send(prior: dict) -> dict:
    await asyncio.sleep(0)
    return {"sent": prior["draft"]["text"]}


def _async_task(**changes: Any) -> dict[str, Any]:
    task: dict[str, Any] = {
        "name": "mail",
        "goal": "g",
        "steps": (Step("draft"), Step("send", tool="send", system="mail")),
        "tools": (Tool("send", _async_send),),
        "tool_allow": {"mail"},
        "model": _async_model,
    }
    return task | changes


def test_async_run_awaits_an_async_model_and_tool_function(tmp_path: Path) -> None:
    store = str(tmp_path / "a.sqlite")
    result = asyncio.run(async_run(store=store, run_id="r", **_async_task()))
    # The reply and the tool's result are stored, never a coroutine's repr.
    assert result.status == "done"
    assert result.outputs == {
        "draft": {"text": "reply to draft"},
        "send": {"sent": "reply to draft"},
    }
    again = asyncio.run(async_run(store=store, run_id="r", **_async_task()))
    assert (again.outputs, again.replayed) == (result.outputs, ("draft", "send"))


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({}, "the model function"),
        ({"model": lambda step: "ok"}, "the function of tool 'send'"),
        (
            {
                "model": lambda step: "ok",
                "tools": (Tool("send", lambda: 1, reconcile=_async_send),),
            },
            "the reconcile of tool 'send'",
        ),
        (
            {"model": None, "models": {"draft": _async_model}, "tools": (Tool("send", lambda: 1),)},
            "the model function of step 'draft'",
        ),
    ],
)
def test_run_refuses_an_async_function_before_anything_is_stored(
    tmp_path: Path, recwarn: pytest.WarningsRecorder, changes: dict[str, Any], named: str
) -> None:
    store = tmp_path / "a.sqlite"
    task = _async_task(**changes)
    if "models" in task:
        task["steps"] = (Step("draft", model="draft"), task["steps"][1])
    with pytest.raises(keel.AsyncFunctionError, match="is async") as refused:
        run(store=str(store), run_id="r", **task)
    assert str(refused.value).startswith(named + " is async")
    assert "await async_run(...)" in str(refused.value) and "\n" not in str(refused.value)
    assert isinstance(refused.value, keel.KeelError) and isinstance(refused.value, TypeError)
    # Nothing ran, nothing was charged, and no coroutine was left un-awaited.
    assert not store.exists()
    assert not [w for w in recwarn.list if "never awaited" in str(w.message)]


def test_a_plain_function_that_returns_a_coroutine_is_refused_at_its_step(
    tmp_path: Path, recwarn: pytest.WarningsRecorder
) -> None:
    store = str(tmp_path / "a.sqlite")
    task = _async_task(model=lambda step: _async_model(step), tools=(Tool("send", lambda: 1),))
    with pytest.raises(keel.AsyncFunctionError, match="the model function of step 'draft'"):
        run(store=store, run_id="r", **task)
    status = run_status(store, "r")
    assert (status.status, status.charged_usd) == ("failed", 0.0)
    assert not [w for w in recwarn.list if "never awaited" in str(w.message)]
    # The same step list under async_run goes on from there.
    assert asyncio.run(async_run(store=store, run_id="r", **task)).status == "done"


class _Onboarding:
    """One task function that serves every tenant: the input names the tenant and the hire."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, dict[str, Any], str]] = []

    def __call__(self, call: Call) -> RunResult:
        self.seen.append((call.run_id, dict(call.input), call.tenant))
        steps = (Step("laptop_shipped", wait=True), Step("welcome"))
        given = {"store": call.store, "run_id": call.run_id, "schema": call.schema}
        given |= {"input": call.input, "tenant_id": str(call.input.get("tenant", ""))}
        model = lambda step: f"welcome {step.input['hire']}"  # noqa: E731
        return run(name="onboard", goal="Onboard a hire.", steps=steps, model=model, **given)


_HIRE_INPUTS = {
    "h-1": {"tenant": "northwind", "hire": "Sam"},
    "h-2": {"tenant": "southwind", "hire": "Ada"},
}
_SEEN = {
    "h-1": ("h-1", _HIRE_INPUTS["h-1"], "northwind"),
    "h-2": ("h-2", _HIRE_INPUTS["h-2"], "southwind"),
}


def _two_waiting(tmp_path: Path, backend: str, name: str) -> tuple[str, str | None, _Onboarding]:
    """Two waiting onboarding runs; on Postgres in a schema of their own, since tick reads all."""

    store, run_id = store_case(tmp_path, backend, name)
    schema = run_id.replace("-", "_") if backend == "postgres" else None
    task = _Onboarding()
    for one, given in _HIRE_INPUTS.items():
        result = start_run(
            {"onboard": task}, "onboard", one, store=store, input=given, schema=schema
        )
        assert result.status == "waiting"
    task.seen.clear()
    return store, schema, task


def test_tick_gives_each_run_its_stored_input_and_tenant(tmp_path: Path, backend: str) -> None:
    store, schema, task = _two_waiting(tmp_path, backend, "tick")
    for run_id in _HIRE_INPUTS:
        signal(store, run_id, "laptop_shipped", {}, schema=schema)
    ticked = tick({"onboard": task}, store, schema=schema)
    assert sorted((one.run_id, one.outcome) for one in ticked) == [("h-1", "done"), ("h-2", "done")]
    assert sorted(task.seen) == [_SEEN["h-1"], _SEEN["h-2"]]


def test_start_without_input_continues_with_the_stored_one(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, schema, task = _two_waiting(tmp_path, backend, "start")
    signal(store, "h-2", "laptop_shipped", {}, schema=schema)
    module = types.ModuleType("onboarding_tasks")
    module.TASKS = {"onboard": task}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onboarding_tasks", module)

    argv = ["start", "onboard", "h-2", "--app", "onboarding_tasks:TASKS", "--store", store]
    assert runs_main([*argv, *(["--schema", schema] if schema else [])]) == 0
    waiting = start_run({"onboard": task}, "onboard", "h-1", store=store, schema=schema)
    assert waiting.status == "waiting"
    assert task.seen == [_SEEN["h-2"], _SEEN["h-1"]]
    assert run_status(store, "h-2", schema=schema).status == "done"
    new = _Onboarding()
    start_run({"onboard": new}, "onboard", "h-3", store=store, input={"hire": "Kim"}, schema=schema)
    assert new.seen == [("h-3", {"hire": "Kim"}, "")]


@pytest.mark.parametrize("queue", [False, True])
def test_post_runs_without_input_continues_with_the_stored_one(tmp_path: Path, queue: bool) -> None:
    store, _schema, task = _two_waiting(tmp_path, "sqlite", "serve")
    signal(store, "h-1", "laptop_shipped", {})
    service = Service(store, queue=queue, workers=1, tasks={"onboard": task})
    _host, port = service.start()
    try:
        status, _body = _post(f"http://127.0.0.1:{port}", {"task": "onboard", "run_id": "h-1"})
        assert status in (200, 202)
        wait_until(lambda: run_status(store, "h-1").status == "done", timeout=30)
    finally:
        service.stop()
    assert task.seen == [_SEEN["h-1"]]


_TOOLS = ({"name": "lookup", "description": "Read the note.", "input_schema": {"type": "object"}},)


def _loop(client) -> str:
    """A caller's own tool loop over ``client.messages.create``."""

    messages: list = [{"role": "user", "content": "Look up the note."}]
    while True:
        response = client.messages.create(
            model="claude-haiku-5-5", max_tokens=64, messages=messages, tools=_TOOLS
        )
        if response.stop_reason != "tool_use":
            return "".join(block.text for block in response.content if block.type == "text")
        asked = [block for block in response.content if block.type == "tool_use"]
        messages.append({"role": "assistant", "content": response.content})
        results = [
            {"type": "tool_result", "tool_use_id": block.id, "content": f"note for {block.input}"}
            for block in asked
        ]
        messages.append({"role": "user", "content": results})


def test_fake_messages_plays_a_script_by_the_transcript_and_a_wrapped_replay_calls_nothing(
    tmp_path: Path,
) -> None:
    assert ToolCall is TypesToolCall
    assert "ToolCall" in keel.__all__ and "FakeMessages" in keel.__all__
    turn = ScriptedTurn(tool_calls=(keel.ToolCall("c1", "lookup", "{}"),))
    assert FakeLLM([turn])._turns[0].tool_calls[0].name == "lookup"
    script = [
        ScriptedTurn(tool_calls=(ToolCall("toolu_1", "lookup", '{"q": "note"}'),)),
        ScriptedTurn(content="Noted."),
    ]
    client = FakeMessages(script)
    assert _loop(client) == "Noted."
    assert len(client.calls) == 2
    first = client.messages.create(messages=[{"role": "user", "content": "hi"}])
    assert first.stop_reason == "tool_use"
    assert [(b.type, b.id, b.name, b.input) for b in first.content] == [
        ("tool_use", "toolu_1", "lookup", {"q": "note"})
    ]
    assert first.model == "claude-haiku-5-5"
    assert first.usage.input_tokens >= 1 and first.usage.output_tokens >= 1
    # The same transcript gets the same turn, however often it is sent.
    again = client.messages.create(messages=[{"role": "user", "content": "hi"}])
    assert again.content[0].id == "toolu_1"
    with pytest.raises(ScriptExhausted, match="script has 2 turns"):
        client.messages.create(messages=[{"role": "assistant", "content": "x"}] * 2)

    store = str(tmp_path / "loop.sqlite")
    client = FakeMessages(script)
    for _ in range(2):
        with wrap_messages(client, store=store, spend_cap=1.0, run_id="loop-1") as wrapped:
            assert _loop(wrapped) == "Noted."
        assert len(client.calls) == 2
    assert run_status(store, "loop-1").settled == 2


@pytest.mark.parametrize("kind", ["tool", "model"])
@pytest.mark.parametrize("spaces", [False, True])
def test_lease_held_says_when_the_lease_ends_and_what_to_do(
    tmp_path: Path, kind: str, spaces: bool
) -> None:
    inside, go = threading.Event(), threading.Event()

    def slow(*_args) -> str:
        if threading.current_thread().name == "first":
            inside.set()
            assert go.wait(20)
        return "done"

    run_id, name = ("h 1", "do work") if spaces else ("h1", "work")
    step = Step(name, tool="slow", system="crm") if kind == "tool" else Step(name)
    tools = (Tool("slow", slow),)
    app = _app(tmp_path / "held.sqlite", step, tools=tools, model=slow, tool_allow={"crm"})
    first = Worker(app.run, run_id, name="first")
    try:
        assert inside.wait(20)
        before = datetime.now(UTC)
        with pytest.raises(LeaseHeld) as caught:
            app.run(run_id)
    finally:
        go.set()
        first.join()

    held, said = caught.value, str(caught.value)
    assert held.key == f"{run_id}:{name}"
    assert said.startswith(f"{run_id}:{name} is held by another process")
    assert "it was not run here and nothing was changed" in said
    assert held.expires_at is not None
    assert before < held.expires_at <= before + timedelta(seconds=45)
    assert f"Its lease runs out at {held.expires_at.strftime('%Y-%m-%d %H:%M:%S UTC')}" in said
    assert "Wait until then and start the run again, or run keel runs tick" in said
    assert run_status(tmp_path / "held.sqlite", run_id).status == "done"


def test_the_rendered_report_prints_a_wait_deadline_to_the_second(tmp_path: Path) -> None:
    store = tmp_path / "deadline.sqlite"
    due = datetime(2027, 3, 4, 9, 0, 30, tzinfo=UTC)
    app = _app(store, Step("manager_ok", approval=True, until=lambda: due), Step("grant"))

    with fake_clock(datetime(2027, 3, 1, 9, tzinfo=UTC)) as clock:
        assert app.run("r-1").status == "waiting"
        waiting = render_report(run_report(store, "r-1"))
        clock.move_to(due + timedelta(seconds=1))
        assert app.run("r-1").status == "failed"
        expired = render_report(run_report(store, "r-1"))

    assert "until approved or denied or 2027-03-04 09:00:30 UTC" in waiting
    assert "no signal by 2027-03-04 09:00:30 UTC, and the run stopped" in expired


def _migrate_first(path: Path) -> str:
    return (
        f"store {path} does not exist. With a policy, Keel does not create stores: "
        f"run keel migrate --store {path} once as the migrator."
    )


def test_run_replay_and_runs_start_with_a_policy_on_a_missing_store_say_to_migrate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = Policy(spend_cap=1.0)
    path = tmp_path / "missing.sqlite"
    with pytest.raises(SchemaMismatch, match=_migrate_first(path)):
        _note(str(path), policy=policy)
    assert not path.exists()

    store = empty_store(tmp_path / "runs.sqlite")
    _note(store, policy=policy)
    into = tmp_path / "scratch.sqlite"
    given = {"name": "note", "goal": "Write a note.", "steps": (Step("answer"),)}
    with pytest.raises(SchemaMismatch) as caught:
        replay(store, "run-a", into=str(into), model=_model, policy=policy, **given)
    assert str(caught.value) == _migrate_first(into)
    assert not into.exists()

    path = tmp_path / "app.sqlite"
    module = types.ModuleType("missing_store_tasks")
    module.TASKS = {"note": _app(str(path), Step("answer"), name="note", policy=policy)}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "missing_store_tasks", module)
    assert runs_main(["start", "note", "n-1", "--app", "missing_store_tasks:TASKS"]) == 1
    assert _migrate_first(path) in capsys.readouterr().err


def test_a_run_without_a_policy_and_a_wrapper_with_one_create_their_store(tmp_path: Path) -> None:
    path = tmp_path / "plain.sqlite"
    assert _note(str(path)).status == "done"
    assert path.is_file()

    path = tmp_path / "wrapped.sqlite"
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=None)))
    client.chat.completions.create = lambda **_: None
    policy = Policy(spend_cap=1.0)
    with wrap_openai(client, store=str(path), spend_cap=1.0, run_id="w-1", policy=policy):
        pass
    assert path.is_file()
    root = Path(__file__).resolve().parents[2]
    page = (root / "website/content/docs/reference/troubleshooting.mdx").read_text()
    (row,) = [line for line in page.splitlines() if "Keel does not create stores" in line]
    assert "A `run()`, `App` or `replay` was given a `policy`" in row
    assert "`wrap_openai`" in row and "still create a missing SQLite file" in row


def test_the_example_drafts_once_and_replays_and_its_run_span_is_ok(tmp_path) -> None:
    example = Path(__file__).parents[2] / "examples" / "note_agent.py"
    spec = importlib.util.spec_from_file_location("note_agent", example)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = str(tmp_path / "note.sqlite")
    app = module.build(path)
    first = app.run("note-1")
    assert first.outputs["lookup"]["email"] == "dana@oakline.example"
    assert first.outputs["draft"]["body"] == "Hello Dana"
    assert first.replayed == ()
    second = app.run("note-1")
    assert (second.outputs, second.replayed) == (first.outputs, ("lookup", "draft"))
    assert _spans(path, "note-1")["note-1:run"] == ("ok", "")


def _spans(path: str, run_id: str) -> dict[str, tuple[str, str]]:
    with Store(path) as store:
        rows = store.fetchall(
            "SELECT span_id, status, detail FROM spans WHERE trace_id = ?", (run_id,)
        )
    return {str(row["span_id"]): (str(row["status"]), str(row["detail"])) for row in rows}


@pytest.mark.parametrize(
    ("raised", "retried", "error", "spans"),
    [
        pytest.param(
            [RuntimeError("timeout")],
            True,
            None,
            {"lookup": "RuntimeError", "lookup:retry": "ok", "lookup:replay": "ok", "run": "ok"},
            id="retried-then-replayed",
        ),
        pytest.param(
            [RuntimeError("timeout"), BudgetExceeded("cap")],
            True,
            BudgetExceeded,
            {"lookup": "RuntimeError", "lookup:retry": "BudgetExceeded", "run": "BudgetExceeded"},
            id="failed-retry",
        ),
        pytest.param(
            [KeyError("Dana")], False, KeyError, {"lookup": "KeyError", "run": "KeyError"}, id="key"
        ),
    ],
)
def test_each_try_of_a_tool_step_records_its_own_span_and_a_replay_does_not_rewrite_it(
    tmp_path, raised: list, retried: bool, error, spans: dict
) -> None:
    path = str(tmp_path / "spans.sqlite")
    tries = len(raised) + (error is None)
    calls: list[str] = []

    def contact(name: str) -> dict[str, str]:
        calls.append(name)
        if raised:
            raise raised.pop(0)
        return {"name": name}

    retry = {"retry": Retry(max_attempts=2) if retried else None}
    step = Step("lookup", tool="get", args={"name": "Dana"}, system="dir", access="read", **retry)
    app = _app(path, step, name="lookup", tools=(Tool("get", contact),), tool_allow={"dir"})
    with pytest.raises(error) if error else nullcontext():
        assert app.run("r-1").outputs["lookup"]["name"] == "Dana"
        app.run("r-1")
    assert len(calls) == tries
    got = {
        key.removeprefix("r-1:"): (st if st == "ok" else d)
        for key, (st, d) in _spans(path, "r-1").items()
    }
    assert got == spans


@pytest.fixture
def fresh_store(tmp_path: Path, backend: str):
    """A store only this test writes: a SQLite file, or a Postgres database made for it."""

    if backend == "sqlite":
        yield str(tmp_path / "store.sqlite")
        return
    import psycopg

    from postgres_dsn import require_postgres

    admin_dsn = require_postgres()
    name = f"keel_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    try:
        yield f"{admin_dsn.rpartition('/')[0]}/{name}"
    finally:
        with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


class _Script(FakeLLM):
    """A client that answers with the next of ``lines`` at each call, for $0.40."""

    def __init__(self, lines: list[str]) -> None:
        super().__init__([], call_cost=0.40)
        self.lines = list(lines)
        self.n = 0

    async def complete(self, request: CompletionRequest) -> Completion:
        self.n += 1
        return Completion(content=self.lines[self.n - 1], priced_usd=self.price())


def _completes(client: FakeLLM, count: int, seen: list | None = None, stops: list | None = None):
    """A reply that calls ``live_complete`` ``count`` times and joins the texts.

    It raises what ``stops`` holds, once each, after its first call.
    """

    def reply(step) -> str:
        texts = []
        for _ in range(count):
            texts.append(live_complete(step.goal, client=client))
            if stops:
                raise stops.pop()
        if seen is not None:
            seen.append(texts)
        return "|".join(texts)

    return reply


def _metered(store: str, reply=None, **kwargs):
    return _priced(store, reply=reply, **{"spend_cap": 5.00, "call_cost": 0.40, **kwargs})


def _live(store: str, reply, **kwargs):
    """A run whose only spend is that of the live calls inside ``reply``."""

    return _metered(store, reply, **{"call_cost": 0, **kwargs})


def _cheap(store: str, **kwargs):
    return _priced(store, **{"spend_cap": 0.50, "call_cost": 0.30, **kwargs})


def _counting(calls: dict, text: str):
    def reply(step) -> str:
        calls["n"] += 1
        return text

    return reply


def _spend(store: str, run_id: str | None = "run-a") -> tuple[list, float]:
    ledger = SpendLedger(store)
    try:
        return ledger.rows(run_id), ledger.total(run_id)
    finally:
        ledger.close()


def _count_rows(store: str, run_id: str = "run-a") -> tuple[float, int]:
    rows, total = _spend(store, run_id)
    return total, sum(row.status in {"reserved", "settled"} for row in rows)


def _settled_keys(store: str, run_id: str = "run-a") -> list[str]:
    return [
        without_hash(row.step_key) for row in _spend(store, run_id)[0] if row.status == "settled"
    ]


def _assert_one_charge(store: str, step_key: str, *, late: bool) -> None:
    rows, total = _spend(store)
    counted = [row for row in rows if row.status in {"reserved", "settled"}]
    assert [(row.status, without_hash(row.step_key), row.late_billed) for row in counted] == [
        ("settled", step_key, late)
    ]
    assert counted[0].cost_usd == pytest.approx(0.40)
    assert total == pytest.approx(0.40)


def _fence_unmetered(store: str, calls: dict[str, int]):
    """A reply that drops its own lease mid-call, with no other worker to take the step."""

    def reply(step) -> str:
        calls["n"] += 1
        time.sleep(0.08)
        _expire_lease(store)
        time.sleep(0.2)
        return step.goal

    return reply


def _paid(settled: int, usd: float, **more) -> dict:
    return {"settled": settled, "settled_usd": usd, "charged_usd": usd, **more}


def _assert_status(store: str, run_id: str, *, spend_cap: float, **expected) -> None:
    """``run_status`` matches ``expected``; every count not named is zero."""

    got = run_status(store, run_id, spend_cap=spend_cap)
    assert (got.run_id, got.spend_cap) == (run_id, spend_cap)
    for name in ("reserved", "settled", "released", "fenced", "late_billed"):
        assert getattr(got, name) == expected.get(name, 0), name
    for name in ("reserved_usd", "settled_usd", "charged_usd", "late_billed_usd"):
        assert getattr(got, name) == pytest.approx(expected.get(name, 0.0)), name
    assert got.over_cap is expected.get("over_cap", False)


def _assert_run_spend(
    path: str,
    run_id: str,
    total: float,
    *,
    reserved: int,
    settled: int,
    cap: float = 0.50,
    abandoned: float | None = None,
) -> None:
    rows, got = _spend(path, run_id)
    assert got == pytest.approx(total) and got <= cap
    assert sum(row.status == "reserved" for row in rows) == reserved
    assert sum(row.status == "settled" for row in rows) == settled
    if abandoned is not None:
        released = [row.cost_usd for row in rows if row.status == "released"]
        assert released == [pytest.approx(abandoned)]


def test_a_parent_and_its_children_share_one_cap(fresh_store: str) -> None:
    store = fresh_store

    def priced(**kwargs):
        return _priced(store, **{"spend_cap": 1.00, "call_cost": 0.40, **kwargs})

    priced().run("family")
    priced(parent_run_id="family").run("child-a")
    with pytest.raises(BudgetExceeded):
        priced(parent_run_id="family").run("child-b")
    with pytest.raises(BudgetExceeded):
        priced(steps=(Step("write"), Step("again"))).run("family")
    _assert_status(store, "family", spend_cap=1.00, **_paid(2, 0.80))
    _assert_status(store, "child-a", spend_cap=1.00, **_paid(1, 0.40))
    priced().run("solo")
    _assert_status(store, "solo", spend_cap=1.00, **_paid(1, 0.40))
    # A crashed child's resume reuses its row, and the family still stops at the cap.
    calls = {"n": 0}
    priced().run("take-root")
    child = priced(calls=calls, parent_run_id="take-root")
    with pytest.raises(RunCrash), _crash_at("before_reply"):
        child.run("take-child")
    expire_spend(store, "take-child")
    child.run("take-child")
    assert calls["n"] == 1
    _assert_run_spend(store, "take-child", 0.40, reserved=0, settled=1, cap=1.00)
    priced(call_cost=0.20, parent_run_id="take-root").run("take-more")
    with pytest.raises(BudgetExceeded):
        priced(call_cost=0.20, parent_run_id="take-root").run("take-over")


def test_each_complete_inside_reply_reserves(fresh_store: str) -> None:
    script = _Script(["one", "two", "three"])
    with pytest.raises(BudgetExceeded):
        _live(fresh_store, _completes(script, 3), spend_cap=1.00).run("run-a")
    assert script.n == 2
    assert len(_settled_keys(fresh_store)) == 2
    assert _spend(fresh_store)[1] == pytest.approx(0.80)


@pytest.mark.parametrize("left", ["settled", "reserved"], ids=["after-settle", "stored-by-0.1"])
def test_a_resumed_reply_does_not_call_or_reserve_a_stored_complete_again(
    fresh_store: str, monkeypatch: pytest.MonkeyPatch, left: str
) -> None:
    def dies() -> None:
        raise RunCrash("before_settle")

    script = _Script(["alpha", "beta", "gamma"])
    seen: list = []
    stops: list = [RunCrash("after_settle")] if left == "settled" else []
    app = _live(fresh_store, _completes(script, 2, seen, stops), spend_cap=2.00)
    with monkeypatch.context() as patch, pytest.raises(RunCrash):
        if left == "reserved":
            outcome_alone(patch, dies)
        app.run("run-a")
    assert (script.n, seen) == (1, [])
    assert [row.status for row in _spend(fresh_store)[0] if row.cost_usd] == [left]
    # The stored reply proves the call was made: the resume settles its row once the lease ran out.
    _expire_lease(fresh_store)
    assert app.run("run-a").outputs["write"]["text"] == "alpha|beta"
    assert (script.n, seen) == (2, [["alpha", "beta"]])
    assert _settled_keys(fresh_store) == ["run-a:write:live:1", "run-a:write:live:2"]
    assert _count_rows(fresh_store) == (pytest.approx(0.80), 2)


@pytest.mark.parametrize("count", [pytest.param(1, id="one-call"), pytest.param(2, id="two-calls")])
def test_a_reply_that_raises_after_a_complete_keeps_it_and_the_resume_reads_its_text(
    fresh_store: str, count: int
) -> None:
    script = _Script(["one", "two", "three"])
    seen: list = []
    app = _live(fresh_store, _completes(script, count, seen, [RuntimeError("mine")]))
    with pytest.raises(RuntimeError, match="mine"):
        app.run("run-a")
    assert script.n == 1
    app.run("run-a")
    assert script.n == count
    assert seen == [["one", "two"][:count]]
    assert _settled_keys(fresh_store) == [f"run-a:write:live:{n}" for n in range(1, count + 1)]
    assert _count_rows(fresh_store) == (pytest.approx(0.40 * count), count)
    assert _spans(fresh_store, "run-a")["run-a:write"][0] == "ok"


@pytest.mark.parametrize(
    "live", [pytest.param(False, id="reply"), pytest.param(True, id="complete")]
)
def test_a_reply_past_its_lease_is_billed_once_and_every_resume_reads_its_text(
    fresh_store: str, live: bool
) -> None:
    calls = {"n": 0}

    class ExpireMidCall(_Script):
        async def complete(self, request: CompletionRequest) -> Completion:
            calls["n"] += 1
            await asyncio.sleep(0.08)
            _expire_lease(fresh_store)
            await asyncio.sleep(0.2)
            return await super().complete(request)

    if live:
        reply, key = _completes(ExpireMidCall(["kept"]), 1), "run-a:write:live:1"
    else:
        reply, key = _fence_unmetered(fresh_store, calls), "run-a:write"
    priced = _live if live else _metered
    text = priced(fresh_store, reply, lease_seconds=3).run("run-a").outputs["write"]["text"]
    assert text == ("kept" if live else "Email Dana")
    _assert_one_charge(fresh_store, key, late=False)
    again = priced(fresh_store, reply)
    replayed = again.run("run-a")
    assert (replayed.outputs["write"]["text"], replayed.replayed) == (text, ("write",))
    found, errors = _in_threads(lambda: again.run("run-a").outputs["write"]["text"])
    assert (found, errors) == ([text] * 8, [])
    assert calls["n"] == 1
    _assert_one_charge(fresh_store, key, late=False)


def test_an_unmetered_fence_then_a_crash_then_resume(fresh_store: str) -> None:
    calls = {"n": 0}
    reply = _fence_unmetered(fresh_store, calls)
    with _crash_at("after_settle"), pytest.raises(RunCrash):
        _metered(fresh_store, reply, lease_seconds=3).run("run-a")
    for again in (True, False):
        assert calls["n"] == 1
        _assert_one_charge(fresh_store, "run-a:write", late=False)
        if again:
            _metered(fresh_store, reply).run("run-a")


def test_a_tool_after_an_unmetered_fence_does_not_add_a_row(fresh_store: str) -> None:
    calls = {"n": 0, "tool": 0}

    def send() -> str:
        calls["tool"] += 1
        return "sent"

    steps = (Step("write"), Step("send", tool="send", system="mail"))
    given = {"spend_cap": 5.00, "call_cost": 0.40, "tools": (Tool("send", send),)}
    given |= {"model": _fence_unmetered(fresh_store, calls), "tool_allow": {"mail"}}
    for lease in (2, 30):
        _app(fresh_store, *steps, goal="Email Dana", lease_seconds=lease, **given).run("run-a")
        assert calls == {"n": 1, "tool": 1}
    _assert_one_charge(fresh_store, "run-a:write", late=False)


@pytest.mark.parametrize(
    ("point", "left", "expired"),
    [
        pytest.param("after_settle", "settled", True, id="after-settle"),
        pytest.param("before_settle", "reserved", True, id="stored-by-0.1"),
        # The stored reply proves the call was made, so a lease still live is not waited out.
        pytest.param("before_settle", "reserved", False, id="stored-by-0.1-lease-live"),
    ],
)
def test_a_resume_after_a_crash_returns_the_stored_reply_and_bills_once(
    fresh_store: str, point: str, left: str, expired: bool
) -> None:
    calls = {"n": 0}
    app = _metered(fresh_store, _counting(calls, "Dear Dana"))
    with _crash_at(point), pytest.raises(RunCrash):
        app.run("run-a")
    if left == "reserved":
        store_reply(fresh_store, "run-a:write", "Dear Dana")
    assert calls["n"] == 1
    rows, total = _spend(fresh_store)
    assert ([row.status for row in rows], total) == ([left], pytest.approx(0.40))
    if expired:
        _expire_lease(fresh_store)
    for _ in range(2):
        assert app.run("run-a").outputs["write"] == {"text": "Dear Dana"}
    assert calls["n"] == 1
    rows, total = _spend(fresh_store)
    assert [(row.status, row.cost_usd) for row in rows] == [("settled", pytest.approx(0.40))]
    assert total == pytest.approx(0.40)


def test_concurrent_resumes_read_the_same_reply_text(fresh_store: str) -> None:
    script = _Script(["same-words"])
    app = _live(fresh_store, _completes(script, 1))
    with pytest.raises(RunCrash), _crash_at("after_settle"):
        app.run("run-a")
    assert script.n == 1
    before = _count_rows(fresh_store)
    found, errors = _in_threads(lambda: app.run("run-a").outputs["write"]["text"])
    assert (found, errors) == (["same-words"] * 8, [])
    assert script.n == 1
    assert _count_rows(fresh_store) == before


@pytest.mark.parametrize("status", ["settled", "reserved"])
def test_an_old_row_without_a_reply_calls_the_model_again(fresh_store: str, status: str) -> None:
    """A row with no checkpoint is a bill, not a reply."""

    reserved = status == "reserved"
    with Store(fresh_store) as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO spend (at, run_id, provider, model, input_tokens, output_tokens, "
            "cost_usd, status, step_key, owner_token, lease_expires_at, late_billed) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                *("t", "run-old", "fake", "scripted", 0, 0, 0.40, status, "run-old:write"),
                *(("old", "0") if reserved else (None, None)),
                0,
            ),
        )
    calls = {"n": 0}
    app = _metered(fresh_store, _counting(calls, "ran-now"))
    for _ in range(2):
        assert app.run("run-old").outputs["write"] == {"text": "ran-now"}
    assert calls["n"] == 1
    total, settled = (0.40, 1) if reserved else (0.80, 2)
    _assert_run_spend(
        fresh_store,
        "run-old",
        total,
        reserved=0,
        settled=settled,
        cap=5,
        abandoned=0.40 if reserved else None,
    )


def test_a_replay_returns_the_whole_reply(fresh_store: str) -> None:
    long = "hello " * 20_000
    script = _Script([long])
    seen: list = []
    app = _live(fresh_store, _completes(script, 1, seen))
    app.run("run-a")
    with Store(fresh_store) as db, db.transaction() as conn:
        conn.execute("DELETE FROM idempotency WHERE key = ?", ("run-a:write",))
    app.run("run-a")
    assert (script.n, seen) == (1, [[long], [long]])
    assert _count_rows(fresh_store) == (pytest.approx(0.40), 1)


def test_a_reclaimer_replays_a_stored_reply(fresh_store: str) -> None:
    """A worker of Keel 0.1 stalls between its checkpoint and its settle; B replays the reply
    and bills the row, which the first worker can no longer settle."""

    calls = {"n": 0}
    app = _metered(fresh_store, _counting(calls, "SECRET-TEXT"))
    with _crash_at("before_settle"), pytest.raises(RunCrash):
        app.run("run-a")
    store_reply(fresh_store, "run-a:write", "SECRET-TEXT")
    with Store(fresh_store) as db:
        held = db.fetchone("SELECT id, owner_token FROM spend WHERE run_id = 'run-a'")
    _expire_lease(fresh_store)
    for _ in range(2):
        assert app.run("run-a").outputs["write"]["text"] == "SECRET-TEXT"
    with SpendLedger(fresh_store) as ledger, pytest.raises(HoldLost):
        ledger.settle(
            held["id"],
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.40,
            owner_token=held["owner_token"],
        )
    assert calls["n"] == 1
    rows, total = _spend(fresh_store)
    assert [row.status for row in rows if row.status in {"reserved", "settled"}] == ["settled"]
    assert total == pytest.approx(0.40)


@pytest.mark.parametrize("live", [False, True], ids=["reply", "complete"])
def test_a_lease_that_runs_out_before_the_settle_costs_nothing_while_nobody_takes_the_step(
    fresh_store: str, live: bool
) -> None:
    real = SpendLedger._finish

    def finish(self, *args):
        _expire_lease(fresh_store)
        return real(self, *args)

    calls = {"n": 0}
    script = _Script(["kept-text"])
    if live:
        app, key = _live(fresh_store, _completes(script, 1)), "run-a:write:live:1"
    else:
        app, key = _metered(fresh_store, _counting(calls, "kept-text")), "run-a:write"
    with patch.object(SpendLedger, "_finish", finish):
        assert app.run("run-a").outputs["write"] == {"text": "kept-text"}
    for _ in range(2):
        assert script.n + calls["n"] == 1
        _assert_one_charge(fresh_store, key, late=False)
        assert app.run("run-a").outputs["write"] == {"text": "kept-text"}


@pytest.mark.parametrize("live", [False, True], ids=["reply", "complete"])
def test_a_worker_beaten_to_a_step_reserves_nothing(
    fresh_store: str, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """A peer stores the step between this worker's check and its reservation, and a start that
    replays the step then settles any row it finds reserved beside the stored reply. For a live
    call the peer first took over the step, whose lease had run out."""

    script, steps = _Script(["kept-text"]), (Step("write"), Step("go", wait=True))
    calls = {"n": 0}
    if live:
        app = _live(fresh_store, _completes(script, 1), steps=steps)
    else:
        app = _metered(fresh_store, _counting(calls, "kept-text"), steps=steps)
    key = "run-a:write:live:1" if live else "run-a:write"
    real = SpendLedger.reserve_within

    def beaten(self: SpendLedger, **charge: Any) -> int:
        if without_hash(charge["step_key"]) != key:
            return real(self, **charge)
        monkeypatch.setattr(SpendLedger, "reserve_within", real)
        if live:
            _expire_lease(fresh_store)
        assert app.run("run-a").status == "waiting"
        try:
            return real(self, **charge)
        finally:
            assert app.run("run-a").status == "waiting"

    monkeypatch.setattr(SpendLedger, "reserve_within", beaten)
    if live:
        # The step is the peer's now, so this start stores nothing and says so.
        with pytest.raises(Fenced):
            app.run("run-a")
    assert app.run("run-a").outputs["write"] == {"text": "kept-text"}
    assert script.n + calls["n"] == 1
    rows, _total = _spend(fresh_store)
    # A live call's step holds nothing of its own, so only the call's row has a cost.
    assert [
        (without_hash(row.step_key), row.status, row.cost_usd) for row in rows if row.cost_usd
    ] == [(key, "settled", 0.40)]


def test_two_resumes_after_expiry_run_once(fresh_store: str) -> None:
    import keel.runtime.model_step as model_step

    calls = {"n": 0}
    app = _priced(fresh_store, spend_cap=5.00, call_cost=0.30, calls=calls)
    with pytest.raises(RunCrash), _crash_at("before_reply"):
        app.run("run-race")
    _expire_lease(fresh_store)
    assert calls["n"] == 0
    entered = {"n": 0}
    lock = threading.Lock()
    inside, release = threading.Event(), threading.Event()

    def hook() -> None:
        with lock:
            entered["n"] += 1
            first_in = entered["n"] == 1
        if first_in:
            inside.set()
            assert release.wait(timeout=5)

    model_step._before_supersede = hook
    try:
        first = Worker(app.run, "run-race")
        assert inside.wait(timeout=5)
        try:
            second = Worker(app.run, "run-race").join()
        finally:
            release.set()
        first.join(timeout=5)
    finally:
        model_step._before_supersede = None
        release.set()
    assert calls["n"] == 1
    raised = [worker.raised for worker in (first, second) if worker.raised is not None]
    assert len(raised) == 1 and isinstance(raised[0], LeaseHeld)
    _assert_run_spend(fresh_store, "run-race", 0.30, reserved=0, settled=1, cap=5, abandoned=0.30)


def _reserve(ledger: SpendLedger, **kwargs) -> int:
    given = {"account_cap": 1.0, "spend_cap": 1.0, "provider": "fake", "model": "scripted"}
    given |= {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.01}
    return ledger.reserve_within(**{**given, **kwargs})


def test_one_live_reservation_per_step(fresh_store: str) -> None:
    ledger = SpendLedger(fresh_store)
    held = {"run_id": "run-unique", "step_key": "run-unique:write", "lease_seconds": 30}
    try:
        _reserve(ledger, owner_token="a", **held)
        with pytest.raises(StepHeld):
            _reserve(ledger, owner_token="b", **held)
    finally:
        ledger.close()


def test_a_model_step_past_the_cap_does_not_reserve(tmp_path) -> None:
    path = str(tmp_path / "cap.sqlite")
    with pytest.raises(BudgetExceeded):
        _cheap(path, spend_cap=0.01, call_cost=0.02).run("cap-1")
    assert _spend(path, None) == ([], 0.0)
    spans = _spans(path, "cap-1")
    assert spans["cap-1:run"] == ("error", "BudgetExceeded")
    assert "cap-1:write:retry" not in spans


def test_each_run_has_its_own_spend_cap_and_the_account_cap_spans_runs(tmp_path) -> None:
    path = str(tmp_path / "two.sqlite")
    app = _cheap(path)
    app.run("run-a")
    app.run("run-b")
    assert [_spend(path, one)[1] for one in ("run-a", "run-b")] == [pytest.approx(0.30)] * 2

    account = _cheap(str(tmp_path / "account.sqlite"), account_cap=0.50)
    account.run("run-a")
    with pytest.raises(BudgetExceeded, match="account spend"):
        account.run("run-b")


def test_a_failure_before_reserve_leaves_no_row(tmp_path, monkeypatch) -> None:
    path = str(tmp_path / "before.sqlite")
    calls = {"n": 0}
    app = _cheap(path, calls=calls)

    def boom(*_args, **_kwargs):
        raise RuntimeError("before reserve")

    monkeypatch.setattr("keel.runtime.model_step._reserve", boom)
    with pytest.raises(RuntimeError, match="before reserve"):
        app.run("run-a")
    assert calls["n"] == 0
    assert _spend(path)[0] == []
    monkeypatch.undo()
    app.run("run-a")
    assert calls["n"] == 1
    _assert_run_spend(path, "run-a", 0.30, reserved=0, settled=1)


def test_a_crash_before_reply_runs_again(fresh_store: str) -> None:
    path = fresh_store
    calls = {"n": 0}
    app = _cheap(path, calls=calls)
    with pytest.raises(RunCrash), _crash_at("before_reply"):
        app.run("run-a")
    _expire_lease(path)
    assert calls["n"] == 0
    # The lease ran out, so the reserved row is not in the cap total.
    _assert_run_spend(path, "run-a", 0.0, reserved=1, settled=0)
    _assert_status(path, "run-a", spend_cap=0.50)
    result = app.run("run-a")
    assert calls["n"] == 1
    assert result.outputs["write"] == {"text": "Email Dana"}
    _assert_run_spend(path, "run-a", 0.30, reserved=0, settled=1, abandoned=0.30)
    _assert_status(path, "run-a", spend_cap=0.50, **_paid(1, 0.30, released=1))
    extra = {"n": 0}
    with pytest.raises(BudgetExceeded):
        _cheap(path, calls=extra, steps=(Step("write"), Step("extra"))).run("run-a")
    assert extra["n"] == 0
    _assert_status(path, "run-a", spend_cap=0.50, **_paid(1, 0.30, released=1))


def test_a_model_step_run_again_does_not_exceed_the_spend_cap(fresh_store: str) -> None:
    calls = {"n": 0}

    def blip(step) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("blip")
        return step.goal

    with pytest.raises(RuntimeError, match="blip"):
        _cheap(fresh_store, reply=blip).run("retry")
    _assert_run_spend(fresh_store, "retry", 0.0, reserved=0, settled=0)
    _cheap(fresh_store, reply=blip).run("retry")
    assert calls["n"] == 2
    _assert_run_spend(fresh_store, "retry", 0.30, reserved=0, settled=1, abandoned=0.0)
    _assert_status(fresh_store, "retry", spend_cap=0.50, **_paid(1, 0.30, released=1))


def test_two_writers_cannot_exceed_the_spend_cap(tmp_path) -> None:
    path = str(tmp_path / "race.sqlite")

    def slow(step) -> str:
        time.sleep(0.3)
        return step.goal

    app = _cheap(path, reply=slow)
    Store(path).close()
    found, errors = _in_threads(lambda: app.run("run-a"), count=2)
    assert len(found) == 1
    assert len(errors) == 1 and isinstance(errors[0], _REFUSED)
    _assert_run_spend(path, "run-a", 0.30, reserved=0, settled=1)


@pytest.mark.parametrize(
    ("pause", "skew"),
    [pytest.param(0, 0, id="same-clock"), pytest.param(1.2, 60, id="clock-skewed-ahead")],
)
def test_two_processes_cannot_share_a_live_reservation(
    tmp_path: Path, pause: float, skew: float
) -> None:
    path, calls, blocked = (str(tmp_path / name) for name in ("procs.sqlite", "calls", "blocked"))
    Store(path).close()
    ctx = multiprocessing.get_context("spawn")
    results = [tmp_path / "a", tmp_path / "b"]
    procs = [
        ctx.Process(
            target=_process_spend,
            args=(path, calls, blocked, str(result), 30, pause, skew if i else 0),
        )
        for i, result in enumerate(results)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(15)
    assert [proc.exitcode for proc in procs] == [0, 0]
    assert sorted(result.read_text() for result in results) == ["cap", "ok"]
    assert Path(calls).read_text().count("1") == 1
    _assert_run_spend(path, "run-a", 0.30, reserved=0, settled=1)


def test_an_abandoned_reservation_keeps_its_cost(tmp_path) -> None:
    path = str(tmp_path / "reprice.sqlite")
    with pytest.raises(RunCrash), _crash_at("before_reply"):
        _cheap(path, spend_cap=2.00, call_cost=0.10).run("run-a")
    _expire_lease(path)
    _cheap(path, spend_cap=2.00, call_cost=0.90).run("run-a")
    _assert_run_spend(path, "run-a", 0.90, reserved=0, settled=1, cap=2.00, abandoned=0.10)


def _frozen_ledger_clock(monkeypatch, clock: dict[str, float]) -> None:
    real_init = SpendLedger.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        self._clock = lambda: clock["t"]

    monkeypatch.setattr(SpendLedger, "__init__", init)


def test_a_short_lease_is_renewed_for_the_whole_call(tmp_path, monkeypatch) -> None:
    """Renewals keep a 0.3s lease across a clock jump longer than that lease.

    The ledger clock moves only after a renewal has been seen, so a late heartbeat thread
    delays the test instead of expiring a lease nobody else has taken.
    """

    path = str(tmp_path / "renew.sqlite")
    clock = {"t": 1_700_000_000.0}
    count = {"n": 0, "at": -1.0}
    cond = threading.Condition()
    calls = {"n": 0}
    real_renew = SpendLedger.renew_holds

    def renew(self, holds, lease_seconds):
        with cond:
            started = clock["t"]
        kept = real_renew(self, holds, lease_seconds)
        if kept:
            with cond:
                count["n"] += 1
                count["at"] = started
                cond.notify_all()
        return kept

    _frozen_ledger_clock(monkeypatch, clock)
    monkeypatch.setattr(SpendLedger, "renew_holds", renew)

    def reply(step) -> str:
        calls["n"] += 1
        with cond:
            if not cond.wait_for(lambda: count["n"] >= 1, 60):
                raise AssertionError("the lease was not renewed")
            clock["t"] += 0.2
            moved = clock["t"]
            if not cond.wait_for(lambda: count["at"] + 1e-9 >= moved, 60):
                raise AssertionError("the lease was not renewed after the clock moved")
            # Past the original deadline (T+0.3) and inside the renewal (T+0.5).
            clock["t"] = moved + 0.2
        contender = Worker(_cheap(path, lease_seconds=0.3, calls=calls).run, "run-a").join(60)
        assert isinstance(contender.raised, LeaseHeld), contender.raised
        return step.goal

    _cheap(path, lease_seconds=0.3, reply=reply).run("run-a")
    assert calls["n"] == 1
    _assert_run_spend(path, "run-a", 0.30, reserved=0, settled=1)


def test_a_late_heartbeat_keeps_an_uncontested_lease(tmp_path, monkeypatch) -> None:
    """A 0.3s lease and a 0.5s stall with nobody else taking the row: one settle, no late bill."""

    path = str(tmp_path / "stall.sqlite")
    clock = {"t": 1_700_000_000.0}
    gate = threading.Lock()
    real_renew = SpendLedger._renew_hold

    def renew(self, row_id, token, lease_seconds):
        with gate:
            return real_renew(self, row_id, token, lease_seconds)

    _frozen_ledger_clock(monkeypatch, clock)
    monkeypatch.setattr(SpendLedger, "_renew_hold", renew)

    def reply(step) -> str:
        with gate:
            clock["t"] += 0.5
            time.sleep(0.05)
        return step.goal

    _cheap(path, lease_seconds=0.3, reply=reply).run("run-a")
    rows = _spend(path)[0]
    assert [row for row in rows if row.late_billed] == []
    settled = [row.cost_usd for row in rows if row.status == "settled"]
    assert settled == [pytest.approx(0.30)]


def test_resume_within_the_lease_does_not_add_a_row(tmp_path) -> None:
    path = str(tmp_path / "held.sqlite")
    calls = {"n": 0}
    app = _cheap(path, spend_cap=0.70, calls=calls, steps=(Step("w1"), Step("w2")))
    with pytest.raises(RunCrash), _crash_at("before_reply", "w2"):
        app.run("run-a")
    assert calls["n"] == 1
    _assert_run_spend(path, "run-a", 0.60, reserved=1, settled=1, cap=0.70)
    with pytest.raises(LeaseHeld):
        app.run("run-a")
    _assert_run_spend(path, "run-a", 0.60, reserved=1, settled=1, cap=0.70)
    expire_spend(path, "run-a")
    # The crash did not settle w2, and its expired reservation is out of the cap total.
    _assert_run_spend(path, "run-a", 0.30, reserved=1, settled=1, cap=0.70)
    app.run("run-a")
    # The lease expired with no completion, so w2 runs on a new row.
    assert calls["n"] == 2
    _assert_run_spend(path, "run-a", 0.60, reserved=0, settled=2, cap=0.70, abandoned=0.30)


@pytest.mark.parametrize("cap", [0.50, 1.00])
def test_a_settle_that_raises_does_not_call_again_and_is_shown_as_ok(
    tmp_path: Path, cap: float
) -> None:
    path = str(tmp_path / "shown.sqlite")
    calls = {"n": 0}
    app = _cheap(path, spend_cap=cap, calls=calls, steps=(Step("w"),))
    with _crash_at("settle_raises"):
        result = app.run("run-a")
    assert calls["n"] == 1
    _assert_run_spend(path, "run-a", 0.30, reserved=0, settled=1, cap=cap)
    assert (result.replayed, tuple(result.outputs)) == ((), ("w",))
    spans = _spans(path, "run-a")
    assert spans["run-a:w"] == ("error", "RuntimeError")
    assert spans["run-a:w:replay"] == spans["run-a:run"] == ("ok", "")
    with Store(path) as store:
        assert load_graph(store, "run-a").node("run:run-a").status == "done"


def test_a_transient_renewal_error_does_not_double_count(tmp_path, monkeypatch, clock) -> None:
    # A frozen clock: the short lease sets how often the hold is renewed, and cannot run out.
    clock.freeze()
    path = str(tmp_path / "locked.sqlite")
    seen = {"n": 0}
    recovered = threading.Event()
    real = SpendLedger.renew_holds

    def flaky(self, holds, lease_seconds):
        seen["n"] += 1
        if seen["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        kept = real(self, holds, lease_seconds)
        recovered.set()
        return kept

    monkeypatch.setattr(SpendLedger, "renew_holds", flaky)
    calls = {"n": 0}

    def reply(step) -> str:
        calls["n"] += 1
        assert recovered.wait(30)
        return step.goal

    _cheap(path, lease_seconds=0.3, reply=reply).run("run-a")
    assert calls["n"] == 1
    assert seen["n"] >= 2
    _assert_run_spend(path, "run-a", 0.30, reserved=0, settled=1)


def test_a_paused_owner_is_fenced_before_a_second_reservation(
    fresh_store: str, tmp_path: Path
) -> None:
    """Stop the owner of ``run-a`` mid-reply, take the step over, then let the owner go on."""

    store = fresh_store
    started, outcome = tmp_path / "fence-started", tmp_path / "fence-outcome"
    proc = multiprocessing.get_context("spawn").Process(
        target=_fence_owner, args=(store, str(started), str(outcome))
    )
    proc.start()
    wait_until(started.exists, timeout=10, step=0.02)
    stop_between_writes(proc.pid, store)
    try:
        _expire_lease(store)
        _cheap(store).run("run-a")
    except BaseException:
        os.kill(proc.pid, SIGKILL)
        proc.join(5)
        raise
    Path(f"{started}.go").write_text("1")
    os.kill(proc.pid, SIGCONT)
    proc.join(15)
    assert proc.exitcode == 0
    assert outcome.read_text() == "fenced"
    _assert_run_spend(store, "run-a", 0.60, reserved=0, settled=2, cap=0.60)
    assert _spans(store, "run-a")["run-a:write:fenced"] == ("fenced", "owner token")
    late = {"released": 1, "fenced": 1, "late_billed": 1, "late_billed_usd": 0.30, "over_cap": True}
    _assert_status(store, "run-a", spend_cap=0.50, **_paid(2, 0.60, **late))


def test_ordinary_settled_calls_are_not_late(fresh_store: str) -> None:
    store = fresh_store
    ledger = SpendLedger(store)
    try:
        row_id = _reserve(ledger, run_id="prod")
        ledger.settle(row_id, input_tokens=1, output_tokens=1, cost_usd=0.01)
    finally:
        ledger.close()
    guard = SpendGuard(SpendLedger(store), account_cap=1.0, spend_cap=1.0, max_output_tokens=10)
    try:
        reserved = guard.authorize(run_id="guarded", provider="fake", model="fake", input_tokens=1)
        guard.settle(reserved, model="fake", input_tokens=1, output_tokens=1)
    finally:
        guard.ledger.close()
    model = FakeLLM([ScriptedTurn(content="Noted")])
    _note(store, "ran", model=model, spend_cap=1.0, call_cost=0.01)
    for run_id in ("prod", "guarded", "ran"):
        status = run_status(store, run_id, spend_cap=1.0)
        assert (status.late_billed, status.late_billed_usd, status.settled) == (0, 0, 1)
    assert run_status(store, "prod", spend_cap=1.0).settled_usd == pytest.approx(0.01)


def test_run_status_on_an_empty_or_a_missing_store(tmp_path) -> None:
    path = empty_store(tmp_path / "empty.sqlite")
    nothing = RunStatus("missing", 0.50, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0, 0.0, False)
    assert run_status(path, "missing", spend_cap=0.50) == nothing
    absent = tmp_path / "absent"
    absent.mkdir()
    with pytest.raises(UnknownStore, match="no such store"):
        run_status(absent / "absent.sqlite", "missing")
    assert list(absent.iterdir()) == []


def test_run_status_raises_a_failed_parent_query_and_reads_a_store_without_run_parent(
    tmp_path,
) -> None:
    store = str(tmp_path / "family.sqlite")
    _priced(store, spend_cap=1.00, call_cost=0.40).run("family")
    _priced(store, spend_cap=1.00, call_cost=0.40, parent_run_id="family").run("child-a")
    locked = sqlite3.OperationalError("database is locked")
    raises = pytest.raises(sqlite3.OperationalError, match="database is locked")
    with patch("keel.runtime.status._parent_of", side_effect=locked), raises:
        run_status(store, "family", spend_cap=1.00)
    raises = pytest.raises(sqlite3.OperationalError, match="database is locked")
    with (
        patch("keel.runtime.status._parent_of", return_value=None),
        patch("keel.runtime.status.subtree_sql", side_effect=locked),
        raises,
    ):
        run_status(store, "family", spend_cap=1.00)

    conn = sqlite3.connect(store)
    conn.execute("DROP TABLE run_parent")
    conn.commit()
    conn.close()
    got = run_status(store, "family", spend_cap=1.00)
    assert (got.charged_usd, got.settled) == (pytest.approx(0.40), 1)


_COLON = "must not contain ':'"


def test_the_run_id_rule_and_every_entry_point_refuse_a_colon_and_store_nothing(
    tmp_path: Path,
) -> None:
    assert check_run_id(" r-1 ") == "r-1"
    for bad in ("", "  ", None, 3):
        with pytest.raises(ValueError, match="a run id is required"):
            check_run_id(bad)
    with pytest.raises(ValueError, match=_COLON):
        check_run_id("a:b")
    # ``.`` and ``..`` pass the shared rule: only a new run is refused them (the tests below).
    kept = [".", "..", "...", "a..b"]
    assert [check_run_id(dots) for dots in (".", " .. ", "...", "a..b")] == kept
    # Python takes them, so HTTP takes them too (``tests/serve/test_serve_api.py``).
    assert check_run_id("team/a b@x") == "team/a b@x"

    store = tmp_path / "r.sqlite"
    plan = {"name": "t", "goal": "g", "steps": (Step("plan"),), "store": str(store), "model": str}
    for call in (
        lambda: _app(store, Step("plan"), model=str).run("a:b"),
        lambda: asyncio.run(_app(store, Step("plan"), model=str).async_run("a:b")),
        lambda: run(**plan, run_id="a:b"),
        lambda: asyncio.run(async_run(**plan, run_id="a:b")),
    ):
        with pytest.raises(ValueError, match=_COLON):
            call()
    assert not store.exists()


_DOTS = "must not be '.' or '..'"


def test_a_new_run_may_not_be_named_dot_or_dot_dot_and_nothing_is_stored(tmp_path: Path) -> None:
    # A browser takes ``/ui/runs/..`` for the page above, so such a run could never be opened.
    store = tmp_path / "r.sqlite"
    plan = {"name": "t", "goal": "g", "steps": (Step("plan"),), "store": str(store), "model": str}
    for dots in (".", "..", " .. "):
        for call in (
            lambda dots=dots: _app(store, Step("plan"), model=str).run(dots),
            lambda dots=dots: asyncio.run(_app(store, Step("plan"), model=str).async_run(dots)),
            lambda dots=dots: run(**plan, run_id=dots),
            lambda dots=dots: wrap(FakeLLM([]), spend_cap=1.0, store=str(store), run_id=dots),
            lambda dots=dots: durable_tool(lambda: "x", store=str(store), run_id=dots)(),
            lambda dots=dots: wait_for("go", store=str(store), run_id=dots),
        ):
            with pytest.raises(ValueError, match=_DOTS):
                call()
    assert not store.exists()
    # The same in a store that holds other runs, and from the command line.
    assert _app(store, Step("plan"), model=str).run("a").status == "done"
    with pytest.raises(ValueError, match=_DOTS):
        _app(store, Step("plan"), model=str).run("..")
    with pytest.raises(ValueError, match=_DOTS):
        wrap(FakeLLM([]), spend_cap=1.0, store=str(store), run_id="..")
    assert [row["run_id"] for row in list_runs(str(store))] == ["a"]


def test_a_stored_run_named_dot_dot_is_still_read_and_acted_on(
    tmp_path: Path, layout: tuple[str, str | None]
) -> None:
    store, schema = layout
    where = ["--store", store, *(["--schema", schema] if schema else [])]
    steps = (Step("plan"), Step("ok", approval=True, timeout=3600))

    def start(run_id: str) -> RunResult:
        return _app(store, *steps, model=str, schema=schema).run(run_id)

    # As 0.2.0 stored them: it took both names.
    with patch("keel.runtime.control.DOT_IDS", ()):
        assert start("..").status == "waiting" and start(".").status == "waiting"

    # Read and listed.
    assert run_status(store, "..", schema=schema).status == "waiting"
    assert run_report(store, "..", schema=schema)["status"] == "waiting"
    assert {row["run_id"] for row in list_runs(store, schema=schema)} == {".", ".."}
    assert _cli("show", "..", *where)["status"] == "waiting"
    assert {row["run_id"] for row in _cli("list", *where)["runs"]} == {".", ".."}
    # Labelled, approved, started again, retried.
    assert label(store, "..", "hit", by="hr", schema=schema)["verdict"] == "hit"
    assert runs_main(["label", ".", "miss", "--by", "hr", *where]) == 0
    request = request_of(store, "..", "ok", schema=schema)
    approve(store, "..", "ok", by="lead", request=request, schema=schema)
    assert start("..").status == "done"
    assert retry_from(store, "..", "plan", by="ops", schema=schema)["step"] == "plan"
    assert run_status(store, "..", schema=schema).status == "queued"
    assert start("..").status == "waiting"
    request = request_of(store, ".", "ok", schema=schema)
    approve(store, ".", "ok", by="lead", request=request, schema=schema)
    assert start(".").status == "done"
    assert runs_main(["retry", ".", "plan", "--by", "ops", *where]) == 0
    assert run_status(store, ".", schema=schema).status == "queued"
    assert start(".").status == "waiting"
    # Cancelled, from Python and from the command line.
    cancel_run(store, "..", by="ops", schema=schema)
    assert runs_main(["cancel", ".", "--by", "ops", *where]) == 0
    assert start("..").status == "cancelled" and start(".").status == "cancelled"
    # Pruned, one from each: the names are gone, and a new run may not take them.
    time.sleep(1.1)
    out = io.StringIO()
    with redirect_stdout(out):
        assert runs_main(["prune", "--older-than", "1s", "--dry-run", *where]) == 0
        assert runs_main(["prune", "--older-than", "1s", "--limit", "1", *where]) == 0
    assert "  runs: ., ..\n" in out.getvalue(), out.getvalue()
    left = [row["run_id"] for row in list_runs(store, schema=schema)]
    assert left in ([".."], ["."])
    assert prune_runs(store, older_than=timedelta(seconds=1), schema=schema).runs == left
    assert list_runs(store, schema=schema) == []
    with pytest.raises(ValueError, match=_DOTS):
        start("..")


def test_a_stored_loop_run_named_dot_dot_goes_on(tmp_path: Path) -> None:
    store = str(tmp_path / "loop.sqlite")
    with patch("keel.runtime.control.DOT_IDS", ()):
        with wrap(FakeLLM([]), spend_cap=1.0, store=store, run_id="..").as_run():
            pass
        assert durable_tool(lambda: "x", name="one", store=store, run_id=".")() == "x"
    wrap(FakeLLM([]), spend_cap=1.0, store=store, run_id="..").close()
    assert durable_tool(lambda: "y", name="one", store=store, run_id=".")() == "x"
    with pytest.raises(RunSuspended):
        wait_for("go", store=store, run_id=".")


def test_a_stored_run_named_dot_dot_goes_on_at_a_model_client_step(tmp_path: Path) -> None:
    """The step wraps the client around the run's open ledger, which holds no run to look up.
    The start had already found the run, and the step refused its name."""

    store = str(tmp_path / "client.sqlite")
    steps = (Step("ok", approval=True, timeout=3600), Step("draft"))

    def start() -> RunResult:
        return _app(store, *steps, model=FakeLLM([ScriptedTurn(content="x")])).run("..")

    with patch("keel.runtime.control.DOT_IDS", ()):
        assert start().status == "waiting"
    approve(store, "..", "ok", by="lead", request=request_of(store, "..", "ok"))
    done = start()
    assert done.status == "done" and done.outputs["draft"] == {"text": "x"}


def test_a_step_wrapper_reads_a_padded_run_id_as_wrap_does(tmp_path: Path) -> None:
    """The step's wrapper keys the stored reply and the spend row by the run id. Padded, it
    would look under another key than the one a paid reply was stored under."""

    store = str(tmp_path / "padded.sqlite")
    kept = {"spend_cap": 1.0, "store": store, "policy": None, "lease_seconds": 30.0, "schema": None}
    with wrap_step(FakeLLM([]), run_id=" r ", **kept) as padded:
        assert padded.run_id == "r"
    with wrap(FakeLLM([]), spend_cap=1.0, store=store, run_id=" r ") as plain:
        assert plain.run_id == padded.run_id


def test_operator_read_and_byo_calls_refuse_a_colon(tmp_path: Path) -> None:
    store = str(tmp_path / "r.sqlite")
    assert _app(store, Step("plan"), model=str).run("a").status == "done"
    calls = (
        lambda: approve(store, "a:b", "ok", by="lead", request=request_of(store, "a:b", "ok")),
        lambda: deny(store, "a:b", "ok", by="lead", request=request_of(store, "a:b", "ok")),
        lambda: signal(store, "a:b", "shipped", {}),
        lambda: cancel_run(store, "a:b", by="ops"),
        lambda: retry_from(store, "a:b", "plan", by="ops"),
        lambda: label(store, "a:b", "hit", by="hr"),
        lambda: run_status(store, "a:b"),
        lambda: run_report(store, "a:b"),
        lambda: wrap(FakeLLM([]), spend_cap=1.0, store=store, run_id="a:b"),
        lambda: durable_tool(lambda: "x", store=store, run_id="a:b"),
        lambda: wait_for("approve", store=store, run_id="a:b"),
    )
    for call in calls:
        with pytest.raises(ValueError, match=_COLON):
            call()
    with (
        pytest.raises(ValueError, match=_COLON),
        wrap_messages(FakeLLM([]), store=store, spend_cap=1.0, run_id="a:b"),
    ):
        pass


_HIRES = {"h-1": {"name": "Sam Lee"}, "h-2": {"name": "Ada Obi"}}
_ONBOARD = "Onboard the new hire"


def _hire_app(tmp_path: Path, seen: list | None = None) -> App:
    hr = FakeHR(tmp_path / "hr.json", _HIRES)
    tickets = FakeTickets(tmp_path / "tickets.json")

    def read_hire(input: dict) -> dict:
        return hr.read_hire(input["hire_id"])

    def open_ticket(prior: dict, input: dict) -> dict:
        return tickets.create(f"Laptop for {prior['read_hire']['name']} ({input['hire_id']})")

    def welcome(step) -> str:
        if seen is not None:
            seen.append(step)
        return f"Welcome, {step.prior['read_hire']['name']}!"

    steps = (
        Step("read_hire", tool="read_hire", system="hr", access="read"),
        Step("laptop_shipped", wait=True),
        Step("open_ticket", tool="open_ticket", system="tickets"),
        Step("welcome"),
    )
    tools = (Tool("read_hire", read_hire), Tool("open_ticket", open_ticket))
    given = {"tools": tools, "model": welcome, "tool_allow": {"hr:read", "tickets"}}
    return _app(str(tmp_path / "run.sqlite"), *steps, name="onboard", goal=_ONBOARD, **given)


def test_one_app_serves_many_runs_each_with_its_own_input_and_refuses_another(
    tmp_path: Path,
) -> None:
    app = _hire_app(tmp_path)
    assert app.run("onboard-h-1", input={"hire_id": "h-1"}).status == "waiting"
    assert app.run("onboard-h-2", input={"hire_id": "h-2"}).status == "waiting"
    with pytest.raises(ValueError, match="onboard-h-1 .*different input"):
        app.run("onboard-h-1", input={"hire_id": "h-2"})
    assert app.run("onboard-h-1", input={"hire_id": "h-1"}).status == "waiting"
    assert FakeHR(tmp_path / "hr.json").calls() == ["read:h-1", "read:h-2"]
    for run_id in ("onboard-h-1", "onboard-h-2"):
        signal(app.store, run_id, "laptop_shipped", {"tracking": "1Z"})
    # Another process continues each run and does not know the input.
    seen: list = []
    sam = _hire_app(tmp_path, seen).run("onboard-h-1")
    ada = _hire_app(tmp_path).run("onboard-h-2")

    assert sam.outputs["open_ticket"]["title"] == "Laptop for Sam Lee (h-1)"
    assert ada.outputs["open_ticket"]["title"] == "Laptop for Ada Obi (h-2)"
    assert ada.outputs["welcome"]["text"] == "Welcome, Ada Obi!"
    assert dict(seen[0].input) == {"hire_id": "h-1"}
    assert 'Input: {"hire_id":"h-1"}' in seen[0].messages()[1]["content"]


def _echo_run(store: str, run_id: str, call=run, **extra):
    steps = (*extra.pop("before", ()), Step("echo", tool="echo", system="hr", access="read"))
    extra |= {"store": store, "run_id": run_id, "tools": (Tool("echo", lambda input: input),)}
    return call(name="onboard", goal=_ONBOARD, steps=steps, tool_allow={"hr:read"}, **extra)


def test_the_input_must_be_a_json_object_and_run_and_async_run_take_it(tmp_path: Path) -> None:
    app = _hire_app(tmp_path)
    with pytest.raises(TypeError, match="input"):
        app.run("onboard-h-1", input=["h-1"])
    with pytest.raises(ValueError, match="JSON"):
        app.run("onboard-h-1", input={"hire": object()})
    open_step = Step("open_ticket", tool="open", args={"input": 1}, system="tickets")
    with pytest.raises(ValueError, match="open_ticket.*input"):
        tools = (Tool("open", lambda input: input),)
        run(name="o", goal="g", steps=(open_step,), tools=tools, store=app.store, run_id="r")

    store = str(tmp_path / "echo.sqlite")
    assert _echo_run(store, "h-1", input={"hire_id": "h-1"}).outputs["echo"] == {"hire_id": "h-1"}
    awaited = asyncio.run(_echo_run(store, "h-2", async_run, input={"hire_id": "h-2"}))
    assert awaited.outputs["echo"] == {"hire_id": "h-2"}
    assert asyncio.run(app.async_run("h-3", input={"hire_id": "h-1"})).status == "waiting"


def test_the_report_the_cli_the_recording_and_a_replay_use_the_input(
    tmp_path: Path, capsys
) -> None:
    app = _hire_app(tmp_path)
    app.run("onboard-h-2", input={"hire_id": "h-2"})

    report = run_report(app.store, "onboard-h-2")
    assert report["input"] == {"hire_id": "h-2"}
    assert "Input: hire_id: h-2" in render_report(report)
    assert recording(app.store, "onboard-h-2").input == {"hire_id": "h-2"}
    assert runs_main(["show", "onboard-h-2", "--store", app.store]) == 0
    assert 'input {"hire_id": "h-2"}' in capsys.readouterr().out

    signal(app.store, "onboard-h-2", "laptop_shipped", {})
    app.run("onboard-h-2")
    titles = []

    def open_ticket(prior: dict, input: dict) -> dict:
        titles.append(f"{prior['read_hire']['name']} {input['hire_id']}")
        return {"id": "T-9"}

    tools = (Tool("read_hire", lambda input: {}), Tool("open_ticket", open_ticket))
    given = {"into": str(tmp_path / "replay.sqlite"), "live": ("open_ticket",)}
    given |= {"name": "onboard", "goal": _ONBOARD, "tool_allow": {"hr:read", "tickets"}}
    again = replay(app.store, "onboard-h-2", steps=app.steps, tools=tools, **given)
    assert again.status == "done"
    assert titles == ["Ada Obi h-2"]


def test_a_post_stores_its_input_and_a_later_post_may_omit_it(tmp_path: Path) -> None:
    def task(call: Call):
        before = (Step("laptop_shipped", wait=True),)
        return _echo_run(call.store, call.run_id, before=before, input=call.input)

    service, base = _start(tmp_path, tasks={"onboard": task})
    try:
        body = {"task": "onboard", "run_id": "onboard-h-2", "input": {"hire_id": "h-2"}}
        first = _post(base, body, timeout=10)[1]
        signal(service.store, "onboard-h-2", "laptop_shipped", {})
        later = _post(base, {"task": "onboard", "run_id": "onboard-h-2"}, timeout=10)[1]
    finally:
        service.stop()
        clear_drain()

    assert first["status"] == "waiting"
    assert later["outputs"]["echo"] == {"hire_id": "h-2"}


def test_account_cap_stops_a_second_priced_fakellm_call(tmp_path: Path) -> None:
    path = str(tmp_path / "account.sqlite")
    model = _priced_llm()

    def once(run_id: str):
        return _note(path, run_id, model=model, spend_cap=1.0, account_cap=0.10, call_cost=0.01)

    assert once("run-a").outputs["answer"]["text"] == "Noted"
    assert len(model.requests) == 1
    status = run_status(path, "run-a", spend_cap=1.0)
    assert status.settled == 1
    assert status.charged_usd < 0.10
    with pytest.raises(BudgetExceeded, match="account spend"):
        once("run-b")
    assert len(model.requests) == 1
    assert run_status(path, "run-a", spend_cap=1.0).settled == 1
    assert [row.status for row in _spend(path, None)[0]].count("settled") == 1


def test_a_writer_policy_finishes_a_migrated_store_and_a_passed_connection_stays_open(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / "writer.sqlite")
    RunStore(path).close()
    model = _priced_llm()
    policy = Policy(spend_cap=1.0, account_cap=5.0, role="writer")
    result = _note(path, model=model, spend_cap=1.0, call_cost=0.01, policy=policy)
    assert result.outputs["answer"]["text"] == "Noted"
    assert len(model.requests) == 1
    status = run_status(path, "run-a", spend_cap=1.0)
    assert (status.settled, status.status) == (1, "done")

    raw = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    try:
        _note(path, "conn-1", connection=raw, spend_cap=1.0, call_cost=0.01)
        assert raw.execute("SELECT 1").fetchone()[0] == 1
    finally:
        raw.close()


_WRITER = Policy(spend_cap=1.0, account_cap=5.0, role="writer")
_MIGRATOR = Policy(spend_cap=1.0, role="migrator")


@pytest.mark.parametrize(
    ("given", "error", "said"),
    [
        *(
            pytest.param({"account_cap": cap}, ValueError, "account_cap must be a finite", id=name)
            for name, cap in [
                ("zero", 0),
                ("zero-float", 0.0),
                ("negative", -1.0),
                ("nan", float("nan")),
                ("bool", True),
            ]
        ),
        pytest.param({"schema": "nope-schema"}, ValueError, "schema", id="bad-schema"),
        pytest.param({"connection": 1}, TypeError, "connection", id="bad-connection"),
        pytest.param({"policy": "nope"}, TypeError, "policy", id="bad-policy"),
        pytest.param(
            {"policy": Policy(role="writer", spend_cap=1.0)},
            SchemaMismatch,
            "does not exist",
            id="writer-on-a-missing-file",
        ),
        # The rows below start on a migrated store.
        pytest.param(
            {"migrated": True, "call_cost": 0.001, "account_cap": 0.05, "policy": _WRITER},
            BudgetExceeded,
            "account spend",
            id="account-cap-under-a-looser-policy",
        ),
        pytest.param(
            {"migrated": True, "spend_cap": 0.01, "call_cost": 0.001},
            BudgetExceeded,
            "exceeds spend_cap",
            id="client-estimate-over-the-spend-cap",
        ),
        pytest.param(
            {"migrated": True, "account_cap": 0.05, "call_cost": 0.30},
            BudgetExceeded,
            r"exceeds account_cap \$0\.05",
            id="names-account-cap",
        ),
        pytest.param(
            {"migrated": True, "spend_cap": 0.05, "call_cost": 0.30},
            BudgetExceeded,
            r"exceeds spend_cap \$0\.05",
            id="names-spend-cap",
        ),
        pytest.param(
            {"migrated": True, "call_cost": 0.01, "policy": _MIGRATOR},
            PolicyError,
            "cannot write",
            id="migrator",
        ),
    ],
)
def test_a_bad_knob_or_a_refused_start_calls_no_model_and_creates_no_store(
    tmp_path: Path, given: dict, error: type, said: str
) -> None:
    path = tmp_path / "s.sqlite"
    given = {"spend_cap": 1.0, **given}
    migrated = given.pop("migrated", False)
    if migrated:
        RunStore(str(path)).close()
    model = _priced_llm()
    with pytest.raises(error, match=said) as refused:
        _note(str(path), model=model, **given)
    if error is BudgetExceeded:
        assert "KEEL" not in str(refused.value)
    assert path.exists() is migrated
    assert model.requests == []


def test_policy_reaches_the_store_and_the_ledger(tmp_path: Path, monkeypatch) -> None:
    path = str(tmp_path / "policy.sqlite")
    RunStore(path).close()
    policy = Policy(spend_cap=1.0, account_cap=2.0, role="writer")
    seen: dict[str, list] = {"store": [], "ledger": []}

    class RememberStore(RunStore):
        def __init__(self, *args, **kwargs):
            seen["store"].append(kwargs.get("policy"))
            super().__init__(*args, **kwargs)

    class RememberLedger(RunLedger):
        def __init__(self, *args, **kwargs):
            seen["ledger"].append(kwargs.get("policy"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("keel.runtime.run.Store", RememberStore)
    monkeypatch.setattr("keel.runtime.run.SpendLedger", RememberLedger)
    _note(path, "pol-1", policy=policy, spend_cap=1.0, call_cost=0.01)
    assert seen["store"] and all(item is policy for item in seen["store"])
    assert seen["ledger"] and all(item is policy for item in seen["ledger"])


def _pg(dsn: str, sql: str, *args) -> list[tuple]:
    import psycopg

    with psycopg.connect(dsn, autocommit=True) as conn:
        cursor = conn.execute(sql, args)
        return cursor.fetchall() if cursor.description else []


def _quoted(schema: str) -> str:
    from keel.store.names import quote_ident

    return quote_ident(schema, "schema")


def _pg_spend(dsn: str, schema: str, columns: str) -> list[tuple]:
    found = "SELECT 1 FROM information_schema.tables WHERE table_schema = %s AND table_name = %s"
    if not _pg(dsn, found, schema, "spend"):
        return []
    return _pg(dsn, f"SELECT {columns} FROM {_quoted(schema)}.spend")


def _pg_has_schema(dsn: str, schema: str) -> bool:
    return bool(
        _pg(dsn, "SELECT 1 FROM information_schema.schemata WHERE schema_name = %s", schema)
    )


def test_a_client_schema_keeps_spend_on_postgres_and_is_readable() -> None:
    from postgres_dsn import require_postgres

    dsn = require_postgres()
    schema, other_schema = "clk" + uuid.uuid4().hex[:8], "clb" + uuid.uuid4().hex[:8]
    try:
        had_default = _pg_has_schema(dsn, "keel")
        model = _priced_llm()
        priced = {"spend_cap": 1.0, "call_cost": 0.01}
        result = _note(dsn, model=model, schema=schema, **priced)
        assert (result.outputs["answer"]["text"], result.replayed) == ("Noted", ())
        assert len(model.requests) == 1
        spent = _pg_spend(dsn, schema, "status, cost_usd")
        assert any(row[0] == "settled" and float(row[1]) > 0 for row in spent)
        # A shared test database may already hold keel. This run
        # must not create that schema, and this run id must not settle there.
        assert _pg_has_schema(dsn, "keel") is had_default
        assert not any(row[0] == "run-a" for row in _pg_spend(dsn, "keel", "run_id"))
        status = run_status(dsn, "run-a", schema=schema, spend_cap=1.0)
        assert (status.settled, status.status) == (1, "done")
        assert _note(dsn, model=model, schema=schema, **priced).replayed == ("answer",)
        with open_readonly(dsn, schema=schema) as reader:
            assert "run-a" in [item.run_id for item in run_lines(reader)]
        other = _priced_llm("Other")
        second = _note(dsn, model=other, schema=other_schema, **priced)
        assert len(other.requests) == 1
        assert second.outputs["answer"]["text"] == "Other"
    finally:
        for one in (schema, other_schema):
            _pg(dsn, f"DROP SCHEMA IF EXISTS {_quoted(one)} CASCADE")


def _parked(store: str, *, run_id: str, **where) -> None:
    steps = (Step("answer"), Step("ok", approval=True), Step("note", wait=True))
    result = run(
        name="gate", goal="Hi", steps=steps, store=store, model=_reply, run_id=run_id, **where
    )
    assert result.status == "waiting"


def _operate(store: str, run_id: str, **where) -> None:
    from keel.errors import ApprovalRefused, RetryRefused

    _parked(store, run_id=run_id, **where)
    asked = request_of(store, run_id, "ok", **where)
    assert approve(store, run_id, "ok", by="ann", request=asked, **where)["decision"] == "approve"
    with pytest.raises(ApprovalRefused):
        deny(store, run_id, "ok", by="bob", request=asked, **where)
    _parked(store, run_id=run_id, **where)
    signal(store, run_id, "note", {"text": "hi"}, **where)
    assert run_id in due_waits(store, **where)
    assert recording(store, run_id, **where).signals["ok"]["by"] == "ann"
    label(store, run_id, "hit", by="ann", **where)
    assert [row["verdict"] for row in labels(store, run_id, **where)] == ["hit"]
    cancel_run(store, run_id, by="ops", note="stop", **where)
    assert run_report(store, run_id, **where)["status"] == "cancelled"
    with pytest.raises(RetryRefused, match="cancelled"):
        retry_from(store, run_id, "answer", by="ann", **where)


def test_operator_moves_take_a_schema_on_sqlite(tmp_path: Path) -> None:
    # SQLite has no schemas, so the knob is accepted and ignored, as on run().
    _operate(str(tmp_path / "ops.sqlite"), "ops-1", schema="ignored")


def test_operator_moves_reach_a_custom_postgres_schema() -> None:
    from postgres_dsn import require_postgres

    dsn = require_postgres()
    schema = "ops" + uuid.uuid4().hex[:8]
    try:
        had_default = _pg_has_schema(dsn, "keel")
        _operate(dsn, "ops-pg", schema=schema)
        # Without the schema, each move would open (and create) the default schema.
        assert _pg_has_schema(dsn, "keel") is had_default
    finally:
        _pg(dsn, f"DROP SCHEMA IF EXISTS {_quoted(schema)} CASCADE")


def test_a_finished_run_is_done_with_its_outputs_and_spend(tmp_path: Path) -> None:
    store = tmp_path / "r.sqlite"
    app = _app(store, Step("plan"), Step("write"), call_cost=0.01)
    first = app.run("r-1")
    assert first == RunResult(
        run_id="r-1",
        status="done",
        outputs={"plan": {"text": "plan for Ship it"}, "write": {"text": "write for Ship it"}},
        replayed=(),
        skipped=(),
        charged_usd=pytest.approx(0.02),
    )
    again = app.run("r-1")
    assert (again.status, again.replayed) == ("done", ("plan", "write"))
    assert again.charged_usd == pytest.approx(0.02)
    plan = {"name": "t", "goal": "Ship it", "steps": (Step("plan"),), "model": _model}
    by_function = run(store=str(store), run_id="r-2", **plan)
    by_app = _app(store, Step("plan")).run("r-3")
    assert by_function == RunResult("r-2", "done", {"plan": {"text": "plan for Ship it"}}, (), ())
    assert by_app == RunResult("r-3", "done", {"plan": {"text": "plan for Ship it"}}, (), ())


def test_an_approved_run_finishes_and_a_denied_or_cancelled_one_runs_nothing_after(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "r.sqlite")
    app = _app(store, Step("plan"), Step("ok", approval=True), Step("write"))
    first = app.run("r-1")
    assert first.status == "waiting"
    assert first.waiting_on is not None and first.waiting_on.request
    assert first.waiting_on == Waiting("ok", "approval", None, request=first.waiting_on.request)
    assert (list(first.outputs), first.reason) == (["plan"], "")
    approve(store, "r-1", "ok", by="lead", request=request_of(store, "r-1", "ok"))
    second = app.run("r-1")
    assert (second.status, second.waiting_on, second.replayed) == ("done", None, ("plan",))

    assert app.run("r-2").status == "waiting"
    asked = request_of(store, "r-2", "ok")
    deny(store, "r-2", "ok", by="security", note="not this week", request=asked)
    for _ in range(2):
        result = app.run("r-2")
        assert (result.status, result.reason) == ("denied", "ok denied by security: not this week")
        assert "write" not in result.outputs
    assert app.run("r-3").status == "waiting"
    cancel_run(store, "r-3", by="ops", note="no longer needed")
    result = app.run("r-3")
    assert (result.status, "write" in result.outputs) == ("cancelled", False)


def test_a_wait_carries_its_utc_deadline_and_returns_failed_past_it(tmp_path: Path) -> None:
    store = str(tmp_path / "r.sqlite")
    app = _app(store, Step("shipped", wait=True, timeout=3600))
    before = datetime.now(UTC)
    result = app.run("r-1")
    assert result.status == "waiting"
    assert result.waiting_on is not None and result.waiting_on.kind == "wait"
    deadline = result.waiting_on.deadline
    assert deadline is not None and deadline.tzinfo is not None
    assert before + timedelta(seconds=3590) < deadline < before + timedelta(seconds=3610)
    signal(store, "r-1", "shipped", {"tracking": "1Z"})
    assert app.run("r-1").outputs["shipped"] == {"tracking": "1Z"}

    late = _app(tmp_path / "late.sqlite", Step("shipped", wait=True, timeout=0)).run("r-1")
    assert (late.status, late.reason) == ("failed", "shipped timed out")


def test_refusals_still_raise_and_an_app_without_model_steps_needs_no_model(tmp_path: Path) -> None:
    send = Step("send", tool="send", system="mail")
    with pytest.raises(PermissionDenied):
        _app(tmp_path / "p.sqlite", send, tools=(Tool("send", lambda: "sent"),)).run("r-1")
    with pytest.raises(BudgetExceeded):
        _app(tmp_path / "b.sqlite", Step("plan"), spend_cap=0.01, call_cost=0.05).run("r-1")

    look = Step("look", tool="look", system="crm", access="read")
    tools = (Tool("look", lambda: "found"),)
    app = _app(tmp_path / "r.sqlite", look, tools=tools, tool_allow={"crm:read"}, model=None)
    assert app.run("r-1").outputs == {"look": {"value": "found"}}
    with pytest.raises(ValueError, match="'plan' is a model step, so pass model="):
        _app(tmp_path / "r.sqlite", Step("plan"), model=None)


_CHILD = textwrap.dedent(
    """
    import os
    import signal
    from pathlib import Path

    from keel import Step, Tool, run
    from keel.errors import LeaseHeld

    def step(name, value):
        if os.environ.get("CRASH") == name:
            Path(os.environ["READY"]).write_text(name)
            os.kill(os.getpid(), signal.SIGKILL)
        with open(os.environ["LOG"], "a", encoding="utf-8") as handle:
            handle.write(name + "\\n")
        return value

    try:
        result = run(
            name="digest",
            goal="Write a digest",
            steps=(
                Step("load", tool="load", system="calendar"),
                Step("mark", tool="mark", system="calendar"),
                Step("summarise"),
            ),
            tools=(
                Tool("load", lambda: step("load", "standup")),
                Tool("mark", lambda: step("mark", "noted")),
            ),
            store=os.environ["STORE"],
            model=lambda s: step("summarise", "Digest: " + s.goal),
            run_id=os.environ["RUN"],
            spend_cap=1.0,
            call_cost=0.01,
            lease_seconds=30,
            tool_allow=frozenset({"calendar"}),
        )
    except LeaseHeld:
        raise SystemExit(2)
    print(result.outputs["load"]["value"])
    print(result.outputs["mark"]["value"])
    print(result.outputs["summarise"]["text"])
    print("replayed=" + ",".join(result.replayed))
    """
)


def _expire_claims(store: str, run_id: str) -> None:
    """Every step claim and spend lease of ``run_id`` looks long run out."""

    with Store(store) as db, db.transaction() as conn:
        rows = conn.execute("SELECT key FROM idempotency WHERE status = 'in_progress'").fetchall()
        for row in rows:
            key = row["key"] if isinstance(row, dict) else row[0]
            if str(key).startswith(run_id + ":"):
                conn.execute(
                    "UPDATE idempotency SET lease_expires_at = ? WHERE key = ?",
                    ("1970-01-01T00:00:00+00:00", key),
                )
        conn.execute("UPDATE spend SET lease_expires_at = ? WHERE run_id = ?", ("0", run_id))


@pytest.mark.parametrize("crash_at", ["load", "mark", "summarise"])
def test_killing_each_step_finishes_once(tmp_path: Path, backend: str, crash_at: str) -> None:
    store, run_id = store_case(tmp_path, backend, "digest")
    script = tmp_path / "child.py"
    script.write_text(_CHILD)
    log, ready = tmp_path / f"{crash_at}.log", tmp_path / f"{crash_at}.ready"
    home = tmp_path / "home"
    home.mkdir()
    skip = {"CRASH", "KEEL_LIVE", "KEEL_ALLOW_NETWORK"}
    env = {key: value for key, value in os.environ.items() if key not in skip}
    env |= {"HOME": str(home), "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
    env |= {"KEEL_LEDGER_PATH": str(tmp_path / "spend.sqlite"), "STORE": store, "RUN": run_id}
    env |= {"LOG": str(log), "READY": str(ready)}

    def child(crash: str = ""):
        given = {**env, "CRASH": crash} if crash else env
        command = [sys.executable, str(script)]
        return subprocess.run(
            command, cwd=tmp_path, env=given, capture_output=True, text=True, timeout=30
        )

    killed = child(crash_at)
    assert killed.returncode < 0, killed.stderr
    assert ready.read_text() == crash_at
    held = child()
    assert held.returncode == 2, held.stdout + held.stderr

    _expire_claims(store, run_id)
    resumed = child()
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    # A kill leaves every earlier step checkpointed.
    finished = {"load": "", "mark": "load", "summarise": "load,mark"}[crash_at]
    lines = ["standup", "noted", "Digest: Write a digest", f"replayed={finished}"]
    assert resumed.stdout.splitlines() == lines
    assert log.read_text().splitlines() == ["load", "mark", "summarise"]

    replayed = child()
    assert replayed.returncode == 0, replayed.stdout + replayed.stderr
    assert replayed.stdout.splitlines()[3] == "replayed=load,mark,summarise"
    assert log.read_text().splitlines() == ["load", "mark", "summarise"]


def test_a_task_refuses_a_duplicate_step_an_unknown_tool_and_a_tool_that_is_not_callable() -> None:
    with pytest.raises(ValueError, match="duplicate step name: lookup"):
        Task("note", "Email Dana", (Step("lookup"), Step("lookup")))
    with pytest.raises(ValueError, match="duplicate step name: load"):
        _app("s.sqlite", Step("load"), Step("load"))
    with pytest.raises(ValueError, match="unknown tool: missing"):
        _app("s.sqlite", Step("load", tool="missing"), model=None)

    # Tool("send", fn, undo) must not take the undo as its approval.
    fields = [field.name for field in dataclasses.fields(Tool)]
    assert fields == ["name", "fn", "reconcile", "approval", "approval_when"]
    send = Step("send", tool="send", system="mail")
    with pytest.raises(TypeError, match="fn must be callable"):
        _app(":memory:", send, tools=(Tool("send", "Send it."),), model=None)


@pytest.mark.parametrize(
    ("store", "said"),
    [
        pytest.param("  ", "store path is required", id="blank"),
        pytest.param(".", "store path is not a file", id="a-directory"),
        pytest.param(":memory:", "cannot be :memory:", id="memory"),
        pytest.param("file:week.ics?mode=memory", "cannot be :memory:", id="memory-uri"),
        pytest.param("postgresql://", "store URI is empty", id="empty-uri"),
        pytest.param("POSTGRESQL://", "store URI is empty", id="empty-uppercase-uri"),
        pytest.param("missing/notes.sqlite", "store directory does not exist", id="no-directory"),
    ],
)
def test_a_bad_store_is_refused(tmp_path: Path, store: str, said: str) -> None:
    given = str(tmp_path / store) if store in {".", "missing/notes.sqlite"} else store
    with pytest.raises(ValueError, match=said):
        _note(given)
    with pytest.raises(ValueError, match=said):
        _app(given, Step("s"))


def test_a_store_may_be_a_path_and_an_uppercase_scheme_is_postgres(tmp_path: Path) -> None:
    from keel.store.dialect import is_postgres

    path = tmp_path / "notes.sqlite"
    assert _note(path, "path-1", call_cost=0.01).outputs["answer"]["text"] == "Noted: Write a note."
    assert _app(path, Step("s")).store == os.fspath(path)
    app = _app("POSTGRESQL://User:Secret@localhost/app", Step("s"))
    assert app.store == "postgresql://User:Secret@localhost/app"
    assert is_postgres(app.store)
    assert is_postgres("Postgres://localhost/db")


class _Priced:
    """Reports a fixed token count. The price comes from the model id."""

    provider = "anthropic"
    model = "claude-opus-4-1"

    def __init__(self, output_tokens: int = 30_000) -> None:
        self.output_tokens = output_tokens
        self.settings = type("Settings", (), {"max_output_tokens": 1024})()
        self.calls = 0

    async def complete(self, request) -> Completion:
        del request
        self.calls += 1
        done = Completion(content="billed")
        done.input_tokens = 0
        done.output_tokens = self.output_tokens
        return done


def test_run_stops_an_over_cap_client_and_awaits_one_from_a_running_loop(tmp_path: Path) -> None:
    store = str(tmp_path / "cap.sqlite")
    priced = _Priced()
    with pytest.raises(BudgetExceeded, match="exceeds spend_cap"):
        _note(store, "run-stop", model=priced, spend_cap=1.00, call_cost=0.01)
    assert priced.calls == 1
    status = run_status(store, "run-stop", spend_cap=1.00)
    assert status.charged_usd == pytest.approx(30_000 * 75 / 1_000_000)
    assert (status.over_cap, status.settled) == (True, 1)

    client = _Priced(output_tokens=1)

    async def inside() -> str:
        result = _note(store, "loop-1", model=client, spend_cap=10, call_cost=0.01)
        return str(result.outputs["answer"]["text"])

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert asyncio.run(inside()) == "billed"
    assert client.calls == 1


def test_an_unknown_crash_point_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown crash point: nowhere"), _crash_at("nowhere"):
        pass


@pytest.mark.parametrize("name", sorted(KEY_NAMESPACES | STEP_TAILS))
def test_a_key_head_or_step_tail_is_a_reserved_step_name(name: str) -> None:
    touch = (Tool("touch", lambda: "ok"),)
    with pytest.raises(ValueError, match=f"step name {name!r} is reserved"):
        _app("unused.sqlite", Step(name), name="note", goal="Write")
    with pytest.raises(ValueError, match=f"step name {name!r} is reserved"):
        _app("unused.sqlite", Step(name, tool="touch", system="crm"), tools=touch, model=None)


def _vocab(store: str, run_id: str, steps: tuple[Step, ...]):
    given = {"tools": (Tool("verify", lambda: False),), "model": _model, "tool_allow": {"crm:read"}}
    return run(name="vocab", goal="Name it", steps=steps, store=store, run_id=run_id, **given)


def _cli(*args: str) -> dict:
    out = io.StringIO()
    with redirect_stdout(out):
        assert runs_main([*args, "--json"]) == 0
    return json.loads(out.getvalue())


def test_every_surface_reports_the_status_run_returned(tmp_path: Path, backend: str) -> None:
    store, base = store_case(tmp_path, backend, "vocab")
    approval = (Step("ok", approval=True, timeout=3600),)
    ids = {case: f"{base}-{case}" for case in ("done", "waiting", "denied", "failed", "cancel")}
    results = {
        "done": _vocab(store, ids["done"], (Step("draft"),)),
        "waiting": _vocab(store, ids["waiting"], approval),
    }
    _vocab(store, ids["denied"], approval)
    deny(store, ids["denied"], "ok", by="lead", request=request_of(store, ids["denied"], "ok"))
    results["denied"] = _vocab(store, ids["denied"], approval)
    check = (Step("check", tool="verify", system="crm", access="read", check=True),)
    results["failed"] = _vocab(store, ids["failed"], check)
    _vocab(store, ids["cancel"], approval)
    cancel_run(store, ids["cancel"], by="ops", note="not needed")
    results["cancelled"] = _vocab(store, ids["cancel"], approval)

    returned = {case: result.status for case, result in results.items()}
    assert returned == {case: case for case in returned}
    # The status words are closed, and the store adds queued and running.
    assert RUN_STATUSES == ("done", "waiting", "denied", "failed", "cancelled", "interrupted")
    assert OPERATOR_STATUSES[: len(RUN_STATUSES)] == RUN_STATUSES
    assert OPERATOR_STATUSES[len(RUN_STATUSES) :] == ("queued", "running")

    service = Service(store, tasks={})
    _host, port = service.start()
    try:
        for case, result in results.items():
            run_id = result.run_id
            seen = {
                "run()": result.status,
                "run_status()": run_status(store, run_id).status,
                "runs show": _cli("show", run_id, "--store", store)["status"],
                "GET /runs/<id>": _get(f"http://127.0.0.1:{port}/runs/{run_id}")[1]["status"],
                "run_report()": run_report(store, run_id)["status"],
            }
            if backend == "sqlite":
                listed = _cli("list", "--store", store)["runs"]
                seen["runs list"] = next(row["status"] for row in listed if row["run_id"] == run_id)
                with open_readonly(store) as reader:
                    page = {row.run_id: row.status for row in run_lines(reader)}
                seen["dashboard"] = page[run_id]
            assert set(seen.values()) == {case}, (case, seen)
    finally:
        service.stop()


_STEPS = (Step("draft"), Step("ok", approval=True), Step("send"))


def _waiting_run(tmp_path: Path) -> Path:
    store = tmp_path / "runs.sqlite"
    result = run(name="t", goal="g", steps=_STEPS, model=_model, store=store, run_id="r-1")
    assert result.status == "waiting"
    return store


_CALLS = {
    "approve": lambda store: approve(
        store, "r-1", "ok", by="ada", request=request_of(store, "r-1", "ok")
    ),
    "deny": lambda store: deny(
        store, "r-1", "ok", by="ada", request=request_of(store, "r-1", "ok")
    ),
    "retry_from": lambda store: retry_from(store, "r-1", "draft", by="ada"),
    "cancel_run": lambda store: cancel_run(store, "r-1", by="ada"),
    "label": lambda store: label(store, "r-1", "hit", by="ada"),
    "labels": lambda store: labels(store, "r-1"),
    "list_runs": lambda store: list_runs(store),
    "run_report": lambda store: run_report(store, "r-1"),
    "run_status": lambda store: run_status(store, "r-1"),
    "recording": lambda store: recording(store, "r-1"),
    "due_waits": lambda store: due_waits(store),
    "replay": lambda store: replay(
        store, "r-1", name="t", goal="g", steps=_STEPS, into=Path(store).parent / "into.sqlite"
    ),
}


@pytest.mark.parametrize("name", sorted(_CALLS))
def test_a_missing_store_raises_unknown_store_and_is_not_created(tmp_path: Path, name: str) -> None:
    missing = tmp_path / "typo.sqlite"
    with pytest.raises(UnknownStore, match="no such store") as caught:
        _CALLS[name](missing)
    assert isinstance(caught.value, FileNotFoundError)
    assert isinstance(caught.value, KeelError)
    with pytest.raises(UnknownStore):
        _CALLS[name](str(missing))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "name", sorted(set(_CALLS) - {"deny", "retry_from", "cancel_run", "replay"})
)
def test_each_call_takes_a_path_object(tmp_path: Path, name: str) -> None:
    _CALLS[name](_waiting_run(tmp_path))


def test_the_writing_calls_take_a_path_object(tmp_path: Path) -> None:
    store = _waiting_run(tmp_path)
    signal(store, "r-1", "other", {"n": 1})
    denied = deny(store, "r-1", "ok", by="ada", request=request_of(store, "r-1", "ok"))
    assert denied["decision"] == "deny"
    again = run(name="t", goal="g", steps=_STEPS, model=_model, store=store, run_id="r-1")
    assert again.status == "denied"
    assert retry_from(store, "r-1", "ok", by="ada")["step"] == "ok"
    assert cancel_run(store, "r-1", by="ada")["by"] == "ada"
    into = tmp_path / "replay.sqlite"
    assert replay(store, "r-1", steps=_STEPS[:1], into=into, name="t", goal="g").status == "done"


def test_the_cli_says_no_such_store_for_every_command(tmp_path: Path, capsys) -> None:
    missing = str(tmp_path / "typo.sqlite")
    request = ["--by", "ada", "--request", "5f0c2a9e41b7"]
    commands = (
        ["list"],
        ["show", "r-1"],
        ["report", "r-1"],
        ["due"],
        ["approve", "r-1", "ok", *request],
        ["deny", "r-1", "ok", *request],
        ["retry", "r-1", "draft", "--by", "ada"],
        ["label", "r-1", "hit", "--by", "ada"],
        ["cancel", "r-1", "--by", "ada"],
    )
    for command in commands:
        assert runs_main([*command, "--store", missing]) == 1, command
        assert capsys.readouterr().err.startswith("no such store: "), command
    assert not Path(missing).exists()


def test_every_exception_keel_defines_is_a_keel_error_exported_from_errors() -> None:
    classes = []
    for info in pkgutil.walk_packages(keel.__path__, "keel."):
        if info.name.startswith("keel.temporal"):
            continue
        try:
            module = importlib.import_module(info.name)
        except MissingExtra:
            # An agent SDK adapter whose SDK is not installed here. Where it is, it is read.
            continue
        classes += [
            value
            for value in vars(module).values()
            if isinstance(value, type)
            and issubclass(value, Exception)
            and value.__module__ == info.name
            and not value.__name__.startswith("_")
            # ServeError carries an HTTP status inside the server and never reaches a caller.
            and value.__name__ != "ServeError"
        ]
    assert len(classes) > 30
    assert [cls for cls in classes if not issubclass(cls, KeelError)] == []
    for name in keel.__all__:
        value = getattr(keel, name)
        if isinstance(value, type) and issubclass(value, BaseException):
            assert value.__module__ == "keel.errors", name


class _Location:
    def __init__(self, path: Path) -> None:
        self._path = str(path)

    def __fspath__(self) -> str:
        return self._path


def test_wrap_the_sdk_wrappers_the_layers_and_durable_tool_take_a_pathlike_store(
    tmp_path: Path,
) -> None:
    request = CompletionRequest(messages=[Message(role="user", content="hi")], step="plan")
    location = _Location(tmp_path / "wrapped.sqlite")
    with wrap(
        FakeLLM([ScriptedTurn(content="a plan")]), spend_cap=0.5, store=location, run_id="r1"
    ) as wrapped:
        assert asyncio.run(wrapped.complete(request)).content == "a plan"
    assert os.path.isfile(location)
    assert run_status(location, "r1").spend_cap == 0.5

    def create(**kwargs: object) -> None:
        raise AssertionError("no call is made")

    anthropic = SimpleNamespace(messages=SimpleNamespace(create=create))
    openai = SimpleNamespace(responses=SimpleNamespace(create=create))
    with wrap_messages(anthropic, store=location, spend_cap=0.5, run_id="a"):
        pass
    with wrap_openai(openai, store=location, spend_cap=0.5, run_id="b"):
        pass

    layered = _Location(tmp_path / "layers.sqlite")
    layers = [cap(0.5, store=layered), retry(), checkpoint(layered), trace(layered)]
    model = FakeLLM([ScriptedTurn(content="a plan")])
    with wrap_model(model, middleware=layers, run_id="r1") as wrapped:
        assert asyncio.run(wrapped.complete(request)).content == "a plan"
    layers = [cap(0.5), retry(), checkpoint(), trace()]
    with wrap_model(FakeLLM([]), middleware=layers, run_id="r1", store=layered) as again:
        # The checkpoint in the file answers: the script is empty.
        assert asyncio.run(again.complete(request)).content == "a plan"
    assert {"cap", "retry", "checkpoint", "trace", "wrap", "wrap_model"} <= set(middleware.__all__)
    assert all(hasattr(middleware, name) for name in middleware.__all__)
    assert isinstance(REQUIRED, Required)
    assert repr(REQUIRED) == "REQUIRED"

    tooled = _Location(tmp_path / "tool.sqlite")
    calls: list[str] = []

    @durable_tool(store=tooled, run_id="r1")
    def lookup(account: str) -> str:
        calls.append(account)
        return account.upper()

    assert lookup("acme") == "ACME"
    assert calls == ["acme"]
    with Store(tooled, migrate="verify") as db:
        row = db.fetchone("SELECT COUNT(*) AS n FROM idempotency")
    assert row is not None and row["n"] >= 1


def test_a_three_day_approval_wait_is_tested_in_milliseconds(tmp_path: Path) -> None:
    store = tmp_path / "test.sqlite"
    steps = (Step("manager_ok", approval=True, timeout=3 * 86400), Step("grant"))
    app = _app(store, *steps, name="access")
    began = time.monotonic()

    with fake_clock() as clock:
        assert app.run("r-1").status == "waiting"
        clock.advance(days=2, hours=23)
        assert app.run("r-1").status == "waiting"
        assert due_waits(store) == []
        clock.advance(hours=1, seconds=1)
        assert run_status(store, "r-1").ready is True
        assert due_waits(store) == ["r-1"]
        assert app.run("r-1").status == "failed"
    # Any bound far under three days will do: this one no busy machine reaches.
    assert time.monotonic() - began < 60

    # An approval given on day two is in time.
    with fake_clock(datetime(2027, 3, 1, 9, tzinfo=UTC)) as clock:
        assert app.run("r-2").status == "waiting"
        clock.advance(days=2)
        asked = request_of(store, "r-2", "manager_ok")
        approve(store, "r-2", "manager_ok", by="dana", request=asked)
        assert tick({"access": app}) == [Ticked("r-2", "access", "done")]
        steps = run_report(store, "r-2")["steps"]
    decided = [step["wait"] for step in steps if step["kind"] == "approval"]
    assert decided[0].startswith("approved by dana at 2027-03-03 09:00")


def test_the_fake_clock_starts_where_told_refuses_bad_times_and_gives_the_wall_clock_back() -> None:
    start = datetime(2027, 3, 1, 9, tzinfo=UTC)

    with fake_clock(start) as clock:
        assert isinstance(clock, FakeClock)
        first = clock.now()
        assert start <= first < start + timedelta(seconds=5)
        assert utcnow() >= first
        assert clock.advance(90) >= start + timedelta(seconds=90)
        assert clock.advance(minutes=1, hours=1) >= start + timedelta(hours=1, seconds=150)
        moved = clock.move_to(datetime(2027, 6, 1, 18, tzinfo=timezone(timedelta(hours=9))))
        assert moved.utcoffset() == timedelta(0)
        nine = datetime(2027, 6, 1, 9, tzinfo=UTC)
        assert nine <= utcnow() < nine + timedelta(minutes=1)

    assert abs(utcnow() - datetime.now(UTC)) < timedelta(seconds=5)
    assert {"FakeClock", "fake_clock"} <= set(keel.testing.__all__)
    assert "three days is tested in" in (keel.testing.__doc__ or "")
    with pytest.raises(RuntimeError), fake_clock(datetime(2031, 1, 1, tzinfo=UTC)):
        with fake_clock(datetime(2032, 1, 1, tzinfo=UTC)):
            assert utcnow().year == 2032
        assert utcnow().year == 2031
        raise RuntimeError("stop")
    assert abs(utcnow() - datetime.now(UTC)) < timedelta(seconds=5)

    with pytest.raises(ValueError, match="has no timezone"), fake_clock(datetime(2027, 3, 1)):
        pass
    with fake_clock() as clock:
        with pytest.raises(ValueError, match="has no timezone"):
            clock.move_to(datetime(2027, 3, 1))
        with pytest.raises(TypeError, match="set to a datetime"):
            clock.move_to("2027-03-01")  # type: ignore[arg-type]  # the wrong type on purpose
        with pytest.raises(ValueError, match="moves the clock forward"):
            clock.advance(-1)


def test_an_early_signal_does_not_make_a_run_appear_and_is_delivered_when_it_starts(
    tmp_path: Path, capsys
) -> None:
    store = str(tmp_path / "runs.sqlite")
    run(name="t", goal="g", steps=(Step("a"),), model=_model, store=store, run_id="real")
    signal(store, "ghost", "x", {"a": 1})

    assert run_status(store, "ghost").status is None
    assert [row["run_id"] for row in list_runs(store)] == ["real"]
    with open_readonly(store) as reader:
        assert [item.run_id for item in run_lines(reader)] == ["real"]
    assert [row["run_id"] for row in _cli("list", "--store", store)["runs"]] == ["real"]
    for command in ("show", "report"):
        assert runs_main([command, "ghost", "--store", store]) == 1
        assert "no such run: ghost" in capsys.readouterr().err
    for run_id in ("never-existed", "ghost"):
        with pytest.raises(UnknownRun, match=run_id):
            run_report(store, run_id)
    with pytest.raises(UnknownRun):
        label(store, "ghost", "hit", by="ada")
    with pytest.raises(CancelRefused, match="not in this store"):
        cancel_run(store, "ghost", by="ada")
    assert run_status(store, "ghost").status is None

    signal(store, "later", "go", {"ok": True})
    result = run(name="t", goal="g", steps=(Step("go", wait=True),), store=store, run_id="later")
    assert (result.status, result.outputs["go"]) == ("done", {"ok": True})


@pytest.mark.parametrize("queue", [False, True])
def test_get_of_an_unknown_run_is_404_with_and_without_the_queue(
    tmp_path: Path, queue: bool
) -> None:
    service, base = _start(tmp_path, queue=queue)
    try:
        signal(service.store, "ghost", "x", 1)
        for run_id in ("never-existed", "ghost"):
            status, raw = _call(f"{base}/runs/{run_id}")
            assert (status, json.loads(raw)) == (404, {"error": "not found"}), raw
            status, raw = _call(f"{base}/runs/{run_id}/report")
            assert status == 404, raw
    finally:
        service.stop()
