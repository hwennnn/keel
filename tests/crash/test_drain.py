"""A draining worker finishes or hands back what it holds, and starts nothing new."""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from temporalio import activity
from temporalio.client import WorkflowFailureError
from temporalio.exceptions import ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker as TemporalWorker
from tests.race import Worker, until
from tests.serve_support import (
    _TOKEN,
    _bearer,
    _call,
    _exchange,
    _free_port,
    _get,
    _has_reserved,
    _kill_proc,
    _pool,
    _popen_serve,
    _post,
    _reserved_count,
    _start,
    _stop_proc,
    _wait_ready,
)
from tests.serve_tasks import DemoService as Service
from tests.support import store_case
from tests.temporal_support import Model, attempts_of, make_app, queue

import keel.runtime.control as control
import keel.runtime.model_step as model_step
from keel import (
    App,
    FakeMessages,
    LeaseHeld,
    Retry,
    ScriptedTurn,
    Step,
    Tool,
    cancel_run,
    current_attempt,
    durable_tool,
    run,
    run_report,
    run_status,
    start_run,
    tick,
    wrap_messages,
)
from keel._clock import with_retry_clock
from keel.ops.cli import main as runs_main
from keel.ops.readmodel import load_graph
from keel.runtime.control import operator_status, record_cap
from keel.runtime.drain import (
    Drained,
    clear_drain,
    clear_stop,
    drain_seconds,
    draining,
    grace_expired,
    request_drain,
    request_stop,
)
from keel.serve.app import Call
from keel.serve.app import Service as PlainService
from keel.spend.ledger import HOLD_PROVIDER
from keel.store import renewal
from keel.store.db import Store
from keel.temporal import RunWorkflow, build_worker, start_task, worker
from keel.temporal.workflow import ATTEMPT, DELIVER, RunOutcome, RunRequest

_ROOT = Path(__file__).resolve().parents[2]
_BOUND = 1.0
# Starting a run opens the store and, on Postgres, several connections; this only guards a hang.
_START = 30.0


@pytest.fixture(autouse=True)
def _no_leftover_drain():
    clear_drain()
    clear_stop()
    yield
    clear_drain()
    clear_stop()


class _NotDrained(BaseException):
    """The drain flag did not arrive. A model or tool retry must not catch this."""


def _until_drained(ready=draining, message: str = "drain did not start") -> None:
    if not until(ready, _BOUND, step=0.005):
        raise _NotDrained(message)


class _Clock:
    """Retry time that never blocks: each backoff sleep runs ``during_sleep`` instead."""

    def __init__(self, during_sleep=lambda: None) -> None:
        self.now = 0.0
        self.slept: list[float] = []
        self.during_sleep = during_sleep

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds
        self.during_sleep()


def _app(store: str, reply, steps: tuple[str, ...] = ("one", "two")) -> App:
    return App(
        name="drain",
        goal="note",
        steps=tuple(Step(name) for name in steps),
        spend_cap=1.0,
        tools=(),
        store=store,
        model=reply,
        call_cost=0.25,
        lease_seconds=30.0,
    )


def _surfaces(store: str, run_id: str) -> tuple:
    """Raw operator status, the CLI word, and the dashboard word."""

    with Store(store, policy=None) as reader:
        word = operator_status(reader, run_id)
        graph = load_graph(reader, run_id)
    drawn = graph.nodes[0].status if graph.nodes else ""
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = runs_main(["show", run_id, "--store", store, "--json"])
    assert code == 0, buf.getvalue()
    return word, str(json.loads(buf.getvalue())["status"]), drawn


_INTERRUPTED = ("interrupted",) * 3


def _holds(store: str, run_id: str) -> int:
    with Store(store, policy=None) as db:
        row = db.fetchone(
            "SELECT COUNT(*) AS n FROM spend WHERE run_id = ? AND provider = ? "
            "AND status = 'reserved'",
            (run_id, HOLD_PROVIDER),
        )
    return 0 if row is None else int(row["n"])


def _assert_handed_off(store: str, run_id: str) -> None:
    assert run_status(store, run_id, spend_cap=1.0).reserved == 0
    assert _holds(store, run_id) == 0
    assert _surfaces(store, run_id) == _INTERRUPTED


def _assert_spend(store: str, run_id: str, clean_id: str) -> None:
    got = run_status(store, run_id, spend_cap=1.0)
    clean = run_status(store, clean_id, spend_cap=1.0)
    assert got.reserved == 0
    assert got.settled_usd == pytest.approx(clean.settled_usd)
    assert got.charged_usd == pytest.approx(clean.charged_usd)
    assert _holds(store, run_id) == 0


@pytest.mark.parametrize("mid_call", [False, True], ids=["at-a-step-boundary", "mid-call"])
def test_sigterm_hands_the_run_on_and_the_next_worker_continues(
    tmp_path: Path, backend: str, mid_call: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "drained")
    clean_id = store_case(tmp_path, backend, "drained-clean")[1]
    _app(store, lambda step: step.step).run(clean_id)
    effects: list[str] = []
    inside = threading.Event()

    def reply(step) -> str:
        name = ("one", "two")[len(effects)]
        if name == "one" and mid_call:
            inside.set()
            _until_drained(message="drain did not start before the in-flight call returned")
        effects.append(name)
        if name == "one" and not mid_call:
            request_drain()
        return name

    first = Worker(_app(store, reply).run, run_id)
    if mid_call:
        assert inside.wait(_START), "the in-flight call did not start"
        request_drain()

    assert first.result(_BOUND + 1 if mid_call else _START).status == "interrupted"
    assert effects == ["one"]
    _assert_handed_off(store, run_id)
    clear_drain()
    again = _app(store, reply).run(run_id)
    assert (again.status, again.replayed) == ("done", ("one",))
    assert effects == ["one", "two"]
    _assert_spend(store, run_id, clean_id)


def test_sigterm_past_the_grace_bills_the_call_that_returned(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The process is alive, so the provider was paid: the row is settled with the reply and no
    # checkpoint is stored. The next worker replays the reply without calling the model again.
    monkeypatch.setenv("KEEL_DRAIN_SECONDS", "0.2")
    store, run_id = store_case(tmp_path, backend, "late")
    clean_id = store_case(tmp_path, backend, "late-clean")[1]
    _app(store, lambda step: "one", steps=("one",)).run(clean_id)
    inside = threading.Event()
    calls = {"n": 0}

    def reply(step) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            inside.set()
            _until_drained(grace_expired, "the grace period did not end")
        return "late"

    late = Worker(_app(store, reply, steps=("one",)).run, run_id)
    assert inside.wait(_START), "the in-flight call did not start"
    request_drain()

    result = late.result(_BOUND + 1)
    assert result.status == "interrupted"
    assert "one" not in result.outputs
    _assert_spend(store, run_id, clean_id)
    assert _surfaces(store, run_id) == _INTERRUPTED
    clear_drain()
    again = _app(store, reply, steps=("one",)).run(run_id)
    assert (again.status, again.outputs["one"]["text"], calls["n"]) == ("done", "late", 1)
    _assert_spend(store, run_id, clean_id)


def _retry_tool(store: str, run_id: str, effects: list[str], clock: _Clock):
    record_cap(store, run_id, 1.0)

    def fn(note: str) -> str:
        if current_attempt() == 1:
            raise TimeoutError("later")
        effects.append(note)
        return "ok"

    retry = with_retry_clock(Retry(max_attempts=3, backoff=30), clock)
    return durable_tool(fn, store=store, run_id=run_id, name="notify", cost=0.25, retry=retry)


def test_sigterm_during_backoff_wakes_and_releases(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "backoff")
    clean_id = store_case(tmp_path, backend, "backoff-clean")[1]
    clean: list[str] = []
    assert _retry_tool(store, clean_id, clean, _Clock())("note") == "ok"
    assert clean == ["note"]
    in_sleep = threading.Event()

    def park() -> None:
        in_sleep.set()
        _until_drained(message="drain did not wake the backoff")

    effects: list[str] = []
    tool = Worker(_retry_tool(store, run_id, effects, _Clock(park)), "note")
    assert in_sleep.wait(_BOUND), "the retry did not reach its backoff"
    request_drain()

    with pytest.raises(Drained):
        tool.result(_BOUND + 1)
    assert effects == []
    assert _holds(store, run_id) == 0
    assert run_status(store, run_id, spend_cap=1.0).reserved == 0
    assert _surfaces(store, run_id) == _INTERRUPTED
    clear_drain()
    again = _Clock()
    assert _retry_tool(store, run_id, effects, again)("note") == "ok"
    assert again.slept == []
    assert effects == ["note"]
    _assert_spend(store, run_id, clean_id)


def test_a_resume_clears_the_queued_mark(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "resume")
    clean_id = store_case(tmp_path, backend, "resume-clean")[1]
    three = ("one", "two", "three")
    _app(store, lambda step: "ok", steps=three).run(clean_id)
    effects: list[str] = []
    mid: dict[str, tuple] = {}

    def reply(step) -> str:
        name = three[len(effects)]
        if name == "two":
            mid["surfaces"] = _surfaces(store, run_id)
        effects.append(name)
        if name in {"one", "two"}:
            request_drain()
        return name

    app = _app(store, reply, steps=three)
    assert app.run(run_id).status == "interrupted"
    assert _surfaces(store, run_id) == _INTERRUPTED
    clear_drain()
    assert app.run(run_id).status == "interrupted"
    assert mid["surfaces"] == ("running",) * 3
    assert _surfaces(store, run_id) == _INTERRUPTED
    clear_drain()
    assert app.run(run_id).status == "done"
    assert effects == list(three)
    assert _surfaces(store, run_id) == _surfaces(store, clean_id)


def test_drain_seconds_defaults_to_25(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEEL_DRAIN_SECONDS", raising=False)
    assert drain_seconds() == 25


def _worker_proc(store: str, run_id: str, effects: Path, mode: str, ready: Path | None = None):
    env = {**os.environ, "PYTHONPATH": str(_ROOT / "src"), "KEEL_DRAIN_SECONDS": "5"}
    args = [store, run_id, str(effects), mode, *([str(ready)] if ready else [])]
    return subprocess.Popen(
        [sys.executable, str(_ROOT / "tests" / "drain_worker.py"), *args], cwd=_ROOT, env=env
    )


def _resume_proc(store: str, run_id: str, effects: Path) -> None:
    proc = _worker_proc(store, run_id, effects, "resume")
    assert proc.wait(timeout=15) == 0


def _signalled(proc: subprocess.Popen, ready: Path, *signals: int) -> int:
    """Send ``signals`` once the worker is inside its call; return its exit code."""

    try:
        assert until(lambda: ready.is_file() and ready.stat().st_size > 0, _BOUND + 1), (
            "the worker did not reach the call"
        )
        for index, signum in enumerate(signals):
            if index:
                time.sleep(0.05)
            proc.send_signal(signum)
        try:
            return proc.wait(timeout=_BOUND + 1)
        except subprocess.TimeoutExpired as exc:
            raise AssertionError("the signal did not end the worker") from exc
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_a_real_process_receives_sigterm(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "sig")
    clean_id = store_case(tmp_path, backend, "sig-clean")[1]
    effects, clean_effects = tmp_path / "call.effects", tmp_path / "clean.effects"
    _resume_proc(store, clean_id, clean_effects)
    ready = tmp_path / "call.ready"

    code = _signalled(_worker_proc(store, run_id, effects, "call", ready), ready, signal.SIGTERM)

    assert code == 0, f"SIGTERM exited {code}"
    assert effects.read_text().splitlines() == ["one"]
    assert run_status(store, run_id, spend_cap=1.0).reserved == 0
    assert _surfaces(store, run_id) == _INTERRUPTED
    _resume_proc(store, run_id, effects)
    assert effects.read_text().splitlines() == ["one", "two"]
    assert effects.read_text() == clean_effects.read_text()
    _assert_spend(store, run_id, clean_id)


def test_a_second_signal_exits_now(tmp_path: Path) -> None:
    effects, ready = tmp_path / "second.effects", tmp_path / "second.ready"
    proc = _worker_proc(str(tmp_path / "second.sqlite"), "second", effects, "second", ready)

    code = _signalled(proc, ready, signal.SIGTERM, signal.SIGTERM)

    assert code == 128 + signal.SIGTERM, f"the second signal exited {code}"
    assert not effects.exists() or effects.read_text() == ""


def test_importing_keel_or_the_crash_example_installs_no_stop_handler() -> None:
    code = (
        "import signal\n"
        "before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)\n"
        "import keel, keel.runtime.drain, examples.crash_resume\n"
        "after = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)\n"
        "assert after == before, after\n"
    )
    path = os.pathsep.join(map(str, (_ROOT, _ROOT / "src")))
    subprocess.run(
        [sys.executable, "-c", code], check=True, cwd=_ROOT, env={**os.environ, "PYTHONPATH": path}
    )


def test_the_first_drain_mark_of_a_call_has_a_bounded_lock_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bounds: list[float | None] = []
    real = control.mark_draining

    def spy(*args: Any, **kwargs: Any) -> Any:
        bounds.append(renewal.lock_deadline())
        return real(*args, **kwargs)

    monkeypatch.setattr(control, "mark_draining", spy)
    # A drain the model step sees from its first look; the run's step boundary does not.
    monkeypatch.setattr(model_step, "draining", lambda: True)
    _app(str(tmp_path / "drain.sqlite"), lambda step: step.goal, steps=("only",)).run("r")
    # Bounded by one beat (a third of the lease), not the flat wait.
    assert bounds and bounds[0] is not None


class _Directory:
    def __init__(self) -> None:
        self.calls = 0
        self.on_call = lambda: None

    def read(self) -> dict:
        self.calls += 1
        self.on_call()
        raise TimeoutError("directory timed out")


def _onboard(store: str, run_id: str, directory: _Directory, clock: _Clock, **kwargs):
    retry = with_retry_clock(Retry(max_attempts=5, backoff=2.0), clock)
    steps = kwargs.pop(
        "steps", (Step("read_hire", tool="read", system="hr", access="read", retry=retry),)
    )
    return run(
        name="onboard",
        goal="Onboard Sam Lee",
        steps=steps,
        tools=(Tool("read", directory.read),),
        store=store,
        run_id=run_id,
        tool_allow={"hr"},
        **kwargs,
    )


@pytest.mark.parametrize(
    ("ask", "status"),
    [
        pytest.param("cancel", "cancelled", id="cancel"),
        pytest.param("drain", "interrupted", id="drain"),
        pytest.param("stop", "interrupted", id="stop"),
    ],
)
def test_a_stop_during_the_backoff_starts_no_further_try(
    tmp_path: Path, backend: str, ask: str, status: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"backoff-{ask}")
    directory = _Directory()
    asks = {
        "cancel": lambda: cancel_run(store, run_id, by="ops", note="offer withdrawn"),
        "drain": request_drain,
        "stop": request_stop,
    }
    clock = _Clock(asks[ask])

    result = _onboard(store, run_id, directory, clock)

    assert (result.status, directory.calls, clock.slept) == (status, 1, [2.0])
    assert run_status(store, run_id).status == status
    if ask == "cancel":
        tries = run_report(store, run_id)["steps"][0]["attempts"]
        assert [(t["cause"], t["outcome"]) for t in tries] == [("first", "error")]


def test_a_cancel_stored_before_the_backoff_skips_the_sleep(tmp_path: Path) -> None:
    store = str(tmp_path / "run.sqlite")
    directory = _Directory()
    directory.on_call = lambda: cancel_run(store, "onboard-1", by="ops", allow_unknown=True)
    clock = _Clock()

    result = _onboard(store, "onboard-1", directory, clock)

    assert (result.status, directory.calls, clock.slept) == ("cancelled", 1, [])


def test_a_cancel_ends_a_model_steps_retries(tmp_path: Path) -> None:
    store = str(tmp_path / "run.sqlite")
    asked: list[str] = []

    def model(step) -> str:
        asked.append(step.step)
        raise ConnectionError("provider reset the connection")

    clock = _Clock(lambda: cancel_run(store, "onboard-1", by="ops"))
    retry = with_retry_clock(Retry(max_attempts=5, backoff=2.0), clock)

    result = _onboard(
        store, "onboard-1", _Directory(), clock, steps=(Step("welcome", retry=retry),), model=model
    )

    assert (result.status, asked) == ("cancelled", ["welcome"])


def test_retries_go_on_when_nothing_asks_the_run_to_stop(tmp_path: Path) -> None:
    directory = _Directory()
    clock = _Clock()

    with pytest.raises(TimeoutError):
        _onboard(str(tmp_path / "run.sqlite"), "onboard-1", directory, clock)

    assert (directory.calls, clock.slept) == (5, [2.0, 2.0, 2.0, 2.0])


def test_shutdown_drains_the_in_flight_run(tmp_path: Path) -> None:
    inside = threading.Event()
    calls = {"n": 0}

    def model(step) -> str:
        calls["n"] += 1
        inside.set()
        until(draining, 4.0, step=0.02)
        return "one"

    def execute(call):
        return run(
            name="note",
            goal="Hi",
            steps=(Step("one"), Step("two")),
            store=call.store,
            model=model,
            run_id=call.run_id,
            spend_cap=call.spend_cap,
            schema=call.schema,
            call_cost=0.01,
        )

    service, base = _start(tmp_path, tasks={"slow": execute})
    try:
        post = Worker(_post, base, {"task": "slow", "run_id": "drain-1"}, 8)
        assert inside.wait(5)
        service.stop()
        status, body = post.result(5)
        assert (status, body["status"], calls["n"]) == (503, "interrupted", 1)
        assert run_status(service.store, "drain-1", spend_cap=1.0).settled == 1
    finally:
        service.stop()


def test_an_idle_keepalive_does_not_block_sigterm(tmp_path: Path) -> None:
    port = _free_port()
    proc = _popen_serve(tmp_path / "idle.sqlite", port)
    sock: socket.socket | None = None
    try:
        assert _wait_ready(proc)
        sock = socket.create_connection(("127.0.0.1", port), timeout=2)
        sock.settimeout(2)
        sock.sendall(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n")
        assert b"200" in sock.recv(4096)
        proc.send_signal(signal.SIGTERM)
        # The connection stays open until the finally below: a server that waited for it to
        # close would still be here.
        proc.wait(timeout=20)
        assert proc.returncode == 0
    finally:
        if sock is not None:
            sock.close()
        _kill_proc(proc)


def test_a_second_signal_exits_immediately(tmp_path: Path) -> None:
    store = tmp_path / "force.sqlite"
    port = _free_port()
    proc = _popen_serve(store, port)
    post = None
    try:
        assert _wait_ready(proc)
        body = {"task": "slow", "run_id": "force-1", "input": {"sleep": 20}}
        post = Worker(_post, f"http://127.0.0.1:{port}", body, 10)
        assert until(lambda: _has_reserved(store), 8, step=0.05), "the step did not reserve"
        proc.send_signal(signal.SIGTERM)
        base = f"http://127.0.0.1:{port}"
        assert until(lambda: _pool(base)[1].get("draining") is True, 8, step=0.05)
        # The step sleeps for 20 seconds, and the first signal alone waits for it.
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)
        assert proc.returncode == 128 + signal.SIGTERM
    finally:
        if post is not None:
            post.thread.join(2)
        _kill_proc(proc)


@pytest.mark.parametrize(
    ("signum", "token", "sleep"),
    [
        pytest.param(signal.SIGTERM, None, 3, id="sigterm"),
        pytest.param(signal.SIGINT, None, 3, id="sigint"),
        pytest.param(signal.SIGTERM, _TOKEN, 4, id="sigterm-authenticated"),
    ],
)
def test_a_signal_settles_the_in_flight_step_and_the_next_server_replays_it(
    tmp_path: Path, signum: int, token: str | None, sleep: int
) -> None:
    store = tmp_path / "sig.sqlite"
    headers = _bearer() if token else None
    port = _free_port()
    proc = _popen_serve(store, port, token=token)
    try:
        banner = _wait_ready(proc)
        assert banner
        assert _TOKEN.encode() not in banner
        body = {"task": "slow", "run_id": "sig-1", "input": {"sleep": sleep}}
        post = Worker(_post, f"http://127.0.0.1:{port}", body, 15, headers)
        assert until(lambda: _has_reserved(store), 8, step=0.05), "the step did not reserve"
        proc.send_signal(signum)
        status, answer = post.result(15)
        proc.wait(timeout=15)
        err = proc.stderr.read() if proc.stderr is not None else b""
        out = proc.stdout.read() if proc.stdout is not None else b""
        assert proc.returncode == 0
        assert b"Traceback" not in err
        assert b"KeyboardInterrupt" not in err
        assert _TOKEN.encode() not in err + out
        assert (status, answer["status"]) == (503, "interrupted")
        assert "answer" not in answer["replayed"]
        assert run_status(str(store), "sig-1", spend_cap=1.0).settled == 1
        assert _reserved_count(store) == 0
    finally:
        _stop_proc(proc)
        clear_drain()
    again = _free_port()
    resumed = _popen_serve(store, again, token=token)
    try:
        assert _wait_ready(resumed)
        body = {"task": "note", "run_id": "sig-1", "input": {}}
        status, answer = _post(f"http://127.0.0.1:{again}", body, timeout=10, headers=headers)
        assert status == 200
        assert "answer" in answer["replayed"]
        assert run_status(str(store), "sig-1", spend_cap=1.0).settled == 1
    finally:
        _stop_proc(resumed)


def test_a_stopped_server_does_not_leave_the_next_one_draining(tmp_path: Path) -> None:
    path = str(tmp_path / "restart.sqlite")
    first = Service(path)
    first.start()
    first.stop()
    service = Service(path, queue=True, workers=1)
    _host, port = service.start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert _post(base, {"task": "note", "run_id": "next", "input": {}})[0] == 202

        def finished() -> bool:
            body = _get(f"{base}/runs/next")[1]
            return body.get("status") == "done" and body.get("settled") == 1

        assert until(finished, 8, step=0.05)
    finally:
        service.stop()


def test_a_signal_drain_survives_start_and_stop(tmp_path: Path) -> None:
    request_drain()
    service = Service(str(tmp_path / "signal.sqlite"))
    service.start()
    service.stop()
    assert draining()


def test_a_worker_that_outlives_stop_does_not_start_another_step(tmp_path: Path) -> None:
    started, release = threading.Event(), threading.Event()
    steps = {"n": 0}

    def execute(call):
        def model(text: str) -> str:
            steps["n"] += 1
            if steps["n"] == 1:
                started.set()
                release.wait(30)
            return f"Noted: {text}"

        return run(
            name="note",
            goal="slow",
            steps=(Step("answer"), Step("next")),
            store=call.store,
            model=model,
            run_id=call.run_id,
            spend_cap=call.spend_cap,
            account_cap=call.account_cap,
            schema=call.schema,
            call_cost=0.01,
            lease_seconds=call.lease_seconds,
        )

    service = Service(str(tmp_path / "outlive.sqlite"), queue=True, workers=1)
    service.tasks["slow"] = execute
    service._worker_join_seconds = 0.0
    _host, port = service.start()
    try:
        assert _post(f"http://127.0.0.1:{port}", {"task": "slow", "run_id": "long"})[0] == 202
        assert started.wait(8)
        service.stop()
        assert draining()
        release.set()

        def quiet() -> bool:
            with service._worker_guard:
                workers = list(service._workers)
            return not any(worker.is_alive() for worker in workers)

        assert until(quiet, 8, step=0.05)
        assert steps["n"] == 1
        assert draining()
    finally:
        release.set()


def test_a_finished_drain_refuses_the_next_connection(tmp_path: Path) -> None:
    service = Service(str(tmp_path / "closed.sqlite"))
    _host, port = service.start()
    threading.Thread(target=service._stop_when_draining, daemon=True).start()

    def refused() -> bool:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return False
        except ConnectionRefusedError:
            return True
        except OSError:
            return False

    try:
        request_drain()
        assert until(refused, 1.0, step=0)
    finally:
        service.stop()


def test_reads_stay_up_during_drain_until_the_listener_closes(tmp_path: Path) -> None:
    service = Service(str(tmp_path / "reads.sqlite"), queue=True, workers=1)
    started, release = threading.Event(), threading.Event()
    note = service.tasks["note"]

    def held(call):
        started.set()
        release.wait(30)
        return note(call)

    service.tasks["hold"] = held
    _host, port = service.start()
    threading.Thread(target=service._stop_when_draining, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert _post(base, {"task": "hold", "run_id": "fly", "input": {}})[0] == 202
        assert started.wait(8)
        request_drain()
        assert until(lambda: _pool(base)[1].get("draining") is True, 8, step=0.05)
        # Several watcher ticks: a listener that closes early fails here.
        held_until = time.monotonic() + 0.5
        while time.monotonic() < held_until:
            assert _call(base + "/")[0] == 200
            assert _pool(base)[1].get("busy") == 1
            time.sleep(0.05)
        pool, pool_body, _headers = _pool(base)
        assert (pool, pool_body["draining"]) == (200, True)
        status_code, status_body = _get(f"{base}/runs/fly")
        assert (status_code, status_body["run_id"]) == (200, "fly")
        late, late_body = _post(base, {"task": "note", "run_id": "late", "input": {}})
        assert (late, late_body["error"]) == (503, "Busy")
        assert late_body["detail"].startswith("the server is shutting down and starts no run.")
        release.set()

        def closed() -> bool:
            try:
                _call(base + "/", timeout=1)
            except OSError:
                return True
            return False

        assert until(closed, 8, step=0.05)
    finally:
        release.set()
        request_drain()
        service.stop()


def _read_response(client: socket.socket) -> bytes:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = client.recv(4096)
        if not chunk:
            return data
        data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    length = 0
    for line in head.split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            length = int(value)
    while len(body) < length:
        chunk = client.recv(4096)
        if not chunk:
            break
        body += chunk
    return head + b"\r\n\r\n" + body


def test_server_close_waits_for_an_in_flight_response(tmp_path: Path) -> None:
    # ``shutdown`` only stops accepting; ``server_close`` joins the request threads.
    service = Service(str(tmp_path / "join.sqlite"))
    _host, port = service.start()
    client = socket.create_connection(("127.0.0.1", port), timeout=5)
    host = b"Host: 127.0.0.1:%d\r\n" % port
    try:
        client.sendall(b"GET /healthz HTTP/1.1\r\n" + host + b"\r\n")
        assert _read_response(client).startswith(b"HTTP/1.1 200")
        client.sendall(b"GET /healthz HTTP/1.1\r\n" + host)
        service.httpd.shutdown()
        closer = Worker(service.httpd.server_close)
        closer.thread.join(0.3)
        assert closer.thread.is_alive()
        client.sendall(b"Connection: close\r\n\r\n")
        assert _read_response(client).startswith(b"HTTP/1.1 200")
        closer.join(5)
    finally:
        client.close()
        service.stop()


class _HandedBack:
    """Raises ``Drained`` the first time, as a durable_tool past the grace does; then runs."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, call: Call):
        self.calls += 1
        if self.calls == 1:
            raise Drained(call.run_id, abandon=True)
        return run(
            name="handed-back",
            goal="note",
            steps=(Step("one"),),
            store=call.store,
            run_id=call.run_id,
            model=lambda step: "ok",
            spend_cap=call.spend_cap,
        )


def _post_handed_back(port: int, run_id: str) -> tuple[int, dict, str | None]:
    body = json.dumps({"task": "handed-back", "run_id": run_id}).encode()
    status, raw, headers = _exchange(f"http://127.0.0.1:{port}/runs", body, timeout=10)
    return status, json.loads(raw), headers["Retry-After"]


@pytest.fixture
def uncaught(monkeypatch: pytest.MonkeyPatch) -> list[BaseException]:
    seen: list[BaseException] = []

    def hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_value is not None:
            seen.append(args.exc_value)

    monkeypatch.setattr(threading, "excepthook", hook)
    return seen


def test_a_request_whose_task_raises_drained_answers_503(
    tmp_path: Path, uncaught: list[BaseException]
) -> None:
    service = PlainService(str(tmp_path / "serve.sqlite"), tasks={"handed-back": _HandedBack()})
    _host, port = service.start()
    try:
        assert _post_handed_back(port, "r1") == (
            503,
            {"run_id": "r1", "status": "interrupted"},
            "1",
        )
        # The slot and the run's lock are back, so the same run can be posted again.
        again, done, _ = _post_handed_back(port, "r1")
        assert (again, done["status"]) == (200, "done")
    finally:
        service.stop()
    assert uncaught == []


def test_a_queue_worker_whose_task_raises_drained_puts_the_job_back(
    tmp_path: Path, uncaught: list[BaseException]
) -> None:
    task = _HandedBack()
    store = str(tmp_path / "serve.sqlite")
    service = PlainService(store, tasks={"handed-back": task}, queue=True, workers=1)
    _host, port = service.start()
    try:
        assert _post_handed_back(port, "q1")[0] == 202
        assert until(lambda: run_status(store, "q1").status == "done", 15, step=0.05)
    finally:
        service.stop()
    # The job went back to the queue and ran again; no worker thread died on the Drained.
    assert task.calls == 2
    assert uncaught == []


class _Held:
    """A run that another thread holds inside a slow tool step until the test lets it go."""

    def __init__(self, store, run_id: str, **more) -> None:
        self.inside, self.release = threading.Event(), threading.Event()
        self.calls = 0
        self.run_id = run_id
        self.app = make_app(
            store,
            (Step("send", tool="send", system="crm"), Step("draft")),
            tools=(Tool("send", self._slow),),
            model=Model(),
            **more,
        )
        self.holder: Worker | None = None

    def _slow(self) -> dict:
        self.calls += 1
        self.inside.set()
        self.release.wait(30)
        return {"sent": True}

    def _hold(self) -> str:
        try:
            return self.app.run(self.run_id).status
        except LeaseHeld:
            # The workflow's attempt took the run over between two steps.
            return "taken over"

    def start(self) -> None:
        self.holder = Worker(self._hold)
        assert self.inside.wait(10)

    def let_go(self) -> None:
        self.release.set()
        if self.holder is not None:
            self.holder.join(30)


async def _eventually(count, at_least: int = 2) -> None:
    for _ in range(200):
        if await count() >= at_least:
            return
        await asyncio.sleep(0.1)
    assert await count() >= at_least


@pytest.fixture
def quick_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker, "HEARTBEAT_EVERY", 0.2)
    monkeypatch.setattr(worker, "LEASE_POLL", 0.1)


@pytest.mark.usefixtures("quick_polls")
@pytest.mark.asyncio
async def test_an_attempt_waits_for_a_held_step_instead_of_failing(tmp_path: Path) -> None:
    # A step held for longer than the tries took must not fail the workflow while the run
    # goes on to finish.
    store = tmp_path / "run.sqlite"
    held = _Held(store, "r-held")
    held.start()
    try:
        async with await WorkflowEnvironment.start_time_skipping() as env:
            task_queue = queue()
            async with build_worker(env.client, {"greet": held.app}, task_queue=task_queue):
                handle = await start_task(
                    env.client, "greet", "r-held", task_queue=task_queue, max_attempts=2
                )
                # Longer than two tries one second apart would have lasted.
                await asyncio.sleep(2.5)
                assert (await handle.describe()).status.name == "RUNNING"
                held.let_go()
                outcome = await asyncio.wait_for(handle.result(), 30)
                tries = await attempts_of(handle)
    finally:
        held.let_go()
    assert outcome.status == "done"
    # One activity, one try: the wait happened inside it.
    assert (tries, held.calls) == (1, 1)
    assert run_status(str(store), "r-held").status == "done"


@pytest.mark.usefixtures("quick_polls")
@pytest.mark.asyncio
async def test_a_step_held_past_the_wait_is_handed_back_and_not_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A lease that its holder keeps renewing, and a wait of 1.3 s for it: the wait is the lease
    # plus the margin. The lease itself is long, or a pause of the machine would end it, and the
    # attempt would take the run over.
    monkeypatch.setattr(worker, "LEASE_MARGIN", -28.7)
    held = _Held(tmp_path / "run.sqlite", "r-long-hold", lease_seconds=30.0)
    held.start()
    try:
        async with await WorkflowEnvironment.start_time_skipping() as env:
            task_queue = queue()
            async with build_worker(env.client, {"greet": held.app}, task_queue=task_queue):
                handle = await start_task(
                    env.client, "greet", "r-long-hold", task_queue=task_queue, max_attempts=1
                )

                async def handed_back() -> int:
                    history = await handle.fetch_history()
                    return sum(
                        event.HasField("activity_task_completed_event_attributes")
                        for event in history.events
                    )

                await _eventually(handed_back)
                assert (await handle.describe()).status.name == "RUNNING"
                held.let_go()
                outcome = await asyncio.wait_for(handle.result(), 30)
    finally:
        held.let_go()
    assert (outcome.status, held.calls) == ("done", 1)


@pytest.mark.usefixtures("quick_polls")
@pytest.mark.asyncio
async def test_a_drained_attempt_is_run_again_without_spending_a_try(tmp_path: Path) -> None:
    model = Model()
    app = make_app(tmp_path / "run.sqlite", (Step("draft"),), model=model)
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
            # A draining process starts no step: each attempt returns ``interrupted``.
            request_drain()
            handle = await start_task(
                env.client, "greet", "r-drained", task_queue=task_queue, max_attempts=1
            )
            await _eventually(lambda: attempts_of(handle))
            assert (await handle.describe()).status.name == "RUNNING"
            clear_drain()
            outcome = await asyncio.wait_for(handle.result(), 30)
    assert (outcome.status, model.calls) == ("done", 1)


@pytest.mark.usefixtures("quick_polls")
@pytest.mark.asyncio
async def test_tries_that_raised_before_a_hand_back_still_count(tmp_path: Path) -> None:
    # A scripted attempt activity: fail, hand back on the retry, then fail for good.
    calls: list[int] = []

    @activity.defn(name=ATTEMPT)
    async def scripted(req: RunRequest) -> RunOutcome:
        calls.append(activity.info().attempt)
        if len(calls) == 2:
            return RunOutcome(req.run_id, "held", attempt=activity.info().attempt)
        raise ApplicationError("crm is down", type="ConnectionError")

    @activity.defn(name=DELIVER)
    async def deliver(item: object) -> None:
        return None

    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        async with TemporalWorker(
            env.client,
            task_queue=task_queue,
            workflows=[RunWorkflow],
            activities=[scripted, deliver],
        ):
            handle = await start_task(
                env.client, "greet", "r-budget", task_queue=task_queue, max_attempts=3
            )
            with pytest.raises(WorkflowFailureError) as failed:
                await asyncio.wait_for(handle.result(), 30)
    assert failed.value.cause.type == "ConnectionError"
    # Three tries raised in all: one before the hand-back and two after it.
    assert calls == [1, 2, 1, 2]


@pytest.mark.usefixtures("quick_polls")
@pytest.mark.asyncio
async def test_the_attempt_reports_which_try_it_was(tmp_path: Path) -> None:
    calls = []

    def flaky() -> dict:
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("crm is down")
        return {"sent": True}

    # A read: Temporal does not try a write again unless its tool has a ``reconcile``.
    app = make_app(
        tmp_path / "run.sqlite",
        (Step("send", tool="send", system="crm", access="read"),),
        tools=(Tool("send", flaky),),
    )
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
            handle = await start_task(env.client, "greet", "r-try", task_queue=task_queue)
            outcome = await handle.result()
    assert (outcome.status, outcome.attempt) == ("done", 2)


# --- a wrapped loop drains as a step list does --------------------------------------------------


def _loop_task(sent: list[str], on_send=lambda: None):
    """A task function: a wrapped loop of two model turns with a ``send`` tool between them."""

    @durable_tool(system="mail")
    def send(to: str) -> str:
        sent.append(to)
        on_send()
        return "sent"

    def loop(call) -> str:
        turns = [ScriptedTurn(content="one"), ScriptedTurn(content="two")]
        with wrap_messages(
            FakeMessages(turns), store=call.store, run_id=call.run_id, spend_cap=0.5, task="loop"
        ) as client:
            said = [{"role": "user", "content": "go"}]
            client.messages.create(model="claude-haiku-5-5", max_tokens=50, messages=said)
            send("ana")
            said += [{"role": "assistant", "content": "one"}, {"role": "user", "content": "and"}]
            reply = client.messages.create(model="claude-haiku-5-5", max_tokens=50, messages=said)
            return str(reply.content[0].text)

    return {"loop": loop}


def test_a_drained_wrapped_loop_reads_interrupted_and_tick_finishes_it(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    sent: list[str] = []
    # SIGTERM arrives while the tool runs: the tool finishes, and the loop takes no new call.
    tasks = _loop_task(sent, on_send=request_drain)
    result = start_run(tasks, "loop", "x1", store=store)
    assert result.status == "interrupted"
    status = run_status(store, "x1")
    assert (status.status, status.ready) == ("interrupted", True)
    assert sent == ["ana"]
    steps = {step["name"]: step["status"] for step in run_report(store, "x1")["steps"]}
    assert steps == {"0": "done", "tool:send:0": "done"}

    clear_drain()  # the next worker
    ticked = tick(_loop_task(sent), store)
    assert [(t.run_id, t.outcome) for t in ticked] == [("x1", "done")]
    assert run_status(store, "x1").status == "done"
    # The stored tool call replayed: the mail went out once.
    assert sent == ["ana"]


def test_a_wrapped_loop_past_the_grace_reads_interrupted_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = str(tmp_path / "s.sqlite")
    monkeypatch.setenv("KEEL_DRAIN_SECONDS", "0")
    sent: list[str] = []
    tasks = _loop_task(sent, on_send=request_drain)
    with pytest.raises(Drained):
        # Called with no task table: the loop's own code sees the ``Drained``.
        tasks["loop"](SimpleNamespace(store=store, run_id="x2"))
    status = run_status(store, "x2")
    assert (status.status, status.ready) == ("interrupted", True)
    assert status.failed is False
