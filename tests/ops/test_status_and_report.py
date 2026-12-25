"""Run status, the report, traces and readiness read one consistent view."""

import io
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from signal import SIGKILL, SIGTERM
from typing import Any

import pytest
from tests.serve_support import _OPENER, _exchange, _get
from tests.support import asked_request, request_of, store_case, wait_until

import keel
import keel.ops.report as report
import keel.runtime.control as control
import keel.runtime.model_step as model_step
import keel.runtime.run as run_module
from keel import (
    App,
    Retry,
    Step,
    Tool,
    UnknownRun,
    UnknownStore,
    approve,
    deny,
    due_waits,
    label,
    retry_from,
    run,
    run_report,
    signal,
)
from keel.errors import BudgetExceeded, RunCancelled
from keel.ops.actions import cancel_run
from keel.ops.cli import main as runs_main
from keel.ops.readmodel import all_run_ids, load_graph
from keel.runtime.control import (
    OPERATOR_STATUSES,
    clear_open,
    fence_for,
    mark_done,
    mark_draining,
    mark_failed,
    mark_queued,
    open_attempt,
    operator_status,
    record_cap,
    renew_open_in,
    stored_cap,
)
from keel.runtime.drain import clear_drain, draining, install_term_stop, request_drain
from keel.runtime.status import run_status
from keel.runtime.steps import run_span
from keel.serve.app import Call, Service
from keel.serve.ui.trace import build_trace
from keel.store.db import Store
from keel.store.readonly import ReadStore, open_readonly
from keel.store.traces import TraceLog, main

_ROOT = Path(__file__).resolve().parents[2]
_TOKEN = "operator-secret"


def _run(store: Any, run_id: str, steps: Any, *tools: Tool, model: Any = None, **more: Any):
    """Run ``steps`` with every system a tool step names allowed."""

    return run(
        name="t",
        goal="g",
        steps=steps,
        tools=tools,
        model=model or (lambda step: "x"),
        store=store,
        run_id=run_id,
        tool_allow={step.system for step in steps if step.system},
        **more,
    )


def test_report_cli_and_attempts_name_the_error_type_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "run.sqlite")

    def no_manager() -> dict:
        raise LookupError("no manager for h-9")

    with pytest.raises(LookupError):
        _run(
            store,
            "onboard-9",
            [Step("notify", tool="notify", system="chat")],
            Tool("notify", no_manager),
        )

    report = run_report(store, "onboard-9")
    assert runs_main(["show", "onboard-9", "--store", store, "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)

    wanted = {"step": "notify", "error": "LookupError", "message": "no manager for h-9"}
    for failed in (report["failed"], shown["failed"]):
        assert {key: failed[key] for key in wanted} == wanted
        assert "kind" not in failed
    notify = report["steps"][0]
    assert notify["kind"] == "tool"
    assert [(t["error"], t["message"]) for t in notify["attempts"]] == [
        ("LookupError", "no manager for h-9")
    ]


def test_status_reads_a_path_a_store_or_an_empty_file_and_refuses_anything_else(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / "cap.sqlite")
    record_cap(path, "run", 1.25)
    with Store(path, policy=None) as db:
        # A cap mark alone does not say the run is running: a wrapped block's open mark does.
        assert operator_status(path, "run") == operator_status(db, "run") is None
        assert stored_cap(path, "run") == stored_cap(db, "run") == pytest.approx(1.25)

    empty = tmp_path / "empty.sqlite"
    sqlite3.connect(empty).close()
    assert operator_status(str(empty), "run") is None
    assert stored_cap(str(empty), "run") is None
    with pytest.raises(FileNotFoundError):
        operator_status(str(tmp_path / "missing.sqlite"), "run")
    for refused in (
        lambda: operator_status(object(), "run"),
        lambda: cancel_run(object(), "run", by="ops"),
        lambda: mark_queued(1, "run"),
        lambda: run_status(object(), "run"),
    ):
        with pytest.raises(TypeError):
            refused()


# --- the operator status, read the same by every surface ----------------------------------


def _capped(store: str, cap: float | None, reply=None, steps=("a", "b"), lease_seconds=30.0):
    return App(
        name="note",
        goal="Write a one-line note",
        steps=tuple(Step(name) for name in steps),
        spend_cap=cap,
        tools=(),
        store=store,
        model=reply or (lambda step: step.goal),
        call_cost=0.01,
        lease_seconds=lease_seconds,
    )


def _show(store: str, run_id: str) -> tuple[str | None, bool]:
    out = io.StringIO()
    with redirect_stdout(out):
        code = runs_main(["show", run_id, "--store", store, "--json"])
    if code:
        return None, False
    body = json.loads(out.getvalue())
    return body["status"], body["failed"] is not None


def _sample(store: str, run_id: str) -> tuple[str | None, str | None, str, str | None]:
    """The run's status as the operator mark, ``run_status``, the dashboard and the CLI read it."""

    with Store(store, policy=None) as db:
        word = operator_status(db, run_id)
        graph = load_graph(db, run_id)
    drawn = graph.nodes[0].status if graph.nodes else ""
    return word, run_status(store, run_id, spend_cap=1.0).status, drawn, _show(store, run_id)[0]


def _seen_as(store: str, run_id: str) -> str:
    """The one status every surface reads for the run."""

    word, reported, drawn, shown = _sample(store, run_id)
    assert word == reported == drawn == shown
    assert word in OPERATOR_STATUSES
    return word


def _row(store: str, sql: str, *params: Any) -> Any:
    with Store(store, policy=None) as db:
        return db.fetchone(sql, params)


def _mark(store: str, run_id: str, kind: str) -> Any:
    query = "SELECT key, lease_expires_at FROM idempotency WHERE key = ?"
    return _row(store, query, f"{run_id}:{kind}")


def _fence(store: str, run_id: str) -> tuple[str, int]:
    row = _row(store, "SELECT owner, fence FROM run_fence WHERE run_id = ?", run_id)
    assert row is not None
    return str(row["owner"]), int(row["fence"])


@contextmanager
def _parked(store: str, run_id: str, steps=("only",), **more: Any) -> Iterator[list]:
    """Run ``run_id`` on a thread that waits inside its first model call until the block ends.

    Yields the list the thread's exception, if any, is put on.
    """

    arrived, release = threading.Event(), threading.Event()
    errors: list[BaseException] = []

    def reply(step) -> str:
        arrived.set()
        assert release.wait(5)
        return step.goal

    def work() -> None:
        try:
            _capped(store, 1.0, reply, steps=steps, **more).run(run_id)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    try:
        assert arrived.wait(5)
        yield errors
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()


def _serve(store: str, run_id: str, ready: str) -> int:
    """In a child: park inside a step until SIGTERM, then until the parent has seen draining."""

    install_term_stop()
    flag = Path(ready)
    seen = _seen_flag(flag)

    def reply(step) -> str:
        flag.write_text("in call\n", encoding="utf-8")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if draining():
                held = time.monotonic() + 30
                while not seen.is_file() and time.monotonic() < held:
                    time.sleep(0.02)
                return step.goal
            time.sleep(0.02)
        print("drain did not start", file=sys.stderr)
        return step.goal

    _capped(store, 1.0, reply, steps=("one", "two")).run(run_id)
    return 0


def _park_until_killed(store: str, run_id: str, ready: str) -> int:
    """In a child: park inside a step, on a lease long enough to outlast any slow kill."""

    def reply(step) -> str:
        Path(ready).write_text("in call\n", encoding="utf-8")
        time.sleep(30)
        return step.goal

    _capped(store, 1.0, reply, steps=("only",), lease_seconds=30).run(run_id)
    return 0


def _seen_flag(ready: Path) -> Path:
    return ready.with_name(ready.name + ".seen")


def _child(entry: str, store: str, run_id: str, folder: Path) -> tuple[subprocess.Popen, Path]:
    """Start ``entry`` of this module in a child process and wait until it parks."""

    ready = folder / f"{run_id}.ready"
    ready.unlink(missing_ok=True)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(_ROOT / "src"), str(_ROOT)))}
    code = (
        f"import sys\nfrom tests.ops.test_status_and_report import {entry}\n"
        f"sys.exit({entry}(*sys.argv[1:]))\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code, store, run_id, str(ready)], env=env, cwd=_ROOT
    )
    deadline = time.monotonic() + 30
    while not ready.is_file() and time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"the worker exited {proc.returncode} before the park")
        time.sleep(0.02)
    if not ready.is_file():
        proc.kill()
        proc.wait()
        raise AssertionError("the worker did not park")
    return proc, ready


def _sigterm(store: str, run_id: str, folder: Path) -> None:
    proc, ready = _child("_serve", store, run_id, folder)
    try:
        proc.send_signal(SIGTERM)
        seen: list[tuple] = []
        live = None
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and live is None:
            sample = _sample(store, run_id)
            seen.append(sample)
            # A worker inside its SIGTERM grace still holds the run, so it reads running.
            if set(sample) == {"running"} and _mark(store, run_id, "draining"):
                live = sample
            time.sleep(0.02)
        assert live == ("running", "running", "running", "running"), seen
    finally:
        _seen_flag(ready).write_text("seen\n", encoding="utf-8")
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    assert proc.wait(timeout=5) == 0


def _finishes_cleanly(store: str, run_id: str, **more: Any) -> None:
    _capped(store, 1.0, steps=("only",), **more).run(run_id)
    assert _mark(store, run_id, "open") is None
    assert _mark(store, run_id, "draining") is None
    assert _seen_as(store, run_id) == "done"


def test_each_operator_status(tmp_path: Path, backend: str, clock) -> None:
    store, run_id = store_case(tmp_path, backend, "status")

    # Failed at its cap, then running while a resume is in a call.
    with pytest.raises(BudgetExceeded):
        _capped(store, 0.01).run(run_id)
    assert _seen_as(store, run_id) == "failed"
    assert run_status(store, run_id, spend_cap=0.01).failed is True
    stale = _fence(store, run_id)
    with _parked(store, run_id, steps=("a", "b")) as errors:
        assert _seen_as(store, run_id) == "running"
        assert run_status(store, run_id, spend_cap=1.0).failed is False
        mark_queued(store, run_id, owner=stale[0], fence=stale[1])
        assert _seen_as(store, run_id) == "running"
        assert _mark(store, run_id, "drain") is None
    assert errors == []
    mark_done(store, run_id)
    assert _seen_as(store, run_id) == "done"

    cancelled = f"{run_id}-cancel"
    with _parked(store, cancelled, steps=("a", "b")):
        assert _seen_as(store, cancelled) == "running"
        cancel_run(store, cancelled, by="ops", note="scale in")
        assert _seen_as(store, cancelled) == "cancelled"
    assert _seen_as(store, cancelled) == "cancelled"

    drained = f"{run_id}-term"
    _sigterm(store, drained, tmp_path)
    assert _seen_as(store, drained) == "interrupted"

    plain = f"{run_id}-plain"
    _capped(store, 1.0, steps=("only",)).run(plain)
    assert _mark(store, plain, "done") is None
    assert _seen_as(store, plain) == "done"

    # A parked run does not delete the open mark a later attempt wrote. It finished every
    # step after the later attempt opened, so the later one only replays: done beside its mark.
    stale_run = f"{run_id}-stale"
    with _parked(store, stale_run):
        _owner, fence = open_attempt(store, stale_run, 1.0, 30.0)
        assert fence >= 2
        assert _mark(store, stale_run, "open") is not None
    assert _mark(store, stale_run, "open") is not None
    assert _seen_as(store, stale_run) == "done"

    # A killed worker reads running until its lease is due, then interrupted. The child wrote
    # its lease on the wall clock; this process decides when it is due.
    killed = f"{run_id}-killed"
    proc, _ = _child("_park_until_killed", store, killed, tmp_path)
    os.kill(proc.pid, SIGKILL)
    proc.wait(timeout=5)
    assert _seen_as(store, killed) == "running"
    clock.move_past(str(_mark(store, killed, "open")["lease_expires_at"]))
    assert _seen_as(store, killed) == "interrupted"
    _finishes_cleanly(store, killed, lease_seconds=30)

    # A draining mark past its lease reads interrupted too.
    grace = f"{run_id}-grace"
    owner, fence = open_attempt(store, grace, 1.0, 30.0)
    mark_draining(store, grace, owner=owner, fence=fence, lease_seconds=30.0)
    assert _seen_as(store, grace) == "running"
    assert _mark(store, grace, "draining")
    clock.move_past(str(_mark(store, grace, "draining")["lease_expires_at"]))
    assert _seen_as(store, grace) == "interrupted"
    _finishes_cleanly(store, grace)


def test_a_stale_grace_cannot_mark_draining(tmp_path: Path, backend: str) -> None:
    """A SIGTERM in an old attempt does not cover the attempt that holds the fence."""

    store, run_id = store_case(tmp_path, backend, "stale-drain")
    with _parked(store, run_id):
        try:
            stale = _fence(store, run_id)
            owner, fence = open_attempt(store, run_id, 1.0, 30.0)
            assert (owner, fence) != stale
            request_drain()
            time.sleep(0.25)
            mark_draining(store, run_id, owner=stale[0], fence=stale[1], lease_seconds=30.0)
            assert _mark(store, run_id, "draining") is None
            assert _seen_as(store, run_id) == "running"
        finally:
            clear_drain()


def test_the_heartbeat_marks_draining_once(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "once")
    calls: list[int] = []
    real = control.mark_draining

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(control, "mark_draining", spy)
    with _parked(store, run_id):
        try:
            request_drain()
            wait_until(lambda: bool(calls), timeout=30)
            time.sleep(0.3)
            assert calls == [1]
            assert _seen_as(store, run_id) == "running"
            assert _mark(store, run_id, "draining")
        finally:
            clear_drain()


class _Beat:
    """A clock the heartbeat and the status leases share.

    ``advance`` moves both and waits until the heartbeat has slept again, so the renew count
    does not depend on the wall clock.
    """

    def __init__(self) -> None:
        self.mono = 0.0
        self.wall = datetime(2026, 1, 1, tzinfo=UTC)
        self._lock = threading.Lock()
        self.ready = threading.Event()
        self.tick = threading.Event()

    def now(self) -> datetime:
        with self._lock:
            return self.wall

    def monotonic(self) -> float:
        with self._lock:
            return self.mono

    def wait(self, stop: threading.Event, seconds: float) -> bool:
        self.ready.set()
        while not stop.is_set():
            if self.tick.wait(0.02):
                self.tick.clear()
                return False
        return True

    def advance(self, seconds: float) -> None:
        self.ready.clear()
        with self._lock:
            self.mono += seconds
            self.wall += timedelta(seconds=seconds)
        self.tick.set()
        assert self.ready.wait(5)


def test_a_long_grace_stays_draining_and_renews_only_when_short(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "long-grace")
    writes: list[str] = []
    real = control._write_lease

    def spy(conn, key, owner, payload, expires):
        if str(key).endswith(":draining"):
            writes.append(str(key))
        return real(conn, key, owner, payload, expires)

    monkeypatch.setattr(control, "_write_lease", spy)
    beat = _Beat()
    monkeypatch.setattr(control, "_now", beat.now)
    monkeypatch.setattr(model_step, "_heartbeat_now", beat.monotonic)
    monkeypatch.setattr(model_step, "_heartbeat_wait", beat.wait)
    with _parked(store, run_id, lease_seconds=0.6):
        try:
            assert beat.ready.wait(5)
            owner, fence = _fence(store, run_id)
            with Store(store, policy=None) as db:
                renew_open_in(db, run_id, owner=owner, fence=fence, lease_seconds=0.6)
                renew_open_in(db, run_id, owner="stale", fence=fence, lease_seconds=0.6)
            assert writes == []
            request_drain()
            beat.advance(0.2)
            assert _sample(store, run_id)[0] == "running"
            assert _mark(store, run_id, "draining")
            marked = len(writes)
            renewed = 0
            for _ in range(8):
                beat.advance(0.2)
                renewed = len(writes) - marked
                if renewed >= 1:
                    break
            assert _seen_as(store, run_id) == "running"
            assert _mark(store, run_id, "draining")
            assert 1 <= renewed <= 6
        finally:
            clear_drain()
            beat.tick.set()


def _boom(*_args, **_kwargs):
    raise RuntimeError("cannot build")


@pytest.mark.parametrize("builder", ["Store", "SpendLedger"])
def test_a_builder_failure_clears_the_open_mark(
    tmp_path: Path, backend: str, builder: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "build")
    monkeypatch.setattr(run_module, builder, _boom)

    with pytest.raises(RuntimeError, match="cannot build"):
        _capped(store, 1.0, steps=("only",)).run(run_id)

    assert _mark(store, run_id, "open") is None
    assert fence_for(run_id) is None
    assert _seen_as(store, run_id) == "failed"


def test_a_store_failure_keeps_a_done_run_done_and_fails_a_new_one_with_or_without_a_cap(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "again")
    _capped(store, None, steps=("only",)).run(run_id)
    failed = f"{run_id}-fail"

    def listed() -> list[str]:
        with Store(store, policy=None) as db:
            return all_run_ids(db)

    assert run_id in listed()
    assert stored_cap(store, run_id) is None
    assert _seen_as(store, run_id) == "done"

    monkeypatch.setattr(run_module, "Store", _boom)
    for cap in (1.0, None):
        with pytest.raises(RuntimeError, match="cannot build"):
            _capped(store, cap, steps=("only",)).run(run_id)
        assert _seen_as(store, run_id) == "done"
    with pytest.raises(RuntimeError, match="cannot build"):
        _capped(store, None, steps=("only",)).run(failed)
    assert failed in listed()
    assert stored_cap(store, failed) is None
    assert _seen_as(store, failed) == "failed"


def test_clear_open_does_not_mask_the_attempt(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "mask")
    closed: list[object] = []
    real_close = run_module.SpendLedger.close

    def spy_close(self):
        closed.append(self)
        return real_close(self)

    def reply(step) -> str:
        raise ValueError("from the reply")

    monkeypatch.setattr(run_module.SpendLedger, "close", spy_close)
    monkeypatch.setattr(control, "clear_open", _boom)
    with pytest.raises(ValueError, match="from the reply"):
        _capped(store, 1.0, reply, steps=("only",)).run(run_id)
    assert fence_for(run_id) is None
    assert closed


# --- readiness ----------------------------------------------------------------------------

_APPROVAL = (Step("draft"), Step("ok", approval=True), Step("send"))
_WAIT = (Step("draft"), Step("shipped", wait=True), Step("send"))


def _start(store: Path, steps: tuple[Step, ...]):
    return _run(store, "r-1", steps, model=lambda step: "text")


def test_an_approved_run_reads_ready_until_it_is_started(tmp_path: Path, capsys) -> None:
    store = tmp_path / "runs.sqlite"
    # A plain signal named like the approval does not decide it.
    signal(store, "r-1", "ok", {"decision": "approve"})
    assert _start(store, _APPROVAL).status == "waiting"
    waiting = run_status(store, "r-1")
    assert (waiting.status, waiting.ready) == ("waiting", False)
    assert due_waits(store) == []

    approving = ["approve", "r-1", "ok", "--request", request_of(store, "r-1"), "--by", "ada"]
    assert runs_main([*approving, "--store", str(store)]) == 0
    said = capsys.readouterr().out.splitlines()
    assert said[0] == "approve r-1 ok by ada"
    assert "ready" in said[1] and "keel runs tick" in said[1]

    approved = run_status(store, "r-1")
    assert (approved.status, approved.ready) == ("waiting", True)
    assert due_waits(store) == ["r-1"]
    assert runs_main(["due", "--store", str(store)]) == 0
    assert capsys.readouterr().out.split() == ["r-1"]
    assert runs_main(["show", "r-1", "--json", "--store", str(store)]) == 0
    assert json.loads(capsys.readouterr().out)["ready"] is True
    assert runs_main(["show", "r-1", "--store", str(store)]) == 0
    assert "status waiting (ready to continue)" in capsys.readouterr().out.splitlines()
    assert runs_main(["list", "--json", "--store", str(store)]) == 0
    assert json.loads(capsys.readouterr().out)["runs"][0]["ready"] is True

    assert _start(store, _APPROVAL).status == "done"
    done = run_status(store, "r-1")
    assert (done.status, done.ready) == ("done", False)


def test_a_signal_makes_a_waiting_run_ready(tmp_path: Path, capsys) -> None:
    store = tmp_path / "runs.sqlite"
    assert _start(store, _WAIT).status == "waiting"
    assert run_status(store, "r-1").ready is False
    assert runs_main(["signal", "r-1", "shipped", "--payload", "1", "--store", str(store)]) == 0
    assert "keel runs tick" in capsys.readouterr().out
    assert run_status(store, "r-1").ready is True


def test_http_status_carries_ready_and_a_missing_store_is_404(tmp_path: Path) -> None:
    store = tmp_path / "runs.sqlite"
    assert _start(store, _APPROVAL).status == "waiting"
    for queue in (False, True):
        service = Service(str(store), tasks={}, queue=queue)
        _host, port = service.start()
        try:
            assert _get(f"http://127.0.0.1:{port}/runs/r-1", timeout=10)[1]["ready"] is queue
            if not queue:
                approve(store, "r-1", "ok", by="ada", request=request_of(store, "r-1", "ok"))
        finally:
            service.stop()

    service = Service(str(tmp_path / "absent.sqlite"), tasks={}, queue=False)
    _host, port = service.start()
    try:
        assert _get(f"http://127.0.0.1:{port}/runs/r-1", timeout=10) == (
            404,
            {"error": "not found"},
        )
    finally:
        service.stop()


# --- spans, read hashes, trace ids and routes ---------------------------------------------


def _one_tool(store: str, fn: Any, run_id: str = "r") -> Any:
    return _run(store, run_id, [Step("act", tool="act", args={}, system="s")], Tool("act", fn))


def test_a_cancel_inside_a_step_closes_its_span(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")

    def act() -> None:
        raise RunCancelled("r")

    assert _one_tool(store, act).status == "cancelled"
    with open_readonly(store) as reader:
        spans = reader.fetchall("SELECT name, status, ended_ns FROM spans ORDER BY ordinal")
    acted = [span for span in spans if span["name"] == "act"]
    assert acted and all(span["ended_ns"] is not None for span in acted)
    assert [span["status"] for span in acted] == ["cancelled"]
    assert all(span["status"] != "running" for span in spans)


@pytest.mark.parametrize(
    "value",
    [{"lines": (1, 2)}, {7: "invoice"}, {"amount": 10.0}, "plain text"],
    ids=["tuple", "int-key", "float", "text"],
)
def test_what_a_tool_reads_hashes_the_same_on_every_start(tmp_path: Path, value: Any) -> None:
    store = str(tmp_path / "s.sqlite")
    sent: list[object] = []

    def send(to: str, prior: dict) -> dict:
        sent.append(prior.get("fetch"))
        return {"ok": True}

    def go() -> Any:
        steps = [
            Step("fetch", tool="fetch", args={}, system="mail"),
            Step("send", tool="send", args={"to": "bob"}, system="mail"),
        ]
        fetch = Tool("fetch", lambda prior=None: value)
        return _run(store, "r", steps, fetch, Tool("send", send, approval="review"))

    assert go().status == "waiting"
    approve(store, "r", "review", by="sam", request=request_of(store, "r", "review"))
    assert go().status == "done"
    assert len(sent) == 1
    with open_readonly(store) as reader:
        asked = reader.fetchall("SELECT 1 FROM events WHERE field = 'approval_asked_again'")
    assert asked == []


def test_a_try_never_takes_a_steps_trace_id(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    left = [1]

    def read() -> dict:
        if left[0]:
            left[0] -= 1
            raise TimeoutError("slow")
        return {"ok": 1}

    retried = Step("read", tool="read", system="crm", access="read", retry=Retry(max_attempts=2))
    _run(store, "r", (retried, Step("read t1")), Tool("read", read))
    ids = [node["id"] for node in build_trace(run_report(store, "r"), None)["nodes"]]
    assert len(ids) == len(set(ids)), ids
    assert "n-read-t1" in ids and "n-read-t1-2" in ids


@pytest.mark.parametrize("start_from", ["draft", "send", "review.send.send"])
def test_a_retry_after_a_denied_tool_approval_asks_again(tmp_path: Path, start_from: str) -> None:
    store = str(tmp_path / "s.sqlite")
    drafts = iter(["v1", "v2"])
    sent: list[str] = []

    def go() -> Any:
        steps = [
            Step("draft", prompt="Write it."),
            Step("send", tool="send", args={"to": "bob"}, system="mail"),
        ]
        send = Tool(
            "send", lambda to, prior: sent.append(prior["draft"]["text"]), approval="review"
        )
        return _run(store, "r1", steps, send, model=lambda step: next(drafts))

    assert go().status == "waiting"
    deny(store, "r1", "review", by="kim", request=request_of(store, "r1", "review"))
    assert go().status == "denied"
    retry_from(store, "r1", start_from, by="ops")
    result = go()
    assert result.status == "waiting" and result.waiting_on is not None
    approve(store, "r1", "review", by="sam", request=result.waiting_on.request)
    assert go().status == "done"
    assert sent == (["v2"] if start_from == "draft" else ["v1"])


def test_a_run_named_like_a_view_is_read_by_its_status_route(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    for name in ("trace", "cursor", "report"):
        _one_tool(store, lambda: {"ok": 1}, run_id=name)
    service = Service(store, tasks={})
    _host, port = service.start()
    base = f"http://127.0.0.1:{port}"
    try:
        for name in ("trace", "cursor", "report"):
            status, body = _get(f"{base}/runs/{name}", timeout=20)
            assert status == 200, name
            assert body["run_id"] == name and "nodes" not in body and "steps" in body
        status, body = _get(f"{base}/runs/trace/trace", timeout=20)
        assert status == 200 and "nodes" in body
        status, body = _get(f"{base}/runs/report/report", timeout=20)
        assert status == 200 and body["run_id"] == "report"
    finally:
        service.stop()


def test_a_bad_fragment_does_not_stop_the_page_script() -> None:
    script = (Path(keel.__file__).parent / "serve" / "ui" / "static" / "app.js").read_text()
    head = script.split("function fromHash", 1)[1].split("\n}", 1)[0]
    assert "try" in head and "catch" in head


def test_a_replayed_step_opens_no_span(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first try's span opens inside the checkpoint read (``TraceLog.begin``), later tries
    on their own (``open``); a step replayed from its stored result opens neither."""

    store = str(tmp_path / "s.sqlite")
    opened: list[str] = []

    def counting(real: Callable) -> Callable:
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("parent_id", "").endswith(":run"):
                opened.append(kwargs["span_id"].rsplit(":", 1)[-1])
            return real(self, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(TraceLog, "open", counting(TraceLog.open))
    monkeypatch.setattr(TraceLog, "begin", counting(TraceLog.begin))

    def go() -> Any:
        act = Step("act", tool="act", args={}, system="s")
        steps = [Step("draft", prompt="Write it."), act, Step("ok", wait=True)]
        return _run(store, "r", steps, Tool("act", lambda: {"a": 1}))

    assert go().status == "waiting"
    assert opened == ["draft", "act"]
    assert go().status == "waiting"
    assert opened == ["draft", "act"]


def test_show_lists_steps_in_task_order_under_their_kind(tmp_path: Path, capsys) -> None:
    store = str(tmp_path / "run.sqlite")

    steps = (
        Step("read_hire", tool="read_hire", system="hr", access="read"),
        Step("welcome"),
        Step("laptop_shipped", wait=True),
        Step("admin_ok", approval=True),
        Step("grant_admin", tool="grant_admin", system="accounts"),
        Step("announce"),
    )
    tools = (Tool("read_hire", lambda: {"name": "Sam"}), Tool("grant_admin", lambda: {"role": 1}))

    def onboard():
        return _run(store, "onboard-1", steps, *tools)

    onboard()
    signal(store, "onboard-1", "laptop_shipped", {"tracking": "1Z"})
    onboard()
    approve(store, "onboard-1", "admin_ok", by="it-lead", request=asked_request(store, "onboard-1"))
    assert onboard().status == "done"

    # The same list as the report and ``GET /runs/<id>``: names and kinds.
    assert runs_main(["show", "onboard-1", "--store", store, "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)["steps"]
    assert [(step["name"], step["kind"]) for step in shown] == [
        ("read_hire", "tool"),
        ("welcome", "model"),
        ("laptop_shipped", "wait"),
        ("admin_ok", "approval"),
        ("grant_admin", "tool"),
        ("announce", "model"),
    ]
    assert runs_main(["show", "onboard-1", "--store", store]) == 0
    lines = capsys.readouterr().out.splitlines()
    steps = lines[lines.index("steps") + 1 :]
    assert steps[:2] == ["  tool read_hire done", "  model welcome done"]
    assert "  approval admin_ok done" in steps
    assert "  tool grant_admin done" in steps


# --- a status read sees a write whole or not at all ---------------------------------------
# Each reader answers ``(status, whether a failure is shown)`` for one run.


def _status(store: str, run_id: str):
    read = run_status(store, run_id)
    return read.status, read.failed


def _report(store: str, run_id: str):
    try:
        report = run_report(store, run_id)
    except UnknownRun:
        return None, False
    return report["status"], report["failed"] is not None


def _graph(store: str, run_id: str):
    """The dashboard's read; ``list_runs`` reads each run's status with the same call."""

    with open_readonly(store) as reader:
        return load_graph(reader, run_id).nodes[0].status, None


_READERS: dict[str, Callable] = {
    "operator_status": lambda store, run_id: (operator_status(store, run_id), None),
    "run_status": _status,
    "run_report": _report,
    "runs_show": _show,
    "load_graph": _graph,
}


def _open_first(store: str, run_id: str) -> Callable[[], None]:
    """Nothing is stored yet; the write is the run's first attempt opening."""

    return lambda: open_attempt(store, run_id, None)


def _open_again(store: str, run_id: str) -> Callable[[], None]:
    """The first attempt failed; the write is the next attempt opening."""

    _fail(store, run_id, *open_attempt(store, run_id, None))
    return lambda: open_attempt(store, run_id, None)


def _stop_failed(store: str, run_id: str) -> Callable[[], None]:
    """An attempt is open; the write is that attempt failing."""

    owner, fence = open_attempt(store, run_id, None)
    return lambda: _fail(store, run_id, owner, fence)


def _fail(store: str, run_id: str, owner: str, fence: int) -> None:
    mark_failed(store, run_id, "LookupError", step="open_ticket", message="no manager")
    with Store(store, policy=None) as db:
        run_span(TraceLog(db), run_id, "Onboard", "error", "LookupError")
    clear_open(store, run_id, owner=owner, fence=fence)


def _read_with_write_after(reader: Callable, at: int, write: Callable[[], None]):
    """Call ``reader`` and run ``write`` once, right after its ``at``-th statement.

    The write runs on a thread of its own, as another worker's would, so a reader that held a
    lock across its statements would not stop the test: the reader goes on after two seconds.
    Returns the reader's answer and whether the reader made that many statements.
    """

    seen = {"statements": 0, "wrote": False}
    failed: list[BaseException] = []

    def writing() -> None:
        try:
            write()
        except BaseException as exc:
            failed.append(exc)

    writer = threading.Thread(target=writing)

    def counted(real):
        def fetch(self, sql, params=()):
            rows = real(self, sql, params)
            seen["statements"] += 1
            if seen["statements"] == at:
                seen["wrote"] = True
                writer.start()
                writer.join(timeout=2.0)
            return rows

        return fetch

    patch = pytest.MonkeyPatch()
    patch.setattr(ReadStore, "fetchone", counted(ReadStore.fetchone))
    patch.setattr(ReadStore, "fetchall", counted(ReadStore.fetchall))
    try:
        answer = reader()
    finally:
        patch.undo()
        if seen["wrote"]:
            writer.join()
    assert not failed, failed
    return answer, seen["wrote"]


def _each_statement(store: str, base: str, scene: Callable, read: Callable) -> Iterator[tuple]:
    """Commit ``scene``'s write after statement 1, 2, ... of ``read`` until the read ends first.

    Yields ``(statement, answer)`` with the run's state before and after the write already set.
    """

    at, wrote = 0, True
    while wrote:
        at += 1
        run_id = f"{base}-{scene.__name__.strip('_')}-{at}"
        write = scene(store, run_id)
        before = read(run_id)
        answer, wrote = _read_with_write_after(lambda: read(run_id), at, write)  # noqa: B023
        if not wrote:
            write()
        yield at, answer, before, read(run_id)
    assert at > 1


@pytest.mark.parametrize("scene", [_open_first, _open_again, _stop_failed])
@pytest.mark.parametrize("name", list(_READERS))
def test_a_write_during_a_status_read_is_seen_whole_or_not_at_all(
    tmp_path: Path, backend: str, scene: Callable, name: str
) -> None:
    store, base = store_case(tmp_path, backend, "snap")
    Store(store, policy=None).close()
    reader = _READERS[name]

    for at, answer, before, after in _each_statement(
        store, f"{base}-{name}", scene, lambda run_id: reader(store, run_id)
    ):
        assert before != after
        assert answer in (before, after), f"a write after statement {at} read {answer}"


def _read_http(url: str) -> dict:
    status, raw, _ = _exchange(url, timeout=10, headers={"Authorization": f"Bearer {_TOKEN}"})
    return json.loads(raw)


def test_http_status_pairs_failed_with_its_stored_failure(tmp_path: Path, backend: str) -> None:
    """``GET /runs/<id>`` never says ``failed`` without the failure, nor before the run failed."""

    store, base = store_case(tmp_path, backend, "snap-http")
    Store(store, policy=None).close()
    service = Service(store, token=_TOKEN, tasks={}, queue=False)
    _host, port = service.start()

    def read(run_id: str):
        body = _read_http(f"http://127.0.0.1:{port}/runs/{run_id}")
        return body.get("status"), body.get("failed") is not None

    allowed = {
        _open_first: ((None, False), ("running", False)),
        _stop_failed: (("running", False), ("failed", True)),
    }
    try:
        for scene, answers in allowed.items():
            for at, answer, _before, _after in _each_statement(store, base, scene, read):
                assert answer in answers, f"a write after statement {at} read {answer}"
    finally:
        service.stop()
        clear_drain()


_ORDER = (None, "queued", "running", "failed")


def _post_and_hang_up(base: str, body: dict) -> None:
    """POST a run and close the connection without reading the reply."""

    headers = {"Authorization": f"Bearer {_TOKEN}", "Content-Type": "application/json"}
    request = urllib.request.Request(
        base + "/runs", data=json.dumps(body).encode(), headers=headers
    )
    try:
        _OPENER.open(request, timeout=10).close()
    except urllib.error.HTTPError as exc:
        exc.close()


def test_polling_runs_as_they_start_reads_no_status_they_did_not_have(
    tmp_path: Path, backend: str
) -> None:
    """Poll queued runs whose only tool is blocked: none reads failed until the tool raises."""

    store, base_id = store_case(tmp_path, backend, "snap-poll")
    inside: dict[str, threading.Event] = {}
    release: dict[str, threading.Event] = {}

    def open_ticket(input: dict) -> dict:
        inside[input["run"]].set()
        assert release[input["run"]].wait(20)
        raise LookupError("no manager")

    def task(call: Call):
        return run(
            name="onboard",
            goal="Onboard the new hire",
            steps=(Step("open_ticket", tool="open", system="tickets"),),
            tools=(Tool("open", open_ticket),),
            store=call.store,
            run_id=call.run_id,
            tool_allow={"tickets"},
            input=call.input,
        )

    service = Service(store, token=_TOKEN, tasks={"onboard": task}, queue=True)
    _host, port = service.start()
    url = f"http://127.0.0.1:{port}"

    def http_word(run_id: str):
        body = _read_http(f"{url}/runs/{run_id}")
        if body.get("status") == "failed":
            assert body.get("failed"), body
        return body.get("status")

    def direct_word(run_id: str):
        try:
            return run_status(store, run_id).status
        except UnknownStore:
            return None

    def poll(read: Callable, run_id: str, seen: list, stop: threading.Event) -> None:
        try:
            while not stop.is_set():
                seen.append((read(run_id), release[run_id].is_set()))
        except BaseException as exc:
            seen.append(exc)

    started = 0
    stops: list[threading.Event] = []
    deadline = time.monotonic() + 1.5
    try:
        while started < 3 or time.monotonic() < deadline:
            started += 1
            run_id = f"{base_id}-{started}"
            inside[run_id], release[run_id] = threading.Event(), threading.Event()
            stop = threading.Event()
            stops.append(stop)
            reads: list[list] = [[], []]
            pollers = [
                threading.Thread(target=poll, args=(read, run_id, seen, stop))
                for read, seen in zip((http_word, direct_word), reads, strict=True)
            ]
            for poller in pollers:
                poller.start()
            body = {"task": "onboard", "run_id": run_id, "input": {"run": run_id}}
            _post_and_hang_up(url, body)
            entered = inside[run_id].wait(20)
            time.sleep(0.02)
            release[run_id].set()
            ended = time.monotonic() + 20
            while http_word(run_id) != "failed" and time.monotonic() < ended:
                time.sleep(0.005)
            stop.set()
            for poller in pollers:
                poller.join(20)
            assert entered, f"{run_id} never reached its tool"
            for seen in reads:
                for item in seen:
                    if isinstance(item, BaseException):
                        raise item
                words = [word for word, _released in seen]
                assert set(words) <= set(_ORDER), words
                early = [word for word, released in seen if word == "failed" and not released]
                assert not early, f"{run_id} read failed while its tool was blocked: {words}"
                ranks = [_ORDER.index(word) for word in words]
                assert ranks == sorted(ranks), f"{run_id} went backwards: {words}"
    finally:
        for event in (*release.values(), *stops):
            event.set()
        service.stop()
        clear_drain()


# --- the report's steps, and what a run waits on ------------------------------------------


def _renewal(store: str, run_id: str, *, tenant: str = "", name: str = "renewal"):
    return run(
        name=name,
        goal="Renew the contract.",
        steps=(
            Step("draft", prompt="Draft the renewal."),
            Step("create_po", tool="create_po", system="purchasing"),
            Step("payment_ok", approval=True),
            Step("countersigned", wait=True, timeout=86400),
            Step("file", prompt="File it."),
        ),
        tools=(Tool("create_po", lambda: {"po": "PO-1"}),),
        store=store,
        run_id=run_id,
        model=lambda step: f"{step.step} done",
        tool_allow={"purchasing"},
        tenant_id=tenant,
    )


def _renewed(store: str, run_id: str) -> None:
    """Take the renewal through its approval and its wait to done."""

    _renewal(store, run_id)
    approve(store, run_id, "payment_ok", by="cfo", request=asked_request(store, run_id))
    _renewal(store, run_id)
    signal(store, run_id, "countersigned", {"by": "vendor"})
    assert _renewal(store, run_id).status == "done"


def test_after_retry_from_the_report_keeps_task_order(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "order")
    _renewed(store, run_id)

    # The approval and the wait open again, after the steps that ran before them.
    retry_from(store, run_id, "create_po", by="ops")
    assert _renewal(store, run_id).status == "waiting"

    steps = run_report(store, run_id)["steps"]
    # The wait was opened again and not reached yet, so it has no row to list.
    assert [step["name"] for step in steps] == ["draft", "create_po", "payment_ok", "file"]
    tries = [item["at"] for item in steps[1]["attempts"]]
    assert len(tries) == 2 and tries == sorted(tries)


def test_retry_from_with_only_keeps_the_later_approval_and_the_wait(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "only")
    _renewed(store, run_id)

    # The wait got its signal and the last step is finished: nothing is left to approve.
    retry_from(store, run_id, "create_po", by="ops", only=())
    again = _renewal(store, run_id)

    assert again.status == "done"
    assert "countersigned" in again.replayed


@pytest.mark.parametrize("queue", [False, True])
def test_get_run_says_what_it_waits_on_and_lists_the_task_steps(
    tmp_path: Path, queue: bool
) -> None:
    store = str(tmp_path / "serve.sqlite")
    assert _renewal(store, "r-1").status == "waiting"
    service = Service(store, queue=queue, tasks={})
    _host, port = service.start()
    try:
        code, body = _get(f"http://127.0.0.1:{port}/runs/r-1")
    finally:
        service.stop()

    assert code == 200 and body["status"] == "waiting"
    assert body["waiting_on"] == {
        "step": "payment_ok",
        "kind": "approval",
        "deadline": None,
        "request": asked_request(store, "r-1"),
    }
    assert [step["name"] for step in body["steps"]] == ["draft", "create_po", "payment_ok"]
    assert [step["status"] for step in body["steps"]] == ["done", "done", "pending"]
    assert body["steps"] == run_report(store, "r-1")["steps"]


def test_keel_runs_show_json_says_what_it_waits_on(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "show")
    assert _renewal(store, run_id).status == "waiting"
    approve(store, run_id, "payment_ok", by="cfo", request=request_of(store, run_id, "payment_ok"))
    assert _renewal(store, run_id).status == "waiting"

    assert runs_main(["show", run_id, "--store", store, "--json"]) == 0
    waiting_on = json.loads(capsys.readouterr().out)["waiting_on"]

    assert (waiting_on["step"], waiting_on["kind"]) == ("countersigned", "wait")
    assert waiting_on["deadline"] is not None


def test_keel_runs_list_filters_like_list_runs_and_shows_the_wait(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "list.sqlite")
    _renewal(store, "north-1", tenant="northwind")
    _renewal(store, "south-1", tenant="southwind")
    _renewal(store, "south-2", tenant="southwind", name="audit")
    label(store, "south-1", "miss", by="ops")

    def listed(*flags: str) -> list[dict]:
        assert runs_main(["list", "--store", store, "--json", *flags]) == 0
        return json.loads(capsys.readouterr().out)["runs"]

    assert [row["run_id"] for row in listed("--tenant", "southwind")] == ["south-1", "south-2"]
    assert [row["run_id"] for row in listed("--task", "audit")] == ["south-2"]
    assert [row["run_id"] for row in listed("--label", "miss")] == ["south-1"]
    asked = asked_request(store, "north-1")
    assert listed("--tenant", "northwind")[0]["waiting_on"] == {
        "step": "payment_ok",
        "kind": "approval",
        "deadline": None,
        "request": asked,
    }

    assert runs_main(["list", "--store", store, "--tenant", "northwind"]) == 0
    assert f"waiting on payment_ok (approval request {asked})" in capsys.readouterr().out


def test_a_step_in_flight_reads_started(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "flight")
    called, release = threading.Event(), threading.Event()

    def model(step: object) -> str:
        called.set()
        release.wait(10)
        return "ok"

    steps = (Step("answer"), Step("next"))
    worker = threading.Thread(target=lambda: _run(store, run_id, steps, model=model))
    worker.start()
    try:
        assert called.wait(10)
        during = run_report(store, run_id)["steps"]
    finally:
        release.set()
        worker.join(10)

    # Every step has a status, so a client reading ``step["status"]`` never fails on a run
    # that is running.
    assert [(step["name"], step["status"], step["attempts"]) for step in during] == [
        ("answer", "started", [])
    ]


def test_the_run_view_opens_the_store_once_and_reads_the_status_once(
    layout: tuple[str, str | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, schema = layout
    _run(store, "ends", (Step("answer"),), schema=schema)
    _run(store, "asks", _APPROVAL, schema=schema)
    opened: list[object] = []
    reads: list[str] = []
    real_open, real_read = report.open_readonly, control._status_rows
    monkeypatch.setattr(
        report, "open_readonly", lambda *a, **k: opened.append(a) or real_open(*a, **k)
    )
    monkeypatch.setattr(
        control, "_status_rows", lambda reader, run: reads.append(run) or real_read(reader, run)
    )
    for run_id, status in (("ends", "done"), ("asks", "waiting")):
        opened.clear()
        reads.clear()
        assert report.run_view(store, run_id, schema=schema)["status"] == status
        assert (len(opened), reads) == (1, [run_id])


def test_the_parts_of_a_run_view_are_from_one_moment(
    layout: tuple[str, str | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, schema = layout
    _run(store, "r", _APPROVAL, schema=schema)
    real_close, moved = ReadStore.close, []

    def close(self: ReadStore) -> None:
        real_close(self)
        if not moved:
            # The run goes on, and pays for a step, as soon as the view has let go of the store.
            moved.append(True)
            approve(store, "r", "ok", by="ops", schema=schema, request=request)
            _run(store, "r", _APPROVAL, schema=schema)

    request = asked_request(store, "r", schema=schema)
    before = report.run_view(store, "r", schema=schema)
    monkeypatch.setattr(ReadStore, "close", close)
    view = report.run_view(store, "r", schema=schema)
    monkeypatch.undo()
    assert moved and view == before
    after = report.run_view(store, "r", schema=schema)
    assert (before["status"], before["settled"]) == ("waiting", 1)
    assert (after["status"], after["settled"]) == ("done", 2)


def test_a_pause_is_not_listed_as_a_step(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from keel.ops.pause import pause_run
    from keel.ops.report import render_report, run_view

    store = str(tmp_path / "paused.sqlite")
    called, release = threading.Event(), threading.Event()

    def model(step: object) -> str:
        called.set()
        release.wait(10)
        return "ok"

    steps = (Step("answer"), Step("next"))
    worker = threading.Thread(target=lambda: _run(store, "p1", steps, model=model))
    worker.start()
    try:
        assert called.wait(10)
        # Paused while a step runs: the run stops at the step boundary, interrupted.
        pause_run(store, "p1", by="ops")
    finally:
        release.set()
        worker.join(10)

    view = run_view(store, "p1")
    assert (view["status"], view["paused"]) == ("interrupted", "paused by ops")
    assert [(step["name"], step["status"]) for step in view["steps"]] == [("answer", "done")]
    assert "**paused**" not in render_report(run_report(store, "p1"))
    assert runs_main(["show", "p1", "--store", store]) == 0
    shown = capsys.readouterr().out
    assert "model paused" not in shown and "(paused by ops)" in shown
    # ``list --status paused`` keeps the runs a pause holds, whatever their status.
    _run(store, "p2", (Step("answer"),))
    assert runs_main(["list", "--status", "paused", "--store", store]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert len(listed) == 1 and listed[0].startswith("p1  interrupted (paused by ops)")


def test_a_decision_on_an_unknown_run_says_no_such_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "known.sqlite")
    _run(store, "r1", (Step("answer"),))
    for verb in ("approve", "deny"):
        said = [verb, "nope", "review", "--request", "abc", "--by", "ops", "--store", store]
        assert runs_main(said) == 1
        assert capsys.readouterr().err.strip() == "no such run: nope"


# --- traces -------------------------------------------------------------------------------


def test_a_trace_renders_and_walks_back_to_the_run(tmp_path: Path, capsys) -> None:
    path = str(tmp_path / "trace.sqlite")
    with Store(path) as store:
        log = TraceLog(store)
        for span_id, parent_id, kind, name in (
            ("r:run", "", "run", "r"),
            ("r:turn:0", "r:run", "turn", "turn 0"),
            ("r:tool:call_1", "r:turn:0", "tool", "get_contact"),
            ("r:node:grant", "r:run", "node", "grant"),
            ("r:activity:dag_grant", "r:node:grant", "activity", "dag_grant"),
        ):
            log.record(trace_id="r", span_id=span_id, parent_id=parent_id, kind=kind, name=name)
        again = log.record(
            trace_id="r",
            span_id="r:tool:call_1",
            parent_id="r:turn:0",
            kind="tool",
            name="get_contact",
            status="error",
            detail="timeout",
        )
        assert again.status == "error"
        assert len(log.spans("r")) == 5
        rendered = log.render("r")
        for line in (
            "run r [ok]",
            "turn turn 0 [ok]",
            "tool get_contact [error] timeout",
            "node grant [ok]",
            "activity dag_grant [ok]",
        ):
            assert line in rendered
        assert main(["r", "--store", path]) == 0
        assert "activity dag_grant" in capsys.readouterr().out
        assert main(["missing", "--store", path]) == 1


def test_keel_traces_prints_every_try_of_a_step(tmp_path: Path, capsys) -> None:
    store = tmp_path / "tries.sqlite"
    calls = {"n": 0}

    def lookup() -> dict:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("crm is down")
        return {"ok": True}

    retried = Step("lookup", tool="lookup", system="crm", access="read", retry=Retry(3))
    result = _run(store, "r-1", (Step("draft"), retried), Tool("lookup", lookup))
    assert result.status == "done"
    assert main(["r-1", "--store", str(store)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "run r-1 [ok]",
        "  model draft [ok]",
        "    try 1 (first): done",
        "  tool lookup [error] ConnectionError",
        "    try 1 (first): error ConnectionError: crm is down",
        "    try 2 (retry): error ConnectionError: crm is down",
        "    try 3 (retry): done",
        "  tool lookup [ok] retried",
    ]


def test_a_child_that_finishes_later_extends_its_parent(tmp_path: Path) -> None:
    with Store(tmp_path / "extend.sqlite") as store:
        log = TraceLog(store)
        parent = log.record(trace_id="r", span_id="r:run", parent_id="", kind="run", name="r")
        other = log.record(trace_id="r", span_id="r:other", parent_id="", kind="run", name="other")
        log.open(trace_id="r", span_id="r:tool:1", parent_id="r:run", kind="tool", name="lookup")
        log.close(trace_id="r", span_id="r:tool:1", status="ok")
        spans = {span.span_id: span for span in log.spans("r")}
        tool, whole, decoy = spans["r:tool:1"], spans["r:run"], spans["r:other"]
        assert tool.ended_ns is not None and whole.ended_ns is not None
        assert tool.ended_ns <= whole.ended_ns
        assert whole.ended_ns > parent.ended_ns
        assert decoy.ended_ns == other.ended_ns


def test_cancelling_a_late_span_leaves_its_ended_parent(tmp_path: Path) -> None:
    with Store(tmp_path / "cancel.sqlite") as store:
        log = TraceLog(store)
        parent = log.record(trace_id="r", span_id="r:run", parent_id="", kind="run", name="r")
        log.open(trace_id="r", span_id="r:tool:1", parent_id="r:run", kind="tool", name="lookup")
        log.cancel_run("r")
        whole, tool = log.spans("r")
        assert (tool.status, whole.ended_ns) == ("cancelled", parent.ended_ns)
        assert tool.ended_ns is not None and tool.ended_ns > parent.ended_ns


def test_ending_a_span_whose_run_was_pruned_adds_no_row(tmp_path: Path) -> None:
    with Store(tmp_path / "pruned.sqlite") as store:
        log = TraceLog(store)
        log.close(trace_id="r", span_id="r:tool:1", status="cancelled")
        assert log.spans("r") == []
