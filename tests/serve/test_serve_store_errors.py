"""An accepted job outlives a store that fails for a moment before its task starts."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from tests.support import store_case

import keel.ops.tick as ticking
import keel.serve.app as serve
from keel import App, Step, StoreUnavailable, Tool, run, run_status, signal
from keel.ops.tick import tick
from keel.runtime.keys import QUEUED_HEAD
from keel.runtime.queue import enqueue, job_view, queued
from keel.serve.app import Service
from keel.store.db import Store
from keel.store.dialect import prefix_range
from keel.store.readonly import ReadStore
from keel.testing import fake_clock


def _away(backend: str) -> Exception:
    """What the driver raises when the store is away for one read."""

    if backend == "postgres":
        import psycopg

        return psycopg.OperationalError("server closed the connection unexpectedly")
    return sqlite3.OperationalError("unable to open database file")


# The reads between the 202 and the task function, by what each asks the store for.
_READS = {
    "the job": lambda sql, params, run: params == _QUEUE_RANGE,
    "the fence": lambda sql, params, run: "run_fence" in sql and params == (run,),
    "the stored input": lambda sql, params, run: params == (f"{run}:task",),
}
_QUEUE_RANGE = prefix_range(QUEUED_HEAD)


class _Flaky:
    """Makes one kind of read fail while ``left`` is above 0, whichever class makes it."""

    def __init__(self, patch: pytest.MonkeyPatch, backend: str, read: str, run_id: str) -> None:
        self.left = 0
        for owner in (ReadStore, Store):
            for name in ("fetchone", "fetchall"):
                self._wrap(patch, owner, name, backend, read, run_id)

    def _wrap(self, patch: Any, owner: Any, name: str, backend: str, read: str, run: str) -> None:
        real = getattr(owner, name)

        def fetch(store: Any, sql: str, params: Any = ()) -> Any:
            if self.left > 0 and _READS[read](sql, params, run):
                self.left -= 1
                raise _away(backend)
            return real(store, sql, params)

        patch.setattr(owner, name, fetch)


def _task(ran: list[tuple[str, dict[str, Any]]]):
    def task(call: Any) -> Any:
        ran.append((call.run_id, dict(call.input)))
        return run(
            name="t",
            goal="g",
            steps=(Step("go", wait=True), Step("answer")),
            store=call.store,
            model=lambda step: "ok",
            run_id=call.run_id,
            input=call.input or None,
        )

    return task


def _started(store: str, run_id: str, ran: list[Any]) -> None:
    """A run that was started with an input, waited, and can go on now."""

    call = serve.Call(
        store=store, run_id=run_id, input={"who": "Dana"}, spend_cap=1.0, account_cap=None
    )
    assert _task(ran)(call).status == "waiting"
    signal(store, run_id, "go", {})
    ran.clear()


def _accept(store: str, run_id: str) -> None:
    assert enqueue(store, task="t", run_id=run_id, data={}, limit=10_000) == "accepted"


def _work(service: Service, run_id: str) -> None:
    """What ``_pump`` does for the job of ``run_id``, on this thread."""

    job = job_view(service.store, run_id)
    assert job is not None
    assert service._acquire_slot() and service._try_lock(run_id)
    service._run_job(job)


@pytest.mark.parametrize("read", list(_READS))
def test_a_queued_job_outlives_a_store_error_before_its_task_starts(
    tmp_path: Path,
    backend: str,
    read: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store, run_id = store_case(tmp_path, backend, "flaky")
    ran: list[tuple[str, dict[str, Any]]] = []
    _started(store, run_id, ran)
    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": _task(ran)})
    flaky = _Flaky(monkeypatch, backend, read, run_id)
    job = job_view(store, run_id)
    assert job is not None
    assert service._acquire_slot() and service._try_lock(run_id)
    flaky.left = 1
    service._run_job(job)

    assert flaky.left == 0 and ran == []
    assert job_view(store, run_id) == job
    assert run_status(store, run_id).status != "failed"
    assert f"run {run_id} stays queued: the store failed" in capsys.readouterr().err
    assert not service._held(run_id) and service.pool_view()["busy"] == 0

    _work(service, run_id)
    # Started once, with the input the run was first started with.
    assert ran == [(run_id, {"who": "Dana"})]
    assert job_view(store, run_id) is None
    assert run_status(store, run_id).status == "done"
    assert service._store_pauses == {}


def test_a_running_server_starts_the_job_once_the_store_is_back(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.serve_support import _until

    store, run_id = store_case(tmp_path, backend, "back")
    ran: list[Any] = []
    _started(store, run_id, ran)
    _accept(store, run_id)
    flaky = _Flaky(monkeypatch, backend, "the fence", run_id)
    flaky.left = 1
    service = Service(store, queue=True, tasks={"t": _task(ran)})
    service.start()
    try:
        assert _until(lambda: job_view(store, run_id) is None, 30)
    finally:
        service.stop()
    assert ran == [(run_id, {"who": "Dana"})]
    assert run_status(store, run_id).status == "done"


def test_a_store_that_stays_down_is_asked_less_and_less_often(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "down")
    ran: list[Any] = []
    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": _task(ran)})
    flaky = _Flaky(monkeypatch, "sqlite", "the fence", run_id)
    flaky.left = 100
    pauses = []
    for _ in range(8):
        _work(service, run_id)
        pauses.append(service._store_pauses[run_id])
    assert pauses == [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]
    # The pump leaves the job alone meanwhile, and finds nothing else to start.
    assert service._pump() is False
    assert flaky.left == 92 and ran == []
    assert job_view(store, run_id) is not None


def test_a_job_that_cannot_be_dropped_is_not_started_again_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "nodrop")
    ran: list[str] = []

    def broken(call: Any) -> Any:
        ran.append(call.run_id)
        raise ValueError("bad task")

    def no_drop(*args: Any, **kwargs: Any) -> None:
        raise _away("sqlite")

    monkeypatch.setattr(serve, "drop_job", no_drop)
    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": broken})
    _work(service, run_id)
    assert ran == [run_id]
    assert service._pump() is False
    assert ran == [run_id]


def test_the_log_says_that_the_queue_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "unread")
    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": _task([])})
    flaky = _Flaky(monkeypatch, "sqlite", "the job", run_id)
    flaky.left = 5
    for _ in range(5):
        assert service._pump() is False
    said = capsys.readouterr().err
    assert said.count("the queue cannot be read, so queued runs wait") == 1
    assert "unable to open database file" in said


def _app(store: str) -> App:
    return App(
        name="t",
        goal="g",
        steps=(Step("s", tool="x", system="x"),),
        tools=(Tool("x", lambda: {"ok": 1}),),
        tool_allow=["x"],
        store=store,
    )


@pytest.mark.parametrize("kind", ["app", "function"])
@pytest.mark.parametrize("by", ["worker", "tick"])
def test_a_run_a_lock_kept_from_opening_stays_queued(
    tmp_path: Path, kind: str, by: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file can be read and not written, for longer than a write waits."""

    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "0")
    store, run_id = store_case(tmp_path, "sqlite", "locked")
    app = _app(store)
    tasks: dict[str, Any] = {"t": app if kind == "app" else lambda call: app.run(call.run_id)}
    shell = sqlite3.connect(store, isolation_level=None)
    where: Any = serve if by == "worker" else ticking
    real = where.call_task
    locked = [True]

    def call_task(task: Any, call: Any) -> Any:
        if not locked:
            return real(task, call)
        locked.clear()
        shell.execute("BEGIN IMMEDIATE")
        try:
            return real(task, call)
        finally:
            # Free again before the failure is handled: it could be stored, and the job dropped.
            shell.execute("ROLLBACK")

    monkeypatch.setattr(where, "call_task", call_task)
    try:
        with fake_clock() as clock:
            _accept(store, run_id)
            clock.advance(minutes=2)
            service = Service(store, queue=True, tasks=tasks)
            if by == "worker":
                _work(service, run_id)
            else:
                (ticked,) = tick(tasks, store)
                assert ticked.outcome == "error"
                assert "the store failed before the run started" in ticked.detail
            assert locked == [] and job_view(store, run_id) is not None
            assert run_status(store, run_id).status is None
            if by == "worker":
                _work(service, run_id)
            else:
                assert [one.outcome for one in tick(tasks, store)] == ["done"]
            assert run_status(store, run_id).status == "done"
            assert queued(store) == []
    finally:
        shell.close()


def test_a_store_error_after_the_run_opened_still_fails_it_visibly(tmp_path: Path) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "opened")

    def fails(call: Any) -> Any:
        def model(step: Any) -> str:
            raise StoreUnavailable("another store is away")

        return run(
            name="t", goal="g", steps=(Step("a"),), store=store, model=model, run_id=call.run_id
        )

    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": fails})
    _work(service, run_id)
    assert job_view(store, run_id) is None
    assert run_status(store, run_id).status == "failed"


def test_a_task_whose_own_store_is_away_fails_visibly(tmp_path: Path) -> None:
    """Only the server's store keeps a job queued: this job would never end."""

    store, run_id = store_case(tmp_path, "sqlite", "own")

    def broken(call: Any) -> Any:
        with Store(str(tmp_path / "no-such-folder" / "own.sqlite")):
            raise AssertionError("the folder is not there")

    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": broken})
    _work(service, run_id)
    assert job_view(store, run_id) is None
    assert run_status(store, run_id).status == "failed"


@pytest.mark.parametrize("read", ["the fence", "the stored input"])
def test_tick_keeps_a_queued_job_the_store_failed_under_and_starts_the_others(
    tmp_path: Path, read: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = str(tmp_path / "tick.sqlite")
    ran: list[Any] = []
    with fake_clock() as clock:
        _started(store, "q1", ran)
        _started(store, "q2", ran)
        _accept(store, "q1")
        clock.advance(seconds=1)
        _accept(store, "q2")
        clock.advance(minutes=2)
        flaky = _Flaky(monkeypatch, "sqlite", read, "q1")
        flaky.left = 1
        first, second = tick({"t": _task(ran)}, store)
        assert (first.run_id, first.outcome) == ("q1", "error")
        assert "the next tick tries it again" in first.detail
        assert (second.run_id, second.outcome) == ("q2", "done")
        assert ran == [("q2", {"who": "Dana"})]
        assert job_view(store, "q1") is not None

        (again,) = tick({"t": _task(ran)}, store)
        assert (again.run_id, again.outcome) == ("q1", "done")
        assert ran[1:] == [("q1", {"who": "Dana"})]
        assert queued(store) == []


def test_tick_does_not_start_a_ready_run_with_an_input_it_could_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = str(tmp_path / "ready.sqlite")
    ran: list[Any] = []
    _started(store, "r1", ran)
    real = ticking.call_task
    flaky = _Flaky(monkeypatch, "sqlite", "the stored input", "r1")

    def call_task(task: Any, call: Any) -> Any:
        flaky.left = 1
        return real(task, call)

    monkeypatch.setattr(ticking, "call_task", call_task)
    (ticked,) = tick({"t": _task(ran)}, store)
    assert (ticked.outcome, ran) == ("error", [])
    monkeypatch.setattr(ticking, "call_task", real)
    (ticked,) = tick({"t": _task(ran)}, store)
    assert (ticked.outcome, ran) == ("done", [("r1", {"who": "Dana"})])
