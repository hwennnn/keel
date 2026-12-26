"""An accepted job outlives a store that fails for a moment before its task starts."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from tests.support import reserve_hold, store_case

import keel.ops.tick as ticking
import keel.runtime.queue as queueing
import keel.serve.app as serve
from keel import (
    App,
    FakeMessages,
    Step,
    StoreUnavailable,
    Tool,
    current_credential,
    durable_tool,
    run,
    run_status,
    signal,
    wait_for,
    wrap_messages,
)
from keel.errors import KeelError, PolicyError, StepMismatch
from keel.ops.actions import cancel_run
from keel.ops.report import run_view
from keel.ops.tick import tick
from keel.runtime.control import HOST_TEMPORAL, open_attempt, run_host
from keel.runtime.keys import QUEUED_HEAD
from keel.runtime.queue import enqueue, job_view, queued
from keel.runtime.tasks import call_task
from keel.serve.app import Service
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.dialect import prefix_range
from keel.store.readonly import ReadStore, open_readonly
from keel.testing import fake_clock


def _away(backend: str) -> Exception:
    """What the driver raises when the store is away for one read."""

    if backend == "postgres":
        import psycopg

        return psycopg.OperationalError("server closed the connection unexpectedly")
    return sqlite3.OperationalError("unable to open database file")


# The reads between the 202 and the task function, by what each asks the store for.
_READS = {
    "the queue": lambda sql, params, run: params == prefix_range(QUEUED_HEAD),
    "the job": lambda sql, params, run: params == (QUEUED_HEAD + run,),
    "the fence": lambda sql, params, run: "run_fence" in sql and params == (run,),
    "the stored input": lambda sql, params, run: params == (f"{run}:task",),
}


class _Flaky:
    """Makes one kind of read fail while ``left`` is above 0, whichever class makes it."""

    def __init__(self, patch: pytest.MonkeyPatch, backend: str, read: str, run_id: str) -> None:
        self.left = 0
        for owner in (ReadStore, Store):
            for name in ("fetchone", "fetchall"):
                self._wrap(patch, owner, name, backend, read, run_id)
        real = queueing._one

        def one(conn: Any, key: str) -> Any:
            if self.left > 0 and _READS[read]("", (key,), run_id):
                self.left -= 1
                raise _away(backend)
            return real(conn, key)

        patch.setattr(queueing, "_one", one)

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


def _accept(store: str, run_id: str, token: str = "") -> None:
    said = enqueue(store, task="t", run_id=run_id, data={}, limit=10_000, token=token)
    assert said == "accepted"


def _work(service: Service, run_id: str) -> None:
    """What ``_pump`` does for the job of ``run_id``, on this thread."""

    job = job_view(service.store, run_id)
    assert job is not None
    assert service._acquire_slot() and service._try_lock(run_id)
    service._run_job(job)


@pytest.mark.parametrize("read", ["the job", "the fence", "the stored input"])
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
    # Its server also runs the jobs other tests left in a shared database.
    assert [job for job in ran if job[0] == run_id] == [(run_id, {"who": "Dana"})]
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
    flaky = _Flaky(monkeypatch, "sqlite", "the queue", run_id)
    flaky.left = 5
    for _ in range(5):
        assert service._pump() is False
    said = capsys.readouterr().err
    assert said.count("the queue cannot be read, so queued runs wait") == 1
    assert "unable to open database file" in said


def test_the_log_says_which_run_an_error_belongs_to(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    def task(call: Any) -> Any:
        raise ValueError(f"bad row {call.input['row']}")

    store, run_id = store_case(tmp_path, backend, "which")
    service = Service(store, queue=True, tasks={"t": task})
    runs = {f"{run_id}-{row}": row for row in "abc"}
    for each, row in runs.items():
        assert enqueue(store, task="t", run_id=each, data={"row": row}, limit=10_000) == "accepted"
        _work(service, each)
    said = capsys.readouterr().err.splitlines()
    # The runs keep only the class, which is the same for the three.
    for each, row in runs.items():
        assert f"keel serve: run {each}: InternalError ValueError: bad row {row}" in said


def _app(store: str, *, waits: bool = False) -> App:
    return App(
        name="t",
        goal="g",
        steps=(*((Step("go", wait=True),) if waits else ()), Step("s", tool="x", system="x")),
        tools=(Tool("x", lambda: {"ok": 1}),),
        tool_allow=["x"],
        store=store,
    )


def _loop(call: Any) -> Any:
    """A wrapped loop that waits, then calls a tool."""

    with wrap_messages(
        FakeMessages([]), store=call.store, run_id=call.run_id, spend_cap=1, task="t"
    ):
        wait_for("go")
        return durable_tool(lambda: {"ok": 1}, name="x")()


_KINDS: dict[str, Any] = {
    "app": _app,
    "function": lambda store: lambda call: _app(store).run(call.run_id),
    "app, continued": lambda store: _app(store, waits=True),
    "function, continued": lambda store: lambda call: _app(store, waits=True).run(call.run_id),
    "loop, continued": lambda store: _loop,
}


def _lock_first_start(where: Any, store: str, shell: Any, patch: pytest.MonkeyPatch) -> list[Any]:
    """Hold the store's write lock during the first start only. Returns a list with one item
    per start made."""

    real = where.call_task
    starts: list[Any] = []

    def locks(task: Any, call: Any) -> Any:
        starts.append(call.run_id)
        if len(starts) > 1:
            return real(task, call)
        shell.execute("BEGIN IMMEDIATE")
        try:
            return real(task, call)
        finally:
            # Free again before the failure is handled: it can be stored, and the job dropped.
            shell.execute("ROLLBACK")

    patch.setattr(where, "call_task", locks)
    return starts


@pytest.mark.parametrize("kind", ["app", "app, continued"])
@pytest.mark.parametrize("by", ["worker", "tick"])
def test_a_run_a_lock_kept_from_opening_stays_queued(
    tmp_path: Path, kind: str, by: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file can be read and not written, for longer than a write waits."""

    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "0")
    store, run_id = store_case(tmp_path, "sqlite", "locked")
    tasks: dict[str, Any] = {"t": _KINDS[kind](store)}
    before = "waiting" if "continued" in kind else None
    if before:
        call = serve.Call(store=store, run_id=run_id, input={}, spend_cap=1.0, account_cap=None)
        assert call_task(tasks["t"], call).status == before
        signal(store, run_id, "go", {})
    shell = sqlite3.connect(store, isolation_level=None)
    where: Any = serve if by == "worker" else ticking
    starts = _lock_first_start(where, store, shell, monkeypatch)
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
            assert len(starts) == 1 and job_view(store, run_id) is not None
            assert run_status(store, run_id).status == before
            if by == "worker":
                _work(service, run_id)
            else:
                assert [one.outcome for one in tick(tasks, store)] == ["done"]
            assert run_status(store, run_id).status == "done"
            assert queued(store) == []
    finally:
        shell.close()


@pytest.mark.parametrize("kind", ["function", "function, continued", "loop, continued"])
@pytest.mark.parametrize("by", ["worker", "tick"])
def test_a_task_function_that_met_the_lock_is_not_called_again(
    tmp_path: Path, kind: str, by: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its code before ``run()`` may have acted, and the store holds nothing of that."""

    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "0")
    store, run_id = store_case(tmp_path, "sqlite", "called")
    inner = _KINDS[kind](store)
    acted: list[str] = []

    def task(call: Any) -> Any:
        acted.append(call.run_id)
        return inner(call)

    continued = "continued" in kind
    if continued:
        call = serve.Call(store=store, run_id=run_id, input={}, spend_cap=1.0, account_cap=None)
        assert call_task(inner, call).status == "waiting"
        signal(store, run_id, "go", {})
    shell = sqlite3.connect(store, isolation_level=None)
    where: Any = serve if by == "worker" else ticking
    _lock_first_start(where, store, shell, monkeypatch)
    try:
        with fake_clock() as clock:
            _accept(store, run_id)
            clock.advance(minutes=2)
            service = Service(store, queue=True, tasks={"t": task})
            if by == "worker":
                _work(service, run_id)
                assert service._pump() is False
            else:
                (ticked,) = tick({"t": task}, store)
                assert ticked.outcome == "error"
            assert acted == [run_id] and job_view(store, run_id) is None
            view = run_view(store, run_id)
            assert view["status"] == ("waiting" if continued else "failed")
            why = view["last_refusal"] if continued else view["failed"]
            assert why is not None and "send the same POST /runs again" in (why["message"] or "")

            # What the reason says to do.
            _accept(store, run_id)
            _work(service, run_id)
            assert acted == [run_id, run_id]
            assert run_status(store, run_id).status == "done"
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


# What a start that raised leaves: the job stays, or the run says why it ended.


def _down(store: str, backend: str) -> StoreUnavailable:
    """Keel's own error for a store that stayed away, as every write raises it."""

    if backend == "postgres":
        from keel.store.pgconn import PgLockBusy

        return PgLockBusy(store, "the store's write lock was not free")
    from keel.store.names import SqliteUnavailable

    return SqliteUnavailable(store, 1.0, _away(backend))


@pytest.mark.parametrize("continued", [False, True])
def test_a_start_that_changed_nothing_keeps_its_job(
    tmp_path: Path, backend: str, continued: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "nothing")
    if continued:
        _started(store, run_id, [])
    _accept(store, run_id)

    def away(task: Any, call: Any) -> Any:
        raise _down(store, backend)

    monkeypatch.setattr(serve, "call_task", away)
    service = Service(store, queue=True, tasks={"t": _app(store)})
    _work(service, run_id)
    assert job_view(store, run_id) is not None
    assert run_view(store, run_id)["last_refusal"] is None
    assert run_status(store, run_id).status == ("waiting" if continued else None)


@pytest.mark.parametrize("acts", ["app", "run", "durable_tool", "spend"])
def test_a_start_that_may_have_acted_is_not_made_again(
    tmp_path: Path, backend: str, acts: str
) -> None:
    """The same error, once the run holds something new: it ends, and says so."""

    store, run_id = store_case(tmp_path, backend, "acted")
    ran: list[str] = []

    def fail(*_args: Any) -> str:
        ran.append(acts)
        raise _down(store, backend)

    def task(call: Any) -> Any:
        if acts == "run":
            steps = (Step("a"),)
            return run(name="t", goal="g", steps=steps, store=store, model=fail, run_id=run_id)
        if acts == "durable_tool":
            return durable_tool(fail, store=store, run_id=run_id, name="x")()
        ledger = SpendLedger(store)
        try:
            reserve_hold(
                ledger,
                run_id=run_id,
                model="scripted",
                step_key=f"{run_id}:hold",
                owner_token="t",
                lease_seconds=30,
            )
        finally:
            ledger.close()
        return fail()

    app = App(name="t", goal="g", steps=(Step("a"),), store=store, model=fail)
    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": app if acts == "app" else task})
    _work(service, run_id)
    assert ran == [acts]
    assert job_view(store, run_id) is None
    assert _has_failed_mark(store, run_id)


def _has_failed_mark(store: str, run_id: str) -> bool:
    with open_readonly(store) as reader:
        sql = "SELECT 1 FROM idempotency WHERE key = ?"
        return reader.fetchone(sql, (f"{run_id}:failed",)) is not None


@pytest.mark.parametrize("error", [ValueError("bad task"), StoreUnavailable("some store")])
@pytest.mark.parametrize("by", ["worker", "tick"])
def test_an_error_that_is_not_this_stores_ends_the_run(
    tmp_path: Path, error: Exception, by: str
) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "own-error")

    def broken(call: Any) -> Any:
        raise error

    with fake_clock() as clock:
        _accept(store, run_id)
        clock.advance(minutes=2)
        if by == "worker":
            _work(Service(store, queue=True, tasks={"t": broken}), run_id)
        else:
            (ticked,) = tick({"t": broken}, store)
            assert ticked.outcome == "error"
        assert job_view(store, run_id) is None
        assert run_status(store, run_id).status == "failed"


def test_an_app_that_cannot_start_ends_the_run(tmp_path: Path) -> None:
    """Refused before the run opened, and not by the store: a new start would only repeat it."""

    store, run_id = store_case(tmp_path, "sqlite", "async")

    async def late() -> str:
        return "ok"

    app = App(
        name="t",
        goal="g",
        steps=(Step("s", tool="x", system="x"),),
        tools=(Tool("x", late),),
        tool_allow=["x"],
        store=store,
    )
    _accept(store, run_id)
    _work(Service(store, queue=True, tasks={"t": app}), run_id)
    assert job_view(store, run_id) is None
    failed = run_view(store, run_id)["failed"]
    assert failed is not None and failed["error"] == "AsyncFunctionError"


@pytest.mark.parametrize("by", ["worker", "tick"])
def test_a_waiting_run_says_why_its_accepted_start_was_lost(
    tmp_path: Path, backend: str, by: str
) -> None:
    """A waiting run takes no ``failed``, so the error is its last refused start."""

    store, run_id = store_case(tmp_path, backend, "waits")
    if by == "tick" and backend == "postgres":
        pytest.skip("tick reads every run of the shared database")
    _started(store, run_id, [])

    def broken(call: Any) -> Any:
        raise ValueError("the vendor list is empty")

    with fake_clock() as clock:
        _accept(store, run_id)
        clock.advance(minutes=2)
        if by == "worker":
            _work(Service(store, queue=True, tasks={"t": broken}), run_id)
        else:
            tick({"t": broken}, store)
    assert job_view(store, run_id) is None
    view = run_view(store, run_id)
    assert (view["status"], view["ready"], view["failed"]) == ("waiting", True, None)
    refusal = view["last_refusal"]
    assert refusal is not None
    assert refusal["error"] == "ValueError"
    assert "the vendor list" not in refusal["message"] and "log of the server" in refusal["message"]


@pytest.mark.parametrize("error", [ValueError("bad task"), PolicyError("not allowed")])
def test_a_job_stays_until_why_it_ended_is_stored(
    tmp_path: Path, error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real lock: the store can be read, and takes neither the failure nor the drop."""

    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "0")
    store, run_id = store_case(tmp_path, "sqlite", "unstored")
    shell = sqlite3.connect(store, isolation_level=None)
    ran: list[str] = []

    def task(call: Any) -> Any:
        ran.append(call.run_id)
        shell.execute("BEGIN IMMEDIATE")
        raise error

    # The drop would succeed: the lock ends right after the failure could not be stored.
    real = serve.store_end

    def end(*args: Any, **kwargs: Any) -> None:
        try:
            real(*args, **kwargs)
        finally:
            if shell.in_transaction:
                shell.execute("ROLLBACK")

    monkeypatch.setattr(serve, "store_end", end)
    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": task})
    _work(service, run_id)
    assert ran == [run_id] and job_view(store, run_id) is not None
    assert run_status(store, run_id).status is None

    _work(service, run_id)
    shell.close()
    # The task is not run again: its end is stored, and only then the job goes.
    assert ran == [run_id] and job_view(store, run_id) is None
    failed = run_view(store, run_id)["failed"]
    assert failed is not None and failed["error"] == type(error).__name__
    assert service._ended == {}


def test_a_stored_failure_whose_job_stayed_is_not_run_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "left")
    ran: list[str] = []

    def broken(call: Any) -> Any:
        ran.append(call.run_id)
        raise ValueError("bad task")

    def no_drop(*args: Any, **kwargs: Any) -> None:
        raise _away("sqlite")

    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": broken})
    with monkeypatch.context() as patch:
        patch.setattr(serve, "drop_job", no_drop)
        _work(service, run_id)
    assert job_view(store, run_id) is not None
    _work(service, run_id)
    assert ran == [run_id] and job_view(store, run_id) is None


def test_a_start_the_store_cannot_be_asked_about_is_judged_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "later")
    flaky = _Flaky(monkeypatch, "sqlite", "the fence", run_id)

    def away(task: Any, call: Any) -> Any:
        flaky.left = 1
        raise _down(store, "sqlite")

    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": _app(store)})
    with monkeypatch.context() as patch:
        patch.setattr(serve, "call_task", away)
        _work(service, run_id)
    assert list(service._ended) == [run_id] and job_view(store, run_id) is not None
    # It changed nothing, which the store says now: the run is started.
    _work(service, run_id)
    assert run_status(store, run_id).status == "done" and service._ended == {}


def test_a_failure_is_not_stored_over_a_start_another_process_makes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "peer")

    def broken(call: Any) -> Any:
        raise ValueError("bad task")

    def no_store(*args: Any, **kwargs: Any) -> None:
        raise _away("sqlite")

    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": broken})
    with monkeypatch.context() as patch:
        patch.setattr(serve, "store_end", no_store)
        _work(service, run_id)
    open_attempt(store, run_id, 1.0)
    _work(service, run_id)
    assert run_status(store, run_id).status == "running"
    assert not _has_failed_mark(store, run_id) and job_view(store, run_id) is not None


def test_tick_starts_the_other_runs_when_a_failure_cannot_be_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "0")
    store = str(tmp_path / "tick.sqlite")
    shell = sqlite3.connect(store, isolation_level=None)
    ran: list[str] = []

    def task(call: Any) -> Any:
        ran.append(call.run_id)
        if call.run_id == "q1":
            shell.execute("BEGIN IMMEDIATE")
            raise ValueError("bad task")
        return _app(store).run(call.run_id)

    real = ticking.store_end

    def end(*args: Any, **kwargs: Any) -> None:
        try:
            real(*args, **kwargs)
        finally:
            shell.execute("ROLLBACK")

    monkeypatch.setattr(ticking, "store_end", end)
    with fake_clock() as clock:
        _accept(store, "q1")
        clock.advance(seconds=1)
        _accept(store, "q2")
        clock.advance(minutes=2)
        first, second = tick({"t": task}, store)
    shell.close()
    assert (first.outcome, second.outcome, ran) == ("error", "done", ["q1", "q2"])
    assert "bad task. The run stays queued" in first.detail
    assert [job.run_id for job in queued(store)] == ["q1"]


def test_tick_goes_on_when_a_finished_job_cannot_be_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = str(tmp_path / "drop.sqlite")

    def no_drop(*args: Any, **kwargs: Any) -> None:
        raise _away("sqlite")

    monkeypatch.setattr(ticking, "drop_job", no_drop)
    with fake_clock() as clock:
        _accept(store, "q1")
        clock.advance(seconds=1)
        _accept(store, "q2")
        clock.advance(minutes=2)
        found = tick({"t": _app(store)}, store)
    # An error, so that the command exits 1: nobody would see a job that never goes.
    assert [one.outcome for one in found] == ["error", "error"]
    assert "the run is done" in found[0].detail and "still queued" in found[0].detail


def test_tick_says_so_when_a_ready_runs_job_cannot_be_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = str(tmp_path / "ready.sqlite")
    ran: list[Any] = []
    _started(store, "r1", ran)
    # Too new for ``unserved``: the run is started because it is ready.
    _accept(store, "r1")
    monkeypatch.setattr(ticking, "drop_job", _no_drop)
    (ticked,) = tick({"t": _task(ran)}, store)
    assert (ticked.outcome, len(ran)) == ("error", 1) and "the run is done" in ticked.detail


def test_tick_goes_on_when_a_ready_runs_job_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = str(tmp_path / "ready.sqlite")
    ran: list[Any] = []
    _started(store, "r1", ran)
    _started(store, "r2", ran)
    real, asked = ticking.job_view, []

    def flaky(*args: Any, **kwargs: Any) -> Any:
        asked.append(args)
        if len(asked) == 1:
            raise _away("sqlite")
        return real(*args, **kwargs)

    monkeypatch.setattr(ticking, "job_view", flaky)
    found = tick({"t": _task(ran)}, store)
    assert sorted(one.outcome for one in found) == ["done", "error"] and len(ran) == 1


def test_tick_does_not_start_a_queued_run_temporal_drives(tmp_path: Path) -> None:
    store = str(tmp_path / "temporal.sqlite")
    ran: list[Any] = []
    hosted = run_host.set(HOST_TEMPORAL)
    try:
        _started(store, "q1", ran)
    finally:
        run_host.reset(hosted)
    with fake_clock() as clock:
        _accept(store, "q1")
        clock.advance(minutes=2)
        (ticked,) = tick({"t": _task(ran)}, store)
    assert (ticked.outcome, ran) == ("skipped", [])
    assert job_view(store, "q1") is not None


def test_a_task_function_gets_the_tenant_its_run_was_started_for(tmp_path: Path) -> None:
    store = str(tmp_path / "tenant.sqlite")
    seen: list[str] = []

    def task(call: Any) -> Any:
        seen.append(call.tenant)
        steps = (Step("go", wait=True),)
        return run(name="t", goal="g", steps=steps, store=store, run_id="r1", tenant_id=call.tenant)

    for tenant in ("acme", ""):
        call = serve.Call(
            store=store, run_id="r1", input={}, spend_cap=1.0, account_cap=None, tenant=tenant
        )
        assert call_task(task, call).status == "waiting"
    assert seen == ["acme", "acme"]


def test_a_store_with_no_tables_yet_starts_a_task_function(tmp_path: Path) -> None:
    store = str(tmp_path / "bare.sqlite")
    with contextlib.closing(sqlite3.connect(store)) as db:
        db.execute("VACUUM")
    call = serve.Call(store=store, run_id="r1", input={}, spend_cap=1.0, account_cap=None)
    assert call_task(lambda given: _app(store).run(given.run_id), call).status == "done"


def test_a_cancelled_job_takes_what_is_kept_for_it_along(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "gone")
    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": _task([])})
    flaky = _Flaky(monkeypatch, "sqlite", "the fence", run_id)
    flaky.left = 1
    _work(service, run_id)
    assert service.store_wait(run_id) is not None
    cancel_run(store, run_id, by="ops", allow_unknown=True)
    service._pump()
    assert service.store_wait(run_id) is None and service._store_pauses == {}


def test_the_log_repeats_that_the_queue_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "again")
    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": _task([])})
    _Flaky(monkeypatch, "sqlite", "the queue", run_id).left = 3
    for ago in (0.0, 31.0):
        if service._unread_logged is not None:
            service._unread_logged -= ago
        assert service._pump() is False
    assert capsys.readouterr().err.count("the queue cannot be read") == 2


@pytest.mark.parametrize("continued", [False, True])
def test_a_waiting_job_says_why_and_when_it_is_tried_next(
    tmp_path: Path, continued: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.serve_support import _call, _get, _hold_claims

    store, run_id = store_case(tmp_path, "sqlite", "shown")
    if continued:
        _started(store, run_id, [])
    _accept(store, run_id)
    service = Service(store, queue=True, tasks={"t": _task([])})
    _hold_claims(tmp_path / "never")
    _host, port = service.start()
    base = f"http://127.0.0.1:{port}"
    try:
        status, body = _get(f"{base}/runs/{run_id}")
        assert (status, body["status"]) == (200, "queued") and "store_wait" not in body
        assert _call(f"{base}/ui/runs/{run_id}")[0] == 200

        flaky = _Flaky(monkeypatch, "sqlite", "the fence", run_id)
        flaky.left = 1
        _work(service, run_id)
        _status, body = _get(f"{base}/runs/{run_id}")
        why = "the store could not be read or written (OperationalError;"
        assert body["store_wait"]["why"].startswith(why)
        assert datetime.fromisoformat(body["store_wait"]["next_try"]).tzinfo is not None
        status, page = _call(f"{base}/ui/runs/{run_id}")
        assert status == 200 and b"queued" in page
        assert why.encode() in page and b"Next try at" in page
        assert str(tmp_path) not in json.dumps(body["store_wait"])

        assert _call(f"{base}/ui/runs/nobody")[0] == 404
        _work(service, run_id)
        _status, body = _get(f"{base}/runs/{run_id}")
        assert "store_wait" not in body and body["status"] != "queued"
        assert b"Next try at" not in _call(f"{base}/ui/runs/{run_id}")[1]
    finally:
        service.stop()


# A store that fails with the driver's own error, before the run of an App opens.


def _passing(name: str) -> Exception:
    if name == "cannot open":
        err = sqlite3.OperationalError("unable to open database file")
        err.sqlite_errorcode = sqlite3.SQLITE_CANTOPEN
        return err
    import psycopg

    return {
        "no free connection": psycopg.errors.TooManyConnections("sorry, too many clients already"),
        "serialization": psycopg.errors.SerializationFailure("could not serialize access"),
        "cut": psycopg.OperationalError("server closed the connection unexpectedly"),
        "closed": psycopg.InterfaceError("the connection is closed"),
    }[name]


@pytest.mark.parametrize(
    "name", ["cannot open", "no free connection", "serialization", "cut", "closed"]
)
@pytest.mark.parametrize("by", ["worker", "tick"])
def test_an_app_outlives_every_store_failure_that_may_pass(
    tmp_path: Path, name: str, by: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "passes")
    where: Any = serve if by == "worker" else ticking

    def away(task: Any, call: Any) -> Any:
        raise _passing(name)

    app = _app(store)
    with fake_clock() as clock:
        _accept(store, run_id)
        clock.advance(minutes=2)
        service = Service(store, queue=True, tasks={"t": app})
        with monkeypatch.context() as patch:
            patch.setattr(where, "call_task", away)
            _work(service, run_id) if by == "worker" else tick({"t": app}, store)
        assert job_view(store, run_id) is not None and run_status(store, run_id).status is None
        _work(service, run_id) if by == "worker" else tick({"t": app}, store)
        assert run_status(store, run_id).status == "done" and queued(store) == []


def test_a_statement_the_store_does_not_know_ends_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "unknown")

    def wrong(task: Any, call: Any) -> Any:
        with contextlib.closing(sqlite3.connect(":memory:")) as db:
            db.execute("SELECT nothing FROM nowhere")

    monkeypatch.setattr(serve, "call_task", wrong)
    _accept(store, run_id)
    _work(Service(store, queue=True, tasks={"t": _app(store)}), run_id)
    assert run_status(store, run_id).status == "failed" and queued(store) == []


# A start that ended while its job could not be dropped.


def _no_drop(*args: Any, **kwargs: Any) -> None:
    raise _away("sqlite")


_ENDS: dict[str, Any] = {
    "failed": None,
    "done": lambda store: lambda call: _app(store).run(call.run_id),
    "app waits": lambda store: lambda call: _app(store, waits=True).run(call.run_id),
    "loop waits": lambda store: _loop,
}


def _ending(kind: str, store: str, ran: list[str]) -> Any:
    def task(call: Any) -> Any:
        ran.append(call.run_id)
        if kind == "failed" and len(ran) == 1:
            raise ValueError("bad task")
        return _ENDS["done" if kind == "failed" else kind](store)(call)

    return task


@pytest.mark.parametrize("kind", list(_ENDS))
def test_a_start_that_ended_is_only_dropped_on_the_next_turn(
    tmp_path: Path, backend: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "ended")
    ran: list[str] = []
    service = Service(store, queue=True, tasks={"t": _ending(kind, store, ran)})
    _accept(store, run_id)
    with monkeypatch.context() as patch:
        patch.setattr(serve, "drop_job", _no_drop)
        _work(service, run_id)
        _work(service, run_id)
    assert job_view(store, run_id) is not None
    _work(service, run_id)
    assert ran == [run_id] and job_view(store, run_id) is None and service._ended == {}


@pytest.mark.parametrize("kind", list(_ENDS))
@pytest.mark.parametrize("to", ["the same server", "another server"])
def test_a_post_sent_again_before_the_drop_starts_the_run(
    tmp_path: Path, backend: str, kind: str, to: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.serve_support import _hold_claims, _post

    store, run_id = store_case(tmp_path, backend, "again")
    ran: list[str] = []
    service = Service(store, queue=True, tasks={"t": _ending(kind, store, ran)})
    _accept(store, run_id)
    with monkeypatch.context() as patch:
        patch.setattr(serve, "drop_job", _no_drop)
        _work(service, run_id)
    first = job_view(store, run_id)
    other = service if to == "the same server" else Service(store, queue=True, tasks=service.tasks)
    _hold_claims(tmp_path / "never")
    _host, port = other.start()
    try:
        body = {"task": "t", "run_id": run_id, "input": {}}
        assert _post(f"http://127.0.0.1:{port}", body)[0] == 202
        assert job_view(store, run_id) != first
        _work(service, run_id)
    finally:
        other.stop()
    # What the first start left was not used for the new job.
    assert ran == [run_id, run_id] and job_view(store, run_id) is None


def test_a_post_sent_again_before_the_end_is_stored_starts_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store holds nothing of the first start: only this server knows of it."""

    from tests.serve_support import _hold_claims, _post

    store, run_id = store_case(tmp_path, "sqlite", "untold")
    ran: list[str] = []
    service = Service(store, queue=True, tasks={"t": _ending("failed", store, ran)})
    _accept(store, run_id)
    with monkeypatch.context() as patch:
        patch.setattr(serve, "store_end", _no_drop)
        _work(service, run_id)
    _hold_claims(tmp_path / "never")
    _host, port = service.start()
    try:
        body = {"task": "t", "run_id": run_id, "input": {}}
        assert _post(f"http://127.0.0.1:{port}", body)[0] == 202
        _work(service, run_id)
    finally:
        service.stop()
    assert ran == [run_id, run_id] and run_status(store, run_id).status == "done"


def test_a_post_sent_again_after_a_waiting_run_refused_its_start_is_a_new_job(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refused start is an event only, and no mark of the run."""

    store, run_id = store_case(tmp_path, backend, "event")
    _started(store, run_id, [])
    _accept(store, run_id)
    first = job_view(store, run_id)

    def broken(call: Any) -> Any:
        raise ValueError("bad task")

    monkeypatch.setattr(serve, "drop_job", _no_drop)
    service = Service(store, queue=True, tasks={"t": broken})
    _work(service, run_id)
    # As a POST to that server: its own claim, which is running out, says nothing.
    _accept(store, run_id, service._claims.token)
    assert job_view(store, run_id) != first


@pytest.mark.parametrize("state", ["not started", "waiting", "running"])
def test_a_post_sent_again_keeps_the_place_of_a_job_whose_start_has_not_ended(
    tmp_path: Path, backend: str, state: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "place")
    if state == "waiting":
        _started(store, run_id, [])
    _accept(store, run_id)
    first = job_view(store, run_id)
    if state == "running":
        open_attempt(store, run_id, 1.0)
    _accept(store, run_id)
    assert job_view(store, run_id) == first


def test_tick_keeps_a_job_whose_failure_it_could_not_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "kept")

    def broken(call: Any) -> Any:
        raise ValueError("bad task")

    # Only the failure cannot be stored: the drop would work.
    monkeypatch.setattr(ticking, "store_end", _no_drop)
    with fake_clock() as clock:
        _accept(store, run_id)
        clock.advance(minutes=2)
        (ticked,) = tick({"t": broken}, store)
    assert ticked.outcome == "error" and job_view(store, run_id) is not None


# What the run says about the error.


@pytest.mark.parametrize("continued", [False, True])
def test_a_run_shows_keels_own_words_scrubbed_and_never_those_of_another_error(
    tmp_path: Path, continued: bool
) -> None:
    from tests.secret_cases import opaque

    token = opaque("srv")

    class Mine(KeelError):
        """A user's class: its words are the user's."""

    def said(name: str, error: Exception) -> tuple[str, str]:
        store, run_id = store_case(tmp_path, "sqlite", name)
        if continued:
            _tenant_run(store, run_id, token, waits=True)

        def task(call: Any) -> Any:
            if not continued:
                _tenant_run(store, "other", token, waits=False)
            raise error

        assert (
            enqueue(store, task="t", run_id=run_id, data={}, limit=9, tenant="tenant-b")
            == "accepted"
        )
        _work(Service(store, queue=True, tasks={"t": task}), run_id)
        view = run_view(store, run_id)
        why = view["last_refusal"] if continued else view["failed"]
        assert why is not None and (view["failed"] is None) == continued
        return str(why["error"]), str(why["message"])

    error, words = said("keel", StepMismatch("r1", f"ask {token}"))
    assert error == "StepMismatch" and "step ask" in words
    assert token not in words
    for name, raised in (
        ("user", ValueError("/srv/customers.csv")),
        ("mine", Mine("/srv/customers.csv")),
    ):
        error, words = said(name, raised)
        assert error == type(raised).__name__
        assert "/srv" not in words and "log of the server" in words


def _tenant_run(store: str, run_id: str, token: str, *, waits: bool) -> None:
    """A run of tenant-b whose tool asks for the tenant's secret, so that Keel knows it."""

    App(
        name="t",
        goal="g",
        steps=(
            Step("s", tool="x", system="x"),
            *((Step("go", wait=True),) if waits else ()),
        ),
        tools=(Tool("x", lambda: {"ok": bool(current_credential())}),),
        tool_allow=["x"],
        store=store,
        tenant_id="tenant-b",
        credentials=lambda tenant, system: token,
    ).run(run_id)


def test_a_done_run_gets_no_last_refusal(tmp_path: Path) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "finished")

    def task(call: Any) -> Any:
        _app(store).run(call.run_id)
        raise ValueError("after the run")

    _accept(store, run_id)
    _work(Service(store, queue=True, tasks={"t": task}), run_id)
    view = run_view(store, run_id)
    assert (view["status"], view["last_refusal"]) == ("done", None)
    with open_readonly(store) as reader:
        sql = "SELECT 1 FROM events WHERE entity = ? AND field = 'start_refused'"
        assert reader.fetchone(sql, (run_id,)) is None
