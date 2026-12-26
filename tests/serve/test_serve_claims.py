"""One server claims a queued job in the store before it calls the job's task."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.serve_cases import _job_row
from tests.serve_support import _get, _post, _served, _until

import keel.runtime.queue as queue
from keel import Step, Tool, durable_tool, run, run_status
from keel._clock import override_clock
from keel.errors import BudgetExceeded
from keel.ops.actions import cancel_run
from keel.ops.cli import main as runs_main
from keel.ops.overview import brief_lines, run_lines
from keel.ops.report import run_view
from keel.ops.tick import tick
from keel.runtime.control import mark_failed, open_attempt
from keel.runtime.queue import CLAIM_SECONDS, Claims, drop, enqueue, queued
from keel.runtime.tasks import Call
from keel.serve.app import Service
from keel.store.db import Store
from keel.store.idempotency import Idempotency
from keel.store.readonly import open_readonly

Layout = tuple[str, str | None]
_Make = Callable[..., Claims]


class _Clock:
    """A clock that stands still between two ``advance`` calls, however slow the machine is."""

    def __init__(self) -> None:
        self._at = datetime.now(UTC)

    def now(self) -> datetime:
        return self._at

    def advance(self, seconds: float) -> None:
        self._at += timedelta(seconds=seconds)


@contextlib.contextmanager
def _clock() -> Iterator[_Clock]:
    clock = _Clock()
    with override_clock(clock.now):
        yield clock


@pytest.fixture
def claims(layout: Layout) -> Iterator[_Make]:
    """Makes the ``Claims`` of another process. None of them is renewed after the test."""

    made: list[Claims] = []

    def make(lease_seconds: float = 30.0) -> Claims:
        made.append(Claims(*layout, lease_seconds))
        return made[-1]

    yield make
    for one in made:
        one._keys.clear()


def _task(called: list[str], own_code: Callable[[], object] = lambda: None) -> Any:
    def task(call: Any) -> Any:
        called.append(call.run_id)
        own_code()
        return run(
            name="t",
            goal="g",
            steps=(Step("answer"),),
            store=call.store,
            schema=call.schema,
            model=lambda step: "ok",
            run_id=call.run_id,
        )

    return task


def _accept(layout: Layout, run_id: str = "r") -> queue.Job:
    store, schema = layout
    said = enqueue(store, task="t", run_id=run_id, data={}, schema=schema, limit=99)
    assert said == "accepted"
    return _queued(layout, run_id)


def _open(layout: Layout, run_id: str, name: str) -> None:
    """A run of the task ``name`` whose server was killed before its first step."""

    task: Any = {"name": name, "tenant": "", "input": {}, "steps": ["answer"], "waits": []}
    open_attempt(layout[0], run_id, None, 1.0, task=task, schema=layout[1])


def _queued(layout: Layout, run_id: str = "r") -> queue.Job:
    return next(job for job in queued(layout[0], schema=layout[1]) if job.run_id == run_id)


def _claimed_by(layout: Layout, run_id: str = "r") -> str | None:
    row = _job_row(layout[0], run_id, layout[1])
    return None if row is None else row[0]


def _lease(layout: Layout) -> str:
    with Store(layout[0], migrate="off", schema=layout[1], policy=None) as db:
        row = db.fetchone(
            "SELECT lease_expires_at FROM idempotency WHERE key = ?", (queue.job_key("r"),)
        )
    assert row is not None
    return str(row["lease_expires_at"])


@contextlib.contextmanager
def _turns(layout: Layout, tasks: Any) -> Iterator[Callable[[], None]]:
    """A server whose dispatcher does not run: each call is one turn of it, to the end."""

    service = Service(layout[0], schema=layout[1], queue=True, tasks=tasks)

    def turn() -> None:
        service._pump()
        for worker in list(service._workers):
            worker.join(20)

    yield turn


def test_two_servers_call_a_task_function_once(layout: Layout) -> None:
    store, schema = layout
    called: list[str] = []
    tasks = {"t": _task(called, lambda: time.sleep(0.3))}
    ids = [f"r{n}" for n in range(4)]
    options = {"queue": True, "schema": schema, "workers": 4, "tasks": tasks}
    with _served(store, **options), _served(store, **options):
        for run_id in ids:
            _accept(layout, run_id)
        assert _until(lambda: not queued(store, schema=schema), 20)
    assert sorted(called) == ids
    assert {run_status(store, run_id, schema=schema).status for run_id in ids} == {"done"}


def test_a_claim_is_renewed_while_the_task_runs(layout: Layout, claims: _Make) -> None:
    with _clock() as clock:
        job = _accept(layout)
        server = claims()
        assert server.take(job) is True
        for _ in range(2):
            clock.advance(CLAIM_SECONDS - 1)
            until = (clock.now() + timedelta(seconds=CLAIM_SECONDS)).isoformat()
            assert _until(lambda until=until: _lease(layout) == until, 20)
        assert claims().take(job) is False
        # Renewed no more: it ends by itself.
        server.let_go(job)
        assert _until(lambda: not server._renewing, 20)
        clock.advance(CLAIM_SECONDS + 1)
        assert claims().take(job) is True


def test_a_dead_servers_job_is_started_once_its_claim_has_run_out(
    layout: Layout, claims: _Make
) -> None:
    called: list[str] = []
    with _clock() as clock, _turns(layout, {"t": _task(called)}) as turn:
        job = _accept(layout)
        dead = claims()
        assert dead.take(job) is True
        dead.let_go(job)
        turn()
        clock.advance(CLAIM_SECONDS - 0.1)
        turn()
        assert called == [] and _claimed_by(layout) == dead.token
        clock.advance(0.2)
        turn()
        assert called == ["r"] and _claimed_by(layout) is None


def test_a_claim_is_no_longer_than_a_short_lease(layout: Layout, claims: _Make) -> None:
    with _clock() as clock:
        job = _accept(layout)
        assert claims(2.0).take(job) is True
        clock.advance(1.9)
        assert claims(2.0).take(job) is False
        clock.advance(0.2)
        assert claims(2.0).take(job) is True


def test_a_server_that_lost_its_claim_does_not_end_the_next_ones(
    layout: Layout, claims: _Make
) -> None:
    store, schema = layout
    with _clock() as clock:
        job = _accept(layout)
        slow, next_one = claims(), claims()
        assert slow.take(job) is True
        clock.advance(CLAIM_SECONDS + 1)
        assert next_one.take(job) is True
        slow.release(job)
        assert _claimed_by(layout) == next_one.token
        assert enqueue(store, task="t", run_id="r", data={}, schema=schema, limit=9, again=True)
        drop(store, job, schema=schema, token=slow.token)
        assert _claimed_by(layout) == next_one.token


def test_a_job_whose_run_is_in_a_step_elsewhere_is_not_claimed(
    layout: Layout, claims: _Make
) -> None:
    store, schema = layout
    with _clock() as clock:
        job = _accept(layout)
        with Store(store, schema=schema, policy=None) as db:
            assert Idempotency(db).claim("r:answer", timedelta(seconds=30)).owner
        mine = claims()
        assert mine.take(job) is False and _claimed_by(layout) == ""
        clock.advance(31)
        assert mine.take(job) is True


def test_a_job_whose_run_is_open_but_in_no_step_is_claimed(layout: Layout, claims: _Make) -> None:
    """``run()`` lets a second start go on there, so its server need not wait."""

    store, schema = layout
    with _clock():
        job = _accept(layout)
        open_attempt(store, "r", None, 30.0, schema=schema)
        assert claims().take(job) is True


def test_a_job_off_the_queue_or_queued_anew_is_not_claimed(layout: Layout, claims: _Make) -> None:
    store, schema = layout
    with _clock() as clock:
        job = _accept(layout)
        clock.advance(1)
        assert enqueue(store, task="t", run_id="r", data={}, schema=schema, limit=9, again=True)
        assert claims().take(job) is None
        drop(store, _queued(layout), schema=schema)
        assert claims().take(job) is None


def test_a_job_that_stays_queued_is_free_at_once(layout: Layout) -> None:
    """A start that was interrupted gives its claim back, so another server need not wait."""

    from keel.errors import LeaseHeld

    def held(call: Any) -> Any:
        assert _claimed_by(layout) != ""
        raise LeaseHeld("r:answer")

    with _turns(layout, {"t": held}) as turn:
        _accept(layout)
        turn()
        assert _claimed_by(layout) == ""


def test_a_run_posted_again_while_it_runs_is_free_once_it_ends(layout: Layout) -> None:
    store, schema = layout
    called: list[str] = []

    def again() -> None:
        assert enqueue(store, task="t", run_id="r", data={}, schema=schema, limit=9, again=True)

    with _turns(layout, {"t": _task(called, again)}) as turn:
        _accept(layout)
        turn()
    assert called == ["r"] and _claimed_by(layout) == ""


@pytest.mark.parametrize("to", ["the server that runs it", "another server"])
def test_a_run_posted_again_while_a_server_runs_it_is_started_once_more(
    layout: Layout, to: str
) -> None:
    """The first start fails after the second POST, whose caller had put the cause right."""

    store, schema = layout
    starts: list[bool] = []
    right, posted = threading.Event(), threading.Event()

    def task(call: Any) -> Any:
        works = right.is_set()
        starts.append(works)

        def model(step: str) -> str:
            assert posted.wait(20)
            if not works:
                raise RuntimeError("wrong address")
            return "ok"

        steps = (Step("answer"),)
        where = {"store": store, "schema": schema, "run_id": call.run_id}
        return run(name="t", goal="g", steps=steps, model=model, **where)

    body = {"task": "t", "run_id": "r", "input": {}}
    options: dict[str, Any] = {"queue": True, "schema": schema, "workers": 1, "tasks": {"t": task}}
    with _served(store, **options) as (_first, one):
        assert _post(one, body) == (202, {"run_id": "r", "status": "queued"})
        assert _until(lambda: starts, 20)
        with _served(store, **options) as (_second, two):
            right.set()
            again = _post(two if to == "another server" else one, body)
            posted.set()
            assert again == (202, {"run_id": "r", "status": "running"})
            assert _until(lambda: not queued(store, schema=schema), 20)
    assert starts == [False, True]
    assert run_status(store, "r", schema=schema).status == "done"


def _again(layout: Layout, token: str = "") -> str:
    store, schema = layout
    return enqueue(store, task="t", run_id="r", data={}, schema=schema, limit=9, token=token)


def test_two_posts_at_once_to_two_servers_make_one_more_start(
    layout: Layout, claims: _Make
) -> None:
    called: list[str] = []
    job, first = _accept(layout), claims()
    assert first.take(job) is True
    with ThreadPoolExecutor(2) as pool:
        said = list(pool.map(lambda token: _again(layout, token), ("two", "three")))
    assert said == ["claimed", "claimed"] and _claimed_by(layout) == first.token
    drop(layout[0], job, schema=layout[1], token=first.token)
    first.let_go(job)
    with _turns(layout, {"t": _task(called)}) as turn:
        turn()
        turn()
    assert called == ["r"] and _claimed_by(layout) is None


def test_posts_after_a_claim_ran_out_keep_the_place_in_the_queue(
    layout: Layout, claims: _Make
) -> None:
    """Else a client that posts every second keeps its run behind all the others."""

    called: list[str] = []
    with _clock() as clock, _turns(layout, {"t": _task(called)}) as turn:
        job, dead = _accept(layout), claims()
        assert dead.take(job) is True
        dead.let_go(job)
        clock.advance(CLAIM_SECONDS + 1)
        assert _again(layout, "two") == "accepted"
        first = _queued(layout)
        assert first != job
        for token in ("two", "three"):
            clock.advance(1)
            assert _again(layout, token) == "accepted"
            assert _queued(layout) == first
        turn()
        turn()
    assert called == ["r"] and _claimed_by(layout) is None


def test_a_stalled_server_that_comes_back_leaves_the_job_posted_since(
    layout: Layout, claims: _Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It cannot renew its claim, end the next server's, or drop the job."""

    store, schema = layout
    with _clock() as clock:
        job, stalled, next_one = _accept(layout), claims(0.3), claims()
        assert stalled.take(job) is True
        stalled.let_go(job)
        assert _until(lambda: not stalled._renewing, 20)
        clock.advance(1)
        assert _again(layout, "two") == "accepted"
        posted = _queued(layout)

        beats: list[int] = []
        until = stalled._until

        def beat() -> str:
            beats.append(1)
            return until()

        monkeypatch.setattr(stalled, "_until", beat)
        stalled._keys.add(queue.job_key("r"))
        renewing = threading.Thread(target=stalled._renew)
        renewing.start()
        assert _until(lambda: len(beats) > 1, 20)
        assert _claimed_by(layout) == ""
        assert next_one.take(posted) is True
        stalled.release(job)
        renewing.join(20)
        drop(store, job, schema=schema, token=stalled.token)
        assert _claimed_by(layout) == next_one.token and _queued(layout) == posted


def test_a_cancel_after_a_post_to_another_server_leaves_no_job(
    layout: Layout, claims: _Make
) -> None:
    store, schema = layout
    job, first = _accept(layout), claims()
    assert first.take(job) is True
    _open(layout, "r", "t")
    assert _again(layout, "two") == "claimed"
    cancel_run(store, "r", by="ops", schema=schema)
    drop(store, job, schema=schema, token=first.token)
    assert _again(layout, "two") == "conflict"
    assert queued(store, schema=schema) == []


def test_a_servers_own_claim_does_not_make_a_new_job(layout: Layout, claims: _Make) -> None:
    """The server knows by itself whether it runs the job. It keeps the claim for a while on
    one that waits for the store."""

    job, mine = _accept(layout), claims()
    assert mine.take(job) is True
    assert _again(layout, mine.token) == "accepted"
    assert _queued(layout) == job


@pytest.mark.parametrize("older", [False, True], ids=["first start", "failed before"])
def test_every_server_reads_running_while_one_runs_the_tasks_own_code(
    layout: Layout, older: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    store, schema = layout
    called: list[str] = []
    go_on = threading.Event()
    if older:
        mark_failed(store, "r", "RuntimeError", schema=schema)
    tasks = {"t": _task(called, lambda: go_on.wait(20))}
    options: dict[str, Any] = {"queue": True, "schema": schema, "workers": 1, "tasks": tasks}

    def read(base: str) -> str:
        return str(_get(base + "/runs/r")[1]["status"])

    with _served(store, **options) as (_first, one):
        _accept(layout)
        assert _until(lambda: called, 20)
        with _served(store, **options) as (_second, two):
            assert (read(one), read(two)) == ("running", "running")
            named = ["--store", store, *(["--schema", schema] if schema else [])]
            assert runs_main(["show", "r", *named]) == 0
            assert "status running" in capsys.readouterr().out
            for command in (["list"], ["list", "--status", "running"], ["list", "--json"]):
                assert runs_main([*command, *named]) == 0
                said = capsys.readouterr().out
                assert "running" in said and "queued" not in said
            with open_readonly(store, schema=schema) as reader:
                words = [lines(reader)[0].status for lines in (brief_lines, run_lines)]
            assert words == ["running", "running"]
            go_on.set()
            assert _until(lambda: not queued(store, schema=schema), 20)
            assert (read(one), read(two)) == ("done", "done")


def test_a_server_reads_queued_for_a_job_it_let_go_of(layout: Layout, claims: _Make) -> None:
    """It keeps its claim for a while on a job that waits for the store."""

    store, schema = layout
    job, mine = _accept(layout), claims()
    assert run_view(store, "r", schema=schema)["status"] == "queued"
    assert mine.take(job) is True
    assert run_view(store, "r", schema=schema, token=mine.token)["status"] == "queued"
    assert run_view(store, "r", schema=schema, token="other")["status"] == "running"


def test_tick_and_a_server_do_not_both_call_a_task(layout: Layout, claims: _Make) -> None:
    store, schema = layout
    called: list[str] = []
    with _clock() as clock:
        job = _accept(layout)
        clock.advance(120)
        server = claims()
        assert server.take(job) is True
        (found,) = tick({"t": _task(called)}, store, schema=schema)
        assert (found.outcome, found.detail, called) == (
            "skipped",
            "another process holds this run",
            [],
        )
        server.release(job)

        def own_code() -> None:
            assert claims().take(job) is False

        (found,) = tick({"t": _task(called, own_code)}, store, schema=schema)
        assert (found.outcome, called) == ("done", ["r"])
    assert queued(store, schema=schema) == []


def test_tick_leaves_a_ready_run_whose_job_a_server_has_claimed(
    layout: Layout, claims: _Make
) -> None:
    store, schema = layout
    called: list[str] = []
    with _clock() as clock:
        job = _accept(layout)
        _open(layout, "r", "t")
        clock.advance(2)
        server = claims()
        assert server.take(job) is True
        (found,) = tick({"t": _task(called)}, store, schema=schema)
        assert (found.outcome, called) == ("skipped", [])
        server.release(job)
        (found,) = tick({"t": _task(called)}, store, schema=schema)
        assert (found.outcome, called) == ("done", ["r"])


@pytest.mark.parametrize("stopped", ["killed", "by-a-cap"])
def test_tick_does_not_call_the_task_of_a_run_that_ended_after_it_was_listed(
    layout: Layout, claims: _Make, stopped: str
) -> None:
    store, schema = layout
    called: list[str] = []
    cap = 0.5
    start = Call(store=store, run_id="r", input={}, spend_cap=1.0, account_cap=None, schema=schema)

    def paid(call: Any) -> Any:
        called.append(call.run_id)
        return run(
            name="paid",
            goal="g",
            steps=[Step("s", tool="t", system="crm")],
            tools=[Tool("t", durable_tool(lambda: "ok", name="in", cost=0.6, system="crm"))],
            tool_allow=["crm"],
            store=store,
            schema=schema,
            run_id=call.run_id,
            spend_cap=cap,
        )

    def a_server_ends_r() -> None:
        nonlocal cap
        cap = 5.0
        server = claims()
        assert server.take(job) is True
        tasks[name](start)
        drop(store, job, schema=schema, token=server.token)
        server.let_go(job)

    # ``tick`` lists both runs and starts "a" first. "r" ends while "a" runs.
    tasks = {"first": _task(called, a_server_ends_r), "t": _task(called), "paid": paid}
    name = "t" if stopped == "killed" else "paid"
    with _clock() as clock:
        _open(layout, "a", "first")
        if stopped == "killed":
            _open(layout, "r", "t")
        else:
            with pytest.raises(BudgetExceeded):
                paid(start)
            called.clear()
        job = _accept(layout)
        clock.advance(2)
        first, second = tick(tasks, store, schema=schema)
    assert (first.run_id, first.outcome) == ("a", "done")
    assert (second.outcome, second.detail, called) == (
        "skipped",
        "another process has changed this run since tick listed it",
        ["a", "r"],
    )
    assert run_status(store, "r", schema=schema).status == "done"


def test_tick_gives_back_the_claim_on_a_run_it_left_queued(layout: Layout) -> None:
    from keel.errors import LeaseHeld

    def held(call: Any) -> Any:
        assert _claimed_by(layout) != ""
        raise LeaseHeld("r:answer")

    with _clock() as clock:
        _accept(layout)
        clock.advance(120)
        (found,) = tick({"t": held}, layout[0], schema=layout[1])
    assert found.outcome == "skipped" and _claimed_by(layout) == ""
