"""Pause and cancel a run, finished or not."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from tests.serve_support import _bearer, _call, _start
from tests.support import request_of, store_case, wait_until

from keel import (
    App,
    CancelRefused,
    PauseRefused,
    Step,
    Ticked,
    Tool,
    approve,
    cancel_run,
    deny,
    due_waits,
    pause_run,
    resume_run,
    run,
    run_report,
    run_status,
    signal,
    tick,
)
from keel.ops.cli import main as runs_main
from keel.ops.report import render_report
from keel.runtime.drain import clear_drain
from keel.serve.app import Call
from keel.store.db import Store
from keel.testing import fake_clock


class _Directory:
    def __init__(self, down: bool = True) -> None:
        self.down = down
        self.calls = 0

    def read(self) -> dict:
        self.calls += 1
        if self.down:
            raise ConnectionError("directory is down")
        return {"manager": "m-9"}


_READ = Step("read_hire", tool="read", system="hr", access="read")


def _onboard(store: str, run_id: str, directory: _Directory, *steps: Step):
    tools = (Tool("read", directory.read), Tool("verify", lambda: ["no laptop ticket"]))
    return run(
        name="onboard",
        goal="Onboard Sam Lee",
        steps=steps or (_READ,),
        tools=tools,
        store=store,
        run_id=run_id,
        model=lambda step: "Welcome, Sam!",
        tool_allow={"hr"},
    )


def test_a_run_whose_step_raised_is_cancelled_between_attempts(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "raised")
    directory = _Directory()
    with pytest.raises(ConnectionError):
        _onboard(store, run_id, directory)
    assert run_status(store, run_id).status == "failed"

    cancel_run(store, run_id, by="ops", note="offer withdrawn")

    assert run_status(store, run_id).status == "cancelled"
    report = run_report(store, run_id)
    assert (report["status"], report["failed"]) == ("cancelled", None)
    directory.down = False
    assert _onboard(store, run_id, directory).status == "cancelled"
    assert directory.calls == 1


def test_a_waiting_denied_or_check_failed_run_is_cancelled(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "stopped")
    shipped = Step("laptop_shipped", wait=True)
    assert _onboard(store, f"{run_id}-w", _Directory(), shipped).status == "waiting"
    cancel_run(store, f"{run_id}-w", by="ops", note="offer withdrawn")
    assert _onboard(store, f"{run_id}-w", _Directory(), shipped).status == "cancelled"

    check = Step("verify", tool="verify", system="hr", access="read", check=True)
    assert _onboard(store, f"{run_id}-c", _Directory(), check).status == "failed"
    cancel_run(store, f"{run_id}-c", by="ops")
    assert run_status(store, f"{run_id}-c").status == "cancelled"

    sign_off = Step("sign_off", approval=True)
    denied = f"{run_id}-d"
    assert _onboard(store, denied, _Directory(), sign_off).status == "waiting"
    deny(store, denied, "sign_off", by="lee", request=request_of(store, denied, "sign_off"))
    assert _onboard(store, denied, _Directory(), sign_off).status == "denied"
    cancel_run(store, denied, by="ops", note="closed")
    assert run_status(store, denied).status == "cancelled"


def test_a_finished_run_that_an_old_request_holds_open_can_be_cancelled(
    tmp_path: Path, backend: str
) -> None:
    """0.1 asked some approvals under another name. 0.2 asks again and leaves the old request
    open, so the run finishes and still reads ``waiting``. A cancel ends that."""

    store, run_id = store_case(tmp_path, backend, "held-open")
    assert _onboard(store, run_id, _Directory(), Step("welcome")).status == "done"
    asking = f"{run_id}-asking"
    assert _onboard(store, asking, _Directory(), Step("sign_off", approval=True)).status == (
        "waiting"
    )
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "SELECT ?, token, status, result, lease_expires_at FROM idempotency WHERE key = ?",
            (f"{run_id}:wait:review.send.send:0", f"{asking}:wait:sign_off:0"),
        )
    assert run_status(store, run_id).status == "waiting"

    cancel_run(store, run_id, by="ops", note="asked under its old name")
    assert run_status(store, run_id).status == "cancelled"


def test_a_done_run_refuses_and_stays_done_and_a_second_cancel_is_a_repeat(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "done")
    welcome = Step("welcome")
    assert _onboard(store, run_id, _Directory(), welcome).status == "done"
    with pytest.raises(CancelRefused):
        cancel_run(store, run_id, by="ops", note="too late")
    assert run_status(store, run_id).status == "done"
    again = _onboard(store, run_id, _Directory(), welcome)
    assert (again.status, again.outputs["welcome"]["text"]) == ("done", "Welcome, Sam!")

    other = f"{run_id}-b"
    with pytest.raises(ConnectionError):
        _onboard(store, other, _Directory())
    cancel_run(store, other, by="ops", note="first reason")
    cancel_run(store, other, by="ops", note="second reason")

    assert run_report(store, other)["cancel"]["note"] == "first reason"


def test_the_cli_cancels_a_failed_run_and_refuses_a_done_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "run.sqlite")
    with pytest.raises(ConnectionError):
        _onboard(store, "failed-1", _Directory())
    _onboard(store, "done-1", _Directory(down=False))

    assert runs_main(["cancel", "failed-1", "--by", "ops", "--store", store]) == 0
    assert "cancelled failed-1" in capsys.readouterr().out
    assert run_status(store, "failed-1").status == "cancelled"
    assert runs_main(["cancel", "done-1", "--by", "ops", "--store", store]) == 1
    assert "finished" in capsys.readouterr().err
    assert run_status(store, "done-1").status == "done"


def _http(base: str, path: str, body: dict | None = None, **headers: str) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    code, raw = _call(base + path, data, timeout=10, headers=headers)
    return code, json.loads(raw)


@pytest.mark.parametrize("queue", [False, True])
def test_http_cancels_a_failed_run_and_refuses_a_done_one(tmp_path: Path, queue: bool) -> None:
    directory = _Directory()

    def task(call: Call):
        return _onboard(call.store, call.run_id, directory)

    service, base = _start(tmp_path, token="operator-secret", tasks={"onboard": task}, queue=queue)
    auth = _bearer("operator-secret")

    def settled(run_id: str, word: str) -> None:
        wait_until(
            lambda: _http(base, f"/runs/{run_id}", **auth)[1].get("status") == word,
            timeout=60,
            step=0.05,
        )

    try:
        _http(base, "/runs", {"task": "onboard", "run_id": "flaky"}, **auth)
        settled("flaky", "failed")
        assert _http(
            base, "/runs/flaky/cancel", {"by": "ops", "note": "offer withdrawn"}, **auth
        ) == (
            200,
            {"run_id": "flaky", "status": "cancelled"},
        )
        assert _http(base, "/runs/flaky", **auth)[1]["status"] == "cancelled"

        directory.down = False
        _http(base, "/runs", {"task": "onboard", "run_id": "fine"}, **auth)
        settled("fine", "done")
        refused = _http(base, "/runs/fine/cancel", {"by": "ops"}, **auth)
        assert (refused[0], refused[1]["error"]) == (409, "Finished")
        assert _http(base, "/runs/fine", **auth)[1]["status"] == "done"
    finally:
        service.stop()
        clear_drain()


_START = datetime(2027, 3, 1, 9, tzinfo=UTC)


def _app(store: Path | str, *steps: Step, tools: tuple[Tool, ...] = (), tenant: str = "") -> App:
    return App(
        name="onboard",
        goal="Onboard a hire",
        steps=steps,
        tools=tools,
        model=lambda step: "ok",
        store=store,
        tool_allow={"hris"},
        tenant_id=tenant,
    )


def test_a_paused_waiting_run_takes_a_signal_sent_meanwhile_on_resume(tmp_path: Path) -> None:
    store = tmp_path / "test.sqlite"
    app = _app(store, Step("reply", wait=True), Step("draft"))

    assert app.run("r-1").status == "waiting"
    pause_run(store, "r-1", by="ops", note="vendor outage")
    signal(store, "r-1", "reply", {"text": "yes"})
    status = run_status(store, "r-1")
    assert status.paused is True
    assert status.pause_reason == "paused by ops: vendor outage"
    assert status.ready is False
    assert due_waits(store) == []

    held = app.run("r-1")
    assert held.status == "interrupted"
    assert held.reason == "paused by ops: vendor outage"
    assert "draft" not in held.outputs
    assert tick({"onboard": app}) == [
        Ticked("r-1", "onboard", "skipped", "paused by ops: vendor outage")
    ]

    resume_run(store, "r-1", by="ops")
    assert run_status(store, "r-1").paused is False
    assert due_waits(store) == ["r-1"]
    done = app.run("r-1")
    assert done.status == "done"
    assert done.outputs["reply"] == {"text": "yes"}

    text = render_report(run_report(store, "r-1"))
    assert "ops paused the run" in text
    assert "ops resumed the run" in text


def test_an_approval_sent_while_paused_is_applied_on_resume(tmp_path: Path) -> None:
    store = tmp_path / "test.sqlite"
    app = _app(store, Step("ok", approval=True), Step("draft"))

    assert app.run("r-2").status == "waiting"
    pause_run(store, "r-2", by="ops")
    approve(store, "r-2", "ok", by="dana", request=request_of(store, "r-2", "ok"))
    assert app.run("r-2").status == "interrupted"
    resume_run(store, "r-2", by="ops")
    assert app.run("r-2").status == "done"


def test_a_deadline_that_passed_while_paused_is_handled_on_resume(tmp_path: Path) -> None:
    store = tmp_path / "test.sqlite"
    app = _app(store, Step("reply", wait=True, timeout=3600), Step("draft"))

    with fake_clock(_START) as clock:
        first = app.run("r-3")
        assert first.waiting_on is not None
        deadline = first.waiting_on.deadline
        pause_run(store, "r-3", by="ops")
        clock.advance(7200)
        assert app.run("r-3").status == "interrupted"
        assert run_status(store, "r-3").wait_deadline == deadline
        resume_run(store, "r-3", by="ops")
        result = app.run("r-3")

    assert result.status == "failed"
    assert result.reason == "reply timed out"


def test_pause_stops_at_the_step_boundary_after_a_step_that_is_finishing(
    tmp_path: Path,
) -> None:
    store = tmp_path / "test.sqlite"
    started, release = threading.Event(), threading.Event()
    calls: list[str] = []

    def slow() -> dict:
        calls.append("create")
        started.set()
        release.wait(10)
        return {"created": True}

    app = _app(
        store,
        Step("create", tool="create", system="hris"),
        Step("notify"),
        tools=(Tool("create", slow),),
    )
    results: list = []
    worker = threading.Thread(target=lambda: results.append(app.run("r-4")))
    worker.start()
    assert started.wait(10)
    pause_run(store, "r-4", by="ops")
    release.set()
    worker.join(10)

    stopped = results[0]
    assert stopped.status == "interrupted"
    assert stopped.outputs == {"create": {"created": True}}
    assert stopped.reason == "paused by ops"
    resume_run(store, "r-4", by="ops")
    again = app.run("r-4")
    assert again.status == "done"
    assert again.replayed == ("create",)
    assert calls == ["create"]


def test_a_tenant_pause_stops_its_runs_and_new_starts_until_resumed(tmp_path: Path) -> None:
    store = tmp_path / "test.sqlite"
    acme = _app(store, Step("reply", wait=True), Step("draft"), tenant="t-1")
    other = _app(store, Step("draft"), tenant="t-2")

    assert acme.run("a-1").status == "waiting"
    pause_run(store, tenant="t-1", by="ops", note="contract review")
    fresh = acme.run("a-2")
    assert fresh.status == "interrupted"
    assert fresh.reason == "tenant t-1 paused by ops: contract review"
    assert fresh.outputs == {}
    assert run_status(store, "a-1").pause_reason == "tenant t-1 paused by ops: contract review"
    assert other.run("b-1").status == "done"

    resume_run(store, tenant="t-1", by="ops")
    assert acme.run("a-2").status == "waiting"
    assert run_status(store, "a-1").paused is False

    # ``tenant_id=`` is the spelling ``run`` and ``list_runs`` use, and means the same.
    assert pause_run(store, tenant_id="t-1", by="ops") == pause_run(store, tenant="t-1", by="ops")
    assert acme.run("a-3").status == "interrupted"
    with pytest.raises(ValueError, match="tenant= or tenant_id=, not both"):
        resume_run(store, tenant="t-1", tenant_id="t-2", by="ops")
    resume_run(store, tenant="t-1", tenant_id="t-1", by="ops")
    assert acme.run("a-3").status == "waiting"


def test_pause_is_refused_for_a_finished_run_and_resume_for_one_not_paused(
    tmp_path: Path,
) -> None:
    store = tmp_path / "test.sqlite"
    app = _app(store, Step("draft"))
    assert app.run("r-5").status == "done"
    with pytest.raises(PauseRefused, match="finished"):
        pause_run(store, "r-5", by="ops")
    with pytest.raises(PauseRefused, match="not paused"):
        resume_run(store, "r-5", by="ops")

    waiting = _app(store, Step("reply", wait=True))
    assert waiting.run("r-6").status == "waiting"
    cancel_run(store, "r-6", by="ops")
    with pytest.raises(PauseRefused, match="cancelled"):
        pause_run(store, "r-6", by="ops")
    with pytest.raises(PauseRefused, match="not in this store"):
        pause_run(store, "nope", by="ops")


def test_a_second_pause_keeps_the_first(tmp_path: Path) -> None:
    store = tmp_path / "test.sqlite"
    app = _app(store, Step("reply", wait=True))
    assert app.run("r-7").status == "waiting"
    pause_run(store, "r-7", by="ana")
    kept = pause_run(store, "r-7", by="bo")
    assert kept["by"] == "ana"


def test_the_cli_pauses_and_resumes_a_run_and_a_tenant(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "test.sqlite"
    app = _app(store, Step("reply", wait=True), tenant="t-1")
    assert app.run("r-8").status == "waiting"

    assert runs_main(["pause", "r-8", "--by", "ops", "--note", "hold", "--store", str(store)]) == 0
    assert "paused by ops: hold" in capsys.readouterr().out
    assert run_status(store, "r-8").paused is True
    assert runs_main(["resume", "r-8", "--by", "ops", "--store", str(store)]) == 0
    assert run_status(store, "r-8").paused is False

    assert runs_main(["pause", "--tenant", "t-1", "--by", "ops", "--store", str(store)]) == 0
    assert run_status(store, "r-8").paused is True
    assert runs_main(["resume", "--tenant", "t-1", "--by", "ops", "--store", str(store)]) == 0
    assert run_status(store, "r-8").paused is False
    capsys.readouterr()
    assert runs_main(["resume", "r-8", "--by", "ops", "--store", str(store)]) == 1
    assert "not paused" in capsys.readouterr().err


def test_the_http_verbs_pause_and_resume_a_run(tmp_path: Path) -> None:
    store = tmp_path / "serve.sqlite"
    assert _app(store, Step("reply", wait=True)).run("r-9").status == "waiting"
    service, base = _start(tmp_path, queue=True)
    try:
        code, paused = _http(base, "/runs/r-9/pause", {"by": "ops", "note": "hold"})
        assert (code, paused["pause"]["by"]) == (200, "ops")
        assert run_status(store, "r-9").paused is True
        resumed = _http(base, "/runs/r-9/resume", {"by": "ops"})
        assert resumed == (200, {"run_id": "r-9", "paused": False})
        code, twice = _http(base, "/runs/r-9/resume", {"by": "ops"})
        assert (code, twice["error"]) == (409, "PauseRefused")
        assert _call(base + "/runs/r-9/pause", b"{}")[0] == 400
    finally:
        service.stop()
        clear_drain()


def test_a_paused_waiting_run_reads_waiting_and_a_post_answers_503(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What the CLI and HTTP pages say a pause does: the run keeps its status with the
    pause beside it, and a start answers ``interrupted`` (``503`` over HTTP)."""

    store = tmp_path / "serve.sqlite"
    app = _app(store, Step("reply", wait=True), Step("draft"))
    assert app.run("r-10").status == "waiting"
    pause_run(store, "r-10", by="ops")
    assert run_status(store, "r-10").status == "waiting"
    capsys.readouterr()
    assert runs_main(["list", "--store", str(store)]) == 0
    assert "r-10  waiting (paused by ops)" in capsys.readouterr().out
    service, base = _start(tmp_path, tasks={"onboard": app})
    try:
        code, body = _http(base, "/runs", {"task": "onboard", "run_id": "r-10"})
    finally:
        service.stop()
        clear_drain()
    assert (code, body["status"], body["reason"]) == (503, "interrupted", "paused by ops")
    root = Path(__file__).resolve().parents[2] / "website/content/docs/reference"
    for page in ("cli.mdx", "http.mdx"):
        (row,) = [
            line
            for line in (root / page).read_text().splitlines()
            if line.startswith(("| `runs pause RUN`", "| `POST /runs/<id>/pause`"))
        ]
        assert "keeps its status" in row and "paused by NAME" in row, page
        assert "`503`" in row, page


@pytest.mark.asyncio
async def test_under_temporal_a_paused_run_parks_and_goes_on_after_resume(
    tmp_path: Path,
) -> None:
    pytest.importorskip("temporalio")
    from temporalio.testing import WorkflowEnvironment

    from keel.temporal import RunWorkflow, WaitSignal, build_worker, start_task

    store = tmp_path / "run.sqlite"
    app = _app(store, Step("reply", wait=True), Step("draft"))
    assert app.run("r-tmp").status == "waiting"
    pause_run(store, "r-tmp", by="ops")

    async with await WorkflowEnvironment.start_time_skipping() as env:
        queue = f"q-{uuid.uuid4().hex[:8]}"
        async with build_worker(env.client, {"onboard": app}, task_queue=queue):
            handle = await start_task(env.client, "onboard", "r-tmp", task_queue=queue)
            await handle.signal(RunWorkflow.signal, WaitSignal("reply", {"text": "yes"}))
            await asyncio.sleep(0.5)
            assert run_status(store, "r-tmp").status != "done"
            resume_run(store, "r-tmp", by="ops")
            await handle.signal(RunWorkflow.resume)
            result = await handle.result()

    assert result.status == "done"
    assert app.run("r-tmp").outputs["reply"] == {"text": "yes"}


def test_pause_and_resume_on_each_store(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "p-store")
    tenant = f"t-{run_id}"
    app = _app(store, Step("reply", wait=True), Step("draft"), tenant=tenant)
    assert app.run(run_id).status == "waiting"
    pause_run(store, run_id, by="ops")
    signal(store, run_id, "reply", {"ok": True})
    assert run_status(store, run_id).ready is False
    assert app.run(run_id).status == "interrupted"
    resume_run(store, run_id, by="ops")
    pause_run(store, tenant=tenant, by="ops")
    assert run_status(store, run_id).pause_reason == f"tenant {tenant} paused by ops"
    assert app.run(run_id).status == "interrupted"
    resume_run(store, tenant=tenant, by="ops")
    assert run_status(store, run_id).ready is True
    assert app.run(run_id).status == "done"
