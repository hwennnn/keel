"""A finished run stays finished: a stale or second start stores nothing over it."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from scripts.gen_api_mdx import public_names, render
from temporalio.exceptions import ApplicationError
from tests.race import Killed, Worker, before, until
from tests.secret_cases import page, serving
from tests.serve_cases import _job_row
from tests.serve_support import _exchange, _get, _post
from tests.support import expire_spend, request_of, store_case

import keel.runtime.control as control
import keel.runtime.steps as step_loop
from keel import (
    App,
    CancelRefused,
    InputMismatch,
    KeelError,
    LeaseHeld,
    PermissionDenied,
    Policy,
    Retry,
    RetryRefused,
    RunResult,
    RunSuspended,
    Step,
    StepInput,
    Tool,
    approve,
    cancel_run,
    current_attempt,
    deny,
    durable_tool,
    recording,
    render_report,
    retry_from,
    run,
    run_report,
    run_status,
    signal,
    start_run,
    tick,
    wait_for_approval,
    wrap_messages,
)
from keel._clock import with_retry_clock
from keel.errors import Fenced
from keel.llm.fake import FakeMessages, ScriptedTurn
from keel.ops.cli import main as runs_main
from keel.ops.readmodel import load_graph
from keel.runtime import model_step
from keel.runtime import run as run_module
from keel.runtime.control import clear_queued, mark_queued, operator_status, record_cap
from keel.runtime.drain import clear_drain, request_drain
from keel.serve.app import Call
from keel.spend.ledger import HOLD_PROVIDER, LateBill, SpendLedger
from keel.store.db import Store
from keel.store.idempotency import Idempotency, StaleToken
from keel.store.traces import TraceLog
from keel.temporal.worker import _attempt
from keel.testing import fake_clock

_GOAL = "Onboard the new hire"
_PAST = "1970-01-01T00:00:00+00:00"
OPEN = Step("open_ticket", tool="open", system="tickets")
NOTIFY = Step("notify", tool="notify", system="tickets")
DRAFT = Step("draft")
SEND = Step("send", tool="send", system="chat")
REVIEW = Step("review", when=lambda: False)
FOLLOW_UP = Step("follow_up")


@pytest.fixture(autouse=True)
def _no_leftover_drain():
    clear_drain()
    yield
    clear_drain()


def _check(name: str, **more: Any) -> Step:
    return Step(name, tool=name, system="tickets", check=True, **more)


def _onboard(
    store: str, run_id: str, steps: tuple[Step, ...], tools: dict | None = None, **more: Any
) -> RunResult:
    """A start of the onboarding run; ``open`` and ``notify`` succeed unless ``tools`` says."""
    tools = {"open": lambda: {"ticket": "T-1"}, "notify": lambda: {"sent": True}, **(tools or {})}
    return _run(store, run_id, steps, tools, tool_allow={"tickets"}, **more)


def _run(store: str, run_id: str, steps, tools: dict | None = None, **more: Any) -> RunResult:
    more = {"name": "onboard", "goal": _GOAL, **more}
    made = tuple(Tool(name, fn) for name, fn in (tools or {}).items())
    return run(steps=steps, tools=made, store=store, run_id=run_id, **more)


def _on_call(monkeypatch, owner: object, name: str, action, match=lambda *args: True) -> None:
    """Run ``action`` once, before the first call of ``owner.name`` whose arguments ``match``."""
    real = getattr(owner, name)
    fired: list[bool] = []

    def hooked(*args: Any, **kwargs: Any) -> Any:
        if not fired and match(*args):
            fired.append(True)
            action()
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, hooked)


def _at_checkpoint(monkeypatch, key: str, action) -> None:
    """Run ``action`` when the step loop first reads the checkpoint stored under ``key``."""
    _on_call(monkeypatch, step_loop, "_completed", action, lambda db, at, *rest: at == key)


def _on_main() -> bool:
    return threading.current_thread() is threading.main_thread()


def _expire_key(store: str, key: str) -> None:
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute("UPDATE idempotency SET lease_expires_at = ? WHERE key = ?", (_PAST, key))


def _expire_step_leases(store: str, run_id: str) -> None:
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(
            "UPDATE idempotency SET lease_expires_at = ? "
            "WHERE substr(key, 1, ?) = ? AND status = 'in_progress'",
            (_PAST, len(run_id) + 1, f"{run_id}:"),
        )


def _checkpoint(store: str, key: str) -> Any:
    with Store(store, policy=None) as db:
        row = db.fetchone("SELECT status, result FROM idempotency WHERE key = ?", (key,))
    return None if row is None else (row["status"], row["result"])


def _rows(store: str, run_id: str, *tails: str, exact: bool = False) -> list[str]:
    """The idempotency keys of ``run_id`` stored under ``{run_id}:{tail}``, or starting so."""
    with Store(store, policy=None) as db:
        keys = [str(row["key"]) for row in db.fetchall("SELECT key FROM idempotency")]
    heads = tuple(f"{run_id}:{tail}" for tail in tails)
    return sorted(key for key in keys if (key in heads if exact else key.startswith(heads)))


def _tries(store: str, run_id: str, step: str) -> list[dict]:
    report = run_report(store, run_id)
    return next(s for s in report["steps"] if s["name"] == step)["attempts"]


def _reopened(store: str, run_id: str) -> list[Any]:
    events = run_report(store, run_id)["events"]
    return [event["value"] for event in events if event["field"] == "run_reopened"]


def _ledger_rows(store: str, run_id: str) -> list:
    with SpendLedger(store) as ledger:
        return ledger.rows(run_id)


class _Poller:
    """Read the run's status in a loop on its own thread, from ``start`` to ``stop``."""

    def __init__(self, store: str, run_id: str) -> None:
        self._store, self._run_id = store, run_id
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self.seen: list[str | None] = []

    def _poll(self) -> None:
        while not self._stop.is_set():
            self.seen.append(run_status(self._store, self._run_id).status)
            time.sleep(0.002)

    def start(self) -> None:
        self._thread.start()
        assert until(lambda: bool(self.seen), step=0.001)  # it is reading before the race begins

    def stop(self) -> list[str | None]:
        self._stop.set()
        self._thread.join(10)
        self.seen.append(run_status(self._store, self._run_id).status)
        return self.seen


def _queue_service(store: str, task: Callable[[Call], RunResult]):
    return serving(store, {"onboard": task}, queue=True, workers=1)


def _post_job(base: str, run_id: str) -> None:
    assert _post(base, {"task": "onboard", "run_id": run_id, "input": {}})[0] == 202


def _job_gone(store: str, run_id: str, ran: list) -> Callable[[], bool]:
    return lambda: bool(ran) and _job_row(store, run_id, None) is None


class _Onboarding:
    """Open a ticket with a tool, then draft a welcome with the model; counts tickets opened."""

    def __init__(self, store: str, run_id: str) -> None:
        self.store, self.run_id = store, run_id
        self.opened = 0

    def _open(self) -> dict:
        self.opened += 1
        return {"ticket": f"T-{self.opened}"}

    def run(self) -> RunResult:
        steps, tools = (OPEN, Step("draft_welcome")), {"open": self._open}
        more = {"model": lambda step: "Welcome, Sam.", "call_cost": 0.01, "tool_allow": {"tickets"}}
        return _run(self.store, self.run_id, steps, tools, goal="Onboard Sam Lee", **more)

    def tries(self, step: str) -> list[dict]:
        return _tries(self.store, self.run_id, step)

    def shown(self, step: str) -> list[dict]:
        return [
            {name: t[name] for name in ("cause", "outcome", "charge_usd")} for t in self.tries(step)
        ]

    def charged(self) -> float:
        report = run_report(self.store, self.run_id)
        return sum(t["charge_usd"] for s in report["steps"] for t in s["attempts"])


# The try the report shows for a bill whose worker died before it recorded the try.
_UNRECORDED = {"cause": "unrecorded", "outcome": "unrecorded", "charge_usd": 0.01}


def _die_before_recording(patch: pytest.MonkeyPatch, step: str) -> None:
    """Kill the worker where it would store the try of ``step``, after the step's checkpoint."""
    real = step_loop.EventLog.append

    def append(self, event, conn=None):
        if event.field == "step_attempt" and json.loads(event.value)["step"] == step:
            raise Killed
        return real(self, event, conn)

    patch.setattr(step_loop.EventLog, "append", append)


def _die_before_checkpoint(patch: pytest.MonkeyPatch, step: str) -> None:
    """Kill the worker where ``step``'s reply would be stored: its call is billed all the same."""
    real = Idempotency.once_in

    def once_in(self, conn, key, fn):
        if key.endswith(f":{step}"):
            raise Killed
        return real(self, conn, key, fn)

    patch.setattr(Idempotency, "once_in", once_in)


def _crash(case: _Onboarding, monkeypatch, dies=_die_before_recording, step="draft_welcome"):
    with monkeypatch.context() as patch:
        dies(patch, step)
        with pytest.raises(Killed):
            case.run()


@pytest.mark.parametrize("step", ["open_ticket", "draft_welcome"])
def test_a_step_finished_just_before_a_crash_still_shows_its_try(
    tmp_path: Path, backend: str, step: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _Onboarding(*store_case(tmp_path, backend, "crash"))
    _crash(case, monkeypatch, step=step)
    assert case.shown(step) == ([_UNRECORDED] if step == "draft_welcome" else [])

    assert case.run().status == "done"

    (only,) = case.tries(step)
    assert (only["cause"], only["outcome"], only["recovered"]) == ("first", "done", True)
    assert only["charge_usd"] == (0.01 if step == "draft_welcome" else 0.0)
    assert (case.opened, case.charged()) == (1, 0.01)
    # Running the finished run again replays it and adds no tries.
    tries = run_report(case.store, case.run_id)["steps"]
    assert case.run().replayed == ("open_ticket", "draft_welcome")
    assert run_report(case.store, case.run_id)["steps"] == tries


@pytest.mark.parametrize("dies", [_die_before_checkpoint, _die_before_recording])
def test_a_run_cancelled_after_the_crash_shows_the_bill_on_a_try(
    tmp_path: Path, backend: str, dies, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _Onboarding(*store_case(tmp_path, backend, "cancel"))
    _crash(case, monkeypatch, dies)
    # Cancelled before any start replays the step, so no try will list the bill.
    cancel_run(case.store, case.run_id, by="ops")
    assert case.run().status == "cancelled"

    status = run_status(case.store, case.run_id)
    assert (status.status, status.settled_usd) == ("cancelled", 0.01)
    assert case.shown("draft_welcome") == [_UNRECORDED]
    assert case.charged() == 0.01
    assert "Try 1: no outcome recorded" in render_report(run_report(case.store, case.run_id))


def test_a_worker_stopped_past_its_lease_in_a_cancelled_run_records_its_own_try(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # It wakes after the cancel and a fence move; nothing else may write a try for its row.
    case = _Onboarding(*store_case(tmp_path, backend, "stopped"))
    stopped, wake = threading.Event(), threading.Event()
    real = step_loop._Tries._append

    def append(self, step, *args, **kwargs):
        if step.name == "draft_welcome" and not _on_main():
            # Before the try's transaction, so the stopped worker holds no store lock.
            stopped.set()
            assert wake.wait(30)
        return real(self, step, *args, **kwargs)

    monkeypatch.setattr(step_loop._Tries, "_append", append)
    worker = Worker(lambda: case.run().status)
    try:
        assert stopped.wait(30)
        cancel_run(case.store, case.run_id, by="ops")
        _expire_key(case.store, f"{case.run_id}:open")
        # This start moves the fence and stops at the cancel.
        assert case.run().status == "cancelled"
        assert case.shown("draft_welcome") == [_UNRECORDED]
    finally:
        wake.set()

    assert worker.result() == "cancelled"
    assert case.shown("draft_welcome") == [
        {"cause": "first", "outcome": "done", "charge_usd": 0.01}
    ]


def test_a_recovered_try_after_retry_from_keeps_the_retry_as_its_cause(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _Onboarding(*store_case(tmp_path, backend, "redo"))
    assert case.run().status == "done"
    retry_from(case.store, case.run_id, "open_ticket", by="ops", only=())
    _crash(case, monkeypatch, step="open_ticket")

    assert case.run().status == "done"

    first, again = case.tries("open_ticket")
    assert (first["cause"], first["outcome"], "recovered" in first) == ("first", "done", False)
    assert (again["cause"], again["by"], again["outcome"]) == ("retry_from", "ops", "done")
    assert again["recovered"] is True
    assert case.opened == 2
    assert len(case.tries("draft_welcome")) == 1


def test_two_workers_resuming_after_the_crash_record_the_try_once(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _Onboarding(*store_case(tmp_path, backend, "two"))
    _crash(case, monkeypatch)
    gate = threading.Barrier(2)

    def work() -> str:
        gate.wait(10)
        return case.run().status

    workers = [Worker(work), Worker(work)]

    assert [worker.result() for worker in workers] == ["done", "done"]
    assert [t["outcome"] for t in case.tries("draft_welcome")] == ["done"]
    assert case.opened == 1


def test_a_check_passed_by_one_worker_and_replayed_by_another_shows_one_try(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "check")
    read: list[int] = []

    def start() -> RunResult:
        return _onboard(
            store, run_id, (OPEN, _check("ticket_ok")), {"ticket_ok": lambda: read.append(1)}
        )

    real = step_loop._Tries.finished
    second: list[str] = []

    def finished(self, step, key, cause, outcome, warning=None):
        if step.name == "ticket_ok" and not second:
            # The pass is stored and the try not yet: a second worker replays the check here.
            second.append("started")
            second.append(start().status)
        return real(self, step, key, cause, outcome, warning)

    monkeypatch.setattr(step_loop._Tries, "finished", finished)

    assert start().status == "done"

    assert (second, read) == (["started", "done"], [1])
    assert [t["outcome"] for t in _tries(store, run_id, "ticket_ok")] == ["done"]


class _Welcome:
    """A welcome task: draft with the model, maybe more steps, then send."""

    def __init__(self, store: str, run_id: str) -> None:
        self.store, self.run_id = store, run_id
        self.asked: list[str] = []
        self.sent: list[str] = []
        self.on_ask: dict[str, Callable[[], object]] = {}
        self.on_send: Callable[[], object] = lambda: None

    def model(self, step: StepInput) -> str:
        self.asked.append(step.step)
        self.on_ask.get(step.step, lambda: None)()
        return f"{step.step} text"

    def send(self, prior: dict) -> dict:
        self.sent.append(prior["draft"]["text"])
        self.on_send()
        return {"sent": True}

    def start(self, *steps: Step) -> RunResult:
        more = {"name": "welcome", "goal": "Welcome the hire", "tool_allow": {"chat"}}
        steps, tools = steps or (DRAFT, SEND), {"send": self.send}
        return _run(self.store, self.run_id, steps, tools, model=self.model, call_cost=0.01, **more)

    def attempts(self) -> list[tuple[str, str]]:
        report = run_report(self.store, self.run_id)
        return [(s["name"], t["outcome"]) for s in report["steps"] for t in s["attempts"]]


@pytest.mark.parametrize(
    "inside",
    [
        "the-last-step",
        "a-step-the-done-run-never-ran",
        "a-new-steps-when-that-answers-false",
    ],
)
def test_a_cancel_stored_inside_a_step_makes_the_run_cancelled(
    tmp_path: Path, backend: str, inside: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "cancel-inside")
    task = _Welcome(store, run_id)
    seen: list[str | None] = []

    def cancel() -> bool:
        seen.append(run_status(store, run_id).status)
        cancel_run(store, run_id, by="dana", note="the hire withdrew")
        return False

    steps, last, output = (DRAFT, SEND), "send", {"sent": True}
    if inside == "the-last-step":
        task.on_send = cancel
    else:
        assert task.start().status == "done"
    if inside == "a-step-the-done-run-never-ran":
        steps, last, output = (DRAFT, SEND, FOLLOW_UP), "follow_up", {"text": "follow_up text"}
        task.on_ask["follow_up"] = cancel
    elif inside == "a-new-steps-when-that-answers-false":
        steps = (DRAFT, SEND, Step("review", when=cancel))

    result = task.start(*steps)

    # The step in flight is checkpointed; the run did not become done.
    assert seen == ["running"]
    assert (result.status, result.outputs[last]) == ("cancelled", output)
    assert "review" not in result.outputs
    assert run_status(store, run_id).status == run_report(store, run_id)["status"] == "cancelled"
    assert task.start(*steps).status == "cancelled"
    assert task.asked == ["draft", *(["follow_up"] if FOLLOW_UP in steps else [])]
    assert task.sent == ["draft text"]


@pytest.mark.parametrize(
    ("seam", "gate"),
    [
        pytest.param("_record_outcome", None, id="between-the-last-checkpoint-and-the-outcome"),
        pytest.param("record_decision", "deny", id="as-an-approval-is-denied"),
        pytest.param("step_wait", "wait", id="as-a-wait-begins"),
    ],
)
def test_a_cancel_stored_before_the_run_ends_makes_it_cancelled(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, seam: str, gate: str | None
) -> None:
    store, run_id = store_case(tmp_path, backend, f"cancel-{seam}")
    task = _Welcome(store, run_id)
    steps = (DRAFT, SEND) if gate is None else (DRAFT, Step("admin_ok", approval=True))
    if gate == "deny":
        assert task.start(*steps).status == "waiting"
        request = request_of(store, run_id, "admin_ok")
        deny(store, run_id, "admin_ok", by="it-lead", note="not this quarter", request=request)
    before(monkeypatch, step_loop, seam, lambda: cancel_run(store, run_id, by="dana"))

    result = task.start(*steps)

    assert (result.status, result.reason, result.waiting_on) == ("cancelled", "", None)
    assert run_status(store, run_id).status == "cancelled"


@pytest.mark.parametrize(
    ("steps", "replay"),
    [
        pytest.param((DRAFT, SEND), False, id="after-the-outcome"),
        pytest.param((DRAFT, SEND), True, id="while-a-done-run-replays"),
        pytest.param(
            (DRAFT, REVIEW, SEND), True, id="while-a-done-run-with-a-skipped-step-replays"
        ),
    ],
)
def test_a_cancel_after_the_run_is_done_is_refused_and_it_stays_done(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, steps, replay: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "cancel-refused")
    task = _Welcome(store, run_id)
    refused: list[str] = []

    def cancel() -> None:
        with pytest.raises(CancelRefused) as caught:
            cancel_run(store, run_id, by="dana")
        refused.append(str(caught.value))

    if not replay:
        real = step_loop._record_outcome

        def after_outcome(*args: Any, **kwargs: Any) -> Any:
            recorded = real(*args, **kwargs)
            cancel()
            return recorded

        monkeypatch.setattr(step_loop, "_record_outcome", after_outcome)
    else:
        assert task.start(*steps).status == "done"
        # The second start is inside the run, replaying send, when the cancel arrives.
        _at_checkpoint(monkeypatch, f"{run_id}:send", cancel)

    assert task.start(*steps).status == "done"

    assert len(refused) == 1
    assert run_status(store, run_id).status == "done"


def _race_cancel(store: str, run_id: str, monkeypatch) -> tuple[str, str | None, bool]:
    """Send a cancel and write the outcome at the same moment; return what each side saw."""

    ready = threading.Barrier(2)

    def cancel() -> bool:
        ready.wait(timeout=10)
        try:
            cancel_run(store, run_id, by="dana")
        except CancelRefused:
            return False
        return True

    with monkeypatch.context() as patch:
        before(patch, step_loop, "_record_outcome", lambda: ready.wait(timeout=10))
        operator = Worker(cancel)
        result = _Welcome(store, run_id).start()
    return result.status, run_status(store, run_id).status, operator.result(10)


def test_a_cancel_racing_the_outcome_never_splits_the_two_readers(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcomes = {
        _race_cancel(*store_case(tmp_path, backend, f"cancel-race-{attempt}"), monkeypatch)
        for attempt in range(12)
    }

    # Either the cancel was stored and both say cancelled, or it was refused and both say done.
    assert outcomes <= {("cancelled", "cancelled", True), ("done", "done", False)}


def test_a_cancel_stored_inside_a_failing_last_check_makes_the_run_cancelled(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "cancel-in-check")

    def verify() -> str:
        cancel_run(store, run_id, by="dana", note="the hire withdrew")
        return "account not created"

    result = _onboard(
        store, run_id, (DRAFT, _check("verify")), {"verify": verify}, model=lambda step: "text"
    )

    assert (result.status, result.reason, result.failed_steps) == ("cancelled", "", ())
    assert run_status(store, run_id).status == run_report(store, run_id)["status"] == "cancelled"


def _drain_then_skip() -> bool:
    request_drain()
    return False


DRAINED_REVIEW = Step("review", when=_drain_then_skip)


@pytest.mark.parametrize(
    ("first", "again", "at", "returned", "reads"),
    [
        pytest.param(
            (DRAFT, SEND), (DRAFT, SEND), "draft", "interrupted", ("done", False),
            id="a-done-run-drained-while-it-replays",
        ),
        pytest.param(
            (DRAFT, REVIEW, SEND), (DRAFT, REVIEW, SEND), "review", "interrupted", ("done", False),
            id="a-done-run-with-a-skipped-step-drained-while-it-replays",
        ),
        pytest.param(
            (DRAFT, SEND), (DRAFT, SEND, FOLLOW_UP), "follow_up", "interrupted",
            ("interrupted", True), id="drained-before-a-step-it-never-ran",
        ),
        pytest.param(
            (DRAFT, SEND), (DRAFT, DRAINED_REVIEW, SEND), None, "interrupted",
            ("interrupted", True), id="drained-in-a-new-steps-when-that-answers-false",
        ),
        pytest.param(
            (DRAFT, SEND), (DRAFT, SEND, DRAINED_REVIEW), None, "done", ("done", False),
            id="drained-in-the-last-new-steps-when-that-answers-false",
        ),
    ],
)  # fmt: skip
def test_a_drain_while_a_done_run_starts_again_hands_on_only_what_is_left(
    tmp_path: Path,
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
    first: tuple[Step, ...],
    again: tuple[Step, ...],
    at: str | None,
    returned: str,
    reads: tuple[str, bool],
) -> None:
    store, run_id = store_case(tmp_path, backend, "drained")
    task = _Welcome(store, run_id)
    assert task.start(*first).status == "done"

    with monkeypatch.context() as patch:
        if at == "review":
            # The drain arrives as the replay passes the skipped step, and is seen before send.
            match = lambda db, run, step: step.name == "review"  # noqa: E731
            _on_call(patch, step_loop, "_decided", request_drain, match)
        elif at is not None:
            _at_checkpoint(patch, f"{run_id}:{at}", request_drain)
        assert task.start(*again).status == returned

    status = run_status(store, run_id)
    assert (status.status, status.ready) == reads
    assert run_report(store, run_id)["status"] == reads[0]
    clear_drain()
    finished = task.start(*again)
    assert finished.status == run_status(store, run_id).status == "done"
    assert task.asked == ["draft", *(["follow_up"] if FOLLOW_UP in again else [])]
    assert task.sent == ["draft text"]


def test_a_done_run_sent_back_by_a_retry_is_not_a_replay(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "retried")
    task = _Welcome(store, run_id)
    assert task.start().status == "done"
    retry_from(store, run_id, "send", by="dana")
    _at_checkpoint(monkeypatch, f"{run_id}:draft", request_drain)

    assert task.start().status == "interrupted"

    assert run_status(store, run_id).status == "interrupted"
    clear_drain()
    assert task.start().status == "done"
    # A retry_from writes no reopen event.
    assert _reopened(store, run_id) == []


def test_a_done_run_that_loses_the_store_while_it_replays_still_reads_done(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "lost")
    task = _Welcome(store, run_id)
    assert task.start().status == "done"

    def lost() -> None:
        raise sqlite3.OperationalError("disk I/O error")

    _at_checkpoint(monkeypatch, f"{run_id}:send", lost)

    with pytest.raises(sqlite3.OperationalError):
        task.start()

    status = run_status(store, run_id)
    assert (status.status, status.failed) == ("done", False)
    assert task.sent == ["draft text"]


def test_a_done_run_with_a_skipped_step_started_again_stays_done(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "skipped-again")
    task = _Welcome(store, run_id)
    steps = (DRAFT, REVIEW, SEND, Step("resend", tool="send", system="chat", when=lambda: False))
    assert task.start(*steps).status == "done"
    tries = task.attempts()

    again = task.start(*steps)

    assert again.status == run_status(store, run_id).status == "done"
    assert "review" not in again.outputs and "resend" not in again.outputs
    skipped = {s["name"]: s for s in run_report(store, run_id)["steps"] if s["status"] == "skipped"}
    assert (skipped["review"].get("tool"), skipped["resend"]["tool"]) == (None, "send")
    assert task.attempts() == tries
    assert (task.asked, task.sent) == (["draft"], ["draft text"])
    # A list with nothing left to run reopens nothing.
    assert _reopened(store, run_id) == []


@pytest.mark.parametrize("kind", ["approval", "wait"])
def test_a_wait_that_began_before_its_step_had_a_when_is_still_waited_on(
    tmp_path: Path, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"late-when-{kind}")
    task = _Welcome(store, run_id)
    gate = {kind: True}
    assert task.start(DRAFT, Step("gate", **gate), SEND).status == "waiting"
    asked: list[str] = []

    def never() -> bool:
        asked.append("gate")
        return False

    guarded = Step("gate", when=never, **gate)
    again = task.start(DRAFT, guarded, SEND)

    # The wait began before the step had a when, so the when is not asked and the run waits.
    assert again.status == "waiting"
    assert again.waiting_on is not None and again.waiting_on.step == "gate"
    if kind == "approval":
        approve(store, run_id, "gate", by="it-lead", request=request_of(store, run_id, "gate"))
    else:
        signal(store, run_id, "gate", {"ready": True})
    done = task.start(DRAFT, guarded, SEND)
    assert done.status == "done"
    assert "gate" in done.outputs
    assert (asked, task.sent) == ([], ["draft text"])


def test_a_reopen_names_the_step_that_caused_it_wherever_the_run_is_read(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "reopened")
    task = _Welcome(store, run_id)
    assert task.start().status == "done"
    assert task.start(DRAFT, SEND, FOLLOW_UP).status == "done"

    report = run_report(store, run_id)
    assert _reopened(store, run_id) == [{"step": "follow_up"}]
    assert "started again with follow_up, a step it never ran, so it ran again" in (
        render_report(report)
    )
    assert runs_main(["show", run_id, "--store", store, "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert [item["step"] for item in shown["reopened"]] == ["follow_up"]
    assert runs_main(["show", run_id, "--store", store]) == 0
    assert "reopened by follow_up at " in capsys.readouterr().out
    with Store(store, policy=None) as db:
        assert "  reopened by follow_up at " in TraceLog(db).render(run_id)
    with serving(store) as base:
        raw = page(f"{base}/runs/{run_id}/report")
    fields = [(e["field"], e["value"]) for e in json.loads(raw)["events"]]
    assert ("run_reopened", {"step": "follow_up"}) in fields


def test_reopening_a_run_is_not_on_the_api_page() -> None:
    assert not [name for name in public_names() if "reopen" in name]
    assert "reopen_run" not in render()


def test_two_starts_reaching_the_new_step_at_once_record_one_reopen(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    store, run_id = store_case(tmp_path, backend, "reopened-twice")
    task = _Welcome(store, run_id)
    assert task.start().status == "done"
    real_done, real_reached = run_module.reads_done, step_loop._reached
    read_done, read_new = threading.Barrier(2, timeout=10), threading.Barrier(2, timeout=10)
    waited: set[int] = set()

    def reads_done(*args, **kwargs) -> bool:
        done = real_done(*args, **kwargs)
        # Both starts read the run as done before either opens its attempt.
        read_done.wait()
        return done

    def reached(db, run, step):
        found = real_reached(db, run, step)
        if step.name == "follow_up" and threading.get_ident() not in waited:
            waited.add(threading.get_ident())
            # Both starts have read "not reached" before either reopens the run.
            read_new.wait()
        return found

    monkeypatch.setattr(run_module, "reads_done", reads_done)
    monkeypatch.setattr(step_loop, "_reached", reached)
    starts = [Worker(task.start, DRAFT, SEND, FOLLOW_UP) for _ in range(2)]

    # The start the other overtook may be fenced at the reopen; the newer start reopens the run.
    raised = [start.join(30).raised for start in starts]
    assert [
        type(exc).__name__ for exc in raised if not isinstance(exc, LeaseHeld | Fenced | None)
    ] == []
    report = run_report(store, run_id)
    assert _reopened(store, run_id) == [{"step": "follow_up"}]
    assert render_report(report).count("a step it never ran, so it ran again") == 1
    assert runs_main(["show", run_id, "--store", store, "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["reopened"]) == 1
    with Store(store, policy=None) as db:
        assert TraceLog(db).render(run_id).count("reopened by follow_up at ") == 1


_PRICED = {"model": lambda step: "x", "call_cost": 0.01, "spend_cap": 1.0}


def test_a_stalled_start_claims_no_step_after_a_later_start_finished(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "fenced-claim")
    calls: list[str] = []
    tools = {
        "open": lambda: calls.append("open") or {"ticket": "T-1"},
        "notify": lambda: calls.append("notify") or {"sent": True},
    }

    def later() -> None:
        # The stalled start passed its step boundary; a later start finishes the run now.
        calls.append("later")
        assert _onboard(store, run_id, (OPEN,), tools, **_PRICED).status == "done"

    match = lambda idem, key, lease: key == f"{run_id}:notify"  # noqa: E731
    _on_call(monkeypatch, Idempotency, "claim", later, match)

    with pytest.raises(Fenced):
        _onboard(store, run_id, (OPEN, NOTIFY), tools, **_PRICED)

    assert calls == ["open", "later"]
    assert _checkpoint(store, f"{run_id}:notify") is None
    assert run_status(store, run_id).status == "done"


@pytest.mark.parametrize("kind", ["tool", "model"])
def test_a_stalled_step_stores_no_checkpoint_after_a_later_start_finished(
    tmp_path: Path, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"fenced-{kind}")
    answers: list[str] = []

    def answer() -> str:
        mine = f"{kind} {len(answers) + 1}"
        answers.append(mine)
        if len(answers) == 1:
            # This start stalls past its lease; a later start takes the step over and finishes.
            with fake_clock() as clock:
                clock.advance(hours=1)
                assert start().status == "done"
        return mine

    def start() -> RunResult:
        if kind == "tool":
            tools = {"open": lambda: {"ticket": answer()}}
            return _onboard(store, run_id, (OPEN,), tools, **_PRICED)
        return _onboard(store, run_id, (OPEN, DRAFT), **{**_PRICED, "model": lambda s: answer()})

    with pytest.raises(Fenced):
        start()

    # The later start's answer stands; the stalled call's is not stored over it.
    step, field = ("open_ticket", "ticket") if kind == "tool" else ("draft", "text")
    assert answers == [f"{kind} 1", f"{kind} 2"]
    assert _checkpoint(store, f"{run_id}:{step}") == ("completed", json.dumps({field: f"{kind} 2"}))
    assert run_status(store, run_id).status == "done"


@pytest.mark.parametrize("approval", [False, True], ids=["wait", "approval"])
def test_a_stalled_start_that_reaches_a_dropped_wait_leaves_the_done_run_done(
    tmp_path: Path, backend: str, approval: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, f"stale-{'approval' if approval else 'wait'}")
    poller = _Poller(store, run_id)
    seen: list[str] = []

    def stall_then_want() -> bool:
        # The old worker stalls; a new deploy, which dropped the wait, finishes the run.
        seen.append(_onboard(store, run_id, (OPEN, NOTIFY)).status)
        poller.start()
        return True

    hr_ok = Step("hr_ok", wait=not approval, approval=approval, when=stall_then_want)
    with pytest.raises(Fenced):
        _onboard(store, run_id, (OPEN, hr_ok, NOTIFY))

    assert seen == ["done"]
    assert set(poller.stop()) == {"done"}
    # The stalled start stored neither the answer of the wait's when nor the wait.
    assert _rows(store, run_id, "hr_ok", "wait:hr_ok") == []
    # The new deploy's next start replays the done run; no stored work blocks it.
    assert _onboard(store, run_id, (OPEN, NOTIFY)).status == "done"


def test_a_queue_worker_whose_task_raises_after_the_run_finished_leaves_it_done(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "raised-after")
    finished: list[str] = []

    def finish_then_raise(call: Call) -> RunResult:
        finished.append(_onboard(call.store, call.run_id, (OPEN,)).status)
        # As a store error after the run's last write, such as the open mark failing to clear.
        raise ConnectionError("the store went away after the run finished")

    with _queue_service(store, finish_then_raise) as base:
        _post_job(base, run_id)
        assert until(_job_gone(store, run_id, finished), 15, step=0.05)
        looked, body = _get(f"{base}/runs/{run_id}")

    assert finished == ["done"]
    assert (looked, body["status"], body["failed"]) == (200, "done", None)
    assert run_status(store, run_id).status == "done"


def test_an_old_list_started_while_an_added_step_is_decided_finishes_the_run_by_its_list(
    tmp_path: Path, backend: str
) -> None:
    # The old start, newest of the reopened run, stores done; the overtaken new start is fenced.
    store, run_id = store_case(tmp_path, backend, "added")
    calls: list[str] = []
    olds: list[str] = []
    tools = {
        "open": lambda: calls.append("open") or {"ticket": "T-1"},
        "notify": lambda: calls.append("notify") or {"sent": True},
    }

    def wanted() -> bool:
        olds.append(_onboard(store, run_id, (OPEN,), tools).status)
        return True

    assert _onboard(store, run_id, (OPEN,), tools).status == "done"

    with pytest.raises(Fenced):
        notify = Step("notify", tool="notify", system="tickets", when=wanted)
        _onboard(store, run_id, (OPEN, notify), tools)

    assert (olds, calls) == (["done"], ["open"])
    assert run_status(store, run_id).status == "done"
    assert _onboard(store, run_id, (OPEN, NOTIFY), tools).status == "done"
    assert calls == ["open", "notify"]


@pytest.mark.parametrize(
    "late_start", ["drained-after-done", "drained-before-done", "errs-after-done"]
)
def test_a_later_start_stopped_around_an_older_start_finishing_leaves_the_run_done(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, late_start: str
) -> None:
    # The later start opens inside the older start's last step, so neither a fence nor a replay
    # refuses it: it must store no drain mark, outcome, failed mark or error span over done.
    store, run_id = store_case(tmp_path, backend, f"late-{late_start}")
    finished, replaying = threading.Event(), threading.Event()
    late: list[Worker] = []

    def at_replay() -> None:
        # On the later start, as it reads open_ticket's checkpoint before its next boundary.
        replaying.set()
        if late_start == "drained-before-done":
            request_drain()
            return
        assert finished.wait(30)
        if late_start == "errs-after-done":
            raise ConnectionError("terminating connection due to administrator command")

    match = lambda db, at, *rest: (  # noqa: E731
        threading.current_thread().name == "late" and at == f"{run_id}:open_ticket"
    )
    _on_call(monkeypatch, step_loop, "_completed", at_replay, match)

    def notify() -> dict[str, bool]:
        late.append(Worker(_onboard, store, run_id, (OPEN, NOTIFY), name="late"))
        assert replaying.wait(30)
        if late_start == "drained-before-done":
            # The later start hands the run on before this step's result is stored.
            late[0].join()
        return {"sent": True}

    first = _onboard(store, run_id, (OPEN, NOTIFY), {"notify": notify})
    if late_start == "drained-after-done":
        request_drain()
    finished.set()
    late[0].join()
    status = run_status(store, run_id)

    assert first.status == "done"
    assert (status.status, status.ready, status.failed) == ("done", False, False)
    if late_start == "errs-after-done":
        assert (late[0].returned, type(late[0].raised)) == (None, ConnectionError)
        assert _rows(store, run_id, "failed") == []
    else:
        assert late[0].returned.status == "interrupted"
    if late_start == "drained-after-done":
        assert _rows(store, run_id, "drain") == []
    clear_drain()
    assert _onboard(store, run_id, (OPEN, NOTIFY)).replayed == ("open_ticket", "notify")


@pytest.mark.parametrize("queue", [False, True], ids=["run", "queue"])
def test_a_dropped_connection_after_the_start_stores_done_leaves_the_run_done(
    tmp_path: Path, backend: str, queue: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The store drops the next connection the start opens once its done outcome is committed.
    store, run_id = store_case(tmp_path, backend, f"drop-after-done-{queue}")
    spans: list[str] = []
    dropped: list[str] = []
    finished: list[str] = []
    real_span, real_open = step_loop.run_span, control.open_store

    def run_span(*args: Any, **kwargs: Any) -> None:
        real_span(*args, **kwargs)
        spans.append(str(args[3]))

    def open_store(*args: Any, **kwargs: Any) -> Store:
        if spans == ["ok"] and not dropped:
            dropped.append("dropped")
            raise ConnectionError("terminating connection due to administrator command")
        return real_open(*args, **kwargs)

    steps = (OPEN, _check("ticket_ok"))
    tools = {"ticket_ok": lambda: True}

    def task(call: Call) -> RunResult:
        try:
            return _onboard(call.store, call.run_id, steps, tools)
        finally:
            finished.append(run_status(call.store, call.run_id).status or "")

    with monkeypatch.context() as patch:
        patch.setattr(step_loop, "run_span", run_span)
        patch.setattr(control, "open_store", open_store)
        if queue:
            with _queue_service(store, task) as base:
                _post_job(base, run_id)
                assert until(_job_gone(store, run_id, finished), 15, step=0.05)
        else:
            with pytest.raises(ConnectionError):
                _onboard(store, run_id, steps, tools)
        status = run_status(store, run_id)

    assert (spans, dropped) == (["ok"], ["dropped"])
    assert (status.status, status.failed) == ("done", False)
    assert _rows(store, run_id, "failed") == []
    assert _onboard(store, run_id, steps, tools).replayed == ("open_ticket", "ticket_ok")


@pytest.mark.parametrize("queued", [False, True], ids=["run", "queue"])
def test_a_newer_start_whose_check_fails_after_an_older_start_passed_it_leaves_the_run_done(
    tmp_path: Path, backend: str, queued: bool
) -> None:
    # The newer start claims the check from the older start's ``when``; its lease runs out and
    # the older start takes the check over, passes it and stores done.
    store, run_id = store_case(tmp_path, backend, f"newer-check-{queued}")
    inside, release = threading.Event(), threading.Event()
    poller = _Poller(store, run_id)
    checks: list[str] = []
    newer: list[Worker] = []
    words: list[str] = []

    def start(account_ok, when=None, *, at: tuple[str, str] = (store, run_id)) -> RunResult:
        steps = (OPEN, _check("account_ok", when=when))
        return _onboard(*at, steps, {"account_ok": account_ok})

    def newer_check() -> str:
        checks.append("account")
        inside.set()
        release.wait(30)
        return "account missing (read before the stall)"

    def task(call: Call) -> RunResult:
        result = start(newer_check, at=(call.store, call.run_id))
        words.append(result.status)
        return result

    with _queue_service(store, task) if queued else nullcontext("") as base:

        def when() -> bool:
            if queued:
                _post_job(base, run_id)
            else:
                newer.append(Worker(start, newer_check))
            assert inside.wait(30)
            _expire_step_leases(store, run_id)
            return True

        older = start(lambda: True, when)
        poller.start()
        release.set()
        if queued:
            assert until(_job_gone(store, run_id, words), 30, step=0.05)
            looked, body = _get(f"{base}/runs/{run_id}")
        else:
            newer[0].join()
    statuses = poller.stop()

    assert older.status == "done"
    assert set(statuses) == {"done"}
    assert _rows(store, run_id, "failed") == []
    assert checks == ["account"]
    if queued:
        assert words == ["done"]
        assert (looked, body["status"], body["failed"]) == (200, "done", None)
        return
    assert (newer[0].returned, type(newer[0].raised)) == (None, Fenced)
    status = run_status(store, run_id)
    assert (status.status, status.failed) == ("done", False)
    # The older start's pass stands.
    assert _rows(store, run_id, "account_ok") == [
        f"{run_id}:account_ok",
        f"{run_id}:account_ok:when",
    ]
    with Store(store, policy=None) as db:
        fields = [
            row["field"]
            for row in db.fetchall("SELECT field FROM events WHERE entity = ?", (run_id,))
        ]
    assert "check_failed" not in fields
    assert start(newer_check).replayed == ("open_ticket", "account_ok")


def test_a_check_that_raises_while_another_start_holds_it_stores_no_failure(
    tmp_path: Path, backend: str
) -> None:
    # The first start's check raises after its lease ran out and a second start claimed it.
    store, run_id = store_case(tmp_path, backend, "raised-check-held")
    inside, release = threading.Event(), threading.Event()
    poller = _Poller(store, run_id)
    second: list[Worker] = []

    def start(account_ok: Callable[[], object]) -> RunResult:
        return _onboard(store, run_id, (OPEN, _check("account_ok")), {"account_ok": account_ok})

    def held_check() -> bool:
        inside.set()
        release.wait(30)
        return True

    def raising_check() -> bool:
        _expire_step_leases(store, run_id)
        second.append(Worker(start, held_check))
        assert inside.wait(30)
        poller.start()
        raise ConnectionError("the account system went away")

    with pytest.raises(Fenced):
        start(raising_check)
    assert _rows(store, run_id, "failed") == []
    release.set()

    assert second[0].result().status == "done"
    statuses = poller.stop()
    assert "failed" not in statuses
    assert statuses[-1] == "done"


_NO_WAIT = SimpleNamespace(time=lambda: 0.0, sleep=lambda seconds: None)


@pytest.mark.parametrize(
    "retry", [False, True], ids=["a-tool-cannot-settle", "a-retry-cannot-commit"]
)
def test_a_stale_tool_owner_stores_nothing_over_the_owner_that_took_over(
    tmp_path: Path, backend: str, retry: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, f"stale-tool-{retry}")
    record_cap(store, run_id, 1.0)
    started, release = threading.Event(), threading.Event()
    effects: list[str] = []

    def fn(note: str) -> str:
        if current_attempt() == 1 and not started.is_set():
            started.set()
            release.wait(2)
            if retry:
                raise TimeoutError("later")
            return "stale"
        effects.append(f"{current_attempt()}:{note}")
        return "ok"

    def tool():
        more = (
            {"retry": with_retry_clock(Retry(max_attempts=3, backoff=0), _NO_WAIT)} if retry else {}
        )
        return durable_tool(fn, store=store, run_id=run_id, name="charge", cost=0.25, **more)

    holder = Worker(tool(), "note")
    try:
        assert started.wait(2)
        expire_spend(store, run_id)
        assert tool()("note") == "ok"
    finally:
        release.set()

    assert isinstance(holder.join(2).raised, Exception)
    assert effects == ["1:note"]
    settled = [row for row in _ledger_rows(store, run_id) if row.status == "settled"]
    if retry:
        assert len(settled) == 1
        return
    # The stale owner's call is billed on a late row of its own.
    key = settled[0].step_key
    assert [(row.step_key, row.late_billed) for row in settled] == [
        (key, False),
        (f"{key}#late", True),
    ]
    assert [row.cost_usd for row in settled] == [pytest.approx(0.25)] * 2


def test_a_stale_idempotency_owner_cannot_finish(tmp_path: Path, backend: str) -> None:
    store, key = store_case(tmp_path, backend, "idem")
    with Store(store, policy=None) as db:
        idem = Idempotency(db)
        first = idem.claim(key, timedelta(seconds=30))
        assert first.owner is True
        _expire_key(store, key)
        with Store(store, policy=None) as taker:
            second = Idempotency(taker).claim(key, timedelta(seconds=30))
            assert (second.owner, second.took_over) == (True, True)
            Idempotency(taker).finish(key, second.token, {"ok": True})
        with pytest.raises(StaleToken):
            idem.finish(key, first.token, {"ok": False})
        assert Idempotency(db).completed(key) == {"ok": True}


def test_no_drainer_marks_a_done_run_queued_or_draining(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "done-drain")
    App(
        name="done",
        goal="note",
        steps=(Step("one"),),
        spend_cap=1.0,
        tools=(),
        store=store,
        model=lambda step: "one",
        call_cost=0.25,
    ).run(run_id)

    def marks() -> list[str]:
        return _rows(store, run_id, "draining", "drain", exact=True)

    # The holder of the newest fence that stored no outcome: only the done outcome refuses it.
    owner, fence = clear_queued(store, run_id)
    control.mark_draining(store, run_id, owner=owner, fence=fence, lease_seconds=30)
    assert marks() == []
    mark_queued(store, run_id, owner=owner, fence=fence)
    assert marks() == []
    # A stale drainer: a resume takes the fence after it chose its own and before its insert.
    owner, fence = clear_queued(store, run_id)
    control._before_mark_queued = lambda: clear_queued(store, run_id)
    try:
        mark_queued(store, run_id, owner=owner, fence=fence)
    finally:
        control._before_mark_queued = None
    assert operator_status(store, run_id) == "done"
    with Store(store, policy=None) as db:
        assert load_graph(db, run_id).nodes[0].status == "done"


class _Tickets:
    """A ticket system whose ``open`` can fail, or block until the test lets it go."""

    def __init__(self, *, fail: bool = False) -> None:
        self.opened: list[dict] = []
        self.fail = fail
        self.inside, self.release = threading.Event(), threading.Event()
        self.release.set()

    def open(self, input: dict) -> dict:
        self.opened.append(dict(input))
        self.inside.set()
        assert self.release.wait(20)
        if self.fail:
            raise LookupError(f"no manager for {input.get('hire')}")
        return {"ticket": f"T-{len(self.opened)}"}

    def start(self, store: str, run_id: str, input: dict | None = None) -> RunResult:
        return _onboard(store, run_id, (OPEN,), {"open": self.open}, input=input)


@pytest.mark.parametrize("fail", [True, False], ids=["failed", "done"])
def test_a_different_input_changes_nothing_about_a_finished_run(
    tmp_path: Path, backend: str, fail: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, f"input-{fail}")
    tickets = _Tickets(fail=fail)
    if fail:
        with pytest.raises(LookupError):
            tickets.start(store, run_id, {"hire": "h-1"})
    else:
        assert tickets.start(store, run_id, {"hire": "h-1"}).status == "done"
    before = run_report(store, run_id)

    with pytest.raises(InputMismatch, match="different input") as refused:
        tickets.start(store, run_id, {"hire": "h-2"})

    assert isinstance(refused.value, ValueError) and isinstance(refused.value, KeelError)
    after = run_report(store, run_id)
    assert (after["status"], after["failed"]) == (before["status"], before["failed"])
    assert after["status"] == ("failed" if fail else "done")
    assert after["failed"] is None or after["failed"]["step"] == "open_ticket"
    assert after["input"] == {"hire": "h-1"}
    assert tickets.opened == [{"hire": "h-1"}]


@pytest.mark.parametrize(
    ("hire", "refused"),
    [
        pytest.param("h-2", InputMismatch, id="a-different-input"),
        pytest.param("h-1", LeaseHeld, id="the-same-input-finds-the-step-held"),
    ],
)
def test_a_second_start_while_a_worker_is_inside_a_tool_cannot_call_it_again(
    tmp_path: Path, backend: str, hire: str, refused: type[Exception]
) -> None:
    store, run_id = store_case(tmp_path, backend, "live")
    tickets = _Tickets()
    tickets.release.clear()
    first = Worker(tickets.start, store, run_id, {"hire": "h-1"})
    assert tickets.inside.wait(20)
    try:
        with pytest.raises(refused):
            tickets.start(store, run_id, {"hire": hire})
        assert run_status(store, run_id).status == "running"
        assert run_report(store, run_id)["failed"] is None
        with pytest.raises(RetryRefused, match="running"):
            retry_from(store, run_id, "open_ticket", by="ops")
    finally:
        tickets.release.set()

    assert first.result(20).status == "done"
    assert tickets.opened == [{"hire": "h-1"}]
    assert tickets.start(store, run_id).replayed == ("open_ticket",)


def test_a_run_from_before_inputs_were_stored_does_not_adopt_one(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "old")
    tickets = _Tickets(fail=True)
    with pytest.raises(LookupError):
        tickets.start(store, run_id)
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run_id}:task",))

    with pytest.raises(InputMismatch, match="was started with no input"):
        tickets.start(store, run_id, {"hire": "h-1"})
    assert run_status(store, run_id).status == "failed"
    tickets.fail = False
    assert tickets.start(store, run_id).status == "done"

    assert recording(store, run_id).input == {}
    assert tickets.opened == [{}, {}]
    # A run started with no input says so, by its id, when given one.
    with pytest.raises(InputMismatch, match=f"{run_id} was started with no input"):
        tickets.start(store, run_id, {"hire": "h-1"})


@pytest.mark.parametrize("queue", [False, True])
def test_http_answers_a_different_input_with_409_when_it_is_posted(
    tmp_path: Path, queue: bool
) -> None:
    tickets = _Tickets(fail=True)
    tasks = {"onboard": lambda call: tickets.start(call.store, call.run_id, call.input)}
    served = serving(str(tmp_path / "serve.sqlite"), tasks, token="operator-secret", queue=queue)

    def http(path: str, body: dict | None = None) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode()
        auth = {"Authorization": "Bearer operator-secret"}
        status, raw, _headers = _exchange(base + path, data, timeout=10, headers=auth)
        return status, json.loads(raw)

    with served as base:
        http("/runs", {"task": "onboard", "run_id": "onboard-1", "input": {"hire": "h-1"}})
        failed = lambda: http("/runs/onboard-1")[1].get("status") == "failed"  # noqa: E731
        assert until(failed, 60, step=0.05), "the run never read failed"
        before = http("/runs/onboard-1")[1]

        answer = http("/runs", {"task": "onboard", "run_id": "onboard-1", "input": {"hire": "h-2"}})

        assert (answer[0], answer[1]["error"]) == (409, "InputMismatch")
        assert "was started with a different input" in answer[1]["detail"]
        assert http("/runs/onboard-1")[1] == before
        assert before["failed"]["step"] == "open_ticket"
        assert tickets.opened == [{"hire": "h-1"}]


def test_a_temporal_attempt_does_not_retry_a_different_input(tmp_path: Path) -> None:
    tickets = _Tickets()
    app = App(
        name="onboard",
        goal=_GOAL,
        steps=(OPEN,),
        tools=(Tool("open", tickets.open),),
        store=str(tmp_path / "run.sqlite"),
        tool_allow={"tickets"},
    )
    assert app.run("onboard-1", input={"hire": "h-1"}).status == "done"

    with pytest.raises(ApplicationError) as refused:
        _attempt(app, "onboard-1", {"hire": "h-2"})

    assert (refused.value.type, refused.value.non_retryable) == ("InputMismatch", True)


class _Lists:
    """Starts of one run on the step list each is given; ``hooks["{thread}:{step}"]`` runs inside
    that step's tool, on that thread."""

    def __init__(self, store: str, run_id: str) -> None:
        self.store, self.run_id = store, run_id
        self.calls: list[str] = []
        self.hooks: dict[str, Callable[[], object]] = {}

    def _tool(self, name: str) -> Callable[[], dict[str, bool]]:
        def call() -> dict[str, bool]:
            self.calls.append(name)
            self.hooks.get(f"{threading.current_thread().name}:{name}", lambda: None)()
            return {name: True}

        return call

    def start(self, names: tuple[str, ...], when: dict[str, Any] | None = None) -> RunResult:
        when = when or {}
        steps = tuple(Step(name, tool=name, system="hr", when=when.get(name)) for name in names)
        tools = {name: self._tool(name) for name in ("open_ticket", "notify", "audit", "report")}
        return _run(self.store, self.run_id, steps, tools, tool_allow={"hr"})

    def rows(self, *tails: str) -> list[str]:
        return _rows(self.store, self.run_id, *tails, exact=True)


OLD = ("open_ticket", "notify")
NEW = (*OLD, "audit", "report")


@pytest.mark.parametrize("late_start", ["adds-a-step", "adds-a-when", "retries-a-step"])
def test_an_old_start_cannot_finish_a_run_a_later_start_is_running_more_of(
    tmp_path: Path, backend: str, late_start: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The old start stalls before its outcome while a later start runs more; the old start
    # wakes, then SIGTERM reaches the later start before ``report``.
    store, run_id = store_case(tmp_path, backend, f"later-{late_start}")
    case = _Lists(store, run_id)
    retry = late_start == "retries-a-step"
    old, new = ((*OLD, "report"),) * 2 if retry else (OLD, NEW)
    working, old_returned = threading.Event(), threading.Event()
    late: list[Worker] = []

    def hold() -> bool:
        working.set()
        assert old_returned.wait(30)
        return True

    when = {"audit": hold} if late_start == "adds-a-when" else None
    if when is None:
        case.hooks["late:notify" if retry else "late:audit"] = hold

    def open_late() -> None:
        if retry:
            assert Worker(case.start, old, name="second").result().status == "done"
            retry_from(store, run_id, "notify", by="ops")
        late.append(Worker(case.start, new, when, name="late"))
        assert working.wait(30)

    before(monkeypatch, step_loop, "_record_outcome", open_late, when=_on_main)
    try:
        with pytest.raises(Fenced):
            case.start(old)
        request_drain()
    finally:
        old_returned.set()
    result = late[0].result()
    status = run_status(store, run_id)
    clear_drain()

    assert result.status == "interrupted"
    assert (status.status, status.ready) == ("interrupted", True)
    assert case.rows("drain") == [f"{run_id}:drain"]
    assert case.rows("report") == []
    finished = case.start(new)
    assert (finished.status, finished.replayed) == ("done", new[:-1])
    assert case.calls == [*old, *(("notify", "report") if retry else ("audit", "report"))]


def test_a_start_that_adds_a_step_and_fails_before_it_reopens_the_done_run(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "failed-before")
    case = _Lists(store, run_id)
    assert case.start(OLD).status == "done"
    seen: list[str | None] = []

    def audit_wanted() -> bool:
        seen.append(run_status(store, run_id).status)
        raise RuntimeError("the audit service is down")

    with pytest.raises(RuntimeError):
        case.start(NEW, when={"audit": audit_wanted})

    assert seen == ["running"]
    assert run_status(store, run_id).status == run_report(store, run_id)["status"] == "failed"
    assert _reopened(store, run_id) == [{"step": "audit"}]
    assert case.calls == ["open_ticket", "notify"]
    assert case.start(NEW).status == "done"
    assert case.calls == ["open_ticket", "notify", "audit", "report"]


def test_a_drained_start_hands_on_a_run_an_earlier_keel_stored_done_over_its_added_step(
    tmp_path: Path, backend: str
) -> None:
    # Another process stores done while the new start runs ``audit``, and SIGTERM arrives there.
    store, run_id = store_case(tmp_path, backend, "earlier-keel")
    case = _Lists(store, run_id)
    assert case.start(OLD).status == "done"

    def earlier_keel_stores_done() -> None:
        with Store(store, policy=None) as db:
            TraceLog(db).record(
                trace_id=run_id,
                span_id=f"{run_id}:run",
                parent_id="",
                kind="run",
                name=_GOAL,
                status="ok",
            )
        request_drain()

    case.hooks["MainThread:audit"] = earlier_keel_stores_done
    result = case.start(NEW)
    status = run_status(store, run_id)
    clear_drain()

    assert result.status == "interrupted"
    assert (status.status, status.ready) == ("interrupted", True)
    assert case.rows("drain") == [f"{run_id}:drain"]
    assert _reopened(store, run_id) == [{"step": "audit"}, {"step": "report"}]
    del case.hooks["MainThread:audit"]
    assert case.start(NEW).status == "done"
    assert case.calls == ["open_ticket", "notify", "audit", "report"]


def test_a_start_that_ran_a_step_and_drains_after_another_finished_the_list_leaves_it_done(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # SIGTERM reaches the newer start before report, which the older start already ran.
    store, run_id = store_case(tmp_path, backend, "nothing-left")
    case = _Lists(store, run_id)
    names = (*OLD, "report")
    ran, waiting, older_returned = threading.Event(), threading.Event(), threading.Event()
    real_boundary = step_loop._boundary_stop
    newer: list[Worker] = []

    def open_newer() -> None:
        newer.append(Worker(case.start, names, name="late"))
        assert waiting.wait(30)

    match = lambda db, key, *rest: _on_main() and key == f"{run_id}:notify"  # noqa: E731
    _on_call(monkeypatch, step_loop, "_completed", open_newer, match)

    def boundary(*args: Any, **kwargs: Any) -> Any:
        if threading.current_thread().name == "late" and ran.is_set():
            # The newer start stored notify's checkpoint and waits before report.
            waiting.set()
            assert older_returned.wait(30)
        return real_boundary(*args, **kwargs)

    case.hooks["late:notify"] = ran.set
    monkeypatch.setattr(step_loop, "_boundary_stop", boundary)
    try:
        older = case.start(names)
        request_drain()
    finally:
        older_returned.set()
    late = newer[0].result()
    status = run_status(store, run_id)
    clear_drain()

    assert (older.status, older.replayed) == ("done", ("notify",))
    assert late.status == "interrupted"
    assert (status.status, status.ready) == ("done", False)
    assert case.rows("drain") == []
    assert case.calls == ["open_ticket", "notify", "report"]


def _race_recover(monkeypatch, store: str, run_id: str, variant: str) -> dict[str, str]:
    """B writes step ``a``'s try while C replays the step; ``variant`` moves a late bill in."""

    writer: list[threading.Thread] = []
    real_finished, real_init = step_loop._Tries.finished, step_loop._Tries.__init__
    paused, go = threading.Event(), threading.Event()
    replayer_read, writer_done = threading.Event(), threading.Event()

    def bill_late(tries, step: Step, key: str, cause: dict) -> None:
        # A call of B's try billed late, as one that returned after its lease was lost is.
        record = tries.lost_call(step, key, cause)
        record(LateBill(tries._run_id, "fake", "scripted", f"{key}#late", 0.01))

    def finished(self, step, key, cause, outcome, warning=None):
        if threading.current_thread() in writer and step.name == "a":
            if variant == "wide":
                assert replayer_read.wait(20)
            if variant in ("late", "wide"):
                bill_late(self, step, key, cause)
            if variant != "wide":
                paused.set()
                assert go.wait(20)
            if variant == "after":
                bill_late(self, step, key, cause)
        return real_finished(self, step, key, cause, outcome, warning)

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        if variant == "wide" and threading.current_thread() not in writer:
            replayer_read.set()
            assert writer_done.wait(20)

    monkeypatch.setattr(step_loop._Tries, "finished", finished)
    monkeypatch.setattr(step_loop._Tries, "__init__", init)

    def start() -> str:
        priced = {"model": lambda step: "hello", "call_cost": 0.01, "spend_cap": 1.0}
        return _run(store, run_id, (Step("a"), Step("b")), name="race", goal="g", **priced).status

    def as_writer() -> str:
        writer.append(threading.current_thread())
        try:
            return start()
        finally:
            writer_done.set()

    if variant == "wide":
        replayer = Worker(start)
        b = Worker(as_writer)
        return {"B": b.result(30), "C": replayer.result(30)}
    b = Worker(as_writer)
    assert paused.wait(20)
    c = start()
    go.set()
    return {"B": b.result(30), "C": c}


@pytest.mark.parametrize("variant", ["plain", "late", "wide", "after"])
def test_a_step_replayed_while_its_try_is_recorded_has_one_try(
    tmp_path: Path, backend: str, variant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, f"race-{variant}")

    assert _race_recover(monkeypatch, store, run_id, variant) == {"B": "done", "C": "done"}

    with Store(store, policy=None) as db:
        rows = db.fetchall(
            "SELECT event_id, value FROM events WHERE entity = ? AND field = 'step_attempt' "
            "ORDER BY seq",
            (run_id,),
        )
        settled = db.fetchall(
            "SELECT id, step_key FROM spend WHERE run_id = ? AND status = 'settled' "
            "AND provider <> ?",
            (run_id, HOLD_PROVIDER),
        )
        folded = db.fetchall(
            "SELECT value FROM events WHERE entity = ? AND field = 'step_attempt_folded'",
            (run_id,),
        )
    tries = [json.loads(row["value"]) for row in rows]
    finished = [t for t in tries if t["step"] == "a" and t["outcome"] in ("done", "reconciled")]
    assert len(finished) == 1, tries
    # One try for the round: the step ran once.
    assert [t["step"] for t in tries] == ["a", "b"], tries
    assert not any(":late:" in row["event_id"] for row in rows)
    listed = Counter(row_id for t in tries for row_id in t["spend_rows"])
    assert all(count == 1 for count in listed.values()), listed
    assert set(listed) == {int(row["id"]) for row in settled}
    charged = round(sum(t["charge_usd"] for t in tries), 8)
    assert charged == round(run_status(store, run_id).settled_usd, 8)
    if variant != "plain":
        # B's try ended after C wrote it, and amended it as its own; the late bill is on it.
        assert not finished[0].get("recovered"), tries
        [late] = [int(row["id"]) for row in settled if row["step_key"].endswith("#late")]
        assert late in finished[0]["spend_rows"]
    if variant == "after":
        # The bill's own event stays and names the try it folded into; the report hides it.
        [finished_id] = [row["event_id"] for row in rows if json.loads(row["value"])["step"] == "a"]
        assert [json.loads(row["value"]) for row in folded] == [
            {"step": "a", "folded_into": finished_id}
        ]
        report = run_report(store, run_id)
        assert all(event["field"] != "step_attempt_folded" for event in report["events"])


POLICY = Policy(spend_cap=1.0, tools=frozenset({"crm"}), tenant_tools={"acme": frozenset({"crm"})})


def test_a_start_with_the_input_runs_after_a_refused_start_with_none(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    # A policy does not create stores: the migrator makes it first.
    with Store(store, migrate="create", policy=None):
        pass
    log: list[str] = []

    def note(input: dict) -> dict:
        log.append(f"note {input['employee']}")
        return {"noted": input["employee"]}

    def offboard(call: Any) -> Any:
        employee = call.input.get("employee")
        return _run(
            call.store,
            call.run_id,
            (Step("note", tool="note", system="crm"),),
            {"note": note},
            name="offboard",
            input={"employee": employee} if employee else None,
            tenant_id="acme" if employee else call.tenant,
            policy=POLICY,
        )

    tasks = {"offboard": offboard}
    for run_id in ("o1", "o2"):
        with pytest.raises(PermissionDenied, match="refused when it opened"):
            start_run(tasks, "offboard", run_id, store=store)
    assert run_status(store, "o1").status == "denied"

    result = start_run(tasks, "offboard", "o1", store=store, input={"employee": "e-100"})

    assert (result.status, log) == ("done", ["note e-100"])
    # Now the run did work: another input is refused, as for any started run.
    with pytest.raises(InputMismatch):
        start_run(tasks, "offboard", "o1", store=store, input={"employee": "e-200"})
    body = {"task": "offboard", "run_id": "o2", "input": {"employee": "e-101"}}
    with serving(store, tasks) as base:
        assert json.loads(page(f"{base}/runs", json.dumps(body).encode()))["status"] == "done"
    assert log == ["note e-100", "note e-101"]


def crash_app(store: str, *, die: bool = False) -> App:
    """A one-step app; ``die`` ends the process inside the step, as a crash does."""

    def write() -> dict:
        if die:
            os._exit(9)
        return {"ok": True}

    return App(
        name="job",
        goal="write once",
        steps=[Step("write", tool="write", system="crm")],
        tools=[Tool("write", write)],
        store=store,
        tool_allow={"crm"},
    )


def test_a_start_refused_inside_a_dead_workers_lease_changes_nothing(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    root = str(Path(__file__).resolve().parents[2])
    child = tmp_path / "child.py"
    child.write_text(
        textwrap.dedent(
            f"""
            import sys
            sys.path.insert(0, {root!r})
            from tests.crash.test_done_stays_done import crash_app
            crash_app(sys.argv[1], die=True).run("r")
            """
        )
    )
    died = subprocess.run(
        [sys.executable, str(child), store],
        cwd=root,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([root, os.path.join(root, "src")])},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert died.returncode == 9, died.stderr
    app = crash_app(store)

    with pytest.raises(LeaseHeld):
        app.run("r")

    with fake_clock() as clock:
        clock.advance(seconds=31)
        status = run_status(store, "r")
        assert (status.status, status.ready) == ("interrupted", True)
        ticked = tick({"job": app})
    assert [(t.run_id, t.outcome) for t in ticked] == [("r", "done")]
    assert run_status(store, "r").status == "done"


def _mail(store: str, log: list[str], *, allow: set[str], approval: bool = False) -> App:
    def note() -> dict:
        log.append("note")
        return {"id": 1}

    def send() -> dict:
        log.append("send")
        return {"sent": True}

    last = (
        Step("ok", approval=True, timeout=3600)
        if approval
        else Step("send", tool="send", system="mail")
    )
    return App(
        name="mail",
        goal="note then send",
        steps=[Step("note", tool="note", system="crm"), last],
        tools=[Tool("note", note), Tool("send", send)],
        store=store,
        tool_allow=allow,
    )


def test_a_permission_refusal_stays_denied_and_the_retry_works(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    log: list[str] = []

    with pytest.raises(PermissionDenied):
        _mail(store, log, allow={"crm"}).run("r")
    # The next start, as ``tick`` makes it, is refused again before any step.
    tick({"mail": _mail(store, log, allow={"crm"})})
    assert run_status(store, "r").status == "denied"
    assert log == []

    retry_from(store, "r", "send", by="ops")
    result = _mail(store, log, allow={"crm", "mail"}).run("r")

    assert (result.status, log) == ("done", ["note", "send"])


def test_cancelling_a_waiting_run_only_cancels_it(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    log: list[str] = []
    app = _mail(store, log, allow={"crm"}, approval=True)
    assert app.run("r").status == "waiting"

    cancel_run(store, "r", by="ops")

    assert run_status(store, "r").status == "cancelled"
    assert tick({"mail": app}) == []
    assert log == ["note"]


def test_an_approval_asked_for_inside_a_tools_function_continues_after_the_decision(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "s.sqlite")
    paid: list[int] = []

    def start() -> object:
        def pay(amount: int) -> dict:
            if amount > 1000:
                wait_for_approval("approve_payment")
            paid.append(amount)
            return {"paid": amount}

        tool = durable_tool(pay, system="bank", cost=0.01)
        client = FakeMessages([ScriptedTurn(content="ok")])
        with wrap_messages(client, store=store, run_id="p1", spend_cap=1.0):
            return tool(2000)

    for _ in range(2):
        with pytest.raises(RunSuspended):
            start()
        assert run_status(store, "p1").status == "waiting"
    request = request_of(store, "p1", "approve_payment")
    approve(store, "p1", "approve_payment", by="sam", request=request)

    assert start() == start() == {"paid": 2000}
    assert paid == [2000]
    assert run_status(store, "p1").status == "done"


def test_a_start_that_found_the_step_held_raises_after_the_run_finished_and_it_stays_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "held-step")
    inside, go = threading.Event(), threading.Event()
    lost, resume = threading.Event(), threading.Event()

    def model(text: str) -> str:
        if threading.current_thread().name == "first":
            inside.set()
            assert go.wait(10)
        return "noted"

    real = model_step._replay_stored

    def replay_stored(idem, ledger, rid, key, **kwargs):
        stored = real(idem, ledger, rid, key, **kwargs)
        if threading.current_thread().name == "second":
            # Its look after the LeaseHeld finds nothing stored; it raises once the run is done.
            lost.set()
            assert resume.wait(10)
        return stored

    monkeypatch.setattr(model_step, "_replay_stored", replay_stored)

    def start() -> str:
        priced = {"model": model, "spend_cap": 1.0, "call_cost": 0.01}
        return _run(
            store, run_id, (Step("answer"),), name="note", goal="Write a note", **priced
        ).status

    first = Worker(start, name="first")
    assert inside.wait(10)
    second = Worker(start, name="second")
    assert lost.wait(10)
    go.set()
    assert first.result(10) == "done"
    resume.set()
    assert type(second.join(10).raised) is LeaseHeld

    status = run_status(store, run_id, spend_cap=1.0)
    assert (status.status, status.settled) == ("done", 1)
    with Store(store, policy=None) as db:
        spans = db.fetchall("SELECT kind, status FROM spans WHERE trace_id = ?", (run_id,))
    assert sorted((row["kind"], row["status"]) for row in spans) == [("model", "ok"), ("run", "ok")]


def _two_checks(store: str, run_id: str, account_ok, ticket_ok, *extra: Step) -> RunResult:
    steps = (OPEN, _check("account_ok"), _check("ticket_ok"), *extra)
    return _onboard(store, run_id, steps, {"account_ok": account_ok, "ticket_ok": ticket_ok})


def _pass_stored(store: str, run_id: str, step: str) -> bool:
    return (_checkpoint(store, f"{run_id}:{step}") or ("",))[0] == "completed"


@pytest.mark.parametrize(
    "third",
    [
        pytest.param(None, id="alone"),
        pytest.param("replay", id="while-another-start-replays-the-done-run"),
        pytest.param("longer", id="while-a-longer-list-opens"),
    ],
)
def test_a_check_that_fails_after_another_worker_finished_the_run_leaves_it_done(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, third: str | None
) -> None:
    store, run_id = store_case(tmp_path, backend, f"stale-check-{third}")
    reads: list[str] = []
    seen: list[str | None] = []
    during: list[str | None] = []
    poller = _Poller(store, run_id)
    inside, release = threading.Event(), threading.Event()
    others: list[Worker] = []

    def held(*args: Any) -> bool:
        # A third start (a replay, or a longer list that reopened the run) holds here.
        during.append(run_status(store, run_id).status)
        inside.set()
        release.wait(30)
        return False

    match = lambda db, at, *rest: (  # noqa: E731
        threading.current_thread().name == "third" and at == f"{run_id}:open_ticket"
    )
    if third == "replay":
        _on_call(monkeypatch, step_loop, "_completed", held, match)
    extra = (Step("audit", tool="open", system="tickets", when=held),) if third == "longer" else ()

    def account_ok() -> bool:
        reads.append("account")
        if len(reads) > 1:
            return True
        # The first worker looks dead: a second start passes both checks and finishes the run.
        _expire_step_leases(store, run_id)
        seen.extend([start().status, run_status(store, run_id).status])
        poller.start()
        if third:
            others.append(Worker(start, *extra, name="third"))
            assert inside.wait(30)
        # The first worker wakes with the account read it took before the stall.
        return False

    def start(*extra: Step) -> RunResult:
        return _two_checks(store, run_id, account_ok, lambda: True, *extra)

    with pytest.raises(Fenced):
        start()
    release.set()

    if third:
        assert others[0].result().status == "done"
    statuses = poller.stop()
    assert seen == ["done", "done"]
    assert during == {None: [], "replay": ["done"], "longer": ["running"]}[third]
    assert set(statuses) <= {"done", "running"} and statuses[-1] == "done"
    assert "running" not in statuses or third == "longer"
    assert _rows(store, run_id, "failed") == []
    # The second start's passes stand, so nothing reads the account system again.
    assert _pass_stored(store, run_id, "account_ok") and _pass_stored(store, run_id, "ticket_ok")
    assert start(*extra).status == "done"
    assert reads == ["account", "account"]


def test_a_stalled_check_worker_does_not_record_done_while_a_check_has_no_stored_pass(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "stale-done")
    reads: list[str] = []
    refused: list[type[BaseException]] = []

    def account_ok() -> bool:
        reads.append("account")
        # The first read fails; the second worker's read passes.
        return reads.count("account") > 1

    def ticket_ok() -> bool:
        reads.append("ticket")
        if reads.count("ticket") > 1:
            # The ticket system is down by the time the next start reads it again.
            return False
        # The first worker looks dead here: a second start finds its ticket claim still live.
        try:
            start()
        except LeaseHeld as exc:
            refused.append(type(exc))
        return True

    def start() -> RunResult:
        return _two_checks(store, run_id, account_ok, ticket_ok)

    statuses = [start().status, run_status(store, run_id).status]
    statuses += [start().status, run_status(store, run_id).status]

    assert refused == [LeaseHeld]
    # The stalled worker must not record done while the ticket check has no stored pass.
    assert statuses == ["failed"] * 4
    assert not _pass_stored(store, run_id, "ticket_ok")
    assert reads.count("ticket") == 2


def test_an_error_after_another_worker_finished_the_run_leaves_it_done(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "stale-error")
    asked: list[str] = []
    seen: list[str] = []

    def manager_known() -> bool:
        asked.append("manager")
        if len(asked) > 1:
            return True
        # The first worker looks dead; a second start finishes the run, then the first raises.
        seen.append(start().status)
        raise LookupError("no manager for h-1")

    def start() -> RunResult:
        notify = Step("notify", tool="notify", system="tickets", when=manager_known)
        return _onboard(store, run_id, (OPEN, notify))

    with pytest.raises(Fenced) as fenced:
        start()

    assert isinstance(fenced.value.__cause__, LookupError)
    assert seen == ["done"]
    assert run_status(store, run_id).status == "done"
    assert not _pass_stored(store, run_id, "failed")
