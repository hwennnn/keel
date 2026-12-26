"""Helpers the Temporal tests share: a scripted model, an app, and reads of a workflow."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from pathlib import Path

from temporalio.client import WorkflowFailureError, WorkflowHandle
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment

from keel import App, Step, Tool, run_status
from keel.temporal import worker
from keel.temporal.worker import Activities
from keel.temporal.workflow import RunRequest


class Model:
    """A scripted model that counts its calls."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, step) -> str:
        self.calls += 1
        return f"Draft: {step.goal}"


def make_app(store: str | Path, steps: tuple[Step, ...], *, tools=(), model=None, **more) -> App:
    return App(
        name="greet",
        goal="Greet Ana",
        steps=steps,
        tools=tools,
        store=str(store),
        model=model or Model(),
        call_cost=0.01,
        tool_allow=frozenset({"crm"}),
        **more,
    )


def queue() -> str:
    return f"q-{uuid.uuid4().hex[:8]}"


async def parked(handle: WorkflowHandle, store: Path, on: str = "") -> None:
    """Wait until the run is stored as waiting (on the wait ``on``, when given)."""

    for _ in range(400):
        if Path(store).exists():
            status = run_status(str(store), handle.id)
            if status.waiting and on in ("", status.wait_name):
                return
        await asyncio.sleep(0.05)
    raise AssertionError("the run never parked on its wait")


async def until(condition, *, seconds: float = 20.0, what: str = "the condition") -> None:
    """Poll ``condition`` (a plain function) until it is true."""

    for _ in range(int(seconds / 0.05)):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"{what} did not happen within {seconds:g} s")


async def outcome_of(handle: WorkflowHandle) -> str:
    """The workflow's result status, or the type of the error it failed with."""

    try:
        return str((await handle.result()).status)
    except WorkflowFailureError as failed:
        return str(getattr(failed.cause, "type", None) or type(failed.cause).__name__)


async def attempts_of(handle: WorkflowHandle, activity: str = "keel.attempt") -> int:
    """How many times Temporal started ``activity`` for this workflow, retries included."""

    history = await handle.fetch_history()
    by_id = {event.event_id: event for event in history.events}
    total = 0
    for event in history.events:
        if event.HasField("activity_task_completed_event_attributes"):
            done = event.activity_task_completed_event_attributes
        elif event.HasField("activity_task_failed_event_attributes"):
            done = event.activity_task_failed_event_attributes
        else:
            continue
        scheduled = by_id[done.scheduled_event_id].activity_task_scheduled_event_attributes
        if scheduled.activity_type.name != activity:
            continue
        total += by_id[done.started_event_id].activity_task_started_event_attributes.attempt
    return total


def attempt_in_a_process(store: str, run_id: str, folder: str, look_hangs: bool) -> None:
    """One Temporal attempt of ``run_id`` in a process of its own, for a test that stops it.

    Its model writes ``entered`` and waits for ``go``. Its tool writes ``sent``. How the attempt
    ended goes to ``outcome``. With ``look_hangs`` the lease watch never gets an answer.
    """

    at = Path(folder)

    def reply(step: Step) -> str:
        (at / "entered").write_text("1")
        deadline = time.monotonic() + 60
        while not (at / "go").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        return "from the first worker"

    worker.HEARTBEAT_EVERY = 0.1
    if look_hangs:
        worker._held_now = lambda app, run_id: time.sleep(3600) or True
    app = taken_app(store, reply, lambda: (at / "sent").write_text("1"))
    attempt = Activities({"greet": app}).attempt
    try:
        outcome = asyncio.run(ActivityEnvironment().run(attempt, RunRequest("greet", run_id)))
        said = str(outcome.status)
    except ApplicationError as failed:
        said = str(failed.type)
    # Renamed into place, so whoever sees the file sees all of it.
    (at / "said").write_text(said)
    (at / "said").rename(at / "outcome")
    # A look that hangs would hold the exit of the process.
    os._exit(0)


def taken_app(store: str, reply, send) -> App:
    steps = (Step("draft"), Step("send", tool="send", system="crm"))
    tool = Tool("send", lambda: {"sent": bool(send())})
    return make_app(store, steps, tools=(tool,), model=reply, lease_seconds=1)
