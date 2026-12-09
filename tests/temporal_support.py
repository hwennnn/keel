"""Helpers the Temporal tests share: a scripted model, an app, and reads of a workflow."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

from temporalio.client import WorkflowFailureError, WorkflowHandle

from keel import App, Step, run_status


class Model:
    """A scripted model that counts its calls."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, step) -> str:
        self.calls += 1
        return f"Draft: {step.goal}"


def make_app(store: Path, steps: tuple[Step, ...], *, tools=(), model=None, **more) -> App:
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
