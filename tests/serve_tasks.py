"""Tasks the serve tests sleep, raise, meter, count, or gate with.

In process: ``Service(..., tasks=all_tasks())``. In a subprocess:
``keel serve --app tests.serve_tasks:TASKS`` from the repo root.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

from examples.serve_tasks import PRICE, demo_models, demo_tasks

from keel.api import Step
from keel.llm.fake import FakeLLM, ScriptedTurn
from keel.runtime.run import run
from keel.serve.app import Call, Service, TaskFn


def _sleep_seconds(payload: dict[str, Any], default: float) -> float:
    raw = payload.get("sleep")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and 0 < float(raw) <= 5:
        return float(raw)
    return default


def _note(call: Call, goal: str, model: Any, steps: tuple[Step, ...] = (Step("answer"),)) -> Any:
    return run(
        name="note",
        goal=goal,
        steps=steps,
        store=call.store,
        model=model,
        run_id=call.run_id,
        spend_cap=call.spend_cap,
        account_cap=call.account_cap,
        schema=call.schema,
        call_cost=0.01,
        lease_seconds=call.lease_seconds,
    )


def slow_task() -> TaskFn:
    """A two-step note whose model sleeps ``input.sleep`` seconds (default 3)."""

    def execute(call: Call) -> Any:
        seconds = _sleep_seconds(call.input, 3.0)
        lease = call.lease_seconds

        def model(text: str) -> str:
            time.sleep(seconds)
            return f"Noted: {text} lease={lease:g}"

        return _note(call, "slow", model, (Step("answer"), Step("next")))

    return execute


def boom_task() -> TaskFn:
    def execute(call: Call) -> Any:
        del call
        raise RuntimeError("test task failed")

    return execute


class SleepingLLM(FakeLLM):
    """A scripted model whose ``complete`` waits, so the reservation stays live.

    With ``gate`` it waits until that file exists (30 s cap) instead of ``seconds``.
    """

    def __init__(self, seconds: float, gate: str | None = None) -> None:
        super().__init__([ScriptedTurn(content="Noted: metered")], call_cost=PRICE)
        self._seconds = seconds
        self._gate = gate

    async def complete(self, request: Any) -> Any:
        if self._gate is None:
            await asyncio.sleep(self._seconds)
        else:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and not Path(self._gate).is_file():
                await asyncio.sleep(0.02)
        return await super().complete(request)


def meter_task() -> TaskFn:
    """A metered note whose model sleeps ``input.sleep`` seconds, or waits for ``input.gate``."""

    def execute(call: Call) -> Any:
        raw = call.input.get("gate")
        gate = raw if isinstance(raw, str) and raw else None
        return _note(call, "meter", SleepingLLM(_sleep_seconds(call.input, 1.0), gate))

    return execute


_PEAK_LOCK = threading.Lock()
PEAK = {"current": 0, "max": 0}


def peak_task() -> TaskFn:
    """Count copies running at once; ``input.peak_path`` gets the maximum."""

    def execute(call: Call) -> Any:
        with _PEAK_LOCK:
            PEAK["current"] += 1
            PEAK["max"] = max(PEAK["max"], PEAK["current"])
        try:

            def model(text: str) -> str:
                del text
                time.sleep(_sleep_seconds(call.input, 0.5))
                return f"peak={PEAK['max']}"

            return _note(call, "peak", model)
        finally:
            with _PEAK_LOCK:
                PEAK["current"] -= 1
                raw = call.input.get("peak_path")
                if isinstance(raw, str) and raw:
                    Path(raw).write_text(str(PEAK["max"]), encoding="utf-8")

    return execute


def gate_task() -> TaskFn:
    """Block before the first step until the file ``input.gate`` exists (30 s cap)."""

    def execute(call: Call) -> Any:
        raw = call.input.get("gate")
        if isinstance(raw, str) and raw:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and not Path(raw).is_file():
                time.sleep(0.02)
        return _note(call, "gate", FakeLLM([ScriptedTurn(content="Noted: gate")]))

    return execute


def all_tasks() -> dict[str, TaskFn]:
    """The demo tasks plus every test task, with fresh models."""

    tasks = demo_tasks()
    tasks.update(
        slow=slow_task(),
        boom=boom_task(),
        meter=meter_task(),
        peak=peak_task(),
        gate=gate_task(),
    )
    return tasks


TASKS = all_tasks()


class DemoService(Service):
    """A ``Service`` serving the demo tasks unless given ``tasks``.

    ``models`` holds the demo tasks' ``FakeLLM``s, so a test can count the requests each saw.
    """

    def __init__(self, store: str, *, tasks: dict[str, TaskFn] | None = None, **kwargs: Any):
        self.models = demo_models()
        super().__init__(store, tasks=demo_tasks(self.models) if tasks is None else tasks, **kwargs)
