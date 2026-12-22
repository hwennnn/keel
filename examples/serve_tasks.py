"""Two offline tasks to serve over HTTP: a one-step note and a calendar digest.

From the repo root::

    keel serve --store serve.sqlite --app examples.serve_tasks:TASKS

``TASKS`` maps a task name to a function that takes a ``Call`` (the request's input,
store, run id and caps) and returns what ``run`` returns. Each task passes
``call.input`` on as the run's input, so it is stored with the run. Both tasks
answer from a ``FakeLLM``, so no provider key is read; pass a real client to
``note_task`` or ``calendar_task`` instead.
"""

from __future__ import annotations

from typing import Any

from keel import FakeLLM, RunResult, ScriptedTurn, Step, Tool, run
from keel.runtime.tasks import Call, TaskFn

# What each FakeLLM call costs: more than the step reservation, to test the caps.
PRICE = 0.08


def _text(value: object, default: str) -> str:
    if not isinstance(value, str) or not value.strip():
        return default
    return value.strip()[:500]


def note_task(model: Any) -> TaskFn:
    """One model step that writes a note about ``input.goal``."""

    def execute(call: Call) -> RunResult:
        return run(
            name="note",
            goal=_text(call.input.get("goal"), "Write a one-line note"),
            steps=(Step("answer"),),
            store=call.store,
            model=model,
            run_id=call.run_id,
            input=call.input,
            spend_cap=call.spend_cap,
            account_cap=call.account_cap,
            schema=call.schema,
            call_cost=0.01,
            lease_seconds=call.lease_seconds,
        )

    return execute


def calendar_task(model: Any) -> TaskFn:
    """Load ``input.titles`` (default ``Standup``) in a tool step, then sum up."""

    def execute(call: Call) -> RunResult:
        def load(input: dict) -> str:
            return _text(input.get("titles"), "Standup")

        return run(
            name="calendar-digest",
            goal="Summarise the calendar",
            steps=(Step("load", tool="load", system="calendar"), Step("summarise")),
            tools=(Tool("load", load),),
            store=call.store,
            model=model,
            run_id=call.run_id,
            spend_cap=call.spend_cap,
            account_cap=call.account_cap,
            schema=call.schema,
            call_cost=0.01,
            lease_seconds=call.lease_seconds,
            tool_allow=frozenset({"calendar"}),
            input=call.input,
        )

    return execute


def demo_models() -> dict[str, FakeLLM]:
    """A fresh scripted model per task; each records the requests it was sent."""

    return {
        "note": FakeLLM(
            [ScriptedTurn(content="Noted: Write a one-line note")], call_cost=PRICE
        ),
        "calendar": FakeLLM(
            [ScriptedTurn(content="Digest: Standup")], call_cost=PRICE
        ),
    }


def demo_tasks(models: dict[str, Any] | None = None) -> dict[str, TaskFn]:
    """The note and calendar tasks, answered by ``models`` or ``demo_models()``."""

    chosen = demo_models() if models is None else models
    return {
        "note": note_task(chosen["note"]),
        "calendar": calendar_task(chosen["calendar"]),
    }


TASKS = demo_tasks()
