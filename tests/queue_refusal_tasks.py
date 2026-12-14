"""Tasks for a queue start that the run refuses, or that stops partway.

In a subprocess: ``keel serve --queue --app tests.queue_refusal_tasks:TASKS``. ``onboard`` takes
``KEEL_TEST_STEPS`` naming the steps (``open_ticket,sign_off`` unless set) and
``KEEL_TEST_TICKETS`` the file each ticket write appends a line to. ``capped`` runs two model
steps at $0.60 each under a $1.00 spend cap, so its second step stops at the cap.
"""

from __future__ import annotations

import os

from keel import Step, Tool, run
from keel.serve.app import Call


def _open(input: dict[str, object]) -> dict[str, str]:
    with open(os.environ["KEEL_TEST_TICKETS"], "a", encoding="utf-8") as tickets:
        tickets.write("ticket\n")
    return {"ticket": "T-1"}


def onboard(call: Call):
    """Open a ticket, then wait for a sign-off, under the step names the deploy uses."""

    first, wait = os.environ.get("KEEL_TEST_STEPS", "open_ticket,sign_off").split(",")
    return run(
        name="onboard",
        goal="Onboard the new hire",
        steps=(Step(first, tool="open", system="tickets"), Step(wait, wait=True)),
        tools=(Tool("open", _open),),
        store=call.store,
        run_id=call.run_id,
        input=call.input,
        tool_allow={"tickets"},
        schema=call.schema,
    )


def capped(call: Call):
    return run(
        name="capped",
        goal="Draft twice",
        steps=(Step("one", prompt="a"), Step("two", prompt="b")),
        model=lambda step: "ok",
        call_cost=0.6,
        spend_cap=1.0,
        store=call.store,
        run_id=call.run_id,
        input=call.input,
        schema=call.schema,
    )


TASKS = {"onboard": onboard, "capped": capped}
