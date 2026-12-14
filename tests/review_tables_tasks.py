"""One task for the ``--schema`` serve tests.

In a subprocess: ``keel serve --app tests.review_tables_tasks:TASKS`` from the repo root.
"""

from __future__ import annotations

from keel import Step, Tool, run
from keel.serve.app import Call


def onboard(call: Call):
    """Open a ticket, then wait for a manager's sign-off, in the tables the service names."""

    return run(
        name="onboard",
        goal="Onboard the new hire",
        steps=(
            Step("open_ticket", tool="open", system="tickets"),
            Step("sign_off", approval=True),
        ),
        tools=(Tool("open", lambda input: {"ticket": f"T-{input['hire']}"}),),
        store=call.store,
        run_id=call.run_id,
        input=call.input,
        tool_allow={"tickets"},
        schema=call.schema,
    )


TASKS = {"onboard": onboard}
