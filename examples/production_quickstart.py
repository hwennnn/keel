"""Run a plug-in task on Temporal: a read, an approval, then a model step.

``TASKS`` is the table a worker serves:

    keel temporal worker --app examples.production_quickstart:TASKS

``python -m examples.production_quickstart`` runs the same task offline on
Temporal's time-skipping test server (downloaded on first use), approves
it, and prints the result and the spend.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

from keel import App, Step, Tool, pending_approvals, run_status
from keel.temporal import Decision, RunWorkflow, build_worker, start_task


# region tasks
def lookup() -> dict:
    return {"name": "Ana", "company": "Oakline"}


def tasks(store: str) -> dict[str, App]:
    """The worker's table: task name to ``App``, all on one store."""

    follow_up = App(
        name="follow_up",
        goal="Write a one-line follow-up to Ana at Oakline",
        steps=(
            Step("contact", tool="lookup", system="crm", access="read"),
            Step("review", approval=True),
            Step("draft"),
        ),
        spend_cap=0.10,
        tools=(Tool("lookup", lookup),),
        store=store,
        model=lambda step: f"Draft: {step.goal}",
        call_cost=0.01,
        tool_allow=frozenset({"crm:read"}),
    )
    return {"follow_up": follow_up}


TASKS = tasks("prod.sqlite")
# endregion


# region offline
async def run_offline(store: str) -> dict:
    """Start ``email-ana``, approve it once it parks, and return its outputs.

    The workflow's result has the run's status and step names. The outputs stay in
    the store: starting the finished run again replays it, bills nothing, and
    returns them.
    """

    from temporalio.testing import WorkflowEnvironment

    table = tasks(store)
    async with await WorkflowEnvironment.start_time_skipping() as env:
        async with build_worker(env.client, table):
            handle = await start_task(env.client, "follow_up", "email-ana")
            while not (
                Path(store).exists() and run_status(store, "email-ana").waiting
            ):
                await asyncio.sleep(0.05)
            # the request and its id
            (asked,) = pending_approvals(store, "email-ana")
            decision = Decision("review", by="sam", request=asked["request"])
            await handle.signal(RunWorkflow.approve, decision)
            outcome = await handle.result()
    assert outcome.status == "done"
    return dict(table["follow_up"].run("email-ana").outputs)


# endregion


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        store = str(Path(tmp) / "prod.sqlite")
        outputs = asyncio.run(run_offline(store))
        status = run_status(store, "email-ana")
    print(f"contact:  {outputs['contact']}")
    print(f"approved: by {outputs['review']['by']}")
    print(f"draft:    {outputs['draft']['text']}")
    print(f"status:   {status.status}, settled ${status.settled_usd:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
