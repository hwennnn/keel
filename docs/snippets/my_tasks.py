"""The tasks ``http_api.py`` serves with ``keel serve --app my_tasks:TASKS``."""

from keel import Step, run


def greet(call):
    return run(
        name="greet",
        goal=call.input.get("goal", "Say hello"),
        steps=(Step("answer"),),
        store=call.store,
        model=lambda step: f"Hello: {step.goal}",
        run_id=call.run_id,
        input=call.input,
        spend_cap=call.spend_cap,
        account_cap=call.account_cap,
        schema=call.schema,
        call_cost=0.01,
        lease_seconds=call.lease_seconds,
    )


TASKS = {"greet": greet}


# waits for a person: the HTTP page reads its request and approves it
def review(call):
    return run(
        name="review",
        goal="Send the welcome note",
        steps=(Step("send_ok", approval=True),),
        store=call.store,
        run_id=call.run_id,
        spend_cap=call.spend_cap,
        schema=call.schema,
        lease_seconds=call.lease_seconds,
    )


TASKS["review"] = review
