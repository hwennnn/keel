"""A wait that holds a run for days, a signal that wakes it, and a timer."""

from keel import Step, due_waits, run, signal

STORE = "waits.sqlite"


# region wait
def onboard():
    return run(
        name="onboard",
        goal="Onboard Sam",
        steps=(
            Step("order_laptop"),
            Step("laptop_shipped", wait=True, timeout=14 * 86400),
            Step("welcome"),
        ),
        store=STORE,
        model=lambda step: f"Done: {step.goal}",
        run_id="sam",
    )


first = onboard()
print(first.status, "on", first.waiting_on.step)  # the process can exit here

signal(STORE, "sam", "laptop_shipped", {"tracking": "1Z999"})
print("due:", due_waits(STORE))

result = onboard()  # finished steps replay; the wait returns the payload
print("replayed:", result.replayed)
print("wait output:", result.outputs["laptop_shipped"])
# endregion

# region timer
timer = run(
    name="reminder",
    goal="Nudge the manager",
    steps=(
        Step("cool_off", wait=True, timeout=0, on_timeout="continue"),
        Step("nudge"),
    ),
    store=STORE,
    model=lambda step: f"Sent: {step.goal}",
    run_id="nudge-1",
)
print("timer output:", timer.outputs["cool_off"])
# endregion
