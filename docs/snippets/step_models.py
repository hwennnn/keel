"""Give one model step its own model: triage on a small model, reply on the run's."""

from keel import Step, StepInput, run, run_report

STORE = "models.sqlite"


def small(step: StepInput) -> str:
    return "billing"


def large(step: StepInput) -> str:
    return f"A reply about {step.prior['triage']['text']}."


# region models
result = run(
    name="support",
    goal="Answer the ticket",
    steps=(
        Step("triage", prompt="Name the topic in one word.", model="small"),
        Step("reply", prompt="Write the reply."),
    ),
    models={"small": small, "large": large},
    model="large",
    store=STORE,
    run_id="ticket-1",
    spend_cap=0.05,
    call_cost=0.01,
)
print(result.outputs["reply"]["text"], f"charged ${result.charged_usd:.2f}")
for step in run_report(STORE, "ticket-1")["steps"]:
    print(step["name"], "asked", step["model"])
# endregion
