"""Your first agent: steps that build on each other, an approval and a restart."""

# region agent
from keel import Step, StepInput, Tool, run, run_status

STORE = "my-agent.sqlite"


def lookup_contact(name: str) -> dict:
    return {"name": name, "email": f"{name.lower()}@oakline.example"}


def write(step: StepInput) -> str:
    """Stand in for a provider: answer from the goal, prompt and earlier outputs."""

    if step.step == "outline":
        return "the demo on Tuesday and a call on Friday"
    name, outline = step.prior["lookup"]["name"], step.prior["outline"]["text"]
    return f"Hi {name}, a note about {outline}."


def send_note(prior: dict) -> str:
    with open("sent.txt", "a", encoding="utf-8") as out:
        out.write(f"{prior['lookup']['email']}: {prior['draft']['text']}\n")
    return "sent"


result = run(
    name="note",
    goal="Follow up with Dana",
    steps=(
        Step(
            "lookup",
            tool="lookup_contact",
            args={"name": "Dana"},
            system="directory",
        ),
        Step("outline", prompt="List what the note covers."),
        Step("draft", prompt="Write the note from the outline."),
        Step("send_ok", approval=True),
        Step("send", tool="send_note", system="notes"),
    ),
    tools=(
        Tool("lookup_contact", lookup_contact),
        Tool("send_note", send_note),
    ),
    store=STORE,
    model=write,
    run_id="note-1",
    spend_cap=0.50,
    call_cost=0.01,
    tool_allow={"directory", "notes"},
)
# endregion

# region report
print("status:", result.status)
if result.waiting_on is not None:
    print("waiting on:", result.waiting_on.step)
    # keel runs show prints the approve command
    print(f"decide with: keel runs show note-1 --store {STORE}")
print("draft:", result.outputs["draft"]["text"])
print("replayed:", ", ".join(result.replayed) or "nothing")
status = run_status(STORE, "note-1")
print(
    f"settled={status.settled} released={status.released}"
    f" charged=${status.charged_usd:.2f}"
)
if result.status == "done":
    print(open("sent.txt", encoding="utf-8").read(), end="")
# endregion
