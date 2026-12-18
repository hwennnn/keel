"""When you need App: build a task once, then run it by run id."""

# region app
from keel import App, Step, Tool, current_step_key, run_status


def lookup(q: str) -> str:
    return f"{current_step_key()} {q}"


app = App(
    name="note",
    goal="Write a one-line note",
    steps=(
        Step("lookup", tool="lookup", args={"q": "note"}, system="notes"),
        Step("answer"),
    ),
    spend_cap=0.50,
    tools=(Tool("lookup", lookup),),
    store="plugin-note.sqlite",
    model=lambda step: f"Noted: {step.prior['lookup']['value']}",
    call_cost=0.01,
    tool_allow={"notes"},
)
# endregion

# region run
first = app.run("note-1")
again = app.run("note-1")
status = run_status("plugin-note.sqlite", "note-1", spend_cap=0.50)
print(first.status, "lookup:", first.outputs["lookup"]["value"])
print("second run replayed:", again.replayed)
print(f"settled={status.settled} charged=${status.charged_usd:.2f}")
print(first.outputs["answer"]["text"])
# endregion
