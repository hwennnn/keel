"""One App onboards every hire: the hire id is the run's input."""

from keel import App, Step, Tool, signal

HIRES = {"h-1": "Sam Lee", "h-2": "Ada Obi"}


def read_hire(input: dict) -> dict:
    return {"name": HIRES[input["hire_id"]]}


def open_ticket(prior: dict, input: dict) -> dict:
    return {
        "title": f"Laptop for {prior['read_hire']['name']} ({input['hire_id']})"
    }


app = App(
    name="onboard",
    goal="Onboard the new hire",
    steps=(
        Step("read_hire", tool="read_hire", system="hr", access="read"),
        Step("laptop_shipped", wait=True),
        Step("open_ticket", tool="open_ticket", system="tickets"),
    ),
    tools=(Tool("read_hire", read_hire), Tool("open_ticket", open_ticket)),
    store="onboard.sqlite",
    tool_allow={"hr:read", "tickets"},
)

for hire_id in HIRES:
    print(app.run(f"onboard-{hire_id}", input={"hire_id": hire_id}).status)

# Days later another process continues a run. It passes the run id only.
signal("onboard.sqlite", "onboard-h-2", "laptop_shipped", {})
print(app.run("onboard-h-2").outputs["open_ticket"])
