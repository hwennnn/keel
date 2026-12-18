"""A check step: the run is done only when code reading the real system agrees."""

from keel import Step, Tool, render_report, run, run_report

STORE = "check.sqlite"
messages: list[str] = []  # stands in for a chat system


# region check
def notify() -> str:
    messages.append("wrong-person")  # a bug: the manager is never messaged
    return "sent"


def verify() -> list[str]:
    if "manager" not in messages:
        return ["the manager was not messaged"]
    return []


def onboard():
    return run(
        name="onboard",
        goal="Onboard Sam",
        steps=(
            Step("notify", tool="notify", system="chat"),
            Step("summary"),  # the model says it is done; that does not count
            Step("verify", tool="verify", system="chat", access="read", check=True),
        ),
        tools=(
            Tool("notify", notify),
            Tool("verify", verify),
        ),
        store=STORE,
        model=lambda step: "Onboarding is complete.",
        run_id="onboard-1",
        tool_allow={"chat"},
    )


first = onboard()
print(f"{first.status}: {first.reason}")
# endregion

print("::part report-failed")
# region report-failed
print(render_report(run_report(STORE, "onboard-1")))
# endregion

print("::end")
# region fix
messages.append("manager")  # someone fixes it in the real system
result = onboard()  # earlier steps replay; only the check runs again
print("replayed:", result.replayed, "verify:", result.outputs["verify"])
# endregion

print("::part report")
# region report
print(render_report(run_report(STORE, "onboard-1")))
# endregion
