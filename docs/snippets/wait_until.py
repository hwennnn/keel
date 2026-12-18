"""A wait whose deadline is a date from the run's input, not a number of seconds."""

from datetime import datetime

from keel import Step, run

STORE = "wait_until.sqlite"


# region until
def start_date(input) -> datetime:
    # An aware datetime: the input carries its UTC offset.
    return datetime.fromisoformat(input["start"])


def onboard(run_id: str, start: str):
    return run(
        name="onboard",
        goal="Welcome the hire on day one",
        steps=(
            Step("prepare"),
            Step("start_day", wait=True, until=start_date, on_timeout="continue"),
            Step("welcome"),
        ),
        store=STORE,
        model=lambda step: f"Done: {step.step}",
        run_id=run_id,
        input={"start": start},
    )


sam = onboard("sam", "2099-01-05T09:00:00+00:00")
print(sam.status, "until", sam.waiting_on.deadline.isoformat())

# A restart reads the stored deadline. It does not ask start_date again.
again = onboard("sam", "2099-01-05T09:00:00+00:00")
print(again.status, "until", again.waiting_on.deadline.isoformat())

# A start date already past: the timer passes on the first start.
kim = onboard("kim", "2020-01-06T09:00:00+00:00")
print(kim.status, kim.outputs["start_day"])
# endregion
