"""Test a three-day approval wait in milliseconds by moving the clock."""

from datetime import UTC, datetime

from keel import App, Step, approve
from keel.testing import fake_clock

# region clock
access = App(
    name="access",
    goal="Grant repo access",
    steps=(Step("manager_ok", approval=True, timeout=3 * 86400), Step("grant")),
    model=lambda step: "granted",
    store="fake_clock.sqlite",
)


def test_an_unanswered_request_expires_after_three_days():
    with fake_clock(datetime(2027, 3, 1, 9, tzinfo=UTC)) as clock:
        asked = access.run("req-1")
        assert asked.status == "waiting"
        assert asked.waiting_on.deadline.date().isoformat() == "2027-03-04"

        clock.advance(days=2, hours=23)
        assert access.run("req-1").status == "waiting"  # one hour left

        clock.advance(hours=2)
        assert access.run("req-1").status == "failed"  # nobody answered


def test_an_answer_on_day_two_is_in_time():
    with fake_clock() as clock:
        asked = access.run("req-2").waiting_on
        clock.advance(days=2)
        approve(
            "fake_clock.sqlite",
            "req-2",
            "manager_ok",
            by="dana",
            request=asked.request,
        )
        assert access.run("req-2").status == "done"


# endregion

test_an_unanswered_request_expires_after_three_days()
test_an_answer_on_day_two_is_in_time()
print("2 passed")
