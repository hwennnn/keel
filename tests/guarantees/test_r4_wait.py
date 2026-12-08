"""R4: a run waits days for the laptop without holding a worker.

The clock moves forward to stand in for days; a signal or the deadline ends the wait.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from tests.fake_systems import FakeChat, FakeTickets

from keel import App, SignalConflict, Step, Tool, due_waits, run, run_status, signal
from keel.ops.actions import cancel_run
from keel.ops.cli import main as runs_main
from keel.runtime import waits

_DAY = 86400.0
_RUN = "onboard-1"
_PLAIN = Step("laptop_shipped", wait=True)


@pytest.fixture
def days(clock):
    def advance(count: float) -> datetime:
        return clock.advance(count * _DAY)

    return advance


def _onboard(store: str, tickets: FakeTickets, chat: FakeChat, *, wait: Step):
    def open_ticket() -> dict:
        return tickets.create("Laptop for Sam Lee")

    def tell_manager(prior: dict) -> dict:
        shipped = prior[wait.name]
        text = "Laptop is late" if shipped.get("timed_out") else f"Shipped {shipped['tracking']}"
        return chat.send("m-9", text)

    return run(
        name="onboard",
        goal="Onboard the new hire",
        steps=(
            Step("open_ticket", tool="open_ticket", system="tickets"),
            wait,
            Step("tell_manager", tool="tell_manager", system="chat"),
        ),
        tools=(Tool("open_ticket", open_ticket), Tool("tell_manager", tell_manager)),
        store=store,
        model=lambda step: step.goal,
        run_id="onboard-1",
        tool_allow={"tickets", "chat"},
    )


def _systems(tmp_path: Path) -> tuple[FakeTickets, FakeChat]:
    return FakeTickets(tmp_path / "tickets.json"), FakeChat(tmp_path / "chat.json")


def test_the_run_parks_for_days_and_resumes_on_the_shipping_signal(tmp_path: Path, days) -> None:
    store = str(tmp_path / "run.sqlite")
    tickets, chat = _systems(tmp_path)
    shipped = Step("laptop_shipped", wait=True, timeout=14 * _DAY)

    parked = _onboard(store, tickets, chat, wait=shipped)
    assert parked.status == "waiting"
    assert parked.waiting_on.step == "laptop_shipped"
    status = run_status(store, "onboard-1")
    assert status.status == "waiting"
    assert status.wait_name == "laptop_shipped"
    assert len(tickets.tickets()) == 1
    assert chat.messages() == []
    assert due_waits(store) == []

    # Three days pass. A start with no signal parks again and opens nothing.
    days(3)
    assert _onboard(store, tickets, chat, wait=shipped).status == "waiting"
    assert len(tickets.tickets()) == 1

    signal(store, "onboard-1", "laptop_shipped", {"tracking": "1Z999"})
    assert due_waits(store) == ["onboard-1"]

    result = _onboard(store, tickets, chat, wait=shipped)
    assert result.outputs["laptop_shipped"] == {"tracking": "1Z999"}
    assert len(tickets.tickets()) == 1
    assert chat.messages() == [{"to": "m-9", "text": "Shipped 1Z999"}]
    assert due_waits(store) == []
    assert run_status(store, "onboard-1").status == "done"

    # A later start replays every step and sends nothing new.
    again = _onboard(store, tickets, chat, wait=shipped)
    assert set(again.replayed) == {"open_ticket", "laptop_shipped", "tell_manager"}
    assert len(chat.messages()) == 1


def test_a_wait_past_its_deadline_stops_the_run(tmp_path: Path, days) -> None:
    store = str(tmp_path / "late.sqlite")
    tickets, chat = _systems(tmp_path)
    shipped = Step("laptop_shipped", wait=True, timeout=14 * _DAY)
    assert _onboard(store, tickets, chat, wait=shipped).status == "waiting"

    later = days(15)
    assert due_waits(store, now=later) == ["onboard-1"]
    assert _onboard(store, tickets, chat, wait=shipped).status == "failed"
    assert run_status(store, "onboard-1").status == "failed"
    assert chat.messages() == []

    # The timeout is stored. A late signal is refused, and a restart still stops.
    with pytest.raises(SignalConflict):
        signal(store, "onboard-1", "laptop_shipped", {"tracking": "late"}, occurrence=0)
    with pytest.raises(SignalConflict, match="timed out at"):
        signal(store, "onboard-1", "laptop_shipped", {"tracking": "late"})
    assert _onboard(store, tickets, chat, wait=shipped).status == "failed"
    assert len(tickets.tickets()) == 1


def test_a_timer_that_continues_moves_on_and_the_run_is_not_failed(tmp_path: Path, days) -> None:
    store = str(tmp_path / "timer.sqlite")
    tickets, chat = _systems(tmp_path)
    shipped = Step("laptop_shipped", wait=True, timeout=14 * _DAY, on_timeout="continue")
    assert _onboard(store, tickets, chat, wait=shipped).status == "waiting"

    days(15)
    result = _onboard(store, tickets, chat, wait=shipped)
    assert result.outputs["laptop_shipped"] == {"timed_out": True}
    assert chat.messages() == [{"to": "m-9", "text": "Laptop is late"}]
    assert run_status(store, "onboard-1").status == "done"


def test_a_cancel_while_waiting_stops_the_run(tmp_path: Path) -> None:
    store = str(tmp_path / "cancel.sqlite")
    tickets, chat = _systems(tmp_path)
    assert _onboard(store, tickets, chat, wait=_PLAIN).status == "waiting"
    cancel_run(store, "onboard-1", by="ops", note="hire withdrew")
    result = _onboard(store, tickets, chat, wait=_PLAIN)
    assert result.status == "cancelled"
    assert chat.messages() == []
    assert run_status(store, "onboard-1").status == "cancelled"


def test_runs_due_prints_the_parked_run_once_its_signal_is_in(tmp_path: Path, capsys) -> None:
    store = str(tmp_path / "cli.sqlite")
    tickets, chat = _systems(tmp_path)
    assert _onboard(store, tickets, chat, wait=_PLAIN).status == "waiting"
    assert runs_main(["due", "--store", store]) == 0
    assert capsys.readouterr().out == ""
    signal(store, "onboard-1", "laptop_shipped", {"tracking": "1Z"})
    assert runs_main(["due", "--store", store]) == 0
    assert capsys.readouterr().out == "onboard-1\n"
    assert runs_main(["due", "--store", str(tmp_path / "missing.sqlite")]) == 1


@pytest.mark.parametrize(
    ("step", "message"),
    [
        (Step("w", tool="t", system="x", wait=True), "must not name a tool"),
        (Step("w", timeout=5), "not a wait step"),
        (Step("w", wait=True, on_timeout="skip", timeout=5), "'stop' or 'continue'"),
        (Step("w", wait=True, timeout=-1), "seconds, zero or more"),
        (Step("w", wait=True, on_timeout="continue"), "needs one"),
    ],
)
def test_a_wait_step_that_cannot_be_kept_is_refused(step: Step, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        App(name="t", goal="g", steps=(step,), tools=(Tool("t", lambda: "ok"),), store="x.db")


def test_a_cancelled_parked_run_is_not_listed_as_due(tmp_path: Path, days) -> None:
    store = str(tmp_path / "cancel-due.sqlite")
    tickets, chat = _systems(tmp_path)
    shipped = Step("laptop_shipped", wait=True, timeout=1 * _DAY)
    assert _onboard(store, tickets, chat, wait=shipped).status == "waiting"
    cancel_run(store, "onboard-1", by="ops", note="hire withdrew")
    assert _onboard(store, tickets, chat, wait=shipped).status == "cancelled"
    later = days(3)
    assert due_waits(store, now=later) == []
    signal_store = str(tmp_path / "cancel-signal.sqlite")
    assert _onboard(signal_store, tickets, chat, wait=_PLAIN).status == "waiting"
    signal(signal_store, "onboard-1", "laptop_shipped", {"tracking": "1Z"})
    cancel_run(signal_store, "onboard-1", by="ops", note="hire withdrew")
    assert due_waits(signal_store) == []


@pytest.mark.parametrize("timeout", [float("inf"), float("nan"), 1e12])
def test_a_wait_timeout_past_the_calendar_is_refused(timeout: float) -> None:
    with pytest.raises(ValueError, match="seconds, zero or more"):
        App(
            name="t",
            goal="g",
            steps=(Step("w", wait=True, timeout=timeout),),
            tools=(),
            store="x.db",
        )


def _timer(store: str, on_timeout: str):
    return run(
        name="timer",
        goal="g",
        steps=(Step("tick", wait=True, timeout=0, on_timeout=on_timeout),),
        store=store,
        model=lambda step: step.goal,
        run_id=_RUN,
    )


def test_a_zero_timeout_moves_on_at_the_first_start(tmp_path: Path) -> None:
    store = str(tmp_path / "zero.sqlite")
    assert _timer(store, "continue").outputs["tick"] == {"timed_out": True}
    assert run_status(store, _RUN).status == "done"
    assert _timer(store, "continue").outputs["tick"] == {"timed_out": True}


def test_a_zero_timeout_that_stops_fails_at_the_first_start(tmp_path: Path) -> None:
    store = str(tmp_path / "zero_stop.sqlite")
    assert _timer(store, "stop").status == "failed"
    assert run_status(store, _RUN).status == "failed"
    with pytest.raises(SignalConflict):
        signal(store, _RUN, "tick", {"late": True}, occurrence=0)


def test_due_waits_and_runs_due_list_a_run_with_a_signal(tmp_path: Path, capsys) -> None:
    store = str(tmp_path / "s.sqlite")
    started = run(name="onboard", goal="g", steps=(_PLAIN,), store=store, model=str, run_id=_RUN)
    assert started.status == "waiting"
    assert due_waits(store) == []
    signal(store, "onboard-1", "laptop_shipped", {"tracking": "1Z"})
    assert due_waits(store) == ["onboard-1"]
    assert runs_main(["due", "--store", store]) == 0
    assert capsys.readouterr().out == "onboard-1\n"


def test_a_wait_row_dropped_between_two_reads_leaves_the_run_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``retry_from`` may drop a wait row while a worker that lost its lease settles the wait."""

    store = str(tmp_path / "dropped.sqlite")

    def start():
        return run(
            name="ship",
            goal="Wait for the laptop",
            steps=(Step("shipped", wait=True),),
            store=store,
            run_id="r4-dropped",
        )

    assert start().status == "waiting"
    signal(store, "r4-dropped", "shipped", {"tracking": "1Z"})

    real = waits.load_row
    reads: list[str] = []

    def load_row(db, key: str):
        reads.append(key)
        if len(reads) == 2:
            with db.transaction() as conn:
                conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))
        return real(db, key)

    monkeypatch.setattr(waits, "load_row", load_row)
    result = start()
    assert result.status == "waiting"
    assert result.waiting_on is not None and result.waiting_on.step == "shipped"

    monkeypatch.setattr(waits, "load_row", real)
    done = start()
    assert done.status == "done"
    assert done.outputs["shipped"] == {"tracking": "1Z"}
