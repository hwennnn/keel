"""A ``durable_tool`` called between two starts of a step-list run has a line of its own."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.chaos_run import expire_leases
from tests.killed import every_statement
from tests.support import store_case

from keel import Step, durable_tool, note_tool_cost, run, run_report, signal, wrap_messages
from keel.llm.fake import FakeMessages, ScriptedTurn
from keel.ops.report import render_report
from keel.store.db import Store
from keel.store.traces import TraceLog

STEPS = (Step("plan"), Step("charged", wait=True), Step("draft"), Step("close"))


def _start(store: str, run_id: str):
    return run(
        name="note",
        goal="Write a note",
        steps=STEPS,
        model=lambda asked: f"{asked.step} text",
        call_cost=0.01,
        store=store,
        run_id=run_id,
        spend_cap=1.0,
    )


def _charge(store: str, run_id: str) -> object:
    @durable_tool(name="charge", store=store, run_id=run_id, cost=0.05, spend_cap=1.0)
    def charge(cents: int) -> dict[str, int]:
        return {"cents": cents}

    return charge(500)


def _whole(store: str, run_id: str) -> None:
    """The run and the call between its starts, from the first line as each process goes."""

    if _start(store, run_id).status == "waiting":
        _charge(store, run_id)
        signal(store, run_id, "charged", {"ok": True})
        _start(store, run_id)


def _lines(store: str, run_id: str) -> dict[str, float]:
    return {
        step["name"]: round(sum(one.get("charge_usd") or 0 for one in step["attempts"]), 8)
        for step in run_report(store, run_id)["steps"]
    }


def _adds_up(store: str, run_id: str) -> None:
    report = run_report(store, run_id)
    assert round(sum(_lines(store, run_id).values()), 8) == round(report["spend"]["settled_usd"], 8)


def test_a_tool_called_between_two_starts_has_its_own_line(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "between")
    _whole(store, run_id)

    report = run_report(store, run_id)
    assert _lines(store, run_id) == {
        "plan": 0.01,
        "tool:charge:0": 0.05,
        "charged": 0,
        "draft": 0.01,
        "close": 0.01,
    }
    line = next(step for step in report["steps"] if step["name"] == "tool:charge:0")
    assert (line["kind"], line["tool"], line["status"]) == ("tool", "charge", "done")
    assert line["result"] == {"cents": 500}
    # In the order things happened, not after the last step.
    assert [step["name"] for step in report["steps"]][:3] == ["plan", "charged", "tool:charge:0"]
    said = render_report(report)
    assert "**tool:charge:0** (tool charge): done. Charged $0.05." in said
    assert "**draft** (model): done. Charged $0.01." in said
    with Store(store, policy=None) as db:
        traces = TraceLog(db).render(run_id)
    assert "step tool:charge:0\n  try 1 (first): done $0.05" in traces
    assert traces.count("$0.05") == 1
    assert "$0.06" not in traces


def test_a_hash_in_a_tools_name_is_not_the_tail_of_a_charge(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "hash")
    _start(store, run_id)
    options = {"store": store, "run_id": run_id, "cost": 0.05, "spend_cap": 1.0}
    durable_tool(name="charge#card", **options)(lambda: 1)()
    signal(store, run_id, "charged", {"ok": True})
    _start(store, run_id)
    lines = _lines(store, run_id)
    assert (lines["tool:charge#card:0"], lines["draft"]) == (0.05, 0.01)
    _adds_up(store, run_id)
    with Store(store, policy=None) as db:
        traces = TraceLog(db).render(run_id)
    assert "step tool:charge#card:0\n  try 1 (first): done $0.05" in traces


def test_a_call_is_listed_before_the_next_start(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "early")
    _start(store, run_id)
    _charge(store, run_id)
    assert _lines(store, run_id) == {"plan": 0.01, "tool:charge:0": 0.05, "charged": 0}


def test_the_lines_are_in_the_order_things_happened(tmp_path: Path, backend: str) -> None:
    """A call before the first start comes first, and each later one where it was made."""

    store, run_id = store_case(tmp_path, backend, "order")

    def call(name: str) -> None:
        durable_tool(name=name, store=store, run_id=run_id)(lambda: 1)()

    def names() -> list[str]:
        return [step["name"] for step in run_report(store, run_id)["steps"]]

    call("early")
    call("early2")
    _start(store, run_id)
    before = ["tool:early:0", "tool:early2:0", "plan", "charged"]
    assert names() == before
    call("mid")
    call("mid2")
    assert names() == [*before, "tool:mid:0", "tool:mid2:0"]
    signal(store, run_id, "charged", {})
    assert _start(store, run_id).status == "done"
    call("after")
    assert names() == [
        *before,
        "tool:mid:0",
        "tool:mid2:0",
        "draft",
        "close",
        "tool:after:0",
    ]


def test_a_free_call_and_a_failed_one_are_listed(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "free")
    _start(store, run_id)

    @durable_tool(name="notify", store=store, run_id=run_id)
    def notify() -> None:
        raise ConnectionError("mail is down")

    with pytest.raises(ConnectionError):
        notify()
    signal(store, run_id, "charged", {"ok": True})
    _start(store, run_id)
    line = next(s for s in run_report(store, run_id)["steps"] if s["name"] == "tool:notify:0")
    assert (line["status"], line["attempts"][0]["message"]) == ("error", "mail is down")


def test_a_failed_call_that_stored_nothing_but_its_bill_is_listed(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "billed")
    _start(store, run_id)

    @durable_tool(name="charge", store=store, run_id=run_id, cost=0.05, spend_cap=1.0, retry=True)
    def charge() -> None:
        note_tool_cost(0.03)
        raise ConnectionError("lost")

    with pytest.raises(ConnectionError):
        charge()
    signal(store, run_id, "charged", {"ok": True})
    _start(store, run_id)
    lines = _lines(store, run_id)
    assert (lines["tool:charge:0"], lines["draft"]) == (0.03, 0.01)
    _adds_up(store, run_id)


def test_the_tries_stored_with_the_step_still_list_the_row(tmp_path: Path, backend: str) -> None:
    """What is stored is what 0.1 to 0.3 stored: the row is on the next step's try. The report
    takes it off there, so a store of any version reads right, and 0.3 reads one 0.4 wrote."""

    store, run_id = store_case(tmp_path, backend, "stored")
    _whole(store, run_id)
    with Store(store, policy=None) as db:
        rows = db.fetchall(
            "SELECT value FROM events WHERE entity = ? AND field = 'step_attempt' ORDER BY seq",
            (run_id,),
        )
    kept = {body["step"]: body for body in (json.loads(row["value"]) for row in rows)}
    assert (kept["draft"]["charge_usd"], len(kept["draft"]["spend_rows"])) == (0.06, 2)


def test_a_loops_tool_that_kept_no_failure_has_a_line_for_what_it_cost(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "loop")
    client = FakeMessages([ScriptedTurn(content="hi")])
    with wrap_messages(client, store=store, run_id=run_id, spend_cap=1.0) as wrapped:
        ask = [{"role": "user", "content": "a"}]
        wrapped.messages.create(model="claude-haiku-4-5", max_tokens=50, messages=ask)

        @durable_tool(name="look", cost=0.05, retry=True)
        def look() -> None:
            note_tool_cost(0.03)
            raise ConnectionError("down")

        for _ in range(2):
            with pytest.raises(ConnectionError):
                look()

    spent = sum(cost for name, cost in _lines(store, run_id).items() if name.startswith("tool:"))
    assert spent == 0.06
    _adds_up(store, run_id)
    paid = [step for step in run_report(store, run_id)["steps"] if step["kind"] == "tool"]
    assert {step["status"] for step in paid} == {"started"}
    assert {one["outcome"] for step in paid for one in step["attempts"]} == {"unrecorded"}
    with Store(store) as db:
        assert "tool:look:" in TraceLog(db).render(run_id)


@pytest.mark.parametrize("part", range(4))
def test_a_kill_at_any_statement_leaves_every_cost_on_its_own_line(
    tmp_path: Path, backend: str, part: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", "1000")
    store, first = store_case(tmp_path, backend, "kill")
    case = [first]

    def fresh():
        run_id = case[0] = f"{first}-{len(case)}"
        case.append(run_id)
        _start(store, run_id)

        def work() -> None:
            _charge(store, run_id)
            signal(store, run_id, "charged", {"ok": True})
            _start(store, run_id)

        return work

    points = 0
    for point in every_statement(fresh, part=part, parts=4):
        points += 1
        run_id = case[0]
        # What the dead process left is on lines that add up to what it spent.
        lines = _lines(store, run_id)
        _adds_up(store, run_id)
        assert lines.get("draft", 0) in (0, 0.01), point
        assert lines.get("tool:charge:0", 0) in (0, 0.05), point
        expire_leases(store, run_id)  # The dead process's.
        _charge(store, run_id)
        signal(store, run_id, "charged", {"ok": True})
        _start(store, run_id)
        after = _lines(store, run_id)
        assert after["tool:charge:0"] == 0.05, point
        _adds_up(store, run_id)
    assert points > 10
