"""R8: one exported page shows what an onboarding run did, for a non-engineer.

Every step in order with its result, the wait, who decided and when, the checks and spend.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from tests.fake_systems import FakeChat, FakeHR, FakeTickets
from tests.support import request_of

from keel import (
    Step,
    Tool,
    approve,
    current_credential,
    deny,
    render_report,
    run,
    run_report,
    signal,
)
from keel.ops.cli import main as runs_main
from keel.runtime.waits import store_signal

_TOKEN = "tok-hr-91ac2e"


def _onboard(tmp_path: Path, store: str):
    hr = FakeHR(tmp_path / "hr.json", {"h-1": {"name": "Sam Lee"}})
    tickets = FakeTickets(tmp_path / "tickets.json")
    chat = FakeChat(tmp_path / "chat.json")

    def read_hire() -> dict:
        current_credential()
        return {**hr.read_hire("h-1"), "auth": f"Bearer {_TOKEN}"}

    def verify() -> list[str]:
        if not any(m["to"] == "m-9" for m in chat.messages()):
            return ["manager m-9 was not messaged"]
        return []

    return run(
        name="onboard",
        goal="Onboard Sam Lee",
        steps=(
            Step("read_hire", tool="read_hire", system="hr", access="read"),
            Step("open_ticket", tool="open_ticket", system="tickets"),
            Step("laptop_shipped", wait=True, timeout=14 * 86400),
            Step("admin_ok", approval=True),
            Step("summary"),
            Step("verify", tool="verify", system="chat", access="read", check=True),
        ),
        tools=(
            Tool("read_hire", read_hire),
            Tool("open_ticket", lambda: tickets.create("Laptop for Sam Lee")),
            Tool("verify", verify),
        ),
        store=store,
        model=lambda step: "All done.",
        run_id="onboard-1",
        spend_cap=1.0,
        call_cost=0.01,
        tool_allow={"hr:read", "tickets", "chat:read"},
        credentials=lambda tenant, system: _TOKEN,
    )


def test_the_report_tells_the_whole_run_in_plain_words(tmp_path: Path, capsys) -> None:
    store = str(tmp_path / "run.sqlite")
    assert _onboard(tmp_path, store).status == "waiting"
    signal(store, "onboard-1", "laptop_shipped", {"tracking": "1Z999"})
    assert _onboard(tmp_path, store).status == "waiting"
    asked = request_of(store, "onboard-1", "admin_ok")
    approve(
        store, "onboard-1", "admin_ok", by="it-lead", note="standard engineer access", request=asked
    )
    assert _onboard(tmp_path, store).status == "failed"

    waiting = render_report(run_report(store, "onboard-1"))
    assert "Status: **failed**. The run stopped and is not done." in waiting
    assert "## Why the run is not done\n\n- manager m-9 was not messaged" in waiting
    assert "check verify failed: manager m-9 was not messaged." in waiting

    FakeChat(tmp_path / "chat.json").send("m-9", "Sam starts Monday")
    _onboard(tmp_path, store)

    report = run_report(store, "onboard-1")
    page = render_report(report)
    assert report["status"] == "done"
    names = [step["name"] for step in report["steps"]]
    assert names == ["read_hire", "open_ticket", "laptop_shipped", "admin_ok", "summary", "verify"]

    assert "Status: **done**. Every step finished." in page
    assert "Spend: $0.01 settled, $0.00 reserved, $1.00 cap." in page
    assert "1. **read_hire** (tool read_hire): done." in page
    assert "name: Sam Lee" in page
    assert "auth: Bearer [redacted]" in page
    assert "3. **laptop_shipped** (wait): done." in page
    assert "Waited: signal received: tracking: 1Z999" in page
    assert "4. **admin_ok** (approval): done." in page
    assert re.search(r"Waited: approved by it-lead at \d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC", page)
    assert "it-lead approved admin_ok. Note: standard engineer access." in page
    assert "5. **summary** (model): done." in page
    assert "Result: text: All done." in page
    assert "6. **verify** (tool verify): done." in page
    assert "Result: verified: True" in page
    assert "check verify failed: manager m-9 was not messaged." in page
    assert "Why the run is not done" not in page
    assert _TOKEN not in page
    assert _TOKEN not in json.dumps(report, default=str)

    assert runs_main(["report", "onboard-1", "--store", store]) == 0
    assert capsys.readouterr().out == page
    assert runs_main(["report", "onboard-1", "--store", store, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "done"


def test_a_denied_run_says_who_refused_and_that_it_stopped(tmp_path: Path) -> None:
    store = str(tmp_path / "deny.sqlite")
    assert _onboard(tmp_path, store).status == "waiting"
    signal(store, "onboard-1", "laptop_shipped", {"tracking": "1Z"})
    assert _onboard(tmp_path, store).status == "waiting"
    asked = request_of(store, "onboard-1", "admin_ok")
    deny(store, "onboard-1", "admin_ok", by="security", note="contractor, no admin", request=asked)
    assert _onboard(tmp_path, store).status == "denied"

    page = render_report(run_report(store, "onboard-1"))
    assert "Status: **denied**. The allow list refused a call, or a person denied" in page
    assert "4. **admin_ok** (approval): denied." in page
    assert "Refused: denied by security" in page
    assert "Note: contractor, no admin" in page
    assert "security denied admin_ok. Note: contractor, no admin." in page
    assert "summary" not in page


def test_a_missing_store_or_run_is_an_error(tmp_path: Path, capsys) -> None:
    with pytest.raises(FileNotFoundError):
        run_report(str(tmp_path / "missing.sqlite"), "onboard-1")
    store = str(tmp_path / "run.sqlite")
    assert _onboard(tmp_path, store).status == "waiting"
    assert runs_main(["report", "nobody", "--store", store]) == 1
    assert "no such run" in capsys.readouterr().err


def test_a_signal_that_is_not_a_decision_is_not_reported_as_a_denial(tmp_path: Path) -> None:
    store = str(tmp_path / "odd.sqlite")
    assert _onboard(tmp_path, store).status == "waiting"
    signal(store, "onboard-1", "laptop_shipped", {"tracking": "1Z"})
    assert _onboard(tmp_path, store).status == "waiting"
    # A store written before plain signals were refused on an approval.
    odd = {"encode": None, "occurrence": 0, "step": None, "signal_id": None, "decision": True}
    store_signal(store, "onboard-1", "admin_ok", {"looks": "fine"}, **odd)
    with pytest.raises(ValueError, match="not a decision"):
        _onboard(tmp_path, store)

    report = run_report(store, "onboard-1")
    admin = next(step for step in report["steps"] if step["name"] == "admin_ok")
    assert admin["status"] == "error"
    page = render_report(report)
    assert "denied by None" not in page
    assert "refused" not in page
    assert "a signal that is not a decision: looks: fine" in page
