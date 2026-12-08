"""R2: a run can read a system and still be refused a write to it.

The refusal comes when the run opens, before any step, and stays after the list widens.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.fake_systems import FakeHR, FakeTickets

from keel.api import Step, Tool
from keel.errors import PermissionDenied, PolicyError
from keel.policy import Policy
from keel.runtime.run import App, run
from keel.runtime.status import run_status
from keel.store.db import Store

_HIRE = {"h-1": {"name": "Sam Lee", "manager": "m-9", "status": "new"}}


def _systems(tmp_path: Path) -> tuple[FakeHR, FakeTickets]:
    return FakeHR(tmp_path / "hr.json", _HIRE), FakeTickets(tmp_path / "tickets.json")


def _tools(hr: FakeHR, tickets: FakeTickets) -> tuple[Tool, ...]:
    def read_hire(hire_id: str) -> dict:
        return hr.read_hire(hire_id)

    def mark_started(hire_id: str) -> dict:
        return hr.update_hire(hire_id, status="started")

    def open_ticket(prior: dict) -> dict:
        return tickets.create(f"Laptop for {prior['read_hire']['name']}")

    return (
        Tool("read_hire", read_hire),
        Tool("mark_started", mark_started),
        Tool("open_ticket", open_ticket),
    )


def _onboard(store: str, hr: FakeHR, tickets: FakeTickets, *, allow, write_hr: bool):
    steps = [
        Step("read_hire", tool="read_hire", args={"hire_id": "h-1"}, system="hr", access="read"),
        Step("open_ticket", tool="open_ticket", system="tickets"),
    ]
    if write_hr:
        write = {"args": {"hire_id": "h-1"}, "system": "hr", "access": "write"}
        steps.insert(1, Step("mark_started", tool="mark_started", **write))
    return run(
        name="onboard",
        goal="Onboard the new hire",
        steps=tuple(steps),
        tools=_tools(hr, tickets),
        store=store,
        model=lambda step: step.goal,
        run_id="onboard-1",
        tool_allow=allow,
    )


def test_read_only_hr_reads_the_hire_and_opens_the_ticket(tmp_path: Path) -> None:
    hr, tickets = _systems(tmp_path)
    allow = {"hr:read", "tickets"}
    result = _onboard(str(tmp_path / "ok.sqlite"), hr, tickets, allow=allow, write_hr=False)
    assert result.outputs["read_hire"]["name"] == "Sam Lee"
    assert [t["title"] for t in tickets.tickets()] == ["Laptop for Sam Lee"]
    assert hr.calls() == ["read:h-1"]


def test_a_write_to_read_only_hr_is_denied_and_hr_is_unchanged(tmp_path: Path) -> None:
    store = str(tmp_path / "deny.sqlite")
    hr, tickets = _systems(tmp_path)
    with pytest.raises(PermissionDenied, match="system 'hr' is not allowed to write") as caught:
        _onboard(store, hr, tickets, allow={"hr:read", "tickets"}, write_hr=True)
    assert caught.value.system == "hr"
    assert caught.value.access == "write"
    assert hr.hire("h-1")["status"] == "new"
    # The grant is checked when the run opens, so not even the read before it ran.
    assert hr.calls() == []
    assert tickets.tickets() == []
    assert run_status(store, "onboard-1").status == "denied"

    db = Store(store)
    try:
        row = db.fetchone(
            "SELECT field, value FROM events WHERE event_id = ?",
            ("onboard-1:mark_started:denied",),
        )
    finally:
        db.close()
    assert row["field"] == "permission_denied"
    assert json.loads(row["value"])["access"] == "write"

    # The operator widens HR to read and write. The denial stays.
    with pytest.raises(PermissionDenied):
        _onboard(store, hr, tickets, allow={"hr", "tickets"}, write_hr=True)
    assert hr.hire("h-1")["status"] == "new"
    assert tickets.tickets() == []


def test_a_bare_system_id_still_grants_read_and_write(tmp_path: Path) -> None:
    hr, tickets = _systems(tmp_path)
    _onboard(str(tmp_path / "bare.sqlite"), hr, tickets, allow={"hr", "tickets"}, write_hr=True)
    assert hr.hire("h-1")["status"] == "started"
    assert len(tickets.tickets()) == 1


def test_a_write_grant_alone_does_not_grant_read(tmp_path: Path) -> None:
    hr, tickets = _systems(tmp_path)
    with pytest.raises(PermissionDenied, match="system 'hr' is not allowed to read"):
        allow = {"hr:write", "tickets"}
        _onboard(str(tmp_path / "write.sqlite"), hr, tickets, allow=allow, write_hr=False)
    assert hr.calls() == []


def test_the_operator_read_grant_narrows_a_wider_caller_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_TOOL_ALLOW", "hr:read,tickets")
    hr, tickets = _systems(tmp_path)
    with pytest.raises(PermissionDenied, match="not allowed to write"):
        _onboard(str(tmp_path / "op.sqlite"), hr, tickets, allow={"hr", "tickets"}, write_hr=True)
    assert hr.hire("h-1")["status"] == "new"


def test_a_policy_file_read_grant_is_read_only(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"spend_cap": 1, "tools": ["hr:read", "tickets"]}))
    monkeypatch.setenv("KEEL_POLICY", str(path))
    hr, tickets = _systems(tmp_path)
    with pytest.raises(PermissionDenied, match="not allowed to write"):
        _onboard(str(tmp_path / "file.sqlite"), hr, tickets, allow=None, write_hr=True)
    assert hr.hire("h-1")["status"] == "new"
    assert hr.calls() == []


def test_a_step_with_no_access_is_checked_as_a_write(tmp_path: Path) -> None:
    hr, _ = _systems(tmp_path)
    with pytest.raises(PermissionDenied, match="not allowed to write"):
        run(
            name="onboard",
            goal="Read",
            steps=(Step("read_hire", tool="read_hire", args={"hire_id": "h-1"}, system="hr"),),
            tools=(Tool("read_hire", lambda hire_id: hr.read_hire(hire_id)),),
            store=str(tmp_path / "default.sqlite"),
            model=lambda step: step.goal,
            run_id="default-1",
            tool_allow={"hr:read"},
        )
    assert hr.calls() == []


@pytest.mark.parametrize("grant", ["hr:delete", ":read", "hr:"])
def test_a_malformed_grant_is_refused(grant: str, monkeypatch) -> None:
    with pytest.raises(ValueError, match="id:read or id:write"):
        App(name="t", goal="g", steps=(), tools=(), store="unused.sqlite", tool_allow={grant})
    with pytest.raises(PolicyError, match="id:read or id:write"):
        Policy(spend_cap=1, tools=frozenset({grant}))
    with pytest.raises(PolicyError, match="id:read or id:write"):
        Policy.from_mapping({"spend_cap": 1, "tools": [grant]}, source="bad.json")
    monkeypatch.setenv("KEEL_TOOL_ALLOW", grant)
    with pytest.raises(PolicyError, match="KEEL_TOOL_ALLOW"):
        App(name="t", goal="g", steps=(), tools=(), store="unused.sqlite")


def test_a_step_access_or_system_that_cannot_be_checked_is_refused() -> None:
    where = {"name": "t", "goal": "g", "tools": (Tool("touch", lambda: "ok"),), "store": "x.db"}
    with pytest.raises(ValueError, match="access must be 'read' or 'write'"):
        App(steps=(Step("touch", tool="touch", system="hr", access="admin"),), **where)
    with pytest.raises(ValueError, match="system must not contain ':'"):
        App(steps=(Step("touch", tool="touch", system="hr:read"),), **where)
