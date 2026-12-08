"""R5: admin access waits for a person, who approves or denies it.

A raw ``signal`` never approves; ``approve`` does, once, and leaves the audit trail.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from tests.fake_systems import FakeAccounts
from tests.support import NO_REQUEST, asked_request, request_of

from keel import (
    App,
    ApprovalRefused,
    SignalConflict,
    Step,
    Tool,
    UnknownStore,
    approve,
    deny,
    due_waits,
    run,
    run_status,
    signal,
)
from keel._clock import override_clock
from keel.ops.actions import retry_from
from keel.ops.cli import main as runs_main
from keel.ops.report import run_report
from keel.store.db import Store

_DAY = 86400.0
_RUN = "onboard-1"
# A well-formed id no request has, for a decision the test means to be refused otherwise.
_NO_ID = ["--request", NO_REQUEST]


def _approve(store: str, run_id: str, step: str, **decided):
    """Approve the request ``run_id`` asks under ``step``, as a person reads it."""

    return approve(store, run_id, step, request=request_of(store, run_id, step), **decided)


def _deny(store: str, run_id: str, step: str, **decided):
    return deny(store, run_id, step, request=request_of(store, run_id, step), **decided)


@pytest.fixture
def days(clock):
    def advance(count: float) -> None:
        clock.advance(count * _DAY)

    return advance


class _Admin:
    def __init__(self, path: Path) -> None:
        self.path = path

    def grants(self) -> list[str]:
        return self.path.read_text().split() if self.path.exists() else []

    def grant(self, prior: dict) -> dict:
        self.path.write_text(" ".join([*self.grants(), prior["account"]["id"]]))
        return {"granted": prior["account"]["id"], "approved_by": prior["admin_ok"]["by"]}


def _onboard(store: str, accounts: FakeAccounts, admin: _Admin, *, timeout=None):
    return run(
        name="onboard",
        goal="Onboard the new hire",
        steps=(
            Step("account", tool="create", args={"email": "sam@example.test"}, system="accounts"),
            Step("admin_ok", approval=True, timeout=timeout),
            Step("grant_admin", tool="grant", system="admin"),
        ),
        tools=(
            Tool("create", lambda email: accounts.create(email, ref="a")),
            Tool("grant", admin.grant),
        ),
        store=store,
        model=lambda step: step.goal,
        run_id="onboard-1",
        tool_allow={"accounts", "admin"},
    )


def _setup(tmp_path: Path) -> tuple[str, FakeAccounts, _Admin]:
    return (
        str(tmp_path / "run.sqlite"),
        FakeAccounts(tmp_path / "accounts.json"),
        _Admin(tmp_path / "admin.txt"),
    )


def _event(store: str) -> dict:
    db = Store(store)
    try:
        rows = db.fetchall(
            "SELECT event_id, value FROM events WHERE entity = ? AND field = 'approval'",
            ("onboard-1",),
        )
    finally:
        db.close()
    # One event per decision. Its id names the decision.
    assert len(rows) == 1
    assert rows[0]["event_id"].startswith("onboard-1:admin_ok:approval:")
    return json.loads(rows[0]["value"])


def test_an_approval_from_the_cli_grants_admin_once_and_records_who(tmp_path: Path, capsys) -> None:
    store, accounts, admin = _setup(tmp_path)
    parked = _onboard(store, accounts, admin)
    assert parked.status == "waiting"
    assert parked.waiting_on.step == "admin_ok"
    assert run_status(store, "onboard-1").status == "waiting"
    assert admin.grants() == []

    code = runs_main(
        ["approve", "onboard-1", "admin_ok", "--by", "it-lead", "--note", "ok", "--store", store]
        + ["--request", request_of(store, "onboard-1", "admin_ok")]
    )
    assert code == 0
    assert capsys.readouterr().out.splitlines()[0] == "approve onboard-1 admin_ok by it-lead"
    assert due_waits(store) == ["onboard-1"]

    result = _onboard(store, accounts, admin)
    decision = result.outputs["admin_ok"]
    assert decision["decision"] == "approve"
    assert decision["by"] == "it-lead"
    assert decision["note"] == "ok"
    assert datetime.fromisoformat(decision["at"]) <= datetime.now(UTC)
    assert result.outputs["grant_admin"] == {"granted": "A-1", "approved_by": "it-lead"}
    assert admin.grants() == ["A-1"]
    assert len(accounts.accounts()) == 1
    assert _event(store)["by"] == "it-lead"
    assert run_status(store, "onboard-1").status == "done"

    # The same approver repeating the call is a no-op. A different answer is refused.
    assert _approve(store, "onboard-1", "admin_ok", by="it-lead")["at"] == decision["at"]
    with pytest.raises(ApprovalRefused, match="already decided"):
        _deny(store, "onboard-1", "admin_ok", by="someone-else")
    _onboard(store, accounts, admin)
    assert admin.grants() == ["A-1"]


def test_a_denial_stops_the_run_before_the_grant_and_stays_stopped(tmp_path: Path) -> None:
    store, accounts, admin = _setup(tmp_path)
    assert _onboard(store, accounts, admin).status == "waiting"
    _deny(store, "onboard-1", "admin_ok", by="security", note="contractor")

    stopped = _onboard(store, accounts, admin)
    assert stopped.status == "denied"
    assert stopped.reason == "admin_ok denied by security: contractor"
    assert admin.grants() == []
    assert run_status(store, "onboard-1").status == "denied"
    assert _event(store)["decision"] == "deny"

    assert _onboard(store, accounts, admin).status == "denied"
    with pytest.raises(ApprovalRefused):
        _approve(store, "onboard-1", "admin_ok", by="security")
    assert admin.grants() == []
    assert len(accounts.accounts()) == 1


def test_an_approval_nobody_answers_expires(tmp_path: Path, days) -> None:
    store, accounts, admin = _setup(tmp_path)
    assert _onboard(store, accounts, admin, timeout=2 * _DAY).status == "waiting"
    days(3)
    with pytest.raises(ApprovalRefused, match="expired"):
        _approve(store, "onboard-1", "admin_ok", by="it-lead")
    assert _onboard(store, accounts, admin, timeout=2 * _DAY).status == "failed"
    assert run_status(store, "onboard-1").status == "failed"
    assert admin.grants() == []
    # Once the run read the timeout, a decision says what happened and how to ask again.
    with pytest.raises(ApprovalRefused) as late:
        _approve(store, "onboard-1", "admin_ok", by="it-lead")
    said = str(late.value)
    assert "timed out at" in said and "before anyone decided" in said
    assert "The approve was not stored" in said and "keel runs retry onboard-1 admin_ok" in said


def test_a_decision_needs_a_run_parked_on_that_approval(tmp_path: Path, capsys) -> None:
    store, accounts, admin = _setup(tmp_path)
    missing = str(tmp_path / "missing.sqlite")
    with pytest.raises(UnknownStore, match="no such store"):
        _approve(missing, "onboard-1", "admin_ok", by="it-lead")
    assert not Path(missing).exists()

    assert _onboard(store, accounts, admin).status == "waiting"
    with pytest.raises(ApprovalRefused, match="not waiting"):
        _approve(store, "onboard-1", "admn_ok", by="it-lead")
    with pytest.raises(ApprovalRefused, match="not waiting"):
        _approve(store, "other-run", "admin_ok", by="it-lead")
    with pytest.raises(ValueError, match="by must be"):
        _approve(store, "onboard-1", "admin_ok", by=" ")
    assert runs_main(["deny", "onboard-1", "nope", "--by", "x", "--store", store, *_NO_ID]) == 1
    assert "not waiting" in capsys.readouterr().err
    assert run_status(store, "onboard-1").status == "waiting"


def test_an_approval_step_that_could_proceed_on_expiry_is_refused() -> None:
    with pytest.raises(ValueError, match="must stop when it expires"):
        App(
            name="t",
            goal="g",
            steps=(Step("ok", approval=True, timeout=5, on_timeout="continue"),),
            tools=(),
            store="unused.sqlite",
        )


@pytest.mark.parametrize(
    "payload", [{"ok": True}, {"decision": "approve", "by": "anyone", "at": None, "note": None}]
)
def test_a_plain_signal_cannot_answer_a_parked_approval(tmp_path: Path, payload: dict) -> None:
    store, accounts, admin = _setup(tmp_path)
    assert _onboard(store, accounts, admin).status == "waiting"
    with pytest.raises(SignalConflict, match="approve"):
        signal(store, "onboard-1", "admin_ok", payload)
    assert due_waits(store) == []
    assert _onboard(store, accounts, admin).status == "waiting"
    assert admin.grants() == []
    _approve(store, "onboard-1", "admin_ok", by="it-lead")
    result = _onboard(store, accounts, admin)
    assert result.outputs["admin_ok"]["by"] == "it-lead"
    assert admin.grants() == ["A-1"]


def test_a_plain_signal_sent_before_the_approval_is_reached_does_not_approve(
    tmp_path: Path,
) -> None:
    store, accounts, admin = _setup(tmp_path)
    signal(store, "onboard-1", "admin_ok", {"decision": "approve", "by": "anyone"})
    assert _onboard(store, accounts, admin).status == "waiting"
    assert admin.grants() == []
    assert due_waits(store) == []
    _approve(store, "onboard-1", "admin_ok", by="it-lead")
    result = _onboard(store, accounts, admin)
    assert result.outputs["admin_ok"]["by"] == "it-lead"
    assert admin.grants() == ["A-1"]


@pytest.fixture
def frozen():
    with override_clock(lambda: datetime(2026, 1, 5, 9, 0, tzinfo=UTC)):
        yield


class _GrantLog:
    def __init__(self) -> None:
        self.granted: list[str] = []

    def grant(self, prior: dict) -> dict:
        self.granted.append(prior["admin_ok"]["by"])
        return {"granted": True, "approved_by": prior["admin_ok"]["by"]}


def _onboard_admin(store: str, admin: _GrantLog):
    return run(
        name="onboard",
        goal="Onboard the new hire",
        steps=(
            Step("admin_ok", approval=True),
            Step("grant_admin", tool="grant", system="admin"),
        ),
        tools=(Tool("grant", admin.grant),),
        store=store,
        model=lambda step: step.goal,
        run_id=_RUN,
        tool_allow={"admin"},
    )


def _events(store: str, field: str) -> list[dict]:
    db = Store(store)
    try:
        rows = db.fetchall(
            "SELECT value FROM events WHERE entity = ? AND field = ? ORDER BY seq", (_RUN, field)
        )
    finally:
        db.close()
    return [json.loads(row["value"]) for row in rows]


def test_a_raw_signal_cannot_approve_admin_access(tmp_path: Path, capsys) -> None:
    store = str(tmp_path / "run.sqlite")
    Store(store).close()
    admin = _GrantLog()
    forged = {"decision": "approve", "by": "ceo"}

    # Before the run reaches the approval, a decision-shaped signal does not approve.
    signal(store, _RUN, "admin_ok", forged)
    assert _onboard_admin(store, admin).status == "waiting"
    assert admin.granted == []

    # Once it is parked there, every raw signal is refused, from Python and the CLI.
    with pytest.raises(SignalConflict, match="approve or deny"):
        signal(store, _RUN, "admin_ok", forged)
    with pytest.raises(SignalConflict, match="approve or deny"):
        signal(store, _RUN, "admin_ok", {"ok": True}, occurrence=0)
    code = runs_main(
        ["signal", _RUN, "admin_ok", "--payload", json.dumps(forged), "--store", store]
    )
    assert code == 1
    assert "approve or deny" in capsys.readouterr().err
    assert due_waits(store) == []
    assert _onboard_admin(store, admin).status == "waiting"
    assert admin.granted == []

    # approve() is the way in, and it leaves the audit trail.
    _approve(store, _RUN, "admin_ok", by="it-lead")
    result = _onboard_admin(store, admin)
    assert result.outputs["grant_admin"] == {"granted": True, "approved_by": "it-lead"}
    assert [e["by"] for e in _events(store, "operator_action")] == ["it-lead"]
    assert [e["by"] for e in _events(store, "approval")] == ["it-lead"]


def test_a_plain_wait_still_takes_any_signal(tmp_path: Path) -> None:
    store = str(tmp_path / "plain.sqlite")
    steps = (Step("laptop_shipped", wait=True),)

    def start():
        return run(name="t", goal="g", steps=steps, store=store, model=str, run_id=_RUN)

    assert start().status == "waiting"
    # A plain wait is not an approval, so even a decision-shaped payload is a payload.
    payload = {"decision": "approve", "by": "warehouse"}
    signal(store, _RUN, "laptop_shipped", payload)
    assert start().outputs["laptop_shipped"] == payload


def test_a_signal_that_is_not_a_decision_does_not_wedge_the_approval(tmp_path: Path) -> None:
    store = str(tmp_path / "early.sqlite")
    Store(store).close()
    admin = _GrantLog()
    # Nobody can tell yet that admin_ok is an approval, so this is stored.
    signal(store, _RUN, "admin_ok", {"ok": True})

    # The approval does not read it. The run parks, and nothing says it is due.
    assert _onboard_admin(store, admin).status == "waiting"
    assert due_waits(store) == []
    assert _onboard_admin(store, admin).status == "waiting"

    _deny(store, _RUN, "admin_ok", by="security", note="contractor")
    assert due_waits(store) == [_RUN]
    assert _onboard_admin(store, admin).status == "denied"
    assert admin.granted == []
    assert run_status(store, _RUN).status == "denied"


def test_every_decision_after_retry_from_keeps_its_approval_event(tmp_path: Path, frozen) -> None:
    store = str(tmp_path / "retry.sqlite")
    admin = _GrantLog()
    assert _onboard_admin(store, admin).status == "waiting"
    _approve(store, _RUN, "admin_ok", by="alice")
    _onboard_admin(store, admin)
    # A replay of the finished approval does not add a second event.
    _onboard_admin(store, admin)
    assert [(e["decision"], e["by"]) for e in _events(store, "approval")] == [("approve", "alice")]

    retry_from(store, _RUN, "admin_ok", by="ops")
    assert _onboard_admin(store, admin).status == "waiting"
    # The clock is frozen, so this decision has the same timestamp as the first.
    # Asked again after the retry: the decision names the new request.
    deny(
        store, _RUN, "admin_ok", by="bob", note="not this time", request=asked_request(store, _RUN)
    )
    assert _onboard_admin(store, admin).status == "denied"
    assert _onboard_admin(store, admin).status == "denied"

    decisions = [(e["decision"], e["by"]) for e in _events(store, "approval")]
    assert decisions == [("approve", "alice"), ("deny", "bob")]
    actions = [(e["action"], e["by"]) for e in _events(store, "operator_action")]
    assert actions == [("approve", "alice"), ("retry", "ops"), ("deny", "bob")]
    report = run_report(store, _RUN)
    assert [e["value"]["by"] for e in report["events"] if e["field"] == "approval"] == [
        "alice",
        "bob",
    ]


def _approval_run(store: str, run_id: str = "onboard-1"):
    return run(
        name="onboard",
        goal="Grant admin",
        steps=(Step("admin_ok", approval=True),),
        store=store,
        model=lambda step: step.goal,
        run_id=run_id,
    )


def _actions(store: str, run_id: str = "onboard-1") -> list[tuple]:
    return [
        (e["value"]["action"], e["value"]["by"])
        for e in run_report(store, run_id)["events"]
        if e["field"] == "operator_action"
    ]


def test_the_same_person_approving_twice_before_the_restart_is_a_no_op(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    assert _approval_run(store).status == "waiting"
    first = _approve(store, "onboard-1", "admin_ok", by="it-lead", note="engineer role")
    again = _approve(store, "onboard-1", "admin_ok", by="it-lead")
    assert again == first
    assert _actions(store) == [("approve", "it-lead")]
    with pytest.raises(ApprovalRefused, match="already decided: approve by it-lead"):
        _approve(store, "onboard-1", "admin_ok", by="someone-else")
    with pytest.raises(ApprovalRefused, match="already decided"):
        _deny(store, "onboard-1", "admin_ok", by="it-lead")
    assert _approval_run(store).outputs["admin_ok"]["by"] == "it-lead"
    assert _approve(store, "onboard-1", "admin_ok", by="it-lead") == first
    assert _actions(store) == [("approve", "it-lead")]
