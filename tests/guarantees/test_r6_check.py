"""R6: the run is done only when code reads the real systems and agrees.

A failed check stops the run with its reasons, whatever the model said, and runs only once.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from tests.fake_systems import FakeAccounts, FakeChat

from keel import App, Step, Tool, run, run_status
from keel._clock import override_clock
from keel.runtime.steps import CheckVerdictError
from keel.store.db import Store

_MANAGER = "m-9"


def _verify(accounts: FakeAccounts, chat: FakeChat):
    def verify(prior: dict) -> list[str]:
        problems = []
        if accounts.find("onboard-1:account") is None:
            problems.append("no account for the hire")
        if not any(m["to"] == _MANAGER for m in chat.messages()):
            problems.append(f"manager {_MANAGER} was not messaged")
        return problems

    return verify


def _onboard(store: str, accounts: FakeAccounts, chat: FakeChat, *, notify_to: str):
    return run(
        name="onboard",
        goal="Onboard the new hire",
        steps=(
            Step("account", tool="create", args={"email": "sam@example.test"}, system="accounts"),
            Step("notify", tool="notify", system="chat"),
            Step("summary"),
            Step("verify", tool="verify", system="accounts", access="read", check=True),
        ),
        tools=(
            Tool("create", lambda email: accounts.create(email, ref="onboard-1:account")),
            Tool("notify", lambda: chat.send(notify_to, "Sam starts")),
            Tool("verify", _verify(accounts, chat)),
        ),
        store=store,
        model=lambda step: "Onboarding is complete.",
        run_id="onboard-1",
        tool_allow={"accounts", "chat"},
    )


def _failed_mark(store: str) -> dict | None:
    db = Store(store)
    try:
        row = db.fetchone("SELECT result FROM idempotency WHERE key = ?", ("onboard-1:failed",))
    finally:
        db.close()
    return None if row is None else json.loads(row["result"])


_RUN = "onboard-1"


@pytest.fixture
def frozen():
    with override_clock(lambda: datetime(2026, 1, 5, 9, 0, tzinfo=UTC)):
        yield


def _events(store: str, field: str) -> list[dict]:
    db = Store(store)
    try:
        rows = db.fetchall(
            "SELECT value FROM events WHERE entity = ? AND field = ? ORDER BY seq", (_RUN, field)
        )
    finally:
        db.close()
    return [json.loads(row["value"]) for row in rows]


def _check(store: str, fn, **tool):
    return run(
        name="verify",
        goal="Onboard the new hire",
        steps=(Step("verify", tool="verify", system="hr", access="read", check=True),),
        tools=(Tool("verify", fn, **tool),),
        store=store,
        model=lambda step: step.goal,
        run_id=_RUN,
        tool_allow={"hr"},
    )


def test_a_failed_check_keeps_the_run_from_being_done_whatever_the_model_said(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "run.sqlite")
    accounts = FakeAccounts(tmp_path / "accounts.json")
    chat = FakeChat(tmp_path / "chat.json")

    failed = _onboard(store, accounts, chat, notify_to="m-0")
    assert failed.status == "failed"
    assert failed.reason == "verify failed: manager m-9 was not messaged"
    status = run_status(store, "onboard-1")
    assert status.status == "failed"
    assert status.failed
    mark = _failed_mark(store)
    assert mark["error_type"] == "CheckFailed"
    assert mark["reasons"] == ["manager m-9 was not messaged"]

    db = Store(store)
    try:
        event = db.fetchone("SELECT value FROM events WHERE field = 'check_failed'")
        summary = db.fetchone("SELECT status FROM idempotency WHERE key = 'onboard-1:summary'")
        verify = db.fetchone("SELECT key FROM idempotency WHERE key = 'onboard-1:verify'")
    finally:
        db.close()
    assert json.loads(event["value"])["reasons"] == ["manager m-9 was not messaged"]
    # The model's claim is stored as its own step. The check is not stored as finished.
    assert summary["status"] == "completed"
    assert verify is None

    # The same bug on a restart still fails, and nothing before the check runs again.
    assert _onboard(store, accounts, chat, notify_to="m-0").status == "failed"
    assert len(accounts.accounts()) == 1
    assert len(chat.messages()) == 1

    # Someone sends the right message. The next start checks again and passes.
    chat.send(_MANAGER, "Sam starts")
    result = _onboard(store, accounts, chat, notify_to="m-0")
    assert result.outputs["verify"] == {"verified": True}
    assert set(result.replayed) >= {"account", "notify", "summary"}
    assert run_status(store, "onboard-1").status == "done"
    assert _failed_mark(store) is None
    assert len(accounts.accounts()) == 1

    # A passed check is stored and does not read the systems again.
    calls = accounts.calls()
    _onboard(store, accounts, chat, notify_to="m-0")
    assert accounts.calls() == calls


def test_a_check_that_passes_first_time_finishes_the_run(tmp_path: Path) -> None:
    store = str(tmp_path / "ok.sqlite")
    accounts = FakeAccounts(tmp_path / "accounts.json")
    chat = FakeChat(tmp_path / "chat.json")
    result = _onboard(store, accounts, chat, notify_to=_MANAGER)
    assert result.outputs["verify"] == {"verified": True}
    assert run_status(store, "onboard-1").status == "done"


@pytest.mark.parametrize(
    ("returned", "reasons"),
    [(False, ["the check returned False"]), ("laptop not shipped", ["laptop not shipped"])],
)
def test_false_or_a_reason_fails_the_check(tmp_path: Path, returned, reasons) -> None:
    failed = _check(str(tmp_path / "r.sqlite"), lambda: returned)
    assert failed.status == "failed"
    assert failed.reason == "verify failed: " + "; ".join(reasons)


def test_a_check_must_be_code_and_must_return_a_verdict(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="a check is code, not a model"):
        App(name="t", goal="g", steps=(Step("verify", check=True),), tools=(), store="x.db")
    with pytest.raises(TypeError, match="must return None, True, False"):
        _check(str(tmp_path / "r.sqlite"), lambda: {"looks": "fine"})


@pytest.mark.parametrize("reconciled", [True, {"ok": 1}, "already checked"])
def test_a_check_tool_with_a_reconcile_still_runs_the_check(tmp_path: Path, reconciled) -> None:
    calls: list[str] = []

    def verify() -> str:
        calls.append("verify")
        return "laptop not shipped"

    failed = _check(str(tmp_path / "r.sqlite"), verify, reconcile=lambda: reconciled)
    assert failed.status == "failed"
    assert failed.reason == "verify failed: laptop not shipped"
    assert calls == ["verify"]


def test_two_check_failures_on_one_clock_tick_each_keep_their_reasons(
    tmp_path: Path, frozen
) -> None:
    store = str(tmp_path / "tick.sqlite")
    assert _check(store, lambda: "laptop not shipped").status == "failed"
    assert _check(store, lambda: "badge not printed").status == "failed"
    reasons = [e["reasons"] for e in _events(store, "check_failed")]
    assert reasons == [["laptop not shipped"], ["badge not printed"]]


def test_an_empty_list_of_reasons_is_a_pass(tmp_path: Path) -> None:
    store = str(tmp_path / "none.sqlite")
    passed = _check(store, lambda: [])
    assert passed.status == "done"
    assert passed.outputs["verify"] == {"verified": True}


def test_an_empty_reason_is_a_failed_check_that_runs_once(tmp_path: Path) -> None:
    store = str(tmp_path / "empty.sqlite")
    calls: list[int] = []

    def verify() -> str:
        calls.append(1)
        return ""

    failed = _check(store, verify)
    assert failed.status == "failed"
    assert failed.reason == "verify failed: unnamed reason"
    assert calls == [1]
    assert run_status(store, _RUN).status == "failed"
    assert [e["reasons"] for e in _events(store, "check_failed")] == [["unnamed reason"]]


def test_a_check_that_returns_no_verdict_runs_once(tmp_path: Path) -> None:
    store = str(tmp_path / "bad.sqlite")
    calls: list[int] = []

    def verify() -> dict:
        calls.append(1)
        return {"ok": True}

    with pytest.raises(CheckVerdictError, match="must return None, True, False"):
        _check(store, verify)
    assert calls == [1]
    assert isinstance(CheckVerdictError("x"), TypeError)
    assert run_status(store, _RUN).status == "failed"
