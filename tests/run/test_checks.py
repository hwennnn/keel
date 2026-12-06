"""Checks run after their steps, and a crash between checks keeps no pass."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.fake_systems import FakeChat, FakeTickets
from tests.support import store_case

import keel.runtime.steps as steps
from keel import (
    BudgetExceeded,
    PermissionDenied,
    Step,
    Tool,
    render_report,
    run,
    run_report,
    run_status,
)
from keel.store.db import Store
from keel.store.idempotency import Idempotency


class _Checks:
    """A write step ``a`` and trailing checks whose verdicts the test sets by name."""

    def __init__(self, store: str, run_id: str, names: tuple[str, ...] = ("c1", "c2")) -> None:
        self.store = store
        self.run_id = run_id
        self.names = names
        self.verdicts: dict[str, object] = {}
        self.called: list[str] = []
        self.allow: set[str] = {"s"}

    def _tool(self, name: str) -> Tool:
        def fn():
            self.called.append(name)
            verdict = self.verdicts.get(name, True)
            if isinstance(verdict, BaseException):
                raise verdict
            return verdict() if callable(verdict) else verdict

        return Tool(name, fn)

    def steps(self) -> tuple[Step, ...]:
        return (
            Step("a", tool="a", system="s"),
            *(Step(name, tool=name, system="s", access="read", check=True) for name in self.names),
        )

    def run(self, **kwargs):
        self.called.clear()
        kwargs.setdefault("steps", self.steps())
        return run(
            name="t",
            goal="g",
            tools=(Tool("a", lambda: {"ok": 1}), *(self._tool(name) for name in self.names)),
            store=self.store,
            run_id=self.run_id,
            tool_allow=self.allow,
            **kwargs,
        )


def _failed_mark(store: str, run_id: str) -> dict | None:
    with Store(store, policy=None) as db:
        row = db.fetchone("SELECT result FROM idempotency WHERE key = ?", (f"{run_id}:failed",))
    return None if row is None else json.loads(row["result"])


@pytest.mark.parametrize(
    ("first", "then"),
    [
        pytest.param({"c1": "ticket missing"}, {"c2": "account gone"}, id="after-the-failed-check"),
        pytest.param(
            {"c2": "account gone"}, {"c1": "ticket missing"}, id="before-the-failed-check"
        ),
    ],
)
def test_a_pass_from_a_failed_run_is_checked_again(
    tmp_path: Path, backend: str, first: dict, then: dict
) -> None:
    case = _Checks(*store_case(tmp_path, backend, "stale"))
    case.verdicts = first
    assert case.run().status == "failed"

    # The fix for one check broke what the other reads.
    case.verdicts = then
    result = case.run()

    assert case.called == ["c1", "c2"]
    assert (result.status, result.failed_steps) == ("failed", tuple(then))
    assert run_status(case.store, case.run_id).status == "failed"


def test_a_crash_between_trailing_checks_keeps_no_pass(tmp_path: Path, backend: str) -> None:
    case = _Checks(*store_case(tmp_path, backend, "crash"), names=("c1", "c2", "c3"))
    case.verdicts = {"c1": "ticket missing", "c3": KeyboardInterrupt()}
    with pytest.raises(KeyboardInterrupt):
        case.run()
    assert case.called == ["c1", "c2", "c3"]

    case.verdicts = {"c2": "account gone"}
    result = case.run()

    assert case.called == ["c1", "c2", "c3"]
    assert result.failed_steps == ("c2",)


def test_checks_that_all_pass_are_not_read_again(tmp_path: Path, backend: str) -> None:
    case = _Checks(*store_case(tmp_path, backend, "pass"))
    assert case.run().status == "done"

    result = case.run()

    assert case.called == []
    assert result.status == "done"
    assert result.replayed == ("a", "c1", "c2")


def test_a_check_that_raises_is_a_failed_check_and_the_rest_run(
    tmp_path: Path, backend: str
) -> None:
    case = _Checks(*store_case(tmp_path, backend, "raises"), names=("c1", "c2", "c3"))
    case.verdicts = {
        "c1": "ticket missing",
        "c2": RuntimeError("directory is down"),
        "c3": "manager not messaged",
    }

    result = case.run()

    assert case.called == ["c1", "c2", "c3"]
    assert result.status == "failed"
    assert result.failed_steps == ("c1", "c2", "c3")
    report = run_report(case.store, case.run_id)
    assert report["status"] == "failed"
    assert report["failed"]["checks"] == [
        {"step": "c1", "reasons": ["ticket missing"]},
        {"step": "c2", "reasons": ["raised RuntimeError: directory is down"]},
        {"step": "c3", "reasons": ["manager not messaged"]},
    ]
    tries = {step["name"]: step["attempts"] for step in report["steps"]}
    assert [(t["outcome"], t["error"]) for t in tries["c2"]] == [("error", "RuntimeError")]


def test_a_refused_check_refuses_the_start_and_the_report_agrees_with_the_status(
    tmp_path: Path, backend: str
) -> None:
    case = _Checks(*store_case(tmp_path, backend, "refused"), names=("c1", "c2", "c3"))
    case.verdicts = {"c1": "ticket missing"}
    steps = (
        *case.steps()[:2],
        Step("c2", tool="c2", system="hr", access="read", check=True),
        case.steps()[3],
    )

    with pytest.raises(PermissionDenied):
        case.run(steps=steps)

    # Grants are checked when the run opens, so the check before the refused one did not run.
    assert case.called == []
    report = run_report(case.store, case.run_id)
    assert report["status"] == "denied"
    assert report["failed"] is None


def test_a_cap_refusal_in_a_check_keeps_the_checks_that_failed(
    tmp_path: Path, backend: str
) -> None:
    case = _Checks(*store_case(tmp_path, backend, "cap"), names=("c1", "c2", "c3"))
    case.verdicts = {"c1": "ticket missing", "c2": BudgetExceeded("over the cap")}

    with pytest.raises(BudgetExceeded):
        case.run()

    assert case.called == ["c1", "c2"]
    failed = run_report(case.store, case.run_id)["failed"]
    assert failed["step"] == "c2"
    assert failed["error"] == "BudgetExceeded"
    assert failed["checks"] == [{"step": "c1", "reasons": ["ticket missing"]}]


def test_the_failed_mark_caps_each_checks_reasons(tmp_path: Path, backend: str) -> None:
    case = _Checks(*store_case(tmp_path, backend, "caps"))
    case.verdicts = {"c1": ["x" * 5000] * 30, "c2": ["y" * 5000] * 30}

    assert case.run().status == "failed"

    mark = _failed_mark(case.store, case.run_id)
    assert [len(check["reasons"]) for check in mark["checks"]] == [20, 20]
    assert {len(r) for check in mark["checks"] for r in check["reasons"]} == {500}
    assert len(json.dumps(mark)) < 40_000


class _DropOnce:
    """Raise a dropped connection from the next call of a store method on the run's thread.

    ``method`` replaces the real one on its class. The lease heartbeat runs on its own thread
    and keeps the real method.
    """

    def __init__(self, real: Callable[..., Any]) -> None:
        self.armed = False
        self.raised = 0

        def method(*args: Any, **kwargs: Any) -> Any:
            if self.armed and threading.current_thread() is threading.main_thread():
                self.armed = False
                self.raised += 1
                raise ConnectionError("server closed the connection unexpectedly")
            return real(*args, **kwargs)

        self.method = method


def test_a_dropped_connection_after_a_failed_verdict_does_not_replace_its_reasons(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The verdict is stored under the claim the check holds; nothing reads the store before."""

    case = _Checks(*store_case(tmp_path, backend, "verdict-kept"), names=("c1",))
    renew = _DropOnce(Idempotency.renew)
    monkeypatch.setattr(Idempotency, "renew", renew.method)

    def missing() -> list[str]:
        renew.armed = True
        return ["account a-17 is missing from the directory"]

    case.verdicts = {"c1": missing}
    result = case.run()

    assert (result.status, result.reason) == (
        "failed",
        "c1 failed: account a-17 is missing from the directory",
    )
    assert _failed_mark(case.store, case.run_id)["reasons"] == [
        "account a-17 is missing from the directory"
    ]


def test_a_dropped_connection_while_storing_a_failed_check_raises_the_store_error(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store error reaches the caller and is stored as no check's reason.

    The claim is dropped, so the next start reads the system again and stores its verdict.
    """

    case = _Checks(*store_case(tmp_path, backend, "verdict-store-error"), names=("c1",))
    require = _DropOnce(steps._Claimed.require)
    monkeypatch.setattr(steps._Claimed, "require", require.method)

    def missing() -> list[str]:
        require.armed = require.raised == 0
        return ["account a-17 is missing from the directory"]

    case.verdicts = {"c1": missing}
    with pytest.raises(ConnectionError):
        case.run()
    assert require.raised == 1
    assert _failed_mark(case.store, case.run_id) is None

    result = case.run()

    assert case.called == ["c1"]
    assert (result.status, result.reason) == (
        "failed",
        "c1 failed: account a-17 is missing from the directory",
    )


class _Onboarding:
    def __init__(self, tmp_path: Path) -> None:
        self.store = str(tmp_path / "run.sqlite")
        self.tickets = FakeTickets(tmp_path / "tickets.json")
        self.chat = FakeChat(tmp_path / "chat.json")
        self.checked: list[str] = []

    def _check(self, name: str, reasons: Callable[[], list[str]]) -> Tool:
        def fn() -> list[str]:
            self.checked.append(name)
            return reasons()

        return Tool(f"{name}_ok", fn)

    def _no_ticket(self) -> list[str]:
        found = any(t["title"] == "Laptop for Sam Lee" for t in self.tickets.tickets())
        return [] if found else ["no laptop ticket for Sam Lee"]

    def _no_message(self) -> list[str]:
        sent = any(m["to"] == "m-9" for m in self.chat.messages())
        return [] if sent else ["manager m-9 was not messaged"]

    def run(self, *steps: Step):
        def checks(name: str, system: str) -> Step:
            return Step(f"{name}_ok", tool=f"{name}_ok", system=system, access="read", check=True)

        steps = steps or (
            Step("open_ticket", tool="open_ticket", system="tickets"),
            Step("notify", tool="notify", system="chat"),
            checks("ticket", "tickets"),
            checks("account", "chat"),
            checks("chat", "chat"),
        )
        tools = (
            Tool("open_ticket", lambda: self.tickets.create("Laptop for nobody")),
            Tool("notify", lambda: self.chat.send("nobody", "Welcome Sam")),
            self._check("ticket", self._no_ticket),
            self._check("account", lambda: []),
            self._check("chat", self._no_message),
        )
        return run(
            name="onboard",
            goal="Onboard Sam Lee",
            steps=steps,
            tools=tools,
            store=self.store,
            run_id="onboard-1",
            tool_allow={"tickets", "chat"},
        )


def test_every_trailing_check_runs_after_one_fails_and_a_fixed_run_finishes(
    tmp_path: Path,
) -> None:
    onboarding = _Onboarding(tmp_path)

    result = onboarding.run()

    assert onboarding.checked == ["ticket", "account", "chat"]
    assert result.status == "failed"
    assert result.failed_steps == ("ticket_ok", "chat_ok")
    assert result.reason == (
        "ticket_ok failed: no laptop ticket for Sam Lee; "
        "chat_ok failed: manager m-9 was not messaged"
    )
    assert result.outputs["account_ok"] == {"verified": True}
    assert run_status(onboarding.store, "onboard-1").status == "failed"
    report = run_report(onboarding.store, "onboard-1")
    assert report["failed"]["checks"] == [
        {"step": "ticket_ok", "reasons": ["no laptop ticket for Sam Lee"]},
        {"step": "chat_ok", "reasons": ["manager m-9 was not messaged"]},
    ]
    page = render_report(report)
    assert "- ticket_ok: no laptop ticket for Sam Lee" in page
    assert "- chat_ok: manager m-9 was not messaged" in page

    onboarding.tickets.create("Laptop for Sam Lee")
    onboarding.chat.send("m-9", "Welcome Sam")
    onboarding.checked.clear()
    fixed = onboarding.run()

    assert fixed.status == "done"
    assert onboarding.checked == ["ticket", "account", "chat"]
    assert run_report(onboarding.store, "onboard-1")["failed"] is None


def test_a_check_before_a_later_step_still_stops_the_run(tmp_path: Path) -> None:
    onboarding = _Onboarding(tmp_path)
    check = dict(access="read", check=True)

    result = onboarding.run(
        Step("ticket_ok", tool="ticket_ok", system="tickets", **check),
        Step("notify", tool="notify", system="chat"),
        Step("chat_ok", tool="chat_ok", system="chat", **check),
    )

    assert result.failed_steps == ("ticket_ok",)
    assert onboarding.checked == ["ticket"]
    assert onboarding.chat.messages() == []
