"""R9: an operator steers an onboarding run over HTTP, and every move is on record.

A retry of run ``sam`` leaves every row of ``sam:laptop``: no read of a run sees a longer run's.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from tests.fake_systems import FakeAccounts, FakeChat, FakeHR, FakeTickets
from tests.support import request_of

from keel import App, Step, Tool, UnknownRun, approve, run, run_report, signal
from keel.errors import RetryRefused
from keel.ops.actions import retry_from
from keel.ops.learning import recording
from keel.ops.readmodel import run_money, waiting_on
from keel.runtime.drain import clear_drain
from keel.runtime.keys import CONTROL_SUFFIXES
from keel.serve.app import Call, Service
from keel.store.db import Store
from keel.store.events import Event, EventLog
from keel.store.readonly import open_readonly

os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_TOKEN = "operator-secret"
_AUTH = {"Authorization": f"Bearer {_TOKEN}"}


class _Onboarding:
    def __init__(self, root: Path) -> None:
        self.hr = FakeHR(root / "hr.json", {"h-1": {"name": "Sam Lee", "manager": "m-9"}})
        self.tickets = FakeTickets(root / "tickets.json")
        self.accounts = FakeAccounts(root / "accounts.json")
        self.chat = FakeChat(root / "chat.json")
        self.manager_field = "mgr"  # the config slip: the HR field is "manager"

    def task(self, call: Call):
        hire = self.hr.read_hire("h-1")

        def notify() -> dict:
            return self.chat.send(hire.get(self.manager_field, "nobody"), "Sam starts Monday")

        def verify() -> list[str]:
            problems = []
            if len(self.tickets.tickets()) != 1:
                problems.append("expected exactly one laptop ticket")
            if self.accounts.find("h-1") is None:
                problems.append("admin access was not granted")
            if not any(m["to"] == "m-9" for m in self.chat.messages()):
                problems.append("manager m-9 was not messaged")
            return problems

        return run(
            name="onboard",
            goal="Onboard Sam Lee",
            steps=(
                Step("open_ticket", tool="open_ticket", system="tickets"),
                Step("admin_ok", approval=True),
                Step("grant_admin", tool="grant_admin", system="accounts"),
                Step("notify", tool="notify", system="chat"),
                Step("verify", tool="verify", system="chat", access="read", check=True),
            ),
            tools=(
                Tool("open_ticket", lambda: self.tickets.create("Laptop for Sam Lee")),
                Tool("grant_admin", lambda: self.accounts.create("sam@x", ref="h-1")),
                Tool("notify", notify),
                Tool("verify", verify),
            ),
            store=call.store,
            model=lambda step: step.goal,
            run_id=call.run_id,
            spend_cap=call.spend_cap,
            schema=call.schema,
            lease_seconds=call.lease_seconds,
            tool_allow={"tickets", "accounts", "chat"},
        )


def _http(base: str, path: str, body: dict | None = None, auth: bool = True) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        base + path, data=data, method="GET" if data is None else "POST"
    )
    if data is not None:
        request.add_header("Content-Type", "application/json")
    if auth:
        for key, value in _AUTH.items():
            request.add_header(key, value)
    try:
        with _OPENER.open(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, json.loads(exc.read())


@contextlib.contextmanager
def _serving(tmp_path: Path, onboarding: _Onboarding, **kwargs):
    """Serve the onboarding task and yield its base URL."""

    tasks = {"onboard": onboarding.task}
    service = Service(str(tmp_path / "serve.sqlite"), token=_TOKEN, tasks=tasks, **kwargs)
    _host, port = service.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        service.stop()
        clear_drain()


def _asked(base: str, run_id: str) -> str:
    """The id of the request the run waits on, as a person reads it before deciding."""

    on = _http(base, f"/runs/{run_id}")[1].get("waiting_on") or {}
    return str(on.get("request") or "000000000000")


def _start(base: str, run_id: str = "onboard-1") -> tuple[int, dict]:
    return _http(base, "/runs", {"task": "onboard", "run_id": run_id, "input": {}})


def test_approve_then_retry_from_a_step_over_http_with_an_audit_trail(tmp_path: Path) -> None:
    onboarding = _Onboarding(tmp_path)
    with _serving(tmp_path, onboarding) as base:
        code, body = _start(base)
        assert (code, body["status"]) == (202, "waiting")
        asked = _asked(base, "onboard-1")
        assert body["waiting_on"] == {
            "step": "admin_ok",
            "kind": "approval",
            "deadline": None,
            "request": asked,
        }
        assert _http(base, "/runs/onboard-1")[1]["status"] == "waiting"

        assert _http(base, "/runs/onboard-1/approve", {"step": "admin_ok"})[0] == 400
        # A decision names the request it was made on: 400 without it.
        assert _http(base, "/runs/onboard-1/approve", {"step": "admin_ok", "by": "it"})[0] == 400
        wrong = {"step": "admin", "by": "it", "request": asked}
        code, refused = _http(base, "/runs/onboard-1/approve", wrong)
        assert (code, refused["error"]) == (409, "Refused")
        assert _http(base, "/runs/onboard-1/retry", {"step": "notify", "by": "ops"})[0] == 409
        code, approved = _http(
            base,
            "/runs/onboard-1/approve",
            {"step": "admin_ok", "by": "it-lead", "note": "engineer role", "request": asked},
        )
        assert code == 200
        assert (approved["decision"], approved["by"], approved["step"]) == (
            "approve",
            "it-lead",
            "admin_ok",
        )

        code, failed = _start(base)
        assert (code, failed["status"]) == (409, "failed")
        assert failed["reason"] == "verify failed: manager m-9 was not messaged"
        assert _http(base, "/runs/onboard-1")[1]["status"] == "failed"

        onboarding.manager_field = "manager"
        code, queued = _http(
            base,
            "/runs/onboard-1/retry",
            {"step": "notify", "by": "ops-oncall", "note": "fixed manager field"},
        )
        assert code == 200
        assert (queued["step"], queued["by"]) == ("notify", "ops-oncall")
        assert _http(base, "/runs/onboard-1")[1]["status"] == "queued"

        code, done = _start(base)
        assert code == 200
        assert done["outputs"]["verify"] == {"verified": True}
        assert len(onboarding.tickets.tickets()) == 1
        assert len(onboarding.accounts.accounts()) == 1
        assert [m["to"] for m in onboarding.chat.messages()] == ["nobody", "m-9"]

        code, report = _http(base, "/runs/onboard-1/report")
        assert code == 200
        assert report["status"] == "done"
        actions = [
            (e["value"]["action"], e["value"]["by"], e["value"]["step"], e["value"]["note"])
            for e in report["events"]
            if e["field"] == "operator_action"
        ]
        assert actions == [
            ("approve", "it-lead", "admin_ok", "engineer role"),
            ("retry", "ops-oncall", "notify", "fixed manager field"),
        ]
        assert all(e["at"] for e in report["events"])
        assert _http(base, "/runs/nobody/report")[0] == 404


def test_a_cancel_records_who_sent_it(tmp_path: Path) -> None:
    onboarding = _Onboarding(tmp_path)
    with _serving(tmp_path, onboarding) as base:
        assert _start(base, "onboard-2")[0] == 202
        code, body = _http(
            base, "/runs/onboard-2/cancel", {"by": "hr-admin", "note": "offer withdrawn"}
        )
        assert (code, body["status"]) == (200, "cancelled")
        report = _http(base, "/runs/onboard-2/report")[1]
        assert report["status"] == "cancelled"
        cancel = [e["value"] for e in report["events"] if e["field"] == "operator_action"]
        assert [(c["action"], c["by"], c["note"]) for c in cancel] == [
            ("cancel", "hr-admin", "offer withdrawn")
        ]
        body = {"step": "admin_ok", "by": "it", "request": _asked(base, "onboard-2")}
        code, _ = _http(base, "/runs/onboard-2/approve", body)
        assert code == 409
        assert onboarding.accounts.accounts() == []


def test_a_deny_over_http_stops_the_run_before_the_grant_and_records_who(tmp_path: Path) -> None:
    onboarding = _Onboarding(tmp_path)
    with _serving(tmp_path, onboarding) as base:
        assert _start(base, "onboard-3")[0] == 202
        code, denied = _http(
            base,
            "/runs/onboard-3/deny",
            {
                "step": "admin_ok",
                "by": "it-lead",
                "note": "contractor, no admin",
                "request": _asked(base, "onboard-3"),
            },
        )
        assert code == 200
        assert (denied["decision"], denied["by"], denied["step"]) == ("deny", "it-lead", "admin_ok")
        assert denied["at"]

        for _ in range(2):
            code, body = _start(base, "onboard-3")
            assert (code, body["status"]) == (403, "denied")
        assert onboarding.accounts.accounts() == []
        assert onboarding.chat.messages() == []

        report = _http(base, "/runs/onboard-3/report")[1]
        assert report["status"] == "denied"
        actions = [e["value"] for e in report["events"] if e["field"] == "operator_action"]
        assert [(a["action"], a["by"], a["step"], a["note"]) for a in actions] == [
            ("deny", "it-lead", "admin_ok", "contractor, no admin")
        ]
        body = {"step": "admin_ok", "by": "it", "request": _asked(base, "onboard-3")}
        code, _ = _http(base, "/runs/onboard-3/approve", body)
        assert code == 409


def test_every_operator_route_needs_the_token(tmp_path: Path) -> None:
    onboarding = _Onboarding(tmp_path)
    with _serving(tmp_path, onboarding) as base:
        assert _start(base)[0] == 202
        for verb in ("approve", "deny", "retry", "cancel"):
            body = {"step": "admin_ok", "by": "intruder"}
            assert _http(base, f"/runs/onboard-1/{verb}", body, auth=False)[0] == 401
        assert _http(base, "/runs/onboard-1/report", auth=False)[0] == 401
        assert _http(base, "/runs/onboard-1")[1]["status"] == "waiting"


def test_the_queue_parks_the_run_and_an_approval_lets_it_finish(tmp_path: Path) -> None:
    onboarding = _Onboarding(tmp_path)
    onboarding.manager_field = "manager"
    with _serving(tmp_path, onboarding, queue=True, lease_seconds=2) as base:
        assert _start(base)[0] == 202
        _until(base, "waiting")
        body = {"step": "admin_ok", "by": "it-lead", "request": _asked(base, "onboard-1")}
        code, _ = _http(base, "/runs/onboard-1/approve", body)
        assert code == 200
        assert _restart(base) == 202
        _until(base, "done")
        assert len(onboarding.accounts.accounts()) == 1
        assert len(onboarding.tickets.tickets()) == 1


def test_the_queue_starts_a_parked_run_once_until_it_is_posted_again(tmp_path: Path) -> None:
    onboarding = _Onboarding(tmp_path)
    onboarding.manager_field = "manager"
    attempts: list[float] = []
    task = onboarding.task

    def counted(call):
        attempts.append(time.monotonic())
        return task(call)

    onboarding.task = counted
    with _serving(tmp_path, onboarding, queue=True, lease_seconds=2) as base:
        assert _start(base)[0] == 202
        _until(base, "waiting")
        time.sleep(1.5)
        assert len(attempts) == 1


def _restart(base: str) -> int:
    # The worker can hold the run lock a moment after the status reads "waiting": 409 LeaseHeld.
    deadline = time.monotonic() + 15
    while True:
        code, body = _start(base)
        if code != 409 or body.get("error") != "LeaseHeld" or time.monotonic() > deadline:
            return code
        time.sleep(0.05)


def _until(base: str, word: str) -> None:
    deadline = time.monotonic() + 15
    seen = None
    while time.monotonic() < deadline:
        seen = _http(base, "/runs/onboard-1")[1].get("status")
        if seen == word:
            return
        time.sleep(0.05)
    raise AssertionError(f"status stayed {seen}, wanted {word}")


def test_a_retried_model_step_asks_the_model_again_and_keeps_both_charges(tmp_path) -> None:
    store = str(tmp_path / "draft.sqlite")
    hr = FakeHR(tmp_path / "hr.json", {"h-1": {"name": "Sam Lee"}})
    draft = {"text": "Welcome, Sam!"}

    def go():
        return run(
            name="welcome",
            goal="Write the welcome note",
            steps=(
                Step("read_hire", tool="read_hire", system="hr", access="read"),
                Step("write"),
                Step("verify", tool="verify", system="hr", access="read", check=True),
            ),
            tools=(
                Tool("read_hire", lambda: hr.read_hire("h-1")),
                Tool("verify", lambda prior: "Lee" in prior["write"]["text"]),
            ),
            store=store,
            model=lambda step: draft["text"],
            run_id="welcome-1",
            tool_allow={"hr:read"},
            call_cost=0.01,
            spend_cap=1.0,
        )

    assert go().status == "failed"
    retry_from(store, "welcome-1", "write", by="ops")
    draft["text"] = "Welcome, Sam Lee!"
    result = go()
    assert result.outputs["write"] == {"text": "Welcome, Sam Lee!"}
    assert hr.calls() == ["read:h-1"]
    reader = open_readonly(store)
    try:
        assert run_money(reader, "welcome-1").settled_usd == pytest.approx(0.02)
        assert waiting_on(reader, "welcome-1") is None  # a done run waits on nothing
    finally:
        reader.close()


def _stopped_run(store: str, keys: tuple[str, ...]) -> None:
    db = Store(store)
    try:
        with db.transaction() as conn:
            for key in keys:
                conn.execute(
                    "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                    "VALUES (?, '', 'completed', '{}', '2026-01-01T00:00:00+00:00')",
                    (key,),
                )
    finally:
        db.close()


def _keys(store: str) -> set[str]:
    db = Store(store)
    try:
        return {row["key"] for row in db.fetchall("SELECT key FROM idempotency")}
    finally:
        db.close()


def test_a_retry_from_a_step_that_only_prefixes_another_is_refused(tmp_path: Path) -> None:
    store = str(tmp_path / "prefix.sqlite")
    _stopped_run(store, ("r1:abc", "r1:failed"))
    with pytest.raises(RetryRefused, match="has no step a"):
        retry_from(store, "r1", "a", by="ops")
    assert _keys(store) == {"r1:abc", "r1:failed"}
    retry_from(store, "r1", "abc", by="ops")
    assert "r1:retry_from" in _keys(store)


@pytest.mark.parametrize("name", ["wait", "signal"])
def test_a_step_named_like_a_key_namespace_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match=f"step name {name!r} is reserved"):
        App(name="t", goal="g", steps=(Step(name),), tools=(), store="unused.sqlite")


def test_a_retry_whose_audit_event_fails_changes_nothing(tmp_path: Path, monkeypatch) -> None:
    store = str(tmp_path / "atomic.sqlite")
    _stopped_run(store, ("r1:abc", "r1:failed"))

    def broken(self, event, conn=None):
        raise RuntimeError("event log down")

    monkeypatch.setattr(EventLog, "append", broken)
    with pytest.raises(RuntimeError, match="event log down"):
        retry_from(store, "r1", "abc", by="ops")
    assert _keys(store) == {"r1:abc", "r1:failed"}


def test_an_approval_whose_audit_event_fails_stores_no_decision(
    tmp_path: Path, monkeypatch
) -> None:
    store = str(tmp_path / "approve.sqlite")
    where = {"name": "t", "goal": "g", "store": store, "model": lambda step: step.goal}
    steps = (Step("admin_ok", approval=True), Step("after"))
    assert run(steps=steps, run_id="r1", **where).status == "waiting"

    def broken(self, event, conn=None):
        raise RuntimeError("event log down")

    with monkeypatch.context() as patch:
        patch.setattr(EventLog, "append", broken)
        with pytest.raises(RuntimeError, match="event log down"):
            approve(
                store, "r1", "admin_ok", by="it-lead", request=request_of(store, "r1", "admin_ok")
            )
    assert not any(key.startswith("r1:signal:") for key in _keys(store))
    approve(store, "r1", "admin_ok", by="it-lead", request=request_of(store, "r1", "admin_ok"))
    assert run(steps=steps, run_id="r1", **where).outputs["admin_ok"]["by"] == "it-lead"


def test_a_repeated_approve_over_http_is_200(tmp_path: Path) -> None:
    onboarding = _Onboarding(tmp_path)
    with _serving(tmp_path, onboarding) as base:
        assert _start(base)[0] == 202
        body = {"step": "admin_ok", "by": "it-lead", "request": _asked(base, "onboard-1")}
        code, first = _http(base, "/runs/onboard-1/approve", body)
        assert code == 200
        code, again = _http(base, "/runs/onboard-1/approve", body)
        assert (code, again) == (200, first)
        code, refused = _http(base, "/runs/onboard-1/deny", body)
        assert (code, refused["error"]) == (409, "Refused")


def _keys_under(store: str, head: str) -> list[str]:
    return sorted(key for key in _keys(store) if key.startswith(head))


def _ticket_run(store: str, tickets: FakeTickets, run_id: str):
    return run(
        name="laptop",
        goal="Order a laptop",
        steps=(
            Step("laptop", tool="open_ticket", system="tickets"),
            Step("desk", tool="open_ticket", system="tickets"),
        ),
        tools=(Tool("open_ticket", lambda: tickets.create(f"ticket for {run_id}")),),
        store=store,
        model=lambda step: step.goal,
        run_id=run_id,
        tool_allow={"tickets"},
    )


def test_recording_reads_no_control_marks(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    _ticket_run(store, FakeTickets(tmp_path / "tickets.json"), "sam")
    retry_from(store, "sam", "desk", by="ops")
    rec = recording(store, "sam")
    assert sorted(rec.outputs) == ["laptop"]
    assert not set(rec.outputs) & CONTROL_SUFFIXES


def test_a_label_stored_before_the_check_does_not_make_a_run(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    db = Store(store, policy=None)
    try:
        now = db.clock()
        EventLog(db).append(
            Event(
                event_id="ghost:label::old",
                entity="ghost",
                field="label",
                value=json.dumps({"verdict": "miss", "step": None, "by": "hr", "at": "x"}),
                effective_at=now,
                recorded_at=now,
                source="label",
            )
        )
    finally:
        db.close()
    with pytest.raises(UnknownRun):
        run_report(store, "ghost")


def test_retry_from_a_step_keeps_the_runs_other_waits(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    state = {"ok": False}
    chat = FakeChat(tmp_path / "chat.json")
    kwargs = {
        "name": "onboard",
        "goal": "g",
        "steps": (
            Step("admin_ok", approval=True),
            Step("laptop_shipped", wait=True),
            Step("notify", tool="notify", system="chat"),
            Step("verify", tool="verify", system="chat", access="read", check=True),
        ),
        "tools": (
            Tool("notify", lambda: chat.send("m-9", "Sam starts")),
            Tool("verify", lambda: state["ok"] or "not yet"),
        ),
        "store": store,
        "model": lambda step: step.goal,
        "run_id": "onboard-1",
        "tool_allow": {"chat"},
    }
    assert run(**kwargs).status == "waiting"
    asked = request_of(store, "onboard-1", "admin_ok")
    approve(store, "onboard-1", "admin_ok", by="it-lead", request=asked)
    assert run(**kwargs).status == "waiting"
    signal(store, "onboard-1", "laptop_shipped", {"tracking": "1Z"})
    assert run(**kwargs).status == "failed"
    waits = _keys_under(store, "onboard-1:wait:") + _keys_under(store, "onboard-1:signal:")
    retry_from(store, "onboard-1", "notify", by="ops")
    assert _keys_under(store, "onboard-1:wait:") + _keys_under(store, "onboard-1:signal:") == waits
    state["ok"] = True
    out = run(**kwargs)
    assert out.outputs["admin_ok"]["by"] == "it-lead"
    assert out.outputs["laptop_shipped"] == {"tracking": "1Z"}
    assert [m["to"] for m in chat.messages()] == ["m-9", "m-9"]
