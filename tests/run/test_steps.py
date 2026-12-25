"""Steps: when, until, model, input, retries and the tries each one lists."""

import contextlib
import copy
import json
import re
import subprocess
import sys
import textwrap
import threading
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from tests.fake_systems import FakeAccounts, FakeChat, FakeHR
from tests.left_by_0_1 import store_reply
from tests.race import Worker
from tests.serve_support import _bearer, _call, _post, _start
from tests.support import asked_request, expire_spend, request_of, store_case, wait_until

from keel import (
    App,
    BudgetExceeded,
    FakeLLM,
    PermissionDenied,
    Policy,
    Retry,
    RunResult,
    ScriptedTurn,
    Step,
    StepInput,
    Tool,
    approve,
    current_attempt,
    current_credential,
    current_step_key,
    deny,
    durable_tool,
    recording,
    render_report,
    retry_from,
    run,
    run_report,
    run_status,
    signal,
    wrap,
)
from keel._clock import override_clock, with_retry_clock
from keel.errors import Fenced, LeaseHeld, StoreUnavailable
from keel.llm.retry import CallError, RetryPolicy
from keel.llm.types import Completion, CompletionRequest, Message
from keel.ops.approval import ApprovedForOtherArguments
from keel.ops.cli import main as runs_main
from keel.ops.tick import start_run
from keel.runtime import run as run_module
from keel.runtime import steps as steps_module
from keel.runtime.control import record_cap
from keel.runtime.drain import clear_drain
from keel.runtime.model_step import RunCrash, _crash_at
from keel.runtime.tasks import result_body
from keel.serve.app import Call, Service
from keel.spend.ledger import SpendLedger
from keel.spend.pricing import cost_usd
from keel.store.db import Store
from keel.store.events import Event, EventLog
from keel.store.readonly import open_readonly

_TOKEN = "tok-chat-7d1e44"


class _NoSleep:
    def __init__(self) -> None:
        self.slept: list[float] = []

    def time(self) -> float:
        return 0.0

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)


def _tries(store: str, run_id: str, step: str) -> list[dict]:
    """The tries the report lists for ``step``; none for a step it does not list yet."""

    report = run_report(store, run_id)
    return next((s["attempts"] for s in report["steps"] if s["name"] == step), [])


def _causes(store: str, run_id: str, step: str) -> list[tuple[str, str]]:
    return [(t["cause"], t["outcome"]) for t in _tries(store, run_id, step)]


def _onboard(store: str, steps: tuple[Step, ...], **extra):
    """An ``onboard-1`` run of ``steps``; ``extra`` adds tools, models and caps."""

    given = {"run_id": "onboard-1", **extra}
    return run(name="onboard", goal="Onboard Sam Lee", steps=steps, store=store, **given)


def _expire_claims(store: str, run_id: str | None = None) -> None:
    """Every step claim still in progress (of ``run_id``, or of any run) looks long run out."""

    sql = "UPDATE idempotency SET lease_expires_at = ? WHERE status = 'in_progress'"
    args: tuple = ("1970-01-01T00:00:00+00:00",)
    if run_id is not None:
        sql += " AND substr(key, 1, ?) = ?"
        args += (len(run_id) + 1, f"{run_id}:")
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(sql, args)


def _failed_mark(store: str, run_id: str) -> dict | None:
    """The stored ``{run}:failed`` mark itself, whatever status the run reads."""

    with Store(store, policy=None) as db:
        row = db.fetchone("SELECT result FROM idempotency WHERE key = ?", (f"{run_id}:failed",))
    return None if row is None else json.loads(row["result"])


class _Flaky:
    provider = "openai"
    model = "gpt-5-mini"

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    async def complete(self, request: CompletionRequest) -> Completion:
        self.calls += 1
        if self.calls <= self.failures:
            raise CallError(f"down {self.calls}", status=500 + self.calls, kind="server")
        return Completion(content="ok", input_tokens=2, output_tokens=1)


@pytest.mark.asyncio
async def test_a_model_turn_lists_its_failed_tries_whether_or_not_it_answered(
    tmp_path: Path,
) -> None:
    request = CompletionRequest(messages=[Message(role="user", content="hi")], step="turn-1")

    async def turn(name: str, failures: int, attempts: int) -> tuple[str, list[dict]]:
        store = str(tmp_path / f"{name}.sqlite")
        policy = RetryPolicy(max_attempts=attempts, base_delay=0)
        flaky = _Flaky(failures)
        with wrap(flaky, spend_cap=1, store=store, run_id="r", retry_policy=policy) as wrapped:
            with contextlib.suppress(CallError):
                await wrapped.complete(request)
        return render_report(run_report(store, "r")), _tries(store, "r", "turn-1")

    page, tries = await turn("answered", failures=2, attempts=3)
    assert [(one["cause"], one["outcome"], one.get("message")) for one in tries] == [
        ("first", "error", "down 1"),
        ("retry", "error", "down 2"),
        ("retry", "done", None),
    ]
    assert all(one["error"] == "CallError" for one in tries[:2])
    assert "down 2" in page

    page, tries = await turn("never", failures=5, attempts=2)
    assert [(one["outcome"], one["message"]) for one in tries] == [
        ("error", "down 1"),
        ("error", "down 2"),
    ]
    assert "down 2" in page


def test_a_tool_s_earlier_failed_tries_keep_their_own_errors(tmp_path: Path) -> None:
    path = str(tmp_path / "keel.sqlite")
    raised = [ValueError("bad input"), TimeoutError("too slow")]

    def lookup() -> str:
        if raised:
            raise raised.pop(0)
        return "ok"

    record_cap(path, "r", 1.0)
    retry = Retry(max_attempts=3, backoff=0, retry_on=(ValueError, TimeoutError))
    retry = with_retry_clock(retry, _NoSleep())
    assert durable_tool(lookup, store=path, run_id="r", name="lookup", retry=retry)() == "ok"
    tries = _tries(path, "r", "tool:lookup:0")
    assert [(one["outcome"], one.get("error"), one.get("message")) for one in tries] == [
        ("error", "ValueError", "bad input"),
        ("error", "TimeoutError", "too slow"),
        ("done", None, None),
    ]


def _notify_run(store: str, send, *, model=lambda step: "Welcome, Sam!"):
    steps = (Step("welcome"), Step("notify", tool="send", system="chat"))
    given = {"tools": (Tool("send", send),), "tool_allow": {"chat"}, **_CREDENTIALS}
    return _onboard(store, steps, model=model, **given)


def _no_manager() -> dict:
    raise KeyError("read_hire.manager")


_NO_MANAGER_FAILURE = {
    "step": "notify",
    "error": "KeyError",
    "message": "'read_hire.manager'",
    "reasons": [],
    "checks": [],
}


def test_a_tool_error_is_stored_with_its_step_and_message(tmp_path: Path, capsys) -> None:
    store = str(tmp_path / "run.sqlite")
    with pytest.raises(KeyError) as raised:
        _notify_run(store, _no_manager)

    assert raised.value.args == ("read_hire.manager",)
    assert any("step 'notify'" in note for note in raised.value.__notes__)
    status = run_status(store, "onboard-1")
    assert (status.status, status.failed) == ("failed", True)
    report = run_report(store, "onboard-1")
    assert report["failed"] == _NO_MANAGER_FAILURE
    assert report["steps"][1]["attempts"][0]["message"] == "'read_hire.manager'"
    page = render_report(report)
    assert "## Why the run is not done\n\n- notify raised KeyError: 'read_hire.manager'" in page
    assert "failed with KeyError: 'read_hire.manager'" in page
    assert runs_main(["report", "onboard-1", "--store", store]) == 0
    assert "notify raised KeyError: 'read_hire.manager'" in capsys.readouterr().out
    assert runs_main(["show", "onboard-1", "--store", store]) == 0
    assert "failed notify: KeyError: 'read_hire.manager'" in capsys.readouterr().out
    assert runs_main(["show", "onboard-1", "--store", store, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["failed"]["step"] == "notify"

    # The stored failure goes when the run is fixed.
    chat = FakeChat(tmp_path / "chat.json")
    assert _notify_run(store, lambda: chat.send("m-9", "Sam starts Monday")).status == "done"
    assert run_status(store, "onboard-1").failed is False
    assert run_report(store, "onboard-1")["failed"] is None
    assert _causes(store, "onboard-1", "notify") == [("first", "error"), ("run_again", "done")]


def test_a_credential_in_the_error_message_is_not_stored(tmp_path: Path) -> None:
    store = str(tmp_path / "run.sqlite")

    def send() -> dict:
        raise PermissionError(f"chat refused token {current_credential()}")

    with pytest.raises(PermissionError):
        _notify_run(store, send)

    report = run_report(store, "onboard-1")
    assert report["failed"]["message"] == "chat refused token [redacted]"
    assert _TOKEN not in json.dumps(report, default=str)
    raw = b"".join(path.read_bytes() for path in tmp_path.glob("run.sqlite*"))
    assert _TOKEN.encode() not in raw


def test_a_failed_check_and_a_timed_out_wait_name_their_step(tmp_path: Path) -> None:
    def start(name: str, step: Step):
        tools = (Tool("verify", lambda: "manager m-9 was not messaged"),)
        return _onboard(
            str(tmp_path / f"{name}.sqlite"), (step,), tools=tools, tool_allow={"chat:read"}
        )

    check = Step("verify", tool="verify", system="chat", access="read", check=True)
    checked = start("check", check)
    assert (checked.status, checked.failed_steps) == ("failed", ("verify",))
    waited = start("wait", Step("laptop_shipped", wait=True, timeout=0))
    assert (waited.status, waited.failed_steps) == ("failed", ("laptop_shipped",))
    failed = run_report(str(tmp_path / "wait.sqlite"), "onboard-1")["failed"]
    assert (failed["step"], failed["error"]) == ("laptop_shipped", "WaitTimedOut")


def test_the_http_service_shows_the_failed_step_and_message(tmp_path: Path) -> None:
    def task(call: Call):
        return _notify_run(call.store, _no_manager)

    def get(url: str) -> tuple[int, dict]:
        code, raw = _call(url, headers=auth, timeout=10)
        return code, json.loads(raw)

    service, base = _start(tmp_path, token="operator-secret", tasks={"onboard": task})
    auth = _bearer("operator-secret")
    try:
        posted = _post(base, {"task": "onboard", "run_id": "onboard-1"}, timeout=10, headers=auth)
        assert posted[0] == 500
        code, status = get(f"{base}/runs/onboard-1")
        assert (code, status["status"], status["failed"]) == (200, "failed", _NO_MANAGER_FAILURE)
        assert get(f"{base}/runs/onboard-1/report")[1]["failed"]["step"] == "notify"
    finally:
        service.stop()
        clear_drain()


def _retried_steps(tmp_path: Path, manager_field: str, hr_failures: list | None = None):
    """A run whose hr read may time out, whose notify reads ``manager_field`` and is checked."""

    hr = FakeHR(tmp_path / "hr.json", {"h-1": {"name": "Sam Lee", "manager": "m-9"}})
    chat = FakeChat(tmp_path / "chat.json")

    def read_hire() -> dict:
        if hr_failures:
            raise hr_failures.pop()
        return hr.read_hire("h-1")

    def notify(prior: dict) -> dict:
        return chat.send(prior["read_hire"].get(manager_field, "nobody"), prior["welcome"]["text"])

    def verify() -> list[str]:
        sent = any(m["to"] == "m-9" for m in chat.messages())
        return [] if sent else ["manager m-9 was not messaged"]

    retry = Retry(max_attempts=2)
    steps = (
        Step("read_hire", tool="read_hire", system="hr", access="read", retry=retry),
        Step("welcome"),
        Step("notify", tool="notify", system="chat"),
        Step("verify", tool="verify", system="chat", access="read", check=True),
    )
    tools = (Tool("read_hire", read_hire), Tool("notify", notify), Tool("verify", verify))
    given = {"tools": tools, "call_cost": 0.01, "tool_allow": {"hr:read", "chat"}}
    return _onboard(
        str(tmp_path / "run.sqlite"), steps, model=lambda step: "Welcome, Sam!", **given
    )


def test_a_step_run_twice_has_two_entries_in_time_order(tmp_path: Path) -> None:
    store = str(tmp_path / "run.sqlite")
    assert _retried_steps(tmp_path, "mgr", [TimeoutError("hr did not answer")]).status == "failed"
    # Started again with nothing changed, the check fails again on a try marked run again.
    assert _retried_steps(tmp_path, "mgr").status == "failed"
    retry_from(store, "onboard-1", "notify", by="ops-oncall", note="fixed manager field")
    assert _retried_steps(tmp_path, "manager").status == "done"

    notify = _tries(store, "onboard-1", "notify")
    assert [(t["cause"], t["outcome"], t["charge_usd"]) for t in notify] == [
        ("first", "done", 0.0),
        ("retry_from", "done", 0.0),
    ]
    assert notify[0]["at"] <= notify[1]["at"]
    assert (notify[1]["by"], notify[1]["from"]) == ("ops-oncall", "notify")
    verify = _tries(store, "onboard-1", "verify")
    assert [(t["cause"], t["outcome"]) for t in verify] == [
        ("first", "check_failed"),
        ("run_again", "check_failed"),
        ("retry_from", "done"),
    ]
    assert verify[0]["reasons"] == ["manager m-9 was not messaged"]
    assert verify[2]["by"] == "ops-oncall"
    read = _tries(store, "onboard-1", "read_hire")
    assert [(t["cause"], t["outcome"]) for t in read] == [("first", "error"), ("retry", "done")]
    assert (read[0]["error"], read[0]["message"]) == ("TimeoutError", "hr did not answer")
    # A step that was not run again keeps one entry and its charge.
    welcome = _tries(store, "onboard-1", "welcome")
    assert [(t["cause"], t["outcome"], t["charge_usd"]) for t in welcome] == [
        ("first", "done", 0.01)
    ]

    lines = render_report(run_report(store, "onboard-1")).splitlines()
    first = lines.index("   - Try 1: check failed: manager m-9 was not messaged.")
    assert lines[first + 2] == "   - Try 3, run again from notify by ops-oncall: done."
    assert "   - Try 1: failed with TimeoutError: hr did not answer." in lines
    assert "   - Try 2, retried: done." in lines


def _welcome(store: str, model, run_id: str = "onboard-1", *steps: Step, **extra):
    """A ``welcome`` model step at $0.01 a call, then ``steps``."""

    return _onboard(
        store, (Step("welcome"), *steps), model=model, run_id=run_id, call_cost=0.01, **extra
    )


def _charges(store: str, step: str, run_id: str = "onboard-1") -> list[tuple[str, float]]:
    return sorted((t["outcome"], t["charge_usd"]) for t in _tries(store, run_id, step))


def test_a_try_whose_reservation_is_later_released_charged_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store fails after the model replied; the next start settles a reservation of its own."""

    store = str(tmp_path / "run.sqlite")

    def away(self, *args, **kwargs):
        raise StoreUnavailable("the store went away")

    with monkeypatch.context() as patch, pytest.raises(StoreUnavailable):
        patch.setattr(SpendLedger, "finish", away)
        _welcome(store, lambda step: "Welcome, Sam!")
    expire_spend(store, "onboard-1")
    assert _welcome(store, lambda step: "Welcome, Sam!").status == "done"

    assert _charges(store, "welcome") == [("done", 0.01), ("error", 0.0)]
    assert run_report(store, "onboard-1")["spend"]["settled_usd"] == 0.01


def test_a_charge_settled_by_a_worker_that_died_is_reported_by_the_try_that_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Killed(BaseException):
        pass

    store = str(tmp_path / "run.sqlite")
    finish, calls = SpendLedger.finish, []

    def die_after_settle(*args, **kwargs):
        finish(*args, **kwargs)
        raise Killed()

    def model(step) -> str:
        calls.append(step)
        return "Welcome, Sam!"

    monkeypatch.setattr(SpendLedger, "finish", die_after_settle)
    with pytest.raises(Killed):
        _welcome(store, model)
    monkeypatch.setattr(SpendLedger, "finish", finish)
    assert _welcome(store, model).status == "done"

    assert len(calls) == 1
    assert _charges(store, "welcome") == [("done", 0.01)]
    assert run_report(store, "onboard-1")["spend"]["settled_usd"] == 0.01


@pytest.mark.parametrize("wakes", ["after the other worker finished", "inside its model call"])
def test_a_try_that_lost_its_step_reports_only_its_own_late_bill(
    tmp_path: Path, wakes: str
) -> None:
    store = str(tmp_path / "stalled.sqlite")
    inside, release = threading.Event(), threading.Event()
    calls: list[int] = []

    def model(step) -> str:
        calls.append(1)
        if len(calls) == 1:
            inside.set()
            assert release.wait(20)
        elif wakes == "inside its model call":
            release.set()
            first.join(20)
        return "Welcome, Sam!"

    first = Worker(_welcome, store, model)
    try:
        assert inside.wait(20)
        # The first worker looks dead inside the model call; a second takes the step over.
        expire_spend(store, "onboard-1")
        assert _welcome(store, model).status == "done"
    finally:
        release.set()
        first.join(20)

    assert isinstance(first.raised, Fenced)
    assert _charges(store, "welcome") == [("done", 0.01), ("error", 0.01)]
    status = run_status(store, "onboard-1")
    assert (status.status, status.late_billed, status.settled_usd) == ("done", 1, 0.02)


def test_a_stalled_tool_try_does_not_report_what_another_worker_settled(tmp_path: Path) -> None:
    store = str(tmp_path / "stalled-tool.sqlite")
    inside, release = threading.Event(), threading.Event()
    calls: list[int] = []

    def read_hire() -> dict:
        calls.append(1)
        if len(calls) == 1:
            inside.set()
            assert release.wait(20)
            raise TimeoutError("hr did not answer")
        return {"name": "Sam Lee"}

    def start():
        steps = (Step("read_hire", tool="read_hire", system="hr", access="read"), Step("welcome"))
        tools = (Tool("read_hire", read_hire),)
        model = lambda step: "Welcome, Sam!"  # noqa: E731
        return _onboard(store, steps, tools=tools, model=model, call_cost=0.01, tool_allow={"hr"})

    first = Worker(start)
    try:
        assert inside.wait(20)
        # The first worker looks dead inside the tool. A second one runs the tool and the
        # model step, and only then does the first one's call time out.
        _expire_claims(store)
        assert start().status == "done"
    finally:
        release.set()
        first.join(20)

    assert first.returned.status == "done"
    assert _charges(store, "read_hire") == [("done", 0.0), ("error", 0.0)]
    assert _charges(store, "welcome") == [("done", 0.01)]
    assert run_status(store, "onboard-1").settled_usd == 0.01


def test_two_tries_that_record_at_once_charge_each_settled_row_once(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fenced try of welcome and a try of notify, in two workers, record their tries together."""

    store, run_id = store_case(tmp_path, backend, "at-once")
    inside, release = threading.Event(), threading.Event()
    calls: list[int] = []
    # A store that lets one try's write in at a time keeps the first writer waiting here for a
    # partner that cannot arrive; the timeout lets it go on.
    together = threading.Barrier(2, timeout=1.0)
    append = EventLog.append

    def append_together(self: EventLog, event: Event, conn=None) -> bool:
        tried = json.loads(event.value) if event.field == "step_attempt" else {}
        if (tried.get("step"), tried.get("outcome")) in {("welcome", "error"), ("notify", "done")}:
            with contextlib.suppress(threading.BrokenBarrierError):
                together.wait()
        return append(self, event, conn)

    def model(step) -> str:
        calls.append(1)
        if len(calls) == 1:
            inside.set()
            assert release.wait(20)
        return "Welcome, Sam!"

    def late_bills() -> int:
        with Store(store, policy=None) as db:
            sql = "SELECT COUNT(*) AS n FROM spend WHERE run_id = ? AND late_billed = 1"
            return int(db.fetchone(sql, (run_id,))["n"])

    def notify() -> dict:
        release.set()
        wait_until(lambda: late_bills() == 1, timeout=20)
        return {"sent": True}

    def start():
        notifies = Step("notify", tool="notify", system="chat")
        return _welcome(
            store, model, run_id, notifies, tools=(Tool("notify", notify),), tool_allow={"chat"}
        )

    monkeypatch.setattr(EventLog, "append", append_together)
    first = Worker(start)
    try:
        assert inside.wait(20)
        expire_spend(store, run_id)
        assert start().status == "done"
    finally:
        release.set()
        first.join(20)

    assert isinstance(first.raised, Fenced)
    report = run_report(store, run_id)
    charged = sum(t["charge_usd"] for step in report["steps"] for t in step["attempts"])
    assert charged == pytest.approx(run_status(store, run_id).settled_usd)
    assert _charges(store, "welcome", run_id) == [("done", 0.01), ("error", 0.01)]
    assert _charges(store, "notify", run_id) == [("done", 0.0)]


def _lookup_and_draft(store: Path, model):
    def lookup() -> dict:
        return {"email": "dana@example.com", "tags": ("new", "payments")}

    steps = (
        Step("lookup", tool="lookup", system="directory", access="read"),
        Step("outline", prompt="List three topics"),
        Step("draft", prompt="Write the note"),
    )
    given = {"tools": (Tool("lookup", lookup),), "model": model, "tool_allow": {"directory"}}
    return run(
        name="welcome", goal="Welcome Dana", steps=steps, store=str(store), run_id="r-1", **given
    )


def test_each_model_step_gets_the_goal_its_prompt_and_earlier_outputs(tmp_path: Path) -> None:
    seen: list[StepInput] = []

    def model(step: StepInput) -> str:
        seen.append(step)
        with pytest.raises(TypeError):
            step.prior["lookup"] = {}
        return f"{step.step} for {step.prior['lookup']['email']}"

    result = _lookup_and_draft(tmp_path / "s.sqlite", model)

    outline, draft = seen
    assert (outline.goal, outline.step, outline.prompt) == (
        "Welcome Dana",
        "outline",
        "List three topics",
    )
    assert list(outline.prior) == ["lookup"]
    assert (draft.step, draft.prompt) == ("draft", "Write the note")
    assert list(draft.prior) == ["lookup", "outline"]
    assert draft.prior["outline"] == {"text": "outline for dana@example.com"}
    assert result.outputs["draft"]["text"] == "draft for dana@example.com"


def test_prior_holds_the_stored_values_so_a_resume_sees_the_same_input(tmp_path: Path) -> None:
    store = tmp_path / "resume.sqlite"
    first: list[dict] = []
    resumed: list[dict] = []

    def failing(step: StepInput) -> str:
        if step.step == "draft":
            first.append(dict(step.prior))
            raise RuntimeError("provider down")
        return "topics"

    with pytest.raises(RuntimeError, match="provider down"):
        _lookup_and_draft(store, failing)
    _lookup_and_draft(store, lambda step: resumed.append(dict(step.prior)) or "note")
    # A tuple from the tool reads back as the list JSON stores, on the first attempt too.
    assert first[0]["lookup"]["tags"] == ["new", "payments"]
    assert resumed == [first[0]]


def test_a_tool_reads_the_same_prior_on_the_first_start_and_on_a_resume(tmp_path: Path) -> None:
    seen: list[dict] = []

    def count() -> dict:
        return {1: "one", "tags": ("new", "payments")}

    def write(prior: dict) -> str:
        seen.append(copy.deepcopy(prior))
        prior["count"]["tags"].append("mine")
        if len(seen) == 1:
            raise RuntimeError("the mail server is down")
        return "sent"

    def check(prior: dict) -> bool:
        seen.append(prior)
        return True

    def start() -> RunResult:
        return run(
            name="welcome",
            goal="Welcome Dana",
            steps=[
                Step("count", tool="count", system="crm", access="read"),
                Step("write", tool="write", system="mail"),
                Step("check", tool="check", system="mail", access="read", check=True),
            ],
            tools=[Tool("count", count), Tool("write", write), Tool("check", check)],
            tool_allow={"crm", "mail"},
            store=str(tmp_path / "prior.sqlite"),
            run_id="r-1",
        )

    with pytest.raises(RuntimeError, match="mail server"):
        start()
    assert start().status == "done"

    first, resumed, checked = seen
    # The int key and the tuple read as JSON stores them, before a crash as after it.
    assert first == resumed == {"count": {"1": "one", "tags": ["new", "payments"]}}
    # A tool that edits what it was given does not change what the next step reads.
    assert checked["count"] == first["count"]


def test_a_client_gets_the_goal_as_system_and_the_step_and_prior_as_user(tmp_path: Path) -> None:
    turns = [ScriptedTurn(content="topics: tools, team, plan"), ScriptedTurn(content="Hi")]
    client = FakeLLM(turns)

    _lookup_and_draft(tmp_path / "client.sqlite", client)

    outline, draft = client.requests
    system, user = draft.messages
    assert (system.role, user.role) == ("system", "user")
    assert "Goal: Welcome Dana" in system.content
    assert user.content == (
        "Step: draft\n\n"
        "Instruction: Write the note\n\n"
        "Earlier steps:\n"
        '[lookup] {"email":"dana@example.com","tags":["new","payments"]}\n'
        "[outline] topics: tools, team, plan"
    )
    assert "Earlier steps" in outline.messages[1].content
    assert "[outline]" not in outline.messages[1].content
    step = StepInput("Goal", "answer", "", {"fetch": {"value": "a note"}, "wait": {"ok": True}})
    user = step.messages()[1]["content"]
    assert user == 'Step: answer\n\nEarlier steps:\n[fetch] a note\n[wait] {"ok":true}'


CHEAP, STRONG = "claude-haiku-5-5", "claude-opus-5-5"


class _Client:
    """A model client with a price: it reports its own token counts."""

    def __init__(self, model: str, reply: str, *, tokens: int = 1000) -> None:
        self.model = model
        self.reply = reply
        self.tokens = tokens
        self.requests: list[CompletionRequest] = []

    async def complete(self, request: CompletionRequest) -> Completion:
        self.requests.append(request)
        return Completion(
            content=f"{self.reply} {len(self.requests)}",
            input_tokens=self.tokens,
            output_tokens=self.tokens,
        )


def _steps() -> tuple[Step, ...]:
    return (Step("classify", model="cheap"), Step("write", model="strong"), Step("sign"))


def _triage(store: str, run_id: str, models: dict, **kwargs):
    kwargs = {"steps": _steps(), "model": lambda step: "signed", "spend_cap": 5.0, **kwargs}
    given = {"store": store, "run_id": run_id, "models": models, "call_cost": 0.01, **kwargs}
    return run(name="triage", goal="Answer the ticket", **given)


def _settled(store: str, run_id: str) -> dict[str, tuple[str, float]]:
    ledger = SpendLedger(store)
    try:
        rows = [row for row in ledger.rows(run_id) if row.status == "settled"]
    finally:
        ledger.close()
    return {row.step_key: (row.model, row.cost_usd) for row in rows}


def _price(model: str) -> float:
    return cost_usd(model, 1000, 1000)


def _two_clients() -> dict[str, "_Client"]:
    return {"cheap": _Client(CHEAP, "billing"), "strong": _Client(STRONG, "Dear customer")}


def _without_hash(key: str) -> str:
    """``{step}:live:{hash}:{n}`` as ``{step}:live:{n}``: the hash is of what the call asked."""

    return re.sub(r":live:[0-9a-f]{12}:", ":live:", key)


def test_each_step_is_settled_at_its_own_models_price_and_named_in_the_report(
    tmp_path: Path, backend: str, capsys
) -> None:
    store, run_id = store_case(tmp_path, backend, "two-models")
    models = _two_clients()

    result = _triage(store, run_id, models)

    assert result.status == "done"
    assert result.outputs["classify"]["text"] == "billing 1"
    assert result.outputs["write"]["text"] == "Dear customer 1"
    assert [len(client.requests) for client in models.values()] == [1, 1]
    charged = {_without_hash(key): row for key, row in _settled(store, run_id).items()}
    assert charged == {
        f"{run_id}:classify:live:1": (CHEAP, pytest.approx(_price(CHEAP))),
        f"{run_id}:write:live:1": (STRONG, pytest.approx(_price(STRONG))),
        f"{run_id}:sign": ("scripted", pytest.approx(0.01)),
    }
    assert _price(CHEAP) != _price(STRONG)
    status = run_status(store, run_id)
    assert (status.spend_cap, status.reserved) == (5.0, 0)
    assert status.settled_usd == pytest.approx(sum(cost for _, cost in charged.values()))
    assert result.charged_usd == pytest.approx(status.settled_usd)

    report = run_report(store, run_id)
    steps = {step["name"]: step for step in report["steps"]}
    named = {"classify": "cheap", "write": "strong", "sign": "scripted"}
    assert {name: step["model"] for name, step in steps.items()} == named
    assert [item["model"] for item in steps["write"]["attempts"]] == ["strong"]
    page = render_report(report)
    assert "**classify** (model cheap): done." in page
    assert "**sign** (model): done." in page
    assert runs_main(["show", run_id, "--store", store, "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)["steps"]
    assert {step["name"]: step["model"] for step in listed if "model" in step} == named
    assert runs_main(["show", run_id, "--store", store]) == 0
    assert "model write done model=strong" in capsys.readouterr().out


def test_a_model_without_a_name_is_named_after_the_client_and_the_runs_may_be_a_name(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "direct.sqlite")
    client = _Client(CHEAP, "direct")
    steps = (Step("classify", model=client), Step("sign", model=lambda step: "by hand"))
    result = _triage(store, "direct", {}, steps=steps, model=None)
    assert result.outputs["sign"] == {"text": "by hand"}
    named = {step["name"]: step["model"] for step in run_report(store, "direct")["steps"]}
    assert named == {"classify": CHEAP, "sign": "scripted"}

    strong = _Client(STRONG, "default")
    result = _triage(store, "default", {"strong": strong}, steps=(Step("write"),), model="strong")
    assert result.outputs["write"]["text"] == "default 1"
    assert run_report(store, "default")["steps"][0]["model"] == "strong"

    steps = (Step("classify", model="cheap"),)
    models = {"cheap": _Client(CHEAP, "billing")}
    app = App(name="triage", goal="Answer the ticket", steps=steps, store=store, models=models)
    assert start_run({"triage": app}, "triage", "t-1").outputs["classify"]["text"] == "billing 1"
    assert run_report(store, "t-1")["steps"][0]["model"] == "cheap"


def test_a_function_per_step_settles_at_call_cost_under_its_name(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "functions")
    models = {"rules": lambda step: "billing", "template": lambda step: "Dear customer"}
    steps = (Step("classify", model="rules"), Step("write", model="template"))

    result = _triage(store, run_id, models, steps=steps, model=None)

    assert result.outputs == {"classify": {"text": "billing"}, "write": {"text": "Dear customer"}}
    assert _settled(store, run_id) == {
        f"{run_id}:classify": ("rules", pytest.approx(0.01)),
        f"{run_id}:write": ("template", pytest.approx(0.01)),
    }


@pytest.mark.parametrize("cap", ["run", "account", "tenant"])
def test_a_steps_client_is_refused_before_the_call_by_every_cap(
    tmp_path: Path, backend: str, cap: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"capped-{cap}")
    strong = _Client(STRONG, "never", tokens=100_000)
    tenant = f"acme-{run_id}"
    limits: dict = {
        "run": {"spend_cap": 0.02},
        "account": {"account_cap": 0.02},
        "tenant": {
            "tenant_id": tenant,
            "policy": Policy(spend_cap=5.0, tenant_caps={tenant: 0.02}),
        },
    }[cap]
    # A run given a policy checks the catalog instead of creating it.
    Store(store).close()

    steps = (Step("sign"), Step("write", model="strong"))
    with pytest.raises(BudgetExceeded):
        _triage(store, run_id, {"strong": strong}, steps=steps, **limits)

    assert strong.requests == []
    status = run_status(store, run_id)
    assert (status.settled_usd, status.reserved) == (pytest.approx(0.01), 0)


def test_a_bad_model_prompt_or_step_name_is_refused_when_the_task_is_built(
    tmp_path: Path,
) -> None:
    def build(steps, **kwargs) -> App:
        return App(name="t", goal="g", steps=steps, store=str(tmp_path / "s.sqlite"), **kwargs)

    x = {"cheap": lambda step: "x"}
    with pytest.raises(ValueError, match="unknown model: fast. models= names: cheap"):
        build((Step("a", model="fast"),), models=x)
    with pytest.raises(ValueError, match="unknown model: fast. models= names: none"):
        build((Step("a"),), model="fast")
    read = Step("read", tool="read", system="hr", model="cheap")
    with pytest.raises(ValueError, match="step read has a model, but only model steps take one"):
        build((read,), tools=(Tool("read", lambda: 1),), models=x)
    with pytest.raises(ValueError, match="step ok has a model, but only model steps take one"):
        build((Step("ok", approval=True, model=lambda step: "x"),))
    with pytest.raises(ValueError, match="is not a model name"):
        build((Step("a"),), model=lambda step: "x", models={"": lambda step: "x"})
    with pytest.raises(TypeError, match="model must be a StepInput -> str callable"):
        build((Step("a"),), model=lambda step: "x", models={"cheap": 3})
    with pytest.raises(ValueError, match="'b' is a model step, so pass model="):
        build((Step("a", model=lambda step: "x"), Step("b")))
    # Every model step has its own model, so the run needs none.
    build((Step("a", model=lambda step: "x"),))

    touch = (Tool("touch", lambda: "ok"),)
    for step in (
        Step("touch", tool="touch", system="crm", prompt="Do it"),
        Step("hold", wait=True, prompt="Wait"),
        Step("ok", approval=True, prompt="Approve"),
    ):
        with pytest.raises(ValueError, match="only model steps take one"):
            _onboard(str(tmp_path / "p.sqlite"), (step,), tools=touch, model=lambda step: "x")
    with pytest.raises(ValueError, match="step name 'draft#1' must not contain '#'"):
        _onboard(str(tmp_path / "s.sqlite"), (Step("draft#1"),), model=lambda step: "x")


class _Counted:
    """A function model that counts its calls and answers with its name."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    def __call__(self, step) -> str:
        self.calls += 1
        return f"{self.name} wrote {step.step}"


@pytest.mark.parametrize(
    "point", ["before_reply", "before_settle", "stored by 0.1", "after_settle"]
)
def test_after_a_crash_a_rebuilt_task_changes_only_the_steps_not_yet_paid_for(
    tmp_path: Path, backend: str, point: str
) -> None:
    """The process dies inside ``write``; the task is rebuilt with a new model for every step.

    A reply stored before the crash is kept, charged once and named for the old model.
    """

    store, run_id = store_case(tmp_path, backend, f"crash-{point.replace(' ', '-')}")
    old = {name: _Counted(f"old-{name}") for name in ("a", "b", "c")}
    new = {name: _Counted(f"new-{name}") for name in ("a", "b2", "c")}
    steps = (Step("classify", model="a"), Step("write", model="b"), Step("sign", model="c"))
    rebuilt = (Step("classify", model="a"), Step("write", model="b2"), Step("sign", model="c"))

    by_old = point == "stored by 0.1"
    with pytest.raises(RunCrash), _crash_at("before_settle" if by_old else point, "write"):
        _triage(store, run_id, old, steps=steps, model=None)
    if by_old:
        store_reply(store, f"{run_id}:write", "old-b wrote write")
    expire_spend(store, run_id)
    result = _triage(store, run_id, new, steps=rebuilt, model=None)

    assert result.status == "done"
    kept = point in ("stored by 0.1", "after_settle")
    assert result.outputs == {
        "classify": {"text": "old-a wrote classify"},
        "write": {"text": ("old-b" if kept else "new-b2") + " wrote write"},
        "sign": {"text": "new-c wrote sign"},
    }
    assert [model.calls for model in old.values()] == [1, 0 if point == "before_reply" else 1, 0]
    assert [model.calls for model in new.values()] == [0, 0 if kept else 1, 1]
    status = run_status(store, run_id)
    assert (status.settled_usd, status.reserved) == (pytest.approx(0.03), 0)
    write = "b" if kept else "b2"
    report = run_report(store, run_id)["steps"]
    assert {
        step["name"]: [(t["outcome"], t["model"]) for t in step["attempts"]] for step in report
    } == {
        "classify": [("done", "a")],
        "write": [("done", write)],
        "sign": [("done", "c")],
    }
    assert [step["model"] for step in report] == ["a", write, "c"]


@pytest.mark.parametrize("given", ["named", "direct"])
def test_a_try_after_a_crash_between_settle_and_checkpoint_names_the_tasks_model(
    tmp_path: Path, backend: str, given: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The resumed try keeps the stored reply, calls nothing, has the charge and names the model."""

    store, run_id = store_case(tmp_path, backend, f"settled-{given}")
    client = _Client(CHEAP, "billing")
    named = {"cheap": client} if given == "named" else {}
    steps = (Step("classify", model="cheap" if given == "named" else client),)

    def die(*args, **kwargs):
        raise RunCrash("after the call settled")

    with monkeypatch.context() as patch:
        # ``_charged`` is the first thing a step's client call does after the call settles.
        patch.setattr(run_module, "_charged", die)
        with pytest.raises(RunCrash):
            _triage(store, run_id, named, steps=steps, model=None)
    expire_spend(store, run_id)
    result = _triage(store, run_id, named, steps=steps, model=None)

    assert result.outputs["classify"] == {"text": "billing 1"}
    assert len(client.requests) == 1
    assert run_status(store, run_id).settled_usd == pytest.approx(_price(CHEAP))
    step = run_report(store, run_id)["steps"][0]
    name = "cheap" if given == "named" else CHEAP
    assert step["model"] == name
    assert [(t["outcome"], t["model"], t["charge_usd"]) for t in step["attempts"]] == [
        ("done", name, pytest.approx(_price(CHEAP)))
    ]


def test_retry_from_asks_the_steps_own_model_again(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "retry-own")
    models = _two_clients()
    _triage(store, run_id, models)
    once = run_status(store, run_id).settled_usd

    retry_from(store, run_id, "write", by="ops-oncall", only=())
    again = _triage(store, run_id, models)

    assert again.outputs["write"]["text"] == "Dear customer 2"
    assert [len(client.requests) for client in models.values()] == [1, 2]
    assert run_status(store, run_id).settled_usd == pytest.approx(once + _price(STRONG))
    write = _tries(store, run_id, "write")
    assert [(t["cause"], t["model"]) for t in write] == [
        ("first", "strong"),
        ("retry_from", "strong"),
    ]


def _two_workers(app: App, run_id: str) -> list:
    """Start ``run_id`` on two threads; the loser starts again until done.

    The loser of a step's lease gets ``LeaseHeld``; a start the other worker took over gets
    ``Fenced`` when it next writes. Starting again replays what the winner stored.
    """

    results: list = []

    def once() -> None:
        for _ in range(200):
            try:
                results.append(app.run(run_id))
                return
            except (LeaseHeld, Fenced):
                threading.Event().wait(0.02)

    workers = [Worker(once) for _ in range(2)]
    for worker in workers:
        worker.result()
    return results


def test_two_workers_call_each_steps_model_once(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "two-workers")
    models = _two_clients()
    app = App(
        name="triage", goal="g", steps=_steps()[:2], store=store, models=models, spend_cap=5.0
    )

    _two_workers(app, run_id)

    assert [len(client.requests) for client in models.values()] == [1, 1]
    settled = run_status(store, run_id).settled_usd
    assert settled == pytest.approx(_price(CHEAP) + _price(STRONG))


def test_a_credential_in_a_model_name_is_not_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_PRICE_IN_PER_MTOK", "1")
    monkeypatch.setenv("KEEL_PRICE_OUT_PER_MTOK", "1")
    token = "tok-HR-9f8e7d"
    store = str(tmp_path / "secret.sqlite")
    leaky = _Client(f"gateway/{token}", "hello")
    steps = (Step("read", tool="read", system="hr", access="read"), Step("draft", model=leaky))
    tools = (Tool("read", lambda: {"ok": bool(current_credential())}),)

    secret = {"tenant_id": "tenant-a", "credentials": lambda tenant, system: token}
    _onboard(store, steps, tools=tools, run_id="secret", tool_allow={"hr"}, **secret)

    report = json.dumps(run_report(store, "secret"))
    assert token not in report
    assert '"model": "gateway/[redacted]"' in report


_PROBE = """
import sys
import threading

from keel import FakeLLM, ScriptedTurn, Step, run

kind, store = sys.argv[1], sys.argv[2]
client = FakeLLM([ScriptedTurn("text")])
function = lambda step: "text"
steps = {
    "step-client": (Step("draft", model=client),),
    "named-client-beside-a-function": (Step("draft", model="client"),),
    "step-function": (Step("draft", model=function),),
    "named-function": (Step("draft", model="function"),),
}[kind]
run(
    name="t", goal="g", store=store, run_id="r-1", steps=steps,
    models={"client": client, "function": function},
    model=function if kind == "named-client-beside-a-function" else None,
)
print(getattr(threading.Thread.__init__, "_keel_thread_hook", False))
"""


@pytest.mark.parametrize(
    ("kind", "wrapped"),
    [
        ("step-client", "False"),
        ("named-client-beside-a-function", "False"),
        ("step-function", "True"),
        ("named-function", "True"),
    ],
)
def test_threading_is_wrapped_only_for_a_step_whose_model_is_a_function(
    kind: str, wrapped: str, tmp_path: Path
) -> None:
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_PROBE), kind, str(tmp_path / "probe.sqlite")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == wrapped


def _notify(tmp_path: Path, chat: FakeChat, **step_fields):
    def send() -> dict:
        chat.send("m-9", "Sam starts Monday")
        raise TimeoutError("chat did not answer in 10s")

    step = Step("notify", tool="send", system="chat", **step_fields)
    store = str(tmp_path / "run.sqlite")
    return _onboard(store, (step,), tools=(Tool("send", send),), tool_allow={"chat"})


def test_a_failing_tool_step_is_called_once_per_run(tmp_path: Path) -> None:
    chat = FakeChat(tmp_path / "chat.json")
    with pytest.raises(TimeoutError):
        _notify(tmp_path, chat)
    assert chat.calls() == ["send:m-9"]


def test_a_failing_model_step_is_called_once_per_run(tmp_path: Path) -> None:
    calls = []

    def model(step) -> str:
        calls.append(step.step)
        raise ConnectionError("provider reset the connection")

    store = str(tmp_path / "run.sqlite")
    with pytest.raises(ConnectionError):
        _welcome(store, model)
    assert calls == ["welcome"]
    failed = run_report(store, "onboard-1")["failed"]
    assert (failed["step"], failed["error"]) == ("welcome", "ConnectionError")
    assert failed["message"] == "provider reset the connection"


def _read_hire(store: str, read_hire, retry: Retry, **args):
    step = Step("read_hire", tool="read_hire", system="hr", access="read", retry=retry, args=args)
    return _onboard(store, (step,), tools=(Tool("read_hire", read_hire),), tool_allow={"hr:read"})


def test_a_read_step_that_asks_for_a_retry_gets_it_and_the_report_shows_each_try(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "run.sqlite")
    seen = []
    clock = _NoSleep()

    def read_hire() -> dict:
        seen.append(current_attempt())
        if len(seen) < 3:
            raise TimeoutError("hr did not answer")
        return {"name": "Sam Lee"}

    result = _read_hire(store, read_hire, with_retry_clock(Retry(max_attempts=3, backoff=2), clock))

    assert (result.status, seen, clock.slept) == ("done", [1, 2, 3], [2.0, 2.0])
    tries = _tries(store, "onboard-1", "read_hire")
    assert [(t["cause"], t["outcome"]) for t in tries] == [
        ("first", "error"),
        ("retry", "error"),
        ("retry", "done"),
    ]
    assert tries[0]["error"] == "TimeoutError"


def test_a_retry_stops_at_max_attempts_and_skips_other_errors(tmp_path: Path) -> None:
    calls = []

    def read_hire(kind: str) -> dict:
        calls.append(kind)
        raise TimeoutError("slow") if kind == "slow" else KeyError("manager")

    retry = Retry(max_attempts=2, retry_on=(TimeoutError,))
    with pytest.raises(TimeoutError):
        _read_hire(str(tmp_path / "slow.sqlite"), read_hire, retry, kind="slow")
    with pytest.raises(KeyError):
        _read_hire(str(tmp_path / "bad.sqlite"), read_hire, retry, kind="bad")
    assert calls == ["slow", "slow", "bad"]


def test_a_write_step_without_reconcile_cannot_ask_for_a_retry(tmp_path: Path) -> None:
    chat = FakeChat(tmp_path / "chat.json")
    with pytest.raises(ValueError, match="notify.*reconcile"):
        _notify(tmp_path, chat, retry=Retry(max_attempts=2))
    assert chat.calls() == []
    with pytest.raises(ValueError, match="laptop_shipped"):
        _onboard(str(tmp_path / "wait.sqlite"), (Step("laptop_shipped", wait=True, retry=Retry()),))


def test_a_write_step_with_reconcile_retries_and_writes_once(tmp_path: Path) -> None:
    accounts = FakeAccounts(tmp_path / "accounts.json")
    lost = [True]

    def create_account() -> dict:
        account = accounts.create("sam@example.test", ref=current_step_key())
        if lost.pop() if lost else False:
            raise TimeoutError("the reply was lost")
        return account

    step = Step("account", tool="create_account", system="accounts", retry=Retry(max_attempts=2))
    reconcile = lambda: accounts.find(current_step_key())  # noqa: E731
    tool = Tool("create_account", create_account, reconcile=reconcile)
    result = _onboard(str(tmp_path / "run.sqlite"), (step,), tools=(tool,), tool_allow={"accounts"})

    assert result.status == "done"
    assert [a["id"] for a in accounts.accounts()] == ["A-1"]


def test_a_call_that_needs_approval_waits_runs_once_approved_and_only_for_its_arguments(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "keel.sqlite")
    sent: list[str] = []

    def send(to: str, run_id: str):
        def deliver(to: str) -> dict:
            sent.append(to)
            return {"sent": to}

        review = lambda to: not to.endswith("@example.com")  # noqa: E731
        tool = Tool("send", deliver, approval="review", approval_when=review)
        step = Step("send", tool="send", args={"to": to}, system="mail")
        given = {"store": store, "run_id": run_id, "tool_allow": {"mail"}}
        return run(name="mail", goal="Send the welcome email", steps=[step], tools=[tool], **given)

    first = send("dana@outside.test", "mail-1")
    assert first.status == "waiting"
    assert (first.waiting_on.step, first.waiting_on.kind) == ("review.send.send", "approval")
    assert sent == []
    assert run_status(store, "mail-1").wait_name == "review.send.send"
    approve(store, "mail-1", "review", by="sam", request=request_of(store, "mail-1", "review"))
    with pytest.raises(ApprovedForOtherArguments):
        send("eve@outside.test", "mail-1")
    assert sent == []
    assert send("dana@outside.test", "mail-1").status == "done"
    assert sent == ["dana@outside.test"]
    # One that approval_when lets through runs at once.
    assert send("ana@example.com", "mail-2").status == "done"
    assert sent == ["dana@outside.test", "ana@example.com"]

    # A denied call ends the run denied and sends nothing.
    send("dana@outside.test", "mail-3")
    asked = request_of(store, "mail-3", "review.send.send")
    deny(store, "mail-3", "review.send.send", by="sam", note="wrong person", request=asked)
    assert send("dana@outside.test", "mail-3").status == "denied"
    assert sent == ["dana@outside.test", "ana@example.com"]


class _Repair:
    """A repair task whose ``pick`` step is a model step code can skip."""

    def __init__(self, store: str, run_id: str, *steps: Step) -> None:
        self.store = store
        self.run_id = run_id
        self.asked: list[StepInput] = []
        self.decided: list[dict] = []
        self.applied: list[dict] = []
        self.steps = steps or (
            _FIND,
            Step("pick", prompt="Pick the field.", when=self.close_call),
            Step("apply", tool="apply", system="forms"),
            Step("summary", prompt="Say what changed."),
        )

    def close_call(self, prior: dict, input: dict) -> bool:
        self.decided.append({"prior": sorted(prior), "input": dict(input)})
        return len(prior["find"]["candidates"]) > 1

    def _find(self, input: dict) -> dict:
        return {"candidates": list(input["candidates"])}

    def _apply(self, prior: dict) -> dict:
        self.applied.append(dict(prior))
        chosen = prior["pick"]["text"] if "pick" in prior else prior["find"]["candidates"][0]
        return {"field": chosen}

    def _model(self, step: StepInput) -> str:
        self.asked.append(step)
        return "start_date" if step.step == "pick" else "done"

    def start(self, candidates: list[str] | None = None, *, given: dict | None = None, **kwargs):
        if candidates is not None:
            given = {"candidates": candidates}
        tools = (Tool("find", self._find), Tool("apply", self._apply))
        kwargs |= {"store": self.store, "run_id": self.run_id, "call_cost": 0.01, "input": given}
        kwargs |= {"steps": self.steps, "tools": tools, "model": self._model}
        return run(name="repair", goal="Repair the form", tool_allow={"forms"}, **kwargs)

    def step(self, name: str) -> dict:
        return next(s for s in run_report(self.store, self.run_id)["steps"] if s["name"] == name)

    def outcomes(self, name: str) -> list[str]:
        return [t["outcome"] for t in self.step(name)["attempts"]]

    def spend_keys(self) -> set[str]:
        ledger = SpendLedger(self.store)
        try:
            return {str(row.step_key) for row in ledger.rows(self.run_id)}
        finally:
            ledger.close()


_FIND = Step("find", tool="find", system="forms", access="read")


def test_a_model_step_is_skipped_and_not_charged_when_code_has_the_answer(
    tmp_path: Path, backend: str, capsys
) -> None:
    repair = _Repair(*store_case(tmp_path, backend, "skip"))

    result = repair.start(["start_date"])

    assert result.status == "done"
    assert [step.step for step in repair.asked] == ["summary"]
    assert (result.replayed, result.skipped) == ((), ("pick",))
    assert "pick" not in result.outputs
    assert result.outputs["apply"] == {"field": "start_date"}
    # ``when`` got the earlier outputs and the run's input, by name.
    assert repair.decided == [{"prior": ["find"], "input": {"candidates": ["start_date"]}}]
    # Later steps see no output for the skipped step: a tool's prior and a model's.
    assert sorted(repair.applied[0]) == ["find"]
    assert sorted(repair.asked[0].prior) == ["apply", "find"]
    # No reservation and no charge: only the model step that ran has a spend row.
    assert repair.spend_keys() == {f"{repair.run_id}:summary"}
    assert run_status(repair.store, repair.run_id).settled_usd == pytest.approx(0.01)
    assert result_body(result)["skipped"] == ["pick"]

    pick = repair.step("pick")
    assert (pick["kind"], pick["status"]) == ("model", "skipped")
    assert "result" not in pick
    tries = [(t["cause"], t["outcome"], t["charge_usd"]) for t in pick["attempts"]]
    assert tries == [("first", "skipped", 0.0)]
    names = [step["name"] for step in run_report(repair.store, repair.run_id)["steps"]]
    assert names == ["find", "pick", "apply", "summary"]
    page = render_report(run_report(repair.store, repair.run_id))
    assert "2. **pick** (model): skipped, its when returned False." in page

    assert runs_main(["show", repair.run_id, "--store", repair.store, "--json"]) == 0
    shown = [
        (s["kind"], s["name"], s["status"]) for s in json.loads(capsys.readouterr().out)["steps"]
    ]
    assert ("model", "pick", "skipped") in shown
    assert [name for _kind, name, _status in shown].index("pick") == 1

    # Started again, the run stays done and asks nothing. A step a when passed over is skipped
    # on every start; it is never replayed.
    repair.decided.clear()
    again = repair.start()
    assert again.status == "done"
    assert (again.replayed, again.skipped) == (("find", "apply", "summary"), ("pick",))
    assert set(again.replayed) == set(again.outputs)
    body = result_body(again)
    assert (body["replayed"], body["skipped"]) == (["find", "apply", "summary"], ["pick"])
    assert repair.decided == []
    assert run_status(repair.store, repair.run_id).status == "done"


def test_the_step_runs_when_code_says_so(tmp_path: Path, backend: str) -> None:
    repair = _Repair(*store_case(tmp_path, backend, "run"))
    result = repair.start(["start_date", "starts_on"])
    assert [step.step for step in repair.asked] == ["pick", "summary"]
    assert (result.skipped, result.outputs["pick"]) == ((), {"text": "start_date"})
    assert repair.step("pick")["status"] == "done"


def test_a_resume_reads_the_stored_answer_and_does_not_ask_again(
    tmp_path: Path, backend: str
) -> None:
    """The process dies after the answer is stored and before the step's checkpoint."""

    store, run_id = store_case(tmp_path, backend, "stored-yes")
    world = {"close": True}
    repair = _Repair(store, run_id, _FIND, Step("pick", when=lambda: world["close"]))

    with pytest.raises(RunCrash), _crash_at("before_reply", "pick"):
        repair.start(["a", "b"])
    world["close"] = False
    expire_spend(store, run_id)
    result = repair.start()

    assert result.outputs["pick"] == {"text": "start_date"}
    assert [step.step for step in repair.asked] == ["pick"]


def test_a_worker_that_dies_after_storing_a_skip_leaves_it_skipped_and_recorded_once(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "stored-no")
    world = {"close": False, "asked": 0}

    def close_call() -> bool:
        world["asked"] += 1
        return world["close"]

    repair = _Repair(store, run_id, _FIND, Step("pick", when=close_call), Step("summary"))

    def die(self, step, traces) -> None:
        raise RunCrash("after the answer was stored")

    with monkeypatch.context() as patch, pytest.raises(RunCrash):
        patch.setattr(steps_module._Tries, "skipped", die)
        repair.start(["a"])
    world["close"] = True
    first = repair.start()
    second = repair.start()

    assert world["asked"] == 1
    assert (first.replayed, first.skipped) == (("find",), ("pick",))
    assert (second.replayed, second.skipped) == (("find", "summary"), ("pick",))
    assert second.status == "done"
    assert [step.step for step in repair.asked] == ["summary"]
    assert repair.outcomes("pick") == ["skipped"]
    assert f"{run_id}:pick" not in repair.spend_keys()


def test_two_workers_keep_one_answer(tmp_path: Path, backend: str) -> None:
    """Both workers ask ``when`` at once and get different answers; the stored one wins."""

    store, run_id = store_case(tmp_path, backend, "race")
    both = threading.Barrier(2, timeout=5)
    answers = iter([True, False])
    lock = threading.Lock()
    calls: list[str] = []

    def flaky() -> bool:
        with lock:
            mine = next(answers)
        with contextlib.suppress(threading.BrokenBarrierError):
            both.wait()
        return mine

    def model(step: StepInput) -> str:
        calls.append(step.step)
        return "picked"

    steps = (Step("pick", when=flaky),)
    app = App(name="repair", goal="g", steps=steps, store=store, model=model, call_cost=0.01)
    results = _two_workers(app, run_id)

    assert [result.status for result in results] == ["done", "done"]
    with Store(store) as db:
        rows = db.fetchall("SELECT result FROM idempotency WHERE key = ?", (f"{run_id}:pick:when",))
    assert len(rows) == 1
    ran = json.loads(rows[0]["result"])["run"]
    assert calls == (["pick"] if ran else [])
    assert all(("pick" in result.outputs) == ran for result in results)
    step = next(s for s in run_report(store, run_id)["steps"] if s["name"] == "pick")
    assert step["status"] == ("done" if ran else "skipped")
    assert [t["outcome"] for t in step["attempts"]] == ["done" if ran else "skipped"]
    assert run_status(store, run_id).settled_usd == pytest.approx(0.01 if ran else 0.0)


def test_a_when_that_raises_fails_the_step_and_is_asked_again(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "raises")
    world = {"broken": True}

    def close_call(prior: dict) -> bool:
        if world["broken"]:
            raise KeyError("no candidates in the diagnosis")
        return False

    repair = _Repair(store, run_id, _FIND, Step("pick", when=close_call), Step("summary"))

    with pytest.raises(KeyError) as raised:
        repair.start(["a"])

    assert "Keel: step 'pick'" in "".join(raised.value.__notes__)
    assert repair.asked == []
    report = run_report(store, run_id)
    assert report["status"] == "failed"
    assert (report["failed"]["step"], report["failed"]["error"]) == ("pick", "KeyError")
    assert "no candidates in the diagnosis" in report["failed"]["message"]
    pick = repair.step("pick")
    assert pick["status"] == "error"
    assert [(t["outcome"], t["error"], t["in"]) for t in pick["attempts"]] == [
        ("error", "KeyError", "when")
    ]
    assert "its when failed with KeyError" in render_report(report)

    world["broken"] = False
    result = repair.start()
    assert (result.status, "pick" in result.skipped) == ("done", True)
    assert repair.step("pick")["status"] == "skipped"


def test_a_when_must_answer_true_or_false_and_retry_does_not_cover_it(tmp_path: Path) -> None:
    gate = Step("admin_ok", approval=True, when=lambda: None)
    repair = _Repair(str(tmp_path / "none.sqlite"), "none", gate, Step("summary"))
    with pytest.raises(TypeError, match="step admin_ok when must return True or False, not None"):
        repair.start()
    # An approval is never skipped by an answer that only looks false.
    assert run_report(repair.store, "none")["failed"]["step"] == "admin_ok"
    assert repair.asked == []

    asked: list[int] = []

    def flaky() -> bool:
        asked.append(1)
        raise TimeoutError("the diagnosis service timed out")

    retry = Retry(max_attempts=3, backoff=0, retry_on=(TimeoutError,))
    find = Step("find", tool="find", system="forms", access="read", when=flaky, retry=retry)
    with pytest.raises(TimeoutError):
        _Repair(str(tmp_path / "retry.sqlite"), "retry", find).start(["a"])
    assert asked == [1]


def test_when_has_no_credential_and_gets_copies(tmp_path: Path) -> None:
    def greedy(prior: dict, input: dict) -> bool:
        prior["find"]["candidates"].append("smuggled")
        input["candidates"] = []
        return True

    apply = Step("apply", tool="apply", system="forms", when=greedy)
    repair = _Repair(str(tmp_path / "copies.sqlite"), "copies", _FIND, apply)
    secret = {"tenant_id": "t", "credentials": lambda tenant, system: "tok-123456"}
    result = repair.start(["a"], **secret)
    assert repair.applied == [{"find": {"candidates": ["a"]}}]
    assert result.outputs["find"] == {"candidates": ["a"]}

    find = Step("find", tool="find", system="forms", when=lambda: bool(current_credential()))
    reader = _Repair(str(tmp_path / "scope.sqlite"), "scope", find)
    with pytest.raises(RuntimeError, match="only works inside a tool step"):
        reader.start(["a"], **secret)


def test_a_skipped_approval_or_wait_does_not_stop_the_run(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "gate")

    def payroll(input: dict) -> bool:
        return input["touches_payroll"]

    gated = (
        Step("admin_ok", approval=True, when=payroll),
        Step("cooldown", wait=True, when=payroll),
        Step("summary"),
    )
    free = _Repair(store, run_id, *gated).start(given={"touches_payroll": False})
    assert (free.status, free.skipped) == ("done", ("admin_ok", "cooldown"))
    steps = {s["name"]: (s["kind"], s["status"]) for s in run_report(store, run_id)["steps"]}
    assert steps["admin_ok"] == ("approval", "skipped")
    assert steps["cooldown"] == ("wait", "skipped")

    held = _Repair(store, run_id + "-gated", *gated)
    result = held.start(given={"touches_payroll": True})
    assert result.status == "waiting"
    assert result.waiting_on is not None and result.waiting_on.step == "admin_ok"
    asked = request_of(store, held.run_id, "admin_ok")
    approve(store, held.run_id, "admin_ok", by="it-lead", request=asked)
    assert held.start().waiting_on.step == "cooldown"


def test_a_skipped_check_neither_passes_nor_fails(tmp_path: Path) -> None:
    checked: list[str] = []

    def start(store: str, ledger_verdict):
        verdicts = {"early_ok": "payroll is wrong", "form_ok": True}
        verdicts |= {"payroll_ok": "payroll is wrong", "ledger_ok": ledger_verdict}
        never = lambda: False  # noqa: E731
        skips = {"early_ok": never, "payroll_ok": never}
        steps = [
            Step(name, tool=name, system="forms", access="read", check=True, when=skips.get(name))
            for name in verdicts
        ]
        steps.insert(1, Step("summary"))
        tools = [
            Tool(name, lambda name=name, said=said: checked.append(name) or said)
            for name, said in verdicts.items()
        ]
        model = lambda step: "done"  # noqa: E731
        return _tickets(store, "checks", *steps, tools=tools, allow={"forms"}, model=model)

    passed = start(str(tmp_path / "pass.sqlite"), True)
    assert passed.status == "done"
    assert checked == ["form_ok", "ledger_ok"]
    assert passed.skipped == ("early_ok", "payroll_ok")
    assert set(passed.outputs) == {"summary", "form_ok", "ledger_ok"}

    # One check that passed does not save the run from one that failed.
    checked.clear()
    failed = start(str(tmp_path / "fail.sqlite"), "ledger is off")
    assert (failed.status, failed.failed_steps) == ("failed", ("ledger_ok",))
    assert checked == ["form_ok", "ledger_ok"]
    assert run_status(str(tmp_path / "fail.sqlite"), "checks").status == "failed"
    report = run_report(str(tmp_path / "fail.sqlite"), "checks")
    assert [check["step"] for check in report["failed"]["checks"]] == ["ledger_ok"]


def test_retry_from_decides_again_and_only_keeps_the_other_answers(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "redo")
    asked: list[str] = []
    world = {"pick": False, "review": False}

    def when(name: str):
        def fn() -> bool:
            asked.append(name)
            return world[name]

        return fn

    picks = (Step("pick", when=when("pick")), Step("review", when=when("review")))
    repair = _Repair(store, run_id, _FIND, *picks, Step("summary"))
    assert repair.start(["a"]).skipped == ("pick", "review")
    assert asked == ["pick", "review"]

    # ``only`` redoes pick alone: review keeps its stored answer though the world changed.
    world.update(pick=True, review=True)
    retry_from(store, run_id, "pick", by="ops", only=())
    result = repair.start()
    assert asked == ["pick", "review", "pick"]
    assert result.outputs["pick"] == {"text": "start_date"}
    assert "review" not in result.outputs
    assert repair.outcomes("pick") == ["skipped", "done"]
    assert repair.step("pick")["status"] == "done"

    # Without ``only`` every step from pick on is decided again.
    world.update(pick=False)
    retry_from(store, run_id, "pick", by="ops")
    result = repair.start()
    assert asked == ["pick", "review", "pick", "pick", "review"]
    assert "pick" not in result.outputs
    assert result.outputs["review"] == {"text": "done"}
    assert repair.step("pick")["status"] == "skipped"
    assert repair.outcomes("pick") == ["skipped", "done", "skipped"]


def test_a_step_that_finished_before_it_had_a_when_replays(tmp_path: Path) -> None:
    store = str(tmp_path / "late.sqlite")
    _Repair(store, "late", Step("pick"), Step("summary")).start()
    guarded = _Repair(store, "late", Step("pick", when=lambda: False), Step("summary"))
    assert guarded.start().outputs["pick"] == {"text": "start_date"}
    assert guarded.asked == []


def test_a_bad_when_is_refused_when_the_task_is_built(tmp_path: Path) -> None:
    def build(*steps: Step) -> App:
        store = str(tmp_path / "s.sqlite")
        return App(name="t", goal="g", steps=steps, store=store, model=lambda s: "x")

    with pytest.raises(TypeError, match="step pick when must be a function"):
        build(Step("pick", when=True))
    with pytest.raises(ValueError, match="step pick when takes a parameter named 'step'"):
        build(Step("pick", when=lambda step: True))
    with pytest.raises(ValueError, match="'when' is reserved"):
        build(Step("when"))
    build(Step("pick", when=lambda: True))
    build(Step("pick", when=lambda prior: True))
    build(Step("pick", when=lambda input, prior, strict=False, **more: True))


def _tickets(store: str, run_id: str, *steps: Step, allow=frozenset({"tickets"}), **extra):
    given = {"store": store, "run_id": run_id, "tool_allow": allow, **extra}
    return run(name="onboard", goal="Onboard the new hire", steps=steps, **given)


_CREDENTIALS = {"credentials": lambda tenant, system: _TOKEN}


_OPEN = Step("open_ticket", tool="open", system="tickets")


def test_a_tool_that_changes_its_input_does_not_change_the_run_input(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "copy")
    seen: list[dict] = []

    def open_ticket(input: dict) -> dict:
        input["hire"] = "someone-else"
        input["team"].append("changed")
        return {"ticket": "T-1"}

    def close_out(input: dict) -> dict:
        seen.append(input)
        return {"closed": True}

    given = {"hire": "h-1", "team": ["platform"]}
    steps = (_OPEN, Step("close_out", tool="close", system="tickets"))
    tools = (Tool("open", open_ticket), Tool("close", close_out))
    result = _tickets(store, run_id, *steps, tools=tools, input=given)

    assert result.status == "done"
    assert seen == [{"hire": "h-1", "team": ["platform"]}]
    assert given == {"hire": "h-1", "team": ["platform"]}
    assert recording(store, run_id).input == {"hire": "h-1", "team": ["platform"]}


def test_a_step_over_its_cap_is_not_tried_again(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "cap")
    calls: list[int] = []

    def summarize() -> dict:
        # A tool that pays for its own model call and finds the account out of money.
        calls.append(1)
        assert current_credential() == _TOKEN
        raise BudgetExceeded("account spend 5.00 plus 0.40 exceeds 5.00")

    retry = Retry(max_attempts=3, retry_on=(Exception,))
    step = Step("summarize", tool="summarize", system="docs", access="read", retry=retry)
    tools = (Tool("summarize", summarize),)
    with pytest.raises(BudgetExceeded):
        _tickets(store, run_id, step, tools=tools, allow={"docs:read"}, **_CREDENTIALS)

    assert calls == [1]
    tries = _tries(store, run_id, "summarize")
    assert [(t["cause"], t["error"]) for t in tries] == [("first", "BudgetExceeded")]


def test_a_long_error_message_is_cut_in_the_mark_and_in_the_try(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "long")
    said = "ticket system said: " + "no " * 4000

    def open_ticket() -> dict:
        assert current_credential() == _TOKEN
        raise LookupError(said)

    # A run with a credential reads a margin past the cut, so a secret the cut splits goes whole.
    with pytest.raises(LookupError):
        _tickets(store, run_id, _OPEN, tools=(Tool("open", open_ticket),), **_CREDENTIALS)

    (only,) = _tries(store, run_id, "open_ticket")
    assert run_report(store, run_id)["failed"]["message"] == said[:1000]
    assert only["message"] == said[:1000]

    # The message of many failed reasons is cut in the mark too; the reasons are kept whole.
    reasons = [f"account {n} is missing: " + "x" * 300 for n in range(8)]
    verify = Step("verify", tool="verify", system="hr", access="read", check=True)
    tools = (Tool("verify", lambda: reasons),)
    result = _tickets(store, f"{run_id}-reasons", verify, tools=tools, allow={"hr:read"})
    assert (result.status, result.reason) == ("failed", "verify failed: " + "; ".join(reasons))
    failed = _failed_mark(store, f"{run_id}-reasons")
    assert failed["message"] == ("verify failed: " + "; ".join(reasons))[:1000]
    assert failed["reasons"] == reasons


def test_a_refused_tool_step_does_not_mark_the_run_failed(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "refused")
    tools = (Tool("open", lambda: {"ticket": "T-1"}),)
    with pytest.raises(PermissionDenied):
        _tickets(store, run_id, _OPEN, tools=tools, allow={"chat"})
    assert _failed_mark(store, run_id) is None
    assert run_status(store, run_id).status == "denied"


class _Held:
    """A ticket tool whose first call blocks until released; later calls return at once."""

    def __init__(self, store: str, run_id: str) -> None:
        self.store, self.run_id = store, run_id
        self.calls = 0
        self.inside = threading.Event()
        self.release = threading.Event()

    def _open(self) -> dict:
        self.calls += 1
        if self.calls == 1:
            self.inside.set()
            assert self.release.wait(20)
        return {"ticket": f"T-{self.calls}"}

    def start(self):
        return _tickets(self.store, self.run_id, _OPEN, tools=(Tool("open", self._open),))

    def first_worker(self) -> Worker:
        worker = Worker(self.start)
        assert self.inside.wait(20)
        return worker


def test_a_start_that_finds_the_step_held_records_no_try_and_no_failure(
    tmp_path: Path, backend: str
) -> None:
    case = _Held(*store_case(tmp_path, backend, "held"))
    first = case.first_worker()
    try:
        with pytest.raises(LeaseHeld):
            case.start()
        assert _failed_mark(case.store, case.run_id) is None
        assert _tries(case.store, case.run_id, "open_ticket") == []
    finally:
        case.release.set()
        first.join(20)

    assert first.returned.status == "done"
    assert [t["outcome"] for t in _tries(case.store, case.run_id, "open_ticket")] == ["done"]
    assert _failed_mark(case.store, case.run_id) is None


def test_a_worker_that_lost_its_step_does_not_mark_the_run_failed(
    tmp_path: Path, backend: str
) -> None:
    case = _Held(*store_case(tmp_path, backend, "fenced"))
    first = case.first_worker()
    try:
        # The first worker looks dead: its leases have run out, and a second one takes over.
        _expire_claims(case.store, case.run_id)
        assert case.start().status == "done"
    finally:
        case.release.set()
        first.join(20)

    assert isinstance(first.raised, Fenced)
    assert _failed_mark(case.store, case.run_id) is None
    assert run_status(case.store, case.run_id).status == "done"


def _queue_one(store: str, task) -> Service:
    service = Service(store, tasks={"onboard": task}, queue=True)
    _host, port = service.start()
    body = {"task": "onboard", "run_id": "onboard-1", "input": {}}
    _post(f"http://127.0.0.1:{port}", body, timeout=10)
    return service


def test_a_queue_worker_that_lost_its_step_does_not_mark_the_run_failed(tmp_path: Path) -> None:
    case = _Held(str(tmp_path / "queue.sqlite"), "onboard-1")
    service = _queue_one(case.store, lambda call: case.start())
    try:
        assert case.inside.wait(20)
        # The queue worker looks dead inside the tool: a second start takes the run over.
        _expire_claims(case.store, case.run_id)
        assert case.start().status == "done"
    finally:
        # The worker wakes, is fenced, and stop() joins it after it has settled its job.
        case.release.set()
        service.stop()
        clear_drain()

    assert case.calls == 2
    assert _failed_mark(case.store, case.run_id) is None
    assert run_status(case.store, case.run_id).status == "done"


def test_a_queue_worker_keeps_the_step_named_in_the_failure(tmp_path: Path) -> None:
    def open_ticket() -> dict:
        raise LookupError("no manager for h-1")

    def task(call: Call):
        return _tickets(call.store, call.run_id, _OPEN, tools=(Tool("open", open_ticket),))

    store = str(tmp_path / "queue.sqlite")
    service = _queue_one(store, task)
    try:
        wait_until(lambda: run_status(store, "onboard-1").status == "failed", timeout=60, step=0.05)
    finally:
        # stop() joins the worker, whose own mark for the job comes after the run's.
        service.stop()
        clear_drain()

    failed = _failed_mark(store, "onboard-1")
    assert (failed["step"], failed["error_type"]) == ("open_ticket", "LookupError")
    assert failed["message"] == "no manager for h-1"


def test_a_stalled_worker_does_not_fail_a_run_whose_checks_passed_since(tmp_path: Path) -> None:
    store, run_id = str(tmp_path / "checks.sqlite"), "onboard-1"
    looked: list[str] = []
    second: list[str] = []

    def account_ok() -> bool:
        looked.append("account")
        return looked.count("account") > 1

    def ticket_ok() -> bool:
        looked.append("ticket")
        if not second:
            # The first worker's account check has failed. It now looks dead inside this
            # check: its lease runs out, and a second worker reads both checks and passes.
            second.append("started")
            _expire_claims(store)
            second.append(start().status)
        return True

    def start():
        steps = (
            _OPEN,
            Step("account_ok", tool="account_ok", system="tickets", check=True),
            Step("ticket_ok", tool="ticket_ok", system="tickets", check=True),
        )
        tools = (Tool("open", lambda: {"ticket": "T-1"}), Tool("account_ok", account_ok))
        return _tickets(store, run_id, *steps, tools=(*tools, Tool("ticket_ok", ticket_ok)))

    first = start()

    assert second == ["started", "done"]
    assert first.status == "done"
    assert _failed_mark(store, run_id) is None
    assert run_status(store, run_id).status == "done"
    assert run_report(store, run_id)["status"] == "done"


_NOW = datetime(2027, 3, 1, 12, 0, tzinfo=UTC)
_START = datetime(2027, 3, 8, 9, 0, tzinfo=UTC)


class _Case:
    def __init__(self, store: str, run_id: str) -> None:
        self.store = store
        self.run_id = run_id
        self.asked = 0
        self.until = self._until

    def _until(self, input) -> datetime:
        self.asked += 1
        return datetime.fromisoformat(input["start"])

    def app(self, *steps: Step) -> App:
        steps = steps or (
            Step("start_day", wait=True, until=self.until, on_timeout="continue"),
            Step("welcome"),
        )
        model = lambda step: "text"  # noqa: E731
        return App(name="onboard", goal="Welcome", steps=steps, model=model, store=self.store)

    def run(self, app: App | None = None, start: datetime = _START):
        return (app or self.app()).run(self.run_id, input={"start": start.isoformat()})

    def deadline(self, step: str = "start_day") -> str | None:
        key = f"{self.run_id}:wait:{step}:0"
        with open_readonly(self.store) as reader:
            row = reader.fetchone("SELECT result FROM idempotency WHERE key = ?", (key,))
        assert row is not None
        return json.loads(row["result"])["deadline"]


def test_the_deadline_is_computed_once_and_survives_restarts(tmp_path: Path, backend: str) -> None:
    case = _Case(*store_case(tmp_path, backend, "u1"))

    with override_clock(lambda: _NOW):
        result = case.run()
        assert result.status == "waiting"
        assert result.waiting_on is not None and result.waiting_on.deadline == _START
        # A restart, and a new App as a new process would build, read the stored deadline.
        assert case.run().status == "waiting"
        assert case.run(case.app()).status == "waiting"
    assert case.asked == 1
    assert case.deadline() == _START.isoformat()

    with override_clock(lambda: _START - timedelta(seconds=1)):
        assert case.run().status == "waiting"
        assert run_status(case.store, case.run_id).ready is False
    with override_clock(lambda: _START):
        assert run_status(case.store, case.run_id).ready is True
        done = case.run()
    assert (done.status, done.outputs["start_day"]) == ("done", {"timed_out": True})
    assert case.asked == 1


def test_a_deadline_is_stored_in_utc_whatever_zone_the_function_used(
    tmp_path: Path, backend: str
) -> None:
    case = _Case(*store_case(tmp_path, backend, "u2"))
    with override_clock(lambda: _NOW):
        assert case.run(start=_START.astimezone(timezone(timedelta(hours=9)))).status == "waiting"
    assert case.deadline() == "2027-03-08T09:00:00+00:00"


def test_a_past_deadline_passes_at_once_and_a_signal_before_it_wins(
    tmp_path: Path, backend: str
) -> None:
    past = _Case(*store_case(tmp_path, backend, "u3"))
    early = _Case(*store_case(tmp_path, backend, "u4"))

    with override_clock(lambda: _NOW):
        result = past.run(start=_NOW - timedelta(days=2))
        assert early.run().status == "waiting"
        signal(early.store, early.run_id, "start_day", {"early": True})
        signalled = early.run()

    assert (result.status, result.outputs["start_day"]) == ("done", {"timed_out": True})
    assert signalled.outputs["start_day"] == {"early": True}


def test_a_naive_datetime_is_refused_and_the_next_start_asks_again(
    tmp_path: Path, backend: str
) -> None:
    case = _Case(*store_case(tmp_path, backend, "u5"))
    answers: list[object] = [datetime(2027, 3, 8, 9, 0), "2027-03-08", _START]
    case.until = lambda: answers.pop(0)

    with override_clock(lambda: _NOW):
        with pytest.raises(ValueError, match="start_day until returned .* has no timezone"):
            case.run()
        assert run_status(case.store, case.run_id).status == "failed"
        with pytest.raises(TypeError, match="must return a datetime with a timezone"):
            case.run()
        # Nothing was stored for the wait, so the third start asks again and opens it.
        assert case.run().status == "waiting"

    assert case.deadline() == _START.isoformat()


def test_an_approval_expires_at_its_until(tmp_path: Path, backend: str) -> None:
    case = _Case(*store_case(tmp_path, backend, "u6"))
    due = [_START]
    app = case.app(Step("ok", approval=True, until=lambda: due[0]), Step("welcome"))

    with override_clock(lambda: _NOW):
        assert case.run(app).status == "waiting"
    assert case.deadline("ok") == _START.isoformat()
    with override_clock(lambda: _START + timedelta(minutes=1)):
        assert case.run(app).status == "failed"

    # The approver gets a new deadline when an operator opens the request again.
    with override_clock(lambda: _START + timedelta(minutes=2)):
        retry_from(case.store, case.run_id, "ok", by="ops")
        due[0] = _START + timedelta(days=7)
        assert case.run(app).status == "waiting"
        # The request was asked again, so the decision names it.
        asked = asked_request(case.store, case.run_id)
        approve(case.store, case.run_id, "ok", by="dana", request=asked)
        assert case.run(app).status == "done"
    assert case.deadline("ok") == (_START + timedelta(days=7)).isoformat()


def test_until_reads_earlier_steps_and_the_report_shows_the_deadline(
    tmp_path: Path, backend: str
) -> None:
    case = _Case(*store_case(tmp_path, backend, "u7"))

    def a_week_after(prior) -> datetime:
        assert prior["plan"] == {"text": "text"}
        return _START + timedelta(days=7)

    check_in = Step("check_in", wait=True, until=a_week_after, on_timeout="continue")
    with override_clock(lambda: _NOW):
        assert case.run(case.app(Step("plan"), check_in)).status == "waiting"
        report = run_report(case.store, case.run_id)

    waits = [step for step in report["steps"] if step["name"] == "check_in"]
    assert waits[0]["wait"].startswith("until a signal or 2027-03-15 09:00")


@pytest.mark.parametrize(
    ("step", "said"),
    [
        (lambda: Step("s", until=lambda: _START), "sets until but is not a wait"),
        (lambda: Step("s", wait=True, timeout=5, until=lambda: _START), "both timeout and until"),
        (lambda: Step("s", wait=True, until=lambda when: _START), "takes a parameter named 'when'"),
        (lambda: Step("s", wait=True, until=_START), "until must be a function"),
    ],
)
def test_a_step_that_cannot_use_its_until_is_refused_when_the_task_is_built(
    tmp_path: Path, step, said: str
) -> None:
    with pytest.raises((ValueError, TypeError), match=said):
        App(name="t", goal="g", steps=(step(),), model=lambda s: "x", store=tmp_path / "s")
