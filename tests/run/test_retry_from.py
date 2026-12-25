"""retry_from reruns a stopped run from a named step."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.fake_systems import FakeChat, FakeTickets
from tests.serve_support import _bearer, _call, _start
from tests.support import asked_request, request_of, store_case

from keel import (
    FakeLLM,
    PermissionDenied,
    RetryRefused,
    ScriptedTurn,
    Step,
    Tool,
    approve,
    deny,
    pending_approvals,
    render_report,
    retry_from,
    run,
    run_report,
    run_status,
    signal,
)
from keel.llm.types import Completion, CompletionRequest
from keel.ops.cli import main as runs_main
from keel.runtime.drain import clear_drain
from keel.store.db import Store


class _Counting:
    """A model client whose reply says which call it was, so a replayed reply can be told."""

    def __init__(self) -> None:
        self.requests: list[CompletionRequest] = []

    async def complete(self, request: CompletionRequest) -> Completion:
        self.requests.append(request)
        return Completion(content=f"reply {len(self.requests)}", tool_calls=[])


def _plan(store: str, run_id: str, model: _Counting | FakeLLM, steps: tuple[Step, ...]):
    return run(
        name="plan",
        goal="Plan the first week",
        steps=steps,
        store=store,
        run_id=run_id,
        model=model,
        spend_cap=5.0,
        call_cost=0.01,
    )


def test_retry_from_asks_a_model_client_again_and_keeps_the_first_charge(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "retry-client")
    model = _Counting()
    steps = (Step("plan"),)
    assert _plan(store, run_id, model, steps).outputs["plan"]["text"] == "reply 1"
    once = run_status(store, run_id).settled_usd

    retry_from(store, run_id, "plan", by="ops-oncall")
    again = _plan(store, run_id, model, steps)

    assert again.status == "done"
    assert again.outputs["plan"]["text"] == "reply 2"
    assert len(model.requests) == 2
    assert run_status(store, run_id).settled_usd == pytest.approx(2 * once)

    retry_from(store, run_id, "plan", by="ops-oncall")
    assert _plan(store, run_id, model, steps).outputs["plan"]["text"] == "reply 3"
    assert run_status(store, run_id).settled_usd == pytest.approx(3 * once)


def test_retry_from_only_keeps_another_steps_model_reply(tmp_path: Path) -> None:
    store = str(tmp_path / "run.sqlite")
    model = _Counting()
    steps = (Step("plan"), Step("note"))
    assert _plan(store, "r1", model, steps).status == "done"

    retry_from(store, "r1", "note", by="ops-oncall", only=())
    again = _plan(store, "r1", model, steps)

    assert again.outputs["plan"]["text"] == "reply 1"
    assert again.outputs["note"]["text"] == "reply 3"
    assert len(model.requests) == 3


def test_the_report_lists_only_the_steps_of_a_run_on_a_model_client(tmp_path: Path) -> None:
    store = str(tmp_path / "run.sqlite")
    model = FakeLLM([ScriptedTurn(content="a plan")])
    assert _plan(store, "r1", model, (Step("plan"),)).status == "done"

    report = run_report(store, "r1")

    assert [step["name"] for step in report["steps"]] == ["plan"]
    assert "not finished" not in render_report(report)


_STEPS = (
    Step("notify", tool="notify", system="chat"),
    Step("invite", tool="invite", system="chat"),
    Step("open_ticket", tool="open_ticket", system="tickets"),
    Step("verify", tool="verify", system="chat", access="read", check=True),
    Step("close_out", tool="close_out", system="tickets"),
)


class _Onboarding:
    def __init__(self, tmp_path: Path) -> None:
        self.store = str(tmp_path / "serve.sqlite")
        self.chat = FakeChat(tmp_path / "chat.json")
        self.tickets = FakeTickets(tmp_path / "tickets.json")
        self.manager = "nobody"
        self.calls: list[str] = []

    def _tool(self, name: str, fn) -> Tool:
        def call() -> dict:
            self.calls.append(name)
            return fn()

        return Tool(name, call)

    def _verify(self) -> list[str]:
        self.calls.append("verify")
        sent = any(m["to"] == "m-9" for m in self.chat.messages())
        return [] if sent else ["manager m-9 was not messaged"]

    def run(self):
        return run(
            name="onboard",
            goal="Onboard Sam Lee",
            steps=_STEPS,
            tools=(
                self._tool("notify", lambda: self.chat.send(self.manager, "Welcome Sam")),
                self._tool("invite", lambda: self.chat.send("sam", "Day one invite")),
                self._tool("open_ticket", lambda: self.tickets.create("Laptop for Sam Lee")),
                Tool("verify", self._verify),
                self._tool("close_out", lambda: {"closed": True}),
            ),
            store=self.store,
            run_id="onboard-1",
            tool_allow={"chat", "tickets"},
        )

    def failed_then_fixed(self) -> None:
        assert self.run().status == "failed"
        self.manager = "m-9"
        self.calls.clear()


_ALL = ["notify", "invite", "open_ticket", "verify", "close_out"]


@pytest.mark.parametrize(
    ("only", "calls"),
    [
        pytest.param((), ["notify", "verify", "close_out"], id="only-nothing"),
        pytest.param(("open_ticket",), ["notify", "open_ticket", "verify", "close_out"], id="more"),
        pytest.param(None, _ALL, id="without-only"),
        pytest.param("cli", ["notify", "verify", "close_out"], id="cli-only"),
    ],
)
def test_only_the_named_step_the_checks_after_it_and_what_only_names_run_again(
    tmp_path: Path, only, calls: list[str]
) -> None:
    onboarding = _Onboarding(tmp_path)
    onboarding.failed_then_fixed()

    if only == "cli":
        argv = ["retry", "onboard-1", "notify", "--by", "ops", "--only", "--store"]
        assert runs_main([*argv, onboarding.store]) == 0
    elif only is None:
        retry_from(onboarding.store, "onboard-1", "notify", by="ops-oncall")
    else:
        mark = retry_from(onboarding.store, "onboard-1", "notify", by="ops-oncall", only=only)
        assert mark["only"] == list(only)
        # Only the named step's outcome goes now. The start drops the others.
        with Store(onboarding.store) as db:
            kept = "SELECT 1 FROM idempotency WHERE key = 'onboard-1:open_ticket'"
            assert db.fetchone(kept) is not None
    result = onboarding.run()

    assert result.status == "done"
    assert onboarding.calls == calls
    assert set(result.replayed) == set(_ALL) - set(calls)
    assert len(onboarding.tickets.tickets()) == 1 + calls.count("open_ticket")
    steps = {s["name"]: s["attempts"] for s in run_report(onboarding.store, "onboard-1")["steps"]}
    assert [t["cause"] for t in steps["notify"]] == ["first", "retry_from"]
    assert [t["cause"] for t in steps["verify"]] == ["first", "retry_from"]
    again = ["retry_from"] if "invite" in calls else []
    assert [t["cause"] for t in steps["invite"]] == ["first", *again]


def test_only_refuses_a_step_the_run_does_not_have(tmp_path: Path) -> None:
    onboarding = _Onboarding(tmp_path)
    onboarding.failed_then_fixed()

    with pytest.raises(RetryRefused, match="no step ship"):
        retry_from(onboarding.store, "onboard-1", "notify", by="ops-oncall", only=("ship",))
    with pytest.raises(TypeError, match="only"):
        retry_from(onboarding.store, "onboard-1", "notify", by="ops-oncall", only="invite")

    assert onboarding.run().status == "failed"


def test_the_http_retry_route_takes_only(tmp_path: Path) -> None:
    onboarding = _Onboarding(tmp_path)
    onboarding.failed_then_fixed()
    service, base = _start(tmp_path, token="operator-secret", tasks={})

    def retry(body: dict) -> tuple[int, dict]:
        url, auth = f"{base}/runs/onboard-1/retry", _bearer("operator-secret")
        code, raw = _call(url, json.dumps(body).encode(), timeout=10, headers=auth)
        return code, json.loads(raw)

    try:
        bad = retry({"step": "notify", "by": "ops", "only": "invite"})
        code, mark = retry({"step": "notify", "by": "ops", "only": ["open_ticket"]})
    finally:
        service.stop()
        clear_drain()
    onboarding.run()

    assert bad[0] == 400
    assert (code, mark["only"]) == (200, ["open_ticket"])
    assert onboarding.calls == ["notify", "open_ticket", "verify", "close_out"]


class _Gated:
    def __init__(self, store: str, run_id: str, gate: Step) -> None:
        self.store = store
        self.run_id = run_id
        self.steps = (
            Step("open_ticket", tool="open", system="tickets"),
            gate,
            Step("close_out", tool="close", system="tickets"),
        )
        self.calls: list[str] = []
        self.allow = {"tickets"}
        self.fail_open = False

    def _open(self) -> dict:
        self.calls.append("open")
        if self.fail_open:
            raise LookupError("no manager")
        return {"ticket": "T-1"}

    def run(self):
        return run(
            name="onboard",
            goal="Onboard Sam Lee",
            steps=self.steps,
            tools=(
                Tool("open", self._open),
                Tool("grant", lambda: {"granted": True}),
                Tool("close", lambda: self.calls.append("close") or {"closed": True}),
            ),
            store=self.store,
            run_id=self.run_id,
            tool_allow=self.allow,
        )


def test_only_is_refused_when_it_leaves_out_the_denied_approval(
    tmp_path: Path, backend: str
) -> None:
    case = _Gated(*store_case(tmp_path, backend, "denied"), Step("sign_off", approval=True))
    assert case.run().status == "waiting"
    asked = request_of(case.store, case.run_id, "sign_off")
    deny(case.store, case.run_id, "sign_off", by="lee", request=asked)
    assert case.run().status == "denied"

    with pytest.raises(RetryRefused, match="sign_off.*denied"):
        retry_from(case.store, case.run_id, "open_ticket", by="ops", only=())

    assert run_status(case.store, case.run_id).status == "denied"
    assert case.run().status == "denied"
    assert case.calls == ["open"]
    # ``only`` that names the denied approval asks again.
    retry_from(case.store, case.run_id, "open_ticket", by="ops", only=["sign_off"])
    assert case.run().status == "waiting"
    assert case.calls == ["open", "open"]


def test_only_is_refused_when_it_leaves_out_the_wait_that_timed_out(
    tmp_path: Path, backend: str
) -> None:
    gate = Step("laptop_shipped", wait=True, timeout=0)
    case = _Gated(*store_case(tmp_path, backend, "timeout"), gate)
    assert case.run().status == "failed"

    with pytest.raises(RetryRefused, match="laptop_shipped.*timed out"):
        retry_from(case.store, case.run_id, "open_ticket", by="ops", only=())

    assert run_status(case.store, case.run_id).status == "failed"
    retry_from(case.store, case.run_id, "laptop_shipped", by="ops", only=())
    assert run_status(case.store, case.run_id).status == "queued"


def test_only_is_refused_when_it_leaves_out_the_refused_tool_step(
    tmp_path: Path, backend: str
) -> None:
    # The first start runs open_ticket and waits. The hr grant is then taken away, so the
    # next start is refused when it opens, with open_ticket finished and grant_access denied.
    case = _Gated(*store_case(tmp_path, backend, "refused"), Step("hold", wait=True))
    case.steps = (*case.steps[:2], Step("grant_access", tool="grant", system="hr"), case.steps[2])
    case.allow = {"tickets", "hr"}
    assert case.run().status == "waiting"
    signal(case.store, case.run_id, "hold", {})
    case.allow = {"tickets"}
    with pytest.raises(PermissionDenied):
        case.run()

    with pytest.raises(RetryRefused, match="grant_access.*denied"):
        retry_from(case.store, case.run_id, "open_ticket", by="ops", only=())

    case.allow = {"tickets", "hr"}
    retry_from(case.store, case.run_id, "open_ticket", by="ops", only=["grant_access"])
    assert case.run().status == "done"


def test_only_is_still_accepted_for_a_step_that_raised(tmp_path: Path, backend: str) -> None:
    gate = Step("grant_access", tool="grant", system="tickets")
    case = _Gated(*store_case(tmp_path, backend, "raised"), gate)
    case.fail_open = True
    with pytest.raises(LookupError):
        case.run()
    case.fail_open = False

    retry_from(case.store, case.run_id, "open_ticket", by="ops", only=())

    assert case.run().status == "done"


def test_a_retry_keeps_why_the_run_had_stopped(tmp_path: Path, backend: str) -> None:
    gate = Step("grant_access", tool="grant", system="tickets")
    case = _Gated(*store_case(tmp_path, backend, "kept"), gate)
    case.fail_open = True
    with pytest.raises(LookupError):
        case.run()
    assert run_report(case.store, case.run_id)["failed"]["step"] == "open_ticket"

    retry_from(case.store, case.run_id, "open_ticket", by="dana", note="the manager is back")

    # The failed mark is gone with the retry, and the retry's event says what it was.
    report = run_report(case.store, case.run_id)
    assert report["status"] == "queued" and report["failed"] is None
    (event,) = [e for e in report["events"] if e["field"] == "operator_action"]
    assert (event["value"]["action"], event["value"]["by"]) == ("retry", "dana")
    was = event["value"]["was"]
    assert (was["status"], was["step"], was["error"]) == ("failed", "open_ticket", "LookupError")
    assert was["message"] == "no manager" and was["at"]
    said = render_report(report)
    assert (
        "dana asked to run again from open_ticket. Until then the run had failed at "
        "open_ticket with LookupError: no manager. Note: the manager is back." in said
    )
    # It stays after the run went on and finished.
    case.fail_open = False
    assert case.run().status == "done"
    assert "Until then the run had failed at open_ticket" in render_report(
        run_report(case.store, case.run_id)
    )


def test_the_cli_retry_keeps_the_same_record_and_a_denial_names_its_step(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = _Gated(*store_case(tmp_path, "sqlite", "cli-kept"), Step("sign_off", approval=True))
    assert case.run().status == "waiting"
    asked = request_of(case.store, case.run_id, "sign_off")
    deny(case.store, case.run_id, "sign_off", by="lee", request=asked)
    assert case.run().status == "denied"

    argv = ["retry", case.run_id, "sign_off", "--by", "dana", "--store", case.store]
    assert runs_main(argv) == 0
    capsys.readouterr()

    assert runs_main(["report", case.run_id, "--store", case.store]) == 0
    said = capsys.readouterr().out
    assert "dana asked to run again from sign_off. Until then the run had been denied at" in said
    assert "sign_off: denied by lee." in said


class _Killed(BaseException):
    """Stands in for a worker that dies inside the tool: nothing handles it."""


@pytest.mark.parametrize("first", ["done", "failed"])
def test_a_run_whose_retried_attempt_died_reads_interrupted(
    tmp_path: Path, backend: str, first: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "retry-status")
    mode: dict[str, BaseException | None] = {
        "raise": ValueError("no such channel") if first == "failed" else None
    }

    def notify() -> dict:
        if mode["raise"] is not None:
            raise mode["raise"]
        return {"sent": True}

    def start():
        return run(
            name="notify",
            goal="Tell the manager",
            steps=(Step("notify", tool="notify", system="chat"),),
            tools=(Tool("notify", notify),),
            store=store,
            run_id=run_id,
            tool_allow={"chat"},
        )

    if first == "failed":
        with pytest.raises(ValueError):
            start()
    else:
        start()
    assert run_status(store, run_id).status == first
    retry_from(store, run_id, "notify", by="ops-oncall")
    assert run_status(store, run_id).status == "queued"

    mode["raise"] = _Killed()
    with pytest.raises(_Killed):
        start()

    assert run_status(store, run_id).status == "interrupted"

    mode["raise"] = None
    assert start().status == "done"
    assert run_status(store, run_id).status == "done"


class _Offboarding:
    """``ticket``, the approval ``ok``, then the work it guards: ``disable`` and ``report``,
    with the check ``verify`` between them."""

    def __init__(self, store: str, run_id: str, *steps: str) -> None:
        self.store, self.run_id = store, run_id
        self.names = steps or ("ticket", "ok", "disable", "verify", "report")
        self.calls: list[str] = []
        self.fails: set[str] = set()
        self.ok_timeout: float | None = None

    def _tool(self, name: str) -> Tool:
        def call() -> object:
            self.calls.append(name)
            if name in self.fails:
                raise ValueError(f"{name} is down")
            return [] if name == "verify" else {"n": self.calls.count(name)}

        return Tool(name, call)

    def _step(self, name: str) -> Step:
        if name.startswith("ok"):
            return Step(name, approval=True, timeout=self.ok_timeout)
        if name == "pause":
            return Step(name, wait=True)
        if name == "verify":
            return Step(name, tool=name, system="hr", access="read", check=True)
        return Step(name, tool=name, system="hr")

    def run(self):
        asks = ("ok", "pause")
        tools = [self._tool(name) for name in self.names if not name.startswith(asks)]
        return run(
            name="offboard",
            goal="Offboard Sam Lee",
            steps=[self._step(name) for name in self.names],
            tools=tools,
            store=self.store,
            run_id=self.run_id,
            tool_allow={"hr"},
        )

    def decide(self, how, by: str, note: str | None = None, step: str = "ok") -> None:
        asked = asked_request(self.store, self.run_id)
        how(self.store, self.run_id, step, by=by, request=asked, note=note)

    def done(self) -> _Offboarding:
        assert self.run().status == "waiting"
        self.decide(approve, "ann")
        assert self.run().status == "done"
        self.calls.clear()
        return self

    def kept(self) -> list[dict]:
        """The ``approval_kept`` events, oldest first."""

        with Store(self.store, policy=None) as db:
            rows = db.fetchall(
                "SELECT value FROM events WHERE entity = ? AND field = 'approval_kept' "
                "ORDER BY seq",
                (self.run_id,),
            )
        return [json.loads(row["value"]) for row in rows]


def test_an_approval_keeps_its_decision_when_every_step_behind_it_is_kept(
    tmp_path: Path, backend: str
) -> None:
    case = _Offboarding(*store_case(tmp_path, backend, "kept")).done()

    retry_from(case.store, case.run_id, "ticket", by="ops", only=())
    result = case.run()

    # The check reads again. Nobody is asked: a no could stop nothing.
    assert result.status == "done"
    assert case.calls == ["ticket", "verify"]
    assert pending_approvals(case.store, case.run_id) == []
    # The decision was for what ticket gave before, and the record says so.
    assert case.kept() == [{"step": "ok", "after": ["ticket"], "by": "ops"}]
    said = render_report(run_report(case.store, case.run_id))
    assert "ok kept its decision" in said
    assert "The decision was made before ticket ran again." in said


@pytest.mark.parametrize("only", [("report",), None], ids=["only-a-later-step", "every-step"])
@pytest.mark.parametrize("answer", ["yes", "no"])
def test_an_approval_is_asked_again_when_a_step_behind_it_runs_again(
    tmp_path: Path, backend: str, only, answer: str
) -> None:
    case = _Offboarding(*store_case(tmp_path, backend, "asked")).done()

    retry_from(case.store, case.run_id, "ticket", by="ops", only=only)
    assert case.run().status == "waiting"
    assert case.calls == ["ticket"]
    assert case.kept() == []

    if answer == "yes":
        case.decide(approve, "bob")
        assert case.run().status == "done"
        again = ["disable"] if only is None else []
        assert case.calls == ["ticket", *again, "verify", "report"]
        return
    case.decide(deny, "bob", "not twice")
    result = case.run()
    # The no stops what was left. What ran on the first yes is named, not hidden.
    assert result.status == "denied"
    assert result.reason == (
        "ok denied by bob: not twice. Already run and not undone: disable, report"
    )
    assert case.calls == ["ticket"]
    assert run_status(case.store, case.run_id).status == "denied"
    steps = {step["name"]: step for step in run_report(case.store, case.run_id)["steps"]}
    assert steps["ok"]["denied"]["reason"] == (
        "denied by bob. Already run and not undone: disable, report"
    )
    # Every later start reads the same denial.
    assert case.run().reason == result.reason


def test_an_approval_asked_again_before_a_step_that_never_finished_takes_a_no(
    tmp_path: Path, backend: str
) -> None:
    case = _Offboarding(*store_case(tmp_path, backend, "unfinished"))
    case.fails.add("report")
    assert case.run().status == "waiting"
    case.decide(approve, "ann")
    with pytest.raises(ValueError, match="report is down"):
        case.run()
    case.fails.clear()
    case.calls.clear()

    # report is still to run, so a decision on ok decides something.
    retry_from(case.store, case.run_id, "ok", by="ops", only=())
    assert case.run().status == "waiting"
    case.decide(deny, "bob")
    result = case.run()

    assert result.status == "denied"
    assert result.reason == "ok denied by bob. Already run and not undone: disable"
    assert case.calls == []


def test_a_first_denial_names_no_step(tmp_path: Path, backend: str) -> None:
    case = _Offboarding(*store_case(tmp_path, backend, "first-no"))
    assert case.run().status == "waiting"
    case.decide(deny, "bob", "no")
    result = case.run()
    assert (result.status, result.reason) == ("denied", "ok denied by bob: no")


def test_naming_an_approval_is_refused_when_every_step_behind_it_is_kept(
    tmp_path: Path, backend: str
) -> None:
    case = _Offboarding(*store_case(tmp_path, backend, "idle")).done()

    for only in ((), ("ticket",)):
        with pytest.raises(RetryRefused) as refused:
            retry_from(case.store, case.run_id, "ok", by="ops", only=only)
        said = str(refused.value)
        assert "every step after approval ok is finished and this retry keeps it" in said
        assert "Name the steps to run again in only=, or omit only=" in said
    assert run_status(case.store, case.run_id).status == "done"
    assert case.run().status == "done"
    assert case.calls == []

    # With a step behind it named, or without only=, it is asked.
    retry_from(case.store, case.run_id, "ok", by="ops", only=("disable",))
    assert case.run().status == "waiting"


def test_an_approval_with_no_step_behind_it_is_asked_when_it_is_named(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "last")
    case = _Offboarding(store, run_id, "ticket", "ok").done()

    # Left to itself it keeps its decision.
    retry_from(store, run_id, "ticket", by="ops", only=())
    assert case.run().status == "done"
    assert case.kept() == [{"step": "ok", "after": ["ticket"], "by": "ops"}]

    # Named, its decision is all there is to do again.
    retry_from(store, run_id, "ok", by="ops", only=())
    assert case.run().status == "waiting"
    case.decide(deny, "bob")
    result = case.run()
    assert (result.status, result.reason) == ("denied", "ok denied by bob")


def test_each_approval_is_asked_for_the_work_behind_it(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "two")
    case = _Offboarding(store, run_id, "ticket", "ok", "disable", "ok2", "report")
    for name in ("ok", "ok2"):
        assert case.run().status == "waiting"
        case.decide(approve, "ann", step=name)
    assert case.run().status == "done"
    case.calls.clear()

    # ok stands before the step retried and is not touched. ok2 stands after it and report
    # is kept, so ok2 keeps its decision and the record names disable.
    retry_from(store, run_id, "disable", by="ops", only=())
    assert case.run().status == "done"
    assert case.calls == ["disable"]
    assert case.kept() == [{"step": "ok2", "after": ["disable"], "by": "ops"}]

    # report runs again and both approvals stand before it, so each is asked.
    retry_from(store, run_id, "ticket", by="ops", only=("report",))
    assert case.run().waiting_on.step == "ok"
    case.decide(approve, "bob", step="ok")
    assert case.run().waiting_on.step == "ok2"


def test_a_run_whose_stored_steps_name_no_approvals_is_asked_as_before(
    tmp_path: Path, backend: str
) -> None:
    """A run 0.2.0 started: its task mark does not say which steps are approvals, so naming
    one is not refused. It is asked, and a no says what had run."""

    case = _started_by_0_2_0(_Offboarding(*store_case(tmp_path, backend, "older")).done())

    retry_from(case.store, case.run_id, "ok", by="ops", only=())
    assert run_status(case.store, case.run_id).status == "queued"
    assert case.run().status == "waiting"
    case.decide(deny, "bob")
    assert case.run().reason == "ok denied by bob. Already run and not undone: disable, report"


def _started_by_0_2_0(case: _Offboarding) -> _Offboarding:
    """Take from the run's stored step list what 0.2.0 did not store: which are approvals."""

    with Store(case.store, policy=None) as db, db.transaction() as conn:
        key = f"{case.run_id}:task"
        row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
        mark = json.loads(row["result"])
        assert mark.pop("approvals") == ["ok"] and mark.pop("checks") == ["verify"]
        conn.execute("UPDATE idempotency SET result = ? WHERE key = ?", (json.dumps(mark), key))
    return case


def test_an_approval_named_in_only_is_asked_on_a_run_0_2_0_started(
    tmp_path: Path, backend: str
) -> None:
    case = _started_by_0_2_0(_Offboarding(*store_case(tmp_path, backend, "older-only")).done())

    # Nothing can say here that ok would keep its decision, so it is asked, not left out.
    retry_from(case.store, case.run_id, "ticket", by="ops", only=("ok",))
    result = case.run()
    assert (result.status, result.waiting_on.step) == ("waiting", "ok")
    assert case.kept() == []
    case.decide(approve, "bob")
    assert case.run().status == "done"
    assert case.calls == ["ticket", "verify"]


@pytest.mark.parametrize("stopped", ["denied", "timed-out"])
def test_an_approval_that_does_not_stand_approved_is_asked_again_with_every_step_kept(
    tmp_path: Path, backend: str, stopped: str
) -> None:
    """A no or a timeout beside steps that are all finished: naming the approval asks it
    again, with ``only=`` too, and no step behind it runs."""

    store, run_id = store_case(tmp_path, backend, f"again-{stopped}")
    case = _started_by_0_2_0(_Offboarding(store, run_id).done())
    retry_from(store, run_id, "ok", by="ops", only=())

    def stop() -> None:
        if stopped == "denied":
            assert case.run().status == "waiting"
            case.decide(deny, "bob")
            assert case.run().status == "denied"
        else:
            case.ok_timeout = 0
            assert case.run().status == "failed"
            case.ok_timeout = None

    stop()
    # The step list is stored by now, and the refusal is for an approval that stands.
    for only in ((), ("ticket",)):
        retry_from(store, run_id, "ok", by="ops", only=only)
        stop()
    retry_from(store, run_id, "ok", by="ops", only=())
    assert case.run().status == "waiting"
    case.decide(approve, "ann")
    assert case.run().status == "done"
    assert case.calls == ["ticket", "verify"]
    with pytest.raises(RetryRefused, match="every step after approval ok is finished"):
        retry_from(store, run_id, "ok", by="ops", only=())


def test_a_wait_that_got_its_signal_counts_as_finished_behind_an_approval(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "wait-behind")
    case = _Offboarding(store, run_id, "ticket", "ok", "pause", "report")
    assert case.run().status == "waiting"
    case.decide(approve, "ann")
    assert case.run().waiting_on.step == "pause"
    signal(store, run_id, "pause", {"go": True})
    assert case.run().status == "done"
    case.calls.clear()

    with pytest.raises(RetryRefused, match="every step after approval ok is finished"):
        retry_from(store, run_id, "ok", by="ops", only=())
    retry_from(store, run_id, "ticket", by="ops", only=())
    assert case.run().status == "done"
    assert case.calls == ["ticket"]
    assert case.kept() == [{"step": "ok", "after": ["ticket"], "by": "ops"}]


def test_an_approval_keeps_its_decision_when_what_it_shows_changed_and_nothing_is_left(
    tmp_path: Path, backend: str
) -> None:
    """The step it shows runs again and gives another amount. The payment is done and kept,
    so a no could stop nothing: the decision stands, and the record says what ran since."""

    store, run_id = store_case(tmp_path, backend, "shows")
    amount, calls = [100], []

    def quote() -> dict:
        calls.append("quote")
        return {"amount": amount[0]}

    def pay() -> dict:
        calls.append("pay")
        return {"paid": True}

    def start():
        return run(
            name="pay",
            goal="Pay the invoice",
            store=store,
            run_id=run_id,
            tool_allow={"bank"},
            steps=[
                Step("quote", tool="quote", system="bank"),
                Step("ok", approval=True, shows=lambda prior: {"amount": prior["quote"]["amount"]}),
                Step("pay", tool="pay", system="bank"),
            ],
            tools=[Tool("quote", quote), Tool("pay", pay)],
        )

    assert start().status == "waiting"
    approve(store, run_id, "ok", by="ann", request=asked_request(store, run_id))
    assert start().status == "done"
    amount[0] = 999_999
    retry_from(store, run_id, "quote", by="ops", only=())

    assert start().status == "done"
    assert calls == ["quote", "pay", "quote"]
    assert pending_approvals(store, run_id) == []
    said = render_report(run_report(store, run_id))
    assert "ok kept its decision" in said and "ok was asked again" not in said

    # With the payment to run again the approver is asked, and shown the new amount.
    retry_from(store, run_id, "quote", by="ops", only=("pay",))
    assert start().status == "waiting"
    [asked] = pending_approvals(store, run_id)
    assert asked["shows"] == {"amount": 999_999}
