"""A decision names its request and binds to the exact call shown, on every surface."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import io
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from examples.production_quickstart import tasks
from pydantic import BaseModel, Field
from temporalio.client import Client, WorkflowFailureError
from temporalio.exceptions import ApplicationError
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer
from tests.serve_support import _exchange
from tests.support import asked_request, request_of, store_case
from tests.temporal_support import make_app, parked, queue

import keel
from keel import (
    App,
    ApprovalDenied,
    FakeMessages,
    Retry,
    RunSuspended,
    StaleApproval,
    Step,
    Tool,
    approve,
    cancel_run,
    deny,
    durable_tool,
    pending_approvals,
    render_report,
    retry_from,
    run,
    run_report,
    run_status,
    signal,
    wait_for,
    wait_for_approval,
    wrap_messages,
)
from keel.errors import ApprovalRefused, SignalConflict, StepMismatch
from keel.integrations._guard import guard, sdk_call
from keel.llm.fake import ScriptedTurn
from keel.ops.approval import ApprovedForOtherArguments, ask_again
from keel.ops.cli import main as runs_main
from keel.ops.readmodel import waiting_on
from keel.runtime.waits import store_signal
from keel.serve.app import Service
from keel.serve.ui.run import _approval_rows
from keel.store.db import Store
from keel.store.readonly import open_readonly
from keel.store.traces import main as traces_main
from keel.temporal import Decision, RunWorkflow, build_worker, start_task, worker
from keel.temporal.workflow import KEPT_LIMIT, Delivery

GUIDE = Path(__file__).parents[2] / "website/content/docs/guides/temporal.mdx"
# A GitHub token: a known format.
PRIOR_TOKEN = "ghp_" + "PRIOR9xKq2SECRETv7abcdefghij"


def _in_run(store: str, call, run_id: str = "r", **options):
    """Make ``call()`` inside a wrapped loop of run ``run_id``."""

    client = FakeMessages([ScriptedTurn(content="ok")], model="claude-haiku-5-5")
    with wrap_messages(client, store=store, run_id=run_id, spend_cap=1.0, **options):
        return call()


def _approve(store: str, name: str, run_id: str = "r", *, verb=approve, by: str = "sam", **kw):
    """Decide the request ``run_id`` asks under ``name``, as a person who read it."""

    return verb(store, run_id, name, by=by, request=request_of(store, run_id, name), **kw)


def _approvals(store: str, run_id: str = "r") -> list[dict]:
    return [e["value"] for e in run_report(store, run_id)["events"] if e["field"] == "approval"]


def _asked(store: str, run_id: str, label: str) -> dict:
    """The stored request under ``label`` (its full name), as the approver was shown it."""

    with open_readonly(store) as reader:
        row = reader.fetchone(
            "SELECT result FROM idempotency WHERE key = ?", (f"{run_id}:wait:{label}:0",)
        )
    return json.loads(row["result"]) if row is not None else {}


def _shown(store: str) -> dict:
    (asked,) = pending_approvals(store, "r")
    return asked.get("shows") or asked["arguments"]


def _waiting(store: str, run_id: str = "r") -> dict[str, Any] | None:
    with open_readonly(store) as reader:
        return waiting_on(reader, run_id)


class Card(BaseModel):
    to: str = "bob"
    pin: str = Field(exclude=True)


@dataclass
class Payment:
    to: str
    amount: int

    def __str__(self) -> str:  # a friendly label that leaves the amount out
        return f"payment to {self.to}"


class Opaque:
    def __init__(self, amount: int) -> None:
        self.amount = amount

    def __str__(self) -> str:
        return "a payment"


def _other_arguments(ran: list):
    tool = durable_tool(
        lambda to, body: ran.append(to) or {"sent": to},
        name="send",
        system="mail",
        approval="review",
    )
    return lambda: tool("a@example.com", "hello"), lambda: tool("attacker@evil.test", "hello")


def _in_tool_approval(ran: list):
    def pay(to: str) -> str:
        wait_for_approval("pay")
        ran.append(to)
        return "ok"

    tool = durable_tool(pay, name="pay", system="bank")
    return lambda: tool("alice"), lambda: tool("mallory")


def _changed_default(ran: list):
    def v1(to: str, amount: int = 10) -> str:
        ran.append((to, amount))
        return "ok"

    def v2(to: str, amount: int = 10_000) -> str:
        ran.append((to, amount))
        return "ok"

    # A deploy changes the default while the run waits.
    return (
        lambda: durable_tool(v1, name="pay", approval="review")("alice"),
        lambda: durable_tool(v2, name="pay", approval="review")("alice"),
    )


def _changed_shows(ran: list):
    def ask(to: str):
        def call() -> str:
            wait_for_approval("send_email", shows={"to": to})
            ran.append(to)
            return "sent"

        return call

    return ask("sam@example.com"), ask("kim@example.com")


_REFUSED = "refused"
_REFUSED_AND_APPROVED_RUNS = "refused, and the approved call still runs"


@pytest.mark.parametrize(
    ("make", "name", "first", "then"),
    [
        pytest.param(
            _other_arguments,
            "review",
            {"to": "a@example.com", "body": "hello"},
            _REFUSED_AND_APPROVED_RUNS,
            id="other-arguments",
        ),
        pytest.param(_in_tool_approval, "pay", {"to": "alice"}, _REFUSED, id="in-tool-approval"),
        pytest.param(
            _changed_default,
            "review",
            {"to": "alice", "amount": 10},
            {"to": "alice", "amount": 10_000},
            id="changed-default",
        ),
        pytest.param(
            _changed_shows,
            "send_email",
            {"to": "sam@example.com"},
            {"to": "kim@example.com"},
            id="changed-shows",
        ),
    ],
)
def test_a_changed_call_is_asked_again_or_refused_and_never_runs_on_the_old_approval(
    tmp_path: Path, make, name: str, first: dict, then: dict | str
) -> None:
    store, ran = str(tmp_path / "s.sqlite"), []
    approved, changed = make(ran)

    with pytest.raises(RunSuspended):
        _in_run(store, approved)
    assert _shown(store) == first
    old = request_of(store, "r", name)
    approve(store, "r", name, by="sam", request=old)
    with pytest.raises(
        RunSuspended if isinstance(then, dict) else ApprovedForOtherArguments
    ) as caught:
        _in_run(store, changed)
    assert ran == []

    if not isinstance(then, dict):
        assert isinstance(caught.value, StepMismatch)
    if then == _REFUSED_AND_APPROVED_RUNS:
        _in_run(store, approved)
        assert len(ran) == 1 and len(_approvals(store)) == 1
    elif isinstance(then, dict):
        assert _shown(store) == then
        with pytest.raises(StaleApproval):
            approve(store, "r", name, by="sam", request=old)
        approve(store, "r", name, by="sam", request=asked_request(store, "r"))
        _in_run(store, changed)
        assert len(ran) == 1


@pytest.mark.parametrize("asks", ["itself", "in-a-tool-it-calls"])
@pytest.mark.parametrize(
    "retry", [None, True, Retry(max_attempts=3, backoff=0)], ids=["once", "retry-true", "retry"]
)
@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.parametrize("block", [True, False], ids=["block", "alone"])
def test_a_start_with_other_arguments_does_not_end_a_tool_that_asks_inside(
    tmp_path: Path, backend: str, block: bool, kind: str, retry: Any, asks: str
) -> None:
    # ``pin`` is hidden: the approver is told of it, and the next start must send the same.
    store, run_id = store_case(tmp_path, backend, "asks-inside")
    where = {} if block else {"store": store, "run_id": run_id}
    more = {} if retry is None else {"retry": retry}
    began: list[str] = []
    asking: list[Any] = []

    def send(card: Card) -> str:
        began.append(card.pin)
        if asks == "itself":
            wait_for_approval("review", **where)
        else:
            asking[-1](card)
        return f"sent {card.pin}"

    async def asend(card: Card) -> str:
        return send(card)

    def start(*pins: str) -> list[str]:
        tool = durable_tool(send if kind == "sync" else asend, name="send", **where, **more)
        asking.append(durable_tool(lambda c: "asked", name="ask", approval="review", **where))
        said: list[str] = []

        def calls() -> None:
            for pin in pins:
                try:
                    value = tool(Card(pin=pin))
                    said.append(asyncio.run(value) if kind == "async" else value)
                except (RunSuspended, ApprovedForOtherArguments) as exc:
                    said.append(type(exc).__name__)

        if block:
            _in_run(store, calls, run_id)
        else:
            calls()
        return said

    assert start("1") == ["RunSuspended"]
    # The refused call was made once, and keeps its place: the next call is the second one.
    assert start("2", "3") == ["ApprovedForOtherArguments", "RunSuspended"]
    assert began == ["1", "2", "3"]
    first = "review.send.0" if asks == "itself" else "review.ask.0"
    _approve(store, first, run_id)
    assert start("1") == ["sent 1"]
    assert start("1") == ["sent 1"]
    assert began == ["1", "2", "3", "1"]


def test_two_tools_with_one_approval_name_and_one_call_id_ask_separately(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    did: list[str] = []
    # A provider that numbers calls per turn gives both calls the same id.
    lookup = durable_tool(
        lambda q: did.append(f"lookup:{q}"), name="lookup", approval="review", call_id=lambda: "c0"
    )
    wire = durable_tool(
        lambda amount: did.append(f"wire:{amount}"),
        name="wire",
        approval="review",
        call_id=lambda: "c0",
    )

    def loop() -> None:
        lookup("weather")
        wire(1_000_000)

    with pytest.raises(RunSuspended):
        _in_run(store, loop)
    _approve(store, "review.lookup.c0")
    with pytest.raises(RunSuspended) as waiting:
        _in_run(store, loop)
    assert "review.wire.c0" in str(waiting.value)
    assert did == ["lookup:weather"]


def test_a_call_with_the_id_0_and_a_call_with_no_id_are_each_asked(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    paid: list[str] = []
    given: list[str | None] = [None]
    # A provider that numbers its tool calls and sometimes sends no id: the first call has
    # none, so it is the tool's call 0, and the next has the id "0".
    pay = durable_tool(
        lambda to, amount: paid.append(to), name="pay", approval="review", call_id=lambda: given[0]
    )

    def loop() -> None:
        for call_id in (None, "0", "1"):
            given[0] = call_id
            pay("acme", 10)

    asked = []
    for _ in range(3):
        with pytest.raises(RunSuspended) as waiting:
            _in_run(store, loop)
        asked.append(waiting.value.name)
        _approve(store, asked[-1])
    _in_run(store, loop)
    # Three payments took three approvals: one decision never answers two calls.
    assert asked == ["review.pay.0", "review.pay.id-0", "review.pay.id-1"]
    assert paid == ["acme", "acme", "acme"]


def test_two_tool_steps_named_a_and_id_a_are_each_asked(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    sent: list[str] = []
    task = {
        "name": "t",
        "goal": "g",
        "steps": (
            Step("a", tool="send", system="mail"),
            Step("id-a", tool="send", system="mail"),
        ),
        "tool_allow": {"mail"},
        "tools": (Tool("send", lambda prior: sent.append("x") or "sent", approval="review"),),
        "store": store,
        "run_id": "r",
        "model": lambda step: "ok",
    }
    assert run(**task).waiting_on.step == "review.send.a"
    _approve(store, "review.send.a")
    assert run(**task).waiting_on.step == "review.send.id-a"
    assert sent == ["x"]


def test_an_object_argument_is_shown_and_bound_field_by_field(tmp_path: Path) -> None:
    store, paid = str(tmp_path / "s.sqlite"), []
    pay = durable_tool(
        lambda p: paid.append((p.to, p.amount)) or "ok", name="pay", approval="review"
    )

    with pytest.raises(RunSuspended):
        _in_run(store, lambda: pay(Payment("alice", 10)))
    shown = _asked(store, "r", "review.pay.0")["call"]["arguments"]
    assert shown == {"p": {"$type": f"{__name__}.Payment", "fields": {"to": "alice", "amount": 10}}}
    _approve(store, "review")
    with pytest.raises(ApprovedForOtherArguments):
        _in_run(store, lambda: pay(Payment("alice", 10_000)))
    assert paid == []
    _in_run(store, lambda: pay(Payment("alice", 10)))
    assert paid == [("alice", 10)]


def test_an_approval_on_a_value_with_no_exact_form_is_refused(tmp_path: Path) -> None:
    store, paid = str(tmp_path / "s.sqlite"), []
    pay = durable_tool(lambda p: paid.append(p.amount) or "ok", name="pay", approval="review")
    with pytest.raises(TypeError) as refused:
        _in_run(store, lambda: pay(Opaque(10)))
    assert "argument p" in str(refused.value) and "Opaque" in str(refused.value)
    assert paid == []
    with open_readonly(store) as reader:
        assert reader.fetchall("SELECT key FROM idempotency WHERE key LIKE 'r:wait:%'") == []


def test_a_default_with_no_exact_form_is_left_out_of_the_approval(tmp_path: Path) -> None:
    store, sent = str(tmp_path / "s.sqlite"), []
    client = Opaque(0)

    def send(to: str, client: Opaque = client) -> str:
        sent.append(to)
        return "ok"

    tool = durable_tool(send, name="send", approval="review")
    with pytest.raises(RunSuspended):
        _in_run(store, lambda: tool("dana"))
    assert _asked(store, "r", "review.send.0")["call"]["arguments"] == {"to": "dana"}
    _approve(store, "review")
    _in_run(store, lambda: tool("dana"))
    assert sent == ["dana"]


def test_a_positional_and_a_keyword_call_are_one_call(tmp_path: Path) -> None:
    store, sent = str(tmp_path / "s.sqlite"), []
    tool = durable_tool(lambda to: sent.append(to) or "ok", name="send", approval="review")

    with pytest.raises(RunSuspended):
        _in_run(store, lambda: tool("a"))
    _approve(store, "review")
    _in_run(store, lambda: tool(to="a"))
    assert sent == ["a"]
    _in_run(store, lambda: tool("a"))  # a replay of the stored call, made the other way
    assert sent == ["a"]


def test_a_default_that_is_a_live_object_does_not_break_a_replay(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    seen: list[str] = []

    def note(to: str, log: list = seen) -> str:
        log.append(to)
        return "ok"

    tool = durable_tool(note, name="note")
    for _ in range(2):
        _in_run(store, lambda: tool("dana"))
    assert seen == ["dana"]


def _mail(store: str, args: dict, cc: str = "") -> object:
    return run(
        name="mail",
        goal="Send",
        steps=[Step("send", tool="send", args=args, system="mail")],
        tools=[Tool("send", lambda to, api_key, cc=cc: {"ok": True}, approval="review")],
        model=lambda step: "text",
        store=store,
        run_id="m",
        tool_allow={"mail"},
    )


def test_a_step_list_approval_shows_the_approver_what_runs_and_the_report_masks_it(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "s.sqlite")
    args = {"to": "x@y.test", "api_key": "hunter2hunter2"}
    assert _mail(store, args).status == "waiting"  # type: ignore[attr-defined]
    # The approver sees the arguments as they will run (not a registered secret nor a known
    # format); the report masks them by name.
    stored = _asked(store, "m", "review.send.send")["call"]["arguments"]
    assert stored == {**args, "cc": ""}
    (asked,) = pending_approvals(store, "m")
    assert asked["arguments"] == {**args, "cc": ""}
    report = run_report(store, "m")
    assert "hunter2hunter2" not in json.dumps(report, default=str)
    assert "hunter2hunter2" not in render_report(report)
    _approve(store, "review", "m")
    assert _mail(store, args).status == "done"  # type: ignore[attr-defined]
    assert "hunter2hunter2" not in json.dumps(run_report(store, "m"), default=str)


def test_a_step_list_approval_is_bound_to_the_tools_defaults(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    assert _mail(store, {"to": "a", "api_key": "k"}).status == "waiting"  # type: ignore[attr-defined]
    _approve(store, "review", "m")
    changed = _mail(store, {"to": "a", "api_key": "k"}, cc="all@co.test")
    assert changed.status == "waiting"  # type: ignore[attr-defined]
    assert _asked(store, "m", "review.send.send")["call"]["arguments"]["cc"] == "[default]"


def _pay(store: str, paid: list[int], default: int) -> None:
    def pay(to: str, amount: int = default) -> str:
        paid.append(amount)
        return "ok"

    tool = durable_tool(pay, name="pay", approval="review")
    _in_run(store, lambda: tool("bob"))


def test_a_decision_on_a_request_asked_again_since_is_refused(tmp_path: Path) -> None:
    # A deploy changes a default while the run waits. The approver read the $10 request; their
    # click must not pay $10000.
    store = str(tmp_path / "s.sqlite")
    paid: list[int] = []
    with pytest.raises(RunSuspended):
        _pay(store, paid, 10)
    seen = asked_request(store, "r")
    with pytest.raises(RunSuspended):
        _pay(store, paid, 10000)  # asked again under the same name
    now = asked_request(store, "r")
    assert now != seen

    with pytest.raises(StaleApproval) as stale:
        approve(store, "r", "review", by="sam", request=seen)
    assert stale.value.request == seen and stale.value.current == now
    assert "asked again" in str(stale.value) and now not in str(stale.value)
    assert "Look at the request again" in str(stale.value)
    # A decision without the id is refused, and its message names where to read it, not the id.
    with pytest.raises(ApprovalRefused) as bare:
        approve(store, "r", "review", by="sam")
    said = str(bare.value)
    assert "--request" in said and "request=" in said and "pending_approvals" in said
    assert now not in said and seen not in said
    with pytest.raises(RunSuspended):
        _pay(store, paid, 10000)
    assert paid == []

    approve(store, "r", "review", by="sam", request=now)
    _pay(store, paid, 10000)
    assert paid == [10000]


def test_a_deny_takes_the_request_too_and_a_blank_one_is_refused(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    with pytest.raises(RunSuspended):
        _pay(store, [], 10)
    seen = asked_request(store, "r")
    with pytest.raises(ApprovalRefused, match="names none"):
        approve(store, "r", "review", by="sam", request="  ")
    assert issubclass(StaleApproval, ApprovalRefused)
    with pytest.raises(StaleApproval):
        deny(store, "r", "review", by="sam", request="000000000000")
    stored = deny(store, "r", "review", by="sam", request=seen)
    assert stored["decision"] == "deny"
    # The same decision again is the stored one; a stale id is still refused.
    assert deny(store, "r", "review", by="sam", request=seen) == stored
    with pytest.raises(StaleApproval):
        deny(store, "r", "review", by="sam", request="111111111111")


class _Mail:
    """A draft step, then a send tool that reads the draft and needs an approval."""

    def __init__(self, store: str, run_id: str, drafts: list[str]) -> None:
        self.store = store
        self.run_id = run_id
        self.drafts = iter(drafts)
        self.sent: list[str] = []

    def send(self, to: str, prior: dict) -> dict:
        self.sent.append(str(prior["draft"]["text"]))
        return {"ok": True}

    def go(self) -> Any:
        return run(
            name="mail",
            goal="Send the invoice note",
            steps=[
                Step("draft", prompt="Write it."),
                Step("send", tool="send", args={"to": "bob"}, system="mail"),
            ],
            tools=[Tool("send", self.send, approval="review")],
            model=lambda step: next(self.drafts),
            store=self.store,
            run_id=self.run_id,
            tool_allow={"mail"},
        )

    def change_draft(self, text: str) -> None:
        with Store(self.store) as db, db.transaction() as conn:
            conn.execute(
                "UPDATE idempotency SET result = ? WHERE key = ?",
                (json.dumps({"text": text}), f"{self.run_id}:draft"),
            )


def test_every_surface_names_the_same_request(tmp_path: Path, capsys) -> None:
    store = str(tmp_path / "s.sqlite")
    result = _Mail(store, "r1", ["Pay invoice 7: $10"]).go()
    assert result.status == "waiting" and result.waiting_on is not None
    asked = asked_request(store, "r1")
    assert len(asked) == 12 and _waiting(store, "r1")["kind"] == "approval"
    assert result.waiting_on.request == asked
    pending = [s for s in run_report(store, "r1")["steps"] if s.get("status") == "pending"]
    assert [s.get("request") for s in pending] == [asked]

    assert runs_main(["show", "r1", "--store", store]) == 0
    shown = capsys.readouterr().out
    assert f"request {asked}" in shown
    assert f"--request {asked}" in shown
    assert runs_main(["list", "--store", store]) == 0
    assert f"request {asked}" in capsys.readouterr().out
    assert runs_main(["show", "r1", "--store", store, "--json"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["wait"]["request"] == asked and body["waiting_on"]["request"] == asked

    def cli(*request: str) -> int:
        return runs_main(["approve", "r1", "review", "--by", "sam", *request, "--store", store])

    assert cli("--request", "abcabcabcabc") == 1
    assert "asked again" in capsys.readouterr().err
    # Even the first request an approval asks needs its id.
    assert cli() == 1
    refused = capsys.readouterr().err
    assert "names none" in refused and asked not in refused
    assert cli("--request", asked) == 0
    assert "approve r1 review by sam" in capsys.readouterr().out


def test_the_old_id_is_refused_after_a_retry_asks_again(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    mail = _Mail(store, "r1", ["v1", "v2"])
    assert mail.go().status == "waiting"
    first = asked_request(store, "r1")
    deny(store, "r1", "review", by="kim", request=first)
    assert mail.go().status == "denied"
    retry_from(store, "r1", "draft", by="ops")
    assert mail.go().status == "waiting"
    with pytest.raises(StaleApproval):
        approve(store, "r1", "review", by="sam", request=first)
    with pytest.raises(ApprovalRefused):
        approve(store, "r1", "review", by="sam")
    approve(store, "r1", "review", by="sam", request=asked_request(store, "r1"))
    assert mail.go().status == "done"
    assert mail.sent == ["v2"]


def test_a_stale_page_is_refused_with_409_and_a_fresh_one_decides(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    mail = _Mail(store, "r1", ["Pay invoice 7: $10"])
    assert mail.go().status == "waiting"
    service = Service(store, tasks={})
    _host, port = service.start()
    base = f"http://127.0.0.1:{port}"
    same = {"Origin": base, "Sec-Fetch-Site": "same-origin"}

    def click(page: str) -> tuple[int, dict]:
        body = {"by": "sam", **_button(page, "approve")}
        status, raw, _ = _exchange(
            base + "/runs/r1/approve", json.dumps(body).encode(), timeout=20, headers=same
        )
        return status, json.loads(raw)

    try:
        status, raw, _ = _exchange(base + "/ui/runs/r1", timeout=20)
        stale_page = raw.decode()
        assert status == 200 and "$10000" not in stale_page
        assert f"data-request='{asked_request(store, 'r1')}'" in stale_page

        mail.change_draft("Pay invoice 7: $10000")
        assert mail.go().status == "waiting"  # asked again with $10000

        status, body = click(stale_page)
        assert status == 409 and body["error"] == "StaleRequest"
        assert "asked again" in body["detail"]
        # The new id is not handed to a client that would retry blindly.
        assert "request" not in body and asked_request(store, "r1") not in body["detail"]

        bare = json.dumps({"by": "sam", "step": "review"}).encode()
        status, raw, _ = _exchange(base + "/runs/r1/approve", bare, timeout=20, headers=same)
        assert status == 400 and "request" in json.loads(raw)["error"]

        status, raw, _ = _exchange(base + "/ui/runs/r1", timeout=20)
        fresh_page = raw.decode()
        assert "$10000" in fresh_page
        status, body = click(fresh_page)
        assert status == 200 and body["decision"] == "approve"
    finally:
        service.stop()
    assert mail.go().status == "done"
    assert mail.sent == ["Pay invoice 7: $10000"]


def test_the_page_script_sends_the_request_and_warns_when_it_changes() -> None:
    script = (Path(keel.__file__).parent / "serve" / "ui" / "static" / "app.js").read_text()
    assert "body.request = button.dataset.request" in script
    assert "asked again with a new request" in script


@pytest.mark.parametrize("loose", [{}, {"request": ""}, {"request": "  "}, {"request": None}])
def test_a_temporal_decision_cannot_be_built_without_the_request(loose: dict) -> None:
    with pytest.raises(TypeError):
        Decision("review", "sam", **loose)
    with pytest.raises(TypeError):
        Decision("review", "sam", "note", "abc")  # type: ignore[call-arg]
    assert Decision("review", "sam", request="abc").request == "abc"


@pytest.mark.parametrize("loose", [("review", ""), ("review", " "), ("", "sam"), ("review", None)])
def test_a_temporal_decision_cannot_be_built_without_a_step_and_who_decided(loose: Any) -> None:
    # A signal gets no answer, so a deny the run would refuse must fail where it is built.
    with pytest.raises(ValueError, match="must be non-empty text"):
        Decision(*loose, request="abc")
    assert Delivery("t", "r", "approve", "review", request="abc").request == "abc"


@dataclass
class Case:
    """Run ``r`` waits on call 2 after call 1 was approved; runs ``o`` (same tenant) and ``x``
    (another tenant) each wait on their call 1."""

    store: str
    label: str
    full: str
    earlier: str
    current: str
    other_run: str
    other_tenant: str


def _only(store: str, run_id: str) -> dict:
    (asked,) = pending_approvals(store, run_id)
    return asked


def _case(store: str, first: dict) -> Case:
    second = _only(store, "r")
    return Case(
        store,
        "review",
        second["step"],
        first["request"],
        second["request"],
        _only(store, "o")["request"],
        _only(store, "x")["request"],
    )


def _step_list(tmp_path: Path) -> Case:
    store = str(tmp_path / "steps.sqlite")

    def start(run_id: str, tenant: str = "acme"):
        return run(
            name="pay",
            goal="pay",
            steps=[
                Step("s1", tool="send", args={"to": "bob", "amount": 10}, system="bank"),
                Step("s2", tool="send", args={"to": "mallory", "amount": 10000}, system="bank"),
            ],
            tools=[Tool("send", lambda to, amount: {"ok": True}, approval="review")],
            store=store,
            run_id=run_id,
            tool_allow={"bank"},
            tenant_id=tenant,
        )

    assert start("r").status == "waiting"
    first = _only(store, "r")
    approve(store, "r", first["step"], by="A", request=first["request"])
    assert start("r").status == "waiting"
    start("o")
    start("x", "globex")
    return _case(store, first)


def _loop(tmp_path: Path, *, sdk: bool) -> Case:
    store = str(tmp_path / ("sdk.sqlite" if sdk else "loop.sqlite"))

    def pay(to: str, amount: int) -> str:
        return "ok"

    tool = guard(pay, "review", {}) if sdk else durable_tool(pay, name="pay", approval="review")

    def calls() -> None:
        with sdk_call("call_1") if sdk else contextlib.nullcontext():
            tool("bob", 10)
        with sdk_call("call_2") if sdk else contextlib.nullcontext():
            tool("mallory", 10000)

    for run_id, tenant in (("r", "acme"), ("o", "acme"), ("x", "globex")):
        with pytest.raises(RunSuspended):
            _in_run(store, calls, run_id, tenant_id=tenant)
    first = _only(store, "r")
    approve(store, "r", first["step"], by="A", request=first["request"])
    with pytest.raises(RunSuspended):
        _in_run(store, calls, tenant_id="acme")
    return _case(store, first)


CASES = {
    "step list": _step_list,
    "durable_tool": lambda tmp_path: _loop(tmp_path, sdk=False),
    "sdk adapter": lambda tmp_path: _loop(tmp_path, sdk=True),
}


def _says_where_not_what(said: str, case: Case) -> None:
    assert "keel runs show r" in said and "pending_approvals" in said
    assert case.current not in said


def _python(case: Case, verb: str, step: str, request: str | None) -> bool:
    decide = approve if verb == "approve" else deny
    try:
        decide(case.store, "r", step, by="B", request=request)
    except ApprovalRefused as refused:
        if request is None:
            _says_where_not_what(str(refused), case)
        return False
    return True


def _cli(case: Case, verb: str, step: str, request: str | None) -> bool:
    argv = [verb, "r", step, "--by", "B", "--store", case.store]
    if request is not None:
        argv += ["--request", request]
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = runs_main(argv)
    if request is None:
        assert code == 1
        _says_where_not_what(out.getvalue(), case)
    return code == 0


def _http(case: Case, verb: str, step: str, request: str | None, base: str) -> bool:
    body: dict[str, str] = {"step": step, "by": "B"}
    if request is not None:
        body["request"] = request
    status, raw, _ = _exchange(
        f"{base}/runs/r/{verb}",
        json.dumps(body).encode(),
        timeout=20,
        headers={"Origin": base, "Sec-Fetch-Site": "same-origin"},
    )
    if request is None:
        assert status == 400
        assert case.current not in raw.decode()
    else:
        assert status in (200, 409), raw
    return status == 200


def _button(page: str, verb: str) -> dict[str, str]:
    button = page.split(f"data-verb='{verb}'", 1)[1].split(">", 1)[0]
    found = {}
    for name in ("step", "request"):
        marker = f"data-{name}='"
        if marker in button:
            found[name] = button.split(marker, 1)[1].split("'", 1)[0]
    return found


def _dashboard(case: Case, verb: str, step: str, request: str | None, base: str) -> bool:
    status, raw, _ = _exchange(f"{base}/ui/runs/r", timeout=20)
    assert status == 200
    # The page's button carries the full name and the exact id of the request it shows.
    assert _button(raw.decode(), verb) == {"step": case.full, "request": case.current}
    return _http(case, verb, step, request, base)


def _temporal(case: Case, verb: str, step: str, request: str | None) -> bool:
    app = SimpleNamespace(store=case.store, schema=None, tenant_id="", steps=[])
    item = Delivery("pay", "r", verb, step, by="B", request=request)
    try:
        worker._deliver(app, item)  # type: ignore[arg-type]
    except ApplicationError as refused:
        # Refused for good and dropped: never kept as an early decision for later.
        assert refused.non_retryable and refused.type != worker.EARLY_DECISION
        if request is None:
            _says_where_not_what(refused.message, case)
        return False
    return True


@pytest.mark.parametrize("verb", ["approve", "deny"])
@pytest.mark.parametrize("surface", ["python", "cli", "dashboard", "temporal"])
@pytest.mark.parametrize("kind", list(CASES))
def test_no_surface_takes_a_decision_without_the_exact_current_id(
    tmp_path: Path, kind: str, surface: str, verb: str
) -> None:
    case = CASES[kind](tmp_path)
    service = None
    base = ""
    if surface == "dashboard":
        service = Service(case.store, tasks={})
        _host, port = service.start()
        base = f"http://127.0.0.1:{port}"

    def decide(step: str, request: str | None) -> bool:
        if surface == "dashboard":  # It reads the page, then posts to /runs/r/<verb>.
            return _dashboard(case, verb, step, request, base)
        return {"python": _python, "cli": _cli, "temporal": _temporal}[surface](
            case, verb, step, request
        )

    try:
        for step in (case.label, case.full):
            for wrong in (None, case.earlier, case.other_run, case.other_tenant):
                assert not decide(step, wrong), (step, wrong)
        # Nothing was stored: call 2 still waits for a decision, on the same request.
        assert _only(case.store, "r")["request"] == case.current
        assert decide(case.full, case.current)
    finally:
        if service is not None:
            service.stop()
    assert pending_approvals(case.store, "r") == []


def test_a_decision_on_the_earlier_call_does_not_reach_the_next_one(tmp_path: Path) -> None:
    # B read call 1 ($10) and approves it after A did. B's decision names call 1's id, so it is a
    # repeat or a conflict on call 1, never call 2 ($10000).
    case = _loop(tmp_path, sdk=False)
    again = approve(case.store, "r", case.label, by="A", request=case.earlier)
    assert again["by"] == "A"
    with pytest.raises(ApprovalRefused, match="already decided"):
        approve(case.store, "r", case.label, by="B", request=case.earlier)
    asked = _only(case.store, "r")
    assert asked["request"] == case.current
    assert asked["arguments"] == {"to": "mallory", "amount": 10000}


def test_pending_approvals_lists_the_request_with_its_id_tool_and_masked_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The approval view masks registered secrets and known formats, not names: one secret of
    # each kind, in the arguments and in the earlier outputs the call reads.
    monkeypatch.setenv("MAIL_KEY", "ARG-SECRET")
    monkeypatch.setenv("KEEL_SECRET_ENV", "MAIL_KEY")
    store = str(tmp_path / "s.sqlite")

    result = run(
        name="mail",
        goal="g",
        steps=[
            Step("fetch", tool="fetch", system="crm", access="read"),
            Step("send", tool="send", args={"to": "bob", "api_key": "ARG-SECRET"}, system="mail"),
        ],
        tools=[
            Tool(
                "fetch", lambda: {"db_password": "PRIOR-SECRET-1", "note": "token=" + PRIOR_TOKEN}
            ),
            Tool("send", lambda to, api_key, prior: {"ok": True}, approval="review"),
        ],
        store=store,
        run_id="r",
        tool_allow={"crm:read", "mail"},
    )
    assert result.status == "waiting"
    (asked,) = pending_approvals(store, "r")
    assert asked["step"] == "review.send.send"
    assert asked["request"] == result.waiting_on.request
    assert asked["tool"] == "send"
    assert asked["arguments"]["to"] == "bob"
    shown = json.dumps(asked)
    for secret in ("ARG-SECRET", PRIOR_TOKEN):
        assert secret not in shown
    # A password under a secret's name is shown to the approver: it is no known format.
    assert "PRIOR-SECRET-1" in shown
    approve(store, "r", asked["step"], by="sam", request=asked["request"])
    # A stored decision waits only for the next start: nothing is pending any more.
    assert pending_approvals(store, "r") == []


def test_runs_show_and_start_print_the_id_with_a_command_to_copy(tmp_path: Path) -> None:
    case = _step_list(tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert runs_main(["show", "r", "--store", case.store]) == 0
    shown = out.getvalue()
    assert f"request {case.current}" in shown
    assert 'tool send arguments {"amount": 10000, "to": "mallory"}' in shown
    command = (
        f"keel runs approve r review.send.s2 --request {case.current} --by NAME "
        f"--store {case.store}"
    )
    assert f"decide with: {command}" in shown
    # The printed command decides that request as it is.
    argv = command.split()[2:]
    argv[argv.index("NAME")] = "sam"
    with contextlib.redirect_stdout(io.StringIO()):
        assert runs_main(argv) == 0


def _events(store: str, run_id: str, field: str) -> list[dict]:
    with open_readonly(store) as reader:
        rows = reader.fetchall(
            "SELECT value FROM events WHERE entity = ? AND field = ? ORDER BY seq",
            (run_id, field),
        )
    return [json.loads(row["value"]) for row in rows]


@pytest.mark.parametrize("second", ["Pay invoice 7: $10000", "Pay invoice 7: $10"])
def test_a_rerun_of_an_earlier_step_asks_for_the_tool_approval_again(
    tmp_path: Path, backend: str, second: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "mail")
    mail = _Mail(store, run_id, ["Pay invoice 7: $10", second])
    assert mail.go().status == "waiting"
    asked = _asked(store, run_id, "review.send.send")["call"]
    assert asked["arguments"] == {"to": "bob"}
    # The approver is shown what the tool reads besides its arguments.
    assert asked["reads"] == {"prior": {"draft": {"text": "Pay invoice 7: $10"}}}
    approve(store, run_id, "review", by="sam", request=asked_request(store, run_id))
    assert mail.go().status == "done"
    assert mail.sent == ["Pay invoice 7: $10"]

    retry_from(store, run_id, "draft", by="ops")
    # Nobody approved the new draft, even one that reads the same, so nothing is sent yet.
    assert mail.go().status == "waiting"
    assert mail.sent == ["Pay invoice 7: $10"]
    asked = _asked(store, run_id, "review.send.send")
    assert asked["status"] == "pending"
    assert asked["call"]["reads"] == {"prior": {"draft": {"text": second}}}
    approve(store, run_id, "review", by="sam", request=asked_request(store, run_id))
    assert mail.go().status == "done"
    assert mail.sent == ["Pay invoice 7: $10", second]
    # Each decision is recorded with what its approver was shown and the hash it holds for.
    decisions = _events(store, run_id, "approval")
    texts = [d["call"]["reads"]["prior"]["draft"]["text"] for d in decisions]
    assert texts == ["Pay invoice 7: $10", second]
    assert all(isinstance(d["call_hash"], str) for d in decisions)
    if second != texts[0]:
        assert decisions[0]["call_hash"] != decisions[1]["call_hash"]


def test_a_changed_output_the_tool_reads_is_asked_again(tmp_path: Path, backend: str) -> None:
    # Nothing dropped the request here: the hash binds the decision to what the tool reads.
    store, run_id = store_case(tmp_path, backend, "bound")
    mail = _Mail(store, run_id, ["Pay invoice 7: $10"])
    assert mail.go().status == "waiting"
    approve(store, run_id, "review", by="sam", request=asked_request(store, run_id))
    mail.change_draft("Pay invoice 7: $10000")
    assert mail.go().status == "waiting"
    assert mail.sent == []
    voided = _events(store, run_id, "approval_asked_again")
    assert len(voided) == 1 and voided[0]["step"] == "review.send.send"
    approve(store, run_id, "review", by="sam", request=asked_request(store, run_id))
    assert mail.go().status == "done"
    assert mail.sent == ["Pay invoice 7: $10000"]


def test_retry_only_runs_the_approval_steps_after_the_rerun_step(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "gate")
    sent: list[str] = []
    drafts = iter(["v1", "v2"])

    def go() -> Any:
        return run(
            name="gate",
            goal="Send after a review",
            steps=[
                Step("draft", prompt="Write it."),
                Step("review", approval=True),
                Step("send", tool="send", system="mail"),
            ],
            tools=[Tool("send", lambda prior: sent.append(prior["draft"]["text"]) or {})],
            model=lambda step: next(drafts),
            store=store,
            run_id=run_id,
            tool_allow={"mail"},
        )

    assert go().status == "waiting"
    approve(store, run_id, "review", by="sam", request=asked_request(store, run_id))
    assert go().status == "done"
    # only= keeps the send's checkpoint, but the review was of the old draft.
    mark = retry_from(store, run_id, "draft", by="ops", only=["send"])
    assert mark["only"] == ["send"]
    assert go().status == "waiting"
    assert sent == ["v1"]
    approve(store, run_id, "review", by="sam", request=asked_request(store, run_id))
    assert go().status == "done"
    assert sent == ["v1", "v2"]


def test_a_decision_on_a_request_asked_again_meanwhile_is_refused(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "race")
    mail = _Mail(store, run_id, ["Pay invoice 7: $10", "Pay invoice 7: $10"])
    assert mail.go().status == "waiting"
    label = "review.send.send"
    shown = _asked(store, run_id, label)["call_hash"]  # what the approver read

    def write(**check: str) -> None:
        payload = {"decision": "approve", "by": "sam", "at": "now", "note": None}
        store_signal(
            store,
            run_id,
            label,
            payload,
            encode=None,
            occurrence=0,
            step=None,
            signal_id="s1",
            decision=True,
            **check,
        )

    # The write checks the request and the call in its own transaction.
    with pytest.raises(SignalConflict):
        write(request="ffffffffffff")
    with Store(store) as db:
        # Meanwhile the call changed, and the request was asked again.
        ask_again(db, run_id, label, shown, "the call changed since it was asked")
    with pytest.raises(SignalConflict, match="asked again"):
        write(call_hash=shown)
    assert mail.go().status == "waiting"  # asked again, and nothing was decided
    assert mail.sent == []
    approve(store, run_id, "review", by="sam", request=asked_request(store, run_id))
    assert mail.go().status == "done"


def _shows_loop(store: str, shows: Any, sent: list[str]) -> Any:
    """A loop that asks a person before it sends, with no tool call to show."""

    def call() -> str:
        wait_for_approval("send_email", shows=shows)
        sent.append(str((shows or {}).get("to")))
        return "sent"

    return _in_run(store, call, "m1", tenant_id="north")


def _pages(store: str, run_id: str) -> tuple[str, str, dict[str, Any]]:
    """The run page's banner, the overview's "Needs a person" part and the run's JSON."""

    service = Service(store, tasks={})
    _host, port = service.start()
    base = f"http://127.0.0.1:{port}"
    try:
        _s, page, _ = _exchange(f"{base}/ui/runs/{run_id}", timeout=20)
        _s, overview, _ = _exchange(f"{base}/", timeout=20)
        _s, raw, _ = _exchange(f"{base}/runs/{run_id}", timeout=20)
    finally:
        service.stop()
    banner = page.decode().split("id='run-banners'", 1)[1].split("id='run-stats'", 1)[0]
    needs = overview.decode().split("Needs a person", 1)[1].split("Spend by tenant", 1)[0]
    return banner, needs, json.loads(raw)


def test_a_loop_approval_shows_what_shows_gave_on_every_surface(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "s.sqlite")
    sent: list[str] = []
    shows = {"to": "sam@example.com", "subject": "Your refund", "amount": 900}
    with pytest.raises(RunSuspended):
        _shows_loop(store, shows, sent)

    [asked] = pending_approvals(store, "m1")
    assert asked["tool"] is None and asked["shows"] == shows

    capsys.readouterr()
    assert runs_main(["show", "--store", store, "m1"]) == 0
    out = capsys.readouterr().out
    assert 'shows {"amount": 900, "subject": "Your refund", "to": "sam@example.com"}' in out

    banner, needs, body = _pages(store, "m1")
    assert body["waiting_on"]["call"]["shows"] == shows
    assert "Shows: " in banner and "sam@example.com" in banner
    assert "data-verb='approve'" in banner and "data-verb='deny'" in banner
    assert f"data-request='{asked['request']}'" in banner
    assert "shows " in needs and "sam@example.com" in needs

    approve(store, "m1", "send_email", by="lee", request=asked["request"])
    assert _shows_loop(store, shows, sent) == "sent"
    assert sent == ["sam@example.com"]


def test_shows_takes_a_dict_of_json_values_and_only_on_an_approval_step(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    with pytest.raises(TypeError, match="dict of what the approver sees"):
        _shows_loop(store, ["sam"], [])
    with pytest.raises(TypeError, match="JSON values"):
        _shows_loop(store, {"when": object()}, [])
    with pytest.raises(ValueError, match="only an approval step"):
        App(
            name="x",
            goal="x",
            steps=[Step("ask", wait=True, shows={"a": 1})],
            tools=[],
            store=str(tmp_path / "x.sqlite"),
        )


def test_a_step_approval_shows_what_its_function_returns(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    log: list[str] = []
    app = App(
        name="refund",
        goal="draft, ask, pay",
        steps=[
            Step("draft", tool="draft", system="crm", access="read"),
            Step(
                "review",
                approval=True,
                timeout=3600,
                shows=lambda prior: {"amount": prior["draft"]["amount"], "to": "sam"},
            ),
            Step("pay", tool="pay", system="bank"),
        ],
        tools=[
            Tool("draft", lambda: {"amount": 900}),
            Tool("pay", lambda prior: log.append(f"pay {prior['draft']['amount']}") or {}),
        ],
        store=store,
        tool_allow={"crm", "bank"},
    )
    assert app.run("r1").status == "waiting"

    [asked] = pending_approvals(store, "r1")
    assert asked["step"] == "review" and asked["shows"] == {"amount": 900, "to": "sam"}
    banner, _needs, body = _pages(store, "r1")
    assert body["waiting_on"]["call"]["shows"] == {"amount": 900, "to": "sam"}
    assert "&#34;amount&#34;: 900" in banner

    deny(store, "r1", "review", by="lee", request=asked["request"])
    assert app.run("r1").status == "denied"
    assert log == []


def test_a_step_approval_whose_shows_changed_is_asked_again(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    current = {"amount": 900}
    app = App(
        name="ask",
        goal="ask",
        steps=[Step("review", approval=True, shows=lambda: dict(current))],
        tools=[],
        store=store,
    )
    assert app.run("r2").status == "waiting"
    first = pending_approvals(store, "r2")[0]["request"]
    approve(store, "r2", "review", by="lee", request=first)

    current["amount"] = 9000
    assert app.run("r2").status == "waiting"
    [again] = pending_approvals(store, "r2")
    assert again["request"] != first and again["shows"] == {"amount": 9000}


def test_the_banner_shows_a_tool_call_next_to_approve_and_the_overview_summarises_it(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "s.sqlite")
    tool = durable_tool(
        lambda amount, order: {"refunded": amount},
        name="issue_refund",
        system="payments",
        approval="refund",
    )
    with pytest.raises(RunSuspended):
        _in_run(store, lambda: tool(900.0, "A-17"), "t1")
    banner, needs, _body = _pages(store, "t1")
    assert "Call: <code>issue_refund</code>" in banner and "900.0" in banner
    assert banner.index("issue_refund") < banner.index("data-verb='approve'")
    assert "<code>issue_refund</code>" in needs and "A-17" in needs


def _renewal(store: str, run_id: str):
    return run(
        name="renewal",
        goal="Renew the vendor contract.",
        steps=(
            Step("draft", prompt="Draft the renewal."),
            Step("legal_review", prompt="Review it.", when=lambda: False),
            Step("payment_ok", approval=True),
            Step("create_po", tool="create_po", system="purchasing"),
        ),
        tools=(Tool("create_po", lambda: {"po": "PO-1"}),),
        store=store,
        run_id=run_id,
        model=lambda step: f"{step.step} done",
        tool_allow={"purchasing"},
    )


def test_the_report_and_runs_show_call_an_approval_an_approval_and_a_cancel_refuses_it(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "words")
    assert _renewal(store, run_id).status == "waiting"

    step = next(s for s in run_report(store, run_id)["steps"] if s["name"] == "payment_ok")
    assert step["wait"] == "until approved or denied"
    assert "signal" not in render_report(run_report(store, run_id))

    assert runs_main(["show", run_id, "--store", store, "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    kinds = {s["name"]: s["kind"] for s in shown["steps"] if s["kind"] in ("wait", "approval")}
    assert kinds == {"payment_ok": "approval"}
    skipped = [s for s in shown["steps"] if s["status"] == "skipped"]
    assert [s["kind"] for s in skipped] == ["model"]

    assert runs_main(["show", run_id, "--store", store]) == 0
    out = capsys.readouterr().out
    assert f"approval payment_ok step {run_id}:wait:payment_ok:0" in out
    assert "\nwait " not in out

    cancel_run(store, run_id, by="ops")
    with pytest.raises(ApprovalRefused) as caught:
        _approve(store, "payment_ok", run_id, by="cfo")
    assert str(caught.value) == f"run {run_id} is cancelled. The approval was not stored."


def test_keel_traces_heads_the_tree_with_the_run_id(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "traces")
    _renewal(store, run_id)
    _approve(store, "payment_ok", run_id, by="cfo")
    assert _renewal(store, run_id).status == "done"
    retry_from(store, run_id, "create_po", by="ops")
    assert _renewal(store, run_id).status == "done"

    assert traces_main([run_id, "--store", store]) == 0
    lines = capsys.readouterr().out.splitlines()

    assert lines[0] == f"run {run_id} [ok]"
    assert all(line.startswith("  ") for line in lines[1:]), lines
    when = lines.index("  model legal_review [skipped] when")
    assert lines[when + 1] == "    try 1 (first): skipped"
    assert "  model draft [ok] replayed" in lines


def test_a_run_waiting_on_an_approval_says_approve_or_deny(tmp_path: Path) -> None:
    store = str(tmp_path / "keel.sqlite")
    with pytest.raises(RunSuspended) as waiting:
        _in_run(store, lambda: wait_for_approval("review"), "r1")
    error = waiting.value
    assert error.approval is True and error.name == "review"
    said = str(error)
    assert "is waiting on review. The process can exit." in said
    assert "approve() or deny() stores the decision, and the next start continues." in said
    assert "signal()" not in said

    # The message is right: a signal is refused, and an approval lets the next start through.
    with pytest.raises(SignalConflict):
        signal(store, "r1", "review", {"ok": True})
    _approve(store, "review", "r1")
    assert _in_run(store, lambda: wait_for_approval("review"), "r1")["by"] == "sam"


def test_a_run_waiting_on_a_signal_still_says_signal(tmp_path: Path) -> None:
    store = str(tmp_path / "keel.sqlite")
    with pytest.raises(RunSuspended) as waiting:
        _in_run(store, lambda: wait_for("shipment"), "r2")
    error = waiting.value
    assert error.approval is False
    said = str(error)
    assert "signal() stores the payload, and the next start continues." in said
    assert "approve()" not in said

    signal(store, "r2", "shipment", {"tracking": "t-1"})
    assert _in_run(store, lambda: wait_for("shipment"), "r2") == {"tracking": "t-1"}

    built = RunSuspended("r", "r:wait:x:0", "x")
    assert built.approval is False
    assert str(built) == (
        "run r step r:wait:x:0 is waiting on x. "
        "The process can exit. signal() stores the payload, and the next start continues."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["approve", "deny"])
async def test_an_early_decision_without_the_id_is_dropped_and_one_with_it_decides(
    tmp_path, verb: str
) -> None:
    # The signal is in the history before any worker polls, so the workflow reads it first. It
    # names no request (an older client's payload), so it is dropped: the run waits, and only a
    # decision with the id that the run then asks decides it.
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("ship_ok", approval=True), Step("draft")))
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        handle = await start_task(env.client, "greet", "r-early", task_queue=task_queue)
        await handle.signal(verb, {"step": "ship_ok", "by": "ana", "note": "go"})
        async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
            await parked(handle, store, on="ship_ok")
            assert "ship_ok" not in app.run("r-early").outputs
            refused = await handle.query(RunWorkflow.refused_decisions)
            assert [(r["kind"], r["step"], r["request"]) for r in refused] == [
                (verb, "ship_ok", None)
            ]
            assert "request" in refused[0]["why"]
            asked = request_of(store, "r-early", "ship_ok")
            decision = Decision("ship_ok", by="ana", note="go", request=asked)
            await handle.signal(getattr(RunWorkflow, verb), decision)
            if verb == "deny":
                with pytest.raises(WorkflowFailureError) as failed:
                    await handle.result()
                cause = failed.value.cause
                assert (cause.type, cause.message) == ("RunDenied", "ship_ok denied by ana: go")
                assert run_status(str(store), "r-early").status == "denied"
                return
            outcome = await handle.result()
            history = await handle.fetch_history()
    assert outcome.status == "done"
    decision_row = app.run("r-early").outputs["ship_ok"]
    assert (decision_row["by"], decision_row["note"]) == ("ana", "go")
    await Replayer(workflows=[RunWorkflow]).replay_workflow(history)


@pytest.mark.asyncio
async def test_the_guides_block_runs_as_written(tmp_path, monkeypatch) -> None:
    # The guide's "Against a real server" block: start, read the request once the run asks,
    # approve it by its id, await the result. Run against the guide's own worker table.
    text = GUIDE.read_text(encoding="utf-8")
    after = text.index("Start a run and approve it from Python:")
    block = re.search(r"```python[^\n]*\n(.*?)```", text[after:], re.DOTALL)
    assert block is not None
    source = block.group(1)
    assert 'Client.connect("localhost:7233")' in source
    # The block is a whole program. The test awaits its ``main`` on its own event loop.
    assert source.endswith("\n\n\nasyncio.run(main())\n")
    program = source.removesuffix("asyncio.run(main())\n")
    printed: list[str] = []
    scope: dict[str, object] = {"print": lambda *words: printed.append(" ".join(map(str, words)))}
    exec(compile(program, "temporal.mdx", "exec"), scope)

    monkeypatch.chdir(tmp_path)  # the block names the workers' store, prod.sqlite
    store = str(tmp_path / "prod.sqlite")
    async with await WorkflowEnvironment.start_time_skipping() as env:

        async def private_server(address: str, **options: object) -> Client:
            # The test answers with its own server, so nothing dials one running on this machine.
            assert address == "localhost:7233"
            return env.client

        monkeypatch.setattr(Client, "connect", private_server)
        # ``keel temporal worker --app examples.production_quickstart:TASKS``, on a temp store.
        async with build_worker(env.client, tasks(store)):
            await scope["main"]()  # type: ignore[operator]
    assert printed == ["done"]
    status = run_status(store, "email-ana")
    assert (status.status, status.settled_usd) == ("done", pytest.approx(0.01))


@pytest.mark.asyncio
async def test_early_decisions_without_an_id_are_all_dropped(tmp_path) -> None:
    store = tmp_path / "run.sqlite"
    names = [f"ok{at}" for at in range(KEPT_LIMIT + 2)]
    app = make_app(store, tuple(Step(name, approval=True) for name in names))
    async with await WorkflowEnvironment.start_time_skipping() as env:
        task_queue = queue()
        handle = await start_task(env.client, "greet", "r-many", task_queue=task_queue)
        for name in names:
            await handle.signal("approve", {"step": name, "by": "ana"})
        async with build_worker(env.client, {"greet": app}, task_queue=task_queue):
            # None of them names a request, so none is kept: the run stops at the first.
            for name in names:
                await parked(handle, store, on=name)
                assert name not in app.run("r-many").outputs
                asked = request_of(store, "r-many", name)
                await handle.signal(RunWorkflow.approve, Decision(name, by="bo", request=asked))
            outcome = await handle.result()
    assert (outcome.status, outcome.steps) == ("done", names)
    assert {app.run("r-many").outputs[name]["by"] for name in names} == {"bo"}


def test_a_decision_is_early_only_for_an_approval_step_the_run_has_not_reached(tmp_path) -> None:
    store = tmp_path / "run.sqlite"
    app = make_app(store, (Step("first", approval=True), Step("second", approval=True)))

    def deliver(step: str, verb: str = "approve", ask: str | None = "0123456789ab") -> None:
        worker._deliver(app, Delivery("greet", "r-kinds", verb, name=step, by="ana", request=ask))

    def refusal(step: str, ask: str | None = "0123456789ab") -> tuple[str, bool]:
        with pytest.raises(ApplicationError) as refused:
            deliver(step, ask=ask)
        return str(refused.value.type), refused.value.non_retryable

    # No id: refused, never kept, whatever the step.
    assert refusal("first", ask=None) == ("ApprovalRefused", True)
    # No store yet: early for a step of the task, refused for a name it does not have.
    assert refusal("first") == ("ApprovalEarly", True)
    assert refusal("typo") == ("ApprovalRefused", True)
    assert not store.exists()

    assert app.run("r-kinds").status == "waiting"
    assert refusal("second") == ("ApprovalEarly", True)
    assert refusal("typo") == ("ApprovalRefused", True)
    asked = request_of(store, "r-kinds", "first")
    assert refusal("first", ask=None) == ("ApprovalRefused", True)
    deliver("first", ask=asked)
    with pytest.raises(ApplicationError) as decided:
        deliver("first", "deny", ask=asked)
    assert decided.value.type == "ApprovalRefused"
    assert "already decided" in decided.value.message


class _Outbox:
    def __init__(self) -> None:
        self.sent: list[str] = []

    def send(self, to: str, body: str, api_key: str = "") -> dict[str, str]:
        self.sent.append(to)
        return {"sent": to}

    def asks_inside(self, to: str, body: str, api_key: str = "") -> dict[str, str]:
        wait_for_approval("review")
        return self.send(to, body)


def _outbox_tool(store: str, box: _Outbox, recipients: list[str], **options: object):
    """Send to each recipient through an approved ``send`` tool, in run ``r``."""

    send = durable_tool(box.send, name="send", system="mail", approval="review", **options)
    return _in_run(
        store, lambda: [send(to, "hello", api_key="sk_live_123456789") for to in recipients]
    )


_EACH_CALL = {
    "approval-name": lambda box: durable_tool(
        box.send, name="send", system="mail", approval="review"
    ),
    "wait-for-approval-inside": lambda box: durable_tool(
        box.asks_inside, name="send", system="mail"
    ),
    "adapter": lambda box: guard(box.send, "review", {"name": "send", "system": "mail"}),
}


@pytest.mark.parametrize("kind", list(_EACH_CALL))
def test_each_call_waits_for_its_own_approval(tmp_path: Path, kind: str) -> None:
    store, box = str(tmp_path / "s.sqlite"), _Outbox()
    send = _EACH_CALL[kind](box)
    people = ["a@example.com", "b@example.com"]

    def loop() -> list:
        return [send(to, "hello", api_key="sk_live_123456789") for to in people]

    with pytest.raises(RunSuspended):
        _in_run(store, loop)
    _approve(store, "review")
    # One approval sent one email: the second call asks again.
    with pytest.raises(RunSuspended) as second:
        _in_run(store, loop)
    assert "review.send.1" in str(second.value)
    assert box.sent == people[:1]
    assert run_status(store, "r").status == "waiting"
    _approve(store, "review")
    assert _in_run(store, loop) == [{"sent": p} for p in people]
    assert box.sent == people
    # A finished call replays without asking again, and each decision names its own call.
    assert _in_run(store, loop) == [{"sent": p} for p in people]
    assert box.sent == people
    assert [a["call"]["arguments"]["to"] for a in _approvals(store)] == people


def test_the_request_shows_the_tool_and_its_arguments_with_known_credentials_masked(
    tmp_path: Path,
) -> None:
    store, box = str(tmp_path / "s.sqlite"), _Outbox()

    with pytest.raises(RunSuspended):
        _outbox_tool(store, box, ["a@example.com"])

    on = _waiting(store)
    assert on is not None and on["step"] == "review.send.0"
    assert on["call"] == {
        "tool": "send",
        "arguments": {"to": "a@example.com", "body": "hello", "api_key": "***"},
        # The view says what it hid: one value, in api_key.
        "masked": {"api_key": 1},
    }
    # The store keeps the arguments the call is approved for; the report masks.
    assert "sk_live_123456789" not in json.dumps(run_report(store, "r"), default=str)
    _approve(store, "review.send.0")
    _outbox_tool(store, box, ["a@example.com"])
    report = run_report(store, "r")
    step = next(s for s in report["steps"] if s["name"] == "review.send.0")
    assert (step["kind"], step["status"], step["call"]["tool"]) == ("approval", "done", "send")
    assert _approvals(store)[0]["call"]["arguments"]["to"] == "a@example.com"
    assert "a@example.com" in str(_approval_rows(report))


def test_a_denial_stops_that_call_and_the_run(tmp_path: Path) -> None:
    store, box = str(tmp_path / "s.sqlite"), _Outbox()
    with pytest.raises(RunSuspended):
        _outbox_tool(store, box, ["a@example.com"])
    _approve(store, "review", verb=deny, note="wrong person")
    with pytest.raises(ApprovalDenied):
        _outbox_tool(store, box, ["a@example.com"])
    assert box.sent == []
    assert run_status(store, "r").status == "denied"


def test_approval_when_asks_only_for_the_calls_that_need_it(tmp_path: Path) -> None:
    store, box = str(tmp_path / "s.sqlite"), _Outbox()

    with pytest.raises(RunSuspended):
        _outbox_tool(
            store,
            box,
            ["a@example.com", "x@other.test"],
            approval_when=lambda to, body, api_key="": not to.endswith("@example.com"),
        )

    assert box.sent == ["a@example.com"]
    on = _waiting(store)
    assert on is not None and on["call"]["arguments"]["to"] == "x@other.test"
    with pytest.raises(ValueError, match="approval_when needs approval="):
        durable_tool(lambda: 1, name="t", approval_when=lambda: True)


def test_a_label_decides_only_the_call_whose_id_it_names(tmp_path: Path) -> None:
    store, box = str(tmp_path / "s.sqlite"), _Outbox()
    current, both = threading.local(), threading.Barrier(2)

    def call_id() -> str:
        # Both calls have begun before either asks: a call that begins after the run started
        # to wait is refused with that wait, as the second of two calls in a row would be.
        both.wait(30)
        return current.id

    send = durable_tool(box.send, name="send", system="mail", approval="review", call_id=call_id)
    waits: list[str] = []

    def one(call: str, to: str) -> None:
        current.id = call
        with pytest.raises(RunSuspended) as waiting:
            send(to, "hello")
        waits.append(waiting.value.name)

    def calls() -> None:
        # Side by side, as an agent SDK runs the tool calls of one turn.
        beside = [
            threading.Thread(target=contextvars.copy_context().run, args=(one, call, to))
            for call, to in (("c1", "a@example.com"), ("c2", "b@example.com"))
        ]
        for thread in beside:
            thread.start()
        for thread in beside:
            thread.join(30)

    _in_run(store, calls)
    assert sorted(waits) == ["review.send.c1", "review.send.c2"]

    with pytest.raises(ApprovalRefused, match="names none"):
        approve(store, "r", "review", by="sam")
    second = request_of(store, "r", "review.send.c2")
    approve(store, "r", "review", by="sam", request=second)
    assert approve(store, "r", "review.send.c2", by="sam", request=second)["by"] == "sam"
    asked = pending_approvals(store, "r")
    assert [one["step"] for one in asked] == ["review.send.c1"]  # c1 still waits
    assert box.sent == []


def _long_sql() -> str:
    """A statement longer than an approval request shows, with its payload past the cut."""

    return "UPDATE invoices SET paid = true; -- " + "x" * 65536 + "\nDROP TABLE invoices;"


def test_an_argument_too_long_to_show_is_marked_cut_on_every_surface(tmp_path: Path) -> None:
    import hashlib

    store, sql, ran = str(tmp_path / "s.sqlite"), _long_sql(), []
    tool = durable_tool(
        lambda statement: ran.append(statement) or "ok",
        name="run_sql",
        system="db",
        approval="review",
    )
    with pytest.raises(RunSuspended):
        _in_run(store, lambda: tool(sql), "t1")

    # Never a cut text that reads as whole: an object with the head, the length and a digest.
    (asked,) = pending_approvals(store, "t1")
    shown = asked["arguments"]["statement"]
    assert asked["cut"] == ["statement"]
    assert sorted(shown) == ["$cut", "sha256", "text"]
    assert shown["text"] == sql[:65536] and "DROP TABLE" not in shown["text"]
    assert f"the first 65,536 of {len(sql):,} characters" in shown["$cut"]
    assert shown["sha256"] == hashlib.sha256(sql.encode()).hexdigest()

    banner, _needs, body = _pages(store, "t1")
    assert body["waiting_on"]["call"]["cut"] == ["statement"]
    assert sorted(body["waiting_on"]["call"]["arguments"]["statement"]) == sorted(shown)
    # The page and the CLI clip what they print, so each says it before the call.
    assert banner.index("Not shown whole: statement.") < banner.index("Call: <code>run_sql")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert runs_main(["show", "t1", "--store", store]) == 0
    shown_text = out.getvalue()
    assert shown_text.index("Not shown whole: statement.") < shown_text.index("tool run_sql")

    # The decision is for the whole value: that is what runs.
    _approve(store, "review.run_sql.0", "t1")
    _in_run(store, lambda: tool(sql), "t1")
    assert ran == [sql]


def test_a_request_that_shows_everything_names_nothing_cut(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    tool = durable_tool(lambda statement: "ok", name="run_sql", system="db", approval="review")
    with pytest.raises(RunSuspended):
        _in_run(store, lambda: tool("x" * 65536), "t1")
    (asked,) = pending_approvals(store, "t1")
    assert asked["cut"] == [] and asked["arguments"] == {"statement": "x" * 65536}
    assert "cut" not in _waiting(store, "t1")["call"]


def test_what_shows_gave_and_a_nested_value_are_marked_cut_by_their_path(tmp_path: Path) -> None:
    store, long = str(tmp_path / "s.sqlite"), "y" * 70000

    def ask() -> None:
        wait_for_approval("ok", shows={"note": "short", "pages": [{"body": long}]})

    with pytest.raises(RunSuspended):
        _in_run(store, ask, "t1")
    (asked,) = pending_approvals(store, "t1")
    assert asked["cut"] == ["shows.pages[0].body"]
    assert asked["shows"]["note"] == "short"
    assert asked["shows"]["pages"][0]["body"]["text"] == long[:65536]


def test_a_key_too_long_to_show_is_refused_before_anything_is_asked(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    tool = durable_tool(lambda fields: "ok", name="save", system="db", approval="review")
    with pytest.raises(TypeError, match="has a key of 70,000 characters"):
        _in_run(store, lambda: tool({"k" * 70000: 1}), "t1")
    assert pending_approvals(store, "t1") == []
