"""The public API as a user's type checker sees it.

mypy checks this file with the package (``[tool.mypy] files`` in ``pyproject.toml``). pytest does
not collect it and nothing runs it: each ``assert_type`` is a claim about an annotation, so a
public signature that loses its types fails the check here.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any, Literal, assert_type

from keel import (
    App,
    FakeLLM,
    Policy,
    ReplayResult,
    Retry,
    RunResult,
    RunStatus,
    ScriptedTurn,
    SpendTotal,
    Step,
    StepInput,
    Tool,
    ToolCost,
    UnknownRun,
    Waiting,
    approve,
    async_run,
    cancel_run,
    current_attempt,
    current_step_key,
    deny,
    due_waits,
    durable_tool,
    label,
    labels,
    list_runs,
    recording,
    render_report,
    replay,
    retry_from,
    run,
    run_report,
    run_status,
    signal,
    start_run,
    tick,
    wait_for,
    wait_for_approval,
    wait_for_approval_async,
    wrap,
    wrap_async_messages,
    wrap_async_openai,
    wrap_messages,
    wrap_model,
    wrap_openai,
)
from keel.api import (
    Clock,
    Conn,
    CostEstimate,
    Decode,
    Encode,
    OperatorState,
    RunState,
    with_retry_clock,
)
from keel.ops.actions import Cancel
from keel.ops.approval import Decision
from keel.ops.learning import Label, Recording, RunRow
from keel.ops.report import ReportStep, RunReport
from keel.ops.tick import Ticked
from keel.spend.ledger import SpendLedger, SpendRow
from keel.store.db import Store
from keel.wrappers.messages import AsyncDurableMessages, DurableMessages
from keel.wrappers.middleware import (
    REQUIRED,
    CapLayer,
    CheckpointLayer,
    Required,
    RetryLayer,
    TraceLayer,
    WrappedModel,
    cap,
    checkpoint,
    retry,
    trace,
)
from keel.wrappers.openai_loop import DurableOpenAI

STORE = "usage.sqlite"
# A store is a path as text, any ``os.PathLike`` of text, or a Postgres URL: every call that
# takes ``store`` takes all three.
STORE_PATH = Path("usage.sqlite")
STORE_PURE = PurePosixPath("usage.sqlite")


def write(step: StepInput) -> str:
    if step.step == "plan":
        return "your start date and team"
    assert_type(step.prior["plan"]["text"], Any)
    return f"Hi {step.input['name']}! Here is {step.prior['plan']['text']}."


def send(prior: dict[str, dict[str, Any]]) -> str:
    return f"sent {prior['draft']['text']}"


def already_sent(prior: dict[str, dict[str, Any]]) -> str | None:
    return None


def verify(prior: dict[str, dict[str, Any]]) -> list[str] | None:
    return None if "send" in prior else ["not sent"]


def is_remote(prior: dict[str, dict[str, Any]], input: dict[str, Any]) -> bool:
    return "remote" in input["tags"] and "plan" in prior


def start_date(input: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(input["start"])


STEPS = (
    Step("plan", prompt="List what the note covers."),
    Step("draft", prompt="Write the note from the plan."),
    Step("ok", approval=True, timeout=3600.0),
    Step(
        "send",
        tool="send",
        system="mail",
        access="write",
        args={"to": "dana@example.com", "cc": ["lee@example.com"], "urgent": False},
        retry=Retry(max_attempts=3, backoff=0.5, retry_on=(TimeoutError,)),
    ),
    Step("pause", wait=True, timeout=60, on_timeout="continue"),
    Step("start_day", wait=True, until=start_date, on_timeout="continue"),
    Step("ship_laptop", prompt="Write the courier note.", model="cheap", when=is_remote),
    Step("sign_off", model=write, when=lambda: True),
    Step("verify", tool="verify", system="mail", access="read", check=True),
)
TOOLS = (Tool("send", send, reconcile=already_sent), Tool("verify", verify))


def the_readme_run() -> None:
    result = run(
        name="welcome",
        goal="Welcome Dana",
        steps=STEPS,
        tools=TOOLS,
        store=STORE,
        model=write,
        models={"cheap": FakeLLM([ScriptedTurn(content="a note")]), "rules": write},
        run_id="welcome-1",
        call_cost=0.01,
        tool_allow={"mail"},
        input={"name": "Dana", "tags": ["new", "remote"]},
    )
    assert_type(result, RunResult)
    assert_type(result.status, RunState)
    assert_type(result.replayed, tuple[str, ...])
    assert_type(result.skipped, tuple[str, ...])
    assert_type(result.charged_usd, float)
    assert_type(result.waiting_on, Waiting | None)
    assert_type(result.outputs["draft"]["text"], Any)
    if result.status == "waiting" and result.waiting_on is not None:
        assert_type(result.waiting_on.kind, Literal["approval", "wait"])


async def an_app_with_a_client() -> None:
    app = App(
        name="welcome",
        goal="Welcome Dana",
        steps=STEPS,
        tools=TOOLS,
        store=STORE,
        model="strong",
        models={"strong": FakeLLM([ScriptedTurn(content="a plan")]), "cheap": write},
        policy=Policy(spend_cap=1.0),
        spend_cap=None,
    )
    assert_type(app.run("a", input={"name": "Dana"}), RunResult)
    assert_type(start_run({"welcome": app}, "welcome", "c", input={"name": "Sam"}), RunResult)
    assert_type(await app.async_run("b"), RunResult)
    assert_type(
        await async_run(
            name="n",
            goal="g",
            steps=STEPS,
            store=STORE,
            run_id="c",
            model=write,
            models={"cheap": write},
        ),
        RunResult,
    )


def operator_actions() -> None:
    assert_type(
        approve(STORE, "welcome-1", "ok", by="sam", request="5f0c2a9e41b7", note="ok"), Decision
    )
    decision = deny(STORE, "welcome-1", "ok", by="sam", request="5f0c2a9e41b7")
    assert_type(decision["decision"], Literal["approve", "deny"])
    signal(STORE, "welcome-1", "pause", {"seen": True, "by": ["sam"]})
    assert_type(cancel_run(STORE, "welcome-1", by="sam", note="withdrawn"), Cancel)
    retry_from(STORE, "welcome-1", "draft", by="sam", only=["send"])
    for wait in due_waits(STORE):
        print(wait)

    status = run_status(STORE, "welcome-1")
    assert_type(status, RunStatus)
    assert_type(status.status, OperatorState | None)
    assert_type(status.charged_usd, float)
    assert_type(status.with_children, SpendTotal)
    assert_type(status.with_children.charged_usd, float)
    assert_type(status.child_runs, int)
    assert_type(status.stopped_by_cap, bool)
    assert_type(status.wait_deadline, datetime | None)
    assert_type(status.pruned_at, datetime | None)
    assert_type(UnknownRun("gone").pruned_at, datetime | None)


def reports_and_labels() -> None:
    report = run_report(STORE, "welcome-1")
    assert_type(report, RunReport)
    assert_type(report["status"], OperatorState)
    assert_type(report["spend"]["spend_cap"], float | None)
    assert_type(report["steps"], list[ReportStep])
    assert_type(report["steps"][0]["name"], str)
    assert_type(render_report(report), str)

    assert_type(label(STORE, "welcome-1", "miss", by="sam", step="draft"), Label)
    assert_type(labels(STORE, "welcome-1"), list[Label])
    rows = list_runs(STORE, tenant_id="acme", label="miss")
    assert_type(rows, list[RunRow])
    assert_type(rows[0]["labels"][0]["verdict"], Literal["hit", "miss"])

    assert_type(recording(STORE, "welcome-1"), Recording)
    replayed = replay(
        STORE,
        "welcome-1",
        name="welcome",
        goal="Welcome the hire",
        steps=STEPS,
        tools=TOOLS,
        into="replay.sqlite",
        live=["send", "draft"],
        model=write,
        models={"cheap": write},
        spend_cap=0.5,
    )
    assert_type(replayed, ReplayResult)
    assert_type(replayed.live, tuple[str, ...])
    assert_type(replayed.recorded["draft"]["text"], Any)
    assert_type(replayed.charged_usd, float)
    again: RunResult = replay(
        STORE,
        "welcome-1",
        name="welcome",
        goal="Welcome the hire",
        steps=STEPS,
        into=STORE,
        into_schema="scratch",
        live="unrecorded",
    )
    assert_type(again.replayed, tuple[str, ...])


@durable_tool
def lookup(account: str, limit: int = 10) -> list[str]:
    return [account, current_step_key(), str(current_attempt())][:limit]


@durable_tool(store=STORE, run_id="welcome-1", cost=0.02, retry=Retry(max_attempts=2))
async def charge(amount: float) -> ToolCost:
    return ToolCost({"charged": amount}, cost_usd=0.01)


async def a_durable_tool_keeps_its_signature() -> None:
    assert_type(lookup("acme", limit=2), list[str])
    assert_type(await charge(1.5), ToolCost)
    assert_type(await wait_for_approval_async("ok", store=STORE_PATH, run_id="p"), Decision)


def a_store_is_a_path_everywhere() -> None:
    assert_type(
        run(name="n", goal="g", steps=STEPS, store=STORE_PATH, run_id="p", model=write),
        RunResult,
    )
    app = App(name="n", goal="g", steps=STEPS, store=STORE_PURE, model=write)
    assert_type(app.run("p"), RunResult)

    assert_type(run_status(STORE_PATH, "p"), RunStatus)
    assert_type(approve(STORE_PATH, "p", "ok", by="sam", request="5f0c2a9e41b7"), Decision)
    assert_type(deny(STORE_PURE, "p", "ok", by="sam", request="5f0c2a9e41b7"), Decision)
    signal(STORE_PATH, "p", "pause", {"seen": True})
    assert_type(due_waits(STORE_PATH), list[str])
    assert_type(tick({"n": app}, STORE_PATH), list[Ticked])
    assert_type(cancel_run(STORE_PATH, "p", by="sam"), Cancel)
    retry_from(STORE_PATH, "p", "draft", by="sam")
    assert_type(run_report(STORE_PATH, "p"), RunReport)
    assert_type(label(STORE_PATH, "p", "hit", by="sam"), Label)
    assert_type(labels(STORE_PATH, "p"), list[Label])
    assert_type(list_runs(STORE_PATH), list[RunRow])
    assert_type(recording(STORE_PATH, "p"), Recording)
    assert_type(
        replay(STORE_PATH, "p", name="n", goal="g", steps=STEPS, into=STORE_PURE),
        ReplayResult,
    )
    assert_type(wait_for("pause", store=STORE_PATH, run_id="p"), Any)
    assert_type(wait_for_approval("ok", timeout=60.0, store=STORE_PATH, run_id="p"), Decision)


def wrappers_take_a_path_too() -> None:
    model = FakeLLM([ScriptedTurn(content="a plan")])
    assert_type(wrap(model, spend_cap=0.5, store=STORE), WrappedModel)
    assert_type(wrap(model, spend_cap=0.5, store=STORE_PATH), WrappedModel)
    assert_type(wrap(model, spend_cap=0.5, store=STORE_PURE), WrappedModel)
    with SpendLedger(STORE) as ledger:
        assert_type(wrap(model, spend_cap=0.5, store=ledger), WrappedModel)

    # The SDK clients are the caller's own, so any object with the SDK's shape is taken.
    anthropic = SimpleNamespace(messages=SimpleNamespace(create=print))
    openai = SimpleNamespace(responses=SimpleNamespace(create=print))
    assert_type(
        wrap_messages(anthropic, store=STORE_PATH, spend_cap=0.5, run_id="p"), DurableMessages
    )
    assert_type(
        wrap_async_messages(anthropic, store=STORE_PURE, spend_cap=0.5, run_id="p"),
        AsyncDurableMessages,
    )
    assert_type(wrap_openai(openai, store=STORE_PATH, spend_cap=0.5, run_id="p"), DurableOpenAI)
    assert_type(
        wrap_async_openai(openai, store=STORE_PURE, spend_cap=0.5, run_id="p"), DurableOpenAI
    )
    # The loop surface takes the tenant, the policy, the credentials and the task name.
    policy = Policy(spend_cap=1.0, tools=frozenset({"crm"}))
    assert_type(
        wrap_messages(
            anthropic,
            store=STORE_PATH,
            spend_cap=0.5,
            run_id="p",
            tenant_id="acme",
            policy=policy,
            credentials=lambda tenant, system: "from your vault",
            task="onboard",
        ),
        DurableMessages,
    )
    assert_type(
        wrap_openai(
            openai,
            store=STORE_PATH,
            spend_cap=0.5,
            run_id="p",
            tenant_id="acme",
            policy=policy,
            credentials=lambda tenant, system: "from your vault",
            task="onboard",
        ),
        DurableOpenAI,
    )
    assert_type(
        wrap(model, spend_cap=0.5, store=STORE, policy=policy, tenant_id="acme", task="onboard"),
        WrappedModel,
    )


def _found(account: str, limit: int = 10) -> list[str] | None:
    return None


@durable_tool(
    store=STORE_PATH,
    run_id="welcome-1",
    system="crm",
    access="read",
    tenant_id="acme",
    policy=Policy(spend_cap=1.0, tools=frozenset({"crm"})),
    credentials=lambda tenant, system: "from your vault",
    reconcile=_found,
    lease_seconds=60.0,
    cost=0.02,
    spend_cap=1.0,
    task="onboard",
)
def guarded(account: str, limit: int = 10) -> list[str]:
    return [account][:limit]


def a_guarded_tool_keeps_its_signature() -> None:
    assert_type(guarded("acme", limit=2), list[str])


def the_four_layers_come_from_one_module() -> None:
    model = FakeLLM([ScriptedTurn(content="a plan")])
    assert_type(cap(0.5, store=STORE_PATH), CapLayer)
    assert_type(retry(), RetryLayer)
    assert_type(checkpoint(STORE_PATH), CheckpointLayer)
    assert_type(trace(STORE_PURE), TraceLayer)
    # ``spend_cap`` may be left out when the list has a cap layer; its default is ``REQUIRED``.
    assert_type(
        wrap_model(model, middleware=[cap(0.5), retry(), checkpoint(), trace()], store=STORE_PATH),
        WrappedModel,
    )
    assert_type(wrap_model(model, spend_cap=None), WrappedModel)
    assert_type(wrap_model(model, spend_cap=0.5, store=STORE), WrappedModel)
    assert_type(REQUIRED, Required)


@durable_tool(store=STORE_PATH, run_id="welcome-1")
def lookup_by_path(account: str) -> str:
    return account


class _Frozen:
    """A clock a test holds still: it has the two methods ``Clock`` names."""

    def time(self) -> float:
        return 0.0

    def sleep(self, seconds: float) -> None:
        del seconds


def the_type_names_come_from_keel_api() -> None:
    clock: Clock = _Frozen()
    assert_type(with_retry_clock(Retry(max_attempts=2, backoff=30.0), clock), Retry)

    def by_size(args: tuple[Any, ...], kwargs: dict[str, Any]) -> float:
        return 0.01 * len(args) + 0.01 * len(kwargs)

    flat: CostEstimate = 0.02
    sized: CostEstimate = by_size
    encode: Encode = str
    decode: Decode = int
    durable_tool(lookup, cost=flat, encode=encode, decode=decode)
    durable_tool(lookup, cost=sized)

    with Store(STORE_PATH) as db, db.transaction() as conn:
        assert_type(conn, Conn)
        conn.execute("SELECT 1")
    with SpendLedger(STORE) as ledger:
        assert_type(ledger.total("welcome-1"), float)
        assert_type(ledger.rows("welcome-1"), list[SpendRow])
