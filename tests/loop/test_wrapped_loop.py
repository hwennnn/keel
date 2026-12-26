"""A wrapped agent loop is a run: its turns and tools are durable, priced and reported."""

import asyncio
import contextvars
import inspect
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.byo_openai import FakeOpenAI, run_chat, run_responses
from tests.race import Worker
from tests.serve_support import (
    _call,
    _exchange,
    _free_port,
    _post,
    _serve_env,
    _stop_proc,
    _wait_ready,
)
from tests.support import request_of, store_case

import keel
from keel import (
    ApprovalDenied,
    ApprovalRefused,
    BudgetExceeded,
    FakeLLM,
    FakeMessages,
    InputMismatch,
    LeaseHeld,
    PermissionDenied,
    Policy,
    Retry,
    RunSuspended,
    ScriptedTurn,
    Step,
    Tool,
    ToolCall,
    WrapError,
    approve,
    current_credential,
    current_step_key,
    deny,
    durable_tool,
    list_runs,
    render_report,
    run,
    run_report,
    run_status,
    signal,
    start_run,
    tick,
    wait_for,
    wait_for_approval,
    wrap,
    wrap_async_messages,
    wrap_async_openai,
    wrap_messages,
    wrap_model,
    wrap_openai,
)
from keel._checks import MAX_LEASE_SECONDS
from keel._money import usd
from keel.errors import StepMismatch
from keel.llm.fake import FakeOpenAI as PlainFakeOpenAI
from keel.llm.types import Completion, CompletionRequest, Message
from keel.ops.cli import main as runs_main
from keel.ops.overview import scan, tenant_rows
from keel.ops.prune import PruneResult, prune_runs
from keel.ops.readmodel import load_graph
from keel.runtime.control import recorded_task
from keel.runtime.drain import clear_drain
from keel.runtime.run import App
from keel.runtime.status import child_runs_words, fenced_count, spend_rows
from keel.serve.app import Service
from keel.serve.page import render_overview
from keel.serve.ui.trace import step_rows
from keel.spend.ledger import SpendLedger
from keel.spend.pricing import HAIKU
from keel.store.db import Store
from keel.store.names import SqliteConnection
from keel.store.readonly import open_readonly
from keel.store.traces import TraceLog
from keel.testing import fake_clock
from keel.wrappers import middleware

# Built at run time, so no file holds a secret-looking literal.
_SECRET = "-".join(("test", "secret", "value"))
_CRM = Policy(spend_cap=1.0, tools=frozenset({"crm"}))
_ACME_CRM = Policy(
    spend_cap=1.0, tools=frozenset({"crm", "hris"}), tenant_tools={"acme": frozenset({"crm"})}
)
_HI = [{"role": "user", "content": "hi"}]


@pytest.fixture
def store(tmp_path: Path) -> str:
    return str(tmp_path / "s.sqlite")


def _messages_client() -> SimpleNamespace:
    client = SimpleNamespace()
    client.messages = client
    return client


def _openai_client() -> SimpleNamespace:
    create = SimpleNamespace(create=lambda **kwargs: None)
    return SimpleNamespace(chat=SimpleNamespace(completions=create))


def _opened(kind: str, store: str, run_id: str, **more: object):
    if kind == "messages":
        return wrap_messages(_messages_client(), store=store, spend_cap=1.0, run_id=run_id, **more)
    return wrap_openai(_openai_client(), store=store, spend_cap=1.0, run_id=run_id, **more)


def _spend_rows(store: str, run_id: str) -> int:
    with SpendLedger(store, policy=None) as ledger:
        return len(ledger.rows(run_id))


def _spent(store: str, run_id: str) -> float:
    with SpendLedger(store, policy=None) as ledger:
        return round(ledger.total(run_id), 6)


def _tenants(store: str, tenant: str) -> list[str]:
    return [row["run_id"] for row in list_runs(store, tenant_id=tenant)]


def _steps(store: str, run_id: str) -> list[tuple[str, str, str]]:
    report = run_report(store, run_id)
    return [(step["name"], step["kind"], step["status"]) for step in report["steps"]]


def _tool_step(store: str, fn, **more: Any):
    """``run()`` with one tool step, ``a``, that calls ``fn`` on system ``hris``."""

    more.setdefault("run_id", "r1")
    return run(
        name="t",
        goal="g",
        steps=(Step("a", tool="outer", system="hris"),),
        tools=(Tool("outer", fn),),
        store=store,
        tool_allow={"hris"},
        **more,
    )


def _complete(wrapped, step: str) -> None:
    async def call() -> None:
        with wrapped:
            await wrapped.complete(
                CompletionRequest(messages=[Message(role="user", content="go")], step=step)
            )

    asyncio.run(call())


def _asked(store: str, run_id: str) -> list[str]:
    return ["--request", request_of(store, run_id)]


def _traces(store: str, run_id: str) -> str:
    with Store(store, policy=None) as db:
        return TraceLog(db).render(run_id)


class _Hris:
    """A fake outside system: it creates an account on every call it gets."""

    def __init__(self) -> None:
        self.accounts: list[dict[str, str]] = []

    def create(self, username: str, ref: str) -> dict[str, str]:
        account = {"username": username, "ref": ref, "id": f"acct-{len(self.accounts) + 1}"}
        self.accounts.append(account)
        return account

    def find(self, ref: str) -> dict[str, str] | None:
        return next((account for account in self.accounts if account["ref"] == ref), None)


def _crashing_create(hris: _Hris, crash: list[bool]):
    def create_hris(username: str, idempotency_key: str = "") -> dict[str, str]:
        account = hris.create(username, ref=idempotency_key)
        if crash:
            crash.clear()
            raise SystemExit(9)  # the process dies after the write, before the checkpoint
        return account

    return create_hris


# --- permissions: a refused call runs nothing and spends nothing --------------------------------


@pytest.mark.parametrize(
    ("allow", "retry", "is_async"),
    [
        pytest.param("crm", None, False, id="plain"),
        pytest.param("", None, False, id="empty-list"),
        pytest.param("crm", True, False, id="retry"),
        pytest.param("crm", Retry(max_attempts=3), False, id="retry-policy"),
        pytest.param("", Retry(max_attempts=3), True, id="async-retry"),
    ],
)
def test_a_refused_priced_tool_runs_nothing_and_reserves_nothing(
    store: str, monkeypatch: pytest.MonkeyPatch, allow: str, retry: object, is_async: bool
) -> None:
    ran: list[str] = []

    async def create(user: str) -> str:
        ran.append(user)
        return user

    def call() -> None:
        # One tool per start: a pinned tool counts its calls, and a new process counts from zero.
        fn = create if is_async else ran.append
        common = {"store": store, "run_id": "r", "system": "hris", "spend_cap": 1.0}
        result = durable_tool(fn, name="create", cost=0.2, retry=retry, **common)("eve")
        if is_async:
            asyncio.run(result)

    monkeypatch.setenv("KEEL_TOOL_ALLOW", allow)
    with pytest.raises(PermissionDenied) as refused:
        call()
    assert "KEEL_TOOL_ALLOW" in str(refused.value)
    assert run_status(store, "r").status == "denied"
    report = run_report(store, "r")
    assert [(s["name"], s["status"]) for s in report["steps"]] == [("tool:create:0", "denied")]
    assert "tool:create:0 refused" in render_report(report)
    # The replay is refused from the stored denial, once the list allows the system and with
    # no list at all.
    monkeypatch.setenv("KEEL_TOOL_ALLOW", "crm,hris")
    with pytest.raises(PermissionDenied):
        call()
    monkeypatch.delenv("KEEL_TOOL_ALLOW")
    with pytest.raises(PermissionDenied):
        call()
    assert ran == []
    assert _spend_rows(store, "r") == 0


@pytest.mark.parametrize("kind", ["messages", "openai"])
@pytest.mark.parametrize("system", [None, "hris"])
def test_a_refused_tool_inside_a_wrapper_runs_nothing_and_spends_nothing(
    store: str, kind: str, system: str | None
) -> None:
    ran: list[str] = []
    tool = durable_tool(ran.append, name="create", system=system, cost=0.2)
    with pytest.raises(PermissionDenied), _opened(kind, store, "loop", policy=_CRM):
        tool("eve")
    assert ran == []
    assert _spend_rows(store, "loop") == 0


def test_another_access_spelling_or_a_bad_lease_is_refused_when_the_tool_is_made() -> None:
    for spelling in ("Write", "WRITE", " write", "rw", "", "admin"):
        with pytest.raises(ValueError, match="access"):
            durable_tool(lambda: None, name="x", system="hris", access=spelling)
    for bad in _NO_LEASE:
        with pytest.raises(ValueError, match="lease_seconds"):
            durable_tool(lambda: None, name="x", lease_seconds=bad)


# Zero is among them: a renewal with it stored no deadline, so after a crash the step was held
# for good. A year is the most: far above it a date or a timer overflows.
_NO_LEASE: tuple[Any, ...] = (
    *(0, 0.0, -1, float("nan"), float("inf"), True, "30"),
    *(MAX_LEASE_SECONDS + 1, 1e12, 10**400),
)


@pytest.mark.parametrize("bad", _NO_LEASE)
def test_a_lease_that_cannot_run_out_or_never_holds_is_refused_everywhere(
    tmp_path: Path, bad: Any
) -> None:
    path = tmp_path / "none.sqlite"
    where = {"store": str(path), "run_id": "r", "spend_cap": 1.0, "lease_seconds": bad}
    step_list = {"name": "n", "goal": "g", "steps": (Step("a"),), "model": lambda step: "x"}
    client = FakeMessages([ScriptedTurn(content="hi")])
    starts: list[Callable[[], object]] = [
        lambda: App(**step_list, store=str(path), lease_seconds=bad),
        lambda: run(**step_list, store=str(path), run_id="r", lease_seconds=bad),
        lambda: wrap(FakeLLM([]), **where),
        lambda: wrap_model(FakeLLM([]), **where),
        lambda: wrap_messages(client, **where),
        lambda: wrap_openai(PlainFakeOpenAI([]), **where),
    ]
    for start in starts:
        with pytest.raises(ValueError, match="lease_seconds must be"):
            start()
    assert not path.exists()


def test_the_longest_lease_works(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "year")
    held: Any = {"store": store, "spend_cap": 1.0, "lease_seconds": MAX_LEASE_SECONDS}
    tool = durable_tool(lambda: 1, name="t", cost=0.01, run_id=f"{run_id}-tool", **held)
    assert tool() == 1
    done = run(
        name="n",
        goal="g",
        steps=(Step("a"),),
        model=lambda step: "x",
        call_cost=0.01,
        run_id=f"{run_id}-run",
        **held,
    )
    assert done.status == "done"


def test_the_wrapper_hands_out_no_bare_function(store: str, monkeypatch) -> None:
    ran: list[str] = []

    def create(user: str, idempotency_key: str = "") -> str:
        ran.append(user)
        return user

    monkeypatch.setenv("KEEL_TOOL_ALLOW", "")
    tool = durable_tool(create, store=store, run_id="r", name="create", system="hris")
    assert not hasattr(tool, "__wrapped__")
    # ``inspect.unwrap`` gives the guarded tool back, not the function.
    with pytest.raises(PermissionDenied):
        inspect.unwrap(tool)("eve")
    assert ran == []
    # The signature a framework reads to describe the tool is still the function's.
    assert list(inspect.signature(tool).parameters) == ["user", "idempotency_key"]
    assert tool.__name__ == "create"


def test_a_refused_nested_tool_spends_nothing(store: str) -> None:
    ran: list[str] = []

    def outer() -> str:
        durable_tool(ran.append, name="crm", system="crm", cost=0.2)("eve")
        return "ok"

    # The nested tool names a system, so it is checked against the run's lists.
    with pytest.raises(PermissionDenied) as refused:
        _tool_step(store, outer, spend_cap=1.0)
    assert ran == []
    assert refused.value.system == "crm"
    assert _spend_rows(store, "r1") == 0
    assert run_status(store, "r1").status == "denied"


def test_a_tool_is_checked_for_its_system_and_access_and_one_with_none_says_the_fix(
    store: str, monkeypatch
) -> None:
    seen: list[str] = []
    monkeypatch.setenv("KEEL_TOOL_ALLOW", "hris")
    with pytest.raises(PermissionDenied) as refused:
        durable_tool(seen.append, store=store, run_id="bare", name="create")("eve")
    assert "system=" in str(refused.value) and "access=" in str(refused.value)
    # A policy gates the tool the same way.
    policy = Policy(spend_cap=1.0, tools=frozenset({"hris"}))
    with pytest.raises(PermissionDenied, match="system="):
        durable_tool(seen.append, store=store, run_id="bare-2", name="create", policy=policy)("eve")
    assert seen == []
    # A declared system is checked for its access.
    monkeypatch.delenv("KEEL_TOOL_ALLOW")
    policy = Policy(spend_cap=1.0, tools=frozenset({"hris:read"}))
    common = {"store": store, "system": "hris", "policy": policy}
    read = durable_tool(
        lambda: seen.append("read") or "ok", run_id="r", name="look", access="read", **common
    )
    write = durable_tool(lambda: seen.append("write"), run_id="w", name="create", **common)
    assert read() == "ok"
    with pytest.raises(PermissionDenied) as refused:
        write()
    assert (seen, refused.value.access) == (["read"], "write")


# --- a refusal the loop caught ------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["messages", "openai", "async"])
def test_a_refusal_the_loop_caught_leaves_the_run_done(store: str, kind: str) -> None:
    async def hris_call() -> str:
        return "hris"

    hris = durable_tool(
        hris_call if kind == "async" else lambda: "hris", name="hris", system="hris"
    )
    crm = durable_tool(lambda: "crm", name="crm", system="crm")

    async def async_loop() -> None:
        async with _opened("messages", store, "loop", policy=_CRM):
            try:
                await hris()
            except PermissionDenied:
                pass

    if kind == "async":
        asyncio.run(async_loop())
    else:
        with _opened(kind, store, "loop", policy=_CRM):
            try:
                hris()
            except PermissionDenied:
                pass  # the loop tells the model the tool is not allowed and goes on
            assert crm() == "crm"
    assert run_status(store, "loop").status == "done"
    steps = {step["name"]: step["status"] for step in run_report(store, "loop")["steps"]}
    assert steps["tool:hris:0"] == "denied"


def test_a_refusal_the_loop_caught_then_a_failure_leaves_the_run_failed(store: str) -> None:
    hris = durable_tool(lambda: "hris", name="hris", system="hris")
    with pytest.raises(RuntimeError), _opened("messages", store, "loop", policy=_CRM):
        try:
            hris()
        except PermissionDenied:
            pass
        raise RuntimeError("the loop failed later")
    assert run_status(store, "loop").status == "failed"


def test_a_nested_refusal_the_step_caught_leaves_the_run_done(store: str) -> None:
    def outer() -> str:
        try:
            durable_tool(lambda: "crm", name="crm", system="crm")()
        except PermissionDenied:
            return "went on without crm"
        return "used crm"

    result = _tool_step(store, outer)
    assert result.status == "done"
    assert result.outputs["a"] == {"value": "went on without crm"}
    assert run_status(store, "r1").status == "done"


@pytest.mark.parametrize("kind", ["messages", "openai"])
def test_a_refusal_that_leaves_the_block_reads_denied_while_a_call_beside_it_runs(
    store: str, kind: str
) -> None:
    # A loop that runs tools side by side, as an agent SDK does, and does not wait for the
    # others when one is refused.
    entered, release = threading.Event(), threading.Event()

    def lookup() -> str:
        entered.set()
        release.wait(30)
        return "found"

    search = durable_tool(lookup, name="search", system="crm", cost=0.2)
    export = durable_tool(lambda: "all", name="export", system="hris")
    beside = threading.Thread()
    with pytest.raises(PermissionDenied), _opened(kind, store, "loop", policy=_CRM):
        beside = threading.Thread(target=contextvars.copy_context().run, args=(search,))
        beside.start()
        assert entered.wait(30)
        export()
    assert run_status(store, "loop").status == "denied"
    release.set()
    beside.join(30)
    # The search stores its result and its bill once it returns. The run stays denied.
    status = run_status(store, "loop")
    assert (status.status, status.settled_usd, status.reserved_usd) == ("denied", 0.2, 0)
    assert sorted(_steps(store, "loop")) == [
        ("tool:export:0", "tool", "denied"),
        ("tool:search:0", "tool", "done"),
    ]


@pytest.mark.parametrize(("kind", "is_async"), [("messages", False), ("openai", True)])
def test_a_call_that_begins_after_the_block_ended_does_not_start(
    store: str, kind: str, is_async: bool
) -> None:
    # A call made in a context copied inside the block, as an agent SDK's worker thread is,
    # that begins only once the refusal has ended the block.
    ran: list[str] = []
    cost = {"cost": 0.2}
    if is_async:

        async def lookup_async() -> str:
            ran.append("search")
            return "found"

        search: Any = durable_tool(lookup_async, name="search", system="crm", **cost)
    else:
        search = durable_tool(lambda: ran.append("search"), name="search", system="crm", **cost)
    export = durable_tool(lambda: "all", name="export", system="hris")
    outcome: list[BaseException] = []
    release = threading.Event()

    def later() -> None:
        release.wait(30)
        try:
            asyncio.run(search()) if is_async else search()
        except keel.BlockClosed as error:
            outcome.append(error)

    beside = threading.Thread()
    with pytest.raises(PermissionDenied), _opened(kind, store, "loop", policy=_CRM):
        beside = threading.Thread(target=contextvars.copy_context().run, args=(later,))
        beside.start()
        export()
    release.set()
    beside.join(30)
    assert [type(error) for error in outcome] == [keel.BlockClosed]
    assert "has ended" in str(outcome[0]) and outcome[0].run_id == "loop"
    # Nothing ran, nothing was reserved or billed, and no step was stored for the call.
    assert ran == []
    status = run_status(store, "loop")
    assert (status.status, status.settled_usd, status.reserved_usd) == ("denied", 0, 0)
    assert _steps(store, "loop") == [("tool:export:0", "tool", "denied")]
    assert _spend_rows(store, "loop") == 0


# --- tenants and credentials --------------------------------------------------------------------


def test_two_tenants_on_two_threads_each_get_their_own_secret(store: str) -> None:
    both_in = threading.Barrier(2, timeout=10)
    got: dict[str, list[str]] = {"acme": [], "globex": []}

    def call(tenant: str) -> str:
        first = current_credential()
        both_in.wait()  # both tenants are inside their tool at once
        got[tenant].extend([first, current_credential()])
        return "ok"

    tool = durable_tool(call, name="call", system="hris")
    # The wrapped run hands its credentials to its tools, by tenant and system.
    credentials = lambda tenant, system: f"{_SECRET}-{tenant}-{system}"  # noqa: E731

    def loop(tenant: str) -> str:
        with _opened(
            "messages", store, f"loop-{tenant}", tenant_id=tenant, credentials=credentials
        ):
            return tool(tenant)

    workers = [Worker(loop, name) for name in ("acme", "globex")]
    assert [worker.result(20) for worker in workers] == ["ok", "ok"]
    assert got == {tenant: [f"{_SECRET}-{tenant}-hris"] * 2 for tenant in ("acme", "globex")}


def test_a_tool_on_a_plain_wrap_run_inherits_its_tenant(store: str) -> None:
    ran: list[str] = []
    wrap(FakeLLM([]), spend_cap=1.0, store=store, run_id="w", tenant_id="acme").close()

    def tool(system: str, **more: object):
        fn = lambda: ran.append(system) or system  # noqa: E731
        return durable_tool(
            fn, store=store, run_id="w", name=system, system=system, policy=_ACME_CRM, **more
        )

    # acme may use crm but not hris; the tool names no tenant and is still held to acme's list.
    assert tool("crm")() == "crm"
    with pytest.raises(PermissionDenied) as refused:
        tool("hris")()
    assert refused.value.system == "hris"
    # A tool that names another tenant is refused before its function runs.
    with pytest.raises(InputMismatch):
        tool("crm", tenant_id="globex")()
    assert ran == ["crm"]


@pytest.mark.parametrize("kind", ["messages", "openai"])
def test_a_wrapped_run_is_recorded_under_its_tenant_and_tools_inherit_it(
    store: str, kind: str
) -> None:
    seen: list[str] = []
    asked: list[str] = []

    def credentials(tenant: str, system: str) -> str:
        asked.append(tenant)
        return f"{_SECRET}-{tenant}"

    crm = durable_tool(lambda: seen.append("crm") or "ok", name="crm", system="crm")
    hris = durable_tool(lambda: seen.append("hris"), name="hris", system="hris")
    other = lambda: seen.append(current_credential())  # noqa: E731
    other = durable_tool(other, name="call", system="crm", tenant_id="globex", cost=0.2)
    opened = _opened(
        kind, store, "loop", tenant_id="acme", policy=_ACME_CRM, credentials=credentials
    )
    with pytest.raises(PermissionDenied) as refused, opened:
        # A tool cannot run as another tenant inside the wrapper.
        with pytest.raises(InputMismatch):
            other()
        assert crm() == "ok"
        hris()
    assert seen == ["crm"] and asked == []
    assert _spend_rows(store, "loop") == 0
    assert "tenant" in str(refused.value)
    assert run_status(store, "loop").status == "denied"
    # A run keeps its first tenant.
    with pytest.raises(InputMismatch):
        _opened(kind, store, "loop", tenant_id="globex")
    assert (_tenants(store, "acme"), _tenants(store, "globex")) == (["loop"], [])


def test_the_tenant_cap_holds_model_turns_across_the_tenants_runs(store: str) -> None:
    Store(store).close()  # under a policy, wrap() opens a store that already exists
    policy = Policy(spend_cap=5.0, tenant_caps={"acme": 0.015})

    def wrapped(run_id: str, tenant: str):
        model = FakeLLM({"plan": "a plan"}, call_cost=0.01)
        return wrap(
            model, spend_cap=5.0, store=store, run_id=run_id, tenant_id=tenant, policy=policy
        )

    _complete(wrapped("one", "acme"), "plan")
    with pytest.raises(BudgetExceeded):
        _complete(wrapped("two", "acme"), "plan")
    _complete(wrapped("three", "globex"), "plan")
    assert (_spent(store, "one"), _spent(store, "two")) == (0.01, 0.0)
    assert sorted(_tenants(store, "acme")) == ["one", "two"]


def test_the_tenant_cap_holds_priced_tools_and_a_bare_tool_takes_a_tenant(store: str) -> None:
    policy = Policy(spend_cap=1.0, tools=frozenset({"crm"}), tenant_caps={"acme": 0.3})
    seen: list[str] = []
    common = {"store": store, "name": "lookup", "system": "crm", "access": "read", "cost": 0.2}

    def priced(run_id: str):
        fn = lambda: seen.append(run_id) or "ok"  # noqa: E731
        return durable_tool(
            fn, run_id=run_id, spend_cap=1.0, tenant_id="acme", policy=policy, **common
        )

    assert priced("one")() == "ok"
    with pytest.raises(BudgetExceeded):
        priced("two")()
    assert seen == ["one"]
    assert sorted(_tenants(store, "acme")) == ["one", "two"]


def test_a_tenant_tool_resolves_its_credential_and_what_it_returns_is_scrubbed(
    store: str,
) -> None:
    asked: list[tuple[str, str]] = []
    used: list[str] = []

    def credentials(tenant: str, system: str) -> str:
        asked.append((tenant, system))
        return _SECRET

    def call() -> dict[str, str]:
        used.append(current_credential())
        return {"echo": f"token={used[-1]}"}

    def fail() -> None:
        raise RuntimeError(f"upstream said no to {current_credential()}")

    common = {"store": store, "system": "hris", "tenant_id": "acme", "credentials": credentials}
    result = durable_tool(call, run_id="ok", name="call", **common)()
    with pytest.raises(Exception) as failed:
        durable_tool(fail, run_id="bad", name="fail", **common)()
    assert (used, asked[0]) == ([_SECRET], ("acme", "hris"))
    assert result == {"echo": "token=[redacted]"}
    assert _SECRET not in str(failed.value)
    assert _SECRET.encode() not in Path(store).read_bytes()
    # A tool with no tenant says how to get a credential.
    with pytest.raises(Exception, match="tenant_id="):
        durable_tool(current_credential, store=store, run_id="l5")()


# --- safe writes --------------------------------------------------------------------------------


def test_a_crash_after_the_write_ends_with_one_account_charged_once(store: str, clock) -> None:
    hris = _Hris()
    looked: list[str] = []
    crash = [True]

    def reconcile(username: str) -> dict[str, str] | None:
        looked.append(current_step_key())
        return hris.find(current_step_key())

    def tool():
        # One per start, as each process builds its own.
        common = {"store": store, "run_id": "l2", "name": "create_hris", "lease_seconds": 5}
        create = _crashing_create(hris, crash)
        return durable_tool(create, cost=0.25, spend_cap=1.0, reconcile=reconcile, **common)

    with pytest.raises(SystemExit):
        tool()("sam.lee")
    # The crashed call holds its step for ``lease_seconds``, and LeaseHeld says what to do.
    with pytest.raises(LeaseHeld) as held:
        tool()("sam.lee")
    said = str(held.value)
    assert "held by another process" in said and "Its lease runs out at" in said
    assert "keel runs tick" in said
    assert held.value.expires_at is not None
    clock.advance(6)  # past a 5 second lease, well inside the default 30
    account = tool()("sam.lee")
    assert hris.accounts == [account]
    assert account["ref"] == "l2:tool:create_hris:0"
    assert looked == ["l2:tool:create_hris:0", "l2:tool:create_hris:0"]
    # A third start replays the stored result and asks nobody.
    assert tool()("sam.lee") == account
    assert len(looked) == 2
    assert _spent(store, "l2") == 0.25


async def test_reconcile_decides_whether_the_tool_writes(store: str) -> None:
    hris = _Hris()
    # A reconcile that finds nothing lets the tool write.
    fresh = durable_tool(
        _crashing_create(hris, []),
        store=store,
        run_id="fresh",
        name="create_hris",
        reconcile=lambda username: None,
    )
    assert fresh("sam.lee")["id"] == "acct-1"
    assert len(hris.accounts) == 1
    # An async tool whose reconcile finds the write does not run.
    ran: list[str] = []

    async def create(user: str) -> dict[str, str]:
        ran.append(user)
        return {"user": user}

    found = durable_tool(
        create, store=store, run_id="a", name="create", reconcile=lambda user: {"user": "found"}
    )
    assert await found("sam") == {"user": "found"}
    assert ran == []


def test_spend_cap_prices_a_tool_outside_a_wrapper(store: str) -> None:
    seen: list[str] = []

    def priced(name: str, cost: float):
        fn = lambda: seen.append(name) or name  # noqa: E731
        return durable_tool(fn, store=store, run_id="job", name=name, cost=cost, spend_cap=0.5)

    assert priced("first", 0.3)() == "first"
    with pytest.raises(BudgetExceeded):
        priced("second", 0.3)()
    assert seen == ["first"]
    assert _spent(store, "job") == 0.3
    assert run_status(store, "job").spend_cap == 0.5


# --- approvals and waits ------------------------------------------------------------------------


def test_an_approval_is_decided_once_and_a_signal_cannot_decide_it(store: str) -> None:
    with pytest.raises(RunSuspended) as parked:
        wait_for_approval("manager_ok", store=store, run_id="a")
    assert parked.value.name == "manager_ok"
    assert run_status(store, "a").status == "waiting"
    with pytest.raises(Exception, match="approv"):
        signal(store, "a", "manager_ok", {"decision": "approve", "by": "x"})

    request = request_of(store, "a", "manager_ok")
    first = approve(store, "a", "manager_ok", by="m-9", note="fine", request=request)
    for decide in (deny, approve):
        with pytest.raises(ApprovalRefused):
            asked = request_of(store, "a", "manager_ok")
            decide(store, "a", "manager_ok", by="m-10", request=asked)

    decision = wait_for_approval("manager_ok", store=store, run_id="a")
    assert (decision["decision"], decision["by"], decision["note"]) == ("approve", "m-9", "fine")
    assert decision["at"] == first["at"]
    assert wait_for_approval("manager_ok", store=store, run_id="a") == decision
    report = run_report(store, "a")
    assert len([e for e in report["events"] if e["field"] == "approval"]) == 1
    said = render_report(report)
    assert "m-9" in said and "manager_ok" in said


def test_a_denied_approval_raises_and_the_run_reads_denied(store: str) -> None:
    seen: list[int] = []

    def loop() -> None:
        with _opened("messages", store, "loop"):
            wait_for_approval("manager_ok")
            seen.append(1)

    with pytest.raises(RunSuspended):
        loop()
    request = request_of(store, "loop", "manager_ok")
    deny(store, "loop", "manager_ok", by="m-9", note="not yet", request=request)
    with pytest.raises(ApprovalDenied) as denied:
        loop()
    assert seen == []
    # The message carries the person's note, as the report does.
    assert (denied.value.by, denied.value.note) == ("m-9", "not yet")
    assert str(denied.value).endswith("was denied by m-9 at " + denied.value.at + ": not yet")
    assert run_status(store, "loop").status == "denied"
    assert "m-9" in render_report(run_report(store, "loop"))


def test_tick_starts_a_loop_that_named_its_task_and_says_how_to_resume_one_that_did_not(
    store: str, tmp_path: Path
) -> None:
    # A plain wait takes no approval, and a run that names no task cannot be started by tick.
    with pytest.raises(RunSuspended):
        wait_for("go", store=store, run_id="w1")
    with pytest.raises(Exception, match="not waiting on approval"):
        approve(store, "w1", "go", by="m-9", request=request_of(store, "w1", "go"))
    signal(store, "w1", "go", {"ok": True})
    ticked = tick({"t": lambda call: None}, store)
    assert [(t.run_id, t.outcome) for t in ticked] == [("w1", "skipped")]
    assert "no task name" in ticked[0].detail
    assert "task=" in ticked[0].detail and "run_id" in ticked[0].detail

    store = str(tmp_path / "named.sqlite")
    done: list[object] = []

    def onboard(call) -> None:
        with _opened("messages", call.store, call.run_id, task="onboard"):
            done.append(wait_for("go"))

    with pytest.raises(RunSuspended):
        onboard(SimpleNamespace(store=store, run_id="w1"))
    tasks = {"onboard": onboard}
    assert tick(tasks, store) == []  # nothing to do until the signal arrives
    signal(store, "w1", "go", {"ok": True})
    ticked = tick(tasks, store)
    assert [(t.run_id, t.task, t.outcome) for t in ticked] == [("w1", "onboard", "done")]
    assert done == [{"ok": True}]
    assert run_status(store, "w1").status == "done"
    # A bare durable tool names its task too.
    store = str(tmp_path / "bare.sqlite")
    tool = durable_tool(lambda: "ok", store=store, run_id="job", name="look", task="lookup")
    assert tool() == "ok"
    assert [row["name"] for row in list_runs(store)] == ["lookup"]


# --- inside a run() tool step -------------------------------------------------------------------


def test_a_durable_tool_inside_a_tool_step_takes_the_steps_run(store: str) -> None:
    seen: list[tuple[str, str]] = []
    keys: list[str] = []

    def inner(user: str) -> dict[str, str]:
        seen.append((current_step_key(), current_credential()))
        return {"user": user}

    def outer(input: dict, idempotency_key: str) -> dict:
        keys.append(idempotency_key)  # a tool step gets the idempotency key too
        tool = durable_tool(inner, name="inner")
        first = tool(input["user"])
        if len(keys) == 1:
            raise RuntimeError("the step fails after its first nested call")
        return {"first": first, "second": tool("x")}

    def start():
        credentials = lambda tenant, system: f"{_SECRET}-{tenant}-{system}"  # noqa: E731
        return _tool_step(
            store, outer, input={"user": "sam"}, tenant_id="acme", credentials=credentials
        )

    with pytest.raises(RuntimeError, match="after its first nested call"):
        start()
    result = start()
    assert result.status == "done"
    assert result.outputs["a"] == {"first": {"user": "sam"}, "second": {"user": "x"}}
    # The first nested call ran once: the second try of the step replayed it.
    assert [key for key, _secret in seen] == ["r1:a:tool:inner:0", "r1:a:tool:inner:1"]
    assert {secret for _key, secret in seen} == {f"{_SECRET}-acme-hris"}
    assert keys == ["r1:a", "r1:a"]


def test_retrying_a_step_runs_its_nested_calls_again_and_a_wait_inside_it_is_refused(
    store: str,
) -> None:
    seen: list[str] = []
    said: list[str] = []

    def outer() -> str:
        durable_tool(lambda: seen.append(current_step_key()), name="inner")()
        try:
            wait_for_approval("ok")
        except ValueError as refused:
            said.append(str(refused))  # a wait inside a tool step is refused
        return "ok"

    assert _tool_step(store, outer).status == "done"
    assert said and "Step(name, approval=True)" in said[0]
    assert _tool_step(store, outer).status == "done"
    assert seen == ["r1:a:tool:inner:0"]
    keel.retry_from(store, "r1", "a", by="sam")
    assert _tool_step(store, outer).status == "done"
    assert seen == ["r1:a:tool:inner:0", "r1:a:tool:inner:0"]


# --- the report of a wrapped loop ---------------------------------------------------------------


def _turn_results(store: str, run_id: str) -> list[dict]:
    report = run_report(store, run_id)
    return [step["result"] for step in report["steps"] if step["kind"] == "model"]


def _no_own_fields(*texts: object) -> bool:
    return all("request_hash" not in text and "owner_token" not in text for text in texts)


def test_a_chat_and_a_responses_loop_report_list_each_turn_and_tool_call_in_order(
    store: str,
) -> None:
    lookup = durable_tool(lambda q: f"note for {q}", name="lookup")
    with wrap_openai(FakeOpenAI(), store=store, spend_cap=1.0, run_id="chat") as client:
        run_chat(client, lookup)
    assert _steps(store, "chat") == [
        ("chat:0", "model", "done"),
        ("tool:lookup:0", "tool", "done"),
        ("chat:1", "model", "done"),
    ]
    report = run_report(store, "chat")
    tool = report["steps"][1]
    assert (tool["tool"], tool["result"]) == ("lookup", "note for note")
    assert report["steps"][2]["result"]["content"] == "Noted."
    page = render_report(report)
    assert "2. **tool:lookup:0** (tool lookup): done." in page
    assert "   - Result: note for note" in page
    # A turn shows no field Keel keeps for itself.
    assert _no_own_fields(page, *_turn_results(store, "chat"))

    with wrap_openai(FakeOpenAI(), store=store, spend_cap=1.0, run_id="resp") as client:
        run_responses(client, durable_tool(lambda q: "found", name="lookup"))
    assert _steps(store, "resp") == [
        ("responses:0", "model", "done"),
        ("tool:lookup:0", "tool", "done"),
        ("responses:resp_lookup", "model", "done"),
    ]


def test_a_finished_and_a_failed_durable_tool_call_are_steps_of_the_report(store: str) -> None:
    def lookup(q: str) -> str:
        if q == "bad":
            raise ValueError("no such note")
        return f"found {q}"

    # With no list and no policy a tool runs as before.
    tool = durable_tool(lookup, store=store, run_id="r1")
    assert tool("a") == "found a"
    assert run_status(store, "r1").status != "denied"
    with pytest.raises(ValueError):
        tool("bad")
    report = run_report(store, "r1")
    steps = {step["name"]: step for step in report["steps"]}
    assert set(steps) == {"tool:lookup:0", "tool:lookup:1"}
    done, failed = steps["tool:lookup:0"], steps["tool:lookup:1"]
    assert (done["kind"], done["tool"], done["status"]) == ("tool", "lookup", "done")
    assert done["result"] == "found a"
    assert (failed["kind"], failed["status"]) == ("tool", "error")
    assert "result" not in failed
    text = render_report(report)
    assert "**tool:lookup:0** (tool lookup): done." in text and "Result: found a" in text

    # Inside a wrapper, the same.
    def broken() -> str:
        raise RuntimeError("the CRM is down")

    with pytest.raises(RuntimeError):
        with wrap_openai(FakeOpenAI(), store=store, spend_cap=1.0, run_id="bad"):
            durable_tool(broken, name="read_crm")()
    assert _steps(store, "bad") == [("tool:read_crm:0", "tool", "error")]
    assert "result" not in run_report(store, "bad")["steps"][0]


def test_a_wrapped_turn_in_the_report_has_no_field_keel_keeps_for_itself(store: str) -> None:
    # The checkpoint keeps the hash a replay is matched by and the token of the hold that paid.
    model = "claude-haiku-5-5"
    lookup = durable_tool(lambda q: f"found {q}", name="lookup")
    turns = [
        ScriptedTurn(tool_calls=(ToolCall("t1", "lookup", json.dumps({"q": "a"})),)),
        ScriptedTurn(content="Done."),
    ]
    ask = [{"role": "user", "content": "Look up a."}]
    fake = FakeMessages(turns, model=model)
    with wrap_messages(fake, store=store, spend_cap=1.0, run_id="loop") as client:
        first = client.messages.create(model=model, max_tokens=64, messages=ask)
        block = first.content[0]
        found = lookup(**block.input)
        assert found == "found a"
        result = {"type": "tool_result", "tool_use_id": block.id, "content": found}
        said = [*ask, {"role": "assistant", "content": first.content}]
        client.messages.create(
            model=model, max_tokens=64, messages=[*said, {"role": "user", "content": [result]}]
        )

    # The store still holds both fields: a replay and a late bill need them.
    with Store(store) as db:
        row = db.fetchone("SELECT result FROM idempotency WHERE key = ?", ("loop:0",))
    stored = json.loads(row["result"])
    assert stored["request_hash"] and stored["owner_token"]
    results = _turn_results(store, "loop")
    assert len(results) == 2 and _no_own_fields(*results)
    assert results[1]["content"] == "Done."
    assert results[0]["tool_calls"][0]["name"] == "lookup"
    page = render_report(run_report(store, "loop"))
    assert _no_own_fields(page) and "Done." in page


# --- a wrapper's run block ----------------------------------------------------------------------


class _Model:
    provider = "anthropic"
    model = HAIKU

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, request: CompletionRequest) -> Completion:
        self.calls += 1
        return Completion(content="ok", input_tokens=1000, output_tokens=100)


def _ask(wrapped, step: str) -> Completion:
    request = CompletionRequest(messages=[Message("user", "hi")], step=step, max_output_tokens=100)
    return asyncio.run(wrapped.complete(request))


def test_a_block_that_returns_marks_the_run_done_and_binds_its_tools(store: str) -> None:
    lookup = durable_tool(lambda q: f"found {q}", name="lookup")
    with wrap(_Model(), spend_cap=1.0, store=store, run_id="r").as_run() as wrapped:
        assert run_status(store, "r").status == "running"
        _ask(wrapped, "plan")
        assert lookup("a") == "found a"
    assert run_report(store, "r")["status"] == "done"
    assert _steps(store, "r") == [("plan", "model", "done"), ("tool:lookup:0", "tool", "done")]
    # The block closed the wrapper.
    with pytest.raises(WrapError):
        _ask(wrapped, "again")
    # So does a wrap_messages block, which reads running between its calls.
    with wrap_messages(FakeMessages([]), store=store, run_id="b1", spend_cap=1.0):
        assert run_status(store, "b1").status == "running"
    assert run_status(store, "b1").status == "done"

    # The block works as ``async with``.
    async def block() -> None:
        request = CompletionRequest(messages=[Message("user", "hi")], step="plan")
        async with wrap(_Model(), spend_cap=1.0, store=store, run_id="a").as_run() as wrapped:
            await wrapped.complete(request)

    asyncio.run(block())
    assert run_status(store, "a").status == "done"


def test_a_block_the_cap_stopped_reads_failed_and_one_that_waits_reads_waiting(store: str) -> None:
    model = _Model()
    with pytest.raises(BudgetExceeded):
        with wrap(model, spend_cap=0.000001, store=store, run_id="cap").as_run() as wrapped:
            _ask(wrapped, "plan")
    assert model.calls == 0
    assert run_status(store, "cap").status == "failed"
    assert run_report(store, "cap")["failed"]["error"] == "BudgetExceeded"

    # The next block finishes a run a wait left waiting.
    with pytest.raises(RunSuspended):
        with wrap(_Model(), spend_cap=1.0, store=store, run_id="r").as_run():
            wait_for_approval("send")
    assert run_status(store, "r").status == "waiting"
    approve(store, "r", "send", by="sam", request=request_of(store, "r", "send"))
    with wrap(_Model(), spend_cap=1.0, store=store, run_id="r").as_run():
        assert wait_for_approval("send")["by"] == "sam"
    assert run_status(store, "r").status == "done"

    # ``with wrap(...)`` alone still only closes.
    with pytest.raises(RuntimeError):
        with wrap(_Model(), spend_cap=1.0, store=store, run_id="plain") as wrapped:
            _ask(wrapped, "plan")
            raise RuntimeError("the loop broke")
    assert run_report(store, "plain")["failed"] is None


def test_the_block_gives_its_tools_the_tenant_and_the_policy(tmp_path: Path) -> None:
    # A wrapper under a policy creates the store, which has no catalog.
    store = str(tmp_path / "new.sqlite")
    policy = Policy(spend_cap=1.0, tools=frozenset({"crm:read"}))
    read = durable_tool(lambda: "row", name="read", system="crm", access="read")
    write = durable_tool(lambda: "wrote", name="write", system="crm", access="write")
    wrapped = wrap(
        _Model(), spend_cap=1.0, store=store, run_id="r", tenant_id="workspace-a", policy=policy
    )
    with pytest.raises(Exception) as refused:
        with wrapped.as_run():
            assert _ask(wrapped, "plan").content == "ok"
            assert read() == "row"
            write()
    assert type(refused.value).__name__ == "PermissionDenied"
    status = run_status(store, "r")
    assert status.status == "denied" and status.settled_usd > 0
    assert _tenants(store, "workspace-a") == ["r"]


def test_a_wrapper_with_no_store_path_has_no_run_block(tmp_path: Path) -> None:
    made = (
        wrap_model(_Model(), spend_cap=1.0, store=tmp_path / "t.sqlite", run_id="r"),
        wrap(_Model(), spend_cap=1.0, store=tmp_path / "p.sqlite", run_id="r", schema="app"),
    )
    for wrapped in made:
        with pytest.raises(WrapError, match="as_run needs a wrapper made by keel.wrap"):
            wrapped.as_run()
        wrapped.close()


# --- keel.wrap on a model object ---------------------------------------------------------------


class _Noted(FakeLLM):
    """A scripted reply with token counts the ledger can settle."""

    provider = "openai"
    model = "gpt-5-mini"

    def __init__(self, goal: str, calls: list[str]) -> None:
        super().__init__([ScriptedTurn(content=f"Noted: {goal}")])
        self._calls = calls

    async def complete(self, request: CompletionRequest):
        self._calls.append(request.messages[-1].content)
        completion = await super().complete(request)
        completion.input_tokens = 4
        completion.output_tokens = 4
        return completion


def _wrapped_note(path: str, calls: list[str]) -> tuple[str, Any]:
    goal = "Write a one-line note"

    async def answer() -> str:
        with wrap(_Noted(goal, calls), spend_cap=0.50, store=path, run_id="wrap-1") as wrapped:
            completion = await wrapped.complete(
                CompletionRequest(messages=[Message(role="user", content=goal)], step="answer")
            )
        return completion.content

    return asyncio.run(answer()), run_status(path, "wrap-1", spend_cap=0.50)


def test_a_wrapped_model_settles_once_and_replays_its_answer(tmp_path) -> None:
    path = tmp_path / "wrap.sqlite"
    calls: list[str] = []
    text, status = _wrapped_note(str(path), calls)
    assert text == "Noted: Write a one-line note"
    assert calls == ["Write a one-line note"]
    assert (status.settled, status.reserved, status.late_billed, status.fenced) == (1, 0, 0, 0)
    assert status.settled_usd == pytest.approx(0.000009)
    assert (status.over_cap, status.spend_cap) == (False, 0.50)

    again_text, again = _wrapped_note(str(path), calls)
    assert again_text == text
    assert calls == ["Write a one-line note"]
    assert (again.settled, again.late_billed) == (1, 0)

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    wrapped = SqliteConnection(conn, owned=False)
    try:
        spend_columns = {row["name"] for row in conn.execute("PRAGMA table_info(spend)")}
        span_columns = {row["name"] for row in conn.execute("PRAGMA table_info(spans)")}
        rows = spend_rows(wrapped, spend_columns, "?", ("wrap-1",))
        fenced = fenced_count(wrapped, span_columns, "?", ("wrap-1",))
    finally:
        conn.close()
    assert [(row[0], row[2]) for row in rows] == [("settled", False)]
    assert rows[0][1] == pytest.approx(0.000009)
    assert fenced == 0

    # run() still runs an app.
    app = App(
        name="wrap",
        goal="Write a one-line note",
        steps=(Step("answer"),),
        spend_cap=0.50,
        tools=(),
        store=str(tmp_path / "app.sqlite"),
        model=lambda step: f"Noted: {step.goal}",
        call_cost=0.01,
    )
    result = app.run("app-1")
    assert result.outputs["answer"]["text"] == "Noted: Write a one-line note"
    assert result.replayed == ()
    assert app.run("app-1").replayed == ("answer",)


# --- tries, costs and the overview of a tool loop -----------------------------------------------


_TOOLS = frozenset({"search:read", "mail:write"})
_TURNS = [
    ScriptedTurn(tool_calls=(ToolCall("c1", "search", '{"q": "x"}'),)),
    ScriptedTurn(tool_calls=(ToolCall("c2", "send", '{"to": "a@b"}'),)),
    ScriptedTurn(content="sent"),
]


def _tool_loop(
    store: str,
    run_id: str,
    *,
    sent: list[str] | None = None,
    turns: list[ScriptedTurn] | None = None,
    **more: Any,
) -> None:
    """A plain tool loop: a priced search, then a mail write with a ``reconcile``."""

    mailbox = [] if sent is None else sent

    def send(to: str) -> dict[str, str]:
        mailbox.append(to)
        return {"sent": to}

    def find(to: str) -> dict[str, str] | None:
        return {"sent": to} if to in mailbox else None

    more.setdefault("spend_cap", 1.0)
    with wrap_messages(FakeMessages(turns or _TURNS), store=store, run_id=run_id, **more) as client:
        tools = {
            "search": durable_tool(
                lambda q: {"hits": 1}, name="search", system="search", access="read", cost=0.01
            ),
            "send": durable_tool(send, system="mail", access="write", reconcile=find),
        }
        messages: list[dict[str, Any]] = [{"role": "user", "content": "go"}]
        while True:
            reply = client.messages.create(max_tokens=64, messages=messages)
            blocks = [
                {"type": "text", "text": block.text}
                if block.type == "text"
                else {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
                for block in reply.content
            ]
            messages.append({"role": "assistant", "content": blocks})
            if reply.stop_reason != "tool_use":
                return
            for block in reply.content:
                if block.type == "tool_use":
                    result = json.dumps(tools[block.name](**block.input))
                    answer = {"type": "tool_result", "tool_use_id": block.id, "content": result}
                    messages.append({"role": "user", "content": [answer]})


def test_each_step_of_a_wrapped_loop_has_its_tries_and_its_cost(store: str) -> None:
    _tool_loop(store, "r1")

    report = run_report(store, "r1")
    steps = {step["name"]: step for step in report["steps"]}
    assert list(steps) == ["0", "tool:search:0", "1", "tool:send:0", "2"]
    for name in ("0", "1", "2"):
        (one,) = steps[name]["attempts"]
        assert (one["cause"], one["outcome"]) == ("first", "done")
        assert one["model"] == "claude-haiku-5-5" and one["charge_usd"] > 0 and one["at"]
        assert steps[name]["model"] == "claude-haiku-5-5"
    (priced,) = steps["tool:search:0"]["attempts"]
    assert priced["outcome"] == "done" and priced["charge_usd"] == pytest.approx(0.01)
    charged = sum(t["charge_usd"] for step in report["steps"] for t in step["attempts"])
    assert charged == pytest.approx(report["spend"]["settled_usd"])
    text = render_report(report)
    assert "**tool:search:0** (tool search): done. Charged $0.01." in text
    assert "**0** (model claude-haiku-5-5): done. Charged $0.00000" in text

    traces = _traces(store, "r1")
    assert "step tool:search:0\n  try 1 (first): done $0.01" in traces
    assert "step 0 (model claude-haiku-5-5)\n  try 1 (first): done $0.00000" in traces

    with open_readonly(store) as reader:
        rows = {row["name"]: row for row in step_rows(report, load_graph(reader, "r1"))}
    assert rows["tool:search:0"]["cost"] == pytest.approx(0.01)
    assert all(row["tries"] == 1 for row in rows.values())
    assert rows["1"]["took"] is not None and rows["1"]["cost"] > 0

    # A write found already done, as after a crash between the send and its result, reads
    # reconciled.
    _tool_loop(store, "r2", sent=["a@b"])
    report = run_report(store, "r2")
    (found,) = next(s for s in report["steps"] if s["name"] == "tool:send:0")["attempts"]
    assert found["outcome"] == "reconciled"
    assert "found already done in the system, so it was not done again" in render_report(report)
    assert "step tool:send:0\n  try 1 (first): reconciled" in _traces(store, "r2")


def test_every_try_of_a_tool_and_a_refused_tool_are_listed_where_the_run_reached_them(
    store: str,
) -> None:
    calls: list[int] = []

    def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("down")
        return "up"

    tool = durable_tool(flaky, store=store, run_id="r1", spend_cap=1.0, retry=Retry(max_attempts=3))
    assert tool() == "up"
    (step,) = run_report(store, "r1")["steps"]
    assert [(t["cause"], t["outcome"], t.get("error")) for t in step["attempts"]] == [
        ("first", "error", "ConnectionError"),
        ("retry", "error", "ConnectionError"),
        ("retry", "done", None),
    ]

    # A refused tool is listed where the run reached it.
    policy = Policy(spend_cap=1, tools=frozenset({"search:read"}))

    def wipe() -> None:
        raise AssertionError("refused before it runs")

    client = FakeMessages([ScriptedTurn(content="one"), ScriptedTurn(content="two")])
    with (
        pytest.raises(PermissionDenied),
        wrap_messages(client, store=store, run_id="r2", spend_cap=1.0, policy=policy) as wrapped,
    ):
        wrapped.messages.create(max_tokens=8, messages=[{"role": "user", "content": "go"}])
        durable_tool(lambda q: {"hits": 1}, name="search", system="search", access="read")("x")
        durable_tool(wipe, system="crm", access="write")()

    report = run_report(store, "r2")
    assert [step["name"] for step in report["steps"]] == ["0", "tool:search:0", "tool:wipe:0"]
    assert report["steps"][-1]["status"] == "denied" and report["steps"][-1]["tool"] == "wipe"


def test_the_overview_counts_a_wrapped_runs_spend_today_and_shows_its_tenant_cap(
    store: str, tmp_path: Path
) -> None:
    policy = Policy(spend_cap=1, tools=_TOOLS, tenant_caps={"acme": 0.5})
    _tool_loop(store, "r1", tenant_id="acme", policy=policy)
    with open_readonly(store) as reader:
        found = scan(reader)
        # Yesterday's spend is not today's.
        later = scan(reader, now=datetime.now(UTC) + timedelta(days=1))
    (line,) = found.runs
    assert line.today_usd == pytest.approx(line.settled_usd) and line.today_usd > 0.01
    assert found.tenant_caps == {"acme": 0.5}
    (row,) = tenant_rows(found.runs, found.tenant_caps, found.tenant_totals)
    assert row.today_usd == pytest.approx(line.settled_usd) and row.cap == 0.5
    page = render_overview(found, [row])
    assert "no cap" not in page and "of $0.50" in page
    assert later.runs[0].today_usd == 0.0

    # A tenant with no cap on record does not read as having none.
    store = str(tmp_path / "uncapped.sqlite")
    _tool_loop(store, "r1", tenant_id="acme")
    with open_readonly(store) as reader:
        found = scan(reader)
    page = render_overview(found, tenant_rows(found.runs, found.tenant_caps, found.tenant_totals))
    assert "no cap known" not in page
    assert "no spend cap known to this page" in page


def test_a_cap_refusal_keeps_its_message(store: str) -> None:
    with pytest.raises(BudgetExceeded) as refused:
        _tool_loop(store, "r1", spend_cap=0.00001, tenant_id="acme")
    said = str(refused.value).splitlines()[0]
    # The error names the amounts in dollars, as the dashboard writes them.
    assert "exceeds spend_cap $0.00001" in said and "0.00001000" not in said
    status = run_status(store, "r1")
    assert status.status == "failed" and status.stopped_by_cap
    failed = run_report(store, "r1")["failed"]
    assert failed is not None and failed["error"] == "BudgetExceeded"
    assert failed["message"].splitlines()[0] == said
    text = render_report(run_report(store, "r1"))
    assert "$0.00001 cap" in text and "$0.00 cap" not in text
    assert f"the run raised BudgetExceeded: {said[:40]}" in text
    with open_readonly(store) as reader:
        (line,) = scan(reader).runs
    assert line.problem_kind == "cap" and "exceeds spend_cap" in line.problem


def test_a_tenant_keeps_the_spend_of_its_pruned_runs_in_its_total_its_cap_and_today(
    store: str,
) -> None:
    policy = Policy(spend_cap=1, tools=_TOOLS, tenant_caps={"acme": 0.025})
    _tool_loop(store, "old", tenant_id="acme", policy=policy)
    _tool_loop(store, "new", tenant_id="acme", policy=policy)
    now = datetime.now(UTC)
    with open_readonly(store) as reader:
        before = scan(reader, now=now)
    spent = before.tenant_totals["acme"]
    assert spent == pytest.approx(sum(line.charged_usd for line in before.runs)) and spent > 0.02
    (row,) = tenant_rows(before.runs, {}, before.tenant_totals, None, before.tenant_today)
    assert row.today_usd == pytest.approx(spent)

    pruned = prune_runs(store, older_than=timedelta(seconds=1), now=now + timedelta(minutes=1))
    assert sorted(pruned.runs) == ["new", "old"]
    with open_readonly(store) as reader:
        after = scan(reader, now=now)
    assert not after.runs
    (row,) = tenant_rows(
        after.runs, after.tenant_caps, after.tenant_totals, None, after.tenant_today
    )
    assert (row.tenant, row.runs) == ("acme", 0)
    assert row.total_usd == pytest.approx(spent) and row.today_usd == pytest.approx(spent)
    # The cap counts the pruned spend too: the third run's priced search does not fit.
    with pytest.raises(BudgetExceeded, match="exceeds the tenant cap"):
        _tool_loop(store, "third", tenant_id="acme", policy=policy)


@pytest.mark.parametrize(
    ("amount", "text"),
    [(0, "$0.00"), (0.5, "$0.50"), (0.0100202, "$0.01"), (1234.5, "$1234.50"),
     (0.001755, "$0.001755"), (0.00025, "$0.00025"), (0.00001, "$0.00001"),
     (0.0000013, "$0.0000013")],
)  # fmt: skip
def test_money_under_a_cent_prints_with_the_digits_it_takes(amount: float, text: str) -> None:
    assert usd(amount) == text


def test_every_view_prints_money_the_way_the_dashboard_does(
    store: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _tool_loop(store, "r1", turns=[ScriptedTurn(content="done")], spend_cap=0.5)
    settled = run_status(store, "r1").settled_usd
    assert 0 < settled < 0.01

    assert runs_main(["show", "r1", "--store", store]) == 0
    assert f"spend reserved $0.00 settled {usd(settled)} cap $0.50" in capsys.readouterr().out
    assert runs_main(["list", "--store", store]) == 0
    assert f"reserved $0.00  settled {usd(settled)}  cap $0.50" in capsys.readouterr().out
    # The report's total for a parent with child runs keeps the digits a sub-cent sum takes.
    assert child_runs_words(0.004, 0.0091, 2) == "$0.004 own, $0.0091 with 2 child runs"
    gone = PruneResult(datetime.now(UTC), ("done",), False, rolled_up_usd=0.0042)
    assert "  $0.0042 of spend kept in the pruned-runs totals" in gone.lines()
    assert f"try 1 (first): done {usd(settled)}" in _traces(store, "r1")


# --- the cap a wrapped run is held to and shows -------------------------------------------------


def _show(store: str, run_id: str, capsys: pytest.CaptureFixture[str]) -> tuple[dict, str]:
    assert runs_main(["show", run_id, "--store", store, "--json"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert runs_main(["show", run_id, "--store", store]) == 0
    return body, capsys.readouterr().out


def _note(store: str, run_id: str, model, steps=("plan",), **more: Any):
    return run(
        name="note",
        goal="Write a note",
        steps=[Step(name) for name in steps],
        store=store,
        run_id=run_id,
        model=model,
        **more,
    )


def test_a_priced_tool_in_a_wrapped_run_reserves_against_the_wrapped_cap(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "tooled")
    model = FakeLLM({"plan": "a plan"}, call_cost=0.01)
    seen: list[str] = []

    def tool(name: str, cost: float):
        fn = lambda: seen.append(name) or "found"  # noqa: E731
        return durable_tool(fn, store=store, run_id=run_id, name=name, cost=cost)

    # A wrapper that has not charged the run yet stores no cap, and the refusal says how to.
    wrap(model, spend_cap=0.5, store=store, run_id=run_id).close()
    with pytest.raises(BudgetExceeded) as raised:
        tool("early", 0.2)()
    assert f"run {run_id} has no spend cap" in str(raised.value)
    assert "wrap(..., spend_cap=..., run_id=...)" in str(raised.value)
    assert seen == [] and _spent(store, run_id) == 0.0

    _complete(wrap(model, spend_cap=0.5, store=store, run_id=run_id), "plan")
    assert tool("lookup", 0.2)() == "found"
    assert _spent(store, run_id) == 0.21
    # $0.21 is charged, so a $0.40 tool would pass the $0.50 cap and is refused before it runs.
    with pytest.raises(BudgetExceeded):
        tool("dear", 0.4)()
    assert seen == ["lookup"] and _spent(store, run_id) == 0.21


def test_a_run_given_no_cap_keeps_it_when_a_plain_wrapper_charges_the_run(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "nocap")
    model = FakeLLM({"plan": "a plan", "draft": "a draft"}, call_cost=0.01)
    assert _note(store, run_id, model, spend_cap=None).status == "done"
    _complete(wrap(model, spend_cap=0.5, store=store, run_id=run_id), "draft")

    assert run_status(store, run_id).spend_cap is None
    body, shown = _show(store, run_id, capsys)
    assert body["spend_cap"] is None and "no cap" in shown
    # run() stored the run's own cap, none, and a priced tool is held to it.
    tool = durable_tool(lambda: "found", store=store, run_id=run_id, name="lookup", cost=0.2)
    with pytest.raises(BudgetExceeded, match="has no spend cap"):
        tool()


@pytest.mark.parametrize("cap", [0.5, None])
def test_a_wrapped_run_shows_the_same_steps_and_cap_in_the_report_and_the_cli(
    tmp_path: Path, backend: str, cap: float | None, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "wrapped")
    model = FakeLLM({"plan": "a plan"}, call_cost=0.01)
    # wrap() requires a cap; wrap_model(spend_cap=None) is the way to give none.
    made = wrap_model if cap is None else wrap
    _complete(made(model, spend_cap=cap, store=store, run_id=run_id), "plan")

    report = run_report(store, run_id)
    body, shown = _show(store, run_id, capsys)
    assert [(s["name"], s["kind"], s.get("status")) for s in report["steps"]] == [
        ("plan", "model", "done")
    ]
    # ``keel runs show`` lists the report's own steps (``run_view``).
    assert body["steps"] == report["steps"]
    assert report["spend"]["spend_cap"] == body["spend_cap"] == run_status(store, run_id).spend_cap
    assert body["spend_cap"] == cap
    page = render_report(report)
    assert "No step has run." not in page
    words = "no cap" if cap is None else "$0.50 cap"
    assert f"Spend: ${0.01 if cap else 0:.2f} settled, $0.00 reserved, {words}." in page
    cli_words = "no cap" if cap is None else "cap $0.50"
    assert f"settled {'$0.01' if cap else '$0.00'} {cli_words}" in shown
    assert runs_main(["list", "--store", store]) == 0
    listed = capsys.readouterr().out.splitlines()
    (line,) = [line for line in listed if line.startswith(run_id)]
    assert line.endswith(cli_words + "  last under a minute ago")


@pytest.mark.parametrize(
    ("caps", "held"),
    [
        # A later wrapper with a larger cap does not raise it again.
        pytest.param([(0.5, None), (0.25, None), (0.9, None)], 0.25, id="larger-first"),
        pytest.param([(0.25, None), (0.5, None), (0.9, None)], 0.25, id="smaller-first"),
        # The policy's run cap is the smaller, so it is the one each call is checked against.
        pytest.param([(1.0, 0.02)], 0.02, id="under-a-policy"),
    ],
)
def test_a_wrapped_run_shows_the_cap_its_calls_were_held_to(
    tmp_path: Path, backend: str, caps: list, held: float, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "held")
    # A ledger opened under a policy does not create the catalog.
    Store(store, policy=None).close()
    model = FakeLLM({"plan": "a plan", "draft": "a draft", "edit": "an edit"}, call_cost=0.01)
    steps = ["plan", "draft", "edit"][: len(caps)]
    for step, (cap, policy_cap) in zip(steps, caps, strict=True):
        policy = None if policy_cap is None else Policy(spend_cap=policy_cap)
        _complete(wrap(model, spend_cap=cap, store=store, run_id=run_id, policy=policy), step)
    assert run_status(store, run_id).spend_cap == held
    report = run_report(store, run_id)
    assert report["spend"]["spend_cap"] == held
    assert _show(store, run_id, capsys)[0]["spend_cap"] == held
    assert [step["name"] for step in report["steps"]] == steps


def test_a_cap_layer_reused_for_a_second_run_stores_its_cap_for_that_run_too(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "store.sqlite")
    model = FakeLLM({"plan": "a plan"}, call_cost=0.01)
    layer = middleware.cap(0.4)
    _complete(wrap_model(model, middleware=[layer], store=store, run_id="a"), "plan")
    _complete(wrap_model(model, middleware=[layer], store=store, run_id="b"), "plan")
    assert run_status(store, "a").spend_cap == run_status(store, "b").spend_cap == 0.4


@pytest.mark.parametrize("cap", [0.3, None])
def test_a_run_keeps_its_own_cap_and_its_wrapper_stores_none(
    tmp_path: Path, cap: float | None, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "store.sqlite")
    model = FakeLLM({"plan": "a plan"}, call_cost=0.01)
    assert _note(store, "r", model, spend_cap=cap).status == "done"
    with open_readonly(store) as reader:
        keys = [row["key"] for row in reader.fetchall("SELECT key FROM idempotency")]
    assert "r:wrapped_cap" not in keys
    body, shown = _show(store, "r", capsys)
    assert run_report(store, "r")["spend"]["spend_cap"] == body["spend_cap"] == cap
    assert ("no cap" if cap is None else "cap $0.30") in shown
    # A step may not be named after the wrapped cap mark.
    with pytest.raises(ValueError, match="wrapped_cap"):
        _note(store, "r2", FakeLLM({"wrapped_cap": "a plan"}), steps=("wrapped_cap",))


def test_replaying_a_wrapped_run_stores_no_cap_it_never_ran_under(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "replayed")
    model = FakeLLM({"plan": "a plan"}, call_cost=0.01)
    _complete(wrap(model, spend_cap=0.5, store=store, run_id=run_id), "plan")
    # An earlier build stored no cap for a wrapped run.
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute("DELETE FROM idempotency WHERE key = ?", (f"{run_id}:wrapped_cap",))
    # The call is served from the charged step, so nothing is charged under the new cap.
    _complete(wrap(model, spend_cap=9.0, store=store, run_id=run_id), "plan")
    assert run_status(store, run_id).spend_cap is None


# --- a wrapped loop as a task function ----------------------------------------------------------


def _triage(call) -> str:
    """A wrapped loop as a task function: it returns the loop's own answer."""

    ticket = call.input["ticket"]
    client = FakeMessages([ScriptedTurn(content=f"refund {ticket}")])
    with wrap_messages(
        client, store=call.store, run_id=call.run_id, spend_cap=1.0, task="triage"
    ) as wrapped:
        wait_for_approval("review")
        reply = wrapped.messages.create(
            model="claude-haiku-5-5", max_tokens=50, messages=[{"role": "user", "content": ticket}]
        )
    return reply.content[0].text


# ``keel runs start --app`` imports this table by its module path.
TASKS = {"triage": _triage}


def test_a_task_that_returns_its_answer_is_stored_input_and_all_and_printed_by_the_cli(
    store: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = start_run(TASKS, "triage", "t1", store=store, input={"ticket": "T-1"})
    assert first.status == "waiting"
    stored = recorded_task(store, "t1")
    assert stored is not None
    assert (stored["name"], stored["input"]) == ("triage", {"ticket": "T-1"})
    approve(store, "t1", "review", by="sam", request=request_of(store, "t1", "review"))
    # ``tick`` has no input to give: the function gets the stored one back.
    ticked = tick(TASKS, store)
    assert [(t.run_id, t.task, t.outcome) for t in ticked] == [("t1", "triage", "done")]
    again = start_run(TASKS, "triage", "t1", store=store)
    assert (again.status, again.outputs) == ("done", {"result": "refund T-1"})
    with pytest.raises(InputMismatch):
        start_run(TASKS, "triage", "t1", store=store, input={"ticket": "T-2"})
    # Input given to the wrapper is stored for a run started from your code too.
    client = FakeMessages([ScriptedTurn(content="ok")])
    with wrap_messages(
        client, store=store, run_id="own", spend_cap=1.0, task="triage", input={"ticket": "T-3"}
    ):
        pass
    stored = recorded_task(store, "own")
    assert stored is not None and stored["input"] == {"ticket": "T-3"}

    # ``keel runs start`` prints a result for a task that returns text.
    (tmp_path / "loop_tasks.py").write_text(
        "from tests.loop.test_wrapped_loop import TASKS\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    base = ["--store", store, "--app", "loop_tasks:TASKS"]

    code = runs_main(["start", "triage", "t2", *base, "--input", '{"ticket": "T-9"}'])
    assert capsys.readouterr().out.startswith("t2 waiting") and code == 0
    approved = ["approve", "t2", "review", "--store", store, "--by", "sam", *_asked(store, "t2")]
    assert runs_main(approved) == 0
    assert "keel runs tick" in capsys.readouterr().out
    assert runs_main(["tick", *base]) == 0
    assert "t2" in capsys.readouterr().out
    assert runs_main(["start", "triage", "t2", *base, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outputs"] == {"result": "refund T-9"}


def _waiting_on_review(store: str, run_id: str) -> None:
    with pytest.raises(RunSuspended):
        with wrap_messages(FakeMessages([]), store=store, run_id=run_id, spend_cap=1.0):
            wait_for_approval("review")


def test_approve_and_deny_say_what_happens_to_a_run_with_no_task(
    store: str, capsys: pytest.CaptureFixture[str]
) -> None:
    def decide(verb: str, run_id: str, step: str = "review") -> str:
        argv = [verb, run_id, step, "--store", store, "--by", "sam", *_asked(store, run_id)]
        assert runs_main(argv) == 0
        return capsys.readouterr().out

    _waiting_on_review(store, "n0")
    said = decide("approve", "n0")
    assert "start it again from your code" in said
    assert "`keel runs tick` cannot start it" in said

    _waiting_on_review(store, "n1")
    said = decide("deny", "n1")
    assert "is ready and continues" not in said
    assert "The run stops as denied the next time it is started" in said
    assert "the call that asked for this approval raises ApprovalDenied" in said
    assert "`keel runs tick` cannot start it" in said

    app = App(
        name="ask",
        goal="Ask",
        steps=(Step("ok", approval=True), Step("draft")),
        model=lambda step: "ok",
        store=store,
    )
    assert app.run("a1").status == "waiting"
    said = decide("deny", "a1", "ok")
    assert "is ready and continues" not in said
    assert "The run stops as denied the next time it is started" in said
    assert "keel runs tick --app MODULE:ATTR" in said
    assert app.run("a1").status == "denied"


_DIES = """
import os, sys
sys.path.insert(0, {root!r})
from keel import durable_tool, wrap_messages
from keel.llm.fake import FakeMessages

def write():
    os._exit(9)

with wrap_messages(FakeMessages([]), store=sys.argv[1], run_id="k1", spend_cap=1.0):
    durable_tool(write, system="crm")()
"""


def test_wrap_openai_takes_lease_seconds_as_wrap_messages_does(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    messages = wrap_messages(FakeMessages([]), store=store, run_id="m", spend_cap=1.0)
    assert messages._tool_lease_seconds == 30.0
    messages.close()
    for wrapper, run_id in ((wrap_messages, "m5"), (wrap_openai, "o5")):
        fake = FakeMessages([]) if wrapper is wrap_messages else FakeOpenAI()
        with wrapper(fake, store=store, run_id=run_id, spend_cap=1.0, lease_seconds=5) as held:
            assert held._tool_lease_seconds == 5.0
    with wrap_openai(FakeOpenAI(), store=store, run_id="o", spend_cap=1.0) as plain:
        assert plain._tool_lease_seconds == 30.0


def test_a_killed_wrapped_run_reads_interrupted_once_its_lease_is_out(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    root = str(Path(__file__).resolve().parents[2])
    child = tmp_path / "child.py"
    child.write_text(textwrap.dedent(_DIES).format(root=os.path.join(root, "src")))
    died = subprocess.run(
        [sys.executable, str(child), store], capture_output=True, text=True, timeout=60
    )
    assert died.returncode == 9, died.stderr
    assert run_status(store, "k1").status == "running"

    def again() -> object:
        with wrap_messages(FakeMessages([]), store=store, run_id="k1", spend_cap=1.0):
            return durable_tool(lambda: {"ok": True}, name="write", system="crm")()

    # A start inside the dead worker's lease is refused and leaves the run as it was.
    with pytest.raises(LeaseHeld):
        again()
    assert run_status(store, "k1").status == "running"
    with fake_clock() as clock:
        clock.advance(seconds=31)
        status = run_status(store, "k1")
        assert (status.status, status.ready) == ("interrupted", True)
        assert again() == {"ok": True}
    assert run_status(store, "k1").status == "done"


def test_serve_without_a_task_table_serves_the_dashboard_and_the_decisions(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "s.sqlite")
    _waiting_on_review(store, "d1")
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "keel", "serve", "--store", store, "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_serve_env(),
        cwd=tmp_path,
    )
    try:
        assert _wait_ready(proc)
        base = f"http://127.0.0.1:{port}"
        status, page = _call(f"{base}/")
        assert status == 200 and b"<html" in page.lower()
        status, raw = _call(f"{base}/runs/d1")
        assert status == 200 and json.loads(raw)["status"] == "waiting"
        asked = json.loads(raw)["waiting_on"]["request"]
        decision = {"step": "review", "by": "sam", "request": asked}
        status, raw = _call(f"{base}/runs/d1/approve", json.dumps(decision).encode())
        assert status == 200, raw
        status, body = _post(base, {"task": "triage", "run_id": "d2"})
        assert (status, body["error"]) == (404, "unknown task")
        assert "no task table" in body["detail"]
    finally:
        _stop_proc(proc)
        clear_drain()


def _refund(call: Any) -> str:
    client = FakeMessages([ScriptedTurn(content="refund 900")])
    pay = durable_tool(lambda amount: {"paid": amount}, system="bank", approval="refund")
    with wrap_messages(
        client, store=call.store, run_id=call.run_id, spend_cap=1.0, task="refund"
    ) as wrapped:
        wrapped.messages.create(
            model="claude-haiku-5-5",
            max_tokens=50,
            messages=[{"role": "user", "content": "refund"}],
        )
        pay(900)
    return "refunded"


REFUND_TASKS = {"refund": _refund}


def test_start_run_and_post_runs_fill_waiting_on_and_charged_usd(store: str) -> None:
    result = start_run(REFUND_TASKS, "refund", "w1", store=store)
    assert result.status == "waiting"
    assert result.waiting_on is not None and result.waiting_on.kind == "approval"
    assert result.waiting_on.step.startswith("refund.")
    assert isinstance(result.waiting_on.request, str) and len(result.waiting_on.request) == 12
    assert result.charged_usd > 0
    # ``keel traces`` lists each model call once, as its turn's try, not as an ``attempt n``.
    with Store(store, migrate="off") as db:
        rendered = TraceLog(db).render("w1")
        spans = TraceLog(db).spans("w1")
    assert any(span.name == "attempt 1" for span in spans)
    assert "attempt 1" not in rendered
    assert rendered.startswith("step 0 (model claude-haiku-5-5)\n  try 1 (first): done")

    approve(store, "w1", "refund", by="sam", request=result.waiting_on.request)
    done = start_run(REFUND_TASKS, "refund", "w1", store=store)
    assert done.status == "done" and done.waiting_on is None and done.charged_usd > 0

    service = Service(store, tasks=REFUND_TASKS)
    _host, port = service.start()
    try:
        body = json.dumps({"task": "refund", "run_id": "w2", "input": {}}).encode()
        _status, raw, _ = _exchange(f"http://127.0.0.1:{port}/runs", body, timeout=30)
    finally:
        service.stop()
    said = json.loads(raw)
    assert (said["status"], said["waiting_on"]["kind"]) == ("waiting", "approval")
    assert len(said["waiting_on"]["request"]) == 12 and said["charged_usd"] > 0


# --- the provider SDKs' own objects -------------------------------------------------------------


TOOL_TURNS = [
    ScriptedTurn(content="looking", tool_calls=(ToolCall("tu_1", "look", '{"q": "x"}'),)),
    ScriptedTurn(content="done"),
]


def _sdk(name: str, reply, key: str, is_async: bool) -> Any:
    """A ``name`` SDK client on a mock transport whose answer to a request body is ``reply``."""

    sdk = pytest.importorskip(name)
    base = __import__(f"{name}._base_client", fromlist=["_"])
    # The httpx module the SDK was built on: ``httpx2`` in newer releases, else ``httpx``.
    hx = getattr(base, "httpx2", None) or __import__("httpx")
    transport = hx.MockTransport(lambda request: hx.Response(200, json=reply(request)))
    made = {"anthropic": ("Anthropic", "AsyncAnthropic"), "openai": ("OpenAI", "AsyncOpenAI")}
    client = getattr(sdk, made[name][is_async])
    http = (hx.AsyncClient if is_async else hx.Client)(transport=transport)
    return client(api_key=key, http_client=http)


def _anthropic_client(
    seen: list[dict[str, Any]],
    *,
    is_async: bool = False,
    tool_call: bool = True,
    text: str = "done",
    key: str = "sk-ant-test-000000000000",
) -> Any:
    """An Anthropic SDK client: a tool call if asked, then ``text``."""

    def reply(request: Any) -> dict[str, Any]:
        body = json.loads(request.content)
        seen.append(body)
        turns = sum(1 for message in body["messages"] if message["role"] == "assistant")
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        stop = "end_turn"
        if turns == 0 and tool_call:
            content = [
                {"type": "text", "text": "looking"},
                {"type": "tool_use", "id": "tu_1", "name": "look", "input": {"q": "x"}},
            ]
            stop = "tool_use"
        return {
            "id": f"msg_{turns}",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": content,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

    return _sdk("anthropic", reply, key, is_async)


def _anthropic_loop(client: Any) -> list[Any]:
    """The docs' loop: the response's own content goes back into the transcript."""

    messages: list[dict[str, Any]] = list(_HI)
    replies = []
    while True:
        response = client.messages.create(
            model="claude-opus-5-5", max_tokens=100, messages=messages
        )
        replies.append(response)
        if response.stop_reason != "tool_use":
            return replies
        messages.append({"role": "assistant", "content": response.content})
        result = {"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}
        messages.append({"role": "user", "content": [result]})


def _twice_async(wrapper, client: Any, store: Path, call) -> tuple[Any, Any]:
    """Two starts of one async wrapped call on run ``a1``: the live answer, then the replay."""

    async def one() -> Any:
        wrapped = wrapper(client, store=store, spend_cap=1.0, run_id="a1")
        try:
            return await call(wrapped)
        finally:
            wrapped.close()

    return asyncio.run(one()), asyncio.run(one())


def test_anthropic_loop_gets_the_sdk_message_live_and_on_replay_and_stores_no_key(
    tmp_path: Path,
) -> None:
    anthropic = pytest.importorskip("anthropic")
    store = tmp_path / "s.sqlite"
    seen: list[dict[str, Any]] = []
    with wrap_messages(_anthropic_client(seen), store=store, spend_cap=1.0, run_id="r1") as client:
        live = _anthropic_loop(client)
    assert len(seen) == 2
    assert all(isinstance(reply, anthropic.types.Message) for reply in live)
    # The model asked for, not the wrapper's default.
    assert live[0].model == "claude-opus-5-5"
    assert live[0].model_dump()["content"][1]["input"] == {"q": "x"}
    assert live[1].content[0].text == "done"

    # A new process: the store is reopened, and nothing is sent again.
    again: list[dict[str, Any]] = []
    with wrap_messages(_anthropic_client(again), store=store, spend_cap=1.0, run_id="r1") as client:
        replayed = _anthropic_loop(client)
        assert again == []
        assert replayed == live
        assert all(isinstance(reply, anthropic.types.Message) for reply in replayed)
        assert replayed[0].usage.input_tokens == 10
    # A start whose first request is another one is refused, and nothing is sent.
    with wrap_messages(_anthropic_client(again), store=store, spend_cap=1.0, run_id="r1") as client:
        with pytest.raises(StepMismatch):
            client.messages.create(
                model="claude-opus-5-5",
                max_tokens=100,
                messages=[{"role": "user", "content": "something else"}],
            )
    assert again == []

    # The async client gets the SDK's message too.
    first, second = _twice_async(
        wrap_async_messages,
        _anthropic_client(again, is_async=True),
        store,
        lambda c: c.messages.create(model="claude-haiku-5-5", max_tokens=100, messages=_HI),
    )
    assert len(again) == 1
    assert isinstance(first, anthropic.types.Message) and second == first

    # The stored SDK body is scrubbed like the reply's text: the client's key is not kept.
    key = "sk-ant-secret-0123456789abcdef"
    sdk = _anthropic_client([], tool_call=False, text=f"your key is {key}", key=key)
    store = tmp_path / "secret.sqlite"
    with wrap_messages(sdk, store=store, spend_cap=1.0, run_id="r") as client:
        live = client.messages.create(
            model="claude-haiku-5-5", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
    assert key not in live.content[0].text
    assert key.encode() not in store.read_bytes()


def _chat_body(body: dict[str, Any]) -> dict[str, Any]:
    turns = sum(1 for message in body["messages"] if message["role"] == "assistant")
    if turns == 0:
        call = {"name": "look", "arguments": '{"q": "x"}'}
        tool_calls = [{"id": "call_1", "type": "function", "function": call}]
        message: dict[str, Any] = {"role": "assistant", "content": None, "tool_calls": tool_calls}
        finish = "tool_calls"
    else:
        message, finish = {"role": "assistant", "content": "done"}, "stop"
    return {
        "id": f"chatcmpl-{turns}",
        "object": "chat.completion",
        "created": 1,
        "model": body["model"],
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _responses_body(body: dict[str, Any]) -> dict[str, Any]:
    first = not body.get("previous_response_id")
    if first:
        call = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "look"}
        output = [call | {"arguments": '{"q": "x"}', "status": "completed"}]
    else:
        text = {"type": "output_text", "text": "done", "annotations": []}
        message = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed"}
        output = [message | {"content": [text]}]
    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    usage |= {
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    return {
        "id": "resp_0" if first else "resp_1",
        "object": "response",
        "created_at": 1,
        "model": body["model"],
        "status": "completed",
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": usage,
    }


def _openai_sdk(seen: list[dict[str, Any]], *, is_async: bool = False) -> Any:
    def reply(request: Any) -> dict[str, Any]:
        body = json.loads(request.content)
        seen.append(body)
        responses = request.url.path.endswith("/responses")
        return _responses_body(body) if responses else _chat_body(body)

    return _sdk("openai", reply, "sk-test-000000000000", is_async)


def _chat_loop(client: Any) -> list[Any]:
    messages: list[Any] = list(_HI)
    replies = []
    while True:
        response = client.chat.completions.create(model="gpt-5.4-mini", messages=messages)
        replies.append(response)
        message = response.choices[0].message
        if not message.tool_calls:
            return replies
        # The SDK's own message object goes back into the transcript, as the SDK allows.
        messages.append(message)
        messages.append({"role": "tool", "tool_call_id": "call_1", "content": "ok"})


def _as_an_older_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dump SDK objects as a release did before it added optional fields to its blocks."""

    import keel.wrappers.byo as byo

    added = {"citations", "caller", "toolset_name"}
    real = byo._json_of

    def older(body: Any) -> Any:
        if isinstance(body, dict):
            return {
                key: older(item)
                for key, item in body.items()
                if not (key in added and item is None)
            }
        return [older(item) for item in body] if isinstance(body, list) else body

    monkeypatch.setattr(byo, "_json_of", lambda dump: older(real(dump)))


def test_a_run_stored_under_one_sdk_version_replays_under_one_that_added_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    anthropic = pytest.importorskip("anthropic")
    block = anthropic.types.TextBlock.construct(type="text", text="hi")
    if "citations" not in block.model_dump(mode="json"):
        pytest.skip("this anthropic SDK has no optional field to leave out")
    store, seen = tmp_path / "s.sqlite", []
    with monkeypatch.context() as patched:
        _as_an_older_sdk(patched)
        with wrap_messages(_anthropic_client(seen), store=store, spend_cap=1, run_id="r1") as c:
            live = _anthropic_loop(c)
    assert len(seen) == 2
    # The SDK was upgraded: the same blocks now dump three more fields, all None.
    for _ in range(2):
        with wrap_messages(_anthropic_client(seen), store=store, spend_cap=1, run_id="r1") as c:
            replayed = _anthropic_loop(c)
        assert len(seen) == 2
        assert [reply.content[0].text for reply in replayed] == ["looking", "done"]
        assert replayed[1] == live[1]


def test_a_run_keel_0_1_stored_with_sdk_objects_in_its_transcript_still_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("anthropic")
    import keel.wrappers.byo as byo
    import keel.wrappers.messages as messages_module

    def as_0_1(kwargs: Any, sent: Any, model: str, *, ignored: Any) -> dict[str, Any]:
        # Keel 0.1 hashed each SDK object's JSON with its None fields in it.
        return {"request_hash": byo.hash_call(kwargs, model, ignored=ignored, nulls=True)}

    store, seen = tmp_path / "s.sqlite", []
    with monkeypatch.context() as patched:
        patched.setattr(messages_module, "request_fields", as_0_1)
        with wrap_messages(_anthropic_client(seen), store=store, spend_cap=1, run_id="r1") as c:
            live = _anthropic_loop(c)
    assert len(seen) == 2
    with wrap_messages(_anthropic_client(seen), store=store, spend_cap=1, run_id="r1") as c:
        assert _anthropic_loop(c) == live
    assert len(seen) == 2
    # Another request at a stored turn is still refused, and nothing is sent.
    with wrap_messages(_anthropic_client(seen), store=store, spend_cap=1, run_id="r1") as c:
        with pytest.raises(StepMismatch):
            c.messages.create(
                model="claude-opus-5-5",
                max_tokens=100,
                messages=[{"role": "user", "content": "bye"}],
            )
    assert len(seen) == 2


def test_a_second_turn_keel_0_1_stored_at_the_same_place_still_replays(
    store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    anthropic = pytest.importorskip("anthropic")
    import keel.wrappers.byo as byo
    import keel.wrappers.messages as messages_module

    def as_0_1(kwargs: Any, sent: Any, model: str, *, ignored: Any) -> dict[str, Any]:
        return {"request_hash": byo.hash_call(kwargs, model, ignored=ignored, nulls=True)}

    def start(*asks: str) -> int:
        client = FakeMessages([ScriptedTurn(content="done")])
        with wrap_messages(client, store=store, spend_cap=1.0, run_id="r") as guarded:
            for ask in asks:
                block = anthropic.types.TextBlock(type="text", text=ask)
                _create("messages", guarded, [{"role": "user", "content": [block]}])
        return len(client.calls)

    with monkeypatch.context() as patched:
        patched.setattr(messages_module, "request_fields", as_0_1)
        assert start("page", "title") == 2
    names = [name for name, _kind, _status in _steps(store, "r")]
    assert start("page", "title") == 0
    assert start("title", "page") == 0
    assert [name for name, _kind, _status in _steps(store, "r")] == names


def test_openai_chat_loop_gets_the_sdk_objects_live_and_on_replay(tmp_path: Path) -> None:
    pytest.importorskip("openai")
    from openai.types.chat import ChatCompletion

    store = tmp_path / "s.sqlite"
    seen: list[dict[str, Any]] = []
    with wrap_openai(_openai_sdk(seen), store=store, spend_cap=1.0, run_id="r1") as client:
        live = _chat_loop(client)
    assert len(seen) == 2
    assert all(isinstance(reply, ChatCompletion) for reply in live)
    assert live[0].model == "gpt-5.4-mini"
    assert live[0].model_dump()["choices"][0]["message"]["tool_calls"][0]["id"] == "call_1"

    again: list[dict[str, Any]] = []
    with wrap_openai(_openai_sdk(again), store=store, spend_cap=1.0, run_id="r1") as client:
        replayed = _chat_loop(client)
    assert again == []
    assert replayed == live
    assert all(isinstance(reply, ChatCompletion) for reply in replayed)

    # The async client gets the SDK's objects too.
    first, second = _twice_async(
        wrap_async_openai,
        _openai_sdk(again, is_async=True),
        store,
        lambda c: c.chat.completions.create(model="gpt-5-mini", messages=_HI),
    )
    assert len(again) == 1
    assert isinstance(first, ChatCompletion) and second == first


def test_openai_responses_gets_the_sdk_objects_live_and_on_replay(tmp_path: Path) -> None:
    pytest.importorskip("openai")
    from openai.types.responses import Response

    store = tmp_path / "s.sqlite"

    def loop(client: Any) -> list[Any]:
        first = client.responses.create(model="gpt-5-mini", input="hi")
        second = client.responses.create(
            model="gpt-5-mini",
            previous_response_id=first.id,
            input=[{"type": "function_call_output", "call_id": "call_1", "output": "ok"}],
        )
        return [first, second]

    seen: list[dict[str, Any]] = []
    with wrap_openai(_openai_sdk(seen), store=store, spend_cap=1.0, run_id="r1") as client:
        live = loop(client)
    assert len(seen) == 2
    assert all(isinstance(reply, Response) for reply in live)
    assert live[1].output_text == "done"

    again: list[dict[str, Any]] = []
    with wrap_openai(_openai_sdk(again), store=store, spend_cap=1.0, run_id="r1") as client:
        replayed = loop(client)
    assert again == []
    assert [reply.model_dump() for reply in replayed] == [reply.model_dump() for reply in live]
    assert all(isinstance(reply, Response) for reply in replayed)


def test_a_fake_keeps_the_plain_shape_and_names_the_model_asked_for(tmp_path: Path) -> None:
    store = tmp_path / "s.sqlite"
    asked = [{"role": "user", "content": "x"}]
    for _ in range(2):
        fake = FakeMessages([ScriptedTurn(content="hi")])
        with wrap_messages(fake, store=store, spend_cap=1.0, run_id="r") as client:
            reply = client.messages.create(model="claude-opus-5-5", max_tokens=10, messages=asked)
        assert (reply.model, reply.content[0].text) == ("claude-opus-5-5", "hi")
        plain = PlainFakeOpenAI([ScriptedTurn(content="hi")])
        with wrap_openai(plain, store=store, spend_cap=1.0, run_id="o") as client:
            chat = client.chat.completions.create(model="gpt-5.4-nano", messages=asked)
        assert (chat.model, chat.choices[0].message.content) == ("gpt-5.4-nano", "hi")

    class Counting(FakeMessages):
        def count_tokens(self, **kwargs: Any) -> int:
            return 7

    # count_tokens goes to the client.
    with wrap_messages(Counting([]), store=store, spend_cap=1.0, run_id="c") as client:
        assert client.messages.count_tokens(messages=[]) == 7
        assert not hasattr(client, "beta")


def test_a_fake_answers_a_request_that_does_not_extend_the_last_in_call_order() -> None:
    """A helper call with its own conversation, or a trimmed history, holds no more assistant
    messages than an earlier request did. It gets the next scripted turn, not that one's."""

    def user(text: str) -> dict[str, str]:
        return {"role": "user", "content": text}

    def said(text: str) -> dict[str, str]:
        return {"role": "assistant", "content": text}

    turns = [ScriptedTurn(content=f"t{n}") for n in range(5)]
    asks = [
        [user("triage")],  # the first request: by its assistant count
        [user("triage")],  # the same request again, a retry: the same turn
        [user("summarise")],  # a helper call with a fresh conversation: the next turn
        [user("triage"), said("t0"), user("more")],  # back to the first conversation
        [user("more"), said("t2"), user("last")],  # a trimmed history
    ]
    openai = PlainFakeOpenAI(turns)
    chats = [openai.chat.completions.create(messages=ask) for ask in asks]
    assert [chat.choices[0].message.content for chat in chats] == ["t0", "t0", "t1", "t2", "t3"]
    anthropic = FakeMessages(turns)
    replies = [anthropic.messages.create(messages=ask) for ask in asks]
    assert [reply.content[0].text for reply in replies] == ["t0", "t0", "t1", "t2", "t3"]
    # A new process starts where its first live request says: the stored turns were replayed.
    resumed = FakeMessages(turns).messages.create(messages=[user("a"), said("t0"), user("b")])
    assert resumed.content[0].text == "t1"
    # Two runs with their own conversations share a fake whose script one run uses up.
    shared = FakeMessages(turns[:2])
    for prompt in ("one", "two"):
        first = shared.messages.create(messages=[user(prompt)])
        second = shared.messages.create(messages=[user(prompt), said("t0"), user("go on")])
        assert (first.content[0].text, second.content[0].text) == ("t0", "t1")


@pytest.mark.parametrize("kind", ["messages", "openai"])
def test_a_new_fake_with_the_same_script_goes_on_after_the_replayed_turns(
    tmp_path: Path, kind: str
) -> None:
    """A loop that trims its history is started again in a new process: a new fake, the same
    script. The stored turns are replayed, and the first live request, which holds only the
    last two replies, gets the turn after them, not the turn its two replies count to."""

    store = tmp_path / "s.sqlite"
    script = [
        ScriptedTurn(tool_calls=(ToolCall(f"c{n}", "search", json.dumps({"q": f"q{n}"})),))
        for n in range(6)
    ] + [ScriptedTurn(content="done")]
    ran: list[str] = []

    def search(q: str) -> str:
        ran.append(q)
        return "found"

    tool = durable_tool(search, system="search", access="read")

    def ask(client: Any, messages: list[Any]) -> tuple[Any, str | None, str | None]:
        """The reply to keep in the history, the query it asks for, and its text."""

        if kind == "openai":
            message = client.chat.completions.create(model="gpt-5-mini", messages=messages)
            message = message.choices[0].message
            calls = message.tool_calls or []
            query = json.loads(calls[0].function.arguments)["q"] if calls else None
            return message.model_dump(exclude_none=True), query, message.content
        reply = client.messages.create(model="claude-haiku-5-5", max_tokens=64, messages=messages)
        uses = [block for block in reply.content if block.type == "tool_use"]
        text = "".join(block.text for block in reply.content if block.type == "text")
        kept = {"role": "assistant", "content": [block.model_dump() for block in reply.content]}
        return kept, (uses[0].input["q"] if uses else None), text

    def start(die_at: int | None = None) -> tuple[str | None, int]:
        fake: Any = PlainFakeOpenAI(script) if kind == "openai" else FakeMessages(script)
        wrapper = wrap_openai if kind == "openai" else wrap_messages
        with wrapper(fake, store=store, spend_cap=1.0, run_id="trim") as client:
            first = {"role": "user", "content": "go"}
            history: list[Any] = []
            for turn in range(8):
                if turn == die_at:
                    raise _Died
                kept, query, text = ask(client, [first, *history[-4:]])
                if query is None:
                    return text, len(fake.calls)
                history += [kept, {"role": "user", "content": f"result: {tool(q=query)}"}]
        return None, len(fake.calls)

    with pytest.raises(_Died):
        start(die_at=4)
    assert ran == ["q0", "q1", "q2", "q3"]
    # Three live turns: the two searches the first start never made, and the answer.
    assert start() == ("done", 3)
    assert ran == ["q0", "q1", "q2", "q3", "q4", "q5"]
    assert start() == ("done", 0)
    assert run_status(store, "trim").status == "done"


@pytest.mark.parametrize("kind", ["messages", "openai"])
def test_a_new_fake_answers_a_second_conversation_after_a_replayed_first_one(
    tmp_path: Path, kind: str
) -> None:
    """Triage, then a summary with a conversation of its own. The process dies between the
    two; the next one replays the triage and asks a new fake for the summary only."""

    store = tmp_path / "s.sqlite"
    script = [ScriptedTurn(content="TRIAGE"), ScriptedTurn(content="SUMMARY")]

    def text(client: Any, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        if kind == "openai":
            reply = client.chat.completions.create(model="gpt-5-mini", messages=messages)
            return str(reply.choices[0].message.content)
        reply = client.messages.create(model="claude-haiku-5-5", max_tokens=64, messages=messages)
        return str(reply.content[0].text)

    def start(died: bool = False) -> tuple[list[str], int]:
        fake: Any = PlainFakeOpenAI(script) if kind == "openai" else FakeMessages(script)
        wrapper = wrap_openai if kind == "openai" else wrap_messages
        with wrapper(fake, store=store, spend_cap=1.0, run_id="two") as client:
            said = [text(client, "triage the page")]
            if died:
                raise _Died
            said.append(text(client, "summarise it"))
        return said, len(fake.calls)

    with pytest.raises(_Died):
        start(died=True)
    assert start() == (["TRIAGE", "SUMMARY"], 1)
    assert start() == (["TRIAGE", "SUMMARY"], 0)


def test_a_fakes_reply_dumps_as_the_sdk_objects_do_live_and_replayed(tmp_path: Path) -> None:
    """``messages.append(message.model_dump(exclude_none=True))`` is a common OpenAI loop line.
    It reads the same against the fake as against the real client."""

    store = tmp_path / "s.sqlite"
    asked = [{"role": "user", "content": "x"}]
    call = {
        "id": "tu_1",
        "type": "function",
        "function": {"name": "look", "arguments": '{"q": "x"}'},
    }
    for calls in (1, 0):
        fake = PlainFakeOpenAI(TOOL_TURNS)
        with wrap_openai(fake, store=store, spend_cap=1.0, run_id="o") as client:
            chat = client.chat.completions.create(model="gpt-5-mini", messages=asked)
        message = chat.choices[0].message
        assert message.model_dump(exclude_none=True) == {
            "role": "assistant",
            "content": "looking",
            "tool_calls": [call],
        }
        assert json.loads(message.model_dump_json()) == message.model_dump() == message.to_dict()
        assert json.loads(chat.to_json())["choices"][0]["finish_reason"] == "tool_calls"
        assert chat.model_dump(include={"model"}) == {"model": "gpt-5-mini"}
        assert chat.usage.total_tokens == chat.usage.prompt_tokens + chat.usage.completion_tokens
        assert len(fake.calls) == calls

        anthropic = FakeMessages(TOOL_TURNS)
        with wrap_messages(anthropic, store=store, spend_cap=1.0, run_id="a") as client:
            reply = client.messages.create(model="claude-haiku-5-5", max_tokens=10, messages=asked)
        assert reply.role == "assistant"
        assert reply.model_dump()["content"] == [
            {"type": "text", "text": "looking"},
            {"type": "tool_use", "id": "tu_1", "name": "look", "input": {"q": "x"}},
        ]
        assert len(anthropic.calls) == calls
    # The fakes answer in the same shape with no wrapper around them.
    bare = PlainFakeOpenAI(TOOL_TURNS).chat.completions.create(messages=asked)
    assert bare.choices[0].message.model_dump(exclude_none=True)["tool_calls"] == [call]
    said = FakeMessages(TOOL_TURNS).messages.create(messages=asked)
    assert said.to_dict()["stop_reason"] == "tool_use"


def test_a_fakes_reply_has_the_fields_a_tool_loop_reads_on_the_sdk_s(tmp_path: Path) -> None:
    """Field by field against ``openai.types.chat.ChatCompletion``, ``openai.types.responses
    .Response`` and ``anthropic.types.Message``: what a loop reads on one is on the fake's
    reply, bare and wrapped, and reads the same on a replay."""

    asked = [{"role": "user", "content": "find x"}]
    store = tmp_path / "s.sqlite"

    def chat(reply: Any) -> list[Any]:
        choice = reply.choices[0]
        message = choice.message
        assert reply.id.startswith("chatcmpl") and reply.object == "chat.completion"
        assert isinstance(reply.created, int) and reply.model == "gpt-5-mini"
        assert (choice.index, choice.finish_reason, choice.logprobs) == (0, "tool_calls", None)
        assert (message.role, message.refusal, message.function_call) == ("assistant", None, None)
        assert message.audio is None and message.annotations is None
        assert message.tool_calls[0].id == "tu_1" and message.tool_calls[0].type == "function"
        usage = reply.usage
        assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
        assert usage.prompt_tokens_details.cached_tokens == 0
        assert usage.completion_tokens_details.reasoning_tokens == 0
        assert reply.system_fingerprint is None and reply.service_tier is None
        # What goes back into the next request is unchanged by the fields read as ``None``.
        assert "refusal" not in message.model_dump() and "refusal" not in repr(message)
        return [reply.id, reply.model_dump()]

    def responses(reply: Any) -> list[Any]:
        assert reply.id.startswith("resp_") and reply.object == "response"
        assert reply.status == "completed" and reply.error is None
        assert reply.incomplete_details is None and reply.output_text == "looking"
        assert reply.output[0].type == "function_call" and reply.output[0].call_id == "tu_1"
        usage = reply.usage
        assert usage.total_tokens == usage.input_tokens + usage.output_tokens
        assert usage.input_tokens_details.cached_tokens == 0
        assert usage.output_tokens_details.reasoning_tokens == 0
        return [reply.id, reply.model_dump()]

    def message(reply: Any) -> list[Any]:
        assert reply.id.startswith("msg_") and reply.type == "message"
        assert (reply.role, reply.stop_reason, reply.stop_sequence) == (
            "assistant",
            "tool_use",
            None,
        )
        text, use = reply.content
        assert (text.type, text.text, text.citations) == ("text", "looking", None)
        assert (use.type, use.id, use.name, use.input) == ("tool_use", "tu_1", "look", {"q": "x"})
        usage = reply.usage
        assert usage.input_tokens > 0 and usage.output_tokens > 0
        assert (usage.cache_creation_input_tokens, usage.cache_read_input_tokens) == (0, 0)
        assert "citations" not in text.model_dump() and "citations" not in repr(text)
        return [reply.id, reply.model_dump()]

    # The bare fakes.
    chat(PlainFakeOpenAI(TOOL_TURNS).chat.completions.create(model="gpt-5-mini", messages=asked))
    responses(PlainFakeOpenAI(TOOL_TURNS).responses.create(model="gpt-5-mini", input="find x"))
    message(FakeMessages(TOOL_TURNS).messages.create(model="claude-haiku-5-5", messages=asked))
    # Wrapped: the live reply, then the replayed one, which is the same reply with the same id.
    seen: list[list[Any]] = []
    for _ in range(2):
        with wrap_openai(
            PlainFakeOpenAI(TOOL_TURNS), store=store, spend_cap=1.0, run_id="o"
        ) as client:
            made = [chat(client.chat.completions.create(model="gpt-5-mini", messages=asked))]
            made += [responses(client.responses.create(model="gpt-5-mini", input="find x"))]
        with wrap_messages(
            FakeMessages(TOOL_TURNS), store=store, spend_cap=1.0, run_id="a"
        ) as client:
            made += [
                message(
                    client.messages.create(model="claude-haiku-5-5", max_tokens=10, messages=asked)
                )
            ]
        seen.append(made)
    assert seen[0] == seen[1]
    # A name no SDK reply has is still an error, not a silent ``None``.
    with pytest.raises(AttributeError, match="no attribute 'refusals'"):
        _ = FakeMessages(TOOL_TURNS).messages.create(messages=asked).refusals


def test_the_fakes_import_from_keel_testing_and_a_used_up_script_says_what_to_do() -> None:
    import keel.testing as testing

    for name in ("FakeLLM", "FakeMessages", "FakeOpenAI", "ScriptedTurn", "ToolCall"):
        assert getattr(testing, name) is getattr(keel, name)
    assert testing.ScriptExhausted is keel.ScriptExhausted
    assert {"FakeClock", "fake_clock"} <= set(testing.__all__)
    for fake in (FakeMessages([]).messages, PlainFakeOpenAI([]).chat.completions):
        with pytest.raises(keel.ScriptExhausted, match=r"script has 0 turns.*add a ScriptedTurn"):
            fake.create(messages=[{"role": "user", "content": "x"}])


@pytest.mark.parametrize("stream", [True, 1])
def test_anthropic_stream_is_refused_before_anything_is_sent(tmp_path: Path, stream: Any) -> None:
    fake = FakeMessages(TOOL_TURNS)
    store = tmp_path / "s.sqlite"
    asked = {"model": "claude-haiku-5-5", "max_tokens": 10}
    with wrap_messages(fake, store=store, spend_cap=1.0, run_id="r") as client:
        with pytest.raises(NotImplementedError, match="does not stream") as refused:
            client.messages.create(
                **asked, messages=[{"role": "user", "content": "x"}], stream=stream
            )
        assert isinstance(refused.value, ValueError)
        with pytest.raises(NotImplementedError, match=r"messages\.stream\(\)"):
            client.messages.stream(**asked, messages=[])

    async def go() -> None:
        client = wrap_async_messages(fake, store=store, spend_cap=1.0, run_id="a")
        try:
            with pytest.raises(NotImplementedError, match="does not stream"):
                await client.messages.create(**asked, messages=[], stream=stream)
        finally:
            client.close()

    asyncio.run(go())
    assert fake.calls == []


def test_openai_stream_is_refused_before_anything_is_sent(tmp_path: Path) -> None:
    fake = PlainFakeOpenAI(TOOL_TURNS)
    with wrap_openai(fake, store=tmp_path / "s.sqlite", spend_cap=1.0, run_id="r") as client:
        for call in (client.chat.completions.create, client.responses.create):
            with pytest.raises(NotImplementedError, match="does not stream") as refused:
                call(model="gpt-5-mini", messages=[], stream=True)
            assert isinstance(refused.value, ValueError)
        with pytest.raises(NotImplementedError, match=r"chat\.completions\.stream\(\)"):
            client.chat.completions.stream(model="gpt-5-mini", messages=[])
        with pytest.raises(NotImplementedError, match=r"responses\.stream\(\)"):
            client.responses.stream(model="gpt-5-mini", input="x")
    assert fake.calls == []
    # The async client refuses without an await.
    awaitable = PlainFakeOpenAI(TOOL_TURNS, awaitable=True)
    client = wrap_async_openai(awaitable, store=tmp_path / "s.sqlite", spend_cap=1.0, run_id="a")
    try:
        for call in (client.chat.completions.create, client.responses.create):
            with pytest.raises(NotImplementedError, match="does not stream"):
                call(model="gpt-5-mini", messages=[], stream=True)
    finally:
        client.close()
    assert awaitable.calls == []


# --- the rest of the SDK client's surface: guarded, passed on, or refused by name -----------------

_UNGUARDED_MESSAGES = [
    "messages.parse",
    "messages.batches",
    "messages.with_raw_response",
    "messages.with_streaming_response",
    "with_raw_response",
    "beta",
    "completions",
]
_UNGUARDED_OPENAI = [
    "chat.completions.parse",
    "chat.completions.with_raw_response",
    "chat.completions.with_streaming_response",
    "responses.parse",
    "responses.retrieve",
    "responses.with_raw_response",
    "with_raw_response",
    "with_streaming_response",
    "embeddings",
    "beta",
    "batches",
    "images",
    "audio",
    "files",
    "moderations",
    "conversations",
]


def _reach(client: Any, path: str) -> Any:
    for part in path.split("."):
        client = getattr(client, part)
    return client


@pytest.mark.parametrize(
    ("wrapper", "path"),
    [("wrap_messages", path) for path in _UNGUARDED_MESSAGES]
    + [("wrap_openai", path) for path in _UNGUARDED_OPENAI],
)
@pytest.mark.parametrize("through", ["client", "with_options"])
def test_a_method_keel_does_not_guard_is_refused_by_name_and_sends_nothing(
    tmp_path: Path, wrapper: str, path: str, through: str
) -> None:
    fake: Any = (
        FakeMessages(TOOL_TURNS) if wrapper == "wrap_messages" else PlainFakeOpenAI(TOOL_TURNS)
    )
    name = path.rpartition(".")[2]
    with getattr(keel, wrapper)(fake, store=tmp_path / "s.sqlite", spend_cap=1.0, run_id="r") as c:
        client = c if through == "client" else c.with_options(timeout=5)
        with pytest.raises(keel.NotGuarded) as refused:
            _reach(client, path)
        said = str(refused.value)
        # One line: the wrapper, the method, that it is not guarded, and how to call it.
        assert "\n" not in said
        assert f"{wrapper} does not guard client." in said and name in said
        assert "would not be capped, recorded or replayed" in said
        assert f"call it on the client you passed to {wrapper}" in said
        assert isinstance(refused.value, keel.KeelError)
        # An ``AttributeError`` too, so a library that probes for the method reads it as absent.
        owner = _reach(client, path.rpartition(".")[0]) if "." in path else client
        assert not hasattr(owner, name)
        assert getattr(owner, name, "absent") == "absent"
    assert fake.calls == []
    assert run_status(tmp_path / "s.sqlite", "r").charged_usd == 0


def test_a_private_name_on_a_wrapped_client_is_a_plain_attribute_error(tmp_path: Path) -> None:
    import copy

    with wrap_messages(
        FakeMessages(TOOL_TURNS), store=tmp_path / "a.sqlite", spend_cap=1.0, run_id="r"
    ) as messages:
        with wrap_openai(
            PlainFakeOpenAI(TOOL_TURNS), store=tmp_path / "o.sqlite", spend_cap=1.0, run_id="r"
        ) as chat:
            for client in (messages, chat, chat.chat, chat.chat.completions, chat.responses):
                for name in ("_missing", "__deepcopy__", "_repr_html_"):
                    with pytest.raises(AttributeError) as plain:
                        getattr(client, name)
                    assert not isinstance(plain.value, keel.KeelError)
            # ``copy.copy`` probes dunder names; it must not trip over a refusal.
            views = (messages.with_options(timeout=3), chat.with_options(timeout=3))
            for client in (chat, chat.chat, chat.chat.completions, chat.responses, *views):
                assert type(copy.copy(client)) is type(client)


class _Free:
    """What the SDK clients answer free of charge, on a fake."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, dict[str, Any]]] = []
        self.models = SimpleNamespace(list=lambda: ["model-a"])
        self.input_tokens = SimpleNamespace(count=lambda **kwargs: self._count("input", kwargs))

    def _count(self, kind: str, kwargs: dict[str, Any]) -> int:
        self.asked.append((kind, kwargs))
        return 7

    def count_tokens(self, **kwargs: Any) -> int:
        return self._count("count", kwargs)


def test_the_free_calls_go_to_the_client_as_they_are(tmp_path: Path) -> None:
    free = _Free()
    anthropic = FakeMessages(TOOL_TURNS)
    anthropic.count_tokens = free.count_tokens  # type: ignore[attr-defined]
    anthropic.models = free.models  # type: ignore[attr-defined]
    openai = PlainFakeOpenAI(TOOL_TURNS)
    openai.models = free.models  # type: ignore[attr-defined]
    openai.responses.input_tokens = free.input_tokens
    with wrap_messages(anthropic, store=tmp_path / "a.sqlite", spend_cap=1.0, run_id="r") as a:
        for client in (a, a.with_options(timeout=5)):
            assert client.messages.count_tokens(model="m", messages=[]) == 7
            assert client.models.list() == ["model-a"]
    with wrap_openai(openai, store=tmp_path / "o.sqlite", spend_cap=1.0, run_id="r") as o:
        for client in (o, o.with_options(timeout=5)):
            assert client.responses.input_tokens.count(model="m", input="x") == 7
            assert client.models.list() == ["model-a"]
    assert [kind for kind, _ in free.asked] == ["count", "count", "input", "input"]
    # Nothing was a model turn: no call, no charge.
    assert anthropic.calls == [] and openai.calls == []
    assert run_status(tmp_path / "a.sqlite", "r").charged_usd == 0


@pytest.mark.parametrize("method", ["with_options", "copy"])
def test_with_options_returns_a_wrapped_client_of_the_same_run(tmp_path: Path, method: str) -> None:
    asked = [{"role": "user", "content": "find x"}]
    store = tmp_path / "s.sqlite"
    anthropic = FakeMessages(TOOL_TURNS)
    with wrap_messages(anthropic, store=store, spend_cap=1.0, run_id="a") as client:
        view = getattr(client, method)(timeout=900, default_headers={"x-team": "ops"})
        again = view.with_options(default_headers={"x-trace": "1"}, default_query={"v": "2"})
        reply = again.messages.create(
            model="claude-haiku-5-5",
            max_tokens=10,
            messages=asked,
            extra_headers={"x-trace": "mine"},
        )
        assert reply.stop_reason == "tool_use"
        # The same turn through the block's own client is the stored one: no second call.
        client.messages.create(model="claude-haiku-5-5", max_tokens=10, messages=asked)
        with pytest.raises(NotImplementedError, match="does not stream"):
            view.messages.create(
                model="claude-haiku-5-5", max_tokens=10, messages=asked, stream=True
            )
        with pytest.raises(NotImplementedError, match=r"messages\.stream\(\)"):
            view.messages.stream()
    (sent,) = anthropic.calls
    assert sent["timeout"] == 900
    # The view's headers go under the call's own.
    assert sent["extra_headers"] == {"x-team": "ops", "x-trace": "mine"}
    assert sent["extra_query"] == {"v": "2"}
    status = run_status(store, "a")
    assert status.settled == 1 and status.charged_usd > 0

    openai = PlainFakeOpenAI(TOOL_TURNS)
    opened = getattr(wrap_openai(openai, store=store, spend_cap=1.0, run_id="o"), method)(timeout=3)
    # The view is the run's ``with`` block too.
    with opened as view:
        view.chat.completions.create(model="gpt-5-mini", messages=asked)
        view.responses.create(model="gpt-5-mini", input="find x", timeout=1)
        with pytest.raises(NotImplementedError, match="does not stream"):
            view.responses.create(model="gpt-5-mini", input="find x", stream=True)
        with pytest.raises(NotImplementedError, match=r"chat\.completions\.stream\(\)"):
            view.chat.completions.stream()
    assert [call["timeout"] for call in openai.calls] == [3, 1]
    assert run_status(store, "o").status == "done"
    assert run_status(store, "o").settled == 2

    async def go() -> None:
        awaitable = PlainFakeOpenAI(TOOL_TURNS, awaitable=True)
        async with wrap_async_openai(awaitable, store=store, spend_cap=1.0, run_id="ao") as c:
            await getattr(c, method)(timeout=4).chat.completions.create(
                model="gpt-5-mini", messages=asked
            )
        assert awaitable.calls[0]["timeout"] == 4
        async with wrap_async_messages(anthropic, store=store, spend_cap=1.0, run_id="aa") as c:
            await getattr(c, method)(timeout=6).messages.create(
                model="claude-haiku-5-5", max_tokens=10, messages=asked
            )
        assert anthropic.calls[-1]["timeout"] == 6

    asyncio.run(go())


@pytest.mark.parametrize("option", ["api_key", "base_url", "http_client", "set_default_headers"])
def test_with_options_refuses_an_option_that_needs_another_client(
    tmp_path: Path, option: str
) -> None:
    for wrapper, fake in (
        (wrap_messages, FakeMessages(TOOL_TURNS)),
        (wrap_openai, PlainFakeOpenAI(TOOL_TURNS)),
    ):
        with wrapper(fake, store=tmp_path / "s.sqlite", spend_cap=1.0, run_id="r") as client:
            with pytest.raises(WrapError, match=rf"with_options\({option}=\).*Make the SDK client"):
                client.with_options(**{option: "x"})
            with pytest.raises(WrapError, match="max_retries must be"):
                client.with_options(max_retries=-1)
            # Left at its default, an option asks for nothing.
            assert client.with_options(**{option: None}) is not None


def test_a_fake_that_raises_the_sdk_s_long_call_error_gets_the_timeout_hint(
    tmp_path: Path,
) -> None:
    class Long:
        def __init__(self) -> None:
            self.messages = self
            self.calls: list[dict[str, Any]] = []

        def create(self, **kwargs: Any) -> Any:
            if "timeout" not in kwargs:
                raise ValueError(
                    "Streaming is required for operations that may take longer than 10 minutes. "
                    "See https://example.invalid for more details"
                )
            self.calls.append(kwargs)
            return FakeMessages(TOOL_TURNS).messages.create(**kwargs)

    asked: dict[str, Any] = {"model": "claude-haiku-5-5", "max_tokens": 128_000}
    asked["messages"] = [{"role": "user", "content": "x"}]
    store = tmp_path / "s.sqlite"
    with wrap_messages(Long(), store=store, spend_cap=50.0, run_id="r") as client:
        with pytest.raises(keel.TimeoutRequired, match=r"create\(\.\.\., timeout=900\)"):
            client.messages.create(**asked)
        assert client.with_options(timeout=900).messages.create(**asked).role == "assistant"

    async def go() -> None:
        async with wrap_async_messages(Long(), store=store, spend_cap=50.0, run_id="a") as c:
            with pytest.raises(keel.TimeoutRequired, match="The SDK sent nothing"):
                await c.messages.create(**asked)

    asyncio.run(go())
    # Another ``ValueError`` is not rewritten.
    with pytest.raises(ValueError, match="needs a run_id"):
        wrap_messages(Long(), store=store, spend_cap=1.0, run_id=" ")


# --- a stop ends the block: a loop that catches it cannot go on -----------------------------------

_REFUND_TURNS = [
    ScriptedTurn(tool_calls=(ToolCall("t1", "lookup", '{"order": "A100"}'),)),
    ScriptedTurn(tool_calls=(ToolCall("t2", "pay", '{"order": "A100"}'),)),
    ScriptedTurn(tool_calls=(ToolCall("t3", "email", '{"to": "kim@example.com"}'),)),
    ScriptedTurn(content="Refunded and emailed."),
]


def _fake(kind: str, is_async: bool, turns: list[ScriptedTurn]) -> Any:
    if kind == "messages":
        return FakeMessages(turns)
    return PlainFakeOpenAI(turns, awaitable=is_async)


def _wrapping(kind: str, is_async: bool, client: Any, store: str, run_id: str, **more: Any) -> Any:
    wrapper = {
        ("messages", False): wrap_messages,
        ("messages", True): wrap_async_messages,
        ("openai", False): wrap_openai,
        ("openai", True): wrap_async_openai,
    }[kind, is_async]
    more.setdefault("spend_cap", 1.0)
    return wrapper(client, store=store, run_id=run_id, **more)


def _create(kind: str, client: Any, messages: list[Any]) -> Any:
    if kind == "messages":
        return client.messages.create(model=HAIKU, max_tokens=64, messages=messages)
    return client.chat.completions.create(model="gpt-5-mini", max_tokens=64, messages=messages)


def _asked_calls(kind: str, reply: Any) -> tuple[Any, list[tuple[str, str, dict[str, Any]]], str]:
    """``(the assistant message to keep, the tool calls asked for, the reply's text)``."""

    if kind == "messages":
        calls = [(b.id, b.name, b.input) for b in reply.content if b.type == "tool_use"]
        text = "".join(b.text for b in reply.content if b.type == "text")
        return {"role": "assistant", "content": reply.content}, calls, text
    message = reply.choices[0].message
    asked = message.tool_calls or []
    calls = [(c.id, c.function.name, json.loads(c.function.arguments)) for c in asked]
    return message, calls, message.content or ""


def _tool_result(kind: str, call_id: str, text: str, failed: bool) -> dict[str, Any]:
    if kind == "messages":
        block = {"type": "tool_result", "tool_use_id": call_id, "content": text, "is_error": failed}
        return {"role": "user", "content": [block]}
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def _swallowing_loop(
    kind: str, client: Any, tools: dict[str, Any], ask: str = "refund A100"
) -> str:
    """A hand-written tool loop that hands every tool error back to the model."""

    messages: list[Any] = [{"role": "user", "content": ask}]
    for _ in range(8):
        keep, calls, text = _asked_calls(kind, _create(kind, client, messages))
        if not calls:
            return text
        messages.append(keep)
        for call_id, name, args in calls:
            try:
                out, failed = json.dumps(tools[name](**args)), False
            except Exception as err:  # the usual line: let the model read the error
                out, failed = str(err), True
            messages.append(_tool_result(kind, call_id, out, failed))
    raise RuntimeError("too many turns")


async def _swallowing_loop_async(kind: str, client: Any, tools: dict[str, Any]) -> str:
    messages: list[Any] = [{"role": "user", "content": "refund A100"}]
    for _ in range(8):
        keep, calls, text = _asked_calls(kind, await _create(kind, client, messages))
        if not calls:
            return text
        messages.append(keep)
        for call_id, name, args in calls:
            try:
                out, failed = json.dumps(await tools[name](**args)), False
            except Exception as err:
                out, failed = str(err), True
            messages.append(_tool_result(kind, call_id, out, failed))
    raise RuntimeError("too many turns")


def _refund_tools(world: dict[str, list[str]], is_async: bool) -> dict[str, Any]:
    def lookup(order: str) -> dict[str, str]:
        return {"order": order, "status": "delivered"}

    def pay(order: str) -> dict[str, str]:
        world["paid"].append(order)
        return {"refunded": order}

    def email(to: str) -> dict[str, bool]:
        world["emails"].append(to)
        return {"sent": True}

    def made(fn: Any, **more: Any) -> Any:
        if not is_async:
            return durable_tool(fn, name=fn.__name__, **more)

        async def later(**kwargs: Any) -> Any:
            return fn(**kwargs)

        return durable_tool(later, name=fn.__name__, **more)

    return {
        "lookup": made(lookup, access="read", system="orders"),
        "pay": made(pay, system="payments", approval="refund"),
        "email": made(email, system="mail"),
    }


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("kind", ["messages", "openai"])
def test_a_loop_that_hands_tool_errors_to_the_model_cannot_pass_a_pending_approval(
    store: str, kind: str, is_async: bool
) -> None:
    world: dict[str, list[str]] = {"paid": [], "emails": []}

    def start() -> tuple[Any, str]:
        client, tools = _fake(kind, is_async, _REFUND_TURNS), _refund_tools(world, is_async)
        if not is_async:
            with _wrapping(kind, False, client, store, "refund") as guarded:
                return client, _swallowing_loop(kind, guarded, tools)

        async def go() -> str:
            async with _wrapping(kind, True, client, store, "refund") as guarded:
                return await _swallowing_loop_async(kind, guarded, tools)

        try:
            return client, asyncio.run(go())
        except RunSuspended as waiting:
            waiting.client = client  # type: ignore[attr-defined]
            raise

    # The loop catches the tool's RunSuspended and asks the model again. That call is refused
    # with the same stop, before it is sent: two model calls, and no email about a refund
    # nobody approved.
    with pytest.raises(RunSuspended) as waiting:
        start()
    assert waiting.value.name == "refund.pay.0"
    assert world == {"paid": [], "emails": []}
    status = run_status(store, "refund")
    assert (status.status, status.wait_name) == ("waiting", "refund.pay.0")
    names = [name for name, _kind, _status in _steps(store, "refund")]
    assert not any(name.endswith(("2", "email:0")) for name in names), names
    approve(store, "refund", "refund", by="sam", request=request_of(store, "refund", "refund"))
    client, answer = start()
    assert answer == "Refunded and emailed."
    assert world == {"paid": ["A100"], "emails": ["kim@example.com"]}
    assert len(client.calls) == 2  # the two turns after the approval; the first two replay
    assert run_status(store, "refund").status == "done"


def test_the_refused_calls_send_nothing_and_charge_nothing(store: str) -> None:
    client, ran = FakeMessages([ScriptedTurn(content="hi")]), []
    after = durable_tool(lambda: ran.append("after"), name="after", cost=0.2)
    with wrap_messages(client, store=store, run_id="r", spend_cap=1.0) as guarded:
        with pytest.raises(RunSuspended) as first:
            wait_for("go")
        # Every later model call, tool call and wait raises that same error.
        for call in (
            lambda: guarded.messages.create(model=HAIKU, max_tokens=8, messages=_HI),
            after,
            lambda: wait_for("other"),
            lambda: wait_for_approval("review"),
        ):
            with pytest.raises(RunSuspended) as again:
                call()
            assert again.value is first.value
    # The block caught the stop and returned: the run is waiting, not done.
    status = run_status(store, "r")
    assert (status.status, status.wait_name) == ("waiting", "go")
    assert (client.calls, ran, _spend_rows(store, "r")) == ([], [], 0)
    assert _steps(store, "r") == [("go", "wait", "pending")]
    # The signal arrives and the next start goes on.
    signal(store, "r", "go", "now")
    with wrap_messages(client, store=store, run_id="r", spend_cap=1.0) as guarded:
        assert wait_for("go") == "now"
        after()
        guarded.messages.create(model=HAIKU, max_tokens=8, messages=_HI)
    assert (len(client.calls), ran, run_status(store, "r").status) == (1, ["after"], "done")


def test_a_denial_the_loop_caught_stops_the_block(store: str) -> None:
    ran: list[str] = []
    pay = durable_tool(lambda: ran.append("pay"), name="pay", approval="refund")
    email = durable_tool(lambda: ran.append("email"), name="email")
    with pytest.raises(RunSuspended), _opened("messages", store, "r"):
        pay()
    deny(store, "r", "refund", by="sam", request=request_of(store, "r", "refund"))
    with _opened("messages", store, "r"):
        with pytest.raises(ApprovalDenied) as denied:
            pay()
        with pytest.raises(ApprovalDenied) as again:
            email()
        assert again.value is denied.value
    assert (ran, run_status(store, "r").status) == ([], "denied")


def test_a_loop_limit_the_loop_caught_stops_the_block_and_the_run_reads_failed(store: str) -> None:
    client, ran = FakeMessages([ScriptedTurn(content="hi")]), []
    look = durable_tool(lambda q: ran.append(q), name="look")
    with wrap_messages(client, store=store, run_id="r", spend_cap=1.0, max_tool_calls=1) as guarded:
        look("a")
        with pytest.raises(keel.LoopLimit) as limit:
            look("b")
        with pytest.raises(keel.LoopLimit) as again:
            guarded.messages.create(model=HAIKU, max_tokens=8, messages=_HI)
        assert again.value is limit.value
    status = run_status(store, "r")
    assert (status.status, status.stopped_by_limit) == ("failed", True)
    assert (ran, client.calls) == (["a"], [])


def test_a_cap_refusal_stops_the_block_whichever_call_was_refused(store: str) -> None:
    ran: list[str] = []
    free = durable_tool(lambda: ran.append("free"), name="free")
    dear = durable_tool(lambda: ran.append("dear"), name="dear", cost=5.0)
    # A priced tool that does not fit stops the run, as the docs say every stop does: a loop
    # that swallowed the refusal sends no further model call and runs no further tool.
    client = FakeMessages([ScriptedTurn(content="hi")])
    with wrap_messages(client, store=store, run_id="tool", spend_cap=1.0) as guarded:
        with pytest.raises(BudgetExceeded) as capped:
            dear()
        with pytest.raises(BudgetExceeded) as again:
            guarded.messages.create(model=HAIKU, max_tokens=8, messages=_HI)
        assert again.value is capped.value
        with pytest.raises(BudgetExceeded):
            free()
    status = run_status(store, "tool")
    assert (status.status, status.stopped_by_cap) == ("failed", True)
    assert (client.calls, ran) == ([], [])
    # A model call that does not fit stops the run: nothing after it runs.
    client = FakeMessages([ScriptedTurn(content="hi")])
    with wrap_messages(client, store=store, run_id="model", spend_cap=0.0000001) as guarded:
        with pytest.raises(BudgetExceeded) as capped:
            guarded.messages.create(model=HAIKU, max_tokens=8, messages=_HI)
        with pytest.raises(BudgetExceeded) as again:
            free()
        assert again.value is capped.value
    status = run_status(store, "model")
    assert (status.status, status.stopped_by_cap) == ("failed", True)
    assert (client.calls, ran) == ([], [])


def test_a_stop_in_an_as_run_block_refuses_the_next_complete(store: str) -> None:
    calls: list[str] = []
    request = CompletionRequest(messages=[Message(role="user", content="go")], step="plan")
    wrapped = wrap(_Noted("go", calls), spend_cap=0.50, store=store, run_id="sdk")
    with wrapped.as_run():
        with pytest.raises(RunSuspended) as first:
            wait_for("go")
        with pytest.raises(RunSuspended) as again:
            asyncio.run(wrapped.complete(request))
        assert again.value is first.value
    assert (calls, run_status(store, "sdk").status) == ([], "waiting")


# --- a finished run stays done when a start of it is refused --------------------------------------


@pytest.mark.parametrize("kind", ["messages", "openai"])
def test_a_start_with_another_input_is_refused_and_the_finished_run_stays_done(
    store: str, kind: str, capsys: pytest.CaptureFixture[str]
) -> None:
    def start(ask: str) -> Any:
        client = _fake(kind, False, [ScriptedTurn(content="done")])
        with _wrapping(kind, False, client, store, "ticket") as guarded:
            _swallowing_loop(kind, guarded, {}, ask)
        return client

    assert len(start("ticket A100").calls) == 1
    assert run_status(store, "ticket").status == "done"
    with pytest.raises(StepMismatch, match="give new work a new run id") as refused:
        start("another ticket")
    assert not refused.value.billed
    # Nothing was called, and what the run did still stands.
    status = run_status(store, "ticket")
    assert (status.status, status.failed) == ("done", False)
    body, text = _show(store, "ticket", capsys)
    assert body["status"] == "done" and body["last_refusal"]["error"] == "StepMismatch"
    assert "start refused at" in text
    page = render_report(run_report(store, "ticket"))
    assert "a start was refused and changed nothing: StepMismatch" in page
    # The run's own input still replays.
    assert start("ticket A100").calls == []
    assert run_status(store, "ticket").status == "done"


def test_a_mismatch_on_a_run_that_is_not_done_reads_failed(store: str) -> None:
    def start(ask: str) -> None:
        client = FakeMessages([ScriptedTurn(content="done")])
        with wrap_messages(client, store=store, run_id="r", spend_cap=1.0) as guarded:
            _swallowing_loop("messages", guarded, {}, ask)
            raise KeyError("the code after the loop broke")

    with pytest.raises(KeyError):
        start("ticket A100")
    with pytest.raises(StepMismatch):
        start("another ticket")
    report = run_report(store, "r")
    assert (report["status"], report["failed"]["error"]) == ("failed", "StepMismatch")
    assert report["last_refusal"] is None


# --- a second conversation in one run: a trimmed history, a helper call --------------------------


class _Died(Exception):
    """The process stopped here."""


def _windowed(kind: str, client: Any, turns: int, first: str = "go") -> None:
    """A loop that sends its first message and only the last two after it."""

    head, history = {"role": "user", "content": first}, []
    for n in range(turns):
        keep, _calls, text = _asked_calls(kind, _create(kind, client, [head, *history[-2:]]))
        history += [keep if kind == "openai" else {"role": "assistant", "content": text}]
        history += [{"role": "user", "content": f"and then {n}"}]


@pytest.mark.parametrize("kind", ["messages", "openai"])
def test_a_trimmed_history_is_stored_turn_by_turn_and_replays_after_a_crash(
    store: str, kind: str
) -> None:
    script = [ScriptedTurn(content="first"), ScriptedTurn(content="more")]

    def start(turns: int, first: str = "go", died: bool = False) -> int:
        client = _fake(kind, False, script)
        with _wrapping(kind, False, client, store, "trim") as guarded:
            _windowed(kind, guarded, turns, first)
            if died:
                raise _Died
        return len(client.calls)

    # From the second turn on, every request holds one model reply: the same place in the
    # conversation, with other messages each time. Each is a turn of the run.
    with pytest.raises(_Died):
        start(3, died=True)
    names = [name for name, _kind, _status in _steps(store, "trim")]
    head = "chat:" if kind == "openai" else ""
    assert names[:2] == [f"{head}0", f"{head}1"]
    assert len(names) == 3 and names[2].startswith(f"{head}1~")
    # The restart replays the three stored turns and calls the model for the other two.
    assert start(5) == 2
    assert start(5) == 0
    status = run_status(store, "trim")
    assert (status.status, status.settled) == ("done", 5)
    # A start that begins with another prompt is still refused, and calls nothing.
    with pytest.raises(StepMismatch):
        start(5, first="something else")
    assert run_status(store, "trim").status == "done"


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("kind", ["messages", "openai"])
def test_a_helper_call_with_its_own_messages_is_a_turn_of_the_run(
    store: str, kind: str, is_async: bool
) -> None:
    script = [ScriptedTurn(content="triage"), ScriptedTurn(content="closing")]
    ask = [{"role": "user", "content": "triage the page"}]
    helper = [{"role": "user", "content": "summarise it in a title"}]
    last = [*ask, {"role": "assistant", "content": "triage"}, {"role": "user", "content": "close"}]

    def start(order: tuple[list[Any], ...], died: bool = False) -> int:
        client = _fake(kind, is_async, script)

        async def go() -> None:
            async with _wrapping(kind, True, client, store, "help") as guarded:
                for messages in order:
                    await _create(kind, guarded, messages)
                if died:
                    raise _Died

        if is_async:
            asyncio.run(go())
        else:
            with _wrapping(kind, False, client, store, "help") as guarded:
                for messages in order:
                    _create(kind, guarded, messages)
                if died:
                    raise _Died
        return len(client.calls)

    # Two requests with no model reply in them: the loop's first turn, and a helper's.
    with pytest.raises(_Died):
        start((ask, helper), died=True)
    names = [name for name, _kind, _status in _steps(store, "help")]
    head = "chat:" if kind == "openai" else ""
    assert len(names) == 2 and names[0] == f"{head}0" and names[1].startswith(f"{head}0~")
    # After the crash both replay, and only the turn the first start never made is called.
    assert start((ask, helper, last)) == 1
    # Each is replayed for its own request, in whatever order the calls come.
    assert start((helper, ask, last, helper)) == 0
    status = run_status(store, "help")
    assert (status.status, status.settled) == ("done", 3)
    # The first call of a start is held to what the run stored: other work needs a new id.
    with pytest.raises(StepMismatch):
        start(([{"role": "user", "content": "another page"}], helper))
    assert run_status(store, "help").status == "done"


def test_a_refused_first_call_is_refused_again_whatever_the_loop_sends_next(store: str) -> None:
    def start(*asks: str) -> Any:
        client = FakeMessages([ScriptedTurn(content="done")])
        with wrap_messages(client, store=store, run_id="r", spend_cap=1.0) as guarded:
            for ask in asks:
                try:
                    guarded.messages.create(
                        model=HAIKU, max_tokens=8, messages=[{"role": "user", "content": ask}]
                    )
                except StepMismatch:
                    pass
        return client

    assert len(start("ticket A100").calls) == 1
    # A loop that catches the mismatch and tries other prompts calls the model for none.
    assert start("another", "and another").calls == []
    assert [name for name, _kind, _status in _steps(store, "r")] == ["0"]


# --- what the shell says ------------------------------------------------------------------------


def test_runs_show_says_what_holds_a_run_that_died_and_until_when(
    store: str, clock, capsys: pytest.CaptureFixture[str]
) -> None:
    def die() -> None:
        raise SystemExit(9)

    with pytest.raises(SystemExit):
        durable_tool(die, store=store, run_id="r", name="pay", lease_seconds=3600)()
    _body, text = _show(store, "r", capsys)
    held = next(line for line in text.splitlines() if line.startswith("held by"))
    assert held.startswith("held by pay:0 until ") or held.startswith("held by tool:pay:0 until ")
    assert "UTC, unless the holder is still working and renews it" in held


def test_runs_show_says_a_capped_run_goes_on_with_a_higher_cap(
    store: str, capsys: pytest.CaptureFixture[str]
) -> None:
    client = FakeMessages([ScriptedTurn(content="hi")])
    with (
        pytest.raises(BudgetExceeded),
        wrap_messages(client, store=store, run_id="r", spend_cap=0.0000001) as guarded,
    ):
        guarded.messages.create(model=HAIKU, max_tokens=8, messages=_HI)
    _body, text = _show(store, "r", capsys)
    assert "status failed (stopped by a spend cap)" in text
    assert "to go on: start the run again with a higher spend cap" in text
    # And it does.
    with wrap_messages(client, store=store, run_id="r", spend_cap=1.0) as guarded:
        guarded.messages.create(model=HAIKU, max_tokens=8, messages=_HI)
    _body, text = _show(store, "r", capsys)
    assert "status done" in text and "to go on" not in text


def test_runs_deny_names_the_call_that_asked_not_wait_for_approval(
    store: str, capsys: pytest.CaptureFixture[str]
) -> None:
    pay = durable_tool(lambda: "paid", name="pay", approval="refund")
    with pytest.raises(RunSuspended), _opened("messages", store, "r"):
        pay()
    capsys.readouterr()
    asked = ["--request", request_of(store, "r", "refund")]
    assert runs_main(["deny", "r", "refund", *asked, "--by", "sam", "--store", store]) == 0
    said = capsys.readouterr().out
    assert "the call that asked for this approval raises ApprovalDenied" in said
    assert "wait_for_approval" not in said


def test_the_report_says_a_tool_ran_again_after_a_call_that_did_not_finish(
    store: str, clock
) -> None:
    paid: list[str] = []
    crash = [True]

    def pay(order: str) -> str:
        paid.append(order)
        if crash:
            crash.clear()
            raise SystemExit(9)  # the process dies after the payment, before the checkpoint
        return "paid"

    def tool(**more: Any) -> Any:
        return durable_tool(pay, store=store, run_id="r", name="pay", lease_seconds=5, **more)

    with pytest.raises(SystemExit):
        tool()("A100")
    clock.advance(6)
    # No reconcile, so the payment is made again. The record does not hide it.
    assert tool()("A100") == "paid"
    assert paid == ["A100", "A100"]
    (step,) = run_report(store, "r")["steps"]
    assert [(t["cause"], t["outcome"]) for t in step["attempts"]] == [
        ("first", "unrecorded"),
        ("run_again", "done"),
    ]
    page = render_report(run_report(store, "r"))
    assert "Try 1: no outcome recorded, as its worker stopped or is still in the step." in page
    assert "Try 2, run again: done." in page
    # A replay keeps the record.
    assert tool()("A100") == "paid" and len(paid) == 2
    (step,) = run_report(store, "r")["steps"]
    assert len(step["attempts"]) == 2


# --- an operator and a wrapped run after a failure or a crash -----------------------------------


def _follow_up_task(sent: list[str], down: list[bool]):
    """A task function: one model turn, then a ``send`` tool that fails while ``down``."""

    @durable_tool(system="mail")
    def send(to: str) -> str:
        if down:
            raise ConnectionError("mail server is down")
        sent.append(to)
        return "sent"

    def follow_up(call) -> str:
        with wrap_messages(
            FakeMessages([ScriptedTurn(content="Hi")]),
            store=call.store,
            run_id=call.run_id,
            spend_cap=0.10,
            task="follow_up",
        ) as client:
            said = [{"role": "user", "content": "x"}]
            client.messages.create(model="claude-haiku-5-5", max_tokens=100, messages=said)
            return send("ana")

    return {"follow_up": follow_up}


def test_a_retried_wrapped_run_reads_done_once_a_start_carried_the_retry_out(store: str) -> None:
    sent: list[str] = []
    down = [True]
    tasks = _follow_up_task(sent, down)
    with pytest.raises(ConnectionError):
        start_run(tasks, "follow_up", "e1", store=store)
    down.clear()
    # The stored error replays, so the retry is the way on.
    with pytest.raises(ConnectionError):
        start_run(tasks, "follow_up", "e1", store=store)
    keel.retry_from(store, "e1", "tool:send:0", by="sam")
    assert run_status(store, "e1").status == "queued"
    assert [(t.run_id, t.outcome) for t in tick(tasks, store)] == [("e1", "done")]
    assert sent == ["ana"]
    status = run_status(store, "e1")
    assert (status.status, status.ready) == ("done", False)
    # Nothing is left for the next tick to start.
    assert tick(tasks, store) == []
    assert sent == ["ana"]


def test_a_retried_wait_with_no_block_reads_waiting_once_it_is_asked_again(
    store: str, clock
) -> None:
    with pytest.raises(RunSuspended):
        wait_for("go", store=store, run_id="solo", timeout=5)
    clock.advance(6)
    with pytest.raises(keel.WaitTimedOut):
        wait_for("go", store=store, run_id="solo", timeout=5)
    assert run_status(store, "solo").status == "failed"
    keel.retry_from(store, "solo", "go", by="sam")
    assert run_status(store, "solo").status == "queued"
    # No block opens this run: the call itself is the run starting again.
    with pytest.raises(RunSuspended):
        wait_for("go", store=store, run_id="solo", timeout=5)
    assert run_status(store, "solo").status == "waiting"


def test_a_tool_call_that_died_after_its_write_is_in_show_and_the_report(
    store: str, clock, capsys: pytest.CaptureFixture[str]
) -> None:
    world: list[str] = []

    def write(to: str) -> str:
        world.append(to)
        raise SystemExit(9)  # the process dies after the write, before the checkpoint

    def loop(tool: Any) -> None:
        with wrap_messages(
            FakeMessages([ScriptedTurn(content="Hi")]), store=store, run_id="r", spend_cap=0.5
        ) as client:
            said = [{"role": "user", "content": "x"}]
            client.messages.create(model="claude-haiku-5-5", max_tokens=100, messages=said)
            tool("ana")

    for case, more in (("held", {}), ("reserved", {"reconcile": lambda to: None})):
        world.clear()
        run_id = "r"
        tool = durable_tool(write, name=f"write_{case}", system="mail", lease_seconds=5, **more)
        with pytest.raises(SystemExit):
            loop(tool)
        clock.advance(6)  # the lease has run out: nothing holds the step any more
        assert world == ["ana"]
        steps = {step["name"]: step for step in run_report(store, run_id)["steps"]}
        call = steps[f"tool:write_{case}:0"]
        assert (call["kind"], call["tool"], call["status"]) == ("tool", f"write_{case}", "started")
        assert f"**tool:write_{case}:0** (tool write_{case}): started, not finished." in (
            render_report(run_report(store, run_id))
        )
        _body, text = _show(store, run_id, capsys)
        assert f"  tool tool:write_{case}:0 started" in text.splitlines()
    # A cancel does not hide it either.
    keel.cancel_run(store, "r", by="sam")
    names = [step["name"] for step in run_report(store, "r")["steps"]]
    assert "tool:write_held:0" in names and "tool:write_reserved:0" in names


def test_a_block_that_dies_as_it_opens_leaves_no_run_that_reads_done(
    store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import keel.runtime.control as control

    def die(*args: object, **kwargs: object) -> None:
        raise SystemExit(9)  # the process dies between the cap and the open mark

    with monkeypatch.context() as patched:
        patched.setattr(control, "_write_lease", die)
        with pytest.raises(SystemExit):
            with _opened("messages", store, "r1"):
                raise AssertionError("the block never opened")
    # One transaction holds the cap and the open mark, so neither is stored.
    assert run_status(store, "r1").status is None
    with pytest.raises(keel.UnknownRun):
        run_report(store, "r1")
    with _opened("openai", store, "r1"):
        assert run_status(store, "r1").status == "running"
    assert run_status(store, "r1").status == "done"


@pytest.mark.parametrize("kind", ["messages", "openai"])
def test_the_blocks_lease_seconds_is_the_lease_of_the_tools_called_in_it(
    store: str, clock, kind: str
) -> None:
    def pay() -> str:
        if not paid:
            paid.append("died")
            raise SystemExit(9)
        return "paid"

    paid: list[str] = []
    tool = durable_tool(pay, name="pay", cost=0.01)
    own = durable_tool(pay, name="pay_own", cost=0.01, lease_seconds=60)
    with pytest.raises(SystemExit):
        with _opened(kind, store, "r", lease_seconds=2):
            tool()
    clock.advance(1)
    with pytest.raises(LeaseHeld), _opened(kind, store, "r", lease_seconds=2):
        tool()
    clock.advance(2)  # past the block's 2 seconds, far inside the default 30
    with _opened(kind, store, "r", lease_seconds=2):
        assert tool() == "paid"
    # A tool's own lease_seconds still wins over the block's.
    paid.clear()
    with pytest.raises(SystemExit):
        with _opened(kind, store, "own", lease_seconds=2):
            own()
    clock.advance(3)
    with pytest.raises(LeaseHeld), _opened(kind, store, "own", lease_seconds=2):
        own()


@pytest.mark.parametrize("api", ["messages", "chat", "responses"])
def test_a_transcript_edited_during_the_call_is_sent_as_it_was_hashed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api: str
) -> None:
    """The reply is stored under the request that was sent, not under what the list held
    when the call began."""

    pytest.importorskip("anthropic" if api == "messages" else "openai")
    from keel.wrappers.byo import DurableStep

    store, seen = tmp_path / "s.sqlite", []
    field = "input" if api == "responses" else "messages"

    def ask(transcript: list[Any]) -> None:
        if api == "messages":
            sdk = _anthropic_client(seen)
            with wrap_messages(sdk, store=store, spend_cap=1, run_id="r") as client:
                client.messages.create(model="claude-haiku-5-5", max_tokens=9, messages=transcript)
            return
        with wrap_openai(_openai_sdk(seen), store=store, spend_cap=1, run_id="r") as client:
            create = client.responses if api == "responses" else client.chat.completions
            create.create(model="gpt-5.4-mini", **{field: transcript})

    def transcript(text: str) -> list[Any]:
        kind = "input_text" if api == "responses" else "text"
        return [{"role": "user", "content": [{"type": kind, "text": text}]}]

    live = transcript("Refund Ann")
    real = DurableStep._turn

    async def edited(self: Any, request: Any) -> Any:
        live[0]["content"][0]["text"] = "Refund Bob"
        live.append({"role": "user", "content": "And Eve"})
        return await real(self, request)

    with monkeypatch.context() as patched:
        patched.setattr(DurableStep, "_turn", edited)
        ask(live)
    assert [body[field] for body in seen] == [transcript("Refund Ann")]
    # The caller's own list is left as the caller made it.
    assert live[0]["content"][0]["text"] == "Refund Bob" and len(live) == 2

    ask(transcript("Refund Ann"))
    with pytest.raises(StepMismatch):
        ask(transcript("Refund Bob"))
    assert len(seen) == 1


def test_a_call_is_copied_in_its_dicts_lists_and_tuples_only() -> None:
    from keel.wrappers.byo import own_containers

    class History(list[Any]):
        pass

    block, history = SimpleNamespace(type="text"), History([1])
    given = {"a": [{"b": (1, [2])}, block, history], "c": ()}
    own = own_containers(given)
    assert own == given
    assert own["a"][1] is block and own["a"][2] is history
    given["a"][0]["b"][1].append(3)
    given["a"].append(4)
    given["d"] = 5
    assert own == {"a": [{"b": (1, [2])}, block, history], "c": ()}


class _DumpingList(list[Any]):
    """A history that can also dump itself, with less in the dump than it holds."""

    def model_dump(self, **_: Any) -> dict[str, int]:
        return {"turns": len(self)}


class _DumpingTuple(tuple[Any, ...]):
    def model_dump(self, **_: Any) -> dict[str, int]:
        return {"turns": len(self)}


class _DumpingText(str):
    def model_dump(self, **_: Any) -> dict[str, Any]:
        return {"text": str(self), "note": None}


@pytest.mark.parametrize("kind", [_DumpingList, _DumpingTuple])
def test_a_transcript_that_can_dump_itself_is_matched_by_its_messages(
    tmp_path: Path, kind: Any
) -> None:
    def ask(text: str) -> tuple[str, int]:
        fake = FakeMessages([ScriptedTurn(content=f"done: {text}")])
        with wrap_messages(fake, store=tmp_path / "s.sqlite", spend_cap=1, run_id="r") as client:
            reply = client.messages.create(
                model="claude-haiku-5-5",
                max_tokens=50,
                messages=kind([{"role": "user", "content": text}]),
            )
        return reply.content[0].text, len(fake.calls)

    assert ask("Refund Ann") == ("done: Refund Ann", 1)
    assert ask("Refund Ann") == ("done: Refund Ann", 0)
    with pytest.raises(StepMismatch):
        ask("Refund Bob")


def test_an_sdk_object_added_while_the_request_is_read_raises_nothing(tmp_path: Path) -> None:
    """Another thread can put a block into the caller's list during the call. Here the dump of
    the last block does it, once the list is read."""

    class Block:
        type, text = "text", "hi"

        def __init__(self, then: Callable[[], None] = lambda: None) -> None:
            self.then = then

        def model_dump(self, **_: Any) -> dict[str, Any]:
            self.then()
            self.then = lambda: None
            return {"type": "text", "text": "hi", "citations": None}

    def ask(first: list[Any], last: Block) -> int:
        messages = [{"role": "user", "content": first}, {"role": "user", "content": [last]}]
        fake = FakeMessages([ScriptedTurn(content="done")])
        with wrap_messages(fake, store=tmp_path / "s.sqlite", spend_cap=1, run_id="r") as client:
            client.messages.create(model="claude-haiku-5-5", max_tokens=9, messages=messages)
        return len(fake.calls)

    first: list[Any] = [Block()]
    assert ask(first, Block(lambda: first.append(Block()))) == 1
    assert len(first) == 2
    # Stored under the request as it was when the call began.
    assert ask([Block()], Block()) == 0
    with pytest.raises(StepMismatch):
        ask(first, Block())


def test_reading_a_request_once_gives_the_hashes_and_the_estimate_of_reading_it_each_time() -> None:
    """``request_fields`` against ``hash_call`` and ``payload_tokens``, which read the request
    on their own, over requests with SDK objects and with values JSON has no word for."""

    import random
    from collections import OrderedDict
    from enum import StrEnum

    from keel.wrappers.byo import hash_call, payload_tokens, request_fields, sent_request

    class Word(StrEnum):
        ONE = "one"

    class Dumped:
        def __init__(self, body: Any) -> None:
            self.body = body

        def model_dump(self, **_: Any) -> Any:
            return self.body

    rng = random.Random(7)
    leaves = ["", 'é "\u2028', "type", 3, 2.5, float("nan"), True, False, None]
    odd = [
        Word.ONE,
        SimpleNamespace(type="text", text="a"),
        OrderedDict(b=1, a=2),
        {1, 2},
        datetime(2026, 1, 2, tzinfo=UTC),
        Dumped({1: "a", "z": None}),
        Dumped([datetime(2026, 1, 2, tzinfo=UTC), Dumped({"a": 1})]),
        _DumpingList(["a", 1]),
        _DumpingTuple(["a", None]),
        _DumpingText("a"),
    ]
    odd_keys = [1, 1.0, True, None, Word.ONE, (1, 2)]

    def value(depth: int, strange: bool) -> Any:
        kind = rng.random()
        if depth == 0 or kind < 0.3:
            return rng.choice(odd if strange and rng.random() < 0.2 else leaves)
        if kind < 0.6:
            keys = ["type", "text", "a", "b", *(odd_keys if strange else [])]
            return {rng.choice(keys): value(depth - 1, strange) for _ in range(3)}
        if kind < 0.8:
            return rng.choice([list, tuple])(value(depth - 1, strange) for _ in range(3))
        return Dumped({"type": "text", "citations": None, "input": value(0, False)})

    seen = set()
    for turn in range(2000):
        strange = turn % 2 == 0
        kwargs = {"model": "m", "max_tokens": 5, "timeout": 3, "messages": value(4, strange)}
        if turn % 3 == 0:
            kwargs["extra_body"] = {"system": "more", "messages": value(2, strange)}
        ignored = frozenset({"timeout", "extra_body"} if turn % 5 else {"timeout"})
        try:
            now = hash_call(kwargs, "m", ignored=ignored)
        except TypeError:  # keys JSON cannot sort
            with pytest.raises(TypeError):
                request_fields(kwargs, sent_request(kwargs), "m", ignored=ignored)
            continue
        was = hash_call(kwargs, "m", ignored=ignored, nulls=True)
        seen.add((strange, was == now))
        assert request_fields(kwargs, sent_request(kwargs), "m", ignored=ignored) == {
            "request_hash": now,
            "earlier_hashes": () if was == now else (was,),
            "input_estimate": payload_tokens(kwargs, ignored=ignored),
        }
    assert len(seen) == 4


def test_a_request_keeps_the_hash_that_stored_runs_have() -> None:
    from keel.wrappers.byo import request_fields

    kwargs = {
        "model": "claude-haiku-5-5",
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "é\u2028 1"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "input": {"q": 0.5, "a": None}}],
            },
        ],
    }
    fields = request_fields(kwargs, kwargs, "m", ignored=frozenset())
    # As Keel 0.4.2 hashed it.
    assert (
        fields["request_hash"] == "96b21737bb55065c00a52b4bef532398d698ac18db48127fa902c00b1d149298"
    )
    assert fields["earlier_hashes"] == ()


def _as_objects(value: Any) -> Any:
    """``value`` with each dict as an object, as the SDK's own types hold it."""

    if isinstance(value, list):
        return [_as_objects(item) for item in value]
    if isinstance(value, dict):
        return SimpleNamespace(**{name: _as_objects(item) for name, item in value.items()})
    return value


@pytest.mark.parametrize("shaped", [lambda value: value, _as_objects], ids=["dicts", "sdk objects"])
def test_a_request_is_read_alike_as_dicts_and_as_sdk_objects(shaped: Any) -> None:
    from keel.llm.types import Message, ToolSpec
    from keel.wrappers import messages, openai_loop

    asked = ToolCall("t1", "lookup", '{"q": "a"}')
    function = {"name": "lookup", "arguments": '{"q": "a"}'}
    called = {"role": "assistant", "content": None, "tool_calls": [{"id": "t1"}]}
    called["tool_calls"][0]["function"] = function
    answered = {"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": "7"}]}
    chat = [openai_loop._chat_message(shaped(item)) for item in (called, answered)]
    turn = [Message("assistant", "", tool_calls=[asked]), Message("tool", "7", tool_call_id="t1")]
    assert chat == turn

    call = {"type": "function_call", "id": "t1", **function}
    output = {"type": "function_call_output", "call_id": "t1", "output": "7"}
    assert openai_loop._responses_messages([shaped(call), shaped(output)]) == turn
    named = {**call, "call_id": "t2"}
    assert openai_loop._responses_messages([shaped(named)])[0].tool_calls[0].call_id == "t2"

    use = {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"q": "a"}}
    result = {"type": "tool_result", "content": [{"type": "text", "text": "7"}]}
    text = {"type": "text", "text": "it is "}
    if shaped is _as_objects:
        use = {**use, "input": None}
        asked = ToolCall("t1", "lookup", "{}")
    assert messages._message(shaped({"role": "assistant", "content": [text, use]})) == Message(
        "assistant", "it is ", tool_calls=[asked]
    )
    assert messages._message(shaped({"role": "user", "content": [text, result]})) == Message(
        "user", "it is 7"
    )

    about = {"name": "lookup", "description": "Look up"}
    wanted = ToolSpec("lookup", "Look up", {})
    assert openai_loop._openai_tool(shaped({**about, "parameters": None})) == wanted
    assert openai_loop._openai_tool(shaped({"type": "function", "function": about})) == wanted
    assert messages._tool(shaped(about)) == wanted


def test_a_tool_schema_is_read_under_either_name() -> None:
    from keel.wrappers import messages, openai_loop

    schema = {"type": "object"}
    assert openai_loop._openai_tool({"name": "a", "input_schema": schema}).parameters == schema
    assert openai_loop._openai_tool({"name": "a", "parameters": schema}).parameters == schema
    assert messages._tool({"name": "a", "input_schema": schema}).parameters == schema
