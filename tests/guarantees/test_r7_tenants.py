"""R7: each tenant gets its own grants, credentials and spend cap, and secrets stay out.

Two tenants run onboarding on one store; a careless tool echoes its token everywhere.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import math
import threading
from pathlib import Path

import pytest
from tests.fake_systems import FakeHR
from tests.run.test_run_api import _Priced
from tests.support import expire_spend

from keel import PermissionDenied, Step, Tool, current_credential, run
from keel.errors import BudgetExceeded, PolicyError
from keel.policy import Policy
from keel.runtime.model_step import RunCrash, _crash_at
from keel.runtime.run import _mark_tenant
from keel.spend.caps import bind_tenant_cap, reset_tenant_cap
from keel.spend.ledger import SpendLedger
from keel.store.db import Store

_TOKENS = {("tenant-a", "hr"): "tok-A-7f3e91", ("tenant-b", "hr"): "tok-B-c2d460"}
_HIRES = {"h-1": {"name": "Sam Lee", "status": "new"}}


def _vault(tenant: str, system: str) -> str:
    return _TOKENS[(tenant, system)]


def _policy_file(tmp_path: Path, monkeypatch, policy: dict) -> None:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    monkeypatch.setenv("KEEL_POLICY", str(path))


def _onboard(store: str, hr: FakeHR, *, tenant: str, run_id: str, leak_error: bool = False):
    seen: dict[str, str] = {}

    def read_hire(hire_id: str) -> dict:
        token = current_credential()
        if token != _TOKENS[(tenant, "hr")]:
            raise PermissionError("wrong token")
        if leak_error:
            raise ConnectionError(f"HR refused Authorization: Bearer {token}")
        hire = hr.read_hire(hire_id)
        return {**hire, "debug": f"called with {token}", token: "as a key"}

    def note(prior: dict) -> dict:
        seen.update({"prior": json.dumps(prior)})
        return {"noted": prior["read_hire"]["name"]}

    result = run(
        name="onboard",
        goal="Onboard the new hire",
        steps=(
            Step(
                "read_hire", tool="read_hire", args={"hire_id": "h-1"}, system="hr", access="read"
            ),
            Step("note", tool="note", system="notes"),
        ),
        tools=(Tool("read_hire", read_hire), Tool("note", note)),
        store=store,
        model=lambda step: step.goal,
        run_id=run_id,
        tenant_id=tenant,
        credentials=_vault,
        tool_allow={"hr", "notes"},
    )
    return result, seen


def _fresh(tmp_path: Path, name: str) -> str:
    store = str(tmp_path / name)
    Store(store).close()
    return store


def _notes(store: str, *, tenant: str, run_id: str, steps: int, **kwargs):
    kwargs.setdefault("model", lambda step: "Welcome!")
    kwargs.setdefault("call_cost", 0.02)
    return run(
        name="welcome",
        goal="Draft a welcome note",
        steps=tuple(Step(f"draft{i}") for i in range(steps)),
        store=store,
        run_id=run_id,
        tenant_id=tenant,
        spend_cap=10.0,
        **kwargs,
    )


def test_a_tenant_token_reaches_the_tool_and_is_never_stored(tmp_path: Path) -> None:
    store = str(tmp_path / "run.sqlite")
    hr = FakeHR(tmp_path / "hr.json", _HIRES)
    a, seen_a = _onboard(store, hr, tenant="tenant-a", run_id="onboard-a")
    b, _ = _onboard(store, hr, tenant="tenant-b", run_id="onboard-b")

    assert a.outputs["read_hire"]["name"] == "Sam Lee"
    assert a.outputs["read_hire"]["debug"] == "called with [redacted]"
    assert a.outputs["read_hire"]["[redacted]"] == "as a key"
    assert b.outputs["read_hire"]["debug"] == "called with [redacted]"
    assert "tok-" not in seen_a["prior"]

    raw = Path(store).read_bytes()
    for token in _TOKENS.values():
        assert token.encode() not in raw
    wal = Path(store + "-wal")
    if wal.exists():
        for token in _TOKENS.values():
            assert token.encode() not in wal.read_bytes()


def test_a_token_in_a_tool_error_is_redacted_before_it_leaves_the_step(tmp_path: Path) -> None:
    store = str(tmp_path / "err.sqlite")
    hr = FakeHR(tmp_path / "hr.json", _HIRES)
    with pytest.raises(ConnectionError) as failed:
        _onboard(store, hr, tenant="tenant-a", run_id="onboard-a", leak_error=True)
    assert "tok-A" not in str(failed.value)
    assert "Bearer [redacted]" in str(failed.value)
    assert b"tok-A" not in Path(store).read_bytes()


def test_the_policy_gives_each_tenant_its_own_systems(tmp_path: Path, monkeypatch) -> None:
    tenants = {"tenant-a": {"tools": ["hr:read", "notes"]}, "tenant-b": {"tools": ["notes"]}}
    _policy_file(
        tmp_path, monkeypatch, {"spend_cap": 1, "tools": ["hr", "notes"], "tenants": tenants}
    )
    hr = FakeHR(tmp_path / "hr.json", _HIRES)
    store = str(tmp_path / "policy.sqlite")

    a, _ = _onboard(store, hr, tenant="tenant-a", run_id="onboard-a")
    assert a.outputs["note"] == {"noted": "Sam Lee"}

    with pytest.raises(PermissionDenied, match="system 'hr' is not allowed to read"):
        _onboard(store, hr, tenant="tenant-b", run_id="onboard-b")
    with pytest.raises(PermissionDenied):
        _onboard(store, hr, tenant="tenant-c", run_id="onboard-c")
    assert hr.calls() == ["read:h-1"]


def test_a_passed_policy_tenant_list_narrows_too(tmp_path: Path) -> None:
    hr = FakeHR(tmp_path / "hr.json", _HIRES)
    policy = Policy(
        spend_cap=1,
        tools=frozenset({"hr", "notes"}),
        tenant_tools={"tenant-a": ["notes"]},
    )
    store = _fresh(tmp_path, "p.sqlite")
    with pytest.raises(PermissionDenied):
        run(
            name="onboard",
            goal="g",
            steps=(Step("read_hire", tool="read", args={}, system="hr", access="read"),),
            tools=(Tool("read", lambda: hr.read_hire("h-1")),),
            store=store,
            model=lambda step: step.goal,
            run_id="r-1",
            tenant_id="tenant-a",
            policy=policy,
        )
    assert hr.calls() == []


def test_credentials_are_only_for_a_tool_step_with_a_resolver(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="only works inside a tool step"):
        current_credential()
    with pytest.raises(RuntimeError, match="no credentials resolver"):
        run(
            name="t",
            goal="g",
            steps=(Step("s", tool="t", system="hr", access="read"),),
            tools=(Tool("t", current_credential),),
            store=str(tmp_path / "none.sqlite"),
            model=lambda step: step.goal,
            run_id="r-1",
            tool_allow={"hr"},
        )


@pytest.mark.parametrize(
    "tenants",
    [["tenant-a"], {"tenant-a": ["hr"]}, {"tenant-a": {"tools": ["hr"], "caps": 1}}, {"": {}}],
)
def test_a_malformed_tenants_block_is_refused(tenants) -> None:
    with pytest.raises(PolicyError, match="tenant"):
        Policy.from_mapping({"spend_cap": 1, "tenants": tenants}, source="bad.json")


def test_a_tenant_spend_cap_covers_all_of_that_tenants_runs(tmp_path: Path, monkeypatch) -> None:
    tenants = {"tenant-a": {"tenant_cap": 0.05}, "tenant-b": {}}
    _policy_file(tmp_path, monkeypatch, {"spend_cap": 1, "tenants": tenants})
    store = str(tmp_path / "caps.sqlite")
    _notes(store, tenant="tenant-a", run_id="a-1", steps=2)
    with pytest.raises(BudgetExceeded, match=r"tenant tenant-a spend \$0\.04 plus \$0\.02"):
        _notes(store, tenant="tenant-a", run_id="a-2", steps=2)
    b = _notes(store, tenant="tenant-b", run_id="b-1", steps=4)
    assert len(b.outputs) == 4
    ledger = SpendLedger(store)
    try:
        assert ledger.total("a-1") == pytest.approx(0.04)
        assert ledger.total("a-2") == pytest.approx(0.0)
        assert ledger.total("b-1") == pytest.approx(0.08)
    finally:
        ledger.close()


def test_a_passed_policy_tenant_cap_applies_too(tmp_path: Path) -> None:
    store = _fresh(tmp_path, "passed.sqlite")
    policy = Policy(spend_cap=1, tenant_caps={"tenant-a": 0.03})
    _notes(store, tenant="tenant-a", run_id="a-1", steps=1, policy=policy)
    with pytest.raises(BudgetExceeded, match=r"tenant cap \$0\.03"):
        _notes(store, tenant="tenant-a", run_id="a-2", steps=1, policy=policy)


@pytest.mark.parametrize("cap", ["5", 0, -1, True])
def test_a_bad_tenant_spend_cap_is_refused(cap) -> None:
    with pytest.raises(PolicyError, match="tenant_cap"):
        Policy.from_mapping(
            {"spend_cap": 1, "tenants": {"tenant-a": {"tenant_cap": cap}}},
            source="bad.json",
        )


class _HttpError(Exception):
    """An HTTP client error that keeps the request and prints it."""

    def __init__(self, request: dict) -> None:
        super().__init__("request failed")
        self.request = request

    def __str__(self) -> str:
        return f"request failed: {self.request}"


def _chained(token: str):
    try:
        raise ConnectionError(f"HR refused Authorization: Bearer {token}")
    except ConnectionError as e:
        raise RuntimeError("HR call failed") from e


def _context(token: str):
    try:
        raise ConnectionError(f"HR refused Bearer {token}")
    except ConnectionError:
        raise RuntimeError("HR down")  # noqa: B904


def _os_error(token: str):
    raise PermissionError(13, f"denied Bearer {token}", f"/vault/{token}")


def _custom(token: str):
    raise _HttpError({"url": "https://hr.example/", "Authorization": f"Bearer {token}"})


def _every_exception(exc: BaseException):
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


@pytest.mark.parametrize("raiser", [_chained, _context, _os_error, _custom])
def test_a_token_in_any_part_of_a_tool_error_is_redacted(tmp_path: Path, raiser) -> None:
    import traceback

    token = _TOKENS[("tenant-a", "hr")]

    def read_hire() -> dict:
        raiser(current_credential())
        return {}

    with pytest.raises(Exception) as failed:
        run(
            name="onboard",
            goal="g",
            steps=(Step("read_hire", tool="read_hire", system="hr", access="read"),),
            tools=(Tool("read_hire", read_hire),),
            store=str(tmp_path / "err.sqlite"),
            model=lambda step: step.goal,
            run_id="onboard-a",
            tenant_id="tenant-a",
            credentials=_vault,
            tool_allow={"hr"},
        )
    text = "".join(traceback.format_exception(failed.value))
    assert token not in text
    for exc in _every_exception(failed.value):
        assert token not in repr(exc)
        assert token not in str(exc)
        assert token not in repr(vars(exc))
    assert token.encode() not in (tmp_path / "err.sqlite").read_bytes()


def _exit(token: str):
    raise SystemExit(f"exit with Bearer {token}")


class _Response:
    """An SDK's response object: the header is on an attribute nothing can redact in place."""

    def __init__(self, token: str) -> None:
        self._sent = "Bearer " + token

    def __repr__(self) -> str:
        return f"<Response 401 auth={self._sent}>"


def _opaque(token: str):
    error = RuntimeError("401 unauthorized")
    error.response = _Response(token)
    raise error


@pytest.mark.parametrize("raiser", [_chained, _context, _os_error, _custom, _exit, _opaque])
def test_a_token_in_any_part_of_a_durable_tool_error_is_redacted(tmp_path: Path, raiser) -> None:
    import traceback

    from keel import FakeMessages, durable_tool, wrap_messages

    token = _TOKENS[("tenant-a", "hr")]

    def read_hire() -> dict:
        raiser(current_credential())
        return {}

    tool = durable_tool(read_hire, system="hr", access="read")
    with pytest.raises(BaseException) as failed:  # noqa: PT011
        with wrap_messages(
            FakeMessages([]),
            store=str(tmp_path / "err.sqlite"),
            spend_cap=1.0,
            run_id="onboard-a",
            tenant_id="tenant-a",
            policy=Policy(spend_cap=1.0, tools=frozenset({"hr"})),
            credentials=_vault,
        ):
            tool()
    text = "".join(traceback.format_exception(failed.value))
    assert token not in text
    # An error reporter walks the whole chain, the suppressed context too.
    for exc in _every_exception(failed.value):
        assert token not in repr(exc)
        assert token not in str(exc)
        assert token not in repr(vars(exc))
    assert token.encode() not in (tmp_path / "err.sqlite").read_bytes()


def test_a_secret_inside_another_secret_is_redacted_whole() -> None:
    from keel.runtime.credentials import scrub

    assert scrub("key tok-A-7f3e91", ["tok-A", "tok-A-7f3e91"]) == "key [redacted]"


def test_a_tenant_cap_holds_when_run_is_called_inside_an_event_loop(tmp_path: Path) -> None:
    store = _fresh(tmp_path, "loop.sqlite")
    policy = Policy(spend_cap=10, tenant_caps={"t": 0.0001})

    async def inside(run_id: str):
        return run(
            name="note",
            goal="Email Dana",
            steps=(Step("draft"),),
            store=store,
            model=_Priced(output_tokens=1000),
            run_id=run_id,
            spend_cap=10,
            tenant_id="t",
            policy=policy,
        )

    with pytest.raises(BudgetExceeded, match="tenant"):
        asyncio.run(inside("r1"))
    ledger = SpendLedger(store)
    try:
        assert ledger.total("r1") == 0
    finally:
        ledger.close()


def _sees_var_in_a_loop(runner) -> str:
    var: contextvars.ContextVar[str] = contextvars.ContextVar("probe", default="lost")

    async def read() -> str:
        return var.get()

    async def outer() -> str:
        var.set("kept")
        return runner(read)

    return asyncio.run(outer())


def test_every_loop_bridge_keeps_the_callers_context() -> None:
    from keel._aio import run_sync
    from keel.wrappers import byo

    assert _sees_var_in_a_loop(lambda read: run_sync(read())) == "kept"
    step = object.__new__(byo.DurableStep)
    # create() names the wrapper when it refuses a stream; nothing else is set up here.
    object.__setattr__(step, "_wrapper", "wrap_messages")

    def bridge(read):
        object.__setattr__(step, "acreate", lambda **kwargs: read())
        return step.create()

    assert _sees_var_in_a_loop(bridge) == "kept"


@pytest.mark.parametrize("tenant", ["a|b", "a|"])
def test_a_tenant_id_with_the_key_separator_is_refused(tenant: str) -> None:
    with pytest.raises(ValueError, match="'\\|'"):
        run(
            name="t",
            goal="g",
            steps=(Step("draft"),),
            store="unused.sqlite",
            model=lambda step: step.goal,
            run_id="r-1",
            tenant_id=tenant,
        )
    with pytest.raises(PolicyError, match="'\\|'"):
        Policy(spend_cap=1, tenant_caps={tenant: 1})


def _tenant_total(store: str, tenant: str) -> float:
    ledger = SpendLedger(store)
    try:
        with ledger._lock:
            return ledger._sum_tenant(tenant)
    finally:
        ledger.close()


def test_the_tenant_cap_holds_for_live_complete_inside_an_event_loop(tmp_path: Path) -> None:
    from keel.llm.factory import live_complete

    policy = Policy(spend_cap=100, tenant_caps={"tenant-a": 0.01})
    store = _fresh(tmp_path, "live.sqlite")
    client = _Priced(output_tokens=1000)

    async def handler():
        return _notes(
            store,
            tenant="tenant-a",
            run_id="l-1",
            steps=1,
            model=lambda step: live_complete(step.goal, client=client),
            call_cost=0.0,
            policy=policy,
        )

    with pytest.raises(BudgetExceeded, match="tenant tenant-a"):
        asyncio.run(handler())
    assert client.calls == 0


def test_the_tenant_cap_holds_for_a_raw_thread_started_inside_reply(tmp_path: Path) -> None:
    from keel.llm.factory import live_complete

    policy = Policy(spend_cap=100, tenant_caps={"tenant-a": 0.01})
    store = _fresh(tmp_path, "thread.sqlite")
    client = _Priced(output_tokens=1000)

    def reply(step) -> str:
        box: dict = {}

        def work() -> None:
            try:
                box["text"] = live_complete(step.goal, client=client)
            except Exception as exc:
                box["error"] = exc

        # A plain Thread does not copy context variables. The thread hook
        # still gives it the step, and the step carries the tenant cap.
        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        if "error" in box:
            raise box["error"]
        return box["text"]

    with pytest.raises(BudgetExceeded, match="tenant tenant-a"):
        _notes(
            store,
            tenant="tenant-a",
            run_id="t-1",
            steps=1,
            model=reply,
            call_cost=0.0,
            policy=policy,
        )
    assert client.calls == 0


def test_a_resumed_run_cannot_reclaim_past_its_tenant_cap(tmp_path: Path) -> None:
    store = _fresh(tmp_path, "reclaim.sqlite")
    policy = Policy(spend_cap=100, tenant_caps={"tenant-a": 0.05})
    # a-1 reserves 0.02, then the process dies before the model replies.
    with pytest.raises(RunCrash), _crash_at("before_reply"):
        _notes(store, tenant="tenant-a", run_id="a-1", steps=1, policy=policy)
    expire_spend(store, "a-1")
    # The expired hold stops counting, so a-2 spends 0.04 of the 0.05.
    _notes(store, tenant="tenant-a", run_id="a-2", steps=2, policy=policy)
    assert _tenant_total(store, "tenant-a") == pytest.approx(0.04)
    # Resuming a-1 would put its 0.02 back: 0.06 is over the cap.
    with pytest.raises(BudgetExceeded, match="tenant tenant-a"):
        _notes(store, tenant="tenant-a", run_id="a-1", steps=1, policy=policy)
    assert _tenant_total(store, "tenant-a") == pytest.approx(0.04)


def test_a_reclaimed_priced_tool_row_is_checked_against_the_tenant_cap(tmp_path: Path) -> None:
    store = _fresh(tmp_path, "tool.sqlite")
    db = Store(store)
    try:
        _mark_tenant(db, "tenant-a", "a-1")
        _mark_tenant(db, "tenant-a", "a-2")
    finally:
        db.close()
    ledger = SpendLedger(store)
    token = bind_tenant_cap("tenant-a", 1.0)
    try:
        common = {"account_cap": math.inf, "spend_cap": 10.0, "input_tokens": 0, "output_tokens": 0}
        row_id = ledger.reserve_within(
            run_id="a-1",
            provider="tool",
            model="ship",
            cost_usd=0.6,
            step_key="a-1:tool:ship:0",
            owner_token="dead",
            lease_seconds=30,
            **common,
        )
        expire_spend(store, "a-1")
        ledger.reserve_within(
            run_id="a-2",
            provider="tool",
            model="ship",
            cost_usd=0.6,
            step_key="a-2:tool:ship:0",
            owner_token="live",
            lease_seconds=30,
            **common,
        )
        with pytest.raises(BudgetExceeded, match="tenant tenant-a"):
            ledger.claim(
                row_id,
                "a-1:tool:ship:0",
                "resumed",
                30,
                tool_cost=0.6,
                account_cap=math.inf,
                spend_cap=10.0,
                run_id="a-1",
            )
    finally:
        reset_tenant_cap(token)
        ledger.close()


def _spawning_run(store: str, spawn, *, policy: Policy):
    return run(
        name="outer",
        goal="Onboard and hand off",
        steps=(Step("spawn", tool="spawn", system="jobs"), Step("after")),
        tools=(Tool("spawn", spawn),),
        store=store,
        model=lambda step: "done",
        run_id="a-1",
        tenant_id="tenant-a",
        policy=policy,
        call_cost=0.02,
        spend_cap=10.0,
    )


def test_a_nested_run_for_another_tenant_is_not_held_to_the_outer_cap(tmp_path: Path) -> None:
    store = _fresh(tmp_path, "nested.sqlite")
    policy = Policy(spend_cap=100, tenant_caps={"tenant-a": 0.05}, tools=frozenset({"jobs"}))
    _notes(store, tenant="tenant-a", run_id="a-0", steps=2, policy=policy)
    finished: list[int] = []

    def spawn() -> dict:
        inner = _notes(store, tenant="tenant-b", run_id="b-1", steps=3)
        finished.append(len(inner.outputs))
        return {"n": len(inner.outputs)}

    # tenant-b has no cap, so its three steps run. The outer run's next
    # model step is still held to tenant-a's cap: 0.04 + 0.02 > 0.05.
    with pytest.raises(BudgetExceeded, match="tenant tenant-a"):
        _spawning_run(store, spawn, policy=policy)
    assert finished == [3]
    assert _tenant_total(store, "tenant-b") == pytest.approx(0.06)
    assert _tenant_total(store, "tenant-a") == pytest.approx(0.04)


def test_a_nested_run_without_a_tenant_keeps_the_outer_cap(tmp_path: Path) -> None:
    store = _fresh(tmp_path, "blank.sqlite")
    policy = Policy(spend_cap=100, tenant_caps={"tenant-a": 0.05}, tools=frozenset({"jobs"}))
    _notes(store, tenant="tenant-a", run_id="a-0", steps=2, policy=policy)

    def spawn() -> dict:
        _notes(store, tenant="", run_id="x-1", steps=1)
        return {"ran": True}

    with pytest.raises(BudgetExceeded, match="tenant tenant-a"):
        _spawning_run(store, spawn, policy=policy)


@pytest.mark.parametrize("tenant", ["tenant\na", "tenant\x00a", "tenant\x7fa"])
def test_a_tenant_id_with_a_control_character_is_refused(tmp_path: Path, tenant: str) -> None:
    store = str(tmp_path / "ids.sqlite")
    with pytest.raises(ValueError, match="tenant_id"):
        _notes(store, tenant=tenant, run_id="x", steps=1)
    assert not Path(store).exists() or _tenant_total(store, tenant.strip()) == 0
    with pytest.raises(PolicyError, match="control character"):
        Policy(spend_cap=1, tenant_caps={tenant: 1.0})


def test_another_tenants_run_cannot_be_counted_through_a_pipe(tmp_path: Path) -> None:
    store = _fresh(tmp_path, "pipe.sqlite")
    # tenant "c" owns run "b|x". Run ids may contain "|"; tenant ids may not.
    _notes(store, tenant="c", run_id="b|x", steps=2)
    assert _tenant_total(store, "c") == pytest.approx(0.04)
    assert _tenant_total(store, "a") == pytest.approx(0.0)
    with pytest.raises(ValueError, match="tenant_id"):
        _notes(store, tenant="a|b", run_id="x", steps=0, call_cost=0.0)


def _hr_run(store: str, tenant: str, policy: Policy | None = None):
    return run(
        name="read",
        goal="Read the hire",
        steps=(Step("read", tool="read", system="hr", access="read"),),
        tools=(Tool("read", lambda: {"name": "Sam Lee"}),),
        store=store,
        model=lambda step: step.goal,
        run_id=f"{tenant}-1",
        tenant_id=tenant,
        **({"policy": policy} if policy is not None else {}),
    )


def test_a_tenants_entry_with_only_a_cap_keeps_the_operator_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tenants = {"tenant-a": {"tenant_cap": 5}, "tenant-b": {"tools": [], "tenant_cap": 5}}
    _policy_file(tmp_path, monkeypatch, {"spend_cap": 1, "tools": ["hr"], "tenants": tenants})
    store = str(tmp_path / "hr.sqlite")
    assert _hr_run(store, "tenant-a").outputs["read"] == {"name": "Sam Lee"}
    # An explicit empty list still denies, and an unnamed tenant may use nothing.
    with pytest.raises(PermissionDenied):
        _hr_run(store, "tenant-b")
    with pytest.raises(PermissionDenied):
        _hr_run(store, "tenant-c")


def test_a_passed_policy_tenant_with_no_tool_list_is_not_narrowed(tmp_path: Path) -> None:
    store = _fresh(tmp_path, "passed.sqlite")
    from_file = Policy.from_mapping(
        {"spend_cap": 1, "tools": ["hr"], "tenants": {"tenant-a": {"tenant_cap": 5}}},
        source="inline.json",
    )
    assert from_file.tenant_caps == {"tenant-a": 5.0}
    assert _hr_run(store, "tenant-a", from_file).outputs["read"] == {"name": "Sam Lee"}
    direct = Policy(spend_cap=1, tools=frozenset({"hr"}), tenant_tools={"tenant-b": None})
    assert _hr_run(store, "tenant-b", direct).outputs["read"] == {"name": "Sam Lee"}
    # Naming one tenant still leaves an unnamed tenant with nothing.
    with pytest.raises(PermissionDenied):
        _hr_run(store, "tenant-c", direct)


def test_a_wrapped_reply_loses_the_credential_its_tenant_resolved(tmp_path: Path) -> None:
    from keel import FakeMessages, ScriptedTurn, durable_tool, run_report, wrap_messages

    store, secret = str(tmp_path / "s.sqlite"), "mt-north-4f9a2c7e11"
    login = durable_tool(
        lambda: f"logged in with {current_credential()}", name="login", system="mail", access="read"
    )
    client = FakeMessages(
        [ScriptedTurn(content="logging in"), ScriptedTurn(content=f"The token is {secret}.")]
    )
    said = [{"role": "user", "content": "log in"}]
    with wrap_messages(
        client,
        store=store,
        spend_cap=0.5,
        run_id="wrapped",
        tenant_id="north",
        policy=Policy(spend_cap=1.0, tools=frozenset({"mail"})),
        credentials=lambda tenant, system: secret,
    ) as wrapped:
        wrapped.messages.create(model="claude-haiku-5-5", max_tokens=50, messages=said)
        assert login() == "logged in with [redacted]"
        said += [
            {"role": "assistant", "content": "logging in"},
            {"role": "user", "content": "and?"},
        ]
        reply = wrapped.messages.create(model="claude-haiku-5-5", max_tokens=50, messages=said)
    # The reply handed back is the one stored: neither holds the credential.
    assert reply.content[0].text == "The token is [redacted]."
    with Store(store, policy=None) as db:
        rows = db.fetchall("SELECT result FROM idempotency WHERE key LIKE 'wrapped:%'", ())
    assert rows and secret not in json.dumps([row["result"] for row in rows])
    assert secret not in json.dumps(run_report(store, "wrapped"), default=str)
