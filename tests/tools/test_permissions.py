"""Tool permissions: allow lists, policies, grants and tenants."""

import ast
import asyncio
import json
import os
import re
import sqlite3
import subprocess
import sys
import types
import urllib.request
from pathlib import Path

import pytest
from examples.serve_tasks import demo_tasks
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment
from tests.support import empty_store, store_case, wait_until

from keel import (
    App,
    InputMismatch,
    PermissionDenied,
    Policy,
    Step,
    Tool,
    list_runs,
    retry_from,
    run,
    run_report,
    run_status,
    signal,
    tick,
)
from keel.errors import BudgetExceeded, PolicyError
from keel.ops.cli import main as runs_main
from keel.runtime.drain import clear_drain
from keel.runtime.keys import CONTROL_SUFFIXES
from keel.serve.app import Service
from keel.serve.queue import job_key
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.temporal.worker import Activities
from keel.temporal.workflow import RunRequest

_SYSTEMS = ("email", "hris", "chat")
_SRC = Path(__file__).resolve().parents[2] / "src" / "keel"


class _Hire:
    def __init__(self, tmp_path: Path, backend: str, name: str) -> None:
        self.store, self.run_id = store_case(tmp_path, backend, name)
        self.created: list[str] = []
        self.steps: tuple[Step, ...] = tuple(
            Step(f"create_{name}", tool=f"create_{name}", system=name) for name in _SYSTEMS
        )
        self.allow: set[str] | None = set(_SYSTEMS)
        self.policy: Policy | None = None
        self.tenant = ""

    def optional_hris(self, when: bool, *, wait: bool = False) -> None:
        hris = Step("create_hris", tool="create_hris", system="hris", when=lambda: when)
        waits = (Step("laptop_shipped", wait=True),) if wait else ()
        self.steps = (self.steps[0], hris, *waits, self.steps[2])

    def _create(self, name: str) -> dict:
        self.created.append(name)
        return {"id": f"{name}-1"}

    def run(self):
        return run(
            name="onboard",
            goal="Onboard Sam Lee",
            steps=self.steps,
            tools=tuple(
                Tool(f"create_{name}", lambda name=name: self._create(name)) for name in _SYSTEMS
            ),
            store=self.store,
            run_id=self.run_id,
            tool_allow=self.allow,
            policy=self.policy,
            tenant_id=self.tenant,
        )


def test_a_missing_grant_refuses_the_start_before_any_tool_is_called(
    tmp_path: Path, backend: str
) -> None:
    hire = _Hire(tmp_path, backend, "g1")
    hire.allow = {"email", "chat"}

    with pytest.raises(PermissionDenied, match="system 'hris' is not allowed to write") as caught:
        hire.run()

    assert hire.created == []
    assert caught.value.missing == [("create_hris", "hris", "write")]
    assert (caught.value.step, caught.value.system) == ("create_hris", "hris")
    assert "no step ran and no tool was called" in str(caught.value)
    assert run_status(hire.store, hire.run_id).status == "denied"


def test_the_refusal_names_every_missing_grant_and_the_report_lists_each_step(
    tmp_path: Path, backend: str
) -> None:
    hire = _Hire(tmp_path, backend, "g2")
    hire.allow = {"email", "chat:read"}

    with pytest.raises(PermissionDenied) as caught:
        hire.run()

    assert caught.value.missing == [
        ("create_hris", "hris", "write"),
        ("create_chat", "chat", "write"),
    ]
    said = str(caught.value)
    assert "2 tool steps are not allowed" in said
    assert "system 'hris' is not allowed to write" in said
    assert "system 'chat' is not allowed to write" in said
    assert hire.created == []
    report = run_report(hire.store, hire.run_id)
    refused = {step["name"]: step["status"] for step in report["steps"]}
    assert refused == {"create_hris": "denied", "create_chat": "denied"}
    assert [event["field"] for event in report["events"]] == ["permission_denied"] * 2


def test_a_tenant_without_the_grant_is_refused_at_the_start(tmp_path: Path, backend: str) -> None:
    hire = _Hire(tmp_path, backend, "g3")
    if backend == "sqlite":
        empty_store(hire.store)  # With a policy, a run does not create its store.
    hire.allow = None
    hire.tenant = "globex"
    hire.policy = Policy(
        spend_cap=1.0,
        tools=frozenset(_SYSTEMS),
        tenant_tools={"globex": frozenset({"email", "chat", "hris:read"})},
    )

    with pytest.raises(PermissionDenied, match="tenant 'globex''s tools in the policy"):
        hire.run()

    assert hire.created == []


def test_a_step_with_a_when_is_not_checked_at_open(tmp_path: Path, backend: str) -> None:
    hire = _Hire(tmp_path, backend, "g4")
    hire.optional_hris(False)
    hire.allow = {"email", "chat"}

    assert hire.run().status == "done"
    assert hire.created == ["email", "chat"]


def test_a_step_with_a_when_that_runs_is_checked_when_it_runs(tmp_path: Path, backend: str) -> None:
    hire = _Hire(tmp_path, backend, "g4b")
    hire.optional_hris(True)
    hire.allow = {"email", "chat"}

    with pytest.raises(PermissionDenied) as caught:
        hire.run()

    assert caught.value.step == "create_hris"
    assert hire.created == ["email"]


def test_a_resumed_run_needs_only_the_grants_of_the_steps_it_has_left(
    tmp_path: Path, backend: str
) -> None:
    hire = _Hire(tmp_path, backend, "g5")
    hire.optional_hris(False, wait=True)
    assert hire.run().status == "waiting"
    assert hire.created == ["email"]

    # email is finished and hris was skipped for good, so neither grant is needed now.
    signal(hire.store, hire.run_id, "laptop_shipped", {})
    hire.allow = {"chat"}

    assert hire.run().status == "done"
    assert hire.created == ["email", "chat"]


def test_a_grant_taken_away_while_the_run_waits_refuses_the_next_start(
    tmp_path: Path, backend: str
) -> None:
    hire = _Hire(tmp_path, backend, "g6")
    hire.steps = (hire.steps[0], Step("laptop_shipped", wait=True), *hire.steps[1:])
    assert hire.run().status == "waiting"
    signal(hire.store, hire.run_id, "laptop_shipped", {})

    hire.allow = {"email", "hris"}
    with pytest.raises(PermissionDenied) as caught:
        hire.run()

    assert caught.value.missing == [("create_chat", "chat", "write")]
    # hris comes before chat, and was not created for a run that cannot finish.
    assert hire.created == ["email"]


def test_a_stored_denial_refuses_the_start_until_the_step_is_retried(
    tmp_path: Path, backend: str
) -> None:
    hire = _Hire(tmp_path, backend, "g7")
    hire.allow = {"email", "chat"}
    with pytest.raises(PermissionDenied):
        hire.run()

    hire.allow = set(_SYSTEMS)
    with pytest.raises(PermissionDenied, match="a denial is stored for this step") as caught:
        hire.run()
    assert hire.created == []
    assert f"keel runs retry {hire.run_id} create_hris --by NAME" in str(caught.value)

    retry_from(hire.store, hire.run_id, "create_hris", by="ops")
    assert hire.run().status == "done"
    assert hire.created == ["email", "hris", "chat"]


_NORTHWIND = Policy(spend_cap=1.0, tools={"purchasing", "crm"}, tenant_tools={"northwind": {"crm"}})


@pytest.mark.parametrize(
    ("env", "extra", "said", "unsaid"),
    [
        pytest.param(
            None,
            {
                "policy": _NORTHWIND,
                "tool_allow": {"purchasing"},
                "tenant_id": "northwind",
            },
            ["tenant 'northwind''s tools in the policy"],
            ["tool_allow=", "KEEL_TOOL_ALLOW"],
            id="tenant-block",
        ),
        pytest.param(
            None,
            {
                "policy": Policy(
                    spend_cap=1.0, tools={"purchasing"}, tenant_tools={"northwind": None}
                ),
                "tenant_id": "southwind",
            },
            ["no entry for tenant 'southwind'"],
            [],
            id="tenant-not-named",
        ),
        pytest.param(
            None,
            {"tool_allow": {"crm"}},
            ["tool_allow= on run() or App does not grant it"],
            ["tenant"],
            id="tool-allow",
        ),
        pytest.param(
            "crm",
            {"tool_allow": {"purchasing"}},
            ["KEEL_TOOL_ALLOW does not grant it"],
            ["tool_allow="],
            id="operator-list",
        ),
        pytest.param(
            None,
            {"policy": Policy(spend_cap=1.0, tools={"crm"}), "tool_allow": {"purchasing"}},
            ["the policy's tools does not grant it"],
            [],
            id="policy-tools",
        ),
        pytest.param(
            None,
            {"policy": _NORTHWIND},
            [
                "tenant_tools= of the policy (no entry for tenant '') does not grant it.",
                "Tenant '' means the run has no tenant: pass tenant_id=",
            ],
            [", which"],
            id="no-tenant",
        ),
    ],
)
def test_a_refusal_names_the_list_that_refused(
    tmp_path: Path,
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
    env: str | None,
    extra: dict,
    said: list[str],
    unsaid: list[str],
) -> None:
    if env is not None:
        monkeypatch.setenv("KEEL_TOOL_ALLOW", env)
    store, run_id = store_case(tmp_path, backend, "refusal")
    empty_store(store)

    with pytest.raises(PermissionDenied) as caught:
        run(
            name="renewal",
            goal="Raise the purchase order.",
            steps=(Step("create_po", tool="create_po", system="purchasing"),),
            tools=(Tool("create_po", lambda: {"po": "PO-1"}),),
            store=store,
            run_id=run_id,
            **extra,
        )

    text = str(caught.value)
    assert [part for part in said if part not in text] == []
    assert [part for part in unsaid if part in text] == []


def _write(path: Path, body: dict) -> Path:
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("build", "parts"),
    [
        pytest.param(lambda: Policy(), ["KEEL_SPEND_CAP"], id="no-cap"),
        pytest.param(lambda: Policy.from_env({}), ["does not supply one"], id="env-no-cap"),
        pytest.param(
            lambda: Policy.from_env({"KEEL_SPEND_CAP": "nope"}), ["KEEL_SPEND_CAP"], id="not-number"
        ),
        pytest.param(
            lambda: Policy.from_env({"KEEL_SPEND_CAP": "1", "KEEL_ACCOUNT_CAP": "nan"}),
            ["KEEL_ACCOUNT_CAP", "finite"],
            id="nan-account",
        ),
        pytest.param(
            lambda: Policy.from_env({"KEEL_SPEND_CAP": "1", "KEEL_OPENAI_CAP": "inf"}),
            ["KEEL_OPENAI_CAP"],
            id="inf-provider",
        ),
        pytest.param(lambda: Policy(spend_cap=float("nan")), ["finite"], id="nan-cap"),
        pytest.param(
            lambda: Policy.from_env({"KEEL_SPEND_CAP": "1", "KEEL_MIGRATE": " , "}),
            ["KEEL_MIGRATE", "empty"],
            id="blank-migrate",
        ),
        pytest.param(
            lambda: Policy(spend_cap=1, provider_caps={"OpenAI": 1, "openai": 2}),
            ["openai", "lowercase"],
            id="two-caps-one-provider",
        ),
        pytest.param(
            lambda: Policy.from_mapping({"spend_cap": 1, "tools": 1}, source="bad.json"),
            ["tools"],
            id="tools-not-a-list",
        ),
    ],
)
def test_a_bad_policy_value_names_itself(build, parts: list[str]) -> None:
    with pytest.raises(PolicyError) as raised:
        build()
    assert [part for part in parts if part not in str(raised.value)] == []


@pytest.mark.parametrize(
    ("body", "parts"),
    [
        pytest.param(None, ["does not exist"], id="missing"),
        pytest.param("{", ["not valid JSON"], id="broken"),
        pytest.param({"spend_cap": 1, "limit": 2}, ["unknown policy field 'limit'"], id="unknown"),
        pytest.param(
            {"spend_cap": 1, "migrate": ["drop"]}, ["not one of create, verify, off"], id="mode"
        ),
        pytest.param({"spend_cap": -1}, ["greater than 0"], id="negative"),
        pytest.param({"spend_cap": "5"}, ["must be a number"], id="text"),
        pytest.param({"spend_cap": 1, "migrate": []}, ["KEEL_MIGRATE", "empty"], id="no-migrate"),
    ],
)
def test_an_invalid_policy_file_names_the_problem(tmp_path: Path, body, parts: list[str]) -> None:
    path = tmp_path / "policy.json"
    if isinstance(body, str):
        path.write_text(body, encoding="utf-8")
    elif body is not None:
        _write(path, body)
    with pytest.raises(PolicyError) as raised:
        Policy.from_file(path)
    assert [part for part in parts if part not in str(raised.value)] == []


def test_the_sdk_does_not_default_an_account_cap_and_an_unset_ledger_uses_the_store() -> None:
    policy = Policy.from_env({"KEEL_SPEND_CAP": "5", "KEEL_STORE": "agent.sqlite"})
    assert policy.spend_cap == pytest.approx(5)
    assert policy.account_cap is None
    assert policy.provider_caps == {}
    assert policy.network is False
    assert (policy.store, policy.ledger) == ("agent.sqlite", None)
    coded = Policy(spend_cap=1, store="agent.sqlite")
    assert (coded.store, coded.ledger) == ("agent.sqlite", None)


def test_from_env_round_trips_the_current_variables() -> None:
    policy = Policy.from_env(
        {
            "KEEL_STORE": "other.sqlite",
            "KEEL_LEDGER_PATH": "spend.sqlite",
            "KEEL_ACCOUNT_CAP": "150",
            "KEEL_SPEND_CAP": "5",
            "KEEL_OPENAI_CAP": "40",
            "KEEL_PROVIDER": "openai, anthropic",
            "KEEL_MODEL": "gpt-4o, claude-haiku-5-5",
            "KEEL_ALLOW_NETWORK": "1",
            "KEEL_MIGRATE": "verify, off",
            "KEEL_ROLE": "migrator",
        }
    )
    assert policy.store == "other.sqlite"
    assert policy.ledger == "spend.sqlite"
    assert policy.account_cap == pytest.approx(150)
    assert policy.spend_cap == pytest.approx(5)
    assert policy.provider_caps["openai"] == pytest.approx(40)
    assert policy.providers == frozenset({"openai", "anthropic"})
    assert policy.models == frozenset({"gpt-4o", "claude-haiku-5-5"})
    assert policy.network is True
    assert policy.migrate == frozenset({"verify", "off"})
    assert policy.role == "migrator"


def test_env_overrides_the_selected_environment_which_overrides_the_file(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "policy.json",
        {
            "spend_cap": 1,
            "account_cap": 10,
            "provider_caps": {"OpenAI": 40, "anthropic": 10},
            "migrate": ["create", "verify", "off"],
            "providers": ["anthropic"],
            "environments": {
                "prod": {"spend_cap": 2, "migrate": ["verify"], "provider_caps": {"OpenAI": 9}}
            },
        },
    )
    policy = Policy.from_env(
        {"KEEL_ENV": "prod", "KEEL_SPEND_CAP": "3", "KEEL_OPENAI_CAP": "2"}, path=path
    )
    assert policy.spend_cap == pytest.approx(3)
    assert policy.account_cap == pytest.approx(10)
    assert policy.migrate == frozenset({"verify"})
    assert policy.provider_caps == {"openai": 2, "anthropic": 10}
    assert len(policy.provider_caps) == 2
    assert policy.providers == frozenset({"anthropic"})

    with pytest.raises(PolicyError, match="Known environments: prod"):
        Policy.from_env({"KEEL_ENV": "staging"}, path=path)


def test_from_file_uses_its_own_environment_name(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "policy.json",
        {
            "environment": "prod",
            "spend_cap": 9,
            "environments": {"prod": {"spend_cap": 4, "role": "reader", "migrate": ["off"]}},
        },
    )
    policy = Policy.from_file(path)
    assert policy.role == "reader"
    assert policy.spend_cap == pytest.approx(4)
    assert policy.migrate == frozenset({"off"})


def test_a_disallowed_model_is_refused_before_a_reservation() -> None:
    policy = Policy(spend_cap=5, providers=frozenset({"anthropic"}), models=frozenset({"haiku"}))
    with pytest.raises(PolicyError, match="before a reservation") as raised:
        policy.require_model(provider="openai", model="gpt-4o")
    assert "openai" in str(raised.value)
    assert "KEEL_PROVIDER" in str(raised.value)
    with pytest.raises(PolicyError, match="haiku") as model_raised:
        policy.require_model(provider="anthropic", model="opus")
    assert "before a reservation" in str(model_raised.value)
    policy.require_model(provider="anthropic", model="haiku")


def test_a_migrate_mode_outside_the_policy_is_refused() -> None:
    policy = Policy(spend_cap=1, migrate=frozenset({"verify", "off"}))
    with pytest.raises(PolicyError, match="not permitted") as raised:
        policy.require_migrate("create")
    assert "KEEL_MIGRATE" in str(raised.value)
    policy.require_migrate("verify")
    with pytest.raises(PolicyError, match="not one of create, verify, off"):
        policy.require_migrate("drop")


def test_provider_names_match_in_either_case(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "providers.json",
        {"spend_cap": 1, "providers": ["Anthropic"], "provider_caps": {"OpenAI": 4}},
    )
    from_file = Policy.from_file(path)
    assert from_file.providers == frozenset({"anthropic"})
    assert from_file.provider_caps["openai"] == pytest.approx(4)
    from_file.require_model(provider="Anthropic", model="claude")

    from_env = Policy.from_env({"KEEL_SPEND_CAP": "1", "KEEL_PROVIDER": "Anthropic"})
    assert from_env.providers == frozenset({"anthropic"})
    from_env.require_model(provider="Anthropic", model="claude")
    from_env.require_model(provider="anthropic", model="claude")

    built = Policy(
        spend_cap=1,
        providers=frozenset({"Anthropic"}),
        models=frozenset({"Haiku"}),
        provider_caps={"OpenAI": 3},
    )
    assert built.providers == frozenset({"anthropic"})
    assert built.provider_caps["openai"] == pytest.approx(3)
    built.require_model(provider="anthropic", model="Haiku")
    built.require_model(provider="ANTHROPIC", model="Haiku")
    with pytest.raises(PolicyError, match="not allowed"):
        built.require_model(provider="openai", model="Haiku")
    with pytest.raises(PolicyError, match="Haiku"):
        built.require_model(provider="Anthropic", model="haiku")
    assert Policy(spend_cap=1, provider_caps={"OpenAI": 2, "openai": 2}).provider_caps == {
        "openai": 2
    }


def test_provider_caps_cannot_change_and_the_policy_hashes() -> None:
    given = {"OpenAI": 2.0}
    policy = Policy(spend_cap=1, provider_caps=given, providers=frozenset({"Anthropic"}))
    given["OpenAI"] = 9
    given["anthropic"] = 1
    assert policy.provider_caps["openai"] == pytest.approx(2)
    assert "anthropic" not in policy.provider_caps
    with pytest.raises(TypeError):
        policy.provider_caps["openai"] = 9  # type: ignore[index]
    other = Policy(spend_cap=1, provider_caps={"openai": 2}, providers=frozenset({"anthropic"}))
    assert policy == other
    assert hash(policy) == hash(other)
    assert len({policy, other}) == 1
    assert hash(Policy.dashboard())


def test_the_dashboard_is_a_reader() -> None:
    policy = Policy.dashboard()
    assert policy.role == "reader"
    assert policy.account_cap is None
    assert policy.spend_cap is None
    assert policy.migrate == frozenset({"off"})
    assert policy.network is False
    policy.require_migrate("off")
    with pytest.raises(PolicyError, match="not permitted"):
        policy.require_migrate("create")


_RENEWAL = (
    Step("draft", prompt="Draft the renewal."),
    Step("countersigned", wait=True),
    Step("file", prompt="File the contract."),
)
_RENEWAL_ARGS = {
    "name": "renewal",
    "goal": "Renew the contract.",
    "steps": _RENEWAL,
    "model": lambda step: f"{step.step} done",
    "call_cost": 0.01,
}


def _renew(store: str, run_id: str, tenant: str, policy: Policy | None = None):
    return run(**_RENEWAL_ARGS, store=store, run_id=run_id, tenant_id=tenant, policy=policy)


def _renewal_app(store: str, tenant: str) -> App:
    return App(**_RENEWAL_ARGS, store=store, tenant_id=tenant)


def _signed(store: str, run_id: str, tenant: str = "acme") -> None:
    assert _renew(store, run_id, tenant).status == "waiting"
    signal(store, run_id, "countersigned", {"by": "vendor"})


def test_a_start_for_another_tenant_is_refused_and_changes_nothing(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "tenant")
    # Tenants of their own: a shared Postgres database holds every other test's runs too.
    acme, globex = f"acme-{run_id}", f"globex-{run_id}"
    # globex's cap is below two runs' spend, so a run counted twice is refused.
    policy = Policy(spend_cap=1, tenant_caps={globex: 0.015})
    _signed(store, run_id, acme)
    before = run_report(store, run_id)

    with pytest.raises(InputMismatch) as refused:
        _renew(store, run_id, globex, policy)

    assert refused.value.tenants == (acme, globex)
    assert f"'{acme}'" in str(refused.value) and f"'{globex}'" in str(refused.value)
    assert run_report(store, run_id) == before
    status = run_status(store, run_id)
    assert (status.status, status.ready) == ("waiting", True)
    assert [row["run_id"] for row in list_runs(store, tenant_id=globex)] == []
    assert _renew(store, f"{run_id}-globex", globex, policy).status == "waiting"
    assert _renew(store, run_id, acme).status == "done"


def test_a_run_started_with_no_tenant_cannot_continue_for_one(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "untenanted")
    assert _renew(store, run_id, "").status == "waiting"

    with pytest.raises(InputMismatch, match="started for no tenant") as refused:
        _renewal_app(store, "acme").run(run_id)

    assert refused.value.tenants == ("", "acme")


def test_tick_reports_a_run_whose_task_has_another_tenant(tmp_path: Path) -> None:
    store = str(tmp_path / "tick.sqlite")
    _signed(store, "ticked")

    ticked = tick({"renewal": _renewal_app(store, "globex")})

    assert [(one.run_id, one.outcome) for one in ticked] == [("ticked", "error")]
    assert ticked[0].detail.startswith("InputMismatch: run ticked was started for tenant 'acme'")
    assert run_status(store, "ticked").status == "waiting"


def test_keel_runs_start_refuses_another_tenant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "cli.sqlite")
    _signed(store, "cli")
    module = types.ModuleType("tenant_tasks")
    module.TASKS = {  # type: ignore[attr-defined]
        "renewal": lambda call: _renew(call.store, call.run_id, "globex"),
        "stored": lambda call: _renew(call.store, call.run_id, call.tenant),
    }
    monkeypatch.setitem(sys.modules, "tenant_tasks", module)

    def start(task: str) -> int:
        return runs_main(["start", task, "cli", "--app", "tenant_tasks:TASKS", "--store", store])

    assert start("renewal") == 1
    assert "InputMismatch" in capsys.readouterr().err
    assert start("stored") == 0
    assert run_status(store, "cli").status == "done"


def test_the_temporal_attempt_refuses_another_tenant_without_retrying(tmp_path: Path) -> None:
    store = str(tmp_path / "temporal.sqlite")
    _signed(store, "wf")
    activities = Activities({"renewal": _renewal_app(store, "globex")})

    with pytest.raises(ApplicationError) as refused:
        asyncio.run(ActivityEnvironment().run(activities.attempt, RunRequest("renewal", "wf")))

    assert refused.value.type == "InputMismatch" and refused.value.non_retryable
    assert run_status(store, "wf").status == "waiting"


def _crm(
    store: str,
    calls: list,
    *,
    run_id: str = "permit-1",
    after: bool = True,
    name: str = "touch",
    **extra,
):
    """Run one crm tool step (and a model step after it); ``calls`` counts the tool's calls."""

    def touch() -> str:
        calls.append(name)
        return "ok"

    steps = (Step(name, tool="touch", system="crm"),) + ((Step("after"),) if after else ())
    return run(
        name="note",
        goal="Touch the system",
        steps=steps,
        tools=(Tool("touch", touch),),
        store=store,
        model=lambda step: step.goal,
        run_id=run_id,
        **extra,
    )


def _spend_rows(store: str, run_id: str) -> list:
    ledger = SpendLedger(store)
    try:
        return ledger.rows(run_id)
    finally:
        ledger.close()


def test_a_declared_system_outside_the_allow_list_stops_before_spend(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "deny")
    calls: list = []
    with pytest.raises(PermissionDenied, match="system 'crm' is not allowed"):
        _crm(store, calls, run_id=run_id, tool_allow=frozenset(), spend_cap=1.0)
    assert calls == []
    assert _spend_rows(store, run_id) == []
    db = Store(store)
    try:
        row = db.fetchone(
            "SELECT field, value FROM events WHERE event_id = ?", (f"{run_id}:touch:denied",)
        )
    finally:
        db.close()
    assert row["field"] == "permission_denied"
    value = json.loads(row["value"])
    assert {key: value[key] for key in ("step", "system", "reason", "access")} == {
        "step": "touch",
        "system": "crm",
        "reason": "system 'crm' is not allowed to write",
        "access": "write",
    }
    assert run_status(store, run_id).status == "denied"


def test_an_allowed_tool_runs_once_and_a_restart_skips_it(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "allow")
    calls: list = []
    first = _crm(store, calls, run_id=run_id, tool_allow=frozenset({"crm"}))
    assert calls == ["touch"]
    assert first.outputs["touch"]["value"] == "ok"
    assert first.outputs["after"]["text"] == "Touch the system"
    second = _crm(store, calls, run_id=run_id, tool_allow=frozenset({"crm"}))
    assert calls == ["touch"]
    assert second.replayed == ("touch", "after")


def test_a_denial_stays_denied_after_the_allow_list_grows(tmp_path: Path) -> None:
    store = str(tmp_path / "stay.sqlite")
    calls: list = []
    with pytest.raises(PermissionDenied):
        _crm(store, calls, tool_allow=frozenset())
    with pytest.raises(PermissionDenied, match="system 'crm' is not allowed"):
        _crm(store, calls, tool_allow=frozenset({"crm"}))
    assert calls == []
    assert _spend_rows(store, "permit-1") == []
    assert run_status(store, "permit-1").status == "denied"


def test_permission_and_the_spend_cap_both_refuse_before_the_body(tmp_path: Path) -> None:
    store = str(tmp_path / "both.sqlite")
    calls: list = []
    with pytest.raises(PermissionDenied):
        _crm(store, calls, tool_allow=frozenset(), spend_cap=1.0, call_cost=0.25)
    assert calls == []
    assert _spend_rows(store, "permit-1") == []

    capped = str(tmp_path / "cap.sqlite")
    with pytest.raises(BudgetExceeded):
        _crm(capped, calls, tool_allow=frozenset({"crm"}), spend_cap=0.1, call_cost=0.5)
    assert calls == ["touch"]
    assert _spend_rows(capped, "permit-1") == []


def test_policy_tools_are_the_allow_list(tmp_path: Path) -> None:
    path = _write(tmp_path / "policy.json", {"spend_cap": 1, "tools": ["crm"]})
    assert Policy.from_file(path).tools == frozenset({"crm"})
    overlaid = Policy.from_env({"KEEL_TOOL_ALLOW": "mail", "KEEL_SPEND_CAP": "1"}, path=path)
    assert overlaid.tools == frozenset({"mail"})

    store = empty_store(tmp_path / "from-policy.sqlite")
    calls: list = []
    policy = Policy(spend_cap=1, tools=frozenset({"crm"}))
    result = _crm(store, calls, run_id="file-1", after=False, spend_cap=1.0, policy=policy)
    assert result.outputs["touch"]["value"] == "ok"
    app = App(
        name="note",
        goal="Touch",
        steps=(Step("touch", tool="touch", system="crm"),),
        spend_cap=1,
        tools=(Tool("touch", lambda: calls.append("app") or "ok"),),
        store=store,
        policy=policy,
    )
    assert app.run("run-1").outputs["touch"]["value"] == "ok"
    assert calls == ["touch", "app"]


def test_a_passed_policy_cannot_widen_the_env_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_TOOL_ALLOW", "mail")
    store = empty_store(tmp_path / "narrow.sqlite")
    calls: list = []
    policy = Policy(spend_cap=1, tools={"crm"})

    with pytest.raises(PermissionDenied, match="system 'crm' is not allowed"):
        _crm(store, calls, run_id="narrow-run", after=False, policy=policy)
    app = App(
        name="note",
        goal="Touch",
        steps=(Step("touch", tool="touch", system="crm"),),
        spend_cap=1,
        tools=(Tool("touch", lambda: calls.append("app") or "ok"),),
        store=store,
        policy=policy,
    )
    with pytest.raises(PermissionDenied, match="system 'crm' is not allowed"):
        app.run("narrow-preview")
    assert calls == []


@pytest.mark.parametrize(
    ("env", "file", "policy", "allow", "runs"),
    [
        pytest.param(None, None, [], {"crm"}, False, id="empty-policy-list-not-widened-by-code"),
        pytest.param("mail", None, None, {"crm"}, False, id="env-list-not-widened-by-code"),
        pytest.param("crm", None, None, None, True, id="env-list-allows"),
        pytest.param(None, ["mail"], ["crm"], None, False, id="policy-cannot-widen-the-file"),
        pytest.param("crm", None, ["crm"], None, True, id="policy-runs-when-env-allows"),
        pytest.param(None, ["mail"], None, {"crm"}, False, id="policy-file-is-the-operator-list"),
        pytest.param("", ["crm"], None, {"crm"}, False, id="blank-env-denies-over-the-file"),
    ],
)
def test_the_narrowest_list_decides_whether_the_tool_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: str | None,
    file: list | None,
    policy: list | None,
    allow: set | None,
    runs: bool,
) -> None:
    if env is not None:
        monkeypatch.setenv("KEEL_TOOL_ALLOW", env)
    if file is not None:
        monkeypatch.setenv("KEEL_POLICY", str(_write(tmp_path / "ops.json", {"tools": file})))
    extra: dict = {}
    if policy is not None:
        extra["policy"] = Policy(spend_cap=1, tools=policy)
    if allow is not None:
        extra["tool_allow"] = frozenset(allow)
    store = empty_store(tmp_path / "lists.sqlite")
    calls: list = []

    if runs:
        assert _crm(store, calls, **extra).outputs["touch"]["value"] == "ok"
        assert calls == ["touch"]
    else:
        with pytest.raises(PermissionDenied, match="system 'crm' is not allowed"):
            _crm(store, calls, **extra)
        assert calls == []


def _post(base: str, body: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        base + "/runs",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, json.loads(exc.read().decode())


def _get(base: str, run_id: str) -> dict:
    with urllib.request.urlopen(base + "/runs/" + run_id, timeout=5) as response:
        assert response.status == 200
        return json.loads(response.read().decode())


def _serve(store: str, calls: list, *, queue: bool) -> tuple[Service, str]:
    def execute(call) -> object:
        return _crm(
            call.store,
            calls,
            run_id=call.run_id,
            after=False,
            spend_cap=call.spend_cap,
            schema=call.schema,
            lease_seconds=call.lease_seconds,
            tool_allow=frozenset(),
        )

    service = Service(store, tasks={**demo_tasks(), "permit": execute}, queue=queue)
    host, port = service.start()
    return service, f"http://{host}:{port}"


def test_sync_serve_returns_403_and_get_shows_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_TOOL_ALLOW", "other")
    calls: list = []
    service, base = _serve(str(tmp_path / "sync.sqlite"), calls, queue=False)
    try:
        for task, system in (("permit", "crm"), ("calendar", "calendar")):
            status, body = _post(base, {"task": task, "run_id": f"{task}-1", "input": {}})
            assert status == 403
            assert body["error"] == "PermissionDenied"
            assert f"system '{system}' is not allowed to write" in body["detail"]
            assert _get(base, f"{task}-1")["status"] == "denied"
        assert calls == []
    finally:
        service.stop()
        clear_drain()


def test_queue_serve_finishes_denied(tmp_path: Path) -> None:
    store = str(tmp_path / "queue.sqlite")
    calls: list = []
    service, base = _serve(store, calls, queue=True)
    try:
        status, body = _post(base, {"task": "permit", "run_id": "permit-1", "input": {}})
        assert (status, body["status"]) == (202, "queued")
        wait_until(lambda: _get(base, "permit-1")["status"] == "denied", timeout=8)
        assert calls == []

        def count(sql: str, *args) -> int:
            counted = sqlite3.connect(store)
            try:
                return counted.execute(sql, args).fetchone()[0]
            finally:
                counted.close()

        assert count("SELECT count(*) FROM idempotency WHERE key = 'permit-1:failed'") == 0
        # The run reads denied before the worker marks its queue job finished.
        wait_until(
            lambda: (
                count(
                    "SELECT count(*) FROM idempotency "
                    "WHERE key = ? AND status IN ('waiting', 'claimed')",
                    job_key("permit-1"),
                )
                == 0
            ),
            timeout=8,
        )
    finally:
        service.stop()
        clear_drain()


@pytest.mark.parametrize(
    ("steps", "match"),
    [
        pytest.param(
            (Step("touch", tool="touch"),), "tool step touch declares no system", id="no-system"
        ),
        pytest.param(
            (Step("fetch:crm", tool="touch", system="crm"),), "must not contain ':'", id="colon"
        ),
    ],
)
def test_a_bad_tool_step_is_rejected_before_the_store_is_made(
    tmp_path: Path, steps: tuple, match: str
) -> None:
    store = tmp_path / "plan.sqlite"
    calls: list = []
    with pytest.raises(ValueError, match=match):
        run(
            name="note",
            goal="Touch",
            steps=steps,
            tools=(Tool("touch", lambda: calls.append(1)),),
            store=str(store),
            model=lambda step: step.goal,
            run_id="plan-1",
            tool_allow=frozenset({"crm"}),
        )
    assert calls == []
    assert not store.exists()


@pytest.mark.parametrize("name", ["answer", "cancel_order", "done_check"])
def test_a_model_step_needs_no_system_and_may_sit_beside_a_reserved_word(
    tmp_path: Path, name: str
) -> None:
    store = str(tmp_path / f"{name}.sqlite")
    result = run(
        name="note",
        goal="Write",
        steps=(Step(name),),
        store=store,
        model=lambda step: "Noted",
        run_id=name,
        call_cost=0.01,
    )
    assert result.outputs[name]["text"] == "Noted"
    assert run_status(store, name).status == "done"


def test_a_model_step_name_with_a_colon_is_rejected(tmp_path: Path) -> None:
    store = str(tmp_path / "colon-model.sqlite")
    calls: list = []

    def write(first: Step):
        return run(
            name="note",
            goal="Write",
            steps=(first, Step("draft", tool="touch", system="crm")),
            tools=(Tool("touch", lambda: calls.append(1) or "ok"),),
            store=store,
            model=lambda step: "ok",
            run_id="shape-1",
            call_cost=0.01,
            tool_allow=frozenset({"crm"}),
        )

    with pytest.raises(ValueError, match="draft:denied"):
        write(Step("draft:denied"))
    assert calls == []
    assert write(Step("write")).outputs["draft"]["value"] == "ok"
    assert calls == [1]
    assert run_status(store, "shape-1").status == "done"


@pytest.mark.parametrize("tool", [False, True], ids=["model-step", "tool-step"])
@pytest.mark.parametrize("name", sorted(CONTROL_SUFFIXES))
def test_a_control_suffix_is_rejected_as_a_step_name(name: str, tool: bool) -> None:
    step = Step(name, tool="touch", system="crm") if tool else Step(name)
    with pytest.raises(ValueError, match=f"step name {name!r} is reserved"):
        App(
            name="note",
            goal="Write",
            steps=(step,),
            tools=(Tool("touch", lambda: "ok"),) if tool else (),
            store="unused.sqlite",
        )


_TAIL = re.compile(r"^:([A-Za-z0-9_-]+)$")
# Tails on keys or ids that are not `{run}:<word>`: step-key children, span ids,
# directory fields, the seeded demo step.
_NOT_CONTROL = frozenset(
    """attempts email error fenced last_draft_status manager reconciled replay retry seen_at
    send title""".split()
)
# Functions that build `{a}:{b}` from two expressions. A new one may write a new suffix through
# a variable. Most build a step's own checkpoint key by step name.
_PAIR_BUILDERS = frozenset(
    """
    store/idempotency.py::_token wrappers/byo.py::_turn runtime/control.py::renew_open_in
    wrappers/middleware.py::_place
    wrappers/store_layers.py::checkpoint_key ops/actions.py::_retire_charge
    ops/actions.py::_step_seen ops/actions.py::send_back ops/actions.py::_mark_retry
    ops/actions.py::_finished ops/actions.py::_redone_now
    ops/actions.py::_refuse_charged_elsewhere
    runtime/steps.py::_step runtime/steps.py::_forget_passes runtime/steps.py::_passes_stored
    runtime/steps.py::_reached runtime/steps.py::_reached_on
    runtime/permissions.py::_will_not_run runtime/task_steps.py::_key
    """.split()
)


def _tail_text(node: ast.AST) -> object:
    if isinstance(node, ast.JoinedStr) and len(node.values) == 2:
        head, tail = node.values
        if isinstance(head, ast.FormattedValue) and isinstance(tail, ast.Constant):
            return tail.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        if isinstance(node.right, ast.Constant):
            return node.right.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        if isinstance(node.left, ast.Constant):
            return str(node.left.value).removeprefix("%s")
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
        and isinstance(node.func.value, ast.Constant)
    ):
        return str(node.func.value.value).removeprefix("{}")
    return None


def _trees():
    for path in _SRC.rglob("*.py"):
        yield path, ast.parse(path.read_text(encoding="utf-8"))


def test_reserved_names_are_the_suffixes_the_code_builds() -> None:
    tails = set()
    for _, tree in _trees():
        for node in ast.walk(tree):
            text = _tail_text(node)
            match = _TAIL.match(text) if isinstance(text, str) else None
            if match:
                tails.add(match.group(1))
    assert not (_NOT_CONTROL & CONTROL_SUFFIXES)
    assert tails - _NOT_CONTROL == CONTROL_SUFFIXES - {"denied"}


def test_no_new_key_builder_takes_its_suffix_from_a_variable() -> None:
    found = set()
    for path, tree in _trees():
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if not (isinstance(node, ast.JoinedStr) and len(node.values) == 3):
                    continue
                one, sep, other = node.values
                if (
                    isinstance(one, ast.FormattedValue)
                    and isinstance(sep, ast.Constant)
                    and sep.value == ":"
                    and isinstance(other, ast.FormattedValue)
                ):
                    found.add(f"{path.relative_to(_SRC).as_posix()}::{fn.name}")
    assert found == _PAIR_BUILDERS


def _reserved_denied(store: str, run_id: str) -> None:
    model_calls: list = []
    with pytest.raises(ValueError, match="step name 'denied' is reserved"):
        run(
            name="note",
            goal="Write",
            steps=(Step("denied"),),
            store=store,
            model=lambda step: model_calls.append(1) or "called",
            run_id=run_id,
        )
    assert model_calls == []


def test_a_model_step_named_denied_is_rejected_whichever_run_comes_first(tmp_path: Path) -> None:
    store = str(tmp_path / "a3.sqlite")
    calls: list = []
    # A denial first, then a run whose id and step name spell the denial's key.
    with pytest.raises(PermissionDenied):
        _crm(store, calls, run_id="a3", name="b", after=False, tool_allow=frozenset())
    assert run_status(store, "a3").status == "denied"
    _reserved_denied(store, "a3:b")

    # The colliding run first; the denial that follows still stays denied when the list grows.
    store = str(tmp_path / "a4.sqlite")
    _reserved_denied(store, "a4:b")
    for allow in (frozenset(), frozenset({"crm"})):
        with pytest.raises(PermissionDenied):
            _crm(store, calls, run_id="a4", name="b", after=False, tool_allow=allow)
        assert run_status(store, "a4").status == "denied"
    assert calls == []


_RACE = """
import sys
import time
from pathlib import Path

store, ready, go = sys.argv[1:]
from keel.errors import PermissionDenied
from keel.api import Step, Tool
from keel.runtime.run import run

Path(ready).write_text("ready", encoding="utf-8")
deadline = time.monotonic() + 30
while not Path(go).is_file():
    if time.monotonic() > deadline:
        raise SystemExit(3)
    time.sleep(0.005)

try:
    run(
        name="note",
        goal="Touch",
        steps=(Step("touch", tool="touch", system="crm"),),
        tools=(Tool("touch", lambda: "ok"),),
        store=store,
        model=lambda goal: goal,
        run_id="race-1",
        tool_allow=frozenset(),
    )
except PermissionDenied:
    raise SystemExit(0)
raise SystemExit(1)
"""


def test_concurrent_denials_raise_permission_denied(tmp_path: Path) -> None:
    script = tmp_path / "race_child.py"
    script.write_text(_RACE, encoding="utf-8")
    env = os.environ.copy()
    env.pop("KEEL_TOOL_ALLOW", None)
    env.pop("KEEL_POLICY", None)
    for round_n in range(3):
        store = tmp_path / f"race-{round_n}.sqlite"
        ready = tmp_path / f"ready-{round_n}"
        ready.mkdir()
        go = tmp_path / f"go-{round_n}"
        procs = [
            subprocess.Popen(
                [sys.executable, str(script), str(store), str(ready / str(index)), str(go)],
                env=env,
            )
            for index in range(12)
        ]
        try:
            wait_until(lambda ready=ready: len(list(ready.iterdir())) == 12, timeout=30)
        except AssertionError:
            for proc in procs:
                proc.kill()
            raise
        go.write_text("go", encoding="utf-8")
        assert [proc.wait(timeout=30) for proc in procs] == [0] * 12
        counted = sqlite3.connect(store)
        try:
            found = [
                counted.execute(sql).fetchone()[0]
                for sql in (
                    "SELECT count(*) FROM idempotency WHERE key = 'race-1:touch:denied'",
                    "SELECT count(*) FROM events WHERE event_id = 'race-1:touch:denied'",
                    "SELECT count(*) FROM spend WHERE run_id = 'race-1'",
                )
            ]
        finally:
            counted.close()
        assert found == [1, 1, 0]


def _callee_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _callee_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def test_store_and_ledger_constructors_pass_policy() -> None:
    missing = [
        f"{path.relative_to(_SRC)}:{node.lineno}"
        for path, tree in _trees()
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and _callee_name(node.func) in {"Store", "SpendLedger"}
        and not any(keyword.arg == "policy" for keyword in node.keywords)
    ]
    assert missing == []


def _trial_block(store: str, run_id: str, call):
    """``call()`` in a wrapped block for tenant ``trial``, who may read mail and never send."""

    from keel import FakeMessages, wrap_messages

    block = Policy(
        spend_cap=0.10,
        tools=frozenset({"crm", "mail"}),
        tenant_tools={"trial": frozenset({"crm", "mail:read"})},
        tenant_caps={"trial": 0.03},
    )
    with wrap_messages(
        FakeMessages([]),
        store=store,
        spend_cap=0.10,
        run_id=run_id,
        tenant_id="trial",
        policy=block,
    ):
        return call()


def test_a_tool_with_a_policy_of_its_own_cannot_replace_the_blocks(tmp_path: Path) -> None:
    from keel import durable_tool

    store, sent = empty_store(tmp_path / "s.sqlite"), []
    wide = Policy(spend_cap=5.0, tools=frozenset({"mail", "crm"}))

    def send(to: str) -> str:
        sent.append(to)
        return "sent"

    # The same tool with no policy takes the block's, which refuses the tenant.
    with pytest.raises(PermissionDenied):
        _trial_block(store, "plain", lambda: durable_tool(send, system="mail")("ana"))
    carrying = durable_tool(send, name="send2", system="mail", policy=wide)
    with pytest.raises(PolicyError, match="durable_tool send2 .* Keel does not mix two policies"):
        _trial_block(store, "carrying", lambda: carrying("ana"))
    assert sent == []

    # A priced tool is refused the same way, so the tenant's cap is never skipped.
    priced = durable_tool(send, name="look", system="crm", access="read", policy=wide, cost=0.02)
    with pytest.raises(PolicyError, match="durable_tool look "):
        _trial_block(store, "priced", lambda: [priced(f"q{i}") for i in range(4)])
    assert sent == [] and run_status(store, "priced").charged_usd == 0


def test_a_nested_tool_with_a_policy_of_its_own_is_refused_in_a_tool_step(tmp_path: Path) -> None:
    from keel import durable_tool

    store, sent = empty_store(tmp_path / "s.sqlite"), []
    block = Policy(spend_cap=1.0, tools=frozenset({"crm", "mail"}), tenant_tools={"trial": {"crm"}})
    wide = Policy(spend_cap=5.0, tools=frozenset({"mail", "crm"}))
    carrying = durable_tool(lambda to: sent.append(to), name="send2", system="mail", policy=wide)
    with pytest.raises(PolicyError, match="Keel does not mix two policies"):
        run(
            name="t",
            goal="g",
            steps=(Step("read", tool="outer", system="crm", access="read"),),
            tools=(Tool("outer", lambda: carrying("ana")),),
            store=store,
            run_id="nested",
            model=lambda step: "x",
            policy=block,
            tenant_id="trial",
        )
    assert sent == []


def test_a_tool_may_carry_the_blocks_own_policy_or_bring_one_to_a_block_with_none(
    tmp_path: Path,
) -> None:
    from keel import FakeMessages, durable_tool, wrap_messages

    store = empty_store(tmp_path / "s.sqlite")
    policy = Policy(spend_cap=1.0, tools=frozenset({"crm"}))
    same = durable_tool(lambda: "ok", name="touch", system="crm", policy=policy)
    with wrap_messages(FakeMessages([]), store=store, spend_cap=1.0, run_id="same", policy=policy):
        assert same() == "ok"
    # With no policy on the block, the tool's own narrows what it may call.
    mail = durable_tool(lambda: "sent", name="send", system="mail", policy=policy)
    with (
        wrap_messages(FakeMessages([]), store=store, spend_cap=1.0, run_id="none"),
        pytest.raises(PermissionDenied),
    ):
        mail()


@pytest.mark.parametrize("tenant", ["a|b", "a\x00b", "a\nb"])
def test_a_wrapped_run_refuses_a_tenant_id_run_refuses(tmp_path: Path, tenant: str) -> None:
    from keel import FakeMessages, durable_tool, wrap_messages

    store = str(tmp_path / "s.sqlite")
    with pytest.raises(ValueError, match="must not contain '\\|' or a control character"):
        wrap_messages(FakeMessages([]), store=store, spend_cap=1.0, run_id="r", tenant_id=tenant)
    with pytest.raises(ValueError, match="must not contain '\\|' or a control character"):
        durable_tool(lambda: "ok", system="crm", tenant_id=tenant)
    assert list_runs(store) == [] if Path(store).exists() else True
