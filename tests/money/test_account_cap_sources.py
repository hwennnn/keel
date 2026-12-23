"""Where an account cap can be given, and which one holds.

One rule (``keel.spend.guard.account_cap_for``): every account cap that was given holds, so
the smallest refuses, and the built-in $10 holds only when none was given. A refusal names the
cap, says where it was given and how to change it.
"""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from tests.support import empty_store

import keel
from keel import (
    App,
    BudgetExceeded,
    Cap,
    FakeMessages,
    Policy,
    ScriptedTurn,
    Step,
    durable_tool,
    start_run,
    tick,
    wrap_messages,
)
from keel.runtime.tasks import Call, call_task
from keel.spend.caps import FROM_SERVER, cap_parts, cap_source, holding_account_cap
from keel.spend.guard import DEFAULT_ACCOUNT_CAP, SpendGuard, account_cap_for
from keel.testing import fake_clock

HI = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def _nothing_set(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("KEEL_ACCOUNT_CAP", "KEEL_POLICY", "KEEL_ENV"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def store(tmp_path: Path) -> str:
    # Created first: with a policy a run does not create its store.
    return empty_store(tmp_path / "s.sqlite")


def _spend(store: str, run_id: str, cost: float = 6.0, **more: Any) -> Any:
    return keel.run(
        name="note",
        goal="g",
        steps=(Step("answer"),),
        model=lambda step: "hi",
        store=store,
        run_id=run_id,
        **{"call_cost": cost, "spend_cap": 100, **more},
    )


def _policy_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **rules: Any) -> None:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(rules), encoding="utf-8")
    monkeypatch.setenv("KEEL_POLICY", str(path))


def _function(call: Call) -> Any:
    """A task that forgets ``call.account_cap``: the server's cap has to hold it anyway."""

    return _spend(call.store, call.run_id)


def _app(store: str) -> App:
    return App(
        name="note",
        goal="g",
        steps=[Step("answer")],
        model=lambda step: "hi",
        call_cost=6.0,
        spend_cap=100,
        store=store,
    )


def _from_variable(store: str, tmp_path: Path, patch: pytest.MonkeyPatch, cap: float) -> Any:
    patch.setenv("KEEL_ACCOUNT_CAP", str(cap))
    return lambda run_id: _spend(store, run_id)


def _from_file(store: str, tmp_path: Path, patch: pytest.MonkeyPatch, cap: float) -> Any:
    _policy_file(tmp_path, patch, account_cap=cap)
    return lambda run_id: _spend(store, run_id)


def _from_policy(store: str, tmp_path: Path, patch: pytest.MonkeyPatch, cap: float) -> Any:
    policy = Policy(spend_cap=100, account_cap=cap)
    return lambda run_id: _spend(store, run_id, policy=policy)


def _from_argument(store: str, tmp_path: Path, patch: pytest.MonkeyPatch, cap: float) -> Any:
    return lambda run_id: _spend(store, run_id, account_cap=cap)


def _from_server(task: Callable[[str], Any]) -> Any:
    def given(store: str, tmp_path: Path, patch: pytest.MonkeyPatch, cap: float) -> Any:
        def start(run_id: str) -> Any:
            call = Call(store=store, run_id=run_id, input={}, spend_cap=100, account_cap=cap)
            return call_task(task(store), call)

        return start

    return given


SOURCES = {
    "environment": (
        _from_variable,
        "KEEL_ACCOUNT_CAP",
        "set in the environment: change KEEL_ACCOUNT_CAP there",
    ),
    "policy file": (
        _from_file,
        "account_cap",
        "from the KEEL_POLICY file: change account_cap there",
    ),
    "policy": (_from_policy, "account_cap", "from the policy: change its account_cap"),
    "argument": (_from_argument, "account_cap", "passed as account_cap=: change it there"),
    "server, a function": (
        _from_server(lambda store: _function),
        "account_cap",
        "given to the command or server that started the run: change its --account-cap",
    ),
    "server, an App": (
        _from_server(_app),
        "account_cap",
        "given to the command or server that started the run: change its --account-cap",
    ),
}


@pytest.mark.parametrize("source", SOURCES)
def test_a_given_cap_replaces_the_default_and_the_refusal_names_it(
    source: str, store: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given, name, change = SOURCES[source]
    start = given(store, tmp_path, monkeypatch, 13.0)
    # $12 in two runs: past the built-in $10, inside the $13 that was given.
    assert start("one").status == "done"
    assert start("two").status == "done"
    with pytest.raises(BudgetExceeded) as refused:
        start("three")
    said = str(refused.value)
    assert f"account spend $12.00 plus $6.00 exceeds {name} $13.00 ({change})" in said
    assert "default" not in said
    assert (refused.value.kind, refused.value.limit) == ("account", 13.0)


def test_with_no_cap_given_the_default_holds_and_says_how_to_give_one(store: str) -> None:
    with fake_clock(datetime(2026, 12, 31, 9, tzinfo=UTC)):
        assert _spend(store, "one").status == "done"
        with pytest.raises(BudgetExceeded) as refused:
            _spend(store, "two")
    assert (
        "exceeds the built-in account cap $10.00 per day (no account cap is set, so the built-in "
        "one holds. It resets at 2027-01-01 00:00 UTC. To set your own, set KEEL_ACCOUNT_CAP, "
        "account_cap in the policy or account_cap= to the dollars"
    ) in str(refused.value)


def test_the_smallest_given_cap_refuses_whoever_gave_it(
    store: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cap(policy: float | None = None, argument: float | None = None) -> tuple[float, str]:
        rules = None if policy is None else Policy(spend_cap=1, account_cap=policy)
        chosen = account_cap_for(store, policy=rules, argument=argument)
        source = cap_source(chosen)
        assert source is not None
        return float(chosen), source.kind

    assert cap() == (DEFAULT_ACCOUNT_CAP, "default")
    assert cap(policy=50) == (50.0, "policy")
    assert cap(policy=50, argument=40) == (40.0, "argument")
    assert cap(policy=30, argument=40) == (30.0, "policy")
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", "35")
    assert cap(argument=40) == (35.0, "environment")
    assert cap(argument=20) == (20.0, "argument")
    # The variable takes the place of the file's amount, larger or smaller.
    _policy_file(tmp_path, monkeypatch, account_cap=5)
    assert cap(argument=40) == (35.0, "environment")
    monkeypatch.delenv("KEEL_ACCOUNT_CAP")
    assert cap(argument=40) == (5.0, "policy")


def test_the_variable_keeps_the_window_of_the_policy_file(
    store: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _policy_file(tmp_path, monkeypatch, account_cap=5, account_cap_per="day")
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", "35")
    cap = account_cap_for(store)
    assert (float(cap), getattr(cap, "per", None)) == (35.0, "day")
    # Caps over different windows all hold, each under its own name.
    both = account_cap_for(store, argument=20.0)
    held = {(float(part), getattr(part, "per", "lifetime")) for part in cap_parts(both)}
    assert held == {(35.0, "day"), (20.0, "lifetime")}


def test_a_windowed_cap_replaces_the_default_too(store: str) -> None:
    daily = Cap(13.0, per="day")
    assert _spend(store, "one", account_cap=daily).status == "done"
    assert _spend(store, "two", account_cap=daily).status == "done"
    with pytest.raises(
        BudgetExceeded, match=r"spend a day \(UTC\) \$12\.00 .* exceeds account_cap \$13"
    ):
        _spend(store, "three", account_cap=daily)


def test_a_policy_cap_holds_a_wrapped_loop_and_its_paid_tools(store: str) -> None:
    client = FakeMessages([ScriptedTurn(content="x") for _ in range(4)])
    paid = durable_tool(lambda: "ok", name="paid", cost=6.0, system="crm", access="write")
    policy = Policy(spend_cap=100, account_cap=13, tools=("crm",))
    for run_id in ("one", "two"):
        with wrap_messages(client, store=store, policy=policy, spend_cap=100, run_id=run_id):
            assert paid() == "ok"
    with pytest.raises(BudgetExceeded, match=r"exceeds account_cap \$13\.00 \(from the policy"):
        with wrap_messages(client, store=store, policy=policy, spend_cap=100, run_id="three"):
            paid()
    with pytest.raises(BudgetExceeded, match=r"exceeds account_cap \$13\.00 \(from the policy"):
        with wrap_messages(
            client, store=store, policy=policy, spend_cap=100, run_id="four"
        ) as guarded:
            guarded.messages.create(model="claude-opus-4-1", max_tokens=30_000, messages=HI)
    assert client.calls == []


def test_a_runs_cap_holds_the_loop_and_the_paid_tool_inside_its_steps(store: str) -> None:
    """The cap of ``run(account_cap=)`` reaches a wrapped client that was given none, instead
    of the default, which is smaller here."""

    paid = durable_tool(lambda: "ok", name="paid", cost=6.0)

    inner = iter("abc")

    def loop(step: Any) -> str:
        client = FakeMessages([ScriptedTurn(content="x")])
        with wrap_messages(client, store=store, spend_cap=100, run_id=f"in-{next(inner)}"):
            return str(paid())

    def start(run_id: str) -> Any:
        return keel.run(
            name="outer",
            goal="g",
            steps=(Step("answer"),),
            model=loop,
            store=store,
            run_id=run_id,
            call_cost=0.0,
            spend_cap=100,
            account_cap=13,
        )

    assert start("one").status == "done"
    assert start("two").status == "done"
    with pytest.raises(BudgetExceeded, match=r"exceeds account_cap \$13\.00 \(passed as"):
        start("three")


def test_a_cap_on_one_store_does_not_hold_another(tmp_path: Path) -> None:
    here, there = str(tmp_path / "here.sqlite"), str(tmp_path / "there.sqlite")

    def spends_elsewhere(call: Call) -> Any:
        return _spend(there, call.run_id)

    call = Call(store=here, run_id="one", input={}, spend_cap=100, account_cap=1.0)
    assert call_task(spends_elsewhere, call).status == "done"


@pytest.mark.parametrize("exists", [True, False])
@pytest.mark.parametrize("alias", ["symlink", "hard link", "relative", "linked folder"])
def test_a_servers_cap_holds_its_store_by_any_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias: str, exists: bool
) -> None:
    """The cap is on the file: a task that opens it by another path is held to it too, and so
    is one that makes a file which was not there when the cap was set."""

    folder = tmp_path / "real"
    folder.mkdir()
    store = folder / "s.sqlite"
    if exists:
        empty_store(store)
    other = tmp_path / "other.sqlite"
    if alias == "symlink":
        other.symlink_to(store)
    elif alias == "relative":
        monkeypatch.chdir(tmp_path)
        other = Path("real/../real/s.sqlite")
    elif alias == "linked folder":
        (tmp_path / "link").symlink_to(folder)
        other = tmp_path / "link" / "s.sqlite"

    def task(call: Call) -> Any:
        if alias == "hard link":
            if not exists:
                empty_store(store)
            other.hardlink_to(store)
        return _spend(str(other), call.run_id, cost=2.0)

    call = Call(store=str(store), run_id="one", input={}, spend_cap=100, account_cap=1.0)
    with pytest.raises(BudgetExceeded, match="change its --account-cap"):
        call_task(task, call)


def test_a_postgres_store_is_the_same_by_another_spelling_of_its_url() -> None:
    held = "postgresql://writer:secret@db.example:5432/app"
    with holding_account_cap(held, None, 1.0, FROM_SERVER):
        for same in (
            "postgres://other@db.example/app",
            "postgresql://db.example:5432/app?application_name=x",
            "postgresql:///app?host=db.example",
        ):
            assert float(account_cap_for(same)) == 1.0, same
        for another in ("postgresql://db.example/other", "postgresql://db2.example/app"):
            assert float(account_cap_for(another)) == float(DEFAULT_ACCOUNT_CAP), another
        assert float(account_cap_for(held, "tenant_b")) == float(DEFAULT_ACCOUNT_CAP)


def test_a_run_a_tick_starts_is_held_to_the_variable(
    store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(store)
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", "13")
    for run_id in ("one", "two"):
        assert app.run(run_id).status == "done"
    with pytest.raises(BudgetExceeded):
        app.run("three")
    # Still capped: tick leaves it. Raised, tick finishes it, past the built-in $10.
    assert [found.outcome for found in tick({"note": app})] == ["skipped"]
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", "40")
    assert [found.outcome for found in tick({"note": app})] == ["done"]


def test_a_started_run_reads_the_cap_when_it_runs(
    store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app(store)
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", "5")
    with pytest.raises(BudgetExceeded, match="KEEL_ACCOUNT_CAP"):
        start_run({"note": app}, "note", "one", store=store)
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", "7")
    assert app.run("one").status == "done"


def test_a_guard_from_the_environment_follows_the_same_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cap(**env: str) -> tuple[float, str]:
        env["KEEL_LEDGER_PATH"] = str(tmp_path / "l.sqlite")
        guard = SpendGuard.from_env(env)
        guard.ledger.close()
        source = cap_source(guard.account_cap)
        assert source is not None
        return float(guard.account_cap), source.kind

    assert cap() == (10.0, "default")
    assert cap(KEEL_ACCOUNT_CAP="25") == (25.0, "environment")
    empty_store(tmp_path / "l.sqlite")
    _policy_file(tmp_path, monkeypatch, account_cap=5, spend_cap=1)
    file = {"KEEL_POLICY": str(tmp_path / "policy.json")}
    assert cap(**file) == (5.0, "policy")
    assert cap(**file, KEEL_ACCOUNT_CAP="25") == (25.0, "environment")
