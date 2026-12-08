"""R3: a crash after an external write does not write it again.

The tool's reconcile hook finds the account by the step key; without one, a second is made.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

from tests.fake_systems import FakeAccounts, FakeChat
from tests.support import store_case

from keel import Retry, Step, Tool, current_step_key, run
from keel.errors import Fenced
from keel.store.db import Store

_ROOT = Path(__file__).resolve().parents[2]
_LEASE = 0.5

_CHILD = textwrap.dedent(
    """
    import os
    import sys

    sys.path.insert(0, os.environ["ROOT"])
    from keel import Step, Tool, current_step_key, run
    from tests.fake_systems import FakeAccounts, FakeChat

    accounts = FakeAccounts(os.environ["ACCOUNTS"])
    chat = FakeChat(os.environ["CHAT"])

    def create_account(email):
        account = accounts.create(email, ref=current_step_key())
        os._exit(17)

    def find_account(email):
        return accounts.find(current_step_key())

    reconcile = find_account if os.environ["RECONCILE"] == "1" else None
    run(
        name="onboard",
        goal="Onboard the new hire",
        steps=(
            Step("account", tool="create_account", args={"email": "sam@example.test"},
                 system="accounts"),
            Step("notify", tool="notify", system="chat"),
        ),
        tools=(
            Tool("create_account", create_account, reconcile=reconcile),
            Tool("notify", lambda: chat.send("m-9", "Account ready")),
        ),
        store=os.environ["STORE"],
        model=lambda goal: goal,
        run_id="onboard-1",
        lease_seconds=float(os.environ["LEASE"]),
        tool_allow={"accounts", "chat"},
    )
    """
)


def _crash_after_create(tmp_path: Path, clock, *, reconcile: bool) -> str:
    script = tmp_path / "child.py"
    script.write_text(_CHILD, encoding="utf-8")
    store = str(tmp_path / "run.sqlite")
    env = {
        **os.environ,
        "ROOT": str(_ROOT),
        "STORE": store,
        "ACCOUNTS": str(tmp_path / "accounts.json"),
        "CHAT": str(tmp_path / "chat.json"),
        "RECONCILE": "1" if reconcile else "0",
        "LEASE": str(_LEASE),
    }
    done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, timeout=60)
    assert done.returncode == 17, done.stderr.decode()
    # The dead child wrote its leases on the wall clock; this process's clock moves past them.
    clock.advance(_LEASE * 2 + 60)
    return store


_ACCOUNT = {"tool": "create_account", "args": {"email": "sam@example.test"}, "system": "accounts"}


def _account_run(store: str, create, reconcile, *, chat: FakeChat | None = None, **more):
    """Create the hire's account, then message the manager when ``chat`` is given."""

    steps = (Step("account", **more.pop("step", {}), **_ACCOUNT),)
    tools = [Tool("create_account", create, reconcile=reconcile)]
    if chat is not None:
        steps += (Step("notify", tool="notify", system="chat"),)
        tools.append(Tool("notify", lambda: chat.send("m-9", "Account ready")))
    more.setdefault("run_id", "onboard-1")
    return run(
        name="onboard",
        goal="Onboard the new hire",
        steps=steps,
        tools=tuple(tools),
        store=store,
        model=lambda step: step.goal,
        tool_allow={"accounts", "chat"},
        **more,
    )


def _restart(store: str, accounts: FakeAccounts, chat: FakeChat, *, reconcile: bool):
    def create_account(email: str) -> dict:
        return accounts.create(email, ref=current_step_key())

    def find_account(email: str) -> dict | None:
        return accounts.find(current_step_key())

    found = find_account if reconcile else None
    return _account_run(store, create_account, found, chat=chat, lease_seconds=_LEASE)


def _spans(store: str) -> list[str]:
    db = Store(store)
    try:
        rows = db.fetchall("SELECT span_id FROM spans WHERE trace_id = ?", ("onboard-1",))
    finally:
        db.close()
    return [row["span_id"] for row in rows]


def test_a_crash_after_creating_the_account_leaves_exactly_one_account(
    tmp_path: Path, clock
) -> None:
    store = _crash_after_create(tmp_path, clock, reconcile=True)
    accounts = FakeAccounts(tmp_path / "accounts.json")
    chat = FakeChat(tmp_path / "chat.json")
    assert len(accounts.accounts()) == 1
    assert chat.messages() == []

    result = _restart(store, accounts, chat, reconcile=True)

    assert len(accounts.accounts()) == 1
    assert result.outputs["account"]["id"] == "A-1"
    assert result.outputs["account"]["ref"] == "onboard-1:account"
    assert chat.messages() == [{"to": "m-9", "text": "Account ready"}]
    assert "onboard-1:account:reconciled" in _spans(store)

    # A later start replays the stored steps. Nothing is created, found, or sent.
    calls = accounts.calls()
    _restart(store, accounts, chat, reconcile=True)
    assert accounts.calls() == calls
    assert len(chat.messages()) == 1


def test_without_a_reconcile_hook_the_same_crash_makes_a_second_account(
    tmp_path: Path, clock
) -> None:
    store = _crash_after_create(tmp_path, clock, reconcile=False)
    accounts = FakeAccounts(tmp_path / "accounts.json")
    chat = FakeChat(tmp_path / "chat.json")
    _restart(store, accounts, chat, reconcile=False)
    assert [a["id"] for a in accounts.accounts()] == ["A-1", "A-2"]


def _expire_claims(store: str, run_id: str) -> None:
    """Make every step claim of ``run_id`` look like its lease ran out long ago."""

    db = Store(store, policy=None)
    try:
        with db.transaction() as conn:
            conn.execute(
                "UPDATE idempotency SET lease_expires_at = ? "
                "WHERE substr(key, 1, ?) = ? AND status = 'in_progress'",
                ("2000-01-01T00:00:00+00:00", len(run_id) + 1, f"{run_id}:"),
            )
    finally:
        db.close()


def test_a_start_paused_between_reconcile_and_write_does_not_write_after_a_takeover(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "paused-reconcile")
    accounts = FakeAccounts(tmp_path / "accounts.json")
    first: list[threading.Thread] = []
    read, wake = threading.Event(), threading.Event()

    def create_account(email: str) -> dict:
        return accounts.create(email, ref=current_step_key())

    def find_account(email: str) -> dict | None:
        found = accounts.find(current_step_key())
        if threading.current_thread() in first:
            # The first start read nothing and stops here, past its lease, as a stopped
            # process would; its lease renewals (every 10 seconds) stop too.
            read.set()
            assert wake.wait(30)
        return found

    def start() -> str:
        return _account_run(
            store, create_account, find_account, run_id=run_id, lease_seconds=30
        ).status

    raised: list[BaseException] = []

    def paused() -> None:
        try:
            start()
        except Fenced as exc:
            raised.append(exc)

    first.append(threading.Thread(target=paused))
    first[0].start()
    try:
        assert read.wait(10)
        _expire_claims(store, run_id)
        assert start() == "done"
    finally:
        wake.set()
        first[0].join(20)

    assert [type(exc) for exc in raised] == [Fenced]
    assert [account["ref"] for account in accounts.accounts()] == [f"{run_id}:account"]


def test_reconcile_that_finds_nothing_lets_the_write_run_once(tmp_path: Path) -> None:
    accounts = FakeAccounts(tmp_path / "accounts.json")
    chat = FakeChat(tmp_path / "chat.json")
    store = str(tmp_path / "fresh.sqlite")
    result = _restart(store, accounts, chat, reconcile=True)
    assert accounts.calls() == ["find:onboard-1:account", "create:sam@example.test"]
    assert result.outputs["account"]["id"] == "A-1"
    assert "onboard-1:account:reconciled" not in _spans(store)


def test_a_write_that_raised_after_committing_is_found_on_the_retry(tmp_path: Path) -> None:
    accounts = FakeAccounts(tmp_path / "accounts.json")
    store = str(tmp_path / "raised.sqlite")

    def create_then_time_out(email: str) -> dict:
        accounts.create(email, ref=current_step_key())
        raise TimeoutError("the response was lost after the create committed")

    result = _account_run(
        store,
        create_then_time_out,
        lambda email: accounts.find(current_step_key()),
        step={"retry": Retry(max_attempts=2)},
    )
    assert len(accounts.accounts()) == 1
    assert result.outputs["account"]["id"] == "A-1"
