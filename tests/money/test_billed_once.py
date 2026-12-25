"""A call that may have been billed is billed exactly once, whatever interferes."""

import asyncio
import contextlib
import gc
import io
import json
import math
import os
import re
import socket
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, closing, contextmanager
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
import psycopg
import pytest
from tests.left_by_0_1 import outcome_alone, store_reply
from tests.race import (
    WAIT,
    Killed,
    Pause,
    Worker,
    before,
    off_main,
    on_thread,
    pause_at,
    raise_at,
    until,
)
from tests.support import empty_store, expire_spend, reserve_hold, store_case

from keel import (
    App,
    Cap,
    FakeLLM,
    HoldLost,
    LeaseHeld,
    Retry,
    RunResult,
    ScriptedTurn,
    Step,
    StepInput,
    StepMismatch,
    Tool,
    ToolCost,
    current_credential,
    durable_tool,
    note_tool_cost,
    render_report,
    retry_from,
    run,
    run_report,
    run_status,
    wrap,
    wrap_async_messages,
    wrap_messages,
    wrap_model,
    wrap_openai,
)
from keel.errors import BudgetExceeded, Fenced, NetworkDisabled, NotSent
from keel.llm.factory import live_complete
from keel.llm.retry import CallError, RetryPolicy, classify_failure, never_billed
from keel.llm.types import Completion, CompletionRequest, Message
from keel.ops.cli import main as runs_main
from keel.ops.holds import void_billed_charge
from keel.policy import Policy
from keel.runtime import model_step, steps, tool_hold
from keel.runtime.control import record_cap
from keel.runtime.drain import Drained, clear_drain, grace_expired, request_drain
from keel.runtime.model_step import RunCrash, _crash_at, current_model
from keel.runtime.queue import job_view
from keel.runtime.run import RunConfig, Task
from keel.runtime.tasks import Call
from keel.serve.app import Service
from keel.spend import ledger as ledger_mod
from keel.spend.caps import window_since
from keel.spend.guard import SpendGuard
from keel.spend.ledger import ABANDONED, HOLD_PROVIDER, SpendLedger
from keel.spend.pricing import HAIKU, cost_usd
from keel.store import identity
from keel.store.db import Store
from keel.store.identity import StoreName
from keel.store.pgconn import PgConnection
from keel.telemetry import hooks
from keel.testing import fake_clock
from keel.wrappers import middleware, store_layers
from keel.wrappers.byo import quiet_copy
from keel.wrappers.middleware import RetryLayer, cap, retry
from keel.wrappers.sends import RequestHook, proves_unsent, sending, stop_watching, watch
from serve_support import _post
from serve_support import _until as _until_served

COST = 0.25
# The first worker's call uses IN/OUT tokens, a second worker's SECOND_IN/OUT.
IN, OUT = 1_000, 500
SECOND_IN, SECOND_OUT = 10, 5
TAKER = "b" * 32
MODEL = "claude-haiku-4-5"
ASK = {"model": MODEL, "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]}

SYNC_ASYNC = pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
PRICED = pytest.mark.parametrize("cost", [None, 0.2], ids=["unpriced", "priced"])
KINDS = pytest.mark.parametrize("kind", ["messages", "openai"])
RETRY_ONCE = pytest.mark.parametrize("retry", [None, Retry(max_attempts=1)], ids=["plain", "retry"])


def _rows(store: str, run_id: str, *fields: str) -> list[tuple]:
    """``fields`` of each of the run's spend rows, holds left out, oldest first."""
    with SpendLedger(store) as ledger:
        return [tuple(getattr(row, field) for field in fields) for row in ledger.rows(run_id)]


def _total(store: str, run_id: str) -> float:
    with SpendLedger(store) as ledger:
        return ledger.total(run_id)


def _spend(store: str, run_id: str) -> list[tuple[str, float, str]]:
    """Every spend row of the run, holds included, as ``(status, cost, owner token)``."""
    with Store(store, policy=None) as db:
        rows = db.fetchall(
            "SELECT status, cost_usd, owner_token FROM spend WHERE run_id = ? ORDER BY id",
            (run_id,),
        )
    return [(str(r["status"]), round(float(r["cost_usd"]), 6), str(r["owner_token"])) for r in rows]


def _row(run_id: str, **over: Any) -> dict[str, Any]:
    """A spend row's fields: no usage, priced at 0.01, unless ``over`` says otherwise."""
    row = {"provider": "fake", "model": "m", "input_tokens": 0, "output_tokens": 0}
    return {"run_id": run_id, **row, "cost_usd": 0.01, **over}


def _bare_client() -> SimpleNamespace:
    client = SimpleNamespace()
    client.messages = client
    return client


def _open_cap(store: str, run_id: str, spend_cap: float = 1.0) -> None:
    """Give the run a spend cap, as a wrapped loop does before its first priced tool."""
    with wrap_messages(_bare_client(), store=store, spend_cap=spend_cap, run_id=run_id):
        pass


def _durable(body: Callable[..., Any], *, asynchronous: bool = False, **options: Any):
    """``durable_tool`` of ``body``, called like a plain function; an async def when asked."""
    if not asynchronous:
        return durable_tool(body, **options)

    async def body_async(*args: Any) -> Any:
        return body(*args)

    tool = durable_tool(body_async, **options)
    return lambda *args: asyncio.run(tool(*args))


def _call(store: str, run_id: str, body: Callable[..., Any], *args: Any, **options: Any) -> Any:
    """One call of a fresh durable tool, as a new worker makes it: ``charge`` at COST unless
    ``options`` say otherwise."""
    options = {"name": "charge", "cost": COST, **options}
    return _durable(body, store=store, run_id=run_id, **options)(*args)


def _charge_card(runs: list[int]) -> Callable[[], dict]:
    def charge_card() -> dict:
        runs.append(1)
        return {"charged": COST}

    return charge_card


def _claim(store: str, run_id: str, key: str, cost: float | None, token: str = TAKER) -> int:
    """A second worker claims the step's row once its lease ran out, and starts the call."""
    expire_spend(store, run_id)
    with SpendLedger(store, policy=None) as ledger:
        row_id, *_rest = ledger.reserved(run_id, key)
        priced = {} if cost is None else {"tool_cost": cost, "account_cap": math.inf}
        priced.update({"spend_cap": 1.0, "run_id": run_id} if priced else {})
        assert ledger.claim(row_id, key, token, 60.0, **priced)
    return int(row_id)


def _forget_owner(store: str, key: str) -> None:
    """Strip the owner token from a stored outcome."""
    with Store(store, policy=None) as db, db.transaction() as conn:
        row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
        body = json.loads(row["result"])
        assert "owner_token" in body
        del body["owner_token"]
        conn.execute("UPDATE idempotency SET result = ? WHERE key = ?", (json.dumps(body), key))


def _lose_the_row(store: str, run_id: str) -> None:
    """Another worker takes the run's held row over, fails, and lets it go."""
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(
            "UPDATE spend SET status = 'released', cost_usd = 0, owner_token = ? "
            "WHERE run_id = ? AND status = 'reserved'",
            (TAKER, run_id),
        )


def _failed_mark(store: str, run_id: str, schema: str | None = None) -> bool:
    with Store(store, schema=schema, policy=None) as db:
        key = f"{run_id}:failed"
        return db.fetchone("SELECT 1 FROM idempotency WHERE key = ?", (key,)) is not None


def _capped(tmp_path: Path, backend: str, name: str) -> tuple[str, str]:
    """A store and run id whose run has a $1 spend cap, as a priced tool reads it."""
    store, run_id = store_case(tmp_path, backend, name)
    record_cap(store, run_id, 1.0)
    return store, run_id


def _run(store: str, run_id: str, model: Any, *steps_: Step, **options: Any) -> RunResult:
    options = {"name": "onboard", "goal": "Onboard Sam Lee", "spend_cap": 1.0, **options}
    steps_ = steps_ or (Step("welcome"),)
    return run(steps=steps_, store=store, run_id=run_id, model=model, **options)


# The spend guard on its own: an answered call is never lost.


def _guard(tmp_path: Path, cap: float = 0.05, max_output_tokens: int = 4000) -> SpendGuard:
    store = empty_store(tmp_path / "keel.sqlite")
    return SpendGuard(
        SpendLedger(store), account_cap=100.0, spend_cap=cap, max_output_tokens=max_output_tokens
    )


def _guarded(input_tokens: int = 100, model: str = HAIKU) -> dict[str, Any]:
    return {"run_id": "r", "provider": "anthropic", "model": model, "input_tokens": input_tokens}


@contextmanager
def _bare(guard: SpendGuard, **call: object) -> Iterator[int]:
    """``authorize`` with no ``with`` of its own: the row is left as the call leaves it."""
    yield guard.authorize(**call)  # type: ignore[arg-type]


@pytest.mark.parametrize("hold", ["authorized", "authorize"])
def test_twenty_answered_calls_are_stopped_by_the_cap(tmp_path: Path, hold: str) -> None:
    guard = _guard(tmp_path)
    answered, stopped = 0, None
    # Each call is answered (the provider bills it), then its response cannot be read.
    for _ in range(20):
        call = _guarded(20000)
        opened: AbstractContextManager[int] = (
            guard.authorized(**call) if hold == "authorized" else _bare(guard, **call)  # type: ignore[arg-type]
        )
        try:
            with pytest.raises(ValueError), opened:
                answered += 1
                raise ValueError("response shape changed")
        except BudgetExceeded as refused:
            stopped = refused
            break
    # Each answered call holds its estimate (0.004) until someone settles it, so the 13th
    # does not fit the 0.05 cap.
    assert stopped is not None, "the cap never stopped the loop"
    assert answered == 12
    assert guard.ledger.total("r") == pytest.approx(0.048)
    statuses = {row.status for row in guard.ledger.rows("r")}
    assert statuses == ({"settled"} if hold == "authorized" else {"reserved"})
    guard.ledger.close()


def test_a_guarded_call_settles_at_its_reserve_unless_it_never_reached_the_provider(
    tmp_path: Path,
) -> None:
    guard = _guard(tmp_path, cap=10.0)
    call = _guarded()
    with pytest.raises(TimeoutError), guard.authorized(**call) as row:  # type: ignore[arg-type]
        raise TimeoutError("read timed out after the request was sent")
    held = next(spent for spent in guard.ledger.rows("r") if spent.id == row)
    assert held.status == "settled" and held.cost_usd > 0
    assert guard.ledger.total("r") == pytest.approx(held.cost_usd)
    # A block that ends without a settle is an unknown outcome too.
    with guard.authorized(**call):  # type: ignore[arg-type]
        pass
    with pytest.raises(NotSent), guard.authorized(**call):  # type: ignore[arg-type]
        raise NotSent("the request was never sent")
    with pytest.raises(NetworkDisabled), guard.authorized(**call):  # type: ignore[arg-type]
        raise NetworkDisabled("network is off")
    # The caller knows best: a release in the block stands.
    with guard.authorized(**call) as row:  # type: ignore[arg-type]
        guard.release(row)
    with guard.authorized(**call) as paid:  # type: ignore[arg-type]
        guard.settle(paid, model=HAIKU, input_tokens=100, output_tokens=10)
    statuses = [spent.status for spent in guard.ledger.rows("r")]
    assert statuses == ["settled", "settled", "released", "released", "released", "settled"]
    assert guard.ledger._loose_held == {}
    guard.ledger.close()


def test_a_fallback_that_was_never_sent_keeps_the_primary_hold(tmp_path: Path) -> None:
    guard = _guard(tmp_path, max_output_tokens=1000)
    answered, refused = 0, None
    try:
        for _ in range(30):
            try:
                with guard.authorized(**_guarded(1000, MODEL)):  # type: ignore[arg-type]
                    try:
                        answered += 1  # the primary provider answered: billed
                        raise ValueError("could not parse the reply")
                    except ValueError:
                        raise NetworkDisabled("fallback client: Network is off.")  # noqa: B904
            except NetworkDisabled:
                continue
            except BudgetExceeded as exc:
                refused = exc
                break
        rows = guard.ledger.rows("r")
    finally:
        guard.ledger.close()
    assert refused is not None and answered < 30
    assert "released" not in {row.status for row in rows}


def test_a_hung_call_past_the_bound_still_counts_across_midnight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ledger_mod, "LOOSE_RENEW_SECONDS", 0.05)
    monkeypatch.setattr(ledger_mod, "LOOSE_MAX_SECONDS", 0.3)
    store = empty_store(tmp_path / "keel.sqlite")
    ledger = SpendLedger(store)
    alive: object | None = type("Alive", (), {})()
    row = ledger.reserve_within(
        account_cap=100.0,
        spend_cap=100.0,
        **_row("r", provider="anthropic", input_tokens=1, output_tokens=1, cost_usd=0.9),
        keep_alive=alive,
    )
    time.sleep(0.6)  # renewal stopped at the bound; the call still runs
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute("UPDATE spend SET at = ? WHERE id = ?", ("2000-01-01T23:59:00+00:00", row))
    today = window_since(Cap(10.0, per="day"))
    with ledger._lock:
        assert ledger._sum(since=today) == pytest.approx(0.9)
    alive = None  # the call is gone: the row is a stuck hold, counted by its own time
    gc.collect()
    with ledger._lock:
        assert ledger._sum(since=today) == 0.0
    ledger.close()


# A provider that bills a failed call.

_TENANT_TOKEN = "crm-tenant-token-4f9a2c7e"
_BEARER = "sk-ant-api03-" + "Z" * 40


class _BilledFailure:
    """A client whose every call fails after the provider charged ``billed`` for it."""

    provider = "openai"
    model = "gpt-5-mini"

    def __init__(self, billed: float = 0.80, message: str = "charged") -> None:
        self.calls = 0
        self.billed, self.message = billed, message
        self.settings = type("Settings", (), {"max_output_tokens": 1})()

    async def complete(self, request: CompletionRequest) -> Completion:
        self.calls += 1
        raise CallError(self.message, status=500, kind="server", billed_usd=self.billed)


@pytest.mark.asyncio
@pytest.mark.parametrize("dies", [True, False], ids=["killed-before-a-settle", "past-the-cap"])
async def test_a_wrapped_billed_failure_is_settled_by_its_insert_and_kept_past_the_cap(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, dies: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "billed")
    client = _BilledFailure(billed=0.01 if dies else 0.80)
    cap_usd, attempts = (100, 1) if dies else (0.50, 3)
    if dies:
        # The worker dies before a second transaction could settle the bill.
        raise_at(monkeypatch, SpendLedger, "settle", SystemExit("died"))
    Store(store).close()
    policy = Policy(spend_cap=100, account_cap=100 if dies else 1_000_000)
    layers = [
        cap(cap_usd, run_id=run_id, policy=policy),
        retry(RetryPolicy(max_attempts=attempts, base_delay=0)),
    ]
    with wrap_model(
        client, middleware=layers, spend_cap=cap_usd, store=store, policy=policy, run_id=run_id
    ) as wrapped:
        request = CompletionRequest(messages=[Message(role="user", content="hi")], step="draft")
        with pytest.raises((CallError, BudgetExceeded)) as caught:
            await wrapped.complete(request)
        rows = wrapped.guard.ledger.rows(run_id)
    if dies:
        assert type(caught.value) is CallError and "charged" in str(caught.value)
    else:
        assert isinstance(caught.value, BudgetExceeded)
        assert isinstance(caught.value.__cause__, CallError)
    assert client.calls == 1
    billed = [(row.status, row.step_key) for row in rows if row.cost_usd == client.billed]
    assert billed == [("settled", f"{run_id}:draft#billed")]
    settled_costs = [row.cost_usd for row in rows if row.status == "settled"]
    assert settled_costs == pytest.approx([client.billed])
    assert [row for row in rows if row.status == "reserved"] == []


def test_a_run_keeps_a_billed_failure_past_its_cap_and_stops_at_the_cap(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "billed-run")
    client = _BilledFailure()
    with pytest.raises(BudgetExceeded):
        _run(store, run_id, client, Step("draft", prompt="Draft."), spend_cap=0.50)
    assert client.calls == 1
    status = run_status(store, run_id)
    assert (status.settled_usd, status.reserved_usd) == (pytest.approx(0.80), 0)


def test_a_stored_refusal_for_a_billed_failure_is_raised_again_in_a_step(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "billed-again")
    said = "the provider billed $9.00 for a failed call"
    calls: list[int] = []

    def refused() -> None:
        calls.append(1)
        raise BudgetExceeded(said, provider_error=TimeoutError("status 500"))

    def start() -> None:
        # Made anew, as in another process: the call has the same place in the run.
        call = durable_tool(refused, name="read", store=store, run_id=f"{run_id}-tool")
        step = Step("read", tool="read", system="crm")
        _run(store, run_id, str, step, tools=(Tool("read", call),), tool_allow={"crm"})

    for _start in range(2):
        with pytest.raises(BudgetExceeded, match=re.escape(said)):
            start()
        assert run_status(store, run_id).failed
    assert calls == [1]


def test_a_billed_failure_past_the_cap_keeps_the_provider_error_on_the_try_masked(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "billed-why")
    # The provider's error quotes the tenant's token and a bearer key.
    message = f"upstream 500 for key {_TENANT_TOKEN}; Authorization: Bearer {_BEARER}"
    with pytest.raises(BudgetExceeded) as caught:
        _run(
            store,
            run_id,
            _BilledFailure(message=message),
            Step("read", tool="read", system="crm", access="read"),
            Step("draft", prompt="Draft."),
            tools=(Tool("read", lambda: {"read": bool(current_credential())}),),
            spend_cap=0.50,
            tenant_id="tenant-b",
            credentials=lambda tenant, system: _TENANT_TOKEN,
            tool_allow={"crm"},
        )
    said = (
        "the provider billed $0.80 for a failed call (CallError, HTTP 500); "
        f"run {run_id} is now over spend_cap ($0.50)"
    )
    assert str(caught.value) == said
    assert isinstance(caught.value.__cause__, CallError)
    report = run_report(store, run_id)
    (tried,) = next(s for s in report["steps"] if s["name"] == "draft")["attempts"]
    assert (tried["error"], tried["message"], tried["charge_usd"]) == ("BudgetExceeded", said, 0.8)
    assert tried["provider_error"]["error"] == "CallError"
    assert tried["provider_error"]["message"].startswith("upstream 500 for key [redacted]")
    text = render_report(report)
    assert "The provider said CallError: upstream 500 for key [redacted]" in text
    # The tenant's token is a secret Keel knows: never stored. The bearer key it never saw is
    # stored as the provider sent it, and masked wherever the try is shown.
    with Store(store, policy=None) as db:
        stored = [
            *db.fetchall("SELECT key, result FROM idempotency"),
            *db.fetchall("SELECT event_id, value FROM events"),
            *db.fetchall("SELECT span_id, name, detail FROM spans"),
        ]
    assert _TENANT_TOKEN not in json.dumps([dict(row) for row in stored], default=str)
    for where in (text, json.dumps(report)):
        assert _TENANT_TOKEN not in where and _BEARER not in where


# A durable_tool's failure: stored before its row is let go.


class _Dropped(Exception):
    """Stands in for the store connection dropping while the failure is written."""


def _failing(store: str, run_id: str, calls: list[int], **options: Any) -> Callable[[], None]:
    """A call of a durable_tool ``bad`` that raises ``ValueError("nope")`` each time it runs."""

    def bad() -> None:
        calls.append(1)
        raise ValueError("nope")

    return partial(_call, store, run_id, bad, name="bad", **options)


def _killed() -> None:
    raise Killed


def _killed_before_release(monkeypatch: pytest.MonkeyPatch, call: Callable[[], None]) -> None:
    """A worker of Keel 0.1 stores its failure and dies before it releases its row."""
    with monkeypatch.context() as patch:
        outcome_alone(patch, _killed)
        with pytest.raises(Killed):
            call()


def _taken_failure(store: str, run_id: str, cost: float | None) -> Callable[[], None]:
    """A call whose lease runs out in the function: a second worker claims the row and starts
    the call; then this worker's call raises."""

    def slow() -> None:
        _claim(store, run_id, f"{run_id}:tool:slow:0", cost)
        raise ValueError("nope")

    return partial(_call, store, run_id, slow, name="slow", cost=cost)


@SYNC_ASYNC
@PRICED
@RETRY_ONCE
def test_a_worker_killed_between_storing_a_failure_and_releasing_its_row_runs_nothing_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    asynchronous: bool,
    cost: float | None,
    retry: Retry | None,
) -> None:
    store, run_id = _capped(tmp_path, backend, "fail")
    calls: list[int] = []
    call = _failing(store, run_id, calls, asynchronous=asynchronous, cost=cost, retry=retry)
    _killed_before_release(monkeypatch, call)
    # With or without Retry, the replay raises the stored type and scrubbed message.
    with pytest.raises(ValueError) as raised:
        call()
    assert calls == [1]
    assert str(raised.value) == "nope"
    # The replay let go of the row the dead worker held: released, or dropped for a hold.
    assert _rows(store, run_id, "status", "cost_usd") == ([] if cost is None else [("released", 0)])
    assert run_status(store, run_id).reserved == 0


@SYNC_ASYNC
@PRICED
@RETRY_ONCE
def test_a_failure_the_store_could_not_take_keeps_the_row_its_call_held(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    asynchronous: bool,
    cost: float | None,
    retry: Retry | None,
) -> None:
    store, run_id = _capped(tmp_path, backend, "unsaved")
    call = _failing(store, run_id, [], asynchronous=asynchronous, cost=cost, retry=retry)
    raise_at(monkeypatch, SpendLedger, "_finish", _Dropped("connection dropped"))
    with pytest.raises(_Dropped):
        call()
    # Nothing is stored, so the row stays reserved until its lease runs out: a row released
    # now would tell the next caller the step is free while no failure says it ended.
    assert [status for status, _cost, _owner in _spend(store, run_id)] == ["reserved"]


@PRICED
def test_replaying_a_failure_leaves_the_row_a_live_worker_took_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, cost: float | None
) -> None:
    store, run_id = _capped(tmp_path, backend, "taken")
    call = _taken_failure(store, run_id, cost)
    _killed_before_release(monkeypatch, call)
    # The slow worker's failure is stored; a later call replays it.
    with pytest.raises(ValueError, match="nope"):
        call()
    # The second worker is still in its call, so its row stays reserved under its token.
    assert [(status, owner) for status, _cost, owner in _spend(store, run_id)] == [
        ("reserved", TAKER)
    ]


_DELETE = "DELETE FROM spend WHERE provider = ?"
_UPDATE = "UPDATE spend SET cost_usd = 0, status = 'released'"
_WHEN = pytest.mark.parametrize(
    "when", ["before the delete", "during the delete", "between the two"]
)


def _drop(monkeypatch: pytest.MonkeyPatch, admin: str, when: str) -> list[str]:
    """End the ledger's session at ``when`` in the next release; returns where it was ended."""
    ended: list[str] = []
    dispatch, run_sql = PgConnection._dispatch, PgConnection._run
    starts = _UPDATE if when == "between the two" else _DELETE

    def end_at(conn: PgConnection, statement: str, sent: bool) -> None:
        text = " ".join(statement.split())
        if not ended and sent == (when == "during the delete") and text.startswith(starts):
            ended.append(when)
            with psycopg.connect(admin, autocommit=True) as other:
                pid = conn._conn.info.backend_pid
                other.execute("SELECT pg_terminate_backend(%s, 5000)", (pid,))

    def dispatching(self: PgConnection, statement: str, params: Any = ()) -> Any:
        end_at(self, statement, sent=False)
        return dispatch(self, statement, params)

    def running(self: PgConnection, text: str, params: Any) -> Any:
        end_at(self, text, sent=True)
        return run_sql(self, text, params)

    monkeypatch.setattr(PgConnection, "_dispatch", dispatching)
    monkeypatch.setattr(PgConnection, "_run", running)
    return ended


def _replay(call: Callable[[], None]) -> bool:
    """True when the replay raised the stored failure."""
    try:
        call()
    except ValueError:
        return True
    return False


@_WHEN
@PRICED
def test_a_release_on_a_dropped_session_frees_the_dead_workers_row_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str, cost: float | None
) -> None:
    store, run_id = _capped(tmp_path, "postgres", "dropped")
    calls: list[int] = []
    call = _failing(store, run_id, calls, cost=cost)
    _killed_before_release(monkeypatch, call)
    with monkeypatch.context() as patch:
        ended = _drop(patch, store, when)
        replayed = _replay(call)
    # A session lost at any point is replaced, and the release is finished on the new one. A
    # hold is gone after the DELETE: no UPDATE follows.
    assert ended == ([] if (when, cost) == ("between the two", None) else [when])
    assert replayed
    assert calls == [1]
    assert [(status, amount) for status, amount, _owner in _spend(store, run_id)] == (
        [] if cost is None else [("released", 0.0)]
    )


@_WHEN
@PRICED
def test_a_release_on_a_dropped_session_leaves_a_live_workers_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str, cost: float | None
) -> None:
    store, run_id = _capped(tmp_path, "postgres", "kept")
    call = _taken_failure(store, run_id, cost)
    _killed_before_release(monkeypatch, call)
    with monkeypatch.context() as patch:
        _drop(patch, store, when)
        if not _replay(call):
            assert _replay(call)
    assert [(status, owner) for status, _cost, owner in _spend(store, run_id)] == [
        ("reserved", TAKER)
    ]


# A durable_tool whose hold was lost or taken over mid-call.


@SYNC_ASYNC
def test_a_run_that_lost_its_hold_is_billed_late_and_the_rerun_is_billed_too(
    tmp_path: Path, backend: str, asynchronous: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "lost")
    _open_cap(store, run_id)
    runs: list[int] = []

    def charge_card() -> dict:
        runs.append(1)
        if len(runs) == 1:
            _lose_the_row(store, run_id)
        return {"charged": COST}

    call = partial(_call, store, run_id, charge_card, asynchronous=asynchronous)
    with pytest.raises(HoldLost):
        call()
    assert call() == call() == {"charged": COST}
    key = f"{run_id}:tool:charge:0"
    assert len(runs) == 2
    assert sorted(_rows(store, run_id, "step_key", "status", "late_billed")) == [
        (key, "released", False),
        (key, "settled", False),
        (f"{key}#late", "settled", True),
    ]
    assert _total(store, run_id) == pytest.approx(2 * COST)


@SYNC_ASYNC
def test_a_run_whose_row_another_caller_took_over_is_billed_on_a_late_row(
    tmp_path: Path, backend: str, asynchronous: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "taken")
    _open_cap(store, run_id)
    runs: list[int] = []
    second: list[object] = []

    def charge_card() -> dict:
        runs.append(1)
        if len(runs) == 1:
            # This run's lease runs out mid-call; a second caller claims the row, runs, settles.
            expire_spend(store, run_id)
            second.append(Worker(_call, store, run_id, charge_card).result())
        return {"charged": COST}

    with pytest.raises(HoldLost):
        _call(store, run_id, charge_card, asynchronous=asynchronous)
    key = f"{run_id}:tool:charge:0"
    total = _total(store, run_id)
    assert second == [{"charged": COST}]
    assert len(runs) == 2
    assert sorted(_rows(store, run_id, "step_key", "status", "late_billed")) == [
        (key, "settled", False),
        (f"{key}#late", "settled", True),
    ]
    assert total == pytest.approx(2 * COST)
    assert run_report(store, run_id)["spend"]["settled_usd"] == pytest.approx(total)
    # The second caller's settled row is the stored result's charge: no third run.
    assert _call(store, run_id, charge_card) == {"charged": COST}
    assert len(runs) == 2
    assert _total(store, run_id) == pytest.approx(2 * COST)


@PRICED
def test_replaying_a_result_leaves_the_row_a_live_worker_took_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, cost: float | None
) -> None:
    store, run_id = _capped(tmp_path, backend, "taken")
    taken: list[int] = []
    call = partial(_call, store, run_id, lambda: "done", name="slow", cost=cost)
    key = f"{run_id}:tool:slow:0"

    def claimed() -> None:
        taken.append(_claim(store, run_id, key, cost))
        raise Killed

    with monkeypatch.context() as patch:
        # A worker of Keel 0.1 stalls before it stores the result. Its lease runs out, and a
        # second worker, which found no result, claims the row and starts the call; the first
        # worker's result is stored all the same, and the first worker dies.
        outcome_alone(patch, claimed)
        with pytest.raises(Killed):
            call()
    assert call() == "done"
    # The second worker is still in its call, so its row stays reserved under its token.
    assert [(status, owner) for status, _cost, owner in _spend(store, run_id)] == [
        ("reserved", TAKER)
    ]
    # It finishes and settles its own row at what its own call cost.
    with SpendLedger(store, policy=None) as ledger:
        if cost is None:
            ledger.release(taken[0], owner_token=TAKER)
        else:
            ledger.settle(
                taken[0], input_tokens=0, output_tokens=0, cost_usd=0.15, owner_token=TAKER
            )
    assert _spend(store, run_id) == ([] if cost is None else [("settled", 0.15, TAKER)])


@PRICED
@pytest.mark.parametrize("stored", ["with-its-token", "earlier-keel-lease-run-out"])
def test_replaying_a_result_settles_the_row_its_dead_worker_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, cost: float | None, stored: str
) -> None:
    store, run_id = _capped(tmp_path, backend, "dead")
    calls: list[int] = []

    def lookup() -> str:
        calls.append(1)
        return "found"

    call = partial(_call, store, run_id, lookup, name="lookup", cost=cost)
    with monkeypatch.context() as patch:
        outcome_alone(patch, _killed)
        with pytest.raises(Killed):
            call()
    if stored != "with-its-token":
        _forget_owner(store, f"{run_id}:tool:lookup:0")
        expire_spend(store, run_id)
    assert call() == "found"
    assert calls == [1]
    assert [(status, amount) for status, amount, _owner in _spend(store, run_id)] == (
        [] if cost is None else [("settled", 0.2)]
    )


@SYNC_ASYNC
@pytest.mark.parametrize("retry", [None, Retry(max_attempts=2)], ids=["plain", "retry"])
# ``second calling``: the first worker returns while the second is still in its call.
# ``stored by 0.1``: the first is a worker of Keel 0.1, whose result is stored all the same; it
# dies before it settles.
@pytest.mark.parametrize("order", ["second calling", "stored by 0.1"])
def test_both_calls_of_a_taken_over_tool_are_billed_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    asynchronous: bool,
    retry: Retry | None,
    order: str,
) -> None:
    store, run_id = _capped(tmp_path, backend, "takeover")
    calls: list[str] = []
    inside, go = threading.Event(), threading.Event()
    workers: list[Worker] = []

    def charge(note: str) -> str:
        who = "second" if threading.current_thread().name == "second" else "first"
        calls.append(who)
        if who == "second":
            inside.set()
            assert go.wait(WAIT)
        note_tool_cost(0.20 if who == "second" else 0.10)
        return who

    # Its own durable_tool each time, as a second process has, so it counts calls from zero.
    call = partial(_call, store, run_id, charge, "x", asynchronous=asynchronous, retry=retry)

    def take_over() -> None:
        # The first worker stalls past its lease between its call and its store; the second
        # claims the row, finds no result, and is inside its own call.
        expire_spend(store, run_id)
        workers.append(Worker(call, name="second"))
        assert inside.wait(WAIT)

    def let_the_second_commit() -> None:
        go.set()
        workers[0].join()
        raise Killed

    def first_worker() -> bool:
        return threading.current_thread().name != "second"

    by_old = order == "stored by 0.1"
    if by_old:
        outcome_alone(monkeypatch, let_the_second_commit, when=first_worker)
    before(monkeypatch, SpendLedger, "_finish", take_over, when=first_worker)
    try:
        first: object = call()
    except BaseException as exc:
        first = exc
    finally:
        go.set()
    second = workers[0].join()
    assert sorted(calls) == ["first", "second"]
    key = f"{run_id}:tool:charge:0"
    # The step's row is the charge of the call whose result is stored, and the other call is
    # billed on a row of its own.
    stored, other = (0.10, 0.20) if by_old else (0.20, 0.10)
    assert sorted(_rows(store, run_id, "step_key", "status", "late_billed", "cost_usd")) == [
        (key, "settled", False, pytest.approx(stored)),
        (f"{key}#late", "settled", True, pytest.approx(other)),
    ]
    # A worker that returns a value returns the stored result, as a replay does.
    assert isinstance(first, Killed if by_old else HoldLost)
    assert second.raised is None and second.returned == ("first" if by_old else "second")


def test_a_call_that_returns_behind_a_busy_lock_runs_and_is_billed_once(tmp_path: Path) -> None:
    store, run_id, lease = str(tmp_path / "busy.sqlite"), "busy", 0.6
    _open_cap(store, run_id, 10.0)
    runs: list[int] = []
    holder: list[Worker] = []
    locked = threading.Event()

    def hold_the_write_lock() -> None:
        other = sqlite3.connect(store, isolation_level=None)
        other.execute("BEGIN IMMEDIATE")
        locked.set()
        # Longer than the lease, shorter than any write waits.
        time.sleep(lease * 2)
        other.execute("ROLLBACK")
        other.close()

    def charge_card() -> dict:
        runs.append(1)
        if len(runs) == 1:
            holder.append(Worker(hold_the_write_lock))
            assert locked.wait(5)
        return {"charged": COST}

    assert _call(store, run_id, charge_card, lease_seconds=lease) == {"charged": COST}
    holder[0].join(10)
    # Nobody took the row while its lease was out, so the next call replays the result.
    assert _call(store, run_id, charge_card, lease_seconds=lease) == {"charged": COST}
    assert len(runs) == 1
    assert _total(store, run_id) == pytest.approx(COST)


def _wrapped_loop(store: str, run_id: str) -> AbstractContextManager[Any]:
    return wrap_messages(_bare_client(), store=store, spend_cap=1.0, run_id=run_id)


@pytest.mark.parametrize("cost", [None, 0.2])
def test_a_stalled_holder_that_wakes_leaves_the_run_done(
    tmp_path: Path, backend: str, cost: float | None
) -> None:
    store, run_id = store_case(tmp_path, backend, "stalled")
    sent: list[str] = []

    def second_holder() -> None:
        with _wrapped_loop(store, run_id):
            assert notify("dana") == "sent"

    @durable_tool(cost=cost)
    def notify(who: str) -> str:
        sent.append(who)
        if len(sent) == 1:
            # The first holder stalls past its lease; a second one finishes the run.
            expire_spend(store, run_id)
            Worker(second_holder).result()
        return "sent"

    with pytest.raises((Fenced, HoldLost)), _wrapped_loop(store, run_id):
        notify("dana")
    assert sent == ["dana", "dana"]
    status = run_status(store, run_id)
    assert (status.status, status.failed) == ("done", False)
    assert not _failed_mark(store, run_id)


def test_a_second_start_while_the_step_is_held_does_not_fail_the_run(tmp_path: Path) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "held")
    refused: list[BaseException] = []

    def second_start() -> None:
        try:
            with _wrapped_loop(store, run_id):
                notify("dana")
        except LeaseHeld as held:
            refused.append(held)

    @durable_tool
    def notify(who: str) -> str:
        Worker(second_start).join()
        assert not _failed_mark(store, run_id)
        return "sent"

    with _wrapped_loop(store, run_id):
        assert notify("dana") == "sent"
    assert len(refused) == 1
    assert run_status(store, run_id).status == "done"


# A call that returns after the drain grace ran out is stored and billed like any other.

_LONG = "the full reply, " * 1000


@pytest.fixture
def _short_grace(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KEEL_DRAIN_SECONDS", "0.1")
    clear_drain()
    yield
    clear_drain()


@pytest.fixture
def _past_the_grace(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KEEL_DRAIN_SECONDS", "0")
    clear_drain()
    request_drain()
    assert grace_expired()
    yield
    clear_drain()


def _outlive_the_grace() -> None:
    """Called inside a paid call: drain, and return only once the grace has run out."""
    request_drain()
    deadline = time.monotonic() + 5
    while not grace_expired():
        assert time.monotonic() < deadline, "the grace did not end"
        time.sleep(0.005)


def _grace_rows(store: str, run_id: str) -> list[tuple]:
    return _rows(store, run_id, "step_key", "status", "cost_usd", "late_billed")


def _grace_app(store: str, reply: Callable[[Any], str]) -> App:
    return App(
        name="grace",
        goal="note",
        steps=(Step("one"),),
        spend_cap=1.0,
        tools=(),
        store=store,
        model=reply,
        call_cost=COST,
        lease_seconds=30.0,
    )


def _past_grace_attempt(
    surface: str, store: str, run_id: str, text: str, asked: list[str]
) -> Callable[[], tuple[str, dict | None]]:
    """One attempt at a paid call on ``surface`` whose first call outlives the grace; it
    returns how it ended and the text it got."""

    def answer(prompt: str = "") -> str:
        asked.append(prompt)
        if len(asked) == 1:
            _outlive_the_grace()
        return text

    def ended(result: RunResult) -> tuple[str, dict | None]:
        return result.status, result.outputs.get("one")

    if surface == "model step":
        return lambda: ended(_grace_app(store, lambda step: answer()).run(run_id))
    if surface == "metered call":
        config = RunConfig(
            task=Task("grace", "note", (Step("one"),), spend_cap=1.0),
            tools=(),
            store=store,
            reply=lambda step: current_model().complete(step.goal),
            call_cost=COST,
            lease_seconds=30,
            llm=SimpleNamespace(complete=answer),
        )
        return lambda: ended(config.run(run_id))

    class Slow(FakeLLM):
        async def complete(self, request: CompletionRequest):
            await asyncio.to_thread(answer, str(request.step))
            return await super().complete(request)

    def turn() -> tuple[str, dict | None]:
        model = Slow([ScriptedTurn(content=text)], call_cost=COST)
        with wrap(model, spend_cap=1.0, store=store, run_id=run_id) as wrapped:
            request = CompletionRequest(messages=[Message(role="user", content="hi")], step="0")
            return "done", {"text": asyncio.run(wrapped.complete(request)).content}

    return turn


@pytest.mark.usefixtures("_short_grace")
@pytest.mark.parametrize(
    ("surface", "step", "first_ends"),
    [
        pytest.param("model step", "one", "interrupted", id="model-step"),
        pytest.param("metered call", "one:call:1", "interrupted", id="metered-call"),
        pytest.param("wrapped turn", "0", "done", id="wrapped-turn"),
    ],
)
@pytest.mark.parametrize("text", ["paid for", _LONG], ids=["short", "long"])
def test_a_model_call_that_returns_past_the_grace_is_billed_and_replays_whole(
    tmp_path: Path, backend: str, surface: str, step: str, first_ends: str, text: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "grace")
    asked: list[str] = []
    attempt = _past_grace_attempt(surface, store, run_id, text, asked)
    first_status, first_text = attempt()
    assert first_status == first_ends
    if first_ends == "done":
        assert first_text == {"text": text}
    assert grace_expired()
    billed = [(f"{run_id}:{step}", "settled", COST, False)]
    assert _grace_rows(store, run_id) == billed
    clear_drain()
    # The next worker replays the reply the row holds: no lease to wait out, no second call.
    assert attempt() == ("done", {"text": text})
    assert len(asked) == 1
    assert _grace_rows(store, run_id) == billed
    if surface != "wrapped turn":
        tries = run_report(store, run_id)["steps"]
        charged = sum(float(t.get("charge_usd") or 0.0) for s in tries for t in s["attempts"])
        assert charged == pytest.approx(COST)


@pytest.mark.usefixtures("_short_grace")
def test_a_model_step_past_the_grace_whose_row_was_lost_is_billed_late(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "grace-model-lost")

    def reply(step: object) -> str:
        _outlive_the_grace()
        # The run's reserved row becomes another worker's, as a takeover after its lease does.
        with Store(store, policy=None) as db, db.transaction() as conn:
            conn.execute(
                "UPDATE spend SET owner_token = 'peer' WHERE run_id = ? AND status = 'reserved'",
                (run_id,),
            )
        return "paid for"

    with pytest.raises(Fenced):
        _grace_app(store, reply).run(run_id)
    # The row is the peer's now, so the call is billed on a late row of its own.
    key = f"{run_id}:one"
    assert sorted(_grace_rows(store, run_id)) == [
        (key, "reserved", COST, False),
        (f"{key}#late", "settled", COST, True),
    ]
    assert run_status(store, run_id, spend_cap=1.0).settled_usd == pytest.approx(COST)


def _search(store: str, run_id: str, body: Callable[[str], Any], **options: Any) -> Any:
    options = {"name": "search", "cost": 0.01, **options}
    return _call(store, run_id, body, "q", **options)


@pytest.mark.usefixtures("_short_grace")
@pytest.mark.parametrize(
    ("asynchronous", "retry", "cost"),
    [
        pytest.param(False, None, 0.01, id="sync"),
        pytest.param(True, None, 0.01, id="async"),
        pytest.param(False, Retry(max_attempts=2, backoff=0.01), 0.01, id="sync-retry"),
        pytest.param(True, Retry(max_attempts=2, backoff=0.01), 0.01, id="async-retry"),
        pytest.param(False, None, None, id="unpriced"),
    ],
)
def test_a_tool_that_returns_past_the_grace_is_stored_and_billed(
    tmp_path: Path, backend: str, asynchronous: bool, retry: Retry | None, cost: float | None
) -> None:
    store, run_id = store_case(tmp_path, backend, "grace-tool")
    if cost is not None:
        record_cap(store, run_id, 1.0)
    calls: list[str] = []

    def body(query: str) -> str:
        calls.append(query)
        _outlive_the_grace()
        return f"found {query}"

    search = partial(
        _search, store, run_id, body, asynchronous=asynchronous, cost=cost, retry=retry
    )
    with pytest.raises(Drained) as drained:
        search()
    assert drained.value.abandon
    # An unpriced tool leaves no hold behind.
    billed = [] if cost is None else [(f"{run_id}:tool:search:0", "settled", cost, False)]
    assert _grace_rows(store, run_id) == billed
    clear_drain()
    # The result is the step's: the next worker replays it and pays nothing more.
    assert search() == "found q"
    assert calls == ["q"]
    assert _grace_rows(store, run_id) == billed


@pytest.mark.usefixtures("_short_grace")
@pytest.mark.parametrize("how", ["returned", "noted"])
def test_a_tool_past_the_grace_is_billed_what_the_call_cost(
    tmp_path: Path, backend: str, how: str
) -> None:
    store, run_id = _capped(tmp_path, backend, "grace-tool-usage")

    def search(query: str):
        _outlive_the_grace()
        if how == "returned":
            return ToolCost(f"found {query}", 0.04)
        note_tool_cost(0.04)
        return f"found {query}"

    with pytest.raises(Drained):
        _search(store, run_id, search)
    assert _grace_rows(store, run_id) == [(f"{run_id}:tool:search:0", "settled", 0.04, False)]


@pytest.mark.usefixtures("_short_grace")
def test_a_tool_past_the_grace_whose_row_was_taken_is_billed_late(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = _capped(tmp_path, backend, "grace-tool-lost")
    inside, go = threading.Event(), threading.Event()
    calls: list[str] = []

    def search(query: str) -> str:
        calls.append(threading.current_thread().name)
        if threading.current_thread().name == "first":
            inside.set()
            assert go.wait(WAIT)
        return f"found {query}"

    first = Worker(_search, store, run_id, search, name="first")
    assert inside.wait(WAIT)
    # The lease runs out and a second worker takes the step, stores its result and pays.
    expire_spend(store, run_id)
    assert _search(store, run_id, search) == "found q"
    _outlive_the_grace()
    go.set()
    first.join()
    assert calls == ["first", "MainThread"]
    key = f"{run_id}:tool:search:0"
    assert sorted(_grace_rows(store, run_id)) == [
        (key, "settled", 0.01, False),
        (f"{key}#late", "settled", 0.01, True),
    ]


@pytest.mark.usefixtures("_short_grace")
@SYNC_ASYNC
def test_a_retry_that_finds_the_grace_over_between_attempts_lets_its_row_go(
    tmp_path: Path, backend: str, asynchronous: bool
) -> None:
    store, run_id = _capped(tmp_path, backend, "grace-retry-row")
    calls: list[str] = []

    def body(query: str) -> str:
        calls.append(query)
        _outlive_the_grace()
        raise TimeoutError("later")

    # No backoff, so the loop goes straight from the failed attempt to the next one's start.
    with pytest.raises(Drained):
        _search(store, run_id, body, asynchronous=asynchronous, retry=Retry(3, backoff=0))
    # Nothing is in flight and the failed attempt spent nothing, so no row is left reserved.
    assert calls == ["q"]
    assert [row for row in _grace_rows(store, run_id) if row[1] == "reserved"] == []
    assert run_status(store, run_id, spend_cap=1.0).reserved == 0


@pytest.mark.usefixtures("_past_the_grace")
@SYNC_ASYNC
@pytest.mark.parametrize(
    "retry", [None, Retry(max_attempts=2, backoff=0.01)], ids=["plain", "retry"]
)
def test_a_tool_past_the_grace_calls_nothing(
    tmp_path: Path, backend: str, asynchronous: bool, retry: Retry | None
) -> None:
    store, run_id = _capped(tmp_path, backend, "past-grace")
    calls: list[str] = []

    def search(query: str) -> str:
        calls.append(query)
        return query

    with pytest.raises(Drained):
        _search(store, run_id, search, asynchronous=asynchronous, retry=retry)
    assert calls == []
    assert _rows(store, run_id, "step_key", "status") == []


# A late bill, and the try that lists it.

_STEP_COST = 0.01


def test_a_late_bill_is_settled_by_the_insert_itself(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "late")
    with SpendLedger(store) as ledger:
        raise_at(monkeypatch, SpendLedger, "settle", SystemExit("died"))
        row_id = ledger.reserve(**_row(run_id, late=True))
        row = next(row for row in ledger.rows(run_id) if row.id == row_id)
    assert (row.status, row.late_billed, row.cost_usd) == ("settled", True, 0.01)
    status = run_status(store, run_id)
    assert (status.reserved, status.settled, status.late_billed) == (0, 1, 1)


def _start(store: str, run_id: str, model: object) -> str:
    return _run(store, run_id, model, call_cost=_STEP_COST).status


def _tries(store: str, run_id: str) -> list[dict]:
    with Store(store, policy=None) as db:
        rows = db.fetchall(
            "SELECT value FROM events WHERE entity = ? AND field = 'step_attempt' ORDER BY seq",
            (run_id,),
        )
    return [json.loads(row["value"]) for row in rows]


def _settled_by_id(store: str, run_id: str) -> dict[int, str]:
    rows = _rows(store, run_id, "id", "step_key", "status")
    return {row_id: key or "" for row_id, key, status in rows if status == "settled"}


def _late_rows(store: str, run_id: str) -> list[int]:
    rows = _settled_by_id(store, run_id).items()
    return [row_id for row_id, key in rows if key.endswith("#late")]


def _assert_each_row_on_one_try(store: str, run_id: str) -> None:
    listed = [row_id for tried in _tries(store, run_id) for row_id in tried["spend_rows"]]
    assert sorted(listed) == sorted(_settled_by_id(store, run_id))
    report = run_report(store, run_id)
    charged = sum(t["charge_usd"] for step in report["steps"] for t in step["attempts"])
    assert charged == pytest.approx(run_status(store, run_id).settled_usd)


@pytest.mark.parametrize("dies", [True, False], ids=["killed-right-after-the-bill", "lives"])
def test_a_late_bill_stays_on_one_try_whether_or_not_its_worker_dies_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, dies: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "late-killed")
    called: list[threading.Thread] = []
    if dies:
        # The worker's process ends at the late bill's end: nothing after it runs.
        raise_at(
            monkeypatch,
            model_step,
            "_fenced",
            Killed,
            when=lambda: threading.current_thread() in called,
        )
    inside, go = threading.Event(), threading.Event()

    def blocked(step: object) -> str:
        inside.set()
        go.wait(WAIT)
        called.append(threading.current_thread())
        return "Welcome, Sam!"

    # Start the run on a thread whose call blocks, finish it on this one, then let the thread's
    # call return: its step was taken over, so it bills the call late.
    first = Worker(_start, store, run_id, blocked)
    assert inside.wait(WAIT)
    expire_spend(store, run_id)
    assert _start(store, run_id, lambda step: "Welcome, Sam!") == "done"
    go.set()
    first.join()
    assert isinstance(first.raised, Killed if dies else Fenced)
    assert sorted(_settled_by_id(store, run_id).values()) == [
        f"{run_id}:welcome",
        f"{run_id}:welcome#late",
    ]
    assert [(t["outcome"], t.get("error"), t["charge_usd"]) for t in _tries(store, run_id)] == [
        ("done", None, _STEP_COST),
        ("error", "Fenced", _STEP_COST),
    ]
    _assert_each_row_on_one_try(store, run_id)


class _Ran(list[int]):
    """Each run of a tool, and the spend row of each tool that has run.

    A thread's last reserved row is the one whose tool runs next there; two threads may
    reserve in one order and run in the other, so a row is matched to its own run.
    """

    def __init__(self) -> None:
        super().__init__()
        self.reserved: dict[int, int] = {}
        self.done: set[int] = set()

    def append(self, item: int) -> None:
        row_id = self.reserved.get(threading.get_ident())
        if row_id is not None:
            self.done.add(row_id)
        super().append(item)


def _tools_lose_their_holds(monkeypatch: pytest.MonkeyPatch, store: str, run_id: str) -> _Ran:
    """Make each priced tool lose its hold to another caller once it has run; returns the list
    each run of a tool is added to. The run's cap is stored first, as a priced tool reads it."""
    ran = _Ran()
    real_finish = SpendLedger._finish
    real_reserve = SpendLedger.reserve_within
    real_late = SpendLedger.settle_late

    def finish(self: SpendLedger, row_id: int, *args: Any) -> bool:
        if row_id in ran.done:
            raise HoldLost(row_id)
        return real_finish(self, row_id, *args)

    def reserve_within(self: SpendLedger, **kwargs: object) -> int:
        row_id = real_reserve(self, **kwargs)
        if ":tool:" in str(kwargs.get("step_key") or ""):
            ran.reserved[threading.get_ident()] = row_id
        return row_id

    def settle_late(self: SpendLedger, row_id: int, **kwargs: Any) -> bool:
        # The other caller took the row, so the run is billed on a late row of its own.
        return False if kwargs.get("owner_token") else real_late(self, row_id, **kwargs)

    monkeypatch.setattr(SpendLedger, "_finish", finish)
    monkeypatch.setattr(SpendLedger, "reserve_within", reserve_within)
    monkeypatch.setattr(SpendLedger, "settle_late", settle_late)
    _open_cap(store, run_id)
    return ran


def _losing_tool(store: str, run_id: str, ran: _Ran, name: str) -> Callable[[], object]:
    return durable_tool(lambda: ran.append(1), store=store, run_id=run_id, name=name, cost=0.25)


def test_a_tool_billed_late_inside_a_model_step_is_listed_by_that_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "tool-late")
    ran = _tools_lose_their_holds(monkeypatch, store, run_id)
    real_bill = tool_hold.bill_late

    def bill_late(*args: object, **kwargs: object) -> None:
        real_bill(*args, **kwargs)
        raise Killed

    monkeypatch.setattr(tool_hold, "bill_late", bill_late)

    def model(step: object) -> str:
        _losing_tool(store, run_id, ran, "charge")()
        return "unreachable"

    with pytest.raises(Killed):
        _start(store, run_id, model)
    late = _late_rows(store, run_id)
    assert len(late) == 1
    assert [(t["outcome"], t.get("error"), t["spend_rows"]) for t in _tries(store, run_id)] == [
        ("error", "Fenced", late)
    ]


@pytest.mark.parametrize("fails", [True, False], ids=["step-raises", "step-finishes"])
def test_late_tool_bills_and_the_step_s_own_end_make_one_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, fails: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "tool-late-end")
    ran = _tools_lose_their_holds(monkeypatch, store, run_id)
    names = ("charge", "refund") if fails else ("charge",)

    def model(step: object) -> str:
        for name in names:
            with pytest.raises(HoldLost):
                _losing_tool(store, run_id, ran, name)()
        if fails:
            raise RuntimeError("the card service is down")
        return "Welcome, Sam!"

    if fails:
        with pytest.raises(RuntimeError):
            _start(store, run_id, model)
    else:
        assert _start(store, run_id, model) == "done"
    late = _late_rows(store, run_id)
    assert len(late) == len(names)
    [tried] = _tries(store, run_id)
    if fails:
        assert (tried["outcome"], tried["error"]) == ("error", "RuntimeError")
        assert tried["message"].startswith("the card service is down")
        assert sorted(tried["spend_rows"]) == sorted(late)
        assert tried["charge_usd"] == pytest.approx(0.5)
    else:
        assert tried["outcome"] == "done"
        assert "error" not in tried and "message" not in tried
        assert late[0] in tried["spend_rows"]
    _assert_each_row_on_one_try(store, run_id)


def test_a_check_that_fails_after_a_tool_s_late_bill_is_one_failed_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "check-late")
    ran = _tools_lose_their_holds(monkeypatch, store, run_id)

    def verify() -> bool:
        with pytest.raises(HoldLost):
            _losing_tool(store, run_id, ran, "read")()
        return False

    result = _run(
        store,
        run_id,
        None,
        Step("verify", tool="verify", system="crm", access="read", check=True),
        tools=(Tool("verify", verify),),
        tool_allow={"crm"},
    )
    assert result.failed_steps == ("verify",)
    late = _late_rows(store, run_id)
    assert len(late) == 1
    [tried] = _tries(store, run_id)
    assert tried["outcome"] == "check_failed"
    assert tried["reasons"]
    assert "error" not in tried and "message" not in tried
    assert tried["spend_rows"] == late


def test_a_late_bill_an_older_keel_left_unlisted_is_a_try_in_the_report(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "late-old")
    failed = f"{run_id}-failed"
    assert _start(store, run_id, lambda step: "Welcome, Sam!") == "done"

    def broken(step: object) -> str:
        raise RuntimeError("the provider is down")

    with pytest.raises(RuntimeError):
        _start(store, failed, broken)
    steps_of: dict[str, dict] = {}
    for each in (run_id, failed):
        # The late bill an older worker inserted alone and left with no try, since it died.
        with SpendLedger(store) as ledger:
            ledger.reserve(**_row(each, late=True, step_key=f"{each}:welcome#late"))
        report = run_report(store, each)
        [steps_of[each]] = report["steps"]
        charged = sum(t["charge_usd"] for t in steps_of[each]["attempts"])
        assert charged == pytest.approx(report["spend"]["settled_usd"])
    step = steps_of[run_id]
    assert [(t["cause"], t["outcome"], t["charge_usd"]) for t in step["attempts"]] == [
        ("first", "done", _STEP_COST),
        ("lost_call", "error", _STEP_COST),
    ]
    assert step["attempts"][1]["error"] == "Fenced"
    assert step["status"] == "done"
    text = render_report(run_report(store, run_id))
    assert "Try 2, a call that recorded no try: failed with Fenced" in text
    # On a step whose last try failed, the unlisted bill goes to that try.
    tries = steps_of[failed]["attempts"]
    assert [(t["outcome"], t.get("error"), t["charge_usd"]) for t in tries] == [
        ("error", "RuntimeError", _STEP_COST)
    ]


class _SlowFirstClient:
    """A model client whose first start's call waits until a second start's call starts, then
    returns first, while the second start holds the step."""

    model = "claude-haiku-4-5"

    def __init__(self) -> None:
        self.first: Worker | None = None
        self.inside, self.go = threading.Event(), threading.Event()

    def complete(self, request: object) -> Completion:
        if threading.current_thread().name == "first":
            self.inside.set()
            assert self.go.wait(WAIT)
            return Completion(content="from the first start", input_tokens=1000, output_tokens=500)
        self.go.set()
        assert self.first is not None
        self.first.join()
        return Completion(content="from the second start", input_tokens=10, output_tokens=5)


def test_a_takeover_that_finishes_after_the_first_call_returned_is_one_done_try(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "late-then-done")
    client = _SlowFirstClient()
    client.first = Worker(_start, store, run_id, client, name="first")
    assert client.inside.wait(WAIT)
    expire_spend(store, run_id)
    # The second start holds the step, so the first stores nothing and is billed on a row of its
    # own. The second start's reply finishes the step.
    assert _start(store, run_id, client) == "done"
    client.first.join()
    assert isinstance(client.first.raised, Fenced)
    late = _late_rows(store, run_id)
    assert len(late) == 1
    [own] = [row_id for row_id in _settled_by_id(store, run_id) if row_id not in late]
    first_try, second_try = _tries(store, run_id)
    assert (first_try["outcome"], first_try["error"]) == ("error", "Fenced")
    assert first_try["spend_rows"] == late
    assert second_try["outcome"] == "done"
    assert "error" not in second_try and "message" not in second_try
    assert second_try["spend_rows"] == [own]
    _assert_each_row_on_one_try(store, run_id)
    tries = run_report(store, run_id)["steps"][0]["attempts"]
    assert [(t["outcome"], t.get("error")) for t in tries] == [("error", "Fenced"), ("done", None)]


def _two_threads_bill_late(
    store: str, run_id: str, ran: _Ran, tools: dict[str, Callable[[], None]] | None = None
) -> None:
    """Run a model step that starts a thread per tool, each calling a priced tool that loses
    its hold, so all bill late in the step's one try; the step then raises. Check that the one
    try lists both bills.
    With no ``tools``, threads for ``charge`` and ``refund`` call their tools at once. Given
    ``tools``, each thread starts once the one before it has reserved its row.
    """
    workers: list[Worker] = []
    barrier = threading.Barrier(2)

    def one(name: str, fn: Callable[[], None]) -> None:
        tool = durable_tool(fn, store=store, run_id=run_id, name=name, cost=0.25)
        if tools is None:
            barrier.wait(10)
        with pytest.raises(HoldLost):
            tool()

    def model(step: object) -> str:
        for name, fn in (
            tools or {"charge": lambda: ran.append(1), "refund": lambda: ran.append(1)}
        ).items():
            workers.append(Worker(one, name, fn))
            if tools:
                assert until(lambda: len(ran.reserved) == len(workers), 10)
        for worker in workers:
            worker.join(20)
        raise RuntimeError("the card service is down")

    with pytest.raises(RuntimeError):
        _start(store, run_id, model)
    for worker in workers:
        if worker.raised is not None:
            raise worker.raised
    late = _late_rows(store, run_id)
    assert len(late) == 2
    [tried] = _tries(store, run_id)
    assert (tried["outcome"], tried["error"]) == ("error", "RuntimeError")
    assert sorted(tried["spend_rows"]) == sorted(late)
    _assert_each_row_on_one_try(store, run_id)


def test_two_threads_that_bill_late_at_once_write_one_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "late-two-threads")
    ran = _tools_lose_their_holds(monkeypatch, store, run_id)
    # Hold the first bill between reading that the try has no event and writing one, until
    # the second bill gets there too or cannot: with no lock both get there and each writes.
    both = threading.Barrier(2)
    real = steps._error_detail

    def error_detail(app: object, exc: BaseException) -> dict:
        if isinstance(exc, Fenced):
            with contextlib.suppress(threading.BrokenBarrierError):
                both.wait(timeout=0.5)
        return real(app, exc)

    monkeypatch.setattr(steps, "_error_detail", error_detail)
    _two_threads_bill_late(store, run_id, ran)


def test_two_threads_that_run_in_the_other_order_than_they_reserved_both_bill_late(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "late-other-order")
    ran = _tools_lose_their_holds(monkeypatch, store, run_id)
    refund_ran = threading.Event()

    def charge() -> None:
        # The first thread to reserve runs its tool last, once the refund tool has run.
        assert refund_ran.wait(10)
        ran.append(1)

    def refund() -> None:
        ran.append(1)
        refund_ran.set()

    _two_threads_bill_late(store, run_id, ran, {"charge": charge, "refund": refund})


def test_two_threads_that_bill_late_write_one_event_in_every_trial(tmp_path: Path) -> None:
    for trial in range(30):
        store, run_id = str(tmp_path / f"trial-{trial}.sqlite"), f"late-trial-{trial}"
        with pytest.MonkeyPatch.context() as patch:
            _two_threads_bill_late(store, run_id, _tools_lose_their_holds(patch, store, run_id))


def test_a_reply_that_lost_its_row_is_billed_late_and_the_next_start_calls_again(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "late-reply")
    calls: list[str] = []

    def model(step: StepInput) -> str:
        calls.append(step.step)
        if len(calls) == 1:
            _lose_the_row(store, run_id)
        return f"{step.step} reply {len(calls)}"

    plan = partial(_run, store, run_id, model, Step("plan"), Step("after"), call_cost=0.01)
    with pytest.raises(Fenced):
        plan()
    result = plan()
    assert result.status == "done"
    assert result.outputs["plan"] == {"text": "plan reply 2"}
    assert calls == ["plan", "plan", "after"]
    rows = _rows(store, run_id, "step_key", "status", "late_billed")
    plan_key = f"{run_id}:plan"
    assert sorted(row for row in rows if row[0].startswith(plan_key)) == [
        (plan_key, "released", False),
        (plan_key, "settled", False),
        (f"{plan_key}#late", "settled", True),
    ]


@pytest.mark.parametrize("first_settles", [False, True], ids=["replay-first", "owner-first"])
def test_a_reply_a_second_start_is_replaying_is_billed_once(
    tmp_path: Path, backend: str, first_settles: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "replaying")
    calls: list[int] = []

    def model(step: object) -> str:
        calls.append(1)
        return "Welcome, Sam!"

    # The first start, of Keel 0.1, stores its reply, and its lease runs out before it settles.
    with _crash_at("before_settle"), pytest.raises(RunCrash):
        _start(store, run_id, model)
    store_reply(store, f"{run_id}:welcome", "Welcome, Sam!")
    [(_status, _cost, token)] = _spend(store, run_id)
    expire_spend(store, run_id)
    with SpendLedger(store) as ledger:
        [row] = ledger.rows(run_id)
        late = partial(ledger.settle_late, row.id, owner_token=token, cost_usd=_STEP_COST)
        assert not first_settles or late()
        # The second start replays the stored reply and settles the row it finds left.
        assert _start(store, run_id, model) == "done"
        late()
    assert calls == [1]
    # One charge on the step's own row: the first start's late bill when it settled first,
    # else the replay's settle, which the first start then finds settled.
    assert _rows(store, run_id, "step_key", "status", "late_billed", "cost_usd") == [
        (f"{run_id}:welcome", "settled", first_settles, pytest.approx(_STEP_COST))
    ]
    assert _start(store, run_id, model) == "done"
    assert calls == [1]
    assert run_status(store, run_id).settled_usd == pytest.approx(_STEP_COST)


# The ledger: a row settled after its lease ran out is a late bill.

_WAYS = pytest.mark.parametrize("way", ["model turn", "tool result"])


def _reserve_step(ledger: SpendLedger, run_id: str, step: str, cap: float) -> int:
    return ledger.reserve_within(
        account_cap=math.inf,
        spend_cap=cap,
        **_row(run_id, step_key=f"{run_id}:{step}", owner_token=f"token-{step}"),
        lease_seconds=60,
    )


def _settle_stored(ledger: SpendLedger, row_id: int, way: str, step: str) -> bool:
    if way == "model turn":
        return ledger.settle_stored(row_id, cost_usd=0.01, owner_token=None, any_owner=True)
    return ledger.settle_stored(row_id, owner_token=f"token-{step}", cost_usd=0.01)


@_WAYS
@pytest.mark.parametrize("late", [True, False], ids=["lease-ran-out", "lease-live"])
def test_a_row_settled_after_its_lease_ran_out_is_billed_late_and_on_time_otherwise(
    tmp_path: Path, backend: str, way: str, late: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "late")
    with SpendLedger(store) as ledger:
        row_id = _reserve_step(ledger, run_id, "plan", 1.0)
        if late:
            expire_spend(store, run_id)
        assert _settle_stored(ledger, row_id, way, "plan")
    assert _rows(store, run_id, "step_key", "status", "late_billed") == [
        (f"{run_id}:plan", "settled", late)
    ]


@_WAYS
def test_a_charge_past_the_cap_from_an_uncounted_row_is_the_late_bill(
    tmp_path: Path, backend: str, way: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "late")
    with SpendLedger(store) as ledger:
        stalled = _reserve_step(ledger, run_id, "plan", 0.02)
        expire_spend(store, run_id)
        # The cap no longer counts the stalled row, so two more calls fit under $0.02.
        for step in ("draft", "send"):
            assert _settle_stored(ledger, _reserve_step(ledger, run_id, step, 0.02), way, step)
        assert _settle_stored(ledger, stalled, way, "plan")
        on_time = sum(r.cost_usd for r in ledger.rows(run_id) if not r.late_billed)
        assert (round(ledger.total(run_id), 6), round(on_time, 6)) == (0.03, 0.02)


def test_a_settled_step_is_charged_and_a_late_bill_is_too(tmp_path: Path) -> None:
    """A reserved row is not a charge, nor is a settled hold."""

    def reserve(key: str, cost: float) -> int:
        row = _row("job", provider="openai", model="gpt-5-mini", cost_usd=cost, step_key=key)
        row.update(input_tokens=1, output_tokens=1, owner_token=key.removeprefix("job:"))
        return ledger.reserve_within(account_cap=10, spend_cap=10, **row, lease_seconds=30)

    def charged(key: str) -> bool:
        return ledger.step_charged("job", key)

    with SpendLedger(tmp_path / "charged.sqlite") as ledger:
        reserve("job:open", 0.1)
        assert charged("job:open") is False
        plain = reserve("job:plain", 0.1)
        ledger.settle(plain, input_tokens=1, output_tokens=1, cost_usd=0.1, owner_token="plain")
        assert charged("job:plain") is True
        late = reserve("job:late", 0.2)
        assert ledger.settle_late(late, owner_token="late", cost_usd=0.2)
        assert charged("job:late") is True
        held = reserve_hold(
            ledger,
            run_id="job",
            model="lookup",
            step_key="job:hold",
            owner_token="hold",
            lease_seconds=30,
        )
        ledger.settle(held, input_tokens=0, output_tokens=0, cost_usd=0.0, owner_token="hold")
        assert charged("job:hold") is False
        parked = ledger._conn.execute(
            "SELECT provider, status FROM spend WHERE step_key = ?", ("job:hold",)
        ).fetchone()
        assert (parked["provider"], parked["status"]) == (HOLD_PROVIDER, "settled")


# A start that a later start overtook sends no paid call after the run is done.

_OPEN = Step("open_ticket", tool="open", system="tickets")
_TOOLS = (Tool("open", lambda: {"ticket": "T-1"}),)
_HIRE = "Onboard the new hire"


def _onboard_config(store: str, reply: Callable[[StepInput], str], llm: Any) -> RunConfig:
    return RunConfig(
        task=Task("onboard", _HIRE, (_OPEN, Step("draft")), spend_cap=1.0),
        tools=_TOOLS,
        store=store,
        reply=reply,
        call_cost=0.01,
        llm=llm,
        tool_allow=frozenset({"tickets"}),
    )


class _Calls:
    """Each model call A makes, and whether B had finished the run when it began and ended."""

    def __init__(self, store: str, run_id: str) -> None:
        self.seen: list[tuple[bool, bool]] = []
        self.done = False
        self.store, self.run_id = store, run_id

    def finish(self) -> None:
        with fake_clock() as clock:
            clock.advance(hours=1)
            b = _run(
                self.store,
                self.run_id,
                lambda step: "drafted by B",
                _OPEN,
                Step("draft"),
                goal=_HIRE,
                tools=_TOOLS,
                tool_allow={"tickets"},
            )
        assert b.status == "done"
        self.done = True

    def call(self, overtake: str = "before_first") -> str:
        began = self.done
        if not self.seen and overtake == "during_first":
            self.finish()
        self.seen.append((began, self.done))
        return f"part {len(self.seen)}"

    def finish_before(self, monkeypatch: pytest.MonkeyPatch, tail: str) -> None:
        """Finish the run once, just before the reservation whose step key ends with ``tail``."""
        real = SpendLedger.reserve_within
        fired: list[bool] = []

        def reserve(ledger: SpendLedger, **kwargs: Any) -> int:
            if not fired and str(kwargs.get("step_key") or "").endswith(tail):
                fired.append(True)
                self.finish()
            return real(ledger, **kwargs)

        monkeypatch.setattr(SpendLedger, "reserve_within", reserve)

    def assert_stopped(self, expected: int) -> None:
        assert len(self.seen) == expected
        # No call began after the run was done; a call in flight then ended after it.
        assert all(not began for began, _ended in self.seen)
        assert [ended for _began, ended in self.seen] == [True] * expected
        assert run_status(self.store, self.run_id).status == "done"
        assert ("reserved",) not in _rows(self.store, self.run_id, "status")


# Where B finishes the run: before A's first call reserves, or while that call is in flight.
@pytest.mark.parametrize(("overtake", "calls"), [("before_first", 0), ("during_first", 1)])
@pytest.mark.parametrize("surface", ["metered", "live_complete"])
def test_a_stale_model_step_sends_no_call_after_the_run_is_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    overtake: str,
    calls: int,
    surface: str,
) -> None:
    store, run_id = store_case(tmp_path, backend, f"stale-{surface}-{overtake}")
    seen = _Calls(store, run_id)

    class Client:
        model = "fake"

        async def complete(self, request: CompletionRequest) -> Completion:
            return Completion(content=seen.call(overtake), priced_usd=0.01)

        def price(self) -> float:
            return 0.01

    def draft(step: StepInput) -> str:
        if surface == "metered":
            return " ".join(current_model().complete(step.goal) for _ in range(5))
        return " ".join(live_complete(step.goal, client=Client()) for _ in range(5))

    if overtake == "before_first":
        tail = ":draft:call:1" if surface == "metered" else ":draft:live:1"
        seen.finish_before(monkeypatch, tail)
    llm = SimpleNamespace(complete=lambda prompt: seen.call(overtake))
    with pytest.raises(Fenced):
        _onboard_config(store, draft, llm if surface == "metered" else None).run(run_id)
    seen.assert_stopped(calls)


def test_a_replay_that_read_a_reply_since_dropped_leaves_the_new_tries_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """A replay reads the stored reply, then settles the row a dead worker left behind it.
    Between the two a retry may drop the reply, and the row found then is the new try's."""

    store, run_id = store_case(tmp_path, backend, "stale-replay")
    calls: list[str] = []
    called = Pause()

    def model(step: StepInput) -> str:
        me = threading.current_thread().name
        calls.append(me)
        if me == "B":
            called.inside.set()
            assert called.go.wait(WAIT)
        return f"from {me}"

    def start() -> RunResult:
        return run(
            name="plan",
            goal="Plan the first week",
            steps=(Step("plan"),),
            store=store,
            run_id=run_id,
            model=model,
            spend_cap=5.0,
            call_cost=0.01,
        )

    assert Worker(start, name="A").result().outputs["plan"]["text"] == "from A"
    replay = pause_at(monkeypatch, steps, "settle_orphan", when=on_thread("C"))
    third = Worker(start, name="C")
    replay.wait()
    retry_from(store, run_id, "plan", by="ops")
    second = Worker(start, name="B")
    called.wait()
    replay.release()
    assert third.result().outputs["plan"]["text"] == "from A"
    assert _rows(store, run_id, "status") == [("settled",), ("reserved",)]
    called.release()
    # The new try keeps its row, so its reply is stored and paid for once.
    assert second.result().outputs["plan"]["text"] == "from B"
    assert start().outputs["plan"]["text"] == "from B"
    assert calls == ["A", "B"]
    assert _total(store, run_id) == pytest.approx(0.02)


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(1) as executor:
        # Start the worker thread now, before any step binds its fence.
        executor.submit(lambda: None).result()
        yield executor


# Where the step calls ``current_model().complete``: a thread it starts, a pool made before the
# run, or a task on an event loop it runs.
@pytest.mark.parametrize("where", ["thread", "pool", "task"])
@pytest.mark.parametrize("stale", [False, True], ids=["live", "stale"])
def test_a_model_call_off_the_step_thread_is_settled_or_refused_when_stale(
    tmp_path: Path,
    backend: str,
    where: str,
    stale: bool,
    pool: ThreadPoolExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, run_id = store_case(tmp_path, backend, f"off-step-{where}")
    seen = _Calls(store, run_id)

    def off_the_step(fn: Callable[[], str]) -> str:
        if where == "pool":
            return pool.submit(fn).result()
        if where == "task":

            async def main() -> str:
                async def one() -> str:
                    return fn()

                return await asyncio.create_task(one())

            return asyncio.run(main())
        return str(Worker(fn).result())

    def draft(step: StepInput) -> str:
        client = current_model()
        return " ".join(off_the_step(lambda: client.complete(step.goal)) for _ in range(3))

    config = _onboard_config(store, draft, SimpleNamespace(complete=lambda prompt, /: seen.call()))
    if stale:
        # A stale call is refused before it is sent.
        seen.finish_before(monkeypatch, ":draft:call:1")
        with pytest.raises(Fenced):
            config.run(run_id)
        seen.assert_stopped(0)
        return
    result = config.run(run_id)
    assert result.status == "done"
    assert result.outputs["draft"] == {"text": "part 1 part 2 part 3"}
    assert len(seen.seen) == 3
    rows = _rows(store, run_id, "step_key", "status")
    settled_keys = sorted(key for key, status in rows if status == "settled")
    assert settled_keys == [f"{run_id}:draft:call:{n}" for n in (1, 2, 3)]


# What the HTTP stack says about whether a request was sent.

_HTTPX_CLIENTS = (httpx.Client, httpx.AsyncClient)


@pytest.fixture
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """The wrappers' retry layer backs off without waiting, and a mocked HTTP client opens."""
    made = RetryLayer.__init__

    def quick(self: RetryLayer, policy: RetryPolicy | None = None) -> None:
        made(self, policy)
        self._clock = SimpleNamespace(time=lambda: 0.0, sleep=lambda _seconds: None)

    monkeypatch.setattr(RetryLayer, "__init__", quick)
    monkeypatch.setattr(httpx, "Client", _HTTPX_CLIENTS[0])
    monkeypatch.setattr(httpx, "AsyncClient", _HTTPX_CLIENTS[1])


def _req() -> httpx.Request:
    return httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def _cls(module: str, name: str, *bases: type) -> type[BaseException]:
    return type(name, bases or (Exception,), {"__module__": module})


# Classes named and placed as each library places them, without installing the library.
HTTPX2_CONNECT = _cls("httpx2._exceptions", "ConnectError")
HTTPX2_CONNECT_TIMEOUT = _cls("httpx2._exceptions", "ConnectTimeout")
HTTPX2_READ_TIMEOUT = _cls("httpx2._exceptions", "ReadTimeout")
HTTPCORE_CONNECT = _cls("httpcore._exceptions", "ConnectError")
AIOHTTP_CONNECTOR = _cls("aiohttp.client_exceptions", "ClientConnectorError", OSError)
AIOHTTP_DNS = _cls("aiohttp.client_exceptions", "ClientConnectorDNSError", AIOHTTP_CONNECTOR)
AIOHTTP_CONNECT_TIMEOUT = _cls("aiohttp.client_exceptions", "ConnectionTimeoutError")
AIOHTTP_DISCONNECTED = _cls("aiohttp.client_exceptions", "ServerDisconnectedError")
SDK_CONNECTION = _cls("anthropic._exceptions", "APIConnectionError")
SDK_TIMEOUT = _cls("anthropic._exceptions", "APITimeoutError", SDK_CONNECTION)


def _from(outer: BaseException, inner: BaseException) -> BaseException:
    outer.__cause__ = inner
    return outer


def _requests_error(refused: bool) -> BaseException:
    requests = pytest.importorskip("requests")
    urllib3 = pytest.importorskip("urllib3")
    if refused:
        opened = urllib3.exceptions.NewConnectionError(None, "Failed to establish a new connection")
        cause = urllib3.exceptions.MaxRetryError(None, "/v1/messages", reason=opened)
    else:
        cause = urllib3.exceptions.ProtocolError("Connection aborted.", ConnectionResetError(54))
    return requests.exceptions.ConnectionError(cause)


_NEVER_OPENED = {
    "httpx2": lambda: HTTPX2_CONNECT("[Errno 61] Connection refused"),
    "httpx2-connect-timeout": lambda: HTTPX2_CONNECT_TIMEOUT("timed out"),
    "sdk-from-httpx2": lambda: _from(SDK_CONNECTION("Connection error."), HTTPX2_CONNECT("x")),
    "sdk-from-httpcore": lambda: _from(SDK_CONNECTION("Connection error."), HTTPCORE_CONNECT("x")),
    "sdk-from-httpx": lambda: _from(SDK_CONNECTION("Connection error."), httpx.ConnectError("x")),
    "aiohttp-dns": lambda: AIOHTTP_DNS("no such host"),
    "aiohttp-connect-timeout": lambda: AIOHTTP_CONNECT_TIMEOUT("connect timed out"),
    "refused": lambda: ConnectionRefusedError(61, "Connection refused"),
    "dns": lambda: socket.gaierror(8, "nodename nor servname provided"),
    "requests-urllib3": lambda: _requests_error(refused=True),
}
_MAYBE_SENT = {
    "httpx2-read-timeout": lambda: HTTPX2_READ_TIMEOUT("read timed out"),
    "sdk-timeout": lambda: _from(SDK_TIMEOUT("Request timed out."), HTTPX2_READ_TIMEOUT("read")),
    "aiohttp-disconnected": lambda: AIOHTTP_DISCONNECTED("Server disconnected"),
    "reset": lambda: ConnectionResetError(54, "Connection reset by peer"),
    "requests-reset": lambda: _requests_error(refused=False),
}


@pytest.mark.parametrize("error", [*_NEVER_OPENED, *_MAYBE_SENT])
def test_only_a_connection_that_never_opened_is_never_billed(error: str) -> None:
    make = {**_NEVER_OPENED, **_MAYBE_SENT}[error]
    assert bool(never_billed(make())) is (error in _NEVER_OPENED)


class Raises:
    """A Messages and Chat Completions client whose every request ends in ``make()``."""

    def __init__(self, make: Callable[[], BaseException]) -> None:
        self.make = make
        self.sent = 0
        self.messages = self
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> Any:
        self.sent += 1
        raise self.make()


def _times_out() -> Raises:
    return Raises(lambda: httpx.ReadTimeout("read timed out", request=_req()))


def _charged(store: str, run_id: str) -> int:
    return sum(1 for (status,) in _rows(store, run_id, "status") if status == "settled")


def _sdk_http(sdk: Any) -> Any:
    """The HTTP library the SDK is built on: ``httpx2`` for anthropic 2.x, else ``httpx``."""
    with contextlib.suppress(ImportError):
        import httpx2

        if sdk.__version__.split(".")[0] >= "2":
            return httpx2
    return httpx


@pytest.mark.usefixtures("_no_backoff")
@pytest.mark.parametrize("real", [False, True], ids=["shaped-like-it", "real-sdk"])
def test_a_refused_connection_with_an_httpx2_sdk_is_not_charged(tmp_path: Path, real: bool) -> None:
    client: Any = Raises(lambda: _from(SDK_CONNECTION("Connection error."), HTTPX2_CONNECT("no")))
    error: type[BaseException] = SDK_CONNECTION
    if real:
        anthropic = pytest.importorskip("anthropic")
        httpx2 = pytest.importorskip("httpx2")

        def refuse(request: Any) -> Any:
            raise httpx2.ConnectError("[Errno 61] Connection refused", request=request)

        transport = httpx2.MockTransport(refuse)
        client = anthropic.Anthropic(
            api_key="sk-ant-test", http_client=httpx2.Client(transport=transport)
        )
        error = anthropic.APIConnectionError
    store = empty_store(tmp_path / "keel.sqlite")
    with wrap_messages(client, store=store, spend_cap=0.005, run_id="down") as wrapped:
        for _ in range(10):
            with pytest.raises(error):
                wrapped.messages.create(**ASK)
    assert _total(store, "down") == 0
    assert ("settled",) not in _rows(store, "down", "status")


class SdkLike:
    """An SDK client that retries a timed-out request itself, as anthropic and openai do."""

    def __init__(self, max_retries: int, sent: list[int]) -> None:
        self.max_retries, self.sent = max_retries, sent
        self.messages = self

    def with_options(self, *, max_retries: int) -> "SdkLike":
        return SdkLike(max_retries, self.sent)

    def create(self, **kwargs: Any) -> Any:
        self.sent[0] += self.max_retries + 1  # each request reached the provider
        raise httpx.ReadTimeout("read timed out", request=_req())


@pytest.mark.usefixtures("_no_backoff")
@pytest.mark.parametrize("retries", [2, 4, None], ids=["sdk-like-2", "sdk-like-4", "real-sdk"])
def test_every_request_the_sdk_would_send_is_charged(tmp_path: Path, retries: int | None) -> None:
    sent = [0]
    client: Any = SdkLike(retries or 0, sent)
    error: type[BaseException] = httpx.ReadTimeout
    if retries is None:
        anthropic = pytest.importorskip("anthropic")
        lib = _sdk_http(anthropic)

        def timeout(request: Any) -> Any:
            sent[0] += 1
            raise lib.ReadTimeout("read timed out", request=request)

        http = lib.Client(transport=lib.MockTransport(timeout))
        client, error = (
            anthropic.Anthropic(api_key="sk-ant-test", http_client=http),
            anthropic.APITimeoutError,
        )
    store = empty_store(tmp_path / "keel.sqlite")
    with wrap_messages(client, store=store, spend_cap=10.0, run_id="s") as wrapped:
        with pytest.raises(error):
            wrapped.messages.create(**ASK)
    # The user's retry count is Keel's: the same requests go out, and each is charged.
    assert client.max_retries == (retries or 2)
    assert sent[0] == client.max_retries + 1
    assert _charged(store, "s") == sent[0]


@pytest.mark.usefixtures("_no_backoff")
def test_bill_unknown_tells_telemetry_what_it_charged(tmp_path: Path) -> None:
    settled_events: list[dict[str, Any]] = []

    class Spy:
        def start(self, kind: str, fields: dict[str, Any]) -> None:
            return None

        def event(self, name: str, fields: dict[str, Any]) -> None:
            if name == "spend.settled":
                settled_events.append(fields)

    store = empty_store(tmp_path / "keel.sqlite")
    client = Raises(lambda: RuntimeError("stream reset by peer after the request was sent"))
    earlier = hooks.installed()
    hooks.install(Spy())
    try:
        with wrap_messages(client, store=store, spend_cap=10.0, run_id="t") as wrapped:
            with pytest.raises(RuntimeError):
                wrapped.messages.create(**ASK)
    finally:
        hooks.install(earlier)
    with SpendLedger(store) as ledger:
        [billed] = [r for r in ledger.rows("t") if r.status == "settled"]
    told = [f for f in settled_events if f.get("row_id") == billed.id]
    assert told and told[0]["cost_usd"] == pytest.approx(billed.cost_usd)
    assert told[0]["run_id"] == "t" and told[0]["model"] == billed.model


@pytest.mark.parametrize("step_key", [None, "a:0"])
def test_bill_unknown_charges_a_row_an_operator_abandoned(
    tmp_path: Path, step_key: str | None
) -> None:
    with SpendLedger(empty_store(tmp_path / "keel.sqlite")) as ledger:
        row = ledger.reserve(
            **_row("a", provider="anthropic", model=HAIKU, cost_usd=0.02, step_key=step_key)
            | {"input_tokens": 10, "output_tokens": 10}
        )
        # What release_stuck_hold writes.
        ledger._conn.execute("UPDATE spend SET status = ? WHERE id = ?", (ABANDONED, row))
        assert ledger.bill_unknown(row, owner_token=None) is True
        assert ledger.total("a") == pytest.approx(0.02)
        [billed] = [r for r in ledger.rows("a") if r.status == "settled"]
        assert billed.late_billed


@pytest.mark.usefixtures("_no_backoff")
def test_an_estimate_past_the_cap_says_it_is_keel_s_estimate(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    with wrap_messages(_times_out(), store=store, spend_cap=0.0008, run_id="e") as wrapped:
        with pytest.raises(BudgetExceeded) as raised:
            wrapped.messages.create(**ASK)
    assert "Keel's estimate" in str(raised.value)
    assert "the provider billed" not in str(raised.value)


def _billed_estimate(path: Path) -> tuple[str, int, float, float]:
    """A store whose run ``v`` has a timed-out call charged at its estimate; returns the store,
    that row, its amount and the run's total."""
    store = empty_store(path)
    with wrap_messages(_times_out(), store=store, spend_cap=10.0, run_id="v") as wrapped:
        with pytest.raises(httpx.ReadTimeout):
            wrapped.messages.create(**ASK)
    with SpendLedger(store) as ledger:
        row = next(r for r in ledger.rows("v") if (r.step_key or "").endswith("#est#billed"))
        return store, row.id, row.cost_usd, ledger.total("v")


@pytest.mark.usefixtures("_no_backoff")
def test_an_operator_voids_an_estimate_the_provider_did_not_bill(tmp_path: Path) -> None:
    store, row, amount, total = _billed_estimate(tmp_path / "keel.sqlite")
    # A void needs a note and a billed row.
    with pytest.raises(ValueError, match="note"):
        void_billed_charge(store, row, by="ana", note=" ")
    rows = _rows(store, "v", "id", "step_key")
    own = next(i for i, key in rows if not (key or "").endswith("#billed"))
    with pytest.raises(ValueError, match="not a settled charge|a call's own charge"):
        void_billed_charge(store, own, by="ana", note="not mine")
    voided = void_billed_charge(store, row, by="ana", note="usage page shows no request")
    assert voided.id == row and voided.cost_usd == pytest.approx(amount)
    assert _total(store, "v") == pytest.approx(total - amount)
    assert (row, ABANDONED) in _rows(store, "v", "id", "status")
    with Store(store, policy=None) as db:
        events = db.fetchall(
            "SELECT value FROM events WHERE entity = ? AND field = 'operator_action'", ("v",)
        )
    actions = [json.loads(e["value"]) for e in events]
    assert [a["action"] for a in actions] == ["void_charge"]
    assert actions[0]["by"] == "ana" and actions[0]["note"] == "usage page shows no request"
    with pytest.raises(ValueError, match="voided or released already"):
        void_billed_charge(store, row, by="ana", note="again")
    # keel runs void-charge does the same.
    store, row, amount, total = _billed_estimate(tmp_path / "cli.sqlite")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = runs_main(
            ["void-charge", str(row), "--store", store, "--by", "ana", "--note", "no request"]
        )
    assert code == 0
    assert f"voided charge {row} of run v" in out.getvalue()
    assert _total(store, "v") == pytest.approx(total - amount)
    # A note is required on the command line too.
    with contextlib.redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
        runs_main(["void-charge", str(row), "--store", store, "--by", "ana"])


# The provider took the request and started its answer; then the socket drops.
_CREATED = {
    "type": "response.created",
    "sequence_number": 0,
    "response": {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "gpt-5-mini",
        "status": "in_progress",
        "output": [],
        "tool_choice": "auto",
        "tools": [],
        "parallel_tool_calls": False,
    },
}


def _sdk(port: int) -> Any:
    from openai import AsyncOpenAI

    return AsyncOpenAI(
        api_key="sk-test",
        base_url=f"http://127.0.0.1:{port}/v1",
        websocket_base_url=f"ws://127.0.0.1:{port}/v1",
    )


def _frames_over_a_dropped_websocket(run_on: Callable[[int], Any]) -> int:
    """Serve a websocket that drops each request after its first frame; returns how many
    requests ``run_on(port)`` sent."""
    websockets = pytest.importorskip("websockets")
    frames: list[dict[str, Any]] = []

    async def handler(ws: Any) -> None:
        async for raw in ws:
            frames.append(json.loads(raw))
            await ws.send(json.dumps(_CREATED))
            await ws.close(code=1011)
            return

    async def serve() -> None:
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            await run_on(server.sockets[0].getsockname()[1])

    asyncio.run(serve())
    return len(frames)


async def _agents_over_a_websocket(port: int, store: str) -> None:
    from agents import Agent, ModelSettings, set_tracing_disabled
    from agents.models.openai_responses import OpenAIResponsesWSModel

    from keel.integrations.openai_agents import guarded_model, run_agent

    set_tracing_disabled(True)
    inner = OpenAIResponsesWSModel(model="gpt-5-mini", openai_client=_sdk(port))
    with guarded_model(inner, store=store, run_id="ws", spend_cap=5.0) as model:
        agent = Agent(name="a", model=model, model_settings=ModelSettings(max_tokens=100))
        await run_agent(agent, "hi")


async def _pydantic_ai_over_a_websocket(port: int, store: str) -> None:
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from keel.integrations.pydantic_ai import guarded_model

    inner = OpenAIResponsesModel("gpt-5-mini", provider=OpenAIProvider(openai_client=_sdk(port)))
    settings = {"max_tokens": 100, "openai_transport": "websocket"}
    with guarded_model(inner, store=store, run_id="ws", spend_cap=5.0) as model:
        await Agent(model).run("hi", model_settings=settings)


@pytest.mark.usefixtures("_no_backoff")
@pytest.mark.parametrize(
    ("library", "agent_run"),
    [("agents", _agents_over_a_websocket), ("pydantic_ai", _pydantic_ai_over_a_websocket)],
    ids=["openai-agents", "pydantic-ai"],
)
def test_an_agent_library_charges_each_request_sent_over_a_websocket(
    tmp_path: Path, library: str, agent_run: Callable[[int, str], Any]
) -> None:
    pytest.importorskip(library)
    store = empty_store(tmp_path / "k.sqlite")

    async def run_on(port: int) -> None:
        with pytest.raises(Exception):  # noqa: B017 - the SDK's error, however wrapped
            await agent_run(port, store)

    # The client's default of 2 retries: three requests, three charges.
    assert _frames_over_a_dropped_websocket(run_on) == 3
    assert _charged(store, "ws") == 3


@pytest.mark.usefixtures("_no_backoff")
def test_only_the_agents_sdk_http_models_have_their_requests_counted() -> None:
    pytest.importorskip("agents")
    from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
    from agents.models.openai_responses import OpenAIResponsesModel, OpenAIResponsesWSModel

    from keel.integrations.openai_agents import _sends_over_http

    class Mine(OpenAIResponsesModel):
        pass

    sdk = _sdk(1)
    assert _sends_over_http(OpenAIResponsesModel(model="m", openai_client=sdk))
    assert _sends_over_http(OpenAIChatCompletionsModel(model="m", openai_client=sdk))
    assert not _sends_over_http(OpenAIResponsesWSModel(model="m", openai_client=sdk))
    assert not _sends_over_http(Mine(model="m", openai_client=sdk))


def test_pydantic_ai_reads_a_websocket_transport_from_the_settings() -> None:
    pytest.importorskip("pydantic_ai")
    from keel.integrations.pydantic_ai import _over_websocket

    assert _over_websocket({"openai_transport": "websocket"})
    assert _over_websocket({"max_tokens": 9, "some_transport": "websocket"})
    assert not _over_websocket({"openai_transport": "http"})
    assert not _over_websocket({})


def _try(counted: bool | RequestHook | None, exc: BaseException | None, requests: int = 0) -> Any:
    sends, token = watch()
    try:
        with sending(counted=counted):
            sends.requests = requests
            if exc is not None:
                raise exc
    except BaseException:
        pass
    finally:
        stop_watching(token)
    return sends


_UNSENT_PROOF = [
    NotSent("refused before sending"),
    ValueError("streaming is required for long requests"),
    TypeError("create() missing 1 required argument"),
    ImportError("needs the extra"),
    httpx.ConnectError("[Errno 61] Connection refused"),
]
_NO_PROOF = [
    RuntimeError("WebSocket response interrupted before completion"),
    ConnectionResetError("connection reset by peer"),
    TimeoutError("read timed out"),
    json.JSONDecodeError("bad frame", "{", 0),
    UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"),
    OSError("socket closed"),
]


@pytest.mark.parametrize("exc", _UNSENT_PROOF + _NO_PROOF, ids=lambda exc: type(exc).__name__)
def test_a_try_is_released_only_on_proof_it_was_not_sent(exc: BaseException) -> None:
    unsent = exc in _UNSENT_PROOF
    assert bool(proves_unsent(exc)) is unsent
    sends = _try(RequestHook(), exc)
    # With no proof, a try is billed whatever the hook saw.
    assert (bool(sends.unsent), bool(sends.billed)) == (unsent, not unsent)


def test_a_pydantic_validation_error_is_no_proof() -> None:
    pydantic = pytest.importorskip("pydantic")

    class Answer(pydantic.BaseModel):
        n: int

    with pytest.raises(pydantic.ValidationError) as raised:
        Answer.model_validate({"n": "x"})
    assert not proves_unsent(raised.value)


def test_a_try_without_a_trusted_hook_is_judged_by_its_error_alone() -> None:
    assert _try(None, ValueError("bad argument")).billed
    assert not _try(None, ValueError("bad argument")).unsent
    # NotSent proves itself: the provider never saw it (``charge_known``).
    assert not _try(None, NotSent("x")).billed
    # A request went out: an argument error after it proves nothing.
    assert _try(RequestHook(), ValueError("x"), requests=1).billed
    # A hook that missed a try that answered is not trusted again.
    hook = RequestHook()
    _try(hook, None, requests=1)
    assert hook
    _try(hook, None, requests=0)
    assert not hook
    # The next failed try is billed, as if no hook were on the client.
    assert _try(hook, ValueError("refused before sending")).billed


class _Status(Exception):
    def __init__(self, status: int, headers: dict[str, str]) -> None:
        super().__init__(f"status {status}")
        self.status_code = status
        self.headers = httpx.Headers(headers)


def test_x_should_retry_and_retry_after_are_read_and_a_long_wait_ignored() -> None:
    assert not classify_failure(_Status(500, {"x-should-retry": "false"})).retryable
    assert classify_failure(_Status(500, {})).retryable
    assert classify_failure(_Status(409, {"x-should-retry": "true"})).retryable
    assert not classify_failure(_Status(409, {})).retryable
    assert classify_failure(_Status(429, {"retry-after-ms": "1500"})).retry_after == 1.5
    assert classify_failure(_Status(429, {"retry-after": "7"})).retry_after == 7.0
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=20), usegmt=True)
    wait = classify_failure(_Status(429, {"retry-after": when})).retry_after
    assert wait is not None and 15 <= wait <= 21
    # Over 60 s: ignored, and Keel's own backoff used, as the SDKs do.
    assert classify_failure(_Status(429, {"retry-after": "600"})).retry_after is None
    assert classify_failure(_Status(429, {"retry-after-ms": "90000"})).retry_after is None


def test_the_retry_layer_stops_at_total_seconds() -> None:
    layer = RetryLayer(RetryPolicy(max_attempts=10, base_delay=4.0, total_seconds=30.0))
    slept: list[float] = []
    layer._clock = SimpleNamespace(time=lambda: sum(slept), sleep=slept.append)
    calls = 0

    async def failing(_request: CompletionRequest) -> Any:
        nonlocal calls
        calls += 1
        raise _Status(503, {})

    request = CompletionRequest(model="m", messages=[Message(role="user", content="hi")])
    with pytest.raises(_Status):
        asyncio.run(layer(request, failing))
    # Waits of 4, 8 and 16 s fit in 30 s; the next, 32 s, does not.
    assert slept == [4.0, 8.0, 16.0]
    assert calls == 4


def _timing_out_sdk(sent: list[Any]) -> Any:
    openai = pytest.importorskip("openai")
    import importlib

    lib = vars(importlib.import_module("openai._base_client")).get("httpx2", httpx)
    async_cls = lib.AsyncClient if lib is not httpx else _HTTPX_CLIENTS[1]

    async def handle(request: Any) -> Any:
        sent.append(request)
        raise lib.ReadTimeout("read timed out", request=request)

    return openai.AsyncOpenAI(
        api_key="sk-test", http_client=async_cls(transport=lib.MockTransport(handle))
    )


@pytest.mark.usefixtures("_no_backoff")
@pytest.mark.parametrize(("retries", "requests"), [(4, 5), (0, 1)])
def test_pydantic_ai_takes_its_tries_from_a_runs_max_retries(
    tmp_path: Path, retries: int, requests: int
) -> None:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from keel.integrations.pydantic_ai import guarded_model

    sent: list[Any] = []
    provider = OpenAIProvider(openai_client=_timing_out_sdk(sent))
    inner = OpenAIChatModel("gpt-5.4-mini", provider=provider)
    store = empty_store(tmp_path / "k.sqlite")
    settings = {"max_tokens": 100, "max_retries": retries}
    with guarded_model(inner, store=store, run_id="p", spend_cap=5.0) as model:
        with pytest.raises(Exception):  # noqa: B017 - the SDK's timeout error, however wrapped
            asyncio.run(Agent(model).run("hi", model_settings=settings))
    assert len(sent) == requests
    assert _charged(store, "p") == requests


class _Sdk:
    def __init__(self, http: Any, **options: Any) -> None:
        self._client = http
        self.options = options
        self.max_retries = options.get("max_retries", 2)

    def with_options(self, **options: Any) -> "_Sdk":
        # As anthropic before 2.6 did: a copy without ``http_client`` gets a fresh one.
        return _Sdk(options.get("http_client") or object(), **options)


@pytest.mark.usefixtures("_no_backoff")
def test_the_quiet_copy_sends_through_the_users_http_client() -> None:
    http = _HTTPX_CLIENTS[0](transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    try:
        quiet = quiet_copy(_Sdk(http))
        assert quiet is not None
        assert quiet._client is http
        assert quiet.options["max_retries"] == 0
    finally:
        http.close()


# A wrapped turn: checkpointed, then settled, with another worker in between.


def _reply(text: str, incoming: int = IN, outgoing: int = OUT) -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=incoming, output_tokens=outgoing),
        model=HAIKU,
    )


def _messages_client(calls: list, text: str = "done") -> SimpleNamespace:
    def create(**kwargs: Any) -> SimpleNamespace:
        calls.append(1)
        return _reply(text)

    client = SimpleNamespace(create=create)
    client.messages = client
    return client


def _openai_client(calls: list) -> SimpleNamespace:
    def create(**kwargs: Any) -> SimpleNamespace:
        calls.append(1)
        message = SimpleNamespace(role="assistant", content="done", tool_calls=None)
        return SimpleNamespace(
            id="chatcmpl-1",
            model="gpt-5-mini",
            choices=[SimpleNamespace(index=0, message=message, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=IN, completion_tokens=OUT),
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _client(kind: str) -> tuple[SimpleNamespace, list[int]]:
    """A client of ``kind`` that answers ``done``, and the list each of its calls is added to."""
    calls: list[int] = []
    return (_messages_client(calls) if kind == "messages" else _openai_client(calls)), calls


def _creates(kind: str, client: SimpleNamespace) -> SimpleNamespace:
    """The object whose ``create`` sends a request."""
    return client if kind == "messages" else client.chat.completions


def _turn(
    kind: str,
    client: SimpleNamespace,
    store: str,
    run_id: str,
    asked: str = "hi",
    ledger: str | None = None,
) -> Any:
    # Not a with block: leaving one would record a kill as the run's failure.
    policy = None if ledger is None else Policy(spend_cap=1.0, ledger=ledger)
    if kind == "messages":
        wrapped = wrap_messages(client, store=store, spend_cap=1.0, run_id=run_id, policy=policy)
        send = partial(wrapped.messages.create, model=HAIKU)
    else:
        wrapped = wrap_openai(client, store=store, spend_cap=1.0, run_id=run_id, policy=policy)
        send = partial(wrapped.chat.completions.create, model="gpt-5-mini")
    try:
        return send(max_tokens=64, messages=[{"role": "user", "content": asked}])
    finally:
        wrapped.close()


def _text(reply: Any) -> str:
    choices = getattr(reply, "choices", None)
    return str(choices[0].message.content) if choices else str(reply.content[0].text)


def _usage_rows(store: str, run_id: str) -> list[tuple]:
    return sorted(
        _rows(store, run_id, "step_key", "status", "late_billed", "input_tokens", "output_tokens")
    )


def _step_key(store: str, run_id: str) -> str:
    [key] = {key.partition("#")[0] for (key,) in _rows(store, run_id, "step_key")}
    return key


@KINDS
def test_the_live_worker_gets_its_reply_when_a_replay_settled_its_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, kind: str
) -> None:
    """With spend in a second database the reply is stored before the row is settled."""
    store, run_id = store_case(tmp_path, backend, f"live-{kind}")
    client, calls = _client(kind)
    spend = empty_store(tmp_path / "spend.sqlite")
    turn = partial(_turn, kind, client, store, run_id, ledger=spend)
    pause = pause_at(monkeypatch, SpendLedger, "_finish", when=off_main())
    first = Worker(turn)
    pause.wait()
    # A second worker replays the checkpoint and settles the first worker's row.
    replayed = turn()
    pause.release()
    first.join()
    assert first.raised is None
    assert _text(first.returned) == _text(replayed) == "done"
    assert calls == [1]
    assert _rows(spend, run_id, "status", "input_tokens", "output_tokens") == [("settled", IN, OUT)]


@KINDS
def test_a_turn_taken_over_with_spend_in_a_second_database_stores_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"second-{kind}")
    client, calls = _client(kind)
    spend = empty_store(tmp_path / "spend.sqlite")
    turn = partial(_turn, kind, client, store, run_id, ledger=spend)
    before(
        monkeypatch,
        SpendLedger,
        "still_held",
        lambda: _claim_the_row(spend, run_id),
        when=lambda: bool(calls),
    )
    with pytest.raises(HoldLost):
        turn()
    with Store(store, policy=None) as db:
        assert db.fetchall("SELECT key FROM idempotency WHERE key LIKE ?", (f"{run_id}:%:%",)) == []
    key = _step_key(spend, run_id)
    assert [row[:3] for row in _usage_rows(spend, run_id)] == [
        (key, "reserved", False),
        (f"{key}#late", "settled", True),
    ]


@KINDS
def test_a_reply_whose_store_write_outlasts_the_lease_is_charged_twice_in_a_second_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, kind: str
) -> None:
    """The order that is left, and no lock is held across two databases to close it: the row
    is renewed, the lease runs out before the reply is stored, another worker takes the row,
    and the reply is stored. The call is billed late, and the row is settled for the stored
    reply as well. Had the other worker called the model too: three charges for two calls."""

    store, run_id = store_case(tmp_path, backend, f"between-{kind}")
    client, calls = _client(kind)
    spend = empty_store(tmp_path / "spend.sqlite")
    turn = partial(_turn, kind, client, store, run_id, ledger=spend)
    before(monkeypatch, store_layers, "_put", lambda: _claim_the_row(spend, run_id))
    with pytest.raises(HoldLost):
        turn()
    expire_spend(spend, run_id)
    assert _text(turn()) == "done"
    assert calls == [1]
    key = _step_key(spend, run_id)
    assert _usage_rows(spend, run_id) == [
        (key, "settled", True, IN, OUT),
        (key + "#late", "settled", True, IN, OUT),
    ]


@pytest.mark.parametrize("named", ["relative", "link"])
def test_a_ledger_that_names_the_store_another_way_is_the_same_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: str
) -> None:
    """``Policy(ledger=)`` may name the store itself, by a relative path or through a link.
    The reply and its charge then go in one transaction, on one connection."""

    # A second connection would wait for the first one's lock this long.
    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "40")
    monkeypatch.chdir(tmp_path)
    store = empty_store(tmp_path / "one.sqlite")
    spend = "one.sqlite"
    if named == "link":
        (tmp_path / "link.sqlite").symlink_to(store)
        spend = str(tmp_path / "link.sqlite")
    # What puts the reply in the store on its own, when the ledger is another database.
    puts: list[object] = []
    put = store_layers._put
    monkeypatch.setattr(
        store_layers, "_put", lambda db, write: puts.append(db.path) or put(db, write)
    )
    client, calls = _client("messages")
    began = time.monotonic()
    assert _text(_turn("messages", client, store, "r1", ledger=spend)) == "done"
    assert time.monotonic() - began < 20
    assert (calls, puts) == ([1], [])
    assert _rows(store, "r1", "status", "late_billed") == [("settled", False)]


# Every ``PG*`` variable libpq reads for a parameter that can change the server or database.
_TARGET_VARIABLES = (
    "PGHOST",
    "PGHOSTADDR",
    "PGPORT",
    "PGDATABASE",
    "PGUSER",
    "PGSERVICE",
    "PGSERVICEFILE",
    "PGSYSCONFDIR",
    "PGOPTIONS",
    "PGTARGETSESSIONATTRS",
    "PGLOADBALANCEHOSTS",
)
_PLAIN = "postgresql://u@db.example:5432/app"


def _named(url: str, schema: str | None = None) -> StoreName:
    pytest.importorskip("psycopg")
    return StoreName.of(url, schema)


def _surely_one(left: str, right: str) -> bool:
    forth, back = _named(left).surely_same(_named(right)), _named(right).surely_same(_named(left))
    assert forth == back, (left, right)
    return forth


def test_two_files_whose_names_differ_only_in_case_are_asked_when_both_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where the default file system ignores case, a cap takes ``runs.db`` and ``Runs.db``
    for one file. A volume can still keep them apart, and a reply belongs in one of them."""

    monkeypatch.setattr(identity, "_FOLDS_NAMES", True)
    lower, upper = tmp_path / "runs.db", tmp_path / "Runs.db"
    # Before either exists the names are all there is to go by.
    assert StoreName.of(lower, None).surely_same(StoreName.of(upper, None))
    lower.touch()
    upper.touch()
    one_file = os.path.samefile(lower, upper)
    assert StoreName.of(lower, None).same(StoreName.of(upper, None))
    assert StoreName.of(lower, None).surely_same(StoreName.of(upper, None)) is one_file
    assert StoreName.of(upper, None).surely_same(StoreName.of(lower, None)) is one_file
    # Two files this file system does keep apart, as a volume that tells case apart would.
    monkeypatch.setattr(os.path, "samefile", lambda left, right: False)
    assert not StoreName.of(lower, None).surely_same(StoreName.of(upper, None))
    assert StoreName.of(lower, None).same(StoreName.of(upper, None))


def test_two_postgres_urls_are_one_database_only_when_each_writes_its_server_and_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reply is written into the ledger's database only when that is surely the store's:
    both URLs write host, port and database themselves, and they are equal."""

    for name in _TARGET_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "to-a").symlink_to(tmp_path / "a")

    def socket_url(folder: str) -> str:
        return f"postgresql:///app?host={tmp_path / folder}&port=5433"

    one = [
        # Other user, password, options that are not the target, host case, default port.
        ("postgresql://u@db.example/app", "postgres://o:pw@DB.Example.:5432/app?sslmode=require"),
        ("postgresql://localhost/app", "postgresql://app@LOCALHOST:5432/app"),
        ("postgresql://db.example/app", "postgresql://db.example/?dbname=app&connect_timeout=3"),
        # No database written: it is the user, when the user is written.
        ("postgresql://app@db.example", "postgresql://db.example/app"),
        (socket_url("a"), socket_url("to-a")),
        ("postgresql:///app?hostaddr=10.0.0.5", "postgresql://u@/app?hostaddr=10.0.0.5&port=5432"),
        (_PLAIN + "?options=-c%20search_path%3Dx", _PLAIN + "?options=-c%20search_path%3Dx"),
        (_PLAIN + "?target_session_attrs=any", _PLAIN + "?load_balance_hosts=disable"),
    ]
    for left, right in one:
        assert _surely_one(left, right), (left, right)
    two = [
        # Two socket directories, a socket and a port, and the names of this machine.
        (socket_url("a"), socket_url("b")),
        (socket_url("a"), "postgresql://localhost:5433/app"),
        ("postgresql://localhost/app", "postgresql://127.0.0.1/app"),
        ("postgresql://127.0.0.1/app", "postgresql://[::1]/app"),
        ("postgresql://db.example/app", "postgresql://db.example:5433/app"),
        ("postgresql://db.example/app", "postgresql://db.example/other"),
        ("postgresql://db.example/app", "postgresql://db.example/APP"),
        ("postgresql://db.example/app", "postgresql://db.example/app?options=-c%20search_path%3Dx"),
    ]
    for left, right in two:
        assert not _surely_one(left, right), (left, right)
    assert not _named(socket_url("a"), "t1").surely_same(_named(socket_url("a"), "t2"))
    # A cap holds every local name of the server: there the safe side is the other one.
    for left, right in two[:4]:
        assert _named(left).same(_named(right)), (left, right)


# A URL that does not decide its own server and database. Beside itself in another spelling
# (the second of each pair is the same target to libpq), and beside a plain URL, it is two.
_NOT_DECIDED_BY_THE_URL = [
    # service: the file decides host, port, database and more.
    ("postgresql://?service=billing", "postgresql://?service=agents"),
    ("postgresql://?service=billing", "postgresql://u@/?service=billing"),
    ("postgresql://db.example:5432/app?service=billing", _PLAIN + "?service=billing"),
    # No host: the default socket directory, or PGHOST.
    ("postgresql:///app", "postgresql://u@/app"),
    ("postgresql://:5432/app", "postgresql:///app?port=5432"),
    # hostaddr beside host: the address is where the connection goes.
    (
        "postgresql://db.example/app?hostaddr=10.0.0.5",
        "postgresql://DB.example/app?hostaddr=10.0.0.5",
    ),
    # Several hosts or ports: libpq takes the first that answers and fits.
    ("postgresql://a.example,b.example/app", "postgresql://a.example,b.example:5432/app"),
    ("postgresql://a.example:5432,b.example:5433/app", "postgresql://a.example,b.example/app"),
    (
        "postgresql:///app?hostaddr=10.0.0.5,10.0.0.6",
        "postgresql:///app?hostaddr=10.0.0.5,10.0.0.6",
    ),
    # target_session_attrs and load_balance_hosts choose among the addresses of a name.
    (_PLAIN + "?target_session_attrs=read-write", _PLAIN + "?target_session_attrs=standby"),
    (
        _PLAIN + "?target_session_attrs=primary",
        "postgresql://db.example/app?target_session_attrs=primary",
    ),
    (
        _PLAIN + "?load_balance_hosts=random",
        "postgresql://db.example/app?load_balance_hosts=random",
    ),
    # No database and no user: PGDATABASE, PGUSER or the login name.
    ("postgresql://db.example", "postgresql://db.example:5432"),
    # A replication connection.
    (_PLAIN + "?replication=database", "postgresql://db.example/app?replication=database"),
]


@pytest.mark.parametrize(("url", "again"), _NOT_DECIDED_BY_THE_URL)
def test_a_postgres_url_that_leaves_its_target_to_something_else_is_never_surely_the_same(
    url: str, again: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in _TARGET_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    assert not _surely_one(url, again)
    assert not _surely_one(url, _PLAIN)
    # The text itself, written twice, is still one name.
    assert _named(url).same(_named(url))


@pytest.mark.parametrize(
    ("variable", "value", "url"),
    [
        # A service named outside the URL fills what any URL leaves out, hostaddr included.
        ("PGSERVICE", "billing", _PLAIN),
        ("PGHOSTADDR", "10.0.0.5", _PLAIN),
        ("PGPORT", "5433", "postgresql://u@db.example/app"),
        ("PGDATABASE", "other", "postgresql://u@db.example:5432"),
        ("PGTARGETSESSIONATTRS", "standby", _PLAIN),
        ("PGLOADBALANCEHOSTS", "random", _PLAIN),
    ],
)
def test_a_pg_variable_that_decides_part_of_the_target_makes_the_url_unsure(
    variable: str, value: str, url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in _TARGET_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    assert _surely_one(url, url)
    monkeypatch.setenv(variable, value)
    assert not _surely_one(url, url)


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        # Each is written in the URL, so the variable decides nothing. The service file and
        # its folder matter only with a service.
        ("PGHOST", "elsewhere.example"),
        ("PGPORT", "5433"),
        ("PGDATABASE", "other"),
        ("PGUSER", "other"),
        ("PGSERVICEFILE", "/tmp/pg_service.conf"),
        ("PGSYSCONFDIR", "/tmp"),
        ("PGOPTIONS", "-c search_path=x"),
    ],
)
def test_a_pg_variable_for_a_part_the_url_writes_changes_nothing(
    variable: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in _TARGET_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(variable, value)
    assert _surely_one(_PLAIN, "postgresql://o@DB.example:5432/app")


def test_every_connection_parameter_of_this_libpq_is_one_the_rule_knows() -> None:
    """A parameter a later libpq adds is neither read nor listed as harmless, so a URL that
    writes it is unsure. This says when the two lists need a look."""

    pq = pytest.importorskip("psycopg.pq")
    known = identity._TARGET | identity._NOT_THE_TARGET | {"service", "replication"}
    assert {option.keyword.decode() for option in pq.Conninfo.get_defaults()} <= known
    assert not _surely_one(_PLAIN + "?servicefile=/tmp/s.conf", _PLAIN + "?servicefile=/tmp/s.conf")


def test_a_ledger_on_another_local_name_of_the_server_takes_the_two_database_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """``localhost`` and ``127.0.0.1`` may be two servers. Taken for two, the reply goes
    into the store's own database and the charge is settled after it, with no wait."""

    if backend != "postgres":
        pytest.skip("two names of one Postgres server")
    store, run_id = store_case(tmp_path, backend, "two-names")
    parts = urlsplit(store)
    swapped = {"localhost": "127.0.0.1", "127.0.0.1": "localhost"}.get(parts.hostname or "")
    if swapped is None:
        pytest.skip("the test server is not on localhost or 127.0.0.1")
    spend = urlunsplit(parts._replace(netloc=parts.netloc.replace(parts.hostname, swapped, 1)))
    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "40")
    puts: list[str] = []
    put = store_layers._put
    monkeypatch.setattr(
        store_layers, "_put", lambda db, write: puts.append(str(db.path)) or put(db, write)
    )
    client, calls = _client("messages")
    began = time.monotonic()
    assert _text(_turn("messages", client, store, run_id, ledger=spend)) == "done"
    assert time.monotonic() - began < 20
    assert (calls, puts) == ([1], [store])
    assert _rows(spend, run_id, "status", "late_billed") == [("settled", False)]
    # A second turn replays the stored reply and calls nothing.
    assert _text(_turn("messages", client, store, run_id, ledger=spend)) == "done"
    assert calls == [1]


def test_a_ledger_named_by_another_service_gets_no_reply_written_into_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """Two ``service=`` URLs write no host, port or database, so nothing says they are one.
    The reply goes into the store's own database, and the second turn replays it."""

    if backend != "postgres":
        pytest.skip("two Postgres databases named by service")
    store, run_id = store_case(tmp_path, backend, "two-services")
    parts = urlsplit(store)
    other = f"keel_ledger_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(store, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{other}"')
    try:
        lines = []
        for service, database in (("agents", parts.path.lstrip("/")), ("billing", other)):
            lines += [f"[{service}]", f"host={parts.hostname}", f"port={parts.port or 5432}"]
            lines += [f"dbname={database}", f"user={parts.username}"]
            lines += [f"password={parts.password}"] if parts.password else []
        (tmp_path / "pg_service.conf").write_text("\n".join(lines) + "\n")
        monkeypatch.setenv("PGSERVICEFILE", str(tmp_path / "pg_service.conf"))
        agents, billing = "postgresql://?service=agents", "postgresql://?service=billing"
        empty_store(billing)
        puts: list[str] = []
        put = store_layers._put
        monkeypatch.setattr(
            store_layers, "_put", lambda db, write: puts.append(str(db.path)) or put(db, write)
        )
        client, calls = _client("messages")
        assert _text(_turn("messages", client, agents, run_id, ledger=billing)) == "done"
        assert (calls, puts) == ([1], [agents])
        assert _rows(billing, run_id, "status", "late_billed") == [("settled", False)]
        assert _text(_turn("messages", client, agents, run_id, ledger=billing)) == "done"
        assert calls == [1]
    finally:
        with psycopg.connect(store, autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{other}" WITH (FORCE)')


def _claim_the_row(store: str, run_id: str) -> Any:
    """Another worker claims the run's one row once its lease ran out; returns the row."""
    expire_spend(store, run_id)
    with SpendLedger(store) as ledger:
        [row] = ledger.rows(run_id)
        assert ledger.claim(row.id, row.step_key, "other-worker", 30)
    return row


def test_a_turn_that_lost_its_row_says_what_happened_and_leaves_the_new_owners_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "lost-row")
    pause = pause_at(monkeypatch, SpendLedger, "_finish", when=off_main())
    first = Worker(_turn, "messages", _messages_client([]), store, run_id)
    pause.wait()
    row = _claim_the_row(store, run_id)
    pause.release()
    first.join()
    assert isinstance(first.raised, HoldLost)
    said = str(first.raised)
    assert f"spend row {row.id} for step {row.step_key!r} was lost during the model call" in said
    assert "billed on a row of its own" in said
    assert [(key, status, late) for key, status, late, *_used in _usage_rows(store, run_id)] == [
        (row.step_key, "reserved", False),
        (f"{row.step_key}#late", "settled", True),
    ]
    # The other worker's call settles its own row at its own usage.
    with SpendLedger(store) as ledger:
        ledger.settle(
            row.id, input_tokens=IN, output_tokens=OUT, cost_usd=1.0, owner_token="other-worker"
        )


@KINDS
def test_a_second_worker_on_a_live_hold_gets_lease_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"held-{kind}")
    client, calls = _client(kind)
    pause = pause_at(monkeypatch, _creates(kind, client), "create")
    first = Worker(_turn, kind, client, store, run_id)
    pause.wait()
    with pytest.raises(LeaseHeld, match="is held by another process.*Its lease runs out at"):
        _turn(kind, client, store, run_id)
    pause.release()
    first.join()
    assert first.raised is None
    assert calls == [1]


def test_keel_serve_puts_back_a_queued_turn_another_worker_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "served-turn")
    # A wrapped loop stores its run only in the default schema, and a task started in a named
    # one is refused before anything is sent, so the queue is the default schema's too. The
    # session's database is this worker's own: no other test's server is there to claim the job.
    schema = None
    calls: list[int] = []
    client = _messages_client(calls)
    # The first call is the holding worker's; it waits inside the provider call.
    pause = pause_at(monkeypatch, client, "create")
    tried: list[str] = []

    def turn(call: Call) -> RunResult:
        try:
            _turn("messages", client, call.store, call.run_id)
        except Exception as exc:
            tried.append(type(exc).__name__)
            raise
        tried.append("done")
        return RunResult(call.run_id, "done", {}, (), ())

    holder = Worker(_turn, "messages", client, store, run_id)
    pause.wait()
    # A worker that finds a step of the run held calls no task, and looks at the job again.
    service = Service(
        store, queue=True, workers=1, schema=schema, tasks={"turn": turn}, lease_seconds=2
    )
    _host, port = service.start()
    try:
        assert (
            _post(f"http://127.0.0.1:{port}", {"task": "turn", "run_id": run_id, "input": {}})[0]
            == 202
        )
        looked: set[float] = set()

        def looked_twice() -> bool:
            looked.update(service._not_before.values())
            return len(looked) >= 2

        assert _until_served(looked_twice, 10), looked
        assert tried == []
        assert job_view(store, run_id, schema=schema) is not None
        pause.release()
        holder.join()
        assert _until_served(lambda: job_view(store, run_id, schema=schema) is None, 10)
    finally:
        pause.release()
        service.stop()
    assert holder.raised is None
    assert tried == ["done"]
    assert calls == [1]
    assert not _failed_mark(store, run_id, schema)


def _killed_at_settle(
    monkeypatch: pytest.MonkeyPatch, kind: str, client: Any, store: str, run_id: str
) -> None:
    """A process of Keel 0.1 stores the turn's checkpoint and dies before it settles it."""
    with monkeypatch.context() as patch:
        outcome_alone(patch, _killed)
        with pytest.raises(Killed):
            _turn(kind, client, store, run_id)


def _the_one_charge(store: str, run_id: str) -> Any:
    """The run's one row: settled at what the provider billed for the one call it answered,
    and counted, since an open row stops counting once its lease runs out."""
    with SpendLedger(store) as ledger:
        [row] = ledger.rows(run_id)
        counted = ledger.total(run_id)
    assert (row.status, row.input_tokens, row.output_tokens) == ("settled", IN, OUT)
    assert row.cost_usd == pytest.approx(cost_usd(row.model, IN, OUT))
    assert counted == pytest.approx(row.cost_usd) and counted > 0
    return row


@KINDS
@pytest.mark.parametrize("lease", ["live", "expired"])
def test_a_turn_killed_before_its_settle_is_billed_once_on_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, kind: str, lease: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"killed-{kind}")
    client, calls = _client(kind)
    _killed_at_settle(monkeypatch, kind, client, store, run_id)
    if lease == "expired":
        expire_spend(store, run_id)
    _turn(kind, client, store, run_id)
    assert calls == [1]
    _the_one_charge(store, run_id)


@KINDS
def test_a_turn_whose_lease_ran_out_while_nobody_took_it_is_kept_and_replayed_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"ran-out-{kind}")
    client, calls = _client(kind)
    before(monkeypatch, SpendLedger, "_finish", lambda: expire_spend(store, run_id))
    for _ in range(2):
        assert _text(_turn(kind, client, store, run_id)) == "done"
    assert calls == [1]
    assert not _the_one_charge(store, run_id).late_billed


def _second_answer(reply: Any) -> Any:
    """``reply`` as the second worker's: it says ``second`` and used SECOND_IN/OUT tokens."""
    choices = getattr(reply, "choices", None)
    if choices:
        choices[0].message.content = "second"
        reply.usage = SimpleNamespace(prompt_tokens=SECOND_IN, completion_tokens=SECOND_OUT)
    else:
        reply.content[0].text = "second"
        reply.usage = SimpleNamespace(input_tokens=SECOND_IN, output_tokens=SECOND_OUT)
    return reply


def _taken_over_mid_call(
    monkeypatch: pytest.MonkeyPatch,
    store: str,
    run_id: str,
    kind: str,
    order: str,
    second_asks: str = "hi",
) -> tuple[Worker, list[int], SimpleNamespace]:
    """The first worker's lease runs out during its call and a second worker claims the row.

    Both call the provider, and the first's call returns before the second's or after it. In
    ``first is 0.1`` the first is a worker of Keel 0.1: it stores its reply though it lost the
    row, and dies. The first worker answers ``done`` and the second ``second``, which sends
    ``second_asks``. Returns the second worker, the provider calls and the client.
    """
    client, calls = _client(kind)
    creates = _creates(kind, client)
    create = creates.create
    inside, go = threading.Event(), threading.Event()
    second: list[Worker] = []

    def on_main() -> bool:
        return threading.current_thread() is threading.main_thread()

    def take_over(wait: bool) -> None:
        expire_spend(store, run_id)
        second.append(Worker(_turn, kind, client, store, run_id, second_asks))
        if wait:
            assert inside.wait(WAIT)
        else:
            second[0].join()

    def taken_over_create(**kwargs: Any) -> Any:
        reply = create(**kwargs)
        if on_main():
            take_over(wait=order != "second returns first")
        elif order != "second returns first":
            inside.set()
            assert go.wait(WAIT)
        return reply if on_main() else _second_answer(reply)

    creates.create = taken_over_create
    by_old = order == "first is 0.1"
    if by_old:
        outcome_alone(monkeypatch, _killed, when=on_main)
    try:
        with pytest.raises(Killed if by_old else HoldLost):
            _turn(kind, client, store, run_id)
    finally:
        go.set()
    return second[0].join(), calls, client


@KINDS
@pytest.mark.parametrize("order", ["first returns first", "second returns first", "first is 0.1"])
def test_a_turn_taken_over_mid_call_is_billed_once_per_provider_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, kind: str, order: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"taken-{order.replace(' ', '-')}-{kind}")
    second, calls, client = _taken_over_mid_call(monkeypatch, store, run_id, kind, order)
    assert second.raised is None
    assert len(calls) == 2
    key = _step_key(store, run_id)
    first_used, second_used = (IN, OUT), (SECOND_IN, SECOND_OUT)
    # The step's row is the stored call's charge; the other call's is the late row.
    second_stored = order != "first is 0.1"
    stored, other = (second_used, first_used) if second_stored else (first_used, second_used)
    assert _usage_rows(store, run_id) == [
        (key, "settled", False, *stored),
        (f"{key}#late", "settled", True, *other),
    ]
    model = _rows(store, run_id, "model")[0][0]
    used = [first_used, second_used]
    assert _total(store, run_id) == pytest.approx(sum(cost_usd(model, *u) for u in used))
    # The second worker returned the reply a replay returns, and the replay calls nothing.
    reply = "second" if second_stored else "done"
    assert (_text(second.returned), _text(_turn(kind, client, store, run_id))) == (reply, reply)
    assert len(calls) == 2


@KINDS
def test_a_turn_taken_over_mid_call_whose_stored_reply_cannot_be_read_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"unread-{kind}")
    real = middleware._stored_checkpoint

    def stored_checkpoint(where: Any, key: str, **more: Any) -> Any:
        if threading.current_thread() is not threading.main_thread():
            return None
        return real(where, key, **more)

    monkeypatch.setattr(middleware, "_stored_checkpoint", stored_checkpoint)
    second, calls, _client_used = _taken_over_mid_call(
        monkeypatch, store, run_id, kind, "first is 0.1"
    )
    assert isinstance(second.raised, HoldLost)
    assert len(calls) == 2
    # With no stored usage to read, the second worker settled the step's row at the usage it
    # knows, its own, and billed its own call beside it.
    assert sorted(
        (key.endswith("#late"), late, status)
        for key, status, late in _rows(store, run_id, "step_key", "status", "late_billed")
    ) == [(False, False, "settled"), (True, True, "settled")]


@KINDS
def test_a_takeover_that_asked_something_else_raises_step_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"mismatch-{kind}")
    asked = "what is the refund policy for order B-77?"
    second, calls, client = _taken_over_mid_call(
        monkeypatch, store, run_id, kind, "first is 0.1", second_asks=asked
    )
    # Its turn is at the stored turn's position and asked something else: the stored reply
    # is not its answer, and a replay of its request says so too. Its call reached the model
    # and stays billed, and the error says so.
    assert isinstance(second.raised, StepMismatch)
    assert second.raised.billed
    assert str(second.raised) == (
        f"run {run_id} step {second.raised.step}: this call was made and billed, but a "
        "different request's reply was already stored at this position, so no reply is returned."
    )
    with pytest.raises(StepMismatch, match="the model was not called again") as replay:
        _turn(kind, client, store, run_id, asked)
    assert not replay.value.billed
    assert _text(_turn(kind, client, store, run_id)) == "done"
    assert len(calls) == 2
    # Both calls were made, and each stays billed at its own usage: the first on the step's
    # row, and the second on a row of its own.
    rows = _rows(store, run_id, "step_key", "late_billed", "input_tokens", "output_tokens", "model")
    assert sorted((key.endswith("#late"), late, *used) for key, late, *used, _model in rows) == [
        (False, False, IN, OUT),
        (True, True, SECOND_IN, SECOND_OUT),
    ]
    model = rows[0][-1]
    assert _total(store, run_id) == pytest.approx(
        cost_usd(model, IN, OUT) + cost_usd(model, SECOND_IN, SECOND_OUT)
    )


def _wrapped_plan_turn(model: Any, store: str, run_id: str) -> Completion:
    async def turn() -> Completion:
        with wrap(model, spend_cap=1.0, store=store, run_id=run_id) as wrapped:
            request = CompletionRequest(messages=[Message(role="user", content="hi")], step="plan")
            return await wrapped.complete(request)

    return asyncio.run(turn())


class _Model:
    """Worker A's call waits for ``go``; worker B's call fails; any other call answers."""

    provider = "anthropic"
    model = HAIKU

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.inside, self.go = threading.Event(), threading.Event()

    async def complete(self, request: CompletionRequest) -> Completion:
        name = threading.current_thread().name
        self.calls.append(name)
        if name == "A":
            self.inside.set()
            assert await asyncio.to_thread(self.go.wait, WAIT)
        if name == "B":
            raise RuntimeError("the provider failed")
        return Completion(content=f"from {name}", input_tokens=IN, output_tokens=OUT)


def test_a_turn_whose_row_a_failed_takeover_released_is_billed_apart_and_made_again(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "wrapped-released")
    model = _Model()
    first = Worker(_wrapped_plan_turn, model, store, run_id, name="A")
    assert model.inside.wait(WAIT)
    expire_spend(store, run_id)
    second = Worker(_wrapped_plan_turn, model, store, run_id, name="B").join()
    assert isinstance(second.raised, RuntimeError)
    model.go.set()
    assert isinstance(first.join().raised, HoldLost)
    rows = [row for row in _usage_rows(store, run_id) if row[1] == "settled"]
    plan = f"{run_id}:plan"
    assert [row for row in rows if row[0] == f"{plan}#late"] == [
        (f"{plan}#late", "settled", True, IN, OUT)
    ]
    # Worker B's call failed in a way that does not prove it was never billed, so its
    # estimate is charged on a row of its own.
    assert [key for key, *_rest in rows if key != f"{plan}#late"] == [f"{plan}#est#billed"]
    # Nothing is stored, so the next turn calls again and is charged on the step's own key.
    third = Worker(_wrapped_plan_turn, model, store, run_id, name="C").join()
    assert third.raised is None and third.returned.content == "from C"
    assert model.calls == ["A", "B", "C"]
    costs = _rows(store, run_id, "step_key", "cost_usd")
    failed_try = sum(cost for key, cost in costs if key.endswith("#billed"))
    assert _total(store, run_id) == pytest.approx(2 * cost_usd(HAIKU, IN, OUT) + failed_try)


def test_a_replay_leaves_the_row_a_live_second_worker_claimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "replay-owner")
    calls: list[str] = []
    inside = {"A": threading.Event(), "B": threading.Event()}
    go = {"A": threading.Event(), "B": threading.Event()}
    answers = {"A": ("first", IN, OUT), "B": ("second", SECOND_IN, SECOND_OUT)}

    def create(**kwargs: Any) -> SimpleNamespace:
        me = threading.current_thread().name
        assert me in answers, "a replay called the model"
        calls.append(me)
        inside[me].set()
        assert go[me].wait(WAIT)
        return _reply(*answers[me])

    client = SimpleNamespace(create=create)
    client.messages = client

    # The first worker, of Keel 0.1, stores its checkpoint and dies before it settles.
    def a_called() -> bool:
        return threading.current_thread().name == "A" and "A" in calls

    outcome_alone(monkeypatch, _killed, when=a_called)
    first = Worker(_turn, "messages", client, store, run_id, name="A")
    assert inside["A"].wait(WAIT)
    # The first worker's lease runs out during its call, and a second worker claims the row
    # and calls the model too.
    expire_spend(store, run_id)
    second = Worker(_turn, "messages", client, store, run_id, name="B")
    assert inside["B"].wait(WAIT)
    go["A"].set()
    assert isinstance(first.join().raised, Killed)
    # A third call replays the first worker's checkpoint. The row is the second worker's,
    # still under a live lease, so the replay leaves it to that worker.
    assert _text(_turn("messages", client, store, run_id)) == "first"
    assert _rows(store, run_id, "status") == [("reserved",)]
    go["B"].set()
    second.join()
    assert second.raised is None and _text(second.returned) == "first"
    key = _step_key(store, run_id)
    # The row is the stored call's charge, at its usage; the second call is billed on a row
    # of its own.
    assert _usage_rows(store, run_id) == [
        (key, "settled", False, IN, OUT),
        (f"{key}#late", "settled", True, SECOND_IN, SECOND_OUT),
    ]
    assert calls == ["A", "B"]


@pytest.mark.parametrize(
    ("checkpoint", "late"),
    [
        pytest.param("with-its-token", True, id="claim-ran-out"),
        pytest.param("earlier-keel", False, id="earlier-keel-no-token"),
    ],
)
def test_a_replay_settles_a_claimed_row_when_its_lease_ran_out_or_no_token_says_whose_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, checkpoint: str, late: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "replay-dead")
    calls: list[int] = []
    client = _messages_client(calls, text="first")
    client.calls = calls  # a client that counts its own calls
    # A turn stores its checkpoint and dies at its settle; a second worker claims its row.
    _killed_at_settle(monkeypatch, "messages", client, store, run_id)
    _claim_the_row(store, run_id)
    if checkpoint == "with-its-token":
        # The second worker died in its call too: no cap counted the row while its lease was
        # due, so the charge says it is late.
        expire_spend(store, run_id)
    else:
        # With no token to tell whose row it is, the replay settles it as it always did.
        _forget_owner(store, _step_key(store, run_id))
    assert _text(_turn("messages", client, store, run_id)) == "first"
    assert [row[1:] for row in _usage_rows(store, run_id)] == [("settled", late, IN, OUT)]
    assert calls == [1]


def test_a_turn_whose_row_a_live_replay_claimed_is_billed_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "wrapped-takeover")
    calls: list[str] = []

    async def complete(request: CompletionRequest) -> Completion:
        calls.append(threading.current_thread().name)
        return Completion(content="first", input_tokens=IN, output_tokens=OUT)

    model = SimpleNamespace(provider="anthropic", model=HAIKU, complete=complete)
    # The first worker, of Keel 0.1, stalls after its checkpoint, before its settle; the second
    # has claimed the row and read the checkpoint. The first then takes the row back as its
    # call's late bill, as 0.1 does.
    outcome_alone(monkeypatch, _killed, when=on_thread("A"))
    assert isinstance(
        Worker(_wrapped_plan_turn, model, store, run_id, name="A").join().raised, Killed
    )
    expire_spend(store, run_id)
    at_replay = pause_at(monkeypatch, middleware, "_finish_replay", when=on_thread("B"))
    second = Worker(_wrapped_plan_turn, model, store, run_id, name="B")
    at_replay.wait()
    with SpendLedger(store) as ledger:
        [row] = ledger.rows(run_id)
        price = cost_usd(HAIKU, IN, OUT)
        used = {"cost_usd": price, "tokens": (IN, OUT)}
        assert ledger.settle_stored(row.id, owner_token=None, any_owner=True, late=True, **used)
    at_replay.release()
    second.join()
    # The call is billed once, on the step's row, at its own usage.
    assert _usage_rows(store, run_id) == [(f"{run_id}:plan", "settled", True, IN, OUT)]
    assert _total(store, run_id) == pytest.approx(cost_usd(HAIKU, IN, OUT))
    assert calls == ["A"]
    assert second.raised is None and second.returned.content == "first"


def test_a_turn_0_1_stored_and_billed_first_is_not_taken_for_this_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """Both calls used the same tokens, so the row reads as if this call's reply were stored."""
    store, run_id = store_case(tmp_path, backend, "same-usage")
    calls: list[str] = []

    async def complete(request: CompletionRequest) -> Completion:
        me = threading.current_thread().name
        calls.append(me)
        if me == "A":
            # The first worker, of Keel 0.1, is overtaken in its call.
            expire_spend(store, run_id)
            second = Worker(_wrapped_plan_turn, model, store, run_id, name="B")
            seconds.append(second)
            assert await asyncio.to_thread(inside.wait, WAIT)
        elif me == "B":
            inside.set()
            assert await asyncio.to_thread(go.wait, WAIT)
        return Completion(content=f"from {me}", input_tokens=IN, output_tokens=OUT)

    seconds: list[Worker] = []
    inside, go = threading.Event(), threading.Event()
    model = SimpleNamespace(provider="anthropic", model=HAIKU, complete=complete)

    def take_the_row_back() -> None:
        with SpendLedger(store) as ledger:
            [row] = ledger.rows(run_id)
            used = {"cost_usd": cost_usd(HAIKU, IN, OUT), "tokens": (IN, OUT)}
            assert ledger.settle_stored(row.id, owner_token=None, any_owner=True, late=True, **used)
        raise Killed

    outcome_alone(monkeypatch, take_the_row_back, when=on_thread("A"))
    first = Worker(_wrapped_plan_turn, model, store, run_id, name="A").join()
    assert isinstance(first.raised, Killed)
    go.set()
    assert isinstance(seconds[0].join().raised, HoldLost)
    plan = f"{run_id}:plan"
    assert _usage_rows(store, run_id) == [
        (plan, "settled", True, IN, OUT),
        (f"{plan}#late", "settled", True, IN, OUT),
    ]
    third = Worker(_wrapped_plan_turn, model, store, run_id, name="C").join()
    assert third.raised is None and third.returned.content == "from A"
    assert calls == ["A", "B"]


# A wrapped call that failed: charged when the provider may have billed it, released when not.


class APITimeoutError(Exception):
    """Shaped like ``anthropic.APITimeoutError``: sent, the reply never read."""


class APIStatusError(Exception):
    """Shaped like ``anthropic.APIStatusError``: the provider answered with an error."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"Error code: {status_code}")
        self.status_code = status_code


class APIConnectionError(Exception):
    """Shaped like the SDKs' connection error, raised from the httpx error that caused it."""


def _connect_refused() -> Exception:
    request = httpx.Request("POST", "https://api.example.invalid/v1/messages")
    try:
        raise httpx.ConnectError("connection refused", request=request)
    except httpx.ConnectError as cause:
        try:
            raise APIConnectionError("Connection error.") from cause
        except APIConnectionError as exc:
            return exc


# The step's own row, and the row a call that may have been billed is charged on.
CHARGED = [("billed", "settled"), ("step", "released")]
RELEASED = [("step", "released")]


def _row_kinds(store: str, run_id: str) -> list[tuple[str, str]]:
    """Each distinct (row kind, status) of the run: ``billed`` for a failed call's charge."""
    rows = _rows(store, run_id, "step_key", "status")
    return sorted({("billed" if (key or "").endswith("#billed") else "step", s) for key, s in rows})


def _loop_messages(store: str, client: Raises, calls: int = 15) -> BudgetExceeded | None:
    with wrap_messages(client, store=store, spend_cap=0.05, run_id="w") as wrapped:
        for i in range(calls):
            try:
                wrapped.messages.create(
                    model="claude-haiku-4-5",
                    max_tokens=1000,
                    messages=[{"role": "user", "content": f"hello {i} " + "x" * 2000}],
                )
            except BudgetExceeded as exc:
                return exc
            except Exception:
                continue
    return None


def test_a_wrapped_call_that_times_out_after_sending_counts_against_the_cap(
    tmp_path: Path,
) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    client = Raises(lambda: APITimeoutError("Request timed out."))
    assert _loop_messages(store, client) is not None
    with SpendLedger(store) as ledger:
        rows = ledger.rows("w")
        total = ledger.total("w")
    # Each timed-out try is charged at its estimate on a row of its own; the step's hold is
    # released, so the loop could call the step again, and the cap then refused that call.
    billed = [row for row in rows if row.step_key and row.step_key.endswith("#billed")]
    assert billed and all(row.status == "settled" for row in billed)
    assert total == pytest.approx(sum(row.cost_usd for row in billed))
    # A try that may have been billed is recorded even past the cap, as a bill the provider
    # reports is; the cap then refuses the next try. So the count passes it by one estimate.
    assert total <= 0.05 + max(row.cost_usd for row in billed) + 1e-9
    assert client.sent < 15 * 3
    # Every try that was sent is counted, the retries inside one call too.
    assert len(billed) == client.sent


@pytest.mark.parametrize(
    ("surface", "make", "rows"),
    [
        pytest.param("messages", lambda: NetworkDisabled("off"), RELEASED, id="network-off"),
        pytest.param("messages", lambda: APIStatusError(401), RELEASED, id="401"),
        pytest.param("messages", lambda: APIStatusError(429), RELEASED, id="429"),
        pytest.param("messages", lambda: APIStatusError(500), RELEASED, id="500"),
        pytest.param("messages", _connect_refused, RELEASED, id="connection-refused"),
        pytest.param("messages", lambda: APIStatusError(408), CHARGED, id="408-timeout"),
        pytest.param("messages", lambda: APIStatusError(504), CHARGED, id="504-timeout"),
        pytest.param(
            "openai", lambda: APITimeoutError("Request timed out."), CHARGED, id="openai-timeout"
        ),
        pytest.param("openai", lambda: APIStatusError(401), RELEASED, id="openai-401"),
    ],
)
def test_a_wrapped_call_is_charged_only_when_the_provider_may_have_billed_it(
    tmp_path: Path, surface: str, make: Callable[[], Exception], rows: list
) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    client = Raises(make)
    if surface == "messages":
        assert _loop_messages(store, client, calls=2) is None
    else:
        with closing(wrap_openai(client, store=store, spend_cap=1.0, run_id="w")) as wrapped:
            with pytest.raises(type(make())):
                wrapped.chat.completions.create(
                    model="gpt-5-mini", messages=[{"role": "user", "content": "hi"}]
                )
    assert _row_kinds(store, "w") == rows


@pytest.mark.asyncio
async def test_a_call_cancelled_while_out_settles_at_the_estimate(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    out = asyncio.Event()

    class Slow:
        def __init__(self) -> None:
            self.messages = self

        async def create(self, **kwargs: Any) -> Any:
            out.set()
            await asyncio.sleep(60)

    with wrap_async_messages(Slow(), store=store, spend_cap=1.0, run_id="c") as wrapped:
        call = asyncio.ensure_future(wrapped.messages.create(**ASK))
        await out.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
    assert _row_kinds(store, "c") == CHARGED
