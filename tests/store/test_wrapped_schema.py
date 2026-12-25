"""A loop wrapped with ``schema=`` keeps everything in that Postgres schema.

Each database here is the test's own, so a table in any other schema was made by the wrapper.
"""

import asyncio
from contextvars import Context
from pathlib import Path
from typing import Any

import pytest
from tests.store.test_catalog_migrate import _pg, pg_db  # noqa: F401

from keel import (
    HoldLost,
    LoopLimit,
    Policy,
    Step,
    Tool,
    durable_tool,
    run,
    run_status,
    wrap,
    wrap_model,
)
from keel.llm.types import Completion, CompletionRequest, Message
from keel.ops.report import run_report
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.wrappers import middleware
from keel.wrappers.middleware import RetryPolicy
from keel.wrappers.store_layers import _save_checkpoint, note_failed_try

APP = "app"


class _Refused(Exception):
    status_code = 400


class _Busy(Exception):
    status_code = 503


class _Client:
    """Answers with ``replies`` in turn; an exception among them is raised."""

    provider = "openai"

    def __init__(self, *replies: str | Exception, model: str = "gpt-5-mini") -> None:
        self.model = model
        self.replies = list(replies)
        self.calls = 0

    async def complete(self, request: CompletionRequest) -> Completion:
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Completion(content=reply, input_tokens=1000, output_tokens=2000)


def _ask(client: Any, store: str, step: str, *, make: Any = wrap, **more: Any) -> str:
    request = CompletionRequest([Message("user", "hi")], step=step, max_output_tokens=100)
    with make(client, spend_cap=5, store=store, run_id="r", schema=APP, **more) as wrapped:
        return asyncio.run(wrapped.complete(request)).content


def _store_reply(store: str, key: str, text: str) -> None:
    """The reply of a worker that died before the call was charged, as 0.1 could leave it."""

    with Store(store, policy=None, schema=APP) as db:
        reply = Completion(content=text, input_tokens=1000, output_tokens=2000)
        assert _save_checkpoint(db, key, reply)


def _schemas(dsn: str) -> set[str]:
    """Every schema of the database that holds a table."""

    return {
        str(row[0])
        for row in _pg(
            dsn,
            "SELECT DISTINCT table_schema FROM information_schema.tables "
            "WHERE table_schema NOT IN ('pg_catalog', 'information_schema')",
        )
    }


def _keys(dsn: str, schema: str, like: str) -> list[str]:
    found = _pg(dsn, f"SELECT key FROM {schema}.idempotency WHERE key LIKE %s", (like,))
    return sorted(str(row[0]) for row in found)


@pytest.mark.parametrize("make", [wrap, wrap_model])
def test_a_paid_step_is_replayed_from_the_schema_it_was_stored_in(pg_db, make: Any) -> None:  # noqa: F811
    assert _ask(_Client("paid"), pg_db, "a", make=make) == "paid"
    paid = run_status(pg_db, "r", schema=APP).settled_usd
    silent = _Client()
    assert _ask(silent, pg_db, "a", make=make) == "paid"
    assert silent.calls == 0
    status = run_status(pg_db, "r", schema=APP)
    assert (status.settled, status.settled_usd) == (1, paid)
    assert _schemas(pg_db) == {APP}


def test_a_failed_try_is_kept_in_the_schema_and_reported(pg_db) -> None:  # noqa: F811
    client = _Client(_Busy("over capacity"), "paid", _Refused("bad request"))
    quick = RetryPolicy(base_delay=0.001)
    assert _ask(client, pg_db, "a", retry_policy=quick) == "paid"
    with pytest.raises(_Refused):
        _ask(client, pg_db, "b", retry_policy=quick)
    assert _keys(pg_db, APP, "%:tries") == ["r:a:tries", "r:b:tries"]
    said = str(run_report(pg_db, "r", schema=APP))
    assert "over capacity" in said and "bad request" in said
    assert _schemas(pg_db) == {APP}


def test_a_stored_reply_needs_no_price_and_no_turn_left(pg_db) -> None:  # noqa: F811
    """A worker died after the reply of ``b`` was stored and before anything was charged."""

    _ask(_Client("paid"), pg_db, "a")
    _store_reply(pg_db, "r:b", "stored")
    unpriced = _Client(model="no-such-model")
    assert _ask(unpriced, pg_db, "b", max_turns=1) == "stored"
    with pytest.raises(LoopLimit):
        _ask(_Client("new"), pg_db, "c", max_turns=1)
    assert unpriced.calls == 0
    assert _schemas(pg_db) == {APP}


def test_a_turn_another_worker_stored_first_returns_that_reply(pg_db) -> None:  # noqa: F811
    class Overtaken(_Client):
        async def complete(self, request: CompletionRequest) -> Completion:
            # In a context of its own: the other worker does not hold this call's row.
            Context().run(_store_reply, pg_db, "r:a", "theirs")
            return await super().complete(request)

    assert _ask(Overtaken("ours"), pg_db, "a") == "theirs"
    assert _schemas(pg_db) == {APP}


def test_a_step_paid_between_the_look_and_the_hold_is_replayed(
    pg_db,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another worker pays the step after this one found it unpaid, so the hold is refused."""

    assert _ask(_Client("theirs"), pg_db, "a") == "theirs"
    looks: list[bool] = []
    real = SpendLedger.step_charged

    def step_charged(self: SpendLedger, run_id: str, step_key: str) -> bool:
        looks.append(bool(looks) and real(self, run_id, step_key))
        return looks[-1]

    monkeypatch.setattr(SpendLedger, "step_charged", step_charged)
    silent = _Client()
    assert _ask(silent, pg_db, "a") == "theirs"
    assert (silent.calls, looks[:2]) == (0, [False, True])
    assert run_status(pg_db, "r", schema=APP).settled == 1
    assert _schemas(pg_db) == {APP}


def test_a_reply_already_settled_in_a_second_database_is_returned(
    pg_db,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The settle ran again after a lost connection and finds its own first try committed."""

    spend = str(tmp_path / "spend.sqlite")
    Store(pg_db, policy=None, schema=APP).close()
    SpendLedger(spend, policy=None).close()
    real = middleware._settle

    def settled_twice(*args: Any) -> None:
        real(*args)
        raise HoldLost("the row is settled")

    monkeypatch.setattr(middleware, "_settle", settled_twice)
    client = _Client("paid")
    assert _ask(client, pg_db, "a", policy=Policy(spend_cap=5, ledger=spend)) == "paid"
    assert client.calls == 1
    with SpendLedger(spend, policy=None) as ledger:
        assert [row.status for row in ledger.rows("r")] == ["settled"]
    assert _schemas(pg_db) == {APP}


def test_a_run_an_older_keel_left_stuck_goes_on(pg_db) -> None:  # noqa: F811
    """Up to 0.4.0 a replay made a catalog in the default schema and left failed tries there."""

    _ask(_Client("one"), pg_db, "a")
    with Store(pg_db, policy=None) as stray:
        note_failed_try(stray, "r:b", _Busy("noted by the old version"))
    assert _schemas(pg_db) == {APP, "keel"}
    before = _pg(pg_db, "SELECT * FROM keel.idempotency")

    client = _Client(_Refused("bad request"), "two")
    assert _ask(client, pg_db, "a") == "one"
    with pytest.raises(_Refused):
        _ask(client, pg_db, "b")
    assert [_ask(client, pg_db, step) for step in ("a", "b", "a", "b")] == [
        "one",
        "two",
        "one",
        "two",
    ]
    assert client.calls == 2
    assert run_status(pg_db, "r", schema=APP).settled == 2
    assert _keys(pg_db, APP, "%:tries") == ["r:b:tries"]
    # The stray catalog is neither read nor written.
    assert _pg(pg_db, "SELECT * FROM keel.idempotency") == before


def test_a_run_in_a_schema_makes_no_table_outside_it(pg_db) -> None:  # noqa: F811
    look = durable_tool(lambda: "row", name="look", access="read")
    steps = (Step("plan"), Step("fetch", tool="fetch", system="crm"), Step("write"))
    client = _Client(_Busy("over capacity"), "planned", _Refused("bad request"), "written")

    def start() -> Any:
        return run(
            name="t",
            goal="g",
            steps=steps,
            tools=[Tool("fetch", lambda: look())],
            model=client,
            store=pg_db,
            schema=APP,
            run_id="r",
            spend_cap=5,
            tool_allow="crm",
        )

    with pytest.raises(_Refused):
        start()
    assert start().status == "done"
    assert start().status == "done"
    assert client.calls == 4
    assert _schemas(pg_db) == {APP}
