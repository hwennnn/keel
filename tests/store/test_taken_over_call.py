"""A call a crash left reserved, taken over by a call on another model.

An upgrade can change the default model, and so can the caller. The row then has to say which
model was called, and be reserved, checked and charged at that model's price.
"""

import asyncio
import math
from pathlib import Path
from typing import Any

import pytest
from tests.left_by_0_1 import store_reply
from tests.store.test_catalog_migrate import pg_db  # noqa: F401

from keel import BudgetExceeded, Cap, Policy, Step, durable_tool, run, run_status, wrap
from keel.llm.types import Completion, CompletionRequest, Message
from keel.runtime.model_step import RunCrash, _crash_at
from keel.spend.caps import bind_tenant_cap, reset_tenant_cap
from keel.spend.ledger import SpendLedger
from keel.spend.pricing import cost_usd
from keel.store.db import Store

OLD, NEW = "gpt-5-mini", "gpt-6-luna"
DEAR = "gpt-6-astra"
OUT = 100_000


class _Client:
    provider = "openai"

    def __init__(self, model: str) -> None:
        self.model = model
        self.calls = 0

    async def complete(self, request: CompletionRequest) -> Completion:
        self.calls += 1
        return Completion(content="x", input_tokens=1000, output_tokens=2000)


def _crashed(
    layout: tuple[str, str | None],
    key: str,
    run_id: str,
    cost: float,
    provider: str = "openai",
    model: str = OLD,
) -> None:
    """The row a process that died in its call left: its lease has run out."""

    store, schema = layout
    with SpendLedger(store, schema=schema) as ledger:
        row = ledger.reserve_within(
            account_cap=math.inf,
            spend_cap=math.inf,
            run_id=run_id,
            provider=provider,
            model=model,
            input_tokens=4,
            output_tokens=50,
            cost_usd=cost,
            step_key=key,
            owner_token="died",
            lease_seconds=60,
        )
    with Store(store, policy=None, schema=schema) as db, db.transaction() as conn:
        conn.execute("UPDATE spend SET lease_expires_at = '1.0' WHERE id = ?", (row,))


def _rows(layout: tuple[str, str | None]) -> list[tuple[Any, ...]]:
    store, schema = layout
    with SpendLedger(store, schema=schema) as ledger:
        return [
            (r.provider, r.model, r.input_tokens, r.output_tokens, r.status, r.claims)
            for r in ledger.rows()
            if r.provider != "fake"
        ]


def _wrapped(layout: tuple[str, str | None], model: _Client, cap: float = 5.0, **more: Any) -> Any:
    store, schema = layout
    request = CompletionRequest(
        messages=[Message(role="user", content="hi")], max_output_tokens=OUT, step="a"
    )
    wrapped = wrap(model, store=store, schema=schema, run_id="r", spend_cap=cap, **more)
    try:
        return asyncio.run(wrapped.complete(request))
    finally:
        wrapped.close()


def test_the_row_names_and_prices_the_model_that_was_called(layout) -> None:
    store, schema = layout
    _crashed(layout, "r:a", "r", 0.2)
    client = _Client(NEW)
    _wrapped(layout, client)
    assert client.calls == 1
    assert _rows(layout) == [("openai", NEW, 1000, 2000, "settled", 1)]
    with SpendLedger(store, schema=schema) as ledger:
        assert ledger.total() == pytest.approx(cost_usd(NEW, 1000, 2000))


@pytest.mark.parametrize("name", ["r:a:live:1", "r:a:live:0123456789ab:1"], ids=["0.4", "now"])
def test_a_run_does_not_count_the_crashed_row_of_another_question(layout, name: str) -> None:
    """``run()`` names a call by what it asks and of which model. The row a dead process left
    under another name is not taken over, and its hold ended with its lease."""

    store, schema = layout
    _crashed(layout, name, "r", 0.2)
    client = _Client(NEW)
    steps = (Step("a"),)
    run(name="t", goal="g", steps=steps, model=client, store=store, schema=schema, run_id="r",
        spend_cap=5)  # fmt: skip
    assert client.calls == 1
    assert _rows(layout)[1:] == [("openai", NEW, 1000, 2000, "settled", 0)]
    status = run_status(store, "r", schema=schema)
    assert (status.status, status.reserved) == ("done", 0)
    assert status.charged_usd == pytest.approx(cost_usd(NEW, 1000, 2000))


def test_the_reservation_while_the_call_runs_is_the_new_one(layout) -> None:
    seen: list[Any] = []
    store, schema = layout

    class Looks(_Client):
        async def complete(self, request: CompletionRequest) -> Completion:
            with SpendLedger(store, schema=schema) as ledger:
                seen.extend((r.model, r.output_tokens, r.cost_usd) for r in ledger.rows())
            return await super().complete(request)

    _crashed(layout, "r:a", "r", 0.0001)
    _wrapped(layout, Looks(NEW))
    [(model, output, cost)] = seen
    assert (model, output) == (NEW, OUT) and cost >= cost_usd(NEW, 0, OUT)


@pytest.mark.parametrize("cap", ["run", "account", "account a day", "tenant", "provider"])
def test_every_cap_is_checked_against_the_new_reservation(layout, cap: str) -> None:
    """The crashed call held $0.0001; the one that takes its place needs about $5."""

    _crashed(layout, "r:a", "r", 0.0001)
    before = _rows(layout)
    client = _Client(DEAR)
    policy: dict[str, Any] = {
        "run": {},
        "account": {"account_cap": 1.0},
        "account a day": {"account_cap": Cap(1.0, per="day")},
        "tenant": {},
        "provider": {"provider_caps": {"openai": 1.0}},
    }[cap]
    token = bind_tenant_cap("north", 1.0) if cap == "tenant" else None
    try:
        with pytest.raises(BudgetExceeded):
            _wrapped(
                layout,
                client,
                cap=1.0 if cap == "run" else 50.0,
                policy=Policy(spend_cap=50, **policy) if policy else None,
            )
    finally:
        if token is not None:
            reset_tenant_cap(token)
    # Refused before the call, and the crashed row is left as it was.
    assert client.calls == 0
    assert _rows(layout) == before


def test_a_cheaper_call_is_not_refused_for_what_the_dearer_one_held(layout) -> None:
    _crashed(layout, "r:a", "r", 40.0)
    client = _Client(NEW)
    _wrapped(layout, client, cap=1.0)
    assert _rows(layout) == [("openai", NEW, 1000, 2000, "settled", 1)]


@pytest.mark.parametrize("database", ["sqlite", "postgres"])
def test_a_paid_tool_whose_price_went_up_is_checked_and_held_at_the_new_one(
    tmp_path: Path, request: pytest.FixtureRequest, database: str
) -> None:
    path = str(tmp_path / "s.sqlite")
    layout = (path if database == "sqlite" else request.getfixturevalue("pg_db"), None)
    store, _ = layout
    ran: list[int] = []

    def paid(cost: float) -> None:
        def work() -> None:
            ran.append(1)

        durable_tool(work, name="paid", cost=cost, store=store, run_id="r", spend_cap=5)()

    _crashed(layout, "r:tool:paid:0", "r", 1.0, provider="tool", model="paid")
    with pytest.raises(BudgetExceeded, match=r"\$8\.00 exceeds"):
        paid(8.0)
    assert ran == []
    paid(4.0)
    with SpendLedger(store) as ledger:
        held = [(r.model, r.status, r.cost_usd, r.claims) for r in ledger.rows()]
    assert held == [("paid", "settled", 4.0, 1)]


def _answer(layout: tuple[str, str | None], cost: float, said: str = "hi", **more: Any) -> Any:
    store, schema = layout
    return run(
        name="t",
        goal="g",
        steps=(Step("answer"),),
        model=lambda step: said,
        store=store,
        schema=schema,
        run_id="r",
        call_cost=cost,
        **more,
    )


def test_a_step_made_cheaper_since_the_crash_is_checked_at_its_new_cost(layout) -> None:
    _crashed(layout, "r:answer", "r", 40.0)
    with pytest.raises(BudgetExceeded, match=r"\$6\.00 exceeds"):
        _answer(layout, 6.0, spend_cap=100, account_cap=5)
    # Refused, the crashed row is left as it was, so the next try is not told the step is held.
    assert _answer(layout, 1.0, spend_cap=100, account_cap=5).status == "done"
    with SpendLedger(layout[0], schema=layout[1]) as ledger:
        assert ledger.total() == 1.0


def test_a_step_made_dearer_is_refused_and_leaves_the_crashed_row(layout) -> None:
    _crashed(layout, "r:answer", "r", 1.0)
    before = _rows(layout)
    with pytest.raises(BudgetExceeded):
        _answer(layout, 6.0, spend_cap=5)
    assert _rows(layout) == before


def test_a_stored_reply_keeps_the_charge_it_was_made_at(layout) -> None:
    store, schema = layout
    with _crash_at("before_settle"), pytest.raises(RunCrash):
        _answer(layout, 4.0, "first", spend_cap=100)
    store_reply(store, "r:answer", "first", schema=schema)
    with Store(store, policy=None, schema=schema) as db, db.transaction() as conn:
        conn.execute("UPDATE spend SET lease_expires_at = '1.0'")
    again = _answer(layout, 1.0, "second", spend_cap=100)
    assert again.outputs["answer"] == {"text": "first"}
    with SpendLedger(store, schema=schema) as ledger:
        assert ledger.total() == 4.0
