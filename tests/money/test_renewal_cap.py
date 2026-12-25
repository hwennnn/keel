"""A reservation whose lease ran out is out of the cap sums, so its room may be given away. A
renewal before a call asks the caps again, as a claim does; one during a call does not."""

from __future__ import annotations

import asyncio
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.store.test_taken_over_worker import _run_out

from keel import BudgetExceeded, Retry, Step, durable_tool, run, wrap
from keel.llm.retry import RetryPolicy
from keel.llm.types import Completion, CompletionRequest, Message
from keel.spend.ledger import OldStop, SpendLedger
from postgres_dsn import require_postgres

COST = 0.6
CAP = 1.0


@pytest.fixture(params=["sqlite", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> str:
    return str(tmp_path / "s.sqlite") if request.param == "sqlite" else require_postgres()


class Case:
    """One worker's call, and another call that takes the room its reservation held."""

    def __init__(self, store: str) -> None:
        self.store, self.run_id, self.calls = store, f"cap-{uuid.uuid4().hex[:10]}", 0
        self.fails = 0

    def paid(self) -> None:
        self.calls += 1
        if self.calls <= self.fails:
            raise ConnectionRefusedError("not sent")

    def stall(self) -> None:
        """This worker stops past its lease, and the room of its reservation is taken."""

        _run_out(self.store, self.run_id)
        with SpendLedger(self.store) as other:
            other.reserve_within(
                account_cap=CAP,
                spend_cap=CAP,
                run_id=self.run_id,
                provider="tool",
                model="other",
                input_tokens=0,
                output_tokens=0,
                cost_usd=COST,
                settled=True,
                step_key=f"{self.run_id}:other",
            )

    def rows(self) -> list[tuple[str, str]]:
        with SpendLedger(self.store) as ledger:
            return [
                (str(row.step_key).removeprefix(f"{self.run_id}:"), row.status)
                for row in ledger.rows(self.run_id)
                if row.status != "released"
            ]


def _tool(case: Case, **options: Any) -> Any:
    def send(to: str) -> str:
        case.paid()
        return to

    where = {"store": case.store, "run_id": case.run_id, "cost": COST, "spend_cap": CAP}
    return durable_tool(send, **where, **options)("ana")


def _async_tool(case: Case, **options: Any) -> Any:
    async def send(to: str) -> str:
        case.paid()
        return to

    where = {"store": case.store, "run_id": case.run_id, "cost": COST, "spend_cap": CAP}
    return asyncio.run(durable_tool(send, **where, **options)("ana"))


async def _nothing_found(to: str) -> None:
    return None


def _turn(case: Case, attempts: int = 1) -> Any:
    async def answer(request: CompletionRequest) -> Completion:
        case.paid()
        return Completion("ana", input_tokens=1, output_tokens=1)

    policy = RetryPolicy(max_attempts=attempts, base_delay=0.0)
    request = CompletionRequest(messages=[Message(role="user", content="hi")], step="one")
    with wrap(
        answer,
        spend_cap=CAP,
        store=case.store,
        run_id=case.run_id,
        retry_policy=policy,
    ) as model:
        return asyncio.run(model.complete(request)).content


def _step(case: Case) -> Any:
    def reply(step: Any) -> str:
        case.paid()
        return "ana"

    return run(
        name="note",
        goal="write",
        steps=(Step("note"),),
        store=case.store,
        run_id=case.run_id,
        model=reply,
        call_cost=COST,
        spend_cap=CAP,
    )


TRIES = Retry(max_attempts=3, backoff=0)
FIRST = {
    "tool": _tool,
    "async tool": _async_tool,
    "tool, after reconcile": lambda case: _tool(case, reconcile=lambda to: None),
    "async tool, after reconcile": lambda case: _async_tool(case, reconcile=_nothing_found),
    "tool with Retry": lambda case: _tool(case, retry=TRIES),
    "run() step": _step,
}
AGAIN = {
    "tool": lambda case: _tool(case, retry=TRIES),
    "async tool": lambda case: _async_tool(case, retry=TRIES),
}


def _before(monkeypatch: pytest.MonkeyPatch, name: str, at: int, then: Callable[[], None]) -> None:
    """Call ``then`` just before the ``at``-th call of ``SpendLedger.<name>``."""

    real, seen = getattr(SpendLedger, name), []
    main = threading.current_thread()

    def hooked(self: SpendLedger, *args: Any, **kwargs: Any) -> Any:
        seen.append(main)
        if len(seen) == at:
            then()
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SpendLedger, name, hooked)


@pytest.mark.parametrize("name", FIRST)
def test_a_call_whose_reservation_ran_out_asks_the_caps_again(
    store: str, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    case = Case(store)
    at = 2 if "reconcile" in name else 1
    _before(monkeypatch, "renew_hold", at, case.stall)
    with pytest.raises(BudgetExceeded):
        FIRST[name](case)
    assert case.calls == 0
    assert case.rows() == [("other", "settled")]


@pytest.mark.parametrize("name", FIRST)
def test_a_call_whose_reservation_ran_out_goes_on_while_the_caps_have_room(
    store: str, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    case = Case(store)
    _before(monkeypatch, "renew_hold", 1, lambda: _run_out(store, case.run_id))
    FIRST[name](case)
    assert case.calls == 1
    assert [status for _key, status in case.rows()] == ["settled"]


@pytest.mark.parametrize("name", AGAIN)
@pytest.mark.parametrize("where", ["write_held", "renew_hold"])
def test_a_new_attempt_asks_the_caps_again(
    store: str, monkeypatch: pytest.MonkeyPatch, name: str, where: str
) -> None:
    """The stall is before the failed attempt is written down, or before the next one's
    renewal: the first renewal is the first attempt's."""

    case = Case(store)
    case.fails = 1
    _before(monkeypatch, where, 1 if where == "write_held" else 2, case.stall)
    with pytest.raises(BudgetExceeded):
        AGAIN[name](case)
    assert case.calls == 1
    assert case.rows() == [("other", "settled")]


@pytest.mark.parametrize("name", AGAIN)
def test_a_new_attempt_asks_again_after_a_beat_renewed_what_had_run_out(
    store: str, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """During the first attempt the renewal stays unconditional, since that call may owe."""

    case = Case(store)
    held: list[tuple[SpendLedger, int, str]] = []
    real = SpendLedger.renew_hold

    def renew_hold(self: SpendLedger, row_id: int, token: str, lease_seconds: float) -> bool:
        held.append((self, row_id, token))
        return real(self, row_id, token, lease_seconds)

    monkeypatch.setattr(SpendLedger, "renew_hold", renew_hold)

    def paid() -> None:
        case.calls += 1
        case.stall()
        ledger, row_id, token = held[0]
        assert ledger.renew_holds([(row_id, token)], 30) == {(row_id, token)}
        raise ConnectionRefusedError("not sent")

    case.paid = paid  # type: ignore[method-assign]
    with pytest.raises(BudgetExceeded):
        AGAIN[name](case)
    assert case.calls == 1
    assert case.rows() == [("other", "settled")]


def _priced(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wrapped turn is reserved at ``COST``."""

    from keel.wrappers import middleware

    real = middleware.CapLayer._reserve

    def reserve(self: Any, request: Any, opened: Any) -> Any:
        hold = real(self, request, opened)
        opened.ledger._conn.execute(
            "UPDATE spend SET cost_usd = ? WHERE id = ?", (COST, hold.row_id)
        )
        return hold

    monkeypatch.setattr(middleware.CapLayer, "_reserve", reserve)


@pytest.mark.parametrize("attempt", [1, 2])
def test_a_wrapped_turn_whose_reservation_ran_out_asks_the_caps_again(
    store: str, monkeypatch: pytest.MonkeyPatch, attempt: int
) -> None:
    case = Case(store)
    case.fails = attempt - 1
    _priced(monkeypatch)
    _before(monkeypatch, "renew_hold", attempt, case.stall)
    with pytest.raises(BudgetExceeded):
        _turn(case, attempts=2)
    assert case.calls == attempt - 1
    assert case.rows() == [("other", "settled")]


def _hold(case: Case, **options: Any) -> dict[str, Any]:
    return {
        "account_cap": CAP,
        "spend_cap": CAP,
        "run_id": case.run_id,
        "lease_seconds": 30,
        **options,
    }


def _row(case: Case, step: str) -> dict[str, Any]:
    tokens = {"input_tokens": 0, "output_tokens": 0, "cost_usd": COST}
    names = {"provider": "tool", "model": "send", "step_key": f"{case.run_id}:{step}"}
    return {**tokens, **names, "owner_token": step}


def test_a_worker_that_took_a_row_over_asks_the_caps_it_took_it_under(store: str) -> None:
    case = Case(store)
    with SpendLedger(store) as first, SpendLedger(store) as second:
        row = first.reserve_within(**_hold(case), **_row(case, "one"))
        _run_out(store, case.run_id)
        assert second.claim(row, f"{case.run_id}:one", "two", **_hold(case))
        case.stall()
        with pytest.raises(BudgetExceeded, match="exceeds"):
            second.renew_hold(row, "two", 30)


def test_an_old_stop_is_gone_once_a_call_past_it_is_stored(store: str) -> None:
    case = Case(store)
    with SpendLedger(store) as ledger:
        reserved, taken = (OldStop(f"{case.run_id}:failed", "{}", "") for _ in range(2))
        with pytest.raises(BudgetExceeded):
            over = {**_row(case, "one"), "cost_usd": CAP * 2}
            ledger.reserve_within(**_hold(case, old_stop=reserved), **over)
        assert not reserved.gone
        row = ledger.reserve_within(**_hold(case, old_stop=reserved), **_row(case, "one"))
        assert reserved.gone
        key = f"{case.run_id}:one"
        assert not ledger.claim(row, key, "two", **_hold(case, old_stop=taken))
        assert not taken.gone
        _run_out(store, case.run_id)
        assert ledger.claim(row, key, "two", **_hold(case, old_stop=taken))
        assert taken.gone
