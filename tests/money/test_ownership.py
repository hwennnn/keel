"""Who may write a call's row, and what is stored together with it.

Each test here is for a fault that no other test saw when it was put into the code on purpose.
"""

import asyncio
import json
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.support import expire_spend, store_case

from keel import Retry
from keel.errors import HoldLost
from keel.runtime.control import expired
from keel.runtime.tool_hold import Bill, wait_owned_async
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.idempotency import put_completed
from keel.store.readonly import open_readonly

LEASE = 30.0


def _reserve(ledger: SpendLedger, run_id: str, token: str = "first") -> int:
    return ledger.reserve_within(
        account_cap=float("inf"),
        spend_cap=float("inf"),
        run_id=run_id,
        provider="anthropic",
        model="m",
        input_tokens=1,
        output_tokens=1,
        cost_usd=0.25,
        step_key=f"{run_id}:a",
        owner_token=token,
        lease_seconds=LEASE,
    )


def _row(store: str, run_id: str) -> tuple:
    """The run's one spend row, read on a connection of its own."""
    with open_readonly(store) as db:
        (row,) = db.fetchall(
            "SELECT status, cost_usd, owner_token, lease_expires_at FROM spend WHERE run_id = ?",
            (run_id,),
        )
    return row["status"], float(row["cost_usd"]), row["owner_token"], row["lease_expires_at"]


def _stored(store: str, key: str) -> list:
    with open_readonly(store) as db:
        rows = db.fetchall("SELECT result FROM idempotency WHERE key = ?", (key,))
    return [json.loads(row["result"]) for row in rows]


def test_only_the_owner_of_a_row_renews_it(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "owner")
    with SpendLedger(store) as ledger:
        row = _reserve(ledger, run_id)
        before = _row(store, run_id)
        assert ledger.still_held(row, "other", LEASE * 9) is False
        assert _row(store, run_id) == before
        assert ledger.still_held(row, "first", LEASE * 9) is True


def test_a_row_taken_over_under_the_same_token_is_lost_to_its_first_owner(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "fence")
    with SpendLedger(store) as first, SpendLedger(store) as second:
        row = _reserve(first, run_id, "same")
        expire_spend(store, run_id)
        assert second.claim(row, f"{run_id}:a", "same", LEASE)
        taken = _row(store, run_id)

        assert first.still_held(row, "same", LEASE * 9) is False
        assert first.renew_holds([(row, "same")], LEASE * 9) == set()
        with pytest.raises(HoldLost):
            first.settle(row, input_tokens=1, output_tokens=1, cost_usd=0.5, owner_token="same")
        assert _row(store, run_id) == taken


def test_a_settled_row_is_not_claimed_once_its_lease_time_has_passed(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "settled")
    with SpendLedger(store) as ledger:
        row = _reserve(ledger, run_id)
        expire_spend(store, run_id)
        assert ledger.settle_late(row, cost_usd=0.5, owner_token="first")
        assert ledger.claim(row, f"{run_id}:a", "second", LEASE) is False
        assert _row(store, run_id)[:3] == ("settled", 0.5, "first")


def test_a_claim_checks_the_caps_and_takes_the_row_under_one_write_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = str(tmp_path / "lock.sqlite")
    refused: list[str] = []

    def spend_meanwhile(*_: object) -> None:
        other = sqlite3.connect(store, timeout=0, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as err:
            refused.append(str(err))
        finally:
            other.close()

    with SpendLedger(store) as ledger:
        row = _reserve(ledger, "r")
        expire_spend(store, "r")
        monkeypatch.setattr(ledger, "_check_reclaim", spend_meanwhile)
        assert ledger.claim(row, "r:a", "second", LEASE, run_id="r")
    assert refused == ["database is locked"]


def test_a_charge_and_its_outcome_are_stored_together_or_not_at_all(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "together")
    key = f"{run_id}:a"
    seen: list[str] = []

    with SpendLedger(store) as ledger:
        row = _reserve(ledger, run_id)
        before = _row(store, run_id)

        def finish(token: str, wrote: bool) -> bool:
            def write(conn) -> bool:
                put_completed(conn, key, {"value": "ok"}, token="t", at="2027-01-01")
                # What another process sees while the outcome is written.
                seen.append(_row(store, run_id)[0])
                return wrote

            return ledger.finish(
                row, owner_token=token, lease_seconds=LEASE, store=write, cost_usd=0.5
            )

        # The step has an outcome already: neither the charge nor this outcome is written.
        assert finish("first", False) is False
        assert (_row(store, run_id), _stored(store, key)) == (before, [])
        # The row is another worker's: its outcome is not written either.
        with pytest.raises(HoldLost):
            finish("other", True)
        assert (_row(store, run_id), _stored(store, key)) == (before, [])

        assert finish("first", True) is True
    assert (_row(store, run_id)[:2], _stored(store, key)) == (("settled", 0.5), [{"value": "ok"}])
    assert set(seen) == {"reserved"}


def test_an_async_backoff_ends_at_once_when_a_peer_took_the_row(tmp_path: Path) -> None:
    store = str(tmp_path / "backoff.sqlite")
    with SpendLedger(store) as first, SpendLedger(store) as second:
        row = _reserve(first, "r")
        expire_spend(store, "r")
        assert second.claim(row, "r:a", "second", LEASE)
        bill = Bill(first, row, "first", 0.25, "r:a", lease=LEASE)

        async def wait() -> bool:
            return await asyncio.wait_for(
                wait_owned_async(Retry(), time.time() + 60, bill), timeout=5
            )

        assert asyncio.run(wait()) is False


def test_the_first_reply_stored_for_a_call_stands(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "first")
    key = f"{run_id}:a"
    with Store(store) as db, db.transaction() as conn:
        for text, written in (("one", True), ("two", False)):
            kept = put_completed(conn, key, text, token="wrap", at="2027-01-01", keep=True)
            assert kept is written
    assert _stored(store, key) == ["one"]


def test_a_deadline_has_passed_at_its_own_moment() -> None:
    due = datetime(2027, 3, 1, 12, tzinfo=UTC)
    assert expired(due.isoformat(), due) is True
    assert expired(due.isoformat(), due - timedelta(microseconds=1)) is False
