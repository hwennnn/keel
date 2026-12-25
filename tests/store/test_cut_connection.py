"""A Postgres connection lost at each statement around a call that was made.

A cut inside a statement or a ``COMMIT`` does not say whether the write landed. The call was
made and paid for all the same: its result is kept, it is charged once, and no store error is
stored as its outcome.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from tests.cut_postgres import WHEN, Cutter
from tests.paid_calls import (
    CASES,
    PRICED,
    RETRY,
    SENT,
    Call,
    async_tool,
    first_faults,
    later_faults,
    sync_tool,
)

from keel import (
    HoldLost,
    StoreUnavailable,
)
from keel.runtime.arguments import arguments_digest, bound_arguments
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.pgconn import write_lock_args
from postgres_dsn import require_postgres

pytest.importorskip("psycopg")


@pytest.fixture
def cutter(monkeypatch: pytest.MonkeyPatch) -> Iterator[Cutter]:
    import psycopg

    dsn = require_postgres()
    Store(dsn, policy=None).close()
    made = Cutter(dsn)
    monkeypatch.setattr(psycopg, "connect", made.connect)
    yield made
    made.disarm()


def _places(cutter: Cutter, start: Callable[[Call], Any]) -> list[int]:
    """Where to cut: the first place each statement is sent after the call, and each COMMIT."""

    call = Call(require_postgres(), lambda: cutter.arm(0, "before"))
    start(call)
    cutter.disarm()
    seen = cutter.seen
    return [at for at, sql in enumerate(seen, 1) if sql == "COMMIT" or seen.index(sql) == at - 1]


@pytest.mark.parametrize("when", WHEN)
@pytest.mark.parametrize("case", CASES)
def test_a_cut_at_any_statement_after_the_call_keeps_its_result(
    cutter: Cutter, case: str, when: str
) -> None:
    start, answer, charges = CASES[case]
    wrong: list[str] = []
    places = _places(cutter, start)
    assert len(places) > 5
    for at in places:
        call = Call(require_postgres(), lambda at=at: cutter.arm(at, when))
        found = first_faults(call, start, answer, charges)
        cutter.disarm()
        assert cutter.cut is not None
        found += later_faults(call, start, answer, charges)
        wrong += [f"{at}. {cutter.cut[:70]!r}: {fault}" for fault in found]
    assert not wrong, "\n" + "\n".join(wrong)


@pytest.mark.parametrize("case", CASES)
def test_a_server_that_restarts_after_the_call_costs_it_nothing(cutter: Cutter, case: str) -> None:
    """The first connections after the cut are refused, and the call waits for the server."""

    start, answer, charges = CASES[case]
    call = Call(require_postgres(), lambda: cutter.arm(1, "before", away=5))
    found = first_faults(call, start, answer, charges)
    cutter.disarm()
    assert cutter.cut is not None
    assert not found + later_faults(call, start, answer, charges)


@pytest.mark.parametrize("case", [name for name in CASES if "tool" in name])
def test_a_store_that_stays_away_is_not_stored_as_the_tools_failure(
    cutter: Cutter, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past the wait the call raises ``StoreUnavailable``, and nothing says the tool failed."""

    start, _answer, _charges = CASES[case]
    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "0.3")
    dsn = require_postgres()

    def cut_off() -> None:
        cutter.arm(1, "before", away=10**6)

    # An outcome is kept trying for as long as its call's lease lasts, so the lease is short.
    call = Call(dsn, cut_off, lease=2.0)
    with pytest.raises(StoreUnavailable):
        start(call)
    cutter.disarm()
    with Store(dsn, policy=None) as store:
        stored = store.fetchall(
            "SELECT result FROM idempotency WHERE key LIKE ? AND result LIKE ?",
            (f"{call.run_id}:%", '%"ok": false%'),
        )
        left = store.fetchall("SELECT status FROM spend WHERE run_id = ?", (call.run_id,))
    assert call.calls == 1 and stored == []
    # The row is as a worker that died there leaves it: held until its lease runs out.
    assert [row["status"] for row in left] in ([], ["reserved"])


@pytest.mark.parametrize("when", WHEN)
@pytest.mark.parametrize("options", [PRICED, {**PRICED, **RETRY}], ids=["plain", "retry"])
@pytest.mark.parametrize("tool", [sync_tool, async_tool], ids=["sync", "async"])
def test_a_cut_call_does_not_write_over_the_worker_that_took_it_over(
    cutter: Cutter, tool: Callable[..., Any], options: dict[str, Any], when: str
) -> None:
    """While the connection is down another worker claims the step, stores its own result and
    settles the row, unless this call's result was stored by then. The result stored first
    stands, and each of the two calls is charged once."""

    dsn = require_postgres()

    def start(call: Call) -> Any:
        return tool(call, **options)

    wrong: list[str] = []
    for at in _places(cutter, start):
        call = Call(dsn, lambda: None)
        took: list[bool] = []

        def take(admin: Any, run_id: str = call.run_id, took: list[bool] = took) -> None:
            took.append(_take_over(admin, run_id))

        call.arm = lambda at=at, take=take: cutter.arm(at, when, meanwhile=take)
        try:
            said = start(call)
        except HoldLost:
            said = None
        cutter.disarm()
        other = {"sent": "other"}
        replayed = start(call)
        with SpendLedger(dsn) as ledger:
            rows = [row for row in ledger.rows(call.run_id) if row.status != "released"]
        charged = sorted((str(row.step_key).endswith("#late"), row.status) for row in rows)
        due = [(False, "settled")] + [(True, "settled")] * took[0]
        good = (said in (None, other), replayed == other) if took[0] else (said == SENT, True)
        if not all(good) or charged != due or call.calls != 1:
            wrong.append(f"{at}. {str(cutter.cut)[:60]!r} {took}: {said} {replayed} {charged}")
    assert not wrong, "\n" + "\n".join(wrong)


def _take_over(admin: Any, run_id: str) -> bool:
    """What another worker does to a step whose lease ran out: claim it, run it, store it."""

    key = f"{run_id}:tool:send:0"
    with admin.transaction():
        admin.execute("SELECT pg_advisory_xact_lock(%s, %s)", write_lock_args("keel"))
        args = admin.execute(
            "SELECT result FROM keel.idempotency WHERE key = %s AND status = 'completed'", (key,)
        ).fetchone()
        if args is not None:
            return False
        stored = {
            "ok": True,
            "args_hash": arguments_digest(
                bound_arguments(lambda to: None, ("ana",), {}), ("ana",), {}
            ),
            "value": {"sent": "other"},
            "cost_usd": 0.01,
            "owner_token": "other",
        }
        admin.execute(
            "UPDATE keel.spend SET owner_token = 'other', fence = fence + 1, status = 'settled' "
            "WHERE run_id = %s AND step_key = %s AND status = 'reserved'",
            (run_id, key),
        )
        admin.execute(
            "INSERT INTO keel.idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (%s, 'tool', 'completed', %s, 'x')",
            (key, json.dumps(stored)),
        )
    return True
