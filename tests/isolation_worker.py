"""A worker process for ``tests/store/test_isolation_level.py``.

It reads one job a line: what to do, the store, its schema, the worker's name and a file. It
opens the store and says ``open``, waits for a line, does the job, and answers with what came
of it. So the test can hold the store's write lock until every worker waits for it.
"""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Callable
from datetime import timedelta

from keel import durable_tool
from keel.ops.approval import PendingApproval, approve, deny, pending_approvals
from keel.runtime.control import open_attempt
from keel.spend.caps import bind_tenant_cap
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.idempotency import Idempotency
from keel.store.pgconn import open_postgres


def _reserve(ledger: SpendLedger, run_id: str, account_cap: float, spend_cap: float) -> str:
    ledger.reserve_within(
        run_id=run_id,
        provider="p",
        model="m",
        input_tokens=1,
        output_tokens=1,
        cost_usd=1.0,
        account_cap=account_cap,
        spend_cap=spend_cap,
    )
    return "reserved"


def _tenant(ledger: SpendLedger, me: str) -> str:
    bind_tenant_cap("acme", 1.0)
    return _reserve(ledger, f"tenant-{me}", 100.0, 100.0)


def _once(store: Store, me: str) -> str:
    def write(conn) -> dict[str, str]:
        conn.execute("INSERT INTO paid(who) VALUES (?)", (me,))
        return {"by": me}

    return "replayed" if Idempotency(store).once("pay", write).replayed else "wrote"


def _claim(store: Store, key: str) -> str:
    claim = Idempotency(store).claim(key, timedelta(seconds=60))
    return "owner" if claim.owner else "not the owner"


def _tool(path: str, me: str, file: str) -> str:
    def pay(amount: int) -> str:
        with open(file, "a", encoding="utf-8") as lines:
            lines.write(f"{me}\n")
        return "paid"

    tool = durable_tool(pay, name="pay", approval="review", run_id="bought", store=path)
    return str(tool(5))


def _decide(path: str, me: str, asked: PendingApproval) -> str:
    decide = approve if me == "0" else deny
    decide(path, asked["run_id"], asked["step"], request=asked["request"], by=me)
    return "decided"


def _job(
    what: str, path: str, schema: str, me: str, file: str, opened: contextlib.ExitStack[None]
) -> Callable[[], str]:
    """Open what the job needs, which ``opened`` closes, and return the job."""

    if what in {"account", "tenant", "run", "room"}:
        ledger = opened.enter_context(SpendLedger(path, schema=schema))
        return {
            "account": lambda: _reserve(ledger, f"account-{me}", 1.0, 100.0),
            "tenant": lambda: _tenant(ledger, me),
            "run": lambda: _reserve(ledger, "one", 100.0, 1.0),
            "room": lambda: _reserve(ledger, f"room-{me}", 100.0, 100.0),
        }[what]
    if what in {"once", "lease", "expired lease"}:
        store = opened.enter_context(Store(path, schema=schema))
        return {
            "once": lambda: _once(store, me),
            "lease": lambda: _claim(store, "new"),
            "expired lease": lambda: _claim(store, "old"),
        }[what]
    if what == "attempt":
        return lambda: f"fence {open_attempt(path, 'started', None, schema=schema)[1]}"
    if what == "tool":
        return lambda: _tool(path, me, file)
    if what == "decide":
        (asked,) = pending_approvals(path, "decided")
        return lambda: _decide(path, me, asked)
    assert what == "upgrade"

    def upgraded() -> str:
        open_postgres(path, schema=schema).close()
        return "opened"

    return upgraded


def main() -> None:
    for line in sys.stdin:
        with contextlib.ExitStack() as opened:
            job = _job(**json.loads(line), opened=opened)
            print("open", flush=True)
            sys.stdin.readline()
            try:
                said = job()
            except Exception as err:
                said = f"{type(err).__name__}: {' '.join(str(err).split())}"
        print(json.dumps(said), flush=True)


if __name__ == "__main__":
    main()
