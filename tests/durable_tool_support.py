"""What the ``durable_tool`` test files share: stores, spend rows and hold rows."""

import uuid
from pathlib import Path

from keel.spend.ledger import SpendLedger
from keel.store.db import Store


def _keys(path) -> list[str]:
    store = Store(path, policy=None)
    try:
        rows = store.fetchall("SELECT key FROM idempotency ORDER BY key")
        return [row["key"] for row in rows]
    finally:
        store.close()


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []
        self.crash = False

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        if self.crash:
            self.now += min(seconds, 4.0)
            self.crash = False
            raise SystemExit(1)
        self.now += seconds


def _rows(path: str, run_id: str = "run"):
    ledger = SpendLedger(path)
    try:
        return ledger.rows(run_id)
    finally:
        ledger.close()


def _total(path: str, run_id: str = "run") -> float:
    ledger = SpendLedger(path)
    try:
        return ledger.total(run_id)
    finally:
        ledger.close()


def _expire(path: str, run_id: str = "run") -> None:
    store = Store(path, policy=None)
    try:
        with store.transaction() as conn:
            conn.execute(
                "UPDATE spend SET lease_expires_at = ? WHERE run_id = ?",
                (1.0, run_id),
            )
    finally:
        store.close()


def _case(tmp_path: Path, name: str, backend: str) -> tuple[str, str]:
    if backend == "postgres":
        from postgres_dsn import require_postgres

        return require_postgres(), f"{name}-{uuid.uuid4().hex[:8]}"
    return str(tmp_path / f"{name}.sqlite"), "run"
