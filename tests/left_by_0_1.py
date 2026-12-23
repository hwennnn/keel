"""Stores in the state Keel 0.1 could leave: an outcome stored, and its spend row still reserved.

Keel 0.1 stored a call's outcome and settled its row in two transactions. A worker of it that
died, or was overtaken, between the two left that state, and one still running beside this
version can leave it today. This version writes both in one transaction, so tests write the
outcome's row themselves.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from keel.spend.ledger import SpendLedger
from keel.store.db import Store


def store_reply(store: str, key: str, text: str, *, schema: str | None = None) -> None:
    """Write a model call's reply under ``key``, as 0.1 did before it settled the call."""

    with Store(store, policy=None, schema=schema) as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, 'txn', 'completed', ?, ?)",
            (key, json.dumps({"text": text}), db.clock().isoformat()),
        )


def outcome_alone(
    patch: pytest.MonkeyPatch,
    then: Callable[[], object],
    *,
    when: Callable[[], bool] | None = None,
) -> None:
    """Commit the first outcome for which ``when()`` holds alone, then call ``then``.

    ``then`` raises for a worker that died there. One that goes on finds its row as it is by
    then: this version's settle of it follows.
    """

    real = SpendLedger._finish
    fired: list[bool] = []

    def finish(self: SpendLedger, row_id: int, owner: str, store: Any, *charge: Any) -> bool:
        if fired or not (when is None or when()):
            return real(self, row_id, owner, store, *charge)
        fired.append(True)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            stored = store(self._conn)
            self._conn.execute("COMMIT")
        assert stored
        then()
        return real(self, row_id, owner, lambda conn: True, *charge)

    patch.setattr(SpendLedger, "_finish", finish)
