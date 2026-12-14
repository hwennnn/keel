"""The few reads the run page makes beyond ``run_report`` and ``load_graph``."""

from __future__ import annotations

import hashlib
from typing import Any

from keel.store.dialect import KEY_STARTS, missing_relation, prefix_range

_SPEND = (
    "SELECT id, at, provider, model, input_tokens, output_tokens, cost_usd, status, step_key, "
    "late_billed, claims, fence FROM spend WHERE run_id = ? ORDER BY id"
)


def _rows(reader: Any, sql: str, params: tuple[object, ...]) -> list[Any]:
    try:
        return list(reader.fetchall(sql, params))
    except Exception as err:
        if missing_relation(err):
            return []
        raise


def spend_rows(reader: Any, run_id: str) -> list[dict[str, Any]]:
    """The run's spend rows, oldest first: one per paid call, held or settled."""

    return [
        {
            name: row[name]
            for name in (
                "id",
                "at",
                "provider",
                "model",
                "input_tokens",
                "output_tokens",
                "cost_usd",
                "status",
                "step_key",
                "late_billed",
                "claims",
                "fence",
            )
        }
        for row in _rows(reader, _SPEND, (run_id,))
    ]


def run_cursor(reader: Any, run_id: str) -> str:
    """A short value that changes whenever anything of the run is written.

    The newest event, the spans and their ends, the spend rows and what they hold, and the
    run's stored rows: a page that saw this value has seen the run as it is.
    """

    parts: list[object] = []
    for sql, params in (
        ("SELECT MAX(seq) AS a, COUNT(*) AS b FROM events WHERE entity = ?", (run_id,)),
        (
            "SELECT COUNT(*) AS a, MAX(COALESCE(ended_ns, 0)) AS b, "
            "SUM(CASE WHEN ended_ns IS NULL THEN 1 ELSE 0 END) AS c FROM spans "
            "WHERE trace_id = ?",
            (run_id,),
        ),
        (
            "SELECT COUNT(*) AS a, MAX(id) AS b, SUM(cost_usd) AS c, "
            "SUM(CASE WHEN status = 'settled' THEN 1 ELSE 0 END) AS d FROM spend "
            "WHERE run_id = ?",
            (run_id,),
        ),
        (
            "SELECT COUNT(*) AS a, MAX(lease_expires_at) AS b, "
            "SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS c FROM idempotency "
            f"WHERE {KEY_STARTS}",
            prefix_range(run_id + ":"),
        ),
    ):
        for row in _rows(reader, sql, params):
            parts.extend(row[name] for name in "abcd" if f" AS {name}" in sql)
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]
