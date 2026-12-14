"""Small HTTP and store readers that the serve, crash and Postgres test files share."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from tests.serve_support import _call, _hold_claims


def _release_queue_env() -> None:
    _hold_claims(None)


def _post_status(base: str, path: str) -> tuple[int, dict]:
    """GET ``path`` and the JSON body."""

    code, raw = _call(base + path)
    return code, json.loads(raw)


def _settled(base: str, result: dict) -> int:
    """How many model calls the run behind a POST /runs answer has settled."""

    return _post_status(base, f"/runs/{result['run_id']}")[1]["settled"]


def _cancel(
    base: str,
    run_id: str,
    body: bytes | None = b'{"by": "ops"}',
    headers: dict[str, str] | None = None,
    timeout: float = 5,
) -> tuple[int, dict]:
    status, raw = _call(
        base + "/runs/" + run_id + "/cancel", body, timeout=timeout, headers=headers
    )
    return status, json.loads(raw)


def _step_named(body: dict, name: str) -> dict | None:
    """The step ``name`` in a GET /runs/<id> body. One with no status reads ``started``:
    it began and has no outcome yet."""

    for step in body.get("steps") or []:
        if step.get("name") == name:
            return {"status": "started", **step}
    return None


def _job_row(store: Path | str, run_id: str, schema: str | None = None):
    """The queue row of ``run_id`` (token and status), or None when it is not queued."""

    from keel.serve.queue import job_key
    from keel.store.db import Store

    with Store(str(store), migrate="off", schema=schema, policy=None) as db:
        return db.fetchone(
            "SELECT token, status FROM idempotency WHERE key = ?",
            (job_key(run_id),),
        )


def _spend_rows(
    store: Path | str, run_id: str, schema: str | None = None
) -> list[dict[str, object]]:
    """The run's spend rows, read without opening a Keel store."""

    text = str(store)
    query = "SELECT step_key, status, cost_usd FROM spend WHERE run_id = "
    if text.startswith("postgres"):
        import psycopg

        with psycopg.connect(text, connect_timeout=3) as conn:
            conn.execute(f'SET search_path TO "{schema or "keel"}"')
            found = conn.execute(query + "%s", (run_id,)).fetchall()
        return [{"step_key": row[0], "status": row[1], "cost_usd": row[2]} for row in found]
    conn = sqlite3.connect(text)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute(query + "?", (run_id,))]
    finally:
        conn.close()
