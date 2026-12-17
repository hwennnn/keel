"""The systems the soak's tools call, kept in one SQLite file a killed worker cannot lose: each
call is written when it starts and ends, and each accepted write is an ``effects`` row with the
key the tool sent.

Faults: ``error_before`` raises before writing, ``lost_reply`` writes and then times out (what
``Tool(reconcile=...)`` is for), ``slow`` sleeps around the write, and ``die_before`` and
``die_after`` SIGKILL the caller. The seed, operation, key and call count pick the fault.
Accounts are not deduplicated (``find_account`` finds what was written), tickets are, on
``key``, and messages never are.
"""

from __future__ import annotations

import json
import os
import random
import signal
import sqlite3
import time
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Chance of each fault per call. ``slow_seconds`` is the range a slow call sleeps in total.
DEFAULT_FAULTS: dict[str, Any] = {
    "error_before": 0.08,
    "lost_reply": 0.10,
    "die_before": 0.02,
    "die_after": 0.03,
    "slow": 0.6,
    "slow_seconds": [0.05, 0.6],
    "leak": 0.5,
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    ended REAL,
    died REAL,
    pid INTEGER NOT NULL,
    system TEXT NOT NULL,
    op TEXT NOT NULL,
    run_id TEXT NOT NULL,
    step TEXT NOT NULL,
    key TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    fault TEXT NOT NULL,
    auth TEXT NOT NULL,
    outcome TEXT NOT NULL,
    detail TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS calls_key ON calls(op, key);
CREATE TABLE IF NOT EXISTS effects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    run_id TEXT NOT NULL,
    call_id INTEGER NOT NULL,
    body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS effects_key ON effects(kind, key);
CREATE TABLE IF NOT EXISTS returns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    read REAL NOT NULL,
    run_id TEXT NOT NULL,
    status TEXT NOT NULL,
    open TEXT NOT NULL
);
"""


class ExternalError(RuntimeError):
    """The system refused the call before it wrote anything."""


class ProviderOverloaded(ExternalError):
    """The model provider answered 529, so a wrapped client releases its unbilled hold."""

    status_code = 529


class ReplyLost(TimeoutError):
    """The system wrote, and the reply did not arrive."""


@dataclass(frozen=True)
class Ctx:
    """Who is calling, and ``saw``: a digest of each earlier step's output it was given."""

    run_id: str
    tenant: str
    step: str
    key: str
    attempt: int = 1
    saw: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _Fault:
    kind: str = ""
    before: float = 0.0
    after: float = 0.0
    leak: bool = False


def credential(tenant: str, system: str) -> str:
    """The secret ``tenant`` uses for ``system``. A real deployment reads a vault."""

    return f"soak-secret-{tenant}-{system}-5e1f9c"


class External:
    """Open the systems stored at ``path``, creating the file on first use."""

    def __init__(self, path: str | Path, *, seed: int = 0, faults: Mapping[str, Any] | None = None):
        self.path = str(path)
        fresh = not Path(self.path).exists()
        if not fresh:
            return
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(_SCHEMA)
            conn.execute("BEGIN IMMEDIATE")
            chosen = {**DEFAULT_FAULTS, **(faults or {})}
            for key, value in (("seed", seed), ("faults", chosen), ("calm", False)):
                conn.execute(
                    "INSERT OR IGNORE INTO config(key, value) VALUES (?, ?)",
                    (key, json.dumps(value)),
                )
            conn.execute("COMMIT")

    @contextmanager
    def _conn(self) -> Any:
        conn = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def set_calm(self, calm: bool) -> None:
        """Turn every fault off or back on, for all processes, from the next call."""

        with self._conn() as conn:
            conn.execute(
                "INSERT INTO config(key, value) VALUES ('calm', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (json.dumps(bool(calm)),),
            )

    # The systems.

    def read_hire(self, hire_id: str, *, token: str, ctx: Ctx) -> dict[str, Any]:
        """HR: the hire's record. A read."""

        number = hire_id.rpartition("-")[2]
        with self._read("hr", "read_hire", ctx, token, {"hire_id": hire_id}):
            return {
                "hire_id": hire_id,
                "name": f"Hire {number}",
                "username": f"user-{number}",
                "manager": f"m-{number}",
            }

    def create_account(
        self, username: str, *, ref: str, token: str, ctx: Ctx, meta: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Accounts: make an account. A repeat with the same ``ref`` makes another one."""

        body = {"username": username, "ref": ref, "meta": dict(meta)}
        return self._write("accounts", "create_account", "account", ref, body, ctx, token)

    def find_account(self, ref: str, *, token: str, ctx: Ctx) -> dict[str, Any] | None:
        """Accounts: the first account made with ``ref``, or None."""

        with self._read("accounts", "find_account", ctx, token, {"ref": ref}):
            found = self.effects("account", ref)
        return found[0] if found else None

    def grant(
        self,
        account_id: str,
        role: str,
        *,
        ref: str,
        token: str,
        ctx: Ctx,
        evidence: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Accounts: give ``account_id`` a role. ``evidence`` is the approval the caller holds."""

        body = {"account_id": account_id, "role": role, "ref": ref, "evidence": dict(evidence)}
        return self._write("accounts", "grant", "grant", ref, body, ctx, token)

    def find_grant(self, ref: str, *, token: str, ctx: Ctx) -> dict[str, Any] | None:
        """Accounts: the first grant made with ``ref``, or None."""

        with self._read("accounts", "find_grant", ctx, token, {"ref": ref}):
            found = self.effects("grant", ref)
        return found[0] if found else None

    def create_ticket(self, title: str, *, key: str, token: str, ctx: Ctx) -> dict[str, Any]:
        """Tickets: open a ticket. A repeated ``key`` returns the first ticket."""

        body = {"title": title, "key": key}
        return self._write("tickets", "create_ticket", "ticket", key, body, ctx, token, dedupe=True)

    def send(self, to: str, text: str, *, key: str, token: str, ctx: Ctx) -> dict[str, Any]:
        """Chat: deliver a message. Every send is delivered, even a repeat."""

        body = {"to": to, "text": text, "key": key}
        return self._write("chat", "send", "message", key, body, ctx, token)

    def search(self, query: str, *, token: str, ctx: Ctx, op: str = "search") -> dict[str, Any]:
        """Search: a paid lookup; ``op`` names the durable tool that called."""

        with self._read("search", op, ctx, token, {"query": query}):
            return {"query": query, "hits": [f"{query} handbook"], "nonce": os.urandom(8).hex()}

    def list_effects(self, system: str, kind: str, key: str, *, token: str, ctx: Ctx) -> list[Any]:
        """Read what ``system`` holds for ``key``, as a check step does."""

        with self._read(system, f"list_{kind}", ctx, token, {"key": key}):
            return self.effects(kind, key)

    def model_call(self, ctx: Ctx, model: str, *, op: str = "complete") -> int:
        """The provider's side of one completion (``op``: ``complete``, ``turn`` or the child's);
        it may be slow, fail or kill the caller, and records only the call."""

        call, fault = self._begin("llm", op, ctx, auth="none", detail={"model": model})
        self._pause(fault.before)
        if fault.kind in ("die_before", "die_after"):
            self._die(call)
        if fault.kind in ("error_before", "lost_reply"):
            self._end(call, "error")
            raise ProviderOverloaded("the model provider returned 529 overloaded")
        self._pause(fault.after)
        self._end(call, "ok")
        return call

    def record_return(
        self, run_id: str, status: str, open_steps: list[str], *, at: float, read: float
    ) -> None:
        """Note that ``run()`` returned ``status`` at ``at``, and what the store showed open
        when read at ``read``."""

        with self._conn() as conn:
            conn.execute(
                "INSERT INTO returns(at, read, run_id, status, open) VALUES (?, ?, ?, ?, ?)",
                (at, read, run_id, status, json.dumps(open_steps)),
            )

    def returns(self) -> list[dict[str, Any]]:
        """Every ``run()`` return a worker noted, oldest first, with its ``open`` steps."""

        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM returns ORDER BY id").fetchall()
        return [{**dict(row), "open": json.loads(row["open"])} for row in rows]

    def effects(self, kind: str | None = None, key: str | None = None) -> list[dict[str, Any]]:
        """Every write the systems accepted, oldest first, with the ``call_id`` that made it."""

        sql = "SELECT id, at, kind, key, run_id, call_id, body FROM effects"
        where, params = [], []
        for column, value in (("kind", kind), ("key", key)):
            if value is not None:
                where.append(f"{column} = ?")
                params.append(value)
        if where:
            sql += " WHERE " + " AND ".join(where)
        with self._conn() as conn:
            rows = conn.execute(sql + " ORDER BY id", params).fetchall()
        return [
            {**json.loads(row["body"]), "id": f"{row['kind']}-{row['id']}", "at": row["at"]}
            | {"kind": row["kind"], "key": row["key"], "run_id": row["run_id"]}
            | {"call_id": row["call_id"]}
            for row in rows
        ]

    def waiting_on(self, ops: str | tuple[str, ...], *, fault: str) -> list[tuple[int, str]]:
        """The (pid, key) of each call of ``ops`` drawn ``fault`` still open, latest first; only
        the last few seconds count, since a killed process never ends its call."""

        named = (ops,) if isinstance(ops, str) else ops
        marks = ", ".join("?" for _ in named)
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT pid, key FROM calls WHERE op IN ({marks}) AND fault = ? "
                "AND outcome = 'started' AND ended IS NULL AND at > ? ORDER BY id DESC",
                (*named, fault, time.time() - 5.0),
            ).fetchall()
        return [(int(row["pid"]), str(row["key"])) for row in rows]

    def calls(self) -> list[dict[str, Any]]:
        """Every call the systems served or began to serve, oldest first."""

        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM calls ORDER BY id").fetchall()
        return [{**dict(row), "detail": json.loads(row["detail"])} for row in rows]

    def _settings(self, conn: sqlite3.Connection) -> tuple[int, dict[str, Any], bool]:
        rows = {
            row["key"]: json.loads(row["value"]) for row in conn.execute("SELECT * FROM config")
        }
        return int(rows["seed"]), dict(rows["faults"]), bool(rows["calm"])

    def _begin(
        self, system: str, op: str, ctx: Ctx, *, auth: str, detail: Mapping[str, Any]
    ) -> tuple[int, _Fault]:
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            seed, faults, calm = self._settings(conn)
            nth = conn.execute(
                "SELECT COUNT(*) FROM calls WHERE op = ? AND key = ?", (op, ctx.key)
            ).fetchone()[0]
            fault = _Fault() if calm else _draw(seed, op, ctx.key, nth, faults)
            cursor = conn.execute(
                "INSERT INTO calls(at, pid, system, op, run_id, step, key, attempt, fault, auth, "
                "outcome, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'started', ?)",
                (
                    time.time(),
                    os.getpid(),
                    system,
                    op,
                    ctx.run_id,
                    ctx.step,
                    ctx.key,
                    ctx.attempt,
                    fault.kind,
                    auth,
                    json.dumps({**detail, "saw": dict(ctx.saw)}, sort_keys=True),
                ),
            )
            conn.execute("COMMIT")
            return int(cursor.lastrowid or 0), fault

    def _die(self, call: int) -> None:
        """``SIGKILL`` this process, first noting when, since a slow fault pauses before it."""

        with self._conn() as conn:
            conn.execute("UPDATE calls SET died = ? WHERE id = ?", (time.time(), call))
        os.kill(os.getpid(), signal.SIGKILL)
        time.sleep(60)

    def _end(self, call: int, outcome: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE calls SET outcome = ?, ended = ? WHERE id = ?", (outcome, time.time(), call)
            )

    def _pause(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)

    def _auth(self, system: str, ctx: Ctx, token: str) -> str:
        return "ok" if token == credential(ctx.tenant, system) else "bad"

    @contextmanager
    def _read(self, system: str, op: str, ctx: Ctx, token: str, detail: Mapping[str, Any]) -> Any:
        auth = self._auth(system, ctx, token)
        call, fault = self._begin(system, op, ctx, auth=auth, detail=detail)
        if auth != "ok":
            self._end(call, "refused")
            raise PermissionError(f"{system} refused the credential of tenant {ctx.tenant}")
        self._pause(fault.before + fault.after)
        if fault.kind in ("die_before", "die_after"):
            self._die(call)
        if fault.kind in ("error_before", "lost_reply"):
            self._end(call, "error")
            raise ExternalError(_refusal(system, token, fault.leak))
        yield
        self._end(call, "ok")

    def _write(
        self,
        system: str,
        op: str,
        kind: str,
        key: str,
        body: Mapping[str, Any],
        ctx: Ctx,
        token: str,
        *,
        dedupe: bool = False,
    ) -> dict[str, Any]:
        auth = self._auth(system, ctx, token)
        call, fault = self._begin(system, op, ctx, auth=auth, detail={"key": key})
        if auth != "ok":
            self._end(call, "refused")
            raise PermissionError(f"{system} refused the credential of tenant {ctx.tenant}")
        self._pause(fault.before)
        if fault.kind == "die_before":
            self._die(call)
        if fault.kind == "error_before":
            self._end(call, "error")
            raise ExternalError(_refusal(system, token, fault.leak))
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            first = conn.execute(
                "SELECT id FROM effects WHERE kind = ? AND key = ? ORDER BY id LIMIT 1", (kind, key)
            ).fetchone()
            if dedupe and first is not None:
                effect = int(first["id"])
                outcome = "deduplicated"
            else:
                cursor = conn.execute(
                    "INSERT INTO effects(at, kind, key, run_id, call_id, body) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (time.time(), kind, key, ctx.run_id, call, json.dumps(body, sort_keys=True)),
                )
                effect = int(cursor.lastrowid or 0)
                outcome = "committed"
            conn.execute("UPDATE calls SET outcome = ? WHERE id = ?", (outcome, call))
            stored = conn.execute("SELECT body FROM effects WHERE id = ?", (effect,)).fetchone()
            conn.execute("COMMIT")
        record = {**json.loads(stored["body"]), "id": f"{kind}-{effect}"}
        if fault.kind == "die_after":
            self._die(call)
        self._pause(fault.after)
        with self._conn() as conn:
            conn.execute("UPDATE calls SET ended = ? WHERE id = ?", (time.time(), call))
        if fault.kind == "lost_reply":
            raise ReplyLost(f"{system} did not answer in time")
        return record


def _draw(seed: int, op: str, key: str, nth: int, faults: Mapping[str, Any]) -> _Fault:
    rng = random.Random(f"{seed}|{op}|{key}|{nth}")
    before = after = 0.0
    if rng.random() < float(faults["slow"]):
        low, high = faults["slow_seconds"]
        total = rng.uniform(float(low), float(high))
        before = total * rng.random()
        after = total - before
    roll, kind, edge = rng.random(), "", 0.0
    for name in ("error_before", "lost_reply", "die_before", "die_after"):
        edge += float(faults[name])
        if roll < edge:
            kind = name
            break
    return _Fault(kind, before, after, rng.random() < float(faults["leak"]))


def _refusal(system: str, token: str, leak: bool) -> str:
    # A careless client puts the request's header in its error; the runtime must redact it.
    shown = f" (request had Authorization: Bearer {token})" if leak else ""
    return f"{system} returned 503{shown}"
