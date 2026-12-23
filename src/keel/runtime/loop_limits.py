"""The loop limits a wrapped run can be given, and the checks that refuse a call past one.

``max_turns`` caps the model calls of a run, ``max_tool_calls`` its ``durable_tool`` calls, and
``max_repeats`` the calls of one tool with the same arguments. Each is checked before the call,
like a spend cap: a refused call sends nothing, reserves nothing and runs nothing, and raises
``LoopLimit``.

Every count is read from rows the run stores, so it survives a restart and a replayed call
adds nothing:

- a model call is a step with a live or settled spend row (a reservation, its settled charge,
  a late bill or a provider's bill for a failed try). A step's tries count once, and a call
  with no step counts each time it was charged. A released reservation is not a call. The
  reservation is written in the transaction that checks the caps, so calls made at once
  each see the others.
- a tool call is counted when it is admitted: the check and the write of the call's place
  share one transaction under the store's write lock, so calls made at once from threads,
  tasks, processes or workers each see the others, as spend reservations do. The count is
  kept in a counter row per run, with one repeat count per tool and arguments hash, updated
  in that transaction (``tools_head``), so a check costs the same however many calls the run
  has made.
  The same call started again (the same key, after a restart, a crash or an approval) keeps
  its one place.
- repeats are compared by what the function receives: the arguments by parameter name with
  the defaults applied, a whole-number float as its int (``repeat_digest``), so spelling a
  default out is the same call.
- a call gives its place back only when a spend cap refused its own reservation before its
  function was entered, on the start that admitted it. Once the function was entered it may
  have charged, written or called a priced tool, so it keeps its place even when it raises
  ``BudgetExceeded`` from a nested call. A denial keeps the place too: the decision is read
  on a later start than the one that took it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from keel.errors import LoopLimit
from keel.runtime.keys import RESERVED_RUN_HEAD, attempts_key, body, is_tool_call
from keel.spend.ledger import BILLED_TAIL, ESTIMATE_TAIL, HOLD_PROVIDER, SpendLedger, SpendRow
from keel.store.db import Store
from keel.store.dialect import KEY_STARTS, prefix_range
from keel.store.patience import rerun
from keel.store.types import Conn, Params, Row

# Priced ``durable_tool`` calls bill under this provider; they are tool calls, not turns.
_TOOL_PROVIDER = "tool"
_LATE_TAIL = "#late"
_ATTEMPTS_TAIL = ":attempts"


class _Reader(Protocol):
    def fetchall(self, sql: str, params: Params = ..., /) -> list[Row]: ...


@dataclass(frozen=True)
class LoopLimits:
    """The three limits; ``None`` is no limit."""

    max_turns: int | None = None
    max_tool_calls: int | None = None
    max_repeats: int | None = None

    def __bool__(self) -> bool:
        return any(
            value is not None for value in (self.max_turns, self.max_tool_calls, self.max_repeats)
        )


NO_LIMITS = LoopLimits()


def loop_limits(
    max_turns: object = None, max_tool_calls: object = None, max_repeats: object = None
) -> LoopLimits:
    """Check and pack the three arguments; ``ValueError`` names one that is not a whole
    number of at least 1."""

    for name, value in (
        ("max_turns", max_turns),
        ("max_tool_calls", max_tool_calls),
        ("max_repeats", max_repeats),
    ):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a whole number of at least 1, or None, not {value!r}")
    return LoopLimits(max_turns, max_tool_calls, max_repeats)  # type: ignore[arg-type]


def _turn_of(step_key: str) -> str:
    for tail in (ESTIMATE_TAIL, BILLED_TAIL, _LATE_TAIL):
        if step_key.endswith(tail):
            return step_key[: -len(tail)]
    return step_key


def model_turns(rows: Iterable[SpendRow]) -> tuple[set[str], int]:
    """The steps a run's model calls were charged under, and how many calls had no step."""

    steps: set[str] = set()
    loose = 0
    for row in rows:
        if row.status in ("released", "abandoned") or row.provider in (
            HOLD_PROVIDER,
            _TOOL_PROVIDER,
        ):
            continue
        if row.step_key:
            steps.add(_turn_of(row.step_key))
        else:
            loose += 1
    return steps, loose


def check_turn(
    ledger: SpendLedger,
    run_id: str,
    step_key: str | None,
    limits: LoopLimits,
    stored: Callable[[], bool],
) -> None:
    """Raise ``LoopLimit`` when a new model call would pass ``max_turns``.

    A call for a step that is charged already, or whose reply is stored (``stored``), is a
    replay or a retry of a counted turn, and passes.
    """

    if limits.max_turns is None:
        return
    steps, loose = model_turns(ledger.rows(run_id))
    if step_key and (step_key in steps or stored()):
        return
    count = len(steps) + loose
    if count >= limits.max_turns:
        raise LoopLimit(run_id, "max_turns", limits.max_turns, count)


def tools_head(run_id: str) -> str:
    """The head of the rows that count a run's admitted tool calls.

    They are Keel's own rows (``keel|``), so no view lists them as a run or a step, and prune
    deletes them with the run. Under it are one counter (``calls``), one place for each
    admitted call (``place:{hash of its key}``) and one repeat count for each tool and
    arguments hash (``repeat:{hash}``).
    """

    return f"{RESERVED_RUN_HEAD}tools|{run_id}:"


def _counter_key(run_id: str) -> str:
    return tools_head(run_id) + "calls"


def _place_key(run_id: str, key: str) -> str:
    return tools_head(run_id) + "place:" + _short(key)


def _repeat_key(run_id: str, name: str, digest: str) -> str:
    return tools_head(run_id) + "repeat:" + _short(name + "\0" + digest)


def _short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:40]


def tool_calls(reader: _Reader, run_id: str) -> dict[str, tuple[str, str | None]]:
    """Each ``durable_tool`` call of the run: its key, to (tool name, arguments hash).

    Those are the calls admitted (``admit_tool``) and the calls with a stored outcome or
    failed try. A call with only a ``Retry`` record of failed tries stored has no hash (None).
    It reads every row of the run, so admission does not call it; it is for tests.
    """

    found = _stored_calls(reader, run_id)
    for key, (name, digest) in _places(reader, run_id).items():
        if key not in found or found[key][1] is None:
            found[key] = (name, digest)
    return found


def _stored_calls(reader: _Reader, run_id: str) -> dict[str, tuple[str, str | None]]:
    """Each ``durable_tool`` call of the run with a stored outcome or failed try."""

    head = run_id + ":"
    rows = reader.fetchall(
        f"SELECT key, result FROM idempotency WHERE {KEY_STARTS} AND status = 'completed'",
        prefix_range(head),
    )
    found: dict[str, tuple[str, str | None]] = {}
    for row in rows:
        key = str(row["key"])
        call = key.removesuffix(_ATTEMPTS_TAIL)
        tail = call[len(head) :]
        if not is_tool_call(tail):
            continue
        # ``tool:{name}:{n}``, or ``{step}:tool:{name}:{n}``; a name may hold ':'.
        named = tail if tail.startswith("tool:") else tail.split(":", 1)[1]
        name = named[len("tool:") :].rpartition(":")[0]
        if key != call:
            found.setdefault(call, (name, None))
            continue
        saved = body(row["result"]) or {}
        digest = saved.get("args_hash")
        found[call] = (name, digest if isinstance(digest, str) else None)
    return found


def _places(reader: _Reader, run_id: str) -> dict[str, tuple[str, str | None]]:
    rows = reader.fetchall(
        f"SELECT result FROM idempotency WHERE {KEY_STARTS}",
        prefix_range(tools_head(run_id) + "place:"),
    )
    found: dict[str, tuple[str, str | None]] = {}
    for row in rows:
        place = body(row["result"]) or {}
        key, name, digest = place.get("key"), place.get("tool"), place.get("hash")
        if isinstance(key, str) and isinstance(name, str):
            found[key] = (name, digest if isinstance(digest, str) else None)
    return found


class _ConnReader:
    def __init__(self, conn: Conn) -> None:
        self._conn = conn

    def fetchall(self, sql: str, params: Params = ()) -> list[Row]:
        return list(self._conn.execute(sql, params).fetchall())


def _read_body(conn: Conn, key: str) -> dict[str, object] | None:
    row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
    return None if row is None else (body(row["result"]) or {})


def _put(conn: Conn, key: str, payload: dict[str, object], now: str) -> None:
    text = json.dumps(payload, sort_keys=True)
    done = conn.execute(
        "UPDATE idempotency SET result = ?, lease_expires_at = ? WHERE key = ?", (text, now, key)
    )
    if done.rowcount == 0:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, 'keel', 'completed', ?, ?)",
            (key, text, now),
        )


def _count(saved: dict[str, object] | None, field: str = "n") -> int:
    value = (saved or {}).get(field)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _stored(conn: Conn, key: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM idempotency WHERE key IN (?, ?) AND status = 'completed'",
            (key, attempts_key(key)),
        ).fetchone()
        is not None
    )


def _calls(conn: Conn, run_id: str, now: str) -> int:
    """How many tool calls the run has made, from its counter row.

    A run with no counter yet gets one here, counted once from its rows (none for a new run,
    the stored calls and places for a run whose counter was lost). After that every admission
    and give back changes the counter in its own transaction, so a check reads three rows by
    key, however many calls the run has stored.
    """

    saved = _read_body(conn, _counter_key(run_id))
    if saved is not None and saved.get("kind") == "tool_calls":
        return _count(saved, "calls")
    return _first_count(conn, run_id, now)


def _first_count(conn: Conn, run_id: str, now: str) -> int:
    reader = _ConnReader(conn)
    calls = tool_calls(reader, run_id)
    places = _places(reader, run_id)
    repeats: dict[tuple[str, str], int] = {}
    for key, (name, digest) in calls.items():
        if key in places:
            # A place row already counted (a run whose counter was lost); keep its hash.
            name, digest = places[key]
        if digest is not None:
            repeats[(name, digest)] = repeats.get((name, digest), 0) + 1
    for (name, digest), count in repeats.items():
        _put(
            conn, _repeat_key(run_id, name, digest), {"tool": name, "hash": digest, "n": count}, now
        )
    _put(conn, _counter_key(run_id), {"kind": "tool_calls", "calls": len(calls)}, now)
    return len(calls)


def _repeats(conn: Conn, run_id: str, name: str, digests: Sequence[str]) -> int:
    return sum(
        _count(_read_body(conn, _repeat_key(run_id, name, digest)))
        for digest in dict.fromkeys(digests)
    )


def _add(conn: Conn, run_id: str, name: str, digest: str, step: int, now: str) -> None:
    counter = _counter_key(run_id)
    calls = _count(_read_body(conn, counter), "calls")
    _put(conn, counter, {"kind": "tool_calls", "calls": max(calls + step, 0)}, now)
    repeat = _repeat_key(run_id, name, digest)
    same = _count(_read_body(conn, repeat))
    _put(conn, repeat, {"tool": name, "hash": digest, "n": max(same + step, 0)}, now)


@rerun
def admit_tool(
    db: Store,
    run_id: str,
    key: str,
    name: str,
    digests: Sequence[str],
    limits: LoopLimits,
) -> bool:
    """Check the tool limits and take this call's place in one transaction.

    Raises ``LoopLimit`` past a limit, and no place is taken. The store's write lock is held
    from the count to the write, so of calls made at once only as many as the limits allow
    are admitted, whatever thread, task, process or worker makes them. ``digests`` are the
    hashes the call's arguments may have been counted under, the first the one it is counted
    under now. The count is a counter row the same transaction updates, so a check reads a few
    rows by key and never the run's stored results. Returns True when the call took a new
    place, False when it held one already or the run has no tool limits.
    """

    if limits.max_tool_calls is None and limits.max_repeats is None:
        return False
    refused: LoopLimit | None = None
    with db.transaction() as conn:
        place = _read_body(conn, _place_key(run_id, key))
        if _stored(conn, key) or (place is not None and not place.get("ran")):
            return False
        now = db.clock().isoformat()
        calls = _calls(conn, run_id, now)
        if limits.max_tool_calls is not None and calls >= limits.max_tool_calls:
            refused = LoopLimit(run_id, "max_tool_calls", limits.max_tool_calls, calls)
        elif limits.max_repeats is not None:
            same = _repeats(conn, run_id, name, digests)
            if same >= limits.max_repeats:
                refused = LoopLimit(run_id, "max_repeats", limits.max_repeats, same, tool=name)
        if refused is None:
            counted = digests[0]
            if place is not None and isinstance(place.get("hash"), str):
                # A ``retry=True`` call run again (``note_tool_run``): the same place, counted
                # once more under the hash it was admitted with.
                counted = str(place["hash"])
            _put(conn, _place_key(run_id, key), {"key": key, "tool": name, "hash": counted}, now)
            _add(conn, run_id, name, counted, 1, now)
    # Raised once the transaction committed, so a counter made by the first check is kept.
    if refused is not None:
        raise refused
    # A call run again holds the place it had, so it has none of its own to give back.
    return place is None


@rerun
def note_tool_run(db: Store, run_id: str, key: str) -> None:
    """Mark ``key``'s place as used by a run of its function that failed and stored nothing.

    A ``retry=True`` call does that, and the tool's next call reuses the key. ``admit_tool``
    then counts that call again, toward both limits, since it runs the function again.
    """

    with db.transaction() as conn:
        place_key = _place_key(run_id, key)
        place = _read_body(conn, place_key)
        if place is None or _stored(conn, key):
            return
        _put(conn, place_key, {**place, "ran": True}, db.clock().isoformat())


@rerun
def release_tool_place(db: Store, run_id: str, key: str) -> None:
    """Give back the place ``admit_tool`` took for ``key`` when nothing is stored for the call.

    The caller gives a place back only for a call a spend cap refused before its function was
    entered, on the start that admitted it (``durable_tool``). A call with a stored outcome or
    failed try keeps its place.
    """

    with db.transaction() as conn:
        if _stored(conn, key):
            return
        place_key = _place_key(run_id, key)
        place = _read_body(conn, place_key)
        if place is None:
            return
        conn.execute("DELETE FROM idempotency WHERE key = ?", (place_key,))
        name, digest = place.get("tool"), place.get("hash")
        if isinstance(name, str) and isinstance(digest, str):
            _add(conn, run_id, name, digest, -1, db.clock().isoformat())
        else:
            counter = _counter_key(run_id)
            calls = _count(_read_body(conn, counter), "calls")
            _put(
                conn,
                counter,
                {"kind": "tool_calls", "calls": max(calls - 1, 0)},
                db.clock().isoformat(),
            )
