"""Hold a run's stored work to the step list a start passes.

A run stores its work under each step's name: the checkpoint ``{run}:{step}``, the step's tail,
wait and signal rows, its spend rows, the events that name it and its spans. A start whose step
list drops a step that has such work would do that work again under another name, external
writes included, so ``admit_steps`` refuses it with ``TaskChanged``.

There is no exception for a start that would only replay: a step it leaves out may be an open
wait or approval, and ``run()`` would then say ``done`` while the store says ``waiting``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

from keel.errors import TaskChanged
from keel.runtime.keys import RESERVED_STEP_NAMES, STEP_TAILS, body, signal_name, wait_name
from keel.store.dialect import KEY_STARTS, prefix_range
from keel.store.types import Query


def step_rows(conn: Query, run: str, name: str) -> list[str]:
    """Keys of the rows ``run`` wrote for step ``name``, besides its checkpoint.

    Rows are matched by exact key shape, so step ``a`` never takes step ``abc``'s rows.
    """

    keys = []
    for tail in sorted(STEP_TAILS):
        key = run + ":" + name + ":" + tail
        if conn.execute("SELECT 1 FROM idempotency WHERE key = ?", (key,)).fetchone():
            keys.append(key)
    # The stored reply of each call a model client made inside the step.
    live = run + ":" + name + ":live:"
    found = conn.execute(
        f"SELECT key FROM idempotency WHERE {KEY_STARTS}", prefix_range(live)
    ).fetchall()
    keys.extend(str(row["key"]) for row in found)
    # Each ``durable_tool`` call the step's function made, with its attempts and denial rows.
    nested = run + ":" + name + ":tool:"
    found = conn.execute(
        f"SELECT key FROM idempotency WHERE {KEY_STARTS}", prefix_range(nested)
    ).fetchall()
    keys.extend(str(row["key"]) for row in found)
    keys.extend(_named_rows(conn, run, "wait", wait_name, name))
    keys.extend(_named_rows(conn, run, "signal", signal_name, name))
    return keys


def _named_rows(
    conn: Query, run: str, head: str, named: Callable[[str, str], str | None], name: str
) -> list[str]:
    """Keys of ``run``'s ``head`` rows (``wait`` or ``signal``) for exactly ``name``."""

    stem = run + ":" + head + ":" + name
    rows = conn.execute(
        # Two reads of the primary key: SQLite walks the whole table for ``key = ? OR`` a range.
        "SELECT key FROM idempotency WHERE key = ? "
        f"UNION ALL SELECT key FROM idempotency WHERE {KEY_STARTS}",
        (stem, *prefix_range(stem + ":")),
    ).fetchall()
    return [str(row["key"]) for row in rows if named(run, str(row["key"])) == name]


def admit_steps(conn: Query, run: str, stored: Sequence[str], names: Sequence[str]) -> None:
    """Refuse a start's step ``names`` when a step with stored work is missing from them.

    ``stored`` is the step list the run stored. Raises ``TaskChanged``, with nothing changed,
    when a step with work (a checkpoint or claim, a step wait, a reservation, a try) is not in
    ``names``.
    """

    known = [*stored, *names]
    missing = [
        name
        for name in dict.fromkeys([*stored, *worked_steps(conn, run, known)])
        if name not in names and has_work(conn, run, name, known)
    ]
    if missing:
        raise TaskChanged(run, missing)


def worked_steps(conn: Query, run: str, known: Sequence[str] = ()) -> list[str]:
    """The names of the steps whose rows show they did work, the ones tried first first.

    Work is what ``has_work`` counts. A spend row goes to the longest step name its key starts
    with, among ``known`` and the names the events and keys show, so a key is never read as a
    shorter step's.
    """

    head = run + ":"
    found = _named_by_rows(conn, run)
    names = {*known, *found}
    for step_key in _run_spend_keys(conn, run):
        if step_key.startswith(head):
            first = spend_owner(step_key[len(head) :], names)
            if _is_step_name(first):
                found[first] = None
    return list(found)


def step_names(conn: Query, run: str, known: Sequence[str] = ()) -> frozenset[str]:
    """``known`` and the step names the run's events and keys show: the names ``spend_owner``
    picks from."""

    return frozenset({*known, *_named_by_rows(conn, run)})


def _named_by_rows(conn: Query, run: str) -> dict[str, None]:
    """The steps the run's work events and keys name, the ones tried first first."""

    head = run + ":"
    found: dict[str, None] = {}
    for _seq, field, _id, value in _events(conn, run):
        if field in _WORK_EVENTS:
            for name in _named_steps(value):
                found[name] = None
    rows = conn.execute(
        f"SELECT key FROM idempotency WHERE {KEY_STARTS} ORDER BY key",
        prefix_range(head),
    ).fetchall()
    waits = _stored_waits(conn, run)
    for row in rows:
        key = str(row["key"])
        first = key[len(head) :].partition(":")[0]
        if first in ("wait", "signal"):
            waited = _wait_work(conn, run, key, waits)
            if waited:
                found[waited] = None
        elif _is_step_name(first):
            found[first] = None
    return found


def spend_owner(rest: str, names: AbstractSet[str]) -> str:
    """The step a spend key names, given the key after ``{run}:`` and the known step names.

    A step's rows are keyed ``{step}``, ``{step}:...`` or ``{step}#...``. The longest known name
    wins over the text before the first ``:`` or ``#``.
    """

    for cut in reversed([*(at for at, char in enumerate(rest) if char in ":#"), len(rest)]):
        if rest[:cut] in names:
            return rest[:cut]
    return re.split("[:#]", rest, maxsplit=1)[0]


def has_work(conn: Query, run: str, name: str, known: Sequence[str] = ()) -> bool:
    """True when the run's rows show that step ``name`` did work.

    Work is a checkpoint or a claim and its tail rows, a model reply, a spend row, an event
    (a try, a decision, a failed check) that names the step, or a wait or signal row that
    ``_wait_work`` gives to the step. ``known`` names other steps, whose spend rows
    ``spend_owner`` must not give to ``name``.
    """

    waits = _stored_waits(conn, run)
    return _has_rows(
        conn,
        run,
        name,
        step_names(conn, run, [*known, name]),
        counts=lambda key: _wait_work(conn, run, key, waits) == name,
    )


def _has_rows(
    conn: Query, run: str, name: str, names: AbstractSet[str], counts: Callable[[str], bool]
) -> bool:
    """True when the run stored a row for step ``name``, of the wait and signal rows only
    those whose key ``counts`` accepts. ``names`` are the known step names."""

    key = _key(run, name)
    if conn.execute("SELECT 1 FROM idempotency WHERE key = ?", (key,)).fetchone() is not None:
        return True
    for row in step_rows(conn, run, name):
        named = wait_name(run, row) is not None or signal_name(run, row) is not None
        if not named or counts(row):
            return True
    if _spend_keys(conn, run, name, names):
        return True
    return any(
        field in _WORK_EVENTS and name in _named_steps(value)
        for _seq, field, _id, value in _events(conn, run)
    )


def _stored_waits(conn: Query, run: str) -> frozenset[str]:
    """The ``Step(wait=True)`` names of the step list the run stored."""

    waits = (_row(conn, _key(run, "task")) or {}).get("waits")
    return frozenset(str(name) for name in waits) if isinstance(waits, list) else frozenset()


def _wait_work(conn: Query, run: str, key: str, waits: frozenset[str]) -> str | None:
    """The step a wait or signal row under ``key`` is work of, or None.

    A ``Step(wait=True)`` or approval row is its step's work. Any other wait row is a
    ``wait_for`` inside some step's code, and anyone may send a signal to any name, so either
    is work only of a wait step of the same name in ``waits``. A ``wait_for("x")`` inside
    another step never keeps a start from dropping a step ``x`` that never ran.
    """

    waited = wait_name(run, key)
    if waited is not None:
        saved = _row(conn, key)
        owner = _call_step(saved)
        if owner:
            # A tool step's own approval (``Tool(approval=)``) is work of that step.
            return owner
        return waited if _is_step_wait(saved) or waited in waits else None
    signalled = signal_name(run, key)
    return signalled if signalled is not None and signalled in waits else None


# The events that record work a step did. A retry's event lists steps that may never have run.
_WORK_EVENTS = frozenset({"step_attempt", "approval", "check_failed", "permission_denied"})


def _named_steps(value: Mapping[str, Any]) -> list[str]:
    """The step names an event's value records: its ``step`` and its ``steps``."""

    owner = _call_step(value)
    if owner:
        # The decision on a tool step's own approval names the call; the work is the step's.
        return [owner]
    steps = value.get("steps")
    found = [value.get("step"), *(steps if isinstance(steps, list) else ())]
    return [name for name in found if isinstance(name, str) and name]


def _call_step(saved: Mapping[str, Any] | None) -> str:
    """The step a tool approval row or event was asked for (``Tool(approval=)``), or ``""``."""

    call = saved.get("call") if saved is not None else None
    step = call.get("step") if isinstance(call, dict) else None
    return step if isinstance(step, str) else ""


def _is_step_name(first: str) -> bool:
    """True when ``first``, the text after ``{run}:`` in a key, names a step."""

    return bool(first) and first not in RESERVED_STEP_NAMES


def _is_step_wait(saved: Mapping[str, Any] | None) -> bool:
    """True for a ``Step(wait=True)`` or approval row: it carries ``on_timeout``."""

    return saved is not None and "on_timeout" in saved


def _row(conn: Query, key: str) -> dict[str, Any] | None:
    found = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
    return None if found is None else body(found["result"])


def _run_spend_keys(conn: Query, run: str) -> list[str]:
    rows = conn.execute("SELECT step_key FROM spend WHERE run_id = ?", (run,)).fetchall()
    return [str(row["step_key"] or "") for row in rows]


def _key(run: str, step: str) -> str:
    """The step's checkpoint key, the head of its other keys."""

    return f"{run}:{step}"


def _spend_keys(conn: Query, run: str, name: str, names: AbstractSet[str]) -> list[tuple[int, str]]:
    """``(id, step_key)`` of the spend rows charged to step ``name``.

    A client bills each call under ``{run}:{name}:live:{n}``, and a retry renames a charge to
    ``{run}:{name}#retried-{id}``. A row under the prefix that ``spend_owner`` gives to a longer
    name in ``names`` is that step's.
    """

    head = _key(run, name)
    rows = conn.execute(
        "SELECT id, step_key FROM spend WHERE run_id = ? AND (step_key = ? "
        "OR substr(step_key, 1, ?) = ? OR substr(step_key, 1, ?) = ?)",
        (run, head, len(head) + 1, head + ":", len(head) + 1, head + "#"),
    ).fetchall()
    return [
        (int(row["id"]), str(row["step_key"]))
        for row in rows
        if spend_owner(str(row["step_key"])[len(run) + 1 :], names) == name
    ]


def _events(conn: Query, run: str) -> list[tuple[int, str, str, dict[str, Any]]]:
    """``(seq, field, event_id, value)`` of each of the run's events whose value is an object."""

    rows = conn.execute(
        "SELECT seq, field, event_id, value FROM events WHERE entity = ? ORDER BY seq", (run,)
    ).fetchall()
    found = []
    for row in rows:
        value = body(row["value"])
        if value is not None:
            found.append((int(row["seq"]), str(row["field"]), str(row["event_id"]), value))
    return found
