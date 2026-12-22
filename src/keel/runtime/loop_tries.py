"""The tries of a wrapped loop's steps, read from what the loop stored.

A ``run()`` step appends one ``step_attempt`` event per try. A wrapped loop (``wrap_messages``,
``wrap_openai``, ``wrap``) and an agent SDK adapter store no such event: each model turn is a
checkpoint and a spend row, and each ``durable_tool`` call is a result row and a count of its
tries. ``loop_tries`` turns those rows into the list a step's ``attempts`` holds, so the
report, ``keel traces`` and the dashboard show a wrapped run with the fields a step list has.
Nothing here writes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

from keel.runtime.keys import attempts_key, is_tool_call
from keel.store.types import Row

# A turn ``wrap_openai`` stored: ``chat:{n}``, or ``responses:{the reply it continues}``. A
# turn stored beside the first at its position ends ``~{start of its request hash}``.
_OPENAI_TURN = re.compile(r"(?:chat:\d+(?:~[0-9a-f]+)?|responses:[^:]+)\Z")
# A row's key tail that is some other record of a step, not its result.
_OTHER_ROWS = (":attempts", ":denied", ":when", ":tries")


def is_model_turn(tail: str) -> bool:
    """True when ``tail``, a key after its ``{run}:``, has the shape of a wrapped model turn.

    A ``wrap_messages`` turn and an adapter's ``turn-{n}`` have no ``:``; the caller leaves
    out the run's control marks, which have none either.
    """

    return ":" not in tail or _OPENAI_TURN.match(tail) is not None


def loop_tries(
    run_id: str,
    rows: Iterable[Row],
    paid: Iterable[Row],
    *,
    marks: frozenset[str] | set[str] = frozenset(),
) -> dict[str, list[dict[str, Any]]]:
    """Every try of each wrapped model turn and ``durable_tool`` call of ``run_id``.

    ``rows`` are the run's stored rows (``key``, ``status``, ``result``, ``lease_expires_at``)
    and ``paid`` its settled spend rows (``step_key``, ``cost_usd``, ``at`` and, where the
    caller read it, ``model``). ``marks`` names the control rows, which are no step.

    A try is ``{at, cause, outcome, charge_usd}`` as a ``run()`` step's is, with ``model`` for
    a model turn and ``error`` and ``message`` for a failed try. The try that stored the
    outcome has ``started_at`` when the store kept when it began. A model turn lists each
    failed try the wrap kept (``{turn}:tries``), then the call that stored its reply; a turn
    whose every try failed lists only its failures. A tool call has as many tries as its
    count says, each failed one with its own error where the count kept it (an older count
    kept only the last, which those tries then carry). A call whose ``reconcile`` found the
    write already made has the outcome ``reconciled``. A call whose function ran again after
    an earlier call stopped inside it lists that call first, with the outcome ``unrecorded``,
    and its own try with the cause ``run_again``. What the step's spend rows settled is
    charged to its last try.
    """

    head = run_id + ":"
    stored: dict[str, Row] = {}
    for row in rows:
        key = str(row["key"])
        if key.startswith(head):
            stored[key[len(head) :]] = row
    spent: dict[str, list[Row]] = {}
    for row in paid:
        key = str(row["step_key"] or "")
        if key.startswith(head):
            spent.setdefault(key[len(head) :].partition("#")[0], []).append(row)
    found: dict[str, list[dict[str, Any]]] = {}
    for tail, row in stored.items():
        if tail in marks or tail.endswith(_OTHER_ROWS) or row["status"] != "completed":
            continue
        body = _json(row["result"])
        at = str(row["lease_expires_at"] or "") or None
        charged = spent.get(tail, [])
        cost = round(sum(float(item["cost_usd"] or 0.0) for item in charged), 8)
        if is_tool_call(tail) and tail.startswith("tool:"):
            if isinstance(body, dict) and "ok" in body:
                count = (
                    _json(stored[attempts_key(tail)]["result"])
                    if (attempts_key(tail) in stored)
                    else None
                )
                found[tail] = _tool_tries(body, count, at, cost)
        elif is_model_turn(tail) and isinstance(body, dict) and "tool_calls" in body:
            one: dict[str, Any] = {
                "at": at,
                "cause": "first",
                "outcome": "done",
                "charge_usd": cost,
            }
            named = [str(item["model"]) for item in charged if _has(item, "model")]
            if named:
                one["model"] = named[-1]
            if isinstance(body.get("started_at"), str):
                # When the call that stored the reply began (newer stores only).
                one["started_at"] = body["started_at"]
            failed = _failed_turn_tries(stored.get(tail + _TRIES))
            if failed:
                one["cause"] = "retry"
            found[tail] = [*failed, one]
    # A turn every try of which failed stored no reply, only its failed tries.
    for tail, row in stored.items():
        base = tail.removesuffix(_TRIES)
        if base == tail or base in found or base in marks or not is_model_turn(base):
            continue
        failed = _failed_turn_tries(row)
        if failed:
            found[base] = failed
    return found


_TRIES = ":tries"


def _failed_turn_tries(row: Row | None) -> list[dict[str, Any]]:
    """The failed tries a wrapped model turn kept (``note_failed_try``), oldest first."""

    if row is None:
        return []
    body = _json(row["result"])
    kept = body.get("tries") if isinstance(body, dict) else None
    tries: list[dict[str, Any]] = []
    for one in kept if isinstance(kept, list) else ():
        if not isinstance(one, dict):
            continue
        tries.append(
            {
                "at": str(one.get("at") or "") or None,
                "cause": "first" if not tries else "retry",
                "outcome": "error",
                "charge_usd": 0.0,
                "error": str(one.get("error") or "Exception"),
                "message": str(one.get("message") or ""),
            }
        )
    return tries


def _tool_tries(
    body: Mapping[str, Any], count: object, at: str | None, cost: float
) -> list[dict[str, Any]]:
    record = count if isinstance(count, dict) else {}
    total = max(1, _int(body.get("attempts")) or _int(record.get("attempts")) or 1)
    ok = body.get("ok") is True
    # The last failure: the result row's when the call failed, else the count's.
    source = body if not ok else record
    failure = {
        "error": str(source.get("error_type") or "Exception"),
        "message": str(source.get("error_message") or ""),
    }
    own = _own_errors(record.get("tries"))
    tries: list[dict[str, Any]] = []
    # An earlier call stopped inside the step and stored nothing, and the function ran again
    # (no ``reconcile`` found the first call's write): that call is a try with no outcome.
    again = ok and body.get("ran_again") is True
    if again:
        tries.append({"at": None, "cause": "first", "outcome": "unrecorded", "charge_usd": 0.0})
    for number in range(1, total + 1):
        last = number == total
        one: dict[str, Any] = {
            "at": at,
            "cause": ("run_again" if again else "first") if number == 1 else "retry",
            "outcome": "error",
            "charge_usd": cost if last else 0.0,
        }
        if last and isinstance(body.get("started_at"), str):
            # When the try that stored the outcome began (newer stores only).
            one["started_at"] = body["started_at"]
        if last and ok:
            one["outcome"] = "reconciled" if body.get("reconciled") else "done"
        elif last and not ok:
            one.update(failure)
        else:
            # A try's own error when it was kept; a count from an older build has only the last.
            one.update(own.get(number, failure))
        tries.append(one)
    return tries


def _own_errors(raw: object) -> dict[int, dict[str, str]]:
    """Each failed try's own ``{error, message}``, by try number, from a count's ``tries``."""

    found: dict[int, dict[str, str]] = {}
    for one in raw if isinstance(raw, list) else ():
        if isinstance(one, dict) and _int(one.get("try")):
            found[_int(one.get("try"))] = {
                "error": str(one.get("error") or "Exception"),
                "message": str(one.get("message") or ""),
            }
    return found


def _has(row: Row, name: str) -> bool:
    try:
        return bool(row[name])
    except (KeyError, IndexError):
        return False


def _int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _json(raw: object) -> object:
    if raw is None or raw == "":
        return None
    try:
        return json.loads(str(raw))
    except ValueError:
        return None
