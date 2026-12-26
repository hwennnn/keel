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
from collections.abc import Collection, Iterable, Mapping
from typing import Any, TypeVar

from keel._checks import as_utc
from keel.runtime.keys import attempts_key, charged_name, is_tool_call
from keel.spend.ledger import BILLED_TAIL, ESTIMATE_TAIL, HOLD_PROVIDER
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
    whose every try failed lists only its failures. A failed try that was charged (Keel's
    estimate for a call that may have been billed, or a bill the provider reported) carries
    that charge, and ``estimate_rows`` lists the ids of its estimate rows, which
    ``keel runs void-charge`` takes. A turn that settled at its estimate because the
    provider's token counts were not usable has ``usage_problem``, the reason. A tool call
    has as many tries as its
    count says, each failed one with its own error where the count kept it (an older count
    kept only the last, which those tries then carry). A call whose ``reconcile`` found the
    write already made has the outcome ``reconciled``. A call whose function ran again after
    an earlier call stopped inside it lists that call first, with the outcome ``unrecorded``,
    and its own try with the cause ``run_again``. What the step's spend rows settled is
    charged to its last try. A settled row of a tool call that stored no outcome (its worker
    died, or ``retry=True`` keeps no failure) is on a try with the cause and outcome
    ``unrecorded``.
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
            spent.setdefault(charged_name(key[len(head) :]), []).append(row)
    found: dict[str, list[dict[str, Any]]] = {}
    for tail, row in stored.items():
        if tail in marks or tail.endswith(_OTHER_ROWS) or row["status"] != "completed":
            continue
        body = _json(row["result"])
        at = str(row["lease_expires_at"] or "") or None
        charged = spent.get(tail, [])
        # A failed try's charge has a row of its own, apart from the turn's or the call's.
        failures = [item for item in charged if _failed_call_row(item)]
        cost = round(
            sum(float(item["cost_usd"] or 0.0) for item in charged if item not in failures), 8
        )
        if is_tool_call(tail) and tail.startswith("tool:"):
            if isinstance(body, dict) and "ok" in body:
                count = (
                    _json(stored[attempts_key(tail)]["result"])
                    if (attempts_key(tail) in stored)
                    else None
                )
                extra = sum(float(item["cost_usd"] or 0.0) for item in failures)
                found[tail] = _tool_tries(body, count, at, round(cost + extra, 8))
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
            if isinstance(body.get("usage_problem"), str):
                # The provider's token counts were not usable, so the estimate was charged.
                one["usage_problem"] = body["usage_problem"]
            failed = _failed_turn_tries(stored.get(tail + _TRIES))
            if failed:
                one["cause"] = "retry"
            # A failed try's charge with no try kept for it stays on the turn's total.
            one["charge_usd"] = round(cost + _charge_failed(failed, failures), 8)
            found[tail] = [*failed, one]
    # A turn every try of which failed stored no reply, only its failed tries.
    for tail, row in stored.items():
        base = tail.removesuffix(_TRIES)
        if base == tail or base in found or base in marks or not is_model_turn(base):
            continue
        failed = _failed_turn_tries(row)
        if failed:
            _charge_failed(failed, spent.get(base, []))
            found[base] = failed
    for tail, charged in spent.items():
        paid_out = [row for row in charged if float(row["cost_usd"] or 0.0)]
        if tail in found or not paid_out or not (tail.startswith("tool:") and is_tool_call(tail)):
            continue
        lost = {"at": str(paid_out[0]["at"]), "cause": "unrecorded", "outcome": "unrecorded"}
        total = round(sum(float(row["cost_usd"]) for row in paid_out), 8)
        found[tail] = [{**lost, "charge_usd": total}]
    return found


def call_tries(
    run_id: str, rows: Iterable[Row], paid: Iterable[Row]
) -> dict[str, list[dict[str, Any]]]:
    """The tries of each ``durable_tool`` call a step-list run's own code made outside the steps,
    between two starts: ``tool:{name}:{n}``. ``rows`` and ``paid`` are as in ``loop_tries``."""

    charged = [row for row in paid if outside_call(run_id, row["step_key"]) is not None]
    return {
        name: tries
        for name, tries in loop_tries(run_id, rows, charged).items()
        if name.startswith("tool:") and is_tool_call(name)
    }


_Paid = TypeVar("_Paid", bound=Mapping[str, Any] | Row)


def calls_beside(run_id: str, rows: Iterable[_Paid], tried: Collection[str]) -> list[_Paid]:
    """The settled charges of a wrapped loop in ``rows`` that no step in ``tried`` has on a try:
    the calls ``run_report`` lists as ``other_calls``, in the order they were charged.

    ``tried`` names the steps that have a try. A ``live_complete`` of the loop has no step key,
    and Keel's estimate for one that failed is under ``loose:{id}#est#billed``. The charge of a
    turn that a retry sent back is here too, until the turn has a try again. A hold, a call in
    flight, a charge that was given back or voided and a step's charge of $0 are not. ``rows``
    have ``step_key``, ``status``, ``provider``, ``cost_usd`` and ``at``.
    """

    head = f"{run_id}:"

    def of_a_step(row: _Paid) -> bool:
        key = str(row["step_key"] or "")
        if not key.startswith(head):
            return False
        return not row["cost_usd"] or charged_name(key[len(head) :]) in tried

    beside = [
        row
        for row in rows
        if row["status"] == "settled" and row["provider"] != HOLD_PROVIDER and not of_a_step(row)
    ]
    return sorted(beside, key=lambda row: str(row["at"]))


def outside_call(run_id: str, step_key: object) -> str | None:
    """The ``durable_tool`` call, ``tool:{name}:{n}``, a spend row under ``step_key`` paid for,
    or None for a row of a step or of anything else."""

    head = f"{run_id}:tool:"
    key = str(step_key or "")
    if not key.startswith(head):
        return None
    name = charged_name(key[len(run_id) + 1 :])
    return name if is_tool_call(name) else None


def own_charge(tried: Mapping[str, Any], calls: Mapping[int, float]) -> dict[str, Any]:
    """A step's try as stored, less the spend rows of ``calls``, ``{row id: dollars}``.

    The try stored for a step lists every settled row of no step since the try before it, so
    the rows of a ``durable_tool`` called between two starts are among them (``steps._Tries``).
    ``call_tries`` lists those under the call. The stored event is left as it is: every
    released Keel wrote it so, and reads it so.
    """

    kept = dict(tried)
    listed = [int(row_id) for row_id in tried.get("spend_rows") or ()]
    taken = [row_id for row_id in listed if row_id in calls]
    if taken:
        kept["spend_rows"] = [row_id for row_id in listed if row_id not in calls]
        less = sum(calls[row_id] for row_id in taken)
        kept["charge_usd"] = max(0.0, round(float(tried.get("charge_usd") or 0.0) - less, 8))
    return kept


def _failed_call_row(row: Row) -> bool:
    """True for the charge of a failed try: a key ending ``#billed`` (``#est#billed`` for
    Keel's estimate)."""

    return str(row["step_key"] or "").endswith(BILLED_TAIL)


def _charge_failed(tries: list[dict[str, Any]], rows: Iterable[Row]) -> float:
    """Put each failed try's charge in ``rows`` on the try it was made for.

    A row is written after its try failed and before the next one, so it is charged to the
    last of ``tries`` that failed at or before the row's time, the first when none did. An
    estimate row's id goes in that try's ``estimate_rows``. Returns the dollars no try took,
    which is all of them when ``tries`` is empty.
    """

    left = 0.0
    for row in rows:
        cost = float(row["cost_usd"] or 0.0)
        if not tries:
            left += cost
            continue
        at = as_utc(row["at"] if _has(row, "at") else None)
        before = [one for one in tries if at is not None and (as_utc(one.get("at")) or at) <= at]
        mine = before[-1] if before else tries[0]
        mine["charge_usd"] = round(float(mine.get("charge_usd") or 0.0) + cost, 8)
        if str(row["step_key"] or "").endswith(ESTIMATE_TAIL) and _has(row, "id"):
            mine.setdefault("estimate_rows", []).append(int(row["id"]))
    return left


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
            if isinstance(body.get("warning"), str):
                # What the stored form of the result lost.
                one["warning"] = body["warning"]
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
