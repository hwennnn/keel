"""A spend cap's refusal that is stored as the outcome of a tool call: what to say about it.

Keel stores nothing for a tool that the run's own cap stopped. Keel 0.4.2 and earlier did, and a
refusal from another run or store is still stored. The tool is not called again, so the run
stays stopped whatever its cap is now. Every view of the run says so in the same words.
"""

import json
from typing import Any

from keel.runtime.control import FailedView, Reader, stopped_by_cap
from keel.store.dialect import KEY_STARTS, prefix_range
from keel.store.idempotency import completed_result

_STORED = "This refusal is stored as the outcome of "
_TO_GO_ON = "Start a new run id"


def stored_words(reader: Reader, run_id: str, key: str, saved: dict[str, Any]) -> str:
    """What to do about the refusal ``saved``, stored as the outcome of the tool at ``key``.

    It is from Keel 0.4.2 or earlier, from another run or store, or the user's own. None of them
    says that the function can run again without repeating what it did.
    """

    tail = key.removeprefix(f"{run_id}:")
    step, also, them = tail, "", "the tool"
    if not tail.startswith("tool:"):
        step = tail.split(":", 1)[0]  # A retry of the ``run()`` step runs its tools again too.
    elif same := _same_refusals(reader, run_id, key, saved):
        also, them = f", only={json.dumps(same)}", "each of these tools"
    return (
        f"{_STORED}{tail}, so a higher cap does not change it. "
        "Keel 0.4.2 or earlier stored it, or it came from another run, another store or your own "
        "code. The tool is not called again, because it may have acted before the refusal. "
        f'{_TO_GO_ON}, or call retry_from(store, run_id, "{step}"{also}, by=...) if it is safe '
        f"to call {them} again."
    )


def with_stored(reader: Reader, run_id: str, failed: FailedView | None) -> FailedView | None:
    """``failed``, with ``stored_words`` in its message when a tool stored that refusal.

    A start by this version writes the words on the run's mark itself. The mark of a run that
    no start has met since Keel 0.4.2 has only the refusal.
    """

    if failed is None or not stopped_by_cap(failed) or _STORED in failed["message"]:
        return failed
    head = f"{run_id}:{failed['step']}:tool:" if failed["step"] else f"{run_id}:tool:"
    found = [
        (key, saved)
        for key, saved in _failures(reader, head, "BudgetExceeded")
        if saved.get("error_message") and failed["message"].startswith(str(saved["error_message"]))
    ]
    if not found:
        return failed
    # The outermost tool started first, and is the one the next start meets.
    key, saved = min(found, key=lambda one: str(one[1].get("started_at")))
    said = stored_words(reader, run_id, key, saved)
    return {**failed, "message": f"{failed['message'].rstrip('.')}. {said}"}


def to_go_on(message: str) -> str:
    """How a run a cap stopped goes on when the refusal is stored, from its failure's
    ``message``; ``""`` when it is not stored, and a higher cap helps."""

    if _STORED not in message:
        return ""
    # A long message is cut, so the rest can be missing.
    _why, _found, rest = message.partition(_TO_GO_ON)
    return _TO_GO_ON[0].lower() + _TO_GO_ON[1:] + (rest or ".")


def _failures(reader: Reader, head: str, error: str) -> list[tuple[str, dict[str, Any]]]:
    rows = reader.fetchall(
        f"SELECT key, status, result FROM idempotency WHERE {KEY_STARTS} AND result LIKE ? "
        "ORDER BY key",
        (*prefix_range(head), f'%"{error}"%'),
    )
    found = [(str(row["key"]), completed_result(row)) for row in rows]
    return [
        (key, saved)
        for key, saved in found
        if isinstance(saved, dict) and saved.get("ok") is False and saved.get("error_type") == error
    ]


def _same_refusals(reader: Reader, run_id: str, key: str, saved: dict[str, Any]) -> list[str]:
    """The tool calls that stored the same refusal as ``key`` did and started after it.

    A refusal that passed through several tools was stored for each, and ``key`` run again meets
    the next one. A call beside ``key`` can look the same, so a person has to name them.
    """

    head = f"{run_id}:"
    return [
        other.removeprefix(head)
        for other, found in _failures(reader, f"{head}tool:", str(saved.get("error_type")))
        if other != key
        and found.get("error_message") == saved.get("error_message")
        and str(found.get("started_at")) >= str(saved.get("started_at"))
    ]
