"""The idempotency key shapes one run writes, and the run id rule that keeps them apart.

A run id never contains ``:`` (``check_run_id``), so the text before a key's first ``:`` is
its run, and run ``r``'s rows are exactly the keys that start ``r:``:

- ``{run}:{step}``, a step checkpoint or a control mark such as ``{run}:done``;
- ``{run}:{step}:attempts``, ``{run}:{step}:denied`` and ``{run}:{step}:when``;
- ``{run}:wait:{name}:{n}`` and ``{run}:signal:{name}:{n}``;
- ``{run}:tool:{name}:{n}`` and its ``:attempts`` and ``:denied`` rows. ``n`` is the
  call's place in the run, or ``id-{call id}`` for a call given an id;
- ``{run}:{step}:tool:{name}:{n}``, with the same two rows, for a ``durable_tool`` that a
  ``run()`` tool step's function called.

``KEY_NAMESPACES`` and ``STEP_TAILS`` are reserved step names, so a step checkpoint never has
the shape of a wait, signal, tool, attempts, denial or ``when`` row.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from keel.errors import ToolResultError

KEY_NAMESPACES = frozenset({"wait", "signal", "tool"})
STEP_TAILS = frozenset({"attempts", "denied", "when"})

# Every {run}:<word> id the code builds (control marks, checkpoints, the run span). A
# step's key and span id are {run}:{step.name}, so a step may not use these names.
CONTROL_SUFFIXES = frozenset(
    {
        "wrap_cap",
        "cancel",
        "denied",
        "done",
        "drain",
        "draining",
        "failed",
        "open",
        "paused",
        "retry_from",
        "run",
        "spend_cap",
        "task",
        "wrapped_cap",
    }
)

# A control suffix would overwrite a mark of the same name; KEY_NAMESPACES and STEP_TAILS keep
# a step checkpoint from having a wait, signal, tool, attempts or denial key's shape.
RESERVED_STEP_NAMES = CONTROL_SUFFIXES | KEY_NAMESPACES | STEP_TAILS


# Keel's own rows start with this: tenant marks, queued jobs and the totals a prune keeps.
RESERVED_RUN_HEAD = "keel|"
# The tombstone ``keel runs prune`` keeps for a run id it removed: ``{"tenant", "pruned_at"}``.
PRUNED_HEAD = "keel|gone|"
# A run ``keel serve --queue`` has taken and not started yet: ``{task, run_id, input,
# enqueued_at}`` under ``keel|serve|{run}`` (``keel.runtime.queue``).
QUEUED_HEAD = "keel|serve|"


def pruned_key(run: str) -> str:
    return PRUNED_HEAD + run


def check_run_id(run_id: object) -> str:
    """Return ``run_id`` stripped; raise ``ValueError`` when it is empty, not text, has ``:``
    or starts with ``keel|``.

    The one rule for a run id: Python, the CLI and every HTTP route take the same ids, so a
    run the dashboard lists always opens. A new run has one rule more (``refuse_dots``).
    """

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("a run id is required")
    run = run_id.strip()
    if run.startswith(RESERVED_RUN_HEAD):
        raise ValueError(
            f"run id {run!r} must not start with {RESERVED_RUN_HEAD!r}. Keel keeps its own "
            "rows under that head."
        )
    if ":" in run:
        raise ValueError(
            f"run id {run!r} must not contain ':'. Each stored row is keyed {{run}}:{{step}}, so "
            "a ':' in the run id would make one run's rows read as another's."
        )
    return run


# In a URL these name the page above, so no browser or HTTP client can ask for such a run.
DOT_IDS = (".", "..")


def refuse_dots(run: str) -> None:
    """Raise ``ValueError`` for a run named ``.`` or ``..``: the rule for a run that is new.

    A run an earlier version stored under such a name is still read and acted on from Python
    and the command line, so ``check_run_id`` takes it.
    """

    if run in DOT_IDS:
        raise ValueError(
            f"run id {run!r} must not be '.' or '..'. In a URL those name the page above, so "
            "the run could not be opened."
        )


def check_name(name: object, what: str = "a wait name") -> str:
    """Return ``name`` stripped; raise ``ValueError`` when it is empty or holds a control
    character. A store may not hold one (Postgres refuses a NUL), and a delivery that can
    never be stored must be refused where it enters, not retried."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{what} must be non-empty text")
    text = name.strip()
    if any(ord(ch) < 32 or 127 <= ord(ch) < 160 for ch in text):
        raise ValueError(f"{what} {text!r} must not contain control characters")
    return text


def approval_label(approval: str, tool: str, index: int | str) -> str:
    """The name of one tool call's approval (``durable_tool(approval=)``).

    ``{approval}.{tool}.{call id}`` for a call keyed by an id, else ``{approval}.{tool}.{n}``
    for the tool's n-th call in the run. An id that is all digits is written ``id-{call id}``,
    so it is never read as a place. The tool's name is in both, so two tools that share
    an approval name and a call id never share a decision. ``approve`` and ``deny`` take this
    name, or the bare ``approval`` with the id of the call's request (``pending_approvals``).
    """

    if isinstance(index, str):
        call_id = index.removeprefix("id-")
        if index != call_id and call_id.isascii() and call_id.isdigit():
            # An id that is all digits would read as a place: ``review.pay.0`` is the tool's
            # first call with no id. The call with the id ``0`` keeps its ``id-``, so the two
            # never share one decision.
            return f"{approval}.{tool}.{index}"
        return f"{approval}.{tool}.{call_id}"
    return f"{approval}.{tool}.{index}"


def step_approval_label(approval: str, tool: str, step: str) -> str:
    """The name of a ``run()`` tool step's own approval (``Tool(approval=)``):
    ``{approval}.{tool}.{step}``, with the step's name as it is written, so the steps ``id-a``
    and ``a`` never share one decision."""

    return f"{approval}.{tool}.{step}"


def wait_key(run: str, name: str, index: int) -> str:
    return f"{run}:wait:{name}:{index}"


def signal_key(run: str, name: str, index: int | str) -> str:
    return f"{run}:signal:{name}:{index}"


def tool_key(run: str, name: str, index: int | str) -> str:
    """``index`` is the call's place in the run, or ``id-{call id}`` (``call_id_part``)."""

    return f"{run}:tool:{name}:{index}"


_CALL_ID = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")


def call_id_part(call_id: object) -> str:
    """The last part of the key of a ``durable_tool`` call that has a call id: ``id-{id}``.

    The id is 1 to 128 characters of ``A-Za-z0-9._-``, so the key stays header safe and no
    key of another kind can be read as this one.
    """

    if not isinstance(call_id, str) or _CALL_ID.match(call_id) is None:
        raise ValueError(
            f"a durable_tool call id must be 1 to 128 characters of A-Za-z0-9._-, not "
            f"{call_id!r}. Hash an id of another shape before returning it from call_id=."
        )
    return f"id-{call_id}"


def nested_tool_key(parent: str, name: str, index: int | str) -> str:
    """The key of a ``durable_tool`` call made inside the step whose checkpoint key is
    ``parent``: the step's rows all start with its key, so a retry of the step takes these
    along."""

    return f"{parent}:tool:{name}:{index}"


# ``tool:{name}:{n}``, or ``{step}:tool:{name}:{n}`` under a ``run()`` step (a step name has
# no ``:``, and ``tool`` is not a step name).
# The last part is the call's index, or ``id-{call id}`` for a call that was given an id.
_TOOL_CALL = re.compile(r"(?:[^:]+:)?tool:.+:(?:\d+|id-[A-Za-z0-9._-]+)\Z", re.DOTALL)


def is_tool_call(tail: str) -> bool:
    """True when ``tail``, a key after its ``{run}:``, names one ``durable_tool`` call."""

    return not tail.startswith(("wait:", "signal:")) and _TOOL_CALL.match(tail) is not None


def charged_name(tail: str) -> str:
    """The step or call a spend row paid for, given its key after ``{run}:``.

    A charge's own tail (``#billed``, ``#est#billed``, ``#late``, ``#retried-{id}``) follows the
    last ``:``. A ``#`` before it is part of a tool's name.
    """

    head, colon, last = tail.rpartition(":")
    return head + colon + last.partition("#")[0]


def attempts_key(key: str) -> str:
    return f"{key}:attempts"


def denial_key(run: str, step: str) -> str:
    return f"{run}:{step}:denied"


def when_key(run: str, step: str) -> str:
    """The row that stores what ``Step(when=...)`` answered for ``step``."""

    return f"{run}:{step}:when"


def wait_name(run: str, key: str) -> str | None:
    """The wait's name when ``key`` is ``{run}:wait:{name}:{n}``, else None."""

    return _named(run + ":wait:", key)


def signal_name(run: str, key: str) -> str | None:
    """The signal's name when ``key`` is ``{run}:signal:{name}:{n}``, else None."""

    return _named(run + ":signal:", key)


# ``raw`` is a column value as the driver decoded it, so ``Any``.
def body(raw: Any) -> dict[str, Any] | None:
    """A stored JSON object, or None when ``raw`` is empty, not JSON, or not an object."""

    if not raw:
        return None
    try:
        loaded = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def packed(
    value: object, encode: Callable[[Any], Any] | None, not_json: str
) -> tuple[Any, str | None]:
    """``value`` as it is stored, through ``encode`` when given, and what that lost
    (``json_form``). Raises ``ToolResultError`` with ``not_json`` for a value ``json`` cannot
    write."""

    formed = value if encode is None else encode(value)
    try:
        return json_form(formed)
    except TypeError as exc:
        raise ToolResultError(not_json) from exc


def json_form(value: object) -> tuple[Any, str | None]:
    """``value`` as a read of the store gives it back, and in words what is lost by that.

    A tuple is a list and a dict key is text. The start that made the value gets this form
    too, so it goes on with what every later start reads. Of two keys that are one in JSON,
    such as ``1`` and ``"1"``, the last value stays, as in any read of the stored text: the
    words then name the key, and are None when nothing is lost. The caller decides whether that
    is an error: a call that ran must still be stored. Raises a ``TypeError`` for a value
    ``json`` cannot write.
    """

    lost: dict[str, None] = {}

    def whole(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        found = dict(pairs)
        if len(found) != len(pairs):
            seen: set[str] = set()
            for name, _value in pairs:
                if name in seen:
                    lost[name] = None
                seen.add(name)
        return found

    formed = json.loads(json.dumps(value), object_pairs_hook=whole)
    return formed, _lost_words(list(lost)) if lost else None


def _lost_words(names: list[str]) -> str:
    shown = ", ".join(repr(name[:60]) for name in names[:3])
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return (
        f"a dict has two keys that are both {shown}{more} in JSON, where every key is text, so "
        "only the last value stays. Give each value a key of its own."
    )


def _named(head: str, key: str) -> str | None:
    if not key.startswith(head):
        return None
    # A BYO wait or signal name may itself hold ':', so the index is after the last one.
    name, _, index = key[len(head) :].rpartition(":")
    return name if name and index.isdigit() else None
