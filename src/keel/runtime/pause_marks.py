"""The pause marks ``keel.ops.pause`` writes and the readers of status and runs read."""

from __future__ import annotations

from typing import Any, TypedDict

from keel.runtime.keys import RESERVED_RUN_HEAD

PAUSED = "paused"
TENANT_PAUSE_HEAD = f"{RESERVED_RUN_HEAD}pause|"


class Pause(TypedDict):
    """A stored pause: who asked, when, and the note; ``tenant`` for a tenant pause."""

    by: str
    at: str
    note: str | None
    tenant: str


def run_pause_key(run: str) -> str:
    return f"{run}:paused"


def tenant_pause_key(tenant: str) -> str:
    return f"{TENANT_PAUSE_HEAD}{tenant}"


def as_pause(mark: object) -> Pause | None:
    """The mark as a ``Pause``, or None for anything that is not a pause mark."""

    if not isinstance(mark, dict) or mark.get("kind") != PAUSED:
        return None
    return _pause(mark)


def pause_words(pause: Pause) -> str:
    """``paused by NAME`` or ``tenant T paused by NAME``, with the note."""

    who = f"tenant {pause['tenant']} paused" if pause["tenant"] else "paused"
    note = f": {pause['note']}" if pause.get("note") else ""
    return f"{who} by {pause['by']}{note}"


def _pause(mark: dict[str, Any]) -> Pause:
    return {
        "by": str(mark.get("by") or ""),
        "at": str(mark.get("at") or ""),
        "note": mark.get("note") if isinstance(mark.get("note"), str) else None,
        "tenant": str(mark.get("tenant") or ""),
    }
