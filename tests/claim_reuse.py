"""Helpers for the recycled-id fence test.

This file is not named test_*.py, so pytest does not rewrite it. A
rewritten coroutine changes allocation enough that the freed task id
is not handed back to the next task.
"""

from __future__ import annotations

import asyncio
import contextvars

from keel import _scope as claim_scope
from keel.runtime.control import _FENCE_STAMP, bind_fence, fence_for

STATE: dict[str, object] = {}


async def reuse_victim() -> None:
    bind_fence("owner-old", 1, str(STATE["run"]))
    STATE["ctx"] = contextvars.copy_context()
    STATE["task_id"] = id(asyncio.current_task())


async def reuse_probe() -> None:
    """Run the dead task's context while the stamp key is that task's id.

    The new task is not allocated at that address. The stamp path is
    told the recycled id anyway. An ``id()`` stamp would then see the
    dead fence. The owner object does not.
    """

    dead = STATE.get("task_id")
    STATE["probe_id"] = id(asyncio.current_task())
    STATE["recycled_id"] = dead
    stored = STATE["ctx"].get(_FENCE_STAMP)
    # An id()-based stamp stored that integer. Inject the same object.
    # An owner-object stamp stored a sentinel, so the injected id must not match it.
    claim_scope._FORCED_STAMP_KEY = stored if isinstance(stored, int) else dead

    def inside() -> None:
        STATE["saw"] = fence_for(str(STATE["run"]))

    try:
        STATE["ctx"].run(inside)
    finally:
        claim_scope._FORCED_STAMP_KEY = None
