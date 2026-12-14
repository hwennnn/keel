"""Give Temporal's dev server time to come up under a full test run.

``WorkflowEnvironment.start_local`` waits 5 seconds by default. On a
loaded machine that is not enough, and the suite then fails before any
assertion. This waits longer and tries again only when the error is
that startup wait. Any other error is raised immediately.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any

STARTUP_TIMEOUT = timedelta(seconds=60)
ATTEMPTS = 3


def is_startup_timeout(exc: BaseException) -> bool:
    """True only for the dev server's own startup failure.

    The CLI says the server failed to start, or did not start, often
    within a few seconds. A later activity timeout or a database
    ``timed out`` is a different failure and is not retried.
    """

    text = str(exc).lower()
    return "failed to start" in text or "did not start" in text


async def start_local_with_retry(start, **kwargs: Any):
    """Call ``start`` with a longer startup wait, and retry a startup timeout."""

    if kwargs.get("dev_server_startup_timeout") is None:
        kwargs["dev_server_startup_timeout"] = STARTUP_TIMEOUT
    last: BaseException | None = None
    for attempt in range(ATTEMPTS):
        try:
            return await start(**kwargs)
        except Exception as exc:
            last = exc
            if not is_startup_timeout(exc) or attempt == ATTEMPTS - 1:
                raise
            await asyncio.sleep(0.2 * (attempt + 1))
    raise last if last is not None else RuntimeError("dev server did not start")
