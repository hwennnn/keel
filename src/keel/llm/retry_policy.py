"""The retry settings and the clock behind them, apart from ``keel.llm.retry``.

``keel.wrap`` names ``RetryPolicy`` in its signature, and ``keel.llm.retry`` imports the HTTP
stack that ``import keel`` leaves out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class Clock(Protocol):
    """Monotonic seconds. ``sleep`` advances the same clock."""

    def time(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


@dataclass(frozen=True)
class RetryPolicy:
    """How many times to try, and how long the waits may last.

    ``max_attempts`` counts the first call. The wait doubles from ``base_delay``, never
    undercuts a numeric ``Retry-After``, and a wait that would pass ``total_seconds`` is not
    taken.
    """

    max_attempts: int = 3
    base_delay: float = 0.5
    total_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay < 0:
            raise ValueError("base_delay must be at least 0")
        if self.total_seconds < 0:
            raise ValueError("total_seconds must be at least 0")
