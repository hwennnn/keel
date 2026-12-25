"""Helpers for testing a workflow built on Keel. Public: import them from ``keel.testing``.

The scripted models (``FakeLLM``, ``FakeMessages``, ``FakeOpenAI``, ``ScriptedTurn``,
``ToolCall``, ``ScriptExhausted``) import from here as well as from ``keel``.

``fake_clock`` gives a test a clock it moves by hand, so a wait of three days is tested in
milliseconds::

    from keel import App, Step
    from keel.testing import fake_clock

    app = App(
        name="access",
        goal="Grant access",
        steps=(Step("manager_ok", approval=True, timeout=3 * 86400), Step("grant")),
        model=lambda step: "done",
        store="test.sqlite",
    )

    with fake_clock() as clock:
        assert app.run("r-1").status == "waiting"
        clock.advance(days=3)
        assert app.run("r-1").status == "failed"  # nobody answered in time

Everything in Keel that reads the time follows the clock while the block is open: wait and
approval deadlines, ``timeout`` and ``until``, leases, ``run_status(...).ready``, ``tick`` and
``due_waits``, and the timestamps in the run report.

The clock is replaced for the whole process, not for one thread or task, because Keel's own
worker threads must see it too. So do not run two tests that move the clock at the same time
in one process. A subprocess keeps the wall clock unless it opens ``fake_clock`` itself.
Code that is not Keel's, such as your tool reading ``datetime.now()``, is not affected.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from time import monotonic

from keel._clock import override_clock
from keel.errors import ScriptExhausted
from keel.llm.fake import FakeLLM, FakeMessages, FakeOpenAI, ScriptedTurn
from keel.llm.types import ToolCall

# The scripted models are exported from ``keel`` itself; they are here too, so a test's
# helpers all import from one module.
__all__ = [
    "FakeClock",
    "FakeLLM",
    "FakeMessages",
    "FakeOpenAI",
    "ScriptExhausted",
    "ScriptedTurn",
    "ToolCall",
    "fake_clock",
]


class FakeClock:
    """The clock inside a ``fake_clock`` block: read it with ``now``, move it with ``advance``.

    It keeps ticking at the speed of the wall clock from where it was last set, so two things
    Keel records a moment apart stay in order, also when the machine's own clock is set back.
    ``advance`` and ``move_to`` jump it at once.
    """

    def __init__(self, start: datetime | None = None) -> None:
        self._set(datetime.now(UTC))
        if start is not None:
            self.move_to(start)

    def now(self) -> datetime:
        """The clock's time, as an aware ``datetime`` in UTC."""

        return self._start + timedelta(seconds=monotonic() - self._since)

    def _set(self, start: datetime) -> None:
        self._start, self._since = start, monotonic()

    def advance(
        self,
        seconds: float = 0.0,
        *,
        minutes: float = 0.0,
        hours: float = 0.0,
        days: float = 0.0,
    ) -> datetime:
        """Move the clock forward by the sum of the arguments and return the new time.

        ``clock.advance(90)`` is ninety seconds, ``clock.advance(days=3)`` three days. The
        clock does not go backwards: a negative total raises ``ValueError``.
        """

        step = timedelta(seconds=seconds, minutes=minutes, hours=hours, days=days)
        if step < timedelta(0):
            raise ValueError(
                f"advance moves the clock forward, and {step} is negative. Open a new "
                "fake_clock(start=...) to test an earlier time."
            )
        self._start += step
        return self.now()

    def move_to(self, moment: datetime) -> datetime:
        """Set the clock to ``moment``, an aware ``datetime``, and return the new time.

        It may be earlier than now only before anything was recorded: Keel assumes time does
        not run backwards within a run. A ``datetime`` with no timezone raises ``ValueError``.
        """

        if not isinstance(moment, datetime):
            raise TypeError(f"the clock is set to a datetime, not {moment!r}")
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError(
                f"{moment.isoformat()} has no timezone, so it does not name one moment. "
                "Pass an aware datetime, such as datetime(2027, 3, 1, 9, tzinfo=timezone.utc)."
            )
        self._set(moment.astimezone(UTC))
        return self.now()


@contextmanager
def fake_clock(start: datetime | None = None) -> Iterator[FakeClock]:
    """Replace the clock Keel reads with one the test moves, until the block ends.

    ``start`` is the time the clock begins at, an aware ``datetime``; without it the clock
    begins at the wall clock's time. The block yields the ``FakeClock``. When the block ends,
    also by an error, the clock Keel read before is back, so blocks may be nested.

    The replacement is process-wide. See the module docstring for what follows the clock.
    """

    clock = FakeClock(start)
    with override_clock(clock.now):
        yield clock
