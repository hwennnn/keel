"""A small harness for race tests: stop one worker at a chosen point while another takes over.

``pause_at`` wraps a method or function so the first matching caller stops inside it until the
test lets it go. ``before`` runs an action just before a call, and ``raise_at`` makes a call
raise instead, such as ``Killed`` for a worker whose process dies there. ``Worker`` runs a
callable on its own thread and keeps what it returned or raised.

    pause = pause_at(monkeypatch, SpendLedger, "settle", when=on_thread("A"))
    first = Worker(turn, name="A")
    pause.wait()            # A is inside settle
    ...                     # a second worker takes over
    pause.release()
    first.join()
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

# Every wait is a guard against a hang, never a timing the test relies on. Opening a store
# takes a while on Postgres, so it is generous.
WAIT = 30.0

Predicate = Callable[[], bool]


class Killed(BaseException):
    """Stands in for the worker's process dying: no ``except Exception`` handler catches it."""


def on_thread(name: str) -> Predicate:
    """True on the thread named ``name``."""

    return lambda: threading.current_thread().name == name


def off_main() -> Predicate:
    """True on any thread but the main one."""

    return lambda: threading.current_thread() is not threading.main_thread()


class Pause:
    """Where a paused caller stopped: ``inside`` is set once it got there, ``go`` lets it on."""

    def __init__(self) -> None:
        self.inside = threading.Event()
        self.go = threading.Event()

    def wait(self, timeout: float = WAIT) -> None:
        """Wait until a caller is inside the paused call."""

        assert self.inside.wait(timeout), "no caller reached the paused call"

    def release(self) -> None:
        self.go.set()


def pause_at(
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    *,
    when: Predicate | None = None,
    timeout: float = WAIT,
) -> Pause:
    """Stop the first call of ``owner.name`` for which ``when()`` holds until it is released.

    The call itself runs once released, so the paused worker carries on as if it had stalled.
    Later calls run straight through.
    """

    real = getattr(owner, name)
    pause = Pause()

    def paused(*args: Any, **kwargs: Any) -> Any:
        if not pause.inside.is_set() and (when is None or when()):
            pause.inside.set()
            assert pause.go.wait(timeout), f"{name} was never released"
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, paused)
    return pause


def before(
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    action: Callable[[], object],
    *,
    when: Predicate | None = None,
    once: bool = True,
) -> None:
    """Run ``action()`` just before a call of ``owner.name`` (the first matching one by default)."""

    real = getattr(owner, name)
    fired: list[bool] = []

    def hooked(*args: Any, **kwargs: Any) -> Any:
        if not (once and fired) and (when is None or when()):
            fired.append(True)
            action()
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, hooked)


def raise_at(
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    error: type[BaseException] | BaseException = Killed,
    *,
    when: Predicate | None = None,
) -> None:
    """Make each call of ``owner.name`` for which ``when()`` holds raise ``error`` instead."""

    real = getattr(owner, name)

    def raising(*args: Any, **kwargs: Any) -> Any:
        if when is None or when():
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, raising)


class Worker:
    """``target(*args)`` on its own thread, keeping what it returned or raised."""

    def __init__(self, target: Callable[..., Any], *args: Any, name: str | None = None) -> None:
        self.returned: Any = None
        self.raised: BaseException | None = None
        self.thread = threading.Thread(target=self._go, args=(target, args), name=name, daemon=True)
        self.thread.start()

    def _go(self, target: Callable[..., Any], args: tuple[Any, ...]) -> None:
        try:
            self.returned = target(*args)
        except BaseException as exc:
            self.raised = exc

    def join(self, timeout: float = WAIT) -> Worker:
        self.thread.join(timeout)
        assert not self.thread.is_alive(), "the worker did not finish"
        return self

    def result(self, timeout: float = WAIT) -> Any:
        """Join, then return what the target returned or raise what it raised."""

        self.join(timeout)
        if self.raised is not None:
            raise self.raised
        return self.returned


def until(ready: Predicate, seconds: float = WAIT, step: float = 0.01) -> bool:
    """Poll ``ready`` until it holds or ``seconds`` pass; return whether it held."""

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if ready():
            return True
        time.sleep(step)
    return False
