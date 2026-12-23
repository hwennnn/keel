"""Bridges between sync code and an event loop: run a coroutine from sync code, or await a
blocking store call without stalling the loop."""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import contextvars
import functools
import inspect
import os
import threading
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

from keel.errors import AsyncFunctionError

T = TypeVar("T")

# Store calls an async durable_tool makes around its body. They are short unless a lock is
# busy, so a few threads serve many tools.
_OFF_LOOP_THREADS = 8
_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()
# Takes the calls the pool refuses once the interpreter is exiting, on as many threads at most.
_EXIT_THREADS = 8
_exit_pool: _ExitPool | None = None
# Whether _forget_pool is registered to run after a fork. It is, with the first pool, so that
# importing Keel registers nothing.
_fork_hook = False


def _forget_pool() -> None:
    # A forked child has the parent's pool but none of its threads: work sent to it would wait
    # for good. The child starts a pool of its own on its first call.
    global _pool, _pool_lock, _exit_pool
    _pool = None
    _pool_lock = threading.Lock()
    _exit_pool = None


# The event loop ``async_run`` was awaited on, for the thread that runs the run's steps.
caller_loop: contextvars.ContextVar[asyncio.AbstractEventLoop | None] = contextvars.ContextVar(
    "keel_caller_loop", default=None
)


def is_async(fn: object) -> bool:
    """True for an ``async def`` function, a partial of one, or an object whose ``__call__``
    is one."""

    if inspect.iscoroutinefunction(fn):
        return True
    call = getattr(fn, "__call__", None)  # noqa: B004
    return call is not None and inspect.iscoroutinefunction(call)


def awaited(value: Any, what: str) -> Any:
    """``value``, a step function's result, awaited when it is awaitable.

    Called on the thread that runs a step list. Under ``async_run`` the awaitable is awaited
    on the caller's event loop, which is free while this thread works, and its own context
    is this thread's (the live step, the tenant). Under ``run()`` nothing can await it:
    ``AsyncFunctionError``, and a coroutine is closed so Python does not warn about it.
    ``what`` names the function for that error.
    """

    if not inspect.isawaitable(value):
        return value
    loop = caller_loop.get()
    if loop is None or not loop.is_running():
        if inspect.iscoroutine(value):
            value.close()
        raise AsyncFunctionError(not_awaited(what))

    async def wait() -> Any:
        return await value

    context = contextvars.copy_context()
    done: concurrent.futures.Future[Any] = concurrent.futures.Future()

    def start() -> None:
        try:
            task = loop.create_task(wait(), context=context)
        except BaseException as exc:
            done.set_exception(exc)
            return
        task.add_done_callback(_hand_over(done))

    loop.call_soon_threadsafe(start)
    return done.result()


def _hand_over(done: concurrent.futures.Future[Any]) -> Callable[[asyncio.Task[Any]], None]:
    def finished(task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            done.set_exception(asyncio.CancelledError())
        elif (error := task.exception()) is not None:
            done.set_exception(error)
        else:
            done.set_result(task.result())

    return finished


def not_awaited(what: str) -> str:
    """The one line ``AsyncFunctionError`` says for ``what``."""

    return (
        f"{what} is async, and run() calls a step's function without awaiting it, so nothing "
        "would run. Make it a plain def, or start the run with await async_run(...) or "
        "await app.async_run(...), which await it."
    )


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Return ``asyncio.run(coro)``, on a worker thread when this thread already runs a loop.

    The thread runs in a copy of this context, so the run's context variables (the tenant cap,
    the live step) still hold there. The caller blocks until it finishes.
    """

    try:
        asyncio.get_running_loop()
        running = True
    except RuntimeError:
        running = False
    # Run after the handler, so an error from ``coro`` does not carry "no running event loop"
    # as its context, which Python prints first.
    if not running:
        return asyncio.run(coro)
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["value"] = asyncio.run(coro)
        except BaseException as exc:
            box["error"] = exc

    thread = threading.Thread(target=contextvars.copy_context().run, args=(work,))
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    value: T = box["value"]
    return value


async def off_loop(fn: Callable[..., T], /, *args: Any) -> T:
    """Await ``fn(*args)`` on a small thread pool of Keel's own, in a copy of this context.

    A store call blocks its thread while it waits for a lock: on the loop it would stall every
    task, and on the loop's default executor a burst of them would hold up the host's own work
    there, such as DNS lookups.

    A cancel cannot stop the call or outrun it: the await goes on until ``fn`` returns, then
    raises the ``CancelledError``, so the caller's next store call starts after this one ends.
    Once the interpreter is exiting the pool takes no work, and ``fn`` runs on a second pool of
    as many threads, which it starts then.
    """

    global _pool, _fork_hook
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(_OFF_LOOP_THREADS, thread_name_prefix="keel-off-loop")
            if not _fork_hook and hasattr(os, "register_at_fork"):
                os.register_at_fork(after_in_child=_forget_pool)
                _fork_hook = True
        pool = _pool
    call = functools.partial(contextvars.copy_context().run, fn, *args)
    try:
        done = pool.submit(call)
    except RuntimeError:
        # Raised once the main thread has returned: concurrent.futures' exit hook refuses work,
        # while a thread the interpreter still waits for runs async tools.
        done = _exiting_pool().submit(call)
    return await _outlast_cancel(asyncio.wrap_future(done))


def _exiting_pool() -> _ExitPool:
    global _exit_pool
    with _pool_lock:
        if _exit_pool is None:
            _exit_pool = _ExitPool()
        return _exit_pool


# A call the exit pool runs, and the future its result goes to.
_Queued = tuple[Callable[[], Any], "concurrent.futures.Future[Any]"]


class _ExitPool:
    """Run calls on at most ``_EXIT_THREADS`` threads, each ending once no call is queued.

    ``ThreadPoolExecutor`` refuses work while the interpreter exits, which is when this runs.
    The threads are not daemons, so the interpreter waits for every call sent here, and none
    is left waiting for the next call.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: collections.deque[_Queued] = collections.deque()
        self._threads = 0

    def submit(self, call: Callable[[], T]) -> concurrent.futures.Future[T]:
        done: concurrent.futures.Future[T] = concurrent.futures.Future()
        with self._lock:
            if self._threads >= _EXIT_THREADS:
                # A thread counted here checks the queue again before it ends.
                self._calls.append((call, done))
                return done
            self._threads += 1
        try:
            threading.Thread(
                target=self._work, args=((call, done),), name="keel-off-loop-exit"
            ).start()
        except BaseException:
            with self._lock:
                self._threads -= 1
            raise
        return done

    def _work(self, queued: _Queued) -> None:
        while True:
            call, done = queued
            try:
                done.set_result(call())
            except BaseException as exc:
                done.set_exception(exc)
            with self._lock:
                if not self._calls:
                    self._threads -= 1
                    return
                queued = self._calls.popleft()


async def _outlast_cancel(done: asyncio.Future[T]) -> T:
    cancelled: asyncio.CancelledError | None = None
    while not done.done():
        try:
            await asyncio.wait((done,))
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        if not done.cancelled():
            # Retrieved, so the loop does not log an error the cancel replaces.
            done.exception()
        raise cancelled
    return done.result()
