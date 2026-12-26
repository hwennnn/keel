"""Track the ``run()`` step a ``live_complete()`` call should charge, across threads.

A model step that calls a function the caller passed as ``model=``, and a tool step in a
process that has loaded ``live_complete`` or loads it later, wraps
``Thread.__init__``, ``Thread._bootstrap_inner`` and ``ThreadPoolExecutor.submit`` once for
the process. A thread started inside the step is stamped with it, so a ``live_complete()``
on that thread is charged to the step, or refused, and is never charged to another ledger.
A step whose model is a client object makes its calls on the step's own thread and wraps
nothing. ``KEEL_THREAD_HOOK`` set to ``0``, ``false``, ``no`` or ``off``, or
``thread_hook=False`` on the run, stops the inheriting: the thread is still stamped, and a
live call from it is refused. A thread started in a wrapped loop or a lone ``durable_tool``
outside a step is stamped with that place by the same rules (``keel.runtime.tool_run.Place``).
This module imports no provider client, because importing
``keel`` must not pull one in.
"""

import contextvars
import os
import sys
import threading
import types
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from keel.policy import Policy
    from keel.spend.ledger import RecordLate, SpendLedger
    from keel.store.db import Store

_HOOK_MARK = "_keel_thread_hook"
# What a pool job sets on its worker thread, in place of the worker's own birth stamp.
_JOB_MARKS = ("_keel_from_submit", "_keel_started_in")
# Set on the reply function Keel builds around a ``model=`` client.
CLIENT_REPLY = "_keel_client_reply"


@dataclass
class LiveStep:
    """One ``run()`` step, while its ``reply`` or its tool's function is on the stack.

    ``tenant_cap`` is the run's ``(tenant id, cap)`` at creation. A thread the hook stamps gets
    the step but none of the caller's other context variables, so the cap travels on the step.
    ``inherit`` is False when the run passed ``thread_hook=False``. ``db`` and ``ledger`` are
    the step's open store and spend ledger, which each model call inside the step uses rather
    than opening its own connections; both are safe to share across threads. ``fence`` is the
    start's ``(owner, fence)`` for the run: the table that holds it is per thread and per task,
    so a call on a thread or event loop the step started finds it here. ``late_try`` is the
    try the step is in, so a late bill on such a thread is written with it too. ``tool`` is
    True for a tool step and for a function beside a step, such as ``when=``. ``place`` is what
    was open around such a step (``paying_place``): a loop opened inside it pays for its own calls.
    """

    store: str
    run_id: str
    step_name: str
    spend_cap: float
    lease_seconds: float
    account_cap: float | None = None
    schema: str | None = None
    policy: "Policy | None" = None
    tenant_cap: tuple[str, float] | None = None
    db: "Store | None" = None
    ledger: "SpendLedger | None" = None
    inherit: bool = True
    fence: tuple[str, int] | None = None
    late_try: "LateTry | None" = None
    tool: bool = False
    place: tuple[object, object] = (None, None)
    used: bool = False
    asked: dict[str, int] = field(default_factory=dict)
    closed: bool = False
    paid: frozenset[str] | None = None
    pid: int = field(default_factory=os.getpid)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def name_call(self, digest: str) -> str:
        """The step name of a model call that asks ``digest``: ``{step}:live:{hash}:{n}``, where
        ``n`` counts the calls of this start that ask the same.

        A model step that starts again gets the stored replies under these names. A tool's
        function does all its work again, so each of its calls is made and charged: it takes the
        next ``n`` no charge has. A row a dead try left reserved keeps no charge, and a call that
        asks the same takes it over.
        """

        question = digest[:12]
        with self.lock:
            self.used = True
            if self.tool and self.paid is None and self.ledger is not None:
                rows = self.ledger.rows(self.run_id)
                keys = [str(row.step_key) for row in rows if row.status == "settled"]
                self.paid = frozenset(key.removeprefix(f"{self.run_id}:") for key in keys)
            while True:
                count = self.asked[question] = self.asked.get(question, 0) + 1
                name = f"{self.step_name}:live:{question}:{count}"
                if name not in (self.paid or ()):
                    return name


@dataclass(frozen=True)
class LateTry:
    """The ``run()`` step try on the stack: a late bill on ``ledger`` for ``run_id`` is written
    by ``record``, in the transaction that records the try."""

    run_id: str
    ledger: "SpendLedger"
    record: "RecordLate"


_CURRENT: ContextVar[LiveStep | None] = ContextVar("keel_live_step", default=None)
_TRY: ContextVar[LateTry | None] = ContextVar("keel_late_try", default=None)
# The tool step whose function called a ``durable_tool`` with ``cost=`` that now runs.
_PRICED_IN: ContextVar[LiveStep | None] = ContextVar("keel_priced_in", default=None)
# Where outside a step this thread or pool job was started (``place_here``), and whether it runs
# as part of it, which it does not with the hook off.
_STARTED: ContextVar[tuple[object | None, bool] | None] = ContextVar(
    "keel_started_in", default=None
)
_HOOK = threading.Lock()
_INHERIT = False
# Loading ``live_complete`` from here on wraps ``threading``: True once a tool step has run, False
# once only a wrapped loop or a ``durable_tool`` has, None before either.
_WRAP_ON_LOAD: bool | None = None
# A step has wrapped ``submit``: from then on every pool job gets a copy of its submitter's
# context. A loop alone only stamps the job, so its tools in a pool keep the step names they had.
_COPIES = False


# Context variables and their values, whatever each one holds.
Variables = tuple[tuple[ContextVar[Any], Any], ...]


def current() -> LiveStep | None:
    step = _CURRENT.get()
    return None if step is not None and step is _PRICED_IN.get() else step


@contextmanager
def charged_by_tool(priced: bool) -> Iterator[None]:
    """While a ``durable_tool`` with ``cost=`` runs inside a ``run()`` tool step, its price or
    its ``note_tool_cost`` covers what it calls: the step does not charge that a second time."""

    step = _CURRENT.get()
    if not priced or step is None or not step.tool:
        yield
        return
    token = _PRICED_IN.set(step)
    try:
        yield
    finally:
        _PRICED_IN.reset(token)


def bind_late_try(late: LateTry) -> Token[LateTry | None]:
    return _TRY.set(late)


def reset_late_try(token: Token[LateTry | None]) -> None:
    _TRY.reset(token)


def current_late_try() -> LateTry | None:
    return _TRY.get()


def late_recorder(run_id: str, ledger: "SpendLedger") -> "RecordLate | None":
    """Return the writer of a late bill of ``run_id`` on ``ledger`` that records it with the
    ``run()`` step try on the stack, or None when no try of that run is on it.

    A thread the step started finds the try on its ``LiveStep``. None too when ``ledger`` is
    another database than the try's, as with ``policy.ledger``: the try's transaction cannot
    write there.
    """

    step = current() or born_step()
    late = _TRY.get() if step is None else step.late_try
    if late is None or late.run_id != run_id or (step is not None and step.closed):
        return None
    mine = late.ledger
    if (ledger.path, ledger.schema) != (mine.path, mine.schema):
        return None
    return late.record


def thread_hook_enabled() -> bool:
    """False when ``KEEL_THREAD_HOOK`` is ``0``, ``false``, ``no`` or ``off``."""

    raw = os.environ.get("KEEL_THREAD_HOOK", "").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def bootstrap_usable(value: object) -> TypeGuard[types.FunctionType]:
    """True when ``Thread._bootstrap_inner`` is a plain function, as CPython ships it.

    Anything else (missing, a builtin, another library's wrapper) is left alone, and child
    threads are refused instead of mis-billed.
    """

    return isinstance(value, types.FunctionType)


def inherits() -> bool:
    """True when new threads created inside a step are given that step."""

    install_thread_hook()
    return _INHERIT and thread_hook_enabled()


def from_submit() -> bool:
    """True while running a ``ThreadPoolExecutor`` work item wrapped at submit time.

    The flag lives on the worker thread, not in a context variable, because
    ``asyncio.to_thread`` runs the function in its own ``Context.run`` and would hide one.
    """

    return bool(getattr(threading.current_thread(), "_keel_from_submit", False))


def born_step() -> LiveStep | None:
    """The step that was current when this thread was created, if any."""

    step = getattr(threading.current_thread(), "_keel_live_step", None)
    if isinstance(step, LiveStep) and step is not _PRICED_IN.get():
        return step
    return None


def _is_keels(var: ContextVar[Any]) -> bool:
    return var.name.startswith("keel_")


def keel_variables() -> Variables:
    """Keel's own context variables here, without where this thread started: that would keep
    each block of a chain of threads alive for the next."""

    here = contextvars.copy_context().items()
    return tuple((var, value) for var, value in here if _is_keels(var) and var is not _STARTED)


def context_with(variables: Variables) -> contextvars.Context:
    """A new context with this thread's own variables, and ``variables`` in place of Keel's."""

    here = contextvars.copy_context().items()
    made = contextvars.Context()
    for var, value in (*((v, x) for v, x in here if not _is_keels(v)), *variables):
        made.run(var.set, value)
    return made


def _no_place() -> object | None:
    return None


# What a thread started here is stamped with when no step is on the stack: the open wrapped loop
# or ``durable_tool``, or None. ``keel.runtime.tool_run`` sets it; this module imports no other.
place_here: Callable[[], object | None] = _no_place


def started_in() -> tuple[object | None, bool]:
    """The place this thread or pool job was started in, and whether it runs as part of it.

    A thread that inherits keeps it in its context. Work that runs there in another context was
    brought by someone else, as ``anyio`` and ``run_coroutine_threadsafe`` do: it has no place.
    """

    if (started := _STARTED.get()) is not None:
        return started
    if _INHERIT and thread_hook_enabled():
        return None, False
    return getattr(threading.current_thread(), "_keel_started_in", None), False


def bind(step: LiveStep, *, install: bool = True) -> Token[LiveStep | None]:
    """Make ``step`` current; ``install=False`` leaves ``threading`` as it is."""

    if install:
        install_thread_hook()
    return _CURRENT.set(step)


def live_calls_loaded(*, step: bool = True) -> bool:
    """True when this process has loaded ``live_complete``.

    When it has not, it keeps its own ``threading`` until it does: a tool's function is often
    the first to import it, and starts its threads after that (``live_calls_load``).
    ``step=False`` asks for a wrapped loop or a ``durable_tool``.
    """

    global _WRAP_ON_LOAD
    _WRAP_ON_LOAD = _WRAP_ON_LOAD or step
    return "keel.llm.factory" in sys.modules


def live_calls_load() -> None:
    """``keel.llm.factory`` calls this as it loads."""

    if _WRAP_ON_LOAD is not None:
        install_thread_hook(copies=_WRAP_ON_LOAD)


def _passes_on(step: LiveStep | None) -> bool:
    """True when a thread started inside ``step`` should run as part of it."""

    return thread_hook_enabled() and (step is None or step.inherit)


def reset(token: Token[LiveStep | None]) -> None:
    step = _CURRENT.get()
    if step is not None:
        step.closed = True
    _CURRENT.reset(token)


def install_thread_hook(*, copies: bool = True) -> None:
    """Wrap ``Thread`` once, so a thread created inside a step remembers that step.

    ``__init__`` is always wrapped, ``_bootstrap_inner`` only when it is a plain function. Each
    wrapper calls what was there before, and a hook that is already ours is left in place.
    ``copies=False`` is a loop's: pool jobs outside a step keep the context they had.
    """

    global _COPIES
    with _HOOK:
        _COPIES = _COPIES or copies
        init = threading.Thread.__init__
        if getattr(init, _HOOK_MARK, False):
            _install_submit_hook()
            return
        bootstrap = getattr(threading.Thread, "_bootstrap_inner", None)
        can_inherit = bootstrap_usable(bootstrap)

        # ``Thread.__init__`` takes whatever a subclass or caller passes, so the wrapper does too.
        # The stamps and the patched methods are not declared on ``Thread``, hence ``setattr``.
        def init_wrapper(self: threading.Thread, *args: Any, **kwargs: Any) -> None:
            init(self, *args, **kwargs)
            step = current()
            if step is not None:
                setattr(self, "_keel_live_step", step)  # noqa: B010
            elif (place := place_here()) is not None:
                setattr(self, "_keel_started_in", place)  # noqa: B010

        setattr(init_wrapper, _HOOK_MARK, True)
        setattr(threading.Thread, "__init__", init_wrapper)  # noqa: B010

        if bootstrap_usable(bootstrap):

            def bootstrap_wrapper(self: threading.Thread) -> object:
                step = getattr(self, "_keel_live_step", None)
                ctx = getattr(self, "_context", None)
                if not isinstance(step, LiveStep):
                    place = getattr(self, "_keel_started_in", None)
                    if place is None or not thread_hook_enabled():
                        return bootstrap(self)
                    holder = ctx if isinstance(ctx, contextvars.Context) else None
                    run_in = holder.run if holder is not None else _call
                    started = run_in(_STARTED.set, (place, True))
                    try:
                        return bootstrap(self)
                    finally:
                        run_in(_STARTED.reset, started)
                # 3.14 runs the target in ``self._context``, which is the
                # context the caller passed. Set the step there for the
                # run, then put the variable back, so the child's own
                # context variables stay in that context and the step
                # does not. The hook being off clears an inherited step
                # for the run and restores it afterwards.
                if isinstance(ctx, contextvars.Context):
                    token = ctx.run(_CURRENT.set, step if _passes_on(step) else None)
                    try:
                        return bootstrap(self)
                    finally:
                        ctx.run(_CURRENT.reset, token)
                if not _passes_on(step):
                    return bootstrap(self)
                token = _CURRENT.set(step)
                try:
                    return bootstrap(self)
                finally:
                    _CURRENT.reset(token)

            setattr(bootstrap_wrapper, _HOOK_MARK, True)
            setattr(threading.Thread, "_bootstrap_inner", bootstrap_wrapper)  # noqa: B010
        _install_submit_hook()
        global _INHERIT
        _INHERIT = can_inherit


def _call(fn: Callable[[Any], Any], value: Any) -> Any:
    return fn(value)


def _install_submit_hook() -> None:
    """Give each pool work item the context of the thread that submitted it.

    A worker outlives the run that created it, so binding it at birth would keep a closed
    step on every later job. ``map`` goes through ``submit``, and the wrapper calls the previous
    ``submit``.
    """

    submit = ThreadPoolExecutor.submit
    if getattr(submit, _HOOK_MARK, False) or not bootstrap_usable(ThreadPoolExecutor.submit):
        return

    # A pool job is any callable with any arguments, as ``submit`` itself takes.
    def submit_wrapper(
        self: ThreadPoolExecutor, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Future[Any]:
        step = current()
        passes = _passes_on(step)
        if step is not None and not passes:
            return submit(self, fn, *args, **kwargs)
        started = (place_here() if step is None else None, passes)
        ctx = contextvars.copy_context()
        copied = passes and (step is not None or _COPIES)

        def runner() -> Any:
            thread = threading.current_thread()
            before = {name: getattr(thread, name, None) for name in _JOB_MARKS}
            setattr(thread, "_keel_from_submit", passes or from_submit())  # noqa: B010
            setattr(thread, "_keel_started_in", None)  # noqa: B010
            # Not seen by ``asyncio.to_thread``, whose function runs in a context of its own.
            token = _STARTED.set(started)
            # Without a copy the job runs in the worker's context, which holds the step that the
            # worker was born in.
            born_in = None if copied else _CURRENT.set(None)
            try:
                return fn(*args, **kwargs)
            finally:
                if born_in is not None:
                    _CURRENT.reset(born_in)
                _STARTED.reset(token)
                for name, value in before.items():
                    setattr(thread, name, value)

        return submit(self, (lambda: ctx.run(runner)) if copied else runner)

    setattr(submit_wrapper, _HOOK_MARK, True)
    setattr(ThreadPoolExecutor, "submit", submit_wrapper)  # noqa: B010
