"""The wrapped run a ``with wrap_messages(...)`` or ``with wrap_openai(...)`` block opens.

``tool_run`` holds the run's store, its id and the next index for each tool name, so a
``durable_tool`` or ``wait_for`` inside the block needs no store or run id. The block records the
run's cap when it opens and the done or failed mark when it closes. A suspend or a cancel is
neither, and an error that says another process holds the step leaves both marks to that process.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import TracebackType
from typing import Any, Literal, Self

from keel.errors import (
    ApprovalDenied,
    BudgetExceeded,
    Fenced,
    HoldLost,
    LeaseHeld,
    LoopLimit,
    PermissionDenied,
    RunSuspended,
    StepMismatch,
    StoreUnavailable,
)
from keel.llm import step_bind
from keel.policy import Policy, unsafe_tenant_id
from keel.runtime.control import (
    close_block,
    keep_cap_stop,
    mark_done,
    mark_failed,
    mark_queued,
    open_block,
    refuse_on_done_run,
    refuse_other_schema,
    renew_block,
    start_loop_run,
    stored_cap,
)
from keel.runtime.credentials import known_secrets, store_text
from keel.runtime.drain import Drained, draining, grace_expired
from keel.runtime.loop_limits import NO_LIMITS, LoopLimits
from keel.spend.ledger import OldStop, SpendLedger
from keel.store.db import Store
from keel.store.forks import begin_work, end_work, working
from keel.store.idempotency import renewing
from keel.store.patience import opens_wait
from keel.telemetry import hooks as telemetry

# Another process holds the step, or took it over while this one was stalled. The run's outcome
# is that process's to store.
_ANOTHER_HOLDER = (LeaseHeld, Fenced, HoldLost)
# A refused ``durable_tool`` stored its denial, which already says why the run stopped and makes
# it read ``denied``, as a refused ``run()`` step does.
_NOT_A_FAILURE = (*_ANOTHER_HOLDER, PermissionDenied)

# A call inside a wrapped block that ends with one of these has stopped the run: it waits on a
# signal or a person, a person denied it, it passed a loop limit, a spend cap refused it
# (a model call or a priced tool call alike: the run has no room left), or the store stayed
# away (a call that was made has no outcome on record, and a loop that went on would make it
# again under a new step and pay for both; the next start asks its ``reconcile`` first).
_STOPS_THE_BLOCK = (RunSuspended, ApprovalDenied, LoopLimit, BudgetExceeded, StoreUnavailable)

# The wrapped run a durable_tool uses when the caller does not pass a store.
# Set for the body of ``with wrap_messages(...)`` / ``with wrap_openai(...)``
# and reset when that block ends. The call index lives here, not on the tool.
tool_run: contextvars.ContextVar[ToolRun | None] = contextvars.ContextVar(
    "keel_tool_run", default=None
)


@dataclass(frozen=True)
class RunScope:
    """Who a loop-surface run is for: what ``tenant_id=``, ``policy=``, ``credentials=`` and
    ``task=`` said on the wrapper or the ``durable_tool`` that opened it.

    A ``durable_tool`` called inside the run reads these, so it need not repeat them.
    """

    tenant_id: str = ""
    policy: Policy | None = None
    # ``credentials(tenant_id, system)``. Left out of ``repr``: a resolver such as a
    # ``functools.partial`` prints what it holds.
    credentials: Callable[[str, str], str] | None = field(default=None, repr=False)
    task: str = ""
    # Only for the run a ``run()`` tool step opens around its function: that run's
    # ``tool_allow=``, which a ``durable_tool`` that declares a system is also checked against.
    tool_allow: object = field(default=None, repr=False, compare=False)
    # What ``input=`` said on the wrapper: the input the run is stored with, for a later
    # start by ``tick`` or ``keel serve``. Left out of ``repr``: it is the caller's data.
    input: Mapping[str, Any] | None = field(default=None, repr=False, compare=False)
    # ``max_turns=``, ``max_tool_calls=`` and ``max_repeats=`` on the wrapper.
    limits: LoopLimits = field(default=NO_LIMITS, compare=False)


NO_SCOPE = RunScope()


def run_scope(
    tenant_id: object,
    policy: object,
    credentials: object = None,
    task: object = None,
    input: object = None,
    limits: LoopLimits = NO_LIMITS,
) -> RunScope:
    """Check and pack the arguments; raises ``ValueError`` for one of the wrong kind."""

    if input is not None and not isinstance(input, Mapping):
        raise ValueError(f"input must be a dict the run is stored with, not {input!r}")
    if input is not None:
        try:
            json.dumps(input)
        except (TypeError, ValueError):
            raise ValueError("input must be JSON: it is stored with the run") from None

    if tenant_id is not None and not isinstance(tenant_id, str):
        raise ValueError(f"tenant_id must be text, not {tenant_id!r}")
    if tenant_id and unsafe_tenant_id(tenant_id):
        # As ``run()`` refuses it: the id is part of the key the tenant's spend is counted by.
        raise ValueError(
            f"tenant_id {tenant_id!r} must not contain '|' or a control character: '|' "
            "separates the tenant from the run in the spend key"
        )
    if task is not None and not isinstance(task, str):
        raise ValueError(f"task must be a task name, not {task!r}")
    if policy is not None and not isinstance(policy, Policy):
        raise ValueError(f"policy must be a keel.Policy, not {policy!r}")
    if credentials is not None and not callable(credentials):
        raise ValueError("credentials must be a function of (tenant_id, system)")
    return RunScope(
        (tenant_id or "").strip(),
        policy,
        credentials,
        (task or "").strip(),
        input=dict(input) if input else None,
        limits=limits,
    )


class ToolRun:
    """One open wrapped run: its store, its id, and the next tool index.

    The index only moves forward. A retried failure reuses its own index when no later call has
    taken one, so no call loses the index it was given.

    ``db`` opens the store on first use. A run a ``with`` block holds keeps it open until the
    block's ``close``; any other run closes it when its last ``in_use`` block ends, so a
    ``durable_tool`` kept between calls holds no connection.

    ``scope`` is the run's tenant, policy, credentials and task name. ``parent`` is set for the
    run a ``run()`` tool step opens around its function: the step's checkpoint key, under which
    every ``durable_tool`` the function calls is keyed. ``schema`` names that run's Postgres
    schema.
    """

    def __init__(
        self,
        store: str,
        run_id: str,
        *,
        held: bool = False,
        scope: RunScope = NO_SCOPE,
        parent: str = "",
        schema: str | None = None,
    ) -> None:
        self.store = store
        self.run_id = run_id
        self.scope = scope
        self.parent = parent
        self.schema = schema
        self._next: dict[str, int] = {}
        self._pending: dict[str, int] = {}
        self._db: Store | None = None
        self._held = held
        # The ``lease_seconds=`` of the ``with`` block that holds the run, None without one.
        self.lease: float | None = None
        # Set when the ``with`` block that holds the run ends: a call that begins after it
        # does not start (``BlockClosed``).
        self.ended = False
        # Set for a ``with`` block's run when a call inside it stopped the run: the error that
        # call raised. Every later model call, tool call and wait in the block raises it
        # again before anything is sent, stored or billed (``stopping``).
        self.stopped: BaseException | None = None
        self._block = held
        # A ledger in memory, which no path opens: that of the wrapper around the call.
        self.in_memory: SpendLedger | None = None
        # The run cap the ``with`` block was given.
        self.cap: float | None = None
        # The cap stop an earlier start left on the run, as the ``with`` block found it.
        self.old_stop: OldStop | None = None
        # The run's cap stop as this tool's last call found it (``ensure_running``).
        self.left_stop: OldStop | None = None
        # False until the first call of a run no ``with`` block and no ``run()`` step holds:
        # that call is the run starting, which takes a ``retry_from`` mark (``take_retry``).
        self._started = held or bool(parent)
        self._users = 0
        self._lock = threading.Lock()

    def db(self) -> Store:
        with self._lock:
            if self._db is None:
                self._db = Store(self.store, policy=None, schema=self.schema)
            return self._db

    def ledger(self) -> SpendLedger:
        """A new ledger on the run's spend table; the caller closes it."""

        return SpendLedger(self.store, policy=None, schema=self.schema)

    @contextmanager
    def in_use(self, *, begin: bool = True) -> Iterator[ToolRun]:
        """Hold the run's store for one call. ``begin=False`` leaves ``begin()`` to the
        caller: an async tool makes that store call off the event loop."""

        with self._lock:
            self._users += 1
        pid = os.getpid()
        try:
            with working(), opens_wait():
                if begin:
                    self.begin()
                yield self
        finally:
            # A child os.fork made inside the block leaves the count and the store to the
            # parent, whose other threads may have held the lock at the fork for good.
            if os.getpid() == pid:
                with self._lock:
                    self._users -= 1
                    if not self._held and self._users == 0:
                        self._close_db()

    def begin(self) -> None:
        """Take a stored retry on the first call of a run no block and no step holds."""

        with self._lock:
            starting, self._started = not self._started, True
        if starting:
            start_loop_run(self.store, self.run_id, schema=self.schema)

    def close(self) -> None:
        """End the hold a ``with`` block had on the store.

        A call still inside ``in_use`` keeps the store until it ends and closes it then: a
        tool an agent SDK ran on another thread and did not wait for when the block ended.
        """

        with self._lock:
            self._held = False
            self.ended = True
            if self._users == 0:
                self._close_db()

    def _close_db(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def stop(self, exc: BaseException) -> None:
        """Remember the first error that stopped this block's run."""

        with self._lock:
            if self._block and self.stopped is None:
                self.stopped = exc

    def take_index(self, name: str) -> int:
        with self._lock:
            pending = self._pending.pop(name, None)
            if pending is not None:
                return pending
            index = self._next.get(name, 0)
            self._next[name] = index + 1
            return index

    def note_retry(self, name: str, index: int) -> None:
        """Remember a failed retryable call without shifting later indexes."""

        with self._lock:
            if self._next.get(name, 0) == index + 1:
                self._pending[name] = index


@dataclass(eq=False)
class _Call:
    """A ``durable_tool`` call: the block it was made in, its run, None when its ``cost=`` pays
    for what it calls, and whether its function has ended."""

    block: ToolRun | None
    run: ToolRun | None
    over: bool = False


# The ``durable_tool`` call whose function runs here.
_calling: contextvars.ContextVar[_Call | None] = contextvars.ContextVar(
    "keel_paying_call", default=None
)


@dataclass(frozen=True)
class Place:
    """The wrapped loop and the ``durable_tool`` around a piece of code. A thread started in it is
    stamped with it, and with Keel's variables there, which hold every cap and the turn in flight
    (``context_to_join``)."""

    block: ToolRun | None
    call: _Call | None
    variables: step_bind.Variables | None = None

    def payer(self) -> ToolRun | None:
        """The run charged for a call made here, whether or not the place is still open."""

        call = self.call
        run = call.run if call is not None and call.block is self.block else self.block
        return None if run is None or run.parent else run

    def over(self) -> bool:
        """True once the block has ended and no tool of it still runs here, or with nothing open."""

        if self.call is not None and self.call.block is self.block and not self.call.over:
            return False
        return self.block is None or self.block.ended


@contextmanager
def paying(state: ToolRun, *, priced: bool) -> Iterator[None]:
    """While a ``durable_tool`` runs, ``paying_run`` is its run, or None for a priced one."""

    block, outer = tool_run.get(), _calling.get()
    # A tool that a priced one calls is part of what that price covers.
    covered = outer is not None and outer.block is block and outer.run is None
    call = _Call(block, None if priced or covered else state)
    token = _calling.set(call)
    carry_to_threads()
    try:
        yield
    finally:
        call.over = True
        _calling.reset(token)


def paying_run() -> tuple[ToolRun, float] | None:
    """The run of the open ``with`` block or the ``durable_tool`` around this call, and its cap.

    None inside a priced tool, once the block has ended, for a run with no cap, and in a
    ``run()`` step, which charges its calls itself (``LiveStep``). A tool that still runs when
    its block ends goes on charging the run, unless a call stopped the block: then that error is
    raised again, as for every later call of the block.
    """

    place = _here()
    run = place.payer()
    if run is None or (run.ended and place.over()):
        return None
    if run.ended and run.stopped is not None:
        raise run.stopped
    cap = _cap_of(run)
    return None if cap is None else (run, cap)


def _cap_of(run: ToolRun) -> float | None:
    held = open_block_of(run.store, run.run_id)
    cap = held.cap if held is not None else stored_cap(run.store, run.run_id)
    return None if cap is None else float(cap)


def _here() -> Place:
    return Place(tool_run.get(), _calling.get())


def carry_to_threads() -> None:
    """From here on a thread started in a loop or a tool is stamped with its place, once this
    process has loaded ``live_complete`` (``step_bind.live_calls_loaded``)."""

    if step_bind.live_calls_loaded(step=False):
        step_bind.install_thread_hook(copies=False)


def _place_to_carry() -> Place | None:
    """The place a thread started here belongs to: this code's own, else that of its thread."""

    here = _here()
    if here.block is None and here.call is None:
        place, _inherited = step_bind.started_in()
        return place if isinstance(place, Place) else None
    return replace(here, variables=step_bind.keel_variables())


step_bind.place_here = _place_to_carry


def context_to_join() -> contextvars.Context | None:
    """The context a ``live_complete`` that no step pays for is made in, None for its own.

    It has Keel's variables from the loop or tool this thread was started in, and the thread's
    own for all else, such as a trace span. A thread that has its own loop or tool open, or a
    copy of the context (``asyncio.to_thread``), is in that one already. One that outlived its
    place, or was started with the hook off, is refused before a call is made, as a thread of a
    ``run()`` step is. The error names no run: a worker can serve another tenant by then.
    """

    place, inherited = step_bind.started_in()
    if not isinstance(place, Place) or place.variables is None or not _here().over():
        return None
    run = place.payer()
    if run is None or _cap_of(run) is None:
        # A priced tool's price covers the call, or the run has no cap: as on the first thread.
        return None
    if place.over():
        raise RuntimeError(
            "live_complete() was called from a thread or a pool job after the wrapped loop or "
            "the durable_tool that started it had ended. The call was not made. Wait for the "
            "thread inside the block or the tool (join it, or read the job's result), or start "
            "it outside."
        )
    if not inherited:
        raise RuntimeError(
            "live_complete() was called from a thread started inside a wrapped loop or a "
            "durable_tool, but that thread did not inherit the run. The call was not made. Leave "
            "KEEL_THREAD_HOOK unset, or start the thread with contextvars.copy_context().run."
        )
    return step_bind.context_with(place.variables)


def paying_place() -> tuple[object, object]:
    """The open block and the ``durable_tool`` around this call, to tell what opened since."""

    return tool_run.get(), _calling.get()


def paying_since(
    place: tuple[object, object], store: str, run_id: str
) -> tuple[ToolRun, float] | None:
    """``paying_run`` when its block or tool was opened after ``place`` was taken, else None.

    A ``run()`` tool step takes its place as it starts. A loop opened inside the step pays for
    its own calls; one opened around the step does not pay for the step's. Nor does a lone tool
    given ``store`` and ``run_id``, the step's own run: the step pays.
    """

    now = paying_place()
    if now[0] is place[0] and now[1] is place[1]:
        return None
    found = paying_run()
    if found is None or found[0]._block:
        return found
    return None if (found[0].store, found[0].run_id) == (store, run_id) else found


def open_block_of(store: str, run_id: str) -> ToolRun | None:
    """The open ``with`` block that drives ``run_id`` in ``store`` on this context, or None."""

    block = tool_run.get()
    if block is None or not block._block or (block.store, block.run_id) != (store, run_id):
        return None
    return block


def old_stop(store: str, run_id: str) -> OldStop | None:
    """The cap stop an earlier start of the open block's run left, until a call got past it."""

    block = open_block_of(store, run_id)
    stop = None if block is None else block.old_stop
    return None if stop is None or stop.gone else stop


@contextmanager
def stopping(store: str | None, run_id: str, *, model: bool = False) -> Iterator[None]:
    """One model call, tool call or wait of the run, held to the open block's stop.

    Inside ``with wrap_messages(...)``, ``with wrap_openai(...)`` or ``with wrapped.as_run()``,
    once a call has stopped the run (``_STOPS_THE_BLOCK``), each later call raises that same
    error here, before it reads, sends, reserves or stores anything. A loop that catches the
    stop, as one that hands every tool error back to the model does, therefore cannot go on
    past a pending approval, a spend cap or a store that stayed away. While the process
    drains (``SIGTERM``), each new call raises ``Drained`` the same way, so the loop stops at
    its next call and the block leaves the run ``interrupted``. ``model`` says the call is a
    model call, which names its run and no store. Outside a block, for another run, and once
    the block has ended (``BlockClosed``), this does nothing.
    """

    block = tool_run.get()
    if (
        block is None
        or block.ended
        or block.run_id != run_id
        or (store is not None and block.store != store)
    ):
        yield
        return
    if block.stopped is not None:
        raise block.stopped
    if draining():
        # A drain takes no new step: the call in flight finished, and this one does not start.
        raise Drained(run_id, abandon=grace_expired())
    try:
        yield
    except _STOPS_THE_BLOCK as exc:
        block.stop(exc)
        raise


class ToolRunScope:
    """Bind ``tool_run`` for a ``with`` block and reset it on the way out.

    Leaving the block also calls ``close``, so the wrapper's connections end with the block.
    A child ``os.fork`` made inside the block leaves it without either mark, and without
    closing the run's store: the run is the parent's.

    A block whose run a call stopped (``stopping``) stores what that stop says, whether its
    code then returned or raised something else: the run is waiting, denied or failed, not
    done.
    """

    _tool_store: str
    _tool_run_id: str
    _tool_scope: RunScope = NO_SCOPE
    _tool_token: contextvars.Token[ToolRun | None] | None
    _tool_held: ToolRun
    _tool_pid: int
    # How long the run reads ``running`` after this process dies inside the block.
    _tool_lease_seconds: float = 30.0
    # ``lease_seconds=`` as the wrapper was given it, None when it was not: the lease of each
    # ``durable_tool`` called in the block that sets none of its own.
    _tool_lease_given: float | None = None
    _tool_beat: _OpenBeat | None = None

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> Self:
        if getattr(self, "_tool_token", None) is not None:
            raise RuntimeError("this wrapped run is already open")
        scope = self._tool_scope
        refuse_other_schema("a wrapped loop")
        self._tool_held = ToolRun(self._tool_store, self._tool_run_id, held=True, scope=scope)
        self._tool_held.lease = self._tool_lease_given
        self._tool_pid = os.getpid()
        self._tool_token = tool_run.set(self._tool_held)
        carry_to_threads()
        begin_work()
        try:
            cap = self._tool_held.cap = getattr(self, "_tool_spend_cap", None)
            # Only under ``tick``, for a run a spend cap stopped: while the caps this start
            # passed still leave no room, the block does not open (``cap_gate``).
            _check_caps(self._tool_store, self._tool_run_id, cap, scope)
            if cap is not None:
                # The cap and the open mark in one transaction: a process killed here leaves
                # no run, or one that reads running and then interrupted.
                self._tool_beat, self._tool_held.old_stop = _OpenBeat.start(
                    self._tool_store, self._tool_run_id, self._tool_lease_seconds, float(cap)
                )
        except BaseException:
            # The block never opened, so ``__exit__`` will not close the wrapper.
            self._unbind()
            self.close()
            raise
        self._telemetry = telemetry.start(
            "run",
            run_id=self._tool_run_id,
            task=scope.task,
            tenant=scope.tenant_id,
            store=self._tool_held.db,
            surface="wrap",
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        stopped = self._tool_held.stopped
        if stopped is not None:
            # The run is waiting, denied or failed, whatever the block's code did next.
            exc_type, exc = type(stopped), stopped
        try:
            if self._tool_pid == os.getpid():
                if exc_type is None:
                    mark_done(self._tool_store, self._tool_run_id)
                elif issubclass(exc_type, Drained):
                    # The process is draining: the run is handed on, as a step list's is. It
                    # reads interrupted, and the next start continues it.
                    mark_queued(self._tool_store, self._tool_run_id)
                elif not _parked(exc_type) and not issubclass(exc_type, _NOT_A_FAILURE):
                    _remember_failure(
                        self._tool_store,
                        self._tool_run_id,
                        exc_type,
                        exc,
                        self._tool_scope.tenant_id,
                    )
        finally:
            seen = getattr(self, "_telemetry", None)
            if seen is not None:
                seen.end(exc)
            self._unbind()
            self.close()
        return False

    def _unbind(self) -> None:
        token = getattr(self, "_tool_token", None)
        if token is None:
            return
        beat, self._tool_beat = self._tool_beat, None
        if beat is not None and self._tool_pid == os.getpid():
            beat.stop()
        tool_run.reset(token)
        self._tool_token = None
        if self._tool_pid == os.getpid():
            end_work()
            self._tool_held.close()

    async def __aenter__(self) -> Self:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        return self.__exit__(exc_type, exc, tb)


def _check_caps(
    store: str, run_id: str, cap: float | None, scope: RunScope, *, outside: bool = False
) -> None:
    """``check_cap_moved`` with the caps a wrapped block's wrapper was given."""

    from keel.runtime.cap_gate import check_cap_moved
    from keel.runtime.permissions import resolve_tenant_cap
    from keel.spend.guard import account_cap_for

    policy = scope.policy
    run_cap = None if cap is None else float(cap)
    if policy is not None and policy.spend_cap is not None:
        run_cap = policy.spend_cap if run_cap is None else min(run_cap, policy.spend_cap)
    check_cap_moved(
        store,
        run_id,
        run_cap=run_cap,
        tenant=scope.tenant_id,
        tenant_cap=resolve_tenant_cap(policy, scope.tenant_id),
        account_cap=account_cap_for(store, policy=policy),
        ledger=None if policy is None else policy.ledger,
        outside=outside,
    )


def check_caps_outside(state: ToolRun, scope: Callable[[ToolRun], RunScope]) -> None:
    """Before a tool outside a block runs under ``tick``: ``check_cap_moved``, with the caps
    the run was last given.

    A block and a ``run()`` check them as they open. Nothing else does before the function of
    a lone tool, which would then run again on every tick up to the call the cap refuses. A cap
    that only later code gives is not seen, so the run is left for a person to start.
    """

    from keel.runtime.cap_gate import unchecked

    if unchecked(state.run_id):
        cap = stored_cap(state.db(), state.run_id)
        _check_caps(state.store, state.run_id, cap, scope(state), outside=True)


class _OpenBeat:
    """The open mark of one wrapped block, renewed every third of its lease (``renewing``).

    A model turn and a tool call hold leases of their own while they run. This mark covers
    the time between them, when the loop's own code runs: while it is live the run reads
    ``running``, and once the process has died and it has run out the run reads
    ``interrupted``, so ``tick`` starts a run that has a task name. A store error in a
    renewal is tried again at the next beat; it never reaches the loop.
    """

    def __init__(self, store: str, run_id: str, owner: str, lease: float) -> None:
        self._store, self._run_id, self._owner, self._lease = store, run_id, owner, lease
        self._beat = contextlib.ExitStack()

    @classmethod
    def start(
        cls, store: str, run_id: str, lease: float, cap: float
    ) -> tuple[_OpenBeat | None, OldStop | None]:
        owner, stop = open_block(store, run_id, lease, cap=cap)
        if not owner:
            return None, stop
        beat = cls(store, run_id, owner, lease)
        interval = max(lease / 3, 0.05) if lease > 0 else 0.0
        beat._beat.enter_context(renewing(beat._renew, interval, name="keel-block-open"))
        return beat, stop

    def stop(self) -> None:
        self._beat.close()
        try:
            close_block(self._store, self._run_id, self._owner)
        except Exception:
            # The mark runs out by itself; the block's own outcome must still be raised.
            pass

    def _renew(self) -> bool:
        # Never lost: a renewal that failed is tried again at the next beat.
        with contextlib.suppress(Exception):
            renew_block(self._store, self._run_id, self._owner, self._lease)
        return True


def _remember_failure(
    store: str,
    run_id: str,
    exc_type: type[BaseException],
    exc: BaseException | None,
    tenant: str = "",
) -> None:
    """Store the exception's type, and for a spend cap's or a loop limit's refusal its message.

    A ``BudgetExceeded`` names the cap and the amounts, and a ``LoopLimit`` the limit and the
    count, in words Keel wrote; the tenant's
    secrets and the provider keys are redacted from it first. A ``StepMismatch`` that called
    nothing leaves a run that had finished ``done`` (``refuse_on_done_run``). ``tick``'s own
    refusal leaves the one that stopped the run (``keep_cap_stop``). Any other error
    keeps its text to itself: the block's own code raised it, and its message can hold
    anything. A store error must not replace the caller's exception.
    """

    try:
        if isinstance(exc, BudgetExceeded) and exc._keel_gate:
            keep_cap_stop(store, run_id)
            return
        message = None
        if isinstance(exc, (BudgetExceeded, LoopLimit, StepMismatch)):
            said = exc._reason() if isinstance(exc, BudgetExceeded) else str(exc)
            message = store_text(said, list(known_secrets(tenant)) if tenant else [])
        if isinstance(exc, StepMismatch) and not exc.billed:
            # Nothing was replayed and nothing was called. A run that had finished stays
            # done, and the refused start is an event on its record.
            if refuse_on_done_run(store, run_id, exc_type.__name__, message or ""):
                return
            message = None
        refused = exc._stop() if isinstance(exc, BudgetExceeded) else None
        mark_failed(store, run_id, exc_type.__name__, message=message, cap=refused)
    except Exception as err:
        if exc is None:
            raise
        exc.add_note("the failed mark was not stored (" + type(err).__name__ + ")")


def _parked(exc_type: type[BaseException]) -> bool:
    """True for a suspend or cancel: the run is waiting or stopped, not failed."""

    return any(cls.__name__ in {"RunSuspended", "RunCancelled"} for cls in exc_type.__mro__)
