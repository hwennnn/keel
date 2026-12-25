"""A durable tool's hold: the spend row that makes one caller its owner, and the lease on it.

A tool with ``cost=`` reserves its estimate against the run's cap; one without takes a zero-cost
row on the same lease columns, so either way one live owner holds the step. The owner renews the
lease while the function runs and while it waits out a retry's backoff, settles the row at the
noted cost after the result is stored, and releases it when the call fails. A cost the function
noted before it raised is money it spent all the same, so it is billed on a settled row of its
own (``bill_noted_failure``).

A stop (a cancel, ``KeyboardInterrupt`` or ``RunCancelled``) that lands while the function is
not running releases the row, so a peer can continue the step at once. One that lands inside the
function keeps it until its lease runs out, since the function may already have spent at a
provider; a cost the function noted before the stop is billed instead and the row released
(``settle_stopped``).

A child that ``os.fork`` made inside the function has a copy of the bill, but the row, the lease
and the step are the parent's: every write on the way out (renew, settle, late bill, release,
close) does nothing there.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any, TypeVar

from keel._aio import off_loop
from keel._checks import dollars
from keel._clock import tool_lease_seconds
from keel.api import Clock as Clock
from keel.api import CostEstimate as CostEstimate
from keel.api import Stored
from keel.api import ToolArgs as ToolArgs
from keel.api import ToolKwargs as ToolKwargs
from keel.errors import BudgetExceeded, LeaseHeld, StoreUnavailable
from keel.llm.step_bind import late_recorder
from keel.runtime.control import cap_mark
from keel.runtime.drain import draining, exit_requested
from keel.runtime.tool_run import ToolRun, old_stop, open_block_of
from keel.spend.caps import refused_for
from keel.spend.guard import account_cap_for
from keel.spend.ledger import (
    HOLD_PROVIDER,
    HoldLost,
    LateBill,
    SpendLedger,
    StepHeld,
    bill_late,
    billed_key,
    late_key,
)
from keel.store.types import Conn

if TYPE_CHECKING:
    from keel.policy import Policy
    from keel.runtime.tool_step import Retry

T = TypeVar("T")
R = TypeVar("R")


_log = logging.getLogger(__name__)


class _Slot:
    """The note of one task or thread of a call. Its last note counts."""

    def __init__(self) -> None:
        self._thread = weakref.ref(threading.current_thread())
        task = _task()
        self._task = None if task is None else weakref.ref(task)
        self.cost = 0.0

    def mine(self) -> bool:
        """True in the task and the thread that made it. A child has a copy of the context, so
        it sees the slot of its parent."""

        if self._thread() is not threading.current_thread():
            return False
        task = _task()
        return task is None if self._task is None else task is not None and self._task() is task


class _Call:
    """What the tasks and threads of one tool call noted with ``note_tool_cost``."""

    def __init__(self, run_id: str, tool: str) -> None:
        self.run_id = run_id
        self.tool = tool
        self.pid = os.getpid()
        self._lock = threading.Lock()
        self._slots: list[_Slot] = []
        self._read = False

    def note(self, slot: _Slot | None, cost: float) -> _Slot | None:
        """Keep ``cost`` in ``slot``, or in a new one. None once the call's cost was read."""

        with self._lock:
            if self._read:
                return None
            if slot is None:
                slot = _Slot()
                self._slots.append(slot)
            slot.cost = cost
            return slot

    def read(self) -> float | None:
        """The notes of all of them added up. One that comes later is too late to be billed."""

        with self._lock:
            self._read = True
            return math.fsum(slot.cost for slot in self._slots) if self._slots else None


def _task() -> asyncio.Task[Any] | None:
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


# The running call, and the slot of the task or thread that runs. A child task, and a thread
# with a copied context, sees both.
_noting: ContextVar[tuple[_Call, _Slot | None] | None] = ContextVar("keel_tool_cost", default=None)


def begin_note(run_id: str, tool: str) -> Token[tuple[_Call, _Slot | None] | None]:
    """Start a call with no noted cost. Give the token to ``end_note``."""

    return _noting.set((_Call(run_id, tool), None))


def end_note(token: Token[tuple[_Call, _Slot | None] | None]) -> None:
    noted_cost()
    _noting.reset(token)


def note_cost(cost: float) -> None:
    """Note ``cost`` on the running call. It never raises: the money is spent."""

    noting = _noting.get()
    if noting is None:
        _log.warning(
            "note_tool_cost(%s) ran outside a durable_tool call, so nothing is billed for it. A "
            "thread knows its call only in a copied context: use asyncio.to_thread, or "
            "contextvars.copy_context().run.",
            cost,
        )
        return
    call, slot = noting
    if call.pid != os.getpid():
        # First: a lock copied by the fork can be held for ever.
        _log.warning(
            "A cost of %s was noted for tool %r of run %r in a forked process, so it is not "
            "billed. Return the cost to the process that called the tool and note it there.",
            cost,
            call.tool,
            call.run_id,
        )
        return
    kept = call.note(slot if slot is not None and slot.mine() else None, cost)
    if kept is None:
        _log.warning(
            "A cost of %s was noted for tool %r of run %r after that call had ended, so it is not "
            "billed there. If the work was for another call, return its cost and note it in the "
            "tool that asked for it.",
            cost,
            call.tool,
            call.run_id,
        )
        return
    _noting.set((call, kept))


def noted_cost() -> float | None:
    """The cost the running call noted, or None."""

    noting = _noting.get()
    return None if noting is None else noting[0].read()


# A stop, rather than a failure, of the call or the wait around it.
STOPS = (KeyboardInterrupt, asyncio.CancelledError)


class _WallClock:
    def time(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


_WALL = _WallClock()


def retry_clock(policy: Retry) -> Clock:
    return policy._clock or _WALL


def _backoff_slice(remaining: float, bill: Bill | None) -> float:
    """One sleep short enough that the owner can renew before the lease ends."""

    lease = tool_lease_seconds() if bill is None else bill.lease
    sliver = lease / 3
    if remaining + sliver < lease:
        return remaining
    return min(remaining, sliver)


def step_is_held(state: ToolRun, key: str) -> bool:
    with state.ledger() as ledger:
        return ledger.step_is_held(state.run_id, key)


def renew_bill(bill: Bill | None) -> bool:
    """True when this caller still owns the row, or does not have one yet."""

    if bill is None or bill.row_id is None or bill.closed:
        return True
    return _renew_to_call(bill, bill.row_id)


def _renew_to_call(bill: Bill, row_id: int) -> bool:
    """``SpendLedger.renew_hold``, before the function is called. A row that no longer fits its
    caps is released, and ``BudgetExceeded`` is the caller's: the function did not fail."""

    try:
        return bill.ledger.renew_hold(row_id, bill.token, bill.lease)
    except BudgetExceeded:
        bill.refused = True
        release_tool(bill)
        raise


def wait_owned(policy: Retry, not_before: float, bill: Bill | None) -> bool:
    """Sleep until ``not_before``; False means the lease was lost or a drain began.

    A lost lease never leads to running the function: the caller replays a stored result or stops.
    """

    clock = retry_clock(policy)
    while True:
        if draining() or exit_requested():
            return False
        remaining = not_before - clock.time()
        if remaining <= 0:
            return renew_bill(bill)
        if not renew_bill(bill):
            return False
        step = _backoff_slice(remaining, bill)
        if step > 0:
            clock.sleep(step)


async def wait_owned_async(policy: Retry, not_before: float, bill: Bill | None) -> bool:
    """``wait_owned`` on an event loop, each renewal off the loop (``off_loop``)."""

    if policy._clock is not None:
        return wait_owned(policy, not_before, bill)
    while True:
        if draining() or exit_requested():
            return False
        remaining = not_before - time.time()
        if remaining <= 0:
            return await off_loop(renew_bill, bill)
        if not await off_loop(renew_bill, bill):
            return False
        step = _backoff_slice(remaining, bill)
        if step > 0:
            await asyncio.sleep(step)


class Bill:
    def __init__(
        self,
        ledger: SpendLedger,
        row_id: int | None,
        token: str,
        estimate: float,
        key: str,
        hold: bool = False,
        *,
        run_id: str = "",
        name: str = "",
        lease: float | None = None,
    ) -> None:
        self.ledger = ledger
        # How long the hold lasts between renewals: the tool's ``lease_seconds``, else the
        # process default.
        self.lease = tool_lease_seconds() if lease is None else lease
        self.closed = False
        self.row_id = row_id
        self.token = token
        self.estimate = estimate
        self.key = key
        self.hold = hold
        self.run_id = run_id
        self.name = name
        self.pid = os.getpid()
        # True from the start of the function's body until it raises: what it spent is unknown
        # meanwhile, so a stop keeps the row (``release_stopped``).
        self.spending = False
        # True once a renewal before the call found no room under the caps.
        self.refused = False
        # True when the row was one an earlier call left reserved and never settled or
        # released: that call's process stopped inside the step.
        self.reclaimed = False

    def forked(self) -> bool:
        """True in a child ``os.fork`` made after this bill was opened."""

        return self.pid != os.getpid()


def cost_dollars(amount: float) -> float:
    return dollars(amount, "a tool cost", zero_ok=True)


def estimate_cost(cost: CostEstimate | None, args: ToolArgs, kwargs: ToolKwargs) -> float | None:
    if cost is None:
        return None
    amount = cost(args, kwargs) if callable(cost) else cost
    return cost_dollars(amount)


def reserve_tool(
    state: ToolRun,
    key: str,
    name: str,
    estimate: float | None,
    *,
    lease: float | None = None,
    spend_cap: float | None = None,
    policy: Policy | None = None,
) -> Bill:
    """Reserve ``estimate``, or reclaim the row a crash left reserved.

    A row settled on time for this key is a stored result's charge and is not reserved again.
    A late bill is a run whose result was never stored, so the run about to start reserves its
    own row. A live reservation raises ``LeaseHeld``. Never reached once a tool result is stored.
    ``lease`` is the tool's ``lease_seconds`` and ``spend_cap`` its own cap, None for neither.

    A priced tool is held to the account cap a model call in the same place is
    (``account_cap_for``): the environment's, the run's around it, and ``policy``'s, the policy
    of the tool or of the wrapped block it is in.
    """

    seconds = tool_lease_seconds() if lease is None else lease
    ledger = state.ledger()
    try:
        if estimate is None:
            return _reserve_hold(ledger, state, key, name, seconds)
        cap = _spend_cap(state, spend_cap)
        account_cap = account_cap_for(state.store, state.schema, policy=policy)
        if _paid_on_time(ledger, state.run_id, key):
            return Bill(ledger, None, "", estimate, key, lease=seconds)
        held = ledger.reserved(state.run_id, key)
        token = uuid.uuid4().hex
        stop = old_stop(state.store, state.run_id)
        left = state.left_stop
        if (
            left is not None
            and not state.parent
            and open_block_of(state.store, state.run_id) is None
        ):
            # Outside a block nothing says when the start began, so a call beside this one may
            # have stored the stop. It is over all the same when a call as dear as it fits now.
            stop = left if left.amount is not None and estimate >= left.amount else None
        if held is not None:
            row_id = held.id
            if ledger.claim(
                row_id,
                key,
                token,
                seconds,
                tool_cost=estimate,
                account_cap=account_cap,
                spend_cap=cap,
                run_id=state.run_id,
                old_stop=stop,
            ):
                bill = Bill(
                    ledger,
                    row_id,
                    token,
                    estimate,
                    key,
                    run_id=state.run_id,
                    name=name,
                    lease=seconds,
                )
                bill.reclaimed = True
                return bill
            raise LeaseHeld(key)
        try:
            row_id = ledger.reserve_within(
                account_cap=account_cap,
                spend_cap=cap,
                run_id=state.run_id,
                provider="tool",
                model=name,
                input_tokens=0,
                output_tokens=0,
                cost_usd=estimate,
                step_key=key,
                owner_token=token,
                lease_seconds=seconds,
                old_stop=stop,
            )
        except StepHeld:
            raise LeaseHeld(key) from None
        return Bill(
            ledger, row_id, token, estimate, key, run_id=state.run_id, name=name, lease=seconds
        )
    except BaseException as exc:
        ledger.close()
        if isinstance(exc, BudgetExceeded) and exc.kind == "run" and spend_cap is not None:
            # Outside a block the run's own mark keeps this cap (``_give_cap``).
            inside = state.parent or open_block_of(state.store, state.run_id) is not None
            exc._keel_own = bool(inside) and exc.limit == spend_cap
        raise


def _reserve_hold(ledger: SpendLedger, state: ToolRun, key: str, name: str, seconds: float) -> Bill:
    """One live owner for a tool that does not spend. No cap is checked."""

    token = uuid.uuid4().hex
    held = ledger.reserved(state.run_id, key)
    if held is not None:
        if not ledger.claim(held.id, key, token, seconds):
            raise LeaseHeld(key)
        if held.provider == HOLD_PROVIDER:
            bill = Bill(ledger, held.id, token, 0.0, key, hold=True, lease=seconds)
            bill.reclaimed = True
            return bill
        # Release the leftover priced estimate at zero, then take a hold of our own.
        ledger.release(held.id, owner_token=token)
    try:
        row_id = ledger.reserve_within(
            account_cap=math.inf,
            spend_cap=math.inf,
            run_id=state.run_id,
            provider=HOLD_PROVIDER,
            model=name,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            step_key=key,
            owner_token=token,
            lease_seconds=seconds,
        )
    except StepHeld:
        raise LeaseHeld(key) from None
    return Bill(ledger, row_id, token, 0.0, key, hold=True, lease=seconds)


def _spend_cap(state: ToolRun, own: float | None = None) -> float:
    """The cap a priced tool reserves against: the wrapped block's, then a plain ``wrap``'s,
    and never more than the tool's own ``spend_cap=`` (``own``).

    A plain ``wrap``'s cap (``{run}:wrapped_cap``) counts only in a run ``run()`` never started,
    as in ``stored_cap``, and only once a model call through it has charged the run. A tool
    called inside a ``run()`` tool step reserves against that run's ``spend_cap``; a run given
    none (``spend_cap=None``) is held to the tool's own cap, the account's and the tenant's.
    """

    db, run = state.db(), state.run_id
    cap = cap_mark(db, f"{run}:wrap_cap")
    started = db.fetchone("SELECT 1 FROM idempotency WHERE key = ?", (f"{run}:spend_cap",))
    if cap is None and started is None:
        cap = cap_mark(db, f"{run}:wrapped_cap")
    if cap is None and state.parent:
        cap = cap_mark(db, f"{run}:spend_cap")
        if cap is None and own is None:
            return math.inf
    if own is not None:
        return own if cap is None else min(cap, own)
    if cap is None:
        missing = BudgetExceeded(
            f"run {state.run_id} has no spend cap, so a priced tool cannot reserve its cost. "
            "Give the run one before the tool runs: pass spend_cap= to durable_tool, open the "
            "run with wrap_messages or wrap_openai, or charge a model call on this run through "
            "wrap(..., spend_cap=..., run_id=...) first.",
            kind="run",
        )
        raise refused_for(missing, state.store, state.schema, state.run_id)
    return cap


def settled(ledger: SpendLedger, run_id: str, key: str) -> bool:
    return ledger.step_charged(run_id, key)


def _paid_on_time(ledger: SpendLedger, run_id: str, key: str) -> bool:
    return any(
        row.step_key == key
        and row.status == "settled"
        and not row.late_billed
        and row.provider != HOLD_PROVIDER
        for row in ledger.rows(run_id)
    )


def release_tool(bill: Bill | None) -> None:
    if bill is None or bill.row_id is None or bill.closed or bill.forked():
        return
    if bill.hold:
        release_hold(bill)
        return
    try:
        bill.ledger.release(bill.row_id, owner_token=bill.token)
    except HoldLost:
        return


def release_hold(bill: Bill | None) -> None:
    if bill is None or bill.row_id is None or bill.forked():
        return
    try:
        bill.ledger.release(bill.row_id, owner_token=bill.token)
    except HoldLost:
        return


def checkpoint_cost(saved: Stored, estimate: float) -> float:
    amount = saved.get("cost_usd")
    if isinstance(amount, (int, float)) and not isinstance(amount, bool):
        return cost_dollars(amount)
    return cost_dollars(estimate)


def settle_orphan_tool(state: ToolRun, key: str, saved: Stored) -> None:
    """Settle (or drop, for a hold) the reserved row left behind a stored tool result.

    Its worker died after it stored the result and before it settled the row. The row is
    settled at the stored cost while the token stored with the result still holds it, or once
    its lease has run out; a live row another worker claimed since is that worker's call.
    """

    owner = saved.get("owner_token")
    with state.ledger() as ledger:
        held = ledger.reserved(state.run_id, key)
        if held is None:
            return
        cost = checkpoint_cost(saved, held.cost_usd)
        ledger.settle_stored(
            held.id, owner_token=owner if isinstance(owner, str) else None, cost_usd=cost
        )


def release_failed_tool(state: ToolRun, key: str, saved: Stored) -> None:
    """Release (or drop, for a hold) the reserved row left behind a stored tool failure.

    Its worker died after it stored the failure and before it released the row. The row goes
    when the failing call's token, stored with the failure, still holds it, or when its lease
    has run out; a live row another worker claimed since is that worker's call.
    """

    owner = saved.get("owner_token")
    with state.ledger() as ledger:
        held = ledger.reserved(state.run_id, key)
        if held is None:
            return
        ledger.release_failed(held.id, owner_token=owner if isinstance(owner, str) else None)


def release_stopped(bill: Bill | None) -> None:
    """Release ``bill`` after a stop that landed while its function was not running.

    A stop inside the function leaves the row held until its lease runs out, or bills a noted
    cost and releases it (``settle_stopped``).
    """

    if bill is not None and not bill.spending:
        release_tool(bill)


def settle_stopped(bill: Bill) -> None:
    """Bill the cost a function noted before it was stopped, then release its row.

    With no noted cost the row stays reserved: the function may have spent at a provider, and
    releasing would understate it. So does an unpriced hold, which a note does not apply to. A
    noted cost is billed as a failure's is (``bill_noted_failure``), so the step's own key never
    carries a settled charge without a stored result, and a resume reserves the step again
    before it runs the function.
    """

    if noted_cost() is None or bill.hold:
        return
    release_noted(bill)


def release_noted(bill: Bill | None) -> None:
    """Release ``bill`` and bill what its function noted, in one write (``release_billed``)."""

    cost = _noted(bill)
    if cost is None or bill is None or bill.row_id is None:
        release_tool(bill)
        return
    bill.ledger.release_billed(
        bill.row_id,
        owner_token=bill.token,
        run_id=bill.run_id,
        provider="tool",
        model=bill.name,
        cost_usd=cost,
        step_key=billed_key(bill.key),
    )


def _noted(bill: Bill | None) -> float | None:
    """The cost the call noted that ``bill`` has to charge, or None."""

    if bill is None or bill.hold or bill.row_id is None or bill.forked():
        return None
    return noted_cost()


def bill_noted_failure(bill: Bill | None) -> None:
    """Bill the cost a function noted before it raised, on a settled row keyed
    ``{key}#billed``.

    The step's own row is released apart from this, with the stored failure or before the next
    attempt; this row is the failed attempt's own charge, kept whatever the caps say, as a
    noted cost on success is. Where the row is released right away, ``release_noted`` does both.
    """

    cost = _noted(bill)
    if cost is None or bill is None:
        return
    bill.ledger.reserve(
        run_id=bill.run_id,
        provider="tool",
        model=bill.name,
        input_tokens=0,
        output_tokens=0,
        cost_usd=cost,
        settled=True,
        step_key=billed_key(bill.key),
    )


def store_outcome(bill: Bill, store: Callable[[Conn], bool], cost: float | None) -> bool:
    """Write the step's outcome through ``store`` and settle ``bill`` at ``cost``, or release it
    for None, in one transaction (``SpendLedger.finish``).

    False when another call's outcome was there already, and then nothing is written. A step
    another worker took over is that worker's: this call stores nothing, is billed for ``cost``
    on a row of its own, and ``HoldLost`` is raised.
    """

    assert bill.row_id is not None
    try:
        return bill.ledger.finish(
            bill.row_id,
            owner_token=bill.token,
            lease_seconds=bill.lease,
            store=store,
            cost_usd=None if bill.hold else cost,
        )
    except HoldLost:
        if cost is not None:
            bill_lost(bill, cost)
        raise


def settle_replay(bill: Bill, cost: float) -> None:
    """Settle the row ``bill`` holds at ``cost``, for a result another call stored.

    The row is the stored result's charge. One lost meanwhile is another worker's, which found
    the same result and charges it. This caller made no call of its own to bill.
    """

    if bill.row_id is None or bill.forked():
        return
    try:
        bill.ledger.settle(
            bill.row_id,
            input_tokens=0,
            output_tokens=0,
            cost_usd=cost,
            owner_token=bill.token,
        )
    except HoldLost:
        return


def bill_outrun(bill: Bill, saved: Stored, actual: float) -> None:
    """Bill a call that returned after another call stored the step's outcome first.

    The row ``bill`` holds is the stored result's charge (``settle_replay``), or is let go for
    a stored failure, which charges no row. This call is billed at ``actual`` on a ``#late``
    row of its own. An unpriced hold is let go and bills nothing.
    """

    if bill.hold:
        release_hold(bill)
        return
    if bill.row_id is None or bill.forked():
        return
    if saved.get("ok") is True:
        settle_replay(bill, checkpoint_cost(saved, bill.estimate))
    else:
        release_tool(bill)
    _bill_own_row(bill, cost_dollars(actual))


def close_bill(bill: Bill | None) -> None:
    if bill is None or bill.closed:
        return
    bill.closed = True
    if bill.forked():
        # The ledger is the parent's to close.
        return
    bill.ledger.close()


def bill_lost(bill: Bill, cost: float) -> None:
    """Bill a run that returned after its hold was lost: a row this caller owns settles late.

    The run stored no result, so a resume runs the tool again and reserves its own row: each
    run is charged. A row another caller claimed stays that caller's charge for its own run,
    so this run is billed on a row of its own keyed ``{key}#late``, inserted settled. A tool
    without ``cost=`` charges nothing.
    """

    if bill.hold or bill.row_id is None or bill.forked():
        return
    amount = cost_dollars(cost)
    if bill.ledger.settle_late(bill.row_id, owner_token=bill.token, cost_usd=amount):
        return
    _bill_own_row(bill, amount)


def _bill_own_row(bill: Bill, amount: float) -> None:
    """Bill ``amount`` on a settled row keyed ``{key}#late``, in one insert."""

    late = LateBill(
        run_id=bill.run_id,
        provider="tool",
        model=bill.name,
        step_key=late_key(bill.key),
        cost_usd=amount,
    )
    # Inside a run() model step the bill commits with that step's try.
    bill_late(bill.ledger, late, late_recorder(bill.run_id, bill.ledger))


def call_held(
    bill: Bill | None,
    fn: Callable[[], T],
    then: Callable[[T], R],
    failed: Callable[[Exception], R],
) -> R:
    """Run ``fn`` while renewing the reservation; one lost before the call raises ``HoldLost``.

    Returns ``then(value)``, or ``failed(exc)`` when ``fn`` raises. Both check that the hold is
    still this caller's in the transaction that stores the outcome (``store_outcome``). Only
    ``fn``'s own error is a failure of the tool: one from the store, before or after ``fn``, is
    raised as it is, and the step has no outcome on record. A stop inside ``fn`` bills a noted
    cost and releases the row, or leaves it reserved (``settle_stopped``).
    """

    if bill is None or bill.row_id is None:
        try:
            value = fn()
        except (HoldLost, StoreUnavailable):
            raise
        except Exception as exc:
            return failed(exc)
        return then(value)
    if not _renew_to_call(bill, bill.row_id):
        raise HoldLost(bill.row_id)
    with bill.ledger.holding(bill.row_id, bill.token, bill.lease):
        bill.spending = True
        try:
            value = fn()
        except STOPS:
            settle_stopped(bill)
            raise
        except (HoldLost, StoreUnavailable):
            raise
        except Exception as exc:
            if bill.refused:
                raise
            bill.spending = False
            error = exc
        else:
            return then(value)
    return failed(error)


async def call_held_async(
    bill: Bill | None,
    body: Callable[[], Awaitable[T]],
    then: Callable[[T], R],
    failed: Callable[[Exception], R],
) -> R:
    """``call_held`` for an ``async def`` tool, with every store call off the event loop.

    Returns ``then(value)``, or ``failed(exc)`` when ``body`` raises. The hold is renewed on
    the ledger's renewal thread while ``body`` runs, and the renewal before it runs on Keel's
    own thread pool (``off_loop``): a renewal that waits for the store's write lock, or for a
    renewal already sent, blocks a thread and never the loop. ``then`` is one call on that
    pool, sent as ``body`` returns, so a cancel that lands after it returned cannot keep its
    result from being stored and settled. ``failed`` is one call there too. A cancel inside
    ``body`` bills a noted cost and releases the row, off the loop, or leaves it reserved
    (``settle_stopped``).

    In a child ``os.fork`` made inside ``body`` nothing goes to the pool: an error is raised
    as it is, and ``then`` runs in place, where it writes nothing.
    """

    if bill is None or bill.row_id is None:
        try:
            value = await body()
        except (HoldLost, StoreUnavailable):
            raise
        except Exception as exc:
            if bill is not None and bill.forked():
                raise
            return await off_loop(failed, exc)
        if bill is not None and bill.forked():
            return then(value)
        return await off_loop(then, value)
    lease = bill.lease
    ledger, row_id, token = bill.ledger, bill.row_id, bill.token
    if not await off_loop(_renew_to_call, bill, row_id):
        raise HoldLost(row_id)
    with ledger.holding(row_id, token, lease):
        bill.spending = True
        try:
            value = await body()
        except STOPS:
            if not bill.forked():
                await off_loop(settle_stopped, bill)
            raise
        except (HoldLost, StoreUnavailable):
            raise
        except Exception as exc:
            if bill.refused:
                raise
            bill.spending = False
            if bill.forked():
                raise
            error = exc
        else:
            if bill.forked():
                return then(value)
            return await off_loop(then, value)
    return await off_loop(failed, error)
