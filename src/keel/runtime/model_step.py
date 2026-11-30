"""Run a model step: reserve its spend, call the model under a heartbeat, checkpoint, settle.

The reservation is written before the call and carries an owner token and a lease. While the call
runs, a heartbeat renews the lease and the run's open mark. The reply is checkpointed before its
row is settled, so the store, not the spend row, is what a resume replays: a crash after the
checkpoint leaves a row the next start settles without calling the model again. A crash before it
leaves the reserved row: the next start waits out its lease, then supersedes it under the same step
key, so a step is charged once.
"""

from __future__ import annotations

import contextlib
import itertools
import math
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, NoReturn, TypeVar

from keel.api import ReplyText, Step, StepInput
from keel.errors import BudgetExceeded, Fenced, LeaseHeld
from keel.llm.step_bind import CLIENT_REPLY, LiveStep, current_late_try, late_recorder
from keel.llm.step_bind import bind as bind_live
from keel.llm.step_bind import reset as reset_live
from keel.runtime import control
from keel.runtime.control import control_kwargs, done_guard, fence_for, renew_open_in
from keel.runtime.credentials import known_secrets, scrub_result
from keel.runtime.drain import Drained, draining, exit_requested, grace_expired
from keel.spend.caps import bound_tenant_cap
from keel.spend.ledger import HoldLost, LateBill, SpendLedger, StepHeld, bill_late
from keel.store.db import Store
from keel.store.idempotency import Idempotency, OnceResult, WriteGuard
from keel.store.renewal import lock_wait_until
from keel.store.traces import TraceLog

if TYPE_CHECKING:
    from keel.runtime.run import PromptModel, RunConfig


T = TypeVar("T")

_MODEL: ContextVar[_StepModel | None] = ContextVar("keel_run_model", default=None)


class RunCrash(BaseException):
    """Test seam for a crash between a reservation and its settle.

    A ``BaseException``, so the runner neither releases the row nor marks the run finished.
    """


def current_model() -> _StepModel:
    """Return the current model step's client, where each ``complete`` reserves ``call_cost``.

    Set only inside a model step run with an ``llm``; a reply that never calls it
    still reserves once around the whole step. Raises ``RuntimeError`` outside such a step.
    """

    client = _MODEL.get()
    if client is None:
        raise RuntimeError(
            "current_model() is only available inside a model step whose config has an llm"
        )
    return client


def run_model_step(
    app: RunConfig,
    ledger: SpendLedger,
    traces: TraceLog,
    idem: Idempotency,
    run_id: str,
    key: str,
    step: Step,
    inp: StepInput,
) -> OnceResult:
    if app.llm is not None:
        return _metered_model_step(app, app.llm, ledger, traces, idem, run_id, key, step, inp)
    guard = done_guard(run_id)
    try:
        row_id, claimed, cost, token = _reserve(app, ledger, run_id, key, step, guard)
    except (LeaseHeld, BudgetExceeded):
        # Another worker stored the step after the caller's check: replay it.
        stored = _replay_stored(idem, ledger, run_id, key)
        if stored is not None:
            return OnceResult(value=stored, replayed=True)
        raise
    stored = _replay_stored(idem, ledger, run_id, key, fresh=None if claimed else (row_id, token))
    if stored is not None:
        return OnceResult(value=stored, replayed=True)
    if claimed:
        row_id, cost, token = _supersede(app, ledger, run_id, key, step, row_id, token, guard)
    if _dying(step.name, "before_reply", False):
        raise RunCrash("before_reply")
    text, settled_live = _reply_held(
        app, ledger, traces, idem, run_id, key, step, row_id, token, cost, inp
    )
    if settled_live:
        live_result = idem.once(key, lambda conn: {"text": str(text)})
        _stop_past_grace(run_id)
        return live_result
    result = _store_then_settle(
        app, ledger, traces, idem, run_id, key, step, row_id, token, cost, str(text)
    )
    _stop_past_grace(run_id)
    if _dying(step.name, "after_settle", False):
        raise RunCrash("after_settle")
    if _dying(step.name, "settle_raises", False):
        raise RuntimeError("settle")
    return result


def _store_then_settle(
    app: RunConfig,
    ledger: SpendLedger,
    traces: TraceLog,
    idem: Idempotency,
    run_id: str,
    key: str,
    step: Step,
    row_id: int,
    token: str,
    cost: float,
    text: str,
    *,
    first: bool = True,
) -> OnceResult:
    """Checkpoint a paid call's reply, then settle its row.

    The stored reply proves the call was made, so a worker that dies between the two leaves a
    row the next start settles (``settle_orphan``) and replays the reply without calling the
    model again. ``once`` inserts only an absent key, so the first stored reply wins. A
    checkpoint the run's fence refuses still bills the call.
    """

    try:
        result = idem.once(key, lambda conn: {"text": text})
    except BaseException:
        _settle(app, ledger, run_id, step, cost, row_id, token, stored=False)
        raise
    if first and _dying(step.name, "before_settle", False):
        raise RunCrash("before_settle")
    if not _settle(app, ledger, run_id, step, cost, row_id, token, stored=True):
        _fenced(traces, run_id, key, step)
        raise Fenced(key)
    return result


def _store_lost(
    app: RunConfig,
    ledger: SpendLedger,
    traces: TraceLog,
    idem: Idempotency,
    run_id: str,
    key: str,
    step: Step,
    row_id: int,
    token: str,
    cost: float,
    text: Any,
) -> NoReturn:
    """A call that returned after its lease ran out: bill it late, then fence.

    A row this worker still holds becomes the late bill, and the reply is stored after it (the
    first stored wins), so a resume replays the reply the bill paid for instead of calling the
    model again. A row another worker took is that worker's: the call is billed on a ``#late``
    row and stores nothing, so the worker that holds the step stores its own reply.
    """

    if ledger.settle_late(row_id, cost_usd=cost, owner_token=token):
        idem.once(key, lambda conn: {"text": str(text)})
    else:
        _count_lost_call(ledger, app, run_id, step, cost, row_id=row_id, owner_token=token)
    _fenced(traces, run_id, key, step)
    raise Fenced(key)


def _replay_stored(
    idem: Idempotency,
    ledger: SpendLedger,
    run_id: str,
    key: str,
    *,
    fresh: tuple[int, str] | None = None,
) -> dict[str, Any] | None:
    """The reply stored under ``key``, its row settled, or None when none is stored.

    ``fresh`` is ``(row_id, token)`` of a reservation this worker made after the caller's
    check: another worker stored the call meanwhile, so it is released. A row this worker
    claimed is the stored call's and is settled.
    """

    stored = idem.completed(key)
    if stored is None:
        return None
    if fresh is not None:
        _release(ledger, *fresh)
    settle_orphan(ledger, run_id, key)
    return stored


def settle_orphan(ledger: SpendLedger, run_id: str, key: str) -> None:
    """Settle the reserved row a stored model call left behind, whoever holds it.

    The checkpoint is written before the settle, so it proves the call was made and paid for:
    a worker that died between the two, or whose lease ran out, left the row reserved.
    """

    held = ledger.reserved(run_id, key)
    if held is not None:
        ledger.settle_stored(
            held.id, owner_token=None, cost_usd=held.cost_usd, any_owner=True, late=False
        )


def _reply_held(
    app: RunConfig,
    ledger: SpendLedger,
    traces: TraceLog,
    idem: Idempotency,
    run_id: str,
    key: str,
    step: Step,
    row_id: int,
    token: str,
    cost: float,
    inp: StepInput,
) -> tuple[str, bool]:
    """Call ``reply`` under the hold; True means live model calls inside it settled the usage."""

    live = LiveStep(
        store=app.store,
        run_id=run_id,
        step_name=step.name,
        spend_cap=_spend_cap(app),
        lease_seconds=app.lease_seconds,
        account_cap=app.operator_cap,
        schema=app.schema,
        policy=app.policy,
        tenant_cap=bound_tenant_cap(),
        db=traces.store,
        ledger=ledger,
        inherit=app.thread_hook,
        fence=fence_for(run_id),
        late_try=current_late_try(),
    )
    # Only a function the caller wrote can start a thread inside the step; Keel calls a
    # client itself, so a step whose model is a client leaves ``threading`` alone.
    reply = app.model_for(step).reply
    live_token = bind_live(live, install=not getattr(reply, CLIENT_REPLY, False))
    try:
        try:
            text, lost = _call(
                app,
                ledger,
                row_id,
                token,
                lambda: _reply(app, step, inp),
                run_id=run_id,
                fence=live.fence,
                db=traces.store,
            )
        except HoldLost:
            _fenced(traces, run_id, key, step)
            raise Fenced(key) from None
        except BaseException:
            _release(ledger, row_id, token)
            raise
        text = _clean_reply(app, text)
        if lost or not ledger.renew_hold(row_id, token, app.lease_seconds):
            _store_lost(app, ledger, traces, idem, run_id, key, step, row_id, token, cost, text)
        used = live.used
        if used:
            # The live calls settled real usage, so the flat estimate is not the charge.
            _release(ledger, row_id, token)
    finally:
        reset_live(live_token)
    return text, used


def _metered_model_step(
    app: RunConfig,
    llm: PromptModel,
    ledger: SpendLedger,
    traces: TraceLog,
    idem: Idempotency,
    run_id: str,
    key: str,
    step: Step,
    inp: StepInput,
) -> OnceResult:
    """Reserve once per ``current_model().complete`` rather than once around ``reply``.

    The settle crash seams fire on the first complete, before the step is checkpointed.
    """

    client = _StepModel(app, llm, ledger, traces, run_id, key, step, idem)
    token = _MODEL.set(client)
    try:
        if _dying(step.name, "before_reply", False):
            raise RunCrash("before_reply")
        text = _clean_reply(app, _reply(app, step, inp))
    finally:
        _MODEL.reset(token)
    return idem.once(key, lambda conn: _reply_checkpoint(text))


class _StepModel:
    """The client ``current_model()`` returns; built on the step's thread.

    It keeps that start's fence, so a call from a thread, a pool or an event loop the step
    started renews the run's open mark and reserves under the done fence as the step would.
    Each call is checkpointed under ``{step}:call:{n}`` before it is settled, so a resume
    replays the calls already made.
    """

    def __init__(
        self,
        app: RunConfig,
        llm: PromptModel,
        ledger: SpendLedger,
        traces: TraceLog,
        run_id: str,
        step_key: str,
        step: Step,
        idem: Idempotency,
    ) -> None:
        self._app = app
        self._idem = idem
        self._llm = llm
        self._ledger = ledger
        self._traces = traces
        self._run_id = run_id
        self._step_key = step_key
        self._step = step
        self._fence = fence_for(run_id)
        self._guard = done_guard(run_id)
        self._calls = itertools.count(1)
        self._lock = threading.Lock()

    def complete(self, prompt: str = "") -> str:
        with self._lock:
            n = next(self._calls)
        app, ledger, run_id, step = self._app, self._ledger, self._run_id, self._step
        call_key = f"{self._step_key}:call:{n}"
        stored = _replay_stored(self._idem, ledger, run_id, call_key)
        if stored is None:
            row_id, claimed, cost, token = _reserve(
                app, ledger, run_id, call_key, step, self._guard
            )
            fresh = None if claimed else (row_id, token)
            stored = _replay_stored(self._idem, ledger, run_id, call_key, fresh=fresh)
        if stored is not None:
            return str(stored.get("text") or "")
        if claimed:
            row_id, cost, token = _supersede(
                app, ledger, run_id, call_key, step, row_id, token, self._guard
            )
        try:
            text, lost = _call(
                app,
                ledger,
                row_id,
                token,
                lambda: self._llm.complete(prompt),
                run_id=run_id,
                fence=self._fence,
                db=self._traces.store,
            )
        except HoldLost:
            _fenced(self._traces, run_id, self._step_key, step)
            raise Fenced(self._step_key) from None
        except BaseException:
            _release(ledger, row_id, token)
            raise
        full = str(_clean_reply(app, str(text)))
        if lost or not ledger.renew_hold(row_id, token, app.lease_seconds):
            _store_lost(
                app,
                ledger,
                self._traces,
                self._idem,
                run_id,
                call_key,
                step,
                row_id,
                token,
                cost,
                full,
            )
        _store_then_settle(
            app,
            ledger,
            self._traces,
            self._idem,
            run_id,
            call_key,
            step,
            row_id,
            token,
            cost,
            full,
            first=n == 1,
        )
        if n == 1 and _dying(step.name, "settle_raises", False):
            raise RuntimeError("settle")
        if n == 1 and _dying(step.name, "after_settle", False):
            raise RunCrash("after_settle")
        _stop_past_grace(run_id)
        return full


def _reply_checkpoint(text: Any) -> dict[str, Any]:
    """Keep the replay flag when ``reply`` passes a ``ReplyText`` through."""

    body: dict[str, Any] = {"text": str(text)}
    if isinstance(text, ReplyText):
        if text.replayed_without_text:
            body["replayed_without_text"] = True
    return body


def _heartbeat_now() -> float:
    """Test seam for the heartbeat clock."""

    return time.monotonic()


def _heartbeat_wait(stop: threading.Event, seconds: float) -> bool:
    """Test seam for the heartbeat sleep."""

    return bool(stop.wait(seconds))


def _renew_open_mark(db: Store, run_id: str, owner: str, fence: int, lease_seconds: float) -> None:
    """Extend the open mark on the run's open store, swallowing errors so only the spend renew
    decides lease loss."""

    try:
        renew_open_in(db, run_id, owner=owner, fence=fence, lease_seconds=lease_seconds)
    except Exception:
        return


def _mark_draining_once(
    noted: dict[str, bool],
    app: RunConfig,
    run_id: str,
    owner: str,
    fence: int,
    lease_seconds: float,
) -> None:
    """Write ``{run}:draining`` once per attempt; a stale fence writes nothing, errors are
    swallowed as in ``_renew_open_mark``."""

    if noted["drain"] or not draining():
        return
    noted["drain"] = True

    try:
        # Looked up on the module so a test can count calls by patching it.
        control.mark_draining(
            app.store,
            run_id,
            owner=owner,
            fence=fence,
            lease_seconds=lease_seconds,
            **control_kwargs(app),
        )
    except Exception:
        return


def _clean_reply(app: RunConfig, text: Any) -> Any:
    """A model reply as it is stored, replayed and passed to later steps.

    The tenant's secrets and the provider keys are redacted by value, with no pattern: the
    reply is data the task asked for. A reply that holds none comes back as it was, so a
    ``ReplyText`` keeps its flags.
    """

    said = str(text)
    clean = scrub_result(said, known_secrets(app.task.tenant_id))
    if clean == said:
        return text
    if isinstance(text, ReplyText):
        return ReplyText(clean, replayed_without_text=text.replayed_without_text)
    return clean


def _reply(app: RunConfig, step: Step, inp: StepInput) -> str:
    reply = app.model_for(step).reply
    if reply is not None:
        return reply(inp)
    return inp.goal


def _call(
    app: RunConfig,
    ledger: SpendLedger,
    row_id: int,
    token: str,
    fn: Callable[[], T],
    *,
    run_id: str,
    fence: tuple[str, int] | None,
    db: Store,
) -> tuple[T, bool]:
    """Run ``fn`` while the spend hold is renewed and a heartbeat notes a SIGTERM/SIGINT drain
    once. ``fence`` is the start's (owner, fence) for the open mark, which the heartbeat renews
    on ``db``, the run's open store.

    The hold is renewed with every other hold of ``ledger`` in one statement a beat
    (``SpendLedger.holding``), on a thread of its own: the hold decides whether the call is
    lost, so neither the open mark nor a parallel call's hold may hold it up past its lease.
    The heartbeat waits for the lock at most one beat. A zero lease, the reclaim seam, is
    renewed by the heartbeat.
    """

    if not ledger.renew_hold(row_id, token, app.lease_seconds):
        raise HoldLost(row_id)

    bound = fence
    noted = {"drain": False}
    # A fraction so a short lease still renews.
    interval = 0.05 if app.lease_seconds <= 0 else max(app.lease_seconds / 3, 0.01)
    if bound is not None:
        # Before the beat starts: its wait is bounded as the heartbeat's is, so the hold just
        # renewed is not left waiting behind a catalog lock.
        with lock_wait_until(time.monotonic() + interval):
            _mark_draining_once(noted, app, run_id, bound[0], bound[1], app.lease_seconds)
    stop = threading.Event()

    def beat(lost: threading.Event) -> None:
        started = _heartbeat_now()
        while not lost.is_set():
            if bound is not None:
                # It opens a store, whose catalog check honours this bound too.
                with lock_wait_until(time.monotonic() + interval):
                    _mark_draining_once(noted, app, run_id, bound[0], bound[1], app.lease_seconds)
            if _heartbeat_now() - started >= interval:
                started = _heartbeat_now()
                if app.lease_seconds <= 0:
                    try:
                        if not ledger.renew_hold(row_id, token, app.lease_seconds):
                            lost.set()
                            return
                    except Exception:
                        pass
                if bound is not None:
                    with lock_wait_until(time.monotonic() + interval):
                        _renew_open_mark(db, run_id, bound[0], bound[1], app.lease_seconds)
            if _heartbeat_wait(stop, min(0.05, interval)):
                return

    with ledger.holding(row_id, token, app.lease_seconds) as lost:
        thread = threading.Thread(target=beat, args=(lost,), daemon=True)
        thread.start()
        try:
            value = fn()
        finally:
            stop.set()
            thread.join(timeout=1)
    return value, lost.is_set()


def _settle(
    app: RunConfig,
    ledger: SpendLedger,
    run_id: str,
    step: Step,
    cost: float,
    row_id: int,
    token: str,
    *,
    stored: bool,
) -> bool:
    """Settle this worker's row at ``cost``; False when it lost the row and billed the call late."""

    try:
        ledger.settle(row_id, input_tokens=0, output_tokens=0, cost_usd=cost, owner_token=token)
    except HoldLost:
        _count_lost_call(
            ledger, app, run_id, step, cost, row_id=row_id, owner_token=token, stored=stored
        )
        return False
    return True


def _count_lost_call(
    ledger: SpendLedger,
    app: RunConfig,
    run_id: str,
    step: Step,
    cost: float,
    *,
    row_id: int,
    owner_token: str,
    stored: bool = False,
) -> None:
    """Bill once for a model call that ran after its token was lost.

    A row we still own becomes the late bill, so a resume cannot settle it again. When this
    call's reply is stored (``stored``), a worker that claimed the row since can only be
    replaying it: the row is taken as this call's late bill and the claimer's settle finds it
    settled, and a row another worker settled already (``settle_orphan``) is this call's
    charge. Otherwise the call adds its own late row, keyed ``{run}:{step}#late``, so only a
    try of this step charges it and the step's own key stays with the worker that took over.
    """

    if ledger.settle_late(row_id, cost_usd=cost, owner_token=owner_token):
        return
    if stored and (
        ledger.settle_late(row_id, cost_usd=cost) or ledger.row_state(row_id)[0] == "settled"
    ):
        return
    # One insert, already settled, committed with this try's event: a process that dies here
    # leaves neither a reservation nor a bill no try lists.
    bill = LateBill(
        run_id=run_id,
        provider=app.provider,
        model=app.model_for(step).name,
        step_key=f"{run_id}:{step.name}#late",
        cost_usd=cost,
    )
    bill_late(ledger, bill, late_recorder(run_id, ledger))


def _release(ledger: SpendLedger, row_id: int, token: str) -> None:
    if ledger.forked():
        # A child os.fork made inside the call: the row is the parent's.
        return
    try:
        ledger.release(row_id, owner_token=token)
    except HoldLost:
        return


def _past_grace() -> bool:
    return grace_expired() or exit_requested()


def _stop_past_grace(run_id: str) -> None:
    """Raise ``Drained`` for a call that returned after the drain grace ran out.

    Called once the call is billed and its checkpoint holds the whole reply: its row is settled
    with a copy that may be clipped, or its live calls settled their own usage. The worker that
    takes the run replays the checkpoint without calling the model.
    """

    if _past_grace():
        raise Drained(run_id, abandon=True)


_CRASH_POINTS = frozenset({"before_reply", "before_settle", "after_settle", "settle_raises"})


_crash: tuple[str, str | None] | None = None


@contextlib.contextmanager
def _crash_at(point: str | None, step: str | None = None) -> Iterator[None]:
    """Test seam: crash runs in this block at ``point`` (in ``step`` if named), process-wide.

    ``settle_raises`` raises ``RuntimeError`` after the settle; the other points raise
    ``RunCrash``, leaving the store as a killed process would.
    """

    global _crash
    if point is not None and point not in _CRASH_POINTS:
        raise ValueError(f"unknown crash point: {point}")
    previous = _crash
    _crash = None if point is None else (point, step)
    try:
        yield
    finally:
        _crash = previous


def _dying(step_name: str, point: str, reused: bool) -> bool:
    if reused or _crash is None or _crash[0] != point:
        return False
    return _crash[1] is None or _crash[1] == step_name


# Test seam: pauses after the claim, before the replacement reservation.
_before_supersede: Callable[[], None] | None = None


def _supersede(
    app: RunConfig,
    ledger: SpendLedger,
    run_id: str,
    step_key: str,
    step: Step,
    row_id: int,
    owner_token: str,
    guard: WriteGuard | None,
) -> tuple[int, float, str]:
    """Replace a claimed row whose call stored nothing, in one transaction.

    The crashed try's reservation is released: the step is charged once, for the try that
    stores its reply.
    """

    hook = _before_supersede
    if hook is not None:
        hook()
    token = uuid.uuid4().hex
    try:
        new_id = _reserve_new(
            app, ledger, run_id, step_key, step, guard, token, (row_id, owner_token)
        )
    except HoldLost:
        raise LeaseHeld(step_key) from None
    return new_id, app.call_cost_for(step), token


def _spend_cap(app: RunConfig) -> float:
    return math.inf if app.run_cap is None else app.run_cap


def _reserve(
    app: RunConfig,
    ledger: SpendLedger,
    run_id: str,
    step_key: str,
    step: Step,
    guard: WriteGuard | None,
) -> tuple[int, bool, float, str]:
    """Reserve one call of ``step_key``, or claim a row an earlier try left reserved.

    Returns ``(row_id, claimed, cost, token)``. A new reservation raises ``Fenced`` and
    reserves nothing when a later start overtook this one and finished the run (``guard``,
    the start's ``done_guard``), so a stale start sends no further paid call.
    """

    token = uuid.uuid4().hex
    account = app.operator_cap if app.operator_cap is not None else math.inf
    held = ledger.reserved(run_id, step_key)
    if held is not None:
        if ledger.claim(
            held.id,
            step_key,
            token,
            app.lease_seconds,
            account_cap=account,
            spend_cap=_spend_cap(app),
            run_id=run_id,
        ):
            return held.id, True, held.cost_usd, token
        raise LeaseHeld(step_key)
    row_id = _reserve_new(app, ledger, run_id, step_key, step, guard, token)
    return row_id, False, app.call_cost_for(step), token


def _reserve_new(
    app: RunConfig,
    ledger: SpendLedger,
    run_id: str,
    step_key: str,
    step: Step,
    guard: WriteGuard | None,
    token: str,
    replacing: tuple[int, str] | None = None,
) -> int:
    account = app.operator_cap if app.operator_cap is not None else math.inf
    try:
        return ledger.reserve_within(
            account_cap=account,
            spend_cap=_spend_cap(app),
            run_id=run_id,
            provider=app.provider,
            model=app.model_for(step).name,
            input_tokens=0,
            output_tokens=0,
            cost_usd=app.call_cost_for(step),
            step_key=step_key,
            owner_token=token,
            lease_seconds=app.lease_seconds,
            guard=guard,
            replacing=replacing,
        )
    except StepHeld:
        raise LeaseHeld(step_key) from None


def _fenced(traces: TraceLog, run_id: str, key: str, step: Step) -> None:
    traces.record(
        trace_id=run_id,
        span_id=f"{key}:fenced",
        parent_id=f"{run_id}:run",
        kind="model",
        name=step.name,
        status="fenced",
        detail="owner token",
    )
