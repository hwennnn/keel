"""Composable model middleware and the one-line ``wrap`` path.

A call enters the first middleware in the list, reaches the model inside the last, and
comes back out in reverse::

    cap → retry → checkpoint → trace → model

The cap sits outside retry so every attempt shares one reservation. A failed call is
released only when it provably cost nothing; any other failure is billed at its estimate,
so no reservation is left held. Checkpoint stores a call under ``{run_id}:{step}``
only when the request names a ``step``; that row is the durable provider result, usage
included. It is written before the settle on purpose: a crash between the two leaves the
reservation, and the resume replays the checkpoint, skips the model, and settles that usage
once. The opposite order would bill a result the next process cannot replay, and because a
settled row does not block a new reservation it could charge the step twice. Trace writes one
span per attempt.

``wrap`` always installs that chain and requires a spend cap. ``wrap_model`` takes the ordered
list, and its ``spend_cap=None`` is the only way to omit the cap (it logs that the cap is off).

The model may be an object with ``complete`` or a callable. OpenAI- or Anthropic-shaped
returns are read by ``llm/adapters.py``, which never imports the provider SDKs.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import math
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, TypedDict

from keel._checks import as_dollars, check_lease, dollars
from keel.errors import BudgetExceeded, LeaseHeld, StepMismatch, UnknownPrice, WrapError
from keel.llm.adapters import (
    ProviderCompletion,
    anthropic_completion,
    openai_completion,
    price_tokens,
    refuse_cut_empty,
)
from keel.llm.counts import counts_missing, reported_count
from keel.llm.fake import FakeLLM
from keel.llm.retry_policy import Clock, RetryPolicy
from keel.llm.step_bind import current, late_recorder
from keel.llm.types import (
    Completion,
    CompletionRequest,
    Middleware,
    Model,
    Next,
    call_model,
    same_request,
)
from keel.policy import Policy
from keel.runtime.control import (
    TENANT_CAP,
    WRAPPED_CAP,
    done_guard,
    record_cap,
    record_loop_run,
    refuse_new_dots,
    refuse_other_schema,
)
from keel.runtime.held import held_step, moment
from keel.runtime.keys import check_run_id
from keel.runtime.loop_limits import NO_LIMITS, check_turn, loop_limits
from keel.runtime.permissions import resolve_tenant_cap
from keel.runtime.tool_run import (
    RunScope,
    ToolRun,
    ToolRunScope,
    old_stop,
    paying_place,
    stopping,
)
from keel.spend.caps import (
    billed_past_cap,
    bind_tenant_cap,
    naming_caps,
    no_window,
    refused_for,
    reset_tenant_cap,
)
from keel.spend.guard import (
    LooseCall,
    SpendGuard,
    account_cap_for,
    estimate_input_tokens,
    max_output_tokens,
)
from keel.spend.ledger import (
    INSIDE,
    HoldLost,
    LateBill,
    ModelCall,
    OldStop,
    SpendLedger,
    StepHeld,
    bill_late,
    billed_key,
    estimate_key,
    late_key,
)
from keel.spend.pricing import FAKE, require_price
from keel.store.db import Store, open_store
from keel.store.dialect import is_postgres
from keel.store.forks import working
from keel.store.idempotency import WriteGuard
from keel.telemetry import hooks as telemetry
from keel.wrappers.sends import charged, entering, last_try_unsent, stop_watching, watch
from keel.wrappers.store_layers import (
    LEASE_SECONDS,
    Asked,
    Beside,
    CheckpointLayer,
    StoredFor,
    StoredForAnotherRequest,
    TraceLayer,
    TurnHold,
    _run_secrets,
    _same_database,
    beside,
    checkpoint,
    checkpoint_key,
    checkpoint_owner,
    note_asked,
    note_failed_try,
    read_checkpoint,
    replayed,
    stored_for,
    superseded,
    trace,
    turn_hold,
)

logger = logging.getLogger(__name__)

# The names a caller imports from here. ``checkpoint`` and ``trace`` are defined in
# ``keel.wrappers.store_layers`` and listed so that a strict type checker lets them through.
__all__ = [
    "REQUIRED",
    "CapLayer",
    "CheckpointLayer",
    "Required",
    "RetryLayer",
    "TraceLayer",
    "WrappedModel",
    "cap",
    "checkpoint",
    "retry",
    "trace",
    "wrap",
    "wrap_model",
]


class Required:
    """The type of ``REQUIRED``, the default of ``wrap_model(spend_cap=...)``.

    ``REQUIRED`` means the caller left ``spend_cap`` out, which is allowed only when the
    middleware list has a ``cap()`` layer. Pass a number of dollars, or ``None`` to turn the
    cap off. You never pass ``REQUIRED`` yourself.
    """

    def __repr__(self) -> str:
        return "REQUIRED"


REQUIRED = Required()
_ledger: ContextVar[SpendLedger | None] = ContextVar("keel_ledger", default=None)
_row: ContextVar[int | None] = ContextVar("keel_row", default=None)
# The charged call whose model is being asked, for a call that model's client makes of its own.
_in_flight: ContextVar[_InFlight | None] = ContextVar("keel_in_flight", default=None)
_spend_cap: ContextVar[float | None] = ContextVar("keel_spend_cap", default=None)
_account: ContextVar[float] = ContextVar("keel_account", default=math.inf)
_provider_cap: ContextVar[float | None] = ContextVar("keel_provider_cap", default=None)
# Set by the cap layer around a keyed turn: keeps a failed try of it (``note_failed_try``).
_failed_try: ContextVar[Callable[[BaseException], None] | None] = ContextVar(
    "keel_failed_try", default=None
)
# The tries one call may make, when the caller knows it per call (a Pydantic AI run's own
# ``max_retries``): ``RetryLayer`` reads it in place of its policy's ``max_attempts``.
call_attempts: ContextVar[int | None] = ContextVar("keel_call_attempts", default=None)


class CapLayer:
    """Reserve before the inner call and settle after it.

    A failed call is released only when it provably cost nothing; any other failure is billed
    at its estimate, since the provider may have billed it.

    A retry re-entering the layer reuses the open reservation, and a checkpoint replay
    releases its new reservation so a stored answer is not charged again.
    """

    name = "cap"

    def __init__(
        self,
        amount: float | None = None,
        *,
        store: str | os.PathLike[str] | SpendLedger | None = None,
        policy: Policy | None = None,
        run_id: str | None = None,
        cap_names: tuple[str, str] = ("Policy.account_cap", "spend_cap"),
    ) -> None:
        self.amount = None if amount is None else _check_spend_cap(amount)
        # What a refusal calls the caps, unless a run() step already named them. An account cap
        # goes by where it was given (``account_cap_for``) instead.
        self.cap_names = cap_names
        self.store = store
        # Where a charged step's stored completion is read when ``store`` is a ledger, which
        # holds none: the open store a run() step hands its wrapper.
        self.completions: Store | None = None
        self.policy = policy
        self.run_id = run_id
        self.schema: str | None = None
        self.lease_seconds = LEASE_SECONDS
        self.ledger: SpendLedger | None = None
        self.guard: SpendGuard | None = None
        # Store the cap each run's first reservation is checked against, so reports show it;
        # the store keeps the smallest of any wrapper's. Off for a run() step's wrapper: run()
        # stores the run's own cap.
        self.records_cap = True
        # ``max_turns`` and the other loop limits ``wrap`` was given; only ``max_turns`` is
        # this layer's to check.
        self.limits = NO_LIMITS
        # The account cap of the ``run()`` step this wraps for (``wrap_step(account_cap=)``),
        # held beside the policy's; a ``Cap`` keeps its window.
        self.account_cap: float | None = None
        # A ``live_complete`` call: its caller gets a text and no ``Completion`` to hand on, and
        # it is no turn.
        self.live = False
        self._recorded: set[str] = set()
        self._model: _Adapted | None = None
        # The wrapped model this layer is the cap of.
        self._owner: WrappedModel | None = None
        self._ready = False
        self._opened_ledger = False

    def bind(
        self,
        *,
        spend_cap: float | None,
        store: str | os.PathLike[str] | SpendLedger | None,
        policy: Policy | None,
        run_id: str,
        lease_seconds: float = LEASE_SECONDS,
        schema: str | None = None,
    ) -> None:
        if self.amount is None and spend_cap is not None:
            self.amount = _check_spend_cap(spend_cap)
        if self.store is None:
            self.store = store
        if self.policy is None:
            self.policy = policy
        if isinstance(store, (str, os.PathLike)) and store != "":
            self.store = store
        if run_id:
            self.run_id = run_id
        self.schema = schema
        self.lease_seconds = lease_seconds
        if self.amount is None:
            raise WrapError(
                "middleware.cap() has no amount. Pass spend_cap= to wrap or wrap_model, "
                "or construct middleware.cap(amount=0.50). "
                "wrap_model(..., spend_cap=None) is the only way to omit the cap."
            )

    def open(self, model: _Adapted) -> None:
        self._model = model
        if self._ready:
            return
        if self.amount is None or self.run_id is None:
            raise WrapError(
                "middleware.cap() is not configured. "
                "Pass spend_cap= and store= to wrap or wrap_model."
            )
        self.ledger = _open_ledger(self.store, self.policy, schema=self.schema)
        self._opened_ledger = self.ledger is not self.store
        openai = 0.0
        # The store the run is in: a cap the run or the server around it was given is for that.
        given = self.store
        account = account_cap_for(
            given.path if isinstance(given, SpendLedger) else given,
            given.schema if isinstance(given, SpendLedger) else self.schema,
            policy=self.policy,
            argument=self.account_cap,
        )
        if self.policy is not None:
            openai = self.policy.provider_caps.get("openai", 0.0)
        self.guard = SpendGuard(
            self.ledger,
            account_cap=account,
            spend_cap=self.amount,
            max_output_tokens=_max_output(model),
            openai_cap=openai,
        )
        self._ready = True

    def close(self) -> None:
        """Close the ledger this layer opened; a ``SpendLedger`` passed as ``store`` stays open.

        The layer can be opened again afterwards.
        """

        if self.ledger is not None and self._opened_ledger:
            self.ledger.close()
        self.ledger = None
        self.guard = None
        self._opened_ledger = False
        self._ready = False

    def pays(self) -> tuple[ToolRun, float] | None:
        """The run this layer charges and its cap, for ``live_complete``."""

        given = self.store
        if given is None or not self.run_id or self.amount is None:
            return None
        # For ``store=":memory:"`` the ledger this layer opened: no path opens it a second time.
        mine = self.ledger if str(given) == ":memory:" else None
        ledger = given if isinstance(given, SpendLedger) else mine
        run = ToolRun(
            str(given if ledger is None else ledger.path),
            self.run_id,
            scope=RunScope(policy=self.policy),
            schema=self.schema if ledger is None else ledger.schema,
        )
        if ledger is not None and run.store == ":memory:":
            run.in_memory = ledger
        return run, self.amount

    def charges_as(self, other: CapLayer) -> bool:
        """True when both layers charge one run in one ledger."""

        mine, its = self.ledger, other.ledger
        if mine is None or its is None or self.run_id != other.run_id:
            return False
        return _same_database(mine, its)

    def _completions(self) -> str | os.PathLike[str] | Store | SpendLedger | None:
        return self.completions if self.completions is not None else self.store

    async def __call__(self, request: CompletionRequest, nxt: Next) -> Completion:
        around = _in_flight.get()
        if around is not None and around.is_this_call(self, request):
            # Charged by the wrapper around this one, which reserves once for both.
            asks = None if self._model is None else _asked_next(self._model.model)
            token = _in_flight.set(replace(around, asks=asks))
            try:
                return await nxt(request)
            finally:
                _in_flight.reset(token)
        try:
            with naming_caps(self.cap_names, outer_wins=True):
                completion = await self._charge(request, nxt)
            if not self.live and around is not None and around.layer.charges_as(self):
                around.hold.inner.append(completion)
            return completion
        except (BudgetExceeded, LeaseHeld) as refused:
            if self.policy is not None and self.policy.ledger and refused._keel_refused is not None:
                # The spend is in a second database, and the call was still this run's.
                given = self.store
                store = given.path if isinstance(given, SpendLedger) else given
                schema = given.schema if isinstance(given, SpendLedger) else self.schema
                refused_for(refused, store, schema, self.run_id or "")
                if isinstance(refused, BudgetExceeded):
                    refused._keel_apart = True
            raise

    async def _charge(self, request: CompletionRequest, nxt: Next) -> Completion:
        if (
            self.ledger is None
            or self.guard is None
            or self.amount is None
            or self.run_id is None
            or self._model is None
        ):
            raise WrapError(
                "middleware.cap() is not open. Pass store= to wrap or wrap_model, "
                "a SQLite path or a database URL."
            )
        opened = _Opened(self.ledger, self.guard, self.amount, self.run_id, self._model)
        hold = self._reserve(request, opened)
        if isinstance(hold, Completion):
            telemetry.event("model.replayed")
            return hold
        pid = os.getpid()
        noting = _failed_try.set(self._try_noter(hold.step_key))
        sends, watching = watch()
        made_in = (current(), *paying_place())
        digest = getattr(request, "request_hash", None)
        asks = _asked_next(opened.model.model)
        in_flight = _in_flight.set(
            _InFlight(self, hold, asks, made_in, digest, around=_in_flight.get())
        )
        with _bound(opened.ledger, hold, self.lease_seconds) as turn:
            try:
                if turn is None:
                    # A loose call has no lease: the ledger marks its reservation live while
                    # ``hold.alive`` lives (``keep_loose``), so a long call is never listed as
                    # stuck, and one that ends any other way stops being renewed.
                    completion, kept = await nxt(request), True
                else:
                    completion, kept = await _call_while_held(turn, nxt, request)
            except StoredForAnotherRequest as mismatch:
                if os.getpid() == pid:
                    self._bill_stored(opened, hold, mismatch.completion)
                raise
            except (asyncio.CancelledError, Exception) as exc:
                # In a child os.fork made during the call the row is the parent's, and the
                # child's own error is raised as it is. A call that provably cost nothing is
                # released: nothing was sent, or every try that was sent got an error answer
                # the provider does not bill. Any other end (a timeout or a cancel after the
                # request left, a connection lost mid-call, an error after the answer) settles
                # at the full estimate, since the provider may have billed it.
                if os.getpid() == pid:
                    if sends.unbilled(exc):
                        _release_if_reserved(opened.ledger, hold.row_id, hold.token)
                    elif (
                        not opened.ledger.bill_unknown(hold.row_id, owner_token=hold.token)
                        and hold.token is not None
                        and opened.ledger.row_state(hold.row_id)[1] != hold.token
                    ):
                        # Another worker holds the row: the estimate goes on one of its own.
                        key = estimate_key(hold.step_key, hold.row_id)
                        usage = hold.estimate_in, hold.estimate_out, hold.estimate_usd
                        _bill_apart(opened, hold, key, usage)
                raise
            finally:
                _failed_try.reset(noting)
                stop_watching(watching)
                hold.ended.set()
                _in_flight.reset(in_flight)
            if turn is not None and turn.settled:
                return completion
            # A retry that replays a reply another worker stored made no call to bill.
            if not kept and not replayed.get():
                return self._lost_during_call(opened, hold, completion, turn)
            return self._finish(opened, hold, request, completion, turn)

    def _try_noter(self, step_key: str | None) -> Callable[[BaseException], None] | None:
        """What keeps a failed try of the turn under ``step_key``, or None for no key."""

        store = self._completions()
        if not step_key or isinstance(store, SpendLedger) or not store:
            return None
        if not isinstance(store, (str, os.PathLike, Store)):
            return None
        return functools.partial(
            _note_failed_try, store, step_key, self.run_id or "", schema=self.schema
        )

    def _bill_stored(self, opened: _Opened, hold: _Hold, stored: Completion) -> None:
        """Bill the stored call once, as a replay of it does; a row lost meanwhile is left."""

        try:
            _finish_replay(
                opened.ledger,
                hold.row_id,
                hold.usage(stored),
                hold.token,
                run_id=opened.run_id,
                step_key=hold.step_key,
            )
        except HoldLost:
            # Another worker took the row over, and its replay settles the stored call.
            return

    def _settled_for_this_reply(self, opened: _Opened, hold: _Hold) -> bool:
        """True when the reply this call stored is the step's checkpoint and its row is settled.

        The checkpoint holds the token of the call that stored it, so it names this call
        exactly. A settled row beside it is this reply's charge: a replay of the reply settled
        it, or a ledger write that ran again after a lost connection finds its own first try
        committed. A row another worker still holds reserved is not: that worker may yet
        release it.
        """

        store = self._completions()
        if not hold.step_key or not isinstance(store, (str, os.PathLike, Store)) or store == "":
            return False
        with _opened_store(store, self.schema) as db:
            if checkpoint_owner(db, hold.step_key) != hold.token:
                return False
        return opened.ledger.row_state(hold.row_id)[0] == "settled"

    def _lost_during_call(
        self, opened: _Opened, hold: _Hold, completion: Completion, turn: TurnHold | None
    ) -> Completion:
        """Another worker took the row over: it is not touched, and the call is billed apart.

        With spend in a second database the reply can be stored before the row is lost, and a
        replay of it may have settled the row: then the call is billed, and the reply stands.
        """

        if turn is not None and turn.stored and self._settled_for_this_reply(opened, hold):
            return completion
        _bill_late(opened, hold, completion)
        raise HoldLost(
            f"spend row {hold.row_id} for step {hold.step_key!r} was lost during the model "
            "call: its lease ran out and another worker took the step over, or the row was "
            "released. The model call was made and is billed on a row of its own; its reply is "
            "not returned."
        )

    def _reserve(self, request: CompletionRequest, opened: _Opened) -> _Hold | Completion:
        """Reserve the estimate, or return the stored completion of an already charged step."""

        ledger, run_id = opened.ledger, opened.run_id
        provider = opened.model.provider
        model_name = call_model(request, opened.model.model_name)
        if self.policy is not None:
            self.policy.require_model(provider=provider, model=model_name)
        estimate_in = estimate_input_tokens(request)
        estimate_out = _reserved_output(request, opened.guard.max_output_tokens)
        provider_cap = None
        if self.policy is not None:
            provider_cap = self.policy.provider_caps.get(provider)
        charge: _Charge = {
            "account_cap": opened.guard.account_cap,
            "spend_cap": _within_policy(opened.amount, self.policy),
            "run_id": run_id,
            "provider": provider,
            "model": model_name,
            "input_tokens": estimate_in,
            "output_tokens": estimate_out,
            "cost_usd": (
                opened.model.cost(model_name, estimate_in, estimate_out)
                if opened.model.fixed_price is None
                else opened.model.fixed_price
            ),
            "provider_cap": provider_cap,
            "guard": done_guard(run_id),
            "old_stop": old_stop(str(ledger.path), run_id),
        }
        step_key = checkpoint_key(run_id, request)
        self._require_price(opened, model_name, step_key, getattr(request, "premium", ""))
        around = _in_flight.get()
        inside = self.live or (around is not None and around.is_in_run_of(self))
        if self.limits.max_turns is not None and not inside:
            # Before anything is recorded or reserved, as a cap refuses a call.
            stored = self._completions()
            check_turn(
                ledger,
                run_id,
                step_key,
                self.limits,
                lambda: _stored_completion(stored, step_key or "", schema=self.schema) is not None,
            )
        token = None
        alive = None
        if step_key is None:
            self._record_cap(run_id, charge["spend_cap"])
            alive = LooseCall()
            mark = INSIDE if inside else None
            row_id = ledger.reserve_within(**charge, owner_token=mark, keep_alive=alive)
        else:
            if ledger.step_charged(run_id, step_key):
                return _already_charged(
                    self._completions(), run_id, step_key, request, schema=self.schema
                )
            self._record_cap(run_id, charge["spend_cap"])
            token = (INSIDE if inside else "") + uuid.uuid4().hex
            try:
                row_id = _reserve_or_reclaim(
                    ledger,
                    step_key=step_key,
                    token=token,
                    lease_seconds=self.lease_seconds,
                    **charge,
                )
            except StepHeld:
                # A settled step (late bills included) is charged; a live hold that raced in
                # after the lookup is not, and the caller retries after its lease.
                if ledger.step_charged(run_id, step_key):
                    return _already_charged(
                        self._completions(), run_id, step_key, request, schema=self.schema
                    )
                raise _live_hold(ledger, run_id, step_key, self.lease_seconds) from None
        return _Hold(
            row_id,
            token,
            step_key,
            provider,
            model_name,
            estimate_in,
            estimate_out,
            charge["cost_usd"],
            charge["spend_cap"],
            charge["account_cap"],
            provider_cap,
            alive,
            inside,
        )

    def _require_price(
        self, opened: _Opened, model_name: str, step_key: str | None, premium: str
    ) -> None:
        """Raise ``UnknownPrice`` for a call that would be held at a guessed price.

        Before anything is recorded, reserved or sent. A step whose reply is stored, or which
        is already charged, is replayed and not sent, so it needs no price.
        """

        try:
            opened.model.require_price(model_name, premium)
        except UnknownPrice:
            if step_key is not None and (
                _stored_completion(self._completions(), step_key, schema=self.schema) is not None
                or opened.ledger.step_charged(opened.run_id, step_key)
            ):
                return
            raise

    def _record_cap(self, run_id: str, cap: float) -> None:
        """Store ``cap`` for the run before this layer's first reservation on it.

        Not for a call served from a step already charged: nothing is charged under ``cap``,
        and a run that stored no cap would read a cap it never ran under.
        """

        if (
            self.records_cap
            and run_id not in self._recorded
            and isinstance(self.store, (str, os.PathLike))
        ):
            record_cap(
                self.store,
                run_id,
                cap,
                kind=WRAPPED_CAP,
                schema=self.schema,
                policy=self.policy,
            )
            self._recorded.add(run_id)

    def _finish(
        self,
        opened: _Opened,
        hold: _Hold,
        request: CompletionRequest,
        completion: Completion,
        turn: TurnHold | None,
    ) -> Completion:
        """Settle the row and return the reply the caller gets, which is what a replay returns."""

        if replayed.get():
            telemetry.event("model.replayed")
            # Settle the checkpointed usage unless the step is billed, in which case only
            # this call's fresh estimate is held and gets released.
            try:
                _finish_replay(
                    opened.ledger,
                    hold.row_id,
                    hold.usage(completion),
                    hold.token,
                    run_id=opened.run_id,
                    step_key=hold.step_key,
                )
            except HoldLost:
                # The call that stored the checkpoint took the row back as its late bill.
                if opened.ledger.step_charged(opened.run_id, hold.step_key or ""):
                    return completion
                raise
            return completion
        # A takeover whose reply was not stored: the row is the stored call's charge, so it
        # settles at that call's usage, and this call is billed on a row of its own.
        stored = None
        if superseded.get() and hold.step_key:
            stored = _stored_checkpoint(self._completions(), hold.step_key, schema=self.schema)
        try:
            _settle(
                opened.ledger,
                hold.row_id,
                hold.usage(completion if stored is None else stored[0]),
                hold.token,
            )
        except HoldLost:
            return self._lost_during_call(opened, hold, completion, turn)
        if not superseded.get():
            return completion
        _bill_late(opened, hold, completion)
        if stored is None:
            raise HoldLost(
                f"spend row {hold.row_id} for step {hold.step_key!r} was taken over during the "
                "model call by a worker whose reply was stored first, and that reply could not "
                "be read. This call is billed on a row of its own; its reply is not returned."
            )
        return _stored_reply(opened, request, stored)

    def settle_replayed(
        self,
        request: CompletionRequest,
        completion: Completion,
        *,
        owner_token: str | None = None,
    ) -> None:
        """Settle the row a crash left reserved between this step's checkpoint and its settle.

        ``owner_token`` is the token stored with the checkpoint. The row settles at the stored
        usage while that token holds it, or once its lease has run out, billed late then
        (``settle_stored``); a live row under another token is a second worker's call, which
        that worker settles. A step already settled releases the leftover by the same rule
        (``release_failed``). A checkpoint stored with no token (no cap layer held the turn)
        settles its row whatever its lease or owner. A replay that finds no reserved row
        writes nothing.
        """

        if self.ledger is None or self.run_id is None:
            return
        step_key = checkpoint_key(self.run_id, request)
        if step_key is None:
            return
        held = self.ledger.reserved(self.run_id, step_key)
        if held is None:
            return
        left = next(row for row in self.ledger.rows(self.run_id) if row.id == held.id)
        if self.ledger.step_charged(self.run_id, step_key):
            if owner_token is None:
                self.ledger.release(left.id)
            else:
                self.ledger.release_failed(left.id, owner_token=owner_token)
            return
        incoming, outgoing, price = _usage(
            completion, left.model, left.input_tokens, left.output_tokens, left.cost_usd
        )
        self.ledger.settle_stored(
            left.id,
            owner_token=owner_token,
            cost_usd=price,
            tokens=(incoming, outgoing),
            any_owner=owner_token is None,
        )


@dataclass(frozen=True)
class _Opened:
    """What ``CapLayer.open`` set, checked once per call so the rest need not ask again."""

    ledger: SpendLedger
    guard: SpendGuard
    amount: float
    run_id: str
    model: _Adapted


class _Bill(TypedDict):
    """What a provider charged for a failed try, as a row that is settled at once."""

    run_id: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    step_key: str | None
    settled: bool


class _Charge(TypedDict):
    """The ``reserve_within`` arguments one call reserves with.

    ``guard`` refuses the reservation of a ``run()`` start that a later start overtook and
    finished (``done_guard``), so a stale step sends no further paid call.
    """

    account_cap: float
    spend_cap: float
    run_id: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    provider_cap: float | None
    guard: WriteGuard | None
    old_stop: OldStop | None


@dataclass(frozen=True)
class _Hold:
    row_id: int
    token: str | None
    step_key: str | None
    provider: str
    model_name: str
    estimate_in: int
    estimate_out: int
    estimate_usd: float
    spend_cap: float
    account: float
    provider_cap: float | None
    # What a loose call holds while it runs: its reservation is renewed only while this lives.
    alive: object = None
    # Whether the call is no turn of its run: a ``live_complete``, or one a turn's client makes.
    inside: bool = False
    # The replies the client got from wrapped models of its own, charged to the same run.
    inner: list[Completion] = field(default_factory=list, repr=False)
    # Set when the call has ended: a task its client started may still run, and make turns.
    ended: threading.Event = field(default_factory=threading.Event, repr=False)

    def usage(self, completion: Completion) -> tuple[int, int, float]:
        """The input tokens, output tokens and dollars ``completion`` settles this call at: none
        for a reply the client only hands on, which the run has paid for."""

        usage = self._reported(completion)
        handed_on = any(
            completion is one or (_same_reply(completion, one) and usage == self._reported(one))
            for one in self.inner
        )
        return (0, 0, 0.0) if handed_on else usage

    def _reported(self, completion: Completion) -> tuple[int, int, float]:
        return _usage(
            completion, self.model_name, self.estimate_in, self.estimate_out, self.estimate_usd
        )


def _same_reply(one: Completion, other: Completion) -> bool:
    """True when both say the same and both report their token counts, which the caller compares
    as usage. Two calls of one prompt can meet in their counts alone; a missing count says
    nothing."""

    counts = (one.input_tokens, one.output_tokens, other.input_tokens, other.output_tokens)
    return None not in counts and (one.content, one.tool_calls) == (other.content, other.tool_calls)


@contextmanager
def _bound(ledger: SpendLedger, hold: _Hold, lease_seconds: float) -> Iterator[TurnHold | None]:
    turn = None
    if hold.token is not None and hold.step_key is not None:
        turn = TurnHold(ledger, hold.row_id, hold.token, hold.step_key, lease_seconds, hold.usage)
    ledger_token = _ledger.set(ledger)
    row_token = _row.set(hold.row_id)
    run_token = _spend_cap.set(hold.spend_cap)
    account_token = _account.set(hold.account)
    provider_token = _provider_cap.set(hold.provider_cap)
    turn_token = turn_hold.set(turn)
    try:
        yield turn
    finally:
        turn_hold.reset(turn_token)
        _ledger.reset(ledger_token)
        _row.reset(row_token)
        _spend_cap.reset(run_token)
        _account.reset(account_token)
        _provider_cap.reset(provider_token)


@dataclass(frozen=True)
class _InFlight:
    """One charged call while its model is asked: what a call made in there needs to know."""

    layer: CapLayer
    hold: _Hold
    # The model asked next: the client, or the wrapped model that this one wraps.
    asks: object
    # The ``run()`` step, the block and the tool the call was made in.
    made_in: tuple[object, ...]
    digest: str | None
    # The charged call whose client made this one, if any.
    around: _InFlight | None = None

    def is_this_call(self, layer: CapLayer, request: CompletionRequest) -> bool:
        """True when ``layer`` was reached by this call and not by one its client makes: it is
        the wrapped model this one wraps, or it was asked for the same step of the same run."""

        if layer._owner is not None and self.asks is layer._owner:
            return True
        step_key = checkpoint_key(layer.run_id, request)
        return (
            step_key is not None and step_key == self.hold.step_key and self.layer.charges_as(layer)
        )

    def is_in_run_of(self, layer: CapLayer) -> bool:
        """True when ``layer`` charges the run of this call or of one around it that has not
        ended: a call made through it now is made inside a turn of that run, and is no turn."""

        return (not self.hold.ended.is_set() and self.layer.charges_as(layer)) or (
            self.around is not None and self.around.is_in_run_of(layer)
        )


def _asked_next(model: object) -> object:
    """What a call to ``model`` reaches first: the wrapped model behind a client that
    ``wrap_messages`` or ``wrap_openai`` made, for an adapter over one, else ``model``."""

    # Of the type: a ``WrappedModel`` answers with the attributes of the model it wraps.
    behind = getattr(type(model), "_behind", None)
    return (behind(model) if callable(behind) else None) or model


def turn_in_flight() -> tuple[ToolRun, float] | None:
    """For a ``live_complete`` that a model's client makes, such as a router's or a guard's: the
    run of the call in flight and its cap. None when no call is, or when a step, a block or a
    tool was opened since: that pays then."""

    turn = _in_flight.get()
    if turn is None:
        return None
    now = (current(), *paying_place())
    same = all(was is at for was, at in zip(turn.made_in, now, strict=True))
    return turn.layer.pays() if same else None


class RetryLayer:
    """Call again after a retryable failure, inside the outer layer's reservation."""

    name = "retry"

    def __init__(self, policy: RetryPolicy | None = None) -> None:
        self.policy = policy or RetryPolicy()
        # Set only by ``keel._clock.with_retry_clock``, for the tests.
        self._clock: Clock | None = None

    async def __call__(self, request: CompletionRequest, nxt: Next) -> Completion:
        # Lazy so workflow replay, which loads ``keel``, never imports the HTTP stack.
        from keel.llm.retry import charge_known, classify_failure

        pid = os.getpid()
        attempts = call_attempts.get() or self.policy.max_attempts
        # The waits between tries stop at ``total_seconds``: past it the last error is raised.
        started = self._clock.time() if self._clock is not None else time.monotonic()
        for number in range(1, attempts + 1):
            turn = turn_hold.get()
            if number > 1 and turn is not None:
                # Another call: a reservation that ran out meanwhile has to fit the caps again.
                # One that is lost sends nothing (``TurnHold.require``), but a reply the new
                # owner stored is still replayed.
                turn.gone = not turn.ledger.renew_hold(turn.row_id, turn.token, turn.lease_seconds)
            try:
                return await nxt(request)
            except Exception as exc:
                if os.getpid() != pid:
                    # A child os.fork made during the call: the call is the parent's to bill
                    # and retry, and the child gets its own error as it raised it.
                    raise
                noter = _failed_try.get()
                if noter is not None:
                    noter(exc)
                failure = classify_failure(exc)
                try:
                    recorded = _note_billed(failure.billed_usd, exc)
                except BudgetExceeded as passed:
                    raise passed from exc
                wait = self.policy.base_delay * (2 ** (number - 1))
                if failure.retry_after is not None:
                    wait = max(wait, failure.retry_after)
                now = self._clock.time() if self._clock is not None else time.monotonic()
                retrying = (
                    recorded
                    and failure.retryable
                    and number < attempts
                    and now - started + wait <= self.policy.total_seconds
                )
                if not retrying:
                    raise
                # A try sent and then timed out may have been billed: its estimate is charged
                # on a row of its own before the next try, so the cap counts every such try.
                # The last try's is charged when the cap layer ends the call. A try whose
                # client's requests are counted and that sent none owes nothing.
                if failure.billed_usd is None and not charge_known(exc) and not last_try_unsent():
                    try:
                        _note_billed(_turn_estimate(), exc, estimate=True)
                    except BudgetExceeded as passed:
                        raise passed from exc
                    finally:
                        charged()
                if wait > 0 and self._clock is not None:
                    self._clock.sleep(wait)
                elif wait > 0:
                    await asyncio.sleep(wait)
        raise WrapError("retry ended without a result or an error.")


def cap(
    amount: float | None = None,
    *,
    store: str | os.PathLike[str] | SpendLedger | None = None,
    policy: Policy | None = None,
    run_id: str | None = None,
    lease_seconds: float = LEASE_SECONDS,
) -> CapLayer:
    """Build the cap layer: reserve, then settle.

    A failed call is released only when it provably cost nothing; any other failure is billed
    at its estimate.
    """

    layer = CapLayer(amount, store=store, policy=policy, run_id=run_id)
    layer.lease_seconds = lease_seconds
    return layer


def retry(policy: RetryPolicy | None = None) -> RetryLayer:
    """Build the retry layer, which is off until ``wrap`` or the caller adds it."""

    return RetryLayer(policy)


def wrap(
    model: Model,
    *,
    spend_cap: float,
    store: str | os.PathLike[str] | SpendLedger,
    policy: Policy | None = None,
    run_id: str | None = None,
    retry_policy: RetryPolicy | None = None,
    lease_seconds: float = LEASE_SECONDS,
    schema: str | None = None,
    tenant_id: str | None = None,
    task: str | None = None,
    input: Mapping[str, Any] | None = None,
    max_turns: int | None = None,
    max_tool_calls: int | None = None,
    max_repeats: int | None = None,
) -> WrappedModel:
    """Wrap ``model`` in cap, retry, checkpoint and trace; the cap cannot be omitted.

    ``store`` holds the ledger, checkpoints and traces, unless ``policy.ledger`` moves spend to
    a second database. A SQLite store that has no catalog yet gets one, with or without a
    ``policy``. On Postgres a ``policy`` only checks the catalog, since a writer may hold no
    right to create tables: a database with none raises ``NoCatalog``, which says to run
    ``keel migrate`` as the migrator. An omitted ``run_id`` is
    unique to this wrapper, so a crash leaves its reserved row under an id no later call knows
    (it stops counting once the lease expires); pass the same ``run_id`` and ``step`` to
    reclaim the hold instead. A call with no ``step`` reserves on its own and never shares a
    hold.

    Each call is held to this wrapper's cap. The store keeps, as the run's cap in ``run_status``
    and the reports, the smallest cap any wrapper charging the run was checked against, so two
    wrappers with different caps store the same one in either order. A run ``run()`` started
    keeps its own cap.

    A client whose ``model`` is an id with no price raises ``UnknownPrice`` before the call:
    set ``KEEL_PRICE_IN_PER_MTOK`` and ``KEEL_PRICE_OUT_PER_MTOK`` for it. A function, or a
    client with no ``model``, is held at a guess, $15 and $75 per million tokens, which can be
    lower than the real price. It settles at the price of the model its reply names.

    ``tenant_id`` records the run under that tenant, so ``list_runs(tenant_id=)`` finds it, and
    holds every call to the tenant's cap: the smaller of ``policy.tenant_caps`` and the
    operator's policy file, across all the tenant's runs. A run keeps its first tenant;
    another raises ``InputMismatch``. ``task`` is the name the run is found under in a task
    table, which ``tick`` and ``keel serve`` start it from. Both need a ``run_id`` to be of
    use: a run id made up for this wrapper is recorded too, but nothing can name it later.
    ``input`` is the JSON object the run was started with. It is stored with a run that has a
    ``task``, and a later start by ``tick`` or ``keel serve`` hands it to the task's function
    as ``Call.input``. Inside a task function it may be left out: the request's input is
    stored. A run keeps its first input; another raises ``InputMismatch``.

    ``max_turns``, ``max_tool_calls`` and ``max_repeats`` are the run's loop limits, each off
    by default: the model calls the run may make, the ``durable_tool`` calls inside its
    ``as_run()`` block, and the calls of one tool with the same arguments. A call past one is
    refused before it is sent, as a spend cap refuses it, with ``LoopLimit``. The counts are
    read from the store, so a restart keeps them, and a replayed call does not count again.

    Raises:
        WrapError: ``spend_cap`` or ``store`` is ``None`` or invalid.
        ValueError: a loop limit is not a whole number of at least 1, or ``lease_seconds`` is
            not a finite number above 0.
    """

    if spend_cap is None:
        raise WrapError(
            "keel.wrap requires a spend cap. Pass spend_cap= as a number of dollars, such as 0.50. "
            "wrap_model(..., spend_cap=None) is the only way to omit the cap, and it logs "
            "that the cap is off."
        )
    amount = _check_spend_cap(spend_cap)
    limits = loop_limits(max_turns, max_tool_calls, max_repeats)
    check_lease(lease_seconds)
    if schema is None:
        # Before the store is opened: a task started in a named schema gets no wrapper that
        # would keep its run in the default one.
        refuse_other_schema("a wrapped loop")
    if not isinstance(store, (str, os.PathLike, SpendLedger)) or store == "":
        raise WrapError(
            "keel.wrap requires store=. Pass a SQLite path or a database URL. "
            "An unset policy ledger uses that same database for spend."
        )
    tenant = _text_arg(tenant_id, "tenant_id")
    named = _text_arg(task, "task")
    if (
        policy is not None
        and policy.role == "writer"
        and not isinstance(store, SpendLedger)
        and not is_postgres(os.fspath(store))
    ):
        # A ledger opened under a policy only checks the catalog. A SQLite store nothing has
        # created yet gets one here, as ``wrap_messages``, ``wrap_openai`` and ``durable_tool``
        # give it. A Postgres writer may hold no right to create tables, so there the catalog
        # is still the migrator's to create, and ``NoCatalog`` says so.
        Store(os.fspath(store), policy=None, schema=schema).close()
    cap_layer = CapLayer(amount)
    cap_layer.limits = limits
    wrapped = wrap_model(
        model,
        middleware=[
            cap_layer,
            retry(retry_policy),
            checkpoint(),
            trace(),
        ],
        spend_cap=amount,
        store=store,
        policy=policy,
        run_id=run_id,
        lease_seconds=lease_seconds,
        schema=schema,
    )
    if input is not None and not isinstance(input, Mapping):
        raise WrapError(f"input must be a dict the run is stored with, not {input!r}")
    if tenant or named:
        try:
            where = store.path if isinstance(store, SpendLedger) else os.fspath(store)
            record_loop_run(
                str(where),
                wrapped.run_id,
                tenant=tenant,
                task=named,
                input=input,
                schema=schema,
            )
        except BaseException:
            wrapped.close()
            raise
        if tenant:
            wrapped.tenant = (tenant, resolve_tenant_cap(policy, tenant))
            try:
                # For the dashboard only: a server without this code cannot read the cap.
                record_cap(
                    str(where),
                    tenant,
                    wrapped.tenant[1],
                    kind=TENANT_CAP,
                    schema=schema,
                )
            except BaseException:
                wrapped.close()
                raise
    if not isinstance(store, SpendLedger) and schema is None:
        scope = RunScope(
            tenant, policy, None, named, input=dict(input) if input else None, limits=limits
        )
        wrapped._block = (os.fspath(store), amount, scope)
        wrapped._lease_seconds = float(lease_seconds)
    return wrapped


def _text_arg(value: object, name: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise WrapError(f"{name} must be text, not {value!r}")
    return value.strip()


def wrap_step(
    model: Model,
    *,
    spend_cap: float | None,
    store: str | os.PathLike[str] | SpendLedger,
    policy: Policy | None,
    run_id: str,
    lease_seconds: float,
    schema: str | None,
    db: Store | None = None,
    account_cap: float | None = None,
    live: bool = False,
) -> WrappedModel:
    """The wrapper ``run()`` puts around a model client for one call of a model step.

    It is ``wrap``, except that ``spend_cap=None`` means the run has no cap of its own, as
    ``run(spend_cap=None)`` does: the call still reserves and settles a spend row, against
    the account and tenant caps. ``account_cap`` is the account cap that run is held to
    (``account_cap_for``); a ``Cap`` keeps its window, so a daily cap has room again the next
    day. The step passes its open ``SpendLedger`` as ``store`` and its open ``Store`` as
    ``db``, so the call opens no connection of its own, and closing the wrapper leaves both open. A
    ``policy.ledger`` still moves spend to that database. ``live`` is for ``live_complete``.
    """

    layer = CapLayer(spend_cap)
    layer.live = live
    layer.completions = db
    layer.records_cap = False
    layer.account_cap = account_cap
    if spend_cap is None:
        layer.amount = math.inf
    # A live call beside a step replays nothing, so one paid from a ledger in memory has no store.
    kept: list[Middleware] = (
        [] if db is None and isinstance(store, SpendLedger) else [checkpoint(db), trace(db)]
    )
    return _wrap_model(
        model,
        _run_id(run_id),
        middleware=[layer, retry(None), *kept],
        store=store,
        policy=policy,
        lease_seconds=lease_seconds,
        schema=schema,
    )


def wrap_model(
    model: Model,
    *,
    middleware: Sequence[Middleware] | None = None,
    spend_cap: float | None | Required = REQUIRED,
    store: str | os.PathLike[str] | SpendLedger | None = None,
    policy: Policy | None = None,
    run_id: str | None = None,
    lease_seconds: float = LEASE_SECONDS,
    schema: str | None = None,
) -> WrappedModel:
    """Apply ``middleware`` outside-in, so the first item sees the call first.

    ``spend_cap=None`` omits the cap and logs that; otherwise a missing ``spend_cap`` with no
    ``cap()`` layer raises ``WrapError``. The wrapper's ``run_id`` and ``store`` replace
    the layers' own, and an omitted ``run_id`` is unique to this wrapper.
    """

    run_id = _run_id(run_id)
    refuse_new_dots(store, run_id, schema=schema)
    return _wrap_model(
        model,
        run_id,
        middleware=middleware,
        spend_cap=spend_cap,
        store=store,
        policy=policy,
        lease_seconds=lease_seconds,
        schema=schema,
    )


def _wrap_model(
    model: Model,
    run_id: str,
    *,
    middleware: Sequence[Middleware] | None,
    spend_cap: float | None | Required = REQUIRED,
    store: str | os.PathLike[str] | SpendLedger | None,
    policy: Policy | None,
    lease_seconds: float,
    schema: str | None,
) -> WrappedModel:
    """``wrap_model`` for a run id that was already checked. ``run()`` asks whether a run
    named ``.`` or ``..`` is stored when it starts; its step hands over an open ledger, which
    cannot be asked again."""

    if model is None:
        raise WrapError(
            "wrap needs a model. Pass an object with complete(), or a callable "
            "that takes a CompletionRequest."
        )
    check_lease(lease_seconds)
    if middleware is None:
        layers: list[Middleware] = [retry()]
        if spend_cap is not None or store is not None:
            layers.extend([checkpoint(), trace()])
    else:
        layers = list(middleware)
    has_cap = any(isinstance(layer, CapLayer) for layer in layers)
    if spend_cap is None:
        if has_cap:
            raise WrapError(
                "spend_cap=None turns the cap off, but the middleware list includes cap. "
                "Remove middleware.cap(), or pass a number of dollars."
            )
        _log_cap_off()
    elif spend_cap is REQUIRED:
        if not has_cap:
            raise WrapError(
                "a spend cap is required. Pass spend_cap= as a number of dollars, "
                "include middleware.cap() in the list, or pass spend_cap=None to omit the cap. "
                "spend_cap=None logs that the cap is off. keel.wrap cannot omit it."
            )
    else:
        amount = _check_spend_cap(spend_cap)
        spend_cap = amount
        if not has_cap:
            layers.insert(0, CapLayer(amount))
    numeric_cap = None if spend_cap is None or spend_cap is REQUIRED else spend_cap
    for layer in layers:
        bind = getattr(layer, "bind", None)
        if bind is not None:
            bind(
                spend_cap=numeric_cap,
                store=store,
                policy=policy,
                run_id=run_id,
                lease_seconds=lease_seconds,
                schema=schema,
            )
    wrapped = WrappedModel(model, layers, run_id=run_id)
    try:
        for layer in layers:
            open_layer = getattr(layer, "open", None)
            if open_layer is not None:
                open_layer(wrapped._inner)
    except BaseException:
        wrapped.close()
        raise
    for layer in layers:
        if isinstance(layer, CapLayer) and layer.guard is not None:
            wrapped.guard = layer.guard
            break
    return wrapped


class WrappedModel:
    """What ``wrap`` returns: ``complete`` runs the layers, then the model.

    Attributes other than ``complete`` and ``close`` pass through to the model. ``run_id`` is
    the run the calls are charged to. The layers hold open the ledger and store connections
    they opened from ``store=``: ``close`` them, or use the wrapper as a ``with`` block.
    ``with wrapped:`` only closes.

    ``with wrapped.as_run():`` is the whole run, for a loop that calls ``complete`` itself and
    for an adapter that puts Keel under an agent SDK. Inside it ``durable_tool``, ``wait_for``
    and ``wait_for_approval`` need no ``store`` or ``run_id`` and take the wrapper's tenant
    and policy, and the run reads ``running``. A block that returns marks the run ``done``.
    One that raises marks it ``failed`` with the error's type, so a run a spend cap stopped
    names ``BudgetExceeded``. A wait leaves it ``waiting``, a cancel ``cancelled`` and a
    refused tool ``denied``. Leaving the block closes the wrapper. ``as_run`` raises
    ``WrapError`` for a wrapper ``wrap_model`` made, and for one given ``schema=``.
    """

    def __init__(self, model: Model, layers: list[Middleware], *, run_id: str) -> None:
        self._inner = _Adapted(model)
        self._layers = layers
        self.run_id = run_id
        self.guard: SpendGuard | None = None
        # (tenant id, the tenant's cap or None) when ``wrap`` was given ``tenant_id``.
        self.tenant: tuple[str, float | None] | None = None
        self._closed = False
        # (store, cap, scope) when ``wrap`` made this from a store path: what ``as_run`` opens.
        self._block: tuple[str, float, RunScope] | None = None
        self._lease_seconds = LEASE_SECONDS
        # Step -> the hash of the first request this wrapper sent under it (``placed``), and
        # the steps a turn has finished under.
        self._claimed: dict[str, str] = {}
        self._turned: set[str] = set()
        # Position -> what earlier starts left beside its first turn, read once, and the names of
        # the turns this start has made or replayed there.
        self._beside: dict[str, Beside] = {}
        self._met: dict[str, set[str]] = {}
        # Position -> the prompts this start has out there now: the name of each one's own turn,
        # the name it is stored under, and the turn whose client asked it, if one did.
        self._out: dict[str, dict[object, tuple[str, str, str | None]]] = {}
        # Whether this start has said that a stored reply went to another kind of request.
        self._kind_said = False
        self._places = threading.Lock()
        for layer in layers:
            if isinstance(layer, CapLayer):
                layer._model = self._inner
                layer._owner = self

    def as_run(self) -> WrappedRun:
        """Return a ``with`` block that is the whole run this wrapper charges.

        For a loop that calls ``complete`` itself, and for an adapter that puts Keel under an
        agent SDK. Inside the block ``durable_tool``, ``wait_for`` and ``wait_for_approval``
        need no ``store`` or ``run_id``, and take the wrapper's tenant and policy, as inside
        ``with wrap_messages(...)``. The run reads ``running`` while the block is open. A block
        that returns marks the run ``done``. One that raises marks it ``failed`` with the
        error's type, so a run a spend cap stopped reads ``failed`` and names
        ``BudgetExceeded``. A wait (``RunSuspended``) leaves it ``waiting``, a cancel
        ``cancelled`` and a refused tool ``denied``. Leaving the block closes the wrapper.
        ``async with`` works the same.

        Once a call in the block has raised ``RunSuspended``, ``ApprovalDenied``,
        ``LoopLimit`` or ``BudgetExceeded``, every later ``complete``,
        ``durable_tool`` call and wait in the block raises that same error and sends
        nothing, so code that catches the stop cannot go on, and the block stores the stop's
        outcome whatever its code does next.

        Raises:
            WrapError: the wrapper was not made by ``wrap`` from a store path or URL, or was
                given ``schema=``.
        """

        if self._block is None:
            raise WrapError(
                "as_run needs a wrapper made by keel.wrap(model, store=PATH_OR_URL, ...) with "
                "no schema=. A wrap_model wrapper, a SpendLedger passed as store, "
                "and a store in a named schema have no run block."
            )
        return WrappedRun(self, *self._block)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner.model, name)

    def __enter__(self) -> WrappedModel:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close every connection the layers opened. A ``Store`` or ``SpendLedger`` passed in
        stays open, and the wrapped model is not closed."""

        self._closed = True
        for layer in self._layers:
            close = getattr(layer, "close", None)
            if close is not None:
                close()

    @contextmanager
    def placed(self, request: CompletionRequest) -> Iterator[CompletionRequest]:
        """``request`` under the step its turn is stored as, for the turn made in the block.

        A step names a position in the conversation, and the first request this wrapper
        sends at a position is held to what an earlier start stored there: another request
        raises ``StepMismatch``, so a restart with a changed prompt replays nothing and calls
        nothing. Once a turn has been made at the position, a different request there is not
        a replay gone wrong. It is another turn of the same run: a history the loop trimmed,
        or a helper call with a conversation of its own. It is stored as
        ``{step}~{start of its request hash}``, and a later start replays it for the same
        request, in whatever order the calls come.

        Before a request goes out at a position where another one is out, or where the first
        reply is not stored yet, they are all written down with the position's first one
        (``note_asked``), so a restart after a kill knows them apart by what they ask. While the
        reply to one of them has not been asked for, a request that is not written down raises
        ``StepMismatch``: it may be that reply's own request with another text, and its tools
        would act a second time (``Beside.waiting``). Only for a wrapper
        ``wrap`` made from a store path, and a request with a step and a hash.
        """

        step, digest = _position(request), getattr(request, "request_hash", None)
        turn = object()
        try:
            at = self._place(request, turn)
            try:
                yield at
            except BaseException:
                with self._places:
                    if step not in self._turned and digest and self._claimed.get(step) == digest:
                        del self._claimed[step]
                raise
            if step:
                with self._places:
                    self._turned.add(step)
        finally:
            with self._places:
                self._out.get(step, {}).pop(turn, None)

    def _place(self, request: CompletionRequest, turn: object) -> CompletionRequest:
        step, digest = _position(request), getattr(request, "request_hash", None)
        db = next((x._db for x in self._layers if isinstance(x, CheckpointLayer)), None)
        if (
            self._block is None
            or db is None
            or not step
            or not isinstance(digest, str)
            or not digest
            or _OWN_TURN in str(request.step)
        ):
            return request
        own, *older = (f"{step}{_OWN_TURN}{was[:12]}" for was in (digest, *request.earlier_hashes))
        keys = {f"{self.run_id}:{name}": name for name in (step, own, *older)}
        found = {keys[key]: was for key, was in stored_for(db, list(keys)).items()}
        first = found.get(step)
        around = _in_flight.get()
        if around is not None and around.digest:
            if around.hold.step_key == f"{self.run_id}:{step}":
                # Made by the client of the turn at this position, which came first.
                self._claim(step, around.digest)
        if first is not None and same_request(first.request_hash, request):
            self._claim(step, digest)
            return self._replays(self._at(request, step), first)
        # A turn of its own. Keel 0.1 stored it under the digest it gave this request.
        for name in (*older, own):
            if name in found:
                if first is not None:
                    self._claim(step, digest)
                return self._replays(self._at(request, name), found[name])
        left, within = self._left_beside(db, step), self._within()
        asker = next((name for name in within if name.partition(_OWN_TURN)[0] == step), None)
        known = next((name for name in (own, *older) if name in left.asked), None)
        with self._places:
            out = self._out.setdefault(step, {})
            if known is not None:
                # Asked before the kill. The first one there goes on where it was.
                name = step if left.asked[known].first and first is None else known
                out[turn] = known, name, asker
                new = dict[str, Asked]()
            else:
                waiting = left.waiting(step if first is not None else None)
                if waiting - self._met.get(step, set()):
                    raise _unknown_beside(self.run_id, step)
                claimed, overlaps = self._claimed.setdefault(step, digest), left.overlaps()
                if first is not None and claimed == digest and not overlaps:
                    # The first request here is held to what is stored.
                    return request
                takes = first is None and claimed == digest and not left.asked
                name = step if takes else own
                # The same prompt asked again is no other one, and a turn whose client asks this
                # waits for it.
                new = {
                    was: Asked(inside=by)
                    for was, at, by in out.values()
                    if was != own and at not in within
                }
                out[turn] = own, name, asker
                if overlaps or new or (first is None and (not takes or left.stored)):
                    new[own] = Asked(takes, asker, alone=bool(asker) and not new)
                    lead = claimed if first is None else first.request_hash
                    if lead and not any(was.first for was in left.asked.values()):
                        new[f"{step}{_OWN_TURN}{lead[:12]}"] = Asked(first=True)
                    if first is None:
                        # Stored beside a first one that is missing, so asked beside it.
                        new = {**dict.fromkeys(left.stored, Asked()), **new}
                    new = {was: how for was, how in new.items() if was not in left.asked}
        if new:
            note_asked(db, self.run_id, new)
            with self._places:
                left.asked.update(new)
        return self._at(request, name)

    def _within(self) -> list[str]:
        """The turns of this run whose client makes the call that is made now, nearest first."""

        names, around, head = list[str](), _in_flight.get(), f"{self.run_id}:"
        while around is not None:
            if (key := around.hold.step_key or "").startswith(head):
                names.append(key.removeprefix(head))
            around = around.around
        return names

    def _claim(self, step: str, digest: str) -> None:
        """Hold the position ``step`` for the request ``digest``, unless one has it."""

        with self._places:
            self._claimed.setdefault(step, digest)

    def _at(self, request: CompletionRequest, name: str) -> CompletionRequest:
        """``request`` under the turn ``name``, which this start has now asked for."""

        step = _position(request)
        with self._places:
            self._met.setdefault(step, set()).add(name)
        return request if name == step else replace(request, step=name)

    def _left_beside(self, db: Store, step: str) -> Beside:
        left = self._beside.get(step)
        if left is None:
            read = beside(db, self.run_id, f"{step}{_OWN_TURN}")
            with self._places:
                left = self._beside.setdefault(step, read)
        return left

    def _replays(self, request: CompletionRequest, was: StoredFor) -> CompletionRequest:
        """``request``, which gets the turn stored for ``was``. The first one of a start that
        asks for another kind of answer than the turn was stored for is logged."""

        asked = request.answer_kind
        if asked and was.answer_kind and asked != was.answer_kind:
            with self._places:
                said, self._kind_said = self._kind_said, True
            if not said:
                logger.warning(
                    "run %s step %s: the stored reply goes to a request with another output type "
                    "or tool_choice than it was stored for. Keel does not compare these, so the "
                    "reply may not parse. For new work, give each output type a run id of its own.",
                    self.run_id,
                    request.step,
                )
        return request

    async def complete(self, request: CompletionRequest) -> Completion:
        if self._closed:
            raise WrapError(
                "this wrapped model is closed, so its ledger and store are gone. "
                "Call wrap again for a new run."
            )
        # Inside a block whose run a call has stopped, the turn is refused with that stop.
        with stopping(None, self.run_id, model=True), self.placed(request) as at:
            # After the layers: the reply is charged and stored, and nothing sends it again.
            return refuse_cut_empty(await self._complete(at))

    async def _complete(self, request: CompletionRequest) -> Completion:
        replayed.set(False)
        superseded.set(False)

        async def call_model(req: CompletionRequest) -> Completion:
            turn = turn_hold.get()
            if turn is not None:
                turn.require()
            with entering():
                return await self._inner.complete(req)

        call: Next = call_model
        for layer in reversed(self._layers):
            call = _bind_layer(layer, call)
        # Every reservation of this call counts toward the tenant's cap, as in ``run()``.
        bound = None if self.tenant is None else bind_tenant_cap(*self.tenant)
        try:
            # A child forked during the call gets no store of the parent's back.
            with (
                working(),
                telemetry.start(
                    "model",
                    run_id=self.run_id,
                    provider=self._inner.provider,
                    model=request.model or self._inner.model_name,
                    request=request,
                    tenant=None if self.tenant is None else self.tenant[0],
                ) as seen,
            ):
                completion = await call(request)
                seen.set(completion=completion, replayed=replayed.get())
                return completion
        finally:
            if bound is not None:
                reset_tenant_cap(bound)

    def settle_replayed(
        self,
        request: CompletionRequest,
        completion: Completion,
        *,
        owner_token: str | None = None,
    ) -> None:
        """Bill a checkpoint read before ``complete`` once, as ``CapLayer.settle_replayed`` says."""

        with telemetry.start(
            "model",
            run_id=self.run_id,
            provider=self._inner.provider,
            model=request.model or self._inner.model_name,
            request=request,
            tenant=None if self.tenant is None else self.tenant[0],
        ) as seen:
            for layer in self._layers:
                if isinstance(layer, CapLayer):
                    layer.settle_replayed(request, completion, owner_token=owner_token)
            seen.set(completion=completion, replayed=True)


class WrappedRun(ToolRunScope):
    """What ``WrappedModel.as_run()`` returns: a ``with`` block that is one wrapped run.

    Entering gives the ``WrappedModel``. See ``WrappedModel.as_run`` for what leaving stores.
    """

    def __init__(self, wrapped: WrappedModel, store: str, cap: float, scope: RunScope) -> None:
        self.wrapped = wrapped
        self._tool_store = store
        self._tool_run_id = wrapped.run_id
        self._tool_spend_cap = cap
        self._tool_scope = scope
        self._tool_lease_seconds = wrapped._lease_seconds
        if wrapped._lease_seconds != LEASE_SECONDS:
            # ``wrap(lease_seconds=)`` was given: tools in the block take it too.
            self._tool_lease_given = wrapped._lease_seconds
        self._tool_token = None

    def __enter__(self) -> WrappedModel:  # type: ignore[override]
        super().__enter__()
        return self.wrapped

    async def __aenter__(self) -> WrappedModel:  # type: ignore[override]
        return self.__enter__()

    def close(self) -> None:
        self.wrapped.close()


# The model name of a client that gives none.
_NO_NAME = "unknown"
# Names that are no model id: a caller's own function or double, not a live model.
_NO_ID = (_NO_NAME, FAKE)
# How a client passed to ``run()``, ``wrap`` or ``live_complete`` gets a price.
_PRICE_HINT = "Use a client whose model attribute is an id the table has."


class _Adapted:
    """Make a ``complete`` object or a plain callable look async."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.provider = _text_attr(model, "provider") or "model"
        self.model_name = _text_attr(model, "model") or _NO_NAME
        # A FakeLLM's price is the one it settles at, so it reserves that too.
        self.fixed_price = model.price() if isinstance(model, FakeLLM) else None
        # ``rates=`` a client wrapper was given: what its replies settle at.
        rates = getattr(model, "_rates", None)
        self.rates: tuple[float, float] | None = (
            (float(rates[0]), float(rates[1]))
            if isinstance(rates, tuple) and len(rates) == 2
            else None
        )

    def cost(self, model_name: str, input_tokens: int, output_tokens: int) -> float:
        """Price tokens as this model's replies settle: its ``rates=``, else the table read
        with the ``KEEL_PRICE_*`` variables, as the provider adapters read it."""

        return price_tokens(model_name, input_tokens, output_tokens, self.rates)

    def require_price(self, model_name: str, premium: str = "") -> None:
        """Raise ``UnknownPrice`` when ``model_name`` is a model id ``cost`` has no price for:
        not a FakeLLM's own, nor ``rates=``, the table's or the ``KEEL_PRICE_*`` variables'.

        A function, a client with no ``model`` attribute and one named ``fake`` name no id.
        Their calls are held at the fallback rate, and settle at the price of the model the
        reply names.
        """

        if self.fixed_price is None and self.rates is None and model_name not in _NO_ID:
            require_price(model_name, _PRICE_HINT, premium=premium)

    async def complete(self, request: CompletionRequest) -> Completion:
        complete = getattr(self.model, "complete", None)
        if complete is None:
            if not callable(self.model):
                raise WrapError(
                    "the model has no complete() method and is not a callable. "
                    "Pass an object with async complete(request), or a function of the request."
                )
            result = self.model(request)
        else:
            result = complete(request)
        if inspect.isawaitable(result):
            result = await result
        return _as_completion(result)


# Between a step and the request hash of a turn stored beside the step's first one.
_OWN_TURN = "~"


def _unknown_beside(run_id: str, step: str) -> StepMismatch:
    """The refusal of a prompt that may be a stored one with another text."""

    clash = StepMismatch(run_id, step)
    clash.args = (
        f"run {run_id} step {step}: an earlier start asked several prompts here at once and "
        "stopped before every reply was stored. This prompt is not one the run is known to have "
        "asked, and it may be a stored one with another text, whose tools would act a second "
        "time. Nothing was sent. Start the run again with the prompts it was first started "
        "with. If they are unchanged, ask the ones with a stored reply first, then this one. "
        "Give new work a new run id.",
    )
    return clash


def _position(request: CompletionRequest) -> str:
    """The step ``request`` names, less the mark of a turn stored beside its first."""

    step = getattr(request, "step", None)
    return step.strip().partition(_OWN_TURN)[0] if isinstance(step, str) else ""


def _bind_layer(layer: Middleware, nxt: Next) -> Next:
    async def call(request: CompletionRequest) -> Completion:
        return await layer(request, nxt)

    return call


def _text_attr(model: object, name: str) -> str | None:
    value = getattr(model, name, None)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _reserved_output(request: CompletionRequest, default: int) -> int:
    value = getattr(request, "max_output_tokens", None)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        value = default
    return value * max(1, getattr(request, "choices", 1))


def _measured_price(completion: Completion) -> float | None:
    if getattr(completion, "price_measured", False) is not True:
        return None
    return as_dollars(getattr(completion, "priced_usd", None))


def _max_output(model: object) -> int:
    inner = getattr(model, "model", None)
    settings = getattr(model, "settings", None) or getattr(inner, "settings", None)
    # A ``provider_client()`` has the limit itself (``KEEL_MAX_OUTPUT_TOKENS``).
    value = getattr(inner if settings is None else settings, "max_output_tokens", None)
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return max_output_tokens()


def _run_id(run_id: str | None) -> str:
    if isinstance(run_id, str) and run_id.strip():
        return check_run_id(run_id)
    return uuid.uuid4().hex


def _within_policy(amount: float, policy: Policy | None) -> float:
    if policy is None or policy.spend_cap is None:
        return amount
    return min(amount, policy.spend_cap)


def _open_ledger(
    store: str | os.PathLike[str] | SpendLedger | None,
    policy: Policy | None,
    *,
    schema: str | None = None,
) -> SpendLedger:
    if policy is not None and policy.ledger:
        return SpendLedger(policy.ledger, policy=policy, schema=schema)
    if isinstance(store, SpendLedger):
        if policy is not None:
            store.policy = policy
        return store
    if isinstance(store, (str, os.PathLike)) and store != "":
        return SpendLedger(os.fspath(store), policy=policy, schema=schema)
    raise WrapError(
        "the cap needs a store. Pass store= to wrap or wrap_model, "
        "a SQLite path or a database URL. "
        "Set policy.ledger only to put spend in a second database."
    )


def _check_spend_cap(value: object) -> float:
    no_window(value, "spend_cap", WrapError)
    return dollars(
        value,
        "spend_cap",
        error=WrapError,
        hint="Use a value such as 0.50. wrap_model(..., spend_cap=None) is the only way to omit "
        "the cap.",
    )


def _log_cap_off() -> None:
    logger.warning(
        "wrap_model spend_cap=None: the spend cap is off. Calls are not reserved or settled."
    )


def _finish_replay(
    ledger: SpendLedger,
    row_id: int,
    usage: tuple[int, int, float],
    token: str | None,
    *,
    run_id: str,
    step_key: str | None,
) -> None:
    """Bill a checkpointed call once: release the estimate if the step settled, else settle the
    row at ``usage``, the stored call's. A stale token raises ``HoldLost`` and leaves the row."""

    if ledger.step_charged(run_id, step_key or ""):
        _release_if_reserved(ledger, row_id, token)
        return
    try:
        _settle(
            ledger,
            row_id,
            usage,
            token,
        )
    except HoldLost:
        _release_if_reserved(ledger, row_id, token)
        raise


def _stored_reply(
    opened: _Opened, request: CompletionRequest, stored: tuple[Completion, str | None]
) -> Completion:
    """The reply stored first for the turn, which the caller gets as every replay does.

    A reply stored for another request at this turn's position raises ``StepMismatch``, as a
    replay of this request does, without calling the model.
    """

    reply, stored_hash = stored
    if not same_request(stored_hash, request):
        raise StepMismatch(opened.run_id, str(request.step), billed=True)
    return reply


def _bill_late(opened: _Opened, hold: _Hold, completion: Completion) -> None:
    """Bill ``completion`` on a settled row keyed ``{step}#late``, in one insert."""

    if hold.step_key:
        _bill_apart(opened, hold, late_key(hold.step_key), hold.usage(completion))


def _bill_apart(opened: _Opened, hold: _Hold, key: str, usage: tuple[int, int, float]) -> None:
    """Bill a call whose row is not its own any more on a settled row under ``key``.

    Inside a ``run()`` model step the insert commits with that step's try (``late_recorder``).
    """

    incoming, outgoing, price = usage
    bill = LateBill(
        run_id=opened.run_id,
        provider=hold.provider,
        model=hold.model_name,
        step_key=key,
        cost_usd=price,
        input_tokens=incoming,
        output_tokens=outgoing,
        mark=INSIDE if hold.inside else None,
    )
    bill_late(opened.ledger, bill, late_recorder(opened.run_id, opened.ledger))


def _live_hold(ledger: SpendLedger, run_id: str, step_key: str, lease_seconds: float) -> LeaseHeld:
    """The error for a step another call still holds: when its lease runs out, and what to do.

    The message is the one ``run()`` gives (``keel.runtime.held``). A ledger that cannot be
    read leaves the time out: the lookup never replaces the error.
    """

    try:
        held = ledger.reserved(run_id, step_key)
        expires = None if held is None else moment(held.lease_expires_at)
    except Exception:
        expires = None
    error = held_step(step_key, expires, lease_seconds)
    return refused_for(error, ledger.path, ledger.schema, run_id)


def _already_charged(
    store: str | os.PathLike[str] | Store | SpendLedger | None,
    run_id: str,
    step_key: str,
    request: CompletionRequest,
    *,
    schema: str | None,
) -> Completion:
    """Return the stored completion, or raise: a new call on a billed step has nowhere honest
    to be charged, and a completion stored for another request raises ``StepMismatch``."""

    found = _stored_checkpoint(store, step_key, schema=schema)
    if found is not None:
        saved, stored_hash = found
        if not same_request(stored_hash, request):
            raise StepMismatch(run_id, str(request.step).strip())
        return saved
    raise WrapError(
        f"step {step_key} is already charged and has no stored completion. "
        "The model will not be called again."
    )


def _stored_completion(
    store: str | os.PathLike[str] | Store | SpendLedger | None, key: str, *, schema: str | None
) -> Completion | None:
    found = _stored_checkpoint(store, key, schema=schema)
    return None if found is None else found[0]


@contextmanager
def _opened_store(store: str | os.PathLike[str] | Store, schema: str | None) -> Iterator[Store]:
    """``store`` itself, or the one at its path in ``schema``, which is closed at the end.

    ``schema`` is the wrapper's: without it the default schema is read, and is created."""

    if isinstance(store, Store):
        yield store
        return
    db = open_store(store, schema=schema)
    try:
        yield db
    finally:
        db.close()


def _stored_checkpoint(
    store: str | os.PathLike[str] | Store | SpendLedger | None, key: str, *, schema: str | None
) -> tuple[Completion, str | None] | None:
    """The completion stored under ``key`` and the hash of the request it answered."""

    if (
        isinstance(store, SpendLedger)
        or not isinstance(store, (str, os.PathLike, Store))
        or store == ""
    ):
        return None
    with _opened_store(store, schema) as db:
        return read_checkpoint(db, key)


def _note_failed_try(
    store: str | os.PathLike[str] | Store,
    key: str,
    run_id: str,
    exc: BaseException,
    *,
    schema: str | None,
) -> None:
    """Keep a failed try of a model turn for its report, scrubbed with the secrets of the
    run's tenant. A store that cannot take it now is left as it is: the call's own error is
    what the caller must see."""

    try:
        with _opened_store(store, schema) as db:
            note_failed_try(db, key, exc, _run_secrets(db, run_id))
    except Exception:
        return


def _release_if_reserved(ledger: SpendLedger, row_id: int, token: str | None) -> None:
    try:
        ledger.release(row_id, owner_token=token)
    except HoldLost:
        return


def _settle(
    ledger: SpendLedger,
    row_id: int,
    usage: tuple[int, int, float],
    token: str | None,
) -> None:
    incoming, outgoing, price = usage
    if token is None:
        ledger.settle(row_id, input_tokens=incoming, output_tokens=outgoing, cost_usd=price)
        return
    ledger.finish(
        row_id,
        owner_token=token,
        lease_seconds=0,
        store=lambda conn: True,
        cost_usd=price,
        tokens=(incoming, outgoing),
    )


def _usage(
    completion: Completion,
    model_name: str,
    estimate_in: int,
    estimate_out: int,
    estimate_usd: float,
) -> tuple[int, int, float]:
    """The input tokens, output tokens and dollars ``completion`` settles at.

    ``estimate_usd`` is what the call reserved, at its own ``rates=`` if it has any.
    """

    given = (completion.input_tokens, completion.output_tokens)
    incoming = reported_count(given[0])
    outgoing = reported_count(given[1])
    # A value that is no count (negative, a fraction, past any call's size) beside a good
    # one is not half a measurement: the call settles at its estimate.
    unusable = (given[0] is not None and incoming is None) or (
        given[1] is not None and outgoing is None
    )
    # ``None`` is not a measurement but an explicit ``0`` is; one missing count beside a zero
    # is still missing, as in production settle.
    if unusable or counts_missing(incoming, outgoing):
        incoming = estimate_in
        outgoing = estimate_out
        # A missing measurement is not $0: unless the adapter marked a positive price as
        # measured, the reservation estimate stands (even when priced_usd is 0).
        measured = _measured_price(completion)
        price = estimate_usd if measured is None else measured
    else:
        incoming = 0 if incoming is None else incoming
        outgoing = 0 if outgoing is None else outgoing
        priced = getattr(completion, "priced_usd", None)
        price = price_tokens(model_name, incoming, outgoing) if priced is None else priced
    return incoming, outgoing, price


def _turn_estimate() -> float | None:
    """The estimate reserved for the turn this retry belongs to, or None outside one."""

    ledger = _ledger.get()
    row_id = _row.get()
    if ledger is None or row_id is None:
        return None
    row = next(iter(ledger.rows(row_id=row_id)), None)
    return None if row is None or row.status != "reserved" else row.cost_usd


def _note_billed(cost: float | None, error: BaseException, *, estimate: bool = False) -> bool:
    """Record a failed attempt's charge; False (stop retrying) when there is no turn row.

    The provider already charged the money, so a charge past a cap is recorded too, and
    ``BudgetExceeded`` is raised after it, naming the cap and the provider's ``error``.
    """

    if cost is None:
        return True
    ledger = _ledger.get()
    row_id = _row.get()
    if ledger is None or row_id is None:
        return False
    row = next((item for item in ledger.rows() if item.id == row_id), None)
    if row is None:
        return False
    cap = _spend_cap.get()
    # One insert, already settled: a process that dies here leaves no reservation behind.
    # Keyed after the turn's row, so the try of the step the turn belongs to is charged. Keel's
    # own estimate has a key of its own (``estimate_key``), so it can be voided and a
    # provider's reported bill cannot.
    key = estimate_key(row.step_key, row.id) if estimate else billed_key(row.step_key)
    turn = _in_flight.get()
    bill: _Bill = {
        "run_id": row.run_id,
        "provider": row.provider,
        "model": row.model,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": cost,
        "step_key": key,
        "settled": True,
    }
    mark = INSIDE if turn is not None and turn.hold.inside else None
    try:
        ledger.reserve_within(
            account_cap=_account.get(),
            spend_cap=cap if cap is not None else math.inf,
            provider_cap=_provider_cap.get(),
            owner_token=mark,
            **bill,
        )
    except BudgetExceeded as refused:
        # No cap is asked: the tenant's would refuse it as well.
        ledger._add(**bill, late=False, mark=mark)
        raise billed_past_cap(cost, error, refused, estimate=estimate) from None
    return True


async def _call_while_held(
    hold: TurnHold, nxt: Next, request: CompletionRequest
) -> tuple[Completion, bool]:
    """Renew the lease during the call so no second wrap claims the row.

    Returns the completion and whether the call's row is still its own, or was settled as the
    reply was stored. A row lost before the call raises ``HoldLost`` and the model is not called.
    """

    ledger, row = hold.ledger, (hold.row_id, hold.token, hold.lease_seconds)
    hold.gone = not ledger.renew_hold(*row)
    hold.require()
    with ledger.holding(*row):
        completion = await nxt(request)
    return completion, hold.settled or (not hold.lost and ledger.still_held(*row))


def _reserve_or_reclaim(
    ledger: SpendLedger,
    *,
    step_key: str,
    token: str,
    lease_seconds: float,
    account_cap: float,
    spend_cap: float,
    run_id: str,
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    provider_cap: float | None,
    guard: WriteGuard | None,
    old_stop: OldStop | None,
) -> int:
    """Reclaim a crashed hold once its lease expires (a live one raises), or insert one.

    A reclaimed row becomes this call's: its model, estimate and caps, not the crashed one's."""

    held = ledger.reserved(run_id, step_key)
    if held is not None:
        row_id = held.id
        if ledger.claim(
            row_id,
            step_key,
            token,
            lease_seconds,
            account_cap=account_cap,
            spend_cap=spend_cap,
            run_id=run_id,
            call=ModelCall(provider, model, input_tokens, output_tokens, cost_usd, provider_cap),
            old_stop=old_stop,
        ):
            return row_id
        raise _live_hold(ledger, run_id, step_key, lease_seconds)
    return ledger.reserve_within(
        account_cap=account_cap,
        spend_cap=spend_cap,
        run_id=run_id,
        provider=provider,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd,
        provider_cap=provider_cap,
        step_key=step_key,
        owner_token=token,
        lease_seconds=lease_seconds,
        refuse_settled=True,
        guard=guard,
        old_stop=old_stop,
    )


def _as_completion(result: object) -> Completion:
    if isinstance(result, Completion):
        return result
    if isinstance(result, ProviderCompletion):
        return _from_mapped(result)
    if getattr(result, "choices", None) is not None:
        return _from_mapped(openai_completion(result))
    content = getattr(result, "content", None)
    if isinstance(content, list):
        return _from_mapped(anthropic_completion(result))
    raise WrapError(
        "the model returned a value this wrapper cannot read. "
        "Return a Completion, or an object with choices (OpenAI) or content blocks (Anthropic). "
        f"Got {type(result).__name__}."
    )


def _from_mapped(mapped: ProviderCompletion) -> Completion:
    completion = mapped.as_completion()
    # As before the mapper priced the turn itself: the wrap prices the counts, with its own
    # model name. Counts a call cannot have are already dropped, so it settles at the estimate.
    completion.priced_usd = None
    completion.price_measured = False
    return completion
