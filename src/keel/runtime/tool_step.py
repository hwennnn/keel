"""Checkpoint a user's tool function inside a wrapped run.

Model calls already replay; a tool the loop calls itself does not, so its side effect could run
again after a crash. ``durable_tool`` stores each call on the model checkpoints' idempotency
table, keyed by tool name and per-run call index, with the arguments hashed. Only ``cost=`` spends
through the ledger (against the cap recorded when the run opened), and a resumed stored result
never reserves again.

The function runs outside the transaction that writes its row (``Idempotency.once`` is the
in-transaction helper). A crash after it returns but before the row commits leaves no row, so the
next start runs it again; a crash after the reserve leaves the reservation in place.
``current_step_key`` is the same on that repeat, so an external system can tell it is the same
step rather than a new one.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import update_wrapper
from typing import TYPE_CHECKING, Any, NoReturn, ParamSpec, TypeVar, cast, overload

from keel._aio import off_loop
from keel._checks import check_lease, dollars, signature_of
from keel._clock import tool_lease_seconds
from keel.api import Clock, CostEstimate, Stored, ToolArgs, ToolKwargs
from keel.api import Decode as Decode
from keel.api import Encode as Encode
from keel.errors import (
    ApprovedForOtherArguments,
    BlockClosed,
    BudgetExceeded,
    Fenced,
    InputMismatch,
    LeaseHeld,
    PermissionDenied,
    PolicyError,
    RunCancelled,
    RunSuspended,
    StepMismatch,
    StoreUnavailable,
    ToolResultError,
    is_key,
)
from keel.llm.step_bind import charged_by_tool
from keel.runtime.arguments import (
    Bound,
    arguments_digest,
    bound_arguments,
    repeat_digest,
)
from keel.runtime.control import (
    MESSAGE_LIMIT,
    WRAPPED_CAP,
    bind_fence,
    clear_queued,
    ensure_running,
    loop_run_tenant,
    mark_queued,
    record_cap,
    record_loop_run,
    refuse_new_dots,
    refuse_other_schema,
    reset_fence,
    write_cap_stop,
)
from keel.runtime.credentials import (
    CredentialResolver,
    cut_head,
    exact_secrets,
    known_secrets,
    scope_secrets,
    scrub_error,
    scrub_result,
    store_text,
    tool_credential,
)
from keel.runtime.drain import Drained, draining, exit_requested, grace_expired
from keel.runtime.held import explain_lease
from keel.runtime.keys import (
    RESERVED_STEP_NAMES,
    approval_label,
    attempts_key,
    call_id_part,
    check_name,
    check_run_id,
    nested_tool_key,
    packed,
    tool_key,
)
from keel.runtime.loop_limits import admit_tool, note_tool_run, release_tool_place
from keel.runtime.permissions import require_loop_allowed, resolve_tenant_cap, system_id
from keel.runtime.stored_errors import error_fields as _error_fields
from keel.runtime.stored_errors import rebuild
from keel.runtime.tool_hold import (
    STOPS,
    Bill,
    begin_note,
    bill_noted_failure,
    bill_outrun,
    call_held,
    call_held_async,
    checkpoint_cost,
    close_bill,
    cost_dollars,
    end_note,
    estimate_cost,
    note_cost,
    noted_cost,
    release_failed_tool,
    release_noted,
    release_stopped,
    release_tool,
    renew_bill,
    reserve_tool,
    retry_clock,
    settle_orphan_tool,
    settle_replay,
    step_is_held,
    store_outcome,
    wait_owned,
    wait_owned_async,
)
from keel.runtime.tool_run import (
    NO_SCOPE,
    RunScope,
    ToolRun,
    check_caps_outside,
    open_block_of,
    paying,
    run_scope,
    stopping,
    tool_run,
)
from keel.spend.caps import (
    bind_tenant_cap,
    inner_cap,
    is_run_stop,
    no_window,
    refused_for,
    reset_tenant_cap,
)
from keel.spend.ledger import HoldLost
from keel.store.db import Store
from keel.store.dialect import KEY_STARTS, prefix_range
from keel.store.idempotency import COMPLETED, completed_result, put_completed
from keel.store.patience import rerun
from keel.store.types import Conn
from keel.telemetry import hooks as telemetry

if TYPE_CHECKING:
    from keel.policy import Policy
    from keel.runtime.control import _FenceToken

_log = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


_TOKEN = "tool"
_HEADER_SAFE = re.compile(r"\A[A-Za-z0-9._:-]{1,255}\Z")


class _Step:
    __slots__ = ("key", "attempt")

    def __init__(self, key: str, attempt: int) -> None:
        self.key = key
        self.attempt = attempt


_step: ContextVar[_Step | None] = ContextVar("keel_tool_step", default=None)


@dataclass(frozen=True)
class ApprovingCall:
    """The ``durable_tool`` call running on this context, for a ``wait_for_approval`` inside it.

    ``index`` is the call's place, or ``id-{call id}``. ``asked`` gives the call as its
    approval request keeps it (``tool_call_asked``), and raises ``TypeError`` for a value with
    no exact form.
    """

    tool: str
    index: int | str
    asked: Callable[[], dict[str, Any]]


_approving: ContextVar[ApprovingCall | None] = ContextVar("keel_approving_call", default=None)


def approving_call() -> ApprovingCall | None:
    """The loop-surface ``durable_tool`` call whose function runs here, or None."""

    return _approving.get()


@contextmanager
def _approving_as(call: ApprovingCall | None) -> Iterator[None]:
    token = _approving.set(call)
    try:
        yield
    finally:
        _approving.reset(token)


class ToolCost:
    """Return from a priced tool to settle at ``cost_usd`` instead of the reserved estimate.

    Only ``value`` is checkpointed, so a replay returns it without billing again.
    """

    def __init__(self, value: object, cost_usd: float) -> None:
        self.value = value
        self.cost_usd = cost_dollars(cost_usd)


class Retry:
    """Say how often a failing step is tried again, for ``durable_tool`` and ``Step(retry=)``.

    ``max_attempts`` counts the first call. ``backoff`` is seconds, or a function of the number
    of failed attempts. ``retry_on`` lists the exception types that try again; any other ends
    the step after one attempt.

    ``durable_tool`` keeps the count and a not-before time in the store, so a resume continues
    the count and sleeps only what is left. ``Step(retry=)`` counts inside one ``run()`` call
    and sleeps in process, so keep its ``backoff`` well under the run's ``lease_seconds``.
    """

    def __init__(
        self,
        max_attempts: int = 3,
        backoff: float | Callable[[int], float] = 0,
        retry_on: tuple[type[BaseException], ...] | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if retry_on is not None and (
            not isinstance(retry_on, tuple) or not all(isinstance(item, type) for item in retry_on)
        ):
            raise ValueError("retry_on must be a tuple of exception types")
        self.max_attempts = max_attempts
        self.backoff = backoff
        self.retry_on = retry_on
        # Set only by ``keel._clock.with_retry_clock``, for the tests.
        self._clock: Clock | None = None

    def delay_for(self, failed: int) -> float:
        raw = self.backoff(failed) if callable(self.backoff) else self.backoff
        value = float(raw)
        if value < 0 or not math.isfinite(value):
            raise ValueError(f"backoff must be zero or more seconds. Got {raw}.")
        return value

    def retries(self, exc: BaseException) -> bool:
        if isinstance(exc, _NOT_RETRIED):
            return False
        if self.retry_on is None:
            return True
        return isinstance(exc, self.retry_on)


_CONTINUE = object()
# What stops a ``Retry`` loop between attempts: ``RunCancelled`` comes from the check before each.
_STOPPED = (*STOPS, RunCancelled)


class _Hit:
    """A stored tool result, distinct from "nothing stored" when ``value`` is ``None``."""

    __slots__ = ("value",)

    def __init__(self, value: object) -> None:
        self.value = value


_NOT_RETRIED = (
    RunCancelled,
    HoldLost,
    BudgetExceeded,
    LeaseHeld,
    Fenced,
    StepMismatch,
    ToolResultError,
    PermissionDenied,
    # The function may have run: its ``reconcile`` is asked by the next call, with the store back.
    StoreUnavailable,
)


def _progress(store: Store, key: str) -> tuple[int, float]:
    record = _load(store, attempts_key(key))
    if not record:
        return 0, 0.0
    return int(record.get("attempts") or 0), float(record.get("not_before") or 0)


def _remember(
    store: Store,
    key: str,
    name: str,
    policy: Retry,
    done: int,
    exc: BaseException,
    bill: Bill | None,
) -> None:
    fields = _error_fields(exc)
    # Each failed try keeps its own error, so the report shows what each one raised: the
    # latest ``_TRIES_KEPT`` of them, by try number.
    earlier = (_load(store, attempts_key(key)) or {}).get("tries")
    kept = [one for one in earlier if isinstance(one, dict)] if isinstance(earlier, list) else []
    message = cut_head(str(fields["error_message"]), MESSAGE_LIMIT)
    kept.append({"try": done, "error": fields["error_type"], "message": message})
    record: Stored = {
        "kind": "tool_attempts",
        "name": name,
        "attempts": done,
        "max_attempts": policy.max_attempts,
        "not_before": retry_clock(policy).time() + policy.delay_for(done),
        **fields,
        "tries": kept[-_TRIES_KEPT:],
    }
    if bill is None or bill.row_id is None:
        _save(store, attempts_key(key), record, keep=False)
        return
    bill.ledger.write_held(
        bill.row_id,
        bill.token,
        bill.lease,
        lambda conn: _put(store, conn, attempts_key(key), record),
    )


# How many failed tries of one call keep their own error on its attempts row.
_TRIES_KEPT = 20


def _stamp_count(store: Store, key: str, name: str, count: int, *, status: str) -> None:
    """The attempts row is the count the report, ``keel traces`` and the dashboard show."""

    record = _load(store, attempts_key(key)) or {}
    record["kind"] = "tool_attempts"
    record["name"] = name or record.get("name") or ""
    record["attempts"] = count
    record["not_before"] = 0
    record["status"] = status
    _save(store, attempts_key(key), record, keep=False)


def _terminal(
    store: Store, key: str, digest: str, exc: BaseException, done: int, bill: Bill | None
) -> None:
    failure = {
        "ok": False,
        "args_hash": digest,
        "attempts": done,
        **_error_fields(exc),
        "owner_token": None if bill is None else bill.token,
    }
    if not _finish(store, key, failure, bill, None):
        release_tool(bill)
    _stamp_count(store, key, "", done, status="error")


def _terminal_from_record(store: Store, key: str, digest: str, record: Stored, done: int) -> None:
    _save(
        store,
        key,
        {
            "ok": False,
            "args_hash": digest,
            "attempts": done,
            "error_type": str(record.get("error_type") or "Exception"),
            "error_module": str(record.get("error_module") or "builtins"),
            "error_qualname": str(
                record.get("error_qualname") or record.get("error_type") or "Exception"
            ),
            # A stored count may hold the type only.
            "error_message": str(record.get("error_message") or ""),
            "error_args": record.get("error_args") or [],
            **{
                name: record[name]
                for name in ("error_os", "error_attrs")
                if isinstance(record.get(name), dict)
            },
        },
    )
    _stamp_count(store, key, str(record.get("name") or ""), done, status="error")


def _public_step_key(checkpoint_key: str) -> str:
    if _HEADER_SAFE.fullmatch(checkpoint_key):
        return checkpoint_key
    digest = hashlib.sha256(checkpoint_key.encode("utf-8")).hexdigest()
    return f"keel_{digest}"


def current_step_key() -> str:
    """Return a header-safe key for the running tool step, stable across resumes and workers.

    The checkpoint key is ``{run_id}:tool:{name}:{index}`` in ``durable_tool``,
    ``{run_id}:{step.name}`` in a ``run()`` tool step, and
    ``{run_id}:{step.name}:tool:{name}:{index}`` in a ``durable_tool`` that step's function
    calls. A function with a parameter named ``idempotency_key`` is passed this value, on
    both surfaces, unless the caller gave one. It is returned as-is when it is 1 to 255
    characters of ``A-Za-z0-9._:-``, otherwise as ``keel_`` plus the SHA-256 hex of its UTF-8
    (arguments are not included). Every ``Retry`` attempt gets the same value; append
    ``current_attempt()`` when a retry should be a new external call. Raises ``RuntimeError``
    outside a tool step.
    """

    frame = _step.get()
    if frame is None:
        raise RuntimeError("current_step_key() only works inside a tool step")
    return frame.key


def in_tool_step() -> bool:
    """True while a tool step's function, or its ``reconcile``, runs on this context."""

    return _step.get() is not None


def current_attempt() -> int:
    """Return the running attempt number of this tool step, starting at 1.

    A ``durable_tool`` ``Retry`` continues at the stored count, so a resume after one recorded
    failure is 2, while a crash before the count is stored repeats 1. A ``run()`` tool step
    counts the tries of its ``Step(retry=...)`` inside one ``run()`` call and starts at 1 again
    on the next start. Raises ``RuntimeError`` outside a tool step.
    """

    frame = _step.get()
    if frame is None:
        raise RuntimeError("current_attempt() only works inside a tool step")
    return frame.attempt


@contextmanager
def calling(key: str, attempt: int) -> Iterator[None]:
    token = _step.set(_Step(_public_step_key(key), attempt))
    try:
        yield
    finally:
        _step.reset(token)


@contextmanager
def _charged(state: ToolRun, bill: Bill) -> Iterator[None]:
    """Say whom a ``live_complete`` in the tool's function charges: the tool's price, else the
    run the call is in."""

    priced = not bill.hold
    with charged_by_tool(priced), paying(state, priced=priced):
        yield


def note_tool_cost(cost_usd: float) -> None:
    """From inside a tool, settle this call at ``cost_usd`` instead of the estimate.

    Note only what is spent already, not a price the tool may pay later: a call that ends
    before it paid is charged the note too. A second note replaces the first.

    Each child task, and each thread that knows its call (``asyncio.to_thread``, or
    ``contextvars.copy_context().run``), has a note of its own, and the notes are added up. So
    let each child note what it paid, right after it paid, and do not note their sum as well. A
    note that comes after the call ended, from a thread that does not know its call, or from a
    forked process is not billed, and is logged. Work that several calls share returns its cost,
    and each tool notes its own part.

    Applies only when ``durable_tool`` was given ``cost=``, and not to a call that returns a
    ``ToolCost``. A replay skips the tool and the note.
    A tool that raises, asks for a wait or an approval, is stopped by a spend cap, is cancelled
    or gets ``KeyboardInterrupt``, or returns a result that cannot be stored, after the note is
    billed the noted cost on a settled row keyed ``{step}#billed``, beside the step's released
    reservation; a resume reserves and runs the step again. A stop before any note leaves the
    spend reserved until its lease runs out.
    """

    note_cost(cost_dollars(cost_usd))


@overload
def durable_tool(
    fn: Callable[P, R],
    *,
    name: str | None = None,
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    retry: bool | Retry | None = None,
    encode: Encode | None = None,
    decode: Decode | None = None,
    cost: CostEstimate | None = None,
    system: str | None = None,
    access: str = "write",
    tenant_id: str | None = None,
    policy: Policy | None = None,
    credentials: CredentialResolver | None = None,
    reconcile: Callable[..., Any] | None = None,
    lease_seconds: float | None = None,
    spend_cap: float | None = None,
    task: str | None = None,
    call_id: Callable[[], str | None] | None = None,
    approval: str | None = None,
    approval_when: Callable[..., bool] | None = None,
) -> Callable[P, R]: ...


@overload
def durable_tool(
    fn: None = None,
    *,
    name: str | None = None,
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    retry: bool | Retry | None = None,
    encode: Encode | None = None,
    decode: Decode | None = None,
    cost: CostEstimate | None = None,
    system: str | None = None,
    access: str = "write",
    tenant_id: str | None = None,
    policy: Policy | None = None,
    credentials: CredentialResolver | None = None,
    reconcile: Callable[..., Any] | None = None,
    lease_seconds: float | None = None,
    spend_cap: float | None = None,
    task: str | None = None,
    call_id: Callable[[], str | None] | None = None,
    approval: str | None = None,
    approval_when: Callable[..., bool] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def durable_tool(
    fn: Callable[P, R] | None = None,
    *,
    name: str | None = None,
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    retry: bool | Retry | None = None,
    encode: Encode | None = None,
    decode: Decode | None = None,
    cost: CostEstimate | None = None,
    system: str | None = None,
    access: str = "write",
    tenant_id: str | None = None,
    policy: Policy | None = None,
    credentials: CredentialResolver | None = None,
    reconcile: Callable[..., Any] | None = None,
    lease_seconds: float | None = None,
    spend_cap: float | None = None,
    task: str | None = None,
    call_id: Callable[[], str | None] | None = None,
    approval: str | None = None,
    approval_when: Callable[..., bool] | None = None,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Wrap ``fn`` so each call in a run is a checkpointed step that replays instead of rerunning.

    Pin a run with ``store`` and ``run_id``, or call inside ``with wrap_messages(...)`` /
    ``with wrap_openai(...)``, which supplies the store, run id and call index. A raised
    exception is stored and re-raised on replay without calling ``fn``, unless ``retry=True``
    (the same index runs again) or a ``Retry`` policy applies. A wait ``fn`` asks for, and a
    spend cap's refusal of a call of the same run that leaves ``fn``, are not its failure:
    nothing is stored, and the next start calls ``fn`` again from its first line.

    The result is stored as JSON, and every start gets it as it was stored, the one that ran
    ``fn`` too: a tuple is a list, a dict key is text and ``1`` is ``"1"``. Of two keys that are
    one in JSON the last value stays: a warning is logged and the report has it. ``encode``
    turns a result into JSON and ``decode`` makes the value every start gets from what was
    stored.

    ``cost`` (USD, or ``(args, kwargs) -> float``) is reserved on the model-call ledger before
    ``fn`` runs, against the run's cap and ``KEEL_ACCOUNT_CAP``; over either raises
    ``BudgetExceeded`` without calling ``fn``. The run's cap is the wrapped block's, else, in a
    run only a plain ``wrap`` drives, the cap stored once a model call through it charged the
    run. With none, ``BudgetExceeded`` says how to set one.
    Success settles at the estimate, or at the ``ToolCost`` / ``note_tool_cost`` amount even
    above the cap (the next reserve is what gets refused). An exception or unstorable result
    releases the reservation; a ``note_tool_cost`` amount noted before it is billed on a
    settled row of its own. Without ``cost`` no spend row is written, but the step still holds
    the same lease, renewed while ``fn`` runs, so a second caller gets ``LeaseHeld``. Dropping
    ``cost=`` on a later attempt releases a leftover priced reservation at zero.

    ``spend_cap`` gives a priced tool a cap of its own, for a run nothing else capped: a tool
    pinned with ``store`` and ``run_id`` outside a wrapped block. The run's total spend is
    checked against it. When the run has a cap already, the smaller of the two applies. A
    new cap replaces the one the same call of the tool gave on an earlier start, not one that
    another call, another tool or a plain ``wrap`` gave.

    ``system`` and ``access`` (``"read"`` or ``"write"``, a write by default) say what the tool
    touches, in the words a ``Step`` uses. When the operator set an allow list
    (``KEEL_TOOL_ALLOW``, or the ``tools`` or ``tenants`` of the ``KEEL_POLICY`` file) or the
    run has a ``policy``, each call is checked before ``fn`` runs: against the operator's list,
    the policy's ``tools``, and the tenant's own tools. A call that is not granted, and any
    call of a tool that declares no ``system``, raises ``PermissionDenied``; nothing is
    spent, the refusal is stored with the call, the report lists it as refused, and a replay
    raises it again without reading the lists. A refusal that leaves the loop or the step
    stops the run as ``denied``. A loop that catches it and goes on ends as it ends: a block
    that returns is ``done``. With no operator list and no policy, nothing is checked.

    ``tenant_id``, ``policy``, ``credentials`` and ``task`` describe the run. Inside a wrapped
    block the tool takes them from the block, so pass them only on a pinned tool. A run has
    one policy: a tool whose own ``policy`` differs from the one of the run it is called in
    (a wrapped block's, a ``run()`` tool step's) raises ``PolicyError`` before ``fn`` runs,
    so a tool's policy never replaces the run's grants or its tenant's cap. A pinned
    tool that names no tenant, on a run already recorded under one (by ``wrap(tenant_id=)``
    or an earlier call), runs as that tenant; one that names another raises ``InputMismatch``
    before ``fn`` runs. The run is
    recorded under ``tenant_id`` (``list_runs(tenant_id=)`` finds it), and a priced call counts
    toward the tenant's cap in the policy. With a tenant and a ``system``,
    ``current_credential()`` inside ``fn`` or ``reconcile`` asks ``credentials(tenant_id,
    system)``, and every secret the tenant resolved is redacted from the stored result and
    from the error the call raises and stores, as in a ``run()`` tool step. ``task`` is the
    name the run is found under in a task table, so ``tick`` and ``keel serve`` can start it
    again.

    ``reconcile`` is a read of the real system, called with the call's arguments before every
    call of ``fn``, under the same ``current_step_key()``. ``None`` means no effect is there,
    so ``fn`` runs. Any other value means an earlier call already wrote, such as one that
    crashed before its result was stored: that value becomes the result and ``fn`` is skipped.

    ``lease_seconds`` is how long the step stays held after a worker dies in it, 30 by
    default: a second start inside that time raises ``LeaseHeld``, and one after it runs the
    step. It is above 0; the hold is renewed every third of it while ``fn`` runs.

    Inside a ``run()`` tool step's function the tool needs no ``store`` or ``run_id``: it
    takes the step's store, run, tenant, policy and credentials, and its key is the step's
    key plus ``:tool:{name}:{index}``. A call that declares no ``system`` is covered by the
    step's own grant and uses the step's system for ``current_credential()``; one that
    declares a ``system`` is checked against the run's lists, ``tool_allow=`` included.

    ``call_id`` keys each call by an id instead of by its place in the run. It is a function
    Keel calls with no arguments at the start of every call of the tool: text it returns is
    the call's id and the step is ``tool:{name}:id-{id}``, and ``None`` leaves that call to
    its place. Use it under an agent SDK whose model gives each tool call an id, so a run
    that is resumed from the SDK's own checkpoint, or that runs its tools side by side, finds
    the same step whatever order the calls come in. The id is 1 to 128 characters of
    ``A-Za-z0-9._-``; anything else raises ``ValueError`` before ``fn`` runs. Two calls with
    one id are one step: the second replays the first, or raises ``StepMismatch`` when its
    arguments differ.

    ``approval`` names an approval every call of the tool waits for before ``fn`` runs. It
    is one decision for each call, not one for the run: the first start of a call stores the
    request with the call's arguments (secrets redacted as in a stored error) and raises
    ``RunSuspended``, the run reads ``waiting``, and ``approve`` or ``deny`` answers that
    call only. The request is named ``{approval}.{tool name}.{call id}`` for a call given an
    id, else ``{approval}.{tool name}.{n}`` for the tool's n-th call, and ``approve(store,
    run_id, approval, by=..., request=...)`` with the id of the call's request
    (``pending_approvals``) answers that call. The
    decision holds for the arguments the approver was shown: a later start that reaches the
    call with other arguments raises ``ApprovedForOtherArguments`` (a ``StepMismatch``) and
    runs nothing. After an approval the next start runs ``fn``; a denial raises
    ``ApprovalDenied`` and the run reads ``denied``. A finished call replays without asking
    again. ``approval_when`` is a function of the call's own arguments that returns True for
    a call that needs the approval, such as ``lambda to, body: not to.endswith("oakline.example")``;
    other calls run at once. It must give the same answer for the same arguments. Neither
    works inside a ``run()`` tool step: make the approval a ``Step(approval=True, when=...)``
    there. A ``wait_for_approval`` that ``fn`` makes is one decision for each call too, bound
    to its arguments in the same way; ``fn`` runs again from its first line on the next start,
    so code before that wait must be free of side effects.

    Inside ``fn``, ``current_step_key()`` and ``current_attempt()`` describe this step, and a
    parameter named ``idempotency_key`` is passed ``current_step_key()`` unless the caller
    gave one. A ``threading.Thread`` started there does not inherit them: pass the key in, or
    start the thread from ``contextvars.copy_context()``.
    """

    more = _More(
        system=system_id(system),
        access=_check_access(access),
        scope=run_scope(tenant_id, policy, credentials, task),
        reconcile=_check_reconcile(reconcile),
        lease=None if lease_seconds is None else check_lease(lease_seconds),
        spend_cap=None if spend_cap is None else _tool_cap(spend_cap),
        call_id=_check_call_id(call_id),
        approval=_check_approval(approval, approval_when),
        approval_when=approval_when,
    )
    if system is not None and not more.system:
        raise ValueError('system must be a non-empty system id, such as "crm"')

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        tool: _ToolBase
        if inspect.iscoroutinefunction(func):
            tool = _AsyncTool(func, name, store, run_id, retry, encode, decode, cost, more)
        else:
            tool = _SyncTool(func, name, store, run_id, retry, encode, decode, cost, more)
        # Either class is called exactly as ``func`` is, sync or async, which one ``__call__``
        # signature cannot say.
        return cast("Callable[P, R]", tool)

    if fn is not None:
        return decorate(fn)
    return decorate


@dataclass(frozen=True)
class _More:
    """What a ``durable_tool`` was told beyond its function, name, run and price."""

    system: str = ""
    access: str = "write"
    scope: RunScope = NO_SCOPE
    reconcile: Callable[..., Any] | None = None
    lease: float | None = None
    spend_cap: float | None = None
    call_id: Callable[[], str | None] | None = None
    approval: str = ""
    approval_when: Callable[..., bool] | None = None


def _tool_cap(spend_cap: object) -> float:
    """``durable_tool(spend_cap=)`` in dollars; a ``Cap`` with a window is refused."""

    no_window(spend_cap, "spend_cap")
    return dollars(spend_cap, "spend_cap")


def _check_approval(approval: object, when: object) -> str:
    """The approval's name, ``""`` for none; raises ``ValueError`` for a bad name or rule."""

    if when is not None and not callable(when):
        raise ValueError("approval_when must be a function of the call's arguments")
    if approval is None:
        if when is not None:
            raise ValueError("approval_when needs approval=, the name of the approval to ask for")
        return ""
    if not isinstance(approval, str) or not approval.strip():
        raise ValueError("approval must be the approval's name, such as 'review'")
    name = check_name(approval.strip(), "approval")
    if ":" in name or name in RESERVED_STEP_NAMES:
        raise ValueError(
            f"approval name {name!r} must not contain ':' and must not be one of Keel's own "
            "key names, such as 'tool', 'wait' or 'done'"
        )
    return name


def _check_call_id(call_id: object) -> Callable[[], str | None] | None:
    if call_id is None:
        return None
    if not callable(call_id):
        raise ValueError(
            "call_id must be a function of no arguments that returns this call's id, or None"
        )
    return cast("Callable[[], str | None]", call_id)


def _check_access(access: object) -> str:
    if access not in ("read", "write"):
        raise ValueError(f'access must be "read" or "write", not {access!r}')
    return str(access)


def _check_reconcile(reconcile: object) -> Callable[..., Any] | None:
    if reconcile is None:
        return None
    if not callable(reconcile):
        raise ValueError("reconcile must be a function that takes the tool's arguments")
    return reconcile


def _wants_key(fn: Callable[..., Any]) -> bool:
    """True when ``fn`` has a parameter named ``idempotency_key``."""

    try:
        return "idempotency_key" in signature_of(fn).parameters
    except (TypeError, ValueError):
        # A builtin with no signature to read takes only what the caller passes.
        return False


def _with_key(fn: Callable[..., Any], kwargs: ToolKwargs) -> ToolKwargs:
    """``kwargs``, with the step's key as ``idempotency_key`` when ``fn`` asks for one."""

    if "idempotency_key" in kwargs or not _wants_key(fn):
        return kwargs
    return {**kwargs, "idempotency_key": current_step_key()}


def _open_scope(state: ToolRun) -> RunScope:
    """The scope of the open block that drives ``state``'s run, else ``state``'s own."""

    current = tool_run.get()
    if (
        current is not None
        and current is not state
        and current.store == state.store
        and current.run_id == state.run_id
    ):
        return current.scope
    return state.scope


def _merged(own: RunScope, outer: RunScope, run_id: str, tool: str) -> RunScope:
    """The tool's own scope over the open run's. A second tenant is refused, and so is a
    second policy: the run's policy holds its tenant's grants and caps, and a tool's own
    would replace them. Two policies have no one meaning, so the call raises ``PolicyError``
    before anything is checked, reserved or run."""

    if own.tenant_id and outer.tenant_id and own.tenant_id != outer.tenant_id:
        raise InputMismatch(run_id, tenants=(outer.tenant_id, own.tenant_id))
    if own.policy is not None and outer.policy is not None and own.policy != outer.policy:
        raise PolicyError(
            f"durable_tool {tool} was built with a policy= of its own, and run {run_id} "
            "already has a policy. Keel does not mix two policies: the run's policy decides "
            "what its tenant may call and spend, and the tool's would replace it. The call "
            "was not run. Remove policy= from the tool, which then takes the run's; a tool's "
            "own policy= is for a tool pinned with store= and run_id= on a run with none."
        )
    return RunScope(
        own.tenant_id or outer.tenant_id,
        own.policy or outer.policy,
        own.credentials or outer.credentials,
        own.task or outer.task,
        own.tool_allow if own.tool_allow is not None else outer.tool_allow,
        own.input if own.input is not None else outer.input,
        limits=own.limits or outer.limits,
    )


def _settle_found(state: ToolRun, key: str, saved: Stored, bill: Bill | None) -> None:
    """Settle the step's row for a result another call stored: on ``bill`` when the caller
    holds the row, else as the row its dead worker left (``settle_orphan_tool``)."""

    if bill is not None and bill.hold:
        release_tool(bill)
    elif bill is not None and bill.row_id is not None:
        if bill.ledger.step_charged(state.run_id, key):
            release_tool(bill)
        else:
            settle_replay(bill, checkpoint_cost(saved, bill.estimate))
    else:
        settle_orphan_tool(state, key, saved)


# What a ``durable_tool`` function may take that the caller does not pass.
_INJECTED = ("idempotency_key",)


# What the wrapper takes from the function. Its annotations are read from the signature: from
# Python 3.14 ``update_wrapper`` copies only the function that makes them.
_COPIED = tuple(
    name
    for name in functools.WRAPPER_ASSIGNMENTS
    if name not in ("__annotations__", "__annotate__")
)


def _annotations(signature: inspect.Signature) -> dict[str, Any]:
    """The annotations of ``signature``, as a function with it holds them."""

    empty = inspect.Signature.empty
    found = {
        name: param.annotation
        for name, param in signature.parameters.items()
        if param.annotation is not empty
    }
    if signature.return_annotation is not empty:
        found["return"] = signature.return_annotation
    return found


class _ToolBase:
    if TYPE_CHECKING:
        # The wrapper stands in for any tool, so it is called with that tool's own arguments.
        # Not a real annotation of the class: Python 3.14 would read it as the tool's.
        __call__: Callable[..., Any]

    def __init__(
        self,
        fn: Callable[..., Any],
        name: str | None,
        store: str | os.PathLike[str] | None,
        run_id: str | None,
        retry: bool | Retry | None,
        encode: Encode | None,
        decode: Decode | None,
        cost: CostEstimate | None,
        more: _More | None = None,
    ) -> None:
        self._more = more or _More()
        self._reconcile = self._more.reconcile
        # (store, run id) this tool recorded its tenant and task for, and its cap.
        self._recorded: set[tuple[str, str]] = set()
        self._capped: set[tuple[str, str]] = set()
        # (store, run id) -> the tenant the run was recorded under before this tool named none.
        self._inherited: dict[tuple[str, str], str] = {}
        self._fn = fn
        self._name = name or getattr(fn, "__name__", "") or "tool"
        self._store_path = None if store is None else os.fspath(store)
        self._run_id = check_run_id(run_id) if isinstance(run_id, str) else None
        self._retry = retry
        self._encode = encode
        self._decode = decode
        self._cost = cost
        # A pinned run keeps its own call counter, not the first ambient run's.
        self._pinned: dict[tuple[str, str], ToolRun] = {}
        update_wrapper(self, fn, assigned=_COPIED)
        # ``__wrapped__`` would hand out the bare function, and ``inspect.unwrap`` with it: a
        # call through it skips the checks, the checkpoint and the spend. The signature stays.
        delattr(self, "__wrapped__")
        self.__annotations__ = {}
        try:
            self.__signature__ = signature_of(fn)
        except (TypeError, ValueError):
            return
        self.__annotations__ = _annotations(self.__signature__)

    @property
    def __globals__(self) -> dict[str, Any]:
        """Where the names in the tool's annotations are looked up: the function's module."""

        fn: Any = inspect.unwrap(self._fn)
        while isinstance(fn, functools.partial):
            fn = inspect.unwrap(fn.func)
        if not hasattr(fn, "__globals__"):
            fn = inspect.unwrap(type(fn).__call__)
        return cast("dict[str, Any]", getattr(fn, "__globals__", {}))

    def _state(self) -> ToolRun:
        current = tool_run.get()
        path = self._store_path
        run = self._run_id
        if path is None or run is None:
            if current is None:
                raise ValueError(
                    "durable_tool needs a store and a run_id, or a wrapped run. "
                    "Pass store= and run_id=, or call it inside with wrap_messages(...), "
                    "with wrap_openai(...) or with guarded_model(...). Inside a run() tool "
                    "step it takes the step's, unless the run was given connection=."
                )
            path = path or current.store
            run = run or current.run_id
        if (
            self._store_path is None
            and self._run_id is None
            and current is not None
            and path == current.store
            and run == current.run_id
        ):
            return current
        pinned = self._pinned.get((path, run))
        if pinned is None:
            refuse_other_schema("a durable_tool outside run()")
            refuse_new_dots(path, run)
            pinned = ToolRun(path, run)
            self._pinned[(path, run)] = pinned
        return pinned

    def _lease(self, state: ToolRun) -> float | None:
        """How long this call's step stays held after its worker dies: the tool's own
        ``lease_seconds``, else that of the ``with`` block driving the run, else None for the
        default."""

        if self._more.lease is not None:
            return self._more.lease
        if state.lease is not None:
            return state.lease
        current = tool_run.get()
        if current is not None and current.store == state.store and current.run_id == state.run_id:
            return current.lease
        return None

    def _scope(self, state: ToolRun) -> RunScope:
        """Who this call is for: the tool's own arguments over those of the run it is in.

        A tool pinned to the run an open block drives takes the block's too. The first call
        for a run records the tenant and the task name with the run.
        """

        scope = _merged(self._more.scope, _open_scope(state), state.run_id, self._name)
        where = (state.store, state.run_id)
        if not state.parent and not scope.tenant_id:
            # A tool that names no tenant, on a run a plain ``wrap`` or an earlier call
            # recorded under one, runs as that tenant: its lists, its cap and its secrets.
            if where not in self._inherited:
                self._inherited[where] = loop_run_tenant(state.store, state.run_id)
            if self._inherited[where]:
                scope = replace(scope, tenant_id=self._inherited[where])
        if state.parent or where in self._recorded:
            # A ``run()`` records its own tenant and task.
            return scope
        record_loop_run(
            state.store,
            state.run_id,
            tenant=scope.tenant_id,
            task=scope.task,
            input=scope.input,
        )
        self._recorded.add((state.store, state.run_id))
        return scope

    def _seen(
        self,
        state: ToolRun,
        scope: RunScope,
        key: str,
        saved: Stored | None,
        args: ToolArgs,
        kwargs: ToolKwargs,
    ) -> telemetry.Scope:
        """This call as telemetry reports it; ``saved`` is the stored result a replay returns."""

        return telemetry.start(
            "tool",
            name=self._name,
            system=self._more.system,
            access=self._more.access,
            run_id=state.run_id,
            tenant=scope.tenant_id,
            task=scope.task,
            key=key,
            replayed=saved is not None,
            args=args,
            kwargs=kwargs,
        )

    def _key(self, state: ToolRun, index: int | str) -> str:
        if state.parent:
            return nested_tool_key(state.parent, self._name, index)
        return tool_key(state.run_id, self._name, index)

    @contextmanager
    def _bound(
        self,
        state: ToolRun,
        scope: RunScope,
        *,
        fenced: tuple[str, int] | None = None,
    ) -> Iterator[None]:
        """Bind what one call runs under, and say what to do about a ``LeaseHeld`` it raises.

        The run's fence, unless a ``run()`` step holds it already. The tenant's cap, so a
        priced call counts toward it. And the tenant's credential scope: every secret the
        tenant resolved is then redacted from what this call stores, and with a ``system``
        ``current_credential()`` works in the function.
        """

        if state.parent:
            fence_token = None
        elif fenced is not None:
            # The run's fence, read off the loop by an async call.
            fence_token = bind_fence(*fenced, state.run_id)
        else:
            fence_token = _bind_run(state)
        tenant_token = None
        credential_token = None
        try:
            tenant = scope.tenant_id
            if tenant and not state.parent:
                tenant_token = bind_tenant_cap(tenant, resolve_tenant_cap(scope.policy, tenant))
                credential_token = tool_credential.set(
                    (scope.credentials, tenant, self._more.system, known_secrets(tenant))
                )
            elif state.parent and self._more.system:
                # The step's resolver, tenant and secrets, for this tool's own system.
                outer = tool_credential.get()
                if outer is not None:
                    credential_token = tool_credential.set(
                        (outer[0], outer[1], self._more.system, outer[3])
                    )
            try:
                yield
            except LeaseHeld as held:
                _explain(held, state, self._lease(state))
                raise
        finally:
            if credential_token is not None:
                tool_credential.reset(credential_token)
            if tenant_token is not None:
                reset_tenant_cap(tenant_token)
            if fence_token is not None:
                reset_fence(fence_token)

    def _allowed(self, state: ToolRun, scope: RunScope, key: str) -> None:
        """Refuse the call, before anything is reserved, when its system is not granted."""

        require_loop_allowed(
            state.db(),
            state.run_id,
            key[len(state.run_id) + 1 :],
            self._name,
            self._more.system,
            self._more.access,
            policy=scope.policy,
            tenant=scope.tenant_id,
            tool_allow=scope.tool_allow,
            nested=bool(state.parent),
        )

    def _limited(
        self,
        state: ToolRun,
        scope: RunScope,
        key: str,
        digest: str,
        args: ToolArgs,
        kwargs: ToolKwargs,
    ) -> bool:
        """Refuse the call, before anything is reserved, past the run's tool call limits.

        The check and the call's place are one write (``admit_tool``), so calls made at once
        each count the others. Repeats are counted by what the function receives, defaults
        applied (``repeat_digest``). A call counted under the hash of its passed arguments,
        as a run whose counter was lost counts its stored calls, is a repeat too. True when
        this call took a new place.
        """

        if not scope.limits:
            return False
        repeat = repeat_digest(self._named(args, kwargs), args, kwargs)
        digests = (repeat, digest)
        return admit_tool(state.db(), state.run_id, key, self._name, digests, scope.limits)

    def _settles(
        self,
        state: ToolRun,
        scope: RunScope,
        admitted: bool,
        entered: list[bool],
        exc: Exception,
        started: int,
    ) -> bool:
        """Whether a call that raised ``exc`` changes its loop limit place.

        A call a spend cap stopped before its function was entered gives its place back, but
        only on the start that took it (``admitted``): once the function ran it may have
        charged, written or called a priced tool, so a ``BudgetExceeded`` from inside it
        keeps the place. A denial keeps it too.

        A ``retry=True`` call whose function ran and failed stores nothing, and the next call
        of the tool reuses its key. That next call runs the function again, so it is counted
        as another call (``note_tool_run``).

        A child ``os.fork`` made in the function changes nothing: the place is the parent's.
        """

        if os.getpid() != started or not scope.limits:
            return False
        if not entered[0]:
            return admitted and isinstance(exc, _NEVER_RAN)
        return self._retry is True and not self._stops_the_run(state, exc)

    def _stops_the_run(self, state: ToolRun, exc: BaseException) -> bool:
        """True when ``exc``, raised by the function, stopped the run and not this tool: a wait
        (``wait_for`` or ``wait_for_approval``), a cap's refusal of a call of this run, made by
        this function or by one beside it, an approval asked for other arguments
        (``_other_asked``), a call of this run that another call still holds, as one that was
        cancelled does until its lease ends, or a later start that took this run over
        (``Fenced``). The tool did not finish, and nothing is stored."""

        if isinstance(exc, Fenced):
            lost = str(exc.args[0]) if exc.args else ""
            return lost.startswith(f"{state.run_id}:") and is_key(lost)
        return (
            isinstance(exc, RunSuspended)
            or _other_asked(exc, state)
            or is_run_stop(exc, state.store, state.schema, state.run_id)
        )

    def _one_stop(self, state: ToolRun, exc: BaseException) -> BaseException:
        """``exc``, or one error of it when it is a group of nothing but stops of the run, as an
        ``asyncio.TaskGroup`` raises: the run then reads and goes on as after a plain stop. A
        held call says the least about why the run stopped, so any other error comes first."""

        leaves = list(_leaves(exc)) if isinstance(exc, BaseExceptionGroup) else []
        if leaves and all(self._stops_the_run(state, leaf) for leaf in leaves):
            exc = min(leaves, key=lambda leaf: isinstance(leaf, LeaseHeld | Fenced))
        block = open_block_of(state.store, state.run_id)
        if block is not None and is_run_stop(exc, state.store, state.schema, state.run_id):
            inner_cap(exc, block.cap)
        return exc

    def _same_place(self, state: ToolRun, index: int | str, exc: BaseException) -> None:
        """Give the tool's next call the place of this one, which stored nothing.

        Not after an approval that was asked for other arguments: the place is that of the call
        the approver saw, and a start that makes it goes on there (as with ``approval=``).
        """

        if isinstance(index, int) and not _other_asked(exc, state):
            state.note_retry(self._name, index)

    def _after_failure(self, state: ToolRun, key: str, entered: list[bool]) -> None:
        """Give the place back (never entered) or count the rerun (entered); see ``_settles``."""

        if entered[0]:
            note_tool_run(state.db(), state.run_id, key)
        else:
            release_tool_place(state.db(), state.run_id, key)

    def _approved(
        self, state: ToolRun, index: int | str, args: ToolArgs, kwargs: ToolKwargs
    ) -> None:
        """Return once a person approved this call; else leave the run waiting, or denied.

        One approval for each call (``durable_tool(approval=)``): its name ends in the
        call's id or its place, and its row keeps the tool's name and the call's arguments
        for whoever decides. Raises ``RunSuspended`` until a decision is stored, and
        ``ApprovalDenied`` for a denial.
        """

        name = self._more.approval
        if not name:
            return
        when = self._more.approval_when
        if when is not None and not when(*args, **kwargs):
            return
        if state.parent:
            raise ValueError(
                "durable_tool(approval=) does not work inside a run() tool step: the step "
                "would never finish. Make the approval a step of its own, "
                "Step(name, approval=True, when=...)."
            )
        from keel.ops.approval import ask_approval

        label = approval_label(name, self._name, index)
        # Raises ``TypeError`` before anything is asked for a value with no exact form. The
        # decision holds for the arguments the approver was shown, not for the place: a call
        # that differs in a default is asked again, one with other arguments refused.
        ask_approval(state.db(), state.run_id, label, self._asked(args, kwargs))

    def _approving(
        self, state: ToolRun, index: int | str, args: ToolArgs, kwargs: ToolKwargs
    ) -> ApprovingCall | None:
        """This call, for a ``wait_for_approval`` its function makes; None under ``run()``."""

        if state.parent:
            return None
        return ApprovingCall(self._name, index, functools.partial(self._asked, args, kwargs))

    def _named(self, args: ToolArgs, kwargs: ToolKwargs) -> Bound | None:
        """The call's arguments by parameter name, the function's defaults applied."""

        return bound_arguments(self._fn, args, kwargs, injected=_INJECTED)

    def _digest(self, args: ToolArgs, kwargs: ToolKwargs) -> str:
        """The hash the call is stored and approved under (``arguments_digest``)."""

        return arguments_digest(self._named(args, kwargs), args, kwargs)

    def _asked(self, args: ToolArgs, kwargs: ToolKwargs) -> dict[str, Any]:
        """The call as its approval request keeps it (``tool_call_asked``)."""

        from keel.ops.approval import tool_call_asked

        return tool_call_asked(
            self._fn, args, kwargs, self._name, injected=_INJECTED, secrets=scope_secrets()
        )

    def _reserve(self, state: ToolRun, key: str, args: ToolArgs, kwargs: ToolKwargs) -> Bill:
        check_caps_outside(state, self._scope)
        return reserve_tool(
            state,
            key,
            self._name,
            estimate_cost(self._cost, args, kwargs),
            lease=self._lease(state),
            spend_cap=self._more.spend_cap,
            policy=self._more.scope.policy or _open_scope(state).policy,
        )

    def _body(
        self, state: ToolRun, bill: Bill | None, args: ToolArgs, kwargs: ToolKwargs
    ) -> object:
        """Ask ``reconcile`` whether the write is already there, then call the function.

        What ``reconcile`` finds is the result, and the function is not called. After a
        ``reconcile`` that found nothing, a hold lost meanwhile raises ``HoldLost``: another
        worker then read nothing too and wrote, and this one must not write after it. An
        error either raises loses the tenant's secrets before it is stored or passed on.
        """

        seen = scope_secrets()
        _mark_entered()
        try:
            if self._reconcile is not None:
                found = self._reconcile(*args, **_with_key(self._reconcile, kwargs))
                if found is not None:
                    return _Found(found)
                if bill is not None and bill.row_id is not None and not renew_bill(bill):
                    raise HoldLost(bill.row_id)
            return self._fn(*args, **_with_key(self._fn, kwargs))
        except HoldLost:
            raise
        except BaseException as exc:
            clean = _cleaned(self._one_stop(state, exc), seen, self._name)
            if clean is exc:
                raise
        # Raised once the handler has ended: the unscrubbed original is then neither printed
        # with it nor reachable from it (``__context__``).
        raise clean from None

    async def _body_async(
        self, state: ToolRun, bill: Bill | None, args: ToolArgs, kwargs: ToolKwargs
    ) -> object:
        """``_body`` for an ``async def`` tool. ``reconcile`` may be sync or async."""

        seen = scope_secrets()
        _mark_entered()
        try:
            if self._reconcile is not None:
                found = self._reconcile(*args, **_with_key(self._reconcile, kwargs))
                if inspect.isawaitable(found):
                    found = await found
                if found is not None:
                    return _Found(found)
                if (
                    bill is not None
                    and bill.row_id is not None
                    and not await off_loop(renew_bill, bill)
                ):
                    raise HoldLost(bill.row_id)
            return await self._fn(*args, **_with_key(self._fn, kwargs))
        except HoldLost:
            raise
        except BaseException as exc:
            clean = _cleaned(self._one_stop(state, exc), seen, self._name)
            if clean is exc:
                raise
        # Raised once the handler has ended: the unscrubbed original is then neither printed
        # with it nor reachable from it (``__context__``).
        raise clean from None

    def _take(
        self, state: ToolRun, args: ToolArgs, kwargs: ToolKwargs
    ) -> tuple[str, int | str, Stored | None, str]:
        index: int | str
        given = None if self._more.call_id is None else self._more.call_id()
        if given is None:
            index = state.take_index(self._name)
        else:
            # The SDK's own id for the call. It takes no place in the run's count.
            index = call_id_part(given)
        key = self._key(state, index)
        digest = self._digest(args, kwargs)
        saved = _load(state.db(), key)
        if saved is not None and saved.get("args_hash") != digest:
            raise StepMismatch(state.run_id, f"tool:{self._name}:{index}")
        self._give_cap(state, index)
        return key, index, saved, digest

    def _give_cap(self, state: ToolRun, index: int | str) -> None:
        """Store the tool's own cap with the run, on its first call there.

        Under the call's step and the function's name: a restart of this call replaces the
        cap it gave before, and never the cap of another tool with the same name.
        """

        where = (state.store, state.run_id)
        cap = self._more.spend_cap
        if state.parent or cap is None or self._cost is None or where in self._capped:
            return
        by = f"{self._name}:{index}:{getattr(self._fn, '__qualname__', '')}"
        record_cap(state.store, state.run_id, cap, kind=WRAPPED_CAP, by=by)
        self._capped.add(where)

    def _refused(self, state: ToolRun, exc: Exception) -> None:
        """Say how a run goes on that a cap stopped outside a block, and record the stop."""

        current = tool_run.get()
        if (
            not isinstance(exc, BudgetExceeded)
            or state.parent
            or (
                current is not None
                and (current.store, current.run_id) == (state.store, state.run_id)
            )
        ):
            return
        db, run = state.db(), state.run_id
        if not exc._keel_kept and exc.kind == "run" and exc.limit != self._more.spend_cap:
            exc.args = (
                f"{exc}. Another call or an earlier start gave the run that cap. To go on with "
                "a higher one, call the tool inside with wrap_messages(..., run_id=..., "
                "spend_cap=...) or with wrap_openai(...).",
            )
        said = store_text(exc._reason(), scope_secrets(), MESSAGE_LIMIT)
        with contextlib.suppress(Exception), db.transaction() as conn:
            write_cap_stop(conn, run, exc, db.clock().isoformat(), said)

    def _commit(
        self,
        state: ToolRun,
        key: str,
        digest: str,
        value: object,
        bill: Bill | None,
        attempts: int | None = None,
        started: str | None = None,
    ) -> object:
        """Store the result, then settle or release ``bill``; ``attempts`` also stamps the count.

        ``started`` is when the try that made the result began, kept with it as ``started_at``.

        In a child ``os.fork`` made inside the function the step is the parent's: the value is
        returned and nothing is written.
        """

        reconciled = isinstance(value, _Found)
        if isinstance(value, _Found):
            value = value.value
        if bill is not None and bill.forked():
            return _priced(value, bill)[0]
        value, actual = _priced(value, bill)
        try:
            stored, lost = packed(
                value,
                self._encode,
                f"{self._name} returned a value that is not JSON. "
                "Pass encode and decode to durable_tool, or return a JSON value.",
            )
            # By value only, as a ``run()`` step's result is: provider keys, and the secrets of
            # the call's tenant, if it has one (``scope_secrets``).
            stored = scrub_result(stored, scope_secrets())
            if lost is not None:
                lost = store_text(lost, scope_secrets(), MESSAGE_LIMIT)
        except Exception:
            release_noted(bill)
            raise
        payload: Stored = {
            "ok": True,
            "args_hash": digest,
            "value": stored,
            "cost_usd": actual,
            # Whose call it was, for a store another version left between the two writes.
            "owner_token": None if bill is None else bill.token,
        }
        if attempts:
            payload["attempts"] = attempts
        if started:
            payload["started_at"] = started
        if lost is not None:
            # The call ran, so it is stored and settled; the record says what JSON dropped.
            payload["warning"] = lost
        if reconciled:
            # ``reconcile`` found the write an earlier call made, and the function was skipped.
            payload["reconciled"] = True
        elif bill is not None and bill.reclaimed and not attempts:
            # An earlier call stopped inside this step and stored nothing, and no
            # ``reconcile`` found its write: the function ran again. The record says so.
            payload["ran_again"] = True
        # The result and its charge are one write, and only while the step is still this
        # worker's: ``encode`` above is the caller's and can outlast the lease.
        first = _finish(state.db(), key, payload, bill, actual)
        _after_tool_checkpoint()
        outrun = None if first else _load(state.db(), key)
        if outrun is not None:
            # A worker that held the row before this one's claim stored its outcome first; that
            # outcome is the step's, and this call is billed on a row of its own.
            if bill is not None:
                bill_outrun(bill, outrun, actual)
            return self._replay(state, key, outrun, digest, made=bill)
        if attempts:
            _stamp_count(state.db(), key, self._name, attempts, status="done")
        if lost is not None:
            _log.warning("run %s: the result of %s: %s", state.run_id, self._name, lost)
        # A call that outlived the drain grace is stored and billed like any other, since the
        # provider was paid; the caller then stops, and the next worker replays the result.
        _refuse_past_grace(state)
        # What a replay returns, so every start goes on with the same value: the JSON that was
        # stored, or what ``decode`` makes of it.
        return self._replay(state, key, payload, digest)

    def _fail(
        self,
        state: ToolRun,
        index: int | str,
        key: str,
        digest: str,
        exc: BaseException,
        bill: Bill,
        started: str | None = None,
    ) -> None:
        """Store the failure and release ``bill`` in one write, as a ``Retry`` step's last
        failure does; ``HoldLost`` when another worker took the step over, which stores nothing.

        A store that raises releases nothing: the row stays reserved until its lease runs out,
        as a worker that died in the call leaves it. ``retry=True`` stores nothing: this process
        calls again. In a child ``os.fork`` made in the function nothing is written: the row
        and the step are the parent's.
        """

        if bill.forked():
            return
        if self._stops_the_run(state, exc):
            # Not the tool's failure: nothing is stored, so the start after the signal, after
            # the decision or with a higher cap calls the function again from its first line.
            # What this call noted is spent all the same.
            release_noted(bill)
            self._same_place(state, index, exc)
            return
        if self._retry is True:
            release_noted(bill)
            self._same_place(state, index, exc)
            return
        bill_noted_failure(bill)
        failure = {
            "ok": False,
            "args_hash": digest,
            **_error_fields(exc),
            "owner_token": bill.token,
            **({"started_at": started} if started else {}),
        }
        if not _finish(state.db(), key, failure, bill, None):
            release_tool(bill)

    def _hit(
        self, state: ToolRun, key: str, saved: Stored, digest: str, bill: Bill | None = None
    ) -> _Hit:
        """Free the step's row for a stored outcome, and replay it.

        ``bill`` is the caller's own live hold on the row, as in a ``Retry`` loop between
        attempts; a result is then settled on it, since the stored token is another call's.
        """

        if saved.get("ok") is True:
            _settle_found(state, key, saved, bill)
        else:
            release_failed_tool(state, key, saved)
        return _Hit(self._replay(state, key, saved, digest))

    def _replay(
        self, state: ToolRun, key: str, saved: Stored, digest: str, made: Bill | None = None
    ) -> object:
        """The stored outcome of this call; ``StepMismatch`` when it is of other arguments.

        ``_take`` compares what was stored when the call began. Another worker can store the
        step after that, so the arguments are compared at every replay, once the step's row is
        settled. ``made`` is the bill of a call whose function ran before the clash was found.
        """

        if saved and saved.get("args_hash") != digest:
            step = f"tool:{self._name}:{key.rpartition(':')[2]}"
            clash = StepMismatch(state.run_id, step, billed=made is not None and not made.hold)
            if made is not None:
                clash.add_note(f"Keel: {self._name} ran for this call. Its result is not stored.")
            raise clash
        if saved.get("ok") is True:
            value = saved.get("value")
            return self._decode(value) if self._decode is not None else value
        failed = rebuild(saved)
        if isinstance(failed, BudgetExceeded):
            # Beside the text, which a loop may have sent to the model: that must not change.
            failed._keel_kept = _kept_refusal(state, key, saved)
            failed.add_note(f"Keel: {failed._keel_kept}")
        raise failed

    def _replay_saved(
        self, state: ToolRun, key: str, digest: str, bill: Bill | None
    ) -> _Hit | None:
        """The result another worker stored first as a ``_Hit``, or ``None`` when nothing is."""

        try:
            saved = _load(state.db(), key)
            if saved is None:
                return None
            if saved.get("ok") is True:
                _settle_found(state, key, saved, bill)
            else:
                # A stored failure charges no row, so the one this call reserved goes.
                release_tool(bill)
            return _Hit(self._replay(state, key, saved, digest))
        except BaseException:
            close_bill(bill)
            raise

    def _retry_sync(
        self,
        key: str,
        index: int | str,
        state: ToolRun,
        digest: str,
        args: ToolArgs,
        kwargs: ToolKwargs,
    ) -> object:
        policy = self._retry
        assert isinstance(policy, Retry)
        bill: Bill | None = None
        try:
            while True:
                try:
                    ensured = self._before_attempt(state, key, digest, policy, bill)
                except _STOPPED:
                    raise
                except BaseException:
                    if _load(state.db(), key) is not None:
                        release_tool(bill)
                    raise
                if isinstance(ensured, _Hit):
                    release_tool(bill)
                    return ensured.value
                done, _not_before = _progress(state.db(), key)
                if bill is None:
                    _refuse_after_block(state, self._name)
                    bill = self._reserve(state, key, args, kwargs)
                elif not renew_bill(bill):
                    saved = _load(state.db(), key)
                    if saved is not None:
                        try:
                            return self._hit(state, key, saved, digest).value
                        finally:
                            release_tool(bill)
                    raise HoldLost(bill.row_id or 0)
                outcome = self._one_sync(
                    key, index, state, digest, args, kwargs, policy, done, bill
                )
                if outcome is not _CONTINUE:
                    return outcome
        except _STOPPED:
            # During the backoff, or a store call around an attempt: nothing was spent.
            release_stopped(bill)
            raise
        finally:
            close_bill(bill)

    async def _retry_async(
        self,
        key: str,
        index: int | str,
        state: ToolRun,
        digest: str,
        args: ToolArgs,
        kwargs: ToolKwargs,
    ) -> object:
        policy = self._retry
        assert isinstance(policy, Retry)
        bill: Bill | None = None
        try:
            while True:
                try:
                    ensured = await self._before_attempt_async(state, key, digest, policy, bill)
                except _STOPPED:
                    raise
                except BaseException:
                    if _load(state.db(), key) is not None:
                        await off_loop(release_tool, bill)
                    raise
                if isinstance(ensured, _Hit):
                    await off_loop(release_tool, bill)
                    return ensured.value
                done, _not_before = _progress(state.db(), key)
                if bill is None:
                    _refuse_after_block(state, self._name)
                    bill = await _reserve_off_loop(lambda: self._reserve(state, key, args, kwargs))
                elif not await off_loop(renew_bill, bill):
                    saved = _load(state.db(), key)
                    if saved is not None:
                        try:
                            return self._hit(state, key, saved, digest).value
                        finally:
                            await off_loop(release_tool, bill)
                    raise HoldLost(bill.row_id or 0)
                outcome = await self._one_async(
                    key, index, state, digest, args, kwargs, policy, done, bill
                )
                if outcome is not _CONTINUE:
                    return outcome
        except _STOPPED:
            await _release_stopped_off_loop(bill)
            raise
        finally:
            await _close_off_loop(bill)

    def _before_attempt(
        self, state: ToolRun, key: str, digest: str, policy: Retry, bill: Bill | None
    ) -> _Hit | None:
        """Cancel, replay a stored row, or wait out the backoff while renewing ``bill``.

        A caller with no bill raises ``LeaseHeld`` rather than sleeping while another owner's
        lease is live; an expired lease is claimed after the wait.
        """

        while True:
            state.left_stop = ensure_running(state.db(), state.run_id)
            saved = _load(state.db(), key)
            if saved is not None:
                # ``bill`` still holds the row here: it was renewed through the last attempt.
                return self._hit(state, key, saved, digest, bill)
            done, not_before = _progress(state.db(), key)
            if done >= policy.max_attempts:
                return _Hit(self._exhausted(state, key, digest, done))
            if not_before > retry_clock(policy).time():
                if bill is None and step_is_held(state, key) and not draining():
                    raise refused_for(LeaseHeld(key), state.store, state.schema, state.run_id)
                if not wait_owned(policy, not_before, bill):
                    if _release_for_drain(state, key, bill):
                        raise Drained(state.run_id)
                    saved = _load(state.db(), key)
                    if saved is not None:
                        return self._hit(state, key, saved, digest)
                    assert bill is not None and bill.row_id is not None
                    raise HoldLost(bill.row_id)
                continue
            if _past_grace() and bill is not None:
                # The last attempt failed and nothing is in flight, so the row goes now.
                _release_for_drain(state, key, bill)
            _refuse_past_grace(state)
            return None

    async def _before_attempt_async(
        self, state: ToolRun, key: str, digest: str, policy: Retry, bill: Bill | None
    ) -> _Hit | None:
        while True:
            state.left_stop = ensure_running(state.db(), state.run_id)
            saved = _load(state.db(), key)
            if saved is not None:
                # ``bill`` still holds the row here: it was renewed through the last attempt.
                return self._hit(state, key, saved, digest, bill)
            done, not_before = _progress(state.db(), key)
            if done >= policy.max_attempts:
                return _Hit(self._exhausted(state, key, digest, done))
            if not_before > retry_clock(policy).time():
                if bill is None and step_is_held(state, key) and not draining():
                    raise refused_for(LeaseHeld(key), state.store, state.schema, state.run_id)
                if not await wait_owned_async(policy, not_before, bill):
                    if await off_loop(_release_for_drain, state, key, bill):
                        raise Drained(state.run_id)
                    saved = _load(state.db(), key)
                    if saved is not None:
                        return self._hit(state, key, saved, digest)
                    assert bill is not None and bill.row_id is not None
                    raise HoldLost(bill.row_id)
                continue
            if _past_grace() and bill is not None:
                await off_loop(_release_for_drain, state, key, bill)
            _refuse_past_grace(state)
            return None

    def _one_sync(
        self,
        key: str,
        index: int | str,
        state: ToolRun,
        digest: str,
        args: ToolArgs,
        kwargs: ToolKwargs,
        policy: Retry,
        done: int,
        bill: Bill,
    ) -> object:
        ready = self._replay_saved(state, key, digest, bill)
        if ready is not None:
            return ready.value
        started = state.db().clock().isoformat()

        def commit(value: object) -> object:
            return self._commit(state, key, digest, value, bill, done + 1, started)

        def failed(exc: Exception) -> object:
            return self._failed_attempt(state, key, digest, bill, policy, done, exc, index)

        note = begin_note(state.run_id, self._name)
        try:
            with calling(key, done + 1), _charged(state, bill):
                return call_held(
                    bill,
                    lambda: self._body(state, bill, args, kwargs),
                    commit,
                    failed,
                )
        finally:
            end_note(note)

    async def _one_async(
        self,
        key: str,
        index: int | str,
        state: ToolRun,
        digest: str,
        args: ToolArgs,
        kwargs: ToolKwargs,
        policy: Retry,
        done: int,
        bill: Bill,
    ) -> object:
        ready = self._replay_saved(state, key, digest, bill)
        if ready is not None:
            return ready.value

        started = state.db().clock().isoformat()

        def commit(value: object) -> object:
            return self._commit(state, key, digest, value, bill, done + 1, started)

        def failed(exc: Exception) -> object:
            return self._failed_attempt(state, key, digest, bill, policy, done, exc, index)

        note = begin_note(state.run_id, self._name)
        try:
            with calling(key, done + 1), _charged(state, bill):
                return await call_held_async(
                    bill,
                    functools.partial(self._body_async, state, bill, args, kwargs),
                    commit,
                    failed,
                )
        finally:
            end_note(note)

    def _failed_attempt(
        self,
        state: ToolRun,
        key: str,
        digest: str,
        bill: Bill | None,
        policy: Retry,
        done: int,
        exc: Exception,
        index: int | str,
    ) -> object:
        """Record a failed attempt without letting go of the step.

        A terminal failure is stored and the row released in one write, and a retryable one
        renews the row with the write that counts it. Either raises ``HoldLost``, and stores
        nothing, when another worker took the step over.
        In a child ``os.fork`` made in the function, ``exc`` is raised and nothing is written.
        """

        if bill is not None and bill.forked():
            raise exc
        if self._stops_the_run(state, exc):
            # Not a failed try (``_fail``). A tool with no block has the same place next time.
            release_noted(bill)
            self._same_place(state, index, exc)
            raise exc
        bill_noted_failure(bill)
        done += 1
        if not policy.retries(exc) or done >= policy.max_attempts:
            _terminal(state.db(), key, digest, exc, done, bill)
            raise exc
        _remember(state.db(), key, self._name, policy, done, exc, bill)
        return _CONTINUE

    def _exhausted(self, state: ToolRun, key: str, digest: str, done: int) -> object:
        saved = _load(state.db(), key)
        if saved is None:
            record = _load(state.db(), attempts_key(key)) or {}
            _terminal_from_record(state.db(), key, digest, record, done)
            saved = _load(state.db(), key)
        return self._replay(state, key, saved or {}, digest)


class _SyncTool(_ToolBase):
    def __call__(self, *args: Any, **kwargs: Any) -> object:
        with self._state().in_use() as state, stopping(state.store, state.run_id):
            _refuse_after_block(state, self._name)
            scope = self._scope(state)
            key, index, saved, digest = self._take(state, args, kwargs)
            with (
                self._bound(state, scope),
                self._seen(state, scope, key, saved, args, kwargs) as seen,
            ):
                admitted = False
                if saved is None:
                    self._allowed(state, scope, key)
                    admitted = self._limited(state, scope, key, digest, args, kwargs)
                entered = [False]
                started = os.getpid()
                token = _entered.set(entered)
                try:
                    if saved is None:
                        self._approved(state, index, args, kwargs)
                    with _approving_as(self._approving(state, index, args, kwargs)):
                        value = self._call_sync(key, index, saved, state, digest, args, kwargs)
                except Exception as exc:
                    if not entered[0]:
                        self._refused(state, exc)
                    if self._settles(state, scope, admitted, entered, exc, started):
                        self._after_failure(state, key, entered)
                    raise
                finally:
                    _entered.reset(token)
                seen.set(result=value)
                return value

    def _call_sync(
        self,
        key: str,
        index: int | str,
        saved: Stored | None,
        state: ToolRun,
        digest: str,
        args: ToolArgs,
        kwargs: ToolKwargs,
    ) -> object:
        if saved is not None:
            return self._hit(state, key, saved, digest).value
        if isinstance(self._retry, Retry):
            return self._retry_sync(key, index, state, digest, args, kwargs)
        state.left_stop = ensure_running(state.db(), state.run_id)
        _refuse_past_grace(state)
        _refuse_after_block(state, self._name)
        bill = self._reserve(state, key, args, kwargs)
        ready = self._replay_saved(state, key, digest, bill)
        if ready is not None:
            close_bill(bill)
            return ready.value
        started = state.db().clock().isoformat()

        def commit(value: object) -> object:
            return self._commit(state, key, digest, value, bill, started=started)

        def failed(exc: Exception) -> NoReturn:
            self._fail(state, index, key, digest, exc, bill, started)
            raise exc

        note = begin_note(state.run_id, self._name)
        try:
            with calling(key, 1), _charged(state, bill):
                return call_held(
                    bill,
                    lambda: self._body(state, bill, args, kwargs),
                    commit,
                    failed,
                )
        except STOPS:
            release_stopped(bill)
            raise
        finally:
            end_note(note)
            close_bill(bill)


class _AsyncTool(_ToolBase):
    async def __call__(self, *args: Any, **kwargs: Any) -> object:
        with self._state().in_use(begin=False) as state, stopping(state.store, state.run_id):
            _refuse_after_block(state, self._name)
            # Store calls run off the loop: opening the store or waiting for its write lock
            # would stall every task on it.
            await off_loop(state.begin)
            scope = await off_loop(self._scope, state)
            key, index, saved, digest = await off_loop(self._take, state, args, kwargs)
            fenced = (
                None if state.parent else await off_loop(clear_queued, state.store, state.run_id)
            )
            with (
                self._bound(state, scope, fenced=fenced),
                self._seen(state, scope, key, saved, args, kwargs) as seen,
            ):
                admitted = False
                if saved is None:
                    await off_loop(self._allowed, state, scope, key)
                    admitted = await off_loop(
                        self._limited, state, scope, key, digest, args, kwargs
                    )
                entered = [False]
                started = os.getpid()
                token = _entered.set(entered)
                try:
                    if saved is None:
                        await off_loop(self._approved, state, index, args, kwargs)
                    with _approving_as(self._approving(state, index, args, kwargs)):
                        value = await self._call_async(
                            key, index, saved, state, digest, args, kwargs
                        )
                except Exception as exc:
                    if not entered[0]:
                        await off_loop(self._refused, state, exc)
                    if self._settles(state, scope, admitted, entered, exc, started):
                        await off_loop(self._after_failure, state, key, entered)
                    raise
                finally:
                    _entered.reset(token)
                seen.set(result=value)
                return value

    async def _call_async(
        self,
        key: str,
        index: int | str,
        saved: Stored | None,
        state: ToolRun,
        digest: str,
        args: ToolArgs,
        kwargs: ToolKwargs,
    ) -> object:
        if saved is not None:
            return self._hit(state, key, saved, digest).value
        if isinstance(self._retry, Retry):
            return await self._retry_async(key, index, state, digest, args, kwargs)
        state.left_stop = await off_loop(lambda: ensure_running(state.db(), state.run_id))
        _refuse_past_grace(state)
        _refuse_after_block(state, self._name)
        bill = await _reserve_off_loop(lambda: self._reserve(state, key, args, kwargs))
        try:
            ready = await off_loop(self._replay_saved, state, key, digest, bill)
        except STOPS:
            await _release_stopped_off_loop(bill)
            await _close_off_loop(bill)
            raise
        if ready is not None:
            await _close_off_loop(bill)
            return ready.value

        started = state.db().clock().isoformat()

        def commit(value: object) -> object:
            return self._commit(state, key, digest, value, bill, started=started)

        def failed(exc: Exception) -> NoReturn:
            self._fail(state, index, key, digest, exc, bill, started)
            raise exc

        note = begin_note(state.run_id, self._name)
        try:
            with calling(key, 1), _charged(state, bill):
                return await call_held_async(
                    bill,
                    functools.partial(self._body_async, state, bill, args, kwargs),
                    commit,
                    failed,
                )
        except STOPS:
            await _release_stopped_off_loop(bill)
            raise
        finally:
            end_note(note)
            # It starts once the store call before it has ended, even after a cancel
            # (``off_loop``).
            await _close_off_loop(bill)


# A call that ends with this before its function was entered never ran: a spend cap refused
# its reservation. It gives back its loop limit place (``release_tool_place``). A denial is
# read on a later start than the one that took the place, so it keeps the place.
_NEVER_RAN = (BudgetExceeded,)


def _other_asked(exc: BaseException, state: ToolRun) -> bool:
    """True when an approval of this run refused ``exc``'s call: it was asked for other arguments.

    It refused this start and not the tool: one with the arguments the approver saw goes on.
    """

    return isinstance(exc, ApprovedForOtherArguments) and exc.run_id == state.run_id


# Set by each ``durable_tool`` call to a flag its function's entry turns True
# (``_mark_entered``). A list, so a body run on another task still marks the call's own flag.
_entered: ContextVar[list[bool] | None] = ContextVar("keel_tool_entered", default=None)


def _mark_entered() -> None:
    flag = _entered.get()
    if flag is not None:
        flag[0] = True


class _Found:
    """What ``reconcile`` found: the result of a call whose function was skipped."""

    __slots__ = ("value",)

    def __init__(self, value: object) -> None:
        self.value = value
        telemetry.event("tool.found")


def _cleaned(exc: BaseException, seen: list[str], name: str) -> BaseException:
    """``exc`` with exact known secrets redacted in place, as a tool step's error is: the
    tenant's (``seen``) and the provider keys. An ``Exception`` that still shows one is
    replaced (``CredentialInError``). The stored copy loses the same values and no more
    (``_error_fields``), so the live call and a replay raise the same text."""

    known = exact_secrets(seen)
    if not known:
        return exc
    return scrub_error(exc, known, name)


def _explain(held: LeaseHeld, state: ToolRun, lease: float | None) -> None:
    """Say when the lease runs out and what to do, as ``run()`` does (``explain_lease``)."""

    try:
        db = state.db()
    except Exception:
        # The step is still held, whatever went wrong opening the store.
        return
    # A loop's own code drives a run with no task name; ``tick`` starts the others.
    own_code = not state.parent and not state.scope.task
    explain_lease(held, db, tool_lease_seconds() if lease is None else lease, own_code=own_code)


def _priced(value: object, bill: Bill | None) -> tuple[object, float]:
    if isinstance(value, _Found):
        value = value.value
    noted = noted_cost()
    if isinstance(value, ToolCost):
        return value.value, value.cost_usd
    if noted is not None:
        return value, noted
    if bill is None:
        return value, 0.0
    return value, bill.estimate


async def _reserve_off_loop(reserve_bill: Callable[[], Bill]) -> Bill:
    """``reserve_bill()`` off the loop. A cancel meanwhile gives the reserved row back."""

    box: dict[str, Bill] = {}

    def reserve() -> Bill:
        box["bill"] = reserve_bill()
        return box["bill"]

    try:
        return await off_loop(reserve)
    except STOPS:
        await _release_stopped_off_loop(box.get("bill"))
        await _close_off_loop(box.get("bill"))
        raise


async def _close_off_loop(bill: Bill | None) -> None:
    """Close ``bill`` on Keel's pool, since it waits for any renewal of the hold still running.

    In a forked child there is no renewal and nothing to close, and the event loop the child
    copied may not run at all, so it closes in place.
    """

    if bill is not None and bill.forked():
        close_bill(bill)
        return
    await off_loop(close_bill, bill)


async def _release_stopped_off_loop(bill: Bill | None) -> None:
    """``release_stopped`` on Keel's pool, where a cancel cannot cut it short.

    A forked child releases nothing: the row is the parent's.
    """

    if bill is None or bill.spending or bill.forked():
        return
    await off_loop(release_tool, bill)


def _bind_run(state: ToolRun) -> _FenceToken:
    owner, fence = clear_queued(state.store, state.run_id)
    return bind_fence(owner, fence, state.run_id)


def _refuse_past_grace(state: ToolRun) -> None:
    """Raise ``Drained`` once the drain grace has run out, so no further call starts.

    The orchestrator may kill the process at any moment now, and a call it kills is paid for at
    the provider and dropped. A call already running when the grace ended is stored and billed
    when it returns (``_commit``), and this is raised after that.
    """

    if _past_grace():
        raise Drained(state.run_id, abandon=True)


def _refuse_after_block(state: ToolRun, name: str) -> None:
    """Raise ``BlockClosed`` when the wrapped block this call was made in has ended.

    The call was made in a context copied inside the block (an agent SDK's worker thread or
    task) and began after the block stored the run's outcome. Called before anything is
    written or reserved; a call past that point finishes and is billed once.
    """

    current = tool_run.get()
    if current is None or not current.ended:
        return
    if current is state or (current.store, current.run_id) == (state.store, state.run_id):
        raise BlockClosed(state.run_id, name)


def _past_grace() -> bool:
    return grace_expired() or exit_requested()


def _release_for_drain(state: ToolRun, key: str, bill: Bill | None) -> bool:
    """Drop the backoff hold so the next worker can continue now."""

    if not draining() and not exit_requested():
        return False
    record = _load(state.db(), attempts_key(key))
    if record is not None:
        record["not_before"] = 0
        try:
            _finish(state.db(), attempts_key(key), record, bill, None, keep=False)
        except HoldLost:
            # The step is another worker's, and so is its count.
            return True
    release_tool(bill)

    mark_queued(state.store, state.run_id, schema=state.schema)
    return True


def _after_tool_checkpoint() -> None:
    """Test seam: runs once a tool's result is stored and its row settled."""


def _load(store: Store, key: str) -> Stored | None:
    payload = completed_result(store.fetchone(COMPLETED, (key,)))
    return payload if isinstance(payload, dict) else None


def _put(store: Store, conn: Conn, key: str, payload: Stored, *, keep: bool = False) -> bool:
    at = store.clock().isoformat()
    return put_completed(conn, key, payload, token=_TOKEN, at=at, keep=keep)


def _leaves(group: BaseExceptionGroup[Any]) -> Iterator[BaseException]:
    for one in group.exceptions:
        if isinstance(one, BaseExceptionGroup):
            yield from _leaves(one)
        else:
            yield one


def _kept_refusal(state: ToolRun, key: str, saved: Stored) -> str:
    """What to do about a cap's refusal that is stored as the outcome of the tool at ``key``.

    A refusal of the tool's own run stores nothing now (``_stops_the_run``). A stored one is
    from Keel 0.4.2 or earlier, from another run or store, or the user's own. None of them says
    that the function can run again without repeating what it did.
    """

    tail = key.removeprefix(f"{state.run_id}:")
    step, also, them = tail, "", "the tool"
    if not tail.startswith("tool:"):
        step = tail.split(":", 1)[0]  # A retry of the ``run()`` step runs its tools again too.
    elif same := _same_refusals(state, key, saved):
        also, them = f", only={json.dumps(same)}", "each of these tools"
    return (
        f"This refusal is stored as the outcome of {tail}, so a higher cap does not change it. "
        "Keel 0.4.2 or earlier stored it, or it came from another run, another store or your own "
        "code. The tool is not called again, because it may have acted before the refusal. Start "
        f'a new run id, or call retry_from(store, run_id, "{step}"{also}, by=...) if it is safe '
        f"to call {them} again."
    )


def _same_refusals(state: ToolRun, key: str, saved: Stored) -> list[str]:
    """The tool calls that stored the same refusal as ``key`` did and started after it.

    A refusal that passed through several tools was stored for each, and ``key`` run again meets
    the next one. A call beside ``key`` can look the same, so a person has to name them.
    """

    head = f"{state.run_id}:"
    rows = state.db().fetchall(
        f"SELECT key, status, result FROM idempotency WHERE {KEY_STARTS} ORDER BY key",
        prefix_range(f"{head}tool:"),
    )
    same = []
    for row in rows:
        found, tail = completed_result(row), str(row["key"]).removeprefix(head)
        if (
            str(row["key"]) != key
            and isinstance(found, dict)
            and all(found.get(name) == saved.get(name) for name in ("error_type", "error_message"))
            and str(found.get("started_at")) >= str(saved.get("started_at"))
        ):
            same.append(tail)
    return same


@rerun
def _save(store: Store, key: str, payload: Stored, *, keep: bool = True) -> bool:
    """Store ``payload`` under ``key``; with ``keep``, False when an outcome is there already."""

    with store.transaction() as conn:
        return _put(store, conn, key, payload, keep=keep)


def _finish(
    store: Store,
    key: str,
    payload: Stored,
    bill: Bill | None,
    cost: float | None,
    *,
    keep: bool = True,
) -> bool:
    """``_save`` with the settle of the row ``bill`` holds at ``cost``, or its release for None,
    in the same transaction (``store_outcome``). ``keep=False`` writes over what is there."""

    if bill is None or bill.row_id is None:
        return _save(store, key, payload, keep=keep)
    return store_outcome(bill, lambda conn: _put(store, conn, key, payload, keep=keep), cost)
