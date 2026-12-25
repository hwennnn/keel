"""The Temporal workflow that drives one run of a task.

Each attempt is one activity that calls the runtime with the workflow's
run id. The store keeps the checkpoints, the spend ledger and the lease,
so a retried attempt replays finished steps and bills nothing twice.
Temporal adds the schedule, the retries and the choice of worker.

This module is replayed inside the workflow sandbox, so it names
activities by string and uses nothing of the runtime. The one ``keel``
import below is a constant. The sandbox imports this module's parent
packages too, and their ``__init__`` import the whole runtime:
``keel.temporal.workflow_runner`` passes every other ``keel`` module
through, so none of that code runs in the sandbox.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Any

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError, CancelledError

from keel._cli import TEMPORAL_TASK_QUEUE

TASK_QUEUE = TEMPORAL_TASK_QUEUE
ATTEMPT = "keel.attempt"
DELIVER = "keel.deliver"
# The error type of a delivery the runtime cannot read, such as one with an empty name.
INVALID_DELIVERY = "InvalidDelivery"
# The error type of a delivery that kept failing for a reason other than an away store. The
# workflow moves it behind the other deliveries, and drops it after ``DEFER_LIMIT`` rounds.
DELIVERY_DEFERRED = "DeliveryDeferred"
DEFER_LIMIT = 3
# The error type of an approve or deny for an approval step the run has not reached yet.
EARLY_DECISION = "ApprovalEarly"
# A delivery that failed with one of these can never apply, so the workflow drops it.
_DROPPED = frozenset(
    {"SignalConflict", "ApprovalRefused", "StaleApproval", "CancelRefused", INVALID_DELIVERY}
)
# Early decisions the workflow keeps at once. A decision past this many is dropped and logged:
# the list rides along when the workflow continues as new.
KEPT_LIMIT = 16
# Refused decisions the ``refused_decisions`` query lists, the latest ones. An older deny is
# listed too: it still holds back an approve.
REFUSED_KEPT = 50
# Characters of each text of a refused decision that are kept: the list rides along too.
REFUSED_TEXT = 300
# Head of the patch ids (``RunWorkflow._as_now``). It is asked only where the commands differ from
# Keel 0.4.2 and earlier, and when a deny is refused. So another history has no marker, and one that
# an earlier Keel recorded there replays as it ran.
_DECISIONS_KEPT = "keel-decisions-kept"
# Why an approve was dropped after a deny that never reached the store.
_DENIED_BEFORE = (
    "a deny of this request came first and could not be stored. Send the deny again. To approve "
    "after all, store the decision with `keel runs approve` and send resume"
)
# What became of one delivery.
_STORED, _EARLY, _DROPPED_ITEM, _DEFERRED = "stored", "early", "dropped", "deferred"

# A heartbeat every few seconds lets the server notice a dead worker
# within this window instead of the whole attempt timeout.
HEARTBEAT_TIMEOUT = timedelta(seconds=30)
ATTEMPT_TIMEOUT = timedelta(hours=24)
_FAILURE_TYPES = {
    "denied": "RunDenied",
    "failed": "RunFailed",
    "cancelled": "RunCancelled",
}
# An attempt that ends with one of these gave the run back without finishing or failing it:
# a drain stopped it between steps, or another worker still held a step when the attempt
# stopped waiting for it. The workflow runs another attempt, and neither counts as a failure.
HANDED_BACK = frozenset({"interrupted", "held"})
# The pause before that attempt doubles from one second up to this many.
HANDBACK_PAUSE = 60
# Past this many events, or this many bytes, the workflow continues as new. Each wake of a
# waiting run adds a handful of events. Temporal warns at 10 MB of history and ends the
# workflow at 50 MB.
HISTORY_LIMIT = 10_000
HISTORY_BYTES = 8 * 1024 * 1024


@dataclass
class Delivery:
    """A write to the run's store: ``signal``, ``approve``, ``deny`` or ``cancel``.

    ``name`` is the wait name for a signal and the step for a decision, and ``request`` the
    id of the approval request a decision was made on, if it names one.
    """

    task: str
    run_id: str
    kind: str
    name: str = ""
    payload: Any = None
    by: str = ""
    note: str | None = None
    request: str | None = None


@dataclass
class RunRequest:
    """Start ``task`` from the worker's table as ``run_id``.

    ``max_attempts`` bounds the retries of one attempt that raised; 0 is
    unlimited. An attempt whose error another try would meet again is not retried, nor is
    one that failed in a write step whose tool has no ``reconcile``. ``input`` is the run's
    input, a dict of JSON values that the first attempt stores with the run. ``kept`` and
    ``refused`` are the workflow's own: the early decisions it keeps, and the latest
    ``REFUSED_KEPT`` decisions it refused, which it carries over when it continues as new.
    Leave them empty when you start a run.
    """

    task: str
    run_id: str
    max_attempts: int = 10
    input: dict[str, Any] | None = None
    kept: list[Delivery] = field(default_factory=list)
    refused: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RunOutcome:
    """What one attempt left behind: the ``RunResult`` fields the workflow decides on.

    ``status`` is the run's status. The workflow returns ``"done"``, waits on ``"waiting"``,
    runs another attempt on ``"interrupted"`` (a drain gave the run back) and on ``"held"``
    (another worker still holds a step), and fails on the rest. The workflow's own result is
    never one of those two. ``steps`` names the steps that have an output, ``replayed`` the ones
    this attempt read back and ``skipped`` the ones whose ``when`` answered no. ``wait`` is the
    step a waiting run waits on and ``wake_in`` the seconds until its deadline, or ``None``
    when the wait has none. ``reason`` says why a run stopped.

    The outputs themselves are not here: Temporal writes an activity's result into the
    workflow history, which holds 2 MB a payload. They stay in the store. Read them with
    ``run_report(store, run_id)["steps"]``, where each step has its ``result``.

    ``attempt`` is which try of the activity returned this, from 1.
    """

    run_id: str
    status: str
    steps: list[str] = field(default_factory=list)
    replayed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    wait: str = ""
    wake_in: float | None = None
    reason: str = ""
    attempt: int = 1


@dataclass
class WaitSignal:
    """The payload for the run's wait named ``name``."""

    name: str
    payload: Any = None


@dataclass
class Decision:
    """An approve or deny for the approval step ``step``, recorded with ``by``.

    ``request`` is required, by keyword: the id of the request the person saw
    (``waiting_on.request``, ``keel.pending_approvals``), as ``keel.approve(request=...)``
    takes it. Building a ``Decision`` without it, or with an empty one, raises ``TypeError``,
    so code written for a Keel that did not need it fails where it builds the decision. An
    empty ``step`` or ``by`` raises ``ValueError``: a signal gets no answer, so the sender would
    not learn that the run refused it. A decision whose request was asked again since is refused
    by the run; the workflow logs it and lists it in its ``refused_decisions`` query.
    """

    step: str
    by: str
    note: str | None = None
    request: str = field(kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.request, str) or not self.request.strip():
            raise TypeError(
                "Decision needs request=, the id of the request the person read: "
                "handle's run waiting_on.request, or keel.pending_approvals(store, run_id)"
            )
        for name, value in (("step", self.step), ("by", self.by)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Decision {name} must be non-empty text")


def _text(value: str | None) -> str:
    """``value`` as a refused decision keeps it and as two are compared: trimmed and cut, and
    trimmed where it was cut, so a kept text gives itself again."""

    return (value or "").strip()[:REFUSED_TEXT].strip()


def _go_together(one: Delivery, other: Delivery) -> bool:
    """Whether the order of the two counts: they name the same step, or the same request."""

    asked = _text(one.request)
    return one.name == other.name or (bool(asked) and asked == _text(other.request))


def _remembered(refused: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The latest ``REFUSED_KEPT`` of ``refused``, behind each older deny, the last of its kind."""

    older = {
        (one["step"], one["request"]): one
        for one in refused[:-REFUSED_KEPT]
        if one["kind"] == "deny"
    }
    return [*older.values(), *refused[-REFUSED_KEPT:]]


@workflow.defn(name="keel-run")
class RunWorkflow:
    """Run attempts until the task finishes, waking a waiting run on a signal or its deadline.

    The ``signal``, ``approve`` and ``deny`` signals store the same rows as
    ``keel.signal`` and ``keel.approve`` before the next attempt. A write the runtime refuses
    because it can never apply is logged and dropped. A write that fails because the store is
    away is retried with backoff for as long as it takes: a store that is away for a minute
    loses no approval and no cancel. Any other failed write is retried ``DELIVERY_TRIES``
    times, moved behind the other deliveries together with the later ones for the same step
    or request, and logged and dropped after ``DEFER_LIMIT`` rounds. ``refused_decisions``
    lists each decision that was refused or dropped.

    A ``deny`` that was refused or dropped, for any reason, holds back every later ``approve``
    of the request it named: the workflow refuses that approve. One that named no request holds
    back every approve of its step, and one that named no step either, every approve of the
    run. This needs every worker of the task queue on a Keel that does it: one on 0.4.2 or
    earlier lets the approve pass. The run waits on for a deny it can store. Someone who still
    wants to approve stores that outside the workflow (CLI, HTTP or Python) and sends
    ``resume``.

    An ``approve`` or ``deny`` must name the request its person read
    (``Decision.request``); one without it is refused and dropped, also one sent before the run
    reached its step, since no request existed then for anyone to read. One whose id is not
    asked yet is kept, up to ``KEPT_LIMIT`` of them, and delivered when an attempt returns
    waiting on the step, where it is refused unless that step asks the same request. A kept
    one whose write fails is tried again like any other.
    ``resume`` only wakes the run, for a decision stored elsewhere (CLI or HTTP).
    Cancelling the workflow stores the runtime's cancel mark, so a running attempt stops at
    its next step boundary.

    An attempt that raised is retried up to ``max_attempts`` times, unless its error says
    another try would meet it again or it failed in a write step whose tool has no
    ``reconcile``: the worker marks those non-retryable. An attempt that gave the
    run back (``HANDED_BACK``) is not a failure and does not count toward that: the workflow
    pauses and runs another one, for as long as it takes.

    A run that ends ``denied``, ``failed`` or ``cancelled`` fails the workflow with an
    ``ApplicationError`` of type ``RunDenied``, ``RunFailed`` or ``RunCancelled`` whose message
    is the run's reason. A refusal (``PermissionDenied``, ``BudgetExceeded``) fails it with an
    error of that type.
    """

    @workflow.init
    def __init__(self, req: RunRequest) -> None:
        self._req = req
        self._inbox: list[Delivery] = []
        # Decisions for approval steps the run has not reached yet.
        self._kept: list[Delivery] = list(req.kept)
        # Decisions refused or dropped, for the ``refused_decisions`` query.
        self._refused = _remembered(req.refused)
        self._woken = False
        # For ``_as_now``: how often it was asked, and whether the answer was yes.
        self._asked = 0
        self._marked = False

    @workflow.run
    async def run(self, req: RunRequest) -> RunOutcome:
        # Tries that raised before the run was handed back, and hand-backs in a row.
        spent = handbacks = 0
        if any(one["kind"] == "deny" for one in self._refused):
            # The marker of ``_refuse`` stayed behind in the workflow that continued as this one.
            self._as_now()
        try:
            while True:
                await self._deliver_inbox()
                if self._history_full():
                    workflow.continue_as_new(
                        replace(req, kept=list(self._kept), refused=list(self._refused))
                    )
                # A resume that lands while the attempt runs still wakes the park.
                self._woken = False
                outcome = await self._attempt(req, spent)
                if outcome.status in HANDED_BACK:
                    # The tries that raised before this one still count toward the limit.
                    spent += max(0, outcome.attempt - 1)
                    handbacks += 1
                    await self._park(min(HANDBACK_PAUSE, 2 ** min(handbacks - 1, 10)))
                    continue
                spent = handbacks = 0
                if outcome.status == "done":
                    return outcome
                if outcome.status != "waiting":
                    raise ApplicationError(
                        outcome.reason or f"run {req.run_id} is {outcome.status}",
                        type=_FAILURE_TYPES[outcome.status],
                        non_retryable=True,
                    )
                if await self._deliver_kept(outcome.wait):
                    # The decision the run was about to wait for is stored. Go on at once.
                    continue
                await self._park(outcome.wake_in)
        except asyncio.CancelledError:
            await self._store(self._delivery("cancel", "", by="temporal"))
            raise

    @workflow.signal
    def signal(self, item: WaitSignal | None = None) -> None:
        if item is None:
            # It names no wait. Without the default it would fail every workflow task.
            workflow.logger.warning("a signal with no payload was dropped")
            return
        self._inbox.append(self._delivery("signal", item.name, payload=item.payload))

    # A payload that is not a ``Decision`` (an older client's, with no request) still arrives as
    # a plain object: the worker refuses it, and ``refused_decisions`` lists it. Dropped while
    # decoding instead, it would leave no trace, and a history that holds one would not replay.
    # So does one with no payload at all, which would otherwise fail every workflow task.
    @workflow.signal
    def approve(self, decision: Decision | dict[str, Any] | None = None) -> None:
        self._inbox.append(self._decision("approve", decision))

    @workflow.signal
    def deny(self, decision: Decision | dict[str, Any] | None = None) -> None:
        self._inbox.append(self._decision("deny", decision))

    @workflow.query
    def refused_decisions(self) -> list[dict[str, Any]]:
        """The decisions this workflow refused or dropped, latest last: what the sender could
        not learn from a signal. Each has ``kind``, ``step``, ``by``, ``request`` and ``why``.
        """

        return list(self._refused)

    def _as_now(self) -> bool:
        """Whether to do as this Keel does. False only while a history that an earlier Keel wrote
        is replayed.

        Temporal keeps the first answer to a patch id for the whole workflow. With one id, a
        workflow in which an earlier Keel once took the old way would take it for good, so a no is
        asked again under a new id. A yes leaves a marker, and no earlier Keel can go on from there.
        """

        if not self._marked:
            self._asked += 1
            self._marked = workflow.patched(f"{_DECISIONS_KEPT}-{self._asked}")
        return self._marked

    def _decision(self, kind: str, decision: Decision | dict[str, Any] | None) -> Delivery:
        if isinstance(decision, Decision):
            return self._delivery(
                kind, decision.step, by=decision.by, note=decision.note, request=decision.request
            )
        raw = decision if isinstance(decision, dict) else {}
        note, request = raw.get("note"), raw.get("request")
        return self._delivery(
            kind,
            str(raw.get("step") or ""),
            by=str(raw.get("by") or ""),
            note=note if isinstance(note, str) else None,
            request=request if isinstance(request, str) and request.strip() else None,
        )

    def _refuse(self, item: Delivery, why: str) -> None:
        """Remember a decision that was refused or dropped, for ``refused_decisions``."""

        if item.kind not in ("approve", "deny"):
            return
        if item.kind == "deny":
            # A worker of an earlier Keel would let the next approve pass. It cannot go on with a
            # workflow that has this marker, so Temporal waits for a worker that holds it back.
            self._as_now()
        self._refused.append(
            {
                "kind": item.kind,
                "step": _text(item.name),
                "by": _text(item.by),
                "request": _text(item.request) or None,
                "why": why[:REFUSED_TEXT],
            }
        )
        self._refused = _remembered(self._refused)

    def _denied(self, item: Delivery) -> bool:
        """Whether ``item`` approves what a deny that never reached the store was for.

        One that is kept for another step counts when it names the same request: a request
        belongs to one step, so that deny has the wrong name. One kept for the same step is
        stored before ``item``, in the order they were sent.
        """

        if item.kind != "approve":
            return False
        step, request = _text(item.name), _text(item.request)
        for kept in self._kept:
            if kept.kind == "deny" and kept.name != item.name and _text(kept.request) == request:
                return True
        for one in self._refused:
            if one["kind"] == "deny":
                named = _text(one["request"])
                if named == request if named else _text(one["step"]) in ("", step):
                    return True
        return False

    @workflow.signal
    def resume(self) -> None:
        self._woken = True

    def _history_full(self) -> bool:
        info = workflow.info()
        if info.get_current_history_length() > HISTORY_LIMIT:
            return True
        return info.get_current_history_size() > HISTORY_BYTES or bool(
            info.is_continue_as_new_suggested()
        )

    async def _park(self, wake_in: float | None) -> None:
        try:
            await workflow.wait_condition(
                lambda: self._woken or bool(self._inbox),
                timeout=None if wake_in is None else timedelta(seconds=wake_in),
            )
        except TimeoutError:
            pass

    def _delivery(self, kind: str, name: str, **fields: Any) -> Delivery:
        return Delivery(self._req.task, self._req.run_id, kind, name, **fields)

    async def _attempt(self, req: RunRequest, spent: int = 0) -> RunOutcome:
        # 0 is unlimited. Tries that raised before a hand-back come off the limit.
        limit = max(1, req.max_attempts - spent) if req.max_attempts else 0
        try:
            # An activity named by a string is untyped; ``result_type`` is what decodes it.
            outcome: RunOutcome = await workflow.execute_activity(
                ATTEMPT,
                req,
                result_type=RunOutcome,
                start_to_close_timeout=ATTEMPT_TIMEOUT,
                heartbeat_timeout=HEARTBEAT_TIMEOUT,
                # A cancel stops the attempt through the store's cancel mark, at its next step
                # boundary. Requesting an activity cancel as well adds a command that races the
                # attempt's own completion: when the attempt finishes during the cancel's
                # workflow task, Temporal's time-skipping test server refuses the task
                # (ACTIVITY_UNKNOWN) and the workflow never gets another one.
                cancellation_type=workflow.ActivityCancellationType.ABANDON,
                retry_policy=RetryPolicy(
                    maximum_interval=timedelta(minutes=1),
                    maximum_attempts=limit,
                ),
            )
            return outcome
        except ActivityError as err:
            cause = err.cause
            if isinstance(cause, CancelledError):
                # The workflow was cancelled while this attempt ran.
                raise asyncio.CancelledError from err
            if isinstance(cause, ApplicationError):
                raise ApplicationError(
                    cause.message, *cause.details, type=cause.type, non_retryable=True
                ) from err
            raise

    async def _deliver_inbox(self) -> None:
        # Rounds each deferred item has had, by the item's ``id()``.
        rounds: dict[int, int] = {}
        while self._inbox:
            # The item leaves the inbox once it is settled, so a cancel that lands during
            # its delivery does not lose it.
            item = self._inbox[0]
            settled = await self._store(item)
            self._inbox.pop(0)
            tried = rounds.pop(id(item), 0) + 1
            if settled == _EARLY:
                self._keep(item)
            elif settled == _DEFERRED:
                if tried >= DEFER_LIMIT:
                    workflow.logger.warning(
                        "%s for %r kept failing and was dropped", item.kind, item.name
                    )
                    self._refuse(item, "kept failing")
                    continue
                # Behind the others: one failing item never blocks the ones after it.
                rounds[id(item)] = tried
                with_it = [other for other in self._inbox if _go_together(item, other)]
                if with_it and self._as_now():
                    # Those for the same step or request go with it, in the order they were sent:
                    # the first decision wins, so an approve must not pass a deny sent before it.
                    self._inbox = [o for o in self._inbox if not _go_together(item, o)]
                    self._inbox += [item, *with_it]
                else:
                    self._inbox.append(item)

    def _keep(self, item: Delivery) -> None:
        if len(self._kept) >= KEPT_LIMIT:
            workflow.logger.warning(
                "%s for %s came before the run reached that step, and %d early decisions are "
                "already kept: dropped",
                item.kind,
                item.name,
                KEPT_LIMIT,
            )
            self._refuse(item, "too many early decisions")
            return
        self._kept.append(item)

    async def _deliver_kept(self, step: str) -> bool:
        """Store the decisions kept for ``step``, which the run now waits on. True if one took.

        One that is still early stays kept. One that kept failing goes to the front of the
        inbox with those behind it, and is tried again there, where giving up is listed.
        """

        mine = [item for item in self._kept if item.name == step]
        if not mine:
            return False
        self._kept = [item for item in self._kept if item.name != step]
        taken = False
        for at, item in enumerate(mine):
            # The first decision wins, as it does for two sent to a waiting run.
            settled = await self._store(item)
            taken = taken or settled == _STORED
            if settled not in (_EARLY, _DEFERRED):
                continue
            if not self._as_now():
                # Replaying a history of an earlier Keel, which lost the decision here.
                workflow.logger.warning("%s for %r was not delivered", item.kind, item.name)
                self._refuse(item, "not delivered")
            elif settled == _EARLY:
                self._kept.append(item)
            else:
                self._inbox[:0] = mine[at:]
                break
        return taken

    async def _store(self, item: Delivery) -> str:
        """Deliver ``item`` to the run's store: ``_STORED``, ``_EARLY``, ``_DEFERRED`` or
        ``_DROPPED_ITEM``.

        A cancel of the workflow during the delivery is raised, not swallowed: the run loop
        stores the cancel mark for it.
        """

        # Asked only here, so a history in which an earlier Keel stored the approve replays.
        if self._denied(item) and self._as_now():
            workflow.logger.warning("%s for %r came after a deny: refused", item.kind, item.name)
            self._refuse(item, _DENIED_BEFORE)
            return _DROPPED_ITEM
        try:
            await workflow.execute_activity(
                DELIVER,
                item,
                start_to_close_timeout=timedelta(minutes=1),
                retry_policy=RetryPolicy(
                    maximum_interval=timedelta(seconds=60),
                    maximum_attempts=0,
                ),
            )
            return _STORED
        except ActivityError as err:
            cause = err.cause
            kind = cause.type if isinstance(cause, ApplicationError) else None
            if isinstance(cause, CancelledError):
                raise asyncio.CancelledError from err
            if kind == EARLY_DECISION:
                return _EARLY
            if kind == DELIVERY_DEFERRED:
                return _DEFERRED
            if kind not in _DROPPED:
                # Not a refusal, and not retryable: the worker has no such task, for one.
                raise
            # ``%r`` escapes any control character in the name; the cause is already scrubbed.
            workflow.logger.warning("%s for %r was refused: %s", item.kind, item.name, cause)
            self._refuse(item, str(cause))
            return _DROPPED_ITEM
