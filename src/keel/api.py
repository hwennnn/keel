"""The values a task is built from and a run returns, and the type names its signatures use.

This is the stable home of the small types a caller's own annotations need: ``JSON``,
``Stored``, ``ToolFn``, ``Clock``, ``CostEstimate``, ``Encode``, ``Decode`` and ``Conn``. The
modules that use them can move in a 0.x release; these import lines do not.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias, get_args

# Re-exported: ``with_retry_clock`` is how a test or a demo gives a ``Retry`` its ``Clock``, and
# ``Conn`` is the connection a ``Store.transaction()`` block hands out.
from keel._clock import with_retry_clock as with_retry_clock
from keel.store.types import Conn as Conn

if TYPE_CHECKING:
    from keel.llm.types import ModelClient
    from keel.runtime.tool_step import Retry

# A JSON value as a caller passes it in. ``Mapping`` and ``Sequence`` instead of ``dict`` and
# ``list``, so a ``dict[str, str]`` or a tuple is accepted without a cast.
JSON: TypeAlias = "None | bool | int | float | str | Sequence[JSON] | Mapping[str, JSON]"

# A stored JSON object read back, such as a step's checkpoint or the run's input. The values
# are ``Any`` because the caller wrote them and knows their shape: with ``JSON`` there, every
# ``outputs["plan"]["text"]`` would need a cast.
Stored: TypeAlias = dict[str, Any]

# A tool takes whatever arguments its step declares, plus ``prior`` and ``input`` when it names
# them, and returns any value JSON can store, so neither side can be narrowed.
ToolFn = Callable[..., Any]

# ``Step(when=...)``: a function of ``prior`` and ``input``, each taken only if it names it.
WhenFn = Callable[..., bool]

# What the caller passed to its own ``durable_tool``: any positional and keyword values.
ToolArgs = tuple[Any, ...]
ToolKwargs = dict[str, Any]
# ``durable_tool(cost=...)``: dollars, or a function of the call's arguments that returns them.
CostEstimate = float | Callable[[ToolArgs, ToolKwargs], float]

# ``durable_tool(encode=..., decode=...)``. ``encode`` takes the tool's own result type and
# ``decode`` gives it back, so both ends are the caller's types: ``object`` there would refuse
# an ``encode(value: Invoice)``.
Encode = Callable[[Any], object]
Decode = Callable[[Any], Any]


class Clock(Protocol):
    """Wall-clock seconds, and a ``sleep`` that moves them.

    ``with_retry_clock(Retry(...), clock)`` gives a ``Retry`` one, so a test's backoff does
    not wait.
    """

    def time(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


# ``Step(until=...)``: a function of ``prior`` and ``input`` that returns the wait's deadline.
UntilFn = Callable[..., datetime]

# ``Step(shows=...)``: what an approval's approver sees, a dict, or a function of ``prior`` and
# ``input`` that returns one.
ShowsFn = Callable[..., Mapping[str, Any]]


@dataclass(frozen=True)
class Tool:
    """Register a function the task may call; ``prior`` and ``input`` are injected.

    A function with a parameter named ``prior`` gets every earlier step's output, and one
    named ``input`` gets the run's input. Neither is a ``Step(args=...)`` key.

    The result is stored as JSON, and every step and start reads it as stored: a tuple is a
    list and a dict key is text. Of two keys that are one in JSON,
    such as ``1`` and ``"1"``, the last value stays: a warning is logged and the report has it.

    ``reconcile`` is an optional read of the real system with ``fn``'s arguments, run before
    every call of ``fn`` under the same ``current_step_key()``. ``None`` means no effect is
    visible, so ``fn`` runs; any other value means an earlier call already wrote (say, before a
    crash lost the checkpoint), so that value becomes the step result and ``fn`` is skipped.
    Check steps never call ``reconcile``.

    ``approval`` names an approval each tool step that calls ``fn`` waits for, as
    ``durable_tool(approval=)`` does in a wrapped loop. The request is named
    ``{approval}.{tool name}.{step name}`` and shows the step's ``args``; the run reads
    ``waiting`` until ``approve`` or ``deny`` answers it with the request's id
    (``pending_approvals``), a denial ends the run ``denied``, and the decision holds only for
    the arguments it was shown. ``approval_when`` is a function of the step's ``args`` (and
    ``prior`` and ``input`` if it names them) that returns True for a call that needs the
    approval; other calls run at once. It must give the same answer for the same arguments.
    A check step never waits.
    """

    name: str
    fn: ToolFn
    reconcile: ToolFn | None = None
    approval: str | None = None
    approval_when: Callable[..., bool] | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Step:
    """Name one step of a task; omit ``tool`` for a model step.

    ``system`` is the id a tool step touches (required for tool steps, unset for model steps),
    and ``access`` is ``"read"`` or ``"write"``, defaulting to a write check.

    ``wait=True`` makes the run wait (status ``waiting``), with no tool or model call, until
    ``signal(store, run_id, name, payload)`` stores the payload as the step output; the process
    may exit meanwhile. ``timeout`` counts seconds from first reaching the step; on expiry
    ``on_timeout="stop"`` ends the run ``failed`` and ``"continue"`` outputs
    ``{"timed_out": True}``, which makes an unsignalled wait a durable timer.

    ``until`` sets the deadline as a moment instead of a number of seconds, for a date that
    differs per run, such as a hire's start date. It is a function that returns a ``datetime``
    with a timezone and takes ``prior`` and ``input``, each only if it has a parameter of that
    name. It is called once, when the run first reaches the step, and the deadline is stored:
    a resume or a restart reads the stored one, so the deadline does not move. A moment
    already past takes the ``on_timeout`` path on that same start. A ``datetime`` with no
    timezone is refused, as is any other value, and the run stops ``failed`` at the step.
    ``retry_from`` over the step drops the deadline, so it is computed again. A step takes
    ``timeout`` or ``until``, not both.

    ``approval=True`` is a wait whose signal comes from ``approve`` or ``deny``. A denial ends
    the run ``denied``; ``on_timeout`` must stay ``"stop"``. ``timeout`` or ``until`` is when
    the request expires.

    ``shows`` is what the approver of an approval step sees, since the step has no tool call
    to show: a dict of JSON values, or a function of ``prior`` and ``input`` (each only if it
    has a parameter of that name) that returns one, such as ``lambda prior: {"draft":
    prior["draft"]["text"]}``. It is stored on the request less the tenant's exact secrets,
    shown wherever a tool call's arguments would be (``pending_approvals``, ``keel runs
    show``, ``GET /runs/<id>``, the dashboard), and it is part of the request: when it
    changes, a decision made on the old one does not hold and the request is asked again.
    Keep the function free of side effects; it is called on every start that reaches the step.

    ``check=True`` makes a tool step a check: its function returns ``None`` or ``True`` when the
    work is done, else a reason, a list of reasons, or ``False``. A failed check is not stored
    as finished; the run ends ``failed`` with the reasons, keeps them on ``{run}:failed``, and
    checks again on the next start. A check that raises an ordinary error is a failed check
    whose reason names the error. A pass stores ``{"verified": True}``, except among the
    checks that end the task: when one of those fails, none of their passes is kept, so the
    next start reads every one of them again.

    ``prompt`` is the instruction a model step adds to the goal; the model receives it in
    ``StepInput.prompt``. Only model steps take one.

    ``model`` picks the model that answers this model step instead of ``run(model=...)``: a
    name from ``run(models={...})``, or the model itself (a ``StepInput -> str`` function or a
    client with ``complete``). A client is reserved and settled per call against the run's
    caps, as one passed to ``run(model=...)`` is. Each try stores the model's name, so the
    report says which model a step used. Only model steps take one.

    ``when`` decides in code whether the step runs. It is a function that returns ``True`` or
    ``False`` and takes ``prior`` (every earlier step's output) and ``input`` (the run's
    input), each only if it has a parameter of that name, as a tool does. It is called once,
    when the run first reaches the step, and the answer is stored: a resume reads the stored
    answer and does not ask again, so a ``when`` that reads a clock cannot change its mind.
    On ``False`` the step is skipped: nothing is called, reserved or charged, a wait or an
    approval does not stop the run, a check neither passes nor fails, and later steps find no
    entry for it in ``prior``. A ``when`` that raises, or returns anything but a ``bool``,
    stops the run ``failed`` at this step, and the next start asks it again. ``retry`` does
    not cover it. ``retry_from`` over the step drops the answer, so the step is decided
    again. Keep it cheap and free of side effects: it gets no credential and no tool.

    ``retry`` is a ``Retry``. Without one, a step that raises is not called again in that
    ``run()``: the error is raised and the next start tries the step again. With one, the step
    is tried up to ``max_attempts`` times per ``run()``, sleeping ``backoff`` between tries,
    for the errors ``retry_on`` names. A cancel, a drain or a stop request ends the tries:
    the run checks for one before and after each backoff and starts no further try. A write
    step (``access="write"``, not a check) takes a ``retry`` only when its tool has a
    ``reconcile``, which is asked before every try; without it a retry after a lost reply
    would write twice. Waits take none.
    """

    name: str
    prompt: str = ""
    tool: str | None = None
    args: Mapping[str, JSON] = field(default_factory=dict)
    system: str | None = None
    access: Literal["read", "write"] = "write"
    wait: bool = False
    timeout: float | None = None
    on_timeout: Literal["stop", "continue"] = "stop"
    approval: bool = False
    check: bool = False
    retry: Retry | None = field(default=None, compare=False)
    model: ReplyFn | ModelClient | str | None = field(default=None, compare=False)
    when: WhenFn | None = field(default=None, compare=False)
    until: UntilFn | None = field(default=None, compare=False)
    shows: ShowsFn | Mapping[str, JSON] | None = field(default=None, compare=False)


@dataclass(frozen=True)
class StepInput:
    """What a model step sees: the goal, this step, and every earlier step's output.

    ``prior`` maps each earlier step's name to its stored checkpoint, in step order: a model
    step's ``{"text": ...}``, a tool step's dict or a wait's payload (``{"value": ...}`` for
    one that is no dict). It is read back from the store, so a resumed run gives a step the
    same input as the first attempt did. ``input`` is the run's input, the ``input=`` its first
    start passed.
    ``messages()`` is the chat form Keel sends to a client passed as ``model=``.
    """

    goal: str
    step: str
    prompt: str = ""
    prior: Mapping[str, Stored] = field(default_factory=dict, hash=False)
    input: Mapping[str, Any] = field(default_factory=dict, hash=False)

    def messages(self) -> list[dict[str, str]]:
        """Return a system message with the goal and a user message with the step, the run's
        input and prior.

        A model step's output appears as its text, a string ``value`` as itself, and any other
        output as compact JSON.
        """

        system = (
            f"Goal: {self.goal}\n"
            "You are carrying out one step of this goal. Reply with that step's output only."
        )
        parts = [f"Step: {self.step}"]
        if self.prompt:
            parts.append(f"Instruction: {self.prompt}")
        if self.input:
            parts.append(f"Input: {_render(dict(self.input))}")
        if self.prior:
            earlier = "\n".join(f"[{name}] {_render(out)}" for name, out in self.prior.items())
            parts.append(f"Earlier steps:\n{earlier}")
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join(parts)},
        ]


ReplyFn = Callable[[StepInput], str]


def _render(output: object) -> str:
    if isinstance(output, dict):
        text, value = output.get("text"), output.get("value")
        if isinstance(text, str) and set(output) == {"text"}:
            return text
        if set(output) == {"value"} and isinstance(value, str):
            return value
    return json.dumps(output, ensure_ascii=False, separators=(",", ":"), default=str)


class ReplyText(str):
    """Carry a replayed completion with a flag for a reply that had no text.

    A live reply is a plain ``str`` of the full text. Keel checkpoints the whole reply, so a
    replay is the whole text too, and a late bill replays the reply it paid for.
    ``replayed_without_text`` means a ``reply`` passed through a replayed value that had no
    text; a model step never stores one: a paid call whose reply was not checkpointed makes
    the step call the model again.
    """

    replayed_without_text: bool

    def __new__(
        cls,
        value: str,
        *,
        replayed_without_text: bool = False,
    ) -> ReplyText:
        text = str.__new__(cls, value)
        text.replayed_without_text = replayed_without_text
        return text


RunState = Literal["done", "waiting", "denied", "failed", "cancelled", "interrupted"]


RUN_STATUSES: tuple[str, ...] = get_args(RunState)

# What the store says about a run: the ``RunState`` words, plus two for a run that ``run()``
# has not returned for.
OperatorState = Literal[
    "done", "waiting", "denied", "failed", "cancelled", "interrupted", "queued", "running"
]


@dataclass(frozen=True)
class Waiting:
    """The step a waiting run waits on.

    ``kind`` is ``"approval"`` for ``Step(approval=True)`` and ``"wait"`` otherwise.
    ``deadline`` is when the timeout fires (UTC), or ``None`` for a wait with no timeout.
    ``request`` is the id of the approval
    request a person is asked now, or ``None`` for a wait: pass it to ``approve`` or ``deny``
    as ``request=`` so the decision holds only for the request they saw.
    """

    step: str
    kind: Literal["approval", "wait"]
    deadline: datetime | None = None
    request: str | None = None


@dataclass(frozen=True)
class RunResult:
    """What one call to ``run`` left behind.

    ``status`` is one of:

    - ``done``: every step finished.
    - ``waiting``: waits on ``waiting_on``; ``signal``, ``approve`` or ``deny``, then run again.
    - ``denied``: a person denied an approval; ``reason`` says who and why.
    - ``failed``: a check failed or a wait timed out; ``reason`` says why and ``failed_steps``
      names the steps. Fix the cause and run again, or ``retry_from`` a step. A run whose
      step raised also reads ``failed`` in the store (``run_status``, the report), though
      that call raised the error instead of returning a result.
    - ``cancelled``: an operator cancelled the run; it does not start again.
    - ``interrupted``: this process was asked to stop (SIGTERM or a drain) between steps; run
      again to continue.

    ``outputs`` maps each finished step to its checkpoint. ``replayed`` names the steps this
    call restored from a checkpoint instead of running, in step order; each has an entry in
    ``outputs``. ``skipped`` names the steps whose ``Step(when=...)`` answered ``False``, in
    step order, whether this call asked or read the stored answer; they have no entry in
    ``outputs``. ``charged_usd`` is what the run has been charged so far (reserved plus
    settled), the figure ``spend_cap`` checks.
    """

    run_id: str
    status: RunState
    outputs: dict[str, Stored]
    replayed: tuple[str, ...]
    skipped: tuple[str, ...]
    charged_usd: float = 0.0
    waiting_on: Waiting | None = None
    reason: str = ""
    failed_steps: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpendTotal:
    """One run's spend in dollars, counted one way: ``own`` or ``with_children``.

    ``settled_usd`` is what settled. ``charged_usd`` adds what is reserved under a live lease,
    as the cap check counts it: a reservation whose lease ran out is not a charge.
    """

    settled_usd: float = 0.0
    charged_usd: float = 0.0


@dataclass(frozen=True)
class RunStatus:
    """Report what one run has reserved, settled, fenced and late-billed.

    ``charged_usd`` is reserved plus settled and can exceed ``spend_cap``: ``late_billed``
    counts settled rows marked because a call returned after the owner token was lost, or
    because a replay settled a stored result's row after its lease ran out.
    ``fenced`` counts spans with status ``fenced``. A root run's figures include its children;
    a child's are its own rows against the root cap, so its ``over_cap`` can be False while
    the tree is over. ``own`` is the run's own spend and ``with_children`` adds every run
    below it (children, their children, and so on), whatever the run's place in the tree;
    ``child_runs`` counts those runs. A call is checked against the ``with_children`` total of
    the root, the run with no parent. ``waiting``/``wait_name`` name a pending wait,
    and ``wait_deadline`` is when that wait or approval times out: a ``datetime`` in UTC, the
    moment ``keel runs show --json`` gives as ``waiting_on.deadline``, or ``None`` when the
    run has no pending wait or the wait has no deadline. ``paused`` means ``pause_run`` holds
    the run or its tenant, and ``pause_reason`` says who paused it (``paused by NAME``); a
    paused run is never ``ready``. ``cancelled`` means a cancel
    request is stored, ``failed`` means ``status`` is ``failed``, and ``ready`` is True
    when a start now would move the run on. ``spend_cap`` is ``None`` when none was passed
    and the store has none for the run.

    ``stopped_by_cap`` is True for a ``failed`` run whose last start stopped because a call
    did not fit a spend cap (``BudgetExceeded``): the run's own cap, the tenant's or the
    account's. Such a run is not ``ready``, since whether it can go on depends on the caps
    the next start is given. ``tick`` and ``keel runs tick`` check that and start it again
    once the cap has room.

    ``stopped_by_limit`` is True for a ``failed`` run whose last start stopped at a loop
    limit (``LoopLimit``): ``max_turns``, ``max_tool_calls`` or ``max_repeats``. ``tick``
    does not start it again; raise the limit and start it from your code.

    ``ready`` covers three cases: the run is ``waiting`` and its signal or approval decision
    is stored or its deadline has passed, it is ``queued`` by ``retry_from``, or it is
    ``interrupted``. Nothing starts a ready run for you: start it again, or let ``tick`` or
    ``keel runs tick`` do so.

    ``status`` uses the words ``RunResult.status`` uses, with the same meanings: ``done``,
    ``waiting``, ``denied``, ``failed``, ``cancelled`` or ``interrupted``. Two more name a run
    that ``run()`` has not returned for: ``queued`` (set to start again by ``retry_from``, or
    accepted by the HTTP queue, and not started yet) and ``running`` (an attempt holds the run
    now). ``status`` is ``None`` when the store has no trace of the run. A missing SQLite file
    raises ``UnknownStore``.

    ``pruned_at`` is when ``keel runs prune`` removed the run, a ``datetime`` in UTC, and
    ``None`` for a run that was not pruned. ``status`` is ``None`` for a pruned run too: the
    store keeps the run id and that date, nothing else of the run.
    """

    run_id: str
    spend_cap: float | None
    reserved: int
    reserved_usd: float
    settled: int
    settled_usd: float
    released: int
    charged_usd: float
    fenced: int
    late_billed: int
    late_billed_usd: float
    over_cap: bool
    waiting: bool = False
    wait_name: str = ""
    cancelled: bool = False
    failed: bool = False
    ready: bool = False
    status: OperatorState | None = None
    own: SpendTotal = field(default_factory=SpendTotal)
    with_children: SpendTotal = field(default_factory=SpendTotal)
    child_runs: int = 0
    stopped_by_cap: bool = False
    wait_deadline: datetime | None = None
    paused: bool = False
    pause_reason: str = ""
    stopped_by_limit: bool = False
    pruned_at: datetime | None = None


@dataclass(frozen=True)
class SpendMeasure:
    """``run_status`` spend figures without a store; no ``spend_cap`` means ``over_cap`` is
    False. ``own``, ``with_children`` and ``child_runs`` mean what they mean on ``RunStatus``."""

    reserved: int = 0
    reserved_usd: float = 0.0
    settled: int = 0
    settled_usd: float = 0.0
    released: int = 0
    charged_usd: float = 0.0
    fenced: int = 0
    late_billed: int = 0
    late_billed_usd: float = 0.0
    spend_cap: float | None = None
    over_cap: bool = False
    own: SpendTotal = field(default_factory=SpendTotal)
    with_children: SpendTotal = field(default_factory=SpendTotal)
    child_runs: int = 0
