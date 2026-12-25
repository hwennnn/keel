"""Start or resume a run with ``run``, ``async_run`` or ``App``.

``run`` and ``App.run`` check their arguments, open the attempt, and hand the steps to
``steps.run_steps``; they return a ``RunResult``. ``keel.temporal`` runs the same ``App`` as a
Temporal workflow.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import sys
import threading
from collections.abc import Collection, Mapping, Sequence
from contextvars import Token
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, TypeAlias, cast

from keel._aio import caller_loop, is_async, not_awaited, run_sync
from keel._checks import as_dollars, check_lease, dollars, signature_of
from keel._money import usd
from keel.api import JSON, ReplyFn, RunResult, Step, StepInput, Stored, Tool
from keel.errors import AsyncFunctionError, BudgetExceeded, Fenced, LeaseHeld
from keel.llm.step_bind import CLIENT_REPLY, LiveStep, current
from keel.llm.types import CompletionRequest, Message, ModelClient
from keel.ops.actions import consume_retry
from keel.policy import ACCESS, Policy, unsafe_tenant_id
from keel.runtime.cap_gate import check_cap_moved
from keel.runtime.control import (
    ConnReader,
    TaskView,
    bind_fence,
    clear_open,
    control_kwargs,
    fence_done_run,
    mark_tenant,
    mark_touched,
    open_attempt,
    outcome_done,
    outcome_stands,
    reads_done,
    refuse_new_dots,
    reset_fence,
    run_host,
    stored_task,
    unstamp_done,
    untouched,
)
from keel.runtime.credentials import CredentialResolver, known_secrets, scrub_result
from keel.runtime.drain import clear_stop, draining
from keel.runtime.held import explain_lease
from keel.runtime.keys import RESERVED_STEP_NAMES, check_run_id
from keel.runtime.permissions import (
    require_grants,
    resolve_allow,
    resolve_tenant_cap,
    system_id,
)
from keel.runtime.status import run_status
from keel.runtime.steps import Replay, Start, abandoned_run, run_span, run_steps
from keel.runtime.tool_step import Retry
from keel.runtime.waits import check_wait_step
from keel.spend.caps import (
    APP_CAP_NAMES,
    FROM_ARGUMENT,
    bind_tenant_cap,
    holding_account_cap,
    naming_caps,
    no_window,
    refused_for,
    reset_tenant_cap,
    tightest,
)
from keel.spend.guard import account_cap_for
from keel.spend.ledger import HoldLost, SpendLedger
from keel.store.db import Store, open_mode
from keel.store.dialect import is_postgres, refuse_keyword_dsn
from keel.store.forks import working
from keel.store.names import resolve_schema
from keel.store.patience import CallersTransaction, rerun
from keel.store.traces import TraceLog
from keel.telemetry import hooks as telemetry
from keel.wrappers.middleware import wrap_step

# The systems a run may touch: a set, list or tuple of system ids, or one comma-separated string.
ToolAllow: TypeAlias = Collection[str]


class PromptModel(Protocol):
    """A sync client for ``RunConfig.llm``: a prompt in, the reply text out."""

    def complete(self, prompt: str, /) -> str: ...


@dataclass(frozen=True)
class Task:
    """The user's goal, in order, with one spend cap."""

    name: str
    goal: str
    steps: tuple[Step, ...]
    spend_cap: float | None = 1.0
    tenant_id: str = ""

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for step in self.steps:
            if step.name in seen:
                raise ValueError(f"duplicate step name: {step.name}")
            seen.add(step.name)
        # A run's cap counts everything the run ever charged; it has no day of its own.
        no_window(self.spend_cap, "spend_cap")
        if self.spend_cap is not None:
            dollars(self.spend_cap, "spend_cap", zero_ok=True, hint="Pass None for no run cap.")


# What ``model=`` and each value of ``models=`` take: a function of the step, or a client.
AnyModel: TypeAlias = ReplyFn | ModelClient


@dataclass(frozen=True)
class StepModel:
    """The model one model step calls, and the name its tries and spend rows store.

    ``call_cost`` is the dollars each call reserves; None is the run's ``call_cost``.
    """

    reply: ReplyFn | None
    name: str
    call_cost: float | None = None


class Playback:
    """Answer each model step with a reply that is already known.

    No model is called, so the step reserves and settles nothing, and Keel makes the call
    itself, so no thread hook is installed for it. ``replay`` gives one to the model steps
    it plays back; its tries name the model ``recorded``.
    """

    def __init__(self, reply: ReplyFn) -> None:
        self._reply = reply

    def __call__(self, step: StepInput) -> str:
        return self._reply(step)


setattr(Playback, CLIENT_REPLY, True)  # noqa: B010


@dataclass(frozen=True)
class RunConfig:
    """The resolved settings one attempt runs with; ``App`` builds it from public arguments.

    ``reply`` is the run's model step function (a client already wrapped in the step cap) and
    ``model`` its name; ``models`` holds the models a ``Step(model=...)`` may name. ``llm`` is a
    sync client each ``current_model().complete`` reserves for, and ``provider`` the label
    written on spend rows. ``task.spend_cap`` caps this run and ``account_cap`` is the
    operator's cap across runs. ``run_cap`` and ``operator_cap`` are what every model call
    is held to. ``run_cap`` is the smaller of ``task.spend_cap`` and the policy's, where None
    means no cap from that source. ``operator_cap`` is ``account_cap_for``'s, read when an
    attempt starts: the environment and the server that starts a run can each give one.
    """

    task: Task
    tools: tuple[Tool, ...]
    store: str
    reply: ReplyFn | None = None
    provider: str = "fake"
    model: str = "scripted"
    call_cost: float = 0.0
    account_cap: float | None = None
    lease_seconds: float = 30.0
    schema: str | None = None
    # A ``sqlite3`` or psycopg connection, or a function that returns one. psycopg is an
    # optional extra, so its type cannot be named here.
    connection: Any = field(default=None, hash=False, compare=False)
    policy: Policy | None = None
    tool_allow: ToolAllow | None = field(default=None, hash=False, compare=False)
    thread_hook: bool = True
    # Left out of ``repr``: a resolver such as a ``functools.partial`` prints what it holds.
    credentials: CredentialResolver | None = field(
        default=None, hash=False, compare=False, repr=False
    )
    parent_run_id: str | None = None
    llm: PromptModel | None = None
    models: Mapping[str, AnyModel] = field(default_factory=dict, hash=False, compare=False)
    # The model of each step that passes ``Step(model=...)``, by step name.
    step_models: Mapping[str, StepModel] = field(init=False, hash=False, compare=False)
    # The ``(system, access)`` pairs ``tool_allow``, the policy and the operator leave allowed.
    allowed: frozenset[tuple[str, str]] = field(init=False)
    tenant_cap: float | None = field(init=False, compare=False, default=None)
    run_cap: float | None = field(init=False, compare=False, default=None)
    operator_cap: float | None = field(init=False, compare=False, default=None)

    def __post_init__(self) -> None:
        _check_account_cap(self.account_cap)
        check_lease(self.lease_seconds)
        dollars(
            self.call_cost,
            "call_cost",
            zero_ok=True,
            hint="A negative charge would lower the spend that the caps check.",
        )

        for tool in self.tools:
            if not callable(tool.fn):
                raise TypeError(f"Tool {tool.name!r}: fn must be callable. Tool takes (name, fn).")
        known = {tool.name for tool in self.tools}
        reconciles = {tool.name for tool in self.tools if tool.reconcile is not None}
        for step in self.task.steps:
            if ":" in step.name:
                raise ValueError(f"step name {step.name!r} must not contain ':'")
            if "#" in step.name:
                raise ValueError(
                    f"step name {step.name!r} must not contain '#'. A step's spend rows are "
                    "keyed {run}:{step}#..., so a '#' in the name would make its spend read "
                    "as another step's."
                )
            if step.name in RESERVED_STEP_NAMES:
                raise ValueError(f"step name {step.name!r} is reserved")
            if step.tool is not None and step.tool not in known:
                raise ValueError(f"unknown tool: {step.tool}")
            if step.tool is not None and not system_id(step.system):
                raise ValueError(f"tool step {step.name} declares no system")
            if step.tool is not None and ":" in system_id(step.system):
                raise ValueError(f"tool step {step.name} system must not contain ':'")
            if step.tool is not None and step.access not in ACCESS:
                raise ValueError(f"tool step {step.name} access must be 'read' or 'write'")
            if not isinstance(step.prompt, str):
                raise TypeError(f"step {step.name} prompt must be text")
            if step.prompt and (step.tool is not None or step.wait or step.approval):
                raise ValueError(f"step {step.name} has a prompt, but only model steps take one")
            if step.model is not None and not _is_model_step(step):
                raise ValueError(f"step {step.name} has a model, but only model steps take one")
            if "input" in step.args:
                raise ValueError(
                    f"step {step.name} args must not name 'input': a tool parameter called "
                    "input receives the run's input"
                )
            check_wait_step(step)
            _check_retry(step, reconciles)
            _check_takes_prior_and_input(step, step.when, "when")
            _check_takes_prior_and_input(step, step.until, "until")
            if step.shows is not None:
                if not step.approval:
                    raise ValueError(
                        f"step {step.name} has shows=, but only an approval step takes it: "
                        "a tool's approval shows the tool's arguments"
                    )
                if not isinstance(step.shows, Mapping):
                    _check_takes_prior_and_input(step, step.shows, "shows")
        if unsafe_tenant_id(self.task.tenant_id):
            raise ValueError(
                f"tenant_id {self.task.tenant_id!r} must not contain '|' or a control "
                "character: '|' separates the tenant from the run in the spend key"
            )
        if self.credentials is not None and not callable(self.credentials):
            raise ValueError("credentials must be a function of (tenant_id, system)")
        object.__setattr__(
            self,
            "allowed",
            resolve_allow(self.tool_allow, self.policy, tenant=self.task.tenant_id),
        )
        object.__setattr__(self, "tenant_cap", resolve_tenant_cap(self.policy, self.task))
        policy_run = self.policy.spend_cap if self.policy is not None else None
        object.__setattr__(self, "run_cap", _smaller(self.task.spend_cap, policy_run))
        object.__setattr__(self, "store", check_store(self.store))
        named = _named_models(self.models)
        object.__setattr__(
            self,
            "step_models",
            {
                step.name: _pick_model(step.model, named)
                for step in self.task.steps
                if step.model is not None
            },
        )

    def model_for(self, step: Step) -> StepModel:
        """The model ``step`` calls: its own ``Step(model=...)``, else the run's."""

        return self.step_models.get(step.name) or StepModel(self.reply, self.model)

    def call_cost_for(self, step: Step) -> float:
        own = self.model_for(step).call_cost
        return self.call_cost if own is None else own

    def run(self, run_id: str, input: Mapping[str, JSON] | None = None) -> RunResult:
        return _execute(self, run_id, _check_input(input))


def _memory_store(store: str) -> bool:
    folded = store.casefold()
    if folded == ":memory:" or folded.startswith("file::memory:"):
        return True
    if not folded.startswith("file:"):
        return False
    query = store.split("?", 1)[1] if "?" in store else ""
    for part in query.split("&"):
        key, sep, value = part.partition("=")
        if sep and key.casefold() == "mode" and value.casefold() == "memory":
            return True
    return False


def _fold_scheme(store: str) -> str:
    if "://" not in store:
        return store
    scheme, rest = store.split("://", 1)
    if scheme.casefold() in {"postgres", "postgresql"}:
        return f"{scheme.casefold()}://{rest}"
    return store


def check_store(store: object) -> str:
    """Accept a file path or postgres URL; a missing sqlite file is fine (the first run makes
    it), but ``:memory:``, a bare scheme, a directory or a missing parent are refused."""

    if isinstance(store, os.PathLike):
        store = os.fspath(store)
    if not isinstance(store, str):
        raise TypeError(
            f"store path must be a filesystem path or a database URL, not {type(store).__name__}"
        )
    if not store.strip():
        raise ValueError("store path is required")
    if _memory_store(store):
        raise ValueError("store path cannot be :memory:. Pass a file path or a postgres URL.")
    store = _fold_scheme(store)
    if "://" in store:
        rest = store.split("://", 1)[1].strip().strip("/")
        if not rest:
            raise ValueError("store URI is empty")
    if is_postgres(store):
        return store
    refuse_keyword_dsn(store)
    path = Path(store)
    if path.exists() and not path.is_file():
        raise ValueError(f"store path is not a file: {store}")
    parent = path.parent
    if str(parent) not in {"", "."} and not parent.is_dir():
        raise ValueError(f"store directory does not exist: {parent}")
    return store


def _named_models(models: Mapping[str, AnyModel]) -> dict[str, StepModel]:
    for name in models:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"models maps the key {name!r}, which is not a model name")
    return {name: StepModel(_as_reply(model), name) for name, model in models.items()}


def _pick_model(model: AnyModel | str, named: Mapping[str, StepModel]) -> StepModel:
    """Resolve ``model=``: a name is looked up in ``models=``, anything else is the model."""

    if isinstance(model, str):
        if model not in named:
            known = ", ".join(sorted(named)) or "none"
            raise ValueError(f"unknown model: {model}. models= names: {known}")
        return named[model]
    if isinstance(model, Playback):
        return StepModel(model, "recorded", call_cost=0.0)
    return StepModel(_as_reply(model), _model_name(model))


def _model_name(model: AnyModel) -> str:
    """The name stored for a model passed without one: a client's ``model`` attribute, or
    ``scripted`` for a function."""

    if getattr(model, "complete", None) is None:
        return "scripted"
    name = getattr(model, "model", None)
    return name.strip() if isinstance(name, str) and name.strip() else "unknown"


def _as_reply(model: AnyModel) -> ReplyFn:
    """Pass a ``StepInput -> str`` callable through; wrap a client in the step's spend cap."""

    if getattr(model, "complete", None) is None:
        if not callable(model):
            raise TypeError("model must be a StepInput -> str callable or a client with complete")
        return model
    # ``complete`` is there, so this is the client form; the checker cannot tell from getattr.
    client = cast(ModelClient, model)

    def reply(step: StepInput) -> str:
        return _capped_client(client, step)

    # Keel makes this call itself, on the step's thread: no thread of the caller's runs
    # inside the step, so the step needs no thread hook.
    setattr(reply, CLIENT_REPLY, True)  # noqa: B010
    return reply


def _capped_client(model: ModelClient, inp: StepInput) -> str:
    step = current()
    if step is None or step.closed:
        raise RuntimeError(
            "a model client passed to run() is capped only inside a model step. "
            "The call was not made."
        )
    with step.lock:
        step.calls += 1
        call_number = step.calls
        step.used = True
    # A wrapper for this one call, on the step's open store and ledger: a client passed to many
    # runs keeps no connection between them, and a call opens none of its own.
    ledger = step.ledger
    wrapped = wrap_step(
        model,
        spend_cap=None if math.isinf(step.spend_cap) else step.spend_cap,
        store=ledger if ledger is not None else step.store,
        db=step.db,
        run_id=step.run_id,
        lease_seconds=step.lease_seconds,
        policy=step.policy,
        schema=step.schema,
        account_cap=as_dollars(step.account_cap),
    )

    async def _text() -> str:
        completion = await wrapped.complete(
            CompletionRequest(
                messages=[Message(role=m["role"], content=m["content"]) for m in inp.messages()],
                step=f"{step.step_name}:live:{call_number}",
            )
        )
        return str(completion.content)

    # The cap layer puts its policy on a ledger it is handed; the step's ledger keeps its own.
    held = ledger.policy if ledger is not None else None
    try:
        with wrapped:
            text = run_sync(_text())
    finally:
        if ledger is not None:
            ledger.policy = held
    charged = _charged(step)
    if charged > step.spend_cap and not math.isclose(charged, step.spend_cap):
        over = BudgetExceeded(
            f"run {step.run_id} spend {usd(charged)} exceeds spend_cap {usd(step.spend_cap)}",
            kind="run",
            spent=charged,
            limit=float(step.spend_cap),
        )
        schema = None if step.ledger is None else step.ledger.schema
        raise refused_for(over, step.store, schema, step.run_id)
    return text


def _charged(step: LiveStep) -> float:
    """The run's reserved plus settled spend, read on the step's ledger when it has one.

    ``run_status`` reads the same figure (it matches ``SpendLedger.total``) but opens a store.
    """

    if step.ledger is not None:
        return step.ledger.total(step.run_id)
    status = run_status(step.store, step.run_id, schema=step.schema)
    return status.charged_usd


def _smaller(cap: float | None, other: float | None) -> float | None:
    """The tighter of two caps, where None is no cap."""

    if cap is None or other is None:
        return other if cap is None else cap
    # A ``Cap`` keeps its window, and caps of different windows both hold.
    return tightest((cap, other))


def _with_account_cap(app: RunConfig) -> RunConfig:
    """``app`` for one attempt, with the account cap it is held to now."""

    held = copy.copy(app)
    cap = account_cap_for(app.store, app.schema, policy=app.policy, argument=app.account_cap)
    object.__setattr__(held, "operator_cap", cap)
    return held


def _check_account_cap(account_cap: object) -> None:
    if account_cap is not None:
        dollars(account_cap, "account_cap", hint="Pass None for no account cap.")


def _check_operator(
    *,
    account_cap: object,
    schema: str | None,
    connection: object,
    policy: object,
) -> None:
    _check_account_cap(account_cap)
    if schema is not None:
        resolve_schema(schema)
    if connection is not None and not (hasattr(connection, "execute") or callable(connection)):
        raise TypeError(
            f"connection must be a DB-API connection or a factory, not {type(connection).__name__}"
        )
    if policy is not None and not hasattr(policy, "require_migrate"):
        raise TypeError(f"policy must be a Policy, not {type(policy).__name__}")


@dataclass(frozen=True, kw_only=True)
class App:
    """A task configured once and run by id: ``run()``'s arguments without ``run_id``.

    ``App(...).run(run_id)`` is ``run(..., run_id=run_id)``. Build one when the same task runs
    under many ids, or when a table hands tasks to ``keel temporal worker --app``. Arguments
    are checked here, so a bad step list fails before any run starts.
    """

    name: str
    goal: str
    steps: Sequence[Step]
    store: str | os.PathLike[str]
    tools: Sequence[Tool] = ()
    model: AnyModel | str | None = None
    spend_cap: float | None = 1.0
    call_cost: float = 0.0
    lease_seconds: float = 30.0
    account_cap: float | None = None
    schema: str | None = None
    # A ``sqlite3`` or psycopg connection, or a function that returns one. psycopg is an
    # optional extra, so its type cannot be named here.
    connection: Any = field(default=None, compare=False)
    policy: Policy | None = None
    tool_allow: ToolAllow | None = None
    tenant_id: str = ""
    # Left out of ``repr``: a resolver such as a ``functools.partial`` prints what it holds.
    credentials: CredentialResolver | None = field(default=None, compare=False, repr=False)
    # False stops a thread started inside a model step from inheriting that step.
    thread_hook: bool = True
    models: Mapping[str, AnyModel] | None = field(default=None, compare=False)
    _config: RunConfig = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _check_operator(
            account_cap=self.account_cap,
            schema=self.schema,
            connection=self.connection,
            policy=self.policy,
        )
        task = Task(self.name, self.goal, tuple(self.steps), self.spend_cap, self.tenant_id)
        models = dict(self.models or {})
        default = (
            StepModel(None, "scripted")
            if self.model is None
            else _pick_model(self.model, _named_models(models))
        )
        config = RunConfig(
            task=task,
            tools=tuple(self.tools),
            store=os.fspath(self.store) if isinstance(self.store, os.PathLike) else self.store,
            reply=default.reply,
            model=default.name,
            models=models,
            credentials=self.credentials,
            call_cost=self.call_cost,
            lease_seconds=self.lease_seconds,
            account_cap=self.account_cap,
            schema=self.schema,
            connection=self.connection,
            policy=self.policy,
            tool_allow=self.tool_allow,
            thread_hook=self.thread_hook,
        )
        needs_model = [
            step.name for step in task.steps if _is_model_step(step) and step.model is None
        ]
        if self.model is None and needs_model:
            raise ValueError(
                f"step {needs_model[0]!r} is a model step, so pass model=: a StepInput -> str "
                "function or a client with complete. Or give the step its own Step(model=...)."
            )
        object.__setattr__(self, "_config", config)
        object.__setattr__(self, "steps", task.steps)
        object.__setattr__(self, "store", config.store)

    def run(
        self,
        run_id: str,
        *,
        input: Mapping[str, JSON] | None = None,
    ) -> RunResult:
        """Start or resume run ``run_id`` and return where it got to.

        Finished steps replay from their checkpoints, so a run that crashed, waited or was
        interrupted continues where it stopped.

        ``input`` is this run's own data, such as the id of the hire to onboard: a dict of
        JSON values. The first start stores it with the run, and every later start reads it
        back, so a resume may omit it. Passing a different one raises ``InputMismatch`` (a
        ``ValueError``) and changes nothing about the run; a run first started with no input
        takes none later. A tool
        function with a parameter named ``input`` receives it, and a model step reads
        ``StepInput.input``. It is stored and shown in the run report as given, so never put
        a credential in it.

        The tenant is part of the run in the same way: a start whose ``tenant_id`` differs
        from the one the run was first started with raises ``InputMismatch`` naming both, and
        changes nothing, so a later step never runs under another tenant's grants,
        credentials or caps.

        A run's work is stored under each step's name, so a start whose step list drops a step
        the run already stored work for raises ``TaskChanged`` (a ``ValueError``) and changes
        nothing. A new step, and a removed step that never started, are fine.

        Raises ``PermissionDenied`` when a tool step's system is not allowed. Every tool
        step the run has not finished is checked when the start opens, so a start with a
        grant missing is refused before any step runs and names each missing grant. The
        denial is stored with each refused step: add the grants, then ``retry_from`` the
        first of them. Raises ``BudgetExceeded`` when a model call does not fit a cap,
        ``LeaseHeld`` when another process holds a step of this run, a step's own error (after
        the tries its ``Step(retry=...)`` allows, one without it), and ``ValueError`` when
        ``run_id`` is empty or holds ``:``.
        """

        return _execute(self._config, check_run_id(run_id), _check_input(input))

    async def async_run(
        self,
        run_id: str,
        *,
        input: Mapping[str, JSON] | None = None,
    ) -> RunResult:
        """Run ``run_id`` like ``run`` on a worker thread, so the event loop keeps going.

        It returns the same ``RunResult`` and raises the same errors. Cancelling the await
        does not stop a step in flight: that step finishes and is checkpointed, then the run
        stops before its next step, and running the id again continues from there. A
        ``connection=`` passed to this ``App`` is used from that worker thread.
        """

        run = check_run_id(run_id)
        given = _check_input(input)
        abandoned = threading.Event()

        loop = asyncio.get_running_loop()

        def work() -> RunResult:
            abandoned_run.set(abandoned)
            # An ``async def`` model or tool function of the step list is awaited there.
            caller_loop.set(loop)
            return _execute(self._config, run, given)

        try:
            return await asyncio.to_thread(work)
        except asyncio.CancelledError:
            abandoned.set()
            raise


def run(
    *,
    name: str,
    goal: str,
    steps: Sequence[Step],
    store: str | os.PathLike[str],
    run_id: str,
    tools: Sequence[Tool] = (),
    model: AnyModel | str | None = None,
    spend_cap: float | None = 1.0,
    call_cost: float = 0.0,
    lease_seconds: float = 30.0,
    account_cap: float | None = None,
    schema: str | None = None,
    # See ``App.connection`` for why this one is not narrowed.
    connection: Any = None,
    policy: Policy | None = None,
    tool_allow: ToolAllow | None = None,
    tenant_id: str = "",
    credentials: CredentialResolver | None = None,
    thread_hook: bool = True,
    input: Mapping[str, JSON] | None = None,
    models: Mapping[str, AnyModel] | None = None,
) -> RunResult:
    """Start or resume run ``run_id`` of the task the arguments describe; see ``App.run``.

    ``model`` answers each model step: a ``StepInput -> str`` function, or a client with
    ``complete`` (a provider client, ``FakeLLM``, a ``wrap``), which gets
    ``StepInput.messages()`` and is reserved against the step's cap per call. It may be
    omitted when no step is a model step. ``models`` maps a name to such a model: a step
    picks one with ``Step(model="name")``, ``model="name"`` makes one the run's, and the
    name is what the report shows for the step. Every model is charged to this run's
    ``spend_cap`` and the same account and tenant caps, and a client is priced by its own
    ``model`` attribute. A finished step replays whatever model the task now names for it;
    an unfinished one calls the model the task names when it runs. ``call_cost`` is the
    dollars each model call reserves before it is sent. ``spend_cap`` caps this run, and
    ``None`` gives it no cap of its own, with a function or a client as the model: every call
    still reserves and settles against the account cap and the tenant's cap. ``account_cap``
    caps the operator's spend across runs. With a ``policy``, every model call is held to the
    smaller of ``spend_cap`` and ``policy.spend_cap``; None means no cap from that source.
    Every account cap given here, in the policy or in the environment holds, so the smallest
    refuses, and the built-in $10 per UTC day holds only when none was given. A client given
    as the model needs a price for the id its ``model`` attribute names, or ``UnknownPrice``
    is raised before the call: set ``KEEL_PRICE_IN_PER_MTOK`` and ``KEEL_PRICE_OUT_PER_MTOK``
    for an id the table lacks. ``connection`` (a DB-API connection or factory) is not closed.
    ``policy`` goes to the store and ledger: a migrator cannot reserve, so it cannot finish a
    run, and omitting ``policy`` creates and writes in one call.

    ``tool_allow`` narrows the allowed systems further. The operator list
    (``KEEL_TOOL_ALLOW`` or the policy file) always applies, narrowed by ``policy``;
    without it ``policy.tools`` is the list, and with neither ``tool_allow`` is the whole list,
    so omitting it denies every declared system.

    ``thread_hook=False`` stops a thread that a model function starts from
    inheriting the model step, as ``KEEL_THREAD_HOOK=0`` does for the whole process.
    """

    app = App(
        name=name,
        goal=goal,
        steps=steps,
        store=store,
        tools=tools,
        model=model,
        spend_cap=spend_cap,
        call_cost=call_cost,
        lease_seconds=lease_seconds,
        account_cap=account_cap,
        schema=schema,
        connection=connection,
        policy=policy,
        tool_allow=tool_allow,
        tenant_id=tenant_id,
        credentials=credentials,
        thread_hook=thread_hook,
        models=models,
    )
    return app.run(run_id, input=input)


async def async_run(
    *,
    name: str,
    goal: str,
    steps: Sequence[Step],
    store: str | os.PathLike[str],
    run_id: str,
    tools: Sequence[Tool] = (),
    model: AnyModel | str | None = None,
    spend_cap: float | None = 1.0,
    call_cost: float = 0.0,
    lease_seconds: float = 30.0,
    account_cap: float | None = None,
    schema: str | None = None,
    # See ``App.connection`` for why this one is not narrowed.
    connection: Any = None,
    policy: Policy | None = None,
    tool_allow: ToolAllow | None = None,
    tenant_id: str = "",
    credentials: CredentialResolver | None = None,
    thread_hook: bool = True,
    input: Mapping[str, JSON] | None = None,
    models: Mapping[str, AnyModel] | None = None,
) -> RunResult:
    """Await ``run`` with the same arguments without blocking the event loop.

    See ``App.async_run`` for what cancelling the await does.
    """

    app = App(
        name=name,
        goal=goal,
        steps=steps,
        store=store,
        tools=tools,
        model=model,
        spend_cap=spend_cap,
        call_cost=call_cost,
        lease_seconds=lease_seconds,
        account_cap=account_cap,
        schema=schema,
        connection=connection,
        policy=policy,
        tool_allow=tool_allow,
        tenant_id=tenant_id,
        credentials=credentials,
        thread_hook=thread_hook,
        models=models,
    )
    return await app.async_run(run_id, input=input)


def _is_model_step(step: Step) -> bool:
    return step.tool is None and not step.wait and not step.approval


@rerun
def _mark_tenant(store: Store, tenant: str, run_id: str) -> None:
    """Record once that this run's spend counts toward ``tenant``."""

    with store.transaction() as conn:
        mark_tenant(conn, tenant, run_id, store.clock().isoformat())


def _refuse_async(app: RunConfig) -> None:
    """Raise ``AsyncFunctionError`` for the first ``async def`` function ``run()`` would call
    and not await: a model function, a tool's function or ``reconcile``, or a step's ``when``.
    """

    found: list[tuple[object, str]] = [(app.reply, "the model function")]
    for name, model in app.step_models.items():
        found.append((model.reply, f"the model function of step {name!r}"))
    for tool in app.tools:
        found.append((tool.fn, f"the function of tool {tool.name!r}"))
        found.append((tool.reconcile, f"the reconcile of tool {tool.name!r}"))
        found.append((tool.approval_when, f"the approval_when of tool {tool.name!r}"))
    for step in app.task.steps:
        found.append((step.when, f"the when of step {step.name!r}"))
    for fn, what in found:
        if fn is not None and is_async(fn):
            raise AsyncFunctionError(not_awaited(what))


# A child forked during the attempt gets no store of the parent's back (``keel.store.forks``).
@working()
def _execute(app: RunConfig, run_id: str, given: Stored) -> RunResult:
    """Run ``app`` once in process; a second call with the same id replays checkpoints."""

    if caller_loop.get() is None:
        # Before anything is stored or charged: a coroutine nobody awaits is not a reply.
        _refuse_async(app)
    # Before the store is opened, so a refused name creates none.
    refuse_new_dots(app.store, run_id, schema=app.schema)
    app = _with_account_cap(app)
    # A one-shot stop from an earlier run must not suppress this one; a drain stays set.
    clear_stop()
    if draining():
        return RunResult(run_id, "interrupted", {}, (), ())
    # Only under ``tick``, for a run a spend cap stopped: while the cap has not moved, the
    # start is refused here, before anything is claimed or written.
    check_cap_moved(
        app.store,
        run_id,
        run_cap=app.run_cap,
        tenant=app.task.tenant_id,
        tenant_cap=app.tenant_cap,
        account_cap=app.operator_cap,
        schema=app.schema,
    )

    # The input is checked inside this transaction, before the attempt opens: a start with
    # a different input must not clear the failed mark or move the fence of the run it names.
    was_done = reads_done(app.store, run_id, **control_kwargs(app))
    starting: TaskView = {
        "name": app.task.name,
        "tenant": app.task.tenant_id.strip(),
        "input": given,
        "steps": [step.name for step in app.task.steps],
        "waits": [step.name for step in app.task.steps if step.wait],
        "checks": [step.name for step in app.task.steps if step.check],
        "approvals": [step.name for step in app.task.steps if step.approval],
    }
    if run_host.get():
        # Set by a Temporal worker around its attempt, and stored with the run.
        starting["host"] = run_host.get()
    owner, fence = open_attempt(
        app.store,
        run_id,
        app.run_cap,
        app.lease_seconds,
        task=starting,
        **control_kwargs(app),
    )
    fence_token = None
    tenant_token = None
    store = None
    ledger = None
    try:
        fence_token = bind_fence(owner, fence, run_id)
        store = Store(
            app.store,
            migrate=open_mode(app.policy),
            schema=app.schema,
            connection=app.connection,
            policy=app.policy,
        )
        ledger = SpendLedger(
            app.store,
            schema=app.schema,
            connection=app.connection,
            policy=app.policy,
        )
        ledger.renew_over(store)

        stored = stored_task(store, run_id)
        # open_attempt reopens a done run whose newest step list has a step left: this start
        # runs it and stores its own outcome.
        was_done = was_done and outcome_done(store, run_id)
        retried = consume_retry(
            store,
            run_id,
            [step.name for step in app.task.steps],
            {step.name for step in app.task.steps if step.check},
            {step.name for step in app.task.steps if step.approval},
        )
        tenant_token = _bind_tenant(app, store, run_id)
        with (
            naming_caps(APP_CAP_NAMES),
            # A wrapped loop or a priced tool inside a step is held to this run's cap too.
            holding_account_cap(app.store, app.schema, app.operator_cap, FROM_ARGUMENT),
            telemetry.start(
                "run", run_id=run_id, task=app.task.name, tenant=app.task.tenant_id, store=store
            ) as seen,
        ):
            # Starting a done run again only replays it, unless a retry sent a step back.
            replay = Replay(done=was_done and retried is None)
            start = Start(run_id, retried, stored["input"], replay)
            result = _attempt(app, store, ledger, start)
            seen.set(result=result)
            return result
    finally:
        # A failing clear_open must neither skip the cleanup nor mask the attempt's error.
        original = sys.exception()
        clear_error = None
        try:
            # A child os.fork made inside a step leaves the parent's attempt open.
            if store is None or not store.forked():
                clear_open(
                    app.store,
                    run_id,
                    owner=owner,
                    fence=fence,
                    refused=isinstance(original, LeaseHeld),
                    **control_kwargs(app),
                )
        except Exception as exc:
            clear_error = exc
        if fence_token is not None:
            reset_fence(fence_token)
        if tenant_token is not None:
            reset_tenant_cap(tenant_token)
        if ledger is not None:
            ledger.close()
        if store is not None:
            store.close()
        if clear_error is not None and original is None:
            raise clear_error


def _bind_tenant(
    app: RunConfig, store: Store, run_id: str
) -> Token[tuple[str, float] | None] | None:
    """Record the run's tenant and bind its cap; return the reset token or None."""

    tenant = app.task.tenant_id.strip()
    if not tenant:
        return None

    _mark_tenant(store, tenant, run_id)
    # Bound even with no cap, so a nested run for another tenant drops the outer tenant's cap.
    return bind_tenant_cap(tenant, app.tenant_cap)


def _attempt(app: RunConfig, store: Store, ledger: SpendLedger, start: Start) -> RunResult:
    run_id = start.run_id
    try:
        if not start.replay.done:
            # Every grant the run still needs, before its first step: a start with one
            # missing writes nothing through any tool.
            require_grants(app, store, run_id)
            if untouched(store, run_id):
                # Past the grants: from here a start with another input is refused.
                _touch(store, run_id)
        result = run_steps(app, store, ledger, start)
    except (Fenced, HoldLost, LeaseHeld) as busy:
        # Another worker holds the run or took it over. Its run span is the run's outcome, and
        # an error span written here, after it finished, would make a done run read failed.
        if isinstance(busy, LeaseHeld):
            explain_lease(busy, store, app.lease_seconds)
        raise
    except Exception as exc:
        if not start.replay.done and not store.forked():
            # The caller's transaction is still open on the connection they gave.
            left_open = isinstance(exc, CallersTransaction)
            with store.lending():
                _record_error(app, store.beside() if left_open else store, run_id, exc)
        raise
    return replace(result, charged_usd=ledger.total(run_id))


@rerun
def _touch(store: Store, run_id: str) -> None:
    with store.transaction() as conn:
        mark_touched(conn, run_id)


@rerun
def _record_error(app: RunConfig, store: Store, run_id: str, exc: Exception) -> None:
    with store.transaction() as conn:
        # A later start overtook this one while the step ran and finished the run: this error
        # must not make the done run read failed.
        fence_done_run(conn, run_id)
        # The error came after a done outcome was stored, by this start or another, such as a
        # connection lost once the outcome committed. The outcome stands.
        if outcome_stands(ConnReader(conn), run_id):
            return
        unstamp_done(conn, run_id)
        run_span(
            TraceLog(store),
            run_id,
            app.task.goal,
            "error",
            str(scrub_result(type(exc).__name__, known_secrets(app.task.tenant_id))),
            conn=conn,
        )


def _check_input(given: object) -> Stored:
    """Return ``given`` as the dict of JSON values the store will hold; None is no input."""

    if given is None:
        return {}
    if not isinstance(given, Mapping):
        raise TypeError(f"input must be a dict of JSON values, not {type(given).__name__}")
    try:
        stored: Stored = json.loads(json.dumps(dict(given), allow_nan=False))
    except (TypeError, ValueError) as err:
        raise ValueError(f"input must hold only JSON values: {err}") from None
    return stored


def _check_takes_prior_and_input(step: Step, fn: object, what: str) -> None:
    """Refuse a ``when`` or ``until`` that could not be called with ``prior`` and ``input``."""

    if fn is None:
        return
    if not callable(fn):
        raise TypeError(f"step {step.name} {what} must be a function, not {fn!r}")
    for name, param in signature_of(fn).parameters.items():
        if name in ("prior", "input") and param.kind is not param.POSITIONAL_ONLY:
            continue
        if param.default is param.empty and param.kind not in (
            param.VAR_POSITIONAL,
            param.VAR_KEYWORD,
        ):
            raise ValueError(
                f"step {step.name} {what} takes a parameter named {name!r}. It is called with "
                "prior and input only, each passed by name when the function declares it."
            )


def _check_retry(step: Step, reconciles: set[str]) -> None:
    if step.retry is None:
        return
    if not isinstance(step.retry, Retry):
        raise TypeError(f"step {step.name} retry must be a Retry, not {step.retry!r}")
    if step.wait or step.approval:
        raise ValueError(f"wait step {step.name} takes no retry: nothing is called")
    if step.tool is not None and step.access == "write" and not step.check:
        if step.tool not in reconciles:
            raise ValueError(
                f"step {step.name} writes to {step.system!r} and tool {step.tool!r} has no "
                "reconcile, so it cannot take a retry: a second call after a lost reply would "
                "write twice. Give the Tool a reconcile, or declare access='read' if the "
                "step only reads."
            )
