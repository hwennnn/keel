"""Hit or miss labels on runs, and offline replay of a run against new code.

``label`` appends a ``label`` event on a run or one of its steps, and ``labels`` returns the
latest one per run and per step, which the run report shows. ``list_runs`` finds runs by
tenant, task name and label. ``recording`` reads what a run
saw (each step's stored output, each wait's signal or decision), and ``replay`` runs new code
against it in another store. Unless ``live`` says otherwise, no model is called and no real
system is touched:

- a model step gets the reply it recorded, at no charge, unless ``live`` names the step:
  then the model is called with the new prompt and the outputs the replay holds so far;
- a tool step returns its recorded output unless its tool is in ``live``, and raises
  ``ReplayMissing`` when it is neither recorded nor live (``live="unrecorded"`` runs the
  steps the run never recorded and plays back the rest);
- a wait or approval gets the recorded signal or decision.

So a fix to a tool, a check, a prompt, a model or the step list can be tried on the exact
inputs of a run a person marked as a miss, and every charge lands in the scratch store.
"""

from __future__ import annotations

import functools
import json
import os
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal, TypedDict, TypeGuard, cast

from keel._checks import either, json_or_raw, require_text
from keel.api import JSON, OperatorState, RunResult, Step, StepInput, Stored, Tool, ToolFn
from keel.errors import ReplayMissing, UnknownRun, UnknownStep
from keel.llm.fake import FakeLLM
from keel.llm.types import Completion, CompletionRequest
from keel.ops.actions import open_existing
from keel.ops.overview import brief_lines
from keel.ops.report import run_report
from keel.policy import Policy
from keel.runtime.control import (
    run_known,
    stored_cap,
    task_view,
    unknown_run,
)
from keel.runtime.credentials import CredentialResolver
from keel.runtime.keys import CONTROL_SUFFIXES, check_run_id, wait_name
from keel.runtime.run import AnyModel, Playback, ToolAllow
from keel.runtime.run import run as run_task
from keel.runtime.secret_names import mask_secrets
from keel.runtime.tool_step import current_step_key
from keel.runtime.waits import store_signal
from keel.store.dialect import KEY_STARTS, missing_relation, prefix_range, store_path
from keel.store.events import Event, EventLog
from keel.store.probe import Tables, shares_tables
from keel.store.readonly import ReadStore, open_readonly
from keel.store.types import Row

VERDICTS = ("hit", "miss")


class Label(TypedDict):
    """A stored hit or miss label; ``step`` is None for a label on the run itself."""

    verdict: Literal["hit", "miss"]
    step: str | None
    by: str
    at: str
    note: str | None


class RunRow(TypedDict):
    """One run as ``list_runs`` returns it."""

    run_id: str
    name: str
    tenant_id: str
    status: OperatorState
    labels: list[Label]
    # A failed run that stopped because a call did not fit a spend cap.
    stopped_by_cap: bool


def label(
    store: str | os.PathLike[str],
    run_id: str,
    verdict: Literal["hit", "miss"],
    *,
    by: str,
    step: str | None = None,
    note: str | None = None,
    schema: str | None = None,
) -> Label:
    """Store a hit or miss label on a run, or on one of its steps, and return its body.

    Raises ``UnknownRun`` when the store has no such run, ``UnknownStep`` when ``step``
    names no step the run has (as its report lists them), and ``ValueError`` for a bad
    ``verdict``, an empty ``by`` or ``step``, or a non-text ``note``.
    """

    run = check_run_id(run_id)
    who = require_text(by, "by")
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}")
    name = require_text(step, "step") if step is not None else None
    if note is not None and not isinstance(note, str):
        raise ValueError("note must be text")
    if name is not None:
        # A label on a name the run has no step for would never show beside a step.
        try:
            steps = {step["name"] for step in run_report(store, run, schema=schema)["steps"]}
        except UnknownRun:
            with open_readonly(store, schema=schema) as reader:
                raise unknown_run(reader, run, "no label was stored") from None
        if name not in steps:
            raise UnknownStep(f"run {run} has no step {name!r}; no label was stored")
    with open_existing(store, schema) as db:
        if not run_known(db, run):
            raise unknown_run(db, run, "no label was stored")
        now = db.clock()
        body: Label = {
            "verdict": verdict,
            "step": name,
            "by": who,
            "at": now.isoformat(),
            "note": note,
        }
        EventLog(db).append(
            Event(
                event_id=f"{run}:label:{name or ''}:{now.isoformat()}:{uuid.uuid4().hex[:8]}",
                entity=run,
                field="label",
                value=json.dumps(body),
                effective_at=now,
                recorded_at=now,
                source="label",
            )
        )
    return body


def _is_label(body: object) -> TypeGuard[Label]:
    return isinstance(body, dict) and body.get("verdict") in VERDICTS


def labels(
    store: str | os.PathLike[str],
    run_id: str,
    *,
    schema: str | None = None,
) -> list[Label]:
    """The latest label for the run and for each step, oldest first."""

    latest: dict[str | None, Label] = {}
    for row in _events(store, check_run_id(run_id), schema):
        if row["field"] != "label":
            continue
        body = json_or_raw(row["value"])
        if _is_label(body):
            latest.pop(body.get("step"), None)
            latest[body.get("step")] = body
    return [_shown_label(item) for item in latest.values()]


def _shown_label(item: Label) -> Label:
    """A label as a read returns it: who gave it and the note are text a person typed, masked
    as every way out masks a text (``mask_secrets``). The store keeps them as given."""

    shown = dict(item)
    for part in ("by", "note"):
        if isinstance(shown.get(part), str):
            shown[part] = mask_secrets(shown[part])
    return cast(Label, shown)


def list_runs(
    store: str | os.PathLike[str],
    *,
    tenant_id: str | None = None,
    name: str | None = None,
    label: Literal["hit", "miss"] | None = None,
    stopped_by_cap: bool | None = None,
    schema: str | None = None,
    task: str | None = None,
) -> list[RunRow]:
    """Return every run in ``store`` that matches the filters, read only.

    ``task=`` is another spelling of ``name=``: the task name, as the wrappers, ``start_run``
    and ``keel runs list --task`` call it.

    Each row is ``{"run_id", "name", "tenant_id", "status", "labels", "stopped_by_cap"}``:
    the task name and tenant the run started with, its ``run_status`` word, its latest labels
    as ``labels`` returns them, and whether it is a ``failed`` run that stopped because a
    call did not fit a spend cap. ``tenant_id`` and ``name`` match exactly. ``label`` is
    ``"hit"`` or ``"miss"`` and keeps the runs with that verdict on the run or on any step.
    ``stopped_by_cap=True`` keeps only the runs a spend cap stopped, the ones ``tick`` starts
    again once the cap has room, and ``False`` leaves them out. A run id that only has a
    signal stored ahead of its start is not listed. Raises ``UnknownStore`` for a missing
    SQLite file.
    """

    if label is not None and label not in VERDICTS:
        raise ValueError(f"label must be hit or miss, not {label!r}")
    name = either(name, task, "name", "task")
    with open_readonly(store, schema=schema) as reader:
        marked = latest_labels(reader)
        lines = brief_lines(reader)
    rows: list[RunRow] = []
    for line in lines:
        given = [_shown_label(item) for item in marked.get(line.run_id, {}).values()]
        if not line.status:
            continue
        if tenant_id is not None and line.tenant != tenant_id:
            continue
        if name is not None and line.task != name:
            continue
        if label is not None and all(item["verdict"] != label for item in given):
            continue
        if stopped_by_cap is not None and line.stopped_by_cap != stopped_by_cap:
            continue
        rows.append(
            {
                "run_id": line.run_id,
                "name": line.task,
                "tenant_id": line.tenant,
                "status": cast(OperatorState, line.status),
                "labels": given,
                "stopped_by_cap": line.stopped_by_cap,
            }
        )
    return rows


def latest_labels(reader: ReadStore) -> dict[str, dict[str | None, Label]]:
    """Every run's latest label per step (None is the run itself), oldest first."""

    try:
        events = reader.fetchall(
            "SELECT entity, value FROM events WHERE field = 'label' ORDER BY seq", ()
        )
    except Exception as err:
        if not missing_relation(err):
            raise
        events = []
    latest: dict[str, dict[str | None, Label]] = {}
    for row in events:
        body = json_or_raw(row["value"])
        if _is_label(body):
            mine = latest.setdefault(row["entity"], {})
            mine.pop(body.get("step"), None)
            mine[body.get("step")] = body
    return latest


class RecordedLLM(FakeLLM):
    """A ``FakeLLM`` that answers each model step with the reply it recorded."""

    def __init__(self, replies: dict[str, str]) -> None:
        super().__init__([])
        self.replies = dict(replies)
        self.steps: list[str] = []

    async def complete(self, request: CompletionRequest) -> Completion:
        step = (request.step or "").split(":live:", 1)[0]
        self.requests.append(request)
        self.steps.append(step)
        if step not in self.replies:
            raise ReplayMissing(f"model step {step or '?'} has no recorded reply")
        return Completion(content=self.replies[step], tool_calls=[])


@dataclass(frozen=True)
class Recording:
    """What one run saw: its input, step outputs, and the payloads its waits received."""

    run_id: str
    # A step's output and a wait's payload are stored JSON, so their values are ``Any``.
    outputs: dict[str, Any] = field(default_factory=dict)
    signals: dict[str, Any] = field(default_factory=dict)
    input: Stored = field(default_factory=dict)
    # Waits answered more than once; ``signals`` holds only the first, so ``replay`` refuses them.
    repeated: frozenset[str] = frozenset()

    def replies(self) -> dict[str, str]:
        """The text each model step recorded, by step name."""

        return {
            name: str(value["text"])
            for name, value in self.outputs.items()
            if isinstance(value, dict) and set(value) == {"text"}
        }

    def llm(self) -> RecordedLLM:
        return RecordedLLM(self.replies())


@dataclass(frozen=True)
class ReplayResult(RunResult):
    """What ``replay`` left in the scratch store, beside what the run recorded.

    The ``RunResult`` fields describe the replay run: ``outputs`` are its outputs and
    ``charged_usd`` is what the scratch store charged it. A played-back step costs nothing,
    so that is the cost of the steps that ran live. ``live`` names those steps, in step
    order, and ``recorded`` is the source run's output for each step it finished: compare
    ``outputs[name]`` with ``recorded.get(name)`` for each name in ``live``.
    """

    recorded: dict[str, Stored] = field(default_factory=dict)
    live: tuple[str, ...] = ()


def recording(
    store: str | os.PathLike[str],
    run_id: str,
    *,
    schema: str | None = None,
) -> Recording:
    """Read a run's input, step outputs and wait payloads, read only."""

    run = check_run_id(run_id)
    head = run + ":"
    with open_readonly(store, schema=schema) as reader:
        try:
            rows = reader.fetchall(
                f"SELECT key, status, result FROM idempotency WHERE {KEY_STARTS}",
                prefix_range(head),
            )
        except Exception as err:
            if not missing_relation(err):
                raise
            rows = []

    outputs: dict[str, Any] = {}
    signals: dict[str, Any] = {}
    repeated: set[str] = set()
    given: Stored = {}
    for row in rows:
        key = str(row["key"])
        tail = key[len(head) :]
        body = json_or_raw(row["result"])
        if tail == "task":
            given = task_view(body)["input"]
        name = wait_name(run, key)
        if name is not None and isinstance(body, dict) and body.get("status") == "signaled":
            index = tail.rpartition(":")[2]
            if index != "0":
                repeated.add(name)
            if index == "0" or name not in signals:
                signals[name] = body.get("payload")
        # {run}:{word} is a step checkpoint unless the word is a control mark, which no step
        # may be named, so a tool output that carries a "kind" field is still kept.
        elif ":" not in tail and tail not in CONTROL_SUFFIXES and row["status"] == "completed":
            outputs[tail] = body
    return Recording(run, outputs, signals, given, frozenset(repeated))


def replay(
    store: str | os.PathLike[str],
    run_id: str,
    *,
    steps: Sequence[Step],
    tools: Sequence[Tool] = (),
    into: str | os.PathLike[str],
    live: Iterable[str] | Literal["unrecorded"] = (),
    replay_id: str | None = None,
    schema: str | None = None,
    into_schema: str | None = None,
    model: AnyModel | str | None = None,
    models: Mapping[str, AnyModel] | None = None,
    spend_cap: float | None | Literal["recorded"] = "recorded",
    name: str,
    goal: str,
    input: Mapping[str, JSON] | None = None,
    call_cost: float = 0.0,
    lease_seconds: float = 30.0,
    account_cap: float | None = None,
    policy: Policy | None = None,
    tool_allow: ToolAllow | None = None,
    tenant_id: str = "",
    credentials: CredentialResolver | None = None,
    thread_hook: bool = True,
) -> ReplayResult:
    """Run ``steps`` against what ``run_id`` saw in ``store``, in store ``into``.

    Returns the replay run's result with the recorded outputs beside it (``ReplayResult``),
    answering waits from the recording so the replay does not wait on one the original got
    past; a wait the recording never answered leaves it ``waiting``. The replay gets the
    run's recorded input unless ``input=`` passes another. A ``Step(when=...)`` is asked
    again, on the outputs the replay holds.

    ``live`` names what runs for real: tools by tool name, model steps by step name. A live
    model step calls its own ``Step(model=...)``, else ``model``, with the prompt of
    ``steps`` and the outputs the replay holds so far, so a step after it sees the new
    reply. Every other model step gets its recorded reply back and is charged nothing.
    ``live="unrecorded"`` instead decides per step: a step the run recorded plays back, and
    a step it never recorded, such as one the new step list adds, calls its real tool or
    its model. Point live tools at a scratch system. Any other string raises ``TypeError``:
    one name goes in a list, ``live=["notify"]``.

    ``name``, ``goal``, ``input`` and the arguments after them are ``run()``'s and go to
    the replay run; ``input`` defaults to the recorded one. ``schema`` locates
    the recorded run in ``store``; ``into_schema`` places the replay run in ``into``, so a
    scratch schema in the run's own database can take it. There
    is no ``connection``: a connection could reach another database than ``into``. So a
    store that needs a connection factory cannot be a replay target yet.

    Every charge lands in ``into`` under the replay run, never in ``store``. ``spend_cap``
    caps the replay run and defaults to the cap the recorded run had (1.0 when it stored
    none); ``account_cap`` and a tenant cap count what ``into`` has been charged, so they
    start from zero in a fresh scratch store.

    Before the replay writes anything else, it commits a probe row to ``into`` and reads for
    it through ``store``. If ``store`` sees the row, both reach the same tables and the replay
    is refused, whatever the two arguments look like: another URL, another role, a pooler or
    a link to the run's file. A copy of the run's store, such as a copied SQLite file or a
    restored dump, does not see it and is another store. ``policy.ledger`` must see the row.
    The probe row is deleted before the replay goes on.

    Raises ``ValueError`` when ``into`` is the run's own store, when ``policy.ledger`` would
    put the charges in another store than ``into``, when ``live`` names a model step and
    there is no model for it, when the replay run (``replay_id``, default ``<run>.replay``)
    already has rows in ``into`` (it would resume old outputs instead of running new code),
    or when a wait was answered more than once.
    """

    if isinstance(live, str) and live != "unrecorded":
        raise TypeError(
            f'live takes a list of names, or the word "unrecorded". For one name pass '
            f'live=["{live}"], not live="{live}".'
        )
    store = store_path(store, "replay")
    into = store_path(into, "replay")
    rec = recording(store, run_id, schema=schema)
    target = replay_id or f"{rec.run_id}.replay"
    waits = {step.name for step in steps if step.wait or step.approval}
    twice = sorted(waits & rec.repeated)
    if twice:
        raise ValueError(
            f"run {rec.run_id} answered {', '.join(twice)} more than once; "
            "replay plays back one answer per wait"
        )
    fill = live == "unrecorded"
    live_names: frozenset[str] = frozenset() if fill else frozenset(live)
    real = {tool.name: tool for tool in tools}
    wrapped = []
    for tool in tools:
        if tool.name in live_names:
            wrapped.append(tool)
        elif fill:
            wrapped.append(_unrecorded_live(rec, target, tool))
        else:
            # A recorded step must not ask the real system, and a step that takes a retry
            # still needs its tool to have a reconcile.
            quiet = None if tool.reconcile is None else _found_nothing
            wrapped.append(
                replace(tool, fn=_recorded_tool(rec, target, tool.name), reconcile=quiet)
            )
    model_steps = {
        step.name: step for step in steps if step.tool is None and step.name not in waits
    }
    unknown = live_names - set(real) - set(model_steps)
    if unknown:
        raise ValueError(
            "live names neither a tool that was passed nor a model step: "
            + ", ".join(sorted(unknown))
        )

    def is_live(step: Step) -> bool:
        if fill:
            return step.name not in rec.outputs
        return (step.name if step.tool is None else step.tool) in live_names

    unanswered = [
        name
        for name, step in model_steps.items()
        if name in live_names and step.model is None and model is None
    ]
    if unanswered:
        raise ValueError(
            f"live names the model step {unanswered[0]}, so pass model=, or give the step "
            "its own Step(model=...)"
        )
    recorded = _recorded_model(rec)
    played = tuple(
        replace(step, model=recorded) if step.name in model_steps and not is_live(step) else step
        for step in steps
    )
    if spend_cap == "recorded":
        with open_readonly(store, schema=schema) as reader:
            spend_cap = stored_cap(reader, rec.run_id)
        # The recorded run stored no cap: fall back to the cap ``run()`` gives by default.
        spend_cap = 1.0 if spend_cap is None else spend_cap
    scratch = Tables(into, into_schema)
    if shares_tables(scratch, Tables(store, schema), policy=policy):
        raise ValueError("replay into another store, not the run's own: pass into= a new path")
    ledger = None if policy is None else policy.ledger
    if ledger and not shares_tables(scratch, Tables(ledger, into_schema)):
        raise ValueError(
            f"policy.ledger is {ledger}, so this replay would be charged there and not in "
            f"{into}. Pass a policy with no ledger: a replay is charged in its scratch store."
        )
    if _has_rows(scratch, target):
        raise ValueError(
            f"replay {target} already has rows in {into}; "
            "replay into a fresh store or pass a new replay_id"
        )
    answered: set[str] = set()
    approvals = {step.name for step in steps if step.approval}
    while True:
        result = run_task(
            steps=played,
            tools=tuple(wrapped),
            store=into,
            schema=into_schema,
            # An unrecorded model step with no model of its own raises ``ReplayMissing``.
            model=recorded if model is None else model,
            models=models,
            spend_cap=spend_cap,
            run_id=target,
            name=name,
            goal=goal,
            input=rec.input if input is None else input,
            call_cost=call_cost,
            lease_seconds=lease_seconds,
            account_cap=account_cap,
            policy=policy,
            tool_allow=tool_allow,
            tenant_id=tenant_id,
            credentials=credentials,
            thread_hook=thread_hook,
        )
        pending = [
            step.name
            for step in steps
            if (step.wait or step.approval)
            and step.name in rec.signals
            and step.name not in answered
        ]
        if result.status != "waiting" or not pending:
            return ReplayResult(
                **{item.name: getattr(result, item.name) for item in fields(result)},
                recorded=dict(rec.outputs),
                live=tuple(
                    step.name
                    for step in steps
                    if step.name not in waits and step.name in result.outputs and is_live(step)
                ),
            )
        waited = pending[0]
        store_signal(
            into,
            target,
            waited,
            rec.signals[waited],
            encode=None,
            occurrence=0,
            step=None,
            signal_id=None,
            schema=into_schema,
            decision=waited in approvals,
        )
        answered.add(waited)


def _recorded_model(rec: Recording) -> Playback:
    """A model that answers each step with the reply ``rec`` holds for it."""

    replies = rec.replies()

    def reply(step: StepInput) -> str:
        if step.step not in replies:
            raise ReplayMissing(f"model step {step.step} has no recorded reply")
        return replies[step.step]

    return Playback(reply)


def _has_rows(tables: Tables, run: str) -> bool:
    with open_readonly(tables.store, schema=tables.schema) as reader:
        return run_known(reader, run)


def _found_nothing(*_args: Any, **_kwargs: Any) -> None:
    return None


def _replayed_step(target: str) -> str:
    key = current_step_key()
    return key[len(target) + 1 :] if key.startswith(target + ":") else key


def _recorded_tool(rec: Recording, target: str, tool_name: str) -> ToolFn:
    def fn(*_args: Any, **_kwargs: Any) -> Any:
        step = _replayed_step(target)
        if step not in rec.outputs:
            raise ReplayMissing(
                f"step {step} (tool {tool_name}) has no recorded output in run {rec.run_id}; "
                "name the tool in live to run it"
            )
        value = rec.outputs[step]
        # A check step stores {"verified": True}, meaning its tool returned a pass.
        return True if value == {"verified": True} else value

    return fn


def _unrecorded_live(rec: Recording, target: str, tool: Tool) -> Tool:
    """``tool`` that plays back a recorded step and calls the real function for any other."""

    recorded = _recorded_tool(rec, target, tool.name)

    def choose(real: ToolFn, played: ToolFn) -> ToolFn:
        # wraps keeps the real signature, so prior and input are still injected by name.
        @functools.wraps(real)
        def fn(*args: Any, **kwargs: Any) -> Any:
            if _replayed_step(target) in rec.outputs:
                return played(*args, **kwargs)
            return real(*args, **kwargs)

        return fn

    reconcile = None if tool.reconcile is None else choose(tool.reconcile, _found_nothing)
    return replace(tool, fn=choose(tool.fn, recorded), reconcile=reconcile)


def _events(store: str | os.PathLike[str], run: str, schema: str | None) -> list[Row]:
    with open_readonly(store, schema=schema) as reader:
        try:
            return list(
                reader.fetchall(
                    "SELECT field, value FROM events WHERE entity = ? ORDER BY seq",
                    (run,),
                )
            )
        except Exception as err:
            if missing_relation(err):
                return []
            raise
