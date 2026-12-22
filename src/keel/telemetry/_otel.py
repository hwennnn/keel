"""Turn what the runtime reports (``keel.telemetry.hooks``) into OpenTelemetry spans and metrics.

Imported only by ``keel.telemetry._setup``, so the OpenTelemetry packages load only when
telemetry is turned on. ``keel.telemetry.names`` lists every name written here.

Three rules hold throughout. A span carries the type of an error and never its message,
which may quote what a tool or a model said. A handler that runs under one of the store's
locks (a ledger write, an audit event) does not touch the store. And nothing here raises
into the run: ``hooks`` logs a failure and the run goes on.
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping
from contextvars import ContextVar, Token
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.metrics import Meter
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, Tracer

from keel.ops.approval_view import approval_view
from keel.runtime.secret_names import mask_secrets
from keel.telemetry import _content
from keel.telemetry import names as n
from keel.telemetry.hooks import Scope

# The Keel scope open in this context: where a ledger or audit fact is written.
_CURRENT: ContextVar[_Live | None] = ContextVar("keel_telemetry_scope", default=None)

SPAN_KINDS = ("run", "model", "tool")
_ROWS_KEPT = 4096

# How a start ended, by the error that left it. Anything else is ``failed``.
_STATUS_BY_ERROR = {
    "RunSuspended": "waiting",
    "RunCancelled": "cancelled",
    "ApprovalDenied": "denied",
    "PermissionDenied": "denied",
    "Fenced": "fenced",
    "HoldLost": "fenced",
    "LeaseHeld": "fenced",
    "RunCrash": "crashed",
    "KeyboardInterrupt": "interrupted",
    "CancelledError": "interrupted",
    "GeneratorExit": "interrupted",
}
# Ends that are not errors: the run waits, was stopped by a person, or another worker has it.
_NOT_ERRORS = {"done", "waiting", "cancelled", "denied", "fenced", "interrupted"}
_APPROVAL_EVENTS = {"approve": n.EVENT_APPROVAL_APPROVED, "deny": n.EVENT_APPROVAL_DENIED}


class Exporter:
    """The observer ``instrument`` installs."""

    def __init__(
        self,
        tracer: Tracer,
        meter: Meter,
        *,
        capture: str | None,
        spans: Collection[str],
        on_store: Callable[[str, str | None], None] | None = None,
    ) -> None:
        self.tracer = tracer
        self.capture = capture
        self.spans = frozenset(spans)
        self.on_store = on_store
        # (ledger path, row id) -> what the reservation said, for the settlement that follows.
        self._rows: OrderedDict[tuple[str, int], dict[str, Any]] = OrderedDict()
        self._rows_lock = threading.Lock()
        # Runs open in this process, for a ledger write made on a thread with no context.
        self._runs: dict[str, _Live] = {}
        self.spend = meter.create_counter(
            n.METRIC_SPEND, unit="USD", description="Dollars settled on the spend ledger."
        )
        self.cap_refusals = meter.create_counter(
            n.METRIC_CAP_REFUSALS, unit="{refusal}", description="Calls a spend cap refused."
        )
        self.limit_refusals = meter.create_counter(
            n.METRIC_LIMIT_REFUSALS,
            unit="{refusal}",
            description="Calls a loop limit (max_turns, max_tool_calls, max_repeats) refused.",
        )
        self.permission_refusals = meter.create_counter(
            n.METRIC_PERMISSION_REFUSALS,
            unit="{refusal}",
            description="Tool calls the allow list refused.",
        )
        self.run_starts = meter.create_counter(
            n.METRIC_RUN_STARTS, unit="{start}", description="Starts of a run, by how each ended."
        )
        self.agent_duration = _histogram(meter, n.METRIC_AGENT_DURATION, "s", n.AGENT_BUCKETS)
        self.tool_duration = _histogram(meter, n.METRIC_TOOL_DURATION, "s", n.CALL_BUCKETS)
        self.inference_duration = _histogram(
            meter, n.METRIC_INFERENCE_DURATION, "s", n.CALL_BUCKETS
        )
        self.operation_tokens = {
            "input": _histogram(meter, n.METRIC_OPERATION_INPUT, "{token}", n.TOKEN_BUCKETS),
            "output": _histogram(meter, n.METRIC_OPERATION_OUTPUT, "{token}", n.TOKEN_BUCKETS),
        }
        self.usage_tokens = {
            "input": meter.create_counter(n.METRIC_USAGE_INPUT, unit="{token}"),
            "output": meter.create_counter(n.METRIC_USAGE_OUTPUT, unit="{token}"),
        }

    # --- scopes ---------------------------------------------------------------------------

    def start(self, kind: str, fields: dict[str, Any]) -> Scope | None:
        if kind == "run":
            return self._run(fields)
        if kind == "step":
            return self._step(fields)
        if kind == "model":
            return self._model(fields)
        if kind == "tool":
            return self._tool(fields)
        return None

    def _run(self, fields: dict[str, Any]) -> Scope | None:
        run_id = _text(fields.get("run_id"))
        outer = _CURRENT.get()
        if outer is not None and outer.kind == "run" and outer.run_id == run_id:
            return None
        task = _text(fields.get("task")).strip()
        tenant = _text(fields.get("tenant")).strip()
        store = _resolve(fields.get("store"))
        self._note_store(store)
        attributes: dict[str, Any] = {
            n.OPERATION: n.OP_AGENT,
            n.CONVERSATION: run_id,
            n.RUN_ID: run_id,
            n.RUN_SURFACE: _text(fields.get("surface")) or "steps",
        }
        if task:
            attributes[n.AGENT_NAME] = task
            attributes[n.TASK] = task
        if tenant:
            attributes[n.TENANT] = tenant
        # Each start is a trace of its own, under the caller's span when there is one. The
        # run id (``gen_ai.conversation.id``) joins a run's starts.
        if not trace.get_current_span().get_span_context().is_valid:
            attributes[n.AGENT_ROOT] = True
        scope = _RunScope(self, "run", run_id, task, tenant)
        scope.open(f"{n.OP_AGENT} {task}" if task else n.OP_AGENT, SpanKind.INTERNAL, attributes)
        self._runs[run_id] = scope
        return scope

    def _step(self, fields: dict[str, Any]) -> Scope | None:
        step = fields.get("step")
        app = fields.get("app")
        run_id = _text(fields.get("run_id"))
        name = _text(getattr(step, "name", ""))
        if getattr(step, "tool", None) is None:
            scope = _ModelScope(self, "model", run_id)
            scope.model = _step_model(app, step)
            scope.provider = _text(getattr(app, "provider", ""))
            scope.step = name
            scope.prompt = getattr(step, "prompt", "") or _goal(app)
            scope.attempt = fields.get("attempt")
            scope.open_model()
            return scope
        tool = _ToolScope(self, "tool", run_id)
        tool.name = _text(getattr(step, "tool", ""))
        tool.step = name
        tool.system = _text(getattr(step, "system", "") or "")
        tool.access = _text(getattr(step, "access", "") or "")
        tool.attempt = fields.get("attempt")
        tool.arguments = (((), dict(getattr(step, "args", {}) or {})),)
        tool.open_tool()
        return tool

    def _model(self, fields: dict[str, Any]) -> Scope | None:
        outer = _CURRENT.get()
        if outer is not None and outer.kind == "model":
            # A wrapped model called inside a model step: that step's span is this call.
            return None
        request = fields.get("request")
        scope = _ModelScope(self, "model", _text(fields.get("run_id")))
        scope.model = _text(fields.get("model"))
        scope.provider = _text(fields.get("provider"))
        scope.step = _text(getattr(request, "step", "") or "")
        scope.request = request
        if fields.get("tenant"):
            scope.tenant = _text(fields.get("tenant"))
        scope.open_model()
        return scope

    def _tool(self, fields: dict[str, Any]) -> Scope | None:
        scope = _ToolScope(self, "tool", _text(fields.get("run_id")))
        scope.name = _text(fields.get("name"))
        scope.step = _text(fields.get("key"))
        scope.system = _text(fields.get("system"))
        scope.access = _text(fields.get("access"))
        scope.replayed = bool(fields.get("replayed"))
        scope.arguments = ((fields.get("args") or (), fields.get("kwargs") or {}),)
        if fields.get("tenant"):
            scope.tenant = _text(fields.get("tenant")).strip()
        if fields.get("task"):
            scope.task = _text(fields.get("task")).strip()
        scope.open_tool()
        return scope

    # --- facts ----------------------------------------------------------------------------

    def event(self, name: str, fields: dict[str, Any]) -> None:
        if name == "spend.reserved":
            self._reserved(fields)
        elif name == "spend.settled":
            self._settled(fields)
        elif name == "audit":
            self._audit(fields)
        elif name == "step.replayed":
            self._step_replayed(fields)
        elif name == "model.replayed":
            # A stored reply was returned for the model call now open: no call was made.
            scope = _CURRENT.get()
            if isinstance(scope, _ModelScope):
                scope.stored = True
        elif name == "tool.found":
            scope = _CURRENT.get()
            if isinstance(scope, _ToolScope):
                scope.found = True

    def _reserved(self, fields: dict[str, Any]) -> None:
        row = int(fields.get("row_id") or 0)
        told = {
            "run_id": _text(fields.get("run_id")),
            "provider": _text(fields.get("provider")),
            "model": _text(fields.get("model")),
        }
        key = (_ledger_path(fields.get("ledger")), row)
        with self._rows_lock:
            self._rows[key] = told
            while len(self._rows) > _ROWS_KEPT:
                self._rows.popitem(last=False)
        cost = float(fields.get("cost_usd") or 0.0)
        scope = self._scope_for(told["run_id"])
        if scope is not None:
            scope.span.add_event(n.EVENT_RESERVED, {n.SPEND_USD: cost, n.SPEND_ROW: row})
        if fields.get("settled"):
            self._settled({**fields, "late": bool(fields.get("late"))})

    def _settled(self, fields: dict[str, Any]) -> None:
        row = int(fields.get("row_id") or 0)
        with self._rows_lock:
            told = self._rows.pop((_ledger_path(fields.get("ledger")), row), None) or {}
        cost = float(fields.get("cost_usd") or 0.0)
        tokens_in = int(fields.get("input_tokens") or 0)
        tokens_out = int(fields.get("output_tokens") or 0)
        run_id = told.get("run_id") or _text(fields.get("run_id"))
        if not told and not run_id and cost <= 0 and not tokens_in and not tokens_out:
            # A tool's zero-cost hold, which only marks who owns the step.
            return
        scope = self._scope_for(run_id)
        late = bool(fields.get("late"))
        if scope is not None:
            said: dict[str, Any] = {n.SPEND_USD: cost, n.SPEND_ROW: row}
            if late:
                said[n.SPEND_LATE] = True
            scope.span.add_event(n.EVENT_SETTLED, said)
            scope.charge(cost, tokens_in, tokens_out)
        if cost > 0:
            model = told.get("model") or _text(fields.get("model")) or _scope_model(scope)
            provider = told.get("provider") or _text(fields.get("provider"))
            attributes = _base(scope)
            if model:
                attributes[n.REQUEST_MODEL] = model
            if provider:
                attributes[n.PROVIDER] = provider
            self.spend.add(cost, attributes)

    def _audit(self, fields: dict[str, Any]) -> None:
        event = fields.get("event")
        if event is None or getattr(event, "source", "") == "telemetry":
            return
        field = _text(getattr(event, "field", ""))
        body = _json(getattr(event, "value", ""))
        run_id = _text(getattr(event, "entity", ""))
        name, said = _audit_event(field, body)
        if name is None:
            return
        scope = _CURRENT.get() or self._runs.get(run_id)
        if name == n.EVENT_PERMISSION_REFUSED:
            attributes = _base(scope)
            if said.get(n.TOOL_SYSTEM):
                attributes[n.TOOL_SYSTEM] = said[n.TOOL_SYSTEM]
            self.permission_refusals.add(1, attributes)
        if scope is not None:
            scope.span.add_event(name, said)
            return
        # An operator's action, made in a process that has no run open: one short span that
        # names the run.
        span = self.tracer.start_span(
            name, kind=SpanKind.INTERNAL, attributes={n.RUN_ID: run_id, **said}
        )
        span.add_event(name, said)
        span.end()

    def _step_replayed(self, fields: dict[str, Any]) -> None:
        """A step whose stored result was returned: nothing was called and nothing was paid."""

        step = fields.get("step")
        run_id = _text(fields.get("run_id"))
        name = _text(getattr(step, "name", ""))
        outer = _CURRENT.get()
        attributes: dict[str, Any] = {n.RUN_ID: run_id, n.STEP: name, n.REPLAYED: True}
        attributes.update(_base(outer))
        if getattr(step, "tool", None) is None:
            if "model" not in self.spans:
                return
            attributes[n.REPLAY_OF] = n.OP_CHAT
            model = _step_model(fields.get("app"), step)
            if model:
                attributes[n.MODEL] = model
            span = self.tracer.start_span(
                f"{n.SPAN_REPLAY} {name}", kind=SpanKind.INTERNAL, attributes=attributes
            )
            span.end()
            return
        if "tool" not in self.spans:
            return
        tool = _text(getattr(step, "tool", ""))
        attributes.update(
            {
                n.OPERATION: n.OP_TOOL,
                n.TOOL_NAME: tool,
                n.TOOL_TYPE: "function",
                n.CONVERSATION: run_id,
                n.TOOL_OUTCOME: n.TOOL_REPLAYED,
            }
        )
        span = self.tracer.start_span(
            f"{n.OP_TOOL} {tool}", kind=SpanKind.INTERNAL, attributes=attributes
        )
        span.end()

    # --- helpers --------------------------------------------------------------------------

    def _scope_for(self, run_id: str) -> _Live | None:
        return _CURRENT.get() or self._runs.get(run_id)

    def _note_store(self, store: object) -> None:
        if self.on_store is None or store is None:
            return
        path = getattr(store, "path", None)
        if isinstance(path, str) and path != ":memory:":
            self.on_store(path, getattr(store, "schema", None))

    def content(self, key: str, value: Any) -> Any:
        """A content attribute's value: structured, or JSON text when asked for."""

        del key
        if self.capture == "json":
            return json.dumps(value, default=str)
        return value

    def forget(self, scope: _Live) -> None:
        if self._runs.get(scope.run_id) is scope:
            del self._runs[scope.run_id]


class _Live(Scope):
    """An open scope with a span: its own, or the caller's when Keel was told not to add one."""

    run_id: str
    task: str
    tenant: str

    def __init__(
        self, out: Exporter, kind: str, run_id: str, task: str = "", tenant: str = ""
    ) -> None:
        self.out = out
        self.kind = kind
        self.outer = _CURRENT.get()
        outer = self.outer
        self.run_id = run_id or (outer.run_id if outer is not None else "")
        self.task = task or (outer.task if outer is not None else "")
        self.tenant = tenant or (outer.tenant if outer is not None else "")
        self.own = kind in out.spans
        self.span: Span = trace.get_current_span()
        self.fields: dict[str, Any] = {}
        self.cost = 0.0
        self.tokens_in = 0
        self.tokens_out = 0
        self.began = time.perf_counter()
        self.model = ""
        self._var: Token[_Live | None] | None = None
        self._attached: Token[otel_context.Context] | None = None
        self._ended = False

    def open(self, name: str, kind: SpanKind, attributes: dict[str, Any]) -> None:
        if self.own:
            self.span = self.out.tracer.start_span(name, kind=kind, attributes=attributes)
            self._attached = otel_context.attach(trace.set_span_in_context(self.span))
        self._var = _CURRENT.set(self)

    def base(self) -> dict[str, Any]:
        attributes: dict[str, Any] = {}
        if self.run_id:
            attributes[n.RUN_ID] = self.run_id
        if self.task:
            attributes[n.TASK] = self.task
        if self.tenant:
            attributes[n.TENANT] = self.tenant
        return attributes

    def charge(self, cost: float, tokens_in: int, tokens_out: int) -> None:
        """Count a settlement here and on every scope around this one."""

        scope: _Live | None = self
        while scope is not None:
            scope.cost += cost
            scope.tokens_in += tokens_in
            scope.tokens_out += tokens_out
            scope = scope.outer

    def _set(self, fields: dict[str, Any]) -> None:
        self.fields.update(fields)

    def _end(self, exc: BaseException | None) -> None:
        if self._ended:
            return
        self._ended = True
        try:
            self.finish(exc, time.perf_counter() - self.began)
        finally:
            self.close()

    def finish(self, exc: BaseException | None, seconds: float) -> None:
        raise NotImplementedError

    def close(self) -> None:
        same_context = True
        if self._var is not None:
            try:
                _CURRENT.reset(self._var)
            except ValueError:
                # Ended in another context than it began in. Nothing there is ours to undo.
                same_context = False
        if self._attached is not None and same_context:
            otel_context.detach(self._attached)
        if self.own:
            self.span.end()

    def cap_refused(self, exc: BaseException | None) -> None:
        """Write a spend cap's or a loop limit's refusal once, on the innermost span that saw
        it."""

        if _is(exc, "LoopLimit"):
            self._limit_refused(exc)
            return
        if exc is None or not _is(exc, "BudgetExceeded") or getattr(exc, "_keel_told", False):
            return
        try:
            exc._keel_told = True  # type: ignore[attr-defined]
        except Exception:
            return
        cap = _text(getattr(exc, "cap", "") or "")
        said: dict[str, Any] = {}
        if cap:
            said[n.CAP_NAME] = cap
        if getattr(exc, "holder", None):
            said[n.CAP_HOLDER] = _text(exc.holder)  # type: ignore[attr-defined]
        self.span.add_event(n.EVENT_CAP_REFUSED, said)
        counted = self.base()
        counted.pop(n.RUN_ID, None)
        if cap:
            # The cap's name without its amount: ``spend_cap`` for ``spend_cap ($0.50)``.
            counted[n.CAP_NAME] = cap.split(" (")[0]
        self.out.cap_refusals.add(1, counted)

    def _limit_refused(self, exc: BaseException | None) -> None:
        if exc is None or getattr(exc, "_keel_told", False):
            return
        try:
            exc._keel_told = True  # type: ignore[attr-defined]
        except Exception:
            return
        name = _text(getattr(exc, "name", "") or "")
        said: dict[str, Any] = {n.LIMIT_NAME: name}
        for key, field in ((n.LIMIT_VALUE, "limit"), (n.LIMIT_COUNT, "count")):
            value = getattr(exc, field, None)
            if isinstance(value, int) and not isinstance(value, bool):
                said[key] = value
        self.span.add_event(n.EVENT_LIMIT_REFUSED, said)
        counted = self.base()
        counted.pop(n.RUN_ID, None)
        counted[n.LIMIT_NAME] = name
        self.out.limit_refusals.add(1, counted)

    def error(self, exc: BaseException | None, attributes: dict[str, Any]) -> str | None:
        """Mark the span failed with the error's type. A wait or a cancel is not an error."""

        if exc is None or _status_of(exc) in _NOT_ERRORS:
            return None
        kind = type(exc).__name__
        attributes[n.ERROR_TYPE] = kind
        if self.own:
            self.span.set_status(Status(StatusCode.ERROR, kind))
        return kind


class _RunScope(_Live):
    def finish(self, exc: BaseException | None, seconds: float) -> None:
        self.out.forget(self)
        self.cap_refused(exc)
        result = self.fields.get("result")
        status = _text(getattr(result, "status", "")) or _status_of(exc)
        attributes: dict[str, Any] = {n.RUN_STATUS: status}
        if self.cost:
            attributes[n.COST] = round(self.cost, 10)
        if self.own:
            if self.tokens_in:
                attributes[n.INPUT_TOKENS] = self.tokens_in
            if self.tokens_out:
                attributes[n.OUTPUT_TOKENS] = self.tokens_out
        failed = self.error(exc, attributes)
        if failed is None and status not in _NOT_ERRORS:
            failed = status
            attributes[n.ERROR_TYPE] = failed
            if self.own:
                self.span.set_status(Status(StatusCode.ERROR, failed))
        self._asked(exc, result)
        self.span.set_attributes(attributes)
        counted = self.base()
        counted.pop(n.RUN_ID, None)
        self.out.run_starts.add(1, {**counted, n.RUN_STATUS: status})
        if self.own:
            measured: dict[str, Any] = {n.OPERATION: n.OP_AGENT}
            if self.task:
                measured[n.AGENT_NAME] = self.task
            if failed is not None:
                measured[n.ERROR_TYPE] = failed
            self.out.agent_duration.record(seconds, measured)

    def _asked(self, exc: BaseException | None, result: object) -> None:
        """Say which approval this start stopped at, if it stopped at one."""

        waiting = getattr(result, "waiting_on", None)
        step, deadline = "", None
        if waiting is not None and getattr(waiting, "kind", "") == "approval":
            step, deadline = _text(waiting.step), getattr(waiting, "deadline", None)
        elif exc is not None and _is(exc, "RunSuspended") and getattr(exc, "approval", False):
            step = _text(getattr(exc, "step", ""))
        if not step:
            return
        said: dict[str, Any] = {n.APPROVAL_STEP: step}
        if deadline is not None:
            said[n.APPROVAL_DEADLINE] = _text(getattr(deadline, "isoformat", lambda: deadline)())
        # The approval-request event is part of the approval view: what it names is masked for
        # the approver (exact registered secrets and known credential formats), not by name.
        shown = {key: str(value) for key, value in approval_view(said).items()}
        self.span.add_event(n.EVENT_APPROVAL_ASKED, shown)


class _ModelScope(_Live):
    provider = ""
    step = ""
    prompt: object = ""
    attempt: object = None
    request: object = None
    # Set when the cap layer says the reply came from the store.
    stored = False

    def open_model(self) -> None:
        attributes = self.base()
        if self.step:
            attributes[n.STEP] = self.step
        if isinstance(self.attempt, int):
            attributes[n.ATTEMPT] = self.attempt
        # The convention's attributes are written when the call ends, once it is known the
        # call was made and not replayed: a replay must not read as a paid call.
        name = f"{n.OP_CHAT} {self.model}" if self.model else n.OP_CHAT
        self.open(name, SpanKind.CLIENT, attributes)

    def finish(self, exc: BaseException | None, seconds: float) -> None:
        self.cap_refused(exc)
        completion = self.fields.get("completion")
        if (self.stored or self.fields.get("replayed")) and exc is None:
            self._replayed()
            return
        tokens_in = _count(getattr(completion, "input_tokens", None), self.tokens_in)
        tokens_out = _count(getattr(completion, "output_tokens", None), self.tokens_out)
        attributes: dict[str, Any] = {}
        if self.cost:
            attributes[n.COST] = round(self.cost, 10)
        failed = self.error(exc, attributes)
        if not self.own:
            # The caller's span for this call keeps its own shape; Keel adds what it knows.
            self.span.set_attributes(attributes)
            return
        attributes[n.OPERATION] = n.OP_CHAT
        attributes[n.PROVIDER] = self.provider or "_OTHER"
        attributes[n.CONVERSATION] = self.run_id
        if self.model:
            attributes[n.REQUEST_MODEL] = self.model
        limit = getattr(self.request, "max_output_tokens", None)
        if isinstance(limit, int):
            attributes[n.REQUEST_MAX_TOKENS] = limit
        if completion is not None or self.tokens_in or self.tokens_out:
            if tokens_in:
                attributes[n.INPUT_TOKENS] = tokens_in
            if tokens_out:
                attributes[n.OUTPUT_TOKENS] = tokens_out
        if getattr(completion, "response_id", None):
            attributes[n.RESPONSE_ID] = _text(completion.response_id)  # type: ignore[union-attr]
        if getattr(completion, "stop_reason", None):
            attributes[n.FINISH_REASONS] = [_text(completion.stop_reason)]  # type: ignore[union-attr]
        self._content(attributes, completion)
        self.span.set_attributes(attributes)
        self._measure(seconds, tokens_in, tokens_out, failed)

    def _replayed(self) -> None:
        attributes: dict[str, Any] = {n.REPLAYED: True}
        if self.own:
            attributes[n.REPLAY_OF] = n.OP_CHAT
            if self.model:
                attributes[n.MODEL] = self.model
            self.span.update_name(f"{n.SPAN_REPLAY} {self.step or self.model}".strip())
        self.span.set_attributes(attributes)

    def _content(self, attributes: dict[str, Any], completion: object) -> None:
        out = self.out
        if out.capture is None:
            return
        if self.request is not None:
            system, history = _content.input_messages(getattr(self.request, "messages", ()))
            if system:
                attributes[n.SYSTEM_INSTRUCTIONS] = out.content(n.SYSTEM_INSTRUCTIONS, system)
            attributes[n.INPUT_MESSAGES] = out.content(n.INPUT_MESSAGES, history)
        elif self.prompt:
            said = _content.prompt(self.prompt)
            attributes[n.INPUT_MESSAGES] = out.content(n.INPUT_MESSAGES, said)
        if completion is not None:
            replied = _content.output_messages(completion)
            attributes[n.OUTPUT_MESSAGES] = out.content(n.OUTPUT_MESSAGES, replied)
        elif isinstance(self.fields.get("value"), Mapping) and "text" in self.fields["value"]:
            replied = _content.reply(self.fields["value"]["text"])
            attributes[n.OUTPUT_MESSAGES] = out.content(n.OUTPUT_MESSAGES, replied)

    def _measure(self, seconds: float, tokens_in: int, tokens_out: int, failed: str | None) -> None:
        out = self.out
        measured: dict[str, Any] = {
            n.OPERATION: n.OP_CHAT,
            n.PROVIDER: self.provider or "_OTHER",
        }
        if self.model:
            measured[n.REQUEST_MODEL] = self.model
        if self.task:
            measured[n.AGENT_NAME] = self.task
        if failed is not None:
            measured[n.ERROR_TYPE] = failed
        out.inference_duration.record(seconds, measured)
        for side, count in (("input", tokens_in), ("output", tokens_out)):
            # A call with no token count (a step list's function model) adds no data point:
            # a zero would pull the histogram's average down.
            if count > 0:
                out.operation_tokens[side].record(count, measured)
                out.usage_tokens[side].add(count, {**measured, n.TOKEN_MODALITY: "unknown"})


class _ToolScope(_Live):
    name = ""
    step = ""
    system = ""
    access = ""
    attempt: object = None
    replayed = False
    found = False
    arguments: tuple[tuple[Any, Any], ...] = ()

    def open_tool(self) -> None:
        attributes = self.base()
        attributes.update(
            {
                n.OPERATION: n.OP_TOOL,
                n.TOOL_NAME: self.name,
                n.TOOL_TYPE: "function",
                n.CONVERSATION: self.run_id,
            }
        )
        if self.step:
            attributes[n.STEP] = self.step
        if self.system:
            attributes[n.TOOL_SYSTEM] = self.system
        if self.access:
            attributes[n.TOOL_ACCESS] = self.access
        if isinstance(self.attempt, int):
            attributes[n.ATTEMPT] = self.attempt
        if not self.own:
            attributes = {}
        self.open(f"{n.OP_TOOL} {self.name}", SpanKind.INTERNAL, attributes)

    def finish(self, exc: BaseException | None, seconds: float) -> None:
        self.cap_refused(exc)
        attributes: dict[str, Any] = {n.TOOL_OUTCOME: self._outcome(exc)}
        if self.cost:
            attributes[n.COST] = round(self.cost, 10)
        failed = None if _is(exc, "PermissionDenied") else self.error(exc, attributes)
        if self.own:
            out = self.out
            if out.capture is not None:
                for args, kwargs in self.arguments:
                    if args or kwargs:
                        packed = _content.arguments(args, kwargs)
                        attributes[n.TOOL_ARGUMENTS] = out.content(n.TOOL_ARGUMENTS, packed)
                for key in ("result", "value"):
                    if key in self.fields and exc is None:
                        shown = _content.value(self.fields[key])
                        attributes[n.TOOL_RESULT] = out.content(n.TOOL_RESULT, shown)
                        break
            measured: dict[str, Any] = {n.TOOL_NAME: self.name, n.TOOL_TYPE: "function"}
            if self.task:
                measured[n.AGENT_NAME] = self.task
            if failed is not None:
                measured[n.ERROR_TYPE] = failed
            out.tool_duration.record(seconds, measured)
        self.span.set_attributes(attributes)

    def _outcome(self, exc: BaseException | None) -> str:
        if exc is not None:
            if _is(exc, "PermissionDenied"):
                return n.REFUSED
            return n.STOPPED if _status_of(exc) in _NOT_ERRORS else n.FAILED
        if self.replayed or self.fields.get("replayed"):
            return n.TOOL_REPLAYED
        if self.found or self.fields.get("found"):
            return n.ALREADY_DONE
        return n.RAN


# --- small helpers ------------------------------------------------------------------------


def _histogram(meter: Meter, name: str, unit: str, buckets: tuple[float, ...]) -> Any:
    try:
        return meter.create_histogram(
            name, unit=unit, explicit_bucket_boundaries_advisory=list(buckets)
        )
    except TypeError:
        # An API older than the advisory parameter.
        return meter.create_histogram(name, unit=unit)


def _text(value: object) -> str:
    return "" if value is None else str(value)


def _name(value: object) -> str:
    """An operator's name as an event carries it: masked as every way out masks a text
    (``mask_secrets``), so a registered secret typed as a name does not leave in it."""

    return str(mask_secrets(_text(value)))


def _count(given: object, fallback: int) -> int:
    return given if isinstance(given, int) and not isinstance(given, bool) else fallback


def _is(exc: BaseException | None, name: str) -> bool:
    return exc is not None and any(cls.__name__ == name for cls in type(exc).__mro__)


def _status_of(exc: BaseException | None) -> str:
    if exc is None:
        return "done"
    for cls in type(exc).__mro__:
        status = _STATUS_BY_ERROR.get(cls.__name__)
        if status is not None:
            return status
    return "failed"


def _base(scope: _Live | None) -> dict[str, Any]:
    if scope is None:
        return {}
    attributes = scope.base()
    attributes.pop(n.RUN_ID, None)
    return attributes


def _scope_model(scope: _Live | None) -> str:
    while scope is not None:
        if scope.model:
            return scope.model
        scope = scope.outer
    return ""


def _step_model(app: object, step: object) -> str:
    try:
        return _text(app.model_for(step).name)  # type: ignore[attr-defined]
    except Exception:
        return ""


def _goal(app: object) -> str:
    return _text(getattr(getattr(app, "task", None), "goal", ""))


def _ledger_path(ledger: object) -> str:
    return _text(getattr(ledger, "path", "")) + "\x00" + _text(getattr(ledger, "schema", ""))


def _json(raw: object) -> dict[str, Any]:
    try:
        body = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _audit_event(field: str, body: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """The span event for one audit row, and its attributes; None for a row not exported."""

    said: dict[str, Any] = {}
    if body.get("step"):
        said[n.STEP] = _text(body["step"])
    if field == "approval":
        name = _APPROVAL_EVENTS.get(_text(body.get("decision")))
        said = {n.APPROVAL_STEP: _text(body.get("step"))}
        if body.get("by"):
            said[n.APPROVAL_BY] = _name(body["by"])
        return name, said
    if field == "permission_denied":
        if body.get("system"):
            said[n.TOOL_SYSTEM] = _text(body["system"])
        if body.get("access"):
            said[n.PERMISSION_ACCESS] = _text(body["access"])
        return n.EVENT_PERMISSION_REFUSED, said
    if field == "check_failed":
        return n.EVENT_CHECK_FAILED, said
    if field == "operator_action":
        action = _text(body.get("action"))
        if n.EVENT_OPERATOR + action not in n.EVENTS:
            return None, {}
        said[n.OPERATOR_ACTION] = action
        if body.get("by"):
            said[n.OPERATOR_BY] = _name(body["by"])
        return n.EVENT_OPERATOR + action, said
    return None, {}


def _resolve(store: object) -> object:
    """The run's open store: the object itself, or what the function given for it returns."""

    if store is None or hasattr(store, "fetchone"):
        return store
    if callable(store):
        try:
            return store()
        except Exception:
            return None
    return None
