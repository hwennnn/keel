"""Telemetry spans and their wire format, checked against ``tests/telemetry_semconv.json``."""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import re
import subprocess
import sys
import threading
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from examples.email_agent import Systems, follow_up
from opentelemetry import trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import SpanKind, StatusCode
from tests.serve_support import _post, _start
from tests.support import request_of
from tests.telemetry_support import Seen, attributes, event_names, events, provide, trace_ids

import keel.telemetry
from examples import email_loop
from keel import (
    BudgetExceeded,
    FakeMessages,
    PermissionDenied,
    ScriptedTurn,
    Step,
    Tool,
    approve,
    cancel_run,
    deny,
    durable_tool,
    run,
    run_report,
    run_status,
    wrap_messages,
)
from keel.runtime.credentials import remember_key
from keel.spend.ledger import SpendLedger
from keel.telemetry import names as n

pytest.importorskip("opentelemetry.sdk")

RUN = "email-ana"
ROOT = "invoke_agent follow_up"
MODEL = email_loop.MODEL
SECRET = "sk-ant-Zx9Qw3Lm7Rt2Vb8Nc4Hd6Jf1Kp5"
BEARER = "Bearer 9f8e7d6c5b4a39281706f5e4d3c2b1a0"
_REPO = Path(__file__).resolve().parents[2]
_CONVENTIONS = json.loads((_REPO / "tests" / "telemetry_semconv.json").read_text(encoding="utf-8"))
# What every span of the email agent's run says about the run.
_OF_RUN = {n.RUN_ID: RUN, n.TASK: "follow_up", n.TENANT: "north"}


@pytest.fixture
def seen() -> Iterator[Seen]:
    yield from provide()


@pytest.fixture
def outbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(email_loop, "OUTBOX", tmp_path / "outbox.jsonl")


def _store(tmp_path: Path) -> str:
    return str(tmp_path / "keel.sqlite")


def _approve(store: str, run_id: str = RUN, step: str = "review") -> None:
    approve(store, run_id, step, by="sam", request=request_of(store, run_id, step))


def _whole_run(store: str) -> list[str]:
    statuses = [follow_up("ana", store).status]
    _approve(store)
    statuses.append(follow_up("ana", store).status)
    return statuses


def _note(store: str, **more: Any) -> Any:
    return run(
        name="note",
        goal="Write a note",
        steps=more.pop("steps", [Step("draft", prompt="Write it.")]),
        model=lambda step: "A short note.",
        store=store,
        run_id=more.pop("run_id", "note-1"),
        **more,
    )


def _spend(seen: Seen) -> list[Any]:
    return [value for _, value in seen.points(n.METRIC_SPEND)]


def _everything(spans: Sequence[ReadableSpan]) -> str:
    return json.dumps(
        [[span.name, dict(attributes(span)), [list(e) for e in events(span)]] for span in spans],
        default=str,
    )


# --- the step list ------------------------------------------------------------------------


def test_a_step_list_run_is_one_agent_span_with_a_span_per_step(tmp_path: Path, seen: Seen) -> None:
    seen.instrument()

    assert follow_up("ana", _store(tmp_path)).status == "waiting"

    assert seen.tree() == [
        f"{ROOT} > execute_tool read_contact",
        f"{ROOT} > execute_tool past_threads",
        f"{ROOT} > execute_tool company_news",
        f"{ROOT} > chat scripted",
        f"{ROOT} > execute_tool log_draft",
        f"- > {ROOT}",
    ]
    root = seen.one(ROOT)
    assert root.kind is SpanKind.INTERNAL
    assert dict(attributes(root)) == {
        **_OF_RUN,
        n.OPERATION: "invoke_agent",
        n.AGENT_NAME: "follow_up",
        n.AGENT_ROOT: True,
        n.CONVERSATION: RUN,
        n.RUN_SURFACE: "steps",
        n.RUN_STATUS: "waiting",
        n.COST: 0.02,
    }
    assert root.status.status_code is StatusCode.UNSET

    chat = seen.one("chat scripted")
    assert chat.kind is SpanKind.CLIENT
    assert dict(attributes(chat)) == {
        **_OF_RUN,
        n.OPERATION: "chat",
        n.PROVIDER: "fake",
        n.REQUEST_MODEL: "scripted",
        n.CONVERSATION: RUN,
        n.STEP: "draft",
        n.ATTEMPT: 1,
        n.COST: 0.02,
    }
    assert events(chat) == [
        (n.EVENT_RESERVED, {n.SPEND_USD: 0.02, n.SPEND_ROW: 1}),
        (n.EVENT_SETTLED, {n.SPEND_USD: 0.02, n.SPEND_ROW: 1}),
    ]
    # A function model reports no token counts: the call is timed, and no zero is recorded.
    assert [count for _, (count, _) in seen.points(n.METRIC_INFERENCE_DURATION)] == [1]
    assert seen.points(n.METRIC_OPERATION_INPUT) == []
    assert seen.points(n.METRIC_OPERATION_OUTPUT) == []

    tool = seen.one("execute_tool log_draft")
    assert tool.kind is SpanKind.INTERNAL
    assert dict(attributes(tool)) == {
        **_OF_RUN,
        n.OPERATION: "execute_tool",
        n.TOOL_NAME: "log_draft",
        n.TOOL_TYPE: "function",
        n.CONVERSATION: RUN,
        n.STEP: "log_draft",
        n.ATTEMPT: 1,
        n.TOOL_SYSTEM: "crm",
        n.TOOL_ACCESS: "write",
        n.TOOL_OUTCOME: "ran",
    }


def test_an_approval_is_asked_on_one_start_and_answered_in_a_trace_of_its_own(
    tmp_path: Path, seen: Seen
) -> None:
    seen.instrument()
    store = _store(tmp_path)

    follow_up("ana", store)
    first = seen.one(ROOT)
    asked = events(first)
    assert [name for name, _ in asked] == [n.EVENT_APPROVAL_ASKED]
    assert asked[0][1][n.APPROVAL_STEP] == "review"
    assert n.APPROVAL_DEADLINE in asked[0][1]
    assert seen.points(n.METRIC_APPROVALS_WAITING) == [({n.TENANT: "north"}, 1)]
    [(_, age)] = seen.points(n.METRIC_APPROVALS_AGE)
    assert 0 <= age < 60
    assert seen.points(n.METRIC_RUNS) == [({n.TENANT: "north", n.RUN_STATUS: "waiting"}, 1)]

    seen.clear()
    _approve(store)
    assert follow_up("ana", store).status == "done"

    second = seen.one(ROOT)
    assert attributes(second)[n.RUN_STATUS] == "done"
    assert events(second) == [
        (n.EVENT_APPROVAL_APPROVED, {n.APPROVAL_STEP: "review", n.APPROVAL_BY: "sam"})
    ]
    assert attributes(seen.one("execute_tool send"))[n.TOOL_OUTCOME] == "ran"
    # Each start is a trace of its own; the run id joins them.
    assert trace_ids(seen.spans()) == {second.context.trace_id} != {first.context.trace_id}
    assert second.parent is None
    assert attributes(second)[n.CONVERSATION] == attributes(first)[n.CONVERSATION] == RUN
    # The model step was paid for on the first start: its replay is no chat span and has no
    # model, token or cost attribute a backend could count as a second call.
    assert seen.named("chat scripted") == []
    replay = seen.one("keel.replay draft")
    assert replay.kind is SpanKind.INTERNAL
    assert dict(attributes(replay)) == {
        **_OF_RUN,
        n.STEP: "draft",
        n.REPLAYED: True,
        n.REPLAY_OF: "chat",
        n.MODEL: "scripted",
    }
    replayed = [s.name for s in seen.spans() if attributes(s).get(n.TOOL_OUTCOME) == "replayed"]
    assert replayed == [
        "execute_tool read_contact",
        "execute_tool past_threads",
        "execute_tool company_news",
        "execute_tool log_draft",
    ]
    assert _spend(seen) == [0.02]
    assert seen.points(n.METRIC_INFERENCE_DURATION)[0][1][0] == 1


def test_a_denial_and_a_cancel_name_who_sent_them(tmp_path: Path, seen: Seen) -> None:
    seen.instrument()
    store = _store(tmp_path)
    follow_up("ana", store)
    seen.clear()

    deny(
        store,
        RUN,
        "review",
        by="sam",
        note="not this week",
        request=request_of(store, RUN, "review"),
    )
    assert follow_up("ana", store).status == "denied"
    denied = (n.EVENT_APPROVAL_DENIED, {n.APPROVAL_STEP: "review", n.APPROVAL_BY: "sam"})
    assert denied in events(seen.one(ROOT))
    assert Systems.beside(store).sent() == []

    cancel_run(store, RUN, by="lee")
    cancelled = attributes(seen.one("keel.operator.cancel"))
    assert (cancelled[n.RUN_ID], cancelled[n.OPERATOR_ACTION]) == (RUN, "cancel")
    assert cancelled[n.OPERATOR_BY] == "lee"


def test_a_run_started_under_the_caller_s_span_nests_there(tmp_path: Path, seen: Seen) -> None:
    seen.instrument()
    store = _store(tmp_path)
    tracer = seen.tracer_provider.get_tracer("the-app")

    with tracer.start_as_current_span("POST /follow-up") as request:
        follow_up("ana", store)
    first = seen.one(ROOT)
    assert first.parent is not None and first.parent.span_id == request.get_span_context().span_id
    assert n.AGENT_ROOT not in attributes(first)

    seen.clear()
    _approve(store)
    with tracer.start_as_current_span("POST /resume") as resume:
        follow_up("ana", store)
    second = seen.one(ROOT)
    assert second.parent is not None and second.parent.span_id == resume.get_span_context().span_id
    assert second.links == ()


def test_a_start_that_dies_is_an_error_span_and_the_next_start_finishes_the_run(
    tmp_path: Path, seen: Seen
) -> None:
    seen.instrument()
    mail = {"up": False}
    sent: list[str] = []

    def send(prior: dict[str, Any]) -> dict[str, Any]:
        if not mail["up"]:
            raise ConnectionError("the mail server at mail.internal:25 hung up")
        sent.append(prior["draft"]["text"])
        return {"sent": True}

    def start() -> Any:
        return _note(
            _store(tmp_path),
            steps=[Step("draft", prompt="Write it."), Step("send", tool="send", system="mail")],
            tools=[Tool("send", send)],
            call_cost=0.03,
            tool_allow={"mail"},
        )

    with pytest.raises(ConnectionError):
        start()

    died = seen.one("invoke_agent note")
    assert died.status.status_code is StatusCode.ERROR
    assert attributes(died)[n.ERROR_TYPE] == "ConnectionError"
    assert attributes(died)[n.RUN_STATUS] == "failed"
    failed = seen.one("execute_tool send")
    assert failed.status.status_code is StatusCode.ERROR
    assert attributes(failed)[n.TOOL_OUTCOME] == "failed"
    assert attributes(failed)[n.ERROR_TYPE] == "ConnectionError"
    # The type of the error is exported. Its message, which names a host, is not.
    assert "mail.internal" not in _everything(seen.spans())
    assert len(seen.named("chat scripted")) + len(seen.named("chat note")) <= 1

    seen.clear()
    mail["up"] = True
    assert start().status == "done"

    resumed = seen.one("invoke_agent note")
    assert attributes(resumed)[n.RUN_ID] == attributes(died)[n.RUN_ID] == "note-1"
    assert [s.name for s in seen.spans() if s.name.startswith("keel.replay")] == [
        "keel.replay draft"
    ]
    assert attributes(seen.one("execute_tool send"))[n.TOOL_OUTCOME] == "ran"
    assert sent == ["A short note."]
    assert _spend(seen) == [0.03]
    assert sorted(
        (point[n.RUN_STATUS], value) for point, value in seen.points(n.METRIC_RUN_STARTS)
    ) == [("done", 1), ("failed", 1)]


def test_a_spend_cap_s_refusal_is_one_event_and_one_count(tmp_path: Path, seen: Seen) -> None:
    seen.instrument()

    with pytest.raises(BudgetExceeded):
        _note(
            _store(tmp_path),
            steps=[Step("draft", prompt="Write it."), Step("again", prompt="Once more.")],
            call_cost=0.03,
            spend_cap=0.05,
            run_id="capped",
            tenant_id="north",
        )

    # The step that was refused carries the event. The run span above it does not repeat it.
    refused = [span for span in seen.spans() if n.EVENT_CAP_REFUSED in event_names(span)]
    assert [attributes(span).get(n.STEP) for span in refused] == ["again"]
    [(_, said)] = [event for event in events(refused[0]) if event[0] == n.EVENT_CAP_REFUSED]
    assert said[n.CAP_NAME].startswith("spend_cap")
    assert said[n.CAP_HOLDER] == "run capped"
    assert attributes(refused[0])[n.ERROR_TYPE] == "BudgetExceeded"
    root = attributes(seen.one("invoke_agent note"))
    assert (root[n.RUN_STATUS], root[n.ERROR_TYPE], root[n.COST]) == (
        "failed",
        "BudgetExceeded",
        0.03,
    )
    assert seen.points(n.METRIC_CAP_REFUSALS) == [
        ({n.TASK: "note", n.TENANT: "north", n.CAP_NAME: "spend_cap"}, 1)
    ]
    assert _spend(seen) == [0.03]


# --- a wrapped loop -----------------------------------------------------------------------


@pytest.mark.usefixtures("outbox")
def test_a_wrapped_loop_is_an_agent_span_with_each_turn_and_tool_under_it_and_replays_after(
    tmp_path: Path, seen: Seen
) -> None:
    seen.instrument()
    store = _store(tmp_path)

    email_loop.follow_up(email_loop.scripted("ben"), store, "ben")

    assert seen.tree() == [
        f"invoke_agent > chat {MODEL}",
        "invoke_agent > execute_tool read_contact",
        "invoke_agent > execute_tool past_threads",
        "invoke_agent > execute_tool company_news",
        f"invoke_agent > chat {MODEL}",
        "invoke_agent > execute_tool send",
        f"invoke_agent > chat {MODEL}",
        "- > invoke_agent",
    ]
    first = seen.one("invoke_agent")
    root = attributes(first)
    assert (root[n.RUN_SURFACE], root[n.RUN_STATUS], root[n.TENANT]) == ("wrap", "done", "north")
    turns = seen.named(f"chat {MODEL}")
    for turn in turns:
        said = attributes(turn)
        assert (said[n.OPERATION], said[n.PROVIDER]) == ("chat", "anthropic")
        assert said[n.REQUEST_MODEL] == MODEL
        assert said[n.INPUT_TOKENS] > 0 and said[n.OUTPUT_TOKENS] > 0
        assert said[n.COST] > 0 and said[n.FINISH_REASONS]
        assert event_names(turn) == [n.EVENT_RESERVED, n.EVENT_SETTLED]
    assert attributes(turns[0])[n.FINISH_REASONS] == ("tool_use",)
    # The turns and the one paid search ($0.01) are everything the ledger holds.
    with SpendLedger(store) as ledger:
        charged = ledger.total("email-ben")
    search = attributes(seen.one("execute_tool company_news"))[n.COST]
    assert search == pytest.approx(0.01)
    assert sum(attributes(turn)[n.COST] for turn in turns) + search == pytest.approx(charged)
    assert root[n.COST] == pytest.approx(charged)
    assert sum(_spend(seen)) == pytest.approx(charged)
    assert root[n.INPUT_TOKENS] == sum(attributes(turn)[n.INPUT_TOKENS] for turn in turns)
    send = attributes(seen.one("execute_tool send"))
    assert (send[n.TOOL_OUTCOME], send[n.TOOL_SYSTEM]) == ("ran", "mail")

    # The GenAI client metrics.
    [(labels, (count, _))] = seen.points(n.METRIC_INFERENCE_DURATION)
    assert count == 3
    assert labels == {n.OPERATION: "chat", n.PROVIDER: "anthropic", n.REQUEST_MODEL: MODEL}
    for metric, key in (
        (n.METRIC_OPERATION_INPUT, n.INPUT_TOKENS),
        (n.METRIC_OPERATION_OUTPUT, n.OUTPUT_TOKENS),
    ):
        assert sum(value[1] for _, value in seen.points(metric)) == root[key]
    [(labels, used)] = seen.points(n.METRIC_USAGE_INPUT)
    assert used == root[n.INPUT_TOKENS]
    assert labels[n.TOKEN_MODALITY] == "unknown"

    spent = seen.points(n.METRIC_SPEND)
    seen.clear()
    again = email_loop.scripted("ben")
    email_loop.follow_up(again, store, "ben")

    assert again.calls == []
    assert seen.named(f"chat {MODEL}") == []
    replays = [span for span in seen.spans() if span.name.startswith("keel.replay")]
    assert len(replays) == 3
    for replay in replays:
        assert attributes(replay)[n.REPLAYED] is True
        assert not [key for key in attributes(replay) if key.startswith("gen_ai.")]
        assert n.COST not in attributes(replay)
    tools = [span for span in seen.spans() if span.name.startswith("execute_tool")]
    assert {attributes(tool)[n.TOOL_OUTCOME] for tool in tools} == {"replayed"}
    assert attributes(seen.one("invoke_agent"))[n.RUN_ID] == root[n.RUN_ID]
    assert seen.points(n.METRIC_SPEND) == spent
    assert len(email_loop.outbox()) == 1


@pytest.mark.usefixtures("outbox")
def test_a_refused_tool_is_a_refused_span_an_event_and_a_count(tmp_path: Path, seen: Seen) -> None:
    seen.instrument()

    with pytest.raises(PermissionDenied):
        email_loop.follow_up(email_loop.scripted("ben"), _store(tmp_path), "ben", "trial")

    send = seen.one("execute_tool send")
    assert attributes(send)[n.TOOL_OUTCOME] == "refused"
    assert send.status.status_code is StatusCode.UNSET
    [(name, said)] = events(send)
    assert name == n.EVENT_PERMISSION_REFUSED
    assert said[n.TOOL_SYSTEM] == "mail" and said[n.PERMISSION_ACCESS] == "write"
    assert attributes(seen.one("invoke_agent"))[n.RUN_STATUS] == "denied"
    assert seen.points(n.METRIC_PERMISSION_REFUSALS) == [
        ({n.TENANT: "trial", n.TOOL_SYSTEM: "mail"}, 1)
    ]
    assert email_loop.outbox() == []


def test_a_tool_whose_write_is_already_there_reads_already_done(tmp_path: Path, seen: Seen) -> None:
    seen.instrument()
    outbox = ["ref-1"]

    def send(to: str) -> str:
        outbox.append(to)
        return "sent"

    guarded = durable_tool(send, store=_store(tmp_path), run_id="r1", reconcile=lambda to: "sent")

    assert guarded("ana@example.test") == "sent"
    assert attributes(seen.one("execute_tool send"))[n.TOOL_OUTCOME] == "already_done"
    assert outbox == ["ref-1"]


# --- content ------------------------------------------------------------------------------


def _talk(store: str) -> None:
    """One wrapped turn and one tool call, with a provider key and a bearer token in them."""

    remember_key(SECRET)
    client = FakeMessages([ScriptedTurn(content=f"Done. I used {SECRET} to log in.")], model=MODEL)

    def lookup(contact: str, header: str) -> dict[str, str]:
        return {"name": contact, "echo": header}

    with wrap_messages(client, store=store, spend_cap=0.10, run_id="talk") as durable:
        durable.messages.create(
            model=MODEL,
            max_tokens=64,
            system="You write short emails.",
            messages=[{"role": "user", "content": f"Call the CRM with {SECRET} for ana."}],
        )
        durable_tool(lookup)("ana", header=f"Authorization: {BEARER}")


def test_no_prompt_reply_or_tool_argument_is_exported_by_default(
    tmp_path: Path, seen: Seen
) -> None:
    seen.instrument()

    _talk(_store(tmp_path))

    for span in seen.spans():
        assert not set(attributes(span)) & n.CONTENT_ATTRIBUTES, span.name
    exported = _everything(seen.spans())
    for private in ("short emails", "Call the CRM", "Done. I used", "ana", SECRET, BEARER):
        assert private not in exported


@pytest.mark.parametrize(
    "how",
    [
        pytest.param(True, id="attributes"),
        pytest.param("json", id="json"),
        pytest.param(None, id="the-conventions-variable"),
    ],
)
def test_captured_content_is_redacted_before_it_is_exported(
    tmp_path: Path, seen: Seen, how: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    if how is None:
        monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT", "span_only")
        seen.instrument()
    else:
        seen.instrument(capture_content=how)

    _talk(_store(tmp_path))

    chat = seen.one(f"chat {MODEL}")
    tool = seen.one("execute_tool lookup")

    def read(span: ReadableSpan, key: str) -> Any:
        value = attributes(span)[key]
        return json.loads(value) if how == "json" else json.loads(json.dumps(value))

    # ``system=`` goes to the SDK client as it is and is not part of the request Keel sees.
    assert n.SYSTEM_INSTRUCTIONS not in attributes(chat)
    [message] = read(chat, n.INPUT_MESSAGES)
    assert message["role"] == "user"
    assert message["parts"][0]["content"].startswith("Call the CRM with ")
    [reply] = read(chat, n.OUTPUT_MESSAGES)
    assert reply["role"] == "assistant"
    assert reply["parts"][0]["content"].startswith("Done. I used ")
    assert read(tool, n.TOOL_ARGUMENTS)["args"] == ["ana"]
    assert read(tool, n.TOOL_RESULT)["name"] == "ana"
    exported = _everything(seen.spans())
    assert SECRET not in exported
    assert "9f8e7d6c5b4a39281706f5e4d3c2b1a0" not in exported
    assert "[redacted]" in exported.lower()


def test_a_model_step_s_prompt_and_reply_are_captured_when_asked(
    tmp_path: Path, seen: Seen
) -> None:
    seen.instrument(capture_content=True)

    _note(_store(tmp_path))

    chat = attributes(seen.one("chat scripted"))
    said = json.loads(json.dumps(chat[n.INPUT_MESSAGES]))
    assert said == [{"role": "user", "parts": [{"type": "text", "content": "Write it."}]}]
    assert json.loads(json.dumps(chat[n.OUTPUT_MESSAGES]))[0]["parts"][0]["content"] == (
        "A short note."
    )


# --- an exporter that fails, or is slow ---------------------------------------------------


class _Exporter(SpanExporter):
    def __init__(self, *, raises: bool = False, until: threading.Event | None = None) -> None:
        self.raises, self.until = raises, until
        self.calls = self.exported = 0

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.calls += 1
        if self.raises:
            raise ConnectionError("the collector is down")
        if self.until is not None and not self.until.wait(20):
            self.until.set()  # one long wait is enough to show the caller waited
        self.exported += len(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


@contextmanager
def _instrumented(processor: Any = None) -> Iterator[TracerProvider]:
    provider = TracerProvider()
    if processor is not None:
        provider.add_span_processor(processor)
    meters = MeterProvider()
    keel.telemetry.instrument(provider, meters)
    try:
        yield provider
    finally:
        keel.telemetry.uninstrument()
        meters.shutdown()


def _record(store: str) -> dict[str, Any]:
    """What the run left behind: its status, its spend rows and its report's steps and events."""

    status = run_status(store, RUN)
    with SpendLedger(store) as ledger:
        rows = [
            (row.provider, row.model, row.cost_usd, row.status, row.step_key, row.late_billed)
            for row in ledger.rows(RUN)
        ]
    report = run_report(store, RUN)
    return {
        "status": (status.status, status.charged_usd, status.settled, status.reserved),
        "rows": rows,
        "steps": [(step["name"], step["status"]) for step in report["steps"]],
        "events": len(report["events"]),
        "spend": report["spend"],
    }


@pytest.mark.parametrize("broken", ["exporter", "tracer"])
def test_an_exporter_or_tracer_that_raises_changes_neither_the_run_nor_its_spend_nor_its_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    plain = str(tmp_path / "plain.sqlite")
    assert _whole_run(plain) == ["waiting", "done"]
    failing = _Exporter(raises=True)
    watched = str(tmp_path / "watched.sqlite")

    def tracer_fails(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the tracer is broken")

    with _instrumented(SimpleSpanProcessor(failing)) as provider:
        if broken == "tracer":
            tracer = keel.telemetry.hooks.installed().tracer  # type: ignore[union-attr]
            monkeypatch.setattr(tracer, "start_span", tracer_fails)
        assert _whole_run(watched) == ["waiting", "done"]
    provider.shutdown()

    if broken == "exporter":
        assert failing.calls >= 10
    assert _record(watched) == _record(plain)
    assert len(Systems.beside(watched).sent()) == 1


def test_a_slow_collector_does_not_slow_a_run(tmp_path: Path) -> None:
    answers = threading.Event()
    slow = _Exporter(until=answers)

    with _instrumented(BatchSpanProcessor(slow, schedule_delay_millis=50)) as provider:
        outcome = _whole_run(_store(tmp_path))
        # The collector answers nothing until the run is over: a run that waited for it for
        # even one span would have had that span exported by now.
        exported = slow.exported
        answers.set()

    assert outcome == ["waiting", "done"]
    assert exported == 0
    provider.force_flush(10_000)
    provider.shutdown()
    assert slow.exported >= 14


# --- the switch ---------------------------------------------------------------------------


@pytest.mark.usefixtures("outbox")
def test_spans_can_be_left_to_the_sdk_s_own_instrumentation(tmp_path: Path, seen: Seen) -> None:
    seen.instrument(spans=("run",))
    tracer = seen.tracer_provider.get_tracer("an-sdk")

    class Traced(FakeMessages):
        def create(self, **kwargs: Any) -> Any:
            with tracer.start_as_current_span("sdk chat"):
                return super().create(**kwargs)

    # Keel calls the model inside its hold, so the SDK's span is not current when Keel
    # settles. What Keel knows about the call goes on the span that is: the run's.
    client = Traced(list(email_loop.scripted("ben")._turns), model=MODEL)  # type: ignore[attr-defined]
    email_loop.follow_up(client, _store(tmp_path), "ben")

    names = {span.name for span in seen.spans()}
    assert not [name for name in names if name.startswith(("chat ", "execute_tool "))]
    assert "sdk chat" in names
    root = seen.one("invoke_agent")
    assert event_names(root).count(n.EVENT_SETTLED) == 4  # three turns and the paid search
    assert attributes(root)[n.COST] > 0
    # The model-call metrics are the SDK's to report. Keel's own still count.
    assert seen.points(n.METRIC_INFERENCE_DURATION) == []
    assert sum(_spend(seen)) == pytest.approx(attributes(root)[n.COST])


def test_instrument_refuses_an_argument_it_does_not_know_and_defaults_to_the_global_provider(
    tmp_path: Path, seen: Seen, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="spans"):
        seen.instrument(spans=("run", "everything"))
    with pytest.raises(ValueError, match="capture_content"):
        seen.instrument(capture_content="yes")
    assert not keel.telemetry.instrumented()

    monkeypatch.setattr(trace, "_TRACER_PROVIDER", seen.tracer_provider)
    keel.telemetry.instrument(meter_provider=seen.meter_provider)
    follow_up("ana", _store(tmp_path))
    assert seen.one(ROOT).instrumentation_scope.name == "keel"


# --- the conventions ----------------------------------------------------------------------

_SPAN_OF = {
    n.OP_CHAT: "gen_ai.client.inference",
    n.OP_AGENT: "gen_ai.invoke_agent.internal",
    n.OP_TOOL: "gen_ai.execute_tool",
}


def _expected_name(pattern: str, span: ReadableSpan) -> str:
    said = attributes(span)
    return re.sub(r"\{([a-z_.]+)\}", lambda found: str(said.get(found.group(1), "")), pattern)


@pytest.mark.usefixtures("outbox")
def test_every_span_and_metric_follows_the_documented_genai_conventions(
    tmp_path: Path, seen: Seen
) -> None:
    seen.instrument(capture_content=True)
    store = str(tmp_path / "steps.sqlite")
    _whole_run(store)
    loop = str(tmp_path / "loop.sqlite")
    email_loop.follow_up(email_loop.scripted("ben"), loop, "ben")
    email_loop.follow_up(email_loop.scripted("ben"), loop, "ben")

    kinds: set[str] = set()
    for span in seen.spans():
        said = attributes(span)
        written = {key for key in said if key.startswith("gen_ai.")}
        operation = said.get(n.OPERATION)
        if operation is None:
            # Not a GenAI span: a replay or an operator's action. No name of the conventions.
            assert span.name.startswith("keel."), span.name
            assert not written, span.name
            continue
        documented = _CONVENTIONS["spans"][_SPAN_OF[operation]]
        kinds.add(operation)
        assert span.kind.name == documented["kind"], span.name
        assert span.name in {_expected_name(p, span).strip() for p in documented["names"]}
        assert written <= set(documented["attributes"]), span.name
        required = {key for key, level in documented["attributes"].items() if level == "Required"}
        assert required <= written, span.name
        for key in said:
            assert key.startswith(("gen_ai.", "keel.")) or key == n.ERROR_TYPE, key
            assert not key.startswith("keel.") or key in n.KEEL_ATTRIBUTES, key
        for event in span.events:
            assert event.name in n.EVENTS or event.name.startswith(n.EVENT_OPERATOR), event.name
            assert set(event.attributes or {}) <= n.KEEL_ATTRIBUTES
    assert kinds == {n.OP_CHAT, n.OP_AGENT, n.OP_TOOL}

    data = seen.reader.get_metrics_data()
    assert data is not None
    found = {
        one.name: one
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for one in scope.metrics
    }
    assert n.CONVENTION_METRICS <= set(found)
    for name, metric in found.items():
        if not name.startswith("gen_ai."):
            assert name in n.KEEL_METRICS, name
            continue
        documented = _CONVENTIONS["metrics"][name]
        assert metric.unit == documented["unit"], name
        histogram = documented["instrument"] == "Histogram"
        assert type(metric.data).__name__ == ("Histogram" if histogram else "Sum"), name
        if documented["buckets"]:
            for point in metric.data.data_points:
                assert list(point.explicit_bounds) == documented["buckets"], name


def test_every_name_keel_may_write_is_documented_and_listed_in_the_guide() -> None:
    spans = _CONVENTIONS["spans"]
    assert n.CHAT_ATTRIBUTES <= set(spans["gen_ai.client.inference"]["attributes"])
    assert n.AGENT_ATTRIBUTES <= set(spans["gen_ai.invoke_agent.internal"]["attributes"])
    assert n.TOOL_ATTRIBUTES <= set(spans["gen_ai.execute_tool"]["attributes"])
    assert n.CONVENTION_METRICS <= set(_CONVENTIONS["metrics"])
    guide = _REPO / "website" / "content" / "docs" / "guides" / "telemetry.mdx"
    listed = guide.read_text(encoding="utf-8").split("## Every name Keel writes", 1)[1]
    for name in sorted(n.KEEL_ATTRIBUTES | n.EVENTS | n.KEEL_METRICS | n.TOOL_OUTCOMES):
        assert f"`{name}`" in listed, name


# --- OTLP on the wire ---------------------------------------------------------------------


class _Collector(BaseHTTPRequestHandler):
    """An OTLP/HTTP receiver that keeps what it is sent on its server's ``got``."""

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        encoding = self.headers.get("Content-Encoding", "")
        if encoding == "gzip":
            body = gzip.decompress(body)
        elif encoding == "deflate":
            body = zlib.decompress(body)
        server: Any = self.server
        server.got.append((self.path, self.headers.get("Content-Type", ""), body))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        return None


@pytest.fixture
def collector() -> Iterator[Any]:
    server: Any = ThreadingHTTPServer(("127.0.0.1", 0), _Collector)
    server.got, server.daemon_threads = [], True
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def _otlp_providers(monkeypatch: pytest.MonkeyPatch, **env: str) -> tuple[Any, Any]:
    """A tracer and a meter provider exporting over OTLP/HTTP, as an app would set them up."""

    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource

    for key in [key for key in os.environ if key.startswith("OTEL_")]:
        monkeypatch.delenv(key)
    for key, value in {**env, "NO_PROXY": "127.0.0.1,localhost"}.items():
        monkeypatch.setenv(key, value)
    resource = Resource.create({"service.name": "keel"})
    tracers = TracerProvider(resource=resource)
    tracers.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    meters = MeterProvider(
        resource=resource, metric_readers=[PeriodicExportingMetricReader(OTLPMetricExporter())]
    )
    return tracers, meters


def test_spans_and_metrics_reach_an_otlp_collector_as_protobuf(
    tmp_path: Path, collector: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
        ExportMetricsServiceRequest,
    )
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    tracers, meters = _otlp_providers(
        monkeypatch,
        OTEL_EXPORTER_OTLP_ENDPOINT=collector.url,
        OTEL_EXPORTER_OTLP_HEADERS="x-test-key=not-a-real-key",
    )
    keel.telemetry.instrument(tracers, meters, capture_content=True)
    try:
        follow_up("ana", _store(tmp_path))
    finally:
        keel.telemetry.uninstrument()
        tracers.shutdown()  # flushes what is queued
        meters.shutdown()

    traces = [body for path, _, body in collector.got if path == "/v1/traces"]
    metrics = [body for path, _, body in collector.got if path == "/v1/metrics"]
    assert traces and metrics
    assert {kind for _, kind, _ in collector.got} == {"application/x-protobuf"}
    spans = []
    for body in traces:
        request = ExportTraceServiceRequest.FromString(body)
        for resource in request.resource_spans:
            service = {pair.key: pair.value.string_value for pair in resource.resource.attributes}
            assert service["service.name"] == "keel"
            for scope in resource.scope_spans:
                assert scope.scope.name == "keel"
                spans.extend(scope.spans)
    assert sorted(span.name for span in spans) == [
        "chat scripted",
        "execute_tool company_news",
        "execute_tool log_draft",
        "execute_tool past_threads",
        "execute_tool read_contact",
        "invoke_agent follow_up",
    ]
    assert len({span.trace_id for span in spans}) == 1
    chat = next(span for span in spans if span.name == "chat scripted")
    said = {pair.key: pair.value for pair in chat.attributes}
    assert said[n.OPERATION].string_value == "chat"
    assert said[n.COST].double_value == 0.02
    # Captured content goes out as structured values, as the conventions ask.
    message = said[n.INPUT_MESSAGES].array_value.values[0].kvlist_value
    assert {pair.key for pair in message.values} == {"role", "parts"}
    names = {
        metric.name
        for body in metrics
        for resource in ExportMetricsServiceRequest.FromString(body).resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    assert {n.METRIC_SPEND, n.METRIC_INFERENCE_DURATION, n.METRIC_RUN_STARTS} <= names


def test_a_collector_that_is_not_there_does_not_fail_or_hold_up_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracers, meters = _otlp_providers(
        monkeypatch,
        OTEL_EXPORTER_OTLP_ENDPOINT="http://127.0.0.1:9",
        OTEL_EXPORTER_OTLP_TIMEOUT="1",
    )
    keel.telemetry.instrument(tracers, meters)
    try:
        assert _whole_run(_store(tmp_path)) == ["waiting", "done"]
    finally:
        keel.telemetry.uninstrument()


# --- the variable, and no extra -----------------------------------------------------------

_SCRIPT = """
import sys, tempfile
from pathlib import Path
from keel import Step, run

with tempfile.TemporaryDirectory() as scratch:
    result = run(
        name="note",
        goal="Write a note",
        steps=[Step("draft", prompt="Write it.")],
        model=lambda step: "A short note.",
        store=str(Path(scratch) / "keel.sqlite"),
        run_id="note-1",
    )
print("status", result.status)
print("loaded", "opentelemetry" in sys.modules)
"""

# What ``opentelemetry-instrument`` does before the app runs: set the global providers.
_GLOBAL_CONSOLE = """
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(provider)
"""

_BLOCKED = """
import sys

class _Block:
    def find_spec(self, name, path=None, target=None):
        if name == "opentelemetry" or name.startswith("opentelemetry."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, _Block())
"""

_INSTRUMENT = """
import keel.telemetry
from keel import MissingExtra
try:
    keel.telemetry.instrument()
except MissingExtra as error:
    print("missing", error)
"""


@pytest.mark.parametrize(
    ("script", "variable", "said", "unsaid"),
    [
        pytest.param(_SCRIPT, "", ["loaded False"], [], id="off-never-imports-opentelemetry"),
        pytest.param(
            _GLOBAL_CONSOLE + _SCRIPT,
            "1",
            ['"name": "invoke_agent note"', '"name": "chat scripted"', '"keel.run.id": "note-1"'],
            ["Write it."],
            id="one-variable-turns-it-on",
        ),
        pytest.param(
            _BLOCKED + _SCRIPT + _INSTRUMENT,
            "",
            ["loaded False", "missing keel.telemetry.instrument needs the otel extra"],
            [],
            id="no-extra-instrument-says-what-to-install",
        ),
        pytest.param(_BLOCKED + _SCRIPT, "1", [], [], id="no-extra-the-variable-only-warns"),
    ],
)
def test_keel_telemetry_from_the_environment(
    script: str, variable: str, said: list[str], unsaid: list[str]
) -> None:
    env = {key: value for key, value in os.environ.items() if not key.startswith("OTEL_")}
    env.pop("KEEL_TELEMETRY", None)
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO / "src"), str(_REPO)])
    if variable:
        env["KEEL_TELEMETRY"] = variable

    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=_REPO,
    )

    assert done.returncode == 0, done.stderr
    for line in ["status done", *said]:
        assert line in done.stdout
    for line in unsaid:
        assert line not in done.stdout


# --- keel serve, an SDK adapter, the example ----------------------------------------------


def test_a_run_started_through_keel_serve_is_traced(tmp_path: Path, seen: Seen) -> None:
    seen.instrument()
    service, base = _start(tmp_path)
    try:
        for _ in range(2):
            assert _post(base, {"task": "note", "run_id": "note-1", "input": {}})[0] == 200
    finally:
        service.stop()

    first, second = seen.named("invoke_agent note")
    assert attributes(first)[n.RUN_ID] == "note-1"
    assert attributes(first)[n.RUN_STATUS] == "done"
    assert attributes(second)[n.CONVERSATION] == "note-1"
    chats = [span for span in seen.spans() if attributes(span).get(n.OPERATION) == n.OP_CHAT]
    assert len(chats) == 1
    assert attributes(chats[0])[n.COST] > 0
    assert len([span for span in seen.spans() if span.name.startswith("keel.replay")]) == 1


def test_a_pydantic_ai_agent_under_keel_is_one_trace_per_start(tmp_path: Path, seen: Seen) -> None:
    pytest.importorskip("pydantic_ai")
    from examples.integrations import pydantic_ai_email as example

    seen.instrument()
    store = str(tmp_path / "keel.sqlite")

    def start() -> BaseException | None:
        world = example.World(tmp_path)
        model = example.tenant_model(
            example.scripted_model(world), store=store, run_id="email-1", lease_seconds=0.2
        )
        try:
            with model:
                asyncio.run(example.build_agent(model, world).run(example.PROMPT))
        except Exception as error:
            return error
        return None

    def of(operation: str, spans: list[ReadableSpan]) -> list[ReadableSpan]:
        return [s for s in spans if attributes(s).get(n.OPERATION) == operation]

    assert type(start()).__name__ == "RunSuspended"

    [root] = of(n.OP_AGENT, seen.spans())
    said = attributes(root)
    assert (said[n.RUN_STATUS], said[n.RUN_SURFACE]) == ("waiting", "wrap")
    assert said[n.TENANT] == example.TENANT
    under = [s for s in seen.spans() if s.parent and s.parent.span_id == root.context.span_id]
    assert len(of(n.OP_CHAT, under)) == 2
    # The three reads ran. The send was called and stopped at its approval: nothing sent.
    outcomes = {
        attributes(s)[n.TOOL_NAME]: attributes(s)[n.TOOL_OUTCOME] for s in of(n.OP_TOOL, under)
    }
    assert outcomes == {
        "company_news": n.RAN,
        "past_threads": n.RAN,
        "read_contact": n.RAN,
        "send": n.STOPPED,
    }
    assert n.EVENT_APPROVAL_ASKED in [event.name for s in seen.spans() for event in s.events]

    seen.clear()
    _approve(store, "email-1", example.APPROVAL)
    assert start() is None

    [again] = of(n.OP_AGENT, seen.spans())
    assert trace_ids(seen.spans()) == {again.context.trace_id}
    assert attributes(again)[n.CONVERSATION] == said[n.CONVERSATION]
    replays = [s for s in seen.spans() if s.name.startswith("keel.replay")]
    assert (len(replays), len(of(n.OP_CHAT, seen.spans()))) == (2, 2)
    approved = [
        dict(event.attributes or {})
        for s in seen.spans()
        for event in s.events
        if event.name == n.EVENT_APPROVAL_APPROVED
    ]
    # A call given an id is approved under {approval}.{tool}.{call id}, even when the
    # decision was sent with the bare approval name.
    assert approved == [
        {n.APPROVAL_STEP: f"{example.APPROVAL}.send.call_send", n.APPROVAL_BY: "sam"}
    ]
    # Every dollar the store charged is on exactly one span, and in the spend metric.
    assert sum(_spend(seen)) == pytest.approx(run_status(store, "email-1").charged_usd)


def test_the_example_prints_its_committed_output(capsys: pytest.CaptureFixture[str]) -> None:
    from examples import telemetry_otlp

    assert telemetry_otlp.main([]) == 0

    committed = (_REPO / "examples" / "telemetry_otlp.out").read_text(encoding="utf-8")
    assert capsys.readouterr().out == committed, (
        "examples/telemetry_otlp.out is stale. Run: "
        "python -m examples.telemetry_otlp > examples/telemetry_otlp.out"
    )
