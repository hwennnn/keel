"""The email agent, exported through OpenTelemetry to the console.

    pip install -e ".[otel]"
    python -m examples.telemetry_otlp

Offline: a scripted model, mock systems and the SDK's console exporter. One line
turns the export on, ``instrument(...)``. To send the same spans to a collector or a
vendor, pass ``--otlp``: the SDK's OTLP exporter reads the standard variable:

    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 \\
        python -m examples.telemetry_otlp --otlp

What it prints is in ``examples/telemetry_otlp.out``. Each line is one span: its
trace, its name, then its attributes, then one indented line per event. The run
starts twice, before and after a person approves the email. Each start is a trace of
its own, and both carry the run id as ``gen_ai.conversation.id``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

from examples.email_agent import follow_up
from keel import approve, pending_approvals
from keel.telemetry import instrument, uninstrument


class _Lines:
    """Format a span as lines with no ids or clock times, for a stable output."""

    def __init__(self) -> None:
        self.traces: list[int] = []

    def __call__(self, span: ReadableSpan) -> str:
        trace_id = span.context.trace_id
        if trace_id not in self.traces:
            self.traces.append(trace_id)
        lines = [
            f"trace {self.traces.index(trace_id) + 1}  {span.name}  "
            f"{json.dumps(dict(span.attributes or {}), sort_keys=True)}"
        ]
        for event in span.events:
            said = {
                key: "<time>" if key.endswith(".deadline") else value
                for key, value in (event.attributes or {}).items()
            }
            lines.append(
                f"    event {event.name}  {json.dumps(said, sort_keys=True)}"
            )
        return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="The email agent, exported to the console."
    )
    parser.add_argument(
        "--otlp", action="store_true", help="export over OTLP, not to stdout"
    )
    args = parser.parse_args(argv)
    provider = TracerProvider()
    if args.otlp:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        # Reads OTEL_EXPORTER_OTLP_ENDPOINT and the other standard variables.
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    else:
        console = ConsoleSpanExporter(out=sys.stdout, formatter=_Lines())
        provider.add_span_processor(SimpleSpanProcessor(console))
    instrument(tracer_provider=provider)  # the one line
    try:
        with tempfile.TemporaryDirectory() as scratch:
            store = str(Path(scratch) / "email.sqlite")
            print("# first start: the run stops at the review")
            follow_up("ana", store)
            (asked,) = pending_approvals(store, "email-ana")
            approve(
                store, "email-ana", "review", by="sam", request=asked["request"]
            )
            print(
                "# sam approved. second start: "
                "finished steps replay, then the email is sent"
            )
            follow_up("ana", store)
    finally:
        uninstrument()
        provider.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
