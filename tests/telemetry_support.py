"""What the telemetry tests share: in-memory exporters, and ways to read what they hold."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import keel.telemetry


@dataclass
class Seen:
    """One test's providers and what they collected."""

    tracer_provider: TracerProvider
    meter_provider: MeterProvider
    exporter: InMemorySpanExporter
    reader: InMemoryMetricReader

    def instrument(self, **options: Any) -> None:
        keel.telemetry.instrument(self.tracer_provider, self.meter_provider, **options)

    def spans(self) -> list[ReadableSpan]:
        return list(self.exporter.get_finished_spans())

    def clear(self) -> None:
        self.exporter.clear()

    def named(self, name: str) -> list[ReadableSpan]:
        return [span for span in self.spans() if span.name == name]

    def one(self, name: str) -> ReadableSpan:
        found = self.named(name)
        assert len(found) == 1, f"{name}: {[span.name for span in self.spans()]}"
        return found[0]

    def tree(self) -> list[str]:
        """Each span as ``parent > name``, in the order the spans ended."""

        names = {span.context.span_id: span.name for span in self.spans()}
        lines = []
        for span in self.spans():
            parent = names.get(span.parent.span_id, "?") if span.parent else "-"
            lines.append(f"{parent} > {span.name}")
        return lines

    def points(self, metric: str) -> list[tuple[dict[str, Any], Any]]:
        """Each point of ``metric`` as ``(attributes, value)``, a histogram's ``(count, sum)``."""

        data = self.reader.get_metrics_data()
        found: list[tuple[dict[str, Any], Any]] = []
        if data is None:
            return found
        for resource in data.resource_metrics:
            for scope in resource.scope_metrics:
                for one in scope.metrics:
                    if one.name != metric:
                        continue
                    for point in one.data.data_points:
                        value = point.value if hasattr(point, "value") else (point.count, point.sum)
                        found.append((dict(point.attributes), value))
        return found


def provide() -> Iterator[Seen]:
    """A fixture's body: providers that keep everything in memory, turned off afterwards."""

    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    try:
        yield Seen(tracer_provider, meter_provider, exporter, reader)
    finally:
        keel.telemetry.uninstrument()
        tracer_provider.shutdown()
        meter_provider.shutdown()


def events(span: ReadableSpan) -> list[tuple[str, dict[str, Any]]]:
    return [(event.name, dict(event.attributes or {})) for event in span.events]


def event_names(span: ReadableSpan) -> list[str]:
    return [event.name for event in span.events]


def attributes(span: ReadableSpan) -> Mapping[str, Any]:
    return span.attributes or {}


def trace_ids(spans: list[ReadableSpan]) -> set[int]:
    return {span.context.trace_id for span in spans}
