"""Choose the tracer and meter ``instrument`` writes to.

The provider passed in, else the process's global provider. When no global provider is set
yet, that is the API's proxy, which writes nothing until the process sets one (as
``opentelemetry-instrument`` or your own setup does) and then writes to it. Keel never builds
an exporter and never sets the global provider.
"""

from __future__ import annotations

import os
from collections.abc import Collection
from typing import Any

from opentelemetry import metrics, trace

from keel.telemetry import _otel, hooks
from keel.telemetry import names as n
from keel.telemetry._gauges import StoreGauges

_CONTENT_ENV = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT"


def install(
    tracer_provider: Any,
    meter_provider: Any,
    capture_content: bool | str | None,
    *,
    spans: Collection[str],
    store: str | os.PathLike[str] | None,
) -> None:
    unknown = sorted(set(spans) - set(_otel.SPAN_KINDS))
    if unknown:
        raise ValueError(f"spans may hold {', '.join(_otel.SPAN_KINDS)}, not {unknown[0]!r}")
    capture = _capture(capture_content)
    version = _version()
    tracer = (tracer_provider or trace.get_tracer_provider()).get_tracer(n.SCOPE, version)
    meter = (meter_provider or metrics.get_meter_provider()).get_meter(n.SCOPE, version)
    gauges = StoreGauges(meter, [] if store is None else [os.fspath(store)])
    hooks.install(
        _otel.Exporter(
            tracer,
            meter,
            capture=capture,
            spans=spans,
            on_store=None if store is not None else gauges.add,
        )
    )


def _capture(asked: bool | str | None) -> str | None:
    """None for no content, ``attributes`` for structured values, ``json`` for JSON text."""

    if asked is None:
        # The variable the conventions name. Keel writes content on spans only.
        said = os.environ.get(_CONTENT_ENV, "").strip().upper()
        asked = said in {"SPAN_ONLY", "SPAN_AND_EVENT"}
    if asked is False:
        return None
    if asked is True:
        return "attributes"
    if asked == "json":
        return "json"
    raise ValueError(f"capture_content must be True, False or 'json', not {asked!r}")


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("keel-runtime")
    except Exception:
        return ""
