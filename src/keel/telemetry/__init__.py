"""Send every run to the tracing and metrics stack you already have, through OpenTelemetry.

One call turns it on::

    import keel.telemetry

    keel.telemetry.instrument()

or set ``KEEL_TELEMETRY=1`` and change no code. Keel writes to the provider you pass or to the
process's global one, which your OpenTelemetry setup (or ``opentelemetry-instrument``) makes;
Keel builds no exporter of its own. Spans and metrics follow the OpenTelemetry
GenAI semantic conventions, with ``keel.*`` attributes for what only Keel knows: the spend
reserved and settled, a cap's refusal, a permission's refusal, an approval, a replay.
Any backend that takes OTLP reads them. It needs the ``otel`` extra::

    pip install "keel-runtime[otel]"

Importing this module, or ``keel``, loads no OpenTelemetry package. While telemetry is off
the runtime's reports go nowhere, at the cost of one check each.
"""

from __future__ import annotations

import os
from collections.abc import Collection
from typing import Any

from keel.errors import MissingExtra
from keel.telemetry import hooks

__all__ = ["instrument", "instrumented", "uninstrument"]


def instrument(
    tracer_provider: Any = None,
    meter_provider: Any = None,
    capture_content: bool | str | None = None,
    *,
    spans: Collection[str] = ("run", "model", "tool"),
    store: str | os.PathLike[str] | None = None,
) -> None:
    """Report every run in this process as OpenTelemetry spans and metrics.

    With no arguments Keel writes to the process's global tracer and meter providers, so its
    spans nest under the span that is current when a run starts. When no global provider is
    set yet, Keel's spans go to the one the process sets later, and nowhere before that. Keel
    builds no exporter and never sets the global provider. Calling this again replaces the
    earlier setup.

    Args:
        tracer_provider: The provider to make spans with, instead of the global one.
        meter_provider: The provider to make metrics with, instead of the global one.
        capture_content: ``True`` writes prompts, replies, tool arguments and tool results
            on the spans, after Keel's redaction. ``"json"`` writes them as JSON text, for
            a backend that does not read structured attributes. The default, ``None``,
            writes none unless ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`` is
            ``SPAN_ONLY`` or ``SPAN_AND_EVENT``.
        spans: The spans Keel makes itself. Leave ``"model"`` or ``"tool"`` out when your
            agent SDK's own instrumentation already makes that span: Keel then writes its
            ``keel.*`` attributes and events on the SDK's span, and no second one.
        store: A store whose runs the gauges count (runs by status, approvals waiting).
            Left out, they count the stores this process ran in.

    Raises:
        MissingExtra: the ``otel`` extra is not installed.
        ValueError: an argument is not one of the values above.
    """

    try:
        from keel.telemetry import _setup
    except ModuleNotFoundError as err:
        if (err.name or "").split(".")[0] != "opentelemetry":
            raise
        raise MissingExtra("otel", "keel.telemetry.instrument") from None
    _setup.install(
        tracer_provider,
        meter_provider,
        capture_content,
        spans=spans,
        store=store,
    )


def uninstrument() -> None:
    """Stop reporting. The providers are yours, and are left open."""

    hooks.install(None)


def instrumented() -> bool:
    """True while runs in this process are being reported."""

    return hooks.installed() is not None
