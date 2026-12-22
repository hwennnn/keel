"""Turn telemetry on once, where the app starts. Needs the otel extra.

Keel writes to the process's global OpenTelemetry providers. With none set, as the
docs run it, the spans go nowhere and nothing is sent.
"""

# region start
from keel.telemetry import instrument, instrumented

instrument()  # spans go to the providers your OpenTelemetry setup made
print(f"reporting runs: {instrumented()}")
# endregion
