"""Every span, attribute, event and metric name Keel emits, in one place.

The ``gen_ai.*`` names are the OpenTelemetry GenAI semantic conventions, release v0.1.0 of
``open-telemetry/semantic-conventions-genai`` (the first release after the conventions left
the main repository). The telemetry guide on the docs site lists them. The ``keel.*``
names are Keel's own, for what the conventions have no word for. This module imports
nothing, so the docs and the conformance test read the same names the exporter writes.
"""

from __future__ import annotations

# The instrumentation scope every Keel span and metric is recorded under.
SCOPE = "keel"

# gen_ai.operation.name values Keel uses.
OP_AGENT = "invoke_agent"
OP_CHAT = "chat"
OP_TOOL = "execute_tool"

# Span names. A convention span is "{operation} {subject}".
SPAN_REPLAY = "keel.replay"

# Convention attributes, by the span that carries them.
OPERATION = "gen_ai.operation.name"
PROVIDER = "gen_ai.provider.name"
AGENT_NAME = "gen_ai.agent.name"
AGENT_ROOT = "gen_ai.agent.invocation.root"
CONVERSATION = "gen_ai.conversation.id"
REQUEST_MODEL = "gen_ai.request.model"
REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
RESPONSE_MODEL = "gen_ai.response.model"
RESPONSE_ID = "gen_ai.response.id"
FINISH_REASONS = "gen_ai.response.finish_reasons"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
TOOL_NAME = "gen_ai.tool.name"
TOOL_TYPE = "gen_ai.tool.type"
TOOL_CALL_ID = "gen_ai.tool.call.id"
ERROR_TYPE = "error.type"
# Content, written only when content capture is on.
INPUT_MESSAGES = "gen_ai.input.messages"
OUTPUT_MESSAGES = "gen_ai.output.messages"
SYSTEM_INSTRUCTIONS = "gen_ai.system_instructions"
TOOL_ARGUMENTS = "gen_ai.tool.call.arguments"
TOOL_RESULT = "gen_ai.tool.call.result"

AGENT_ATTRIBUTES = frozenset(
    {
        OPERATION,
        AGENT_NAME,
        AGENT_ROOT,
        CONVERSATION,
        INPUT_TOKENS,
        OUTPUT_TOKENS,
        ERROR_TYPE,
    }
)
CHAT_ATTRIBUTES = frozenset(
    {
        OPERATION,
        PROVIDER,
        CONVERSATION,
        REQUEST_MODEL,
        REQUEST_MAX_TOKENS,
        RESPONSE_MODEL,
        RESPONSE_ID,
        FINISH_REASONS,
        INPUT_TOKENS,
        OUTPUT_TOKENS,
        ERROR_TYPE,
        INPUT_MESSAGES,
        OUTPUT_MESSAGES,
        SYSTEM_INSTRUCTIONS,
    }
)
TOOL_ATTRIBUTES = frozenset(
    {
        OPERATION,
        TOOL_NAME,
        TOOL_TYPE,
        TOOL_CALL_ID,
        CONVERSATION,
        ERROR_TYPE,
        TOOL_ARGUMENTS,
        TOOL_RESULT,
    }
)
REQUIRED = {
    OP_AGENT: frozenset({OPERATION}),
    OP_CHAT: frozenset({OPERATION, PROVIDER}),
    OP_TOOL: frozenset({OPERATION, TOOL_NAME}),
}
CONTENT_ATTRIBUTES = frozenset(
    {INPUT_MESSAGES, OUTPUT_MESSAGES, SYSTEM_INSTRUCTIONS, TOOL_ARGUMENTS, TOOL_RESULT}
)

# Keel's own attributes.
RUN_ID = "keel.run.id"
TASK = "keel.task"
TENANT = "keel.tenant"
RUN_STATUS = "keel.run.status"
RUN_SURFACE = "keel.run.surface"
STEP = "keel.step"
ATTEMPT = "keel.attempt"
REPLAYED = "keel.replayed"
REPLAY_OF = "keel.replay.of"
MODEL = "keel.model"
COST = "keel.cost.usd"
TOOL_SYSTEM = "keel.tool.system"
TOOL_ACCESS = "keel.tool.access"
TOOL_OUTCOME = "keel.tool.outcome"
SPEND_USD = "keel.spend.usd"
SPEND_ROW = "keel.spend.row"
SPEND_LATE = "keel.spend.late"
CAP_NAME = "keel.cap.name"
CAP_HOLDER = "keel.cap.holder"
LIMIT_NAME = "keel.limit.name"
LIMIT_VALUE = "keel.limit.value"
LIMIT_COUNT = "keel.limit.count"
PERMISSION_ACCESS = "keel.permission.access"
PERMISSION_REASON = "keel.permission.reason"
APPROVAL_STEP = "keel.approval.step"
APPROVAL_BY = "keel.approval.by"
APPROVAL_DEADLINE = "keel.approval.deadline"
OPERATOR_ACTION = "keel.operator.action"
OPERATOR_BY = "keel.operator.by"
STORE = "keel.store"


# keel.tool.outcome values.
RAN = "ran"
ALREADY_DONE = "already_done"
TOOL_REPLAYED = "replayed"
REFUSED = "refused"
FAILED = "failed"
# The run was parked, cancelled or taken over while the tool was being called.
STOPPED = "stopped"
TOOL_OUTCOMES = frozenset({RAN, ALREADY_DONE, TOOL_REPLAYED, REFUSED, FAILED, STOPPED})

# Span events.
EVENT_RESERVED = "keel.spend.reserved"
EVENT_SETTLED = "keel.spend.settled"
EVENT_CAP_REFUSED = "keel.cap.refused"
EVENT_LIMIT_REFUSED = "keel.limit.refused"
EVENT_PERMISSION_REFUSED = "keel.permission.refused"
EVENT_APPROVAL_ASKED = "keel.approval.asked"
EVENT_APPROVAL_APPROVED = "keel.approval.approved"
EVENT_APPROVAL_DENIED = "keel.approval.denied"
EVENT_CHECK_FAILED = "keel.check.failed"
# keel.operator.pause, .resume, .cancel and .retry.
EVENT_OPERATOR = "keel.operator."

# Convention metrics, release v0.1.0.
METRIC_INFERENCE_DURATION = "gen_ai.client.inference.duration"
METRIC_OPERATION_INPUT = "gen_ai.client.inference.operation.input_tokens"
METRIC_OPERATION_OUTPUT = "gen_ai.client.inference.operation.output_tokens"
METRIC_USAGE_INPUT = "gen_ai.client.inference.usage.input_tokens"
METRIC_USAGE_OUTPUT = "gen_ai.client.inference.usage.output_tokens"
METRIC_AGENT_DURATION = "gen_ai.invoke_agent.duration"
METRIC_TOOL_DURATION = "gen_ai.execute_tool.duration"
TOKEN_MODALITY = "gen_ai.token.modality"

# Keel's own metrics.
METRIC_SPEND = "keel.spend"
METRIC_CAP_REFUSALS = "keel.cap.refusals"
METRIC_LIMIT_REFUSALS = "keel.limit.refusals"
METRIC_PERMISSION_REFUSALS = "keel.permission.refusals"
METRIC_RUN_STARTS = "keel.run.starts"
METRIC_RUNS = "keel.runs"
METRIC_APPROVALS_WAITING = "keel.approvals.waiting"
METRIC_APPROVALS_AGE = "keel.approvals.oldest_age"

# The sets the exporter and its tests read, taken from the names above so each is written once.
_NAMES = {
    key: value for key, value in globals().items() if key.isupper() and isinstance(value, str)
}
_METRICS = {value for key, value in _NAMES.items() if key.startswith("METRIC_")}
KEEL_ATTRIBUTES = frozenset(
    value
    for key, value in _NAMES.items()
    if value.startswith("keel.") and not key.startswith(("SPAN_", "EVENT_", "METRIC_"))
)
EVENTS = frozenset(
    {
        *(value for key, value in _NAMES.items() if key.startswith("EVENT_")),
        *(EVENT_OPERATOR + action for action in ("pause", "resume", "cancel", "retry")),
    }
    - {EVENT_OPERATOR}
)
CONVENTION_METRICS = frozenset(name for name in _METRICS if name.startswith("gen_ai."))
KEEL_METRICS = frozenset(name for name in _METRICS if name.startswith("keel."))

# Buckets the conventions advise: tokens per call, a model or tool call, an agent invocation.
TOKEN_BUCKETS = tuple(float(4**n) for n in range(14))
CALL_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
AGENT_BUCKETS = (
    *(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0),
    *(3600.0, 7200.0, 21600.0, 43200.0, 86400.0),
)
