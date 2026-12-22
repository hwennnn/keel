"""Guardrails for AI agents: spend caps, approvals, loop limits, and a record of every step.

What is in this tree, from the values a caller touches down to the database:

- ``api`` and ``errors`` are the values a task is built from and returns, and
  every exception a caller is expected to catch.
- ``runtime`` runs a task durably: the step loop, model and tool steps, waits,
  and the cancel, drain and done marks.
- ``spend`` is money: the ledger, the caps it checks, and what a call costs.
- ``llm`` holds the model clients: the scripted fake and the provider clients.
- ``wrappers`` makes a client or an agent loop the caller already has durable
  (``wrap``, the middleware layers, the Anthropic and OpenAI loops).
- ``store`` is the database: connection, catalog, idempotency, the audit log,
  traces, Postgres, and migrations.
- ``ops`` acts on stored runs: approvals, retry and cancel, the run report,
  labels and replay, and the ``keel runs`` command.
- ``serve`` is the HTTP service (``keel serve``) and its run page.
- ``temporal`` runs a task as a Temporal workflow. It needs the ``temporal``
  extra.
- ``cli`` is the ``keel`` command.

The names in ``__all__`` are ``run``, ``App`` and the values a task is built
from, ``Policy``, the wrap helpers, ``provider_client`` (the live model the
environment names), the operator actions, labels and replay, and the exceptions
most callers catch. Each of those is a ``KeelError``; the rest are imported from the
module that raises them. The middleware
layers (``cap``, ``retry``, ``checkpoint``, ``trace``) are in
``keel.wrappers.middleware``.
"""

from typing import TYPE_CHECKING

from keel.api import RunResult, RunStatus, SpendTotal, Step, StepInput, Tool, Waiting
from keel.errors import (
    ApprovalDenied,
    ApprovalRefused,
    BlockClosed,
    BudgetExceeded,
    CancelRefused,
    CheckFailed,
    CheckVerdictError,
    CredentialInError,
    Fenced,
    ForkedStore,
    HoldLost,
    InputMismatch,
    KeelError,
    LeaseHeld,
    LoopLimit,
    MissingExtra,
    NetworkDisabled,
    NotSent,
    PauseRefused,
    PermissionDenied,
    PolicyError,
    ReplayedError,
    ReplayMissing,
    RetryRefused,
    RunCancelled,
    RunSuspended,
    SignalConflict,
    StaleApproval,
    StepMismatch,
    TaskChanged,
    ToolResultError,
    UnknownRun,
    UnknownStep,
    UnknownStore,
    WaitTimedOut,
    WrapError,
)
from keel.llm.fake import FakeLLM, FakeMessages, FakeOpenAI, ScriptedTurn
from keel.llm.types import ToolCall
from keel.ops.actions import cancel_run, retry_from
from keel.ops.approval import (
    PendingApproval,
    approve,
    deny,
    pending_approvals,
    wait_for_approval,
    wait_for_approval_async,
)
from keel.ops.learning import (
    Recording,
    ReplayResult,
    label,
    labels,
    list_runs,
    recording,
    replay,
)
from keel.ops.pause import pause_run, resume_run
from keel.ops.report import render_report, run_report
from keel.ops.tick import Ticked, start_run, tick
from keel.policy import Policy
from keel.runtime.credentials import current_credential
from keel.runtime.run import App, async_run, run
from keel.runtime.status import run_status
from keel.runtime.tool_step import (
    Retry,
    ToolCost,
    current_attempt,
    current_step_key,
    durable_tool,
    note_tool_cost,
)
from keel.runtime.waits import due_waits, signal, wait_for, wait_for_async
from keel.spend.caps import Cap
from keel.wrappers.messages import wrap_async_messages, wrap_messages
from keel.wrappers.middleware import wrap, wrap_model
from keel.wrappers.openai_loop import wrap_async_openai, wrap_openai

if TYPE_CHECKING:
    # At run time ``__getattr__`` below imports it on first use.
    from keel.llm.factory import provider_client

__all__ = [
    # Types
    "App",
    "Cap",
    "FakeLLM",
    "FakeMessages",
    "FakeOpenAI",
    "Policy",
    "PendingApproval",
    "Recording",
    "ReplayResult",
    "Retry",
    "RunResult",
    "RunStatus",
    "ScriptedTurn",
    "SpendTotal",
    "Step",
    "StepInput",
    "Ticked",
    "Tool",
    "ToolCall",
    "ToolCost",
    "Waiting",
    # Exceptions
    "ApprovalDenied",
    "ApprovalRefused",
    "BlockClosed",
    "BudgetExceeded",
    "CancelRefused",
    "PauseRefused",
    "CheckFailed",
    "CheckVerdictError",
    "CredentialInError",
    "Fenced",
    "ForkedStore",
    "HoldLost",
    "InputMismatch",
    "KeelError",
    "LeaseHeld",
    "LoopLimit",
    "MissingExtra",
    "NetworkDisabled",
    "NotSent",
    "PermissionDenied",
    "PolicyError",
    "ReplayedError",
    "ReplayMissing",
    "RetryRefused",
    "RunCancelled",
    "RunSuspended",
    "SignalConflict",
    "StaleApproval",
    "StepMismatch",
    "TaskChanged",
    "ToolResultError",
    "UnknownRun",
    "UnknownStep",
    "UnknownStore",
    "WaitTimedOut",
    "WrapError",
    # Functions
    "approve",
    "async_run",
    "cancel_run",
    "pause_run",
    "resume_run",
    "current_attempt",
    "current_credential",
    "current_step_key",
    "deny",
    "due_waits",
    "durable_tool",
    "label",
    "labels",
    "list_runs",
    "note_tool_cost",
    "pending_approvals",
    "provider_client",
    "recording",
    "render_report",
    "replay",
    "retry_from",
    "run",
    "run_report",
    "run_status",
    "signal",
    "start_run",
    "tick",
    "wait_for",
    "wait_for_approval",
    "wait_for_approval_async",
    "wait_for_async",
    "wrap",
    "wrap_async_messages",
    "wrap_async_openai",
    "wrap_messages",
    "wrap_model",
    "wrap_openai",
]

__version__ = "0.1.1"


def __getattr__(name: str) -> object:
    # Imported on first use, so importing ``keel`` loads neither ``keel.llm.factory`` nor
    # ``keel.llm.provider``.
    if name == "provider_client":
        from keel.llm.factory import provider_client

        return provider_client
    raise AttributeError(f"module 'keel' has no attribute {name!r}")
