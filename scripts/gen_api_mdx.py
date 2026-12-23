"""Write the website's Python API pages from the package's exports and docstrings.

The index, ``reference/python-api.mdx``, is one table of every public name. Each name's
import line, signature and docstring are on its area's page under ``reference/api/``,
which ``GROUPS`` lists. Run ``python -m scripts.gen_api_mdx`` from the repo root after a
change to an export, a signature, or a docstring. It exits 1, writing nothing, when a public
name is on no page. ``tests/docs/test_docs.py`` fails when a committed page differs from what
``render_pages()`` returns, or when a public name has no docstring.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, ForwardRef, is_typeddict

import keel

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "website" / "content" / "docs" / "reference" / "python-api.mdx"
# One page per area of the API, under the index. ``main`` deletes a page no group writes.
API_DIR = OUTPUT.parent / "api"
INDEX_ROUTE = "/docs/reference/python-api"
API_ROUTE = "/docs/reference/api"

# Modules whose public names are documented next to the root exports, and those names. A
# name is public only when it is listed here: a class or function added to one of these
# modules stays off the page, and out of the compatibility promise, until someone lists it.
# ``keel.temporal`` needs the temporal extra, which the dev install has.
MODULES: dict[str, tuple[str, ...]] = {
    "ops.actions": ("Cancel", "RetryMark"),
    "ops.approval": ("DecisionRecord",),
    "ops.learning": ("Label", "RecordedLLM", "RunRow"),
    "ops.prune": ("PruneResult", "prune_runs"),
    "ops.report": (
        "ReportCheck",
        "ReportEvent",
        "ReportFailed",
        "ReportSpend",
        "ReportStep",
        "ReportTotal",
        "RunReport",
    ),
    "wrappers.middleware": (
        "CapLayer",
        "CheckpointLayer",
        "RetryLayer",
        "TraceLayer",
        "WrappedModel",
        "cap",
        "checkpoint",
        "retry",
        "trace",
    ),
    "temporal": (
        "Activities",
        "Decision",
        "Delivery",
        "RunOutcome",
        "RunRequest",
        "RunWorkflow",
        "WaitSignal",
        "build_worker",
        "start_task",
        "workflow_runner",
    ),
    "telemetry": ("instrument", "instrumented", "uninstrument"),
    "testing": ("FakeClock", "fake_clock"),
}

# The adapters for agent SDKs. They are public. Importing one needs its SDK, an optional
# extra the dev install does not have, so their page is read from the source with ``ast``,
# not imported. ``tests/loop/test_integrations.py`` holds each module's
# ``__all__`` to this list.
INTEGRATIONS: dict[str, tuple[str, ...]] = {
    "integrations.pydantic_ai": ("KeelModel", "guarded_model", "guarded_tool"),
    "integrations.langgraph": ("KeelModel", "KeelTool", "guarded_model", "guarded_tool"),
    "integrations.openai_agents": ("KeelModel", "guarded_model", "guarded_tool", "run_agent"),
}
INTEGRATIONS_GUIDE = "/docs/guides/integrations"

# Single names documented from a module that is not in ``MODULES``. A root export is not
# listed here: it is documented once, under its root name.
EXTRA = (
    "api.ReplyText",
    "llm.adapters.ProviderCompletion",
    "llm.adapters.Usage",
    "llm.adapters.anthropic_completion",
    "llm.adapters.openai_completion",
    "llm.factory.live_complete",
    "llm.retry.CallError",
    "llm.types.Completion",
    "llm.types.CompletionRequest",
    "llm.types.Message",
    "llm.types.ToolSpec",
    "runtime.drain.install_term_stop",
    "runtime.drain.stop_requested",
    "runtime.tasks.Call",
    "spend.ledger.SpendLedger",
    "spend.ledger.SpendRow",
    "spend.pricing.cost_usd",
    "store.db.Store",
    "store.grants.grants_sql",
    "store.traces.TraceLog",
    "wrappers.messages.AsyncDurableMessages",
    "wrappers.messages.DurableMessages",
    "wrappers.openai_loop.DurableOpenAI",
)

# Importable so other keel modules, tests and type checkers can use them, but not for
# callers: each is plumbing that ``run()``, an operator call or a provider client uses. They
# are not listed above, and can change in any release. ``public_names`` refuses a name
# that is both here and on the page.
INTERNAL = frozenset(
    {
        "api.Conn",
        "api.with_retry_clock",
        "ops.actions.append_action",
        "ops.actions.consume_retry",
        "ops.actions.open_existing",
        "ops.actions.record_action",
        "ops.actions.send_back",
        "ops.approval.Decision",
        "ops.approval.is_decision",
        "ops.approval.record_decision",
        "ops.prune.parse_duration",
        "spend.ledger.BILLED_TAIL",
        "wrappers.middleware.Required",
    }
)

# The methods of a class that are for callers. The page shows these and says the rest are
# internal. A class not listed here shows its constructor only.
METHODS: dict[str, tuple[str, ...]] = {
    "spend.ledger.SpendLedger": ("total", "rows", "close"),
    "store.db.Store": ("close",),
    "store.traces.TraceLog": ("spans", "render"),
}
METHODS_NOTE = (
    "Only the methods shown are public. Every other method and attribute is internal and "
    "can change in any release."
)

# Type names the signatures use that are not documented above, and what each one means. An
# alias has no docstring, so its meaning is written here; a class shows its own.
TYPE_NAMES: tuple[tuple[str, str], ...] = (
    (
        "api.JSON",
        "A JSON value you pass in: `None`, a bool, a number, text, or a sequence or mapping "
        "of those.",
    ),
    (
        "api.Stored",
        "A stored JSON object read back, such as a step's checkpoint. You wrote the values, "
        "so they are `Any` and reading one needs no cast.",
    ),
    ("api.RunState", "The status words `run()` returns."),
    (
        "api.OperatorState",
        "The status words the store reports: the `RunState` words, plus `queued` and `running`.",
    ),
    ("api.ReplyFn", "A model step as a function: it gets the `StepInput` and returns the reply."),
    (
        "api.ToolFn",
        "A tool function. It takes the step's `args`, plus `prior` and `input` when it names "
        "them, and returns a value JSON can store.",
    ),
    ("llm.types.ModelClient", ""),
    ("llm.types.Model", "What `wrap` takes: a client with `complete`, or a function."),
    ("llm.types.Next", "The rest of the chain, as a middleware layer calls it."),
    ("llm.types.Middleware", "One layer: it gets the request and the rest of the chain."),
    ("llm.retry.RetryPolicy", ""),
    ("wrappers.messages.MessagesClient", ""),
    (
        "runtime.run.ToolAllow",
        "System ids: a set, list or tuple of them, or one comma-separated string.",
    ),
    (
        "runtime.credentials.CredentialResolver",
        "`credentials(tenant_id, system)`: returns the secret a tool step may use for that system.",
    ),
    ("llm.types.LLMClient", ""),
    (
        "runtime.tasks.TaskFn",
        "A task `keel serve` can run: a function that takes the request's `Call` and returns "
        "the `RunResult`.",
    ),
    ("api.Clock", ""),
    (
        "api.CostEstimate",
        "A tool's cost in USD, or a function of its `(args, kwargs)` that returns it.",
    ),
    ("api.Encode", "Turns a tool's result into a value JSON can store."),
    ("api.Decode", "Turns the stored value back into the tool's result."),
)
TYPES_TITLE = "Type names"

# Values a caller imports by name, and what each one is.
CONSTANTS: tuple[tuple[str, str], ...] = (
    ("spend.pricing.HAIKU", "The model id `wrap_messages` prices a turn with by default."),
    (
        "llm.openai_models.GPT6_LUNA",
        "The OpenAI model Keel uses when you name none.",
    ),
    (
        "spend.pricing.GPT5_MINI",
        "The default OpenAI model until 0.2.0. OpenAI shut it down on 2026-12-11: use `GPT6_LUNA`.",
    ),
    ("temporal.TASK_QUEUE", "The Temporal task queue a worker polls unless you name another."),
)
CONSTANTS_TITLE = "Constants"

# The pages, in the order the site lists them. Each is ``(slug, title, opening, names,
# next)``. ``opening`` is the page's first sentence: what the reader can do with it.
# ``names`` are spelled as ``public_names`` keys them: a root export is its bare name, a
# module name is ``module.name``. Every public name must be on exactly one page:
# ``render_pages`` raises when one is on none, so a new export cannot land on the site
# unplaced. ``next`` is one or two ``(link, line)`` pairs the page ends with, after the
# link back to the index.
Group = tuple[str, str, str, tuple[str, ...], tuple[tuple[str, str], ...]]
GROUPS: tuple[Group, ...] = (
    (
        "wrap",
        "Wrapped clients",
        "Use this page to look up how to wrap an Anthropic or OpenAI client, sync or async, "
        "so each model turn in your own loop is capped and stored.",
        (
            "LoopLimit",
            "wrap_async_messages",
            "wrap_async_openai",
            "wrap_messages",
            "wrap_openai",
            "wrappers.messages.AsyncDurableMessages",
            "wrappers.messages.DurableMessages",
            "wrappers.openai_loop.DurableOpenAI",
        ),
        (("/docs/guides/from-a-plain-loop", "the email loop, one guardrail at a time."),),
    ),
    (
        "tools",
        "Durable tools",
        "Use this page to look up how to wrap a tool function so each call is checked, stored "
        "and charged once, and what a tool can read about its own call.",
        (
            "BlockClosed",
            "Retry",
            "ToolCost",
            "current_attempt",
            "current_credential",
            "current_step_key",
            "durable_tool",
            "note_tool_cost",
        ),
        (("/docs/add-keel/retries", "how `reconcile` keeps a write from happening twice."),),
    ),
    (
        "approvals",
        "Approvals",
        "Use this page to look up how to list the approval requests a run waits on and approve "
        "or deny one by its request id.",
        (
            "ApprovalDenied",
            "ApprovalRefused",
            "ApprovedForOtherArguments",
            "PendingApproval",
            "StaleApproval",
            "approve",
            "deny",
            "ops.approval.DecisionRecord",
            "pending_approvals",
            "wait_for_approval",
            "wait_for_approval_async",
        ),
        (("/docs/add-keel/approval", "an approval in a tool loop, from request to decision."),),
    ),
    (
        "waits",
        "Waits and signals",
        "Use this page to look up how to make a run wait for a signal or a time, and how to "
        "send the signal that wakes it.",
        (
            "SignalConflict",
            "WaitTimedOut",
            "due_waits",
            "signal",
            "wait_for",
            "wait_for_async",
        ),
        (("/docs/reference/step-and-run", "waits and retries in a step list."),),
    ),
    (
        "run",
        "run() and its result",
        "Use this page to look up how to start a step list with `run()` and read what it "
        "returns: the result and what it waits on.",
        (
            "AsyncFunctionError",
            "RunResult",
            "Waiting",
            "async_run",
            "run",
        ),
        (("/docs/reference/step-and-run", "the fields of `Step` and the arguments of `run()`."),),
    ),
    (
        "status",
        "Run status",
        "Use this page to look up how to read a stored run's status and spend from any "
        "process, without running it.",
        ("RunStatus", "SpendTotal", "run_status"),
        (("/docs/reference/cli", "`keel runs show`, the same status from a shell."),),
    ),
    (
        "step-lists",
        "Steps and tools in a step list",
        "Use this page to look up the pieces a step list is built from: steps, tools, the "
        "input each step gets, and the app that holds them.",
        (
            "App",
            "Step",
            "StepInput",
            "Tool",
            "api.ReplyText",
        ),
        (("/docs/add-keel/steps", "a step list built one piece at a time."),),
    ),
    (
        "operator-actions",
        "Operator actions",
        "Use this page to look up how to cancel, retry, pause, resume or start a stored run "
        "from code.",
        (
            "cancel_run",
            "ops.actions.Cancel",
            "ops.actions.RetryMark",
            "pause_run",
            "resume_run",
            "retry_from",
            "start_run",
        ),
        (("/docs/reference/cli", "the same actions as `keel runs` commands."),),
    ),
    (
        "reports",
        "Run reports",
        "Use this page to look up how to read a run's report in code: its steps, tries, "
        "spend, checks and events.",
        (
            "ops.report.ReportCheck",
            "ops.report.ReportEvent",
            "ops.report.ReportFailed",
            "ops.report.ReportSpend",
            "ops.report.ReportStep",
            "ops.report.ReportTotal",
            "ops.report.RunReport",
            "render_report",
            "run_report",
        ),
        (("/docs/add-keel/record", "what the record holds and how to read it."),),
    ),
    (
        "learning",
        "Labels and replay",
        "Use this page to look up how to label finished runs and replay a recorded run with "
        "the model steps you name run again.",
        (
            "Recording",
            "label",
            "labels",
            "list_runs",
            "ops.learning.Label",
            "ops.learning.RecordedLLM",
            "ops.learning.RunRow",
            "recording",
            "replay",
            "ReplayResult",
        ),
        (
            (
                "/docs/reference/crash-cases",
                "what each guarantee, labels and replay included, covers.",
            ),
        ),
    ),
    (
        "spend-and-policy",
        "Spend and policy",
        "Use this page to look up how to set spend caps and allow lists, read the spend "
        "ledger, and what a refused call raises.",
        (
            "BudgetExceeded",
            "Cap",
            "PermissionDenied",
            "Policy",
            "PolicyError",
            "UnknownPrice",
            "spend.ledger.SpendLedger",
            "spend.ledger.SpendRow",
            "spend.pricing.cost_usd",
        ),
        (("/docs/add-keel/spend", "caps per run, per tenant and per day, with a refusal."),),
    ),
    (
        "model-calls",
        "Model calls",
        "Use this page to look up how to call a live model without an SDK, and the request, "
        "reply and retry types a model call uses.",
        (
            "MissingProviderConfig",
            "NetworkDisabled",
            "NotSent",
            "ToolsRefused",
            "llm.adapters.ProviderCompletion",
            "llm.adapters.Usage",
            "llm.adapters.anthropic_completion",
            "llm.adapters.openai_completion",
            "llm.factory.live_complete",
            "llm.retry.CallError",
            "llm.types.Completion",
            "llm.types.CompletionRequest",
            "llm.types.Message",
            "llm.types.ToolSpec",
            "provider_client",
        ),
        (("/docs/reference/configuration", "the environment a live call reads."),),
    ),
    (
        "middleware",
        "Middleware",
        "Use this page to look up how to wrap any model function or client in layers that "
        "cap, checkpoint, retry and trace each call.",
        (
            "wrap",
            "wrap_model",
            "wrappers.middleware.CapLayer",
            "wrappers.middleware.CheckpointLayer",
            "wrappers.middleware.RetryLayer",
            "wrappers.middleware.TraceLayer",
            "wrappers.middleware.WrappedModel",
            "wrappers.middleware.cap",
            "wrappers.middleware.checkpoint",
            "wrappers.middleware.retry",
            "wrappers.middleware.trace",
        ),
        (("/docs/reference/lower-level", "the layers under the wrapped clients."),),
    ),
    (
        "stores",
        "Stores",
        "Use this page to look up how to open a store, read its traces, grant a database role "
        "and prune old runs.",
        (
            "ForkedStore",
            "StoreUnavailable",
            "NoCatalog",
            "RunPruned",
            "SchemaMismatch",
            "UnknownStore",
            "ops.prune.PruneResult",
            "ops.prune.prune_runs",
            "store.db.Store",
            "store.grants.grants_sql",
            "store.traces.TraceLog",
        ),
        (("/docs/reference/schema", "the tables a store holds."),),
    ),
    (
        "workers",
        "Serving and workers",
        "Use this page to look up how a worker runs queued tasks, stops cleanly, and what it "
        "raises when another worker holds the work.",
        (
            "Fenced",
            "HoldLost",
            "LeaseHeld",
            "TaskChanged",
            "runtime.drain.install_term_stop",
            "runtime.drain.stop_requested",
            "runtime.tasks.Call",
            "tick",
            "Ticked",
        ),
        (("/docs/guides/production", "Postgres, many workers, cron and the dashboard."),),
    ),
    (
        "telemetry",
        "Telemetry",
        "Use this page to look up how to send every run as OpenTelemetry spans and metrics.",
        ("telemetry.instrument", "telemetry.instrumented", "telemetry.uninstrument"),
        (("/docs/guides/telemetry", "the spans and metrics, with a collector."),),
    ),
    (
        "temporal",
        "Temporal",
        "Use this page to look up how to run Keel tasks on Temporal: the worker, the workflow "
        "and the types they pass.",
        (
            "temporal.Activities",
            "temporal.Decision",
            "temporal.Delivery",
            "temporal.RunOutcome",
            "temporal.RunRequest",
            "temporal.RunWorkflow",
            "temporal.WaitSignal",
            "temporal.build_worker",
            "temporal.start_task",
            "temporal.workflow_runner",
        ),
        (("/docs/guides/temporal", "a Keel task on a Temporal worker, end to end."),),
    ),
    (
        "testing",
        "Testing",
        "Use this page to look up the fake models and the fake clock that test an agent offline.",
        (
            "FakeLLM",
            "FakeMessages",
            "FakeOpenAI",
            "ScriptExhausted",
            "ScriptedTurn",
            "ToolCall",
            "testing.FakeClock",
            "testing.fake_clock",
        ),
        (("/docs/guides/testing", "a test of an agent, with no key and no network."),),
    ),
    (
        "errors",
        "Errors",
        "Use this page to look up what an error means and what to do about it.",
        (
            "CancelRefused",
            "CheckFailed",
            "CheckVerdictError",
            "CredentialInError",
            "InputMismatch",
            "KeelError",
            "MissingExtra",
            "NotGuarded",
            "PauseRefused",
            "ReplayMissing",
            "ReplayedError",
            "RetryRefused",
            "RunCancelled",
            "RunSuspended",
            "StepMismatch",
            "StreamRefused",
            "TimeoutRequired",
            "ToolResultError",
            "UnknownRun",
            "UnknownStep",
            "WrapError",
        ),
        (("/docs/reference/troubleshooting", "what an error or a status asks you to do."),),
    ),
)
TYPES_PAGE: Group = (
    "types-and-constants",
    "Types and constants",
    "Use this page to look up a type name a signature uses, or a constant you import by name.",
    (),
    (("/docs/reference/step-and-run", "the fields of `Step` and the arguments of `run()`."),),
)
INTEGRATIONS_PAGE: Group = (
    "integrations",
    "Agent SDK integrations",
    "Use this page to look up the signature of each agent SDK adapter in `keel.integrations`.",
    (),
    ((INTEGRATIONS_GUIDE, "each adapter in use, tested offline with fake models."),),
)


_WIDTH = 88
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
_QUALIFIED = re.compile(r"\b(?:[A-Za-z_][A-Za-z0-9_]*\.)+(?=[A-Za-z_])")


def public_names() -> dict[str, Any]:
    """Every documented name and its object, keyed as ``GROUPS`` spells it.

    That is each name in ``keel.__all__``, plus each public class and function of the
    modules in ``MODULES``, plus each name in ``EXTRA``. An object is listed once: a module
    name that is also a root export goes by its root name, and an ``EXTRA`` name that is
    already listed is an error.
    """

    found: dict[str, Any] = {name: getattr(keel, name) for name in keel.__all__}
    listed = {id(obj) for obj in found.values()}
    for module_name, names in MODULES.items():
        module = importlib.import_module(f"keel.{module_name}")
        for name in names:
            dotted = f"{module_name}.{name}"
            if dotted in INTERNAL:
                raise ValueError(f"MODULES lists {dotted}, which INTERNAL keeps off the page")
            obj = getattr(module, name)
            if id(obj) not in listed:
                found[dotted] = obj
                listed.add(id(obj))
    for dotted in EXTRA:
        module_name, name = dotted.rsplit(".", 1)
        obj = getattr(importlib.import_module(f"keel.{module_name}"), name)
        if id(obj) in listed:
            raise ValueError(f"EXTRA lists {dotted}, which the page already documents")
        found[dotted] = obj
        listed.add(id(obj))
    return found


def import_lines() -> set[tuple[str, str]]:
    """Each ``(module, name)`` the page gives an import line for: the public surface."""

    dotted = [*public_names(), *(name for name, _ in TYPE_NAMES), *(name for name, _ in CONSTANTS)]
    lines = set()
    for name in dotted:
        module, _, short = name.rpartition(".")
        lines.add((f"keel.{module}" if module else "keel", short))
    return lines


def integration_lines() -> set[tuple[str, str]]:
    """Each ``(module, name)`` of ``INTEGRATIONS``: public, and documented in the guide."""

    return {(f"keel.{module}", name) for module, names in INTEGRATIONS.items() for name in names}


def import_modules() -> list[str]:
    """Every module but ``keel`` that an import line on the page names, sorted."""

    return sorted({module for module, _ in import_lines()} - {"keel"})


def own_doc(obj: Any) -> str:
    """The object's own docstring, cleaned. Empty when it has none.

    An inherited class docstring does not count, and neither does the
    signature a dataclass writes when its class has no docstring.
    """

    doc = obj.__dict__.get("__doc__") if inspect.isclass(obj) else obj.__doc__
    if not isinstance(doc, str):
        return ""
    doc = inspect.cleandoc(doc)
    if (
        inspect.isclass(obj)
        and dataclasses.is_dataclass(obj)
        and doc.startswith(obj.__name__ + "(")
    ):
        return ""
    return doc


def _annotation(annotation: Any) -> str:
    if isinstance(annotation, ForwardRef):
        annotation = annotation.__forward_arg__
    text = annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)
    return _QUALIFIED.sub("", text)


def _default(value: Any, module: ModuleType | None) -> str:
    """A default as source text. A sentinel shows the module name bound to it."""

    if value is ...:
        return "..."
    text = repr(value)
    if not _ADDRESS.search(text):
        return text
    name = getattr(value, "__qualname__", None)
    if isinstance(name, str):
        return name
    for bound, obj in sorted(vars(module).items()) if module else ():
        if obj is value:
            return bound
    return f"<{type(value).__name__}>"


def _parameters(signature: inspect.Signature, module: ModuleType | None) -> list[str]:
    parts: list[str] = []
    star_done = False
    positional_only = False
    for param in signature.parameters.values():
        kind = param.kind
        if kind is param.POSITIONAL_ONLY:
            positional_only = True
        elif positional_only:
            parts.append("/")
            positional_only = False
        if kind is param.KEYWORD_ONLY and not star_done:
            parts.append("*")
            star_done = True
        text = param.name
        if kind is param.VAR_POSITIONAL:
            text = "*" + text
            star_done = True
        elif kind is param.VAR_KEYWORD:
            text = "**" + text
        if param.annotation is not param.empty:
            text += f": {_annotation(param.annotation)}"
        if param.default is not param.empty:
            joiner = " = " if param.annotation is not param.empty else "="
            text += joiner + _default(param.default, module)
        parts.append(text)
    if positional_only:
        parts.append("/")
    return parts


def _call(head: str, parts: list[str], tail: str = "") -> str:
    """``head(parts)tail`` on one line, or one argument per line when it is long."""

    line = f"{head}({', '.join(parts)}){tail}"
    if len(line) <= _WIDTH or not parts:
        return line
    body = "".join(f"    {part},\n" for part in parts)
    return f"{head}(\n{body}){tail}"


def _typed_dict(short: str, obj: Any) -> str:
    """A ``TypedDict`` as its class body, one ``key: type`` line for each key."""

    total = "" if obj.__total__ else ", total=False"
    keys = [f"    {key}: {_annotation(kind)}" for key, kind in obj.__annotations__.items()]
    return "\n".join([f"class {short}(TypedDict{total}):", *keys])


def _protocol(short: str, obj: Any) -> str:
    """A ``Protocol`` as its class body: the methods and properties a value must have."""

    lines = [f"class {short}(Protocol):"]
    for name, member in vars(obj).items():
        if isinstance(member, property) and member.fget is not None:
            kind = inspect.signature(member.fget).return_annotation
            lines.append(f"    {name}: {_annotation(kind)}")
        elif inspect.isfunction(member) and (not name.startswith("_") or name == "__getitem__"):
            lines.append("    " + signature_line(name, member).replace("\n", "\n    "))
    return "\n".join(lines)


def type_line(name: str, obj: Any) -> str:
    """A type name as source: an alias as ``Name = definition``, a class as its signature."""

    short = name.rsplit(".", 1)[-1]
    if getattr(obj, "_is_protocol", False):
        return _protocol(short, obj)
    if inspect.isclass(obj):
        return signature_line(name, obj)
    return f"{short} = {_annotation(obj)}"


def signature_line(name: str, obj: Any) -> str:
    """One line a reader can match against a call: ``name(args) -> result``.

    A class shows its ``__init__`` arguments. An exception class with no
    ``__init__`` of its own shows its base class instead.
    """

    short = name.rsplit(".", 1)[-1]
    module = sys.modules.get(obj.__module__)
    if is_typeddict(obj):
        return _typed_dict(short, obj)
    if inspect.isclass(obj):
        if issubclass(obj, BaseException) and "__init__" not in obj.__dict__:
            return _call(f"class {short}", [base.__name__ for base in obj.__bases__])
        return _call(f"class {short}", _parameters(inspect.signature(obj), module))
    signature = inspect.signature(obj)
    tail = ""
    if signature.return_annotation is not signature.empty:
        tail = f" -> {_annotation(signature.return_annotation)}"
    prefix = "async def " if inspect.iscoroutinefunction(obj) else "def "
    return _call(prefix + short, _parameters(signature, module), tail)


def _methods(name: str, obj: Any) -> list[str]:
    """The public methods of a class in ``METHODS``, one indented signature each."""

    lines = []
    for method in METHODS.get(name, ()):
        text = signature_line(method, inspect.unwrap(getattr(obj, method)))
        lines.append("    " + text.replace("\n", "\n    "))
    return lines


_CODE_SPAN = re.compile(r"(`[^`\n]+`)")
_MDX_SPECIAL = str.maketrans({"{": "\\{", "}": "\\}", "<": "&lt;", ">": "&gt;"})


def _import_line(name: str) -> str:
    if "." in name:
        module, short = name.rsplit(".", 1)
        return f"from keel.{module} import {short}"
    return f"from keel import {name}"


def _prose(doc: str) -> str:
    """A docstring as MDX: reST double backticks become code spans, and braces and
    angle brackets outside code spans are escaped so MDX does not read them as JSX."""

    text = doc.replace("``", "`")
    parts = _CODE_SPAN.split(text)
    return "".join(p if p.startswith("`") else p.translate(_MDX_SPECIAL) for p in parts)


def _short(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def placement() -> dict[str, str]:
    """Each public name and the slug of the page it is on.

    Raises ``ValueError`` naming every public name no page lists, every name a page lists
    that is not public, and every name two pages list.
    """

    names = public_names()
    placed: dict[str, str] = {}
    twice: list[str] = []
    for slug, _, _, members, _ in GROUPS:
        for name in members:
            if name in placed:
                twice.append(name)
            placed[name] = slug
    problems = []
    unplaced = sorted(set(names) - set(placed), key=str.casefold)
    if unplaced:
        problems.append(
            "public names on no page (add each to a page in GROUPS): " + ", ".join(unplaced)
        )
    unknown = sorted(set(placed) - set(names), key=str.casefold)
    if unknown:
        problems.append("names GROUPS lists that are not public: " + ", ".join(unknown))
    if twice:
        problems.append("names GROUPS lists twice: " + ", ".join(sorted(twice)))
    if problems:
        raise ValueError("; ".join(problems))
    return placed


def _page_path(slug: str) -> str:
    return f"{API_ROUTE}/{slug}"


def _ordered(members: tuple[str, ...]) -> list[str]:
    """A page's names in the order it shows them: by short name, case ignored."""

    return sorted(members, key=lambda name: (_short(name).casefold(), _short(name)))


def _slugs(shorts: list[str]) -> list[str]:
    """The ids the site gives ``### `short``` headings, in page order.

    An id is the name in lower case. A repeated one gets ``-1``, ``-2`` as the site numbers
    it, so ``Label`` after ``label`` is ``label-1``.
    """

    seen: dict[str, int] = {}
    out = []
    for short in shorts:
        slug = short.lower()
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        out.append(slug if count == 0 else f"{slug}-{count}")
    return out


def anchors() -> dict[str, str]:
    """Each public name, type name and constant, and its URL on the site, with its anchor."""

    out: dict[str, str] = {}
    for slug, _, _, members, _ in GROUPS:
        ordered = _ordered(members)
        for name, anchor in zip(ordered, _slugs([_short(n) for n in ordered]), strict=True):
            out[name] = f"{_page_path(slug)}#{anchor}"
    typed = sorted(
        (name for name, _ in (*TYPE_NAMES, *CONSTANTS)),
        key=lambda name: (_short(name).casefold(), _short(name)),
    )
    for name, anchor in zip(typed, _slugs([_short(n) for n in typed]), strict=True):
        out[name] = f"{_page_path(TYPES_PAGE[0])}#{anchor}"
    return out


def _first_sentence(text: str) -> str:
    """The first sentence of a docstring or meaning, on one line, for the index table."""

    paragraph = " ".join(text.split("\n\n", 1)[0].split())
    match = re.search(r"(?<=[.!?])\s(?=[A-Z`(])", paragraph)
    sentence = paragraph[: match.start()] if match else paragraph
    return _prose(sentence).replace("|", "\\|")


def _what(opening: str) -> str:
    """A page's opening sentence without "Use this page to look up", for its description."""

    what = opening.removeprefix("Use this page to look up ")
    return what[0].upper() + what[1:]


def _yaml(value: str) -> str:
    """``value`` as a YAML scalar: plain when that parses back as the same text, else quoted."""

    risky = ": " in value or " #" in value or value[:1] in "\"'`[]{}&*!|>%@#-?,"
    return json.dumps(value) if risky else value


def _frontmatter(title: str, description: str) -> list[str]:
    return [
        "---",
        f"title: {_yaml(title)}",
        f"description: {_yaml(description)}",
        "---",
        "",
        "{/* Generated by scripts/gen_api_mdx.py. Do not edit by hand. */}",
        "",
    ]


def _next(links: tuple[tuple[str, str], ...]) -> list[str]:
    lines = ["## Next", "", f"- [Python API]({INDEX_ROUTE}): every public name in one table."]
    for href, line in links:
        title = _TITLES.get(href, href.rsplit("/", 1)[-1].replace("-", " ").capitalize())
        lines.append(f"- [{title}]({href}): {line}")
    return lines


# Link text for the pages the "Next" lists name.
_TITLES = {
    "/docs/guides/from-a-plain-loop": "From a plain loop",
    "/docs/add-keel/retries": "Safe retries",
    "/docs/add-keel/approval": "Approval",
    "/docs/reference/step-and-run": "Step and run()",
    "/docs/add-keel/steps": "Or let Keel run the steps",
    "/docs/reference/cli": "CLI",
    "/docs/add-keel/record": "The run record",
    "/docs/reference/crash-cases": "Crash cases",
    "/docs/add-keel/spend": "Spend",
    "/docs/reference/configuration": "Configuration",
    "/docs/reference/lower-level": "Lower level",
    "/docs/reference/schema": "Schema",
    "/docs/guides/production": "Run in production",
    "/docs/guides/telemetry": "Telemetry",
    "/docs/guides/temporal": "Temporal",
    "/docs/guides/testing": "Testing",
    "/docs/reference/troubleshooting": "Troubleshooting",
    INTEGRATIONS_GUIDE: "Agent SDK integrations",
}


def _entry(name: str, obj: Any) -> list[str]:
    lines = [
        f"### `{_short(name)}`",
        "",
        "```python",
        _import_line(name),
        signature_line(name, obj),
        *_methods(name, obj),
        "```",
        "",
    ]
    doc = own_doc(obj)
    if doc:
        lines += [_prose(doc), ""]
    if name in METHODS:
        lines += [METHODS_NOTE, ""]
    return lines


def _group_page(group: Group, placed: dict[str, str]) -> str:
    slug, title, opening, members, links = group
    names = public_names()
    ordered = _ordered(members)
    where = anchors()
    lines = [*_frontmatter(title, _what(opening)), opening, ""]
    if slug == "errors":
        lines += [
            "Every error is a `KeelError`. An error that belongs to one feature is on that "
            "feature's page:",
            "",
        ]
        elsewhere: dict[str, list[str]] = {}
        for name, page in placed.items():
            obj = names[name]
            if page != slug and inspect.isclass(obj) and issubclass(obj, BaseException):
                elsewhere.setdefault(page, []).append(name)
        for other, *_ in GROUPS:
            if other in elsewhere:
                found = _ordered(tuple(elsewhere[other]))
                listed = ", ".join(f"[`{_short(n)}`]({where[n]})" for n in found)
                lines.append(f"- {_group_title(other)}: {listed}")
        lines.append("")
    for name in ordered:
        lines += _entry(name, names[name])
    lines += _next(links)
    return "\n".join(lines).rstrip("\n") + "\n"


def _group_title(slug: str) -> str:
    return next(title for other, title, *_ in GROUPS if other == slug)


def _types_page() -> str:
    slug, title, opening, _, links = TYPES_PAGE
    lines = [*_frontmatter(title, _what(opening)), opening, ""]
    entries: list[tuple[str, list[str]]] = []
    for name, meaning in TYPE_NAMES:
        module_name, short = name.rsplit(".", 1)
        obj = getattr(importlib.import_module(f"keel.{module_name}"), short)
        body = ["```python", _import_line(name), type_line(name, obj), "```", ""]
        entries.append((name, [*body, _prose(meaning or own_doc(obj)), ""]))
    for name, meaning in CONSTANTS:
        module_name, short = name.rsplit(".", 1)
        value = getattr(importlib.import_module(f"keel.{module_name}"), short)
        body = ["```python", _import_line(name), f"{short} = {_default(value, None)}", "```", ""]
        entries.append((name, [*body, _prose(meaning), ""]))
    for name, body in sorted(
        entries, key=lambda entry: (_short(entry[0]).casefold(), _short(entry[0]))
    ):
        lines += [f"### `{_short(name)}`", "", *body]
    lines += _next(links)
    return "\n".join(lines).rstrip("\n") + "\n"


def _ast_parameters(args: ast.arguments) -> list[str]:
    """A function's parameters from its source, spelled as ``_parameters`` spells them."""

    def one(arg: ast.arg, default: ast.expr | None, prefix: str = "") -> str:
        text = prefix + arg.arg
        if arg.annotation is not None:
            text += ": " + _QUALIFIED.sub("", ast.unparse(arg.annotation))
        if default is not None:
            joiner = " = " if arg.annotation is not None else "="
            text += joiner + ast.unparse(default)
        return text

    positional = [*args.posonlyargs, *args.args]
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults))
    defaults += args.defaults
    parts = [one(arg, default) for arg, default in zip(positional, defaults, strict=True)]
    if args.posonlyargs:
        parts.insert(len(args.posonlyargs), "/")
    if args.vararg is not None:
        parts.append(one(args.vararg, None, "*"))
    elif args.kwonlyargs:
        parts.append("*")
    parts += [
        one(arg, default) for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True)
    ]
    if args.kwarg is not None:
        parts.append(one(args.kwarg, None, "**"))
    return [part for part in parts if part not in ("self", "cls")]


def _ast_signature(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        init = next(
            (
                item
                for item in node.body
                if isinstance(item, ast.FunctionDef) and item.name == "__init__"
            ),
            None,
        )
        if init is None:
            return _call(f"class {node.name}", [ast.unparse(base) for base in node.bases])
        return _call(f"class {node.name}", _ast_parameters(init.args))
    assert isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    tail = f" -> {_QUALIFIED.sub('', ast.unparse(node.returns))}" if node.returns else ""
    return _call(prefix + node.name, _ast_parameters(node.args), tail)


def _integrations_page() -> str:
    """The adapters, read from their source: importing one needs its SDK."""

    slug, title, opening, _, links = INTEGRATIONS_PAGE
    lines = [
        *_frontmatter(title, _what(opening)),
        opening,
        "",
        "Each module needs its SDK, an optional extra, and raises `MissingExtra` without it. "
        "These names are public. Each entry shows the first paragraph of its docstring; "
        f"[Agent SDK integrations]({INTEGRATIONS_GUIDE}) shows them in use.",
        "",
    ]
    for module, members in INTEGRATIONS.items():
        source = ROOT / "src" / "keel" / Path(*module.split(".")).with_suffix(".py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        defined = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        }
        lines += [f"## `keel.{module}`", ""]
        for name in sorted(members, key=str.casefold):
            node = defined[name]
            doc = ast.get_docstring(node) or ""
            lines += [
                f"### `{name}`",
                "",
                "```python",
                f"from keel.{module} import {name}",
                _ast_signature(node),
                "```",
                "",
            ]
            if doc:
                lines += [_prose(doc.split("\n\n", 1)[0]), ""]
    lines += _next(links)
    return "\n".join(lines).rstrip("\n") + "\n"


def _integration_docs() -> dict[tuple[str, str], str]:
    """Each adapter name's docstring, read from the source as ``_integrations_page`` reads it."""

    found: dict[tuple[str, str], str] = {}
    for module, members in INTEGRATIONS.items():
        source = ROOT / "src" / "keel" / Path(*module.split(".")).with_suffix(".py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                if node.name in members:
                    found[module, node.name] = ast.get_docstring(node) or ""
    return found


def integration_anchors() -> dict[tuple[str, str], str]:
    """Each ``(module, name)`` of ``INTEGRATIONS`` and its heading id on the page.

    The same name is on the page once per module, and the site numbers a repeated id:
    ``guarded_model``, then ``guarded_model-1``.
    """

    names = [
        (module, name)
        for module, members in INTEGRATIONS.items()
        for name in sorted(members, key=str.casefold)
    ]
    return dict(zip(names, _slugs([name for _, name in names]), strict=True))


def _index(placed: dict[str, str]) -> str:
    names = public_names()
    where = anchors()
    rows: list[tuple[str, str, str, str]] = []
    for name, slug in placed.items():
        module = name.rpartition(".")[0]
        label = f"`{_short(name)}`" + (f" (`keel.{module}`)" if module else "")
        href = where[name]
        rows.append((_short(name), label, f"[{_group_title(slug)}]({href})", names[name]))
    entries = [
        (short, label, page, _first_sentence(own_doc(obj))) for short, label, page, obj in rows
    ]
    types_title = TYPES_PAGE[1]
    for name, meaning in (*TYPE_NAMES, *CONSTANTS):
        module_name, short = name.rsplit(".", 1)
        obj = getattr(importlib.import_module(f"keel.{module_name}"), short)
        text = meaning or ("" if (name, meaning) in CONSTANTS else own_doc(obj))
        href = where[name]
        label = f"`{short}` (`keel.{module_name}`)"
        entries.append((short, label, f"[{types_title}]({href})", _first_sentence(text)))
    docs = _integration_docs()
    for (module, name), anchor in integration_anchors().items():
        href = f"{_page_path(INTEGRATIONS_PAGE[0])}#{anchor}"
        label = f"`{name}` (`keel.{module}`)"
        what = _first_sentence(docs[module, name])
        entries.append((name, label, f"[{INTEGRATIONS_PAGE[1]}]({href})", what))
    lines = [
        *_frontmatter(
            "Python API",
            "Every public name, its page, and what it is for, in one table.",
        ),
        "Use this page to look up a public name's import line, signature and docstring: find "
        "the name below and follow its page.",
        "",
        "Public means a name listed here, and [Compatibility](/docs/reference/compatibility) says "
        "what a release may change about it. Any other name or module path is internal and can "
        "change in any release. Most names come from `keel`; the rest show their module.",
        "",
        "| Name | Page | What it is |",
        "| --- | --- | --- |",
    ]
    for _, label, page, text in sorted(entries, key=lambda entry: entry[0].casefold()):
        lines.append(f"| {label} | {page} | {text} |")
    lines += ["", "## Pages", ""]
    for slug, title, opening, *_ in (*GROUPS, TYPES_PAGE, INTEGRATIONS_PAGE):
        what = opening.removeprefix("Use this page to look up ")
        lines.append(f"- [{title}]({_page_path(slug)}): {what}")
    lines += [
        "",
        "## Next",
        "",
        "- [Step and run()](/docs/reference/step-and-run): the fields of `Step` and the "
        "arguments of `run()`, as tables.",
        "- [Troubleshooting](/docs/reference/troubleshooting): what an error or a status asks "
        "you to do.",
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


def _meta() -> str:
    pages = [slug for slug, *_ in (*GROUPS, TYPES_PAGE, INTEGRATIONS_PAGE)]
    return (
        json.dumps({"title": "API by area", "defaultOpen": False, "pages": pages}, indent=2) + "\n"
    )


def render_pages() -> dict[Path, str]:
    """Every file the generator writes, keyed by its path: the index, each page, the nav."""

    placed = placement()
    pages = {OUTPUT: _index(placed), API_DIR / "meta.json": _meta()}
    for group in GROUPS:
        pages[API_DIR / f"{group[0]}.mdx"] = _group_page(group, placed)
    pages[API_DIR / f"{TYPES_PAGE[0]}.mdx"] = _types_page()
    pages[API_DIR / f"{INTEGRATIONS_PAGE[0]}.mdx"] = _integrations_page()
    return pages


def render() -> str:
    """Every page the generator writes, joined: for checks over the whole API reference."""

    return "".join(text for path, text in render_pages().items() if path.suffix == ".mdx")


def main() -> int:
    try:
        pages = render_pages()
    except ValueError as error:
        print(f"gen_api_mdx: {error}", file=sys.stderr)
        return 1
    API_DIR.mkdir(parents=True, exist_ok=True)
    stale = {path for path in API_DIR.glob("*.mdx")} - set(pages)
    for path in sorted(stale):
        path.unlink()
        print(f"removed {path.relative_to(ROOT)}")
    for path, text in pages.items():
        path.write_text(text, encoding="utf-8")
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
