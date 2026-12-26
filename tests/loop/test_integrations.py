"""``keel.integrations`` under Pydantic AI, LangGraph and the OpenAI Agents SDK.

Each SDK runs the same email agent from ``examples/integrations``. A case skips when its SDK is
not installed; the surface checks at the top need none. Nothing calls a model provider.
"""

import asyncio
import contextlib
import importlib
import inspect
import json
import os
import subprocess
import sys
import threading
import time
import tomllib
import uuid
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from scripts.gen_api_mdx import API_DIR, INTEGRATIONS, INTEGRATIONS_GUIDE, INTEGRATIONS_PAGE
from tests import agent_sdks
from tests.chaos_run import expire_leases
from tests.support import request_of, store_case, wait_until

from keel import (
    ApprovalDenied,
    BudgetExceeded,
    PermissionDenied,
    RunSuspended,
    StepMismatch,
    StreamRefused,
    approve,
    deny,
    durable_tool,
    list_runs,
    render_report,
    run_report,
    run_status,
    start_run,
)
from keel.ops.report import _flat, _turn_result
from keel.spend.pricing import UnknownPrice
from keel.store.db import Store

_ROOT = Path(__file__).resolve().parents[2]
SDKS = ["pydantic_ai", "langgraph", "openai_agents"]
# module -> (the SDK package it imports, the extra that installs it)
_EXTRAS = {
    "keel.integrations.pydantic_ai": ("pydantic_ai", "pydantic-ai"),
    "keel.integrations.langgraph": ("langchain_core", "langgraph"),
    "keel.integrations.openai_agents": ("agents", "openai-agents"),
}
_SHARED = ("store", "run_id", "spend_cap", "tenant_id", "policy", "priced_as")
RUN = "email-1"


def _python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code], cwd=_ROOT, capture_output=True, text=True, timeout=120
    )


# --- the surface: no SDK needed ----------------------------------------------------------------


def test_importing_keel_imports_no_agent_sdk() -> None:
    code = (
        "import sys, keel, keel.integrations, keel.integrations._guard\n"
        "roots = {name.split('.')[0] for name in sys.modules}\n"
        "print(sorted(roots & {'pydantic_ai', 'langchain_core', 'langgraph', 'agents', 'openai'}))"
    )
    done = _python(code)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


@pytest.mark.parametrize("module", sorted(_EXTRAS))
def test_an_adapter_without_its_sdk_raises_missing_extra_with_the_install_line(
    module: str,
) -> None:
    package, extra = _EXTRAS[module]
    # Make the SDK unimportable in the child, whether or not it is installed here.
    code = (
        "import sys, importlib\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        f"        if name.split('.')[0] == {package!r}:\n"
        "            raise ModuleNotFoundError(f'No module named {name!r}', name=name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import keel\n"
        "try:\n"
        f"    importlib.import_module({module!r})\n"
        "except keel.MissingExtra as error:\n"
        "    print(error.extra)\n"
        "    print(error)\n"
    )
    done = _python(code)
    assert done.returncode == 0, done.stderr
    said_extra, message = done.stdout.strip().split("\n", 1)
    assert said_extra == extra
    assert message == (
        f"{module} needs the {extra} extra. Install it: "
        f'pip install "keel-runtime[{extra}]", or from a checkout of the repo: '
        f'pip install ".[{extra}]"'
    )


def test_each_sdk_is_an_optional_extra_and_in_no_other_install() -> None:
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    sdk_packages = ("pydantic-ai", "langgraph", "langchain", "openai-agents")
    for extra in ("pydantic-ai", "langgraph", "openai-agents"):
        assert extras[extra], extra
    for group in (project["dependencies"], extras["dev"]):
        assert not [line for line in group if line.startswith(sdk_packages)]


def test_the_api_page_lists_the_adapters_and_points_at_the_guide() -> None:
    page = (API_DIR / f"{INTEGRATIONS_PAGE[0]}.mdx").read_text(encoding="utf-8")
    guide = _ROOT / "website" / "content" / f"{INTEGRATIONS_GUIDE.strip('/')}.mdx"
    text = guide.read_text(encoding="utf-8")
    assert f"]({INTEGRATIONS_GUIDE})" in page
    for module, names in INTEGRATIONS.items():
        assert f"`keel.{module}`" in page
        for name in names:
            assert f"from keel.{module} import {name}\n" in page, f"{module}.{name} has no entry"
        assert f"keel.{module}" in text
        for name in names:
            assert f"`{name}`" in text, f"the guide does not document {module}.{name}"


# What each tab's install line must bring for the tab's own code to import: the module a
# sample imports, and the requirement on the install line that provides it.
_TAB_NEEDS = {
    "Pydantic AI": {
        "pydantic_ai": "keel-runtime[pydantic-ai]",
        # ``guarded_model("openai:gpt-5-mini")`` imports the provider's SDK.
        "openai": "pydantic-ai-slim[openai]",
    },
    "LangGraph": {
        "langchain": "keel-runtime[langgraph]",
        "langchain_openai": "langchain-openai",
    },
    "OpenAI Agents SDK": {
        "agents": "keel-runtime[openai-agents]",
        # The Agents SDK depends on ``openai`` itself.
        "openai": "keel-runtime[openai-agents]",
    },
}


def test_each_tab_s_install_line_brings_what_the_tab_s_code_imports() -> None:
    guide = _ROOT / "website" / "content" / f"{INTEGRATIONS_GUIDE.strip('/')}.mdx"
    tabs = guide.read_text(encoding="utf-8").split('<Tab title="')[1:]
    assert [tab.split('"', 1)[0] for tab in tabs] == list(_TAB_NEEDS)
    for tab in tabs:
        title = tab.split('"', 1)[0]
        body = tab.split("</Tab>", 1)[0]
        (install,) = [line for line in body.splitlines() if line.startswith("pip install ")]
        installed = set(install.removeprefix("pip install ").replace('"', "").split())
        needs = _TAB_NEEDS[title]
        assert installed == set(needs.values()), title
        # Every third-party module a sample in the tab imports is one the line provides.
        code = "\n".join(block.split("```", 1)[0] for block in body.split("```python\n")[1:])
        imported = {
            line.split()[1].split(".")[0]
            for line in code.splitlines()
            if line.startswith(("from ", "import "))
        }
        assert imported - {"keel", "asyncio"} <= set(needs), title


def test_a_langgraph_tool_takes_a_function_with_no_docstring() -> None:
    pytest.importorskip("langchain_core")
    from keel.integrations.langgraph import guarded_tool

    def read_contact(contact: str) -> str:
        return contact

    def documented(contact: str) -> str:
        """Read a contact from the CRM."""
        return contact

    # The same plain function works under all three SDKs; LangChain alone needs a description.
    assert guarded_tool(read_contact, system="crm", access="read").description == "read_contact"
    assert guarded_tool(documented, system="crm").description == "Read a contact from the CRM."
    assert guarded_tool(read_contact, description="Look one up.").description == "Look one up."
    for sdk in ("pydantic_ai", "openai_agents"):
        if sdk == "pydantic_ai":
            pytest.importorskip("pydantic_ai")
        else:
            pytest.importorskip("agents")
        other = importlib.import_module(f"keel.integrations.{sdk}").guarded_tool
        assert other(read_contact, system="crm", access="read") is not None


def test_a_bare_durable_tool_gives_each_sdk_the_function_s_own_schema() -> None:
    def read_contact(contact: str, limit: int = 3) -> str:
        """Read a contact from the CRM."""
        return contact

    tool = durable_tool(read_contact, system="crm", access="read")
    checked = 0
    with contextlib.suppress(ImportError):
        from langchain_core.tools import tool as langchain_tool

        assert langchain_tool(tool).args == langchain_tool(read_contact).args
        checked += 1
    with contextlib.suppress(ImportError):
        from pydantic_ai import Tool

        bare = Tool(read_contact).function_schema.json_schema
        assert Tool(tool).function_schema.json_schema == bare
        checked += 1
    if not checked:
        pytest.skip("neither LangChain nor Pydantic AI is installed")


def test_a_pydantic_ai_turn_reads_as_text_and_tool_calls_in_the_report() -> None:
    def stored(parts: list[dict[str, Any]]) -> dict[str, Any]:
        response = {
            "parts": parts,
            "usage": {"input_tokens": 400, "output_tokens": 120},
            "model_name": "claude-haiku-4-5",
            "kind": "response",
        }
        calls = [
            {
                "call_id": p["tool_call_id"],
                "name": p["tool_name"],
                "arguments": json.dumps(p["args"]),
            }
            for p in parts
            if p["part_kind"] == "tool-call"
        ]
        content = json.dumps([response], separators=(",", ":"))
        return {"content": content, "tool_calls": calls, "input_tokens": 400, "output_tokens": 120}

    call = {"tool_name": "read_diff", "args": {"pr": 5}, "tool_call_id": "c_diff"}
    shown = _flat(_turn_result(stored([{**call, "tool_kind": None, "part_kind": "tool-call"}])))
    assert "parts" not in shown and "part_kind" not in shown
    assert "name: read_diff" in shown and '{"pr": 5}' in shown
    text = {"content": "Reviewed: one comment.", "citations": None, "part_kind": "text"}
    result = _turn_result(stored([text]))
    assert isinstance(result, dict) and result["content"] == "Reviewed: one comment."
    # Other content is left as it is.
    assert _turn_result({"content": '[{"parts": 1}]'}) == {"content": '[{"parts": 1}]'}
    assert _turn_result({"content": "plain"}) == {"content": "plain"}


# --- one email agent per SDK ---------------------------------------------------------------------


def _env(crash_env: str, crash: str) -> dict[str, str]:
    env = os.environ.copy()
    for name in ("KEEL_POLICY", "KEEL_TOOL_ALLOW", "KEEL_ACCOUNT_CAP", crash_env):
        env.pop(name, None)
    if crash:
        env[crash_env] = crash
    return env


class _PydanticAI:
    module = "examples.integrations.pydantic_ai_email"
    answer = "Email sent and CRM note logged."
    wait = "review.send.call_send"
    turn = (400 * 0.10 + 120 * 0.50) / 1_000_000
    search = 0.002
    done_usd = 4 * turn + search + 0.001
    # More than a turn's reservation less its charge, less than a whole reservation.
    slack = 0.0005
    models_once = [0, 1, 2, 3]
    tools_once = ["company_news", "past_threads", "read_contact"]
    refused = ("tool:company_news:id-call_web", "search")
    # A free read the model asks for beside the refused call. Pydantic AI does not wait for
    # it: the refusal leaves the run while the read's thread still runs.
    beside, waits_for_tools = "tool:read_contact:id-call_crm", False
    # Whether the block stays open until the calls beside a refused one return.
    block_waits = False
    after_send, killed_rc = "send", -9
    steps = """
        turn-0 tool:read_contact:id-call_crm tool:past_threads:id-call_past
        tool:company_news:id-call_web turn-1 review.send.call_send tool:send:id-call_send
        turn-2 tool:log_sent:id-call_note turn-3
    """.split()

    def __init__(self, root: Path) -> None:
        self.ex = importlib.import_module(self.module)
        self.root, self.store = root, str(root / "keel.sqlite")
        self.world = self.ex.World(root)

    def start(self, run_id=RUN, *, spend_cap=None, tenant_cap=None, refuse=False) -> str:
        ex = self.ex
        grants = ex.GRANTS - {"search:read"} if refuse else ex.GRANTS
        policy = ex.policy_for(
            spend_cap or ex.DEFAULT_CAP, grants=grants, tenant_cap=tenant_cap or 5
        )
        model = ex.tenant_model(
            ex.scripted_model(self.world),
            store=self.store,
            run_id=run_id,
            policy=policy,
        )
        try:
            with model:
                # ``asyncio.run`` closes its loop. ``run_sync`` leaves one open for the next call.
                return asyncio.run(ex.build_agent(model, self.world).run(ex.PROMPT)).output
        except RunSuspended as waiting:
            return f"waiting {waiting.name}"

    def models(self) -> list:
        return [row["turn"] for row in self.world.rows("model")]

    def tools(self) -> list[str]:
        return [row["tool"] for row in self.world.rows("calls")]

    def process(self, *extra: str, crash: str = "") -> subprocess.CompletedProcess[str]:
        env = {**_env(self.ex.CRASH_ENV, crash), "PYDANTIC_AI_NO_BANNER": "1"}
        return _run(["-m", self.module, "--dir", str(self.root), "--run-id", RUN, *extra], env)


class _LangGraph:
    module = "examples.integrations.langgraph_email"
    answer = "The email is sent and the note is logged."
    wait = "review.send.call-1-send"
    turn = (1200 * 0.10 + 300 * 0.50) / 1_000_000
    search = 0.02
    done_usd = 4 * turn + search + 0.001
    slack = 0.0005
    models_once = ["model:0", "model:1", "model:2", "model:3"]
    tools_once = ["company_news", "log_sent", "past_threads", "read_contact", "send"]
    refused = ("tool:company_news:id-call-0-company_news", "search")
    beside, waits_for_tools = "tool:read_contact:id-call-0-read_contact", True
    block_waits = True
    after_send, killed_rc = "after-send", 70
    steps = """
        turn-0 tool:read_contact:id-call-0-read_contact
        tool:past_threads:id-call-0-past_threads tool:company_news:id-call-0-company_news
        turn-1 review.send.call-1-send tool:send:id-call-1-send turn-2
        tool:log_sent:id-call-2-log_sent turn-3
    """.split()

    def __init__(self, root: Path) -> None:
        # The example and these tests use LangGraph 1.x's current API: a deprecated call fails.
        from langgraph.warnings import LangGraphDeprecationWarning

        warnings.filterwarnings("error", category=LangGraphDeprecationWarning)
        self.ex = importlib.import_module(self.module)
        self.root, self.store = root, str(root / "keel.sqlite")
        self.world = self.ex.Systems(root / "systems")

    def start(self, run_id=RUN, *, spend_cap=None, tenant_cap=None, refuse=False) -> str:
        ex = self.ex
        return ex.start(
            self.world,
            store=self.store,
            run_id=run_id,
            spend_cap=spend_cap or ex.SPEND_CAP,
            allow=ex.ALLOW - {"search:read"} if refuse else ex.ALLOW,
            tenant_cap=tenant_cap or ex.TENANT_CAP,
        )

    def models(self) -> list:
        return [call for call in self.world.calls() if call.startswith("model:")]

    def tools(self) -> list[str]:
        return [call for call in self.world.calls() if not call.startswith("model:")]

    def process(self, *extra: str, crash: str = "") -> subprocess.CompletedProcess[str]:
        argv = ["-W", "ignore", "-m", self.module, "--dir", str(self.root), "--run-id", RUN]
        if "--approve" not in extra:
            argv.append("--once")
        return _run([*argv, *extra], _env(self.ex.CRASH_ENV, crash))


class _OpenAIAgents:
    module = "examples.integrations.openai_agents_email"
    answer = "The email is sent and the CRM has a note."
    wait = "review.send.call_send"
    slack = 0.0004
    models_once = [0, 3, 4, 5]
    tools_once = ["company_news", "log_sent", "past_threads", "read_contact", "send"]
    refused = ("tool:export_contacts:id-call_export", "warehouse")
    # The priced search beside the refused export.
    beside, waits_for_tools = "tool:company_news:id-call_search", True
    # ``asyncio.run`` waits for the tool threads, but the block ends before they do.
    block_waits = False
    after_send, killed_rc = "1", -9
    steps = """
        chat:0 tool:read_contact:id-call_crm tool:past_threads:id-call_history
        tool:company_news:id-call_search chat:1 review.send.call_send
        tool:send:id-call_send chat:2 tool:log_sent:id-call_note chat:3
    """.split()

    def __init__(self, root: Path) -> None:
        from keel.llm.openai_models import GPT6_LUNA
        from keel.spend.pricing import cost_usd

        self.ex = ex = importlib.import_module(self.module)
        self.root, self.store = root, str(root / "email.sqlite")
        self.world = ex.World(root / "world")
        self.turn = cost_usd(GPT6_LUNA, ex.TURN_IN, ex.TURN_OUT)
        self.search = ex.SEARCH_COST
        self.done_usd = 4 * self.turn + self.search

    def start(self, run_id=RUN, *, spend_cap=None, tenant_cap=None, refuse=False) -> str:
        ex = self.ex
        inner = ex.scripted_model(self.world, overreach=refuse)
        caps = {"spend_cap": spend_cap or ex.DEFAULT_CAP, "tenant_cap": tenant_cap or 5.0}
        try:
            return asyncio.run(
                ex.run_email(inner, self.world, store=self.store, run_id=run_id, **caps)
            )
        except RunSuspended as waiting:
            return f"waiting {waiting.name}"

    def models(self) -> list:
        return [row["model"] for row in self.world.rows("calls") if "model" in row]

    def tools(self) -> list[str]:
        return [row["tool"] for row in self.world.rows("calls") if "tool" in row]

    def process(self, *extra: str, crash: str = "") -> subprocess.CompletedProcess[str]:
        env = _env(self.ex.KILL_AFTER_SEND, crash)
        return _run(["-m", self.module, "--dir", str(self.root), "--run-id", RUN, *extra], env)


_DRIVERS = {"pydantic_ai": _PydanticAI, "langgraph": _LangGraph, "openai_agents": _OpenAIAgents}
_PACKAGES = {"pydantic_ai": "pydantic_ai", "langgraph": "langgraph", "openai_agents": "agents"}


def _sdk(name: str, root: Path) -> Any:
    """The email agent on SDK ``name``, kept in ``root``. Skips when the SDK is missing."""

    pytest.importorskip(_PACKAGES[name])
    if name == "openai_agents":
        from agents import set_tracing_disabled

        set_tracing_disabled(True)
    return _DRIVERS[name](root)


def _run(argv: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *argv],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _approve(d: Any, run_id: str = RUN, by: str = "sam") -> None:
    approve(d.store, run_id, "review", by=by, request=request_of(d.store, run_id, "review"))


@pytest.mark.parametrize("sdk", SDKS)
def test_the_run_waits_for_approval_and_resumes_once_approved(tmp_path: Path, sdk: str) -> None:
    d = _sdk(sdk, tmp_path)
    # A new store under a policy needs no setup.
    assert not Path(d.store).exists()
    assert d.start() == f"waiting {d.wait}"
    status = run_status(d.store, RUN)
    assert (status.status, status.wait_name) == ("waiting", d.wait)
    assert d.models() == d.models_once[:2]
    assert sorted(set(d.tools())) == sorted(d.tools_once[:1] + ["past_threads", "read_contact"])
    assert d.world.rows("outbox") == []
    steps = run_report(d.store, RUN)["steps"]
    tools = {step["tool"]: step["status"] for step in steps if step["kind"] == "tool"}
    assert tools == {"read_contact": "done", "past_threads": "done", "company_news": "done"}

    # Still waiting: a start with no decision calls no model and no tool.
    calls = (d.models(), d.tools())
    assert d.start() == f"waiting {d.wait}"
    assert (d.models(), d.tools()) == calls

    _approve(d)
    assert d.start() == d.answer
    assert run_status(d.store, RUN).status == "done"
    # The finished turns and reads replayed, not called again.
    assert d.models() == d.models_once
    assert sorted(d.tools()) == d.tools_once
    assert len(d.world.rows("outbox")) == 1
    assert len(d.world.rows("notes")) == 1
    decided = [e["value"] for e in run_report(d.store, RUN)["events"] if e["field"] == "approval"]
    assert [(one["decision"], one["by"]) for one in decided] == [("approve", "sam")]

    # A finished run started again calls nothing and charges nothing.
    charged = run_status(d.store, RUN).charged_usd
    assert d.start() == d.answer
    assert d.models() == d.models_once
    assert len(d.world.rows("outbox")) == 1
    assert run_status(d.store, RUN).charged_usd == pytest.approx(charged)


@pytest.mark.parametrize("sdk", SDKS)
def test_a_denied_approval_stops_the_run_and_nothing_is_sent(tmp_path: Path, sdk: str) -> None:
    d = _sdk(sdk, tmp_path)
    d.start()
    request = request_of(d.store, RUN, "review")
    deny(d.store, RUN, "review", by="sam", note="wrong contact", request=request)
    with pytest.raises(ApprovalDenied):
        d.start()
    assert d.world.rows("outbox") == []
    assert "send" not in d.tools()
    assert run_status(d.store, RUN).status == "denied"


@pytest.mark.parametrize("sdk", SDKS)
def test_the_run_cap_refuses_a_model_turn_before_it_is_sent(tmp_path: Path, sdk: str) -> None:
    d = _sdk(sdk, tmp_path)
    # Turn 0 and the web search fit. Turn 1's reservation does not.
    cap = d.turn + d.search + d.slack
    with pytest.raises(BudgetExceeded):
        d.start(spend_cap=cap)
    assert d.models() == d.models_once[:1]
    status = run_status(d.store, RUN)
    assert status.settled_usd == pytest.approx(d.turn + d.search)
    assert status.settled_usd <= cap and not status.over_cap
    assert status.reserved_usd == 0
    assert d.world.rows("outbox") == []
    # The run does not read done: the block stored what stopped it.
    assert status.status == "failed"
    assert run_report(d.store, RUN)["failed"]["error"] == "BudgetExceeded"


@pytest.mark.parametrize("sdk", SDKS)
def test_the_run_cap_refuses_a_priced_tool_before_it_runs(tmp_path: Path, sdk: str) -> None:
    d = _sdk(sdk, tmp_path)
    # Turn 0 fits. The web search's price does not.
    with pytest.raises(BudgetExceeded):
        d.start(spend_cap=d.turn + d.search / 2)
    assert d.models() == d.models_once[:1]
    assert "company_news" not in d.tools()
    assert run_status(d.store, RUN).settled_usd == pytest.approx(d.turn)


@pytest.mark.parametrize("sdk", SDKS)
def test_the_tenant_cap_counts_every_run_of_the_tenant(tmp_path: Path, sdk: str) -> None:
    d = _sdk(sdk, tmp_path)
    # Each run is under its own cap. The first run's two turns and its search fit under the
    # tenant cap; the second run's first reservation does not.
    one_run = 2 * d.turn + d.search
    assert d.start("email-1", tenant_cap=one_run + d.slack) == f"waiting {d.wait}"
    assert run_status(d.store, "email-1").settled_usd == pytest.approx(one_run)
    calls = d.models()
    with pytest.raises(BudgetExceeded):
        d.start("email-2", tenant_cap=one_run + d.slack)
    # The second run's first turn was refused before the model was called.
    assert d.models() == calls
    assert "email-1" in {row["run_id"] for row in list_runs(d.store, tenant_id="north")}
    assert run_status(d.store, "email-2").settled_usd == 0


def _refused_after(monkeypatch: pytest.MonkeyPatch, d: Any, ready: threading.Event) -> None:
    """Make the call that is refused begin only once ``ready`` is set.

    The SDKs start a turn's calls side by side, so which of them Keel sees first is chance: a
    refusal can end the run before the call beside it began. Each test below names the order
    it is about.
    """

    from keel.runtime.tool_step import _SyncTool

    real, refused = _SyncTool.__call__, d.refused[0].split(":")[1]

    def ordered(self: Any, *args: Any, **kwargs: Any) -> object:
        if self._name == refused:
            assert ready.wait(30), "the call beside the refused one never began"
        return real(self, *args, **kwargs)

    monkeypatch.setattr(_SyncTool, "__call__", ordered)


@pytest.mark.parametrize("sdk", SDKS)
def test_a_tool_outside_the_allow_list_is_refused_before_it_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sdk: str
) -> None:
    from keel.runtime.tool_step import _SyncTool

    d = _sdk(sdk, tmp_path)
    step, system = d.refused
    returned, real = threading.Event(), _SyncTool.__call__

    def noted(self: Any, *args: Any, **kwargs: Any) -> object:
        value = real(self, *args, **kwargs)
        if self._name == d.beside.split(":")[1]:
            returned.set()
        return value

    monkeypatch.setattr(_SyncTool, "__call__", noted)
    _refused_after(monkeypatch, d, returned)
    with pytest.raises(PermissionDenied) as refused:
        d.start(refuse=True)
    assert refused.value.system == system and system in str(refused.value)
    assert step.split(":")[1] not in d.tools()
    assert d.world.rows("outbox") == []
    assert run_status(d.store, RUN).status == "denied"
    report = run_report(d.store, RUN)
    assert [s["name"] for s in report["steps"] if s.get("status") == "denied"] == [step]
    assert f"{step} refused" in render_report(report)
    # Nothing was charged for a refused search. A refused export leaves the search beside it.
    searched = 0 if system == "search" else d.search
    assert report["spend"]["settled_usd"] == pytest.approx(d.turn + searched)


@pytest.mark.parametrize("sdk", SDKS)
def test_a_refused_run_reads_denied_while_a_tool_beside_the_refusal_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sdk: str
) -> None:
    d = _sdk(sdk, tmp_path)
    tool = d.beside.split(":")[1]
    entered, release = threading.Event(), threading.Event()
    # The tool's function holds on its first write to its system until it is released.
    write = "log" if hasattr(d.world, "log") else "add"
    real = getattr(d.world, write)

    def held(name: str, row: dict[str, Any]) -> None:
        if tool in (row.get("tool"), row.get("call")):
            entered.set()
            release.wait(30)
        real(name, row)

    monkeypatch.setattr(d.world, write, held)
    _refused_after(monkeypatch, d, entered)
    refused: list[BaseException] = []

    def start() -> None:
        try:
            d.start(refuse=True)
        except PermissionDenied as error:
            refused.append(error)

    starter = threading.Thread(target=start)
    starter.start()
    assert entered.wait(30)
    try:
        if not d.waits_for_tools:
            starter.join(30)
            assert refused and not starter.is_alive()
        if not d.block_waits:
            # The refusal ended the run while the tool beside it still runs.
            wait_until(lambda: run_status(d.store, RUN).status == "denied", timeout=30)
            assert d.tools().count(tool) == 0
    finally:
        release.set()
    starter.join(30)
    assert refused and not starter.is_alive()
    # The tool stores its result and its bill when it returns, after the run ended.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        steps = {s["name"]: s.get("status") for s in run_report(d.store, RUN)["steps"]}
        if steps.get(d.beside) == "done":
            break
        time.sleep(0.02)
    assert steps[d.beside] == "done"
    assert d.tools().count(tool) == 1
    status = run_status(d.store, RUN)
    searched = d.search if tool == "company_news" else 0
    assert status.status == "denied" and status.reserved_usd == 0
    assert status.settled_usd == pytest.approx(d.turn + searched)


@pytest.mark.parametrize("sdk", SDKS)
def test_a_tool_call_that_begins_after_the_refusal_ended_the_run_does_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sdk: str
) -> None:
    from keel.runtime.tool_run import tool_run
    from keel.runtime.tool_step import _SyncTool

    d = _sdk(sdk, tmp_path)
    tool = d.beside.split(":")[1]
    begun, finished = threading.Event(), threading.Event()
    outcome: list[object] = []
    real = _SyncTool.__call__

    def until(done: Any) -> None:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not done():
            time.sleep(0.01)

    def late(self: Any, *args: Any, **kwargs: Any) -> object:
        if self._name != tool:
            return real(self, *args, **kwargs)
        # The SDK handed the call to its thread. Keel sees it begin only after the refusal.
        begun.set()
        if d.block_waits:
            # LangGraph's tool node waits for it inside the block: begin once the denial
            # is stored.
            until(lambda: "denied" in [s.get("status") for s in run_report(d.store, RUN)["steps"]])
        else:
            # Begin once the refusal has ended the block this thread was started in.
            block = tool_run.get()
            until(lambda: block is not None and block.ended)
        try:
            value = real(self, *args, **kwargs)
            outcome.append("ran")
            return value
        except Exception as error:
            outcome.append(error)
            raise
        finally:
            finished.set()

    monkeypatch.setattr(_SyncTool, "__call__", late)
    # An SDK that cancels the turn's other calls would never start one still waiting its turn.
    _refused_after(monkeypatch, d, begun)
    with pytest.raises(PermissionDenied):
        d.start(refuse=True)
    assert finished.wait(30)
    status = run_status(d.store, RUN)
    steps = {s["name"]: s.get("status") for s in run_report(d.store, RUN)["steps"]}
    if d.block_waits:
        # The block is still open, as for a loop that caught the refusal: the call runs once
        # and is billed once.
        assert outcome == ["ran"] and d.tools().count(tool) == 1
        assert steps[d.beside] == "done"
    else:
        # The call does not start: its function never runs and nothing is billed for it.
        assert [type(error).__name__ for error in outcome] == ["BlockClosed"]
        assert tool not in d.tools() and d.beside not in steps
    searched = d.search if tool == "company_news" and d.block_waits else 0
    assert status.status == "denied" and status.reserved_usd == 0
    assert status.settled_usd == pytest.approx(d.turn + searched)


@pytest.mark.parametrize("sdk", SDKS)
def test_the_report_lists_each_turn_each_tool_the_approval_and_the_spend(
    tmp_path: Path, sdk: str
) -> None:
    d = _sdk(sdk, tmp_path)
    d.start()
    _approve(d)
    assert d.start() == d.answer

    report = run_report(d.store, RUN)
    assert report["status"] == "done"

    def kind(name: str) -> str:
        return "tool" if name.startswith("tool:") else "approval" if name == d.wait else "model"

    # Each tool call is named by the id the model gave it.
    found = [(step["name"], step["kind"], step.get("status")) for step in report["steps"]]
    assert sorted(found) == sorted((name, kind(name), "done") for name in d.steps)
    # The three reads of the first turn may run side by side; the rest come in order.
    assert found[0][0] == d.steps[0] and [f[0] for f in found[4:]] == d.steps[4:]
    assert report["spend"]["settled_usd"] == pytest.approx(d.done_usd)
    assert report["spend"]["reserved_usd"] == 0
    assert report["spend"]["spend_cap"] == 0.5
    text = render_report(report)
    assert f"**{d.steps[6]}** (tool send): done." in text
    assert "approved by sam" in text and f"sam approved {d.wait}" in text

    # Every turn and tool has its tries, and the tries add up to the settled spend.
    worked = [s for s in report["steps"] if s["kind"] in ("model", "tool")]
    assert all(len(step["attempts"]) >= 1 for step in worked)
    turns = [s for s in worked if s["kind"] == "model"]
    assert all(s["attempts"][0]["charge_usd"] > 0 and s.get("model") for s in turns)
    assert [s for s in worked if s["kind"] == "tool" and s["attempts"][-1]["charge_usd"]]
    charged = sum(t["charge_usd"] for step in worked for t in step["attempts"])
    assert charged == pytest.approx(report["spend"]["settled_usd"])


@pytest.mark.parametrize(
    ("sdk", "crash"),
    [
        pytest.param("pydantic_ai", "", id="pydantic_ai"),
        # Dies inside the model call that follows the stored send.
        pytest.param("pydantic_ai", "model", id="pydantic_ai-in-the-next-turn"),
        pytest.param("langgraph", "", id="langgraph"),
        pytest.param("openai_agents", "", id="openai_agents"),
    ],
)
def test_a_kill_after_the_send_then_a_restart_sends_one_email_and_repeats_nothing(
    tmp_path: Path, sdk: str, crash: str
) -> None:
    d = _sdk(sdk, tmp_path)
    waiting = d.process()
    assert waiting.returncode == 0, waiting.stderr
    assert d.wait in waiting.stdout
    asked = request_of(d.store, RUN)
    if sdk != "langgraph":
        assert f"--request {asked}" in waiting.stdout
    assert d.process("--approve", "sam").returncode == 1  # no request id: refused
    assert d.process("--approve", "sam", "--request", asked).returncode == 0

    # The email leaves, and the process dies before Keel has stored the tool's result.
    killed = d.process(crash=crash or d.after_send)
    assert killed.returncode == d.killed_rc, killed.stderr
    assert len(d.world.rows("outbox")) == 1
    assert d.models() == d.models_once[: 3 if crash else 2]
    assert run_status(d.store, RUN).status == "running"

    # The dead process's hold on its step lasts as long as its lease, which the test ends here.
    expire_leases(d.store, RUN)
    again = d.process()
    assert again.returncode == 0, again.stdout + again.stderr
    assert d.answer in again.stdout
    assert len(d.world.rows("outbox")) == 1
    assert len(d.world.rows("notes")) == 1
    # No finished turn or tool ran twice: the restart asked the mail system (``reconcile``) and
    # did not send. Only the turn the process died in is called again.
    assert sorted(d.tools()) == d.tools_once
    called = Counter(d.models())
    assert sorted(called) == d.models_once
    assert [turn for turn, n in called.items() if n > 1] == ([d.models_once[2]] if crash else [])
    status = run_status(d.store, RUN)
    assert status.status == "done"
    assert status.settled_usd == pytest.approx(d.done_usd)
    assert status.reserved == 0


@pytest.mark.parametrize("sdk", SDKS)
def test_a_guarded_model_takes_a_task_name_and_stores_the_input(tmp_path: Path, sdk: str) -> None:
    from keel.runtime.control import recorded_task

    pytest.importorskip(_PACKAGES[sdk])
    guarded_model = importlib.import_module(f"keel.integrations.{sdk}").guarded_model
    if sdk == "pydantic_ai":
        from pydantic_ai.models.function import FunctionModel

        inner, priced = FunctionModel(lambda m, i: None, model_name="claude-haiku-5-5"), {}
    elif sdk == "langgraph":
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        inner, priced = FakeListChatModel(responses=["ok"]), {"priced_as": "claude-haiku-5-5"}
    else:
        inner, priced = object(), {"priced_as": "gpt-5-mini"}
    store = str(tmp_path / "s.sqlite")
    with guarded_model(
        inner, store=store, run_id="g1", spend_cap=1.0, task="review", input={"pr": 7}, **priced
    ):
        pass
    stored = recorded_task(store, "g1")
    assert stored is not None and (stored["name"], stored["input"]) == ("review", {"pr": 7})


@pytest.mark.parametrize("module", sorted(_EXTRAS))
def test_the_adapters_share_one_shape(module: str) -> None:
    pytest.importorskip(_EXTRAS[module][0])
    adapter = importlib.import_module(module)
    assert sorted(adapter.__all__) == sorted(INTEGRATIONS[module.removeprefix("keel.")])
    model = inspect.signature(adapter.guarded_model).parameters
    first, *rest = model.values()
    assert first.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert [p.name for p in rest if p.name in _SHARED] == list(_SHARED)
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in rest)
    for required in ("store", "run_id", "spend_cap"):
        assert model[required].default is inspect.Parameter.empty
    tool = inspect.signature(adapter.guarded_tool).parameters
    assert tool["approval"].kind is inspect.Parameter.KEYWORD_ONLY
    assert tool["approval"].default is None
    assert tool["options"].kind is inspect.Parameter.VAR_KEYWORD
    # The model is a ``with`` block.
    assert hasattr(adapter.KeelModel, "__enter__") and hasattr(adapter.KeelModel, "__exit__")
    assert adapter.guarded_model.__annotations__["return"] == "KeelModel"


@pytest.mark.parametrize("async_tool", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("sdk", ["pydantic_ai", "openai_agents"])
def test_one_tool_called_twice_in_a_turn_replays_by_call_id(
    tmp_path: Path, sdk: str, async_tool: bool
) -> None:
    """The SDK runs a turn's tool calls side by side, so which comes first is not fixed. Each
    is keyed by its call id, so a second start replays both and runs neither again."""

    pytest.importorskip(_PACKAGES[sdk])
    store = str(tmp_path / "keel.sqlite")
    ran: list[str] = []

    def lookup(q: str) -> str:
        """Look up q."""
        ran.append(q)
        return f"found {q}"

    async def lookup_async(q: str) -> str:
        """Look up q."""
        return lookup(q)

    tool = lookup_async if async_tool else lookup

    def start() -> str:
        if sdk == "pydantic_ai":
            from pydantic_ai import Agent
            from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
            from pydantic_ai.models.function import FunctionModel

            from keel.integrations.pydantic_ai import guarded_model, guarded_tool

            def reply(messages, info) -> ModelResponse:
                if not any(isinstance(message, ModelResponse) for message in messages):
                    return ModelResponse(
                        parts=[
                            ToolCallPart("lookup", {"q": q}, tool_call_id=f"call_{q}") for q in "ab"
                        ]
                    )
                return ModelResponse(parts=[TextPart("done")])

            inner = FunctionModel(reply, model_name="claude-haiku-5-5")
            with guarded_model(inner, store=store, run_id="r", spend_cap=1.0) as model:
                agent = Agent(model, tools=[guarded_tool(tool, name="lookup")])
                return asyncio.run(agent.run("go")).output
        from agents import Agent, Usage
        from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call

        from keel.integrations.openai_agents import guarded_model, guarded_tool, run_agent

        usage = Usage(requests=1, input_tokens=100, output_tokens=10, total_tokens=110)
        calls = [function_call("lookup", {"q": q}, call_id=f"call_{q}") for q in "ab"]
        inner = ScriptedModel(
            [
                ModelStep(output=calls, usage=usage),
                ModelStep(output=[assistant_message("done")], usage=usage),
            ]
        )
        with guarded_model(
            inner, store=store, run_id="r", spend_cap=1.0, priced_as="gpt-5-mini"
        ) as model:
            agent = Agent(name="a", model=model, tools=[guarded_tool(tool, name="lookup")])
            return str(asyncio.run(run_agent(agent, "go")).final_output)

    assert start() == "done"
    assert sorted(ran) == ["a", "b"]
    assert start() == "done"
    assert sorted(ran) == ["a", "b"]
    turns = ["turn-0", "turn-1"] if sdk == "pydantic_ai" else ["chat:0", "chat:1"]
    names = sorted(step["name"] for step in run_report(store, "r")["steps"])
    assert names == sorted(["tool:lookup:id-call_a", "tool:lookup:id-call_b", *turns])


@pytest.mark.parametrize("sdk", ["pydantic_ai", "openai_agents"])
async def test_a_streamed_run_is_refused_before_the_model_is_called(
    tmp_path: Path, sdk: str
) -> None:
    d = _sdk(sdk, tmp_path)
    with pytest.raises(NotImplementedError, match="does not stream") as refused:
        if sdk == "pydantic_ai":
            model = d.ex.tenant_model(d.ex.scripted_model(d.world), store=d.store, run_id=RUN)
            with model:
                async with d.ex.build_agent(model, d.world).run_stream(d.ex.PROMPT):
                    pass
        else:
            from agents import Agent, Runner

            from keel.integrations.openai_agents import guarded_model

            with guarded_model(
                d.ex.scripted_model(d.world),
                store=d.store,
                run_id=RUN,
                spend_cap=1.0,
                priced_as="gpt-5-mini",
            ) as model:
                streamed = Runner.run_streamed(Agent(name="a", model=model), "hello")
                async for _event in streamed.stream_events():
                    pass
    # The error the wrapped clients raise for a stream, so ``except KeelError`` matches it.
    assert isinstance(refused.value, StreamRefused)
    # The message names the limit and what to call.
    assert "reserves a model turn's cost before the call" in str(refused.value)
    assert ("agent.run()" if sdk == "pydantic_ai" else "Runner.run") in str(refused.value)
    assert d.models() == []
    status = run_status(d.store, RUN)
    assert (status.status, status.settled_usd) == ("failed", 0)


@pytest.mark.parametrize("sdk", ["langgraph", "openai_agents"])
def test_a_model_with_no_name_needs_priced_as(tmp_path: Path, sdk: str) -> None:
    d = _sdk(sdk, tmp_path)
    guarded_model = importlib.import_module(f"keel.integrations.{sdk}").guarded_model
    inner = (
        d.ex.ScriptedChat(systems=d.world) if sdk == "langgraph" else d.ex.scripted_model(d.world)
    )
    # ``UnknownPrice``, as for a name the price table lacks, and still a ``ValueError``.
    with pytest.raises(UnknownPrice, match="priced_as") as unpriced:
        guarded_model(inner, store=d.store, run_id="n", spend_cap=1.0)
    assert isinstance(unpriced.value, ValueError)


# --- Pydantic AI only ----------------------------------------------------------------------------


async def test_compaction_and_batches_through_the_model_are_refused(tmp_path: Path) -> None:
    d = _sdk("pydantic_ai", tmp_path)
    model = d.ex.tenant_model(d.ex.scripted_model(d.world), store=d.store, run_id=RUN)
    try:
        with pytest.raises(NotImplementedError, match="no spend reservation"):
            await model.compact_messages(None)
        with pytest.raises(NotImplementedError, match="no spend reservation"):
            await model.batch_create([])
    finally:
        model.close()
    assert d.models() == []


def test_a_tool_that_takes_a_run_context_is_refused_when_it_is_made() -> None:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import RunContext

    from keel.integrations.pydantic_ai import guarded_tool

    def read(ctx: RunContext[None], contact_id: str) -> str:
        """Read."""
        return contact_id

    with pytest.raises(ValueError, match="plain function"):
        guarded_tool(read, system="crm")


def test_a_real_pydantic_ai_response_reads_as_text() -> None:
    messages = pytest.importorskip("pydantic_ai.messages")
    response = messages.ModelResponse(parts=[messages.TextPart("All good.")])
    content = messages.ModelMessagesTypeAdapter.dump_json([response]).decode()
    result = _turn_result({"content": content})
    assert isinstance(result, dict) and result["content"] == "All good."


# --- LangGraph only ------------------------------------------------------------------------------


def test_a_crash_between_model_turns_replays_the_finished_ones(tmp_path: Path) -> None:
    d = _sdk("langgraph", tmp_path)
    crashed = d.process(crash="before-model-1")
    assert crashed.returncode == 70, crashed.stderr
    before = d.world.calls()
    assert sorted(before) == ["company_news", "model:0", "past_threads", "read_contact"]
    expire_leases(d.store, RUN)
    assert d.process().stdout.strip() == f"waiting {d.wait}"
    assert d.world.calls() == [*before, "model:1"]


def test_the_langgraph_example_runs_again_in_the_folder_it_finished_in(tmp_path: Path) -> None:
    pytest.importorskip("langchain_core")
    argv = ["-m", "examples.integrations.langgraph_email", "--dir", str(tmp_path)]
    first, again = (_run(argv, dict(os.environ)) for _ in range(2))
    assert first.returncode == 0 and "sam approved the email" in first.stdout, first.stderr
    assert again.returncode == 0, again.stderr
    assert "sam approved the email" not in again.stdout
    assert "emails in the outbox: 1" in again.stdout


class _Crash(BaseException):
    """Stands in for a dead process: nothing catches it, and Keel stores no result."""


_THREAD = {"configurable": {"thread_id": "r"}}


def _two_lookups(d: Any, saver: Any, *, crash: bool, by_call_id: bool, async_tool: bool = False):
    """An agent that calls ``lookup`` in two turns, on a LangGraph checkpointer.

    ``by_call_id`` makes the tool with ``guarded_tool``, which keys a call by the model's
    tool-call id. Without it the tool is a bare ``durable_tool``, keyed by its place.
    """

    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage

    from keel.integrations.langgraph import guarded_model, guarded_tool

    def lookup(q: str) -> str:
        """Look up q."""
        d.world.called(f"lookup:{q}")
        if crash and q == "b":
            raise _Crash()
        return f"found {q}"

    async def lookup_async(q: str) -> str:
        """Look up q."""
        return lookup(q)

    def turn(index: int, q: str) -> AIMessage:
        call = {"name": "lookup", "args": {"q": q}, "id": f"call-{index}"}
        return AIMessage(content="", tool_calls=[call])

    model = guarded_model(
        d.ex.ScriptedChat(
            systems=d.world, turns=[turn(0, "a"), turn(1, "b"), AIMessage(content="done")]
        ),
        store=d.store,
        run_id="r",
        spend_cap=1.0,
        priced_as="claude-haiku-5-5",
    )
    tool = (
        guarded_tool(lookup_async if async_tool else lookup, name="lookup")
        if by_call_id
        else durable_tool(lookup, store=d.store, run_id="r")
    )
    return create_agent(model, [tool], checkpointer=saver), model


@pytest.mark.parametrize("by_call_id", [False, True], ids=["positional", "guarded"])
def test_a_langgraph_checkpoint_resume_works_with_a_guarded_tool(
    tmp_path: Path, by_call_id: bool
) -> None:
    """A bare ``durable_tool`` is keyed by its place: LangGraph skips the finished first lookup,
    so Keel would count the second as the first, and refuses it rather than hand back the first
    lookup's result. ``guarded_tool`` keys each call by the model's tool-call id."""

    d = _sdk("langgraph", tmp_path)
    from langgraph.checkpoint.memory import InMemorySaver

    saver = InMemorySaver()
    agent, model = _two_lookups(d, saver, crash=True, by_call_id=by_call_id)
    with pytest.raises(_Crash), model:
        agent.invoke({"messages": [("user", "go")]}, _THREAD)
    expire_leases(d.store, "r")
    agent, model = _two_lookups(d, saver, crash=False, by_call_id=by_call_id)
    calls = ["model:0", "lookup:a", "model:1", "lookup:b"]
    if not by_call_id:
        with pytest.raises(StepMismatch):
            agent.invoke(None, _THREAD)
        model.close()
        assert d.world.calls() == calls
        return
    with model:
        state = agent.invoke(None, _THREAD)
    assert state["messages"][-1].content == "done"
    # The crashed lookup ran again (it has no reconcile). Nothing finished was repeated.
    assert d.world.calls() == [*calls, "lookup:b", "model:2"]
    report = run_report(d.store, "r")
    assert report["status"] == "done"
    assert [step["name"] for step in report["steps"]] == [
        "turn-0",
        "tool:lookup:id-call-0",
        "turn-1",
        "tool:lookup:id-call-1",
        "turn-2",
    ]


@pytest.mark.parametrize(
    ("async_graph", "async_tool"),
    [(False, False), (True, False), (True, True)],
    ids=["invoke", "ainvoke", "ainvoke-async-tool"],
)
async def test_a_finished_graph_started_again_from_its_checkpoint_calls_nothing(
    tmp_path: Path, async_graph: bool, async_tool: bool
) -> None:
    d = _sdk("langgraph", tmp_path)
    from langgraph.checkpoint.memory import InMemorySaver

    async def start() -> Any:
        agent, model = _two_lookups(
            d, InMemorySaver(), crash=False, by_call_id=True, async_tool=async_tool
        )
        with model:
            if async_graph:
                return await agent.ainvoke({"messages": [("user", "go")]}, _THREAD)
            return agent.invoke({"messages": [("user", "go")]}, _THREAD)

    assert (await start())["messages"][-1].content == "done"
    calls = d.world.calls()
    assert calls == ["model:0", "lookup:a", "model:1", "lookup:b", "model:2"]
    # A second process, the same thread and run, the graph started from the top again.
    assert (await start())["messages"][-1].content == "done"
    assert d.world.calls() == calls


def test_a_stream_makes_one_capped_call_and_a_reply_keeps_only_its_text(tmp_path: Path) -> None:
    d = _sdk("langgraph", tmp_path)
    from langchain_core.messages import AIMessage

    from keel.integrations.langgraph import guarded_model

    tokens = {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200}
    blocks = [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "Hello."}]
    turns = [AIMessage(content="Hello there.", usage_metadata=tokens), AIMessage(content=blocks)]
    with guarded_model(
        d.ex.ScriptedChat(systems=d.world, turns=turns),
        store=d.store,
        run_id="s",
        spend_cap=1.0,
        priced_as="claude-haiku-5-5",
    ) as model:
        chunks = list(model.stream("hi"))
        assert [chunk.content for chunk in chunks if chunk.content] == ["Hello there."]
        assert d.models() == ["model:0"]
        assert run_status(d.store, "s").settled_usd == pytest.approx(
            (1000 * 0.10 + 200 * 0.50) / 1_000_000
        )
        assert [step["name"] for step in run_report(d.store, "s")["steps"]] == ["turn-0"]
        # A reply keeps its text and tool calls and drops other blocks.
        assert model.invoke([("user", "hi"), ("ai", "Hello there."), ("user", "more")]).content == (
            "Hello."
        )


def test_an_adapter_turn_pays_for_cache_writes_and_never_settles_on_zeros(tmp_path: Path) -> None:
    d = _sdk("langgraph", tmp_path)
    from langchain_core.messages import AIMessage

    from keel.integrations.langgraph import guarded_model

    # A million tokens written to the 1-hour cache: twice the input price of Sonnet 4.5.
    written = {
        "input_tokens": 1_000_000,
        "output_tokens": 10,
        "total_tokens": 1_000_010,
        "input_token_details": {"cache_creation": 0, "ephemeral_1h_input_tokens": 1_000_000},
    }
    # What an SDK fills in for a reply that reported no usage.
    zeros = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for run_id, tokens in (("cached", written), ("zeros", zeros)):
        with guarded_model(
            d.ex.ScriptedChat(
                systems=d.world, turns=[AIMessage(content="Hi.", usage_metadata=tokens)]
            ),
            store=d.store,
            run_id=run_id,
            spend_cap=10.0,
            priced_as="claude-sonnet-4-5",
        ) as model:
            model.invoke("hi")
    assert run_status(d.store, "cached").settled_usd == pytest.approx(6.00015)
    # The zeros are no measurement: the turn cost its estimate, and the report says why.
    assert run_status(d.store, "zeros").settled_usd > 0.01
    turn = run_report(d.store, "zeros")["steps"][0]["attempts"][-1]
    assert "token counts no call can have" in turn["usage_problem"]


def test_an_adapter_turn_pays_a_tenth_for_what_claude_read_from_the_cache(tmp_path: Path) -> None:
    d = _sdk("langgraph", tmp_path)
    from langchain_core.messages import AIMessage

    from keel.integrations.langgraph import guarded_model

    # A million input tokens, all read from the cache.
    read = {
        "input_tokens": 1_000_000,
        "output_tokens": 10,
        "total_tokens": 1_000_010,
        "input_token_details": {"cache_read": 1_000_000},
    }
    # Sonnet 4.5 at $3 in: $0.30 for the reads. GPT-5 mini at $0.25 in: $0.025, the cached
    # price OpenAI lists for it.
    for run_id, priced_as, owed in (
        ("claude", "claude-sonnet-4-5", 0.30015),
        ("other", "gpt-5-mini", 0.02502),
    ):
        with guarded_model(
            d.ex.ScriptedChat(
                systems=d.world, turns=[AIMessage(content="Hi.", usage_metadata=read)]
            ),
            store=d.store,
            run_id=run_id,
            spend_cap=10.0,
            priced_as=priced_as,
        ) as model:
            model.invoke("hi")
        assert run_status(d.store, run_id).settled_usd == pytest.approx(owed)


def test_checked_counts_reads_an_sdk_s_cache_split() -> None:
    from keel.llm.adapters import checked_counts
    from keel.llm.types import Completion

    # 5-minute writes cost 1.25 times the input price, 1-hour writes twice.
    turn = checked_counts(
        Completion("ok", input_tokens=3_000, output_tokens=0),
        "claude-sonnet-4-5",
        replied=False,
        cache_writes=(2_000, 1_000),
    )
    assert turn.priced_usd == pytest.approx((3_000 * 3 + 2_000 * 3 * 0.25 + 1_000 * 3) / 1e6)
    plain = checked_counts(
        Completion("ok", input_tokens=10, output_tokens=2), "claude-sonnet-4-5", replied=True
    )
    assert (plain.priced_usd, plain.usage_problem, plain.input_tokens) == (None, None, 10)
    missing = checked_counts(Completion("ok"), "claude-sonnet-4-5", replied=True)
    assert (missing.usage_problem, missing.input_tokens) == (None, None)


def _openai_client(api: str, used: dict[str, int], details: dict[str, Any]) -> Any:
    """The real ``AsyncOpenAI``, its every request answered with this usage by a function."""

    import openai

    http = openai.DefaultAsyncHttpxClient
    lib = importlib.import_module(http.__mro__[1].__module__.split(".")[0])
    into, out = used["input"], used["output"]
    total = {"total_tokens": into + out}
    chat = {
        "id": "c",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-6-luna",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hello"},
            }
        ],
        "usage": {
            "prompt_tokens": into,
            "completion_tokens": out,
            "prompt_tokens_details": details,
            **total,
        },
    }
    said = {"type": "output_text", "text": "hello", "annotations": []}
    message = {"type": "message", "id": "m", "role": "assistant", "status": "completed"}
    responses = {
        "id": "r",
        "object": "response",
        "created_at": 1,
        "model": "gpt-6-luna",
        "status": "completed",
        "output": [{**message, "content": [said]}],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": into,
            "output_tokens": out,
            "input_tokens_details": details,
            "output_tokens_details": {"reasoning_tokens": 0},
            **total,
        },
    }
    body = chat if api == "chat" else responses
    return openai.AsyncOpenAI(
        api_key="k",
        max_retries=0,
        http_client=http(transport=lib.MockTransport(lambda _: lib.Response(200, json=body))),
    )


def _agents_model(api: str, used: dict[str, int], details: dict[str, Any]) -> Any:
    """The Agents SDK's own ``gpt-6-luna`` for ``api``, answered with this usage by a function."""

    pytest.importorskip("agents")
    from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
    from agents.models.openai_responses import OpenAIResponsesModel

    client = _openai_client(api, used, details)
    made = OpenAIChatCompletionsModel if api == "chat" else OpenAIResponsesModel
    return made(model="gpt-6-luna", openai_client=client)


_WRITTEN = {"cached_tokens": 0, "cache_write_tokens": 100_000}


@pytest.mark.parametrize(
    ("api", "details", "owed"),
    [
        ("chat", {}, 0.010005),
        ("chat", {"cached_tokens": 100_000}, 0.001005),
        ("chat", _WRITTEN, 0.012505),
        ("responses", {"cached_tokens": 100_000}, 0.001005),
        ("responses", _WRITTEN, 0.012505),
        (
            "responses",
            {
                **_WRITTEN,
                "cache_write_tokens_details": {"ttl_30m_tokens": 0, "ttl_12h_tokens": 100_000},
            },
            0.025005,
        ),
    ],
    ids=["plain", "read", "write", "responses-read", "responses-write", "responses-12-hours"],
)
def test_an_agents_sdk_turn_is_charged_the_cache_prices(
    tmp_path: Path, api: str, details: dict[str, Any], owed: float
) -> None:
    # 100,000 input tokens of gpt-6-luna at $0.10 a million: reads at $0.01, writes at $0.125
    # for 30 minutes and $0.25 for 12 hours.
    inner = _agents_model(api, {"input": 100_000, "output": 10}, details)
    from agents import Agent, set_tracing_disabled

    from keel.integrations.openai_agents import guarded_model, run_agent

    set_tracing_disabled(True)
    store = str(tmp_path / "k.sqlite")
    with guarded_model(inner, store=store, run_id="r", spend_cap=1.0) as model:
        asyncio.run(run_agent(Agent(name="a", model=model), "hi"))
    assert run_status(store, "r").settled_usd == pytest.approx(owed)


_HALF_DAY = {"ttl": "12h"}


@pytest.mark.parametrize(
    ("api", "settings", "owed"),
    [
        ("chat", {}, 0.012505),
        ("responses", {}, 0.012505),
        ("responses", {"openai_prompt_cache_options": {"ttl": "30m"}}, 0.012505),
        ("responses", {"openai_prompt_cache_options": _HALF_DAY}, 0.025005),
        ("responses", {"openai_prompt_cache_options": {**_HALF_DAY, "mode": "explicit"}}, 0.025005),
        ("responses", {"extra_body": {"prompt_cache_options": _HALF_DAY}}, 0.025005),
        ("responses", {"cache": "12h"}, 0.025005),
        # Pydantic AI asks OpenAI for its 30-minute cache here: it has none for 1 hour.
        ("responses", {"cache": "1h"}, 0.012505),
    ],
)
def test_a_pydantic_ai_turn_pays_for_the_openai_cache_it_asked_for(
    tmp_path: Path, api: str, settings: dict[str, Any], owed: float
) -> None:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from keel.integrations.pydantic_ai import guarded_model

    # 100,000 tokens of gpt-6-luna written to a cache: $0.125 a million for 30 minutes, $0.25
    # for 12 hours. Pydantic AI drops the reply's own split.
    twelve = owed > 0.02
    split = {"ttl_30m_tokens": 0 if twelve else 100_000, "ttl_12h_tokens": 100_000 * twelve}
    details = {**_WRITTEN, "cache_write_tokens_details": split}
    client = _openai_client(api, {"input": 100_000, "output": 10}, details)
    made = OpenAIChatModel if api == "chat" else OpenAIResponsesModel
    inner = made("gpt-6-luna", provider=OpenAIProvider(openai_client=client))
    store = str(tmp_path / "k.sqlite")
    with guarded_model(inner, store=store, run_id="r", spend_cap=1.0) as model:
        asyncio.run(Agent(model).run("hi", model_settings=settings))
    assert run_status(store, "r").settled_usd == pytest.approx(owed)


@pytest.mark.parametrize(("ttl", "owed"), [("5m", 0.375), ("1h", 0.6)])
def test_a_pydantic_ai_turn_pays_for_the_claude_cache_it_asked_a_gateway_for(
    tmp_path: Path, ttl: str, owed: float
) -> None:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent
    from pydantic_ai.messages import CachePoint
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from keel.integrations.pydantic_ai import guarded_model

    # Claude behind an OpenAI-shaped gateway: $3.75 a million for 5 minutes, $6 for 1 hour.
    client = _openai_client("chat", {"input": 100_000, "output": 10}, _WRITTEN)
    inner = OpenAIChatModel("anthropic/claude", provider=OpenAIProvider(openai_client=client))
    store = str(tmp_path / "k.sqlite")
    with guarded_model(
        inner, store=store, run_id="r", spend_cap=9.0, priced_as="claude-sonnet-4-5"
    ) as model:
        asyncio.run(Agent(model).run(["hi", CachePoint(ttl=ttl)]))
    assert run_status(store, "r").settled_usd == pytest.approx(owed + 0.00015)


_LONG_BLOCK = {
    "type": "text",
    "text": "hi",
    "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "12h"},
}


@pytest.mark.parametrize(
    ("priced_as", "name", "content", "options", "owed"),
    [
        ("gpt-6-luna", "cache_creation", "hi", {}, 0.012505),
        ("gpt-6-luna", "flex_cache_creation", "hi", {}, 0.012505),
        ("gpt-6-luna", "cache_creation", "hi", {"prompt_cache_options": _HALF_DAY}, 0.025005),
        ("gpt-6-luna", "cache_creation", [_LONG_BLOCK], {}, 0.025005),
        ("gpt-6-luna", "flex_cache_read", "hi", {}, 0.001005),
        # A Claude reply that does not split its writes stays at the 1-hour rate.
        ("claude-sonnet-4-5", "cache_creation", "hi", {}, 0.60015),
    ],
    ids=["30-minutes", "flex", "12-hours", "12-hour-block", "flex-read", "claude"],
)
def test_a_langgraph_turn_pays_for_the_openai_cache_it_asked_for(
    tmp_path: Path, priced_as: str, name: str, content: Any, options: dict[str, Any], owed: float
) -> None:
    d = _sdk("langgraph", tmp_path)
    from langchain_core.messages import AIMessage, HumanMessage

    from keel.integrations.langgraph import guarded_model

    # What ``ChatOpenAI`` makes of a reply that wrote 100,000 tokens: one count, not split by
    # how long they are kept, under the service tier's name when the reply names a tier.
    usage = {
        "input_tokens": 100_000,
        "output_tokens": 10,
        "total_tokens": 100_010,
        "input_token_details": {name: 100_000},
    }
    reply = AIMessage(content="Hi.", usage_metadata=usage)
    with guarded_model(
        d.ex.ScriptedChat(systems=d.world, turns=[reply, reply]),
        store=d.store,
        run_id="r",
        spend_cap=9.0,
        priced_as=priced_as,
    ) as model:
        model.invoke([HumanMessage(content)], **options)
        assert run_status(d.store, "r").settled_usd == pytest.approx(owed)
        later = [HumanMessage(content), reply, HumanMessage("more")]
        asyncio.run(model.ainvoke(later, **options))
    assert run_status(d.store, "r").settled_usd == pytest.approx(2 * owed)


# --- one question for several kinds of answer ---------------------------------------------------

# The hash 0.2.0 to 0.5.0 stored for the one-message question of ``tests/agent_sdks.py``,
# whatever kind of answer it asked for.
_PLAIN_HASH = {
    "pydantic_ai": "e86df8f582707f5d8500fc9eee4074224a87fd29cbfab54414347215a95c19cb",
    "langgraph": "292c83a1adb442889dceb6e2943316293c592a135c72638a9ad7bd8f7e3a8a3e",
    "openai_agents": "e3da9da37886e9d9f226123668c01ac37a0e8a75f7349e43736f6dc17708ff45",
}
_OTHER_KIND = "another output type or tool_choice"


class _Ask:
    """``ask(name, kinds)`` starts the run ``name`` again, under one SDK and on one backend."""

    def __init__(self, sdk: str, backend: str, folder: Path) -> None:
        self.sdk, self.backend, self.folder = sdk, backend, folder
        self.runs: dict[str, tuple[str, str]] = {}

    def run(self, name: str) -> tuple[str, str]:
        if name not in self.runs:
            self.runs[name] = store_case(self.folder, self.backend, name)
        return self.runs[name]

    def __call__(self, name: str, kinds: Sequence[Any], **options: Any) -> dict[str, Any]:
        store, run_id = self.run(name)
        return agent_sdks.ask(self.sdk, store, list(kinds), run_id=run_id, **options)


@pytest.fixture
def ask(sdk: str, backend: str, tmp_path: Path) -> _Ask:
    pytest.importorskip(_PACKAGES[sdk])
    return _Ask(sdk, backend, tmp_path)


@pytest.mark.parametrize("sdk", SDKS)
def test_the_reservation_counts_the_output_schema(ask: _Ask) -> None:
    large = agent_sdks.output_type("city", **{f"field_{i}": (str, "") for i in range(2_000)})
    with pytest.raises(BudgetExceeded):
        ask("large", [large], cap=0.02)
    assert run_status(*ask.run("large")).charged_usd == 0
    assert ask("small", ["city"], cap=0.02)["sent"] == 1


@pytest.mark.parametrize("sdk", SDKS)
def test_a_turn_keeps_the_hash_older_versions_gave_it_and_replays_in_silence(
    ask: _Ask, caplog: pytest.LogCaptureFixture
) -> None:
    for kind in ("text", "none", "city"):
        made = ask(kind, [kind])
        assert made["hash"] == _PLAIN_HASH[ask.sdk], kind
        assert ask(kind, [kind, kind]) == {**made, "replies": made["replies"] * 2, "sent": 0}
    assert _OTHER_KIND not in caplog.text


@pytest.mark.parametrize("sdk", SDKS)
@pytest.mark.parametrize("kinds", [("text", "none"), ("none", "text")], ids="-".join)
def test_a_stored_reply_that_goes_to_another_kind_of_request_is_logged_once_a_start(
    ask: _Ask, kinds: tuple[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    def said() -> list[str]:
        found = [r.getMessage() for r in caplog.records if _OTHER_KIND in r.getMessage()]
        caplog.clear()
        return found

    made = ask("r", [kinds[0]])
    assert said() == []
    # Only the log changes: the reply is the stored one, and nothing is asked or billed.
    found = ask("r", [kinds[1], *kinds, kinds[1]])
    assert found == {**made, "replies": made["replies"] * 4, "sent": 0}
    (line,) = said()
    assert line.startswith(f"run {ask.run('r')[1]} step {agent_sdks.STEP[ask.sdk]}: ")
    # A turn that does not say its kind, as 0.5.0 and earlier stored it, is replayed in silence.
    store, run_id = ask.run("r")
    with Store(store, policy=None) as db, db.transaction() as conn:
        key = f"{run_id}:{agent_sdks.STEP[ask.sdk]}"
        conn.execute(
            "UPDATE idempotency SET result = replace(result, 'answer_kind', 'x') WHERE key = ?",
            (key,),
        )
    assert ask("r", kinds)["sent"] == 0
    assert said() == []


@pytest.mark.parametrize("sdk", SDKS)
def test_known_limit_the_second_output_type_of_a_question_gets_the_first_ones_reply(
    ask: _Ask, caplog: pytest.LogCaptureFixture
) -> None:
    """The integrations guide and the troubleshooting page say so, and to use a run id for each."""

    made = ask("r", ["city"])
    for kinds in (["city", "age"], ["age"]):
        with pytest.raises(Exception, match=r"(?i)age|retries|json"):
            ask("r", kinds)
        assert _OTHER_KIND in caplog.text
        caplog.clear()
    assert run_status(*ask.run("r")).charged_usd == made["charged_usd"]
    assert ask("another", ["age"])["replies"] == [{"age": 7}]


def _cut_off(store: str, key: str) -> None:
    """Take the turn ``key`` out of the store, as if its process had died before the reply."""

    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))
        conn.execute("DELETE FROM spend WHERE step_key = ?", (key,))


@pytest.mark.parametrize("sdk", SDKS)
def test_a_turn_beside_a_cut_off_one_replays_when_it_comes_first(ask: _Ask) -> None:
    """Two questions asked at once by Keel 0.6 or earlier, which kept no list of them: the process
    died with the second stored and not the first. The second gets its reply. The first may be the
    second with another text, so it is sent only after that."""

    ask("r", ["text", "other"])
    store, run_id = ask.run("r")
    _cut_off(store, f"{run_id}:{agent_sdks.STEP[ask.sdk]}")
    with pytest.raises(StepMismatch, match="ask the ones with a stored reply first"):
        ask("r", ["text", "other"])
    for kinds, sent in ((["other", "text"], 1), (["other", "text"], 0), (["text", "other"], 0)):
        assert ask("r", kinds)["sent"] == sent


class _Refused(Exception):
    """The provider's answer to a request it does not take."""


class _Mailer:
    """An agent under LangGraph that mails once it is told to. Every reply has a tool-call id and
    a text of its own, as a real provider's."""

    def __init__(self, store: str, run_id: str) -> None:
        self.store, self.run_id = store, run_id
        self.mails: list[str] = []

    def start(self, app: Callable[[Any], None], refused: int = 0) -> int:
        """Start the run; the provider refuses request number ``refused``. The requests made."""

        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        from keel.integrations.langgraph import guarded_model

        sent: list[Any] = []

        class Chat(BaseChatModel):
            model_name: str = "gpt-5.4-mini"

            @property
            def _llm_type(self) -> str:
                return "openai"

            def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
                return self.bind(tools=tools, **kwargs)

            def _generate(
                self, messages: Any, stop: Any = None, run_manager: Any = None, **bound: Any
            ) -> ChatResult:
                sent.append(bound)
                if len(sent) == refused:
                    raise _Refused
                new = uuid.uuid4().hex
                call = {"name": "mail", "args": {"to": "ann"}, "id": f"call_{new}"}
                said = AIMessage(
                    content=new,
                    tool_calls=[call] if str(messages[-1].content).startswith("mail") else [],
                    usage_metadata={"input_tokens": 9, "output_tokens": 9, "total_tokens": 18},
                )
                return ChatResult(generations=[ChatGeneration(message=said)])

        with guarded_model(Chat(), store=self.store, run_id=self.run_id, spend_cap=1.0) as model:
            app(model)
        return len(sent)

    def tool(self) -> Any:
        from keel.integrations.langgraph import guarded_tool

        def mail(to: str) -> str:
            """Send the mail."""

            self.mails.append(to)
            return "sent"

        return guarded_tool(mail)

    def talk(self, model: Any, kind: str, prompts: Sequence[str], planner: bool = False) -> None:
        """One conversation. Without ``planner`` every prompt offers the tool, else ``mail``."""

        from langchain_core.messages import HumanMessage

        tool = self.tool()
        history: list[Any] = []
        for prompt in prompts:
            history.append(HumanMessage(prompt))
            offered = model if planner and prompt != "mail" else model.bind_tools([tool])
            schema = {"type": "json_schema", "json_schema": {"name": "Out", "description": kind}}
            asked = offered.bind(response_format=schema)
            while (said := asked.invoke(history)).tool_calls:
                history.append(said)
                history += [tool.invoke({**call, "type": "tool_call"}) for call in said.tool_calls]
            history.append(said)


@pytest.fixture
def mailer(backend: str, tmp_path: Path) -> _Mailer:
    pytest.importorskip("langchain")
    return _Mailer(*store_case(tmp_path, backend, "mailer"))


@pytest.mark.parametrize(
    ("prompts", "planner", "refused"),
    [(["mail"], False, 2), (["plan", "mail"], False, 2), (["plan", "mail"], True, 2)],
    ids=["after the mail", "before the mail", "before the mail, planned without tools"],
)
def test_an_app_that_falls_back_to_a_looser_output_type_mails_once(
    mailer: _Mailer, prompts: list[str], planner: bool, refused: int
) -> None:
    """The strict type is refused in the middle of the conversation, and the app has the looser
    one go through it again. An output type in the request hash would open a second conversation
    here, with a new tool call: the mail would go out twice, on the first start or a later one."""

    def app(model: Any) -> None:
        try:
            mailer.talk(model, "strict", prompts, planner)
        except _Refused:
            mailer.talk(model, "looser", prompts, planner)

    assert mailer.start(app, refused) == len(prompts) + 2
    for _ in range(2):
        assert mailer.start(app) == 0
    assert mailer.mails == ["ann"]


def test_two_output_types_that_change_at_every_start_mail_once(mailer: _Mailer) -> None:
    for start in range(3):

        def app(model: Any, start: int = start) -> None:
            for kind in ("a", "b"):
                mailer.talk(model, f"{kind}, start {start}", ["mail"])

        assert mailer.start(app) == (0 if start else 2)
    assert mailer.mails == ["ann"]


def test_an_output_type_that_changes_and_changes_back_mails_once(mailer: _Mailer) -> None:
    def app(kind: str) -> Callable[[Any], None]:
        return lambda model: mailer.talk(model, kind, ["plan", "mail"])

    with pytest.raises(_Refused):
        mailer.start(app("a"), refused=2)
    assert mailer.start(app("b")) == 2
    for kind in ("a", "b"):
        assert mailer.start(app(kind)) == 0
    assert mailer.mails == ["ann"]


def test_a_changed_prompt_mails_nothing_after_a_kill_left_only_the_second_turn(
    mailer: _Mailer,
) -> None:
    """Two prompts at once in a store of Keel 0.6 or earlier, killed with only the second one's
    reply stored, before its mail. Asked first, the second gets that reply and mails. A changed
    prompt does not count as new there, which would mail a second time."""

    def killed(model: Any) -> None:
        for prompt in ("report", "mail"):
            model.bind_tools([mailer.tool()]).invoke(prompt)

    assert mailer.start(killed) == 2
    _cut_off(mailer.store, f"{mailer.run_id}:turn-0")
    assert mailer.start(lambda model: mailer.talk(model, "a", ["mail"])) == 1
    assert mailer.mails == ["ann"]
    for _ in range(2):
        with pytest.raises(StepMismatch):
            mailer.start(lambda model: mailer.talk(model, "a", ["mail now"]))
    assert mailer.mails == ["ann"]


def test_the_guide_shows_the_offline_fake_the_example_and_its_crash_tests_use(
    tmp_path: Path,
) -> None:
    d = _sdk("langgraph", tmp_path)
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    guide = (_ROOT / "website/content/docs/guides/integrations.mdx").read_text()
    source = (_ROOT / "examples/integrations/langgraph_email.py").read_text()
    assert "../examples/integrations/langgraph_email.py#fake</include>" in guide
    assert "create_agent(model, [...])" in guide and "create_react_agent(" not in guide
    region = source.split("# region fake\n", 1)[1].split("# endregion", 1)[0]
    assert region.startswith("class ScriptedChat(BaseChatModel):")
    assert "def bind_tools" in region and "def _generate" in region
    # LangChain's own fake cannot be bound to tools, which create_agent does.
    with pytest.raises(NotImplementedError):
        FakeListChatModel(responses=["hi"]).bind_tools([])

    # The fake gives a new process the turn its transcript has reached.
    first = d.ex.ScriptedChat(systems=d.world)
    transcript: list[Any] = [("user", d.ex.GOAL)]
    replies = []
    for _turn in range(2):
        replies.append(first.invoke(transcript))
        transcript.append(replies[-1])
    third = d.ex.ScriptedChat(systems=d.world).bind_tools([]).invoke(transcript)
    assert [call["name"] for call in third.tool_calls] == ["log_sent"]
    assert [call["name"] for call in replies[1].tool_calls] == ["send"]
    assert d.world.calls() == ["model:0", "model:1", "model:2"]


def test_an_async_task_function_is_refused_with_what_to_write(
    tmp_path: Path, recwarn: pytest.WarningsRecorder
) -> None:
    """The Agents SDK is async only, so its task function is the one people write ``async``. A
    task function is called, not awaited: the error says so, and nothing is left unawaited."""

    async def research(call: Any) -> str:
        return "never runs"

    with pytest.raises(TypeError, match=r"'research' is async.*asyncio\.run\(") as refused:
        start_run({"research": research}, "research", "r-1", store=tmp_path / "s.sqlite")
    assert "RunResult" not in str(refused.value)
    assert not [w for w in recwarn.list if "never awaited" in str(w.message)]


# --- OpenAI Agents SDK only ----------------------------------------------------------------------


def test_a_reply_keeps_its_text_and_tool_calls_and_drops_a_reasoning_item(tmp_path: Path) -> None:
    d = _sdk("openai_agents", tmp_path)
    from agents import Agent, Usage
    from agents.testing import ModelStep, ScriptedModel, assistant_message
    from openai.types.responses import ResponseReasoningItem

    from keel.integrations.openai_agents import guarded_model, run_agent

    usage = Usage(requests=1, input_tokens=100, output_tokens=10, total_tokens=110)
    thought = ResponseReasoningItem(id="rs_1", summary=[], type="reasoning")
    inner = ScriptedModel([ModelStep(output=[thought, assistant_message("hello")], usage=usage)])
    with guarded_model(
        inner, store=d.store, run_id="run-r", spend_cap=1.0, priced_as="gpt-5-mini"
    ) as model:
        result = asyncio.run(run_agent(Agent(name="a", model=model), "hi"))
    assert result.final_output == "hello"
    assert [item.type for item in result.new_items] == ["message_output_item"]


def _one_tool_agent(
    store: str, tool: Any, priced_as: str = "gpt-5-mini", **options: Any
) -> tuple[Any, Any]:
    """An Agents SDK model that calls ``tool`` once and then answers, and its agent."""

    from agents import Agent, Usage
    from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call

    from keel.integrations.openai_agents import guarded_model, guarded_tool

    usage = Usage(requests=1, input_tokens=100, output_tokens=10, total_tokens=110)

    def turn(call: Any) -> Any:
        asked = not isinstance(call.input, str) and any(
            isinstance(item, dict) and item.get("type") == "function_call_output"
            for item in call.input
        )
        said = assistant_message("done") if asked else function_call("send", {}, call_id="c1")
        return ModelStep(output=[said], usage=usage)

    inner = ScriptedModel([ModelStep.respond(turn) for _ in range(4)])
    model = guarded_model(inner, store=store, run_id="r", spend_cap=1.0, priced_as=priced_as)
    agent = Agent(name="a", model=model, tools=[guarded_tool(tool, name="send", **options)])
    return model, agent


def test_a_responses_only_model_takes_tools_under_the_agents_sdk(tmp_path: Path) -> None:
    """The SDK's model sends the request on the API it is for, so Keel's rule for Chat
    Completions does not refuse it."""

    d = _sdk("openai_agents", tmp_path)
    from keel.integrations.openai_agents import run_agent

    def send() -> str:
        """Send."""
        return "sent"

    model, agent = _one_tool_agent(d.store, send, "gpt-6.1-terra", access="read")
    with model:
        assert asyncio.run(run_agent(agent, "go")).final_output == "done"


def test_a_guarded_tool_outside_the_with_block_raises_and_the_run_does_not_go_on(
    tmp_path: Path,
) -> None:
    """The SDK's default turns a tool's error into text for the model and finishes the run. A
    guarded tool raises instead, as it does under Pydantic AI and LangGraph."""

    d = _sdk("openai_agents", tmp_path)
    from keel.integrations.openai_agents import run_agent

    ran: list[str] = []

    def send() -> str:
        """Send."""
        ran.append("send")
        return "sent"

    model, agent = _one_tool_agent(d.store, send, system="mail", approval="review")
    try:
        with pytest.raises(ValueError, match=r"with guarded_model\(\.\.\.\)"):
            asyncio.run(run_agent(agent, "go"))  # no ``with model:``
    finally:
        model.keel.close()  # no block closed the wrapped client's store and ledger
    assert ran == []
    assert [step["name"] for step in run_report(d.store, "r")["steps"]] == ["chat:0"]


def test_an_error_a_guarded_tool_raises_ends_the_run_and_a_retry_runs_it_again(
    tmp_path: Path,
) -> None:
    d = _sdk("openai_agents", tmp_path)
    from agents import Runner
    from agents.exceptions import UserError

    from keel.integrations.openai_agents import run_agent

    ran: list[str] = []

    def send() -> str:
        """Send."""
        ran.append("send")
        if len(ran) == 1:
            raise ConnectionError("mail timed out")
        return "sent"

    model, agent = _one_tool_agent(d.store, send, system="mail", access="read", retry=True)
    with pytest.raises(ConnectionError, match="mail timed out"), model:
        asyncio.run(run_agent(agent, "go"))
    assert run_status(d.store, "r").status == "failed"
    # ``retry=True``: the next start runs the tool again and the run finishes.
    model, agent = _one_tool_agent(d.store, send, system="mail", access="read", retry=True)
    with model:
        assert asyncio.run(run_agent(agent, "go")).final_output == "done"
    assert ran == ["send", "send"]
    assert run_status(d.store, "r").status == "done"

    # ``Runner.run`` raises the same error inside the SDK's ``UserError``.
    def broken() -> str:
        """Send."""
        raise ConnectionError("mail timed out")

    other = str(tmp_path / "other.sqlite")
    model, agent = _one_tool_agent(other, broken, system="mail")
    with pytest.raises(UserError) as raised, model:
        asyncio.run(Runner.run(agent, "go"))
    assert isinstance(raised.value.__cause__, ConnectionError)
    assert run_status(other, "r").status == "failed"


class _Failed(Exception):
    status_code = 500


def _langgraph_turn(store: str, run_id: str, reply: Any, block: bool) -> tuple[Any, Any]:
    pytest.importorskip("langchain")
    from langchain.agents import create_agent
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from keel.integrations.langgraph import guarded_model

    class Chat(BaseChatModel):
        model_name: str = "claude-haiku-5-5"

        @property
        def _llm_type(self) -> str:
            return "fake"

        def _generate(self, messages: Any, *_args: Any, **_kwargs: Any) -> ChatResult:
            used = {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10}
            said = AIMessage(reply(messages[0].text), usage_metadata=used)
            return ChatResult(generations=[ChatGeneration(message=said)])

    def ask(message: Any) -> str:
        with guarded_model(Chat(), store=store, run_id=run_id, spend_cap=1.0) as model:
            return create_agent(model, []).invoke({"messages": [message]})["messages"][-1].text

    def message(text: str) -> Any:
        return HumanMessage([{"type": "text", "text": text}] if block else text)

    def edit(message: Any, text: str) -> None:
        if block:
            message.content[0]["text"] = text
        else:
            message.content = text

    return ask, (message, edit)


def _pydantic_ai_turn(store: str, run_id: str, reply: Any, block: bool) -> tuple[Any, Any]:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.usage import RequestUsage

    from keel.integrations.pydantic_ai import guarded_model

    def answer(messages: Any, _info: Any) -> ModelResponse:
        asked = messages[0].parts[0].content
        said = reply(asked[0] if block else asked)
        return ModelResponse([TextPart(said)], usage=RequestUsage(input_tokens=5, output_tokens=5))

    def ask(message: Any) -> str:
        with guarded_model(
            FunctionModel(answer),
            store=store,
            run_id=run_id,
            spend_cap=1.0,
            priced_as="claude-haiku-5-5",
        ) as model:
            # ``asyncio.run`` closes its loop; ``run_sync`` leaves one open.
            return asyncio.run(Agent(model).run("go", message_history=[message])).output

    def message(text: str) -> Any:
        return ModelRequest([UserPromptPart([text] if block else text)])

    def edit(message: Any, text: str) -> None:
        if block:
            message.parts[0].content[0] = text
        else:
            message.parts[0].content = text

    return ask, (message, edit)


@pytest.mark.parametrize("block", [False, True], ids=["text", "blocks"])
@pytest.mark.parametrize("turn", [_langgraph_turn, _pydantic_ai_turn], ids=SDKS[1::-1])
def test_a_history_edited_during_a_turn_does_not_change_what_is_sent_again(
    tmp_path: Path, backend: str, turn: Any, block: bool
) -> None:
    """Keel's second try sends the request the turn is stored for, not the edited one."""

    sent: list[str] = []

    def reply(asked: str) -> str:
        sent.append(asked)
        if len(sent) == 1:
            edit(history, "pay invoice 2")
            raise _Failed("try 1")
        return f"paid: {asked}"

    ask, (message, edit) = turn(*store_case(tmp_path, backend, "edited"), reply, block)
    history = message("pay invoice 1")
    assert ask(history) == "paid: pay invoice 1"
    assert sent == ["pay invoice 1"] * 2
    # A restart asks for the first request and gets the reply to it.
    assert ask(message("pay invoice 1")) == "paid: pay invoice 1"
    assert len(sent) == 2
