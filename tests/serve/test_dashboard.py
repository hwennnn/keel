"""The dashboard pages."""

import base64
import contextlib
import hashlib
import html
import json
import os
import re
import sqlite3
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from examples.email_agent import POLICY_FILE, TASKS
from examples.email_agent.demo import seed
from tests.serve_support import _exchange, _post, _served
from tests.support import asked_request, request_of

from keel import (
    ApprovalDenied,
    FakeMessages,
    RunSuspended,
    ToolCall,
    approve,
    cancel_run,
    deny,
    durable_tool,
    pause_run,
    pending_approvals,
    render_report,
    run_report,
    wrap_messages,
)
from keel._clock import utcnow
from keel.api import Step, Tool
from keel.errors import StepMismatch
from keel.llm.fake import FakeLLM, ScriptedTurn
from keel.ops.cli import main as runs_main
from keel.ops.health import check_health
from keel.ops.overview import RunLine, Scan, filter_runs, opened_at, run_lines, scan, tenant_rows
from keel.ops.readmodel import GraphNode, RunGraph, all_run_ids, load_graph
from keel.runtime.run import run
from keel.runtime.status import run_status
from keel.runtime.tasks import Call
from keel.runtime.tool_step import Retry
from keel.serve.page import render_overview, render_runs
from keel.serve.ui.parts import took
from keel.serve.ui.run import RunPage, _href, render_page, run_actions
from keel.serve.ui.trace import build_trace, step_rows, step_title
from keel.serve.ui.waterfall import Axis, render_trace
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.idempotency import Idempotency
from keel.store.readonly import open_readonly
from keel.testing import fake_clock

RUN = "demo-dana"
TOKEN = "s3cret-token"
BEARER = {"Authorization": f"Bearer {TOKEN}"}
# A tile says what its status means when the pointer is on it (``title``).
_TILES = (
    r"<a class='tile' href='[^']*'(?: title='[^']*')?><strong>(\d+)</strong>"
    r"<span class='badge s-(\w+)'"
)


def _seed_run(path) -> None:
    calls = {"n": 0}

    def get_contact(name: str) -> dict[str, str]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("timeout")
        return {"name": name}

    run(
        name="note",
        goal="Email Dana",
        steps=(
            Step(
                "lookup",
                tool="get_contact",
                args={"name": "Dana"},
                system="directory",
                access="read",
                retry=Retry(max_attempts=2),
            ),
            Step("draft"),
        ),
        tools=(Tool("get_contact", get_contact),),
        tool_allow=frozenset({"directory"}),
        store=str(path),
        model=FakeLLM([ScriptedTurn(content="Hello Dana")]),
        run_id=RUN,
        spend_cap=1.0,
        call_cost=0.01,
    )


def _page(store, offset: int = 0) -> RunPage:
    """One page of the run list, as the dashboard reads it."""

    ids = all_run_ids(store)
    chosen = ids[offset : offset + RunPage.limit]
    return RunPage(tuple(run_lines(store, chosen)), len(ids), offset)


def _read(path: str) -> tuple[str, list, RunGraph | None]:
    with open_readonly(path) as store:
        page = _page(store)
        runs = list(page.lines)
        graph = load_graph(store, runs[0].run_id) if runs else None
        return render_page(page, graph), runs, graph


def _schema(path) -> list[tuple[str, str | None]]:
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name"
        )
        return [(str(name), sql) for name, sql in rows.fetchall()]
    finally:
        conn.close()


def _spans(store: Store, *rows: tuple) -> None:
    """Insert spans as ``(span_id, trace_id, parent_id, kind, name, status, detail, ordinal)``."""

    with store.transaction() as conn:
        conn.executemany(
            "INSERT INTO spans(span_id, trace_id, parent_id, kind, name, status, detail, ordinal, "
            "started_ns, ended_ns) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 2)",
            rows,
        )


def _linked(graph: RunGraph, source: str, target: str, kind: str | None = None) -> bool:
    return any(
        edge.source == source and edge.target == target and kind in (None, edge.kind)
        for edge in graph.edges
    )


def test_a_run_has_steps_tools_retry_checkpoint_and_spend(tmp_path) -> None:
    path = tmp_path / "demo.sqlite"
    _seed_run(path)
    with Store(path) as store:
        summary = run_lines(store)
        graph = load_graph(store, RUN)
        page = render_page(_page(store), graph)
    assert [item.run_id for item in summary] == [RUN]
    assert {"run", "step", "tool", "retry", "checkpoint", "spend"} <= {n.kind for n in graph.nodes}
    failed = graph.node(f"span:{RUN}:lookup")
    retry = graph.node(f"span:{RUN}:lookup:retry")
    assert failed is not None and (failed.status, failed.detail) == ("error", "RuntimeError")
    assert retry is not None and (retry.kind, retry.status) == ("retry", "ok")
    assert _linked(graph, failed.id, retry.id, "retry")
    settled = [node for node in graph.nodes if node.kind == "spend" and node.status == "settled"]
    assert len(settled) == 1
    charged = run_status(str(path), RUN, spend_cap=1.0).settled_usd
    assert settled[0].cost_usd == pytest.approx(charged)
    assert summary[0].settled_usd == pytest.approx(charged)
    check = graph.node(f"check:{RUN}:draft")
    assert check is not None and check.status == "completed"
    assert summary[0].status == "done" and graph.node(f"run:{RUN}").status == "done"
    assert [node.name for node in graph.nodes if node.name == "draft" and node.kind == "step"]
    # The page embeds the selected run.
    assert "get_contact" in page and "Email Dana" in page and "Click a block." in page


def test_reading_and_rendering_change_nothing_and_a_finished_run_is_a_normal_spend(
    tmp_path,
) -> None:
    path = tmp_path / "demo.sqlite"
    _seed_run(path)
    with SpendLedger(str(path)) as ledger:
        total = ledger.total()
    with Store(path) as store:
        load_graph(store, RUN)
        run_lines(store)
    with SpendLedger(str(path)) as ledger:
        assert ledger.total() == total
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    schema = _schema(path)
    page, runs, graph = _read(str(path))
    assert "Email Dana" in page
    with open_readonly(str(path)) as store, pytest.raises(sqlite3.OperationalError):
        store._conn.execute("CREATE TABLE dashboard_should_not (id INTEGER)")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert _schema(path) == schema
    spend = graph.spend
    assert (spend.late_billed, spend.late_billed_usd, spend.fenced) == (0, 0, 0)
    assert spend.over_cap is False and spend.reserved_usd == 0
    assert spend.settled_usd == pytest.approx(runs[0].settled_usd)
    assert spend.spend_cap == pytest.approx(1.0)
    # Late bills and fenced calls show only when one happened.
    assert "late bills" not in page and "fenced calls" not in page
    assert "cap $1.00" in page and "over cap" not in page


def _postgres_database(psycopg, prefix: str):
    from postgres_dsn import require_postgres

    admin_dsn = require_postgres()
    admin = psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2)
    name = prefix + hashlib.sha256(os.urandom(8)).hexdigest()[:12]
    admin.execute(f'CREATE DATABASE "{name}"')
    return admin, name, f"{admin_dsn.rpartition('/')[0]}/{name}"


def _public_tables(psycopg, dsn: str) -> list[str]:
    with psycopg.connect(dsn, autocommit=True, connect_timeout=2) as conn:
        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
        ).fetchall()
    return [row[0] for row in rows]


def test_postgres_reads_create_no_tables_and_a_finished_run_is_a_normal_spend() -> None:
    psycopg = pytest.importorskip("psycopg")
    admin, name, dsn = _postgres_database(psycopg, "keel_dash_")
    try:
        with open_readonly(dsn) as reader:
            tables = reader.fetchall("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            assert tables == []
            with pytest.raises(psycopg.Error):
                reader._conn.execute("CREATE TABLE dashboard_should_not (id int)")
        assert _public_tables(psycopg, dsn) == []
        _seed_run(dsn)
        before = _public_tables(psycopg, dsn)
        page, _runs, graph = _read(dsn)
        assert _public_tables(psycopg, dsn) == before
    finally:
        try:
            admin.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = %s AND pid <> pg_backend_pid()",
                (name,),
            )
            admin.execute(f'DROP DATABASE "{name}"')
        finally:
            admin.close()
    spend = graph.spend
    assert (spend.late_billed, spend.fenced, spend.over_cap, spend.settled) == (0, 0, False, 1)
    assert spend.spend_cap == pytest.approx(1.0)
    assert "late bills" not in page and "over cap" not in page


def test_a_marked_late_row_shows_on_the_page(tmp_path) -> None:
    path = tmp_path / "marked.sqlite"
    with SpendLedger(path) as ledger:
        row_id = ledger.reserve(
            run_id="run-m",
            provider="fake",
            model="scripted",
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.30,
            late=True,
        )
        ledger.settle(row_id, input_tokens=0, output_tokens=0, cost_usd=0.30)
    page, _runs, graph = _read(str(path))
    assert graph.spend.late_billed == 1
    assert graph.spend.late_billed_usd == pytest.approx(0.30)
    assert graph.spend.settled_usd == pytest.approx(0.30)
    assert "late bills 1" in page


def test_a_run_id_with_underscore_does_not_take_another_checkpoint(tmp_path) -> None:
    with Store(tmp_path / "runs.sqlite") as store:
        for key, n in (("run_1:step", 1), ("runA1:step", 2), ("100%:done", 3), ("100X:done", 4)):
            Idempotency(store).once(key, lambda conn, n=n: {"n": n})
        for run_id, own in (("run_1", ["step"]), ("100%", ["done"])):
            nodes = load_graph(store, run_id).nodes
            assert [node.name for node in nodes if node.kind == "checkpoint"] == own


def _tool(span_id: str, trace: str, status: str, ordinal: int, detail: str = "") -> tuple:
    return (span_id, trace, "", "tool", "get_contact", status, detail, ordinal)


@pytest.mark.parametrize(
    ("first", "second", "kind", "linked"),
    [
        pytest.param("ok", "ok", "tool", False, id="two-successes"),
        pytest.param("error", "error", "retry", True, id="failed-retry"),
        pytest.param("error", "ok", "retry", True, id="recovered"),
    ],
)
def test_a_call_after_a_failed_one_is_its_retry(
    tmp_path, first: str, second: str, kind: str, linked: bool
) -> None:
    with Store(tmp_path / "retry.sqlite") as store:
        _spans(store, _tool("a", "r", first, 0, "timeout"), _tool("b", "r", second, 1))
        graph = load_graph(store, "r")
        summary = run_lines(store)
    node = graph.node("span:b")
    assert node is not None and (node.kind, node.status) == (kind, second)
    assert _linked(graph, "span:a", "span:b") is linked
    # The run's status follows the latest attempt.
    expected = "failed" if second == "error" else "done"
    assert graph.nodes[0].status == summary[0].status == expected


def test_a_failed_parent_step_stays_an_error_when_a_child_recovers(tmp_path) -> None:
    with Store(tmp_path / "parent.sqlite") as store:
        _spans(
            store,
            ("parent", "run-p", "", "step", "Draft", "error", "", 0),
            ("c1", "run-p", "parent", "tool", "get_contact", "error", "", 1),
            ("c2", "run-p", "parent", "tool", "get_contact", "ok", "", 2),
        )
        graph = load_graph(store, "run-p")
        assert run_lines(store)[0].status == "failed"
    assert graph.node("span:parent").status == "error"
    assert graph.nodes[0].status == "failed"
    assert _linked(graph, "span:c1", "span:c2", "retry")


def test_an_error_past_the_node_cap_still_fails_the_run(tmp_path) -> None:
    with Store(tmp_path / "wide.sqlite") as store:
        rows = [(f"s{i}", "wide", "", "tool", f"call-{i}", "ok", "", i) for i in range(400)]
        _spans(store, *rows, ("bad", "wide", "", "tool", "call-bad", "error", "boom", 400))
        graph = load_graph(store, "wide")
        assert run_lines(store)[0].status == "failed"
        assert "showing 400 of 402 nodes" in render_page(_page(store), graph)
    assert (len(graph.nodes), graph.node_total) == (400, 402)
    assert graph.nodes[0].status == "failed"
    assert "call-bad" not in {node.name for node in graph.nodes}


def test_an_empty_store_has_no_runs_and_a_missing_one_is_refused(tmp_path) -> None:
    with Store(tmp_path / "empty.sqlite") as store:
        assert run_lines(store) == []
        assert load_graph(store, "missing").nodes[0].kind == "run"
        assert load_graph(store, "missing").node("nope") is None
    missing = tmp_path / "missing.sqlite"
    with pytest.raises(FileNotFoundError):
        open_readonly(str(missing))
    assert not missing.exists()


def test_the_run_list_pages_and_says_so(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(RunPage, "limit", 2)
    with Store(tmp_path / "paged.sqlite") as store:
        runs = [(f"s{i}", f"run-{i}", "", "run", f"run-{i}", "ok", "", 0) for i in range(5)]
        _spans(store, *runs)
        page = _page(store)
        nxt = _page(store, offset=2)
    assert [item.run_id for item in page.lines] == ["run-0", "run-1"]
    assert (page.total, page.offset) == (5, 0)
    shown = render_page(page, None)
    assert "showing 2 of 5 runs" in shown and "href='/ui/runs?offset=2'" in shown
    assert [item.run_id for item in nxt.lines] == ["run-2", "run-3"]
    assert "Previous" in render_page(nxt, None)
    assert _href("a/b c", 2) == "/ui/runs/a%2Fb%20c?offset=2"
    assert _href("run-2", 0) == "/ui/runs/run-2?offset=0"
    # With no run shown there is no run page to stay on: the pager opens the run list.
    assert _href("", 0) == "/ui/runs"


_SECRETS = (
    "hunter2",
    "k-value",
    "s-value",
    "t9VkQ2xLp7Rz",
    "access-value",
    "client-value",
    "camel-value",
    "abcd1234",
    "tokvalue",
    "secvalue",
    "AKIAIOSFODNN7EXAMPLE",
    "ghp_" + "a" * 36,
    "gho_" + "b" * 36,
    "github_pat_" + "c" * 22,
    "xoxb-1234567890-abcdefghij",
    "xoxp-1234567890-abcdefghij",
    "xoxa-1234567890-abcdefghij",
    "s3cret",
    "dbpass",
    # A key of a provider's shape, assembled so secret scanners skip it.
    "sk-" + "proj-" + "Ab3dEf7hIj9kLm1nOp2q",
)


def test_secret_shapes_are_hidden_in_names_and_details(tmp_path) -> None:
    detail = " ".join(
        (
            '{"password": "hunter2", "api_key": "k-value", '
            '"secret": "s-value", "token": "t9VkQ2xLp7Rz", '
            '"access_token": "access-value", "client_secret": "client-value", '
            '"apiKey": "camel-value"}',
            "api_key=abcd1234 access_token=tokvalue client_secret=secvalue",
            *_SECRETS[10:17],
            "postgresql://keel:s3cret@127.0.0.1/db",
            "mysql://app:dbpass@localhost/app",
            "saw " + _SECRETS[-1],
        )
    )
    path = tmp_path / "secrets.sqlite"
    with Store(path) as store:
        _spans(store, ("s", "run-s", "", "tool", "api_key=abcd1234", "ok", detail, 0))
    with open_readonly(str(path)) as reader:
        node = load_graph(reader, "run-s").node("span:s")
    assert node is not None
    text = node.name + "\n" + node.detail
    for secret in _SECRETS:
        assert secret not in text, secret
    assert "sk-" not in text
    assert "password" in node.detail and "***" in node.detail and "***" in node.name


def test_long_names_are_truncated_on_the_block() -> None:
    name = "n" * 80
    node = GraphNode("run:r", "r", "run", name, "ok", None, None, None, "")
    shown = render_page(RunPage(), RunGraph("r", "r", (node,), ()))
    assert "…" in shown and f"title='{name}'" in shown and ".node.status-error" in shown
    failed = GraphNode("run:r", "r", "tool", "x", "error", None, None, None, "")
    assert "status-error" in render_page(RunPage(), RunGraph("r", "r", (failed,), ()))


def _greet(call: Call) -> Any:
    return run(
        name="greet",
        goal=f"Welcome {call.run_id}",
        steps=(Step("answer"),),
        store=call.store,
        model=lambda step: f"Hello: {step.goal}",
        run_id=call.run_id,
        schema=call.schema,
        lease_seconds=call.lease_seconds,
    )


def _fetch(base: str, path: str, **headers: str) -> tuple[int, str, Any]:
    status, raw, reply = _exchange(base + path, timeout=20, headers=headers)
    return status, raw.decode(), reply


def _listed(page: str) -> list[str]:
    return re.findall(r"<button class='run' data-run='([^']+)'", page)


def _link(page: str, word: str) -> str:
    found = re.search(rf"<a href='([^']+)'>{word}</a>", page)
    assert found is not None, word
    return found[1]


def _shown_run(page: str) -> str | None:
    found = re.search(r'<script>const graph = \{"run_id": "([^"]+)"', page)
    return None if found is None else found[1]


def _html(base: str, path: str) -> str:
    status, page, headers = _fetch(base, path)
    assert status == 200 and headers["Content-Type"].startswith("text/html"), path
    return page


def test_the_run_list_pages_and_every_run_link_opens_that_runs_page(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite", tasks={"greet": _greet}) as (_service, base):
        ids = [f"a{index:03d}" for index in range(114)]
        for run_id in ids:
            assert _post(base, {"task": "greet", "run_id": run_id})[0] == 200

        # The root path is the overview, not the first run's page.
        root = _html(base, "/")
        assert "<h2>Needs a person</h2>" in root and "114 runs in this store" in root
        assert _listed(root) == []

        first = _html(base, f"/ui/runs/{ids[0]}")
        assert "showing 100 of 114 runs" in first and "Previous" not in first
        page_one = _listed(first)
        assert len(page_one) == 100
        assert _shown_run(first) == page_one[0] == ids[0]

        # Next keeps the selected run and moves the list on.
        following = _link(first, "Next")
        assert following == f"/ui/runs/{page_one[0]}?offset=100"
        second = _html(base, following)
        assert "showing 14 of 114 runs" in second and "Next" not in second
        page_two = _listed(second)
        assert len(page_two) == 14 and sorted(page_one + page_two) == ids
        assert _shown_run(second) == page_one[0]
        assert _link(second, "Previous") == f"/ui/runs/{page_one[0]}?offset=0"

        # An offset that cannot be read is the first page.
        for unreadable in ("?offset=-5", "?offset=many", "?offset="):
            shown = _fetch(base, f"/ui/runs/{ids[0]}{unreadable}")[1]
            assert _listed(shown) == page_one, unreadable

        # A run button goes to /ui/runs/<id> and keeps the offset: follow it for a late run.
        assert "location.href = '/ui/runs/' + encodeURIComponent(button.dataset.run)" in second
        late = page_two[-1]
        status, opened, headers = _fetch(base, f"/ui/runs/{late}?offset=100")
        assert status == 200 and headers["Content-Type"].startswith("text/html")
        assert "script-src 'sha256-" in headers["Content-Security-Policy"]
        assert _shown_run(opened) == late and f"Welcome {late}" in opened
        assert _listed(opened) == page_two

        # The status route is still JSON, whatever the client says it accepts, and has no
        # page policy.
        status, raw, headers = _exchange(f"{base}/runs/{late}", headers={"Accept": "text/html"})
        assert (status, headers["Content-Type"]) == (200, "application/json")
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["Content-Security-Policy"] is None
        assert json.loads(raw)["run_id"] == late


def test_a_run_page_for_an_unknown_or_bad_id_is_not_a_200(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite", tasks={"greet": _greet}) as (_service, base):
        # Before the store file exists, and after.
        for _ in range(2):
            status, page, headers = _fetch(base, "/ui/runs/nosuch")
            assert status == 404 and headers["Content-Type"].startswith("text/html")
            assert "No such run." in page
            assert _post(base, {"task": "greet", "run_id": "g1"})[0] == 200
        status, _raw, headers = _exchange(base + "/ui/runs/bad:id")
        assert (status, headers["Content-Type"]) == (400, "application/json")
        assert _fetch(base, "/ui/runs/g1")[0] == 200


def _crashed_hold(store: str, run_id: str) -> int:
    """A reservation with no lease made two hours ago, which no call will ever settle."""

    with fake_clock(utcnow() - timedelta(hours=2)), SpendLedger(store) as ledger:
        return ledger.reserve_within(
            account_cap=100.0,
            spend_cap=10.0,
            run_id=run_id,
            provider="anthropic",
            model="m-large",
            input_tokens=1,
            output_tokens=1,
            cost_usd=0.75,
        )


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[str, str]]:
    store = str(tmp_path / "holds.sqlite")
    Store(store).close()
    with _served(store, tasks={}, token=TOKEN) as (_service, base):
        yield base, store


def _get(base: str, path: str) -> str:
    status, raw, _reply = _exchange(base + path, timeout=20, headers=BEARER)
    assert status == 200, path
    return raw.decode()


def test_the_overview_lists_a_stuck_hold_with_a_release_button(served: tuple[str, str]) -> None:
    base, store = served
    hold = _crashed_hold(store, "loose-1")
    page = _get(base, "/ui")
    card = page.split("<section class='card holds'>", 1)[1].split("</section>", 1)[0]
    assert "1 stuck hold" in card and "$0.75" in card
    assert "keel runs release-hold" in card
    assert "loose-1" in card and "anthropic m-large" in card
    # The button names the spend row, asks before it sends, and records a name and a note.
    assert f"data-verb='release-hold' data-hold='{hold}'" in card
    assert f"data-ask='Release spend row {hold} of run loose-1 ($0.75)?" in card
    assert "id='by'" in card and "id='note'" in card and "id='said'" in card
    # The page's one script posts it to the route below.
    assert "'/holds/' + encodeURIComponent(hold) + '/release'" in page
    assert "const ask = (button.dataset.ask || '')" in page and "confirm(ask)" in page


def test_release_from_the_dashboard_needs_the_token_and_the_same_origin(
    served: tuple[str, str],
) -> None:
    base, store = served
    hold = _crashed_hold(store, "loose-2")
    url = f"{base}/holds/{hold}/release"
    body = json.dumps({"by": "lee", "note": "the worker crashed"}).encode()
    origin = {"Origin": base, "Sec-Fetch-Site": "same-origin"}
    allowed = {**origin, **BEARER}
    assert _exchange(url, body, headers=origin)[0] == 401
    cross = {"Origin": "http://evil.example", "Sec-Fetch-Site": "cross-site", **BEARER}
    assert _exchange(url, body, headers=cross)[0] == 403
    status, raw, _reply = _exchange(url, json.dumps({}).encode(), headers=allowed)
    assert status == 400 and b"by must be" in raw
    with open_readonly(store) as reader:
        assert [one.id for one in check_health(reader).stuck_holds] == [hold]

    status, raw, _reply = _exchange(url, body, headers=allowed)
    assert status == 200, raw
    reply = json.loads(raw)
    assert reply["released"] is True and reply["hold"]["id"] == hold
    with open_readonly(store) as reader:
        assert check_health(reader).stuck_holds == ()
        rows = reader.fetchall(
            "SELECT value FROM events WHERE entity = ? AND field = 'operator_action'",
            ("loose-2",),
        )
    action = json.loads(rows[0]["value"])
    assert (action["action"], action["by"]) == ("release_hold", "lee")
    assert action["note"] == "the worker crashed"
    assert "<section class='card holds'>" not in _get(base, "/ui")

    # Released once: a second release, or a row that is no stuck hold, is refused.
    status, raw, _reply = _exchange(url, body, headers=allowed)
    assert status == 409 and json.loads(raw)["error"] == "Refused"
    for bad in ("abc", "-1", "1.5"):
        assert _exchange(f"{base}/holds/{bad}/release", body, headers=allowed)[0] == 404, bad
    # Only POST takes the route.
    assert _exchange(url, headers=BEARER)[0] in (404, 405)


def _panel(page: str, node: str) -> str:
    """The detail panel of one node of the trace."""

    found = re.search(
        r"<section class='panel[^']*' id='" + re.escape(node) + r"'.*?</section>", page, re.S
    )
    assert found is not None, node
    return found.group(0)


def _row(page: str, node: str) -> str:
    return page.split(f"data-node='{node}'", 1)[1].split("</div>", 1)[0]


def test_an_approval_shows_its_reads_and_is_marked_when_asked_again(
    served: tuple[str, str],
) -> None:
    base, store = served
    drafts = iter(["Pay invoice 7: $10"])

    def go() -> Any:
        # A draft step, then a send tool that reads the draft and needs an approval.
        return run(
            name="mail",
            goal="Send the invoice note",
            steps=[
                Step("draft", prompt="Write it."),
                Step("send", tool="send", args={"to": "bob"}, system="mail"),
            ],
            tools=[Tool("send", lambda to, prior: {"ok": True}, approval="review")],
            model=lambda step: next(drafts),
            store=store,
            run_id="mail-1",
            tool_allow={"mail"},
        )

    assert go().status == "waiting"
    page = _get(base, "/ui/runs/mail-1")
    panel = _panel(page, "n-review-send-send")
    assert "What the tool reads besides its arguments" in panel
    assert "Pay invoice 7: $10" in panel and "prior" in panel
    assert "class='mk mk-askedagain'" not in page and "<b>Asked again</b>" not in page

    # The draft the tool reads changes under the waiting request, so it is asked again.
    with Store(store) as db, db.transaction() as conn:
        conn.execute(
            "UPDATE idempotency SET result = ? WHERE key = ?",
            (json.dumps({"text": "Pay invoice 7: $10000"}), "mail-1:draft"),
        )
    assert go().status == "waiting"
    page = _get(base, "/ui/runs/mail-1")
    assert "<span class='mk mk-askedagain'>asked again</span>" in _row(page, "n-review-send-send")
    panel = _panel(page, "n-review-send-send")
    assert "<b>Asked again</b>" in panel and "the call changed since it was asked" in panel
    assert "Pay invoice 7: $10000" in panel
    events = page.split("<ol class='events'>", 1)[1].split("</ol>", 1)[0]
    assert "asked again" in events and "review.send.send was asked again" in events

    trace = json.loads(_get(base, "/runs/mail-1/trace"))
    assert any(
        marker["kind"] == "asked" and "review.send.send" in marker["label"]
        for marker in trace["markers"]
    )
    approve(store, "mail-1", "review", by="sam", request=asked_request(store, "mail-1"))
    assert go().status == "done"


_SECRET = "sk-live-abcdefghijklmnop1234"


def _run(store: str, *, failures: int = 1) -> dict:
    left = [failures]

    def read() -> dict:
        if left[0]:
            left[0] -= 1
            raise TimeoutError("the crm did not answer")
        return {"name": "Ana"}

    def write(prior: dict) -> dict:
        time.sleep(0.12)
        return {"saved": prior["draft"]["text"]}

    def keys() -> dict:
        return {"api_key": _SECRET, "note": f"password={_SECRET}", "kept": "visible text"}

    return run(
        name="trace",
        goal="Write to Ana",
        steps=(
            Step("read", tool="read", system="crm", access="read", retry=Retry(max_attempts=2)),
            Step("draft"),
            Step("write", tool="write", system="crm"),
            Step("keys", tool="keys", system="crm", access="read"),
        ),
        tools=(Tool("read", read), Tool("write", write), Tool("keys", keys)),
        store=store,
        model=lambda step: "Hello Ana",
        run_id="trace-1",
        call_cost=0.01,
        tool_allow={"crm:read", "crm"},
    )


@pytest.fixture(scope="module")
def traced(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, str]]:
    """A served store holding one finished step list: ``(base url, store path)``."""

    store = str(tmp_path_factory.mktemp("trace") / "trace.sqlite")
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("KEEL_TOOL_ALLOW", raising=False)
        patch.delenv("KEEL_POLICY", raising=False)
        patch.setenv("KEEL_OPERATORS", "")
        _run(store)
        with _served(store, tasks={}) as (_service, base):
            yield base, store


def _trace(store: str) -> dict:
    report = run_report(store, "trace-1")
    with open_readonly(store) as reader:
        graph = load_graph(reader, "trace-1")
        opened = opened_at(reader, "trace-1")
    return build_trace(report, graph, opened=opened, step_list=True)


def test_the_trace_nests_each_try_under_its_step(traced: tuple[str, str]) -> None:
    nodes = _trace(traced[1])["nodes"]
    shape = [(node["id"], node["parent"], node["depth"], node["kind"]) for node in nodes]
    # The run, its steps in order, and the tries of the step that took more than one.
    assert shape == [
        ("n-run", None, 0, "run"),
        ("n-read", "n-run", 1, "tool"),
        ("n-read-t1", "n-read", 2, "try"),
        ("n-read-t2", "n-read", 2, "try"),
        ("n-draft", "n-run", 1, "model"),
        ("n-write", "n-run", 1, "tool"),
        ("n-keys", "n-run", 1, "tool"),
    ]
    read, first, second = nodes[1], nodes[2], nodes[3]
    assert read["tries"] == 2 and "retried" in read["marks"]
    assert (first["tone"], first["what"]) == ("error", "first")
    assert (second["tone"], second["what"]) == ("done", "retry")
    assert nodes[0]["cost"] == pytest.approx(0.01)  # the one model call
    assert nodes[4]["cost"] == pytest.approx(0.01)


def test_each_step_is_timed_from_when_it_began(traced: tuple[str, str]) -> None:
    store = traced[1]
    trace = _trace(store)
    assert trace["measured"] is True
    write = next(node for node in trace["nodes"] if node["id"] == "n-write")
    # The write sleeps 0.12 s: its bar is that long, measured, not guessed.
    assert write["estimated"] is False
    assert 0.1 <= write["took"] < 5
    start, end = (datetime.fromisoformat(write[key]) for key in ("start", "end"))
    assert (end - start).total_seconds() == pytest.approx(write["took"])
    # The try recorded its start, and the step's span opened when the step began.
    tries = next(s for s in run_report(store, "trace-1")["steps"] if s["name"] == "write")
    assert tries["attempts"][0]["started_at"] == write["start"]
    with open_readonly(store) as reader:
        span = reader.fetchone(
            "SELECT started_ns, ended_ns FROM spans WHERE span_id = ?", ("trace-1:write",)
        )
    assert span is not None and (span["ended_ns"] - span["started_ns"]) / 1e9 >= 0.1
    # Every step starts no earlier than the one before it ended.
    steps = [node for node in trace["nodes"] if node["depth"] == 1]
    for before, after in zip(steps, steps[1:], strict=False):
        assert after["start"] >= before["end"], (before["id"], after["id"])


def test_the_panel_shows_what_was_stored_without_its_secrets(traced: tuple[str, str]) -> None:
    base = traced[0]
    status, page, _headers = _fetch(base, "/ui/runs/trace-1")
    assert status == 200 and _SECRET not in page
    panel = _panel(page, "n-keys")
    assert "visible text" in panel and "***" in panel
    assert "were scrubbed before they were stored or shown" in panel
    # The failed try's own error is in its panel.
    first = _panel(page, "n-read-t1")
    assert "TimeoutError" in first and "the crm did not answer" in first
    # The model step: its output, its cost, and what it could see.
    draft = _panel(page, "n-draft")
    assert "Hello Ana" in draft and "$0.01" in draft
    assert "The exact request is not stored" in draft
    assert "<a href='#n-read'>read</a>" in draft
    # The JSON route has the same tree, and no secret either.
    status, raw, _headers = _fetch(base, "/runs/trace-1/trace")
    assert status == 200 and _SECRET not in raw
    assert [node["id"] for node in json.loads(raw)["nodes"]][:3] == ["n-run", "n-read", "n-read-t1"]


def _label(base: str, payload: dict) -> int:
    return _exchange(f"{base}/runs/trace-1/label", json.dumps(payload).encode(), timeout=20)[0]


def test_a_label_from_the_page_shows_on_its_step(traced: tuple[str, str]) -> None:
    base = traced[0]
    page = _fetch(base, "/ui/runs/trace-1")[1]
    # Each model or tool step has a hit and a miss button, sent with the step's name.
    for verdict in ("hit", "miss"):
        assert f"data-verb='label' data-verdict='{verdict}' data-step='draft'" in _panel(
            page, "n-draft"
        )
    assert "data-verb='label' data-verdict='hit'>" in _panel(page, "n-run")  # the run's own
    # The page posts what the API takes.
    sent = {"by": "sam", "verdict": "miss", "step": "draft", "note": "too short"}
    assert _label(base, sent) == 200
    page = _fetch(base, "/ui/runs/trace-1")[1]
    assert "<span class='mk mk-miss'>miss</span>" in _row(page, "n-draft")
    draft = _panel(page, "n-draft")
    assert "Labelled <b>miss</b> by sam" in draft and "too short" in draft
    assert "sam labelled it miss on draft: too short" in page  # the Events tab


def test_a_live_page_polls_a_cursor_that_moves_when_the_run_does(traced) -> None:
    base = traced[0]

    def cursor() -> str:
        status, raw, _headers = _fetch(base, "/runs/trace-1/cursor")
        assert status == 200
        return json.loads(raw)["cursor"]

    before = cursor()
    assert re.fullmatch(r"[0-9a-f]{16}", before)
    # Read twice, nothing written: the same value, so a live page does not redraw.
    assert cursor() == before
    assert _label(base, {"by": "sam", "verdict": "hit"}) == 200
    assert cursor() != before
    # The page names its cursor, and a finished run is not polled.
    page = _fetch(base, "/ui/runs/trace-1")[1]
    assert "data-live='0'" in page and "data-cursor='" in page
    assert "/cursor'" in page and "document.hidden ? 30000 : 2000" in page
    for path in ("/runs/nosuch/cursor", "/runs/nosuch/trace"):
        assert _fetch(base, path)[0] == 404, path


def test_the_cursor_and_trace_routes_need_the_token(tmp_path: Path) -> None:
    store = str(tmp_path / "t.sqlite")
    _run(store, failures=0)
    with _served(store, token="s3cret", tasks={}) as (_service, base):
        for path in ("/runs/trace-1/cursor", "/runs/trace-1/trace"):
            assert _fetch(base, path)[0] == 401, path
            assert _fetch(base, path, Authorization="Bearer s3cret")[0] == 200, path


def test_a_running_step_list_cannot_be_retried_and_says_why(tmp_path) -> None:
    store = str(tmp_path / "r.sqlite")
    _run(store, failures=0)
    report = run_report(store, "trace-1")
    trace = build_trace(report, None, step_list=True)
    report["status"] = "running"
    rules = {verb: (on, why) for verb, on, why in run_actions(report, trace, True)[0]}
    assert rules["retry"][0] is False and "This run is running" in rules["retry"][1]
    assert rules["pause"] == (True, "") and rules["cancel"] == (True, "")
    report["status"] = "failed"
    rules = {verb: (on, why) for verb, on, why in run_actions(report, trace, True)[0]}
    assert rules["retry"] == (True, "")
    _rules, steps, _pending = run_actions(report, trace, True)
    assert [name for name, _title in steps] == ["read", "draft", "write", "keys"]


@pytest.mark.parametrize(
    ("name", "kind", "loop", "shown"),
    [
        ("0", "model", True, ("turn 1", "")),
        ("2", "model", True, ("turn 3", "")),
        ("tool:send:0", "tool", True, ("send", "")),
        ("tool:send:1", "tool", True, ("send #2", "")),
        ("review.send.0", "approval", True, ("review", "of send")),
        ("turn-0", "model", True, ("turn 1", "")),
        # A call that did not go on from the conversation so far is a turn of its own.
        ("2~1f0c9a", "model", True, ("model call 3 (separate conversation)", "")),
        ("chat:2~1f0c9a", "model", True, ("model call 3 (separate conversation)", "")),
        ("tool:read_calendar:id-c_read", "tool", True, ("read_calendar (call c_read)", "")),
        ("review.send.c_1", "approval", True, ("review", "of send (call c_1)")),
        ("draft", "model", False, ("draft", "")),
        ("0", "model", False, ("0", "")),
    ],
)
def test_a_step_reads_as_what_it_is(name, kind, loop, shown) -> None:
    assert step_title(name, kind, loop=loop) == shown


def test_a_long_wait_is_squeezed_so_the_work_stays_readable() -> None:
    start = datetime(2027, 1, 1, tzinfo=UTC)
    # One second of work, five hours waiting on a person, one more second of work.
    end = start + timedelta(hours=5, seconds=2)
    axis = Axis(start, end, [(0.0, 1.0), (5 * 3600 + 1.0, 5 * 3600 + 2.0)])
    assert axis.x(1.0, False) < 0.01  # on the real axis the work is a sliver
    assert axis.x(1.0, True) > 40  # squeezed, it takes most of the width
    (gap,) = axis.gaps()
    assert gap[0] == pytest.approx(1.0) and gap[1] == pytest.approx(5 * 3600 + 1.0)
    assert gap[3] - gap[2] == pytest.approx(3.0)
    assert axis.x(5 * 3600 + 2.0, True) == pytest.approx(100.0)
    assert took(0.12) == "120 ms" and took(3.8) == "3.8 s" and took(25 * 60) == "25 min"
    assert took(5 * 3600 + 120) == "5 h 2 min" and took(4, estimated=True) == "about 4.0 s"
    assert "No step has run yet" in render_trace(
        {"nodes": [{"id": "n-run"}], "start": None, "end": None}
    )


_PAGES = ("/ui", "/ui/runs", "/ui/runs/email-jon", "/")


@pytest.fixture(scope="module")
def seeded(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, str]]:
    """A served store with a run in every state: ``(base url, store path)``."""

    store = str(tmp_path_factory.mktemp("ui") / "demo.sqlite")
    # The story spans the 30 hours before its end, and the overview counts "today" in UTC.
    # Ending it at noon UTC keeps its last runs on one UTC day whatever time the suite runs.
    noon = datetime.now(UTC).replace(hour=12, minute=0, second=0, microsecond=0)
    with pytest.MonkeyPatch.context() as patch, fake_clock(noon):
        patch.delenv("KEEL_TOOL_ALLOW", raising=False)
        patch.delenv("KEEL_POLICY", raising=False)
        seed(store, now=noon)
        with _served(store, tasks=TASKS) as (_service, base):
            yield base, store


def _text(page: str) -> str:
    """The words of a page, or of a piece of one, without its tags, style or script."""

    body = page.split("</style>", 1)[-1].split("<script>", 1)[0]
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", body)))


def _section(page: str, title: str) -> str:
    """One card of a page, from its heading to the next card."""

    return page.split(f"<h2>{title}</h2>", 1)[1].split("<section", 1)[0]


def test_the_overview_counts_statuses_and_lists_what_needs_a_person(
    seeded: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    base, _store = seeded
    monkeypatch.setenv("KEEL_POLICY", str(POLICY_FILE))
    page = _html(base, "/ui")
    assert "16 runs in this store" in _text(page)
    tiles = {word: int(count) for count, word in re.findall(_TILES, page)}
    assert tiles == {
        "waiting": 3,
        "interrupted": 1,
        "failed": 4,
        "denied": 2,
        "cancelled": 1,
        "done": 5,
    }
    # One tile per status, so they add up to the runs: a paused run is not counted again.
    assert sum(tiles.values()) == 16
    waiting_tile = page.split("<span class='badge s-waiting'>", 1)[1].split("</a>", 1)[0]
    assert "1 paused" in waiting_tile
    # When tick last read the store is beside the title, as health.
    head = page.split("<div class='head over'>", 1)[1].split("<nav class='tiles'", 1)[0]
    assert "<span class='badge s-ok'>tick ok</span>" in head and "Last tick 3 min ago." in head

    waiting = _section(page, "Needs a person")
    for run_id in ("email-jon", "email-kit", "email-mia"):
        assert f"/ui/runs/{run_id}" in waiting
    assert "review.send.0" in waiting  # a wrapped loop's send waits on its own approval
    assert re.search(r"in 4\d h<div class='small'>\w+ \d+, \d\d:\d\d UTC</div>", waiting)
    assert "email-ana" not in waiting
    # The call as lines an approver reads: the tool, then each argument by name, in order.
    words = _text(waiting)
    assert "review of send paused to kit@cedarline.example subject A quick note for Kit" in words
    assert "body Hi Mia, I saw your company's news. Happy to help if it is useful." in words
    assert "<dt>to</dt><dd title='mia@northgate.example'>mia@northgate.example</dd>" in waiting
    assert '{"' not in html.unescape(waiting)
    # A step list's approval has no call: it says whose step it is.
    assert "review a step of follow_up · contact: jon" in words

    spend = _text(_section(page, "Spend by tenant"))
    assert "north 6 runs" in spend and "south 9 runs" in spend and "trial 1 run" in spend
    assert "$0.06 of $0.07" in spend and "$0.01 of $0.07" in spend
    assert "$0.07 of $0.60 a day (UTC)" in spend and "$0.11 in all" in spend
    # Each figure says the time it covers.
    assert "$0.06 of $0.07 in all" in spend and "Today is since midnight UTC." in spend

    stopped = _section(page, "Stopped, and why")
    assert "system &#39;mail&#39; is not allowed to write" in stopped
    assert "exceeds the tenant cap" in stopped and "exceeds the spend cap" in stopped
    assert "s-cap" in stopped and "loop limit" in stopped
    # A wrapped run's own error reads as its run page says it: the step, the words, the name.
    assert "send failed: the mail server answered 503 (MailDown)." in _text(stopped)
    assert "denied by sam: wrong tone" in stopped
    assert "email-fay" not in stopped
    # The newest stop first.
    assert re.findall(r"/ui/runs/(email-\w+)'", stopped) == [
        "email-di",
        "email-ed",
        "email-ida",
        "email-quin",
        "email-gus",
        "email-cy",
    ]

    # The latest runs say what became of each and no more: why is in the card beside them.
    latest = _section(page, "Latest runs")
    assert re.findall(r"/ui/runs/(email-\w+)'", latest)[:5] == [
        "email-mia",
        "email-nia",
        "email-lou",
        "email-kit",
        "email-jon",
    ]
    assert "MailDown" not in latest and "BudgetExceeded" not in latest
    assert "<span class='badge s-done'>done</span>" in latest
    # An amount under a cent reads down the column, and its cell keeps the amount.
    assert re.search(
        r"<td class='num' title='\$0\.0000\d+ of its \$0\.05 cap'>&lt;\$0\.01</td>", latest
    )
    listed = _fetch(base, "/ui/runs?q=email-ida")[1]
    assert "send failed: the mail server answered 503 (MailDown)." in _text(listed)

    # The root path opens the same overview.
    root = _html(base, "/")
    assert "<title>Overview" in root

    def stable(text: str) -> str:
        # "5 h ago" can tick over between the two requests.
        return re.sub(r"\d+ (?:min|h|s) ago|in \d+ (?:min|h)", "", _text(text))

    assert stable(root) == stable(page)


def test_the_overview_says_when_no_cap_is_known(seeded: tuple[str, str], monkeypatch) -> None:
    monkeypatch.delenv("KEEL_POLICY", raising=False)
    shown = _section(_fetch(seeded[0], "/ui")[1], "Spend by tenant")
    # Each tenant's latest wrapped run recorded the cap it was held to, so the caps show
    # without the policy file.
    assert shown.count("no spend cap known") == 0 and shown.count("cap set in code") == 0
    assert "$0.06 of $0.07" in _text(shown)


def test_money_in_an_error_reads_as_dollars(seeded: tuple[str, str]) -> None:
    base, store = seeded
    # The ledger raises dollars as the dashboard prints them, and the store holds that text.
    # Cents alone would read $0.06 plus $0.01 over $0.07, so the spend keeps its places.
    said = "tenant north spend $0.0602 plus $0.01 exceeds the tenant cap $0.07"
    assert said in run_report(store, "email-ed")["failed"]["message"]
    for path in ("/ui", "/ui/runs", "/ui/runs/email-ed"):
        words = _text(_fetch(base, path)[1])
        assert "0.01000000" not in words and "0.07000000" not in words, path
        assert path == "/ui/runs" or said in words, path
    page = _fetch(base, "/ui/runs/email-ed")[1]
    banner = _text(page.split("<p class='banner s-failed'>", 1)[1].split("</p>", 1)[0])
    # The words first, then the error's name for whoever looks it up.
    assert said + " (BudgetExceeded). Nothing more is charged while the cap is full." in banner
    assert said in _text(_section(page, "Report"))
    # Times read as the rest of the page writes them, and the spend line is in dollars.
    denied = _fetch(base, "/ui/runs/email-cy")[1]
    assert re.search(r"denied by sam at \d{4}-\d\d-\d\d \d\d:\d\d UTC", _text(denied))
    assert "+00:00" not in _text(_section(denied, "Report"))
    assert "charged $0.02 · cap $0.10" in _text(denied)
    assert "late bills" not in denied and "fenced calls" not in denied


def test_the_run_list_filters_by_status_tenant_and_text(seeded: tuple[str, str]) -> None:
    base = seeded[0]

    def listed(query: str) -> list[str]:
        status, page, _headers = _fetch(base, "/ui/runs" + query)
        assert status == 200
        return re.findall(r"<td><a href='/ui/runs/([^']+)' ", page)

    everything = listed("")
    assert len(everything) == 16 and everything[0] == "email-mia"  # newest activity first
    assert sorted(listed("?status=failed")) == ["email-ed", "email-gus", "email-ida", "email-quin"]
    assert listed("?status=paused") == ["email-kit"]
    assert len(listed("?tenant=north")) == 6
    assert listed("?tenant=trial") == ["email-di"]
    assert listed("?status=done&tenant=north&q=ben") == ["email-ben"]
    # The text is looked for in the input too, case ignored. The step lists store theirs; a
    # wrapped run stores one only when it has a task.
    assert sorted(listed("?q=CONTACT")) == sorted(_STEP_LISTS)
    assert listed("?q=JON") == ["email-jon"]
    assert listed("?status=nosuch") == [] and listed("?tenant=%2Fnone") == []

    page = _fetch(base, "/ui/runs?status=failed&q=zzz")[1]
    assert "No run matches." in page and "value='zzz'" in page
    # No count of nothing, and what the search does not read.
    assert "showing 0" not in page and "It does not read what a tool was called with" in page
    assert "<option value='failed' selected>" in page
    page = _fetch(base, "/ui/runs?tenant=north")[1]
    assert "<option value='north' selected>" in page
    assert "showing 1–6 of 6 matching runs" in page


def test_a_very_long_run_id_is_cut_in_a_table_and_whole_in_its_title() -> None:
    long = "nightly-" + "x" * 200
    lines = [RunLine(run_id=long, status="done")]
    css = (Path(render_runs.__code__.co_filename).parent / "ui/static/app.css").read_text()
    # The id's cell is as wide as its text, so the text is given a width to end at.
    assert "td a > b { display: inline-block; max-width: 44ch; overflow: hidden;" in css
    # Latest runs sits in a narrow card: there the id column shrinks to what the others leave.
    assert "table.latest td.keep { width: 100%; max-width: 0; overflow: hidden;" in css
    assert "table.latest td.keep b { max-width: 100%; }" in css
    for made in (render_runs(Scan(lines)), render_overview(Scan(lines), [])):
        assert f"title='{long}'><b>{long}</b></a>" in made


def test_a_run_no_address_can_name_is_listed_without_a_link() -> None:
    # ``/ui/runs/..`` is the page above to a browser, so a link to it would open the wrong page.
    lines = [RunLine(run_id="..", status="waiting"), RunLine(run_id=".", status="done")]
    lines.append(RunLine(run_id="...", status="done"))
    overview = render_overview(Scan(lines), [])
    assert "href='/ui/runs/..'" not in overview and "href='/ui/runs/.'" not in overview
    assert "<b title='No browser can open this run." in overview and "<b>..</b>" not in overview
    assert "href='/ui/runs/...' title='...'><b>...</b></a>" in overview
    listed = render_runs(Scan(lines))
    assert "href='/ui/runs/..'" not in listed and "href='/ui/runs/...' title='...'" in listed
    # The list beside a run's page opens a run by its button.
    beside = render_page(RunPage(tuple(lines), 3, 0), None)
    assert "data-run='..' disabled title='No browser can open this run." in beside
    assert "data-run='.' disabled" in beside and "data-run='...' title='...'" in beside


def test_the_run_list_pages_and_keeps_its_filters() -> None:
    now = datetime(2027, 1, 2, 12, tzinfo=UTC)
    lines = tuple(
        RunLine(
            run_id=f"r-{index:02d}",
            tenant="a b" if index % 2 else "c",
            status="done",
            last=now - timedelta(minutes=index),
        )
        for index in range(7)
    )
    found = Scan(lines)
    first = render_runs(found, tenant="a b", limit=2, now=now)
    assert re.findall(r"/ui/runs/(r-\d+)'", first) == ["r-01", "r-03"]
    assert "showing 1–2 of 3 matching runs" in first
    assert "<a href='/ui/runs?tenant=a+b&amp;offset=2'>Next</a>" in first
    assert "Previous" not in first
    last = render_runs(found, tenant="a b", limit=2, offset=2, now=now)
    assert re.findall(r"/ui/runs/(r-\d+)'", last) == ["r-05"]
    assert "<a href='/ui/runs?tenant=a+b'>Previous</a>" in last and "Next</a>" not in last
    assert [line.run_id for line in filter_runs(lines, tenant="c", query="R-04")] == ["r-04"]


def test_a_paused_run_is_counted_once_in_the_status_tiles() -> None:
    now = datetime(2027, 1, 2, 12, tzinfo=UTC)
    lines = (
        RunLine(run_id="r-1", tenant="c", status="interrupted", paused="paused by ops", last=now),
        RunLine(run_id="r-2", tenant="c", status="waiting", paused="paused by ops", last=now),
        RunLine(run_id="r-3", tenant="c", status="done", last=now),
    )
    page = render_overview(Scan(lines), [], now=now)
    tiles = re.findall(_TILES, page)
    # Paused is not a status: each paused run stays in its own status's tile, once.
    assert sum(int(count) for count, _word in tiles) == 3
    assert "paused" not in [word for _count, word in tiles]
    assert page.count("<span class='small of'>1 paused</span>") == 2


def test_an_approval_summary_is_lines_cut_at_a_word() -> None:
    from keel.serve.page import _call_lines
    from keel.serve.ui.parts import _first_line, usd_cell

    assert _first_line("Hi Kit,\n\nmore") == "Hi Kit…"
    assert _first_line("  one   two  ") == "one two"
    assert _first_line("alpha beta gamma delta", 12) == "alpha beta…"
    assert _first_line("x" * 30, 10) == "x" * 9 + "…"
    assert _first_line("\n \n") == ""
    call = {
        "tool": "refund",
        "arguments": {"order": "A-17", "amount": 900.0, "lines": [1, 2], "a": 1, "b": 2},
        "shows": {"to": "sam@example.com"},
    }
    found = _call_lines(call)
    assert found is not None and found["tool"] == "refund"
    assert found["args"] == [
        ("order", "A-17"),
        ("amount", "900.0"),
        ("lines", "[1, 2]"),
        ("a", "1"),
    ]
    assert found["shows"] == [] and found["has_shows"] and found["more"] == 2
    assert _call_lines(None) is None and _call_lines({"reads": {}}) is None
    shown = _call_lines({"tool": None, "shows": {"to": "田中様"}})
    assert shown is not None and shown["tool"] is None and shown["shows"] == [("to", "田中様")]

    # A list cell rounds to the cent; under a cap of less than a cent it keeps its digits.
    assert usd_cell(0.0000601, 0.05) == "<$0.01" and usd_cell(0.0100214, 0.05) == "$0.01"
    assert usd_cell(0) == "$0.00" and usd_cell(0.006) == "<$0.01"
    assert usd_cell(0.0001, 0.00025) == "$0.0001"


_STATUS_PAGES = {
    "email-fay": "done",
    "email-jon": "waiting",
    "email-cy": "denied",
    "email-ida": "failed",
    "email-ed": "failed",
    "email-di": "denied",
    "email-hal": "interrupted",
    "email-lou": "cancelled",
}
_STEP_LISTS = ("email-cy", "email-jon")


def _acts(page: str) -> str:
    """The run's action buttons."""

    return page.split("id='run-acts'>", 1)[1].split("</div>", 1)[0]


def _enabled(page: str) -> set[str]:
    return {
        verb
        for verb, rest in re.findall(r"data-verb='(\w+)'([^>]*)>", _acts(page))
        if "disabled" not in rest
    }


def _why_not(page: str, verb: str) -> str:
    """What a disabled action says on hover."""

    found = re.search(r"data-verb='" + verb + r"'[^>]* title='([^']*)'[^>]* disabled>", page)
    assert found is not None, verb
    return html.unescape(found.group(1))


def _rows(page: str) -> list[tuple[str, str, str, list[str], str]]:
    """The trace's rows: ``(node id, name, what it is of, marks, status word)``."""

    found = []
    for node, rest in re.findall(
        r"<div class='tr d\d[^']*'[^>]*data-node='([^']+)'(.*?)<span class='tw'>", page
    ):
        name = re.search(r"<a class='nm'[^>]*>([^<]*)</a>", rest)
        sub = re.findall(r"<span class='sub'>([^<]*)</span>", rest)
        marks = re.findall(r"<span class='mk mk-[^']*'>([^<]*)</span>", rest)
        word = re.search(r"<span class='ts'><span class='badge s-[^']*'>([^<]*)</span>", rest)
        assert name is not None and word is not None, node
        found.append((node, html.unescape(name.group(1)), "".join(sub), marks, word.group(1)))
    return found


def _names(page: str) -> list[str]:
    return [name for _node, name, _sub, _marks, _word in _rows(page)]


def _by_name(page: str) -> dict[str, tuple[list[str], str]]:
    return {name: (marks, word) for _node, name, _sub, marks, word in _rows(page)}


def test_every_status_has_a_run_page(seeded: tuple[str, str]) -> None:
    for run_id, word in _STATUS_PAGES.items():
        status, page, _headers = _fetch(seeded[0], f"/ui/runs/{run_id}")
        assert status == 200, run_id
        head = page.split("<div class='chips'>", 1)[1].split("</div>", 1)[0]
        assert f"<span class='badge s-{word}'>{word}</span>" in head, run_id
        assert f"<h1>{run_id}</h1>" in page
        names = _names(page)
        assert names[0] == run_id
        if run_id in _STEP_LISTS:
            assert "Write a personal follow-up email to the contact" in page
            assert names[1:4] == ["contact", "history", "research"]
        else:  # a wrapped loop: its turns read as turns, and its tool calls by their tool
            assert names[1:3] == ["turn 1", "read_contact"]
            assert "title='model · claude-haiku-5-5 · " in page
            # In words an approver reads, with the term and what it means on hover.
            assert ">run by its own program</span>" in page
            assert "started again only by that program" in page
        for title in ("Actions", "Spend", "Report"):
            assert f"<h2>{title}</h2>" in page, (run_id, title)
        for tab in ("trace", "events", "report", "json"):
            assert f"<section class='tab{' on' if tab == 'trace' else ''}' id='tab-{tab}'" in page
        # The report is HTML, not the Markdown it was written as.
        report = _section(page, "Report")
        assert f"<div class='report'><h3>Run {run_id}</h3>" in report
        assert f"<b>{word}</b>" in report and "<h4>Steps</h4>" in report
        assert "# Run" not in report and "**" not in report and "<pre>" not in report
        for verb in ("approve", "deny", "cancel", "retry", "pause", "resume"):
            assert f"data-verb='{verb}'" in _acts(page), (run_id, verb)
        # A run that is over is not polled.
        assert ("data-live='1'" in page) == (word in ("waiting", "running", "queued")), run_id


def test_a_done_run_page_shows_its_turns_tools_spend_approval_and_audit(seeded) -> None:
    # The wrapped loop that waited for sam, died right after the mail server took the
    # email, and was started again: the send found the email and was not done twice.
    page = _fetch(seeded[0], "/ui/runs/email-ana")[1]
    rows = _rows(page)
    # Turns read as turns, not as the stored names 0, 1 and 2, and the approval says what
    # it decides on. The send's one try shows under it, as it did more than finish.
    assert [(node, name, sub) for node, name, sub, _marks, _word in rows] == [
        ("n-run", "email-ana", ""),
        ("n-0", "turn 1", ""),
        ("n-tool-read_contact-0", "read_contact", ""),
        ("n-tool-past_threads-0", "past_threads", ""),
        ("n-tool-company_news-0", "company_news", ""),
        ("n-1", "turn 2", ""),
        ("n-review-send-0", "review", "of send"),
        ("n-tool-send-0", "send", ""),
        ("n-tool-send-0-t1", "try 1", "first"),
        ("n-2", "turn 3", ""),
    ]
    marks = {name: found for _node, name, _sub, found, _word in rows}
    # The start after sam approved read the first five steps from the store: replayed, not
    # ran. The send found its email already sent.
    for name in ("turn 1", "read_contact", "past_threads", "company_news", "turn 2"):
        assert marks[name] == ["replayed"], name
    assert marks["send"] == ["reconciled"] and marks["turn 3"] == []
    # The model sits beside each turn, with its tokens.
    assert "title='model · claude-haiku-5-5 · 188 in · 1 out'" in page
    assert "<span class='tc num'>$0.01</span>" in _row(page, "n-tool-company_news-0")
    # A model turn took the model call's time, measured from when the call began.
    assert re.search(r"<span class='tt num'>\d\.\d s</span>", _row(page, "n-1"))

    send = _panel(page, "n-tool-send-0")
    assert "Reconciled: the write was found already made in the real system" in _text(send)
    # Its input is the call the model asked for, as the turn stored it.
    assert "The arguments the model asked for" in send and "A quick note for Ana" in send
    asked = _panel(page, "n-1")
    assert "<b class='mono'>send</b>" in asked and "<dt>Replayed</dt><dd>read back" in asked
    review = _panel(page, "n-review-send-0")
    assert "<dt>Replayed</dt>" not in review  # an approval does not run
    assert "<b>Approved</b> by <b>sam</b>" in review

    spend = _section(page, "Spend")
    assert "<strong>$0.01</strong>" in spend and "of $0.05 cap" in spend
    assert re.search(r"width='20\.\d\d'", spend)
    assert "held for calls in flight $0.00 · charged $0.01 · cap $0.05" in _text(spend)
    approvals = _section(page, "Approvals")
    assert "<span class='badge s-approved'>approved</span> by <b>sam</b>" in approvals
    assert "Note: Good to go" in approvals and "A quick note for Ana" in approvals
    audit = _text(_section(page, "Operator actions"))
    assert "sam approved review.send.0" in audit and "Good to go" in audit
    assert "<h2>Refused calls</h2>" not in page
    assert _enabled(page) == set()
    assert "This run is done" in _why_not(page, "retry")
    # Retry offers each step by the name the page gives it, and no approval: a loop's
    # approval is asked again when its call runs again.
    options = re.findall(r"<option value='([^']*)'[^>]*>([^<]*)</option>", _acts(page))
    assert options[:2] == [("0", "turn 1 (model)"), ("tool:read_contact:0", "read_contact (tool)")]
    assert ("tool:send:0", "send (tool)") in options
    assert not [value for value, _label in options if value.startswith("review")]


def test_a_waiting_run_page_offers_the_approval(seeded: tuple[str, str]) -> None:
    base = seeded[0]
    page = _fetch(base, "/ui/runs/email-jon")[1]
    banner = _text(page.split("<div class='banner s-waiting'>", 1)[1].split("</div>", 1)[0])
    assert "Waiting for a person to approve or deny: review." in banner
    assert "It waits until approved or denied or" in banner
    # A step list's approval has no call of its own: the banner says where to read it.
    assert "Open the steps before it in the trace below" in banner
    assert _enabled(page) == {"approve", "deny", "pause", "cancel"}
    assert "data-verb='approve' data-step='review'" in page
    assert "<span class='badge s-pending'>waiting</span>" in _section(page, "Approvals")
    assert "data-verb='approve' data-step='review.send.0'" in _fetch(base, "/ui/runs/email-mia")[1]
    # A second start read this run from the store and waited again. It ran nothing new, so
    # "replayed" on every step would say nothing: each step ran once.
    assert [marks for _node, _name, _sub, marks, _word in _rows(page)] == [[]] * 7
    assert "<dt>Replayed</dt>" not in page
    assert ":replay" in page  # the stored blocks still list each replay
    # The sidebar is no taller than the window under the top bar, and has its own scrollbar,
    # drawn where a reader can see the list goes on.
    style = page.split("<style>", 1)[1].split("</style>", 1)[0]
    rule = style.split(".shell > aside {", 1)[1].split("}", 1)[0]
    assert "position: sticky" in rule and "top: 52px" in rule
    assert "max-height: calc(100dvh - 52px)" in rule
    assert "overflow-y: auto" in rule and "scrollbar-width: thin" in rule
    assert "* { box-sizing: border-box; }" in style
    # Every run is in the list, so the last one can be scrolled to.
    listed = _listed(page)
    assert len(listed) == 16 and listed[-1] == "email-quin"


def test_a_denied_run_page_shows_who_denied_it(seeded) -> None:
    page = _fetch(seeded[0], "/ui/runs/email-cy")[1]
    approvals = _section(page, "Approvals")
    assert "<span class='badge s-denied'>denied</span> by <b>sam</b>" in approvals
    assert "Note: wrong tone" in approvals
    # A person denied the review: the step is badged "denied", not "refused".
    rows = _by_name(page)
    assert rows["review"] == ([], "denied") and rows["log_draft"] == ([], "done")
    assert "refused" not in [word for _marks, word in rows.values()]
    assert "<h2>Undo</h2>" not in page
    assert "sam denied review" in _text(_section(page, "Operator actions"))


def test_a_run_stopped_by_a_cap_says_which_cap(seeded, monkeypatch) -> None:
    base = seeded[0]
    monkeypatch.setenv("KEEL_POLICY", str(POLICY_FILE))
    page = _fetch(base, "/ui/runs/email-ed")[1]
    assert "<b>Stopped at a spend cap.</b>" in page and "exceeds the tenant cap" in page
    assert "<span class='badge s-cap'>spend cap</span>" in page
    assert "Tenant north · $0.06 of $0.07 across its runs" in _text(_section(page, "Spend"))
    assert _enabled(page) == {"pause", "cancel", "retry"}
    run_cap = _fetch(base, "/ui/runs/email-gus")[1]
    assert "exceeds the spend cap $0.05" in _text(run_cap)
    assert "<span class='badge s-cap'>spend cap</span>" in run_cap


def test_refused_failed_crashed_paused_and_cancelled_run_pages(seeded) -> None:
    base = seeded[0]
    refused = _fetch(base, "/ui/runs/email-di")[1]
    calls = _text(_section(refused, "Refused calls"))
    assert "tool:send:0 mail write system 'mail' is not allowed to write" in calls
    # The allow list refused the call: that step keeps the word "refused", and its panel
    # says why.
    assert _by_name(refused)["send"] == (["refused"], "refused")
    send = _text(_panel(refused, "n-tool-send-0"))
    assert "Refused. system 'mail' is not allowed to write. The call was not made." in send

    # A wrapped run keeps its own error's text to itself; the failed try has it.
    failed = _fetch(base, "/ui/runs/email-ida")[1]
    # The banner reads it from there: the step and the words, then the error's name.
    assert "<b>Failed.</b> send failed: the mail server answered 503 (MailDown).</p>" in failed
    assert "MailDown: the mail server answered 503" in _text(_panel(failed, "n-tool-send-0"))
    assert "<option value='tool:send:0' selected>send (tool)</option>" in failed

    limited = _fetch(base, "/ui/runs/email-quin")[1]
    assert "<b>Stopped at a loop limit.</b>" in limited
    assert "max_repeats=3 allows no more" in limited
    # The count the loop limit keeps is no step.
    names = _names(limited)
    assert names[-1] == "turn 4" and "#tool_calls" not in _acts(limited)
    assert not [name for name in names if name.startswith("#")]

    # Killed during the search, and not started again.
    crashed = _fetch(base, "/ui/runs/email-hal")[1]
    assert "<span class='badge s-interrupted'>interrupted</span>" in crashed
    # Every run that is not moving says why above its tabs, and who starts it again.
    assert "<b>Interrupted.</b> The program running it stopped part-way" in crashed
    assert "Only the program that owns this run starts it" in crashed
    assert "<b>Refused by the allow list.</b> tool:send:0: system" in refused
    assert "No person decided this" in refused
    by_sam = _fetch(base, "/ui/runs/email-cy")[1]
    assert "<b>Denied by a person.</b> By sam on " in by_sam and "Note: wrong tone." in by_sam
    # The two kinds of denied read apart in the run list too.
    listed = _fetch(base, "/ui/runs?status=denied")[1]
    assert "<span class='badge s-denied'>by the allow list</span>" in listed
    assert "<span class='badge s-denied'>by a person</span>" in listed
    # The search it was killed in is listed as started, with the dollars it still holds.
    killed = _row(crashed, "n-tool-company_news-0")
    assert "<span class='badge s-started'>started</span>" in killed and "+$0.01 held" in killed
    assert "Started, no outcome yet." in _text(_panel(crashed, "n-tool-company_news-0"))

    paused = _fetch(base, "/ui/runs/email-kit")[1]
    assert "<b>Paused</b> by ops-oncall: Hold outreach" in paused
    assert "<span class='badge s-paused'>paused</span>" in paused
    assert _enabled(paused) == {"approve", "deny", "resume", "cancel"}
    assert _why_not(paused, "pause") == "Already paused."
    # The stored pause is the banner, not a step of the trace.
    assert "paused" not in _names(paused)
    assert "ops-oncall paused the run" in _text(_section(paused, "Operator actions"))

    cancelled = _fetch(base, "/ui/runs/email-lou")[1]
    assert "<b>Cancelled.</b> By ops-oncall on " in cancelled
    assert "ops-oncall cancelled the run" in _text(_section(cancelled, "Operator actions"))
    assert "The contact unsubscribed" in cancelled
    assert _enabled(cancelled) == set()
    assert _why_not(cancelled, "cancel") == "The run is already cancelled."


def test_a_run_that_is_over_does_not_say_it_goes_on_after_a_resume(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    steps = (Step("ship", wait=True),)
    run(name="t", goal="g", steps=steps, store=store, run_id="held")
    pause_run(store, "held", by="dana")
    run(name="t", goal="g", steps=(), store=store, run_id="over", tenant_id="north")
    pause_run(store, tenant="north", by="dana")
    goes_on = "The run goes on after a resume."
    with _served(store) as (_service, base):
        assert goes_on in _fetch(base, "/ui/runs/held")[1]
        assert goes_on in render_report(run_report(store, "held"))
        cancel_run(store, "held", by="dana")
        cancelled = _fetch(base, "/ui/runs/held")[1]
        assert "<b>Cancelled.</b> By dana on " in cancelled
        assert goes_on not in cancelled and "<b>Paused" not in cancelled
        assert goes_on not in render_report(run_report(store, "held"))
        assert goes_on not in _fetch(base, "/ui/runs/over")[1]


def test_a_note_ends_in_one_full_stop_on_the_run_page_and_in_the_report(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    steps = (Step("ship", approval=True), Step("sent"))

    def start(run_id: str) -> None:
        run(name="t", goal="g", steps=steps, model=lambda s: "x", store=store, run_id=run_id)

    for run_id in ("held", "stopped", "refused"):
        start(run_id)
    pause_run(store, "held", by="dana", note="Under review.")
    cancel_run(store, "stopped", by="dana", note="Sent by hand.")
    (asked,) = pending_approvals(store, "refused")
    deny(store, "refused", "ship", by="dana", request=asked["request"], note="Wrong list.")
    with contextlib.suppress(ApprovalDenied):
        start("refused")
    said = {"held": "Under review.", "stopped": "Sent by hand.", "refused": "Wrong list."}
    with _served(store) as (_service, base):
        for run_id, note in said.items():
            shown = _fetch(base, f"/ui/runs/{run_id}")[1]
            report = render_report(run_report(store, run_id))
            assert f"{note} " in shown and note in report, run_id
            assert f"{note}." not in shown + report, run_id


@pytest.fixture
def fresh(tmp_path: Path) -> Iterator[tuple[str, str]]:
    """A served demo store of its own, for a test that changes a run: ``(base url, store)``."""

    store = str(tmp_path / "demo.sqlite")
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("KEEL_TOOL_ALLOW", raising=False)
        patch.delenv("KEEL_POLICY", raising=False)
        # The story ends at the clock in force: ``seeded`` holds a fake one for the whole
        # module, and a decision this test stores must not be dated before the story's end.
        seed(store, now=utcnow())
        with _served(store, tasks=TASKS) as (_service, base):
            yield base, store


def _act(base: str, run_id: str, verb: str, **body: object) -> tuple[int, dict]:
    """Send what a button of the run page sends: ``POST /runs/<id>/<verb>``."""

    status, raw = _exchange(f"{base}/runs/{run_id}/{verb}", json.dumps(body).encode())[:2]
    return status, json.loads(raw)


def _banners(page: str) -> str:
    return _text(page.split("<div id='run-banners'>", 1)[1].split("<div class='stats'", 1)[0])


def test_retry_from_asks_first_and_the_failure_stays_on_record(
    fresh: tuple[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    base, store = fresh
    before = _fetch(base, "/ui/runs/email-ida")[1]
    # The button asks before it sends, naming the step picked beside it.
    button = re.search(r"<button[^>]*data-verb='retry'[^>]*>", before)
    assert button is not None and "disabled" not in button.group(0)
    ask = html.unescape(button.group(0).split("data-ask='", 1)[1].split("'", 1)[0])
    assert ask.startswith("Run this run again from {step}?") and "stays on record" in ask
    assert ".replace('{step}', from)" in before and "if (ask && !confirm(ask)) return;" in before

    assert _act(base, "email-ida", "retry", by="Dana (ops)", step="tool:send:0")[0] == 200

    kept = (
        "Until then the run had failed at tool:send:0 with MailDown: the mail server answered 503"
    )
    page = _fetch(base, "/ui/runs/email-ida")[1]
    banner = _banners(page)
    assert "Set to run again, not started yet. Dana (ops) asked on " in banner
    assert kept in banner and "Only the program that owns this run starts it" in banner
    # The trace keeps a row for what had failed, and its panel has the error.
    rows = {node: (name, sub, marks, word) for node, name, sub, marks, word in _rows(page)}
    assert rows["n-before-retry"] == (
        "send",
        "failed before Dana (ops) retried it",
        ["before a retry"],
        "failed",
    )
    panel = _text(_panel(page, "n-before-retry"))
    assert "A record from before a retry." in panel
    assert "MailDown the mail server answered 503" in panel
    # Events, the operator actions and the report say the same, as does the command line.
    assert kept in _text(page.split("<ol class='events'>", 1)[1].split("</ol>", 1)[0])
    assert kept in _text(_section(page, "Operator actions"))
    assert kept in _text(_section(page, "Report"))
    assert runs_main(["report", "email-ida", "--store", store]) == 0
    assert kept in capsys.readouterr().out
    events = run_report(store, "email-ida")["events"]
    assert events[-1]["value"]["was"]["step"] == "tool:send:0"

    # A loop limit names no step: the record says what stopped the run.
    code, refused = _act(base, "email-quin", "retry", by="Dana (ops)", step="1")
    assert code == 409 and "came after the reply this retry replaces" in str(refused)
    # Its last reply asked for a tool, and nothing says whether that one began.
    code, refused = _act(base, "email-quin", "retry", by="Dana (ops)", step="3")
    assert code == 409 and "1 tool call with no stored result came after" in str(refused)
    named = ["tool:read_contact:id-t1"]
    assert _act(base, "email-quin", "retry", by="Dana (ops)", step="3", only=named)[0] == 200
    limited = _banners(_fetch(base, "/ui/runs/email-quin")[1])
    assert "Until then the run had failed with LoopLimit: run email-quin has called" in limited


def test_a_decided_approval_says_who_decided_and_offers_no_decision(
    fresh: tuple[str, str],
) -> None:
    base, store = fresh
    asked = request_of(store, "email-mia", "review.send.0")
    sent = {"by": "Dana (ops)", "note": "ok per ticket", "step": "review.send.0", "request": asked}
    assert _act(base, "email-mia", "approve", **sent)[0] == 200

    page = _fetch(base, "/ui/runs/email-mia")[1]
    banner = _banners(page)
    assert "Approved by Dana (ops) on " in banner and "Note: ok per ticket" in banner
    assert "The run goes on the next time it is started." in banner
    assert "Only the program that owns this run starts it" in banner
    assert "Waiting for a person" not in banner
    # Nothing is left to decide: the buttons are off, say why, and carry no request.
    assert _enabled(page) == {"pause", "cancel"}
    for verb in ("approve", "deny"):
        assert _why_not(page, verb).startswith("Approved by Dana (ops) on ")
    assert "data-request=" not in page
    assert _by_name(page)["review"] == (["not started since"], "approved")
    approvals = _section(page, "Approvals")
    assert "<span class='badge s-approved'>approved</span> by <b>Dana (ops)</b>" in approvals
    assert "it takes this decision at its next start" in approvals
    # A second decision is refused in words, and the script says so without a status code.
    status, body = _act(base, "email-mia", "deny", **{**sent, "by": "Eve"})
    assert status == 409 and "was already decided: approve by Dana (ops)" in body["detail"]
    assert "say('Not done: ' + (why ||" in page and "'Not done (' + reply.status" not in page
    assert "This approval is not waiting for a decision any more." in page

    # The overview owes it to nobody, and the run list says where it stands.
    overview = _fetch(base, "/ui")[1]
    waiting = _section(overview, "Needs a person")
    table, _, decided = waiting.partition("<p class='small decided'>")
    assert "/ui/runs/email-mia" not in table and "/ui/runs/email-kit" in table
    assert "Already decided, waiting to be started again:" in decided
    assert "/ui/runs/email-mia" in decided
    listed = _text(_fetch(base, "/ui/runs?q=email-mia")[1])
    assert "decided, goes on at its next start" in listed

    # A denial of a step list's approval: tick or a POST /runs starts it, and no worker of
    # this server does on its own.
    asked = request_of(store, "email-jon", "review")
    assert _act(base, "email-jon", "deny", by="Dana (ops)", step="review", request=asked)[0] == 200
    denied = _banners(_fetch(base, "/ui/runs/email-jon")[1])
    assert "Denied by Dana (ops) on " in denied
    assert "The run stops as denied the next time it is started. The scheduled job" in denied
    assert "A worker of this server" not in denied

    # Once the run has taken the decision, the page shows it as before.
    assert _act(base, "email-ida", "approve", by="x", step="review.send.0", request="0")[0] == 409


def _mail(to: str, subject: str, body: str) -> str:
    return "sent"


def test_text_in_another_script_is_shown_as_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "ja.sqlite")
    sent = {"to": "tanaka@example.jp", "subject": "ご返金のお知らせ", "body": "田中様 — José <b>"}
    turns = [ScriptedTurn(tool_calls=(ToolCall("b1", "send_email", json.dumps(sent)),))]
    send_email = durable_tool(_mail, system="mail", approval="review")
    with pytest.raises(RunSuspended):
        with wrap_messages(
            FakeMessages(turns, model="claude-haiku-5-5"), store=store, run_id="ja-1", spend_cap=1.0
        ) as client:
            reply = client.messages.create(
                model="claude-haiku-5-5",
                max_tokens=64,
                messages=[{"role": "user", "content": "田中様に送ってください"}],
            )
            send_email(**reply.content[0].input)

    with _served(store) as (_service, base):
        page = _fetch(base, "/ui/runs/ja-1")[1]
        overview = _fetch(base, "/ui")[1]
    # As written, still escaped: next to Approve and Deny, and in the overview's summary.
    banner = page.split("<div class='banner s-waiting'>", 1)[1].split("</div>", 1)[0]
    assert "ご返金のお知らせ" in banner and "田中様 — José &lt;b&gt;" in banner
    assert "田中様 — José &lt;b&gt;" in _section(overview, "Needs a person")
    assert "\\u" not in banner and "\\u" not in _section(overview, "Needs a person")
    # The Report tab too, where the model's turn holds the call as JSON text.
    report_tab = _section(page, "Report")
    assert "田中様" in report_tab and "\\u7530" not in report_tab
    # A long unbroken summary wraps in its cell: it does not push the next column away.
    assert "td .call { overflow-wrap: anywhere; }" in overview

    # The command line and the report print it the same way.
    assert runs_main(["show", "ja-1", "--store", store]) == 0
    assert "田中様 — José <b>" in capsys.readouterr().out
    said = render_report(run_report(store, "ja-1"))
    assert "田中様" in said and "\\u7530" not in said
    # A name in another script is found by typing it.
    lines = (RunLine(run_id="r-1", input={"customer": "José Muñoz"}),)
    assert [line.run_id for line in filter_runs(lines, query="josé")] == ["r-1"]


def test_a_separate_model_call_and_a_refused_start_read_plainly(tmp_path: Path) -> None:
    store = str(tmp_path / "side.sqlite")
    turns = [ScriptedTurn(content="one"), ScriptedTurn(content="two")]

    def start(first: str) -> None:
        fake = FakeMessages(turns, model="claude-haiku-5-5")
        with wrap_messages(fake, store=store, run_id="side-1", spend_cap=1.0) as client:
            for text in (first, "a helper question"):
                client.messages.create(
                    model="claude-haiku-5-5",
                    max_tokens=8,
                    messages=[{"role": "user", "content": text}],
                )

    start("hello")
    # A start with another first message is refused, and the done run stays done.
    with pytest.raises(StepMismatch):
        start("something else")

    with _served(store) as (_service, base):
        page = _fetch(base, "/ui/runs/side-1")[1]
    # The second call did not go on from the first: it is a model call of its own.
    assert _names(page)[1:] == ["turn 1", "model call 1 (separate conversation)"]
    banner = _banners(page)
    assert "The last start was refused, and it changed nothing. run side-1 step 0 was" in banner
    assert "give new work a new run id (StepMismatch)." in banner
    events = _text(page.split("<ol class='events'>", 1)[1].split("</ol>", 1)[0])
    assert "start refused a start was refused and changed nothing: StepMismatch: run" in events
    said = render_report(run_report(store, "side-1"))
    assert "Last start refused at 20" in said and "new run id.." not in said


def test_a_new_run_page_does_not_open_scrolled_to_a_panel(seeded: tuple[str, str]) -> None:
    page = _fetch(seeded[0], "/ui/runs/email-ana")[1]
    # The row a page opens on is selected without writing ``#n-...`` to the address: a
    # browser scrolls a page to the fragment its address has when it finishes loading.
    assert "if (first) select(first, false, true);" in page
    assert "if (!quiet && location.hash !== '#' + id)" in page
    # A label says what Hit and Miss mean, and that it changes nothing.
    assert "Hit: yes" in page and "Miss: no" in page
    assert "A label is a note for your team. It changes nothing in the run." in page


class _Blocks(HTMLParser):
    """Each tag, and the text of each ``script`` and ``style`` element as a browser hashes it."""

    def __init__(self, page: str) -> None:
        super().__init__(convert_charrefs=False)
        self.found: dict[str, list[str]] = {"script": [], "style": []}
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self._open: str | None = None
        self.feed(page)
        self.scripts, self.styles = self.found["script"], self.found["style"]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))
        if tag in self.found:
            self._open = tag
            self.found[tag].append("")

    def handle_endtag(self, tag: str) -> None:
        if tag == self._open:
            self._open = None

    def handle_data(self, data: str) -> None:
        if self._open:
            self.found[self._open][-1] += data


def _sha(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


def _assert_own_policy(path: str, page: str, headers) -> None:
    """The page names its one script and one style and loads nothing from elsewhere."""

    found = _Blocks(page)
    assert len(found.scripts) == 1 and len(found.styles) == 1, path
    policy = dict(
        part.strip().split(" ", 1) for part in headers["Content-Security-Policy"].split(";")
    )
    assert policy["default-src"] == "'none'"
    assert policy["script-src"] == _sha(found.scripts[0]), path
    assert policy["style-src"] == _sha(found.styles[0]), path
    assert policy["connect-src"] == "'self'" and policy["form-action"] == "'self'"
    assert policy["frame-ancestors"] == "'none'" and policy["base-uri"] == "'none'"
    assert "style-src-attr" not in policy
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Referrer-Policy"] == "no-referrer"
    for tag, attrs in found.tags:
        # No inline style or handler, and no address on another host.
        assert "style" not in attrs, (path, tag)
        assert not [name for name in attrs if name.startswith("on")], (path, tag)
        for name in ("href", "src", "action"):
            # A path on this server, or a place on this page.
            assert (attrs.get(name) or "/").startswith(("/", "#")), (path, tag, attrs)
        assert tag not in ("link", "img", "iframe", "object", "embed"), (path, tag)
    assert "http://" not in page and "https://" not in page, path
    assert "prefers-color-scheme: dark" in found.styles[0]


def test_every_page_loads_nothing_from_elsewhere_and_names_its_own_script(seeded) -> None:
    for path in _PAGES:
        status, page, headers = _fetch(seeded[0], path)
        assert status == 200, path
        _assert_own_policy(path, page, headers)


_EVIL = "<script>alert(1)</script>'\"><img src=x onerror=alert(2)>&lt;"


def _hostile_store(tmp_path: Path) -> str:
    """A store whose goal, input, tool result, tenant and denial are all markup."""

    store = str(tmp_path / "evil.sqlite")

    def start() -> Any:
        return run(
            name="evil",
            goal=_EVIL,
            steps=(
                Step("look", tool="look", system="crm", access="read"),
                Step("ok", approval=True),
                Step("send", tool="look", system="crm", access="read"),
            ),
            tools=(Tool("look", lambda: {"html": _EVIL}),),
            store=store,
            run_id="evil-1",
            input={"note": _EVIL},
            tool_allow={"crm"},
            tenant_id="<b>bold</b>",
        )

    assert start().status == "waiting"
    deny(store, "evil-1", "ok", by=_EVIL, note=_EVIL, request=request_of(store, "evil-1", "ok"))
    assert start().status == "denied"
    return store


def test_hostile_text_in_the_store_is_escaped_on_every_page(tmp_path: Path) -> None:
    with _served(_hostile_store(tmp_path), tasks=TASKS) as (_service, base):
        for path in ("/ui", "/ui/runs", "/ui/runs/evil-1", "/", "/ui/runs?q=%3Cscript%3Ex"):
            status, page, _headers = _fetch(base, path)
            assert status == 200, path
            found = _Blocks(page)
            assert len(found.scripts) == 1, path
            assert "img" not in {tag for tag, _attrs in found.tags}, path
            assert not [attrs for tag, attrs in found.tags if tag == "b" and attrs], path
            assert not [attrs for _tag, attrs in found.tags if "onerror" in attrs], path
            assert "<script>alert" not in page and "<img" not in page, path
            assert "<b>bold" not in page, path
            # The script holds the run as JSON, where a ``<`` is written as an escape.
            assert "</script>" not in found.scripts[0]
        page = _fetch(base, "/ui/runs/evil-1")[1]
        assert "&lt;script&gt;alert(1)&lt;/script&gt;&#39;&#34;&gt;&lt;img" in page
        assert "&lt;b&gt;bold&lt;/b&gt;" in page and "&amp;lt;" in page
        assert "\\u003cscript>alert(1)" in page
        assert "value='&lt;script&gt;x'" in _fetch(base, "/ui/runs?q=%3Cscript%3Ex")[1]
        overview = _fetch(base, "/ui")[1]
        assert "&lt;b&gt;bold&lt;/b&gt;" in overview
        assert "denied by &lt;script&gt;alert(1)" in overview


def test_the_pages_sit_behind_the_token_host_and_cross_site_checks(tmp_path: Path) -> None:
    store = str(tmp_path / "demo.sqlite")
    seed(store)
    with _served(store, tasks=TASKS, token=TOKEN) as (_service, base):
        for path in _PAGES:
            status, body, headers = _fetch(base, path)
            assert status == 401 and headers["WWW-Authenticate"] == "Bearer", path
            assert json.loads(body) == {"error": "Unauthorized"} and "email-" not in body
            assert _fetch(base, path, Authorization="Bearer wrong")[0] == 401, path
            assert _fetch(base, path, **BEARER)[0] == 200, path
            # Another Host is refused before the token is looked at.
            assert _fetch(base, path, Host="evil.example", **BEARER)[0] == 403, path

        # What the page's Approve button sends: a same-origin JSON POST with the token.
        url = base + "/runs/email-jon/approve"
        asked = asked_request(store, "email-jon")
        body = json.dumps({"by": "lee", "note": "Go ahead", "step": "review", "request": asked})
        origin = {"Origin": base, "Sec-Fetch-Site": "same-origin"}
        assert _exchange(url, body.encode(), headers=origin)[0] == 401
        cross = {"Origin": "http://evil.example", "Sec-Fetch-Site": "cross-site", **BEARER}
        assert _exchange(url, body.encode(), headers=cross)[0] == 403
        assert run_status(store, "email-jon").ready is False
        status, raw, _headers = _exchange(url, body.encode(), headers={**origin, **BEARER})
        assert status == 200 and json.loads(raw)["decision"] == "approve", raw
        page = _fetch(base, "/ui/runs/email-jon", **BEARER)[1]
        assert "lee approved review" in _text(_section(page, "Operator actions"))
        assert "Go ahead" in page

        # Pause and resume, as the buttons send them.
        for verb, shown in (("pause", True), ("resume", False)):
            sent = json.dumps({"by": "ops"}).encode()
            url = f"{base}/runs/email-mia/{verb}"
            assert _exchange(url, sent, headers={**origin, **BEARER})[0] == 200
            page = _fetch(base, "/ui/runs/email-mia", **BEARER)[1]
            assert ("<b>Paused</b>" in page) is shown


def test_an_empty_store_has_pages_too(tmp_path: Path) -> None:
    with _served(tmp_path / "none.sqlite", tasks=TASKS) as (_service, base):
        status, overview, headers = _fetch(base, "/ui")
        # The store file is not there: the page says that, not that the store has no runs.
        assert status == 200 and "No store yet: the first run creates it." in overview
        assert "runs in this store" not in overview and "No runs in this store" not in overview
        _assert_own_policy("/ui", overview, headers)
        status, root, headers = _fetch(base, "/")
        assert status == 200
        _assert_own_policy("/", root, headers)
        status, listed, _headers = _fetch(base, "/ui/runs?status=done")
        assert status == 200 and "No run matches." in listed
        assert _fetch(base, "/ui/")[0] == 200
        assert _fetch(base, "/ui/nothing")[0] == 404
        # The pages take GET only: a POST finds no route.
        assert _exchange(base + "/ui", b"{}")[0] == 404
    assert not (tmp_path / "none.sqlite").exists()


def test_the_scan_reads_spend_waits_and_problems(seeded: tuple[str, str]) -> None:
    with open_readonly(seeded[1]) as reader:
        found = scan(reader)
    assert len(found.runs) == 16
    by_id = {line.run_id: line for line in found.runs}
    pilot = by_id["email-jon"]
    waits = (pilot.status, pilot.waiting_step, pilot.waiting_kind)
    assert waits == ("waiting", "review", "approval")
    assert pilot.deadline is not None
    assert (pilot.tenant, pilot.task, pilot.input) == ("south", "follow_up", {"contact": "jon"})
    assert pilot.settled_usd == pytest.approx(0.02) and pilot.spend_cap == pytest.approx(0.10)
    problems = {run_id: by_id[run_id].problem_kind for run_id in by_id}
    assert {key: problems[key] for key in ("email-ed", "email-gus", "email-quin")} == {
        "email-ed": "cap",
        "email-gus": "cap",
        "email-quin": "limit",
    }
    assert (problems["email-ida"], problems["email-di"]) == ("failed", "refused")
    assert (problems["email-cy"], problems["email-fay"]) == ("denied", "")
    assert by_id["email-kit"].paused.startswith("paused by ops-oncall")

    rows = {row.tenant: row for row in tenant_rows(found.runs, {"north": 0.06, "new": 1})}
    # North: four searches at $0.01, a step list's $0.02 draft, and the turns' fractions of
    # a cent.
    assert rows["north"].runs == 6 and rows["north"].full
    assert rows["north"].total_usd == pytest.approx(0.06, abs=0.001)
    assert rows["south"].cap is None and not rows["south"].full
    assert rows["south"].runs == 9
    assert rows["south"].total_usd == pytest.approx(0.11, abs=0.001)
    assert rows["new"].runs == 0 and rows["new"].total_usd == 0
    # Today's spend is a part of the total, and the seeded story ends now.
    total = sum(row.total_usd for row in rows.values())
    assert 0 < sum(row.today_usd for row in rows.values()) <= total


def test_a_step_took_the_time_since_the_runs_previous_recorded_moment() -> None:
    start = datetime(2027, 1, 2, 9, tzinfo=UTC)

    def at(seconds: float) -> str:
        return (start + timedelta(seconds=seconds)).isoformat()

    def attempt(seconds: float, cause: str, outcome: str, charge: float) -> dict:
        return {"at": at(seconds), "cause": cause, "outcome": outcome, "charge_usd": charge}

    report: Any = {
        "run_id": "r",
        "steps": [
            {
                "name": "read",
                "kind": "tool",
                "tool": "read",
                "at": at(1),
                "status": "done",
                "attempts": [attempt(1, "first", "done", 0)],
            },
            {
                "name": "draft",
                "kind": "model",
                "model": "m-1",
                "at": at(4),
                "status": "done",
                "attempts": [
                    attempt(2.5, "first", "error", 0.01),
                    attempt(4, "retry", "done", 0.02),
                ],
            },
            {"name": "ok", "kind": "approval", "at": at(4), "status": "done", "attempts": []},
            {"name": "later", "kind": "tool", "at": None, "attempts": []},
        ],
        "events": [
            {
                "at": at(3605),
                "field": "approval",
                "value": {"step": "ok", "decision": "approve", "by": "x", "at": at(3604)},
            }
        ],
    }
    rows = {row["name"]: row for row in step_rows(report, None, start)}
    assert rows["read"]["took"] == pytest.approx(1.0)
    assert rows["draft"]["took"] == pytest.approx(3.0)
    assert rows["draft"]["cost"] == pytest.approx(0.03) and rows["draft"]["tries"] == 2
    assert rows["ok"]["took"] == pytest.approx(3600.0)
    assert rows["later"]["took"] is None and rows["later"]["status"] == "started"
    assert not any(row["replayed"] for row in rows.values())
    # Without the moment the run opened, the first step has nothing to be measured from.
    assert step_rows(report)[0]["took"] is None


@pytest.mark.parametrize(
    ("seconds", "shown"),
    [(30, "in under a minute"), (-600, "10 min ago"), (7200, "in 2 h"), (-3 * 86400, "3 d ago")],
)
def test_a_time_reads_relative_to_now(seconds: int, shown: str) -> None:
    from keel.serve.ui.parts import _relative

    now = datetime.now(UTC)
    assert _relative(now + timedelta(seconds=seconds), now) == shown
