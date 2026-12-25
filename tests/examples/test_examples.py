"""Each example runs as its README says."""

import asyncio
import inspect
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import closing
from operator import attrgetter
from pathlib import Path
from types import SimpleNamespace

import pytest
import tests.byo_messages as byo_anthropic
import tests.byo_openai as byo_openai
from examples.email_agent import CALL_COST, POLICY, STEPS, TASKS, TOOLS, Systems, follow_up
from examples.email_agent.__main__ import main as email_main
from examples.email_agent.demo import main as seeder_main
from examples.email_agent.demo import seed
from examples.note_agent import main as note_main
from examples.onboarding.demo import main as onboarding_main
from examples.onboarding.workflow import RUN_ID, VAULT
from examples.research_agent import CALL_COST as RESEARCH_CALL_COST
from examples.research_agent import FULL_COST, MODEL_STEPS, NOTES, SOURCES, crash_points
from examples.research_agent import main as research_main
from tests.support import request_of

from examples import email_loop
from keel import (
    App,
    FakeMessages,
    PermissionDenied,
    RunSuspended,
    ScriptedTurn,
    Step,
    ToolCall,
    approve,
    deny,
    list_runs,
    retry_from,
    run_report,
    run_status,
    wrap_async_messages,
    wrap_async_openai,
    wrap_messages,
    wrap_openai,
)
from keel._money import usd
from keel.errors import BudgetExceeded, StepMismatch
from keel.llm.types import CompletionRequest, Message
from keel.ops.actions import cancel_run
from keel.ops.health import last_tick
from keel.ops.overview import run_lines
from keel.ops.readmodel import load_graph
from keel.runtime.control import mark_queued, operator_status, stored_cap
from keel.serve.ui.run import RunPage, render_page
from keel.spend.guard import DEFAULT_MAX_OUTPUT_TOKENS, estimate_input_tokens
from keel.spend.ledger import SpendLedger
from keel.spend.pricing import GPT5_MINI, HAIKU, cost_usd
from keel.store.db import Store
from keel.store.readonly import open_readonly
from keel.wrappers.messages import _message

_ROOT = Path(__file__).resolve().parents[2]


def _clean_env(monkeypatch) -> None:
    for name in ("KEEL_TOOL_ALLOW", "KEEL_POLICY", "KEEL_SPEND_CAP", "KEEL_ACCOUNT_CAP"):
        monkeypatch.delenv(name, raising=False)


def _settled(store, run_id: str | None = None) -> list:
    with closing(SpendLedger(store)) as ledger:
        return [row for row in ledger.rows(run_id) if row.status == "settled"]


def _snippet(name: str) -> str:
    return (_ROOT / "docs" / "snippets" / name).read_text(encoding="utf-8")


def _email_agent_story(tmp_path: Path, printed: str) -> None:
    assert printed == _snippet("email.out")
    systems = Systems.beside(tmp_path / "agent.sqlite")
    assert [row["to"] for row in systems.sent()] == [
        "ana@oakline.example",
        "ben@tidewater.example",
    ]  # the crash did not resend
    # The denied run stopped at the review: its note stays and nothing was sent.
    assert [(note["contact"], note["text"]) for note in systems.notes()] == [
        ("ana", "Draft: A quick note for Ana"),
        ("ben", "Draft: A quick note for Ben"),
        ("cy", "Draft: A quick note for Cy"),
    ]
    assert "denied by sam, so the run is denied; emails sent: 0" in printed
    assert "restart: done, replayed contact, history, research, draft, log_draft, review" in printed
    assert "done, skipped review; emails sent: 1" in printed
    assert "refused before any step: [('send', 'mail', 'write')]" in printed
    assert "the model was not called: tenant north" in printed


def _email_loop_story(tmp_path: Path, printed: str) -> None:
    assert printed == _snippet("email-loop.out")
    # The process that died had sent the email; the next start found it and did not resend.
    assert [email["to"] for email in email_loop.outbox()] == ["ana@oakline.example"]
    assert "it died right after the mail server took the email (exit 1)" in printed
    assert "model calls: 1 (two turns came from the store)" in printed
    assert "search refused: run email-gus spent $0.04 of its $0.05 cap" in printed
    assert "send refused: mail write is not in tenant trial's tools" in printed
    store = str(tmp_path / "agent.sqlite")
    approval = [
        step for step in run_report(store, "email-ana")["steps"] if step["kind"] == "approval"
    ]
    assert [step["status"] for step in approval] == ["done"]
    assert run_status(store, "email-gus").status == "failed"
    assert run_status(store, "email-di").status == "denied"


def _onboarding_story(tmp_path: Path, out: str) -> None:
    for line in (
        "refused before it ran: system 'hr' is not allowed to write",
        "HR calls made: []",
        "the stored result says 'Bearer [redacted]'",
        "accounts that exist: ['A-1'] (one, not two)",
        "run waiting on 'laptop_shipped'; status waiting",
        "run waiting on 'admin_ok'",
        "run failed: verify failed: manager m-9 was not messaged",
        "run done; check passed: {'verified': True}",
        "messages sent to: ['nobody', 'm-9']",
        "old config: failed: verify failed: manager m-9 was not messaged",
        "fixed config: done",
        "Status: **done**. Every step finished.",
        "Waited: signal received: tracking: 1Z-EXAMPLE-0042",
        "it-lead approved admin_ok. Note: standard engineer access.",
        "ops-oncall asked to run again from notify_manager",
        "- notify_manager: **miss** by hr-lead.",
        "HR token found in the store file: no",
    ):
        assert line in out
    assert re.search(r"approval recorded: approve by it-lead at \d{4}-\d{2}-\d{2}T", out)
    assert out.index("run failed: verify failed") < out.index("check passed:")
    report = run_report(str(tmp_path / "onboarding.sqlite"), RUN_ID)
    assert report["status"] == "done"
    accounts = json.loads((tmp_path / "systems" / "accounts.json").read_text())["accounts"]
    assert [(a["id"], a["role"]) for a in accounts] == [("A-1", "admin")]
    for token in VAULT.values():
        assert token not in out
        assert token not in json.dumps(report, default=str)


@pytest.mark.parametrize(
    ("main", "check"),
    [
        pytest.param(email_main, _email_agent_story, id="email_agent"),
        pytest.param(email_loop.main, _email_loop_story, id="email_loop"),
        pytest.param(onboarding_main, _onboarding_story, id="onboarding"),
    ],
)
def test_an_example_prints_its_story_and_leaves_what_it_says(
    main, check, tmp_path, monkeypatch, capsys
) -> None:
    _clean_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    assert main(["--dir", str(tmp_path)]) == 0
    check(tmp_path, capsys.readouterr().out)


def test_the_note_example_drafts_once_and_then_skips(tmp_path, capsys) -> None:
    path = str(tmp_path / "note.sqlite")
    assert note_main(["--store", path, "--run-id", "note-1"]) == 0
    assert note_main(["--store", path, "--run-id", "note-1"]) == 0
    assert capsys.readouterr().out == (
        f"{path}\nHello Dana\nran: lookup, draft\n{path}\nHello Dana\nreplayed: lookup, draft\n"
    )


def test_the_documented_command_runs_from_the_root(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k not in {"KEEL_TOOL_ALLOW", "KEEL_POLICY"}}
    env["PYTHONPATH"] = f"{_ROOT / 'src'}:{_ROOT}"
    ran = subprocess.run(
        [sys.executable, "-m", "examples.onboarding", "--dir", str(tmp_path)],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ran.returncode == 0, ran.stderr
    assert "Status: **done**" in ran.stdout


# The email loop: one wrapped tool loop with a guarded send.


@pytest.fixture
def outbox(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "outbox.jsonl"
    monkeypatch.setattr(email_loop, "OUTBOX", path)
    _clean_env(monkeypatch)
    return path


def _guarded(client, tmp_path, contact: str) -> str:
    return email_loop.follow_up(client, str(tmp_path / "loop.sqlite"), contact, "north")


@pytest.mark.usefixtures("outbox")
def test_a_contact_we_wrote_to_before_is_sent_without_a_review(tmp_path) -> None:
    assert _guarded(email_loop.scripted("ben"), tmp_path, "ben") == "Sent a follow-up to Ben."
    assert [email["to"] for email in email_loop.outbox()] == ["ben@oakline.example"]
    with pytest.raises(RunSuspended):
        _guarded(email_loop.scripted("cy"), tmp_path, "cy")  # a first contact waits
    assert len(email_loop.outbox()) == 1


@pytest.mark.usefixtures("outbox")
def test_a_tool_name_the_model_made_up_goes_back_to_it_as_an_error(tmp_path) -> None:
    client = FakeMessages(
        [
            ScriptedTurn(tool_calls=(ToolCall("t1", "delete_contact", '{"contact": "ana"}'),)),
            ScriptedTurn(content="There is no such tool."),
        ],
        model=email_loop.MODEL,
    )

    assert _guarded(client, tmp_path, "ana") == "There is no such tool."
    result = client.calls[-1]["messages"][-1]["content"][0]
    assert (result["tool_use_id"], result["is_error"]) == ("t1", True)
    assert result["content"] == "unknown tool: delete_contact"
    assert email_loop.outbox() == []


def test_the_loop_stops_at_its_turn_limit(tmp_path, monkeypatch) -> None:
    _clean_env(monkeypatch)
    turn = ScriptedTurn(tool_calls=(ToolCall("t1", "read_contact", '{"contact": "ana"}'),))
    client = FakeMessages([turn] * 20, model=email_loop.MODEL)

    with pytest.raises(RuntimeError, match="no answer after 8 turns"):
        _guarded(client, tmp_path, "ben")
    assert len(client.calls) == email_loop.MAX_TURNS


def test_every_tool_has_a_schema_that_names_its_arguments() -> None:
    for spec in email_loop.TOOL_SPECS:
        schema = spec["input_schema"]
        arguments = set(inspect.signature(email_loop.TOOLS[spec["name"]]).parameters)
        assert set(schema["properties"]) == set(schema["required"]) == arguments, spec["name"]
        assert schema["additionalProperties"] is False


# The email agent: a step list with a review, a check and a policy file.


def test_the_step_and_tool_names_are_the_ones_the_docs_use() -> None:
    steps = "contact history research draft log_draft review send verify"
    assert [step.name for step in STEPS] == steps.split()
    tools = "read_contact past_threads company_news log_draft send verify"
    assert [tool.name for tool in TOOLS] == tools.split()
    assert STEPS[-1].check is True
    assert list(TASKS) == ["follow_up"]


def test_the_policy_file_names_every_system_the_steps_touch() -> None:
    systems = {step.system for step in STEPS if step.system}
    assert systems == {"crm", "inbox", "search", "mail"}
    assert {grant.split(":")[0] for grant in POLICY.tools} == systems
    assert POLICY.tenant_caps is not None
    caps = dict(POLICY.tenant_caps)
    assert set(caps) == {"north", "south", "trial"}
    # Tenant north pays for three drafts, and the fourth does not fit.
    assert 3 * CALL_COST <= caps["north"] < 4 * CALL_COST


def _review(store: str, run_id: str, by: str) -> None:
    approve(store, run_id, "review", by=by, request=request_of(store, run_id, "review"))


def test_an_email_waits_for_review_and_is_sent_once(tmp_path: Path) -> None:
    store = str(tmp_path / "email.sqlite")
    systems = Systems.beside(store)

    first = follow_up("ana", store)
    assert first.status == "waiting"
    assert first.waiting_on is not None and first.waiting_on.step == "review"
    assert systems.sent() == []
    assert [note["contact"] for note in systems.notes()] == ["ana"]

    _review(store, "email-ana", "sam")
    second = follow_up("ana", store)
    assert second.status == "done"
    assert second.replayed == ("contact", "history", "research", "draft", "log_draft")
    assert second.charged_usd == pytest.approx(CALL_COST)
    [message] = systems.sent()
    assert message["to"] == "ana@oakline.example"
    assert "second office" in message["body"]

    # A third start replays everything: nothing is sent or charged again.
    assert follow_up("ana", store).status == "done"
    assert len(systems.sent()) == 1
    assert run_status(store, "email-ana").charged_usd == pytest.approx(CALL_COST)


def test_a_contact_we_wrote_to_before_needs_no_review(tmp_path: Path) -> None:
    store = str(tmp_path / "email.sqlite")
    result = follow_up("ben", store)
    assert result.status == "done" and result.skipped == ("review",)
    assert "seats on the team plan" in Systems.beside(store).sent()[0]["body"]


def test_a_lost_reply_does_not_send_the_email_twice(tmp_path: Path) -> None:
    store = str(tmp_path / "email.sqlite")
    systems = Systems.beside(store)
    follow_up("gus", store, systems=systems)
    _review(store, "email-gus", "lee")
    systems.lose_next_reply = True
    assert follow_up("gus", store, systems=systems).status == "done"
    assert len(systems.sent()) == 1
    steps = {step["name"]: step for step in run_report(store, "email-gus")["steps"]}
    assert [item["outcome"] for item in steps["send"]["attempts"]] == ["error", "reconciled"]
    assert steps["verify"]["status"] == "done"


def test_the_check_fails_a_run_whose_email_went_out_twice(tmp_path: Path) -> None:
    store = str(tmp_path / "email.sqlite")
    systems = Systems.beside(store)
    follow_up("ben", store, systems=systems)
    [row] = systems.sent()
    systems.send(row["to"], row["subject"], row["body"], reference=row["reference"])

    retry_from(store, "email-ben", "verify", by="ops")
    again = follow_up("ben", store, systems=systems)
    assert again.status == "failed"
    assert "ben@tidewater.example got 2 emails" in str(again.reason)


def test_a_denied_email_stops_the_run_before_the_send(tmp_path: Path) -> None:
    store = str(tmp_path / "email.sqlite")
    systems = Systems.beside(store)
    follow_up("cy", store)
    assert len(systems.notes()) == 1
    request = request_of(store, "email-cy", "review")
    deny(store, "email-cy", "review", by="sam", note="not now", request=request)
    assert follow_up("cy", store).status == "denied"
    assert systems.sent() == []
    assert run_status(store, "email-cy").status == "denied"
    # A later start goes no further.
    assert follow_up("cy", store).status == "denied"
    assert systems.sent() == []


def test_a_tenant_that_may_not_send_is_refused_before_any_step(tmp_path: Path) -> None:
    store = str(tmp_path / "email.sqlite")
    systems = Systems.beside(store)
    with pytest.raises(PermissionDenied, match="'mail' is not allowed to write"):
        follow_up("di", store)
    assert systems.calls() == []
    assert run_status(store, "email-di").status == "denied"


_SEEDED = {
    "email-fay": ("north", "done"),
    "email-ana": ("north", "done"),
    "email-nia": ("south", "done"),
    "email-ben": ("north", "done"),
    "email-cy": ("north", "denied"),
    "email-oto": ("north", "done"),
    "email-hal": ("south", "interrupted"),
    "email-gus": ("south", "failed"),
    "email-ida": ("south", "failed"),
    "email-ed": ("north", "failed"),
    "email-di": ("trial", "denied"),
    "email-jon": ("south", "waiting"),
    "email-kit": ("south", "waiting (paused)"),
    "email-lou": ("south", "cancelled"),
    "email-quin": ("south", "failed"),
    "email-mia": ("south", "waiting"),
}
# The two runs that are the step list; every other run is the wrapped tool loop.
_STEP_LISTS = {"email-cy", "email-jon"}


def test_the_seeder_fills_a_store_with_every_state(tmp_path: Path) -> None:
    store = tmp_path / "demo.sqlite"
    found = seed(store)
    assert {run_id: (tenant, status) for run_id, tenant, status in found} == _SEEDED

    rows = {row["run_id"]: row for row in list_runs(str(store))}
    assert {row["tenant_id"] for row in rows.values()} == {"north", "south", "trial"}
    # Wrapped tool loops have model steps 0, 1, 2; the step lists have named steps.
    for run_id in _SEEDED:
        names = [step["name"] for step in run_report(str(store), run_id)["steps"]]
        if run_id in _STEP_LISTS:
            assert names[:3] == ["contact", "history", "research"], run_id
        else:
            assert names[0] == "0", run_id
    assert len(_STEP_LISTS) * 4 < len(_SEEDED)

    # Five emails reached the mail server once each, though the process that sent ana's died
    # before Keel stored the send.
    sent = [message["to"] for message in Systems.beside(store).sent()]
    assert sorted(sent) == sorted(
        f"{name}@{company}.example"
        for name, company in (
            ("fay", "riverbend"),
            ("ana", "oakline"),
            ("nia", "pinecrest"),
            ("ben", "tidewater"),
            ("oto", "marlow"),
        )
    )
    ana = run_report(str(store), "email-ana")
    send = [step for step in ana["steps"] if step["name"] == "tool:send:0"][0]
    assert [item["outcome"] for item in send["attempts"]] == ["reconciled"]

    assert rows["email-ed"]["stopped_by_cap"] is True  # the tenant's cap
    assert rows["email-gus"]["stopped_by_cap"] is True  # the run's cap
    assert rows["email-ida"]["stopped_by_cap"] is False
    assert run_status(str(store), "email-quin").stopped_by_limit is True
    gus = run_report(str(store), "email-gus")
    assert gus["spend"]["settled_usd"] == pytest.approx(0.04, abs=0.001)  # four searches

    assert run_status(str(store), "email-jon").wait_name == "review"
    assert run_report(str(store), "email-jon")["status"] == "waiting"
    assert run_status(str(store), "email-mia").wait_name == "review.send.0"
    refused = run_report(str(store), "email-di")
    assert {step["name"] for step in refused["steps"] if step.get("denied")} == {"tool:send:0"}
    assert run_report(str(store), "email-cy")["status"] == "denied"
    assert "ops-oncall" in run_report(str(store), "email-kit")["paused"]
    with open_readonly(str(store)) as reader:
        assert last_tick(reader) is not None

    with pytest.raises(FileExistsError):
        seed(store)


def test_the_seeder_command_prints_each_run(tmp_path: Path, capsys) -> None:
    store = tmp_path / "demo.sqlite"
    assert seeder_main(["--store", str(store)]) == 0
    out = capsys.readouterr().out
    assert "email-jon" in out and "waiting" in out
    assert f"16 runs in {store}" in out
    assert "--app examples.email_agent:TASKS" in out
    with pytest.raises(SystemExit):
        seeder_main(["--store", str(store)])


# The research agent: crash points, caps and live mode, run as the README runs it.


def _store(cwd: Path, backend: str, name: str) -> str:
    if backend == "postgres":
        from postgres_dsn import require_postgres

        return require_postgres()
    return str(cwd / f"{name.replace(':', '-')}.sqlite")


def _run_id(backend: str, name: str) -> str:
    return name if backend == "sqlite" else f"{name}-{uuid.uuid4().hex[:8]}"


def _research_env(tmp_path: Path) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(home)
    env["PYTHONPATH"] = os.pathsep.join((str(_ROOT / "src"), str(_ROOT)))
    env["KEEL_LEDGER_PATH"] = str(home / "spend.sqlite")
    env["KEEL_ACCOUNT_CAP"] = "1000000"
    for name in ("KEEL_LIVE", "KEEL_ALLOW_NETWORK", "RESEARCH_CRASH_AT", "RESEARCH_READY"):
        env.pop(name, None)
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("OPENAI_API_KEY", None)
    return env


def _research_command(store: str, run_id: str, *extra: str) -> list[str]:
    return [
        *(sys.executable, "-m", "examples.research_agent"),
        *("--store", store, "--effects", "notes.txt", "--run-id", run_id, *extra),
    ]


def _finish(
    cwd: Path, env: dict[str, str], store: str, run_id: str, *, spend_cap: float | None = None
) -> subprocess.CompletedProcess[str]:
    extra = () if spend_cap is None else ("--spend-cap", str(spend_cap))
    ran = subprocess.run(
        _research_command(store, run_id, *extra),
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    return ran


def _kill(cwd: Path, env: dict[str, str], store: str, run_id: str, point: str) -> None:
    ready = cwd / "ready"
    proc = subprocess.Popen(
        _research_command(store, run_id, "--crash-at", point, "--ready", str(ready)),
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 10
        while not ready.is_file():
            if proc.poll() is not None:
                out, err = proc.communicate()
                raise AssertionError(f"{point} exited before the park\n{out}\n{err}")
            if time.time() > deadline:
                raise AssertionError(f"{point} never parked")
            time.sleep(0.02)
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=5)


def _expire(store: str, run_id: str) -> None:
    with Store(store) as db, db.transaction() as conn:
        conn.execute(
            "UPDATE spend SET lease_expires_at = ? WHERE run_id = ? AND status = 'reserved'",
            (1.0, run_id),
        )
        conn.execute(
            "UPDATE idempotency SET lease_expires_at = ? "
            "WHERE status = 'in_progress' AND key LIKE ?",
            ("1970-01-01T00:00:00+00:00", f"{run_id}:%"),
        )


def _assert_report(stdout: str) -> None:
    """The summary quotes every fetched note, and the answer is built from the summary."""

    summary, answer = stdout.strip().split("\n- Fix tried: ")[0], stdout.strip().splitlines()[-1]
    for note in NOTES.values():
        assert note in stdout
    assert summary.startswith(f"- Load: {NOTES['alpha']}.")
    assert answer.startswith(f"The queue backs up because {NOTES['alpha']}")
    assert NOTES["delta"] in answer


def _assert_once(path: Path, run_id: str, store: str, *, point: str = "") -> None:
    keys = [line.split("\t", 1)[0] for line in path.read_text(encoding="utf-8").splitlines()]
    assert keys == [f"{run_id}:fetch_{source}" for source in SOURCES], point
    with closing(SpendLedger(store)) as ledger:
        settled = [row for row in ledger.rows(run_id) if row.status == "settled"]
        assert ledger.total(run_id) == pytest.approx(FULL_COST)
        assert [row for row in ledger.rows(run_id) if row.status == "reserved"] == []
    assert sorted(row.step_key for row in settled) == sorted(
        f"{run_id}:{name}" for name in MODEL_STEPS
    )
    assert len(settled) == len(MODEL_STEPS)


def _graph_status(store: str, run_id: str) -> str:
    with open_readonly(store) as reader:
        return load_graph(reader, run_id).nodes[0].status


def test_a_kill_at_every_step_finishes_once(tmp_path: Path, backend: str) -> None:
    env = _research_env(tmp_path)
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    clean_id = _run_id(backend, "clean")
    clean_store = _store(clean_dir, backend, "clean")
    clean = _finish(clean_dir, env, clean_store, clean_id)
    _assert_report(clean.stdout)
    _assert_once(clean_dir / "notes.txt", clean_id, clean_store)

    for point in crash_points():
        work = tmp_path / point.replace(":", "-")
        work.mkdir()
        store = _store(work, backend, point)
        run_id = _run_id(backend, "research-1")
        _kill(work, env, store, run_id, point)
        _expire(store, run_id)
        finished = _finish(work, env, store, run_id)
        assert finished.stdout.strip() == clean.stdout.strip(), point
        _assert_once(work / "notes.txt", run_id, store, point=point)


def test_a_short_cap_stops_and_a_raised_cap_finishes(tmp_path: Path, backend: str) -> None:
    env = _research_env(tmp_path)
    work = tmp_path / "cap"
    work.mkdir()
    store = _store(work, backend, "cap")
    run_id = _run_id(backend, "research-1")
    low = RESEARCH_CALL_COST * (len(MODEL_STEPS) - 1)
    assert _finish(work, env, store, run_id, spend_cap=low).stdout.strip() == "stopped"
    status = run_status(store, run_id, spend_cap=low)
    assert status.failed is True
    assert status.settled == len(MODEL_STEPS) - 1
    assert status.settled_usd == pytest.approx(low)
    assert status.over_cap is False
    assert _graph_status(store, run_id) == "failed"
    with open_readonly(store) as reader:
        page = render_page(RunPage(tuple(run_lines(reader))), load_graph(reader, run_id))
    assert "BudgetExceeded" in page
    assert f"cap {usd(low)}" in page

    _assert_report(_finish(work, env, store, run_id, spend_cap=1.0).stdout)
    done = run_status(store, run_id, spend_cap=1.0)
    assert done.failed is False
    assert done.settled == len(MODEL_STEPS)
    assert done.settled_usd == pytest.approx(FULL_COST)
    assert done.over_cap is False
    _assert_once(work / "notes.txt", run_id, store)
    assert _graph_status(store, run_id) == "done"


def test_a_small_cap_is_printed_in_full(tmp_path: Path) -> None:
    work = tmp_path / "tiny"
    work.mkdir()
    env = _research_env(tmp_path)
    ran = _finish(work, env, str(work / "tiny.sqlite"), "tiny", spend_cap=0.004)
    assert ran.stdout.strip() == "stopped"
    assert "cap=0.004000" in ran.stderr


def test_live_mode_refuses_without_the_spend_flag() -> None:
    assert research_main(["--live", "--spend-cap", "0.25"]) == 2
    assert research_main(["--live", "--i-understand-this-spends"]) == 2


def test_live_mode_without_a_key_says_which_to_set(tmp_path, monkeypatch, capsys) -> None:
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "KEEL_API_KEY", "KEEL_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KEEL_ALLOW_NETWORK", "")  # main sets it: put it back afterwards
    live = ["--live", "--i-understand-this-spends", "--spend-cap", "0.25"]
    assert research_main([*live, "--store", str(tmp_path / "live.sqlite")]) == 2
    assert "set ANTHROPIC_API_KEY or OPENAI_API_KEY" in capsys.readouterr().err


def _capped(store: str, cap: float, reply) -> App:
    return App(
        name="note",
        goal="Write a one-line note",
        steps=(Step("a"), Step("b")),
        spend_cap=cap,
        tools=(),
        store=store,
        model=reply,
        call_cost=0.01,
    )


def _has_key(store: str, key: str) -> bool:
    with Store(store) as db:
        return db.fetchone("SELECT key FROM idempotency WHERE key = ?", (key,)) is not None


def _assert_word(store: str, run_id: str, word: str) -> None:
    with Store(store, policy=None) as db:
        assert operator_status(db, run_id) == word
        assert operator_status(store, run_id) == word
        assert load_graph(db, run_id).nodes[0].status == word
    assert run_status(store, run_id, spend_cap=1.0).status == word


def _cancel(store: str, run_id: str) -> None:
    cancel_run(store, run_id, by="ops", note="scale in")
    _assert_word(store, run_id, "cancelled")


def _drain(store: str, run_id: str) -> None:
    mark_queued(store, run_id)
    assert _has_key(store, f"{run_id}:drain")
    _assert_word(store, run_id, "interrupted")


@pytest.mark.parametrize("during", [_cancel, _drain], ids=["cancel", "drain"])
def test_a_raised_cap_resume_can_be_cancelled_and_drained(
    tmp_path: Path, backend: str, during
) -> None:
    store = _store(tmp_path, backend, "hold")
    run_id = _run_id(backend, during.__name__.strip("_"))
    release, arrived = threading.Event(), threading.Event()
    gate = {"park": False}

    def reply(step) -> str:
        if gate["park"]:
            arrived.set()
            assert release.wait(5)
        return step.goal

    with pytest.raises(BudgetExceeded):
        _capped(store, 0.01, reply).run(run_id)
    assert run_status(store, run_id, spend_cap=0.01).failed is True
    gate["park"] = True
    errors: list[BaseException] = []

    def resume() -> None:
        try:
            _capped(store, 1.0, reply).run(run_id)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=resume)
    thread.start()
    try:
        assert arrived.wait(5)
        _assert_word(store, run_id, "running")
        during(store, run_id)
        assert run_status(store, run_id, spend_cap=1.0).failed is False
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert errors == []
    assert not _has_key(store, f"{run_id}:failed")


def test_a_lower_cap_replaces_the_stored_one(tmp_path: Path, backend: str) -> None:
    store = _store(tmp_path, backend, "lower")
    run_id = _run_id(backend, "lower")
    for cap in (1.0, 0.01):
        _capped(store, cap, lambda step: step.goal).run(run_id)
        with Store(store) as db:
            assert stored_cap(db, run_id) == pytest.approx(cap)


# The bring-your-own loops: the Messages and OpenAI wrappers around a client the caller has.


@pytest.mark.parametrize(
    ("module", "sdk"),
    [("keel.wrappers.messages", "anthropic"), ("keel.wrappers.openai_loop", "openai")],
)
def test_a_wrapper_does_not_import_its_sdk_or_kill_a_process(module: str, sdk: str) -> None:
    __import__(module)
    source = Path(sys.modules[module].__file__).read_text(encoding="utf-8")
    for line in source.splitlines():
        stripped = line.strip()
        assert stripped != f"import {sdk}"
        assert not stripped.startswith(f"from {sdk}")
        assert "os.kill" not in stripped
        assert "SIGKILL" not in stripped


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


@pytest.mark.parametrize(
    ("example", "turn_key"),
    [
        pytest.param(byo_anthropic, "", id="anthropic"),
        pytest.param(byo_openai, "chat:", id="openai"),
    ],
)
def test_a_killed_loop_resumes_without_recalling_or_rebilling(
    tmp_path: Path, example, turn_key: str
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    store = tmp_path / "byo.sqlite"

    def run(log: str, run_id: str, cap: float, kill_after: str = "", tool_log: Path | None = None):
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
        env.pop("KEEL_LEDGER_PATH", None)
        env.update(HOME=str(home), USERPROFILE=str(home), KEEL_BYO_STORE=str(store))
        env.update(KEEL_BYO_RUN=run_id, KEEL_BYO_SPEND_CAP=str(cap))
        env.update(KEEL_BYO_CALL_LOG=str(tmp_path / log), KEEL_BYO_KILL_AFTER=kill_after)
        env["KEEL_BYO_TOOL_LOG"] = "" if tool_log is None else str(tool_log)
        return subprocess.run(
            [sys.executable, example.__file__],
            cwd=_ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
        )

    def assert_billed_once(run_id: str, turns: int) -> None:
        rows = _settled(store, run_id)
        keys = [f"{run_id}:{turn_key}{index}" for index in range(turns)]
        assert sorted(row.step_key for row in rows) == keys
        assert all(row.cost_usd == pytest.approx(example.TURN_COST) for row in rows)

    plain = run("calls.log", "plain", cap=1.0)
    assert plain.returncode == 0, plain.stderr
    assert plain.stdout.strip() == example.EXAMPLE_ANSWER
    assert _lines(tmp_path / "calls.log") == ["0", "1"]

    assert run("killed.log", "resume", cap=1.0, kill_after="1").returncode == -9
    assert _lines(tmp_path / "killed.log") == ["0"]
    second = run("killed.log", "resume", cap=1.0)
    assert second.returncode == 0, second.stderr
    assert second.stdout.strip() == plain.stdout.strip()
    assert _lines(tmp_path / "killed.log") == ["0", "1"]
    assert_billed_once("resume", turns=2)

    assert run("tight.log", "tight", cap=example.TURN_COST, kill_after="1").returncode == -9
    refused = run("tight.log", "tight", cap=example.TURN_COST)
    assert refused.returncode != 0
    assert "exceeds" in refused.stderr
    assert _lines(tmp_path / "tight.log") == ["0"]
    assert_billed_once("tight", turns=1)
    assert not (home / ".keel_spend.sqlite").exists()

    # The kill is after the tool row is stored, so the tool is not called again.
    once = tmp_path / "once.tools"
    assert run("once.log", "once", cap=1.0, kill_after="2", tool_log=once).returncode == -9
    assert _lines(once) == ["lookup"]
    resumed = run("once.log", "once", cap=1.0, tool_log=once)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.stdout.strip() == example.EXAMPLE_ANSWER
    assert _lines(once) == ["lookup"]


def test_the_messages_adapter_prices_usage_and_replays_a_finished_turn(tmp_path: Path) -> None:
    import keel.wrappers.messages as messages

    store = str(tmp_path / "price.sqlite")
    client = byo_anthropic.client_for()
    for _ in range(2):
        with closing(
            wrap_messages(client, store=store, spend_cap=1.0, run_id="price", rates=(1.0, 2.0))
        ) as wrapped:
            assert byo_anthropic.run_loop(wrapped) == byo_anthropic.EXAMPLE_ANSWER
        assert client.calls == [0, 1]
    rows = _settled(store, "price")
    assert len(rows) == 2
    # rates=(1, 2) replace the Haiku table. 100 * $1 + 100_000 * $2, per million.
    assert all(
        row.cost_usd == pytest.approx((100 * 1.0 + 100_000 * 2.0) / 1_000_000) for row in rows
    )
    assert messages.wrap_messages is wrap_messages


def test_create_works_from_a_running_loop(tmp_path: Path) -> None:
    client = byo_anthropic.client_for()

    async def inside(wrapped) -> str:
        return byo_anthropic.run_loop(wrapped)

    store = str(tmp_path / "loop.sqlite")
    with closing(wrap_messages(client, store=store, spend_cap=1.0, run_id="loop")) as wrapped:
        assert asyncio.run(inside(wrapped)) == byo_anthropic.EXAMPLE_ANSWER
    assert client.calls == [0, 1]


class NotGiven:
    """Stand-in for the SDK sentinel. The hash checks this type name."""


class Omit:
    """Stand-in whose repr includes a memory address, as the SDK sentinel does."""

    def __repr__(self) -> str:
        return f"<omit at {id(self)}>"


def _turn(*, content: str = "Look up the note.") -> dict:
    return {
        "model": byo_anthropic.MODEL,
        "max_tokens": 256,
        "tools": byo_anthropic.TOOLS,
        "messages": [{"role": "user", "content": content}],
    }


def _messages(client, store: Path, run_id: str, cap: float = 1.0):
    return closing(wrap_messages(client, store=str(store), spend_cap=cap, run_id=run_id))


def test_a_new_messages_field_is_not_a_replay(tmp_path: Path) -> None:
    from keel.wrappers.messages import _request_hash

    def digest(**changed) -> str:
        return _request_hash(dict(kwargs, **changed), byo_anthropic.MODEL)

    kwargs = _turn()
    base = digest()
    carried = dict(kwargs, timeout=30, extra_headers={"x-request-id": "1"})
    thinking = {"type": "enabled", "budget_tokens": 100}
    assert digest(timeout=30, extra_headers={"x-request-id": "1"}) == base
    assert digest(thinking=thinking) != base
    for unset in (None, NotGiven(), Omit()):
        assert digest(thinking=unset) == base
    # Two Omit instances must not pick up repr() memory addresses.
    assert digest(thinking=Omit()) == digest(thinking=Omit())
    assert digest(extra_query={"beta": "1"}, timeout=30) == base
    assert digest(extra_body={"top_k": 1}) != base
    assert digest(metadata={"user_id": "a"}) != base
    assert digest(service_tier="auto") != base
    assert digest(system=NotGiven()) == base
    assert digest(system=Omit()) == base
    assert digest(system=Omit()) == digest(system=Omit())
    # tools was really set. Replacing that list with None is a different request.
    assert digest(tools=None) != base

    store = tmp_path / "thinking.sqlite"
    client = _Tiny()
    with _messages(client, store, "think") as wrapped:
        assert wrapped.messages.create(**kwargs).stop_reason == "end_turn"
        assert client.calls == [256]
        assert wrapped.messages.create(**carried).stop_reason == "end_turn"
        assert client.calls == [256]
    # A start whose first request sets a real thinking config is another request: refused.
    with _messages(client, store, "think") as changed:
        with pytest.raises(StepMismatch, match="run think step 0"):
            changed.messages.create(**dict(kwargs, thinking=thinking))
    assert client.calls == [256]

    with _messages(client, store, "think") as resumed:
        assert resumed.messages.create(**dict(kwargs, thinking=None)).stop_reason == "end_turn"
        assert client.calls == [256]
        with_system = resumed.messages.create(**dict(kwargs, system=NotGiven()))
    assert with_system.stop_reason == "end_turn"
    assert client.calls == [256]

    bare = {key: value for key, value in kwargs.items() if key != "tools"}
    with _messages(client, store, "tools") as omitted:
        omitted.messages.create(**bare)
    assert client.calls == [256, 256]
    with _messages(client, store, "tools") as followed:
        followed.messages.create(**dict(bare, tools=Omit()))
    assert client.calls == [256, 256]


def test_a_different_request_at_the_same_step_is_not_replayed(tmp_path: Path) -> None:
    store = tmp_path / "hash.sqlite"
    client = byo_anthropic.client_for()
    with _messages(client, store, "same") as wrapped:
        assert wrapped.messages.create(**_turn()).stop_reason == "tool_use"
    assert client.calls == [0]

    # A start whose first request differs from the stored one replays nothing, calls nothing.
    with _messages(client, store, "same") as changed:
        with pytest.raises(StepMismatch, match="run same step 0"):
            changed.messages.create(**_turn(content="A different note."))
    assert client.calls == [0]
    with _messages(client, store, "same") as again:
        assert again.messages.create(**_turn()).stop_reason == "tool_use"
    assert client.calls == [0]

    trim_client = byo_anthropic.client_for()
    trimmed = dict(
        _turn(),
        messages=[
            {"role": "user", "content": "Look up the note."},
            {"role": "assistant", "content": [{"type": "text", "text": "trimmed"}]},
            {"role": "user", "content": "shorter"},
        ],
    )
    with _messages(trim_client, store, "trim") as finished:
        assert byo_anthropic.run_loop(finished) == byo_anthropic.EXAMPLE_ANSWER
        assert trim_client.calls == [0, 1]
        # A trimmed transcript later in the same start is not answered from the stored turn:
        # it is a turn of its own, sent to the model and stored beside the first.
        assert finished.messages.create(**trimmed).stop_reason == "end_turn"
    assert trim_client.calls == [0, 1, 1]
    assert sorted(row.step_key.partition("~")[0] for row in _settled(store, "trim")) == [
        "trim:0",
        "trim:1",
        "trim:1",
    ]
    with _messages(trim_client, store, "trim") as replayed:
        assert byo_anthropic.run_loop(replayed) == byo_anthropic.EXAMPLE_ANSWER
        assert replayed.messages.create(**trimmed).stop_reason == "end_turn"
    assert trim_client.calls == [0, 1, 1]

    other_client = byo_anthropic.client_for()
    with _messages(other_client, store, "other") as other:
        assert other.messages.create(**_turn()).stop_reason == "tool_use"
    assert other_client.calls == [0]
    assert client.calls == [0]


def test_a_list_tool_result_keeps_its_text() -> None:
    content = [{"type": "text", "text": "the note"}, {"type": "text", "text": " is ready"}]
    message = _message(
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_lookup", "content": content}],
        }
    )
    assert message.content == "the note is ready"


# Scripted clients, each with the ``calls`` its wrapper must not add to on a replay.

_HI = [{"role": "user", "content": "hi"}]
_ONE_TOKEN = SimpleNamespace(prompt_tokens=1, completion_tokens=1)


class _Tiny:
    """A Messages client: ``calls`` lists the ``max_tokens`` of each call."""

    def __init__(self, *, stop_reason: str = "end_turn", text: str = "ok") -> None:
        self.calls: list = []
        self.messages = self
        self._reply = SimpleNamespace(
            stop_reason=stop_reason,
            model=HAIKU,
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            content=(SimpleNamespace(type="text", text=text),),
        )

    def create(self, **kwargs):
        self.calls.append(kwargs.get("max_tokens"))
        return self._reply


def _chat_reply(finish: str, text: str, usage=_ONE_TOKEN):
    message = SimpleNamespace(role="assistant", content=text, tool_calls=None)
    choice = SimpleNamespace(finish_reason=finish, message=message)
    return SimpleNamespace(model=GPT5_MINI, usage=usage, choices=[choice])


class _Chat:
    def __init__(self, finish: str = "stop", text: str = "ok", usage=_ONE_TOKEN) -> None:
        self.reply = _chat_reply(finish, text, usage)
        self.calls: list = []

    def create(self, **kwargs):
        self.calls.append(1)
        return self.reply


class _Responses:
    def __init__(self, status: str = "completed", text: str = "ok", reason=None) -> None:
        self.calls: list = []
        self.reply = SimpleNamespace(
            model=GPT5_MINI,
            status=status,
            incomplete_details=None if reason is None else SimpleNamespace(reason=reason),
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            output=[
                SimpleNamespace(
                    type="message",
                    role="assistant",
                    content=[SimpleNamespace(type="output_text", text=text)],
                )
            ],
        )

    def create(self, **kwargs):
        self.calls.append(1)
        return self.reply


def _chat_client(*args, **kwargs) -> SimpleNamespace:
    return SimpleNamespace(chat=SimpleNamespace(completions=_Chat(*args, **kwargs)))


def _responses_client(*args, **kwargs) -> SimpleNamespace:
    return SimpleNamespace(responses=_Responses(*args, **kwargs))


class _AsyncCounted:
    """An async client for both APIs; ``calls`` counts every call."""

    def __init__(self) -> None:
        self.calls = 0
        self.messages = self
        self.chat = SimpleNamespace(completions=self)
        self.responses = self

    async def create(self, **kwargs):
        self.calls += 1
        if "input" in kwargs:
            return SimpleNamespace(id="resp_async", status="completed", output=[])
        if "messages" in kwargs and kwargs["model"] == HAIKU:
            return _Tiny()._reply
        return _chat_reply("stop", "ok")


def _wrapped(wrap, client, store: Path, run_id: str, cap: float = 1.0):
    return closing(wrap(client, store=str(store), spend_cap=cap, run_id=run_id))


def _openai(client, store: Path, run_id: str, cap: float = 1.0):
    return _wrapped(wrap_openai, client, store, run_id, cap)


def _cap_between(model: str) -> float:
    """A cap that fits the default output reservation and not one of 8192 tokens."""

    request = CompletionRequest(messages=[Message(role="user", content="hi")], model=model)
    estimate_in = estimate_input_tokens(request)
    low = cost_usd(model, estimate_in, DEFAULT_MAX_OUTPUT_TOKENS)
    high = cost_usd(model, estimate_in, 8192)
    assert low < high
    return (low + high) / 2


_ANTHROPIC = "messages"
_CHAT = "chat.completions"
_RESPONSES = "responses"


@pytest.mark.parametrize(
    ("wrap", "client", "api", "wide"),
    [
        pytest.param(
            wrap_messages,
            _Tiny,
            _ANTHROPIC,
            {"model": HAIKU, "max_tokens": 8192, "messages": _HI},
            id="messages-max_tokens",
        ),
        pytest.param(
            wrap_openai,
            _chat_client,
            _CHAT,
            {"model": GPT5_MINI, "max_tokens": 8192, "messages": _HI},
            id="chat-max_tokens",
        ),
        pytest.param(
            wrap_openai,
            _responses_client,
            _RESPONSES,
            {"model": GPT5_MINI, "max_output_tokens": 8192, "input": "hi"},
            id="responses-max_output_tokens",
        ),
    ],
)
def test_the_output_token_limit_is_reserved_before_the_call(
    tmp_path: Path, wrap, client, api: str, wide: dict
) -> None:
    client = client()
    resource = attrgetter(api)(client)
    cap = _cap_between(wide["model"])
    with (
        _wrapped(wrap, client, tmp_path / "cap.sqlite", "wide", cap) as wrapped,
        pytest.raises(BudgetExceeded, match="exceeds"),
    ):
        attrgetter(api)(wrapped).create(**wide)
    assert resource.calls == []

    narrow = {key: value for key, value in wide.items() if "max" not in key}
    with _wrapped(wrap, client, tmp_path / "cap.sqlite", "narrow", cap) as wrapped:
        attrgetter(api)(wrapped).create(**narrow)
    assert len(resource.calls) == 1
    if api == _ANTHROPIC:
        assert resource.calls == [None]


@pytest.mark.parametrize(
    ("wrap", "client", "api", "kwargs", "stopped", "calls"),
    [
        pytest.param(
            wrap_messages,
            lambda: _Tiny(stop_reason="max_tokens", text="partial"),
            _ANTHROPIC,
            {"model": HAIKU, "max_tokens": 16, "messages": _HI},
            lambda reply: reply.stop_reason == "max_tokens",
            [16],
            id="messages-max_tokens",
        ),
        pytest.param(
            wrap_openai,
            lambda: _chat_client("length", "partial", None),
            _CHAT,
            {"model": GPT5_MINI, "max_tokens": 16, "messages": _HI},
            lambda reply: reply.choices[0].finish_reason == "length",
            [1],
            id="chat-length",
        ),
        pytest.param(
            wrap_openai,
            lambda: _responses_client("incomplete", "partial", reason="max_output_tokens"),
            _RESPONSES,
            {"model": GPT5_MINI, "max_output_tokens": 16, "input": "hi"},
            lambda reply: reply.incomplete_details.reason == "max_output_tokens",
            [1],
            id="responses-max_output_tokens",
        ),
    ],
)
def test_a_stop_at_the_token_limit_is_kept_on_replay(
    tmp_path: Path, wrap, client, api: str, kwargs: dict, stopped, calls: list
) -> None:
    client = client()
    for _ in range(2):
        with _wrapped(wrap, client, tmp_path / "stop.sqlite", "stop") as wrapped:
            assert stopped(attrgetter(api)(wrapped).create(**kwargs))
    assert attrgetter(api)(client).calls == calls


@pytest.mark.parametrize(
    ("wrap", "kwargs"),
    [
        pytest.param(wrap_async_messages, {"model": HAIKU, "messages": _HI}, id="messages"),
        pytest.param(wrap_async_openai, {"model": GPT5_MINI, "messages": _HI}, id="openai"),
    ],
)
async def test_async_create_awaits_the_client_and_replays(tmp_path: Path, wrap, kwargs) -> None:
    client = _AsyncCounted()
    api = _ANTHROPIC if wrap is wrap_async_messages else _CHAT
    kwargs = dict(kwargs, max_tokens=32)
    with _wrapped(wrap, client, tmp_path / "async.sqlite", "async") as wrapped:
        first = await attrgetter(api)(wrapped).create(**kwargs)
        assert client.calls == 1
        second = await attrgetter(api)(wrapped).create(**kwargs)
    assert client.calls == 1
    if api == _ANTHROPIC:
        assert first.stop_reason == second.stop_reason == "end_turn"
    else:
        assert first.choices[0].finish_reason == "stop"
        assert second.choices[0].message.content == "ok"


def test_chat_and_responses_replay_and_refuse_a_changed_request(tmp_path: Path) -> None:
    store = tmp_path / "both.sqlite"
    client = byo_openai.client_for()
    with _openai(client, store, "chat") as wrapped:
        assert byo_openai.run_chat(wrapped) == byo_openai.EXAMPLE_ANSWER
    assert client.chat.completions.calls == [0, 1]
    with _openai(client, store, "chat") as again:
        assert byo_openai.run_chat(again) == byo_openai.EXAMPLE_ANSWER
        assert client.chat.completions.calls == [0, 1]
    # A start whose first request differs from the stored one is refused before any call.
    changed = [{"role": "user", "content": "A different note."}]
    with _openai(client, store, "chat") as other:
        with pytest.raises(StepMismatch, match="run chat step chat:0"):
            other.chat.completions.create(model=byo_openai.MODEL, max_tokens=256, messages=changed)
    assert client.chat.completions.calls == [0, 1]

    for _ in range(2):
        with _openai(client, store, "resp") as responses:
            assert byo_openai.run_responses(responses) == byo_openai.EXAMPLE_ANSWER
        assert client.responses.calls == [0, 1]


def test_unset_openai_arguments_match_an_omitted_field(tmp_path: Path) -> None:
    from keel.wrappers.byo import hash_call
    from keel.wrappers.openai_loop import _IGNORED

    def digest(**changed) -> str:
        return hash_call(dict(kwargs, **changed), byo_openai.MODEL, ignored=_IGNORED)

    kwargs = {"model": byo_openai.MODEL, "max_tokens": 256, "messages": _HI}
    base = digest()
    assert digest(timeout=30, extra_query={"a": "1"}, idempotency_key="k") == base
    assert digest(reasoning_effort=None) == base
    assert digest(reasoning_effort=NotGiven()) == base
    assert digest(reasoning_effort={"effort": "low"}) != base

    client = _chat_client()
    for changed in ({}, {"reasoning_effort": None}):
        with _openai(client, tmp_path / "unset.sqlite", "unset") as wrapped:
            wrapped.chat.completions.create(**kwargs, **changed)
        assert client.chat.completions.calls == [1]


def test_missing_usage_and_zeros_are_not_billed_as_zero(tmp_path: Path) -> None:
    store = tmp_path / "usage.sqlite"
    kwargs = {"model": GPT5_MINI, "max_tokens": 16, "messages": _HI}
    with _openai(_chat_client("length", "partial", None), store, "usage") as wrapped:
        wrapped.chat.completions.create(**kwargs)
    [row] = _settled(store, "usage")
    assert row.cost_usd > 0

    zero = SimpleNamespace(prompt_tokens=0, completion_tokens=0)
    with _openai(_chat_client("stop", "free", usage=zero), store, "zero") as wrapped:
        wrapped.chat.completions.create(**kwargs)
    # A reply with text cannot have used no tokens: zeros settle at the estimate too.
    assert _settled(store, "zero")[0].cost_usd == pytest.approx(row.cost_usd)


def test_a_responses_chain_calls_twice_and_replays(tmp_path: Path) -> None:
    store = tmp_path / "chain.sqlite"
    client = byo_openai.client_for()
    with _openai(client, store, "chain") as wrapped:
        assert byo_openai.run_responses(wrapped) == byo_openai.EXAMPLE_ANSWER
    assert client.responses.calls == [0, 1]
    assert sorted(row.step_key for row in _settled(store, "chain")) == [
        "chain:responses:0",
        "chain:responses:resp_lookup",
    ]

    with _openai(client, store, "chain") as replay:
        assert byo_openai.run_responses(replay) == byo_openai.EXAMPLE_ANSWER
        assert client.responses.calls == [0, 1]
        first = replay.responses.create(
            model=byo_openai.MODEL,
            max_output_tokens=256,
            input=[{"role": "user", "content": "Look up the note."}],
            tools=byo_openai.RESPONSE_TOOLS,
        )
    assert first.id == "resp_lookup"
    assert client.responses.calls == [0, 1]


def test_stream_is_refused_before_the_client(tmp_path: Path) -> None:
    store = tmp_path / "stream.sqlite"
    chat, responses = _Chat(), _Responses()
    client = SimpleNamespace(chat=SimpleNamespace(completions=chat), responses=responses)
    with _openai(client, store, "stream") as wrapped:
        with pytest.raises(ValueError, match="does not stream"):
            wrapped.chat.completions.create(model=GPT5_MINI, messages=_HI, stream=True)
        with pytest.raises(ValueError, match="does not stream"):
            wrapped.responses.create(model=GPT5_MINI, input="hi", stream=True)
    assert chat.calls == responses.calls == []

    counted = _AsyncCounted()

    async def refuse(wrapped) -> None:
        with pytest.raises(ValueError, match="does not stream"):
            await wrapped.chat.completions.create(model=GPT5_MINI, messages=_HI, stream=True)
        with pytest.raises(ValueError, match="does not stream"):
            await wrapped.responses.create(model=GPT5_MINI, input="hi", stream=True)

    with _wrapped(wrap_async_openai, counted, store, "stream-async") as wrapped:
        asyncio.run(refuse(wrapped))
    assert counted.calls == 0
