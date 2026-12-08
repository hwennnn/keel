"""R10: a person marks a run a miss, and a replay shows the fix holds.

A replay runs the fixed send and check on what the run saw; real HR and chat are not touched.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pytest
from tests.fake_systems import FakeChat, FakeHR
from tests.support import request_of

from keel import Step, Tool, approve, render_report, run, run_report
from keel._clock import override_clock
from keel.errors import ReplayMissing, UnknownRun, UnknownStep
from keel.llm.fake import FakeLLM
from keel.ops.cli import main as runs_main
from keel.ops.learning import RecordedLLM, label, labels, recording, replay
from keel.runtime.drain import clear_drain
from keel.serve.app import Service
from keel.store.db import Store

_HIRE = {"h-1": {"name": "Sam Lee", "start": "2027-01-04", "manager": "m-9"}}


def _steps():
    return (
        Step("read_hire", tool="read_hire", system="hr", access="read"),
        Step("draft"),
        Step("admin_ok", approval=True),
        Step("send", tool="send", system="chat"),
        Step("verify", tool="verify", system="chat", access="read", check=True),
    )


def _tools(hr: FakeHR, chat: FakeChat, *, fixed: bool):
    def send(prior: dict) -> dict:
        text = prior["draft"]["text"]
        if fixed:
            text += f" You start on {prior['read_hire']['start']}."
        return chat.send(prior["read_hire"]["manager"], text)

    def verify(prior: dict) -> list[str]:
        sent = prior["send"]["text"]
        if not fixed:
            return [] if sent else ["nothing was sent"]
        start = prior["read_hire"]["start"]
        return [] if start in sent else [f"the welcome has no start date {start}"]

    return (
        Tool("read_hire", lambda: hr.read_hire("h-1")),
        Tool("send", send),
        Tool("verify", verify),
    )


def _original(tmp_path: Path) -> tuple[str, FakeHR, FakeChat]:
    store = str(tmp_path / "prod.sqlite")
    hr = FakeHR(tmp_path / "hr.json", _HIRE)
    chat = FakeChat(tmp_path / "chat.json")
    kwargs = dict(
        name="onboard",
        goal="Welcome Sam Lee",
        steps=_steps(),
        tools=_tools(hr, chat, fixed=False),
        store=store,
        model=lambda step: "Welcome to the team, Sam!",
        run_id="onboard-1",
        tool_allow={"hr:read", "chat"},
    )
    assert run(**kwargs).status == "waiting"
    approve(
        store,
        "onboard-1",
        "admin_ok",
        by="it-lead",
        request=request_of(store, "onboard-1", "admin_ok"),
    )
    assert run(**kwargs).outputs["verify"] == {"verified": True}
    return store, hr, chat


def _replay(store: str, tmp_path: Path, *, fixed: bool, into: str, chat_name: str, **extra):
    """Replay the run with the send and check live, against a scratch HR and chat.

    ``check_fixed`` runs the fixed check on the old send.
    """

    hr = FakeHR(tmp_path / "scratch-hr.json", {})
    chat = FakeChat(tmp_path / chat_name)
    check = _tools(hr, chat, fixed=extra.pop("check_fixed", fixed))[2:]
    return replay(
        store,
        "onboard-1",
        name="onboard",
        goal="Welcome Sam Lee",
        steps=_steps(),
        tools=_tools(hr, chat, fixed=fixed)[:2] + check,
        into=into,
        live=("send", "verify"),
        tool_allow={"hr:read", "chat"},
        **extra,
    ), chat


def test_a_miss_label_and_a_replay_that_shows_the_fix_holds(tmp_path: Path, capsys) -> None:
    store, hr, chat = _original(tmp_path)
    hr_calls, sent = hr.calls(), chat.messages()

    label(store, "onboard-1", "hit", by="hr-lead")
    label(store, "onboard-1", "miss", by="hr-lead", step="send", note="no start date")
    argv = ["label", "onboard-1", "miss", "--by", "hr-ops", "--store", store, "--note", "agreed"]
    assert runs_main(argv) == 0
    capsys.readouterr()
    assert [(item["step"], item["verdict"], item["by"]) for item in labels(store, "onboard-1")] == [
        ("send", "miss", "hr-lead"),
        (None, "miss", "hr-ops"),
    ]
    page = render_report(run_report(store, "onboard-1"))
    assert "## Labels" in page
    assert "- send: **miss** by hr-lead. Note: no start date." in page
    assert "- whole run: **miss** by hr-ops. Note: agreed." in page

    rec = recording(store, "onboard-1")
    assert rec.outputs["draft"] == {"text": "Welcome to the team, Sam!"}
    assert rec.signals["admin_ok"]["by"] == "it-lead"

    old, _ = _replay(
        store,
        tmp_path,
        fixed=False,
        check_fixed=True,
        into=str(tmp_path / "old.sqlite"),
        chat_name="old.json",
    )
    assert old.status == "failed"
    assert old.reason == "verify failed: the welcome has no start date 2027-01-04"

    result, new_chat = _replay(
        store, tmp_path, fixed=True, into=str(tmp_path / "new.sqlite"), chat_name="new.json"
    )
    assert result.outputs["verify"] == {"verified": True}
    assert new_chat.messages()[0]["text"] == ("Welcome to the team, Sam! You start on 2027-01-04.")
    assert result.outputs["read_hire"] == _HIRE["h-1"]
    assert FakeHR(tmp_path / "scratch-hr.json").calls() == []
    assert hr.calls() == hr_calls
    assert chat.messages() == sent


def test_the_replay_model_is_a_fake_llm_that_plays_back_each_step(tmp_path: Path) -> None:
    store, _hr, _chat = _original(tmp_path)
    rec = recording(store, "onboard-1")
    llm = rec.llm()
    assert isinstance(llm, RecordedLLM)
    assert isinstance(llm, FakeLLM)
    assert llm.replies == {"draft": "Welcome to the team, Sam!"}


def test_a_tool_step_that_is_neither_recorded_nor_live_is_refused(tmp_path: Path) -> None:
    store, hr, chat = _original(tmp_path)
    steps = _steps()[:2] + (Step("new_step", tool="read_hire", system="hr", access="read"),)
    with pytest.raises(ReplayMissing, match="new_step"):
        replay(
            store,
            "onboard-1",
            name="onboard",
            goal="g",
            steps=steps,
            tools=_tools(hr, chat, fixed=True),
            into=str(tmp_path / "r.sqlite"),
            tool_allow={"hr:read", "chat"},
        )
    with pytest.raises(ValueError, match="another store"):
        replay(store, "onboard-1", steps=steps, into=store, name="o", goal="g")


@pytest.mark.parametrize(
    "kwargs",
    [{"verdict": "maybe", "by": "x"}, {"verdict": "hit", "by": " "}],
)
def test_a_bad_label_is_refused(tmp_path: Path, kwargs) -> None:
    store, _hr, _chat = _original(tmp_path)
    verdict = kwargs.pop("verdict")
    with pytest.raises(ValueError):
        label(store, "onboard-1", verdict, **kwargs)
    assert json.dumps(labels(store, "onboard-1")) == "[]"


def test_a_label_over_http(tmp_path: Path) -> None:
    store, _hr, _chat = _original(tmp_path)
    service = Service(store, token="t", tasks={})
    _host, port = service.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps({"verdict": "miss", "by": "hr-lead", "step": "send"}).encode()
    headers = {"Authorization": "Bearer t", "Content-Type": "application/json"}

    def post(run_id: str):
        url = f"http://127.0.0.1:{port}/runs/{run_id}/label"
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        return opener.open(request, timeout=10)

    try:
        with post("onboard-1") as response:
            assert response.status == 200
            assert json.loads(response.read())["verdict"] == "miss"
        with pytest.raises(urllib.error.HTTPError) as missing:
            post("onbaord-1")
        missing.value.close()
        assert missing.value.code == 404
    finally:
        service.stop()
        clear_drain()
    assert [(i["step"], i["verdict"]) for i in labels(store, "onboard-1")] == [("send", "miss")]


def test_a_replay_into_a_store_that_already_holds_that_replay_is_refused(tmp_path: Path) -> None:
    store, _hr, _chat = _original(tmp_path)
    scratch = str(tmp_path / "scratch.sqlite")
    first, _ = _replay(store, tmp_path, fixed=False, into=scratch, chat_name="c1.json")
    assert first.outputs["verify"] == {"verified": True}
    with pytest.raises(ValueError, match="already has rows"):
        _replay(store, tmp_path, fixed=True, into=scratch, chat_name="c2.json")
    assert FakeChat(tmp_path / "c2.json").messages() == []
    result, chat = _replay(
        store, tmp_path, fixed=True, into=scratch, chat_name="c3.json", replay_id="onboard-1.fix"
    )
    assert result.outputs["verify"] == {"verified": True}
    assert "You start on 2027-01-04." in chat.messages()[0]["text"]


def test_a_replay_into_the_source_by_another_path_is_refused(tmp_path: Path, monkeypatch) -> None:
    store, _hr, _chat = _original(tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="another store"):
        _replay(store, tmp_path, fixed=True, into="./prod.sqlite", chat_name="c.json")


def test_a_label_on_a_run_that_does_not_exist_is_refused(tmp_path: Path, capsys) -> None:
    store, _hr, _chat = _original(tmp_path)
    with pytest.raises(UnknownRun):
        label(store, "onbaord-1", "miss", by="hr-lead")
    assert labels(store, "onbaord-1") == []
    assert runs_main(["label", "onbaord-1", "miss", "--by", "x", "--store", store]) == 1
    assert "onbaord-1" in capsys.readouterr().err


def test_a_label_on_a_step_the_run_never_had_is_refused_everywhere(tmp_path: Path, capsys) -> None:
    # Python and the CLI refuse it alike and store nothing.
    store, _hr, _chat = _original(tmp_path)
    with pytest.raises(UnknownStep, match="has no step 'sned'"):
        label(store, "onboard-1", "miss", by="hr-lead", step="sned")
    argv = ["label", "onboard-1", "miss", "--step", "sned", "--by", "x", "--store", store]
    assert runs_main(argv) == 1
    assert "has no step 'sned'" in capsys.readouterr().err
    assert labels(store, "onboard-1") == []


def test_two_labels_in_one_clock_tick_are_both_kept(tmp_path: Path) -> None:
    store, _hr, _chat = _original(tmp_path)
    frozen = datetime(2027, 1, 4, 9, 0, tzinfo=UTC)
    with override_clock(lambda: frozen):
        label(store, "onboard-1", "hit", by="a", step="send")
        label(store, "onboard-1", "miss", by="b", step="send")
    assert [(item["verdict"], item["by"]) for item in labels(store, "onboard-1")] == [("miss", "b")]


_FIRED = {"kind": "wait", "name": "admin_ok", "status": "signaled"}


def test_a_replay_of_a_wait_that_fired_more_than_once_is_refused(tmp_path: Path) -> None:
    store, _hr, _chat = _original(tmp_path)
    db = Store(store)
    try:
        with db.transaction() as conn:
            conn.execute(
                "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                "VALUES (?, '', 'completed', ?, '2027-01-01T00:00:00+00:00')",
                ("onboard-1:wait:admin_ok:1", json.dumps({**_FIRED, "payload": {}})),
            )
    finally:
        db.close()
    assert recording(store, "onboard-1").repeated == frozenset({"admin_ok"})
    with pytest.raises(ValueError, match="more than once"):
        _replay(store, tmp_path, fixed=True, into=str(tmp_path / "r.sqlite"), chat_name="c.json")


def test_a_tool_output_with_a_kind_field_is_recorded_and_replayed(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    hr = FakeHR(tmp_path / "hr.json", {"h-1": {"kind": "contact", "name": "Sam Lee"}})
    steps = (Step("read_hire", tool="read_hire", system="hr", access="read"),)
    common = {"name": "onboard", "goal": "g", "steps": steps, "tool_allow": {"hr:read"}}
    tools = (Tool("read_hire", lambda: hr.read_hire("h-1")),)
    out = run(store=store, model=lambda step: step.goal, run_id="onboard-1", tools=tools, **common)
    assert out.outputs["read_hire"] == {"kind": "contact", "name": "Sam Lee"}
    assert recording(store, "onboard-1").outputs == {
        "read_hire": {"kind": "contact", "name": "Sam Lee"}
    }
    calls = hr.calls()
    result = replay(
        store, "onboard-1", tools=tools, into=str(tmp_path / "scratch.sqlite"), **common
    )
    assert result.outputs["read_hire"] == {"kind": "contact", "name": "Sam Lee"}
    assert hr.calls() == calls
