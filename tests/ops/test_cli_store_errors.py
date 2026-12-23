"""A store the CLI cannot use is one clear line, and ``--json`` says why a command failed.

The cases: a path that is not a SQLite database, a read-only store, a bad port, a reader that
closes the pipe, a Postgres role that may not write, a store nobody made, and a repeat
``keel migrate``.
"""

from __future__ import annotations

import json
import os
import shlex
import sqlite3
import stat
import subprocess
import sys
import time
import uuid
from contextlib import closing
from pathlib import Path

import pytest
from tests.review_tables_tasks import TASKS
from tests.support import request_of

from keel import FakeMessages, ScriptedTurn, Step, Tool, durable_tool, run, wait_for, wrap_messages
from keel.cli import main as keel_main
from keel.errors import StoreUnavailable, WrapError
from keel.ops.cli import main as runs_main
from keel.ops.tick import start_run
from keel.runtime.control import run_known, starting_schema
from keel.serve.app import Call
from keel.store.dialect import store_failure
from keel.store.readonly import open_readonly

APP = "tests.review_tables_tasks:TASKS"


def _quick(call: Call):
    """One tool step and done, with a lease short enough to prune the run soon after."""

    return run(
        name="quick",
        goal="Open a ticket",
        steps=(Step("open_ticket", tool="open", system="tickets"),),
        tools=(Tool("open", lambda input: {"ticket": "T-1"}),),
        store=call.store,
        run_id=call.run_id,
        tool_allow={"tickets"},
        schema=call.schema,
        lease_seconds=1,
    )


def _store(tmp_path: Path, *runs: str) -> str:
    store = str(tmp_path / "s.sqlite")
    for run_id in runs or ("r1",):
        assert start_run(TASKS, "onboard", run_id, store=store, input={"hire": 1}).status == (
            "waiting"
        )
    return store


def _one_line(capsys: pytest.CaptureFixture[str]) -> str:
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert len(err.strip().splitlines()) == 1, err
    return err


@pytest.mark.parametrize("content", [b"print('not a database')\n" * 80, b"SQLite format 3\x00junk"])
def test_a_file_that_is_no_sqlite_database_is_one_line(tmp_path, capsys, content) -> None:
    path = tmp_path / "build.py"
    path.write_bytes(content)
    for argv in (["runs", "list"], ["runs", "health"], ["runs", "show", "r1"]):
        assert keel_main([*argv, "--store", str(path)]) == 1
        said = _one_line(capsys)
        assert f"store {path} is not a SQLite database Keel can read" in said
    # The file is as it was: nothing made it a store.
    assert path.read_bytes() == content


def test_keel_serve_refuses_a_file_that_is_no_database_and_a_port_out_of_range(
    tmp_path, capsys
) -> None:
    pytest.importorskip("jinja2")
    path = tmp_path / "build.py"
    path.write_text("x = 1\n" * 500)
    assert keel_main(["serve", "--store", str(path), "--port", "0"]) == 1
    assert "is not a SQLite database Keel can read" in _one_line(capsys)
    for port in ("99999", "-1", "http"):
        with pytest.raises(SystemExit) as stopped:
            keel_main(["serve", "--store", str(tmp_path / "s.sqlite"), "--port", port])
        assert stopped.value.code == 2
        assert f"port must be a number from 0 to 65535, not '{port}'" in capsys.readouterr().err


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a read-only file")
def test_a_write_to_a_read_only_store_is_one_line_that_names_it(tmp_path, capsys) -> None:
    folder = tmp_path / "ro"
    folder.mkdir()
    store = _store(folder)
    os.chmod(store, stat.S_IRUSR)
    os.chmod(folder, stat.S_IRUSR | stat.S_IXUSR)
    try:
        for argv in (
            ["cancel", "r1", "--by", "me"],
            ["pause", "r1", "--by", "me"],
            ["label", "r1", "hit", "--by", "me"],
            ["signal", "r1", "x", "--payload", "1"],
            ["tick", "--app", APP],
        ):
            assert keel_main(["runs", *argv, "--store", store]) == 1, argv
            said = _one_line(capsys)
            assert f"store {store} cannot be written" in said, argv
            assert "read-only" in said
        # Reads still work.
        assert keel_main(["runs", "list", "--store", store]) == 0
    finally:
        os.chmod(folder, stat.S_IRWXU)


def test_a_reader_that_closes_the_pipe_ends_the_command_quietly(tmp_path) -> None:
    store = _store(tmp_path)
    # Far past the 64 KB a pipe holds, so the write meets the closed pipe.
    with closing(sqlite3.connect(store)) as conn, conn:
        for index in range(1500):
            conn.execute(
                "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                "SELECT ? || substr(key, instr(key, ':')), token, status, result, "
                "lease_expires_at FROM idempotency WHERE key LIKE 'r1:%'",
                (f"copy-{index:04d}-{'x' * 60}",),
            )
    python = shlex.quote(sys.executable)
    keel = f"{python} -c 'import sys; from keel.cli import main; sys.exit(main())'"
    command = f"{keel} runs list --json --store {shlex.quote(str(store))} | head -c 20"
    done = subprocess.run(
        ["bash", "-c", f'set -o pipefail; {command}; echo "rc=${{PIPESTATUS[0]}}" >&2'],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.stdout.startswith('{"runs"')
    assert "Traceback" not in done.stderr and "BrokenPipe" not in done.stderr
    assert done.stderr.strip() == "rc=141"


def test_a_store_that_stayed_away_is_its_own_line(capsys, monkeypatch) -> None:
    gone = StoreUnavailable("store s.sqlite stayed locked for 30 seconds. Try again.")
    assert store_failure("s.sqlite", gone) == str(gone)

    def away(_args: list[str]) -> int:
        raise gone

    monkeypatch.setitem(__import__("keel.cli").cli.COMMANDS, "runs", (away, "x"))
    assert keel_main(["runs", "list", "--store", "s.sqlite"]) == 1
    assert "stayed locked for 30 seconds" in _one_line(capsys)


def test_json_says_why_a_command_failed(tmp_path, capsys, monkeypatch) -> None:
    store = _store(tmp_path)

    def failed(argv: list[str]) -> dict:
        assert runs_main(argv) == 1, argv
        out = capsys.readouterr().out.strip().splitlines()
        assert len(out) == 1, out
        return json.loads(out[0])

    start = ["start", "--app", APP, "--store", store, "--json"]
    refused = failed([*start[:1], "nope", "r2", *start[1:]])
    assert refused["error"] == "ValueError" and "no task named 'nope'" in refused["detail"]
    # The same run id with another input is a refusal with a class of its own.
    changed = failed([*start[:1], "onboard", "r1", *start[1:], "--input", '{"hire": 2}'])
    assert changed["error"] == "InputMismatch" and not changed["detail"].startswith("InputMismatch")
    # The task's own code raises: an object still, with the run and where the words are.
    monkeypatch.setitem(TASKS, "boom", lambda call: 1 / 0)
    raised = failed([*start[:1], "boom", "r3", *start[1:]])
    assert raised == {
        "error": "ZeroDivisionError",
        "run_id": "r3",
        "detail": "The task raised this error; its message and traceback are on stderr. "
        "keel runs show prints what the run stored.",
    }
    assert "nobody" in failed(["show", "nobody", "--store", store, "--json"])["detail"]
    missing = failed(["list", "--store", str(tmp_path / "typo.sqlite"), "--json"])
    assert missing == {"error": "UnknownStore", "detail": f"no such store: {tmp_path}/typo.sqlite"}


def test_tick_before_the_first_run_has_nothing_to_do_and_exits_0(tmp_path, capsys) -> None:
    """A cron that starts before the first run must not fail: ``keel runs tick`` on a store
    file that does not exist yet says so in one line and exits 0. It does not create the
    file, and every other command still exits 1 for it."""

    gone = tmp_path / "not-yet.sqlite"
    where = ["--store", str(gone)]
    assert runs_main(["tick", "--app", APP, *where]) == 0
    said = capsys.readouterr()
    assert said.err == ""
    assert said.out == f"no store at {gone} yet: nothing to tick. A run's first start creates it.\n"
    assert runs_main(["tick", "--app", APP, *where, "--json"]) == 0
    said = capsys.readouterr()
    assert (said.out, said.err) == ("", "")
    assert not gone.exists()
    for argv in (["list"], ["health"], ["due"], ["show", "r1"], ["report", "r1"]):
        assert runs_main([*argv, *where]) == 1, argv
        assert "no such store" in _one_line(capsys), argv
    assert not gone.exists()
    # A file that is there and is no Keel store is still refused, and so is a bad task table.
    bare = tmp_path / "bare.sqlite"
    sqlite3.connect(bare).execute("CREATE TABLE other(x)").connection.close()
    assert runs_main(["tick", "--app", APP, "--store", str(bare)]) == 1
    assert f"no Keel tables in {bare}" in _one_line(capsys)
    # Once the first run made the store, tick reads it.
    assert start_run(TASKS, "onboard", "r1", store=str(gone), input={"hire": 1}).status == "waiting"
    assert runs_main(["tick", "--app", APP, *where]) == 0
    assert "nothing to tick" not in capsys.readouterr().out


def test_tick_list_and_health_refuse_a_store_nobody_made(layout, tmp_path, capsys) -> None:
    store, schema = layout
    made = ["--schema", schema] if schema else []
    assert keel_main(["migrate", "--store", store, *made]) == 0
    capsys.readouterr()
    if schema:
        typo = ["--store", store, "--schema", f"typo_{uuid.uuid4().hex[:8]}"]
        said = f"no Keel tables in schema {typo[-1]} of "
    else:
        typo = ["--store", str(tmp_path / "typo.sqlite")]
        said = "no such store"
    for argv in (["tick", "--app", APP], ["list"], ["health"], ["due"]):
        if argv[0] == "tick" and not schema:
            continue  # a store file that is not there yet is nothing to tick: the next test
        assert runs_main([*argv, *typo]) == 1, argv
        assert said in _one_line(capsys), argv
    # Nothing was created: not the file, not the schema.
    if schema:
        import psycopg

        with psycopg.connect(store, autocommit=True) as conn:
            found = conn.execute(
                "SELECT 1 FROM information_schema.schemata WHERE schema_name = %s", (typo[-1],)
            ).fetchone()
        assert found is None
    else:
        assert not (tmp_path / "typo.sqlite").exists()
    # A SQLite file with no Keel tables in it is refused the same way.
    if not schema:
        bare = tmp_path / "bare.sqlite"
        sqlite3.connect(bare).execute("CREATE TABLE other(x)").connection.close()
        assert runs_main(["health", "--store", str(bare)]) == 1
        assert f"no Keel tables in {bare}" in _one_line(capsys)
    # The store that was made answers.
    for argv in (["tick", "--app", APP], ["list"], ["health"], ["due"]):
        assert runs_main([*argv, "--store", store, *made]) == 0, argv
    capsys.readouterr()


def test_a_postgres_role_that_may_not_write_is_one_line_naming_the_roles(layout, capsys) -> None:
    store, schema = layout
    if schema is None:
        pytest.skip("SQLite has no roles")
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict

    names = {role: f"{role}_{uuid.uuid4().hex[:8]}" for role in ("reader", "writer", "migrator")}
    with psycopg.connect(store, autocommit=True) as conn:
        for name in names.values():
            conn.execute(sql.SQL("CREATE ROLE {} LOGIN").format(sql.Identifier(name)))
    try:
        assert keel_main(["migrate", "--store", store, "--schema", schema]) == 0
        flags = [flag for role, name in names.items() for flag in (f"--{role}", name)]
        assert keel_main(["grants", "--apply", "--store", store, "--schema", schema, *flags]) == 0
        assert start_run(
            TASKS, "onboard", "r1", store=store, schema=schema, input={"hire": 1}
        ).status == ("waiting")
        capsys.readouterr()

        def url(role: str) -> str:
            # The test server trusts local connections, so the role needs no password.
            at = conninfo_to_dict(store)
            return f"postgresql://{names[role]}@{at['host']}:{at.get('port', 5432)}/{at['dbname']}"

        asked = request_of(store, "r1", "sign_off", schema=schema)
        decide = ["runs", "approve", "r1", "sign_off", "--by", "me", "--schema", schema]
        decide += ["--request", asked]
        assert keel_main([*decide, "--store", url("reader")]) == 1
        said = _one_line(capsys)
        assert "may not do this: permission denied for table" in said
        assert "the writer" in said and "keel runs prune the migrator" in said
        # The writer decides, and may not prune: that is the migrator's.
        assert keel_main([*decide, "--store", url("writer")]) == 0
        done = start_run({"quick": _quick}, "quick", "q1", store=url("writer"), schema=schema)
        assert done.status == "done"
        capsys.readouterr()
        time.sleep(2.2)
        prune = ["runs", "prune", "--older-than", "1s", "--schema", schema]
        assert keel_main([*prune, "--store", url("writer")]) == 1
        assert "may not do this: permission denied for table" in _one_line(capsys)
        assert keel_main([*prune, "--store", url("migrator")]) == 0
        assert "pruned 1 run" in capsys.readouterr().out
    finally:
        with psycopg.connect(store, autocommit=True) as conn:
            for name in names.values():
                conn.execute(sql.SQL("DROP OWNED BY {}").format(sql.Identifier(name)))
                conn.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(name)))


def _chat(client: FakeMessages):
    """The production guide's wrapped loop as a task."""

    def chat(call: Call) -> None:
        with wrap_messages(
            client, store=call.store, spend_cap=1.0, run_id=call.run_id, task="chat"
        ) as wrapped:
            wrapped.messages.create(
                model="claude-haiku-5-5",
                max_tokens=50,
                messages=[{"role": "user", "content": "hi"}],
            )

    return chat


def test_a_wrapped_task_started_in_a_named_schema_is_refused_before_it_spends(
    layout, capsys
) -> None:
    store, schema = layout
    if schema is None:
        pytest.skip("SQLite has no schemas")
    assert keel_main(["migrate", "--store", store, "--schema", schema]) == 0
    client = FakeMessages([ScriptedTurn(content="hello")])
    tasks = {"chat": _chat(client)}
    with pytest.raises(WrapError, match=f"started in schema {schema}.*nothing was sent or stored"):
        start_run(tasks, "chat", "w1", store=store, schema=schema)
    # No model call, and no run in the named schema or in the default one.
    assert client.calls == []
    for where in (schema, None):
        with open_readonly(store, schema=where) as reader:
            assert not run_known(reader, "w1")
    # Without a schema the same task runs.
    run_id = f"w-{uuid.uuid4().hex[:8]}"
    assert start_run(tasks, "chat", run_id, store=store).status == "done"
    capsys.readouterr()


def test_each_run_outside_run_is_refused_in_a_task_started_in_a_named_schema(tmp_path) -> None:
    store = str(tmp_path / "s.sqlite")
    client = FakeMessages([ScriptedTurn(content="hello")])

    @durable_tool(store=store, run_id="t1")
    def add(a: int) -> int:
        return a + 1

    token = starting_schema.set("two")
    try:
        with pytest.raises(WrapError, match="a wrapped loop stores its run only in the default"):
            wrap_messages(client, store=store, spend_cap=1.0, run_id="w1")
        with pytest.raises(WrapError, match="a durable_tool outside run"):
            add(1)
        with pytest.raises(WrapError, match="a wait outside run"):
            wait_for("shipped", store=store, run_id="s1")
    finally:
        starting_schema.reset(token)
    # Each was refused before it opened the store: no run was stored, and no store was made.
    assert not Path(store).exists()
    assert add(1) == 2
    with open_readonly(store) as reader:
        assert not any(run_known(reader, run_id) for run_id in ("w1", "s1"))
