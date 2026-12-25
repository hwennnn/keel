"""The server says so when its store is gone, has no tables, is read-only or is away.

``GET /health`` was ``200 ok`` in each of these, the overview said "0 runs", and a write the
store refused was a bare ``500``.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path

import pytest
from tests.review_tables_tasks import TASKS
from tests.serve_support import _call, _exchange, _get, _post, _served

from keel import App, Policy, Step
from keel.errors import StoreUnavailable

pytest.importorskip("jinja2")

NOTE = {"task": "note", "input": {"text": "hello"}}


def _health(base: str) -> tuple[int, str, str | None]:
    status, body = _get(base + "/health")
    assert body["ok"] is (status == 200)
    return status, body["store"], body["store_detail"]


def test_a_store_the_first_run_has_yet_to_create_is_no_fault(tmp_path: Path) -> None:
    with _served(tmp_path / "new.sqlite") as (_service, base):
        assert _health(base) == (200, "missing", None)
        assert "store-fault" not in _call(base + "/")[1].decode()
        assert _post(base, {**NOTE, "run_id": "first"})[0] == 200
        assert _health(base) == (200, "ok", None)


def test_a_store_that_goes_missing_under_the_server_is_unhealthy(tmp_path: Path) -> None:
    store = tmp_path / "s.sqlite"
    with _served(store) as (_service, base):
        assert _post(base, {**NOTE, "run_id": "first"})[0] == 200
        assert _health(base)[:2] == (200, "ok")
        store.rename(tmp_path / "away.sqlite")
        status, word, detail = _health(base)
        assert (status, word) == (503, "missing")
        assert detail is not None and "is gone" in detail and "keel migrate" in detail
        page = _call(base + "/")[1].decode()
        assert "The store is not usable." in page and "The store file is gone" in page
        assert "The store was not read." in page and "runs in this store" not in page
        # A file with no Keel tables in its place is no better.
        sqlite3.connect(store).execute("CREATE TABLE other(x)").connection.close()
        status, word, detail = _health(base)
        assert (status, word) == (503, "no catalog")
        assert "no Keel tables" in (detail or "")
        assert "The store has no Keel tables" in _call(base + "/")[1].decode()
        # Put back, it is healthy again without a restart.
        store.unlink()
        (tmp_path / "away.sqlite").rename(store)
        assert _health(base)[:2] == (200, "ok")


def test_a_policy_file_leaves_the_first_run_to_create_the_store(
    tmp_path: Path, monkeypatch
) -> None:
    # Only a policy= given to run() or App stops a run from creating its store.
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"role": "writer", "spend_cap": 1}))
    monkeypatch.setenv("KEEL_POLICY", str(policy))
    monkeypatch.setenv("KEEL_ROLE", "writer")
    with _served(tmp_path / "new.sqlite") as (_service, base):
        assert _health(base) == (200, "missing", None)
        assert _post(base, {**NOTE, "run_id": "first"})[0] == 200
        assert _health(base) == (200, "ok", None)


def test_under_an_app_with_a_policy_a_store_nobody_migrated_is_unhealthy(tmp_path: Path) -> None:
    store = tmp_path / "new.sqlite"
    app = App(
        name="note",
        goal="g",
        steps=(Step("a"),),
        model=lambda step: "x",
        store=str(store),
        policy=Policy(spend_cap=1),
    )
    with _served(store, tasks={"note": app}) as (_service, base):
        status, word, detail = _health(base)
        assert (status, word) == (503, "missing")
        assert "does not exist, and nothing here creates it" in (detail or "")
        assert _post(base, {"task": "note", "run_id": "first"})[0] == 503
        assert not store.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a read-only file")
def test_a_read_only_store_is_unhealthy_and_a_refused_write_is_503(tmp_path: Path) -> None:
    folder = tmp_path / "ro"
    folder.mkdir()
    store = folder / "s.sqlite"
    with _served(store, tasks=TASKS) as (_service, base):
        waiting = {"task": "onboard", "input": {"hire": 1}}
        assert _post(base, {**waiting, "run_id": "first"})[0] == 202
        os.chmod(store, stat.S_IRUSR)
        os.chmod(folder, stat.S_IRUSR | stat.S_IXUSR)
        try:
            status, word, detail = _health(base)
            assert (status, word) == (503, "read-only")
            assert "read-only for the user this server runs as" in (detail or "")
            for url, body in (
                (base + "/runs/first/cancel", {"by": "me"}),
                (base + "/runs/first/pause", {"by": "me"}),
                (base + "/runs", {**waiting, "run_id": "second"}),
            ):
                status, raw, headers = _exchange(url, json.dumps(body).encode())
                said = json.loads(raw)
                assert (status, said["error"]) == (503, "StoreUnavailable"), (url, said)
                assert "the store cannot be written" in said["detail"]
                assert headers["Retry-After"] == "5"  # type: ignore[index]
            # Reads still answer.
            assert _get(base + "/runs/first")[0] == 200
        finally:
            os.chmod(folder, stat.S_IRWXU)
            os.chmod(store, stat.S_IRUSR | stat.S_IWUSR)


def test_a_store_that_is_away_answers_503_with_retry_after(tmp_path: Path, monkeypatch) -> None:
    with _served(tmp_path / "s.sqlite") as (_service, base):
        assert _post(base, {**NOTE, "run_id": "first"})[0] == 200
        import keel.serve.handler as handler

        def away(*_args: object, **_kwargs: object) -> None:
            raise StoreUnavailable("store postgresql://app:***@db/app did not answer for 30 s")

        monkeypatch.setattr(handler, "open_readonly", away)
        for path in ("/health", "/", "/ui/runs"):
            status, raw, headers = _exchange(base + path)
            said = json.loads(raw)
            assert (status, said["error"]) == (503, "StoreUnavailable"), path
            # The body names no host: the driver's words stay in the server log.
            assert "postgresql" not in said["detail"] and "server log" in said["detail"]
            assert headers["Retry-After"] == "5"  # type: ignore[index]


def test_the_documented_sqlite_backup_works_while_the_server_writes(tmp_path: Path) -> None:
    """The production guide's backup command, run while requests write the store."""

    import re
    import shutil
    import subprocess
    import threading

    if shutil.which("sqlite3") is None:
        pytest.skip("no sqlite3 command line shell")
    guide = Path(__file__).parents[2] / "website/content/docs/guides/production.mdx"
    found = re.search(r"`(sqlite3 [^`]*agent\.sqlite [^`]*backup\.sqlite[^`]*)`", guide.read_text())
    assert found is not None, "the guide's SQLite backup command"
    store, backup = tmp_path / "agent.sqlite", tmp_path / "backup.sqlite"
    with _served(store) as (_service, base):
        assert _post(base, {**NOTE, "run_id": "before"})[0] == 200
        stop = threading.Event()

        def write() -> None:
            count = 0
            while not stop.is_set():
                _post(base, {**NOTE, "run_id": f"during-{count}"}, timeout=30)
                count += 1

        writer = threading.Thread(target=write)
        writer.start()
        try:
            done = subprocess.run(
                found.group(1), shell=True, cwd=tmp_path, capture_output=True, text=True, timeout=60
            )
        finally:
            stop.set()
            writer.join(timeout=60)
        assert (done.returncode, done.stderr) == (0, "")
    with closing(sqlite3.connect(backup)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        runs = conn.execute("SELECT count(*) FROM idempotency WHERE key LIKE 'before:%'").fetchone()
    assert runs[0] > 0
