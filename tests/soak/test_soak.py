"""The chaos soak: a five-second one in every run of the suite, a long one with
``KEEL_TEST_SOAK=1 pytest -m soak`` (``KEEL_SOAK_SECONDS``, 60 by default), and a check that each
invariant of its audit can fail."""

from __future__ import annotations

import copy
import json
import os
import shutil
import signal as signals
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from tests.soak.audit import _BILL_SECONDS, Action, Evidence, RunRecord, audit
from tests.soak.driver import LockLog, Options, Soak, _connect, _create_database, run_soak
from tests.soak.external import Ctx, External, credential
from tests.soak.workflow import (
    APPROVAL_STEP,
    HOLD_OP,
    TENANTS,
    WAIT_STEP,
    child_id,
    loop_id,
    onboard,
)
from tests.support import request_of

import keel.runtime.steps as steps_module
from keel import approve, signal
from keel.ops.actions import cancel_run
from keel.store.db import Store

_NO_FAULTS = dict.fromkeys(
    ("error_before", "lost_reply", "die_before", "die_after", "slow", "leak"), 0.0
)
_OLD = "2020-01-01T00:00:00+00:00"


def _store(backend: str) -> str | None:
    if backend == "sqlite":
        return None
    from postgres_dsn import require_postgres

    return require_postgres()


def _explain(result) -> str:
    failed = [f"{c.name}: {c.problems[:5]}" for c in result.checks if not c.ok]
    return f"{result.summary()}\n" + "\n".join(failed) + f"\nkept: {result.kept}"


def test_a_short_soak_holds_every_invariant(tmp_path: Path, backend: str) -> None:
    result = run_soak(
        Options(
            seed=11,
            duration=5,
            runs=8,
            workers=2,
            store=_store(backend),
            work_dir=tmp_path / "soak",
            echo=lambda line: None,
        )
    )

    assert result.ok, _explain(result)
    assert result.counts["kill"] + result.counts["term"] > 0
    assert {check.name for check in result.checks} == {
        name.partition("-")[0] for name, _ in _TAMPERS
    }


@pytest.mark.soak
def test_a_long_soak_holds_every_invariant(tmp_path: Path, backend: str) -> None:
    if os.environ.get("KEEL_TEST_SOAK") != "1":
        pytest.skip("set KEEL_TEST_SOAK=1 to run the long soak")
    seconds = float(os.environ.get("KEEL_SOAK_SECONDS", "60"))
    result = run_soak(
        Options(
            seed=int(os.environ.get("KEEL_SOAK_SEED", "1")),
            duration=seconds,
            runs=max(12, int(seconds * 0.7)),
            workers=6,
            store=_store(backend),
            work_dir=tmp_path / "soak",
            drop_connections=backend == "postgres",
        )
    )

    assert result.ok, _explain(result)


def _finished(tmp_path: Path) -> Evidence:
    """Two runs taken to ``done`` in this process with no faults, and what an audit needs."""

    external = External(tmp_path / "external.sqlite", faults=_NO_FAULTS)
    store = str(tmp_path / "store.sqlite")
    records = []
    for index, tenant in enumerate(TENANTS[:2]):
        record = RunRecord(f"run-{index}", tenant, {"tenant": tenant, "hire_id": f"h-{index}"})
        _finish(store, external, record)
        records.append(record)
    return _evidence(store, external, records)


@pytest.fixture(scope="module")
def _made() -> list[Evidence]:
    return []


@pytest.fixture
def finished(_made: list[Evidence], tmp_path_factory: pytest.TempPathFactory) -> Evidence:
    """Clean evidence, made once: a test takes its own copy with ``_copy``.

    The first test makes it, and not the module's setup, which runs before ``conftest.py`` has
    cleared the operator's settings.
    """

    if not _made:
        _made.append(_finished(tmp_path_factory.mktemp("finished")))
    return _made[0]


def _copy(finished: Evidence, folder: Path) -> Evidence:
    shutil.copytree(Path(finished.store).parent, folder)
    return replace(
        finished,
        store=str(folder / "store.sqlite"),
        external=External(folder / "external.sqlite"),
        runs=copy.deepcopy(finished.runs),
        actions=[],
    )


def _finish(store: str, external: External, record: RunRecord) -> None:
    _start(store, external, record)
    signal(store, record.run_id, WAIT_STEP, {"tracking": "1Z"})
    _start(store, external, record)
    approve(
        store,
        record.run_id,
        APPROVAL_STEP,
        by="it-lead",
        request=request_of(store, record.run_id, APPROVAL_STEP),
    )
    assert _start(store, external, record) == "done"
    now = time.time()
    record.history = [(now - 2, now - 1, "waiting"), (now, now, "done")]


def _evidence(store: str, external: External, records: list[RunRecord]) -> Evidence:
    return Evidence(
        store=store,
        schema=None,
        external=external,
        runs=records,
        actions=[],
        spend_cap=0.06,
        tenant_caps=dict.fromkeys(TENANTS, 1.0),
        account_cap=1.0,
        lease_seconds=3.0,
    )


def _start(store: str, external: External, record: RunRecord) -> str:
    return onboard(
        store=store,
        run_id=record.run_id,
        input=record.input,
        external=external,
        spend_cap=0.06,
        account_cap=1.0,
        lease_seconds=30,
    ).status


def _sql(evidence: Evidence, statement: str, *params: object) -> None:
    with closing(sqlite3.connect(evidence.store)) as conn, conn:
        conn.execute(statement, params)


def _ctx(step: str, saw: dict[str, str] | None = None) -> Ctx:
    return Ctx("run-0", TENANTS[0], step, f"run-0:{step}", 1, saw or {})


def _a_run_left_waiting(evidence: Evidence) -> Evidence:
    record = RunRecord("run-9", TENANTS[0], {"tenant": TENANTS[0], "hire_id": "h-9"})
    _start(evidence.store, evidence.external, record)
    return replace(evidence, runs=[*evidence.runs, record])


def _a_second_account(evidence: Evidence) -> Evidence:
    evidence.external.create_account(
        "user-0",
        ref="run-0:create_account",
        token=credential(TENANTS[0], "accounts"),
        ctx=_ctx("create_account"),
        meta={},
    )
    return evidence


def _an_output_nobody_stored(evidence: Evidence) -> Evidence:
    evidence.external.find_account(
        "run-0:create_account",
        token=credential(TENANTS[0], "accounts"),
        ctx=_ctx("create_account", {"read_hire": "not-the-checkpoint"}),
    )
    return evidence


def _a_second_bill(evidence: Evidence) -> Evidence:
    _sql(
        evidence,
        "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
        "cost_usd, status, step_key) VALUES (?, 'run-0', 'fake', 'scripted', 0, 0, 0.01, "
        "'settled', 'run-0:plan')",
        _OLD,
    )
    return evidence


def _a_late_bill_with_no_call_behind_it(evidence: Evidence) -> Evidence:
    _sql(
        evidence,
        "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
        "cost_usd, status, late_billed) VALUES (?, 'run-0', 'fake', 'scripted', 0, 0, 0.01, "
        "'settled', 1)",
        _OLD,
    )
    return evidence


def _a_step_that_asked_another_model(evidence: Evidence) -> Evidence:
    evidence.external.model_call(_ctx("plan"), "writer")
    return evidence


def _a_reply_replayed_without_text(evidence: Evidence) -> Evidence:
    _sql(
        evidence,
        "UPDATE idempotency SET result = ? WHERE key = 'run-0:plan'",
        json.dumps({"text": "", "replayed_without_text": True}),
    )
    return evidence


def _an_answer_that_changed(evidence: Evidence) -> Evidence:
    # Whichever way the when answered, the run did the other thing.
    with closing(sqlite3.connect(evidence.store)) as conn, conn:
        (stored,) = conn.execute(
            "SELECT result FROM idempotency WHERE key = 'run-0:remote_kit:when'"
        ).fetchone()
    answer = json.loads(stored)
    _sql(
        evidence,
        "UPDATE idempotency SET result = ? WHERE key = 'run-0:remote_kit:when'",
        json.dumps({**answer, "run": not answer["run"]}),
    )
    return evidence


def _a_smaller_cap(evidence: Evidence) -> Evidence:
    return replace(evidence, spend_cap=0.01)


def _a_cancel_that_did_not_stop_it(evidence: Evidence) -> Evidence:
    _sql(
        evidence,
        "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
        "VALUES ('run-0:cancel', 'control', 'completed', ?, ?)",
        json.dumps({"kind": "cancel", "reason": ""}),
        _OLD,
    )
    return evidence


def _a_grant_nobody_approved(evidence: Evidence) -> Evidence:
    evidence.external.grant(
        "account-1",
        "admin",
        ref="run-0:grant_admin",
        token=credential(TENANTS[0], "accounts"),
        ctx=_ctx("grant_admin"),
        evidence={"decision": "approve", "by": "nobody", "at": _OLD},
    )
    return evidence


def _a_done_run_that_failed_later(evidence: Evidence) -> Evidence:
    now = time.time()
    evidence.runs[0].history.append((now, now, "failed"))
    return evidence


def _a_credential_in_an_event(evidence: Evidence) -> Evidence:
    _sql(
        evidence,
        "INSERT INTO events(event_id, entity, field, value, effective_at, recorded_at, "
        "source) VALUES ('leak', 'run-0', 'note', ?, ?, ?, 'test')",
        json.dumps({"header": credential(TENANTS[1], "hr")}),
        _OLD,
        _OLD,
    )
    return evidence


def _a_try_out_of_order(evidence: Evidence) -> Evidence:
    _sql(
        evidence,
        "INSERT INTO events(event_id, entity, field, value, effective_at, recorded_at, "
        "source) VALUES ('late', 'run-0', 'step_attempt', ?, ?, ?, 'run')",
        json.dumps({"step": "plan", "cause": "run_again", "outcome": "error", "charge_usd": 0}),
        _OLD,
        _OLD,
    )
    return evidence


_SEARCH = f"{loop_id('run-0')}:tool:search:0"


def _a_second_search_bill(evidence: Evidence) -> Evidence:
    _sql(
        evidence,
        "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
        "cost_usd, status, step_key) VALUES (?, ?, 'tool', 'search', 0, 0, 0.001, 'settled', ?)",
        _OLD,
        loop_id("run-0"),
        _SEARCH,
    )
    return evidence


_CITE = f"{loop_id('run-0')}:tool:{HOLD_OP}:0"


def _a_hold(evidence: Evidence, run_id: str, key: str) -> Evidence:
    """Leave an unpriced tool's hold row under ``run_id``, as a worker that died would."""

    _sql(
        evidence,
        "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
        "cost_usd, status, step_key, owner_token, lease_expires_at) "
        "VALUES (?, ?, 'hold', ?, 0, 0, 0, 'reserved', ?, 'gone', 1.0)",
        _OLD,
        run_id,
        HOLD_OP,
        key,
    )
    return evidence


def _a_hold_left_behind(evidence: Evidence) -> Evidence:
    return _a_hold(evidence, loop_id("run-0"), _CITE)


def _a_child_run_nobody_linked(evidence: Evidence) -> Evidence:
    _sql(evidence, "DELETE FROM run_parent WHERE run_id = ?", child_id("run-0"))
    return evidence


def _a_child_run_linked_to_another_run(evidence: Evidence) -> Evidence:
    _sql(
        evidence,
        "UPDATE run_parent SET parent_run_id = 'run-1' WHERE run_id = ?",
        child_id("run-0"),
    )
    return evidence


def _another_tenants_credential(evidence: Evidence) -> Evidence:
    with pytest.raises(PermissionError):
        evidence.external.read_hire(
            "h-0", token=credential(TENANTS[1], "hr"), ctx=_ctx("read_hire")
        )
    return evidence


# Each invariant's name, and a change to clean evidence that it must catch.
_TAMPERS = [
    ("settled", _a_run_left_waiting),
    ("exactly_once", _a_second_account),
    ("outputs_seen", _an_output_nobody_stored),
    ("spend", _a_second_bill),
    ("spend-late", _a_late_bill_with_no_call_behind_it),
    ("paid_calls", _a_second_search_bill),
    ("holds", _a_hold_left_behind),
    ("child_runs", _a_child_run_nobody_linked),
    ("child_runs-relinked", _a_child_run_linked_to_another_run),
    ("models", _a_step_that_asked_another_model),
    ("replies", _a_reply_replayed_without_text),
    ("decisions", _an_answer_that_changed),
    ("caps", _a_smaller_cap),
    ("cancelled", _a_cancel_that_did_not_stop_it),
    ("denied", _a_grant_nobody_approved),
    ("status_order", _a_done_run_that_failed_later),
    ("credentials", _a_credential_in_an_event),
    ("reports", _a_try_out_of_order),
    ("tenants", _another_tenants_credential),
]


def test_the_audit_passes_runs_that_finished_cleanly(finished: Evidence, tmp_path: Path) -> None:
    # The copy, as the broken ones are: what fails there is the break, not the copying.
    checks, hits = audit(_copy(finished, tmp_path / "copy"))

    assert [(check.name, check.problems) for check in checks if not check.ok] == []
    assert hits["died_in_a_call"] == 0


@pytest.mark.parametrize(("name", "tamper"), _TAMPERS, ids=[name for name, _ in _TAMPERS])
def test_each_invariant_fails_when_its_evidence_is_broken(
    finished: Evidence, tmp_path: Path, name, tamper
) -> None:
    checks, _ = audit(tamper(_copy(finished, tmp_path / "copy")))

    failed = {check.name: check.problems for check in checks if not check.ok}
    assert name.partition("-")[0] in failed, failed


class _Killed(BaseException):
    """Stands in for the worker dying: nothing catches it as an ordinary error."""


def test_a_bill_whose_try_died_with_its_cancelled_run_is_the_reports_unrecorded_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A worker settled plan's call and died before it recorded the try, and the run was
    # cancelled before any start replayed plan: the report charges an unrecorded try.
    evidence = _finished(tmp_path)
    record = RunRecord("run-7", TENANTS[0], {"tenant": TENANTS[0], "hire_id": "h-7"})
    real = steps_module.EventLog.append

    def append(self, event, conn=None):
        if event.field == "step_attempt" and json.loads(event.value)["step"] == "plan":
            raise _Killed
        return real(self, event, conn)

    with monkeypatch.context() as patch:
        patch.setattr(steps_module.EventLog, "append", append)
        with pytest.raises(_Killed):
            _start(evidence.store, evidence.external, record)
    cancel_run(evidence.store, record.run_id, by="ops-oncall")
    now = time.time()
    record.history = [(now - 1, now - 1, "running"), (now, now, "cancelled")]

    checks, _ = audit(replace(evidence, runs=[*evidence.runs, record]))

    assert [(check.name, check.problems) for check in checks if not check.ok] == []


_ANSWERED = """
import sys
from tests.soak.external import External
from tests.soak.test_soak import _NO_FAULTS
from tests.soak.workflow import onboard
real = External.model_call
def model_call(self, ctx, model, *, op="complete"):
    call = real(self, ctx, model, op=op)
    print("answered", flush=True)
    sys.stdin.readline()
    return call
External.model_call = model_call
store, record, tenant = sys.argv[1:]
onboard(store=store, run_id="run-0", input={"tenant": tenant, "hire_id": "h-0"},
        external=External(record, faults=_NO_FAULTS), spend_cap=0.06, account_cap=1.0,
        lease_seconds=5)
"""
_HOLDS = """
import os, signal, sys
from keel.store.db import Store
with Store(sys.argv[1]) as db, db.transaction():
    print("held", flush=True)
    os.kill(os.getpid(), signal.SIGSTOP)
"""


def test_a_worker_killed_while_its_bill_waits_for_a_frozen_lock_holder_leaves_a_reservation(
    tmp_path: Path,
) -> None:
    """The one unbilled call the audit excuses past ``_BILL_SECONDS``, and only on a logged
    holder: a worker frozen inside a write keeps every other one from billing."""

    from postgres_dsn import require_postgres

    admin, name = require_postgres(), f"keel_held_{os.getpid()}"
    store = _create_database(admin, name)
    external = External(tmp_path / "external.sqlite", faults=_NO_FAULTS)
    root = Path(__file__).resolve().parents[2]
    path = os.pathsep.join([str(root / "src"), str(root), str(root / "tests")])
    procs: list[subprocess.Popen[str]] = []

    def start(code: str, *args: str) -> subprocess.Popen[str]:
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", code, *args],
                cwd=root,
                env={**os.environ, "PYTHONPATH": path},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
        )
        return procs[-1]

    def rows() -> list[tuple[str, float]]:
        with Store(store) as db:
            found = db.fetchall("SELECT status, cost_usd FROM spend WHERE run_id = 'run-0'")
        return [(row["status"], row["cost_usd"]) for row in found]

    try:
        worker = start(_ANSWERED, store, str(tmp_path / "external.sqlite"), TENANTS[0])
        assert worker.stdout is not None and worker.stdin is not None
        assert worker.stdout.readline() == "answered\n"
        holder = start(_HOLDS, store)
        assert holder.stdout is not None and holder.stdout.readline() == "held\n"
        froze, log = time.time(), LockLog(store)
        worker.stdin.write("go\n")
        worker.stdin.flush()
        while time.time() < froze + _BILL_SECONDS + 1:
            log.look()
            time.sleep(0.1)
        killed = time.time()
        worker.kill()
        worker.wait()
        log.look()
        log.close()
        woke = time.time()
        holder.send_signal(signals.SIGCONT)
        assert holder.wait(timeout=20) == 0

        assert [call["outcome"] for call in external.calls()] == ["ok"]
        assert [status for status, _cost in rows()] == ["reserved"]
        time.sleep(5.5)  # the dead worker's lease
        record = RunRecord("run-0", TENANTS[0], {"tenant": TENANTS[0], "hire_id": "h-0"})
        _finish(store, external, record)

        actions = [
            Action("kill", "", killed, killed, True, pid=worker.pid),
            Action("stall", "", froze, woke, False, pid=holder.pid),
        ]
        evidence = replace(_evidence(store, external, [record]), actions=actions)
        failed = {check.name: check.problems for check in audit(evidence)[0] if not check.ok}
        assert list(failed) == ["spend"], failed
        assert "1 bills and the model answered 2 calls" in str(failed), failed
        checks, _ = audit(replace(evidence, actions=[*actions, *log.held()]))
        assert [(check.name, check.problems) for check in checks if not check.ok] == []
    finally:
        for proc in procs:
            proc.kill()
            proc.wait()
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    pipe.close()
        with _connect(admin) as conn:
            conn.execute(f"DROP DATABASE {name} WITH (FORCE)")


def _soak_databases(admin: str, seed: int) -> list[str]:
    import psycopg

    with psycopg.connect(admin, autocommit=True, connect_timeout=5) as conn:
        rows = conn.execute(
            "SELECT datname FROM pg_database WHERE datname LIKE %s", (f"keel_soak_{seed}_%",)
        ).fetchall()
    return sorted(str(row[0]) for row in rows)


@pytest.mark.parametrize("stopped", [KeyboardInterrupt, RuntimeError, SystemExit])
def test_a_soak_that_is_interrupted_or_breaks_drops_its_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stopped: type[BaseException]
) -> None:
    from postgres_dsn import require_postgres

    admin = require_postgres()
    seed = 9_000_000 + os.getpid()
    said: list[str] = []
    soak = Soak(
        Options(
            seed=seed,
            duration=0.5,
            runs=2,
            workers=1,
            store=admin,
            work_dir=tmp_path / "soak",
            echo=said.append,
        )
    )
    assert _soak_databases(admin, seed) == [soak.database]

    def chaos() -> None:
        raise stopped("stopped in the chaos")

    monkeypatch.setattr(soak, "_chaos", chaos)
    with pytest.raises(stopped):
        soak.run()

    assert _soak_databases(admin, seed) == []
    assert any(soak.database in line and "dropped" in line for line in said), said
    # The poll thread's reader is closed, not left for the garbage collector to report.
    assert soak.reader is None
