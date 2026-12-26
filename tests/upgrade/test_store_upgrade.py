"""A store written by a released Keel opens, and its runs go on, in this checkout.

``KEEL_TEST_UPGRADE=1 pytest -m upgrade`` installs each version in ``RELEASED`` from PyPI in
its own virtual environment, lets it write a store (``scenario.py``), and hands that store to
the code in ``src``. SQLite always, Postgres when ``KEEL_TEST_POSTGRES`` is set. It needs a
package index, so the default ``pytest`` skips it.

A release that changes the store's catalog has to convert the stores written before it: until
it does, every test here fails.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import pytest
from tests.store.test_taken_over_worker import _run_out
from tests.support import at_catalog, store_case, store_rows
from tests.upgrade.scenario import CALL_COST

from keel import __version__
from keel._money import usd_over_cap
from keel.llm.openai_models import GPT6_LUNA
from keel.spend.ledger import SpendLedger
from keel.spend.pricing import GPT5_MINI, cost_usd
from keel.store.catalog import LATEST
from keel.store.db import Store

_ROOT = Path(__file__).resolve().parents[2]
_SCENARIO = Path(__file__).with_name("scenario.py")

# Every version on PyPI. The release checklist adds each one here once it is released.
RELEASED = (
    "0.1.0",
    "0.1.1",
    "0.2.0",
    "0.3.0",
    "0.4.0",
    "0.4.1",
    "0.4.2",
    "0.5.0",
    "0.5.1",
    "0.6.0",
)


def _from_0_1(version: str) -> bool:
    """True for the versions whose stores differ from this checkout's in what only they did:
    0.1.x kept no spend totals, gave two approvals another name, called another OpenAI model
    when none was named, and settled a call in a transaction after its outcome."""

    return version.startswith("0.1.")


# The leases the killed runs held are over after this many seconds.
_LEASE_OVER = 3.0
# The approval 0.1.x asks for the step ``id-a`` under, and every version the step ``a``.
_TWIN = "review.send.a"
_KILLED = ("kill_wrapped", "kill_call", "kill_steps")
_WAITING = (
    *("approval", "digits"),
    *("steps-approval", "steps-tool-approval", "steps-id", "steps-signal"),
)
_RUNS = {
    **dict.fromkeys(("done", "steps-done", "north-1"), "done"),
    **dict.fromkeys(_WAITING, "waiting"),
    **dict.fromkeys(("failed", "steps-failed", "north-2"), "failed"),
    **dict.fromkeys(("killed", "killed-call", "steps-killed"), "interrupted"),
}

gated = [
    pytest.mark.upgrade,
    pytest.mark.skipif(
        os.environ.get("KEEL_TEST_UPGRADE", "").strip() != "1",
        reason="installs released versions from PyPI; set KEEL_TEST_UPGRADE=1",
    ),
]


def _needs_pypi(test):
    for mark in gated:
        test = mark(test)
    return test


def _env(**extra: str) -> dict[str, str]:
    """This environment with no Keel setting and no import path of the test run."""

    kept = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("KEEL_") and name not in ("PYTHONPATH", "PYTHONHOME")
    }
    return {**kept, **extra}


class Keel(NamedTuple):
    """One version of Keel: the interpreter that has it, and where its code is."""

    python: Path
    env: dict[str, str]

    def run(self, *args: object) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(self.python), *map(str, args)],
            env=self.env,
            cwd=self.python.anchor,
            capture_output=True,
            text=True,
            timeout=180,
        )

    def act(self, action: str, case: "Case") -> dict:
        """What ``scenario.py ACTION`` printed. Any failure of the script fails the test."""

        ran = self.run(_SCENARIO, action, case.store, case.mailbox)
        assert ran.returncode == 0, f"{action}\n{ran.stdout}\n{ran.stderr}"
        return json.loads(ran.stdout)["found"]


class Case(NamedTuple):
    """A store, the mail its runs sent, and what the version that wrote it read of it."""

    version: str
    store: str
    mailbox: Path
    read: dict

    def sent(self) -> Counter[str]:
        return Counter(line.split("@")[0] for line in self.mailbox.read_text().split())


CHECKOUT = Keel(Path(sys.executable), _env(PYTHONPATH=str(_ROOT / "src")))


@pytest.fixture(scope="session")
def released(tmp_path_factory: pytest.TempPathFactory):
    """``released("0.1.0")``: that version from PyPI, in a virtual environment of its own."""

    made: dict[str, Keel] = {}

    def install(version: str) -> Keel:
        if version not in made:
            venv = tmp_path_factory.mktemp("released") / version
            python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            wanted = f"keel-runtime[postgres,openai]=={version}"
            commands = [
                [sys.executable, "-m", "venv", venv],
                [python, "-m", "pip", "install", "-q", "--disable-pip-version-check", wanted],
            ]
            if uv := shutil.which("uv"):  # the same, in a second instead of ten
                commands = [
                    [uv, "venv", "-q", "--python", sys.executable, venv],
                    [uv, "pip", "install", "-q", "--python", python, wanted],
                ]
            for command in commands:
                ran = subprocess.run(
                    list(map(str, command)), env=_env(), capture_output=True, text=True, timeout=300
                )
                assert ran.returncode == 0, ran.stderr
            made[version] = Keel(python, _env())
            said = made[version].run("-c", "import keel; print(keel.__version__, keel.__file__)")
            number, where = said.stdout.split(maxsplit=1)
            assert number == version and str(venv.name) in where
        return made[version]

    return install


def _databases(statement: str, *names: str) -> None:
    import psycopg
    from psycopg import sql

    with psycopg.connect(os.environ["KEEL_TEST_POSTGRES"], autocommit=True) as conn:
        conn.execute(sql.SQL(statement).format(*map(sql.Identifier, names)))


def _new_store(backend: str, folder: Path, like: str | None = None) -> str:
    """An empty place for a store, or a copy of ``like``."""

    if backend == "sqlite":
        path = folder / "agent.sqlite"
        if like is not None:
            shutil.copyfile(like, path)
        return str(path)
    name = f"keel_test_upgrade_{uuid.uuid4().hex[:12]}"
    if like is None:
        _databases("CREATE DATABASE {}", name)
    else:
        _databases("CREATE DATABASE {} TEMPLATE {}", name, like.rsplit("/", 1)[1])
    return f"{os.environ['KEEL_TEST_POSTGRES'].rsplit('/', 1)[0]}/{name}"


def _drop(store: str) -> None:
    if store.startswith("postgres"):
        _databases("DROP DATABASE IF EXISTS {} WITH (FORCE)", store.rsplit("/", 1)[1])


def _clear_of_midnight() -> None:
    """Wait out the last minutes of a UTC day: a daily cap starts again at midnight."""

    now = datetime.now(UTC)
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    left = (midnight - now).total_seconds()
    if left < 120:
        time.sleep(left + 1)


def _write(keel: Keel, version: str, backend: str, folder: Path) -> Case:
    """The store ``keel`` writes: every run of ``scenario.py``, three of them killed."""

    _clear_of_midnight()
    case = Case(version, _new_store(backend, folder), folder / "mailbox", {})
    keel.act("make", case)
    for action in _KILLED:
        killed = keel.run(_SCENARIO, action, case.store, case.mailbox)
        assert killed.returncode == -9, f"{action}\n{killed.stderr}"
    time.sleep(_LEASE_OVER)
    return case._replace(read=keel.act("read", case))


@pytest.fixture(
    scope="session",
    params=[(version, backend) for version in RELEASED for backend in ("sqlite", "postgres")],
    ids="-".join,
)
def written(request, released, tmp_path_factory, _postgres_session_database):
    """The store one released version wrote on one backend. Tests take a copy of it."""

    version, backend = request.param
    if backend == "postgres" and not os.environ.get("KEEL_TEST_POSTGRES", "").strip():
        pytest.skip("KEEL_TEST_POSTGRES is not set")
    case = _write(released(version), version, backend, tmp_path_factory.mktemp("written"))
    yield case
    _drop(case.store)


@pytest.fixture
def old(written: Case, tmp_path: Path):
    backend = "postgres" if written.store.startswith("postgres") else "sqlite"
    mailbox = tmp_path / "mailbox"
    shutil.copyfile(written.mailbox, mailbox)
    case = written._replace(
        store=_new_store(backend, tmp_path, like=written.store), mailbox=mailbox
    )
    yield case
    _drop(case.store)


@pytest.fixture
def old_0_1(old: Case) -> Case:
    """``old``, for a test of what only a store 0.1.x wrote shows (``_from_0_1``)."""

    if not _from_0_1(old.version):
        pytest.skip(f"{old.version} does here what this checkout does")
    return old


def test_each_upgrade_test_runs_in_the_job_of_one_version() -> None:
    """upgrade.yml picks a job's tests by the version in their names."""

    collect = [sys.executable, *"-m pytest --collect-only -q -m upgrade tests/upgrade".split()]
    found = subprocess.run(collect, cwd=_ROOT, capture_output=True, text=True, timeout=60).stdout
    tests = [line for line in found.splitlines() if "::" in line]
    assert len(tests) > 100
    assert [test for test in tests if sum(version in test for version in RELEASED) != 1] == []


@_needs_pypi
def test_every_run_reads_the_same_status_spend_and_waits(old: Case) -> None:
    assert {run: found["status"] for run, found in old.read.items()} == _RUNS
    assert old.read["done"]["charged_usd"] > 0
    assert old.read["north-2"]["stopped_by_cap"]
    assert CHECKOUT.act("read", old) == old.read


@_needs_pypi
def test_every_run_goes_on_and_no_mail_is_sent_twice(old: Case) -> None:
    found = CHECKOUT.act("proceed", old)
    renamed = _from_0_1(old.version)
    if renamed:
        _asked_again(found)
    else:
        _asked_once(found)
    assert [name for name, got in found.items() if "raised" in got] == []
    # A finished model call is read from the old store, not made again.
    calls = {name: got["model_calls"] for name, got in found.items() if "model_calls" in got}
    assert calls == {
        "done": 0,
        "approval": 1,
        "digits-again" if renamed else "digits": 1,
        "failed": 1,
        "killed": 1,
        "killed-call": 2,
    }
    after = CHECKOUT.act("read", old)
    # north-2 is still over its tenant's cap. digits and steps-id: the known limits below.
    not_done = {run for run, got in after.items() if got["status"] != "done"}
    assert not_done == {"north-2", *(("digits", "steps-id") if renamed else ())}
    for run in ("steps-approval", "steps-tool-approval", "steps-signal", "steps-failed"):
        assert after[run]["charged_usd"] == pytest.approx(0.02), run
    for run in ("steps-id", "steps-killed"):
        assert after[run]["charged_usd"] == pytest.approx(0.02), run
    assert after["done"] == old.read["done"]
    # steps-signal has no send. north-2 stopped after its own.
    assert old.sent() == dict.fromkeys(_RUNS.keys() - {"steps-signal"}, 1)


def _asked_again(found: dict, *, back: bool = False) -> None:
    """The two waiting calls whose approval has another name in 0.1.x were approved under the
    old name and asked once more under the new one (the other way round going ``back``): an
    answer to one name never lets the call run under the other."""

    names = {
        "digits": ["review.send.7", "review.send.id-7"],
        "steps-id": ["review.send.send", "review.send.id-send"],
    }
    assert found["digits"].pop("raised") == "RunSuspended"
    assert found["steps-id"]["status"] == "waiting"
    assert found["steps-id-again"]["status"] == "done"
    for run, asked in names.items():
        got = [found[name].pop("step") for name in (run, f"{run}-again")]
        assert got == (asked[::-1] if back else asked), run


def _asked_once(found: dict) -> None:
    """Both versions give the two calls one name, so one answer lets each run."""

    assert "digits-again" not in found and "steps-id-again" not in found
    assert found["digits"].pop("step") == "review.send.id-7"
    assert found["steps-id"].pop("step") == "review.send.id-send"
    assert found["steps-id"]["status"] == "done"


@_needs_pypi
def test_known_limit_a_run_asked_under_the_old_name_of_an_all_digit_id_reads_waiting(
    old_0_1: Case,
) -> None:
    """0.1.x named the approval of call id ``7`` ``review.send.7``, the name of the tool's
    eighth call with no id. 0.2.0 names it ``review.send.id-7`` and asks again. It does not
    close the old request: the row is the same for both calls, so the store cannot tell whose
    it is, and closing it could drop a request that another call still waits on. The run
    finishes its work, reads ``waiting`` and costs nothing more. ``keel runs cancel`` ends it.
    The compatibility page and the 0.2.0 upgrade notes say so."""

    old = old_0_1
    proceeded = CHECKOUT.act("proceed", old)
    assert proceeded["digits-again"]["text"] == "Sent."
    assert old.sent()["digits"] == 1

    def shown() -> str:
        said = CHECKOUT.run("-m", "keel", "runs", "show", "digits", "--store", old.store)
        return said.stdout.splitlines()[1]

    def health() -> subprocess.CompletedProcess[str]:
        return CHECKOUT.run("-m", "keel", "runs", "health", "--store", old.store)

    assert shown() == "status waiting (ready to continue)"
    assert health().returncode == 1 and "2 run(s) are ready" in health().stdout
    before = CHECKOUT.act("read", old)["digits"]
    ticked = CHECKOUT.act("ticks", old)["digits"]
    # tick starts it each time, and each start replays every call it made.
    assert ticked["rounds"] == [["waiting"]] * 3
    assert ticked["starts"] == [{"text": "Sent.", "model_calls": 0}] * 3
    assert CHECKOUT.act("read", old)["digits"] == before
    assert old.sent()["digits"] == 1

    said = CHECKOUT.run(
        *("-m", "keel", "runs", "cancel", "digits", "--by", "sam", "--store", old.store)
    )
    assert said.returncode == 0, said.stderr
    assert shown() == "status cancelled"
    assert CHECKOUT.act("ticks", old)["digits"] == {"rounds": [[], [], []], "starts": []}


@_needs_pypi
def test_known_limit_a_step_named_id_whose_tool_asks_is_asked_again_and_reads_waiting(
    old_0_1: Case,
) -> None:
    """0.1.x named the approval of the step ``id-send`` ``review.send.send``, the name the
    step ``send`` has. 0.2.0 names it ``review.send.id-send``, asks again and leaves the old
    request open, as for an all-digit call id. The run finishes and goes on reading
    ``waiting`` until ``keel runs cancel`` ends it, as it does before the run is started on
    0.2.0. The compatibility page and the upgrade notes say so."""

    old = old_0_1

    def cancel() -> str:
        said = CHECKOUT.run(
            *("-m", "keel", "runs", "cancel", "steps-id", "--by", "sam", "--store", old.store)
        )
        return said.stdout + said.stderr

    CHECKOUT.act("proceed", old)
    before = CHECKOUT.act("read", old)["steps-id"]
    assert before["status"] == "waiting"
    ticked = CHECKOUT.act("ticks", old)["steps-id"]
    # Every start replays the whole run: no model call, no tool run, no spend.
    assert [start["status"] for start in ticked["starts"]] == ["done"] * 3
    assert [start["replayed"] for start in ticked["starts"]] == [["draft", "id-send", "note"]] * 3
    assert {start["charged_usd"] for start in ticked["starts"]} == {before["charged_usd"]}
    assert "is finished. It was not cancelled" not in cancel()
    assert CHECKOUT.act("read", old)["steps-id"]["status"] == "cancelled"
    assert CHECKOUT.act("ticks", old)["steps-id"] == {"rounds": [[], [], []], "starts": []}
    assert old.sent()["steps-id"] == 1


@_needs_pypi
def test_a_run_that_would_be_asked_again_can_be_cancelled_before_it_is_started(old: Case) -> None:
    for run in ("digits", "steps-id"):
        said = CHECKOUT.run(
            *("-m", "keel", "runs", "cancel", run, "--by", "sam", "--store", old.store)
        )
        assert said.returncode == 0, said.stderr
        assert CHECKOUT.act("read", old)[run]["status"] == "cancelled"


@_needs_pypi
def test_known_limit_an_approval_0_1_stored_lets_the_twin_call_run_unasked(
    old_0_1: Case, released
) -> None:
    """0.1.x asks for call id ``0`` and for the first call with no id under one name, and so
    for the steps ``id-a`` and ``a``: one approval let both run when tool and arguments are
    the same. 0.2.0 asks for each. It cannot tell whose a stored approval is, so one that
    0.1.x stored still lets the twin run. The upgrade guide says to cancel such a run."""

    old = old_0_1
    asked = released(old.version).act("twins_ask", old)
    assert asked == {"calls": "review.send.0", **dict.fromkeys(("steps", "steps-other"), _TWIN)}
    found = CHECKOUT.act("twins_go_on", old)
    assert found == {
        "calls": {"asked": ["review.send.id-0"], "end": "done"},
        "steps": {"asked": ["review.send.id-a"], "end": "done"},
        # Other arguments than the person saw: refused, never run.
        "steps-other": {"asked": ["review.send.id-a"], "end": "ApprovedForOtherArguments"},
    }
    sent = old.sent()
    assert [sent[run] for run in ("calls", "steps", "steps-other")] == [2, 2, 1]


@_needs_pypi
def test_a_run_started_on_this_version_asks_for_both_twins(old: Case) -> None:
    """The bug itself is fixed: only an approval 0.1.x stored is ambiguous."""

    first = CHECKOUT.act("twins_ask", old)
    assert first == {
        "calls": "review.send.id-0",
        **dict.fromkeys(("steps", "steps-other"), "review.send.id-a"),
    }
    found = CHECKOUT.act("twins_go_on", old)
    assert found == {
        "calls": {"asked": ["review.send.0"], "end": "done"},
        **dict.fromkeys(("steps", "steps-other"), {"asked": [_TWIN], "end": "done"}),
    }


@_needs_pypi
def test_an_openai_run_with_no_model_named_goes_on_under_the_new_default(
    old_0_1: Case, released
) -> None:
    """0.1.x called ``gpt-5-mini`` when none was named. What it stored replays as it was, and
    the next call goes to the new default."""

    old = old_0_1
    was, now = "gpt-5-mini", "gpt-6-luna"
    first = released(old.version).act("openai_start", old)
    assert first["chat"] == first["responses"] == {"models": [was], "calls": 1}
    assert (first["steps"]["status"], first["steps"]["asked"]) == ("waiting", [was])

    found = CHECKOUT.act("openai_go_on", old)
    assert found["chat"] == found["responses"] == {"models": [was, now], "calls": 1}
    steps = found["steps"]
    assert (steps["status"], steps["asked"]) == ("done", [now])
    assert "draft" in steps["replayed"]
    with SpendLedger(old.store) as ledger:
        for run in ("openai-chat", "openai-responses", "openai-steps"):
            paid = [row.model for row in ledger.rows(run) if row.status == "settled"]
            assert paid == [was, now], run


@_needs_pypi
def test_a_crashed_call_on_the_old_default_is_taken_over_by_the_new_one(
    old_0_1: Case, released
) -> None:
    """0.1.x died in a call to ``gpt-5-mini`` that held $0.20. The call that takes its place is
    to ``gpt-6-luna``, holds $0.05, and is checked against the cap with that amount."""

    old = old_0_1
    asked = 100_000  # output tokens
    killed = released(old.version).run(_SCENARIO, "kill_openai", old.store, old.mailbox)
    assert killed.returncode == -9, killed.stderr
    # 0.1.x takes no lease for an OpenAI loop: end the 30 seconds it holds.
    with Store(old.store, policy=None) as db, db.transaction() as conn:
        conn.execute("UPDATE spend SET lease_expires_at = '1.0' WHERE run_id = 'openai-killed'")

    def row():
        with SpendLedger(old.store) as ledger:
            (only,) = ledger.rows("openai-killed")
        return only

    left = row()
    assert (left.model, left.status, left.output_tokens) == (GPT5_MINI, "reserved", asked)
    assert left.cost_usd == pytest.approx(cost_usd(GPT5_MINI, left.input_tokens, asked))
    assert left.cost_usd > 0.2

    found = CHECKOUT.act("openai_take_over", old)
    # Under $0.05 it is refused before the call, and what the crash left is not changed.
    small = found["small cap"]
    assert small["raised"] == "BudgetExceeded" and small["calls"] == 0
    assert "plus $0.05" in small["detail"] and "spend_cap $0.01" in small["detail"]
    assert small["row"] == [GPT5_MINI, "reserved", asked, left.cost_usd]
    # Under $0.10 it fits. The old call's $0.20 would not have.
    model, status, output, held = found["during"]
    assert (model, status, output) == (GPT6_LUNA, "reserved", asked)
    assert held == pytest.approx(0.05, abs=0.001)
    assert found["reply"] == GPT6_LUNA

    after = row()
    assert (after.model, after.status, after.claims) == (GPT6_LUNA, "settled", 1)
    paid = cost_usd(GPT6_LUNA, after.input_tokens, after.output_tokens)
    assert after.cost_usd == pytest.approx(paid) and after.cost_usd < held


@_needs_pypi
def test_a_tenants_daily_cap_counts_what_the_old_version_spent(old: Case) -> None:
    assert datetime.now(UTC).date() == _day_written(old), "midnight passed: run it again"
    found = CHECKOUT.act("caps", old)
    for run in ("stopped run", "new run", "one call more"):
        assert found[run]["raised"] == "BudgetExceeded", run
    assert "$0.03 plus $0.01 exceeds the tenant cap $0.03" in found["new run"]["detail"]
    assert "$0.04 plus $0.01 exceeds the tenant cap $0.04" in found["one call more"]["detail"]
    assert found["room"]["status"] == "done"


def _day_written(case: Case):
    rows = store_rows(case.store)["schema_migrations"]
    (stamp,) = [cell for row in rows for cell in row if "T" in str(cell)]
    return datetime.fromisoformat(stamp.strip("'")).date()


@_needs_pypi
def test_keel_runs_report_prints_every_run(old: Case) -> None:
    for run in old.read:
        said = CHECKOUT.run("-m", "keel", "runs", "report", run, "--store", old.store)
        assert said.returncode == 0, said.stderr
        assert run in said.stdout and "$" in said.stdout, run


_ADDED = "added spend totals: a cap no longer reads the whole ledger\n"
_SLOW = "this store has no spend totals this process can read"


def _keel(keel: Keel, *command: str) -> str:
    said = keel.run("-m", "keel", *command)
    assert said.returncode == 0, said.stderr
    return said.stdout


def _migrated(case: Case) -> None:
    """``keel migrate`` on a copy of a released store: it adds the totals 0.1.x did not keep,
    and changes nothing in a store that has them."""

    said = _keel(CHECKOUT, "migrate", "--store", case.store)
    if _from_0_1(case.version):
        assert said.startswith(_ADDED)
    else:
        assert said == f"catalog {LATEST}, nothing to do\n"


def _holds_an_account_cap(case: Case) -> float:
    """What the store has spent, which an account cap just over it counted in full."""

    found = CHECKOUT.act("account", case)
    spent = found["spent"]
    assert found["over"]["raised"] == "BudgetExceeded", found
    said, _added, _cap = usd_over_cap(spent, CALL_COST, spent + CALL_COST / 2)
    assert f"account spend {said} plus" in found["over"]["detail"]
    assert found["room"]["status"] == "done", found
    return spent


@_needs_pypi
def test_keel_migrate_adds_the_totals_once_and_changes_no_row_however_often_it_runs(
    old_0_1: Case,
) -> None:
    old = old_0_1
    before = store_rows(old.store)
    # The totals are missing until ``create`` adds them, and ``verify`` says so.
    early = CHECKOUT.run("-m", "keel", "migrate", "--store", old.store, "--mode", "verify")
    assert (early.returncode, early.stdout) == (1, "")
    assert "the spend totals are missing" in early.stderr
    said = [
        _keel(CHECKOUT, "migrate", "--store", old.store, "--mode", mode)
        for mode in ("create", "create", "verify")
    ]
    assert said[0].startswith(_ADDED)
    assert said[1:] == [
        f"catalog {LATEST}, nothing to do\n",
        f"catalog {LATEST} verified, nothing changed\n",
    ]
    assert store_rows(old.store) == before
    assert CHECKOUT.act("read", old) == old.read


@_needs_pypi
@pytest.mark.parametrize("migrated", [True, False], ids=["migrated", "opened"])
def test_an_account_cap_counts_what_the_old_version_spent(old: Case, migrated: bool) -> None:
    if migrated:
        _migrated(old)
    spent = _holds_an_account_cap(old)
    assert spent == pytest.approx(sum(run["settled_usd"] for run in old.read.values()))
    assert spent > 0.1


@_needs_pypi
def test_the_old_version_goes_on_in_an_upgraded_store_and_its_spend_counts(
    old: Case, released
) -> None:
    _migrated(old)
    before = sum(run["settled_usd"] for run in CHECKOUT.act("read", old).values())
    keel = released(old.version)
    assert keel.act("read", old) == old.read
    assert keel.act("spend", old)["later"]["status"] == "done"
    assert _holds_an_account_cap(old) == pytest.approx(before + 2 * CALL_COST)


_CUSTOM_CALL = """
import json, sys
import openai
from openai import _base_client
from keel import wrap_openai

sent = []
call = {"id": "c1", "type": "custom", "custom": {"name": "sql", "input": "select 1"}}
message = {"role": "assistant", "content": "Let me look.", "tool_calls": [call]}
body = {
    "id": "c", "object": "chat.completion", "created": 1, "model": "gpt-5-mini",
    "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}
lib = getattr(_base_client, "httpx2", None) or _base_client.httpx
def answer(request):
    sent.append(1)
    return lib.Response(200, json=body)
client = openai.OpenAI(
    api_key="sk-test", http_client=lib.Client(transport=lib.MockTransport(answer))
)
asked = [{"role": "user", "content": "hi"}]
with wrap_openai(client, store=sys.argv[1], spend_cap=1.0, run_id="r") as wrapped:
    reply = wrapped.chat.completions.create(model="gpt-5-mini", messages=asked)
same = reply.model_dump(mode="json", exclude_none=True, warnings=False) == body
print(json.dumps({"as sent": same, "calls": len(sent)}))
"""


@_needs_pypi
@pytest.mark.parametrize("version", ["0.2.0", "0.3.0", "0.4.0"])
def test_after_a_rollback_a_custom_tool_call_is_replayed_as_openai_sent_it(
    version: str, released, tmp_path: Path
) -> None:
    """Those versions raise on such a reply when it is new. One this version stored they read."""

    store = str(tmp_path / "s.sqlite")
    found = []
    for keel in (CHECKOUT, released(version)):
        ran = keel.run("-c", _CUSTOM_CALL, store)
        assert ran.returncode == 0, ran.stderr
        found.append(json.loads(ran.stdout))
    assert found == [{"as sent": True, "calls": 1}, {"as sent": True, "calls": 0}]


# Asks the questions it is given in one model step and prints the replies, or dies after them.
_LIVE_CALLS = """
import json, os, sys
from keel import FakeLLM, Step, run, run_status
from keel.llm.factory import live_complete
from keel.llm.types import Completion

store, schema, dies, *questions = sys.argv[1:]
got = []

class Client(FakeLLM):
    sent = 0
    async def complete(self, request):
        self.sent += 1
        text = "re " + request.messages[-1].content
        return Completion(content=text, priced_usd=0.01, price_measured=True)

client = Client([], call_cost=0.01)

def model(step):
    got.extend(live_complete(each, client=client) for each in questions)
    if dies == "dies":
        os._exit(9)
    return "ok"

given = dict(store=store, schema=schema or None)
done = run(name="t", goal="g", steps=[Step("ask")], run_id="r", model=model, spend_cap=1.0,
           lease_seconds=0.5, **given)
charged = run_status(store, "r", schema=schema or None).charged_usd
print(json.dumps([done.status, got, client.sent, round(charged, 6)]))
"""


@_needs_pypi
@pytest.mark.parametrize("version", ["0.4.2"])
@pytest.mark.parametrize("way", ["upgrade", "rollback"])
def test_a_model_step_left_halfway_asks_again_on_the_other_version(
    way: str, version: str, layout: tuple[str, str | None], released
) -> None:
    """That version kept a live reply under its number, with nothing that says what it answers.
    Neither gives the other's replies to a call: each question is asked once more, and right."""

    order = [released(version), CHECKOUT]
    if way == "rollback":
        order.reverse()
    store, schema = layout
    given = ("-c", _LIVE_CALLS, store, schema or "")
    died = order[0].run(*given, "dies", "a", "b", "c")
    assert died.returncode == 9, died.stderr
    time.sleep(0.7)
    ran = order[1].run(*given, "ends", "c", "a", "b")
    assert ran.returncode == 0, ran.stderr
    assert json.loads(ran.stdout) == ["done", ["re c", "re a", "re b"], 3, 0.06]


# A wrapped loop of N turns whose replies differ, a retry of it, or both, and what the run reads.
_RETRIED_LOOP = """
import json, sys
from types import SimpleNamespace as NS
from keel import KeelError, durable_tool, retry_from, run_status, wrap_openai

store, run_id, tag, *steps = sys.argv[1:]
turns, sent, ran = 3, [], []

def create(**_kwargs):
    sent.append(1)
    message = NS(role="assistant", content=f"{tag}{len(sent)}", tool_calls=None)
    usage = NS(prompt_tokens=1000, completion_tokens=1000)
    choice = NS(message=message, finish_reason="stop")
    return NS(id="c", choices=[choice], usage=usage, model="gpt-5-mini")

def start():
    said, got = [{"role": "user", "content": "hi"}], []
    client = NS(chat=NS(completions=NS(create=create)))
    with wrap_openai(client, store=store, run_id=run_id, spend_cap=1.0) as wrapped:
        for number in range(turns):
            reply = wrapped.chat.completions.create(
                model="gpt-5-mini", max_tokens=2000, messages=said)
            got.append(reply.choices[0].message.content)
            result = "go on"
            if number == 0:
                result = durable_tool(lambda: ran.append(1) or "sent", name="send")()
            said = [*said, {"role": "assistant", "content": got[-1]},
                    {"role": "user", "content": result}]
    return got

found = []
for step in steps:
    try:
        if step == "start":
            found.append(start())
        else:
            name, _, only = step.partition("+")
            retry_from(store, run_id, name, by="sam", only=only.split("+") if only else None)
            found.append("queued")
    except KeelError as err:
        found.append([type(err).__name__, *getattr(err, "only", ())])
charged = run_status(store, run_id).charged_usd
print(json.dumps({"found": found, "sent": len(sent), "ran": len(ran), "charged": charged}))
"""


def _retried_loop(store: str, run_id: str):
    def ran(keel, *args: str) -> dict:
        done = keel.run("-c", _RETRIED_LOOP, store, run_id, *args)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return ran


# The versions whose own retry of a wrapped turn leaves the run stuck.
_STICKS = RELEASED[: RELEASED.index("0.5.1")]


@_needs_pypi
@pytest.mark.parametrize("version", _STICKS)
def test_a_wrapped_run_that_version_left_stuck_with_a_retry_goes_on(
    version: str, tmp_path: Path, backend: str, released
) -> None:
    """It dropped the reply and left the charge in the way, so each later start stopped."""

    ran = _retried_loop(*store_case(tmp_path, backend, "retried"))
    old = released(version)
    first = ran(old, "old", "start", "chat:0", "start")
    assert first["found"] == [["old1", "old2", "old3"], "queued", ["WrapError"]]
    every = "chat:0+tool:send:0+chat:1+chat:2"
    now = ran(CHECKOUT, "new", "start", "chat:0", every, "start", "start")
    again = ["new1", "new2", "new3"]
    kept = ["RetryRefused", "tool:send:0", "chat:1", "chat:2"]
    assert now["found"] == [["WrapError"], kept, "queued", again, again]
    assert (now["sent"], now["ran"]) == (3, 1)
    assert now["charged"] == pytest.approx(2 * first["charged"])
    # That version reads the run as this one left it, and sends nothing.
    back = ran(old, "old", "start")
    assert back == {"found": [again], "sent": 0, "ran": 0, "charged": now["charged"]}


@_needs_pypi
@pytest.mark.parametrize("version", RELEASED)
def test_after_a_rollback_that_version_goes_on_with_a_wrapped_run_this_one_retried(
    version: str, tmp_path: Path, backend: str, released
) -> None:
    ran = _retried_loop(*store_case(tmp_path, backend, "retried"))
    old = released(version)
    first = ran(CHECKOUT, "new", "start", "chat:2")
    assert first["found"] == [["new1", "new2", "new3"], "queued"]
    # The retry freed the turn, so that version sends it, and counts both calls.
    then = ran(old, "old", "start", "start")
    again = ["new1", "new2", "old1"]
    assert (then["found"], then["sent"], then["ran"]) == ([again, again], 1, 0)
    assert then["charged"] == pytest.approx(first["charged"] * 4 / 3)
    if _from_0_1(version):
        return  # It leaves the run ``queued`` after that start, so it refuses another retry.
    # Its own retry sticks the run up to 0.5.0. One more by this version is sent in both cases.
    sent, end = (0, ["WrapError"]) if version in _STICKS else (1, ["new1", "new2", "old1"])
    own = ran(old, "old", "chat:2", "start")
    assert (own["found"], own["sent"]) == (["queued", end], sent)
    last = ran(CHECKOUT, "new", "chat:2", "start")
    assert last["found"] == ["queued", ["new1", "new2", "new1"]]
    assert last["charged"] == pytest.approx(first["charged"] * (5 + sent) / 3)


@pytest.fixture
def owned(tmp_path: Path, _postgres_session_database):
    """An empty database: the role and the store URL of its owner, a writer and a reader."""

    if not os.environ.get("KEEL_TEST_POSTGRES", "").strip():
        pytest.skip("KEEL_TEST_POSTGRES is not set")
    tag = uuid.uuid4().hex[:10]
    names = {kind: f"keel_up_{kind}_{tag}" for kind in ("owner", "writer", "reader")}
    database = f"keel_test_upgrade_{tag}"
    for name in names.values():
        _databases("CREATE ROLE {} LOGIN PASSWORD 'upgrade-test'", name)
    _databases("CREATE DATABASE {} OWNER {}", database, names["owner"])
    place = os.environ["KEEL_TEST_POSTGRES"].rsplit("/", 1)[0].rsplit("@", 1)[-1]
    place = place.removeprefix("postgresql://").removeprefix("postgres://")
    try:
        yield {
            kind: (name, f"postgresql://{name}:upgrade-test@{place}/{database}")
            for kind, name in names.items()
        }
    finally:
        _databases("DROP DATABASE IF EXISTS {} WITH (FORCE)", database)
        for name in names.values():
            _databases("DROP ROLE {}", name)


@_needs_pypi
@pytest.mark.parametrize("version", [version for version in RELEASED if _from_0_1(version)])
def test_on_postgres_the_owner_migrates_and_grants_while_writers_go_on(
    version: str, owned: dict, released, tmp_path: Path
) -> None:
    """The upgrade guide's order. Before, between and after its two commands, a writer that may
    not change tables is held to the right cap, on this version and on the old one."""

    old_keel = released(version)
    owner = owned["owner"][1]
    grants = ["grants", "--store", owner, "--apply"]
    for flag, kind in (("--reader", "reader"), ("--writer", "writer"), ("--migrator", "owner")):
        grants += [flag, owned[kind][0]]
    case = Case(version, owned["writer"][1], tmp_path / "mailbox", {})

    def starts(run: str) -> str:
        """The writer's next run, on this version: what the log said."""

        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); import scenario; "
            "scenario.STORE, scenario.MAILBOX = sys.argv[2:4]; "
            "assert scenario.app(sys.argv[4]).run(sys.argv[4]).status == 'done'"
        )
        ran = CHECKOUT.run("-c", code, _SCENARIO.parent, case.store, case.mailbox, run)
        assert ran.returncode == 0, ran.stderr
        return ran.stderr

    _keel(old_keel, "migrate", "--store", owner)
    _keel(old_keel, *grants)
    assert old_keel.act("spend", case)["later"]["status"] == "done"

    # Before: every row is read, and the log names both commands.
    slow = starts("before")
    assert _SLOW in slow and "`keel migrate` as the store's owner and then" in slow
    assert "`keel grants --apply`" in slow

    # Between: the totals are kept, and the writer may not read them yet.
    said = _keel(CHECKOUT, "migrate", "--store", owner)
    assert said.startswith(_ADDED) and "Run `keel grants --apply`" in said
    slow = starts("between")
    assert _SLOW in slow and "`keel migrate`" not in slow and "`keel grants --apply`" in slow
    spent = _holds_an_account_cap(case)
    assert spent == pytest.approx(3 * 2 * CALL_COST)

    # After: the writer reads the totals, which hold what every version charged.
    _keel(CHECKOUT, *grants)
    assert _SLOW not in starts("after")
    assert old_keel.act("spend", case)["later"]["status"] == "done"
    # Three more runs of two calls: this one, "after", and the one the cap had room for.
    assert _holds_an_account_cap(case) == pytest.approx(spent + 3 * 2 * CALL_COST)


@_needs_pypi
def test_an_older_keel_refuses_a_newer_store_in_one_line_and_changes_nothing(
    old: Case, released
) -> None:
    """The next catalog, met by each released version: refused at every way in."""

    at_catalog(old.store, None, LATEST + 1)
    before = store_rows(old.store)
    keel = released(old.version)
    found = keel.act("refused", old)
    newer = f"written by a newer version of Keel (catalog {LATEST + 1};"
    for way, got in found.items():
        assert got.get("raised") == "SchemaMismatch", f"{way}: {got}"
        assert newer in got["detail"], way
    for command in (("migrate",), ("runs", "list"), ("runs", "health")):
        said = keel.run("-m", "keel", *command, "--store", old.store)
        assert said.returncode == 1, command
        assert newer in said.stderr and said.stderr.count("\n") == 1, said.stderr
    assert store_rows(old.store) == before


@_needs_pypi
def test_an_older_keel_goes_on_with_a_store_of_the_same_catalog(
    written: Case, released, tmp_path: Path
) -> None:
    """Going back to the old version after an upgrade that kept the catalog."""

    backend = "postgres" if written.store.startswith("postgres") else "sqlite"
    case = _write(CHECKOUT, __version__, backend, tmp_path)
    try:
        keel = released(written.version)
        assert keel.act("read", case) == case.read
        found = keel.act("proceed", case)
        if _from_0_1(written.version):
            _asked_again(found, back=True)
        else:
            _asked_once(found)
        assert [run for run, got in found.items() if "raised" in got] == []
        assert set(case.sent().values()) == {1}
    finally:
        _drop(case.store)


_ONE_CALL = Path(__file__).with_name("one_call.py")
_BACKENDS = pytest.mark.parametrize("backend", ["sqlite", "postgres"])
_KINDS = pytest.mark.parametrize("kind", ["tool", "turn", "step"])
_FROM = pytest.mark.parametrize("version", RELEASED)


@pytest.fixture
def one(backend: str, tmp_path: Path, _postgres_session_database):
    """A new store for one run of ``one_call.py``."""

    if backend == "postgres" and not os.environ.get("KEEL_TEST_POSTGRES", "").strip():
        pytest.skip("KEEL_TEST_POSTGRES is not set")
    store = _new_store(backend, tmp_path)
    yield store
    _drop(store)


def _charges(store: str) -> list[tuple[str, str]]:
    """Each row that counts, by what follows its step's key, and its status."""

    with SpendLedger(store) as ledger:
        rows = [row for row in ledger.rows("one") if row.status != "released"]
    assert all(row.cost_usd > 0 for row in rows)
    return sorted((str(row.step_key).partition("#")[2], row.status) for row in rows)


@_needs_pypi
@_BACKENDS
@pytest.mark.parametrize("version", [version for version in RELEASED if _from_0_1(version)])
@_KINDS
@pytest.mark.parametrize("lease", ["live", "run out"])
def test_a_call_the_old_version_stored_and_did_not_settle_is_charged_once(
    released, one: str, tmp_path: Path, version: str, kind: str, lease: str
) -> None:
    ran = released(version).run(_ONE_CALL, kind, "unsettled", one, tmp_path)
    assert ran.returncode == -9, ran.stderr
    assert _charges(one) == [("", "reserved")]
    if lease == "run out":
        _run_out(one, "one")
    for _ in range(2):
        ran = CHECKOUT.run(_ONE_CALL, kind, "plain", one, tmp_path)
        assert json.loads(ran.stdout) == {"said": "by unsettled"}, ran.stderr
        assert _charges(one) == [("", "settled")]
    assert (tmp_path / "calls").read_text().split() == ["unsettled"]


@_needs_pypi
@_BACKENDS
@_FROM
@_KINDS
@pytest.mark.parametrize("first", ["old", "new"])
def test_workers_of_both_versions_that_call_for_one_step_are_each_billed_once(
    released, one: str, tmp_path: Path, version: str, kind: str, first: str
) -> None:
    """The first worker's lease runs out in its call, and one of the other version takes over."""

    keels = {"old": released(version), "new": CHECKOUT}
    names = ("old", "new") if first == "old" else ("new", "old")
    workers: list[subprocess.Popen[str]] = []
    try:
        for name in names:
            if workers:
                _run_out(one, "one")
            keel = keels[name]
            command = [str(keel.python), *map(str, (_ONE_CALL, kind, name, one, tmp_path))]
            pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
            worker = subprocess.Popen(command, env=keel.env, cwd=keel.python.anchor, **pipes)
            workers.append(worker)
            until = time.monotonic() + 60
            while not (tmp_path / f"in-{name}").exists():
                assert worker.poll() is None and time.monotonic() < until, worker.communicate()
                time.sleep(0.02)
        for name, worker in zip(names, workers, strict=True):
            (tmp_path / f"go-{name}").touch()
            worker.said, error = worker.communicate(timeout=60)
            assert worker.returncode == 0, error
    finally:
        for worker in workers:
            worker.kill()
            worker.wait()
    # Two calls were made and paid for, and both count.
    assert _charges(one) == [("", "settled"), ("late", "settled")]
    said = [json.loads(worker.said) for worker in workers]
    ran = CHECKOUT.run(_ONE_CALL, kind, "plain", one, tmp_path)
    kept = json.loads(ran.stdout)
    assert kept["said"] in ("by old", "by new"), ran.stderr
    # No worker returned a result that is not the one the store holds.
    assert all(found == kept or found["raised"] in ("HoldLost", "Fenced") for found in said)
    assert sorted((tmp_path / "calls").read_text().split()) == ["new", "old"]
    assert _charges(one) == [("", "settled"), ("late", "settled")]
