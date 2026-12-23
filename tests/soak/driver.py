"""Run many onboarding runs on real worker processes, break things at random, then audit.

The workers are ``keel serve --queue`` processes sharing one store; runs start by ``POST /runs``
or from ``python -m tests.soak.worker``, and operator actions go through ``keel runs``. The chaos
kills, drains, restarts and stalls workers, starts a run twice at once, and on Postgres drops
store connections. A catcher thread stops a worker inside a model call, wrapped turn or paid
search until a peer takes the step over, so the call is billed late, while the store's write
lock stays free. Then the faults stop, the runs are driven to rest (at most ``drain_timeout``),
the leases run out, and ``audit`` judges the store. A seed fixes the plan, the chaos order and
the external faults; which step a kill lands in still depends on timing.
"""

from __future__ import annotations

import http.client
import json
import os
import random
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from tests.soak.audit import Action, Check, Evidence, RunRecord, audit
from tests.soak.external import External
from tests.soak.workflow import (
    APPROVAL_STEP,
    CALL_COST,
    DRAIN_SECONDS,
    EXTERNAL_ENV,
    PAID_OPS,
    STEP_NAMES,
    TASK,
    TENANTS,
    TOOL_LEASE_ENV,
    WAIT_STEP,
    write_policy,
)

from keel import pending_approvals, run_report, run_status
from keel.runtime.control import view_run
from keel.store.db import Store
from keel.store.dialect import is_postgres, redact_dsn
from keel.store.pgconn import write_lock_args
from keel.store.readonly import ReadStore, open_readonly

_ROOT = Path(__file__).resolve().parents[2]
_BANNER = re.compile(r"keel serve http://127\.0\.0\.1:(\d+)/")
# How often the chaos loop acts, and what it picks; kills dominate, as in a bad deploy.
_CHAOS_PAUSE = (0.15, 0.9)
_FIRST_KILL_GRACE = 15.0  # how long past the window the chaos keeps trying to land a kill
_CHAOS = {
    "kill": 30,
    "term": 12,
    "stall": 10,
    "double_start": 14,
    "retry": 12,
    "retry_only": 8,
    "cancel": 5,
    "decide": 6,
    "signal_early": 4,
    "drop_connections": 8,
}
# A caught worker wakes up to ``_AFTER_TAKEOVER`` seconds after a peer took its step over, or
# ``_TAKEOVER_LIMIT`` seconds past the lease; the catcher then rests ``_CATCH_GAP`` seconds.
_AFTER_TAKEOVER = (0.0, 1.5)
_TAKEOVER_LIMIT = 5.0
_CATCH_GAP = (2.0, 4.0)
# A catch lets go at once unless the catcher can take the write lock this soon after the stop;
# on Postgres it also lets go once an idle session has blocked another this long.
_LOCK_FREE_SECONDS = 1.0
_SPARE_SECONDS = 2.0  # a woken process is left alone this long, to record the try it woke in


def _transient_errors() -> tuple[type[Exception], ...]:
    """A read that may fail once and not again: SQLite busy, a dropped Postgres connection."""

    try:
        import psycopg
    except ImportError:
        return (sqlite3.OperationalError,)
    return (sqlite3.OperationalError, psycopg.OperationalError)


_TRANSIENT = _transient_errors()


@dataclass(frozen=True)
class Options:
    """One soak's settings. ``store`` is a SQLite path, or a Postgres URL whose role may
    ``CREATEDB``: the soak makes a database of its own there. None is a temp file."""

    seed: int = 1
    duration: float = 30.0
    runs: int = 24
    workers: int = 6
    store: str | None = None
    work_dir: Path | None = None
    lease_seconds: float = 3.0
    spend_cap: float = 0.06
    drop_connections: bool = False
    drain_timeout: float = 900.0  # a ceiling: with dropped connections a soak takes minutes
    keep: bool = False
    echo: Callable[[str], None] = print


@dataclass
class Result:
    """What a soak found. ``kept`` is where the store and logs are when a check failed."""

    options: Options
    store: str
    checks: list[Check]
    counts: Counter[str]
    hits: dict[str, int]
    kept: Path | None
    drain_seconds: float = 0.0
    thread_errors: list[str] = field(default_factory=list)  # its part of the chaos stopped

    @property
    def ok(self) -> bool:
        return not self.thread_errors and all(check.ok for check in self.checks)

    @property
    def failing_runs(self) -> list[str]:
        return sorted({run for check in self.checks for run in check.run_ids})

    def summary(self) -> str:
        o, c = self.options, self.counts
        kind = "postgres" if is_postgres(self.store) else "sqlite"
        failed = sum(1 for check in self.checks if not check.ok)
        return (
            f"soak seed={o.seed} store={kind} runs={o.runs} workers={o.workers} "
            f"duration={o.duration:g}s kills={c['kill']} drains={c['term']} "
            f"restarts={c['restart']} stalls={c['stall']} stalls_in_calls={c['stall_call']} "
            f"catches_let_go={c['stall_call_let_go']} "
            f"double_starts={c['double_start']} "
            f"cancels={c['cancel']} retries={c['retry'] + c['retry_only']} "
            f"approvals={c['approve']} denials={c['deny']} signals={c['signal']} "
            f"connection_drops={c['drop_connections']} drain={self.drain_seconds:.0f}s "
            f"violations={failed} thread_errors={len(self.thread_errors)} "
            f"{'PASS' if self.ok else 'FAIL'}"
        )


@dataclass
class _Run:
    record: RunRecord
    start_at: float
    decisions: list[str]
    status: str | None = None
    wait_name: str = ""
    next_at: float = 0.0
    busy: bool = False
    answered: str = ""
    decided: int = 0
    reposts: int = 0
    gave_up: bool = False


@dataclass
class _Caught:
    """A worker stopped inside a call: when, the step key, its spend rows then, when to let it
    go, and when to wake it once a takeover was seen."""

    stopped: float
    key: str
    rows: list[tuple[Any, ...]]
    limit: float
    wake_at: float | None = None


@dataclass
class _Worker:
    index: int
    log: Path
    proc: subprocess.Popen[str] | None = None
    port: int | None = None
    restart_at: float | None = None
    kill_at: float | None = None


class Soak:
    def __init__(self, options: Options) -> None:
        self.options = options
        self.work = options.work_dir or Path(tempfile.mkdtemp(prefix="keel-soak-"))
        self.work.mkdir(parents=True, exist_ok=True)
        self.store = options.store or str(self.work / "store.sqlite")
        self.postgres = is_postgres(self.store)
        # A database, not a schema: the loop's durable tools take a store URL alone.
        self.database = f"keel_soak_{options.seed}_{uuid.uuid4().hex[:8]}" if self.postgres else ""
        self.app_name = f"keel-soak-{uuid.uuid4().hex[:8]}"
        self.external = External(self.work / "external.sqlite", seed=options.seed)
        generous = round(options.runs * CALL_COST * 3, 2)
        # One tenant's cap is tight, so some of its runs are refused.
        self.tenant_caps = dict.fromkeys(TENANTS, generous) | {TENANTS[-1]: 0.08}
        self.account_cap = round(options.runs * CALL_COST * 2.5, 2)
        write_policy(self.work / "policy.json", self.tenant_caps)
        self.env = self._environment()
        self.rng = random.Random(f"{options.seed}/chaos")
        self.route = random.Random(f"{options.seed}/route")
        self.runs = self._plan()
        self.workers = [_Worker(i, self.work / f"worker-{i}.log") for i in range(options.workers)]
        self.strays: list[subprocess.Popen[bytes]] = []
        self.stalled: dict[subprocess.Popen[Any], tuple[float, float]] = {}  # stopped, wake at
        self.catch_rng = random.Random(f"{options.seed}/catch")
        self.caught: dict[subprocess.Popen[Any], _Caught] = {}  # only the catcher wakes these
        self.lock_watch: Any = None
        self.lock_log = LockLog(self.store)
        self.spared: dict[subprocess.Popen[Any], float] = {}  # left alone until
        self.actions: list[Action] = []
        self.counts: Counter[str] = Counter()
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="soak-operator")
        self.pending: list[Future[None]] = []
        self.stop = threading.Event()
        self.draining = False
        self.reader: ReadStore | None = None
        self.began = time.monotonic()
        self.acted = 0.0  # when the driver last delivered a signal or a decision
        self.drained = 0.0
        self.thread_errors: list[str] = []
        # Last, so nothing above can fail and leave the database behind.
        if self.postgres:
            self.store = _create_database(self.store, self.database)

    def _environment(self) -> dict[str, str]:
        env = dict(os.environ)
        for name in ("KEEL_TOOL_ALLOW", "KEEL_ENV", "KEEL_SERVE_TOKEN"):
            env.pop(name, None)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
        env[EXTERNAL_ENV] = self.external.path
        env["KEEL_POLICY"] = str(self.work / "policy.json")
        env["KEEL_DRAIN_SECONDS"] = str(DRAIN_SECONDS)
        env["KEEL_LEDGER_PATH"] = str(self.work / "ledger.sqlite")
        env["PGAPPNAME"] = self.app_name
        env[TOOL_LEASE_ENV] = str(self.options.lease_seconds)
        return env

    def _plan(self) -> list[_Run]:
        options, runs = self.options, []
        for index in range(options.runs):
            rng = random.Random(f"{options.seed}/run/{index}")
            tenant = rng.choices(TENANTS, weights=(5, 4, 2))[0]
            record = RunRecord(
                run_id=f"soak-{options.seed}-{index:03d}",
                tenant=tenant,
                input={"tenant": tenant, "hire_id": f"h-{index}"},
                leave_waiting=rng.random() < 0.06,
            )
            first = "deny" if rng.random() < 0.2 else "approve"
            runs.append(_Run(record, rng.uniform(0, options.duration * 0.6), [first, "approve"]))
        return runs

    def run(self) -> Result:
        """Run the workload under chaos, drain and audit. A soak that ends before its audit
        drops its database unless ``keep``; one whose audit fails keeps it."""

        try:
            return self._run()
        except BaseException:
            if self.reader is not None:
                self.reader.close()
                self.reader = None
            self._abandon()
            raise

    def _abandon(self) -> None:
        if not self.postgres:
            return
        say = self.options.echo
        if self.options.keep:
            say(f"kept: {self.work} (database {self.database})")
            return
        try:
            self._drop_database()
        except Exception as exc:  # the error that ended the soak is the one to raise
            say(f"database {self.database} was not dropped: {type(exc).__name__}")
            return
        say(f"dropped database {self.database}: the soak ended before its audit")

    def _run(self) -> Result:
        options = self.options
        say = options.echo
        say(
            f"soak: seed {options.seed}, {options.runs} runs, {options.workers} workers, "
            f"{options.duration:g}s of chaos on {redact_dsn(self.store)}"
        )
        sessions = self._sessions()
        threads = [
            self._thread("soak-poll", self._poll_loop),
            self._thread("soak-schedule", self._schedule_loop),
            self._thread("soak-catch", self._catch_loop),
            self._thread("soak-locks", self._lock_loop),
        ]
        try:
            for worker in self.workers:
                self._start(worker)
            for thread in threads:
                thread.start()
            self._chaos()
            self._drain()
        finally:
            self.stop.set()
            for thread in threads:
                thread.join(timeout=10)
            self.pool.shutdown(wait=True)
            self._stop_workers()
        self.actions.extend(self.lock_log.held())
        # Every lease a dead worker left has to run out before the store is judged.
        time.sleep(options.lease_seconds + 1.5)
        self._poll_once()
        if self.reader is not None:
            self.reader.close()
        checks, hits = audit(
            Evidence(
                store=self.store,
                schema=None,
                external=self.external,
                runs=[run.record for run in self.runs],
                actions=self.actions,
                spend_cap=options.spend_cap,
                tenant_caps=self.tenant_caps,
                account_cap=self.account_cap,
                lease_seconds=options.lease_seconds,
                logs=[worker.log for worker in self.workers] + [self.work / "strays.log"],
            )
        )
        self._write_record()
        if self.postgres:
            hits["store_connections"] = self._sessions() - sessions
        result = Result(
            options,
            self.store,
            checks,
            self.counts,
            hits,
            None,
            self.drained,
            thread_errors=list(self.thread_errors),
        )
        for check in checks:
            say(f"{'PASS' if check.ok else 'FAIL'} {check.name}: {check.claim}. {check.note}")
            for problem in check.problems[:12]:
                say(f"     {problem}")
            if len(check.problems) > 12:
                say(f"     and {len(check.problems) - 12} more")
        say("hit: " + ", ".join(f"{name}={count}" for name, count in hits.items()))
        for error in result.thread_errors:
            say(f"FAIL driver thread died: {error}")
        say(result.summary())
        if result.ok and not options.keep:
            self._discard()
        else:
            result.kept = self.work
            if not result.ok:
                say(f"failing runs: {', '.join(result.failing_runs) or 'none named'}")
                say(f"repeat with: {self._command()}")
            say(f"kept: {self.work}" + (f" (database {self.database})" if self.postgres else ""))
        return result

    def _command(self) -> str:
        o = self.options
        store = "" if o.store is None else f" --store {redact_dsn(o.store)}"
        drop = " --drop-connections" if o.drop_connections else ""
        return (
            f"python -m tests.soak --seed {o.seed} --duration {o.duration:g} --runs {o.runs} "
            f"--workers {o.workers}{store}{drop}"
        )

    def _discard(self) -> None:
        self._drop_database()
        if self.options.work_dir is None:
            shutil.rmtree(self.work, ignore_errors=True)

    def _drop_database(self) -> None:
        if not self.postgres:
            return
        from psycopg import sql

        assert self.options.store is not None
        drop = sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)")
        with _connect(self.options.store) as conn:
            conn.execute(drop.format(sql.Identifier(self.database)))

    def _now(self) -> float:
        return time.monotonic() - self.began

    def _start(self, worker: _Worker) -> None:
        options = self.options
        log = worker.log.open("a")
        worker.port = None
        worker.restart_at = worker.kill_at = None
        worker.proc = subprocess.Popen(
            [
                *(sys.executable, "-m", "keel", "serve", "--app", "tests.soak.workflow:TASKS"),
                *("--store", self.store),
                *("--queue", "--workers", "2", "--port", "0"),
                *("--lease-seconds", str(options.lease_seconds)),
                *("--spend-cap", str(options.spend_cap), "--account-cap", str(self.account_cap)),
            ],
            cwd=_ROOT,
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
        )
        log.close()
        threading.Thread(target=self._read_banner, args=(worker, worker.proc), daemon=True).start()

    def _read_banner(self, worker: _Worker, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        with proc.stdout:  # this thread is the pipe's only reader, so it closes it
            for line in proc.stdout:
                found = _BANNER.search(line)
                if found and worker.proc is proc:
                    worker.port = int(found.group(1))

    def _alive(self) -> list[_Worker]:
        return [w for w in self.workers if w.proc is not None and w.proc.poll() is None]

    def _tend(self) -> None:
        """Wake stalls that are due, restart workers that are due, kill drains past grace."""

        now = self._now()
        self._wake(due=now)
        for worker in self.workers:
            running = worker.proc is not None and worker.proc.poll() is None
            if running and worker.kill_at is not None and now >= worker.kill_at:
                assert worker.proc is not None
                self._ended(worker.proc, "kill")
                worker.kill_at = None
            if not running and worker.restart_at is None:
                worker.restart_at = now + self.rng.uniform(0.2, 1.5)
            if not running and worker.restart_at is not None and now >= worker.restart_at:
                self._start(worker)
                self._count("restart")
        self.strays = [proc for proc in self.strays if proc.poll() is None]

    def _wake(self, *, due: float | None = None) -> None:
        """Send SIGCONT to each stalled process whose time is up, or to all of them."""

        for proc, (stopped, resume_at) in list(self.stalled.items()):
            if due is not None and due < resume_at:
                continue
            with self.lock:  # the chaos loop and a stall's own timer can both get here
                if self.stalled.pop(proc, None) is None:
                    continue
            woke = time.time()  # before SIGCONT, so the woken process writes after it
            if proc.poll() is None:
                proc.send_signal(signal.SIGCONT)
            # A stall the end of the chaos cut short may not have outlasted the lease.
            full = self._now() >= resume_at
            with self.lock:
                self.actions.append(Action("stall", "", stopped, woke, full, pid=proc.pid))

    def _ended(self, proc: subprocess.Popen[Any], kind: str) -> None:
        """Send ``proc`` SIGKILL or SIGTERM, and note when for the audit."""

        sent = time.time()
        if kind == "kill":
            proc.kill()
        else:
            proc.send_signal(signal.SIGTERM)
        with self.lock:
            self.actions.append(Action(kind, "", sent, sent, True, pid=proc.pid))
        if kind == "term":
            threading.Thread(target=self._note_exit, args=(proc,), daemon=True).start()

    def _note_exit(self, proc: subprocess.Popen[Any]) -> None:
        """Note when a drained process is gone: until then it bills what returns."""

        proc.wait()
        gone = time.time()
        with self.lock:
            self.actions.append(Action("exit", "", gone, gone, True, pid=proc.pid))

    def _stop_workers(self) -> None:
        self._wake()  # a stopped process does not see SIGTERM until it is woken
        procs: list[subprocess.Popen[Any]] = [w.proc for w in self.workers if w.proc is not None]
        procs += self.strays
        for proc in procs:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + DRAIN_SECONDS + 4
        for proc in procs:
            try:
                proc.wait(timeout=max(deadline - time.monotonic(), 0.1))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def _post(self, run: _Run) -> int:
        """Ask a live worker to start or continue ``run``; 0 when no worker answered."""

        ready = [
            w
            for w in self._alive()
            if w.port is not None and w.proc not in self.stalled and w.proc not in self.caught
        ]
        if not ready:
            return 0
        port = self.route.choice(ready).port
        body = json.dumps({"task": TASK, "run_id": run.record.run_id, "input": run.record.input})
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/runs",
            data=body.encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return int(response.status)
        except urllib.error.HTTPError as err:
            with err:
                return int(err.code)
        except (urllib.error.URLError, http.client.HTTPException, OSError):
            return 0

    def _spawn(self, run: _Run) -> None:
        """Start or continue ``run`` in a process of its own, outside the queue."""

        with (self.work / "strays.log").open("a") as log:
            self.strays.append(
                subprocess.Popen(
                    [
                        *(sys.executable, "-m", "tests.soak.worker", "--store", self.store),
                        *("--run-id", run.record.run_id, "--input", json.dumps(run.record.input)),
                        *("--spend-cap", str(self.options.spend_cap)),
                        *("--account-cap", str(self.account_cap)),
                        *("--lease-seconds", str(self.options.lease_seconds)),
                    ],
                    cwd=_ROOT,
                    env=self.env,
                    stdout=log,
                    stderr=log,
                )
            )

    def _operate(self, kind: str, run: _Run, *args: str) -> bool:
        """Run one ``keel runs`` command in its own process and record when and how it ended."""

        verb = "retry" if kind.startswith("retry") else kind.removesuffix("_early")
        if verb in ("approve", "deny"):  # as an operator does: by the waiting request's id
            args = (*args, "--request", self._request(run.record.run_id))
        began = time.time()
        try:
            done = subprocess.run(
                [sys.executable, "-m", "keel", "runs", verb, run.record.run_id, *args]
                + ["--store", self.store],
                cwd=_ROOT,
                env=self.env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            ok, detail = done.returncode == 0, (done.stderr or done.stdout).strip()[-200:]
        except subprocess.TimeoutExpired:
            ok, detail = False, "timed out"
        with self.lock:
            self.actions.append(Action(kind, run.record.run_id, began, time.time(), ok, detail))
            if ok:
                self.counts[kind.removesuffix("_early")] += 1
        return ok

    def _request(self, run_id: str) -> str:
        """The approval request ``run_id`` waits on, or an id no request has."""

        try:
            asked = pending_approvals(self.store, run_id)
        except Exception:
            asked = []
        for one in asked:
            if one["step"] == APPROVAL_STEP or one["step"].startswith(f"{APPROVAL_STEP}."):
                return one["request"]
        return "000000000000"

    def _count(self, name: str) -> None:
        with self.lock:
            self.counts[name] += 1

    def _poll_once(self) -> None:
        """Note every status word a poller would read, in order."""

        now = self._now()
        for run in self.runs:
            if run.start_at > now and not self.draining:
                continue
            asked = time.time()
            try:
                word, wait_name = self._read_status(run.record.run_id)
            except Exception:  # a read the chaos broke is not a status
                self._count("poll_error")
                continue
            history = run.record.history  # the store held ``word`` between ``asked`` and now
            if history and history[-1][2] == word:
                history[-1] = (history[-1][0], asked, word)
            else:
                history.append((time.time(), asked, word))
            run.status, run.wait_name = word, wait_name

    def _write_record(self) -> None:
        record = {
            "actions": [vars(action) for action in self.actions],
            "history": {run.record.run_id: run.record.history for run in self.runs},
        }
        (self.work / "driver.json").write_text(json.dumps(record, indent=1))

    def _read_status(self, run_id: str) -> tuple[str | None, str]:
        """``run_status``'s word and wait; on Postgres over one kept connection, since one per
        read is more than a forwarded port accepts for long."""

        if not self.postgres:
            status = run_status(self.store, run_id)
            return status.status, status.wait_name
        if self.reader is None:
            self.reader = open_readonly(self.store)
        try:
            view = view_run(self.reader, run_id)
        except Exception:
            self.reader.close()
            self.reader = None
            raise
        return view.status, view.wait_name

    def _sessions(self) -> int:
        """How many connections the store's database has accepted so far; 0 on SQLite."""

        if not self.postgres:
            return 0
        with _connect(self.store) as conn:
            row = conn.execute(
                "SELECT sessions FROM pg_stat_database WHERE datname = current_database()"
            ).fetchone()
        return int(row[0]) if row else 0

    def _thread(self, name: str, loop: Callable[[], None]) -> threading.Thread:
        """A driver thread whose death fails the soak."""

        def guarded() -> None:
            try:
                loop()
            except Exception as exc:
                with self.lock:
                    self.thread_errors.append(f"{name}: {type(exc).__name__}: {exc}")
                raise

        return threading.Thread(target=guarded, name=name, daemon=True)

    def _poll_loop(self) -> None:
        while not self.stop.is_set():
            began = time.monotonic()
            self._poll_once()
            self.stop.wait(max(0.25 - (time.monotonic() - began), 0.05))

    def _schedule_loop(self) -> None:
        """Do what a deployment's own scheduler would for each status."""

        while not self.stop.is_set():
            now = self._now()
            for run in self.runs:
                if now >= run.start_at and now >= run.next_at and not run.busy:
                    self._advance(run, now)
            self.stop.wait(0.1)

    def _advance(self, run: _Run, now: float) -> None:
        word = run.status
        if word != "waiting":
            run.answered = ""
        if word in ("done", "cancelled", "denied", "running"):
            return
        if word == "waiting":
            self._answer(run, now)
            return
        if word == "failed" and not self._worth_another_start(run):
            return
        if self.draining and word == "failed":
            run.reposts += 1
        self._post(run)
        run.next_at = now + (1.0 if word in (None, "queued") else 0.5)

    def _worth_another_start(self, run: _Run) -> bool:
        """False for a run a cap refused, and for one that keeps failing with the faults off."""

        if run.gave_up:
            return False
        try:
            report = run_report(self.store, run.record.run_id)
        except Exception:  # a broken read; ask again on the next pass
            return False
        error = (report["failed"] or {}).get("error")
        if error == "BudgetExceeded" and not self.draining:
            return False
        if self.draining and run.reposts >= (2 if error == "BudgetExceeded" else 5):
            run.gave_up = True
            return False
        return True

    def _answer(self, run: _Run, now: float) -> None:
        """Send the signal or the decision a waiting run needs, once, then start it again."""

        name = run.wait_name
        if name == WAIT_STEP and run.record.leave_waiting:
            return
        if run.answered == name:
            self._post(run)
            run.next_at = now + 1.0
            return
        if name == WAIT_STEP:
            payload = json.dumps({"tracking": f"1Z-{run.record.run_id}"})
            command = ("signal", WAIT_STEP, "--payload", payload)
        elif name == APPROVAL_STEP:
            decision = run.decisions[min(run.decided, len(run.decisions) - 1)]
            command = (decision, APPROVAL_STEP, "--by", "it-lead")
        else:
            return
        run.busy = True

        def work() -> None:
            sent = False
            try:
                sent = self._operate(command[0], run, *command[1:])
                if sent:
                    run.answered = name
                    run.decided += name == APPROVAL_STEP
                self._post(run)  # a refusal may mean someone else answered
            finally:
                self.acted = time.monotonic()
                run.next_at = self._now() + (0.5 if sent else 1.5)
                run.busy = False

        self.pending.append(self.pool.submit(work))

    def _chaos(self) -> None:
        options, rng = self.options, self.rng
        names = [name for name in _CHAOS if name != "drop_connections" or options.drop_connections]
        weights = [_CHAOS[name] for name in names]
        cancels_left = max(1, options.runs // 12)
        while self._now() < options.duration:
            time.sleep(rng.uniform(*_CHAOS_PAUSE))
            self._tend()
            action = rng.choices(names, weights=weights)[0]
            started = [run for run in self.runs if run.status is not None]
            if action in ("kill", "term", "stall"):
                self._signal_worker(action)
            elif action == "drop_connections":
                self._drop_connections()
            elif not started:
                continue
            elif action == "double_start":
                run = rng.choice(started)
                self._spawn(run)
                self._spawn(run) if rng.random() < 0.5 else self._post(run)
                self._count("double_start")
            elif action == "cancel" and cancels_left:
                cancels_left -= self._operate("cancel", rng.choice(started), "--by", "ops-oncall")
            elif action in ("retry", "retry_only"):
                stopped = [run for run in started if run.status in ("done", "failed", "denied")]
                if stopped:
                    self._retry(rng.choice(stopped), only=action == "retry_only")
            elif action == "decide":
                verb = rng.choice(("approve", "deny"))
                self._operate(verb, rng.choice(started), APPROVAL_STEP, "--by", "passer-by")
            elif action == "signal_early":
                early = [run for run in started if not run.record.leave_waiting]
                if early:
                    run = rng.choice(early)
                    payload = json.dumps({"tracking": f"1Z-{run.record.run_id}"})
                    self._operate("signal_early", run, WAIT_STEP, "--payload", payload)
        # A soak with no crash proves nothing, and on a loaded machine a short window can pass
        # before any worker is up, so keep trying to kill one for a while.
        give_up = time.monotonic() + _FIRST_KILL_GRACE
        while self.counts["kill"] + self.counts["term"] == 0 and time.monotonic() < give_up:
            time.sleep(0.2)
            self._tend()
            self._signal_worker("kill")

    def _targets(self) -> list[tuple[_Worker | None, subprocess.Popen[Any]]]:
        """Live workers and strays not stopped, just woken or being drained."""

        now = self._now()
        targets: list[tuple[_Worker | None, subprocess.Popen[Any]]] = [
            (w, w.proc) for w in self._alive() if w.proc is not None and w.kill_at is None
        ]
        targets += [(None, proc) for proc in self.strays if proc.poll() is None]
        return [
            (worker, proc)
            for worker, proc in targets
            if proc not in self.stalled
            and proc not in self.caught
            and self.spared.get(proc, 0.0) <= now
        ]

    def _signal_worker(self, action: str) -> None:
        targets = self._targets()
        if not targets:
            return
        worker, proc = self.rng.choice(targets)
        if action == "kill":
            self._ended(proc, "kill")
        elif action == "stall":
            # Past every lease it holds, so a peer takes its work, as after a long GC pause.
            proc.send_signal(signal.SIGSTOP)
            pause = self.options.lease_seconds + self.rng.uniform(0.5, 2.0)
            with self.lock:
                self.stalled[proc] = (time.time(), self._now() + pause)
            # A timer of its own: the chaos loop may wait on the lock the stopped process holds.
            waker = threading.Timer(pause, lambda: self._wake(due=self._now()))
            waker.daemon = True
            waker.start()
        else:
            self._ended(proc, "term")
            if worker is not None:  # a deploy sends SIGKILL when the grace is over
                worker.kill_at = self._now() + DRAIN_SECONDS + 2.0
        self._count(action)

    def _catch_loop(self) -> None:
        """Now and then stop a worker inside a call that will answer, and wake it once a peer
        took the step over, so the call is billed late. Wakes all it stopped on return."""

        reader: ReadStore | None = None
        try:
            next_at = self.catch_rng.uniform(*_CATCH_GAP)
            while not self.stop.is_set() and not self.draining:
                now = self._now()
                if reader is None:  # nothing to read until the first worker makes the store
                    try:
                        reader = open_readonly(self.store)
                    except Exception:
                        self.stop.wait(0.2)
                        continue
                try:
                    if self.caught and self.postgres and self._held_by_idle_session():
                        for proc in list(self.caught):
                            self._release(proc)
                    self._wake_caught(reader)
                    if now < self.options.duration and now >= next_at and self._catch(reader):
                        next_at = now + self.catch_rng.uniform(*_CATCH_GAP)
                except _TRANSIENT:  # tried again on the next pass
                    self._count("catch_read_retried")
                if now >= self.options.duration and not self.caught:
                    return
                self.stop.wait(0.05)
        finally:
            for proc in list(self.caught):
                self._release(proc)
            if reader is not None:
                reader.close()
            if self.lock_watch is not None:
                self.lock_watch.close()

    def _catch(self, reader: ReadStore) -> bool:
        procs = {proc.pid: proc for _worker, proc in self._targets()}
        for pid, key in self.external.waiting_on(("complete", *PAID_OPS), fault=""):
            proc = procs.get(pid)
            if proc is None or proc.poll() is not None:
                continue
            try:
                rows = _spend_rows(reader, key)
            except Exception:  # a read the chaos broke; catch another call later
                return False
            limit = self._now() + self.options.lease_seconds + _TAKEOVER_LIMIT
            stopped = time.time()
            proc.send_signal(signal.SIGSTOP)
            self.caught[proc] = _Caught(stopped, key, rows, limit)
            if not self._write_lock_free():
                self._release(proc)
                self._count("stall_call_let_go")
                return False
            self._count("stall_call")
            return True
        return False

    def _write_lock_free(self) -> bool:
        """Whether the catcher can take, and let go, the store's write lock within
        ``_LOCK_FREE_SECONDS``; on SQLite that also waits out readers."""

        try:
            if self.postgres:
                with Store(self.store, migrate="off", policy=None) as db:
                    keys = write_lock_args(db.schema or "keel")
                with _connect(self.store) as conn:
                    deadline = time.monotonic() + _LOCK_FREE_SECONDS
                    while True:
                        row = conn.execute("SELECT pg_try_advisory_lock(%s, %s)", keys)
                        got = row.fetchone()
                        if got is not None and got[0]:
                            conn.execute("SELECT pg_advisory_unlock(%s, %s)", keys)
                            return True
                        if time.monotonic() >= deadline:
                            return False
                        time.sleep(0.02)
            lite = sqlite3.connect(self.store, timeout=_LOCK_FREE_SECONDS, isolation_level=None)
            try:
                lite.execute("BEGIN EXCLUSIVE")
                lite.execute("ROLLBACK")
                return True
            finally:
                lite.close()
        except Exception:  # unreachable or refused: the stopped worker may hold it
            return False

    def _held_by_idle_session(self) -> bool:
        """Whether a Postgres session idle for ``_LOCK_FREE_SECONDS`` blocks another, as one
        does whose worker was stopped just after it asked for a lock."""

        try:
            if self.lock_watch is None:
                self.lock_watch = _connect(self.store)
            row = self.lock_watch.execute(
                "SELECT count(*) FROM pg_stat_activity w "
                "CROSS JOIN LATERAL unnest(pg_blocking_pids(w.pid)) AS b(pid) "
                "JOIN pg_stat_activity h ON h.pid = b.pid "
                "WHERE w.datname = current_database() AND h.state <> 'active' "
                "AND h.state_change < now() - make_interval(secs => %s)",
                (_LOCK_FREE_SECONDS,),
            ).fetchone()
            return row is not None and int(row[0]) > 0
        except Exception:  # a dropped connection; open another next pass
            if self.lock_watch is not None:
                self.lock_watch.close()
            self.lock_watch = None
            return False

    def _lock_loop(self) -> None:
        """Log who holds the write lock on Postgres; SQLite does not say who holds its file."""

        try:
            while self.postgres and not self.stop.wait(0.1):
                self.lock_log.look()
        finally:
            self.lock_log.close()

    def _wake_caught(self, reader: ReadStore) -> None:
        """Wake each caught worker a while after another changed its step's spend rows, or at
        its limit."""

        now = self._now()
        for proc, caught in list(self.caught.items()):
            if caught.wake_at is None:
                try:
                    if _spend_rows(reader, caught.key) != caught.rows:
                        caught.wake_at = now + self.catch_rng.uniform(*_AFTER_TAKEOVER)
                except Exception:  # a read the chaos broke; look again next pass
                    pass
            if now >= caught.limit or (caught.wake_at is not None and now >= caught.wake_at):
                self._release(proc)

    def _release(self, proc: subprocess.Popen[Any]) -> None:
        """Wake a caught worker and note the stall, as ``_wake`` does for the chaos's own."""

        caught = self.caught.pop(proc)
        woke = time.time()
        if proc.poll() is None:
            proc.send_signal(signal.SIGCONT)
        full = woke - caught.stopped > self.options.lease_seconds
        self.spared[proc] = self._now() + _SPARE_SECONDS
        with self.lock:
            self.actions.append(Action("stall", "", caught.stopped, woke, full, pid=proc.pid))

    def _retry(self, run: _Run, *, only: bool) -> None:
        step = self.rng.choice(STEP_NAMES)
        args = [step, "--by", "ops-oncall"]
        if only:
            later = STEP_NAMES[STEP_NAMES.index(step) + 1 :]
            picked = [name for name in later if self.rng.random() < 0.3]
            args += ["--only", *picked]
        if self._operate("retry_only" if only else "retry", run, *args):
            run.answered = ""  # the dropped decision is asked again, and approved this time
            run.reposts = 0
            run.gave_up = False

    def _drop_connections(self) -> None:
        """Terminate some of the store connections this soak's processes hold."""

        import psycopg

        began = time.time()  # noted even when the drop fails partway
        try:
            with _connect(self.store) as conn:
                found = conn.execute(
                    "SELECT pid FROM pg_stat_activity "
                    "WHERE application_name = %s AND pid <> pg_backend_pid()",
                    (self.app_name,),
                ).fetchall()
                for (pid,) in found:
                    if self.rng.random() < 0.5:
                        conn.execute("SELECT pg_terminate_backend(%s)", (pid,))
        except psycopg.Error:
            return
        finally:
            with self.lock:
                self.actions.append(Action("drop_connections", "", began, time.time(), True))
        self._count("drop_connections")

    def _drain(self) -> None:
        """Turn the faults off and drive every run until it has ended or waits by design."""

        self._wake()  # a stopped worker may hold the external file that the next line writes
        self.external.set_calm(True)
        self.draining = True
        for run in self.runs:
            run.start_at = 0.0
            run.reposts = 0
            run.gave_up = False
        began = time.monotonic()
        deadline = began + self.options.drain_timeout
        # At rest only a whole lease after the last delivery, so a dead worker's job is reclaimed.
        cycle = self.options.lease_seconds + 1.0
        rest_since: float | None = None
        while time.monotonic() < deadline:
            self._tend()
            time.sleep(0.5)
            now = time.monotonic()
            if not all(self._at_rest(run) for run in self.runs) or not all(
                future.done() for future in self.pending
            ):
                rest_since = None
                continue
            rest_since = rest_since or now
            if now - max(rest_since, self.acted) >= cycle:
                break
        for future in self.pending:
            future.result()
        self.drained = time.monotonic() - began
        self.options.echo(f"drain: {self.drained:.1f}s of {self.options.drain_timeout:g}s")

    def _at_rest(self, run: _Run) -> bool:
        if run.busy:
            return False
        if run.status in ("done", "cancelled", "denied"):
            return True
        if run.status == "waiting":
            return run.record.leave_waiting and run.wait_name == WAIT_STEP
        return run.status == "failed" and run.gave_up


class LockLog:
    """The transactions seen to hold the write lock of the Postgres store ``url``."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.conn: Any = None
        # (session, start of its transaction) to when it was first and last seen holding.
        self.seen: dict[tuple[int, Any], tuple[float, float]] = {}

    def look(self) -> None:
        try:
            if self.conn is None:
                with Store(self.url, migrate="off", policy=None) as db:
                    self.keys = [key % 2**32 for key in write_lock_args(db.schema or "keel")]
                self.conn = _connect(self.url)
            before = time.time()
            rows = self.conn.execute(
                "SELECT l.pid, a.xact_start FROM pg_locks l JOIN pg_stat_activity a USING (pid) "
                "WHERE l.locktype = 'advisory' AND l.granted AND a.xact_start IS NOT NULL "
                "AND a.datname = current_database() "
                "AND l.classid::bigint = %s AND l.objid::bigint = %s",
                self.keys,
            ).fetchall()
        except Exception:  # not made yet, or the chaos dropped this connection
            self.close()
            return
        for pid, started in rows:
            first, _last = self.seen.get((pid, started), (before, before))
            self.seen[(pid, started)] = (first, before)

    def held(self) -> list[Action]:
        """One ``lock_held`` for each transaction seen twice or more."""

        return [
            Action("lock_held", "", first, last, True, detail=f"session {pid}")
            for (pid, _started), (first, last) in self.seen.items()
            if last > first
        ]

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
        self.conn = None


def _spend_rows(reader: ReadStore, key: str) -> list[tuple[Any, ...]]:
    """Each spend row of ``key`` as what only a write changes (not the lease, which the owner
    renews): id, status and claims."""

    rows = reader.fetchall(
        "SELECT id, status, claims FROM spend WHERE step_key = ? ORDER BY id", (key,)
    )
    return [(row["id"], row["status"], row["claims"]) for row in rows]


def _connect(url: str) -> Any:
    import psycopg

    return psycopg.connect(url, autocommit=True, connect_timeout=5)


def _create_database(admin: str, name: str) -> str:
    """Create the database ``name`` through ``admin`` and return its URL."""

    from psycopg import sql

    with _connect(admin) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    return urlunsplit(urlsplit(admin)._replace(path=f"/{name}"))


def run_soak(options: Options) -> Result:
    """Run one soak and return its verdicts; the store is kept when a check fails."""

    return Soak(options).run()
