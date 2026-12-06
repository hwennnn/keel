"""Priced runs that more than one test file builds, and the entry points spawned children import.

A spawned process imports its target by module name, so the targets live here rather than in a
test file.
"""

import sqlite3
import time
from pathlib import Path

import pytest

from keel.api import Step
from keel.errors import BudgetExceeded, Fenced, LeaseHeld
from keel.runtime.run import App, RunConfig, Task

_REFUSED = (BudgetExceeded, LeaseHeld)


def _priced(
    path,
    *,
    spend_cap,
    call_cost,
    account_cap=None,
    lease_seconds=30,
    calls=None,
    reply=None,
    steps=None,
    parent_run_id=None,
    llm=None,
):
    """A one-step ``write`` run that bills ``call_cost`` per call and counts calls in ``calls``."""

    def count(step) -> str:
        if calls is not None:
            calls["n"] += 1
        return step.goal

    return RunConfig(
        task=Task("write", "Email Dana", steps or (Step("write"),), spend_cap=spend_cap),
        tools=(),
        store=path,
        reply=reply or count,
        call_cost=call_cost,
        account_cap=account_cap,
        lease_seconds=lease_seconds,
        parent_run_id=parent_run_id,
        llm=llm,
    )


def _expire_lease(store: str) -> None:
    """Make every spend row's lease look long run out."""

    if store.startswith("postgres"):
        psycopg = pytest.importorskip("psycopg")
        conn = psycopg.connect(store, autocommit=True)
        try:
            conn.execute("SET search_path TO keel")
            conn.execute("UPDATE spend SET lease_expires_at = '0'")
        finally:
            conn.close()
        return
    conn = sqlite3.connect(store)
    conn.execute("UPDATE spend SET lease_expires_at = '0'")
    conn.commit()
    conn.close()


def _fence_owner(store: str, started: str, outcome: str) -> None:
    """Run ``run-a``, pausing inside the reply until ``<started>.go`` exists; write the outcome."""

    def reply(step) -> str:
        Path(started).write_text("1")
        go = Path(started + ".go")
        deadline = time.time() + 10
        while not go.exists() and time.time() < deadline:
            time.sleep(0.02)
        return step.goal

    app = _priced(store, spend_cap=0.50, call_cost=0.30, lease_seconds=30, reply=reply)
    try:
        app.run("run-a")
        Path(outcome).write_text("ok")
    except Fenced:
        Path(outcome).write_text("fenced")
    except Exception as exc:
        Path(outcome).write_text(type(exc).__name__)


def _process_spend(
    path: str,
    calls_path: str,
    blocked_path: str,
    result_path: str,
    lease: float = 30,
    pause: float = 0,
    skew: float = 0,
) -> None:
    """Run ``run-a`` in a child, its clock ``skew`` seconds ahead, and write the outcome."""

    if skew:
        import datetime as dt

        import keel.runtime.steps as steps_mod
        import keel.spend.ledger as ledger_mod

        real = dt.datetime

        class Skewed(real):
            @classmethod
            def now(cls, tz=None):
                return real.now(tz) + dt.timedelta(seconds=skew)

        steps_mod.datetime = Skewed
        ledger_mod.datetime = Skewed

    def reply(step) -> str:
        if pause:
            time.sleep(pause)
        else:
            deadline = time.time() + 3
            while time.time() < deadline and not Path(blocked_path).exists():
                time.sleep(0.05)
        with Path(calls_path).open("a") as handle:
            handle.write("1\n")
        return step.goal

    app = App(
        name="write",
        goal="Email Dana",
        steps=(Step("write"),),
        spend_cap=0.50,
        tools=(),
        store=path,
        model=reply,
        call_cost=0.30,
        lease_seconds=lease,
    )
    try:
        app.run("run-a")
        Path(result_path).write_text("ok")
    except _REFUSED:
        Path(blocked_path).write_text("1")
        Path(result_path).write_text("cap")
