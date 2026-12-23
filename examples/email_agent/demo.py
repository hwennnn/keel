"""Fill a store with email runs in every state, for the dashboard to show.

    python -m examples.email_agent.demo --store demo.sqlite

Most runs are the email agent as the tool loop of ``examples/email_loop.py``: the
same loop, under ``wrap_messages``, with its tools as ``durable_tool`` calls. Here
they read and write the mock systems, and a fake clock that covers the last 30 hours
gives each call a believable duration. The store holds what a busy day and a half
would leave: done runs, a run that died after the send and was started again, runs
waiting on a review (one paused by an operator), a run killed mid-search, runs a
spend cap or a loop limit stopped, a send the mail server failed, a send the allow
list refused, a cancelled run, and an email reviewed and sent half an hour ago.

Two runs are the same agent as a step list (``examples/email_agent/agent.py``), for
what only a step list does: a denied review that stopped the run, and a review
waiting since five hours ago. ``keel runs tick`` last read the store a few minutes
before the end, so the dashboard shows when it ran. Three tenants share the store:
north, south and trial.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from examples import email_loop
from examples.email_agent.agent import POLICY, TASKS, model
from examples.email_agent.agent import follow_up as step_list
from examples.email_agent.systems import (
    CONTACTS,
    THREADS,
    MailDown,
    Systems,
    email_of,
)
from keel import (
    BudgetExceeded,
    FakeMessages,
    LoopLimit,
    PermissionDenied,
    RunSuspended,
    ScriptedTurn,
    StepInput,
    ToolCall,
    approve,
    cancel_run,
    current_step_key,
    deny,
    durable_tool,
    pause_run,
    pending_approvals,
    run_status,
    tick,
    wrap_messages,
)
from keel.testing import FakeClock, fake_clock

# How long each mock call takes on the fake clock, in ms: (shortest, longest).
_LATENCY = {
    "crm.contact": (80, 220),
    "inbox.threads": (150, 420),
    "search.news": (400, 1300),
    "crm.note": (90, 260),
    "mail.send": (300, 900),
    "mail.find": (120, 300),
    "model": (1400, 4200),
}

# The lease a killed process leaves behind, in seconds.
_CRASH_LEASE = 30.0
_REVIEWER = {"north": "sam", "south": "lee"}


class _Seeder:
    """One seeding pass: a store, its mock systems and the clock they share."""

    def __init__(self, store: Path, clock: FakeClock, now: datetime) -> None:
        self.store = str(store)
        self.clock = clock
        self.now = now
        self.rolls = random.Random(7)
        self.systems = Systems.beside(store, on_call=self.served)
        # (run id, tenant), in the order they started
        self.runs: list[tuple[str, str]] = []

    def served(self, name: str) -> None:
        kind = name.split(":", 1)[0]
        low, high = _LATENCY.get(kind, (50, 150))
        self.clock.advance(self.rolls.randint(low, high) / 1000)

    def at(self, hours_ago: float) -> None:
        """Move the clock to ``hours_ago`` before the end of the story."""

        self.clock.move_to(self.now - timedelta(hours=hours_ago))

    def note(self, contact: str, tenant: str) -> str:
        run_id = f"email-{contact}"
        if (run_id, tenant) not in self.runs:
            self.runs.append((run_id, tenant))
        return run_id

    # The tool loop.

    def loop(
        self,
        contact: str,
        tenant: str,
        turns: list[ScriptedTurn] | None = None,
        **more: Any,
    ) -> str:
        """Start, or start again, ``contact``'s email as email_loop.py's loop."""

        run_id = self.note(contact, tenant)
        client = _Paced(self, turns or _turns(contact))
        with _loop_tools(_tools(self.systems)):
            with wrap_messages(
                client,
                store=self.store,
                run_id=run_id,
                tenant_id=tenant,
                spend_cap=0.05,
                policy=POLICY,
                max_turns=email_loop.MAX_TURNS,
                **more,
            ) as guarded:
                return email_loop.agent_loop(guarded, contact)

    def waits(self, contact: str, tenant: str) -> None:
        try:
            self.loop(contact, tenant)
        except RunSuspended:
            return
        raise RuntimeError(f"{contact}'s email did not wait for its review")

    def decide(self, verb, contact: str, by: str, note: str | None = None) -> None:
        """Approve or deny the request the contact's run waits on, by its id."""

        run_id = f"email-{contact}"
        (asked,) = pending_approvals(self.store, run_id)
        verb(
            self.store, run_id, "review", by=by, request=asked["request"], note=note
        )

    def reviewed(self, contact: str, tenant: str) -> str:
        """One first contact, start to sent: it waits, is approved, and sends."""

        self.waits(contact, tenant)
        self.clock.advance(minutes=self.rolls.randint(6, 55))
        self.decide(approve, contact, _REVIEWER[tenant], "Looks good")
        return self.loop(contact, tenant)

    # The step list.

    def steps(self, contact: str) -> object:
        self.note(contact, CONTACTS[contact]["tenant"])
        return step_list(
            contact, self.store, systems=self.systems, model=self.model
        )

    def model(self, step: StepInput) -> str:
        self.served("model")
        return model(step)


class _Paced(FakeMessages):
    """The scripted model; each call takes a model call's time on the fake clock.

    The time passes inside the provider call, between Keel's check and its charge,
    so the dashboard shows how long each turn took. A turn read back from the store
    costs no time."""

    def __init__(self, seeder: _Seeder, turns: list[ScriptedTurn]) -> None:
        super().__init__(turns, model=email_loop.MODEL)
        self.seeder = seeder

    def create(self, **kwargs: Any) -> Any:
        self.seeder.served("model")
        return super().create(**kwargs)


def _tools(systems: Systems) -> dict[str, Any]:
    """email_loop.py's four tools and checks, reading and writing mock systems."""

    def read_contact(contact: str) -> dict:
        return systems.contact(contact)

    def past_threads(contact: str) -> list[str]:
        return systems.threads(contact)

    def company_news(company: str) -> str:
        return systems.news(company)

    def send(to: str, subject: str, body: str) -> dict:
        return systems.send(to, subject, body, reference=current_step_key())

    def find_sent(to: str, subject: str, body: str) -> dict | None:
        return systems.find_sent(current_step_key())

    def first_contact(to: str, subject: str, body: str) -> bool:
        return not THREADS.get(to.split("@")[0])

    return {
        "read_contact": durable_tool(read_contact, system="crm", access="read"),
        "past_threads": durable_tool(past_threads, system="inbox", access="read"),
        "company_news": durable_tool(
            company_news, system="search", access="read", cost=0.01
        ),
        "send": durable_tool(
            send,
            system="mail",
            reconcile=find_sent,
            approval="review",
            approval_when=first_contact,
        ),
    }


@contextmanager
def _loop_tools(tools: dict[str, Any]) -> Iterator[None]:
    """Run email_loop.agent_loop, unchanged, with these tools in its table."""

    saved = email_loop.TOOLS
    email_loop.TOOLS = tools
    try:
        yield
    finally:
        email_loop.TOOLS = saved


def _turns(contact: str) -> list[ScriptedTurn]:
    """Gather, send, then say it is done: email_loop.scripted's turns."""

    name, company = CONTACTS[contact]["name"], CONTACTS[contact]["company"]
    threads = THREADS.get(contact)
    opener = (
        f"following up on {threads[-1]}."
        if threads
        else "I saw your company's news."
    )
    email = {
        "to": email_of(contact),
        "subject": f"A quick note for {name}",
        "body": f"Hi {name}, {opener} Happy to help if it is useful.",
    }
    return [
        ScriptedTurn(
            tool_calls=(
                ToolCall("t1", "read_contact", json.dumps({"contact": contact})),
                ToolCall("t2", "past_threads", json.dumps({"contact": contact})),
                ToolCall("t3", "company_news", json.dumps({"company": company})),
            )
        ),
        ScriptedTurn(tool_calls=(ToolCall("t4", "send", json.dumps(email)),)),
        ScriptedTurn(content=f"Sent a follow-up to {name}."),
    ]


def _again(call: ToolCall, times: int) -> list[ScriptedTurn]:
    """A model that asks for the same call ``times`` times, like a stuck agent."""

    return [ScriptedTurn(tool_calls=(call,))] * times


def seed(
    store: str | Path, *, now: datetime | None = None
) -> list[tuple[str, str, str]]:
    """Fill ``store``, which must not exist. Returns ``(run id, tenant, status)``.

    The story ends at ``now`` (default: the current time), so its last runs happened
    today.
    """

    path = Path(store)
    if path.exists() or Path(str(path) + ".systems").exists():
        raise FileExistsError(
            f"{path} already exists; the seeder starts from an empty store"
        )
    end = now or datetime.now(UTC)
    with fake_clock(end - timedelta(hours=30)) as clock:
        seeder = _Seeder(path, clock, end)
        _story(seeder)
        clock.move_to(end)
    found = []
    for run_id, tenant in seeder.runs:
        status = run_status(str(path), run_id)
        word = str(status.status)
        found.append(
            (run_id, tenant, f"{word} (paused)" if status.paused else word)
        )
    return found


def _story(s: _Seeder) -> None:
    # Tenant north's cap is $0.07. Each email's news search costs $0.01 and a step
    # list's draft $0.02, so by the evening north has $0.06 on record. South's cap
    # counts per day.
    s.at(30)
    s.reviewed("fay", "north")

    # Approved, then the process dies right after the mail server took the email.
    # The next start replays the turns and the approval, and reconcile finds the
    # email: sent once.
    s.at(28)
    s.waits("ana", "north")
    s.clock.advance(minutes=25)
    s.decide(approve, "ana", "sam", "Good to go")
    _crash(s, "after-send", "ana", "north")
    s.clock.advance(_CRASH_LEASE + 90)
    s.loop("ana", "north")

    # We have written to ben before, so the send needs no review.
    s.at(22)
    s.loop("ben", "north")

    # A step list: the review is denied, and the run stops before the send.
    s.at(20)
    s.steps("cy")
    s.clock.advance(minutes=35)
    s.decide(deny, "cy", "sam", "wrong tone")
    s.steps("cy")

    s.at(17)
    s.loop("oto", "north")

    # The process is killed during the news search, and nobody starts the run again.
    s.at(14)
    _crash(s, "search", "hal", "south")

    # The model keeps asking for the same news. The fifth search is over the cap.
    s.at(13)
    news = ToolCall("t1", "company_news", json.dumps({"company": "quietpine"}))
    try:
        s.loop("gus", "south", _again(news, 20))
    except BudgetExceeded:
        pass

    # The model kept reading the same contact, and the loop limit stopped it.
    s.at(10)
    same = ToolCall("t1", "read_contact", json.dumps({"contact": "quin"}))
    try:
        s.loop("quin", "south", _again(same, 10), max_repeats=3)
    except LoopLimit:
        pass

    # Approved, but the mail server is down.
    s.at(9)
    s.waits("ida", "south")
    s.clock.advance(minutes=18)
    s.decide(approve, "ida", "lee")
    s.systems.mail_down = True
    try:
        s.loop("ida", "south")
    except MailDown:
        pass
    s.systems.mail_down = False

    # Tenant north has $0.06 of its $0.07 on record, so ed's search does not fit.
    s.at(7)
    try:
        s.loop("ed", "north")
    except BudgetExceeded:
        pass

    # Tenant trial may read but not send, so the send is refused.
    s.at(6)
    try:
        s.loop("di", "trial")
    except PermissionDenied:
        pass

    # A step list waiting on a person since five hours ago.
    s.at(5)
    s.steps("jon")

    s.at(0.8)
    s.steps("jon")

    # Waiting for its review, and paused by an operator.
    s.at(0.7)
    s.waits("kit", "south")
    s.clock.advance(minutes=4)
    pause_run(
        s.store,
        "email-kit",
        by="ops-oncall",
        note="Hold outreach during a contract review",
    )

    # Cancelled by an operator while it waited for the review.
    s.at(0.6)
    s.waits("lou", "south")
    s.clock.advance(minutes=9)
    cancel_run(
        s.store, "email-lou", by="ops-oncall", note="The contact unsubscribed"
    )

    # Reviewed within minutes, and sent.
    s.at(0.55)
    s.waits("nia", "south")
    s.clock.advance(minutes=6)
    s.decide(approve, "nia", "lee", "Looks good")
    s.loop("nia", "south")

    # Drafted a few minutes ago and waiting for its review.
    s.at(0.2)
    s.waits("mia", "south")

    # The cron job that runs keel runs tick last read the store a few minutes ago.
    s.at(0.05)
    tick(TASKS, s.store)


def _crash(s: _Seeder, where: str, contact: str, tenant: str) -> None:
    """Go on with ``contact``'s email in a child process that dies ``where``."""

    s.note(contact, tenant)
    spec = f"{where},{contact},{tenant},{s.clock.now().isoformat()}"
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.email_agent.demo",
            "--store",
            s.store,
            "--crash-child",
            spec,
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=False,
    )
    expected = 1 if where == "after-send" else -signal.SIGKILL
    if done.returncode != expected:
        raise RuntimeError(
            f"the crash child ended with {done.returncode}, not {expected}"
        )


def _crash_child(store: str, spec: str) -> int:
    where, contact, tenant, at = spec.split(",")
    moment = datetime.fromisoformat(at)
    with fake_clock(moment) as clock:
        seeder = _Seeder(Path(store), clock, moment)
        if where == "after-send":
            # the mail server takes it, then we die
            seeder.systems.crash_after_send = True
        else:

            def killed(name: str) -> None:
                if name.startswith("search.news"):
                    os.kill(os.getpid(), signal.SIGKILL)

            seeder.systems.on_call = killed
        try:
            seeder.loop(contact, tenant, lease_seconds=_CRASH_LEASE)
        except RunSuspended:
            pass
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m examples.email_agent.demo",
        description=__doc__.splitlines()[0],
    )
    parser.add_argument("--store", required=True, help="a new SQLite file to fill")
    parser.add_argument("--crash-child", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    # Absolute, because the crash child runs with another working directory.
    args.store = str(Path(args.store).resolve())
    Path(args.store).parent.mkdir(parents=True, exist_ok=True)
    if args.crash_child:
        return _crash_child(args.store, args.crash_child)
    try:
        found = seed(args.store)
    except FileExistsError as exists:
        parser.error(str(exists))
    width = max(len(run_id) for run_id, _tenant, _status in found)
    for run_id, tenant, status in found:
        print(f"{run_id:<{width}}  {tenant:<6} {status}")
    print(f"\n{len(found)} runs in {args.store}. To look at them:\n")
    print(
        "  KEEL_POLICY=examples/email_agent/policy.json \\\n"
        f"    keel serve --store {args.store} "
        "--app examples.email_agent:TASKS --port 8765\n"
    )
    print("  then open http://127.0.0.1:8765/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
