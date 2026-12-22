"""Narrate a multi-day onboarding run, one phase at a time, in one process.

Each phase calls ``onboard`` again, the way a worker would on each new
start. Between phases the run waits in SQLite and nothing polls:
a person or another system stores a signal, an approval, or a retry,
and the next start continues from there.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from examples.onboarding.systems import FakeHR
from examples.onboarding.workflow import (
    GRANTS,
    HIRE,
    HIRE_ID,
    RUN_ID,
    STEPS,
    TENANT,
    VAULT,
    Config,
    Systems,
    build_tools,
    onboard,
    resolve_credential,
)
from keel import (
    PermissionDenied,
    Step,
    Tool,
    approve,
    label,
    pending_approvals,
    recording,
    render_report,
    replay,
    retry_from,
    run,
    run_report,
    run_status,
    signal,
)


def phase(title: str) -> None:
    print(f"\n== {title}")


def say(line: str) -> None:
    print(f"   {line}")


def show_grants(root: Path) -> None:
    phase("Grants: this run may read HR but not write it")
    hr = FakeHR(root / "grant-check-hr.json", {HIRE_ID: dict(HIRE)})
    try:
        run(
            name="grant-check",
            goal="Try to change the HR record",
            steps=(Step("update_hire", tool="update_hire", system="hr"),),
            tools=(
                Tool("update_hire", lambda: hr.update_hire(HIRE_ID, title="x")),
            ),
            store=str(root / "grant-check.sqlite"),
            model=lambda step: step.goal,
            run_id="grant-check",
            tool_allow=GRANTS,
        )
    except PermissionDenied as refused:
        say(f"refused before it ran: {refused}")
    say(f"HR calls made: {hr.calls()}")


def day_one(store: str, systems: Systems, config: Config) -> None:
    phase("Day 1: read the hire, open the laptop ticket, create the account")
    # the create commits, then the reply is lost
    systems.accounts.lose_next_reply = True
    result = onboard(store, systems, config, hire_id=HIRE_ID)
    hire = recording(store, RUN_ID).outputs["read_hire"]
    say(
        f"read_hire used {TENANT}'s HR token; "
        f"the stored result says {hire['auth']!r}"
    )
    say("create_account committed, then timed out; the retry asked reconcile first")
    say(f"account system calls: {systems.accounts.calls()}")
    say(
        "accounts that exist: "
        f"{[a['id'] for a in systems.accounts.accounts()]} (one, not two)"
    )
    status = run_status(store, RUN_ID).status
    say(f"run {result.status} on {result.waiting_on.step!r}; status {status}")
    say("the process could exit now; nothing polls while the laptop ships")


def laptop_ships(store: str, systems: Systems, config: Config) -> None:
    phase("Day 3: IT marks the laptop shipped")
    signal(store, RUN_ID, "laptop_shipped", {"tracking": "1Z-EXAMPLE-0042"})
    say("signal('laptop_shipped', tracking 1Z-EXAMPLE-0042) stored")
    result = onboard(store, systems, config)
    say(
        f"run {result.status} on {result.waiting_on.step!r}: "
        "admin access needs a person"
    )


def it_approves(store: str, systems: Systems, config: Config) -> None:
    phase("Day 3: the IT lead approves admin access")
    (asked,) = pending_approvals(store, RUN_ID)
    decision = approve(
        store,
        RUN_ID,
        "admin_ok",
        by="it-lead",
        request=asked["request"],
        note="standard engineer access",
    )
    say(
        "approval recorded: "
        f"{decision['decision']} by {decision['by']} at {decision['at']}"
    )
    result = onboard(store, systems, config)
    say(f"run {result.status}: {result.reason}")
    say(
        f"status {run_status(store, RUN_ID).status}; "
        "the model's welcome does not make it done"
    )
    say(
        f"manager message went to {systems.chat.messages()[-1]['to']!r} "
        "(config field 'mgr')"
    )


def ops_retries(store: str, systems: Systems, config: Config) -> None:
    phase("Day 4: ops fixes the config and retries from notify_manager")
    config.manager_field = "manager"
    retry_from(
        store, RUN_ID, "notify_manager", by="ops-oncall", note="fixed manager field"
    )
    say("retry_from('notify_manager', by='ops-oncall') stored")
    result = onboard(store, systems, config)
    say(f"run {result.status}; check passed: {result.outputs['verify']}")
    say(f"status {run_status(store, RUN_ID).status}")
    say(
        f"tickets: {len(systems.tickets.tickets())}, "
        f"accounts: {len(systems.accounts.accounts())}"
    )
    say(f"messages sent to: {[m['to'] for m in systems.chat.messages()]}")


def hr_labels(store: str) -> None:
    phase("HR labels the step that went wrong")
    label(
        store,
        RUN_ID,
        "miss",
        by="hr-lead",
        step="notify_manager",
        note="went to nobody first",
    )
    say("notify_manager labelled miss by hr-lead")


def replay_fix(store: str, root: Path, live_root: Path) -> None:
    phase("Replay: run the notify and check steps again on what this run saw")
    for name, field in (("old config", "mgr"), ("fixed config", "manager")):
        scratch = root / f"replay-{field}"
        scratch.mkdir()
        # a scratch copy, chat starts empty
        for system in ("hr", "tickets", "accounts"):
            shutil.copy(live_root / f"{system}.json", scratch / f"{system}.json")
        systems = Systems.at(scratch)
        again = replay(
            store,
            RUN_ID,
            name="onboard",
            goal="Onboard a new hire at Example Co",
            steps=STEPS,
            tools=build_tools(systems, Config(manager_field=field)),
            into=str(scratch / "replay.sqlite"),
            live=("notify_manager", "verify"),
            tool_allow=GRANTS,
            tenant_id=TENANT,
            credentials=resolve_credential,
        )
        say(
            f"{name}: {again.status}"
            + (f": {again.reason}" if again.reason else "")
        )


def show_report(store: str) -> str:
    phase("Run report (render_report(run_report(store, run_id)))")
    page = render_report(run_report(store, RUN_ID))
    print()
    print(page)
    return page


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m examples.onboarding", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--dir", help="keep the store and fake systems here (default: temp)"
    )
    args = parser.parse_args(argv)
    if args.dir:
        root = Path(args.dir)
        if root.exists() and any(root.iterdir()):
            parser.error(
                f"--dir {root} must be new or empty; the demo starts a fresh run"
            )
        root.mkdir(parents=True, exist_ok=True)
        return _demo(root)
    with tempfile.TemporaryDirectory(prefix="onboarding-") as tmp:
        return _demo(Path(tmp))


def _demo(root: Path) -> int:
    store = str(root / "onboarding.sqlite")
    live_root = root / "systems"
    systems = Systems.at(live_root, hires={HIRE_ID: dict(HIRE)})
    config = Config()
    print(f"Onboarding {HIRE['name']} at Example Co (tenant {TENANT})")
    print(f"store: {store}")

    show_grants(root)
    day_one(store, systems, config)
    laptop_ships(store, systems, config)
    it_approves(store, systems, config)
    ops_retries(store, systems, config)
    hr_labels(store)
    replay_fix(store, root, live_root)
    show_report(store)

    files = [Path(store), Path(store + "-wal")]
    raw = b"".join(path.read_bytes() for path in files if path.exists())
    token_stored = any(token.encode() in raw for token in VAULT.values())
    print(f"HR token found in the store file: {'yes' if token_stored else 'no'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
