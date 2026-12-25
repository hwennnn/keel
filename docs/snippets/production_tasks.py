"""The email agent as a task table, and commands that start, approve and wake a run.

Imported as ``production_tasks``, the file only defines ``TASKS``. Run as a script,
it runs the shell commands the page shows, in order, and prints each with its
output.
"""

# region tasks
from examples import email_agent


def follow_up(call):  # keel serve, keel runs start and keel runs tick call this
    return email_agent.follow_up(  # the email agent's run() call
        call.input["contact"],  # stored with the run; a later start may omit it
        call.store,  # the --store every worker shares
        run_id=call.run_id,
        lease_seconds=call.lease_seconds,
    )


TASKS = {"follow_up": follow_up}
# endregion


def _keel(*args: str, show: bool = True) -> None:
    import os
    import shlex
    import subprocess
    import sys
    from pathlib import Path

    here = str(Path(__file__).resolve().parent)
    path = os.pathsep.join(filter(None, (here, os.environ.get("PYTHONPATH"))))
    done = subprocess.run(
        [sys.executable, "-m", "keel", *args],
        env={**os.environ, "PYTHONPATH": path, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
    )
    print("$ keel " + shlex.join(args))
    if show:
        print(done.stdout + done.stderr, end="")


if __name__ == "__main__":
    from keel import pending_approvals

    app = ("--app", "production_tasks:TASKS", "--store", "agent.sqlite")
    print("::part tick")
    # the table list changes by release
    _keel("migrate", "--store", "agent.sqlite", show=False)
    _keel(
        "runs",
        "start",
        "follow_up",
        "email-ana",
        *app,
        "--input",
        '{"contact": "ana"}',
    )
    # the id the start printed
    asked = pending_approvals("agent.sqlite", "email-ana")[0]["request"]
    _keel(
        "runs",
        "approve",
        "email-ana",
        "review",
        "--request",
        asked,
        "--by",
        "sam",
        "--store",
        "agent.sqlite",
    )
    _keel("runs", "tick", *app)
    print("::part health")
    _keel("runs", "health", "--store", "agent.sqlite")
    print("::end")
