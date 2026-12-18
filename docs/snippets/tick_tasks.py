"""A task table for keel runs start and keel runs tick, and the commands run against it.

Imported as ``tick_tasks``, the file only defines ``TASKS``. Run as a script, it runs the
shell commands the page shows, in order, and prints each with its output.
"""

# region tasks
from keel import App, Step, Tool


def send_note(input: dict) -> str:
    return f"sent to {input['to']}"


note = App(
    name="note",
    goal="Send a follow-up note",
    steps=(
        Step("draft"),
        Step("send_ok", approval=True),
        Step("send", tool="send_note", system="notes"),
    ),
    tools=(Tool("send_note", send_note),),
    model=lambda step: f"A note for {step.input['to']}.",
    store="notes.sqlite",
    tool_allow={"notes"},
)

TASKS = {"note": note}
# endregion


def _keel(*args: str) -> None:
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
    print(done.stdout + done.stderr, end="")


def _request(store: str, run_id: str) -> str:
    """The id of the request ``run_id`` waits on, as `keel runs show` prints it."""

    from keel import pending_approvals

    return pending_approvals(store, run_id)[0]["request"]


if __name__ == "__main__":
    app = ("--app", "tick_tasks:TASKS")
    _keel("runs", "start", "note", "note-1", *app, "--input", '{"to": "dana"}')
    _keel("runs", "tick", *app)
    asked = _request("notes.sqlite", "note-1")  # the id `keel runs show` prints
    _keel(
        "runs",
        "approve",
        "note-1",
        "send_ok",
        "--request",
        asked,
        "--by",
        "sam",
        "--store",
        "notes.sqlite",
    )
    _keel("runs", "show", "note-1", "--store", "notes.sqlite")
    _keel("runs", "tick", *app)
    _keel("runs", "tick", *app)
