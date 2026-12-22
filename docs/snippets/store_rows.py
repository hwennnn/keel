"""What a model step writes to the store, phase by phase, including a crash.

Run it with no arguments. It starts itself once more as a child process
that is killed in the middle of a model call, then resumes that run.
"""

import os
import sqlite3
import subprocess
import sys
import time

from keel import App, Step

STORE = "rows.sqlite"


def show(label: str) -> None:
    db = sqlite3.connect(STORE)
    print(f"== {label}")
    for row in db.execute(
        "SELECT id, step_key, status, cost_usd, claims FROM spend ORDER BY id"
    ):
        print("spend      ", row)
    for row in db.execute(
        "SELECT key, status, result FROM idempotency"
        " WHERE key LIKE '%:draft' ORDER BY key"
    ):
        print("idempotency", row)
    db.close()


# region app
def reply(step) -> str:
    show("1-2 reserve, then call: reply runs while the row is reserved")
    if os.environ.get("KILL_DURING_CALL"):
        os._exit(9)  # the process dies mid-call: no settle, no checkpoint
    return f"Draft: {step.goal}"


app = App(
    name="note",
    goal="Write a note",
    steps=(Step("draft"),),
    spend_cap=0.50,
    tools=(),
    store=STORE,
    model=reply,
    call_cost=0.01,
    lease_seconds=1.0,
)
# endregion

if os.environ.get("KILL_DURING_CALL"):
    app.run("note-2")

# region happy
app.run("note-1")  # reserve, call, settle, checkpoint
show("3-4 checkpoint, then settle")
# endregion

# region crash
env = {**os.environ, "KILL_DURING_CALL": "1"}
child = subprocess.run(
    [sys.executable, __file__], env=env, stdout=subprocess.DEVNULL
)
print("child exit code:", child.returncode)
show("5 crash: the reservation is left behind")
# endregion

# region replay
time.sleep(2)  # let the one-second lease expire
result = app.run("note-2")
show("6 replay: the old row is released, the step runs once more")
print("replayed on a third start:", app.run("note-2").replayed)
# endregion
print("note-2 output:", result.outputs["draft"]["text"])
