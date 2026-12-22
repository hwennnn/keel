"""A task table for keel serve --app, and a run of the real server against it.

Imported as ``my_tasks``, the file only defines ``TASKS``. Run as a script, it
starts ``keel serve --app my_tasks:TASKS`` on a free port, sends three requests, and
prints each response.
"""

# region tasks
from keel import Step, run


def greet(call):
    return run(
        name="greet",
        goal=call.input.get("goal", "Say hello"),
        steps=(Step("answer"),),
        store=call.store,
        model=lambda step: f"Hello: {step.goal}",
        run_id=call.run_id,
        input=call.input,
        spend_cap=call.spend_cap,
        account_cap=call.account_cap,
        schema=call.schema,
        call_cost=0.01,
        lease_seconds=call.lease_seconds,
    )


TASKS = {"greet": greet}
# endregion


# waits for a person: the HTTP page reads its request and approves it
def review(call):
    return run(
        name="review",
        goal="Send the welcome note",
        steps=(Step("send_ok", approval=True),),
        store=call.store,
        run_id=call.run_id,
        spend_cap=call.spend_cap,
        schema=call.schema,
        lease_seconds=call.lease_seconds,
    )


TASKS["review"] = review


def _request(base: str, method: str, path: str, body: dict | None = None) -> None:
    import json
    import urllib.error
    import urllib.request

    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        base + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as resp:
            code, text = resp.status, resp.read().decode()
    except urllib.error.HTTPError as err:
        code, text = err.code, err.read().decode()
    print(f"{method} {path} -> {code}")
    print(text)


if __name__ == "__main__":
    import os
    import re
    import signal
    import subprocess
    import sys
    from pathlib import Path

    store = str(Path("serve.sqlite").resolve())
    server = subprocess.Popen(
        [sys.executable, "-m", "keel", "serve", "--store", store, "--port", "0"]
        + ["--app", "my_tasks:TASKS"],
        cwd=Path(__file__).resolve().parent,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        banner = server.stdout.readline()
        base = re.search(r"http://\S+?/", banner).group(0).rstrip("/")
        _request(base, "POST", "/runs", {"task": "greet", "run_id": "g-1"})
        _request(base, "POST", "/runs", {"task": "greet", "run_id": "g-1"})
        _request(base, "GET", "/runs/g-1")
    finally:
        server.send_signal(signal.SIGTERM)
        server.wait(timeout=10)
