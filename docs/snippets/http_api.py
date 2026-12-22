"""Send the HTTP pages' requests to a real ``keel serve`` and print each response.

The server runs the ``greet`` task from ``my_tasks.py``. Each ``::part`` is one
response on the HTTP API page or the operator service guide.
"""

import json
import os
import re
import signal
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path


def request(
    base: str, part: str, method: str, path: str, body: dict | None = None
) -> str:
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
    print(f"::part {part}")
    print(f"HTTP {code}")
    print(text)
    print("::end")
    return text


if __name__ == "__main__":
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
        start = {
            "task": "greet",
            "run_id": "greet-1",
            "input": {"goal": "Welcome Dana"},
        }
        request(base, "start", "POST", "/runs", start)
        request(base, "status", "GET", "/runs/greet-1")
        refused = {"step": "answer", "by": "dana", "request": "5f0c2a9e41b7"}
        request(base, "approve-refused", "POST", "/runs/greet-1/approve", refused)
        cancel = {"by": "dana", "note": "wrong person"}
        request(base, "cancel-done", "POST", "/runs/greet-1/cancel", cancel)
        request(base, "pool", "GET", "/pool")
        request(base, "health", "GET", "/health")
        label = {
            "verdict": "miss",
            "by": "dana",
            "step": "answer",
            "note": "too short",
        }
        request(base, "label", "POST", "/runs/greet-1/label", label)
        retry = {"step": "answer", "by": "dana", "note": "new prompt"}
        request(base, "retry", "POST", "/runs/greet-1/retry", retry)
        request(base, "status-queued", "GET", "/runs/greet-1")
        request(base, "start-again", "POST", "/runs", start)
        request(base, "status-again", "GET", "/runs/greet-1")
        request(
            base,
            "start-review",
            "POST",
            "/runs",
            {"task": "review", "run_id": "review-1"},
        )
        waiting = json.loads(
            request(base, "status-waiting", "GET", "/runs/review-1")
        )
        decide = {
            "step": "send_ok",
            "by": "dana",
            "request": waiting["waiting_on"]["request"],
        }
        request(base, "approve", "POST", "/runs/review-1/approve", decide)
    finally:
        server.send_signal(signal.SIGTERM)
        server.wait(timeout=10)
