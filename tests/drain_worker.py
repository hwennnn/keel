"""A worker process for the drain tests: ``drain_worker.py STORE RUN_ID EFFECTS MODE [READY]``.

``call`` waits inside the first call until SIGTERM starts a drain, ``second`` waits there for a
second signal, and ``resume`` runs what is left. It does not open a network socket.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from keel import App, Step
from keel.runtime.drain import draining, install_term_stop


def main(store: str, run_id: str, effects: str, mode: str, ready: str = "") -> int:
    path = Path(effects)
    if mode != "resume":
        install_term_stop()

    def reply(step) -> str:
        done = path.read_text().split() if path.is_file() else []
        name = ("one", "two")[len(done)]
        if mode != "resume" and name == "one":
            Path(ready).write_text("in call\n")
            arrived = draining if mode == "call" else (lambda: False)
            deadline = time.monotonic() + 1.0
            while not arrived():
                if time.monotonic() > deadline:
                    print(f"no signal ended the call ({mode})", file=sys.stderr)
                    raise SystemExit(1)
                time.sleep(0.02)
        with path.open("a") as handle:
            handle.write(name + "\n")
        return name

    App(
        name="drain",
        goal="note",
        steps=(Step("one"), Step("two")),
        spend_cap=1.0,
        tools=(),
        store=store,
        model=reply,
        call_cost=0.25,
        lease_seconds=30.0,
    ).run(run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
