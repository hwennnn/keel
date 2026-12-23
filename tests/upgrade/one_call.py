"""One paid call of a run, by the interpreter of either version, stopped where a test asks.

``python one_call.py KIND MODE STORE DIR``. ``KIND`` is ``tool``, ``turn`` or ``step``. ``MODE``
is ``plain``; ``unsettled``, which ends the process where it would settle the stored outcome; or
the worker's name, which waits inside the call: it writes ``DIR/in-NAME`` and goes on once
``DIR/go-NAME`` is there. Each call adds a line to ``DIR/calls``. It prints one JSON object.
"""

import json
import os
import signal
import sys
import time
from pathlib import Path

from keel import (
    App,
    FakeMessages,
    KeelError,
    Policy,
    ScriptedTurn,
    Step,
    durable_tool,
    wrap_messages,
)
from keel.runtime.control import record_cap
from keel.spend.ledger import SpendLedger
from keel.store.db import Store

COST = 0.01
RUN = "one"


def main(kind: str, mode: str, store: str, folder: Path) -> object:
    def called() -> str:
        with open(folder / "calls", "a", encoding="utf-8") as calls:
            calls.write(f"{mode}\n")
        if mode not in ("plain", "unsettled"):
            (folder / f"in-{mode}").touch()
            until = time.monotonic() + 60
            while not (folder / f"go-{mode}").exists():
                assert time.monotonic() < until
                time.sleep(0.02)
        return f"by {mode}"

    # The first to open the store gives it its catalog.
    Store(store, policy=None).close()
    if mode == "unsettled":
        SpendLedger.settle = lambda *_args, **_kwargs: os.kill(os.getpid(), signal.SIGKILL)
    if kind == "tool":
        record_cap(store, RUN, 1.0)
        return durable_tool(called, store=store, run_id=RUN, name="send", cost=COST)()
    if kind == "step":
        policy = Policy(spend_cap=1.0)
        steps = [Step("draft")]
        app = App(name="one", goal="g", store=store, model=lambda step: called(), steps=steps,
                  tools=(), call_cost=COST, policy=policy)  # fmt: skip
        return app.run(RUN).outputs["draft"]["text"]

    class Client(FakeMessages):
        def create(self, **request):
            called()
            return super().create(**request)

    client = Client([ScriptedTurn(content=f"by {mode}")])
    # Not a with block, so that leaving it says nothing about the run.
    guarded = wrap_messages(client, store=store, run_id=RUN, spend_cap=0.05)
    asked = [{"role": "user", "content": "hi"}]
    try:
        reply = guarded.messages.create(model="claude-haiku-4-5", max_tokens=64, messages=asked)
        return reply.content[0].text
    finally:
        guarded.close()


if __name__ == "__main__":
    kind, mode, store, folder = sys.argv[1:]
    try:
        print(json.dumps({"said": main(kind, mode, store, Path(folder))}))
    except KeelError as err:
        print(json.dumps({"raised": type(err).__name__}))
