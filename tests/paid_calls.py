"""One paid or finished call in each of the ways Keel makes one, and what must hold after it.

``CASES`` names them. A test gives ``Call`` something to do to the store in the middle of the
call (``arm``), then reads what is wrong with it (``first_faults``, ``later_faults``).
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from contextlib import closing
from typing import Any

from tests import byo_messages, byo_openai

from keel import Retry, Step, Tool, durable_tool, run, wrap, wrap_messages, wrap_openai
from keel.llm.types import Completion, CompletionRequest, Message
from keel.spend.ledger import SpendLedger


class Call:
    """One scenario: ``start`` makes the call, and ``arm`` runs inside the paid part of it."""

    def __init__(self, store: str, arm: Callable[[], None], lease: float = 30.0) -> None:
        self.store, self.arm, self.lease = store, arm, lease
        self.run_id = f"cut-{uuid.uuid4().hex[:10]}"
        self.calls = 0

    def paid(self) -> None:
        self.calls += 1
        if self.calls == 1:
            self.arm()

    def found(self) -> dict[str, str] | None:
        """What a tool's ``reconcile`` finds: nothing until the call was made."""

        return {"sent": "ana"} if self.calls else None


def _where(call: Call) -> dict[str, Any]:
    return {"store": call.store, "run_id": call.run_id, "lease_seconds": call.lease}


def sync_tool(call: Call, **options: Any) -> Any:
    def send(to: str) -> dict[str, str]:
        call.paid()
        return {"sent": to}

    return durable_tool(
        send, store=call.store, run_id=call.run_id, lease_seconds=call.lease, **options
    )("ana")


def async_tool(call: Call, **options: Any) -> Any:
    async def send(to: str) -> dict[str, str]:
        call.paid()
        return {"sent": to}

    tool = durable_tool(
        send, store=call.store, run_id=call.run_id, lease_seconds=call.lease, **options
    )
    return asyncio.run(tool("ana"))


PRICED = {"cost": 0.01, "spend_cap": 1.0}
RETRY = {"retry": Retry(max_attempts=3)}


def _run_tool(call: Call) -> Any:
    def send(to: str) -> dict[str, str]:
        call.paid()
        return {"sent": to}

    step = Step("send", tool="send", args={"to": "ana"}, system="mail", access="write")
    return _run(call, step, tools=(Tool("send", send),), tool_allow=frozenset({"mail"}))


def _run_model(call: Call) -> Any:
    return _run(call, Step("note"))


def _run(call: Call, step: Step, **options: Any) -> Any:
    def model(inp: Any) -> str:
        if step.tool is None:
            call.paid()
        return "noted"

    made = run(
        name="mail",
        goal="Send it",
        steps=(step,),
        model=model,
        spend_cap=1.0,
        store=call.store,
        run_id=call.run_id,
        lease_seconds=call.lease,
        **options,
    )
    return made.status


def _paying(create: Any, call: Call) -> Any:
    def paid(**kwargs: Any) -> Any:
        call.paid()
        return create(**kwargs)

    return paid


_ASKED = [{"role": "user", "content": "hi"}]


def _messages(call: Call) -> Any:
    client = byo_messages.FakeMessages(byo_messages._script()[1:])
    client.create = _paying(client.create, call)
    options = {**_where(call), "spend_cap": 5.0}
    with closing(wrap_messages(client, **options)) as wrapped:
        said = wrapped.messages.create(model=byo_messages.MODEL, max_tokens=256, messages=_ASKED)
    return byo_messages._text(said)


def _openai(call: Call) -> Any:
    client = byo_openai.FakeOpenAI()
    script = client.chat.completions
    script.create = _paying(script.create, call)
    options = {**_where(call), "spend_cap": 5.0}
    with closing(wrap_openai(client, **options)) as wrapped:
        said = wrapped.chat.completions.create(model=byo_openai.MODEL, messages=_ASKED)
    return said.choices[0].finish_reason


class _Client:
    provider, model = "openai", "gpt-5-mini"

    def __init__(self, call: Call) -> None:
        self._call = call

    async def complete(self, request: CompletionRequest) -> Completion:
        self._call.paid()
        return Completion(content="hello", input_tokens=10, output_tokens=20)


def _wrap(call: Call) -> Any:
    model = wrap(
        _Client(call), store=call.store, run_id=call.run_id, lease_seconds=call.lease, spend_cap=5.0
    )
    try:
        request = CompletionRequest(messages=[Message(role="user", content="hi")], step="0")
        return asyncio.run(model.complete(request)).content
    finally:
        model.close()


SENT = {"sent": "ana"}
# What makes the call, what it returns, and how many settled rows it is charged on.
CASES: dict[str, tuple[Callable[[Call], Any], Any, int]] = {
    "tool": (sync_tool, SENT, 0),
    "priced tool": (lambda call: sync_tool(call, **PRICED), SENT, 1),
    "retried tool": (lambda call: sync_tool(call, **PRICED, **RETRY), SENT, 1),
    "async tool": (lambda call: async_tool(call, **PRICED), SENT, 1),
    "async retried tool": (lambda call: async_tool(call, **PRICED, **RETRY), SENT, 1),
    "reconciled tool": (
        lambda call: sync_tool(call, **PRICED, reconcile=lambda to: call.found()),
        SENT,
        1,
    ),
    "run tool step": (_run_tool, "done", 0),
    "run model step": (_run_model, "done", 1),
    "wrap_messages": (_messages, byo_messages.EXAMPLE_ANSWER, 1),
    "wrap_openai": (_openai, "tool_calls", 1),
    "wrap": (_wrap, "hello", 1),
}


def first_faults(call: Call, start: Callable[[Call], Any], answer: Any, charges: int) -> list[str]:
    """What is wrong with ``call`` after a cut, as text; empty when nothing is."""

    wrong = []
    try:
        said = start(call)
        if said != answer:
            wrong.append(f"returned {said!r}")
    except Exception as exc:
        wrong.append(f"raised {type(exc).__name__}: {' '.join(str(exc).split())[:120]}")
    return wrong


def later_faults(call: Call, start: Callable[[Call], Any], answer: Any, charges: int) -> list[str]:
    """What a second start finds: the stored result, one call, and its charge."""

    wrong = []
    try:
        said = start(call)
        if said != answer:
            wrong.append(f"replayed {said!r}")
    except Exception as exc:
        wrong.append(f"replay raised {type(exc).__name__}: {' '.join(str(exc).split())[:120]}")
    if call.calls != 1:
        wrong.append(f"called {call.calls} times")
    with SpendLedger(call.store) as ledger:
        rows = [row for row in ledger.rows(call.run_id) if row.status != "released"]
    if [row.status for row in rows] != ["settled"] * charges:
        wrong.append(f"rows {[(row.step_key, row.status) for row in rows]}")
    return wrong
