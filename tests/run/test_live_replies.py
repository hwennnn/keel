"""A model step that starts again gives a stored reply only to the question it answers."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from keel import FakeLLM, Step, durable_tool, run, run_status
from keel.errors import BudgetExceeded
from keel.llm.factory import live_complete
from keel.llm.types import Completion, CompletionRequest
from keel.runtime.run import RunResult
from keel.store.db import open_store
from keel.store.idempotency import put_completed

COST = 0.01
Layout = tuple[str, str | None]


class Echo(FakeLLM):
    """Answers with the question, so a reply shows which question it is the answer to."""

    def __init__(self, model: str = "fake") -> None:
        super().__init__([], call_cost=COST)
        self.model = model
        self.sent: list[str] = []
        self.held = COST
        self.answer: Callable[[str], str] = lambda question: f"{self.model}: {question}"

    def price(self) -> float:
        return self.held

    async def complete(self, request: CompletionRequest) -> Completion:
        self.sent.append(request.messages[-1].content)
        reply = self.answer(self.sent[-1])
        return Completion(content=reply, priced_usd=COST, price_measured=True)


class Stopped(Exception):
    """The step stops here, after the replies it got were stored."""


def _start(layout: Layout, body: Callable[[], object], *, stops: bool = False) -> RunResult:
    def model(_step: object) -> str:
        body()
        if stops:
            raise Stopped
        return "done"

    return _run(layout, model)


def _run(layout: Layout, model: object, prompt: str = "", cap: float = 1.0) -> RunResult:
    store, schema = layout
    return run(
        name="t",
        goal="g",
        steps=[Step("ask", prompt=prompt)],
        store=store,
        schema=schema,
        run_id="r",
        model=model,  # type: ignore[arg-type]
        spend_cap=cap,
    )


def _charged(layout: Layout) -> float:
    return run_status(layout[0], "r", schema=layout[1]).charged_usd


def _asks(client: Echo, *questions: str) -> Callable[[], None]:
    def body() -> None:
        for question in questions:
            assert live_complete(question, client=client) == f"{client.model}: {question}"

    return body


def test_a_tool_that_replays_does_not_shift_the_replies(layout: Layout, tmp_path: Path) -> None:
    """The tool's call was the step's first. On the next start the tool returns its stored
    result and makes no call, and the question after it still gets its own answer."""

    client = Echo()

    def body() -> None:
        look = durable_tool(
            lambda: live_complete("weather in Oslo?", client=client),
            name="look",
            store=str(tmp_path / "tools.sqlite"),
            run_id="tools",
        )
        assert look() == "fake: weather in Oslo?"
        _asks(client, "refund Bob?", "refund Cem?")()

    with pytest.raises(Stopped):
        _start(layout, body, stops=True)
    assert len(client.sent) == 3
    assert _start(layout, body).status == "done"
    assert len(client.sent) == 3
    assert _charged(layout) == pytest.approx(3 * COST)


def test_threads_that_ask_in_another_order_get_their_own_replies(layout: Layout) -> None:
    client = Echo()
    questions = [f"q{n}" for n in range(6)]

    def ask(asked: list[str]) -> list[str]:
        with ThreadPoolExecutor(max_workers=3) as pool:
            return list(pool.map(lambda each: live_complete(each, client=client), asked))

    with pytest.raises(Stopped):
        _start(layout, lambda: ask(questions), stops=True)
    got: list[str] = []
    assert _start(layout, lambda: got.extend(ask(questions[::-1]))).status == "done"
    assert got == [f"fake: {each}" for each in questions[::-1]]
    assert sorted(client.sent) == questions
    assert _charged(layout) == pytest.approx(6 * COST)


def test_a_question_that_changed_is_asked_and_charged(layout: Layout) -> None:
    """A prompt with the time in it, say. The run goes on, and a third start that asks what an
    earlier one did gets that answer."""

    client = Echo()
    with pytest.raises(Stopped):
        _start(layout, _asks(client, "at nine", "and then?"), stops=True)
    with pytest.raises(Stopped):
        _start(layout, _asks(client, "at ten", "and then?"), stops=True)
    assert client.sent == ["at nine", "and then?", "at ten"]
    assert _start(layout, _asks(client, "at ten", "at nine", "and then?")).status == "done"
    assert client.sent == ["at nine", "and then?", "at ten"]
    assert _charged(layout) == pytest.approx(3 * COST)


def test_a_question_asked_twice_gets_its_replies_in_the_order_they_were_stored(
    layout: Layout,
) -> None:
    client = Echo()
    client.answer = lambda question: f"{question} {len(client.sent)}"
    got: list[str] = []

    def ask(*questions: str) -> None:
        got[:] = [live_complete(each, client=client) for each in questions]

    with pytest.raises(Stopped):
        _start(layout, lambda: ask("name?", "age?", "name?"), stops=True)
    assert got == ["name? 1", "age? 2", "name? 3"]
    assert _start(layout, lambda: ask("age?", "name?", "name?", "name?")).status == "done"
    assert got == ["age? 2", "name? 1", "name? 3", "name? 4"]
    assert _charged(layout) == pytest.approx(4 * COST)


def test_another_model_is_another_question(layout: Layout) -> None:
    left, right = Echo("fake"), Echo("fake-2")
    with pytest.raises(Stopped):
        _start(layout, lambda: (_asks(left, "yes?")(), _asks(right, "yes?")()), stops=True)
    _start(layout, lambda: (_asks(right, "yes?")(), _asks(left, "yes?")()))
    assert (left.sent, right.sent) == (["yes?"], ["yes?"])


def test_a_client_gets_the_reply_to_what_the_step_asks_now(layout: Layout) -> None:
    """``run(model=client)``. The reply costs more than the cap, so it is stored and the step is
    not; the next start asks the same, and the one after it something else."""

    client = Echo()

    def start(prompt: str, cap: float) -> str:
        return _run(layout, client, prompt, cap).outputs["ask"]["text"]

    client.answer = lambda question: question.partition("Instruction: ")[2]
    client.held = COST / 4
    with pytest.raises(BudgetExceeded):
        start("old", COST / 2)
    with pytest.raises(BudgetExceeded):
        start("old", COST / 2)
    assert len(client.sent) == 1
    assert start("new", 1.0) == "new"
    assert len(client.sent) == 2


def test_a_reply_an_older_keel_stored_goes_to_no_call(layout: Layout) -> None:
    """Keel 0.4 stored no hash, so nothing shows which question the reply answers."""

    client = Echo()
    _store_reply(layout, 1, "not yours")
    assert _start(layout, _asks(client, "one?", "two?")).status == "done"
    assert client.sent == ["one?", "two?"]


def _store_reply(layout: Layout, number: int, content: str) -> None:
    """A reply as Keel 0.4 stored it: under the number of the call, with no hash."""

    reply = {"content": content, "input_tokens": 1, "output_tokens": 1, "priced_usd": 0.0}
    with open_store(layout[0], schema=layout[1]) as db, db.transaction() as conn:
        at = db.clock().isoformat()
        put_completed(conn, f"r:ask:live:{number}", reply, token="x", at=at)
