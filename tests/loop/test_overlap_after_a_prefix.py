"""Prompts that overlap at one position after others there have finished, through
``wrap_async_openai`` and ``durable_tool``: a process that stops, and what the next start does."""

import asyncio
import json
import shutil
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from tests.chaos_run import expire_leases

from keel import LeaseHeld, StepMismatch, durable_tool, wrap_async_openai
from keel.store.db import Store
from keel.wrappers.store_layers import ASKED_SUFFIX

openai = pytest.importorskip("openai")

_RUN = "r"
_TOOLS = [{"type": "function", "function": {"name": "write", "parameters": {"type": "object"}}}]


class Provider:
    """Calls ``write`` with the prompt, under a call id of its own each time. ``held`` prompts
    get no reply until their event is set."""

    def __init__(self) -> None:
        self.chat = self.completions = self
        self.asked: list[str] = []
        self.held: dict[str, asyncio.Event] = {}
        # What the client does by itself before it sends a prompt.
        self.before: dict[str, Callable[[], Awaitable[Any]]] = {}

    async def has(self, *prompts: str) -> None:
        """Wait until ``prompts`` have reached the provider."""

        async with asyncio.timeout(20):
            while not {*prompts} <= {*self.asked}:
                await asyncio.sleep(0.001)

    async def create(self, **kwargs: Any) -> Any:
        prompt = kwargs["messages"][0]["content"]
        if prompt in self.before:
            await self.before[prompt]()
        self.asked.append(prompt)
        if prompt in self.held:
            await self.held[prompt].wait()
        call = {"name": "write", "arguments": json.dumps({"what": prompt})}
        called = [{"id": f"call_{uuid.uuid4().hex}", "type": "function", "function": call}]
        message = {"role": "assistant", "content": None, "tool_calls": called}
        return openai.types.chat.ChatCompletion.model_validate(
            {
                "id": "c",
                "object": "chat.completion",
                "created": 1,
                "model": kwargs["model"],
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        )


class Loop:
    """One start of the run on ``store``. ``writes`` is shared by the starts."""

    def __init__(self, store: Path, writes: list[str]) -> None:
        self.provider = Provider()
        self.client = wrap_async_openai(self.provider, store=str(store), run_id=_RUN, spend_cap=1.0)
        called = {"id": ""}
        self.write = durable_tool(
            lambda what: writes.append(what) or f"wrote {what}",
            name="write",
            store=str(store),
            run_id=_RUN,
            call_id=lambda: called["id"],
        )
        self.called = called

    async def ask(self, prompt: str) -> Any:
        """What the prompt's one write returned, or the type of the error."""

        try:
            said = await self.client.chat.completions.create(
                model="gpt-5.4-mini",
                messages=[{"role": "user", "content": prompt}],
                tools=_TOOLS,
            )
            (call,) = said.choices[0].message.tool_calls
            self.called["id"] = call.id
            return self.write(**json.loads(call.function.arguments))
        except (StepMismatch, LeaseHeld) as err:
            return type(err)


def _starts(store: Path, writes: list[str], *prompts: str) -> tuple[list[Any], list[str]]:
    """Start the run again and ask ``prompts`` one after the other. How each ended, and which
    reached the provider."""

    async def start() -> tuple[list[Any], list[str]]:
        loop = Loop(store, writes)
        try:
            return [await loop.ask(prompt) for prompt in prompts], loop.provider.asked
        finally:
            loop.client.close()

    return asyncio.run(start())


@pytest.fixture
def stopped(tmp_path: Path) -> Any:
    """``stopped(prefix, pending, last)``: the store of a run whose process stopped after
    ``prefix`` was asked one at a time, and with ``pending`` out while ``last`` wrote."""

    def run(prefix: str, pending: str, last: str) -> tuple[Path, list[str]]:
        live, store, writes = tmp_path / "live.sqlite", tmp_path / "stopped.sqlite", []

        async def start() -> None:
            loop = Loop(live, writes)
            for prompt in prefix:
                assert await loop.ask(prompt) == f"wrote {prompt}"
            loop.provider.held = {prompt: asyncio.Event() for prompt in pending}
            out = [asyncio.create_task(loop.ask(prompt)) for prompt in pending]
            await loop.provider.has(*pending)
            for prompt in last:
                assert await loop.ask(prompt) == f"wrote {prompt}"
            with Store(str(live), policy=None) as db:
                db.fetchall("PRAGMA wal_checkpoint(TRUNCATE)")
            shutil.copy(live, store)
            for event in loop.provider.held.values():
                event.set()
            await asyncio.gather(*out)
            loop.client.close()

        asyncio.run(start())
        writes[:] = [*prefix, *last]
        expire_leases(str(store), _RUN)
        return store, writes

    return run


def _notes(store: Path) -> int:
    with Store(str(store), policy=None) as db:
        return len(
            db.fetchall("SELECT key FROM idempotency WHERE key LIKE ?", (f"%{ASKED_SUFFIX}",))
        )


def _counts(writes: list[str]) -> dict[str, int]:
    return dict(Counter(writes))


_ONCE = {"A": 1, "B": 1, "C": 1}


@pytest.mark.parametrize(
    "prompts", [["A", "C changed", "B"], ["A", "B", "C changed"], ["C changed", "A", "B"]]
)
def test_a_changed_prompt_of_a_later_overlap_writes_nothing(
    stopped: Any, prompts: list[str]
) -> None:
    """A finished alone, then C wrote while B was out. C comes back with another text."""

    store, writes = stopped("A", "B", "C")
    assert _notes(store) == 3
    for _ in range(2):
        ended, asked = _starts(store, writes, *prompts)
        assert ended[prompts.index("C changed")] is StepMismatch
        assert "C changed" not in asked
    assert _counts(writes) == _ONCE


@pytest.mark.parametrize("prompts", ["ABC", "ACB", "CAB", "BCA"])
def test_the_same_prompts_go_on_in_any_order_after_a_prefix(stopped: Any, prompts: str) -> None:
    store, writes = stopped("A", "B", "C")
    ended, asked = _starts(store, writes, *prompts)
    assert (ended, asked) == ([f"wrote {prompt}" for prompt in prompts], ["B"])
    assert _counts(writes) == _ONCE
    # Every recorded reply has been asked for by then, so a prompt of its own is a new turn.
    ended, asked = _starts(store, writes, *prompts, "D")
    assert (ended[-1], asked) == ("wrote D", ["D"])
    assert _counts(writes) == {**_ONCE, "D": 1}


@pytest.mark.parametrize("prompts", [["B", "C changed"], ["C changed", "B"]])
def test_a_changed_prompt_of_the_first_overlap_writes_nothing(
    stopped: Any, prompts: list[str]
) -> None:
    store, writes = stopped("", "B", "C")
    ended, asked = _starts(store, writes, *prompts)
    assert ended[prompts.index("C changed")] is StepMismatch
    assert "C changed" not in asked and _counts(writes)["C"] == 1


def test_three_that_overlap_after_a_prefix_are_told_apart(stopped: Any) -> None:
    store, writes = stopped("A", "BD", "C")
    assert _notes(store) == 4
    ended, asked = _starts(store, writes, "A", "D", "C changed", "B")
    assert ended == ["wrote A", "wrote D", StepMismatch, "wrote B"]
    assert asked == ["D", "B"]
    assert _counts(writes) == {**_ONCE, "D": 1}


def test_prompts_that_overlap_in_a_later_start_are_told_apart_too(
    stopped: Any, tmp_path: Path
) -> None:
    """A and Z are stored by one start, and B and C overlap in the next."""

    store, writes = stopped("AZ", "", "")
    assert _notes(store) == 0

    async def start() -> None:
        loop = Loop(store, writes)
        await loop.ask("A")
        loop.provider.held["B"] = asyncio.Event()
        out = asyncio.create_task(loop.ask("B"))
        await loop.provider.has("B")
        # The reply to Z waits for its own prompt, and C may be that prompt with another text.
        assert await loop.ask("C") is StepMismatch
        assert await loop.ask("Z") == "wrote Z"
        assert await loop.ask("C") == "wrote C"
        with Store(str(store), policy=None) as db:
            db.fetchall("PRAGMA wal_checkpoint(TRUNCATE)")
        shutil.copy(store, again)
        loop.provider.held["B"].set()
        await out
        loop.client.close()

    again = tmp_path / "again.sqlite"
    asyncio.run(start())
    assert _counts(writes) == {**_ONCE, "Z": 1}
    writes.remove("B")  # it was written after the copy
    expire_leases(str(again), _RUN)
    ended, asked = _starts(again, writes, "A", "C changed", "Z", "C changed", "B")
    assert ended == ["wrote A", StepMismatch, "wrote Z", StepMismatch, "wrote B"]
    assert asked == ["B"]
    assert _counts(writes) == {**_ONCE, "Z": 1}


def test_one_prompt_at_a_time_is_written_down_nowhere(stopped: Any) -> None:
    """Asked one after the other, a prompt with another text is a new turn, as it was before."""

    store, writes = stopped("ABC", "", "")
    assert _starts(store, writes, "A", "B", "C") == (["wrote A", "wrote B", "wrote C"], [])
    ended, asked = _starts(store, writes, "A", "C changed", "B")
    assert (ended, asked) == (["wrote A", "wrote C changed", "wrote B"], ["C changed"])
    assert _notes(store) == 0


def test_the_same_prompt_asked_twice_still_counts_as_out(stopped: Any, tmp_path: Path) -> None:
    """The second B ends at once, held by the first one's lease. The first one is still out."""

    store, writes = stopped("A", "", "")

    async def start() -> None:
        loop = Loop(store, writes)
        await loop.ask("A")
        loop.provider.held["B"] = asyncio.Event()
        out = asyncio.create_task(loop.ask("B"))
        await loop.provider.has("B")
        assert await loop.ask("B") is LeaseHeld
        assert _notes(store) == 0
        assert await loop.ask("C") == "wrote C"
        assert _notes(store) == 3
        loop.provider.held["B"].set()
        assert await out == "wrote B"
        # Nothing is out now, but what was asked at once stays known.
        assert await loop.ask("D") == "wrote D"
        assert _notes(store) == 4
        loop.client.close()

    asyncio.run(start())


def test_a_prompt_that_ended_is_no_longer_out(stopped: Any) -> None:
    """Failed or answered, it is not beside the next one."""

    store, writes = stopped("A", "", "")

    async def start() -> None:
        loop = Loop(store, writes)
        await loop.ask("A")
        loop.provider.held["B"] = asyncio.Event()
        out = asyncio.create_task(loop.ask("B"))
        await loop.provider.has("B")
        out.cancel()
        with pytest.raises(asyncio.CancelledError):
            await out
        assert await loop.ask("C") == "wrote C"
        assert _notes(store) == 0
        loop.client.close()

    asyncio.run(start())


@pytest.mark.parametrize("prefix", ["", "A"])
def test_a_prompt_that_a_turns_own_client_asks_does_not_wait_for_ever(
    tmp_path: Path, prefix: str
) -> None:
    """The client of X asks Y through the same wrapper. Once X is stored a restart replays it and
    never asks Y, so the reply to Y must not hold up the prompts that come after."""

    store, writes = tmp_path / "runs.sqlite", list[str]()

    async def start(*prompts: str) -> tuple[list[Any], list[str]]:
        loop = Loop(store, writes)
        loop.provider.before["X"] = lambda: loop.client.chat.completions.create(
            model="gpt-5.4-mini", messages=[{"role": "user", "content": "Y"}], tools=_TOOLS
        )
        ended = [await loop.ask(prompt) for prompt in prompts]
        loop.client.close()
        return ended, loop.provider.asked

    assert asyncio.run(start(*prefix, "X"))[1] == [*prefix, "Y", "X"]
    # X waits for Y, so past the first prompt this is a loop that asks one at a time.
    assert _notes(store) == (0 if prefix else 2)
    ended, asked = asyncio.run(start(*prefix, "X", "Z"))
    assert (ended[-1], asked) == ("wrote Z", ["Z"])
    assert _counts(writes) == dict.fromkeys([*prefix, "X", "Z"], 1)
