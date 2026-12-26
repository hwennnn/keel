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
        # The client of X asks Y through the same wrapper before it sends X.
        self.provider.before["X"] = lambda: self.client.chat.completions.create(
            model="gpt-5.4-mini", messages=[{"role": "user", "content": "Y"}], tools=_TOOLS
        )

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


@pytest.fixture
def overlapped_later(stopped: Any, tmp_path: Path) -> tuple[Path, list[str]]:
    """The store of a run that asked A and Z one at a time in one start. The next one asked A
    again and not Z, and stopped when C had written while B was out."""

    store, writes = stopped("AZ", "", "")
    again = tmp_path / "again.sqlite"

    async def start() -> None:
        loop = Loop(store, writes)
        await loop.ask("A")
        loop.provider.held["B"] = asyncio.Event()
        out = asyncio.create_task(loop.ask("B"))
        await loop.provider.has("B")
        assert await loop.ask("C") == "wrote C"
        with Store(str(store), policy=None) as db:
            db.fetchall("PRAGMA wal_checkpoint(TRUNCATE)")
        shutil.copy(store, again)
        loop.provider.held["B"].set()
        await out
        loop.client.close()

    asyncio.run(start())
    writes.remove("B")  # it was written after the copy
    expire_leases(str(again), _RUN)
    return again, writes


def test_prompts_that_overlap_in_a_later_start_are_told_apart_too(
    overlapped_later: tuple[Path, list[str]],
) -> None:
    store, writes = overlapped_later
    ended, asked = _starts(store, writes, "A", "C changed", "Z", "C changed", "B", "C")
    assert ended == ["wrote A", StepMismatch, "wrote Z", StepMismatch, "wrote B", "wrote C"]
    assert asked == ["B"]
    assert _counts(writes) == {**_ONCE, "Z": 1}


def test_after_an_overlap_only_the_first_of_the_earlier_prompts_holds_up_a_new_one(
    overlapped_later: tuple[Path, list[str]],
) -> None:
    """A and Z finished before B and C went out. A is the first prompt, so W may be A with another
    text. Z is not, and W goes out without it."""

    store, writes = overlapped_later
    for sent in (["B"], []):
        assert _starts(store, writes, "B", "C", "W") == (["wrote B", "wrote C", StepMismatch], sent)
    ended, asked = _starts(store, writes, "B", "C", "A changed", "A", "W")
    assert ended == ["wrote B", "wrote C", StepMismatch, "wrote A", "wrote W"]
    assert asked == ["W"]
    assert _counts(writes) == {**_ONCE, "Z": 1, "W": 1}
    # Z was asked alone, so with another text it is a new prompt.
    assert _starts(store, writes, *"ABCW", "Z changed")[1] == ["Z changed"]
    assert _counts(writes) == {**_ONCE, "Z": 1, "W": 1, "Z changed": 1}


def test_a_prompt_first_asked_after_an_overlap_is_held_until_the_original_is_asked(
    stopped: Any,
) -> None:
    """The run had finished, with nothing out beside Z."""

    store, writes = stopped("A", "B", "C")
    once = {**_ONCE, "Z": 1}
    assert _starts(store, writes, *"ABCZ")[1] == ["B", "Z"]
    for _ in range(2):
        ended, asked = _starts(store, writes, *"ABC", "Z changed")
        assert (ended[-1], asked) == (StepMismatch, [])
    assert _counts(writes) == once
    ended, asked = _starts(store, writes, *"ABC", "Z", "Z changed")
    assert (ended[-2:], asked) == (["wrote Z", "wrote Z changed"], ["Z changed"])
    assert _counts(writes) == {**once, "Z changed": 1}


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
def test_a_helper_of_a_stored_turn_leaves_a_run_one_at_a_time(stopped: Any, prefix: str) -> None:
    """The client of X asks Y through the same wrapper. Once X is stored a restart replays it and
    never asks Y, so the reply to Y holds up nothing, and Z is a turn like any other."""

    store, writes = stopped(prefix + "X", "", "")
    # Only beside a first prompt that is still out does Y have to be known.
    assert _notes(store) == (0 if prefix else 2)
    turns = [*prefix, "X"]
    once = dict.fromkeys(turns, 1)
    for prompt in ("Z", "Z changed"):
        for sent in ([prompt], []):
            ended, asked = _starts(store, writes, *turns, prompt)
            assert (ended[-1], asked) == (f"wrote {prompt}", sent)
        once[prompt] = 1
        assert _counts(writes) == once
    assert _notes(store) == (0 if prefix else 2)


def test_a_helpers_reply_is_held_until_its_turn_is_stored(tmp_path: Path) -> None:
    """X is killed after its client got Y. X goes on and Y replays, and neither comes twice."""

    store, writes = tmp_path / "live.sqlite", list[str]()

    async def start() -> None:
        loop = Loop(store, writes)
        loop.provider.held["X"] = asyncio.Event()
        out = asyncio.create_task(loop.ask("X"))
        await loop.provider.has("X")
        out.cancel()
        with pytest.raises(asyncio.CancelledError):
            await out
        loop.client.close()

    asyncio.run(start())
    expire_leases(str(store), _RUN)
    assert _starts(store, writes, "X changed") == ([StepMismatch], [])
    assert _starts(store, writes, "X", "Z") == (["wrote X", "wrote Z"], ["X", "Z"])


@pytest.mark.parametrize("prompts", ["AXBCZ", "AXCBZ", "XABCZ", "CBAXZ"])
@pytest.mark.parametrize("prefix", ["AX", "XA"])
def test_a_helper_before_an_overlap_does_not_hold_up_a_new_prompt(
    stopped: Any, prefix: str, prompts: str
) -> None:
    """A and X finished, and the client of X asked Y. Then C wrote while B was out."""

    if prefix[0] == "X" and prompts[0] == "A":
        prompts = prompts.replace("AX", "XA")
    store, writes = stopped(prefix, "B", "C")
    wrote = [f"wrote {prompt}" for prompt in prompts]
    for sent in (["B", "Z"], []):
        assert _starts(store, writes, *prompts) == (wrote, [one for one in prompts if one in sent])
        assert _counts(writes) == dict.fromkeys("AXBCZ", 1)


@pytest.mark.parametrize("prompts", [["A", "X", "B", "C2"], ["A", "X", "C2", "B"]])
def test_a_changed_prompt_is_refused_after_a_helper_and_an_overlap(
    stopped: Any, prompts: list[str]
) -> None:
    store, writes = stopped("AX", "B", "C")
    for _ in range(2):
        ended, asked = _starts(store, writes, *prompts)
        assert ended[prompts.index("C2")] is StepMismatch and "C2" not in asked
    assert _counts(writes) == dict.fromkeys("AXBC", 1)


def test_a_helper_asked_during_an_overlap_holds_up_nothing_once_its_turn_is_stored(
    stopped: Any,
) -> None:
    """X goes out while B is, and its client asks Y."""

    store, writes = stopped("A", "B", "XC")
    assert _notes(store) == 5
    ended, asked = _starts(store, writes, "A", "X", "C2", "C", "Z", "B")
    assert ended == ["wrote A", "wrote X", StepMismatch, "wrote C", "wrote Z", "wrote B"]
    assert asked == ["Z", "B"]
    assert _counts(writes) == dict.fromkeys("AXBCZ", 1)


def test_a_changed_first_prompt_is_refused_after_its_helper(stopped: Any) -> None:
    store, writes = stopped("X", "", "")
    for _ in range(2):
        assert _starts(store, writes, "X changed") == ([StepMismatch], [])
    assert _counts(writes) == {"X": 1}


@pytest.mark.parametrize("prefix", ["", "A"])
def test_a_helper_that_is_out_when_another_prompt_goes_belongs_to_its_turn(
    tmp_path: Path, prefix: str
) -> None:
    """The client of X waits for Y when B goes out."""

    store, writes = tmp_path / "runs.sqlite", list[str]()

    async def start() -> None:
        loop = Loop(store, writes)
        for prompt in prefix:
            await loop.ask(prompt)
        held = loop.provider.held["Y"] = asyncio.Event()
        out = asyncio.create_task(loop.ask("X"))
        await loop.provider.has("Y")
        assert await loop.ask("B") == "wrote B"
        held.set()
        assert await out == "wrote X"
        loop.client.close()

    asyncio.run(start())
    prompts = [*prefix, "X", "B", "Z"]
    for sent in (["Z"], []):
        assert _starts(store, writes, *prompts) == ([f"wrote {one}" for one in prompts], sent)
    assert _starts(store, writes, *prefix, "X", "B changed")[0][-1] is StepMismatch
    assert _counts(writes) == dict.fromkeys(prompts, 1)
