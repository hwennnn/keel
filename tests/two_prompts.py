"""One run under an agent SDK that asks two prompts at once. Each prompt sends one mail.

``python two_prompts.py SDK STORE FOLDER RUN...`` starts each run, takes it to the point its name
ends in (``-1`` is ``POINTS[1]``) and then kills the process. ``start`` starts a run here. The
SDKs are the real ones, and every reply has a tool-call id of its own, as a provider's.
"""

import asyncio
import json
import os
import signal
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar
from importlib import import_module
from pathlib import Path
from threading import Event, Thread
from typing import Any

import agent_sdks
from keel import current_step_key

# Where a kill finds the two prompts. ``ann`` is asked first, and ``bob`` is ahead of it.
POINTS = (
    "both prompts are out",
    "the second reply is stored",
    "the second mail is out, and its result is not stored",
    "the second mail's result is stored",
    "both replies are stored",
    "the first mail is out, and its result is not stored",
    "both mails' results are stored",
    "the second prompt has its last reply, and the first mail is not out",
)
# Where each prompt stands there: waiting for a reply, or just before or after its mail goes out.
_REACHED = (
    {"ann": "reply 0", "bob": "reply 0"},
    {"ann": "reply 0", "bob": "mail"},
    {"ann": "reply 0", "bob": "mailed"},
    {"ann": "reply 0", "bob": "reply 1"},
    {"ann": "mail", "bob": "reply 1"},
    {"ann": "mailed", "bob": "reply 1"},
    {"ann": "reply 1", "bob": "reply 1"},
    {"ann": "mail", "bob": "end"},
)
_who: ContextVar[str] = ContextVar("who")

Stage = Callable[[str, str], Awaitable[None]]


class World:
    """The provider and the mail service of one run. ``log`` outlives a killed process."""

    def __init__(self, log: Path, stage: Stage | None = None) -> None:
        self.log = log
        self._stage = stage

    def _note(self, *said: str) -> None:
        with self.log.open("a") as file:
            file.write(json.dumps(said) + "\n")

    def _seen(self, what: str) -> list[list[str]]:
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        return [said for kind, *said in map(json.loads, lines) if kind == what]

    @property
    def asked(self) -> list[str]:
        """Whose prompt each request to the provider was for."""

        return [who for (who,) in self._seen("asked")]

    @property
    def mails(self) -> list[tuple[str, str]]:
        """Each mail: to whom, and the key it was sent under."""

        return [(to, key) for to, key in self._seen("mail")]

    async def at(self, stage: str) -> None:
        if self._stage is not None:
            await self._stage(_who.get(), stage)

    async def reply(self, turn: int) -> tuple[str, dict[str, str]] | None:
        """The call the model asks for, or None when it has none left."""

        to = _who.get()
        self._note("asked", to)
        await self.at(f"reply {turn}")
        return None if turn else (f"call_{uuid.uuid4().hex}", {"to": to})

    async def mail(self, to: str) -> str:
        """Send the mail."""

        await self.at("mail")
        self._note("mail", to, current_step_key())
        await self.at("mailed")
        return "sent"


def _client(world: World) -> Any:
    """The ``openai`` client over ``world``."""

    client = agent_sdks.client([])
    transport = client._client._transport
    answer = transport.handler

    async def handler(request: Any) -> Any:
        body = json.loads(request.content)
        call = await world.reply(sum(m["role"] == "assistant" for m in body["messages"]))
        made = await answer(request)
        said = json.loads(made.content)
        message: dict[str, Any] = {
            "role": "assistant",
            "content": None if call else f"mailed {_who.get()}",
        }
        if call:
            function = {"name": "mail", "arguments": json.dumps(call[1])}
            message["tool_calls"] = [{"id": call[0], "type": "function", "function": function}]
        said["choices"][0] |= {"message": message, "finish_reason": "stop"}
        return type(made)(200, json=said)

    transport.handler = handler
    return client


def _pydantic_ai(world: World, tool: Any) -> tuple[Any, Any]:
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    async def talk(model: Any, prompt: str) -> str:
        return (await Agent(model, tools=[tool], retries=0).run(prompt)).output

    provider = OpenAIProvider(openai_client=_client(world))
    return OpenAIChatModel("gpt-5.4-mini", provider=provider), talk


def _openai_agents(world: World, tool: Any) -> tuple[Any, Any]:
    from agents import Agent, set_tracing_disabled
    from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

    from keel.integrations.openai_agents import run_agent

    set_tracing_disabled(True)

    async def talk(model: Any, prompt: str) -> str:
        return (await run_agent(Agent(name="a", model=model, tools=[tool]), prompt)).final_output

    return OpenAIChatCompletionsModel(model="gpt-5.4-mini", openai_client=_client(world)), talk


def _langgraph(world: World, tool: Any) -> tuple[Any, Any]:
    from langchain.agents import create_agent
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class Chat(BaseChatModel):
        model_name: str = "gpt-5.4-mini"

        @property
        def _llm_type(self) -> str:
            return "openai"

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            named = [{"type": "function", "function": {"name": "mail"}}]
            return self.bind(tools=named, **kwargs)

        def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
            raise NotImplementedError

        async def _agenerate(
            self, messages: Any, stop: Any = None, run_manager: Any = None, **bound: Any
        ) -> ChatResult:
            call = await world.reply(sum(m.type == "ai" for m in messages))
            said = AIMessage(
                content="" if call else f"mailed {_who.get()}",
                tool_calls=[{"name": "mail", "args": call[1], "id": call[0]}] if call else [],
                usage_metadata={"input_tokens": 9, "output_tokens": 9, "total_tokens": 18},
            )
            return ChatResult(generations=[ChatGeneration(message=said)])

    async def talk(model: Any, prompt: str) -> str:
        said = await create_agent(model, [tool]).ainvoke({"messages": [("user", prompt)]})
        return said["messages"][-1].content

    return Chat(), talk


_BUILD = {"pydantic_ai": _pydantic_ai, "openai_agents": _openai_agents, "langgraph": _langgraph}


def start(
    sdk: str,
    store: str,
    run_id: str,
    world: World,
    people: Sequence[str],
    *,
    texts: dict[str, str] | None = None,
    at_once: bool = True,
) -> dict[str, Any]:
    """Start the run and ask for a mail to each of ``people``, in that order. How each ended."""

    keel = import_module(f"keel.integrations.{sdk}")
    inner, talk = _BUILD[sdk](world, keel.guarded_tool(world.mail))

    async def ask(model: Any, to: str, after: float) -> Any:
        _who.set(to)
        await asyncio.sleep(after)
        try:
            said = await talk(model, (texts or {}).get(to, f"mail {to}"))
        except Exception as err:
            return err
        await world.at("end")
        return said

    async def every(model: Any) -> dict[str, Any]:
        if at_once:
            asked = (ask(model, to, 0.02 * i) for i, to in enumerate(people))
            return dict(zip(people, await asyncio.gather(*asked), strict=True))
        return {to: await asyncio.create_task(ask(model, to, 0)) for to in people}

    with keel.guarded_model(inner, store=store, run_id=run_id, spend_cap=1.0) as model:
        return asyncio.run(every(model))


def _killed(sdk: str, store: str, folder: Path, runs: Sequence[str]) -> None:
    """Take each run to its point, one after the other, and kill them all at once."""

    for run_id in runs:
        reached = _REACHED[int(run_id.rpartition("-")[2])]
        world = World(folder / run_id, _until(reached, there := {to: Event() for to in reached}))
        args = (sdk, store, run_id, world, tuple(reached))
        Thread(target=start, args=args, daemon=True).start()
        for who, event in there.items():
            assert event.wait(30), f"{run_id}: {who} never came to {reached[who]!r}"
    os.kill(os.getpid(), signal.SIGKILL)


def _until(reached: dict[str, str], there: dict[str, Event]) -> Stage:
    async def stage(who: str, stage: str) -> None:
        if stage == reached[who]:
            there[who].set()
            await asyncio.Event().wait()
        while who == "ann" and not there["bob"].is_set():
            await asyncio.sleep(0.005)

    return stage


if __name__ == "__main__":
    _killed(sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
