"""Two prompts at once through ``wrap_async_openai``, by the interpreter of either version.

``python prompts_at_once.py kill STORE`` asks ``ann`` and ``bob`` at once and ends the process with
only ``bob``'s reply stored. ``queue`` asks them one after the other and ends it in ``bob``'s call.
Any other MODE is the prompts to ask, one after the other: ``ann,bob``. It prints one JSON object:
the prompts that reached the provider on this start, and how each one ended.
"""

import asyncio
import json
import os
import sys

from openai.types.chat import ChatCompletion

from keel import wrap_async_openai


class Client:
    """The provider. ``chat.completions.create`` answers a prompt with ``to`` and the prompt."""

    def __init__(self, reply) -> None:
        self.chat = self.completions = self
        self._reply = reply

    async def create(self, **kwargs) -> ChatCompletion:
        said = await self._reply(kwargs["messages"][-1]["content"])
        message = {"role": "assistant", "content": f"to {said}"}
        return ChatCompletion.model_validate(
            {
                "id": "c",
                "object": "chat.completion",
                "created": 1,
                "model": kwargs["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        )


async def main(mode: str, store: str) -> dict:
    sent, ended, out = [], {}, asyncio.Event()

    async def reply(prompt: str) -> str:
        sent.append(prompt)
        if mode == "queue" and prompt == "bob":
            os._exit(9)
        if mode == "kill" and prompt == "ann":
            out.set()
            await asyncio.Event().wait()
        return prompt

    client = wrap_async_openai(Client(reply), store=store, run_id="r", spend_cap=1.0)

    async def ask(prompt: str) -> None:
        messages = [{"role": "user", "content": prompt}]
        try:
            said = await client.chat.completions.create(model="gpt-5.4-mini", messages=messages)
            ended[prompt] = said.choices[0].message.content
        except Exception as err:
            ended[prompt] = type(err).__name__

    if mode == "kill":
        first = asyncio.create_task(ask("ann"))
        await out.wait()
        await ask("bob")
        assert ended == {"bob": "to bob"} and not first.done()
        os._exit(9)
    for prompt in ["ann", "bob"] if mode == "queue" else mode.split(","):
        await ask(prompt)
    return {"sent": sent, "ended": ended}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main(sys.argv[1], sys.argv[2]))))
