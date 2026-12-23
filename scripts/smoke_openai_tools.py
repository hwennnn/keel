"""Two live calls to OpenAI on Keel's default model: one with no tools, one with a tool.

Run it by hand. It costs money, so no test and no workflow runs it:

    OPENAI_API_KEY="..." KEEL_ALLOW_NETWORK=1 python scripts/smoke_openai_tools.py

Both calls together are held to $0.02, and Keel does not send one that could pass it. The
expected cost is well under a cent. The calls go to OpenAI's own host. The spend is written to
a store in a temporary folder, which is removed.
Exit 0 means both calls worked and the second asked for the tool.
"""

import asyncio
import os
import tempfile
from pathlib import Path

from keel import Policy, provider_client, run_status, wrap
from keel.llm.types import CompletionRequest, Message, ToolSpec

CAP = 0.02
WEATHER = ToolSpec(
    name="get_weather",
    description="The weather in a city now.",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
)


async def smoke(key: str, store: str) -> bool:
    client = provider_client(
        {"KEEL_PROVIDER": "openai", "OPENAI_API_KEY": key, "KEEL_ALLOW_NETWORK": "1"}
    )
    policy = Policy(spend_cap=CAP, account_cap=CAP, provider_caps={"openai": CAP})
    with wrap(client, spend_cap=CAP, store=store, run_id="smoke", policy=policy) as model:
        plain = await model.complete(
            CompletionRequest(
                messages=[Message(role="user", content="Reply with the single word pong.")],
                step="plain",
            )
        )
        print(f"no tools: {plain.content.strip()!r}")
        tool = await model.complete(
            CompletionRequest(
                messages=[Message(role="user", content="Use the tool: weather in Oslo?")],
                tools=[WEATHER],
                step="tool",
            )
        )
        print(f"one tool: {[(call.name, call.arguments) for call in tool.tool_calls]}")
    print(f"model {client.model}, charged ${run_status(store, 'smoke').charged_usd:.6f}")
    return bool(plain.content.strip()) and [c.name for c in tool.tool_calls] == ["get_weather"]


def main() -> int:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key or os.environ.get("KEEL_ALLOW_NETWORK") != "1":
        print("Nothing was sent. Set OPENAI_API_KEY and KEEL_ALLOW_NETWORK=1.")
        return 2
    with tempfile.TemporaryDirectory() as folder:
        return 0 if asyncio.run(smoke(key, str(Path(folder) / "smoke.sqlite"))) else 1


if __name__ == "__main__":
    raise SystemExit(main())
