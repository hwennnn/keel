"""Use a live model: wrap your own client, or let Keel build one from the env.

Offline, as the docs run it, the wrapped client is a stand-in and
``provider_client`` refuses.
"""

import os
import tempfile
from pathlib import Path

from keel import (
    FakeMessages,
    NetworkDisabled,
    ScriptedTurn,
    provider_client,
    wrap_messages,
)

STORE = str(Path(tempfile.mkdtemp()) / "agent.sqlite")
ASK = [{"role": "user", "content": "Draft a short follow-up email to Ana."}]

print("::part wrap")


# region wrap
def anthropic_client():
    if os.environ.get("ANTHROPIC_API_KEY"):  # live: pip install anthropic
        import anthropic

        return anthropic.Anthropic()
    return FakeMessages([ScriptedTurn(content="Hi Ana, following up on our call.")])


with wrap_messages(
    anthropic_client(), store=STORE, spend_cap=0.50, run_id="email-ana"
) as client:
    reply = client.messages.create(
        model="claude-haiku-5-5", max_tokens=1024, messages=ASK
    )
print(reply.content[0].text)
# endregion

print("::part provider")
# region provider
try:
    # pass as run(model=...); reads ANTHROPIC_API_KEY or KEEL_PROVIDER
    model = provider_client()
except NetworkDisabled as err:  # no KEEL_ALLOW_NETWORK=1: no socket is opened
    print(f"NetworkDisabled: {err}")
# endregion

print("::end")
