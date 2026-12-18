"""The lower-level SDK in one offline program: wrap, wrap_model, Policy, Store, roles, grants.

Run it from a checkout: ``python docs/snippets/sdk_tour.py``. It writes ``sdk.sqlite`` and
``policy.json`` in the current directory and prints the model's reply.
"""

import asyncio
import sqlite3
from pathlib import Path

from keel import FakeLLM, Policy, PolicyError, ScriptedTurn, wrap, wrap_model
from keel.llm.types import CompletionRequest, Message
from keel.store.db import Store
from keel.store.grants import grants_sql
from keel.wrappers.middleware import cap, checkpoint, retry, trace

path = "sdk.sqlite"


class Noted(FakeLLM):
    """A scripted reply with token counts the ledger can settle."""

    provider = "openai"
    model = "gpt-5-mini"

    def __init__(self) -> None:
        super().__init__([ScriptedTurn(content="Noted: hello")])

    async def complete(self, request):
        completion = await super().complete(request)
        completion.input_tokens = 1
        completion.output_tokens = 1
        return completion


# region wrap
model = Noted()
with wrap(model, spend_cap=0.50, store=path, run_id="wrap-1") as wrapped:
    text = asyncio.run(
        wrapped.complete(
            CompletionRequest(
                messages=[Message(role="user", content="hello")],
                step="answer",
            )
        )
    ).content
assert text == "Noted: hello"
# endregion

# region compose
with wrap_model(
    model,
    middleware=[cap(0.50), retry(), checkpoint(), trace()],
    spend_cap=0.50,
    store=path,
    run_id="composed-1",
) as composed:
    composed_text = asyncio.run(
        composed.complete(
            CompletionRequest(
                messages=[Message(role="user", content="hello")],
                step="compose",
            )
        )
    ).content
assert composed_text == "Noted: hello"
# endregion

# region policy
Path("policy.json").write_text('{"spend_cap": 0.5, "role": "writer", "store": "sdk.sqlite"}\n')
from_file = Policy.from_file("policy.json")
from_env = Policy.from_env(
    {
        "KEEL_SPEND_CAP": "0.50",
        "KEEL_ROLE": "writer",
        "KEEL_STORE": path,
        "KEEL_MIGRATE": "verify,off",
    }
)
assert from_file.role == "writer"
assert from_file.store == path
assert from_env.role == "writer"
assert from_env.migrate == frozenset({"verify", "off"})

verified = Store(path, migrate="verify")
verified.close()
conn = sqlite3.connect(path)
borrowed = Store(path, connection=conn, migrate="off")
borrowed.close()
assert conn.execute("SELECT 1").fetchone()[0] == 1
conn.close()

writer = Policy(spend_cap=0.50, role="writer")
try:
    writer.require_migrate("create")
except PolicyError as err:
    assert "role 'writer' cannot migrate" in str(err)
    assert "migrator" in str(err)
else:
    raise AssertionError("a writer migrated")

reader = Policy.dashboard()
try:
    reader.require_write()
except PolicyError as err:
    assert "role 'reader' cannot write" in str(err)
    assert "writer" in str(err)
else:
    raise AssertionError("a reader wrote")

sql = grants_sql(schema="keel")
assert 'ON SCHEMA "keel"' in sql
assert "public" not in sql
assert "CREATE ON SCHEMA" in sql
# endregion
print(text)
