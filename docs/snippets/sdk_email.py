"""Run the OpenAI Agents SDK email example: wait for the approval, approve it, start it again.

Needs the SDK: ``pip install "keel-runtime[openai-agents]"``. The model is the example's
scripted one, so nothing is sent to a provider.
"""

import asyncio
import tempfile
from collections import Counter
from pathlib import Path

from examples.integrations.openai_agents_email import World, run_email, scripted_model

from keel import RunSuspended, approve, pending_approvals, run_report

HOME = Path(tempfile.mkdtemp())
STORE = str(HOME / "agent.sqlite")
WORLD = World(HOME / "world")  # the fake CRM, inbox, search and outbox


def start() -> str:
    return asyncio.run(run_email(scripted_model(WORLD), WORLD, store=STORE, run_id="email-ana"))


# region start
try:
    start()
except RunSuspended as waiting:
    print(f"first start: waiting on {waiting.name}; emails sent: {len(WORLD.rows('outbox'))}")
(asked,) = pending_approvals(STORE, "email-ana")  # the waiting call and its request id
approve(STORE, "email-ana", "review", by="sam", request=asked["request"])
print(f"next start: {start()}")
print(f"emails sent: {len(WORLD.rows('outbox'))}")

report = run_report(STORE, "email-ana")
kinds = Counter(step["kind"] for step in report["steps"])
print(f"{report['status']}: {dict(kinds)}, ${report['spend']['settled_usd']:.4f} charged")
# endregion
