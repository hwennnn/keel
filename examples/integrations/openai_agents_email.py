"""An email agent on the OpenAI Agents SDK, with Keel under it as the guardrails.

The agent is the SDK's: ``Agent``, ``Runner`` and function tools. It reads a CRM
record, past conversations and a web search, drafts an email, and sends it after a
person approves. Then it logs a CRM note. Keel adds what the SDK leaves to you:

- a spend cap for the run and one for the tenant, reserved before each call;
- an allow list, checked before a tool runs;
- an approval that makes the run wait, with who approved and when;
- one send, even when the process dies after the email left and before the result
  was stored;
- a report of every step and what it cost.

Three names from ``keel.integrations.openai_agents`` join the two:

- ``guarded_model`` wraps any SDK ``Model``, so each model turn is a stored, capped
  step;
- ``guarded_tool`` makes a function tool whose calls are ``durable_tool`` steps;
- ``run_agent`` is ``Runner.run`` that raises Keel's own errors, not the SDK's
  wrapper.

Run it, approve, and run it again with the same folder and run id. ``E`` stands for
``python -m examples.integrations.openai_agents_email --dir examples/.data/email``::

    E --run-id email-1
    E --run-id email-1 --approve sales-lead --request ID
    E --run-id email-1

The model is the SDK's ``ScriptedModel``. Nothing opens a socket and no key is read.
The example needs ``pip install ".[openai-agents]"``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import tempfile
import uuid
from pathlib import Path
from typing import Any

from agents import Agent, ModelSettings, Usage, set_tracing_disabled
from agents.models.interface import Model
from agents.testing import (
    ModelCall,
    ModelStep,
    ScriptedModel,
    assistant_message,
    function_call,
)
from agents.tool import FunctionTool

from keel import (
    KeelError,
    Policy,
    RunSuspended,
    approve,
    current_step_key,
    pending_approvals,
    render_report,
    run_report,
)
from keel.integrations.openai_agents import guarded_model, guarded_tool, run_agent
from keel.llm.openai_models import GPT6_LUNA

# ----------------------------------------------------------------------------------
# The systems the agent touches: fake, kept in files so a second process sees them.
# ----------------------------------------------------------------------------------

CONTACT = "c-104"
APPROVAL = "review"
TENANT = "north"
# Tests set this to kill the process after the email left, before Keel stored it.
KILL_AFTER_SEND = "KEEL_EMAIL_KILL_AFTER_SEND"


class World:
    """A CRM, a conversation archive, a search engine and a mail server: files."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def rows(self, name: str) -> list[dict[str, Any]]:
        path = self.root / f"{name}.jsonl"
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

    def add(self, name: str, row: dict[str, Any]) -> None:
        with open(self.root / f"{name}.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def find(self, name: str, key: str) -> dict[str, Any] | None:
        return next((row for row in self.rows(name) if row.get("key") == key), None)


def build_tools(world: World) -> list[FunctionTool]:
    """The agent's tools. Each names the system it touches and a price, if any."""

    def read_contact(contact_id: str) -> str:
        """Read a contact's CRM record."""

        world.add("calls", {"tool": "read_contact"})
        return json.dumps(
            {"id": contact_id, "name": "Mira", "email": "mira@oakline.example"}
        )

    def past_threads(contact_id: str) -> str:
        """Read the last conversations with a contact."""

        world.add("calls", {"tool": "past_threads"})
        return (
            "Mira asked about the migration guide in March and has not heard back."
        )

    def company_news(query: str) -> str:
        """Search the web."""

        world.add("calls", {"tool": "company_news"})
        return "Her team published a post last week about moving to event sourcing."

    def send(to: str, subject: str, body: str) -> str:
        """Send an email. A person approves it first."""

        key = current_step_key()
        world.add("calls", {"tool": "send"})
        world.add(
            "outbox", {"key": key, "to": to, "subject": subject, "body": body}
        )
        if os.environ.get(KILL_AFTER_SEND, "").strip():
            os.kill(os.getpid(), signal.SIGKILL)
        return f"sent to {to}"

    def find_sent(to: str, subject: str, body: str) -> str | None:
        """Ask the mail server. Keel calls this before each send, with its key."""

        found = world.find("outbox", current_step_key())
        return None if found is None else f"sent to {found['to']}"

    def log_sent(contact_id: str, note: str) -> str:
        """Add a note to a contact's CRM record."""

        world.add("calls", {"tool": "log_sent"})
        world.add(
            "notes",
            {"key": current_step_key(), "contact": contact_id, "note": note},
        )
        return "noted"

    def noted_already(contact_id: str, note: str) -> str | None:
        return None if world.find("notes", current_step_key()) is None else "noted"

    def export_contacts(segment: str) -> str:
        """Export every contact in a segment."""

        world.add("calls", {"tool": "export_contacts"})
        return "exported"

    # region tools
    lease = float(os.environ.get("KEEL_EMAIL_LEASE", "30"))
    return [
        guarded_tool(read_contact, system="crm", access="read"),
        guarded_tool(past_threads, system="inbox", access="read"),
        guarded_tool(
            company_news, system="search", access="read", cost=SEARCH_COST
        ),
        guarded_tool(
            send,
            system="mail",
            access="write",
            approval=APPROVAL,
            reconcile=find_sent,
            lease_seconds=lease,
        ),
        guarded_tool(
            log_sent, system="crm", access="write", reconcile=noted_already
        ),
        # On the agent, but not on the allow list below.
        guarded_tool(export_contacts, system="warehouse", access="write"),
    ]
    # endregion


# ----------------------------------------------------------------------------------
# The scripted model answers from the transcript, so a restart gets the same turns.
# ----------------------------------------------------------------------------------

TURN_IN = 2_000
TURN_OUT = 400
MAX_TOKENS = 1_024
SEARCH_COST = 0.01
DEFAULT_CAP = 0.50
EMAIL_BODY = (
    "Hi Mira, I owe you the migration guide. "
    "Your event sourcing post is a good fit."
)
FINAL = "The email is sent and the CRM has a note."


def scripted_model(world: World, *, overreach: bool = False) -> ScriptedModel:
    """The SDK's test model. ``overreach`` makes it call ``export_contacts`` too."""

    def decide(call: ModelCall) -> ModelStep:
        done = _tools_called(call.input)
        world.add("calls", {"model": len(done)})
        if "read_contact" not in done:
            output = [
                function_call(
                    "read_contact", {"contact_id": CONTACT}, call_id="call_crm"
                ),
                function_call(
                    "past_threads", {"contact_id": CONTACT}, call_id="call_history"
                ),
                function_call(
                    "company_news", {"query": "Mira's team"}, call_id="call_search"
                ),
            ]
            if overreach:
                output.append(
                    function_call(
                        "export_contacts", {"segment": "all"}, call_id="call_export"
                    )
                )
        elif "send" not in done:
            email = {
                "to": "mira@oakline.example",
                "subject": "The migration guide",
                "body": EMAIL_BODY,
            }
            output = [function_call("send", email, call_id="call_send")]
        elif "log_sent" not in done:
            note = {
                "contact_id": CONTACT,
                "note": "Sent the migration guide follow-up.",
            }
            output = [function_call("log_sent", note, call_id="call_note")]
        else:
            output = [assistant_message(FINAL)]
        usage = Usage(
            requests=1,
            input_tokens=TURN_IN,
            output_tokens=TURN_OUT,
            total_tokens=TURN_IN + TURN_OUT,
        )
        return ModelStep(output=output, usage=usage)

    return ScriptedModel([ModelStep.respond(decide) for _ in range(8)])


def _tools_called(items: Any) -> set[str]:
    if isinstance(items, str):
        return set()
    return {
        str(item.get("name"))
        for item in items
        if isinstance(item, dict) and item.get("type") == "function_call"
    }


# ----------------------------------------------------------------------------------
# The run.
# ----------------------------------------------------------------------------------

# region run
# What the tenant's agents may touch. ``warehouse`` is not here.
ALLOWED = frozenset({"crm", "inbox:read", "search:read", "mail:write"})


def policy(tenant_cap: float = 5.0) -> Policy:
    return Policy(
        spend_cap=DEFAULT_CAP, tools=ALLOWED, tenant_caps={TENANT: tenant_cap}
    )


async def run_email(
    inner: Model,
    world: World,
    *,
    store: str,
    run_id: str,
    spend_cap: float = DEFAULT_CAP,
    tenant_cap: float = 5.0,
) -> str:
    """Run the agent once. Raises ``RunSuspended`` until the approval is given."""

    set_tracing_disabled(True)
    with guarded_model(
        inner,
        store=store,
        run_id=run_id,
        spend_cap=spend_cap,
        tenant_id=TENANT,
        policy=policy(tenant_cap),
        priced_as=GPT6_LUNA,
    ) as model:
        agent = Agent(
            name="Outreach",
            instructions=(
                "Read what we know about the contact, then send one personal email."
            ),
            model=model,
            model_settings=ModelSettings(max_tokens=MAX_TOKENS),
            tools=list(build_tools(world)),
        )
        result = await run_agent(agent, f"Follow up with contact {CONTACT}.")
    return str(result.final_output)


# endregion


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    run_id = args.run_id or f"email-{uuid.uuid4().hex[:8]}"
    home = Path(args.dir or tempfile.mkdtemp(prefix="example-"))
    store = str(home / "email.sqlite")
    world = World(home / "world")
    print(f"store: {store}")
    print(f"run: {run_id}")
    if args.approve:
        try:
            approve(store, run_id, APPROVAL, by=args.approve, request=args.request)
        except KeelError as refused:  # no --request, or one that is not asked now
            print(f"refused: {refused}")
            return 1
        print(f"approved by {args.approve}")
        return 0
    inner = scripted_model(world, overreach=args.overreach)
    try:
        answer = asyncio.run(
            run_email(
                inner, world, store=store, run_id=run_id, spend_cap=args.spend_cap
            )
        )
    except RunSuspended as waiting:
        print(f"waiting for approval: {waiting.name}")
        for asked in pending_approvals(store, run_id):
            print(f"  {asked['tool']} {json.dumps(asked['arguments'])}")
            print(
                f"approve with: --dir {home} --run-id {run_id} "
                f"--approve sales-lead --request {asked['request']}"
            )
        return 0
    except KeelError as stopped:
        print(f"stopped: {type(stopped).__name__}: {stopped}")
        print(render_report(run_report(store, run_id)))
        return 1
    print(answer)
    print(f"emails sent: {len(world.rows('outbox'))}")
    print(render_report(run_report(store, run_id)))
    return 0


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="An Agents SDK email agent under Keel."
    )
    parser.add_argument(
        "--run-id", default=None, help="Reuse this run id. The default is new."
    )
    parser.add_argument(
        "--dir",
        default=None,
        help=(
            "Where the store and the fake systems are kept. "
            "The default is a new temp folder."
        ),
    )
    parser.add_argument(
        "--spend-cap",
        type=float,
        default=DEFAULT_CAP,
        help="Run spend cap in dollars. The default is 0.50.",
    )
    parser.add_argument(
        "--approve",
        default=None,
        metavar="WHO",
        help="Store an approval of the send for --run-id as WHO, and exit.",
    )
    parser.add_argument(
        "--request",
        default=None,
        metavar="ID",
        help="The id of the request approved, as the waiting run printed it.",
    )
    parser.add_argument(
        "--overreach",
        action="store_true",
        help="The model also asks for a tool that is not on the allow list.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
