"""A Pydantic AI agent that enriches context and writes an email, under Keel.

Pydantic AI keeps the loop: it calls the model, picks the tools and validates the
arguments. Keel is the guardrail layer under it, through
``keel.integrations.pydantic_ai``:

- ``guarded_model`` wraps the Pydantic AI model. Each model request is reserved
  against the spend cap before it is sent, billed after it, and stored, so a restart
  replays it for $0.
- ``guarded_tool`` makes each tool. A finished call replays, ``reconcile`` finds a
  write that a crash cut off, the allow list refuses a system the tenant was not
  given, and ``approval=`` makes the run wait for a person before the email goes
  out.

Everything is offline: the model is a Pydantic AI ``FunctionModel`` and the systems
are JSON files. Pydantic AI is not installed with Keel::

    pip install ".[pydantic-ai]"

    python -m examples.integrations.pydantic_ai_email --dir email-demo
    python -m examples.integrations.pydantic_ai_email --dir email-demo \\
        --approve dana --request ID
    python -m examples.integrations.pydantic_ai_email --dir email-demo

The first start reads the CRM, the past conversations and the web, drafts the email
and stops ``waiting``. The second command stores the approval. The third start
replays every finished model turn and tool call, sends the email once, logs the CRM
note and prints the run report.
"""

from __future__ import annotations

import argparse
import json
import os
import signal as os_signal
import tempfile
from pathlib import Path
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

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
from keel.integrations.pydantic_ai import KeelModel, guarded_model, guarded_tool
from keel.spend.pricing import HAIKU

TENANT = "north"
CONTACT = "contact-17"
DEFAULT_CAP = 0.50
# What the tenant may touch. "search" is read only, and nothing else is granted.
GRANTS = frozenset({"crm", "inbox:read", "search:read", "mail:write"})
APPROVAL = "review"
PROMPT = f"Write to {CONTACT} about their weekly report."
# "send" kills the process after the email is written, before Keel stores a result.
# "model" kills it inside the model call that follows the send.
CRASH_ENV = "KEEL_EXAMPLE_CRASH"


class World:
    """The fake CRM, inbox, web and mail systems, kept in files across restarts."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def log(self, name: str, row: dict[str, Any]) -> None:
        with open(self.root / f"{name}.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def rows(self, name: str) -> list[dict[str, Any]]:
        path = self.root / f"{name}.jsonl"
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

    def find(self, name: str, key: str) -> dict[str, Any] | None:
        return next((row for row in self.rows(name) if row.get("key") == key), None)


def policy_for(
    spend_cap: float = DEFAULT_CAP,
    *,
    grants: frozenset[str] = GRANTS,
    tenant_cap: float = 5.0,
) -> Policy:
    """One run's cap, and the allow list and cap of its tenant."""

    return Policy(
        spend_cap=spend_cap,
        tools=grants,
        tenant_tools={TENANT: grants},
        tenant_caps={TENANT: tenant_cap},
    )


def tenant_model(
    model: Model,
    *,
    store: str | os.PathLike[str],
    run_id: str,
    policy: Policy | None = None,
    lease_seconds: float = 30.0,
) -> KeelModel:
    """``model`` under Keel for one run of the tenant. Use as a ``with`` block."""

    policy = policy or policy_for()
    return guarded_model(
        model,
        store=store,
        run_id=run_id,
        spend_cap=policy.spend_cap or DEFAULT_CAP,
        tenant_id=TENANT,
        policy=policy,
        lease_seconds=lease_seconds,
    )


def build_agent(
    model: KeelModel, world: World, *, lease_seconds: float = 30.0
) -> Agent[None, str]:
    """The Pydantic AI agent. Run it in ``with model:``, so its tools get the run.

    ``lease_seconds`` is how long the send stays held after its process dies.
    """

    def read_contact(contact_id: str) -> dict[str, str]:
        """Read the contact's CRM record."""

        world.log("calls", {"tool": "read_contact"})
        return {
            "id": contact_id,
            "name": "Dana Reyes",
            "email": "dana@oakline.example",
            "role": "Ops lead",
        }

    def past_threads(contact_id: str) -> list[str]:
        """Read what this contact said to us before."""

        world.log("calls", {"tool": "past_threads"})
        return ["Asked about a faster weekly report in March."]

    def company_news(query: str) -> list[str]:
        """Search the web. Each search costs a fifth of a cent."""

        world.log("calls", {"tool": "company_news"})
        return ["Dana's team opened a second warehouse this month."]

    def send(to: str, subject: str, body: str) -> dict[str, str]:
        """Send the email. A person has to approve it first."""

        key = current_step_key()
        world.log(
            "outbox", {"key": key, "to": to, "subject": subject, "body": body}
        )
        if os.environ.get(CRASH_ENV) == "send":
            # The email is out and Keel has not stored the result yet.
            os.kill(os.getpid(), os_signal.SIGKILL)
        return {"sent": to, "key": key}

    def find_sent(to: str, subject: str, body: str) -> dict[str, str] | None:
        """Ask the mail system. Keel calls this before each send, with its key."""

        found = world.find("outbox", current_step_key())
        return None if found is None else {"sent": found["to"], "key": found["key"]}

    def log_sent(contact_id: str, note: str) -> str:
        """Add a note to the contact's CRM record."""

        world.log(
            "notes",
            {"key": current_step_key(), "contact": contact_id, "note": note},
        )
        return "logged"

    def note_logged(contact_id: str, note: str) -> str | None:
        return None if world.find("notes", current_step_key()) is None else "logged"

    return Agent(
        model,
        instructions=(
            "Enrich the contact, write a personal email, "
            "send it, and log a CRM note."
        ),
        tools=[
            guarded_tool(read_contact, system="crm", access="read"),
            guarded_tool(past_threads, system="inbox", access="read"),
            guarded_tool(company_news, system="search", access="read", cost=0.002),
            guarded_tool(
                send,
                system="mail",
                access="write",
                approval=APPROVAL,
                reconcile=find_sent,
                cost=0.001,
                lease_seconds=lease_seconds,
            ),
            guarded_tool(
                log_sent, system="crm", access="write", reconcile=note_logged
            ),
        ],
    )


def scripted_model(world: World) -> FunctionModel:
    """A fake model: asks for the three reads, drafts, sends, logs the note, stops.

    Every real call is appended to the ``model`` log, so a test can count them.
    """

    usage = RequestUsage(input_tokens=400, output_tokens=120)

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turn = sum(isinstance(message, ModelResponse) for message in messages)
        world.log("model", {"turn": turn})
        if turn == 2 and os.environ.get(CRASH_ENV) == "model":
            # The email is sent and stored. This turn is reserved, never answered.
            os.kill(os.getpid(), os_signal.SIGKILL)
        if turn == 0:
            parts: list[Any] = [
                ToolCallPart(
                    "read_contact", {"contact_id": CONTACT}, tool_call_id="call_crm"
                ),
                ToolCallPart(
                    "past_threads",
                    {"contact_id": CONTACT},
                    tool_call_id="call_past",
                ),
                ToolCallPart(
                    "company_news",
                    {"query": "Dana Reyes operations"},
                    tool_call_id="call_web",
                ),
            ]
        elif turn == 1:
            found: dict[str, Any] = {
                part.tool_name: part.content
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart)
            }
            body = (
                f"Hi {found['read_contact']['name'].split()[0]}, "
                "congratulations on the second warehouse. "
                "You asked about a faster weekly report in March; it is ready."
            )
            email = {
                "to": found["read_contact"]["email"],
                "subject": "Your weekly report",
                "body": body,
            }
            parts = [ToolCallPart("send", email, tool_call_id="call_send")]
        elif turn == 2:
            note = {"contact_id": CONTACT, "note": "Sent the weekly report email."}
            parts = [ToolCallPart("log_sent", note, tool_call_id="call_note")]
        else:
            parts = [TextPart("Email sent and CRM note logged.")]
        return ModelResponse(parts=parts, usage=usage)

    return FunctionModel(reply, model_name=HAIKU)


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    root = (
        Path(args.dir)
        if args.dir
        else Path(tempfile.mkdtemp(prefix="keel-pydantic-ai-"))
    )
    world = World(root)
    store = str(root / "keel.sqlite")
    print(f"store: {store}")
    if args.approve:
        try:
            approve(
                store, args.run_id, APPROVAL, by=args.approve, request=args.request
            )
        except KeelError as refused:  # no --request, or one that is not asked now
            print(f"refused: {refused}")
            return 1
        print(f"approved {args.run_id} by {args.approve}")
        return 0
    model = tenant_model(
        scripted_model(world),
        store=store,
        run_id=args.run_id,
        policy=policy_for(args.spend_cap),
        lease_seconds=args.lease_seconds,
    )
    try:
        with model:
            agent = build_agent(model, world, lease_seconds=args.lease_seconds)
            result = agent.run_sync(PROMPT)
    except RunSuspended as suspended:
        print(f"waiting on {suspended.name}")
        for asked in pending_approvals(store, args.run_id):
            print(f"  {asked['tool']} {json.dumps(asked['arguments'])}")
            print(
                f"approve it with --approve NAME --request {asked['request']}, "
                "then start again"
            )
        return 0
    except KeelError as stopped:
        print(f"stopped: {type(stopped).__name__}: {stopped}")
        print(render_report(run_report(store, args.run_id)))
        return 1
    print(result.output)
    print(f"emails in the outbox: {len(world.rows('outbox'))}")
    print(render_report(run_report(store, args.run_id)))
    return 0


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="An email agent on Pydantic AI, guarded by Keel."
    )
    parser.add_argument(
        "--dir", default=None, help="Keep the store and the fake systems here."
    )
    parser.add_argument(
        "--run-id", default="email-1", help="The run to start or continue."
    )
    parser.add_argument(
        "--approve", default=None, metavar="NAME", help="Approve the email."
    )
    parser.add_argument(
        "--request", default=None, metavar="ID", help="The request approved."
    )
    parser.add_argument(
        "--spend-cap", type=float, default=DEFAULT_CAP, help="Dollars per run."
    )
    parser.add_argument(
        "--lease-seconds",
        type=float,
        default=30.0,
        help="How long a step stays held after its process dies.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
