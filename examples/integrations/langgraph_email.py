"""A LangGraph agent that enriches context and writes an email, with Keel under it.

LangGraph keeps the loop: the agent ``langchain.agents.create_agent`` builds on it
decides which tool runs next. Keel is the guardrail layer under it, through
``keel.integrations.langgraph``:

- ``guarded_model`` wraps the chat model, so each turn is reserved against the spend
  cap before the call, billed from the reply's token counts, and replayed after a
  crash;
- ``guarded_tool`` makes every tool, with a ``system`` and an ``access``, so an
  allow list refuses a tool before it runs, and a finished call replays and does not
  run again;
- ``approval=`` parks the run until a person approves the email;
- ``reconcile`` asks the mail system whether the email already went out, so it is
  sent once.

The agent reads a CRM record, past conversations and a web search, drafts an email,
waits for approval, sends it, and logs a CRM note. Everything is offline: the
systems are JSON files and the chat model is a scripted LangChain ``BaseChatModel``.

It needs LangGraph and LangChain's ``create_agent``, which are not installed with
Keel::

    pip install ".[langgraph]"
    python -m examples.integrations.langgraph_email

After a crash, call ``agent.invoke`` again with the same input and the same Keel
``run_id``. The graph runs from the top, every finished model turn and tool call
replays from the Keel store, and the first unfinished call is the first real one.
This graph has no LangGraph checkpointer. One works too: a tool call is keyed by the
model's tool-call id, so a graph that skips its finished nodes still finds each
call's step.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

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
from keel.integrations.langgraph import KeelModel, guarded_model, guarded_tool
from keel.spend.pricing import HAIKU

GOAL = "Write to contact c-17 about their renewal, send it, and log a note."
TENANT = "north"
APPROVAL = "review"
ALLOW = frozenset({"crm", "inbox:read", "search:read", "mail:write"})
SPEND_CAP = 0.50
TENANT_CAP = 5.00
SEARCH_COST = 0.02
EMAIL_COST = 0.001
ANSWER = "The email is sent and the note is logged."
# Set to a point's name to stop the process there, as a crash would. Tests use it.
CRASH_ENV = "KEEL_LANGGRAPH_CRASH"


# --- The fake world: three systems in JSON files, and a scripted chat model ---


class Systems:
    """A CRM, a web search and a mail system. Each keeps its rows in a file under
    ``folder``, so a second process sees what the first one wrote. ``calls`` lists
    every real call."""

    def __init__(self, folder: str | os.PathLike[str]) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def rows(self, name: str) -> list[dict[str, Any]]:
        path = self.folder / f"{name}.jsonl"
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]

    def add(self, name: str, row: dict[str, Any]) -> None:
        with open(self.folder / f"{name}.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def called(self, what: str) -> None:
        self.add("calls", {"call": what})

    def calls(self) -> list[str]:
        return [row["call"] for row in self.rows("calls")]

    def find(self, name: str, key: str) -> dict[str, Any] | None:
        return next((row for row in self.rows(name) if row["key"] == key), None)


def crash_here(point: str) -> None:
    """Die without cleanup when ``KEEL_LANGGRAPH_CRASH`` names ``point``."""

    if os.environ.get(CRASH_ENV, "") == point:
        os._exit(70)


# region fake
class ScriptedChat(BaseChatModel):
    """A fake chat model: the transcript's reply count chooses the reply.

    A restarted process therefore gets the same reply for the same turn. ``systems``
    logs each real call as ``model:{turn}``. ``turns`` replaces the email script.
    LangChain's own fakes do not fit here: they have no ``bind_tools``, which
    ``create_agent`` calls, and they reply from a list that starts again at its
    first reply in a new process.
    """

    systems: Any
    turns: list[AIMessage] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChat":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        turn = sum(isinstance(message, AIMessage) for message in messages)
        crash_here(f"before-model-{turn}")
        self.systems.called(f"model:{turn}")
        reply = (self.turns or _script())[turn]
        return ChatResult(generations=[ChatGeneration(message=reply)])


# endregion


def _script() -> list[AIMessage]:
    def reply(
        turn: int, text: str, *calls: tuple[str, dict[str, Any]]
    ) -> AIMessage:
        return AIMessage(
            content=text,
            tool_calls=[
                {"name": name, "args": args, "id": f"call-{turn}-{name}"}
                for name, args in calls
            ],
            usage_metadata={
                "input_tokens": 1200,
                "output_tokens": 300,
                "total_tokens": 1500,
            },
        )

    email = {
        "to": "ada@oakline.example",
        "subject": "Your renewal",
        "body": (
            "Hi Ada, last time you asked about seats. "
            "The new plan adds ten. Shall we talk?"
        ),
    }
    note = {"contact_id": "c-17", "note": "Sent the renewal email."}
    return [
        reply(
            0,
            "",
            ("read_contact", {"contact_id": "c-17"}),
            ("past_threads", {"contact_id": "c-17"}),
            ("company_news", {"query": "Example Co news"}),
        ),
        reply(1, "", ("send", email)),
        reply(2, "", ("log_sent", note)),
        reply(3, ANSWER),
    ]


# --- The agent: plain LangGraph, with Keel on the model and on each tool ---


def build_tools(systems: Systems, *, lease_seconds: float = 30.0) -> list[Any]:
    """The five tools. Each takes its run from the ``with guarded_model(...)`` block
    it is called in, and is keyed by the tool-call id the model gave the call."""

    def read_contact(contact_id: str) -> dict[str, str]:
        """Read one contact's CRM record."""
        systems.called("read_contact")
        return {
            "id": contact_id,
            "name": "Ada",
            "company": "Example Co",
            "plan": "team",
        }

    def past_threads(contact_id: str) -> list[str]:
        """Read the past conversations with one contact."""
        systems.called("past_threads")
        return ["Asked whether the plan can grow by ten seats."]

    def company_news(query: str) -> list[str]:
        """Search the web."""
        systems.called("company_news")
        return ["Example Co opened a second office."]

    def send(to: str, subject: str, body: str) -> dict[str, str]:
        """Send one email. A person has to approve it first."""
        key = current_step_key()
        systems.called("send")
        systems.add(
            "outbox", {"key": key, "to": to, "subject": subject, "body": body}
        )
        crash_here("after-send")
        return {"sent": key}

    def find_sent(to: str, subject: str, body: str) -> dict[str, str] | None:
        """Ask the mail system for this call's email. ``None``: never sent."""
        key = current_step_key()
        return {"sent": key} if systems.find("outbox", key) else None

    def log_sent(contact_id: str, note: str) -> dict[str, str]:
        """Add a note to one contact's CRM record."""
        key = current_step_key()
        systems.called("log_sent")
        systems.add("notes", {"key": key, "contact_id": contact_id, "note": note})
        return {"logged": key}

    def find_note(contact_id: str, note: str) -> dict[str, str] | None:
        key = current_step_key()
        return {"logged": key} if systems.find("notes", key) else None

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
            cost=EMAIL_COST,
            lease_seconds=lease_seconds,
        ),
        guarded_tool(log_sent, system="crm", access="write", reconcile=find_note),
    ]


def build_agent(
    systems: Systems,
    *,
    store: str,
    run_id: str,
    spend_cap: float = SPEND_CAP,
    allow: frozenset[str] = ALLOW,
    tenant_id: str = TENANT,
    tenant_cap: float = TENANT_CAP,
    lease_seconds: float = 30.0,
) -> tuple[Any, KeelModel]:
    """Build the LangGraph agent for one run, and return it with its guarded model.

    Call the agent inside ``with model:``.
    """

    model = guarded_model(
        ScriptedChat(systems=systems),
        store=store,
        run_id=run_id,
        spend_cap=spend_cap,
        tenant_id=tenant_id,
        policy=Policy(
            spend_cap=spend_cap, tools=allow, tenant_caps={tenant_id: tenant_cap}
        ),
        priced_as=HAIKU,
        lease_seconds=lease_seconds,
    )
    tools = build_tools(systems, lease_seconds=lease_seconds)
    return create_agent(model, tools), model


def start(
    systems: Systems,
    *,
    store: str,
    run_id: str,
    spend_cap: float = SPEND_CAP,
    allow: frozenset[str] = ALLOW,
    tenant_cap: float = TENANT_CAP,
    lease_seconds: float = 30.0,
) -> str:
    """Start the run, or start it again. Returns the answer, or ``waiting {name}``.

    Every start gives the graph the same input. What already finished replays from
    the store.
    """

    agent, model = build_agent(
        systems,
        store=store,
        run_id=run_id,
        spend_cap=spend_cap,
        allow=allow,
        tenant_cap=tenant_cap,
        lease_seconds=lease_seconds,
    )
    try:
        with model:
            state = agent.invoke({"messages": [("user", GOAL)]})
    except RunSuspended as waiting:
        return f"waiting {waiting.name}"
    return str(state["messages"][-1].content)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="The email agent on LangGraph, under Keel."
    )
    parser.add_argument(
        "--dir", default=None, help="Keep the store and the systems here."
    )
    parser.add_argument("--run-id", default="email-1")
    parser.add_argument("--spend-cap", type=float, default=SPEND_CAP)
    parser.add_argument("--lease-seconds", type=float, default=30.0)
    parser.add_argument("--once", action="store_true", help="One start, then exit.")
    parser.add_argument(
        "--approve", default=None, metavar="WHO", help="Approve the email."
    )
    parser.add_argument(
        "--request", default=None, metavar="ID", help="The request approved."
    )
    args = parser.parse_args(argv)
    folder = Path(args.dir or tempfile.mkdtemp(prefix="example-"))
    store = str(folder / "keel.sqlite")
    systems = Systems(folder / "systems")

    def go() -> str:
        return start(
            systems,
            store=store,
            run_id=args.run_id,
            spend_cap=args.spend_cap,
            lease_seconds=args.lease_seconds,
        )

    if args.approve:
        try:
            approve(
                store, args.run_id, APPROVAL, by=args.approve, request=args.request
            )
        except KeelError as refused:  # no --request, or one that is not asked now
            print(f"refused: {refused}")
            return 1
        print(f"approved by {args.approve}")
        return 0
    if args.once:
        print(go())
        return 0
    print(f"store: {store}")
    print(f"first start: {go()}")
    # each request has the call, its arguments and its id; a finished run has none
    for asked in pending_approvals(store, args.run_id):
        approve(
            store,
            args.run_id,
            APPROVAL,
            by="sam",
            request=asked["request"],
            note="Reads well",
        )
        print("sam approved the email")
        print(f"second start: {go()}")
    print(f"real calls: {', '.join(systems.calls())}")
    print(f"emails in the outbox: {len(systems.rows('outbox'))}")
    print()
    print(render_report(run_report(store, args.run_id)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
