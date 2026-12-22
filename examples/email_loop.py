"""The email agent: a tool loop you already have, with Keel added in a few lines.

The loop is a plain Anthropic Messages tool loop with a turn limit, and a tool name
the model made up goes back to it as an error. Keel changes nothing inside it.
``wrap_messages`` wraps the client, so each model turn is capped and stored.
``durable_tool`` wraps each tool, so each call is checked against the allow list and
stored. A paid search reserves its price against the cap first, a first contact's
email waits for a person's review, and ``send`` asks the mail server before it sends
again.

Everything is offline: ``FakeMessages`` plays back scripted turns as an Anthropic
client would, and the CRM, search and mail server are mocks. Swap it for
``anthropic.Anthropic()`` to use a real model. Run it from the repository root:

    python -m examples.email_loop             # four short runs, store deleted after
    python -m examples.email_loop --dir PATH  # keep the store for keel runs report
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from keel import (
    BudgetExceeded,
    FakeMessages,
    PermissionDenied,
    RunSuspended,
    ScriptedTurn,
    ToolCall,
    approve,
    current_step_key,
    pending_approvals,
    run_report,
)
from keel.testing import fake_clock

MODEL = "claude-haiku-5-5"
ROOT = Path(__file__).resolve().parents[1]

# The mock mail server's sent folder, one JSON line per email. ``main`` puts it
# beside the store, so a second process sees what the first one sent. It does not
# dedupe.
OUTBOX = Path("outbox.jsonl")
CRASH_AFTER_SEND = False  # set in the child process that dies right after sending


def outbox() -> list[dict]:
    return (
        [json.loads(line) for line in OUTBOX.read_text().splitlines()]
        if OUTBOX.exists()
        else []
    )


def mail_server(email: dict) -> None:
    with OUTBOX.open("a") as folder:
        folder.write(json.dumps(email) + "\n")
    if CRASH_AFTER_SEND:
        # the process dies: the mail server has the email, Keel has no result
        os._exit(1)


# region tools
def read_contact(contact: str) -> dict:
    return {"name": contact.title(), "email": f"{contact}@oakline.example"}


def past_threads(contact: str) -> list[str]:  # we wrote to ben before
    return ["intro call, May 2"] if contact == "ben" else []


def company_news(company: str) -> str:  # a paid news search: $0.01 a call
    return f"{company.title()} Studio opened a second office this month."


def send(to: str, subject: str, body: str) -> str:
    mail_server({"to": to, "subject": subject, "reference": current_step_key()})
    return "sent"


# asked before send runs again
def find_sent(to: str, subject: str, body: str) -> str | None:
    found = [
        email for email in outbox() if email["reference"] == current_step_key()
    ]
    return "sent" if found else None


# a person reviews these
def first_contact(to: str, subject: str, body: str) -> bool:
    return not past_threads(to.split("@")[0])


# endregion


# region loop
MAX_TURNS = 8


def agent_loop(client, contact: str) -> str:
    """Your loop, unchanged: call the model until it stops asking for tools."""

    messages: list = [
        {"role": "user", "content": f"Write a follow-up email to {contact}."}
    ]
    for _ in range(MAX_TURNS):
        response = client.messages.create(
            model=MODEL, max_tokens=1024, messages=messages, tools=TOOL_SPECS
        )
        if response.stop_reason != "tool_use":
            return response.content[0].text
        messages.append({"role": "assistant", "content": response.content})
        results = [
            call(block) for block in response.content if block.type == "tool_use"
        ]
        messages.append({"role": "user", "content": results})
    raise RuntimeError(f"no answer after {MAX_TURNS} turns")


def call(block) -> dict:
    """One tool call as a result block. An unknown name goes back as an error."""

    result = {"type": "tool_result", "tool_use_id": block.id}
    if block.name not in TOOLS:  # never run a name the model made up
        return {
            **result,
            "is_error": True,
            "content": f"unknown tool: {block.name}",
        }
    return {**result, "content": json.dumps(TOOLS[block.name](**block.input))}


# endregion


# region keel
from keel import Policy, durable_tool, wrap_messages

POLICY = Policy(
    spend_cap=0.05,  # dollars per run
    tools=frozenset({"crm", "inbox", "search", "mail"}),  # what any run may touch
    tenant_tools={
        "north": None,
        "trial": frozenset({"crm", "inbox", "search", "mail:read"}),
    },
)
TOOLS = {
    "read_contact": durable_tool(read_contact, system="crm", access="read"),
    "past_threads": durable_tool(past_threads, system="inbox", access="read"),
    "company_news": durable_tool(
        company_news, system="search", access="read", cost=0.01
    ),
    "send": durable_tool(
        send,
        system="mail",
        reconcile=find_sent,
        approval="review",
        approval_when=first_contact,
    ),
}


def follow_up(client, store: str, contact: str, tenant: str = "north") -> str:
    with wrap_messages(
        client,
        store=store,
        run_id=f"email-{contact}",
        tenant_id=tenant,
        spend_cap=0.05,
        policy=POLICY,
        max_turns=MAX_TURNS,
    ) as guarded:
        return agent_loop(guarded, contact)  # your loop, unchanged


# endregion


def _spec(name: str, description: str, **properties: str) -> dict:
    """One tool as the model sees it: each argument a required string, no others."""

    schema = {
        "type": "object",
        "properties": {
            key: {"type": "string", "description": text}
            for key, text in properties.items()
        },
        "required": list(properties),
        "additionalProperties": False,
    }
    return {"name": name, "description": description, "input_schema": schema}


TOOL_SPECS = [
    _spec(
        "read_contact",
        "Read one contact from the CRM.",
        contact="The contact's id.",
    ),
    _spec(
        "past_threads",
        "List our past emails with a contact.",
        contact="The contact's id.",
    ),
    _spec(
        "company_news",
        "Search for recent news about a company.",
        company="The company.",
    ),
    _spec(
        "send",
        "Send one email.",
        to="The address to send to.",
        subject="The subject line.",
        body="The email's text.",
    ),
]


def scripted(contact: str = "ana") -> FakeMessages:
    """Three turns a model might take: gather, send, then say it is done."""

    name = contact.title()
    body = (
        f"Hi {name}, I saw that Oakline Studio opened a second office this month."
    )
    email = {
        "to": f"{contact}@oakline.example",
        "subject": f"A quick note for {name}",
    }
    return FakeMessages(
        [
            ScriptedTurn(
                tool_calls=(
                    ToolCall(
                        "t1", "read_contact", json.dumps({"contact": contact})
                    ),
                    ToolCall(
                        "t2", "past_threads", json.dumps({"contact": contact})
                    ),
                    ToolCall(
                        "t3", "company_news", json.dumps({"company": "oakline"})
                    ),
                )
            ),
            ScriptedTurn(
                tool_calls=(
                    ToolCall("t4", "send", json.dumps({**email, "body": body})),
                )
            ),
            ScriptedTurn(content=f"Sent a follow-up to {name}."),
        ],
        model=MODEL,
    )


def stuck(contact: str) -> FakeMessages:
    """A model that asks for the same news again and again, like a looping agent."""

    again = ToolCall("t1", "company_news", json.dumps({"company": "oakline"}))
    return FakeMessages([ScriptedTurn(tool_calls=(again,))] * 20, model=MODEL)


def emails_to(contact: str) -> int:
    return sum(
        1 for email in outbox() if email["to"] == f"{contact}@oakline.example"
    )


def approval_crash_restart(store: str) -> None:
    print("ana, tenant north: a first contact, so the email waits for a person")
    try:
        follow_up(scripted("ana"), store, "ana")
    except RunSuspended as waiting:
        print(f"  waiting on {waiting.name}; emails sent: {emails_to('ana')}")
    (asked,) = pending_approvals(store, "email-ana")
    approve(
        store,
        "email-ana",
        "review",
        by="sam",
        request=asked["request"],
        note="good to go",
    )
    print("  sam approves, and a new process starts the run again")
    child = subprocess.run(
        [sys.executable, "-m", "examples.email_loop", "--crash-child", store],
        cwd=ROOT,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src")]),
        },
        check=False,
    )
    # it must die inside mail_server
    if child.returncode != 1 or emails_to("ana") != 1:
        raise RuntimeError(
            f"the crash child ended with {child.returncode}, not in the send"
        )
    print(
        "  it died right after the mail server took the email "
        f"(exit {child.returncode})"
    )
    again = scripted("ana")
    # Rather than wait out the dead process's 30-second lease, move Keel's clock on.
    with fake_clock() as clock:
        clock.advance(seconds=60)
        answer = follow_up(again, store, "ana")
    print(f"  started again: {answer}")
    print(f"  model calls: {len(again.calls)} (two turns came from the store)")
    print(f"  emails sent: {emails_to('ana')} (send asked the mail server first)")


def runaway(store: str) -> None:
    print(
        "gus, tenant north: the model keeps asking for the news, at $0.01 a search"
    )
    try:
        follow_up(stuck("gus"), store, "gus")
    except BudgetExceeded as err:
        spent, need, cap = (
            f"${err.spent:.2f}",
            f"${err.amount:.2f}",
            f"${err.limit:.2f}",
        )
        print(
            "  search refused: "
            f"{err.holder} spent {spent} of its {cap} cap; this one is {need}"
        )
    searches = run_report(store, "email-gus")["steps"]
    print(
        "  searches run: "
        f"{sum(1 for step in searches if step['name'].startswith('tool:'))}"
    )


def not_allowed(store: str) -> None:
    print("di, tenant trial: may read, not send")
    try:
        follow_up(scripted("di"), store, "di", tenant="trial")
    except PermissionDenied as err:
        print(
            "  send refused: "
            f"{err.system} {err.access} is not in tenant trial's tools"
        )
    print(f"  emails sent: {emails_to('di')}")


def record(store: str) -> None:
    report = run_report(store, "email-ana")
    print(
        "the record of email-ana: "
        f"{report['status']}, ${report['spend']['settled_usd']:.2f}"
    )
    for step in report["steps"]:
        print(f"  {step['kind']:<8} {step['name']:<24} {step['status']}")


def main(argv: list[str] | None = None) -> int:
    global OUTBOX, CRASH_AFTER_SEND
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--dir", default="", help="keep the store and the outbox here"
    )
    parser.add_argument("--crash-child", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.crash_child:  # go on with ana's run, and die right after the send
        OUTBOX, CRASH_AFTER_SEND = (
            Path(args.crash_child).with_name("outbox.jsonl"),
            True,
        )
        follow_up(scripted("ana"), args.crash_child, "ana")
        return 0
    with tempfile.TemporaryDirectory() as scratch:
        # Absolute, because the crash child runs with another working directory.
        folder = Path(args.dir or scratch).resolve()
        store = str(folder / "agent.sqlite")
        # these run ids are finished there, so nothing would happen
        if Path(store).exists():
            print(
                f"{store} already holds these runs. "
                f"Delete {folder} or pass another --dir."
            )
            return 1
        folder.mkdir(parents=True, exist_ok=True)
        OUTBOX = folder / "outbox.jsonl"
        approval_crash_restart(store)
        runaway(store)
        not_allowed(store)
        record(store)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
