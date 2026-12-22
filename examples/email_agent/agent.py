"""The email agent: its tools, its model, its steps, and one call that runs it.

``follow_up`` is the whole program. Call it with a contact; call it again with the
same contact and it goes on from where the run stopped. It returns ``waiting`` while
a person has not reviewed the draft.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from examples.email_agent.systems import CONTACTS, Systems
from keel import (
    Policy,
    Retry,
    RunResult,
    Step,
    StepInput,
    Tool,
    current_step_key,
    run,
)
from keel.runtime.tasks import Call, TaskFn
from keel.store.db import Store

DAY = 24 * 3600
CALL_COST = 0.02  # what one call of the drafting model costs

# Who reviews each tenant's emails.
REVIEWERS = {"north": "sam", "south": "lee", "trial": "kim"}

# The mock CRM, inbox, search and mail. ``follow_up`` points it at the run's store.
SYSTEMS = Systems.beside("agent.sqlite")


# region tools
def read_contact(input: dict) -> dict:
    return SYSTEMS.contact(input["contact"])


def past_threads(input: dict) -> dict:
    return {"threads": SYSTEMS.threads(input["contact"])}


def company_news(prior: dict) -> dict:
    return {"news": SYSTEMS.news(prior["contact"]["company"])}


def log_draft(prior: dict) -> dict:  # a CRM note, so the reviewer sees the draft
    text = f"Draft: {draft(prior)['subject']}"
    return SYSTEMS.add_note(prior["contact"]["id"], text, key=current_step_key())


def send(prior: dict) -> dict:
    # The reference is the same string on every retry and restart.
    return SYSTEMS.send(
        prior["contact"]["email"], **draft(prior), reference=current_step_key()
    )


def find_sent(prior: dict) -> dict | None:  # asked before send runs again
    return SYSTEMS.find_sent(current_step_key())


def verify(prior: dict) -> list[str]:  # a check: reads the real system
    found = SYSTEMS.sent(reference=prior["send"]["reference"])
    if len(found) == 1:
        return []
    return [f"{prior['contact']['email']} got {len(found)} emails"]


# endregion


# region model
def model(step: StepInput) -> str:
    """Stands in for a model call. It drafts the email; code decides the rest."""

    contact, news = step.prior["contact"], step.prior["research"]["news"]
    threads = step.prior["history"]["threads"]
    opener = f"following up on {threads[-1]}." if threads else f"I saw that {news}"
    body = f"Hi {contact['name']}, {opener} Happy to help if it is useful."
    return json.dumps(
        {"subject": f"A quick note for {contact['name']}", "body": body}
    )


def draft(prior: dict) -> dict:
    return json.loads(prior["draft"]["text"])


def first_contact(prior: dict) -> bool:
    return not prior["history"]["threads"]


# endregion

# region steps
STEPS = (
    Step("contact", tool="read_contact", system="crm", access="read"),
    Step("history", tool="past_threads", system="inbox", access="read"),
    Step("research", tool="company_news", system="search", access="read"),
    Step(
        "draft", prompt="Write a short, personal follow-up from what you gathered."
    ),
    Step("log_draft", tool="log_draft", system="crm"),
    # A person decides within two days. A deny stops the run here: nothing is sent.
    Step("review", approval=True, when=first_contact, timeout=2 * DAY),
    # The send must happen once.
    Step("send", tool="send", system="mail", retry=Retry(max_attempts=2)),
    Step("verify", tool="verify", system="mail", access="read", check=True),
)
TOOLS = (
    Tool("read_contact", read_contact),
    Tool("past_threads", past_threads),
    Tool("company_news", company_news),
    Tool("log_draft", log_draft),
    Tool("send", send, reconcile=find_sent),  # asked first: did this email go out?
    Tool("verify", verify),
)
# endregion

# region run
# The run cap, the allow list and each tenant's grants and cap.
POLICY_FILE = Path(__file__).with_name("policy.json")
POLICY = Policy.from_file(POLICY_FILE)


def follow_up(
    contact: str | None,
    store: str | Path = "agent.sqlite",
    *,
    run_id: str | None = None,
    tenant: str | None = None,
    systems: Systems | None = None,
    model: Callable[[StepInput], str] = model,
    lease_seconds: float = 30.0,
) -> RunResult:
    """Start the follow-up email to ``contact``, or go on with it."""

    global SYSTEMS
    SYSTEMS = systems or Systems.beside(store)
    if not Path(store).exists():
        Store(str(store)).close()  # with a policy, run() does not create the store
    return run(
        name="follow_up",
        goal="Write a personal follow-up email to the contact",
        steps=STEPS,
        tools=TOOLS,
        model=model,
        call_cost=CALL_COST,
        store=str(store),
        run_id=run_id or f"email-{contact}",
        # None goes on with a stored run
        input={"contact": contact} if contact else None,
        tenant_id=tenant or CONTACTS[contact or ""]["tenant"],
        policy=POLICY,
        lease_seconds=lease_seconds,
    )


# endregion


def email_task() -> TaskFn:
    """The task ``keel serve`` runs, with ``{"contact": "ana"}`` as the input."""

    def execute(call: Call) -> RunResult:
        contact = call.input.get("contact")
        return follow_up(
            str(contact) if contact else None,
            call.store,
            run_id=call.run_id,
            tenant=call.tenant,  # a run that goes on keeps its first tenant
            lease_seconds=call.lease_seconds,
        )

    return execute


# ``keel serve --app examples.email_agent:TASKS``
TASKS: dict[str, TaskFn] = {"follow_up": email_task()}
