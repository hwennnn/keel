"""An agent that gathers context and writes a follow-up email, offline, with Keel's guardrails.

The agent reads a contact from the CRM, their past conversations from the inbox and their
company from a search, has a model draft a personal email, saves the draft as a CRM note,
asks a person to review it when we have never written to the contact before, sends it and
checks it went out once. Keel adds the guardrails: a spend cap for the run and for the
tenant, an allow list of the systems the agent may read or write, a recorded
review with a deadline, a send that is not repeated after a crash or a lost reply
(``reconcile``), a denied review that stops the run before anything is sent, and a record of
every step.

Every system is a mock and the model is a function, so nothing opens a socket or reads a
key. Run it from the repository root:

    python -m examples.email_agent                             # five contacts, five guardrails
    python -m examples.email_agent.demo --store demo.sqlite    # fill a store with many runs
    KEEL_POLICY=examples/email_agent/policy.json \\
        keel serve --store demo.sqlite --app examples.email_agent:TASKS --port 8765

Then open ``http://127.0.0.1:8765/`` for the dashboard.

``agent.py`` is the program: the tools, the model, the steps and ``follow_up``.
``systems.py`` holds the mock systems. ``__main__.py`` is the five-contact story, and
``demo.py`` fills a store with runs in every state.
"""

from examples.email_agent.agent import (
    CALL_COST,
    POLICY,
    POLICY_FILE,
    REVIEWERS,
    STEPS,
    TASKS,
    TOOLS,
    email_task,
    follow_up,
    model,
)
from examples.email_agent.systems import CONTACTS, MailDown, Systems, email_of

__all__ = [
    "CALL_COST",
    "CONTACTS",
    "POLICY",
    "POLICY_FILE",
    "REVIEWERS",
    "STEPS",
    "TASKS",
    "TOOLS",
    "MailDown",
    "Systems",
    "email_of",
    "email_task",
    "follow_up",
    "model",
]
