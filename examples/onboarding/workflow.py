"""The onboarding workflow: its steps, its tools, and one call that runs it.

``onboard`` is the whole program, and it serves every hire: the hire id is the run's
input. Call it again with the same run id and it picks up where the run stopped:
finished steps replay from their checkpoints, the next step runs, and Keel hands
back the stored input. It returns ``waiting`` while the run waits on a person or
another system, and ``failed`` when the final check finds a system that disagrees.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from examples.onboarding.systems import FakeAccounts, FakeChat, FakeHR, FakeTickets
from keel import (
    Retry,
    Step,
    StepInput,
    Tool,
    current_credential,
    current_step_key,
    run,
)

TENANT = "example-co"
RUN_ID = "onboard-sam-lee"
HIRE_ID = "h-1"
HIRE = {
    "name": "Sam Lee",
    "username": "sam.lee",
    "manager": "m-9",
    "start": "2027-01-04",
}
DAY = 86400.0

# region credentials
# Each tenant's secrets, keyed by (tenant, system). In production this is a
# vault lookup. The token is handed to the tool for that step only, and it is
# never stored.
VAULT = {(TENANT, "hr"): "tok-exampleco-hr-4f9a1c"}


def resolve_credential(tenant: str, system: str) -> str:
    return VAULT[(tenant, system)]
    # endregion


# region steps
# What this run may touch. HR is read only. The others allow read and write.
GRANTS = {"hr:read", "tickets", "accounts", "chat"}

STEPS = (
    Step("read_hire", tool="read_hire", system="hr", access="read"),
    Step("open_ticket", tool="open_ticket", system="tickets"),
    # The account tool has a reconcile, so a lost reply may be followed by a retry.
    Step(
        "create_account",
        tool="create_account",
        system="accounts",
        retry=Retry(max_attempts=2),
    ),
    Step("laptop_shipped", wait=True, timeout=14 * DAY),
    Step("admin_ok", approval=True, timeout=3 * DAY),
    Step("grant_admin", tool="grant_admin", system="accounts"),
    Step("welcome", prompt="Write a one-line welcome for the new hire."),
    Step("notify_manager", tool="notify_manager", system="chat"),
    Step("verify", tool="verify", system="chat", access="read", check=True),
)
# endregion


@dataclass
class Config:
    """Deploy-time settings. ``"mgr"`` is the slip the check catches."""

    manager_field: str = "mgr"


@dataclass
class Systems:
    hr: FakeHR
    tickets: FakeTickets
    accounts: FakeAccounts
    chat: FakeChat

    @classmethod
    def at(
        cls, root: Path, *, hires: dict[str, dict[str, Any]] | None = None
    ) -> Systems:
        root.mkdir(parents=True, exist_ok=True)
        return cls(
            hr=FakeHR(root / "hr.json", hires),
            tickets=FakeTickets(root / "tickets.json"),
            accounts=FakeAccounts(root / "accounts.json"),
            chat=FakeChat(root / "chat.json"),
        )


# region model
def write_welcome(step: StepInput) -> str:
    """Stands in for the model. Pass a real client to ``run(model=...)`` instead."""

    first_name = step.prior["read_hire"]["name"].split()[0]
    return f"Welcome to Example Co, {first_name}! Your laptop is on its way."
    # endregion


def build_tools(systems: Systems, config: Config) -> tuple[Tool, ...]:
    # region read
    def read_hire(input: dict) -> dict:
        token = current_credential()  # example-co's HR token, for this step only
        # the run's input names the hire
        hire = systems.hr.read_hire(input["hire_id"])
        # A careless client echoes the header back. The runtime redacts it.
        return {**hire, "auth": f"Bearer {token}"}
        # endregion

    # region write
    def open_ticket(prior: dict) -> dict:
        title = f"Laptop for {prior['read_hire']['name']}"
        return systems.tickets.create(title, key=current_step_key())

    def create_account(prior: dict) -> dict:
        return systems.accounts.create(
            prior["read_hire"]["username"], ref=current_step_key()
        )

    def find_account(prior: dict) -> dict | None:
        # Runs before every call of create_account, under the same step key.
        return systems.accounts.find(current_step_key())
        # endregion

    # region act
    def grant_admin(prior: dict) -> dict:
        account = systems.accounts.grant(prior["create_account"]["id"], "admin")
        return {**account, "approved_by": prior["admin_ok"]["by"]}

    def notify_manager(prior: dict) -> dict:
        to = prior["read_hire"].get(config.manager_field, "nobody")
        return systems.chat.send(to, prior["welcome"]["text"])
        # endregion

    # region verify
    def verify(prior: dict) -> list[str]:
        """Read each real system. The model saying "done" does not count."""

        hire = prior["read_hire"]
        problems = []
        title = f"Laptop for {hire['name']}"
        if len([t for t in systems.tickets.tickets() if t["title"] == title]) != 1:
            problems.append("expected exactly one laptop ticket")
        mine = [
            a
            for a in systems.accounts.accounts()
            if a["username"] == hire["username"]
        ]
        if len(mine) != 1:
            problems.append(
                f"expected one account for {hire['username']}, found {len(mine)}"
            )
        elif mine[0]["role"] != "admin":
            problems.append("admin access was not granted")
        if not any(m["to"] == hire["manager"] for m in systems.chat.messages()):
            problems.append(f"manager {hire['manager']} was not messaged")
        return problems
        # endregion

    # region tools
    return (
        Tool("read_hire", read_hire),
        Tool("open_ticket", open_ticket),
        Tool("create_account", create_account, reconcile=find_account),
        Tool("grant_admin", grant_admin),
        Tool("notify_manager", notify_manager),
        Tool("verify", verify),
    )
    # endregion


# region onboard
def onboard(
    store: str,
    systems: Systems,
    config: Config,
    run_id: str = RUN_ID,
    hire_id: str | None = None,
):
    """Run onboarding once. The first call names the hire; a later call goes on."""

    return run(
        name="onboard",
        goal="Onboard a new hire at Example Co",
        steps=STEPS,
        tools=build_tools(systems, config),
        store=store,
        model=write_welcome,
        run_id=run_id,
        input={"hire_id": hire_id} if hire_id else None,
        spend_cap=1.0,
        call_cost=0.01,
        tool_allow=GRANTS,
        tenant_id=TENANT,
        credentials=resolve_credential,
    )
    # endregion
