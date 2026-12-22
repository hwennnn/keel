"""Mock CRM, inbox, search and mail systems for the email agent.

Nothing here opens a socket. The records are fictional and fixed in this file. What
the agent writes (CRM notes, sent emails) is kept in one JSON file, so a second
process sees what the first one did, the way a real system would after a crash.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

# The CRM's contacts, by id. Each belongs to one tenant.
CONTACTS: dict[str, dict[str, str]] = {
    "ana": {"name": "Ana", "company": "oakline", "tenant": "north"},
    "ben": {"name": "Ben", "company": "tidewater", "tenant": "north"},
    "cy": {"name": "Cy", "company": "saltbox", "tenant": "north"},
    "di": {"name": "Di", "company": "fernhill", "tenant": "trial"},
    "ed": {"name": "Ed", "company": "larkspur", "tenant": "north"},
    "fay": {"name": "Fay", "company": "riverbend", "tenant": "south"},
    "gus": {"name": "Gus", "company": "quietpine", "tenant": "south"},
    "hal": {"name": "Hal", "company": "fieldnote", "tenant": "south"},
    "ida": {"name": "Ida", "company": "saltmarsh", "tenant": "south"},
    "jon": {"name": "Jon", "company": "lanternworks", "tenant": "south"},
    "kit": {"name": "Kit", "company": "cedarline", "tenant": "south"},
    "lou": {"name": "Lou", "company": "brightmill", "tenant": "south"},
    "mia": {"name": "Mia", "company": "northgate", "tenant": "south"},
    "nia": {"name": "Nia", "company": "pinecrest", "tenant": "south"},
    "oto": {"name": "Oto", "company": "marlow", "tenant": "south"},
    "quin": {"name": "Quin", "company": "harborview", "tenant": "south"},
}

# What we wrote to each contact before. A contact with no thread is a first contact.
THREADS: dict[str, list[str]] = {
    "ben": ["your May question about seats on the team plan"],
    "oto": ["the reporting page you asked about last month"],
}

# What the search finds for each company.
COMPANIES: dict[str, str] = {
    "oakline": "Oakline Studio opened a second office this month.",
    "tidewater": "Tidewater Clinic is hiring front-desk staff.",
    "saltbox": "Saltbox Bakery added weekend delivery.",
    "fernhill": "Fernhill Books started a reading club.",
    "larkspur": "Larkspur Gardens won a city design award.",
    "riverbend": "Riverbend Supply opened a second warehouse this month.",
    "quietpine": "Quiet Pine Studio won a regional design award.",
    "fieldnote": "Fieldnote Labs is hiring support staff in three countries.",
    "saltmarsh": "Saltmarsh Foods launched a new product line.",
    "lanternworks": "Lanternworks moved its head office last quarter.",
    "cedarline": "Cedarline Freight added a northern route.",
    "brightmill": "Brightmill celebrated its tenth year in business.",
    "northgate": "Northgate Clinics is merging two of its sites.",
    "pinecrest": "Pinecrest Cycles opened a repair workshop.",
    "marlow": "Marlow Print moved to a larger press.",
    "harborview": "Harborview Dental opened on Sundays.",
}

# One process writes the state file from several threads under ``keel serve``.
_LOCK = threading.RLock()


def email_of(contact: str) -> str:
    return f"{contact}@{CONTACTS[contact]['company']}.example"


class MailDown(ConnectionError):
    """The mail server refused the send."""


class Systems:
    """Every system the agent touches, as one object with one state file.

    ``on_call`` is called with the name of each call before it is served; the demo
    seeder uses it to move a fake clock, so steps take as long as a real call would.
    Set ``mail_down`` to make every send fail, ``lose_next_reply`` to make the next
    send go out and then time out, the way a lost reply looks to the caller, and
    ``crash_after_send`` to end the process right after the mail server took an
    email.
    """

    def __init__(
        self, root: str | Path, on_call: Callable[[str], None] | None = None
    ) -> None:
        self.root = Path(root)
        self.path = self.root / "systems.json"
        self.on_call = on_call
        self.mail_down = False
        self.lose_next_reply = False
        self.crash_after_send = False

    @classmethod
    def beside(
        cls, store: str | Path, on_call: Callable[[str], None] | None = None
    ) -> Systems:
        """The systems of ``store``: a folder next to it, ``<store>.systems``."""

        return cls(str(store) + ".systems", on_call)

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"notes": [], "sent": [], "calls": []}
        loaded: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))
        return loaded

    def _save(self, state: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(state, sort_keys=True, indent=1), encoding="utf-8"
        )

    def _called(self, name: str) -> dict[str, Any]:
        if self.on_call is not None:
            self.on_call(name)
        state = self._load()
        state["calls"].append(name)
        self._save(state)
        return state

    # Reads.

    def contact(self, contact: str) -> dict[str, str]:
        with _LOCK:
            self._called(f"crm.contact:{contact}")
        if contact not in CONTACTS:
            raise LookupError(f"the CRM has no contact {contact}")
        return {"id": contact, **CONTACTS[contact], "email": email_of(contact)}

    def threads(self, contact: str) -> list[str]:
        with _LOCK:
            self._called(f"inbox.threads:{contact}")
        return list(THREADS.get(contact, []))

    def news(self, company: str) -> str:
        with _LOCK:
            self._called(f"search.news:{company}")
        return COMPANIES.get(company, "")

    def sent(self, reference: str | None = None) -> list[dict[str, str]]:
        """Every email the mail server took, or only those under ``reference``."""

        rows = self._load()["sent"]
        return [
            dict(row)
            for row in rows
            if reference is None or row["reference"] == reference
        ]

    # Writes.

    def add_note(self, contact: str, text: str, *, key: str) -> dict[str, str]:
        """Add a note to the contact. A repeated ``key`` returns the first note."""

        with _LOCK:
            state = self._called(f"crm.note:{contact}")
            for note in state["notes"]:
                if note["key"] == key:
                    return {"note": note["note"], "contact": contact}
            note = {
                "note": f"n-{len(state['notes']) + 1}",
                "contact": contact,
                "text": text,
                "key": key,
            }
            state["notes"].append(note)
            self._save(state)
        return {"note": note["note"], "contact": contact}

    def send(
        self, to: str, subject: str, body: str, *, reference: str
    ) -> dict[str, str]:
        """Send one email. The mail server does not dedupe a repeated send."""

        with _LOCK:
            state = self._called(f"mail.send:{to}")
            if self.mail_down:
                raise MailDown("the mail server answered 503")
            row = {
                "to": to,
                "subject": subject,
                "body": body,
                "reference": reference,
            }
            state["sent"].append(row)
            self._save(state)
        if self.crash_after_send:
            os._exit(1)  # the process dies after the mail server took it
        if self.lose_next_reply:
            self.lose_next_reply = False
            raise TimeoutError("the mail server did not answer in time")
        return dict(row)

    def find_sent(self, reference: str) -> dict[str, str] | None:
        """The email sent under ``reference``, or None. A reconcile reads this."""

        with _LOCK:
            state = self._called(f"mail.find:{reference}")
        for row in state["sent"]:
            if row["reference"] == reference:
                return dict(row)
        return None

    # What happened, for tests and the demo.

    def notes(self, contact: str | None = None) -> list[dict[str, str]]:
        rows = self._load()["notes"]
        return [
            dict(row)
            for row in rows
            if contact is None or row["contact"] == contact
        ]

    def calls(self) -> list[str]:
        return list(self._load()["calls"])
