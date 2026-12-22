"""Fake HR, ticket, account, and chat systems for the onboarding demo.

Each system keeps its state in one JSON file and logs every call it
serves, so the demo can show what really happened in each system after
the run. None of them opens a socket. In a real deployment each class
would be a thin client for the HR system, the IT ticket queue, the
identity provider, and team chat.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class _FileSystem:
    def __init__(self, path: str | Path, empty: dict[str, Any]) -> None:
        self.path = Path(path)
        if not self.path.exists():
            self._save(empty)

    def _load(self) -> dict[str, Any]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, state: dict[str, Any]) -> None:
        self.path.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")

    def calls(self) -> list[str]:
        """Every read and write this system served, in order."""

        return list(self._load()["calls"])


class FakeHR(_FileSystem):
    """New hires by id. ``read_hire`` is a read."""

    def __init__(
        self, path: str | Path, hires: dict[str, dict[str, Any]] | None = None
    ) -> None:
        super().__init__(path, {"hires": hires or {}, "calls": []})

    def read_hire(self, hire_id: str) -> dict[str, Any]:
        state = self._load()
        state["calls"].append(f"read:{hire_id}")
        self._save(state)
        return dict(state["hires"][hire_id])

    def update_hire(self, hire_id: str, **fields: Any) -> dict[str, Any]:
        state = self._load()
        state["calls"].append(f"write:{hire_id}")
        state["hires"][hire_id].update(fields)
        self._save(state)
        return dict(state["hires"][hire_id])


class FakeTickets(_FileSystem):
    """IT tickets in creation order. A repeated ``key`` returns the first ticket."""

    def __init__(self, path: str | Path) -> None:
        super().__init__(path, {"tickets": [], "calls": []})

    def create(self, title: str, *, key: str) -> dict[str, Any]:
        state = self._load()
        state["calls"].append(f"create:{title}")
        for ticket in state["tickets"]:
            if ticket["key"] == key:
                self._save(state)
                return dict(ticket)
        ticket = {
            "id": f"T-{len(state['tickets']) + 1}",
            "title": title,
            "key": key,
        }
        state["tickets"].append(ticket)
        self._save(state)
        return dict(ticket)

    def tickets(self) -> list[dict[str, Any]]:
        return [dict(ticket) for ticket in self._load()["tickets"]]


class FakeAccounts(_FileSystem):
    """Accounts, oldest first. ``create`` does not dedupe; ``find`` uses ``ref``.

    This is the system a reconcile hook is for: a repeated create makes
    a second account, but the caller can look up what it wrote before.
    Set ``lose_next_reply`` to commit the next create and then raise, the
    way a timeout looks to the caller when the server already wrote.
    """

    def __init__(self, path: str | Path) -> None:
        super().__init__(path, {"accounts": [], "calls": []})
        self.lose_next_reply = False

    def create(self, username: str, *, ref: str) -> dict[str, Any]:
        state = self._load()
        state["calls"].append(f"create:{username}")
        account = {
            "id": f"A-{len(state['accounts']) + 1}",
            "username": username,
            "ref": ref,
            "role": "member",
        }
        state["accounts"].append(account)
        self._save(state)
        if self.lose_next_reply:
            self.lose_next_reply = False
            raise TimeoutError("the account system did not answer in time")
        return dict(account)

    def find(self, ref: str) -> dict[str, Any] | None:
        state = self._load()
        state["calls"].append(f"find:{ref}")
        self._save(state)
        for account in state["accounts"]:
            if account["ref"] == ref:
                return dict(account)
        return None

    def grant(self, account_id: str, role: str) -> dict[str, Any]:
        state = self._load()
        state["calls"].append(f"grant:{account_id}:{role}")
        for account in state["accounts"]:
            if account["id"] == account_id:
                account["role"] = role
                self._save(state)
                return dict(account)
        raise KeyError(account_id)

    def accounts(self) -> list[dict[str, Any]]:
        return [dict(account) for account in self._load()["accounts"]]


class FakeChat(_FileSystem):
    """Messages in send order. Every send is delivered, even a repeat."""

    def __init__(self, path: str | Path) -> None:
        super().__init__(path, {"messages": [], "calls": []})

    def send(self, to: str, text: str) -> dict[str, Any]:
        state = self._load()
        state["calls"].append(f"send:{to}")
        message = {"to": to, "text": text}
        state["messages"].append(message)
        self._save(state)
        return dict(message)

    def messages(self) -> list[dict[str, Any]]:
        return [dict(message) for message in self._load()["messages"]]
