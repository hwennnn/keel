"""Fake HR, account, ticket, and chat systems for the guarantee scenario tests.

Each system keeps its state in one JSON file, so a test can crash a
run in a child process, start it again, and then read what the system
really holds. Nothing here is part of the package. The tests use these
to check docs/guarantees.md against a multi-system run.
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
    """New hires by id. ``read_hire`` is a read. ``update_hire`` is a write."""

    def __init__(self, path: str | Path, hires: dict[str, dict[str, Any]] | None = None) -> None:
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

    def hire(self, hire_id: str) -> dict[str, Any]:
        """The stored record, without counting a call."""

        return dict(self._load()["hires"][hire_id])


class FakeTickets(_FileSystem):
    """Tickets in creation order. A repeated ``key`` returns the first ticket."""

    def __init__(self, path: str | Path) -> None:
        super().__init__(path, {"tickets": [], "calls": []})

    def create(self, title: str, *, key: str | None = None) -> dict[str, Any]:
        state = self._load()
        state["calls"].append(f"create:{title}")
        for ticket in state["tickets"]:
            if key is not None and ticket["key"] == key:
                self._save(state)
                return dict(ticket)
        ticket = {"id": f"T-{len(state['tickets']) + 1}", "title": title, "key": key}
        state["tickets"].append(ticket)
        self._save(state)
        return dict(ticket)

    def tickets(self) -> list[dict[str, Any]]:
        return [dict(ticket) for ticket in self._load()["tickets"]]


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


class FakeAccounts(_FileSystem):
    """Accounts in creation order. Create does not dedupe; ``find`` searches by ``ref``.

    This is the system a reconcile hook is for: a repeated create makes
    a second account, but the caller can look up what it wrote before.
    """

    def __init__(self, path: str | Path) -> None:
        super().__init__(path, {"accounts": [], "calls": []})

    def create(self, email: str, *, ref: str) -> dict[str, Any]:
        state = self._load()
        state["calls"].append(f"create:{email}")
        account = {"id": f"A-{len(state['accounts']) + 1}", "email": email, "ref": ref}
        state["accounts"].append(account)
        self._save(state)
        return dict(account)

    def find(self, ref: str) -> dict[str, Any] | None:
        state = self._load()
        state["calls"].append(f"find:{ref}")
        self._save(state)
        for account in state["accounts"]:
            if account["ref"] == ref:
                return dict(account)
        return None

    def accounts(self) -> list[dict[str, Any]]:
        return [dict(account) for account in self._load()["accounts"]]
