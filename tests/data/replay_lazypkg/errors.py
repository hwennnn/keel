"""Errors shaped like ``google.api_core.exceptions``: ``str()`` is not ``args[0]``."""

from __future__ import annotations

from typing import Any


class GoogleAPICallError(Exception):
    """Shaped like google.api_core.exceptions.GoogleAPICallError: str is 'code message'."""

    code = 404

    def __init__(self, message: str, errors: Any = ()) -> None:
        super().__init__(message)
        self.message = message
        self.errors = list(errors)

    def __str__(self) -> str:
        return f"{self.code} {self.message}"


class NotFound(GoogleAPICallError):
    code = 404


class ApiError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(status, detail)
        self.status = status
        self.module = "billing"
        self.type_name = "card"

    def __str__(self) -> str:
        return f"[{self.status}] {self.args[1]}"
