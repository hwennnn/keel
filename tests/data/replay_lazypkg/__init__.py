"""A client library a tool imports inside itself, as ``google.api_core`` is: a resume in a fresh
process has not loaded it. Its ``__getattr__`` imports a submodule on first use, as many
packages do; a replay must never call it."""

from __future__ import annotations

import importlib
from typing import Any

LOOKED_UP: list[str] = []


def __getattr__(name: str) -> Any:
    LOOKED_UP.append(name)
    if name == "errors":
        return importlib.import_module(f"{__name__}.errors")
    raise AttributeError(name)
