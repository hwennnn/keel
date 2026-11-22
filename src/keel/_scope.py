"""Task-local tables for leases a worker still holds.

A ContextVar copies its value into a new thread or asyncio task. The
copy is the same dict, so a child would see and release the parent's
claims. The first use in a new thread or task starts an empty table.
Entries stay until that same task releases them.

The stamp is an object owned by the live thread or task, not
``id()`` or ``get_ident()``. Those numbers are reused after the owner
dies. A context kept from the dead owner must not match the new one.
"""

from __future__ import annotations

import asyncio
import threading
import weakref
from contextvars import ContextVar
from typing import TypeVar

K = TypeVar("K")
V = TypeVar("V")

# The live thread or task is the key. When it dies the entry goes away.
# The sentinel object stays reachable only from a context that copied it.
_SENTINELS: weakref.WeakKeyDictionary[object, object] = weakref.WeakKeyDictionary()
# Tests inject a recycled ``id()`` here. Production leaves this unset and
# keys the stamp on the owner object, not on ``id(owner)``.
_FORCED_STAMP_KEY: object | None = None


def _owner() -> object:
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    if task is not None:
        return task
    return threading.current_thread()


def _stamp_key() -> object:
    """The identity of this thread or task.

    The owner object, not ``id(owner)``. A test may inject a recycled
    id. An ``id()`` return would then collide with the dead owner's stamp.
    """

    if _FORCED_STAMP_KEY is not None:
        return _FORCED_STAMP_KEY
    return _owner()


def _scope() -> object:
    if _FORCED_STAMP_KEY is not None:
        return _FORCED_STAMP_KEY
    owner = _stamp_key()
    sentinel = _SENTINELS.get(owner)
    if sentinel is None:
        sentinel = object()
        _SENTINELS[owner] = sentinel
    return sentinel


def local_table(
    data: ContextVar[dict[K, V] | None], stamp: ContextVar[object | None]
) -> dict[K, V]:
    """The table for this thread and task. A new task does not inherit one."""

    scope = _scope()
    table = data.get()
    if stamp.get() is not scope or table is None:
        fresh: dict[K, V] = {}
        stamp.set(scope)
        data.set(fresh)
        return fresh
    return table
