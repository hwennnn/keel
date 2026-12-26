"""Every public error comes back from another process, and from ``copy``, as it was raised."""

from __future__ import annotations

import copy
import inspect
import json
import multiprocessing
import pickle
import sqlite3
import threading
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pytest

import keel
from keel import BudgetExceeded, KeelError, MissingExtra, ReplayedError, StepMismatch
from keel.errors import AsyncFunctionError
from keel.runtime.stored_errors import error_fields, rebuild
from keel.store.names import SqliteRefused, SqliteUnavailable

_PUBLIC = sorted(
    name
    for name in keel.__all__
    if isinstance(getattr(keel, name), type) and issubclass(getattr(keel, name), KeelError)
)
# A value for each constructor argument, by its annotation: a new kind of argument needs a row.
_VALUES: dict[str, Any] = {
    "str": "text",
    "str | None": "other",
    "int": 3,
    "bool": True,
    "float | None": 0.5,
    "list[str]": ["one", "two"],
    "list[str] | None": ["one"],
    "Sequence[str]": ("one", "two"),
    "list[tuple[str, str, str]] | None": [("s", "mail", "write")],
    "tuple[str, str] | None": ("north", "south"),
    "BaseException | None": ValueError("the provider said no"),
}


def _error(name: str, every: bool) -> KeelError:
    """The public error ``name``, with its required arguments only or with ``every`` one."""

    kind = getattr(keel, name)
    if not inspect.isfunction(kind.__init__):
        made = kind("what happened")
    else:
        args, named = [], {}
        for one in list(inspect.signature(kind.__init__).parameters.values())[1:]:
            if every or one.default is one.empty:
                value = _VALUES[one.annotation]
                if one.kind is one.KEYWORD_ONLY:
                    named[one.name] = value
                else:
                    args.append(value)
        made = kind(*args, **named)
    made.add_note("a note")
    return made


def _fields(err: BaseException) -> set[str]:
    # ``hasattr``: an ``OSError`` lists ``characters_written`` and raises when it has none.
    names = {name for name in dir(err) if not name.startswith("_") and hasattr(err, name)}
    return {name for name in names if not callable(getattr(err, name))}


def _seen(err: BaseException) -> dict[str, Any]:
    """What a caller can read of an error: its type, texts, notes and public attributes."""

    found = {name: getattr(err, name) for name in sorted(_fields(err))}
    return {
        "type": type(err),
        "str": str(err),
        "repr": repr(err),
        "notes": err.__notes__,
        **{
            name: (type(value), str(value)) if isinstance(value, BaseException) else value
            for name, value in found.items()
        },
    }


def _raise(name: str, every: bool) -> None:
    raise _error(name, every)


@pytest.mark.parametrize("every", [False, True], ids=["required", "every-argument"])
@pytest.mark.parametrize("name", _PUBLIC)
def test_a_public_error_comes_back_the_same(name: str, every: bool) -> None:
    err = _error(name, every)
    assert _seen(copy.copy(err)) == _seen(err)
    assert _seen(copy.deepcopy(err)) == _seen(err)
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        back = pickle.loads(pickle.dumps(err, protocol))
        assert _seen(back) == _seen(err)
    assert _seen(pickle.loads(pickle.dumps(back))) == _seen(err)  # Sent on by a second process.


@pytest.mark.parametrize("name", _PUBLIC)
def test_a_public_error_a_tool_replays_has_every_field_of_the_live_one(name: str) -> None:
    err = _error(name, True)
    back = rebuild(json.loads(json.dumps(error_fields(err))))
    assert (type(back), str(back)) == (type(err), str(err))
    assert _fields(err) <= _fields(back)


def test_a_process_pool_hands_back_the_error_its_worker_raised() -> None:
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        sent = {name: pool.submit(_raise, name, True) for name in _PUBLIC}
        for name, future in sent.items():
            assert _seen(future.exception(timeout=50)) == _seen(_error(name, True)), name


def test_a_store_error_is_still_the_drivers_after_the_trip() -> None:
    busy = SqliteUnavailable("s.sqlite", 30.0, ValueError("locked"))
    full = SqliteRefused("s.sqlite", "the disk is full", sqlite3.OperationalError("full"))
    for err in (busy, full):
        back = pickle.loads(pickle.dumps(err))
        assert type(back) is type(err)
        assert isinstance(back, sqlite3.OperationalError)
        assert (str(back), back.store, back.waited) == (str(err), err.store, err.waited)


class _Provider(Exception):
    """A provider's error, which holds the request it answered."""

    request: object = None


def test_what_cannot_or_must_not_be_sent_stays_and_the_error_comes_back() -> None:
    held = _Provider("status 500")
    held.request = {"headers": object()}
    refused = BudgetExceeded("over the cap", provider_error=held, limit=2.0)
    refused.client = threading.Lock()  # type: ignore[attr-defined]
    refused._keel_refused = ("s.sqlite", "r")  # type: ignore[attr-defined]
    back = pickle.loads(pickle.dumps(refused))
    assert (type(back), str(back), back.limit) == (BudgetExceeded, "over the cap", 2.0)
    assert back.provider_error is None
    held.request = [held.args]
    held.request.append(held.request)  # A list that holds itself has no end to look at.
    assert pickle.loads(pickle.dumps(refused)).provider_error is None
    assert back.client is None
    # The call a cap refused is known by the open store it was made on, which is not there.
    assert getattr(back, "_keel_refused", None) is None
    # A copy in the same process keeps all of it.
    for same in (copy.copy(refused), copy.deepcopy(refused)):
        assert same.client is refused.client  # type: ignore[attr-defined]
        assert str(same.provider_error) == "status 500"


def test_a_providers_api_key_is_not_in_what_is_sent() -> None:
    openai, httpx = pytest.importorskip("openai"), pytest.importorskip("httpx")
    request = httpx.Request("POST", "https://x.invalid", headers={"authorization": "sk-hidden"})
    answer = httpx.Response(429, request=request)
    for held in (
        openai.APITimeoutError(request),
        openai.APIConnectionError(request=request),
        openai.RateLimitError("slow down", response=answer, body=None),
    ):
        sent = pickle.dumps(BudgetExceeded("over the cap", provider_error=held))
        assert b"sk-hidden" not in sent
        assert str(pickle.loads(sent)) == "over the cap"


def test_an_error_whose_class_the_reader_cannot_find_is_read_as_the_nearest_one() -> None:
    class Mine(StepMismatch):
        def __str__(self) -> str:
            return "said by a class made inside a function"

    err = Mine("r", "plan")
    back = pickle.loads(pickle.dumps(err))
    assert (type(back), str(back)) == (StepMismatch, str(err))
    assert (back.run_id, back.step, back.billed) == ("r", "plan", False)
    assert type(copy.copy(err)) is type(copy.deepcopy(err)) is Mine
    replayed = type("Gone", (ReplayedError, ValueError), {})("Gone", "it broke", "gone_module")
    back = pickle.loads(pickle.dumps(replayed))
    assert (type(back), str(back), back.type_name) == (ReplayedError, "it broke", "Gone")


def test_an_argument_that_cannot_be_sent_is_sent_as_the_text() -> None:
    err = AsyncFunctionError(threading.Lock())
    assert pickle.loads(pickle.dumps(err)).args == (str(err),)


def test_what_a_builtin_base_keeps_comes_back() -> None:
    err = MissingExtra("postgres", "A Postgres store")
    err.name = "psycopg"
    for back in (pickle.loads(pickle.dumps(err)), copy.copy(err), copy.deepcopy(err)):
        assert (back.msg, back.name, back.extra) == (str(err), "psycopg", "postgres")
