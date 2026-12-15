"""Errors a durable tool raises, and what their replay must be.

Each case is an error and its live ``str()`` and
``repr()``, which the replay must match exactly, and the ``except`` classes that must catch
the replay, as they catch the live error. ``tests/tools/test_replay.py`` runs each through
the store (``error_fields``, JSON, ``rebuild``), in this process and in a fresh one.

``text`` and ``shown`` are None where the live text differs between Python or library
versions; the test then compares the replay with the live error only.
"""

from __future__ import annotations

import concurrent.futures
import csv
import datetime
import decimal
import io
import json
import socket
import sqlite3
import ssl
import struct
import subprocess
import urllib.error
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Case:
    label: str
    make: Callable[[], BaseException]
    text: str | None
    shown: str | None
    # ``module:qualname`` of each class whose ``except`` must catch the replay.
    catches: tuple[str, ...]


def raised(fn: Callable[[], Any]) -> Callable[[], BaseException]:
    def make() -> BaseException:
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - the error is the case
            return exc
        raise AssertionError("the case did not raise")

    return make


def _integrity() -> None:
    db = sqlite3.connect(":memory:")
    try:
        db.execute("create table t(x unique)")
        db.execute("insert into t values(1)")
        db.execute("insert into t values(1)")
    finally:
        db.close()


def _operational() -> None:
    db = sqlite3.connect(":memory:")
    try:
        db.execute("select * from nope")
    finally:
        db.close()


def _chained() -> None:
    try:
        raise KeyError("k")
    except KeyError as exc:
        raise ValueError("bad input") from exc


def _pydantic(kind: str) -> Callable[[], BaseException]:
    def make() -> BaseException:
        import pydantic
        from pydantic_core import PydanticCustomError

        class Refund(pydantic.BaseModel):
            amount: int = pydantic.Field(gt=0)
            to: str

            @pydantic.field_validator("to")
            @classmethod
            def allowed(cls, value: str) -> str:
                if value.startswith("blocked"):
                    # pydantic's documented way to raise an error of your own type.
                    raise PydanticCustomError(
                        "recipient_blocked", "recipient {to} is blocked", {"to": value}
                    )
                if value.startswith("bad"):
                    raise ValueError("recipient not allowed")
                return value

        inputs: dict[str, Callable[[], Any]] = {
            "custom": lambda: Refund.model_validate({"amount": 1, "to": "blocked-9"}),
            "value_error": lambda: Refund.model_validate({"amount": 1, "to": "bad-1"}),
            "gt": lambda: Refund.model_validate({"amount": -1, "to": "a"}),
            "missing": lambda: Refund.model_validate({"amount": 5}),
            "json": lambda: Refund.model_validate_json('{"amount": "x", "to": 1}'),
            "json_invalid": lambda: Refund.model_validate_json("{bad"),
            "datetime_input": lambda: Refund.model_validate(
                {"amount": datetime.datetime(2026, 12, 20, 10, 0), "to": "a"}
            ),
            "type_adapter": lambda: pydantic.TypeAdapter(list[int]).validate_python(["x", 2]),
        }
        return raised(inputs[kind])()

    return make


_VALIDATION = ("builtins:ValueError",)

CASES: tuple[Case, ...] = (
    # Built-in errors.
    Case(
        "KeyError",
        lambda: KeyError("missing"),
        "'missing'",
        "KeyError('missing')",
        ("builtins:KeyError", "builtins:LookupError"),
    ),
    Case(
        "KeyError tuple",
        lambda: KeyError(("a", 1)),
        "('a', 1)",
        "KeyError(('a', 1))",
        ("builtins:KeyError",),
    ),
    Case("KeyError empty", lambda: KeyError(), "", "KeyError()", ("builtins:KeyError",)),
    Case(
        "LookupError",
        lambda: LookupError("no order A-1"),
        "no order A-1",
        "LookupError('no order A-1')",
        ("builtins:LookupError",),
    ),
    Case(
        "ValueError with a quoted token",
        lambda: ValueError("No such token: 'tok_1N3xyz'"),
        "No such token: 'tok_1N3xyz'",
        "ValueError(\"No such token: 'tok_1N3xyz'\")",
        ("builtins:ValueError",),
    ),
    Case(
        "ValueError from KeyError",
        raised(_chained),
        "bad input",
        "ValueError('bad input')",
        ("builtins:ValueError",),
    ),
    Case(
        "FileNotFoundError",
        raised(lambda: open("/nonexistent/keel-replay-x")),  # noqa: SIM115
        "[Errno 2] No such file or directory: '/nonexistent/keel-replay-x'",
        "FileNotFoundError(2, 'No such file or directory')",
        ("builtins:FileNotFoundError", "builtins:OSError"),
    ),
    Case(
        "OSError filename2",
        lambda: OSError(2, "No such file", "a.txt", None, "b.txt"),
        "[Errno 2] No such file: 'a.txt' -> 'b.txt'",
        "FileNotFoundError(2, 'No such file')",
        ("builtins:FileNotFoundError", "builtins:OSError"),
    ),
    Case(
        "JSONDecodeError",
        raised(lambda: json.loads("{bad")),
        "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
        "JSONDecodeError('Expecting property name enclosed in double quotes: line 1 column 2 "
        "(char 1)')",
        ("json.decoder:JSONDecodeError", "builtins:ValueError"),
    ),
    Case(
        "UnicodeDecodeError",
        raised(lambda: b"\xff\xfe\xfa".decode("utf-8")),
        "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
        "UnicodeDecodeError('utf-8', b'\\xff\\xfe\\xfa', 0, 1, 'invalid start byte')",
        ("builtins:UnicodeDecodeError", "builtins:ValueError"),
    ),
    Case(
        "UnicodeEncodeError",
        raised(lambda: "€".encode("ascii")),
        "'ascii' codec can't encode character '\\u20ac' in position 0: ordinal not in range(128)",
        "UnicodeEncodeError('ascii', '€', 0, 1, 'ordinal not in range(128)')",
        ("builtins:UnicodeEncodeError", "builtins:ValueError"),
    ),
    Case(
        "StopIteration",
        lambda: StopIteration(5),
        "5",
        "StopIteration(5)",
        ("builtins:StopIteration",),
    ),
    Case(
        "RecursionError",
        lambda: RecursionError("maximum recursion depth exceeded"),
        "maximum recursion depth exceeded",
        "RecursionError('maximum recursion depth exceeded')",
        ("builtins:RecursionError", "builtins:RuntimeError"),
    ),
    Case(
        "AttributeError",
        raised(lambda: object().nope),  # type: ignore[attr-defined]
        "'object' object has no attribute 'nope'",
        "AttributeError(\"'object' object has no attribute 'nope'\")",
        ("builtins:AttributeError",),
    ),
    Case(
        "ImportError",
        raised(lambda: __import__("no_such_mod_keel_xyz")),
        "No module named 'no_such_mod_keel_xyz'",
        "ModuleNotFoundError(\"No module named 'no_such_mod_keel_xyz'\")",
        ("builtins:ModuleNotFoundError", "builtins:ImportError"),
    ),
    Case(
        "AssertionError",
        lambda: AssertionError("nope"),
        "nope",
        "AssertionError('nope')",
        ("builtins:AssertionError",),
    ),
    Case(
        "SyntaxError",
        raised(lambda: compile("x = (", "f.py", "exec")),
        None,
        None,
        ("builtins:SyntaxError",),
    ),
    Case(
        "TimeoutError",
        lambda: TimeoutError("read timed out"),
        "read timed out",
        "TimeoutError('read timed out')",
        ("builtins:TimeoutError", "builtins:OSError"),
    ),
    # The standard library's own errors.
    Case(
        "sqlite3.OperationalError",
        raised(_operational),
        "no such table: nope",
        "OperationalError('no such table: nope')",
        ("sqlite3:OperationalError", "sqlite3:DatabaseError", "sqlite3:Error"),
    ),
    Case(
        "sqlite3.IntegrityError",
        raised(_integrity),
        "UNIQUE constraint failed: t.x",
        "IntegrityError('UNIQUE constraint failed: t.x')",
        ("sqlite3:IntegrityError", "sqlite3:Error"),
    ),
    Case(
        "socket.gaierror",
        lambda: socket.gaierror(8, "nodename nor servname provided"),
        "[Errno 8] nodename nor servname provided",
        "gaierror(8, 'nodename nor servname provided')",
        ("socket:gaierror", "builtins:OSError"),
    ),
    Case(
        "ssl.SSLCertVerificationError",
        lambda: ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] failed"),
        "[SSL: CERTIFICATE_VERIFY_FAILED] failed",
        "SSLCertVerificationError(1, '[SSL: CERTIFICATE_VERIFY_FAILED] failed')",
        ("ssl:SSLCertVerificationError", "ssl:SSLError", "builtins:ValueError"),
    ),
    Case(
        "decimal.InvalidOperation",
        raised(lambda: decimal.Decimal("x")),
        None,
        None,
        ("decimal:InvalidOperation", "builtins:ArithmeticError"),
    ),
    Case(
        "struct.error",
        raised(lambda: struct.unpack("i", b"x")),
        "unpack requires a buffer of 4 bytes",
        "error('unpack requires a buffer of 4 bytes')",
        ("struct:error",),
    ),
    Case("zlib.error", raised(lambda: zlib.decompress(b"xx")), None, None, ("zlib:error",)),
    Case(
        "asyncio.TimeoutError",
        lambda: TimeoutError(),
        "",
        "TimeoutError()",
        ("builtins:TimeoutError",),
    ),
    Case(
        "futures.TimeoutError",
        lambda: concurrent.futures.TimeoutError(),
        "",
        "TimeoutError()",
        ("builtins:TimeoutError",),
    ),
    Case(
        "csv.Error",
        raised(lambda: list(csv.reader(['a,"b'], strict=True))),
        None,
        None,
        ("_csv:Error",),
    ),
    Case(
        "urllib HTTPError",
        lambda: urllib.error.HTTPError(
            "https://x.example",
            404,
            "Not Found",
            {},  # type: ignore[arg-type]
            io.BytesIO(b"body"),
        ),
        "HTTP Error 404: Not Found",
        "<HTTPError 404: 'Not Found'>",
        ("urllib.error:HTTPError", "urllib.error:URLError", "builtins:OSError"),
    ),
    Case(
        "CalledProcessError",
        lambda: subprocess.CalledProcessError(1, ["git", "push"], output=b"o", stderr=b"e"),
        "Command '['git', 'push']' returned non-zero exit status 1.",
        "CalledProcessError(1, ['git', 'push'])",
        ("subprocess:CalledProcessError",),
    ),
    Case(
        "TimeoutExpired",
        lambda: subprocess.TimeoutExpired(["sleep", "9"], 1.5, output=b"x"),
        "Command '['sleep', '9']' timed out after 1.5 seconds",
        "TimeoutExpired(['sleep', '9'], 1.5)",
        ("subprocess:TimeoutExpired",),
    ),
    Case(
        "ExceptionGroup",
        lambda: ExceptionGroup("many", [ValueError("x"), KeyError("k")]),
        "many (2 sub-exceptions)",
        "ExceptionGroup('many', [ValueError('x'), KeyError('k')])",
        ("builtins:ExceptionGroup",),
    ),
    # Pydantic: every ValidationError, a custom error type among them.
    Case("ValidationError custom type", _pydantic("custom"), None, None, _VALIDATION),
    Case("ValidationError value_error", _pydantic("value_error"), None, None, _VALIDATION),
    Case("ValidationError greater_than", _pydantic("gt"), None, None, _VALIDATION),
    Case("ValidationError missing", _pydantic("missing"), None, None, _VALIDATION),
    Case("ValidationError json", _pydantic("json"), None, None, _VALIDATION),
    Case("ValidationError json_invalid", _pydantic("json_invalid"), None, None, _VALIDATION),
    Case("ValidationError datetime input", _pydantic("datetime_input"), None, None, _VALIDATION),
    Case("ValidationError TypeAdapter", _pydantic("type_adapter"), None, None, _VALIDATION),
)


# Errors of a class a tool imports inside itself: a resume in a fresh
# process has not loaded it. ``replay_lazypkg`` stands in for ``google.api_core``.
LAZY = (
    (
        "replay_lazypkg.errors",
        "NotFound",
        ("bucket gs://exports/A-1 not found",),
        "404 bucket gs://exports/A-1 not found",
        "NotFound('bucket gs://exports/A-1 not found')",
    ),
    (
        "replay_lazypkg.errors",
        "ApiError",
        (402, "card declined"),
        "[402] card declined",
        "ApiError(402, 'card declined')",
    ),
)
