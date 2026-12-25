"""R7: the store loses a tenant's credentials and the registered keys, by exact value only.

A secret Keel never saw, or a ``KEEL_SECRET_ENV`` value, is stored as raised or produced and
masked on every way out, so a replay sees what the live call saw.
"""

from __future__ import annotations

import base64
import collections
import copy
import json
import random
import secrets as pysecrets
import string
import sys
import traceback
import types
import urllib.parse
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.fake_systems import FakeHR
from tests.secret_cases import (
    NEWER_KEY_SHAPES,
    ORDINARY_KEY_LOOKALIKES,
    SECRET_HEADERS,
    SK,
    cli,
    forget_all,
    generated,
    hr_run,
    opaque,
    page,
    provider_key,
    resolve,
    serving,
    store_text,
)
from tests.support import empty_store, store_case

from keel import (
    App,
    BudgetExceeded,
    FakeLLM,
    FakeMessages,
    Step,
    Tool,
    current_credential,
    durable_tool,
    render_report,
    run,
    run_report,
    start_run,
    wrap_async_messages,
    wrap_messages,
    wrap_openai,
)
from keel.llm.factory import provider_client
from keel.llm.retry import CallError
from keel.llm.types import Completion, CompletionRequest, ToolCall
from keel.runtime import credentials, tool_step
from keel.runtime.control import mark_failed
from keel.runtime.credentials import (
    CYCLE,
    REDACTED,
    TOO_DEEP,
    CredentialInError,
    env_secrets,
    known_secrets,
    public_message,
    remember_key,
    scrub,
    scrub_error,
    scrub_message,
    scrub_patterns,
    tool_credential,
)
from keel.runtime.secret_names import MASK, mask_for_approval, mask_secrets
from keel.runtime.stored_errors import stored_arg
from keel.spend.pricing import GPT5_MINI, HAIKU
from keel.store.db import Store
from keel.wrappers.client_keys import remember_client_keys
from keel.wrappers.store_layers import _without_secrets


@pytest.fixture(autouse=True)
def _own_state(monkeypatch: pytest.MonkeyPatch) -> None:
    forget_all(monkeypatch)
    for name in ("KEEL_SECRET_NAMES", "KEEL_SECRET_ENV", "KEEL_STORE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KEEL_OPERATORS", "")


TOKEN = "tok-HR-7d1e44"
ODD_TOKEN = "p@ss\"w\\ord'x/+="


def _b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode()


def _stored(store: str, run_id: str) -> str:
    """Every text the store holds for ``run_id``: rows, events and spans."""

    head = run_id + ":"
    with Store(store, policy=None) as db:
        rows = db.fetchall(
            "SELECT result AS text FROM idempotency WHERE substr(key, 1, ?) = ?", (len(head), head)
        )
        rows += db.fetchall("SELECT value AS text FROM events WHERE entity = ?", (run_id,))
        rows += db.fetchall("SELECT detail AS text FROM spans WHERE trace_id = ?", (run_id,))
    return "\n".join(str(row["text"] or "") for row in rows)


def _rendered(exc: BaseException) -> str:
    return "".join(traceback.format_exception(exc))


def _raised_twice(fn: Any, store: str, kind: type[BaseException], run_id: str = "d", **kwargs):
    """``fn`` called as a ``durable_tool`` twice: the live error, then the replayed one."""

    errors = []
    for _ in range(2):
        with pytest.raises(kind) as raised:
            durable_tool(fn, store=store, run_id=run_id, name="t")(**kwargs)
        errors.append(raised.value)
    return errors[0], errors[1]


# --- However a tool, a check or a model step spells a credential --------------------------------

SPELLINGS = {
    "basic-header": lambda token: "bad header Basic " + _b64("svc-user:" + token),
    "bare-base64": lambda token: "rejected " + _b64(token),
    "urlsafe-base64": lambda token: (
        "rejected " + base64.urlsafe_b64encode(("u:" + token).encode()).decode().rstrip("=")
    ),
    "percent-encoded": lambda token: (
        "GET https://hr.example/hires?session=" + urllib.parse.quote(token, safe="")
    ),
    "repr-of-headers": lambda token: repr({"X-Session": token}),
    "json-body": lambda token: "sent " + json.dumps({"session": token}),
    "hex": lambda token: "digest input " + token.encode().hex(),
}


@pytest.mark.parametrize("spell", sorted(SPELLINGS))
@pytest.mark.parametrize("token", [TOKEN, ODD_TOKEN], ids=["plain-token", "odd-token"])
def test_an_encoded_credential_in_a_tool_error_is_not_stored(
    tmp_path: Path, backend: str, spell: str, token: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "spell")
    leaked = SPELLINGS[spell](token)

    def read_hire() -> dict:
        current_credential()
        raise ConnectionError(leaked)

    with pytest.raises(Exception) as caught:
        hr_run(store, read_hire, run_id=run_id, token=token)

    stored = _stored(store, run_id)
    assert REDACTED in stored
    for text in (stored, str(caught.value)):
        assert leaked not in text and token not in text
    failed = run_report(store, run_id)["failed"]
    assert failed["step"] == "read_hire"
    assert token not in failed["message"]


def test_a_credential_fetched_in_one_step_is_redacted_in_a_later_steps_error(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "cached")
    client: dict[str, str] = {}

    def connect() -> dict:
        client["token"] = current_credential()
        return {"connected": True}

    def read_hire() -> dict:
        raise ConnectionError(f"401 for token {client['token']}")

    with pytest.raises(ConnectionError) as caught:
        hr_run(store, connect, read_hire, run_id=run_id, token=TOKEN)

    assert TOKEN not in str(caught.value)
    assert TOKEN not in _stored(store, run_id)
    assert run_report(store, run_id)["failed"]["message"] == f"401 for token {REDACTED}"


def test_a_client_kept_from_an_earlier_attempt_is_redacted(tmp_path: Path) -> None:
    store = str(tmp_path / "run.sqlite")
    client: dict[str, str] = {}

    def read_hire() -> dict:
        if not client:
            client["token"] = current_credential()
            raise TimeoutError("first attempt timed out")
        raise ConnectionError("bad header Basic " + _b64("svc:" + client["token"]))

    with pytest.raises(TimeoutError):
        hr_run(store, read_hire, token=TOKEN)
    with pytest.raises(ConnectionError):
        hr_run(store, read_hire, token=TOKEN)

    stored = _stored(store, "r")
    assert _b64("svc:" + TOKEN) not in stored
    assert REDACTED in stored


def test_a_model_steps_error_is_stored_as_raised_and_masked_on_display(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "model")

    def model(step) -> str:
        raise ConnectionError(
            "POST https://api.example/v1/chat?api_key=sk-live-999&region=eu failed, "
            "sent Authorization: Bearer abc123DEF456ghi789"
        )

    with pytest.raises(ConnectionError):
        hr_run(store, run_id=run_id, token=TOKEN, steps=(Step("welcome"),), model=model)

    # Keel never saw these: the store keeps the text as raised, so a replay raises it again.
    stored = _stored(store, run_id)
    assert "sk-live-999" in stored and "abc123DEF456ghi789" in stored
    report = run_report(store, run_id)
    wanted = (
        f"POST https://api.example/v1/chat?api_key={MASK}&region=eu failed, "
        f"sent Authorization: Bearer {MASK}"
    )
    assert report["failed"]["message"] == wanted
    assert [t["message"] for t in report["steps"][0]["attempts"]] == [wanted]


def test_a_check_reason_and_a_raising_check_are_scrubbed(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "reason")
    header = SPELLINGS["basic-header"](TOKEN)

    def verify() -> list[str]:
        return [f"token {current_credential()} rejected", header]

    def audit() -> None:
        raise PermissionError(f"GET /audit?token={TOKEN}x")

    names = ("verify", "audit")
    steps = tuple(Step(name, tool=name, system="hr", access="read", check=True) for name in names)
    result = hr_run(store, verify, audit, run_id=run_id, token=TOKEN, steps=steps)

    assert result.status == "failed"
    for text in (result.reason, _stored(store, run_id)):
        assert TOKEN not in text and _b64("svc-user:" + TOKEN) not in text
    assert run_report(store, run_id)["failed"]["checks"][1]["reasons"] == [
        f"raised PermissionError: GET /audit?token={MASK}"
    ]


def test_a_reconcile_error_is_scrubbed(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "reconcile")

    def find_account() -> None:
        raise ConnectionError(SPELLINGS["percent-encoded"](current_credential()))

    with pytest.raises(ConnectionError):
        hr_run(
            store,
            Tool("create_account", lambda: {"id": "a-1"}, reconcile=find_account),
            run_id=run_id,
            token=TOKEN,
            steps=(Step("create_account", tool="create_account", system="hr"),),
        )

    assert TOKEN not in _stored(store, run_id)


def test_a_result_is_scrubbed_by_the_same_rules(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "result")
    seen: dict[str, object] = {}

    def read_hire() -> dict:
        return {"name": "Sam Lee", "sent": SPELLINGS["basic-header"](current_credential())}

    def welcome(prior) -> dict:
        seen.update(prior["read_hire"])
        return {"ok": True}

    result = hr_run(store, read_hire, welcome, run_id=run_id, token=TOKEN)

    assert result.outputs["read_hire"]["name"] == "Sam Lee"
    for text in (str(result.outputs), str(seen), _stored(store, run_id)):
        assert _b64("svc-user:" + TOKEN) not in text
        assert REDACTED in text


def test_the_stored_message_is_scrubbed_before_it_is_cut(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "cut")

    def read_hire() -> dict:
        raise ConnectionError("x" * 995 + current_credential())

    with pytest.raises(ConnectionError):
        hr_run(store, read_hire, run_id=run_id, token=TOKEN)

    report = run_report(store, run_id)
    shown = [report["failed"]["message"], report["steps"][0]["attempts"][0]["message"]]
    # The token went first, in every form; the cut then dropped the word it split.
    assert all(set(text) == {"x"} and len(text) <= 1000 for text in shown)
    assert TOKEN[:5] not in _stored(store, run_id)


@pytest.mark.parametrize("user", ["", "u", "us", "svc-user", "a-longer-service-account"])
@pytest.mark.parametrize("token", ["sixsix", "seven77", "tok-HR-7d1e44", ODD_TOKEN, "pä55wörd-ü"])
@pytest.mark.parametrize("after", ["", "@", "@h", "@host"])
def test_base64_is_redacted_wherever_the_credential_starts(
    user: str, token: str, after: str
) -> None:
    for encode in (base64.b64encode, base64.urlsafe_b64encode):
        header = encode(f"{user}:{token}{after}".encode()).decode()

        cleaned = scrub(f"Basic {header} was refused", [token])

        left = cleaned.replace("Basic ", "").replace(" was refused", "").replace(REDACTED, "")
        # What is left encodes only the bytes around the credential.
        assert REDACTED in cleaned
        assert len(left) <= len(encode(f"{user}:".encode())) + len(encode(after.encode())) + 2
        for size in range(len(token.encode()), 3, -1):
            for at in range(len(token.encode()) - size + 1):
                piece = encode(token.encode()[at : at + size]).decode().rstrip("=")[:-1]
                if len(piece) >= 6 and at % 3 == 0:
                    assert piece not in left


def test_a_tool_error_naming_key_lookalikes_is_stored_as_written_and_masked(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "lookalikes")
    real = "sk-proj-" + "R4t_" * 10
    message = "; ".join(ORDINARY_KEY_LOOKALIKES)

    def read_hire() -> dict:
        raise ValueError(f"{message}; sent {real}")

    with pytest.raises(ValueError):
        hr_run(store, read_hire, run_id=run_id, token=TOKEN)

    # The store keeps the error as raised: Keel never saw the key.
    assert json.dumps(f"{message}; sent {real}")[1:-1] in _stored(store, run_id)
    # The report masks the key where it is shown and shows the lookalikes as written.
    shown = run_report(store, run_id)["failed"]["message"]
    assert real not in shown and message in shown


_REPR_BODY = "HTTP/1.1 401 Unauthorized\r\n\r\n{key} is not valid"


@pytest.mark.parametrize(
    ("said", "shown"),
    [
        pytest.param(f"401 for {key}", f"401 for {MASK}", id=shape.split()[0].lower())
        for shape, key in sorted(NEWER_KEY_SHAPES.items())
    ]
    # The common idiom: the key follows an escaped newline in the repr of the response.
    + [
        pytest.param(
            repr(_REPR_BODY.format(key=provider_key())),
            repr(_REPR_BODY.format(key=MASK)),
            id="repr-of-a-response",
        )
    ],
)
def test_a_tool_error_echoing_a_key_shows_no_key(
    tmp_path: Path, backend: str, said: str, shown: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "shape")

    def read_hire() -> dict:
        raise RuntimeError(f"upstream said {said}")

    with pytest.raises(RuntimeError):
        hr_run(store, read_hire, run_id=run_id, token=TOKEN)

    assert run_report(store, run_id)["failed"]["message"] == f"upstream said {shown}"


class _Upstream(Exception):
    """A client error that keeps the request it sent, and the request refers back to itself."""


def _raise_with_a_cycle() -> dict:
    secret = current_credential()
    error = _Upstream(f"401 for {secret}")
    sent: list[object] = [secret]
    sent.append(sent)
    headers: dict[str, object] = {"X-Session": secret}
    headers["request"] = headers
    error.sent, error.headers = sent, headers
    raise error


def test_a_tool_error_holding_itself_fails_the_run_with_the_secret_redacted(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "cyclic")
    app = App(
        name="onboard",
        goal="Onboard the new hire",
        steps=(Step("read_hire", tool="read_hire", system="hr", access="read"),),
        tools=(Tool("read_hire", _raise_with_a_cycle),),
        store=store,
        tenant_id=f"tenant-{run_id}",
        credentials=lambda tenant, system: TOKEN,
        tool_allow={"hr"},
    )
    with serving(store, {"onboard": app}) as base:
        body = json.dumps({"task": "onboard", "run_id": run_id}).encode()
        started = json.loads(page(base + "/runs", body, status=500))
        status = json.loads(page(f"{base}/runs/{run_id}"))
        report = json.loads(page(f"{base}/runs/{run_id}/report"))

    assert started["error"] == "InternalError"
    assert status["status"] == "failed"
    for failed in (status, report, run_report(store, run_id)):
        assert failed["failed"]["message"] == f"401 for {REDACTED}"
    stored = _stored(store, run_id)
    assert REDACTED in stored
    log = capsys.readouterr().err
    assert f"_Upstream: 401 for {REDACTED}" in log
    for text in (stored, log, json.dumps([started, status, report])):
        assert TOKEN not in text and "RecursionError" not in text
    # Called directly, the error keeps each cycle as a marker.
    with pytest.raises(_Upstream) as caught:
        hr_run(str(tmp_path / "direct.sqlite"), _raise_with_a_cycle, token=TOKEN)
    assert caught.value.sent == [REDACTED, CYCLE]
    assert caught.value.headers == {"X-Session": REDACTED, "request": CYCLE}


def test_a_value_nested_past_the_depth_bound_is_cut_off() -> None:
    deep: list[object] = [TOKEN]
    for _ in range(5000):
        deep = [deep]

    cleaned = scrub(deep, [TOKEN])

    for _ in range(100):
        cleaned = cleaned[0]
    assert cleaned == TOO_DEEP


# --- The 64 KB cut ------------------------------------------------------------------------------


def _alnum(rng: random.Random, size: int) -> str:
    """A body with upper case, lower case and digits, so every rule reads it as generated."""

    body = [rng.choice(kind) for kind in (string.ascii_uppercase, string.ascii_lowercase)]
    body += [rng.choice(string.digits)]
    body += [rng.choice(string.ascii_letters + string.digits) for _ in range(size - 3)]
    rng.shuffle(body)
    return "".join(body)


def _pieces(secret: str) -> list[str]:
    return [secret[at : at + 12] for at in range(len(secret) - 11)]


@pytest.mark.parametrize("kind", ["provider key", "tenant secret"])
@pytest.mark.parametrize("start", [-300, -257, -256, -200, -60, -20, -1, 0, 5, 40])
def test_a_secret_the_64_kb_cut_splits_is_redacted_whole(kind: str, start: int) -> None:
    rng = random.Random(f"{kind}-{start}")
    if kind == "provider key":
        secret, secrets = SK + _alnum(rng, 48), []
    else:
        secret = "tok_" + _alnum(rng, 40)
        secrets = [secret]
    at = credentials.SCRUB_HEAD + start
    # Compact JSON-like text: no whitespace near the cut for it to stop at.
    text = ('"a":1,' * (at // 6 + 1))[: at - 1] + "," + secret + "," + "y" * 5000

    stored = scrub_message(text, secrets)
    head, cut = credentials._scrub_head(text, secrets)

    assert stored == head
    assert len(head) <= credentials.SCRUB_HEAD
    assert not any(piece in head for piece in _pieces(secret))
    # The count is of the redacted text, the secret already replaced.
    assert len(head) + cut == len(scrub_patterns(scrub(text, secrets)))


def test_a_secret_at_the_cut_never_leaves_the_process() -> None:
    rng = random.Random("public-head")
    key = SK + "proj-" + _alnum(rng, 60)
    tenant_secret = "tok_" + _alnum(rng, 40)
    remember_key(key)
    known_secrets("tenant-at-the-cut").append(tenant_secret)
    filler = '"a":1,' * (credentials.SCRUB_HEAD // 6)
    for secret in (key, tenant_secret):
        text = filler[: credentials.SCRUB_HEAD - 30] + "," + secret + "," + "y" * 900

        said, cut = credentials.public_head(text, "tenant-at-the-cut")

        assert said == public_message(text, "tenant-at-the-cut")
        assert not any(piece in said for piece in _pieces(secret))
        assert cut == len(scrub_patterns(scrub(text, [secret]))) - len(said)


def test_a_secret_redactions_before_the_cut_pull_under_it_is_dropped() -> None:
    # Long secrets before the cut shrink to the marker, so the text after them moves up. A
    # secret the end of the read splits must not move under the cut as a partial spelling.
    rng = random.Random("shrink")
    long_secret = "tok_" + _alnum(rng, 400)
    split = "tok_" + _alnum(rng, 60)
    lead = ("," + long_secret) * 100 + ","
    end_of_read = credentials.SCRUB_HEAD + len(long_secret) + 256
    filler = ('"a":1,' * (end_of_read // 6 + 1))[: end_of_read - len(lead) - 20]
    text = lead + filler + split + "," + "y" * 500
    assert text.index(split) < end_of_read < text.index(split) + len(split)

    head = scrub_message(text, [long_secret, split])

    assert len(head) <= credentials.SCRUB_HEAD
    assert long_secret not in head
    assert not any(piece in head for piece in _pieces(split))


# --- A careless tool's error: every part of its rendering reads [redacted] ----------------------

HR_TOKEN = "tok-HR-9f8e7d"


def test_a_token_in_an_exception_note_or_an_oserror_is_redacted(tmp_path: Path) -> None:
    def noted() -> dict:
        err = RuntimeError("HR call failed")
        err.add_note(f"sent Authorization: Bearer {current_credential()}")
        raise err

    def refused() -> dict:
        raise ConnectionError(111, f"refused Bearer {current_credential()}")

    with pytest.raises(RuntimeError) as failed:
        hr_run(str(tmp_path / "a.sqlite"), noted, token=HR_TOKEN)
    text = _rendered(failed.value)
    assert HR_TOKEN not in text
    assert "sent Authorization: Bearer [redacted]" in text
    with pytest.raises(ConnectionError) as failed:
        hr_run(str(tmp_path / "b.sqlite"), refused, token=HR_TOKEN)
    assert HR_TOKEN not in _rendered(failed.value)
    assert failed.value.errno == 111
    assert failed.value.strerror == "refused Bearer [redacted]"


class HRError(Exception):
    """A client error that keeps the request header and prints it."""

    def __init__(self, status: int, header: str) -> None:
        super().__init__(status)
        self.header = header

    def __str__(self) -> str:
        return f"HR {self.args[0]} with {self.header}"


def test_every_leak_at_once_keeps_the_detail_and_stores_no_token(tmp_path: Path) -> None:
    store = str(tmp_path / "run.sqlite")

    def read_hire() -> dict:
        token = current_credential()
        try:
            raise ValueError(f"HR said 401 for Bearer {token}")
        except ValueError as inner:
            err = HRError(401, f"Bearer {token}")
            err.add_note(f"retry with {token}")
            raise err from inner

    # Either the tool's error, scrubbed, or Keel's replacement.
    with pytest.raises((HRError, CredentialInError)) as failed:
        hr_run(store, read_hire, token=HR_TOKEN)
    text = _rendered(failed.value)
    assert HR_TOKEN not in text
    assert "HR 401 with Bearer [redacted]" in text
    assert "retry with [redacted]" in text
    assert "ValueError: HR said 401 for Bearer [redacted]" in text
    assert HR_TOKEN not in store_text(store)


def test_a_simple_token_in_args_keeps_the_same_exception(tmp_path: Path) -> None:
    raised: list[BaseException] = []

    def read_hire() -> dict:
        err = PermissionError(f"HR refused Bearer {current_credential()}")
        err.hire = "h-1"
        raised.append(err)
        raise err

    with pytest.raises(PermissionError) as failed:
        hr_run(str(tmp_path / "run.sqlite"), read_hire, token=HR_TOKEN)
    assert failed.value is raised[-1]
    assert failed.value.hire == "h-1"
    assert str(failed.value) == "HR refused Bearer [redacted]"


def test_a_keel_exception_from_a_nested_run_keeps_its_type(tmp_path: Path) -> None:
    def read_hire() -> dict:
        token = current_credential()
        try:
            raise ValueError(f"HR said 401 for Bearer {token}")
        except ValueError:
            inner = str(tmp_path / "inner.sqlite")
            run(name="draft", goal="g", steps=(Step("draft"),), store=inner, run_id="inner-1",
                model=lambda step: step.goal, spend_cap=0.01, call_cost=0.05)  # fmt: skip
        return {}

    with pytest.raises(BudgetExceeded) as failed:
        hr_run(str(tmp_path / "run.sqlite"), read_hire, token=HR_TOKEN)
    assert HR_TOKEN not in _rendered(failed.value)


def test_a_token_read_with_a_trailing_newline_is_redacted_after_strip(tmp_path: Path) -> None:
    store = str(tmp_path / "run.sqlite")

    def read_hire() -> dict:
        return {"debug": f"Authorization: Bearer {current_credential().strip()}"}

    result = hr_run(store, read_hire, token=f"{HR_TOKEN}\n")
    assert result.outputs["read_hire"] == {"debug": "Authorization: Bearer [redacted]"}
    assert HR_TOKEN not in store_text(store)


_Hire = collections.namedtuple("_Hire", ["name", "token"])


def test_a_namedtuple_result_is_redacted(tmp_path: Path) -> None:
    store = str(tmp_path / "run.sqlite")

    def read_hire() -> _Hire:
        return _Hire("Sam Lee", current_credential())

    result = hr_run(store, read_hire, token=HR_TOKEN)
    assert list(result.outputs["read_hire"]["value"]) == ["Sam Lee", "[redacted]"]
    assert HR_TOKEN not in store_text(store)


@pytest.mark.parametrize(
    ("token", "kind", "refusal"),
    [
        (" ", RuntimeError, "non-blank string"),
        ("\n", RuntimeError, "non-blank string"),
        (" \t ", RuntimeError, "non-blank string"),
        ("a", ValueError, "at least 6 characters"),
        ("abcde", ValueError, "at least 6 characters"),
        (" abcde\n", ValueError, "at least 6 characters"),
    ],
)
def test_a_blank_or_short_credential_is_refused_before_the_call(
    tmp_path: Path, token: str, kind: type[Exception], refusal: str
) -> None:
    hr = FakeHR(tmp_path / "hr.json", {"h-1": {"name": "Sam Lee", "status": "new"}})

    def read_hire() -> dict:
        current_credential()
        return hr.read_hire("h-1")

    with pytest.raises(kind, match=refusal):
        hr_run(str(tmp_path / "run.sqlite"), read_hire, token=token)
    assert hr.calls() == []


def test_a_store_error_while_handling_a_tool_error_does_not_carry_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from keel.runtime import steps

    def read_hire() -> dict:
        raise RuntimeError(f"HR returned 503 (sent Authorization: Bearer {current_credential()})")

    def store_went_away(*args: object) -> None:
        raise ConnectionError("terminating connection due to administrator command")

    monkeypatch.setattr(steps, "_drop_claim", store_went_away)
    with pytest.raises(ConnectionError) as caught:
        hr_run(str(tmp_path / "run.sqlite"), read_hire, token=HR_TOKEN)

    rendered = _rendered(caught.value)
    assert HR_TOKEN not in rendered
    assert "HR returned 503" in rendered and "[redacted]" in rendered


# --- An error's class name, and an exception group ---------------------------------------------


def _named(name: str) -> type[RuntimeError]:
    return type(name, (RuntimeError,), {})


def test_scrub_error_names_the_class_without_the_secret() -> None:
    token = opaque("cls")

    replaced = scrub_error(_named(token)("dynamic class"), [token], "read")

    assert isinstance(replaced, CredentialInError)
    assert token not in str(replaced) and REDACTED in str(replaced)


def test_a_tool_step_error_named_after_the_tenant_secret_is_stored_and_raised_without_it(
    tmp_path: Path,
) -> None:
    token = opaque("cls")
    store = str(tmp_path / "name.sqlite")

    def boom() -> dict[str, str]:
        raise _named(current_credential())("dynamic class")

    with pytest.raises(CredentialInError) as raised:
        hr_run(store, boom, token=token)

    assert token not in _rendered(raised.value)
    assert token not in json.dumps(run_report(store, "r"), default=str)

    # A model step's error named after the secret is stored without it too.
    def read() -> dict:
        return {"ok": bool(current_credential())}

    def say(step) -> str:
        raise _named(token)("dynamic class")

    steps = (Step("read", tool="read", system="hr", access="read"), Step("say", prompt="s"))
    with pytest.raises(RuntimeError):
        hr_run(store, read, run_id="m", token=token, steps=steps, model=say)

    report = json.dumps(run_report(store, "m"), default=str)
    assert token not in report and "redacted" in report
    assert token not in store_text(store)


def test_a_durable_tool_error_or_a_failed_mark_named_after_a_provider_key_is_stored_without_it(
    tmp_path: Path,
) -> None:
    key = opaque("provider")
    remember_key(key)
    store = str(tmp_path / "tool.sqlite")

    def boom() -> str:
        raise _named(key)("dynamic class")

    _live, replayed = _raised_twice(boom, store, RuntimeError)
    mark_failed(store, "r1", key)

    assert key not in store_text(store)
    assert key not in str(replayed) and REDACTED in str(replayed)


def test_a_durable_tool_error_inside_a_tool_step_loses_the_tenant_secret() -> None:
    token = opaque("hr")
    seen = known_secrets("ten")
    seen.append(token)
    scope = tool_credential.set((None, "ten", "hr", seen))
    try:
        fields = tool_step._error_fields(_Upstream(f"refused {token}", [f"sent {token}"]))
        named = tool_step._error_fields(_named(token)("dynamic class"))
    finally:
        tool_credential.reset(scope)

    assert token not in json.dumps([fields, named])
    assert fields["error_args"] == [f"refused {REDACTED}", [f"sent {REDACTED}"]]
    assert named["error_type"] == REDACTED


def _group(kind: str, token: str) -> BaseException:
    member = ValueError("sub")
    if kind == "cause":
        member.__cause__ = OSError(f"deep {token}")
    elif kind == "context":
        member.__context__ = OSError(f"deep {token}")
    elif kind == "note":
        member.add_note(f"deep {token}")
    elif kind == "nested":
        inner = ValueError("inner")
        inner.__cause__ = OSError(f"deep {token}")
        return ExceptionGroup("outer", [ExceptionGroup("several", [inner])])
    elif kind == "base_group":
        member.__cause__ = OSError(f"deep {token}")
        return BaseExceptionGroup("several", [member, KeyboardInterrupt()])
    return ExceptionGroup("several", [member])


@pytest.mark.parametrize("kind", ["cause", "context", "note", "nested", "base_group"])
def test_scrub_error_redacts_a_secret_under_a_group_member(kind: str) -> None:
    token = opaque(kind)

    cleaned = scrub_error(_group(kind, token), [token], "read")

    shown = _rendered(cleaned)
    assert token not in shown and f"deep {REDACTED}" in shown
    assert isinstance(cleaned, BaseExceptionGroup)


def test_scrub_error_ends_on_a_group_that_holds_its_own_cause() -> None:
    token = opaque("loop")
    member = ValueError(f"sub {token}")
    group = ExceptionGroup("several", [member])
    member.__cause__ = group

    assert scrub_error(group, [token], "read") is group
    assert member.args == (f"sub {REDACTED}",)


@pytest.mark.parametrize("kind", ["cause", "context", "note", "nested"])
def test_a_tool_step_that_raises_a_group_shows_the_caller_no_secret(
    tmp_path: Path, kind: str
) -> None:
    token = opaque(kind)
    store = str(tmp_path / "group.sqlite")

    def boom() -> dict[str, str]:
        raise _group(kind, current_credential())

    with pytest.raises(ExceptionGroup) as raised:
        hr_run(store, boom, token=token)

    shown = _rendered(raised.value)
    assert token not in shown and f"deep {REDACTED}" in shown
    assert token not in store_text(store)


# --- A provider error that echoes a key ---------------------------------------------------------

KEY = "sk-ant-api03-" + "Q7x" * 15
BEARER = "sk-ant-api03-" + "Zb9" * 15
OPENAI_KEY = "sk-proj-" + "R4t" * 20
LEGACY_KEY = "sk-" + "m8K" * 16
BODY = (
    f"401 invalid x-api-key: {KEY}; "
    f'request={{"headers": {{"x-api-key": "{KEY}", "api-key": "{OPENAI_KEY}", '
    f'"Authorization": "Bearer {BEARER}"}}}}; also api-key: {LEGACY_KEY}'
)
SECRETS = (KEY, BEARER, OPENAI_KEY, LEGACY_KEY)


class _Failing:
    """A model client whose every call fails with ``error``."""

    provider = "openai"
    model = "gpt-5-mini"

    def __init__(self, error: CallError) -> None:
        self.error = error
        self.settings = type("Settings", (), {"max_output_tokens": 1})()

    async def complete(self, request: CompletionRequest) -> Completion:
        raise self.error


def _draft(store: str, run_id: str, error: CallError, **more: Any) -> None:
    with pytest.raises((BudgetExceeded, CallError)):
        run(
            name="draft",
            goal="Draft the welcome",
            steps=(Step("draft", prompt="Draft."),),
            store=store,
            run_id=run_id,
            model=_Failing(error),
            **more,
        )


def _stored_leaks(store: str, tmp_path: Path, secrets: tuple[str, ...] = SECRETS) -> list[str]:
    """The ``secrets`` the store holds anywhere: in the SQLite files' bytes, or any Postgres row."""

    if not store.startswith("postgresql"):
        return [secret for secret in secrets if secret in store_text(store)]
    import psycopg

    with psycopg.connect(store) as conn:
        tables = conn.execute(
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE table_schema IN ('public', 'keel')"
        ).fetchall()
        return [
            secret
            for secret in secrets
            if any(
                conn.execute(
                    f"SELECT 1 FROM {schema}.{table} AS row WHERE row::text LIKE %s LIMIT 1",
                    (f"%{secret}%",),
                ).fetchone()
                for schema, table in tables
            )
        ]


def _leaked(text: str) -> list[str]:
    return [secret for secret in SECRETS if secret in text]


@pytest.mark.parametrize("billed", [True, False], ids=["billed-past-the-cap", "plain"])
def test_a_provider_error_that_echoes_the_key_is_masked_everywhere_it_is_shown(
    tmp_path: Path, backend: str, billed: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, f"echo-{'billed' if billed else 'plain'}")
    if billed:
        error = CallError(BODY, status=401, kind="server", billed_usd=0.80)
    else:
        error = CallError(BODY, status=400, kind="bad_request")

    _draft(store, run_id, error, spend_cap=0.50)

    report = run_report(store, run_id)
    (tried,) = next(step for step in report["steps"] if step["name"] == "draft")["attempts"]
    assert (tried.get("provider_error") or tried)["message"].startswith(
        "401 invalid x-api-key: ***"
    )
    shown = [json.dumps(report), render_report(report)]
    for argv in (["report", run_id], ["report", run_id, "--json"], ["show", run_id]):
        shown.append(cli(*argv, "--store", store))
    shown.append(cli("show", run_id, "--json", "--store", store))
    with serving(store, workers=1) as base:
        shown += [page(f"{base}/runs/{run_id}"), page(f"{base}/runs/{run_id}/report")]
    assert _leaked("\n".join(shown)) == []


def test_a_huge_error_body_is_cut_before_it_is_stored(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "echo-huge")

    _draft(store, run_id, CallError(BODY + " " + "x" * 5_000_000, status=400, kind="bad_request"))

    report = run_report(store, run_id)
    (tried,) = next(step for step in report["steps"] if step["name"] == "draft")["attempts"]
    assert len(tried["message"]) <= 1000
    assert len(report["failed"]["message"]) <= 1000
    # Five megabytes were raised; the store keeps the head the report shows, masked.
    assert sum(len(secret) for secret in _stored_leaks(store, tmp_path)) < 1000
    assert _leaked(json.dumps(report)) == []
    # The scrubber itself reads at most 64 KB of a message.
    scrubbed = scrub_message(f"{KEY} {'x' * (64 * 1024)}{BEARER}", [])
    assert len(scrubbed) <= 64 * 1024 and _leaked(scrubbed) == []


def test_a_key_keel_builds_a_client_with_is_redacted_in_any_shape(tmp_path: Path) -> None:
    # Neither key has a known provider's shape, so only its registration redacts it.
    built = "gateway." + "a1B2c3D4" * 4
    wrapped = "proxy." + "Z9y8X7w6" * 4
    provider_client({"ANTHROPIC_API_KEY": built, "KEEL_ALLOW_NETWORK": "1"})
    sdk = type("Anthropic", (), {"api_key": wrapped, "messages": object()})()
    wrap_messages(sdk, store=empty_store(tmp_path / "w.sqlite"), spend_cap=1.0, run_id="w").close()
    store = str(tmp_path / "keys.sqlite")

    said = f"upstream refused {built} and {wrapped}"
    _draft(store, "keys", CallError(said, status=400, kind="bad_request"))

    (tried,) = run_report(store, "keys")["steps"][0]["attempts"]
    assert tried["message"] == f"upstream refused {REDACTED} and {REDACTED}"
    assert _stored_leaks(store, tmp_path, (built, wrapped)) == []


def test_a_durable_tool_error_that_echoes_the_key_replays_as_raised_and_is_masked_on_display(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "echo-tool")
    calls = []

    def lookup() -> str:
        calls.append("lookup")
        raise PermissionError(BODY)

    _live, replayed = _raised_twice(lookup, store, PermissionError, run_id=run_id)

    assert calls == ["lookup"]
    assert str(replayed) == BODY
    assert _leaked(json.dumps(run_report(store, run_id), default=str)) == []


class _ProviderError(Exception):
    """An SDK error: a message, then the parsed response body and the request object."""


class _Request:
    def __init__(self, key: str) -> None:
        self.key = key

    def __repr__(self) -> str:
        return f"Request(headers={{'x-api-key': '{self.key}'}})"


@pytest.mark.parametrize(
    ("args", "replayed"),
    [
        pytest.param(
            (
                "401 from provider",
                {"error": {"message": f"invalid x-api-key: {KEY}", "seen": [OPENAI_KEY, 401]}},
                _Request(LEGACY_KEY),
            ),
            # An object that is not JSON data replays as its repr.
            (
                "401 from provider",
                {"error": {"message": f"invalid x-api-key: {KEY}", "seen": [OPENAI_KEY, 401]}},
                repr(_Request(LEGACY_KEY)),
            ),
            id="a body and a request",
        ),
        pytest.param(
            (
                "bad",
                {401: f"invalid x-api-key: {KEY}", 1.5: (1, 2), True: "yes", None: "none"},
                b"\x00raw",
                (3, 4),
            ),
            # Keys are spelled as JSON spells them, a tuple is a list and bytes are a repr.
            (
                "bad",
                {"401": f"invalid x-api-key: {KEY}", "1.5": [1, 2], "true": "yes", "null": "none"},
                "b'\\x00raw'",
                [3, 4],
            ),
            id="keyed by numbers",
        ),
    ],
)
def test_a_durable_tool_error_whose_args_carry_the_key_replays_them_as_raised(
    tmp_path: Path, backend: str, args: tuple, replayed: tuple
) -> None:
    store, run_id = store_case(tmp_path, backend, "echo-args")
    calls = []

    def lookup() -> str:
        calls.append("lookup")
        raise _ProviderError(*args)

    _live, again = _raised_twice(lookup, store, _ProviderError, run_id=run_id)

    assert calls == ["lookup"]
    assert again.args == replayed
    assert _leaked(json.dumps(run_report(store, run_id), default=str)) == []


@pytest.mark.parametrize("header", SECRET_HEADERS)
def test_a_durable_tool_error_replays_as_raised_and_is_masked_on_display(
    tmp_path: Path, header: str
) -> None:
    key = generated()
    store = str(tmp_path / "args.sqlite")

    def call() -> str:
        raise _Upstream("401 from HR system", {"request": {"headers": {header: key}}})

    def printed() -> str:
        raise _Upstream(f"request headers: {{'{header}': '{key}'}}")

    live, replayed = _raised_twice(call, store, _Upstream)
    # The replay raises the live error. Keel never saw the key, so the store keeps it.
    assert replayed.args == live.args
    assert key in store_text(store)
    assert key not in json.dumps(run_report(store, "d"), default=str)
    live, replayed = _raised_twice(printed, store, _Upstream, run_id="e")
    assert str(replayed) == str(live)
    assert key not in json.dumps(run_report(store, "e"), default=str)


def test_arguments_are_stored_as_passed_and_masked_on_display() -> None:
    key = generated()
    stored = stored_arg(
        {
            "request_id": key,
            "token_count": 12,
            "token": None,
            "password": key.encode(),
            "auth": {"value": "plain", "secret": key},
        }
    )

    assert stored["request_id"] == key and stored["token_count"] == 12 and stored["token"] is None
    assert key in json.dumps(stored)
    shown = mask_secrets(stored)
    assert shown["password"] == "***"
    assert shown["auth"] == {"value": "plain", "secret": "***"}
    assert shown["request_id"] == key


# --- The provider keys a process remembers ------------------------------------------------------

ACTIVE = "sk-ant-api03-ACTIVEkey0123456789abcdefghijKLMNOP"


def _other_tenants(count: int, start: int = 0) -> None:
    for i in range(start, start + count):
        remember_key(f"sk-tenant{i:04d}-key-0123456789abcdefXYZ")


def _stored_error(store: str, run_id: str) -> str:
    with Store(store, policy=None) as db:
        rows = db.fetchall(
            "SELECT result FROM idempotency WHERE key LIKE ? AND result LIKE ?",
            (f"{run_id}:%", "%error_message%"),
        )
    assert len(rows) == 1
    return str(rows[0]["result"])


def test_a_key_still_in_use_is_redacted_after_a_thousand_other_tenants_keys(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "active-key")
    remember_key(ACTIVE)  # tenant A's client
    _other_tenants(1000)  # other tenants' clients
    remember_key(ACTIVE)  # tenant A builds its client again
    _other_tenants(1000, start=1000)  # and a thousand more since
    # Base64 is a form only the remembered key catches; no key shape reads it.
    echoed = _b64(ACTIVE)

    def lookup() -> str:
        raise PermissionError(f"401 from provider; request auth was {echoed}")

    with pytest.raises(PermissionError):
        durable_tool(lookup, store=store, run_id=run_id, name="lookup")()

    stored = _stored_error(store, run_id)
    assert "401 from provider; request auth was" in stored
    assert echoed not in stored and REDACTED in stored


def test_the_key_used_least_recently_is_the_one_dropped() -> None:
    remember_key(ACTIVE)
    _other_tenants(1023)
    first_other = "sk-tenant0000-key-0123456789abcdefXYZ"
    remember_key(first_other)  # in use again: now the newest
    _other_tenants(1, start=2000)

    assert scrub_message(_b64(first_other), []) == REDACTED
    # ACTIVE was used least recently and is dropped from the 1,024 kept.
    assert ACTIVE not in credentials._PROVIDER_KEYS
    assert len(credentials._PROVIDER_KEYS) == 1024


def test_a_placeholder_key_leaves_ordinary_words_in_stored_messages(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "placeholder")
    # A local server's documented placeholder keys, and other values no provider issues.
    for key in (
        "ollama",
        "lm-studio",
        "not-needed",
        "EMPTY",
        "sk-local1234",
        "placeholderkeyvalue",
    ):
        remember_key(key)
    message = "connection to ollama at localhost:11434 refused; is lm-studio or ollama running?"

    def lookup() -> str:
        raise ConnectionError(message)

    with pytest.raises(ConnectionError):
        durable_tool(lookup, store=store, run_id=run_id, name="lookup")()

    assert message in _stored_error(store, run_id)
    assert credentials._PROVIDER_KEYS == []


def test_a_key_shaped_value_is_still_remembered() -> None:
    remember_key("  " + ACTIVE + "\n")
    remember_key("abcdefgh-1234-ijkl-5678")  # a gateway's key: no sk- shape, not all letters

    assert scrub_message(f"echoed {ACTIVE} and abcdefgh-1234-ijkl-5678", []) == (
        f"echoed {REDACTED} and {REDACTED}"
    )
    assert public_message("unknown backend ollama", "tenant-b") == "unknown backend ollama"


# --- A stored result loses known secrets by value; no pattern runs over it -----------------------


def _echo(key: str, shaped: str) -> str:
    return f"provider said invalid x-api-key {key}; sent Authorization: Bearer {shaped}"


def test_a_tool_result_loses_a_provider_key_and_keeps_what_only_looks_like_one(
    tmp_path: Path,
) -> None:
    key, shaped = provider_key(), opaque("shape")
    remember_key(key)
    store = str(tmp_path / "result.sqlite")
    llm = FakeLLM({"think": "noted"})

    def ok() -> dict:
        return {"debug": _echo(key, shaped)}

    steps = (Step("ok", tool="ok", system="hr", access="read"), Step("think", prompt="sum up"))
    first = hr_run(store, ok, steps=steps, model=llm)
    again = hr_run(store, ok, steps=steps, model=llm)

    wanted = {"debug": _echo(REDACTED, shaped)}
    assert first.outputs["ok"] == wanted and again.outputs["ok"] == wanted
    assert key not in repr(llm.requests)
    assert key not in json.dumps(run_report(store, "r"), default=str)
    assert key not in store_text(store)

    # The same text as an error: the key is redacted before it is stored; the value that only
    # has a credential's shape is stored as raised, and every way out masks it.
    def bad() -> dict[str, str]:
        raise RuntimeError(_echo(key, shaped))

    with pytest.raises(RuntimeError):
        hr_run(store, bad, run_id="bad")
    kept = store_text(store)
    assert key not in kept and shaped in kept
    shown = json.dumps(run_report(store, "bad"), default=str)
    assert key not in shown and shaped not in shown
    assert "Authorization: Bearer ***" in shown


def test_a_tool_result_loses_the_tenant_secret_and_a_provider_key_together(
    tmp_path: Path,
) -> None:
    key, token = provider_key(), opaque("hr")
    remember_key(key)
    store = str(tmp_path / "both.sqlite")

    def read() -> dict[str, list[str]]:
        return {"sent": [current_credential(), key]}

    result = hr_run(store, read, token=token)

    assert result.outputs["read"] == {"sent": [REDACTED, REDACTED]}
    kept = store_text(store)
    assert key not in kept and token not in kept


def test_a_model_reply_that_holds_a_known_secret_is_stored_and_replayed_redacted(
    tmp_path: Path,
) -> None:
    key, token = provider_key(), opaque("hr")
    remember_key(key)
    store = str(tmp_path / "reply.sqlite")
    calls: list[str] = []

    def read() -> dict:
        return {"ok": bool(current_credential())}

    def say(step) -> str:
        calls.append(step.step)
        return f"the key is {key} and the token is {token}"

    steps = (Step("read", tool="read", system="hr", access="read"), Step("say", prompt="say it"))
    first = hr_run(store, read, token=token, steps=steps, model=say)
    again = hr_run(store, read, token=token, steps=steps, model=say)

    wanted = f"the key is {REDACTED} and the token is {REDACTED}"
    assert first.outputs["say"]["text"] == wanted and again.outputs["say"]["text"] == wanted
    assert calls == ["say"]
    for text in (json.dumps(run_report(store, "r"), default=str), store_text(store)):
        assert key not in text and token not in text

    # A model client's reply is stored, and passed on to the next step, redacted.
    llm = FakeLLM({"say": f"echo {key}", "then": "done"})
    steps = (Step("say", prompt="say it"), Step("then", prompt="go on"))
    result = run(name="t", goal="g", steps=steps, store=store, run_id="llm", model=llm)
    assert result.outputs["say"]["text"] == f"echo {REDACTED}"
    assert key not in repr(llm.requests)
    assert key not in store_text(store)


def test_a_durable_tool_result_is_returned_stored_and_replayed_redacted(tmp_path: Path) -> None:
    key, shaped = provider_key(), opaque("shape")
    remember_key(key)
    store = str(tmp_path / "tool.sqlite")
    calls: list[int] = []

    def fetch() -> dict[str, object]:
        calls.append(1)
        return {"debug": _echo(key, shaped), "n": 3}

    first = durable_tool(fetch, store=store, run_id="d", name="echo")()
    again = durable_tool(fetch, store=store, run_id="d", name="echo")()

    assert first == again == {"debug": _echo(REDACTED, shaped), "n": 3}
    assert calls == [1]
    assert key not in store_text(store)
    # A result with no secret is returned as the store gives it back.
    made = {"rows": (1, 2)}
    rows = durable_tool(lambda: made, store=store, run_id="d", name="rows")()
    assert rows == {"rows": [1, 2]}
    # A decoded result is redacted before it is decoded.
    coded = durable_tool(
        lambda: SimpleNamespace(said=f"echo {key}"),
        store=store,
        run_id="d",
        name="coded",
        encode=lambda value: {"said": value.said},
        decode=lambda stored: SimpleNamespace(said=stored["said"]),
    )
    assert coded().said == f"echo {REDACTED}"
    assert key not in store_text(store)


def _blocks(*content: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        content=list(content) or [SimpleNamespace(type="text", text="ok")],
        stop_reason="tool_use" if any(b.type == "tool_use" for b in content) else "end_turn",
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        model=HAIKU,
    )


class _Messages:
    """``messages`` of a fake Anthropic client; ``during`` runs inside each ``create``."""

    def __init__(self, client: Any, during: Any = None, content: tuple = ()) -> None:
        self._client = client
        self.during = during
        self.content = content
        self.sent: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.sent.append(kwargs)
        if self.during is not None:
            self.during(self._client)
        return _blocks(*self.content)


class _Client:
    def __init__(self, during: Any = None, content: tuple = (), **attrs: Any) -> None:
        vars(self).update(attrs)
        self.messages = _Messages(self, during, content)

    def with_options(self, **attrs: Any) -> _Client:
        made = copy.copy(self)
        vars(made).update(attrs)
        made.messages = _Messages(made, self.messages.during, self.messages.content)
        return made


def _turn(client: Any, store: Path | str, before: Any = None, **kwargs: Any) -> Any:
    wrapped = wrap_messages(client, store=str(store), spend_cap=1.0, run_id="w")
    try:
        if before is not None:
            before()
        return wrapped.messages.create(
            model=HAIKU, max_tokens=64, messages=[{"role": "user", "content": "hi"}], **kwargs
        )
    finally:
        wrapped.close()


def test_a_wrapped_turn_that_echoes_the_key_is_returned_and_replayed_redacted(
    tmp_path: Path,
) -> None:
    key = provider_key()
    store = str(tmp_path / "wrapped.sqlite")
    said = SimpleNamespace(type="text", text=f"your key is {key}")
    asked = SimpleNamespace(type="tool_use", id="c1", name="send", input={"header": key})
    client = _Client(content=(said, asked), api_key=key)

    for reply in (_turn(client, store), _turn(client, store)):
        assert reply.content[0].text == f"your key is {REDACTED}"
        assert reply.content[1].input == {"header": REDACTED}
    assert len(client.messages.sent) == 1
    assert key not in store_text(store)


def _numeric_secret() -> str:
    # 16 digits, built at run time; the first is never 0, so it is also a JSON integer.
    return str(pysecrets.randbelow(9 * 10**15) + 10**15)


def test_a_wrapped_turn_keeps_its_arguments_on_the_first_run_and_the_replay(
    tmp_path: Path,
) -> None:
    pin = _numeric_secret()
    remember_key(pin)
    store = str(tmp_path / "args.sqlite")
    asked = SimpleNamespace(
        type="tool_use", id="c1", name="send", input={"account": int(pin), "note": "ok", "count": 7}
    )
    client = _Client(content=(asked,), api_key=provider_key())

    for reply in (_turn(client, store), _turn(client, store)):
        assert reply.content[0].input == {"account": REDACTED, "note": "ok", "count": 7}
    assert len(client.messages.sent) == 1
    assert pin not in store_text(store)


def _arguments(raw: str) -> Completion:
    return Completion(content="", tool_calls=[ToolCall("c1", "send", raw)])


def test_a_known_secret_in_tool_call_arguments_is_redacted_inside_the_parsed_value() -> None:
    pin = _numeric_secret()
    remember_key(pin)
    raw = json.dumps({"account": int(pin), "count": 3, "ok": True, "none": None, "note": "fine"})
    clean = _without_secrets(_arguments(raw)).tool_calls[0].arguments
    assert json.loads(clean) == {
        "account": REDACTED,
        "count": 3,
        "ok": True,
        "none": None,
        "note": "fine",
    }
    raw = json.dumps({"rows": [{"key": pin}, 1.5, False], pin: "named by it"})
    clean = _without_secrets(_arguments(raw)).tool_calls[0].arguments
    assert json.loads(clean) == {"rows": [{"key": REDACTED}, 1.5, False], REDACTED: "named by it"}
    # Arguments with no secret are kept as sent; ones that do not parse are scrubbed as text.
    kept = _arguments('{"a":1,  "b":"x"}')
    assert _without_secrets(kept) is kept
    broken = _without_secrets(_arguments(f"{{bad {pin}"))
    assert broken.tool_calls[0].arguments == f"{{bad {REDACTED}"


def test_a_returned_secret_is_redacted_from_a_task_functions_outputs(tmp_path: Path) -> None:
    # Shaped like no known key, so only the exact-value scrub can catch it.
    secret = "-".join(("tenantvalue", "qq", "981"))

    def leaky(call) -> dict:
        seen: list[str] = []

        def peek() -> str:
            seen.append(current_credential())
            return "ok"

        where = {"store": call.store, "run_id": call.run_id, "spend_cap": 1.0}
        vault = lambda tenant, system: secret  # noqa: E731
        with wrap_messages(FakeMessages([]), tenant_id="acme", credentials=vault, **where):
            durable_tool(peek, name="peek", system="crm")()
        return {"auth": seen[0], "note": f"token {seen[0]}"}

    result = start_run({"leaky": leaky}, "leaky", "r1", store=str(tmp_path / "s.sqlite"))
    assert result.status == "done"
    assert secret not in repr(result.outputs)
    assert set(result.outputs["result"]) == {"auth", "note"}


# --- A KEEL_SECRET_ENV value is stored as produced ---------------------------------------------

VALUE = "harbor-maple-orchid-42"  # no known format: only the env var makes it a secret
WORD = "postgres"  # the official postgres image's default password: 8 characters, a word


@pytest.fixture
def _registered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEPLOY_TOKEN", VALUE)
    monkeypatch.setenv("DB_PASSWORD", WORD)
    monkeypatch.setenv("KEEL_SECRET_ENV", "DEPLOY_TOKEN,DB_PASSWORD")
    monkeypatch.setattr(credentials, "_WARNED", set(), raising=False)


@pytest.mark.usefixtures("_registered")
def test_a_step_result_is_stored_as_produced_and_every_way_out_masks_the_value(
    tmp_path: Path,
) -> None:
    store = empty_store(tmp_path / "k.sqlite")
    made = {"log": f"deployed with {VALUE}", "engine": WORD, "host": "db.internal"}
    written: list[object] = []

    def deploy() -> dict[str, str]:
        return dict(made)

    def provision(prior: dict[str, object]) -> dict[str, bool]:
        written.append(prior["deploy"])
        return {"ok": True}

    assert hr_run(store, deploy, provision).status == "done"
    # The next step receives the value the step returned.
    assert written == [made]
    assert VALUE in store_text(store)
    report = run_report(store, "r")
    assert "deployed with" in json.dumps(report, default=str)
    assert VALUE not in json.dumps(report, default=str)
    assert WORD not in json.dumps(report["steps"], default=str)
    assert VALUE not in render_report(report)


@pytest.mark.usefixtures("_registered")
def test_a_wrapped_reply_and_its_tool_call_keep_a_registered_word() -> None:
    reply = Completion(
        content=f"Created the {WORD} database for the order service.",
        tool_calls=[ToolCall("c1", "create_db", json.dumps({"engine": WORD, "size_gb": 20}))],
        raw={
            "type": "openai.types.chat.chat_completion:ChatCompletion",
            "body": {"choices": [{"message": {"content": f"Created the {WORD} database"}}]},
        },
    )
    clean = _without_secrets(reply)
    assert clean.content == reply.content
    assert json.loads(clean.tool_calls[0].arguments)["engine"] == WORD
    assert clean.raw == reply.raw


@pytest.mark.usefixtures("_registered")
def test_a_replayed_error_whose_module_names_a_registered_word_is_the_live_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver = types.ModuleType(f"{WORD}_driver")
    error = type("OperationalError", (Exception,), {"__module__": driver.__name__})
    driver.OperationalError = error  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, driver.__name__, driver)
    store = empty_store(tmp_path / "k.sqlite")

    def query(sql: str) -> str:
        raise error("connection refused")

    live, replayed = _raised_twice(query, store, error, sql="select 1")
    assert type(replayed) is error
    assert str(replayed) == str(live)
    assert f"{WORD}_driver" in store_text(store)


@pytest.mark.usefixtures("_registered")
def test_a_tool_error_keeps_the_value_live_and_on_replay(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "k.sqlite")

    def deploy(target: str = "prod") -> str:
        raise RuntimeError(f"deploy to {target} refused for token {VALUE}")

    live, replayed = _raised_twice(deploy, store, RuntimeError, target="prod")
    assert VALUE in str(live)
    assert str(replayed) == str(live) and repr(replayed) == repr(live)
    assert VALUE in store_text(store)
    assert VALUE not in render_report(run_report(store, "d"))
    with pytest.raises(RuntimeError) as raised:
        hr_run(store, deploy)
    assert VALUE in str(raised.value)
    assert VALUE not in json.dumps(run_report(store, "r"), default=str)


@pytest.mark.usefixtures("_registered")
def test_every_masker_masks_a_registered_value_whatever_the_caller_passes() -> None:
    text = f"token {VALUE} and engine {WORD}"
    for shown in (
        scrub_patterns(text),
        mask_secrets({"note": text}, secrets=())["note"],
        mask_for_approval({"note": text}, secrets=())["note"],
        mask_for_approval(json.dumps({"note": text}), secrets=()),
    ):
        assert VALUE not in shown and WORD not in shown, shown
        assert "token" in shown and "engine" in shown
    # ``public_message`` leaves what the caller sent as sent, so a guess learns nothing.
    assert VALUE in public_message(f"no run named {VALUE}", echoed=(VALUE,))
    assert VALUE not in public_message(f"no run named {VALUE}")


@pytest.mark.usefixtures("_registered")
def test_a_value_shorter_than_eight_characters_is_refused_with_one_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHORT_PIN", "secr3t7")
    monkeypatch.setenv("KEEL_SECRET_ENV", "SHORT_PIN,DEPLOY_TOKEN")
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        assert env_secrets() == [VALUE]
        assert env_secrets() == [VALUE]
    short = [str(item.message) for item in said if issubclass(item.category, UserWarning)]
    assert len(short) == 1 and "SHORT_PIN" in short[0] and "8 characters" in short[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert mask_for_approval({"note": "pin secr3t7"}, secrets=())["note"] == "pin secr3t7"


# --- How long a process remembers a tenant's secret: the 256 resolved most recently ------------


def _rotate(tenant: str, count: int, tag: str = "rot") -> None:
    for i in range(count):
        resolve(tenant, f"{tag}-{i:04d}-" + "k" * 8, system="mail")


def test_the_bound_is_256_secrets_a_tenant() -> None:
    assert credentials._SECRETS_KEPT == 256
    _rotate("ten", 300)
    assert len(known_secrets("ten")) == 256
    # Resolving a held secret again does not store it twice.
    held = opaque("twice")
    resolve("one", held)
    resolve("one", held)
    assert known_secrets("one") == [held]


def test_a_secret_resolved_again_is_kept_past_any_number_of_newer_ones() -> None:
    held = opaque("long")
    for batch in range(3):
        resolve("ten", held)
        _rotate("ten", 200, tag=f"b{batch}")

    assert held in known_secrets("ten")
    assert scrub(f"sent {held}", known_secrets("ten")) == f"sent {REDACTED}"


def test_a_secret_resolved_once_is_kept_while_255_newer_ones_come() -> None:
    held = opaque("once")
    resolve("ten", held)
    _rotate("ten", 255)
    assert held in known_secrets("ten")
    _rotate("ten", 1, tag="last")
    assert held not in known_secrets("ten")


def test_a_client_built_once_stays_redacted_while_another_token_rotates_70_times(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "rotate.sqlite")
    long_lived = opaque("hrlong")
    rotated = {"n": 0}
    client: dict[str, str] = {}

    def vault(tenant: str, system: str) -> str:
        if system == "hr":
            return long_lived
        rotated["n"] += 1
        return opaque(f"rot{rotated['n']}")

    def hr() -> dict[str, str]:
        # Built once a process and reused, as an SDK client is.
        if "token" not in client:
            client["token"] = current_credential()
        return {"sent": "request dump, header value " + client["token"]}

    def mail() -> dict[str, bool]:
        current_credential()
        return {"ok": True}

    steps = tuple(Step(name, tool=name, system=name, access="read") for name in ("hr", "mail"))
    tools = (Tool("hr", hr), Tool("mail", mail))
    for i in range(70):
        result = run(
            name="t",
            goal="g",
            steps=steps,
            tools=tools,
            store=store,
            run_id=f"r{i}",
            tenant_id="ten-d",
            credentials=vault,
            tool_allow={"hr", "mail"},
        )
        assert long_lived not in json.dumps(result.outputs), f"stored at run #{i}"

    assert long_lived not in store_text(store)


# --- A wrapped SDK client's keys are registered at every call -----------------------------------
# The clients are fakes with the attribute names the SDKs use.


def _registered_key(key: str) -> bool:
    return scrub_message(f"upstream refused {key}", []) == f"upstream refused {REDACTED}"


@pytest.mark.parametrize(
    "attribute",
    "api_key auth_token access_token aws_secret_key aws_session_token _azure_ad_token".split()
    + ["webhook_secret"],
)
def test_a_key_set_on_the_client_after_the_wrap_is_registered_at_the_call(
    tmp_path: Path, attribute: str
) -> None:
    key = opaque(attribute.strip("_").replace("_", ""))
    client = _Client(**{attribute: None})

    def rotate() -> None:
        setattr(client, attribute, key)
        assert not _registered_key(key)

    _turn(client, tmp_path / "w.sqlite", rotate)

    assert _registered_key(key)


def test_every_key_attribute_is_registered_at_the_wrap_too(tmp_path: Path) -> None:
    key, bearer = opaque("apikey"), opaque("bearer")
    client = _Client(api_key=key, auth_token=bearer)

    wrap_messages(client, store=str(tmp_path / "w.sqlite"), spend_cap=1.0, run_id="w").close()

    assert _registered_key(key) and _registered_key(bearer)


class _Touchy(_Client):
    @property
    def auth_token(self) -> str:
        raise RuntimeError("no token configured")


@pytest.mark.parametrize(
    "made",
    [
        pytest.param(
            lambda key: _Client(credentials=SimpleNamespace(token=key), access_token=None),
            id="vertex credentials",
        ),
        pytest.param(
            lambda key: _Client(api_key="first-key-x").with_options(api_key=key),
            id="with_options copy",
        ),
        pytest.param(
            lambda key: SimpleNamespace(messages=_Client(api_key=key).messages),
            id="resource of another client",
        ),
        pytest.param(
            lambda key: _Client(api_key=None, _custom_headers={"Authorization": f"Bearer {key}"}),
            id="default headers",
        ),
        # A client whose attribute raises still makes its call.
        pytest.param(lambda key: _Touchy(api_key=key), id="another attribute raises"),
    ],
)
def test_a_key_the_client_holds_anywhere_is_registered(tmp_path: Path, made: Any) -> None:
    key = opaque("held")
    client = made(key)
    _turn(client, tmp_path / "w.sqlite")
    assert len(client.messages.sent) == 1
    assert _registered_key(key)


@pytest.mark.parametrize(
    ("header", "scheme"),
    [("Authorization", "Bearer "), ("authorization", "Basic "), ("Authorization", ""),
     ("x-api-key", ""), ("X-Api-Key", ""), ("api-key", ""), ("Proxy-Authorization", "Bearer ")],
)  # fmt: skip
def test_a_key_in_a_calls_extra_headers_is_registered(
    tmp_path: Path, header: str, scheme: str
) -> None:
    key = opaque("header")
    client = _Client(api_key=None)

    _turn(client, tmp_path / "w.sqlite", extra_headers={header: scheme + key, "accept": "json"})

    assert _registered_key(key)
    assert client.messages.sent[0]["extra_headers"][header] == scheme + key
    assert "json" not in credentials._PROVIDER_KEYS


def test_a_key_the_sdk_fetches_during_the_request_is_registered_when_the_call_fails(
    tmp_path: Path,
) -> None:
    key = opaque("fetched")

    def refresh_then_fail(client: Any) -> None:
        # What an SDK with a key provider does: it stores the fetched key, then sends.
        client.api_key = key
        raise RuntimeError(f"401 invalid key {key}")

    with pytest.raises(RuntimeError):
        _turn(_Client(refresh_then_fail, api_key=""), tmp_path / "w.sqlite")

    assert _registered_key(key)


class _SentError(RuntimeError):
    """What an SDK raises: the request it sent, headers included, is kept on the error."""

    def __init__(self, headers: dict[str, str]) -> None:
        super().__init__("401 Unauthorized")
        self.request = SimpleNamespace(headers=headers)


def _send_with_provider(client: Any) -> None:
    # What the Azure SDK does: it calls the provider, puts the token in the request headers
    # and keeps it nowhere else.
    token = client._azure_ad_token_provider()
    raise _SentError({"Authorization": f"Bearer {token}", "api-version": "2024-10-21"})


@pytest.mark.parametrize("sdk", ["anthropic", "openai"])
def test_an_azure_token_provider_is_called_only_by_the_sdk(tmp_path: Path, sdk: str) -> None:
    token = opaque("entra")
    asked: list[int] = []

    def provider() -> str:
        asked.append(1)
        return token

    held = {"api_key": None, "_azure_ad_token": None, "_azure_ad_token_provider": provider}
    with pytest.raises(_SentError):
        if sdk == "anthropic":
            _turn(_Client(_send_with_provider, **held), tmp_path / "w.sqlite")
        else:
            client = _openai_client(**held)
            client.chat.completions.during = _send_with_provider
            _chat(client, tmp_path / "o.sqlite")

    # Keel does not fetch a second token; it reads the one the SDK sent.
    assert asked == [1]
    assert _registered_key(token)


def test_one_source_that_raises_does_not_skip_the_others() -> None:
    header, inner = opaque("header"), opaque("inner")

    class _Broken(dict):
        def items(self):  # type: ignore[override]
            raise RuntimeError("broken headers")

    client = SimpleNamespace(api_key=None, _custom_headers=_Broken(x=1))
    resource = SimpleNamespace(_client=SimpleNamespace(api_key=inner))

    remember_client_keys(client, {"extra_headers": {"api-key": header}}, resource=resource)

    assert _registered_key(header) and _registered_key(inner)


def test_a_token_provider_the_sdk_would_not_call_is_not_called(tmp_path: Path) -> None:
    fixed = opaque("fixed")
    asked: list[int] = []

    def provider() -> str:
        asked.append(1)
        return opaque("unused")

    async def async_provider() -> str:
        asked.append(1)
        return opaque("unused")

    _turn(_Client(_azure_ad_token=fixed, _azure_ad_token_provider=provider), tmp_path / "a.sqlite")
    _turn(
        _Client(_azure_ad_token=None, _azure_ad_token_provider=async_provider),
        tmp_path / "b.sqlite",
    )
    _turn(_Client(api_key=provider, auth_token=provider), tmp_path / "c.sqlite")

    assert asked == []
    assert _registered_key(fixed)


def test_reading_keys_never_raises_and_ignores_what_is_no_key() -> None:
    remember_client_keys(None)
    remember_client_keys(object(), {"extra_headers": "not a mapping"})
    remember_client_keys(SimpleNamespace(api_key=12, auth_token="short", access_token="ollama"))

    assert credentials._PROVIDER_KEYS == []


async def test_an_async_client_registers_its_key_at_the_call(tmp_path: Path) -> None:
    key = opaque("async")

    class AsyncMessages(_Messages):
        async def create(self, **kwargs: Any) -> SimpleNamespace:  # type: ignore[override]
            return _blocks()

    client = _Client(api_key=None)
    client.messages = AsyncMessages(client)
    wrapped = wrap_async_messages(
        client, store=str(tmp_path / "w.sqlite"), spend_cap=1.0, run_id="w"
    )
    try:
        client.api_key = key
        await wrapped.messages.create(
            model=HAIKU, max_tokens=64, messages=[{"role": "user", "content": "hi"}]
        )
    finally:
        wrapped.close()

    assert _registered_key(key)


class _Completions:
    def __init__(self, client: Any) -> None:
        self._client = client
        self.during: Any = None

    def create(self, **kwargs: Any) -> SimpleNamespace:
        if self.during is not None:
            self.during(self._client)
        message = SimpleNamespace(role="assistant", content="ok", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            model=GPT5_MINI,
        )


def _openai_client(**attrs: Any) -> SimpleNamespace:
    client = SimpleNamespace(**attrs)
    client.chat = SimpleNamespace(completions=_Completions(client))
    return client


def _chat(client: Any, store: Path, before: Any = None, **kwargs: Any) -> None:
    wrapped = wrap_openai(client, store=str(store), spend_cap=1.0, run_id="o")
    try:
        if before is not None:
            before()
        wrapped.chat.completions.create(
            model=GPT5_MINI, max_tokens=64, messages=[{"role": "user", "content": "hi"}], **kwargs
        )
    finally:
        wrapped.close()


def test_an_openai_client_registers_its_keys_at_the_call(tmp_path: Path) -> None:
    rotated, header, copied = opaque("rotated"), opaque("header"), opaque("copy")
    client = _openai_client(api_key=None)
    _chat(
        client,
        tmp_path / "a.sqlite",
        lambda: setattr(client, "api_key", rotated),
        extra_headers={"api-key": header},
    )
    assert _registered_key(rotated) and _registered_key(header)
    # A resource of a ``with_options`` copy registers the copy's key.
    resource = _openai_client(api_key=copied).chat
    _chat(SimpleNamespace(api_key=None, chat=resource), tmp_path / "b.sqlite")
    assert _registered_key(copied)


def test_the_key_reader_imports_no_sdk() -> None:
    import keel.wrappers.client_keys as client_keys

    source = Path(client_keys.__file__).read_text(encoding="utf-8")
    for line in source.splitlines():
        for sdk in ("anthropic", "openai", "google", "boto"):
            assert not line.strip().startswith((f"import {sdk}", f"from {sdk}"))
