"""Broad masking: what every way out but the approval view masks (``mask_secrets``).

It masks what the approval view masks (exact registered values in every encoding, whole tokens
of a known format, PEM blocks, JWTs), then a value under a key whose name holds a strong secret
word (``is_secret_name``), then three shapes in text: the token after ``Bearer``, the password
of ``scheme://user:password@host``, and the value after a strong name written ``name=value``,
``name: value`` or ``"name": "value"``. A text that is one whole JSON document is masked as
the data it holds. Nothing else: no value heuristics, command flags or layouts. What it does not
catch is listed in SECURITY.md, "Known masking gaps"; registering the secret is the fix.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import random
import string
import time
import urllib.parse
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.secret_cases import (
    NEWER_KEY_SHAPES,
    ORDINARY_KEY_LOOKALIKES,
    SECRET_HEADERS,
    SK,
    generated,
    page,
    serving,
)

from keel import Step, Tool, run, run_report
from keel.ops.report import render_report
from keel.runtime import secret_names
from keel.runtime.credentials import REDACTED, public_message, scrub_message, scrub_patterns
from keel.runtime.secret_names import (
    is_secret,
    is_secret_name,
    known_formats,
    mask_for_approval,
    mask_secrets,
    url_password_spans,
)
from keel.runtime.tasks import Call
from keel.store.db import Store
from keel.store.events import Event, EventLog
from keel.store.readonly import open_readonly
from keel.telemetry import _content
from keel.temporal.worker import _public

MASK = "***"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEEL_SECRET_NAMES", raising=False)
    monkeypatch.delenv("KEEL_SECRET_ENV", raising=False)
    monkeypatch.setenv("KEEL_OPERATORS", "")


def _formats(text: str) -> str:
    """``text`` with only the known formats masked."""

    return known_formats(text, REDACTED)


# --- The name rule -----------------------------------------------------------------------------
# A value under a key whose name holds a strong secret word is masked, whatever it looks like;
# ``token`` counts as the end of the last part only (``github_token``, ``x-auth-token``, not
# ``token_count``). Names split at ``_``, ``-``, ``.``, ``/``, spaces and case changes, digits
# dropped. A value under any other name is masked only for its exact value or a known format.

M, S = "masked", "shown"
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.c2lnbmF0dXJlX2hlcmU"
PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA0Z3VS5JJcds3xfn\n"
    "-----END RSA PRIVATE KEY-----"
)

ROWS: list[tuple[str, object, str]] = [
    # A strong word in any part masks any value.
    ("password", "abc", M),
    ("Password", "abc", M),
    ("PASSWD", "abc", M),
    ("db_password", "abc", M),
    ("DB_PASSWORD_PROD", "abc", M),
    ("password_confirmation", "abc", M),
    ("userPasswd", "abc", M),
    ("passphrase", "abc", M),
    ("gpg_passphrase", "abc", M),
    ("secret", "abc", M),
    ("client_secret", "abc", M),
    ("client.secret", "abc", M),
    ("SecretString", "abc", M),
    ("SECRET_KEY_BASE", "8f3c2a1b9d", M),
    ("aws_secret_access_key", "abc", M),
    ("secretAccessKey", "abc", M),
    ("secrets", "abc", M),
    ("api_key", "abc", M),
    ("apikey", "abc", M),
    ("API_KEY", "abc", M),
    ("X-API-Key", "abc", M),
    ("x_api_key", "abc", M),
    ("private_key", "abc", M),
    ("privateKey", "abc", M),
    ("access_key", "abc", M),
    ("accessKey", "abc", M),
    ("signing_key", "abc", M),
    ("encryption_key", "abc", M),
    ("credential", "abc", M),
    ("credentials", "abc", M),
    ("google_credentials", "abc", M),
    ("cookie", "abc", M),
    ("Set-Cookie", "abc", M),
    ("sessionCookie", "abc", M),
    ("Authorization", "abc", M),
    ("Proxy-Authorization", "abc", M),
    ("token", "abc", M),
    ("access_token", "abc", M),
    ("refresh_token", "abc", M),
    ("x-auth-token", "abc", M),
    ("github_token", "abc", M),
    ("csrftoken", "abc", M),
    ("bearerToken", "abc", M),
    ("password", 12345678, M),
    ("password", b"abc", M),
    ("api_key", {"value": "abc"}, M),
    # A value of a known format, a JWT or a PEM block is masked under any name.
    ("note", "ghp_16C7e42F292c6912E7710c838347Ae178B4a", M),
    ("note", "glpat-abcdefghij0123456789", M),
    ("note", "xoxb-123456789012-abcdefghij", M),
    ("note", "AKIAIOSFODNN7EXAMPLE", M),
    ("note", "sk-ant-api03-" + "Ab3dEf7hIj9kLm1nOp2q" * 2, M),
    ("note", JWT, M),
    ("note", PEM, M),
    # Any other name shows its value: an ordinary last part, a word that only contains a
    # strong one, an ambiguous word, or an empty value.
    ("note", "x9F2kQ7pL3vB8nR4", S),
    ("token_count", 12, S),
    ("max_tokens", 4096, S),
    ("input_tokens", 10, S),
    ("token_type", "Bearer", S),
    ("tokenizer", "cl100k", S),
    ("author", "Ana", S),
    ("authority", "x", S),
    ("auth_amount", 7777, S),
    ("secretary", "Dana", S),
    ("keyboard", "us", S),
    ("key", "abc", S),
    ("db_pass", "abc", S),
    ("pwd", "abc", S),
    ("pin", "1234", S),
    ("session", "abc", S),
    ("session_id", "abc", S),
    ("sessionId", "sess-42", S),
    ("signature", "abc", S),
    ("otp", "123456", S),
    ("auth", "abc", S),
    ("password", "", S),
    ("password", None, S),
    ("password", True, S),
]


@pytest.mark.parametrize(("name", "value", "expected"), ROWS)
def test_every_way_out_shows_the_row_as_the_table_says(
    name: str, value: object, expected: str
) -> None:
    shown = mask_secrets({name: value})[name]
    assert (shown != value) == (expected == M), (name, value, shown)
    if isinstance(value, bytes | dict):
        return
    # The same field inside text, as JSON writes it, and as a log writes ``name=value``.
    plain = json.dumps(value)
    in_json = mask_secrets("sent " + json.dumps({name: value}))
    assert (plain not in in_json) == (expected == M and value != ""), (name, value, in_json)
    if isinstance(value, str) and value and " " not in value and "\n" not in value:
        logged = mask_secrets(f"sent {name}={value} ok")
        assert (value not in logged) == (expected == M), (name, value, logged)


def test_the_name_rule_takes_names_of_any_type() -> None:
    assert is_secret_name("db_password_prod") and is_secret_name("API_KEY_2")
    assert not is_secret_name(None) and not is_secret_name(7) and not is_secret_name("  ")
    assert not is_secret("password", None) and not is_secret("password", False)
    assert is_secret("password", 0)


def test_users_add_their_own_secret_words(monkeypatch: pytest.MonkeyPatch) -> None:
    assert mask_secrets({"customer_ssn": "123"}) == {"customer_ssn": "123"}
    monkeypatch.setenv("KEEL_SECRET_NAMES", "ssn, card-pin, db_pass")
    assert mask_secrets({"customer_ssn": "123", "cardPin": "9", "DB_PASS": "x"}) == {
        "customer_ssn": "***",
        "cardPin": "***",
        "DB_PASS": "***",
    }
    assert mask_secrets("login db_pass=hunter2 ok") == "login db_pass=*** ok"
    # A name with no such word still shows its value.
    assert mask_secrets({"ssn_like": "x", "session": "y"})["session"] == "y"


@pytest.mark.parametrize("header", SECRET_HEADERS)
def test_a_generated_value_under_a_secret_header_is_masked_in_any_case_and_joiner(
    header: str,
) -> None:
    key = generated()
    assert is_secret(header, key)
    assert mask_secrets({header: key}) == {header: "***"}
    # A Temporal error's details too.
    shown = _public({"request": {"headers": {header: key, "accept": "json"}}}, None)
    assert key not in shown
    assert json.loads(shown) == {"request": {"headers": {header: REDACTED, "accept": "json"}}}


@pytest.mark.parametrize(
    "name",
    [
        "db_password",
        "passphrase",
        "api_key",
        "client_secret",
        "SECRET_KEY_BASE",
        "csrftoken",
        "access_token",
        "refresh_token",
        "password",
        "token",
    ],
)
def test_the_run_page_and_the_message_patterns_read_the_one_rule(name: str) -> None:
    assert mask_secrets(json.dumps({name: "abc"})) == f'{{"{name}": "***"}}'
    assert scrub_patterns(f"{name}=abc") == f"{name}={REDACTED}"
    text = scrub_patterns(f"https://hr.example/v1?{name}=abc123&page=2")
    assert text == f"https://hr.example/v1?{name}={REDACTED}&page=2"


@dataclasses.dataclass
class _Request:
    url: str
    api_key: str


def test_temporal_error_details_lose_a_dataclass_field_named_as_a_secret() -> None:
    key = generated()
    shown = _public([_Request("https://hr.example/v1", key), {"token": key.encode()}], None)
    assert key not in shown
    assert f"api_key='{REDACTED}'" in shown and f'"token": "{REDACTED}"' in shown


# --- Messages: the known formats and the three text shapes -------------------------------------

# A key with a word joined after it: the whole ``sk-`` word goes, as the approval view masks it.
WORDS_JOINED_AFTER_A_KEY = ("_expired", "-old", "_backup", "-rotated-2024")

# Text that is not a key and is redacted anyway, the price of catching every DeepSeek, Qwen
# and LiteLLM key: an MD5 or SHA-1 in a branch name, a ``uuid.hex``, and 22 characters that
# mix two kinds, with upper case when they hold ``-`` or ``_``, a LiteLLM key's shape.
KEY_SHAPED_TEXT = (
    ("git checkout feature/" + SK + "9dd4e461268c8034f5c8564e155c67a6", "git checkout feature/"),
    ("pushed refs/heads/" + SK + "11f6ad8ec52a2984abaafd7c3b516503785c2072", "pushed refs/heads/"),
    ("ticket " + SK + "3f2a9c1e7b4d4e0f9a1b2c3d4e5f6071", "ticket "),
)

# Two made-up parts of a key, and a password, assembled so no literal reads as a secret.
A, B, PW = "Ab" + "3f9c1e2d4a5b6c7d8e", "Ab" + "0a1b2c3d4e5f6a7b8c", "hunter" + "2" + "pw"


@pytest.mark.parametrize(
    ("message", "cleaned"),
    [
        (
            "GET https://hr.example/v1?api_key=sk-live-999&page=2 timed out",
            f"GET https://hr.example/v1?api_key={REDACTED}&page=2 timed out",
        ),
        # Only the credential goes: the comma after it stays.
        (
            "login failed: password=hunter2, user=sam",
            f"login failed: password={REDACTED}, user=sam",
        ),
        (
            "headers {'Authorization': 'Bearer eyJhbGciOi.J9.sig', 'Accept': 'json'}",
            f"headers {{'Authorization': 'Bearer {REDACTED}', 'Accept': 'json'}}",
        ),
        ("Authorization: sk-live-12345678 was refused", f"Authorization: {REDACTED} was refused"),
        ("invalid x-api-key: abcd1234efgh5678", f"invalid x-api-key: {REDACTED}"),
        ('{"api-key": "Zq9-longlonglong"}', f'{{"api-key": "{REDACTED}"}}'),
        ("X-Api-Key=plainlowercasekeyvalue", f"X-Api-Key={REDACTED}"),
        ("key sk-ant-api03-AbC9_dEf-123456789012 was revoked", f"key {REDACTED} was revoked"),
        ("got sk-proj-T3stT3stT3stT3stT3stT3st.", f"got {REDACTED}."),
        ("(sk-" + "a1B2" * 12 + ")", f"({REDACTED})"),
        ("sk-svcacct-Xy7_Xy7-Xy7_Xy7-Xy7_Xy7 in use", f"{REDACTED} in use"),
        ("admin sk-admin-Qq4Qq4Qq4Qq4Qq4Qq4Qq4Qq4 revoked", f"admin {REDACTED} revoked"),
        ("api-key: " + "3f2a9c1e" * 4, f"api-key: {REDACTED}"),
        ('{"x-api-key": "' + "AKIAZQ3" + "EXAMPLE7KEY9" + '"}', f'{{"x-api-key": "{REDACTED}"}}'),
        ("x-api-key: dGhpc2lzYWtleQ+/==padd", f"x-api-key: {REDACTED}"),
        *(
            (f"upstream 401 for {key}.", f"upstream 401 for {REDACTED}.")
            for key in NEWER_KEY_SHAPES.values()
        ),
        *((text, before + REDACTED) for text, before in KEY_SHAPED_TEXT),
        (
            "branch " + SK + "11f6ad8ec52a2984abaafd7c3b516503785c2072-fix-login merged",
            f"branch {REDACTED} merged",
        ),
        ("branch " + SK + "1234-Fix-Login-Timeout merged", f"branch {REDACTED} merged"),
        *(
            (f"cache {key}{word} for team", f"cache {REDACTED} for team")
            for key in NEWER_KEY_SHAPES.values()
            for word in WORDS_JOINED_AFTER_A_KEY
        ),
        # A strong name masks whatever its value looks like: a scheme word and the value after
        # it, and a placeholder, which is not told apart from a secret.
        ("authorization: denied for sam", f"authorization: {REDACTED} sam"),
        ("Authorization: SSWS 00QCjAl4MlV-WPXM0Hmj", f"Authorization: {REDACTED}"),
        ("api-key: missing", f"api-key: {REDACTED}"),
        ("api-key: not_configured_yet", f"api-key: {REDACTED}"),
        ("x-api-key: REPLACE_WITH_KEY_FROM_VAULT_2", f"x-api-key: {REDACTED}"),
        ('config {"api-key": "your-api-key-goes-here"}', f'config {{"api-key": "{REDACTED}"}}'),
        # A quoted value under a quoted secret name goes to its closing quote.
        ("sent {'password': 'hunter2'}", f"sent {{'password': '{REDACTED}'}}"),
        ('sent {"token": "x9F2kQ7pL3vB8nR4", "n": 1}', f'sent {{"token": "{REDACTED}", "n": 1}}'),
        ('sent {"Refresh-Token" : "a b"}', f'sent {{"Refresh-Token" : "{REDACTED}"}}'),
        ("{'secret': 'it\\'s'}", f"{{'secret': '{REDACTED}'}}"),
        ('{"client_secret": "a\\"b", "x": "y"}', f'{{"client_secret": "{REDACTED}", "x": "y"}}'),
        ("the password: 'hunter2' was refused", f"the password: '{REDACTED}' was refused"),
        (f'sent {{"api_key": "{A} {B}"}}', f'sent {{"api_key": "{REDACTED}"}}'),
        (f"sent {{'api_key': '{A},{B}'}}", f"sent {{'api_key': '{REDACTED}'}}"),
        (f'sent {{"x-api-key": "{A};{B}"}}', f'sent {{"x-api-key": "{REDACTED}"}}'),
        (f'sent {{"apiKey":"{A} {B}"}}', f'sent {{"apiKey":"{REDACTED}"}}'),
        (
            f'sent {{"Authorization": "Bearer {A},{B}"}}',
            f'sent {{"Authorization": "Bearer {REDACTED}"}}',
        ),
        (
            f"sent {{'authorization': 'Basic {A} {B}'}}",
            f"sent {{'authorization': 'Basic {REDACTED}'}}",
        ),
        # A URL's password, whole when it holds an ``@``.
        (f"see postgresql://app:{A}@db/x", f"see postgresql://app:{REDACTED}@db/x"),
        (
            f"amqp://svc:{PW}@{PW}@queue.internal/vhost",
            f"amqp://svc:{REDACTED}@queue.internal/vhost",
        ),
    ],
)
def test_a_message_loses_what_reads_as_a_secret(message: str, cleaned: str) -> None:
    assert scrub_patterns(message) == cleaned
    assert scrub_message(message, []) == cleaned


@pytest.mark.parametrize(
    "message",
    [
        "Basic authentication is required",
        "the bearer token expired",
        "primary key=42 is missing",
        "no manager for h-9",
        "GET /hires?page=2&sort=name returned 500",
        "the x-api-key header is required",
        "task-sk-1234567890123456789012 failed",
        "sk-learn-pipeline-for-text-classes",
        *ORDINARY_KEY_LOOKALIKES,
        # Lookalikes for the Groq and xAI shapes and the boundaries escapes and colour codes make.
        "model xai-grok-beta is not available",
        "model xai-grok-2-vision-1212 replied",
        "x" + "ai-" + "abcdefghijklmnopqrstuvwxyzabcdefghijklmnop is one kind of character",
        "g" + "sk_" + "0123456789012345678901234567890123456789 is digits only",
        "\x1b[1msk-learn_preprocessing_pipeline_v2\x1b[0m failed",
        "next=%2520sk-learn_preprocessing_pipeline_v2",
        '{"msg": "\\u003csk-chemicals_guide_1_2025_pipeline_release\\u003e"}',
        # Names that are no secret pair.
        "sent {'token_count': 'abc', 'secretary': 'Dana'}",
        'sent {"tokens": "abc", "auth_amount": 5}',
        'the token field was empty: {"token": ""}',
        "connect failed: host=db1 auth_amount=5",
        # URLs with no password, and a URL password that would cross a quote or a comma.
        "GET https://deploy@git.internal/repo.git failed",
        "GET https://example.test:8443/users/@dana:admin/profile failed",
        "GET https://example.test/feed?to=dana@example.test:25 failed",
        "see http://[::1]:8000/runs and mail dana@example.test",
        "ratio 3:4 @ noon, path C://temp/a:b",
        '{"url":"https://api.example.com:8443","owner":"jane@example.com"}',
        "{'url': 'https://api.example.com:8443', 'owner': 'jane@example.com'}",
        '"https://h:1",x@y',
    ],
)
def test_ordinary_messages_are_left_alone(message: str) -> None:
    """The known formats keep every lookalike, and so does the rest of broad masking where the
    text names no secret."""

    assert _formats(message) == message
    if "sk-" not in message:
        assert scrub_patterns(message) == message
        assert scrub_message(message, []) == message


@pytest.mark.parametrize(
    ("scheme", "user"),
    [("postgresql", "app"), ("https", "deploy"), ("redis", ""), ("mysql", "root")],
)
def test_a_url_password_is_redacted_for_every_scheme(scheme: str, user: str) -> None:
    text = f"cannot connect to {scheme}://{user}:{PW}@db.internal:5432/x after 3 tries"
    for clean in (scrub_message(text, []), scrub_patterns(text)):
        assert clean == (
            f"cannot connect to {scheme}://{user}:{REDACTED}@db.internal:5432/x after 3 tries"
        )
    # What leaves the process also goes through the Postgres rule, which writes its own mark.
    assert PW not in public_message(text)
    assert "@db.internal:5432/x after 3 tries" in public_message(text)


PEM_KEY = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    "MIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu\n"
    "KUpRKfFLfRYC9AIKjbJTWit+CqvjWYzvQwECAwEAAQ==\n-----END RSA PRIVATE KEY-----"
)
JWT_SECRET = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJTRUNSRVQifQ.c2lnbmF0dXJlLWJ5dGVz"


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ('{\n  "api_key": [\n    "L1-secret"\n  ]\n}', "L1-secret"),
        ('{"password": {"value": "N1-secret", "more": [1, {"a": 2}]}}', "N1-secret"),
        ('"token": "ab\\"E1-secret"', "E1-secret"),
        ("{'password': 'R1-secret'}", "R1-secret"),
        ('body: {\\"token\\": \\"J1xq9Lk2s3cr8Zp\\"}', "J1xq9Lk2s3cr8Zp"),
        ("Authorization: Basic QkFTSUNTRUNSRVQxMjM0NTY=", "QkFTSUNTRUNSRVQxMjM0NTY"),
        ("sent Authorization: Bearer x9F2kQ7pL3vB8nR4aZ to the HR system", "x9F2kQ7pL3vB8nR4aZ"),
        ("connect failed: db_password=S3CRET host=db1", "S3CRET"),
        ("connect failed: DB_PASSWORD=S3CRET host=db1", "S3CRET"),
        ("sent x-auth-token: S3CRET", "S3CRET"),
        ('config {"db_password": "S3CRET"}', "S3CRET"),
        ("Cookie: connect.sid=S3CRET; a=1", "S3CRET"),
        # A PEM private key and a JWT, under any name.
        (PEM_KEY, "MIIBOgIB"),
        (PEM_KEY.replace("RSA ", ""), "MIIBOgIB"),
        (PEM_KEY.replace("RSA", "OPENSSH"), "MIIBOgIB"),
        (PEM_KEY.replace("RSA", "ENCRYPTED"), "MIIBOgIB"),
        (json.dumps({"key_material": PEM_KEY}), "MIIBOgIB"),
        (f"key {PEM_KEY}", "MIIBOgIB"),
        # No END line: the base64 after the header goes.
        ("-----BEGIN EC PRIVATE KEY-----\nMHcCAQEEIBCdefGhijkLMNOP", "MHcCAQEE"),
        (JWT_SECRET, "eyJ"),
        (f"session={JWT}", "eyJ"),
        (json.dumps({"id_hint": JWT_SECRET}), "eyJ"),
        (f"ws://host/socket?ticket={JWT}&v=2", "eyJ"),
        ("eyJhbGciOiJub25lIn0.eyJzdWIiOiJ4In0.", "eyJ"),
        (f"bad {JWT}", "eyJzdWIi"),
    ],
)
def test_the_text_layer_takes_each_shape(text: str, secret: str) -> None:
    for shown in (mask_secrets(text), mask_secrets({"blob": text})["blob"]):
        assert secret not in shown and MASK in shown, shown
    # The logs and Temporal errors read ``scrub_message``: the same shapes go.
    assert secret not in scrub_message(text, [])


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("tokens: 4 token_count: 5 max_tokens: [1] author: Ana", None),
        # ``mytoken`` and ``mypassword`` name secrets. A list or an object after a name in text
        # is not read (SECURITY.md, "Known masking gaps").
        ("mytoken: k9Xq2vLp7Zw", "mytoken: ***"),
        ("mypassword: 1", "mypassword: ***"),
        ('mytoken: ["k9Xq2vLp7Zw"]', None),
        ("-----BEGIN CERTIFICATE-----\nMIIBszCCAVmgAwIBAgIU\n-----END CERTIFICATE-----", None),
        (f"loaded {PEM} for signing", "loaded *** for signing"),
        ("eyJhbGci is how a JWT header starts", None),
        ("AuthenticationError: invalid x-api-key header", None),
        ("CredentialInError: tool output held a known secret", None),
        ("PasswordError: too short", None),
    ],
)
def test_free_text_is_masked_as_the_table_says(text: str, shown: str | None) -> None:
    assert mask_secrets(text) == (text if shown is None else shown)


# --- Generated keys wherever they sit -----------------------------------------------------------

_ALNUM = string.ascii_letters + string.digits
_HEX = "0123456789abcdef"


def _urlsafe(rng: random.Random, size: int) -> str:
    return base64.urlsafe_b64encode(rng.randbytes(size)).decode().rstrip("=")


def _pick(rng: random.Random, alphabet: str, length: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(length))


# Each makes a key in a shape a provider issues, from a seeded generator: no key is written here.
KEY_MAKERS = {
    "LiteLLM, token_urlsafe(16)": lambda rng: SK + _urlsafe(rng, 16),
    "OpenAI legacy, 48 with its marker": lambda rng: (
        SK + _pick(rng, _ALNUM, 20) + "T3Blbk" + "FJ" + _pick(rng, _ALNUM, 20)
    ),
    "48 letters and digits": lambda rng: SK + _pick(rng, _ALNUM, 48),
    "DeepSeek or Qwen, 32 hex": lambda rng: SK + _pick(rng, _HEX, 32),
    "48 lower case and digits": lambda rng: (
        SK + _pick(rng, string.ascii_lowercase + "0123456789", 48)
    ),
    "Anthropic": lambda rng: SK + "ant-api03-" + _urlsafe(rng, 70)[:93] + "AA",
    "OpenAI project": lambda rng: SK + "proj-" + _urlsafe(rng, 117),
    "OpenRouter": lambda rng: SK + "or-v1-" + _pick(rng, _HEX, 64),
    "Groq": lambda rng: "g" + "sk_" + _pick(rng, _ALNUM, 52),
    "xAI": lambda rng: "x" + "ai-" + _pick(rng, _ALNUM, 80),
}

KEY_SURROUNDINGS = (
    "invalid api key {k} (401)",
    "key '{k}' rejected",
    'key "{k}" rejected',
    "cache key {k}_expired for team",
    "rotated {k}-old",
    "key={k}&retry=1",
    "key: {k}",
    "first line\n{k}\nlast line",
    "sent {k}.",
    "{k}",
    # Escapes written as two characters, as repr, JSON and a bytes repr write them.
    "first line\\n{k}\\nlast line",
    "col\\t{k}",
    "HTTP/1.1 401\\r\\n\\r\\n{k}",
    "page\\f{k}",
    "back\\b{k}",
    # A control character as repr writes it.
    "nul\\x00{k}",
    "'feed\\x0c{k}'",
    "C:\\\\keys\\\\{k}",
    'said \\"{k}\\"',
    "said \\'{k}\\'",
    # Percent escapes, upper and lower case, once and twice.
    "GET /x?data=%7B%22key%22%3A%20%22{k}%22%7D",
    "line%0A{k}",
    "a%3a{k}",
    "next=https%3A%2F%2Fapi%2F%3Fq%3D%2520{k}%2520end",
    "q%252F{k}",
    # A \uXXXX escape, as JSON writes a no-break space and Go's encoder writes < and >.
    '"key:\\u00a0{k}"',
    '"\\u003c{k}\\u003e"',
    # A terminal colour code, raw and as repr and JSON write its ESC, colon-form and private.
    "\x1b[1m{k}\x1b[0m",
    "\x1b[38;5;196m{k}",
    "'\\x1b[31m{k}\\x1b[0m'",
    '"\\u001b[1m{k}\\u001b[0m"',
    "\\033[0;31m{k}",
    "\x1b[38:5:196m{k}",
    "\x1b[38:2::255:0:0m{k}",
    "\x1b[>4;2m{k}",
    "\x1b[?25h{k}",
    "\\x1b[<0m{k}",
    # Joined after an sk- word that is no key itself.
    "auth=sk-learn-{k}",
    "model sk-learn_{k}",
    "id=sk-test_run_{k}",
    "id=sk-test_run_{k}_expired",
)


def _written(key: str) -> list[str]:
    """``key`` in every surrounding a log, a repr, JSON, a URL or a terminal writes it in."""

    texts = [template.replace("{k}", key) for template in KEY_SURROUNDINGS]
    texts.append(json.dumps({"error": "unauthorized", "key": key, "retry": False}))
    texts.append(json.dumps({"error": "bad key\n" + key}))
    texts += [repr("bad key\n" + key), repr("bad key\t" + key), repr(b"401\r\n" + key.encode())]
    texts.append("GET /x?data=" + urllib.parse.quote(json.dumps({"key": key})))
    texts.append(urllib.parse.quote(urllib.parse.quote(f"q {key}", safe=""), safe=""))
    texts.append(json.dumps(f"<{key}>").replace("<", "\\u003c").replace(">", "\\u003e"))
    texts.append(json.dumps("key:\u00a0" + key))
    texts += [repr(f"\x1b[31m{key}\x1b[0m"), json.dumps(f"\x1b[1m{key}\x1b[0m")]
    texts += [json.dumps(f"page\f{key}"), json.dumps(f"back\b{key}")]
    texts += [repr(f"nul\x00{key}"), repr(f"feed\x0c{key}"), repr(f"\x1b[38:5:196m{key}")]
    # repr writes a character past U+FFFF it cannot print (private use, a tag) as \U.
    texts += [repr(f"\U000f0000{key}"), repr(f"flag\U000e0001{key}")]
    # The 8-bit CSI, and two-byte escapes: a charset select (tput sgr0) and save cursor.
    texts += [f"\x9b31m{key}", repr(f"\x9b31m{key}"), json.dumps(f"\x9b1m{key}")]
    texts += [f"\x1b(B{key}", repr(f"\x1b(B{key}"), f"\x1b7{key}", repr(f"\x1b7{key}")]
    # A C or JavaScript NUL escape, and JavaScript's escape() of a no-break space.
    texts += [f"nul\\0{key}", f"q=%u00A0{key}"]
    # C octal escapes of one, two and three digits: a bell, a vertical tab, a newline, ESC.
    texts += [f"bell\\7{key}", f"vt\\13{key}", f"line\\012{key}", f"esc\\033{key}"]
    # C's other escapes that end in a letter: a bell, a vertical tab and GCC's ESC.
    texts += [f"bell\\a{key}", f"vt\\v{key}", f"esc\\e{key}", f"esc\\E{key}"]
    return texts


def _leaks(scrubbed: str, key: str) -> bool:
    """True when any 12 characters in a row of the key's body survive."""

    body = key[len(SK) :]
    return any(body[at : at + 12] in scrubbed for at in range(len(body) - 11))


@pytest.mark.parametrize("shape", sorted(KEY_MAKERS))
def test_every_generated_key_is_redacted_wherever_it_sits(shape: str) -> None:
    rng = random.Random(f"keys-{shape}")
    make = KEY_MAKERS[shape]
    leaked = []
    for _ in range(400):
        key = make(rng)
        leaked += [text for text in _written(key) if _leaks(scrub_patterns(text), key)]
        # A second key joined to the first is read too.
        second = make(rng)
        for joined in (f"keys {key}-{second} rotated", f"keys {key}_{second} rotated"):
            scrubbed = scrub_patterns(joined)
            leaked += [joined for one in (key, second) if _leaks(scrubbed, one)]
    assert leaked == []


def test_a_colour_code_before_a_key_is_kept_and_the_key_redacted() -> None:
    rng = random.Random("colour")
    for key in (SK + _pick(rng, _ALNUM, 48), "g" + "sk_" + _pick(rng, _ALNUM, 52)):
        for lead in (
            "\x1b[1m",
            "\x1b[38;5;196m",
            "\x1b[38:5:196m",
            "\x1b[>4;2m",
            "\x1b[?25h",
            "\\x1b[31m",
            "\\u001b[0;1m",
            "\\033[2K",
            "\x1b(B",
            "\x1b7",
            "\\x1b(B",
            "\x9b31m",
            "\\x9b31m",
        ):
            assert scrub_patterns(f"{lead}{key}\x1b[0m") == f"{lead}{REDACTED}\x1b[0m"


_SLUG_WORDS = (
    "telecom innovation learn image video bioscience on chemicals earnings call q3 q4 2024 2025"
    " release notes pipeline tutorial guide v2 final draft hbm3e 12hi sample shipments results"
    " update report intro part 1 2 for beginners"
).split()

_SLUG_PLACES = (
    "see {s} for details",
    "https://news.example.com/{s}",
    "https://example.com/r?u=%2Fnews%2F{s}",
    "step failed\\n{s} timed out",
    '{{"msg": "col1\\t{s}"}}',
)


def test_lowercase_words_joined_after_sk_are_left_alone() -> None:
    rng = random.Random("slugs")
    changed = []
    for _ in range(4_000):
        join = rng.choice("-_")
        slug = SK + join.join(rng.choice(_SLUG_WORDS) for _ in range(rng.randint(2, 7)))
        texts = [place.format(s=slug) for place in _SLUG_PLACES]
        changed += [text for text in texts if _formats(text) != text]
    assert changed == []


def test_a_litellm_key_with_no_upper_case_and_a_join_is_rare() -> None:
    rng = random.Random("litellm-lower")
    bodies = [_urlsafe(rng, 16) for _ in range(20_000)]
    passing = [
        body for body in bodies if scrub_patterns(f"key {SK}{body} (401)") != "key [redacted] (401)"
    ]
    # (38/64)**22 is about 1e-5: no upper-case letter in 22 characters of token_urlsafe.
    assert len(passing) <= 1
    assert all(not any(ch.isupper() for ch in body) for body in passing)
    assert all("-" in body or "_" in body for body in passing)


@pytest.fixture
def key_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Where the key reader started, each time it was asked."""

    read: list[int] = []
    real = secret_names._key_at

    def key_at(text: str, start: int, vendored: bool, mixed: bool) -> tuple[bool, bool]:
        read.append(start)
        return real(text, start, vendored, mixed)

    monkeypatch.setattr(secret_names, "_key_at", key_at)
    return read


def test_a_chain_of_joined_keys_is_read_in_one_pass(key_reads: list[int]) -> None:
    rng = random.Random("chain")
    keys = [SK + "proj-" + _pick(rng, _HEX, 32) for _ in range(1_500)]
    # The joined keys are one word, and it goes whole once its first key is read.
    assert scrub_patterns("-".join(keys)) == REDACTED
    assert len(key_reads) == 1


def test_a_chain_of_sk_words_that_are_no_keys_is_read_once_each(key_reads: list[int]) -> None:
    words = 2_000
    text = "x " + SK + ("-" + SK).join("a" * 20 for _ in range(words))
    assert _formats(text) == text
    assert len(key_reads) == words and len(set(key_reads)) == words


# --- Linear time --------------------------------------------------------------------------------


def _own_seconds(work: Callable[[], object]) -> float:
    """The processor time ``work`` takes on this thread: waiting for a busy machine is not in it.

    Each bound below sits between a linear rule, well under a second, and a quadratic one,
    minutes.
    """

    started = time.thread_time()
    work()
    return time.thread_time() - started


def test_the_rule_reads_a_long_text_in_linear_time() -> None:
    """A long base64 run after a strong name is read once, not once per character."""

    text = "token=" + "Ab3/" * 50_000 + " and " + "x" * 200_000
    assert _own_seconds(lambda: mask_secrets(text)) < 10.0


def _long_texts(n: int) -> list[str]:
    """Texts that would take a rule quadratic time if it rescanned from every position."""

    blob = base64.b64encode(os.urandom(n)).decode()[:n]
    letters = blob.replace("/", "a").replace("+", "b")
    return [
        blob,
        letters,
        "a" * n,
        "a:" * (n // 2),
        "x://" + "a" * n,
        '"' + "a" * n,
        "password=" + "a" * n,
        "{" * n,
        "'k': " * (n // 5),
        # Secret names whose values open and never close, or escape their quotes.
        'token: "' * (n // 8),
        '\\"token\\": \\"' * (n // 13),
        "token=http://" * (n // 13),
        "token: [" * (n // 8),
        # PEM, JWT, cookie and pair shapes.
        "-----BEGIN RSA PRIVATE KEY-----" * (n // 31),
        "-----BEGIN RSA PRIVATE KEY-----\n" + "A" * n,
        ("-----BEGIN PRIVATE KEY-----" + "a" * 100) * (n // 127) + "-----END PRIVATE KEY-----",
        "eyJ" * (n // 3),
        ("eyJ" + "a" * 50 + ".") * (n // 54),
        "Cookie: " * (n // 8),
        "cookie:" + "a" * n,
        json.dumps([["Authorization", "x"]] * (n // 30)),
        json.dumps([{"name": "password", "value": "x"}] * (n // 40)),
        # URLs and encoded URLs.
        "a://" * (n // 4),
        "x://u:" + "p" * n,
        "://:" * (n // 4),
        "%2F" * (n // 3),
        "\\" * n + "/",
        "\\/" * (n // 2),
        "a://b:c@" * (n // 8),
        "x://u:" + "@" * n,
        "x://u:p@" + "a@" * (n // 2),
        "x://u:p@" + ",@" * (n // 2),
        "postgres%3A%2F%2Fu%3Ap%40" * (n // 25),
    ]


@pytest.mark.parametrize("n", [80_000, 200_000, 400_000])
def test_the_text_rules_stay_linear_on_long_input(n: int) -> None:
    rules = (
        lambda text: mask_secrets({"note": text}),
        lambda text: mask_for_approval({"note": text}),
        lambda text: scrub_message(text, []),
        url_password_spans,
    )
    for text in _long_texts(n):
        for rule in rules:
            assert _own_seconds(partial(rule, text)) < 10.0, text[:30]


# --- URL credentials: masked broadly, shown by the approval view --------------------------------

PW_NON_ASCII = "Pässwörd9"
# In two pieces, so a secret scanner does not report this made-up URL.
SLACK = "https://hooks.slack.com/" + "services/T0A1B2C3D/B0A1B2C3D/Ab3dEf7hIj9kLm1nOp2qRs4t"


def _both(text: str) -> tuple[str, str]:
    """``text`` under a plain name, as the approval view and broad masking show it."""

    return mask_for_approval({"body": text})["body"], mask_secrets({"body": text})["body"]


@pytest.mark.parametrize(
    ("value", "gone", "kept"),
    [
        pytest.param("postgres://app:Pa\\ss-Wo4d@db/prod", "Pa\\ss-Wo4d", "@db", id="backslash"),
        pytest.param("redis://:s3cr\\et@cache:6379/0", "s3cr\\et", "@cache", id="redis backslash"),
        pytest.param(
            json.dumps({"dsn": f"postgres://app:{PW_NON_ASCII}@db/prod"}),
            "P\\u00e4ssw",
            "@db",
            id="json text, non-ascii",
        ),
        pytest.param(
            json.dumps({"content": f"DATABASE_URL=postgres://app:{PW_NON_ASCII}@db/prod\n"}),
            "P\\u00e4ssw",
            "@db",
            id="json body line",
        ),
        pytest.param(
            repr({"dsn": "postgres://app:Pa\x07ss9@db/prod"}),
            "Pa\\x07ss9",
            "@db",
            id="repr control escape",
        ),
        pytest.param(
            json.dumps({"dsn": "postgres://app:Pa\\ss9@db/prod"}),
            "Pa\\\\ss9",
            "@db",
            id="json escaped backslash",
        ),
        # JSON text is read as the data it holds, so ``\/`` is a ``/``.
        pytest.param(
            json.dumps({"url": SLACK}).replace("/", "\\/"),
            "Ab3dEf7hIj9kLm1nOp2qRs4t",
            "hooks.slack.com/services/",
            id="slash-escaped webhook",
        ),
    ],
)
def test_a_url_credential_is_masked_broadly_and_shown_by_the_approval_view(
    value: str, gone: str, kept: str
) -> None:
    approval, broad = _both(value)
    assert gone not in broad and kept in broad, broad
    assert approval == value


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # A comma after the host ends the search for the last @: the host stays.
        (
            "http://svc:Tok3n@api.example.com,ops@example.com",
            "http://svc:***@api.example.com,ops@example.com",
        ),
        # A comma before the first @ is in the password.
        ("mongodb://admin:Wel,come1@db1,db2/prod", "mongodb://admin:***@db1,db2/prod"),
        # A password that starts with digits, then a comma or a quote, is still a password.
        ("postgres://app:2024,Spring@db/prod", "postgres://app:***@db/prod"),
        ("postgres://app:8080'x@db/prod", "postgres://app:***@db/prod"),
        # A port, then a list item with an ``@``, reads as a password: masked, an over-mask the
        # store does not share.
        ("http://db:5432,admin@example.com", "http://db:***@example.com"),
        ("['http://host:8080','ops@x']", "['http://host:***@x']"),
        ("http://api.example.com:8080,ops@x", "http://api.example.com:***@x"),
    ],
)
def test_a_comma_in_a_password_and_one_after_the_host(value: str, expected: str) -> None:
    approval, broad = _both(value)
    assert approval == value
    assert broad == expected


# --- Secrets in shapes a text pattern misses never reach the pages ------------------------------
# A tool's output is stored as the tool returned it. Before anything shows it, every value under
# a secret's name is masked whatever its type, through dicts, lists and a text that is one JSON
# document.

SECRETS = {
    "list": "LISTSECRET-aaaa1111",
    "nested": "NESTEDSECRET-bbbb2222",
    "escaped": "ESCAPEDSECRET-cccc3333",
    "repr": "REPRSECRET-dddd4444",
    "deep": "DEEPSECRET-eeee5555",
    "json_text": "JSONTEXTSECRET-ffff6666",
    "list_of_objects": "LISTOBJSECRET-gggg7777",
    "repr_in_list": "REPRLISTSECRET-hhhh8888",
}


def _output() -> dict:
    return {
        "api_key": [SECRETS["list"]],
        "password": {"value": SECRETS["nested"]},
        "token": 'ab"' + SECRETS["escaped"],
        "conn": "{'password': '" + SECRETS["repr"] + "'}",
        "outer": {"rows": [{"meta": {"client_secret": {"v": [SECRETS["deep"]]}}}]},
        "raw": json.dumps({"auth": {"token": [SECRETS["json_text"]]}}),
        "items": [{"name": "a", "secret": [{"x": SECRETS["list_of_objects"]}]}],
        "log": ["{'apiKey': '" + SECRETS["repr_in_list"] + "'}"],
        "count": 3,
    }


def _leaks_shapes(text: str) -> list[str]:
    return [shape for shape, secret in SECRETS.items() if secret in text]


def test_a_secret_name_masks_every_shape_and_keeps_the_rest() -> None:
    shown = mask_secrets(_output())
    assert _leaks_shapes(json.dumps(shown)) == []
    assert shown["api_key"] == "***" and shown["password"] == "***" and shown["token"] == "***"
    assert shown["conn"] == "{'password': '***'}"
    # JSON text is read as the data it holds: ``auth`` is no secret word, ``token`` is.
    assert json.loads(shown["raw"]) == {"auth": {"token": "***"}}
    assert shown["items"][0] == {"name": "a", "secret": "***"}
    assert shown["count"] == 3
    # Empty values and plain text are kept as they are; the value is not changed in place.
    kept = {"token": "", "password": None, "note": "{not json"}
    assert mask_secrets(kept) == kept
    assert mask_secrets("plain text") == "plain text"
    original = _output()
    mask_secrets(original)
    assert original == _output()


def _quoted(value: Any, times: int) -> str:
    """``value`` as JSON text, then that text kept as a JSON string ``times - 1`` times over."""

    for _ in range(times):
        value = json.dumps(value)
    return value


def test_a_key_id_in_a_document_kept_as_text_inside_text_inside_text_is_masked() -> None:
    # A request body as text, whose note holds a service-account file as text, quoted once
    # more: what a stored error that quotes the request reads like.
    key_id = "a1b2c3d4e5f6"
    account = json.dumps(
        {
            "type": "service_account",
            "private_key_id": key_id,
            "private_key": "-----BEGIN PRIVATE KEY-----\nMIIEv\n-----END PRIVATE KEY-----\n",
        }
    )
    fields = {"amount": "1", "currency": "USD", "note": account, "private_key_id": key_id}
    body = json.dumps(fields, separators=(",", ":"))
    masked = mask_secrets(json.dumps(body))
    assert key_id not in masked and "MIIEv" not in masked
    shown = json.loads(json.loads(masked))
    assert (shown["amount"], shown["currency"], shown["private_key_id"]) == ("1", "USD", "***")
    note = json.loads(shown["note"])
    assert (note["type"], note["private_key_id"]) == ("service_account", "***")
    assert mask_secrets(masked) == masked


NESTED_SECRET = "hunter2-Zq9"
# What the value holds beside the secret: each changes the backslashes before its last quote.
NESTED_VALUES = {
    "plain": NESTED_SECRET,
    "a quote": 'ab"' + NESTED_SECRET,
    "a quote last": NESTED_SECRET + '"',
    "a backslash last": NESTED_SECRET + "\\",
    "two backslashes last": NESTED_SECRET + "\\\\",
    "a backslash": "a\\" + NESTED_SECRET,
    "a newline": "a\n" + NESTED_SECRET,
    "not ascii": "é" + NESTED_SECRET,
}


@pytest.mark.parametrize("times", range(1, 8))
@pytest.mark.parametrize("kind", sorted(NESTED_VALUES))
def test_a_value_under_a_secret_name_is_masked_however_often_its_text_is_quoted(
    kind: str, times: int
) -> None:
    fields = {"password": NESTED_VALUES[kind], "amount": "42", "client_secret": NESTED_SECRET}
    text = _quoted(fields, times)
    expected = {"password": "***", "amount": "42", "client_secret": "***"}

    def read(masked: str) -> Any:
        for _ in range(times):
            masked = json.loads(masked)
        return masked

    # Alone, in a log line, and as one field of a document.
    assert read(mask_secrets(text)) == expected
    line = mask_secrets(f"2026-12-20 ERROR call failed body={text} retrying")
    assert NESTED_SECRET not in line and line.endswith(" retrying")
    assert read(line.removeprefix("2026-12-20 ERROR call failed body=").removesuffix(" retrying"))
    document = mask_secrets({"note": text, "amount": "42"})
    assert read(document["note"]) == expected and document["amount"] == "42"
    in_text = mask_secrets(json.dumps({"note": text, "amount": "42"}))
    assert read(json.loads(in_text)["note"]) == expected
    for masked in (line, in_text):
        assert mask_secrets(masked) == masked


def test_a_python_repr_of_text_that_holds_a_document_is_masked_too() -> None:
    # ``repr`` doubles each backslash and adds none, so the quotes carry an even number.
    for times in (1, 2, 3):
        text = repr({"note": _quoted({"password": NESTED_SECRET, "amount": "42"}, times)})
        masked = mask_secrets(text)
        assert NESTED_SECRET not in masked and "42" in masked, masked
        assert mask_secrets(masked) == masked


@pytest.mark.parametrize("times", range(7))
def test_a_digest_header_is_masked_however_often_its_text_is_quoted(times: int) -> None:
    # The case a property run drew: request headers as text, kept as text in text.
    digest = "$2b$12$abcdefghijklmnopqrstuv"
    headers = (
        "Host: harbor.example.com\n"
        f'Authorization: Digest username="harbor", realm="api", response="{digest}"\n'
        "X-Amount: 1"
    )
    masked = mask_secrets(_quoted(headers, times))
    assert digest not in masked, masked
    for _ in range(times):
        masked = json.loads(masked)
    assert masked.splitlines() == [
        "Host: harbor.example.com",
        "Authorization: Digest ***",
        "X-Amount: 1",
    ]


def _run_keys(store: str) -> None:
    run(
        name="k",
        goal="g",
        steps=(Step("keys", tool="keys", system="crm", access="read"),),
        tools=(Tool("keys", _output),),
        store=store,
        run_id="r1",
        tool_allow={"crm:read"},
    )
    # An event whose value holds a secret under a name, nested.
    with Store(store) as db, db.transaction() as conn:
        now = db.clock()
        EventLog(db).append(
            Event(
                event_id="r1:custom:1",
                entity="r1",
                field="custom",
                value=json.dumps({"step": "keys", "extra": {"token": [SECRETS["deep"]]}}),
                effective_at=now,
                recorded_at=now,
                source="test",
            ),
            conn=conn,
        )


def test_the_run_page_shows_no_secret_in_any_shape(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    _run_keys(store)
    with open_readonly(store) as reader:
        stored = reader.fetchall("SELECT result FROM idempotency WHERE key = 'r1:keys'")
    # The output is stored as the tool returned it: the steps after it read it.
    assert SECRETS["list"] in stored[0]["result"]
    with serving(store) as base:
        paths = ("/ui/runs/r1", "/runs/r1", "/runs/r1/report", "/runs/r1/trace")
        found = {path: _leaks_shapes(page(base + path)) for path in paths}
    assert found == {path: [] for path in found}


def test_the_report_and_its_text_show_no_secret(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    _run_keys(store)
    report = run_report(store, "r1")
    assert _leaks_shapes(json.dumps(report)) == []
    assert _leaks_shapes(render_report(report)) == []
    step = next(s for s in report["steps"] if s["name"] == "keys")
    assert step["result"]["count"] == 3 and step["result"]["api_key"] == "***"


def test_telemetry_masks_secret_names_in_any_shape() -> None:
    shown = _content.value(_output())
    assert _leaks_shapes(json.dumps(shown)) == []
    assert shown["api_key"] == "[redacted]" and shown["count"] == 3
    assert _leaks_shapes(json.dumps(_content.arguments((), _output()))) == []
    # A tool message's nested list, a prefixed name and a value in a user's text.
    messages = [
        SimpleNamespace(
            role="tool", content='{"api_key": ["TELE-D"]}', tool_call_id="1", tool_calls=()
        ),
        SimpleNamespace(
            role="tool", content='{"db_password": "TELE-E"}', tool_call_id="1", tool_calls=()
        ),
        SimpleNamespace(role="user", content="my password=TELE-C ok", tool_calls=()),
    ]
    assert "TELE-" not in repr(_content.input_messages(messages))


def test_a_large_output_page_loads_fast(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    blob = base64.b64encode(os.urandom(60_000)).decode().replace("/", "a").replace("+", "b")
    run(
        name="img",
        goal="g",
        steps=(Step("shot", tool="shot", system="crm", access="read"),),
        tools=(Tool("shot", lambda: {"png": blob}),),
        store=store,
        run_id="img",
        tool_allow={"crm:read"},
    )
    with serving(store) as base:
        # The server is in this process, on a thread of its own.
        started = time.process_time()
        page(base + "/ui/runs/img")
        assert time.process_time() - started < 10.0


def test_the_status_route_and_the_report_serve_the_message_without_the_password(
    tmp_path: Path,
) -> None:
    def load() -> None:
        raise RuntimeError(f"cannot connect to postgresql://app:{PW}@db.internal/x")

    def task(call: Call) -> Any:
        return run(
            name="load",
            goal="Load the table",
            steps=(Step("load", tool="load", system="db"),),
            tools=(Tool("load", load),),
            store=call.store,
            run_id=call.run_id,
            tool_allow={"db"},
            schema=call.schema,
            lease_seconds=call.lease_seconds,
        )

    with serving(str(tmp_path / "serve.sqlite"), {"load": task}) as base:
        body = json.dumps({"task": "load", "run_id": "load-1"}).encode()
        page(base + "/runs", body, status=500)
        for path in ("/runs/load-1", "/runs/load-1/report", "/"):
            assert PW not in page(base + path), path
        failed = json.loads(page(base + "/runs/load-1"))["failed"]
    # Shown through mask_secrets, as every surface: the stored [redacted] reads ***.
    assert "postgresql://app:***@db.internal/x" in failed["message"]
