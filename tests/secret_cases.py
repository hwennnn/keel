"""What the masking test files share. Every secret is built at run time."""

from __future__ import annotations

import contextlib
import io
import secrets as pysecrets
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from tests.serve_support import _exchange

from keel import Step, Tool, current_credential, run
from keel.ops.cli import _parser as runs_parser
from keel.ops.cli import main as runs_main
from keel.runtime import credentials
from keel.runtime.credentials import known_secrets, tool_credential
from keel.runtime.drain import clear_drain
from keel.serve.app import Service

# Assembled at run time so secret scanners do not read the cases below as keys.
SK = "s" + "k-"


def runs_commands() -> set[str]:
    """Every ``keel runs`` subcommand, from its parser."""

    return {name for one in runs_parser()._actions for name in one.choices or ()}


# Text that starts like a provider key or fills a key header and is not one.
ORDINARY_KEY_LOOKALIKES = (
    "module sk-learn_preprocessing_pipeline_v2 failed",
    "sk-proj-migration-plan-for-the-new-hire-flow",
    "router sk-or-v1-migration-notes-for-the-team",
    "sk-None-of-the-retries-reached-the-model",
    "build sk-deadbeef failed",
    "sk-0123456789abcdef0123456789abcde is one hex digit short",
    "branch sk-FixLoginTimeout2FA-Retry merged",
    "module sk-learn_Pipeline_V2_final failed",
    "locale sk-SK_Windows10_Professional installed",
    "ticket " + SK + "3f2a9c1e-7b4d-4e0f-9a1b-2c3d4e5f6071 closed",
    "see sk-chemicals_guide_1_2025_pipeline_release for details",
    "https://example.com/r?u=%2Fnews%2Fsk-chemicals_guide_1_2025_pipeline_release",
    "'step failed\\nsk-tutorial-for-beginners-part-2 timed out'",
    '{"msg": "col1\\tsk-shipments_results_2025_update"}',
    "branch sk-1234-fix-login-timeout merged",
)


# Made-up keys in the shapes providers issue.
NEWER_KEY_SHAPES = {
    "OpenAI sk-None-": SK + "None-" + "Nn5" * 16,
    "DeepSeek or Qwen, 32 hex": SK + "0f3a" * 8,
    "64 hex": SK + "9c1e" * 16,
    "OpenRouter": SK + "or-v1-" + "7b2d" * 16,
    "LiteLLM virtual key": SK + "Vk3_" * 5 + "x9",
    "LiteLLM virtual key with -": SK + "q7-R" * 5 + "Zz",
    "LiteLLM virtual key, letters and digits": SK + "Q7rZ" * 5 + "m2",
    "OpenAI sk-proj- with _ and -": SK + "proj-" + "Ab3_cD4-" * 6,
    "LiteLLM virtual key, no digit": SK + "qR-z" * 5 + "Mm",
    "LiteLLM virtual key, no lower case": SK + "Q7_Z" * 5 + "M2",
    "OpenAI legacy, 48": SK + "Lg7k" * 12,
    "48 lower case and digits": SK + "q7z3" * 12,
}


# Names whose value is a secret, in the cases and joiners headers use.
SECRET_HEADERS = [
    "x-api-key",
    "X-API-Key",
    "x_api_key",
    "api_key",
    "api-key",
    "apiKey",
    "Authorization",
    "authorization",
    "Proxy-Authorization",
    "password",
    "token",
    "secret",
    "access_token",
    "client-secret",
]


def opaque(tag: str) -> str:
    """A token with no vendor shape and no name next to it: only its value gives it away."""

    return "Zq" + tag + "x" + pysecrets.token_hex(8)


def generated() -> str:
    """40 characters with no vendor prefix: nothing gives it away but the name it sits under.

    It always holds a ``_``: a key of base58 characters only reads as a chain address under
    ``token`` and is shown (SECURITY.md, "Known masking gaps")."""

    return pysecrets.token_urlsafe(30)[:-1] + "_"


def provider_key() -> str:
    """A key shaped like a provider's, never written out in a file."""

    return "sk-" + "ant-" + "api03-" + pysecrets.token_urlsafe(40)


def store_text(store: str) -> str:
    """Every byte of a SQLite store, its write-ahead log included."""

    base = Path(store)
    return "".join(
        path.read_bytes().decode("latin-1")
        for path in base.parent.iterdir()
        if path.name.startswith(base.name)
    )


def resolve(tenant: str, secret: str, system: str = "hr") -> str:
    """Resolve ``secret`` for ``tenant`` as a tool step's ``current_credential()`` does."""

    scope = tool_credential.set((lambda _t, _s: secret, tenant, system, known_secrets(tenant)))
    try:
        return current_credential()
    finally:
        tool_credential.reset(scope)


def forget_all(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start a test with no remembered secret or key; the process's own come back after."""

    monkeypatch.setattr(credentials, "_PROVIDER_KEYS", [])
    monkeypatch.setattr(credentials, "_KNOWN", type(credentials._KNOWN)())


def hr_run(
    store: str,
    *tools: Callable[..., Any] | Tool,
    run_id: str = "r",
    token: str | None = None,
    steps: tuple[Step, ...] | None = None,
    **more: Any,
) -> Any:
    """Run one read step on system ``hr`` for each tool, in order. ``token`` is what the
    tenant's ``current_credential()`` returns."""

    made = tuple(item if isinstance(item, Tool) else Tool(item.__name__, item) for item in tools)
    if steps is None:
        steps = tuple(Step(item.name, tool=item.name, system="hr", access="read") for item in made)
    if token is not None:
        more.setdefault("tenant_id", "ten")
        more["credentials"] = lambda tenant, system: token
    return run(
        name="t",
        goal="g",
        steps=steps,
        tools=made,
        store=store,
        run_id=run_id,
        tool_allow={"hr"},
        **more,
    )


def cli(*argv: str, main: Callable[[list[str]], Any] = runs_main) -> str:
    """What a command prints, stdout and stderr together."""

    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        with contextlib.suppress(SystemExit):
            main(list(argv))
    return out.getvalue()


@contextlib.contextmanager
def serving(store: str, tasks: dict[str, Any] | None = None, **options: Any) -> Iterator[str]:
    """A ``keel serve`` service on ``store``, as its base URL."""

    service = Service(store, tasks=tasks or {}, **options)
    _host, port = service.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        service.stop()
        clear_drain()


def page(url: str, body: bytes | None = None, status: int | None = 200) -> str:
    """The text an HTTP call answers. ``status=None`` takes any status and prefixes it."""

    got, raw, _ = _exchange(url, body, timeout=60)
    text = raw.decode("utf-8", "replace")
    if status is None:
        return f"{got} {text}"
    assert got == status, (url, got, text[:300])
    return text
