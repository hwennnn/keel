"""One short live call. Skips, with exit 0, when the network is not opted in.

Anthropic, native Messages API, Haiku unless a model is set:

    export ANTHROPIC_API_KEY="..."
    export KEEL_ALLOW_NETWORK=1
    export KEEL_LEDGER_PATH="$HOME/.keel_spend.sqlite"
    # optional. Default 150, under a 200 account cap.
    export KEEL_ACCOUNT_CAP=150
    # optional. Default 5, so one run stops on its own.
    export KEEL_SPEND_CAP=5
    # optional. Unset stays on claude-haiku-5-5. This is the Sonnet escalation:
    # export KEEL_MODEL=claude-sonnet-5-5
    python scripts/smoke_live.py

OpenAI, Chat Completions. The model defaults to ``gpt-5-mini``.
The key is ``OPENAI_API_KEY``, not the Anthropic key:

    export KEEL_PROVIDER=openai
    export OPENAI_API_KEY="..."
    export KEEL_ALLOW_NETWORK=1
    # optional host. KEEL_BASE_URL is not read.
    # export OPENAI_BASE_URL="https://api.openai.com/v1"
    python scripts/smoke_live.py

Gemini, OpenAI-compatible endpoint
``https://generativelanguage.googleapis.com/v1beta/openai``:

    export KEEL_PROVIDER=gemini
    export KEEL_API_KEY="..."
    export KEEL_MODEL="gemini-2.5-flash"
    export KEEL_PRICE_IN_PER_MTOK=0.15
    export KEEL_PRICE_OUT_PER_MTOK=0.60
    export KEEL_ALLOW_NETWORK=1
    python scripts/smoke_live.py

``KEEL_BASE_URL`` replaces the preset host when it is set.
``KEEL_PROVIDER=anthropic-compatible`` uses
``https://api.anthropic.com/v1`` and Chat Completions instead of Messages.
The default Anthropic path does not.
"""

import asyncio
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from keel import provider_client, wrap
from keel.llm.types import CompletionRequest, Message
from keel.spend.guard import SpendGuard, env_spend_cap, ledger_path

_ALLOW = "KEEL_ALLOW_NETWORK"


def opted_in(env: Mapping[str, str] | None = None) -> bool:
    """True when this provider's own key is set and the network flag is ``1``.

    ``openai`` looks only at ``OPENAI_API_KEY``. An Anthropic key in
    ``KEEL_API_KEY`` does not count as opted in for OpenAI.
    With no provider set, any of the keys the factory would use is enough.
    """

    source = os.environ if env is None else env
    if source.get(_ALLOW) != "1":
        return False
    provider = source.get("KEEL_PROVIDER", "").strip().lower()
    openai = source.get("OPENAI_API_KEY", "").strip()
    anthropic = source.get("ANTHROPIC_API_KEY", "").strip()
    shared = source.get("KEEL_API_KEY", "").strip()
    if provider == "openai":
        return bool(openai)
    if provider == "anthropic":
        return bool(anthropic or shared)
    if provider in {"gemini", "anthropic-compatible"}:
        return bool(shared)
    return bool(openai or anthropic or shared)


@dataclass
class SmokeReport:
    """What one smoke run spent, and the ledger's running total."""

    text: str
    model: str
    charged_usd: float
    cumulative_usd: float
    run_id: str


async def run_smoke(env: Mapping[str, str], *, run_id: str) -> SmokeReport:
    """Send one short prompt. The caller has already checked ``opted_in``."""

    source = dict(env)
    # The wrapper holds the spend ledger open until the block ends.
    with wrap(
        provider_client(source),
        spend_cap=env_spend_cap(source),
        store=ledger_path(source),
        run_id=run_id,
    ) as client:
        completion = await client.complete(
            CompletionRequest(
                messages=[Message(role="user", content="Reply with the single word pong.")]
            )
        )
        guard = client.guard
        assert isinstance(guard, SpendGuard)
        return SmokeReport(
            text=completion.content.strip(),
            model=client.model,
            charged_usd=guard.ledger.total(run_id),
            cumulative_usd=guard.ledger.total(),
            run_id=run_id,
        )


def main() -> int:
    if not opted_in(os.environ):
        print(
            "smoke skipped: set KEEL_ALLOW_NETWORK=1 and the key for "
            "the provider (OPENAI_API_KEY, ANTHROPIC_API_KEY, or "
            "KEEL_API_KEY on the Anthropic default path)"
        )
        return 0
    run_id = "smoke-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    report = asyncio.run(run_smoke(os.environ, run_id=run_id))
    print(f"model={report.model}")
    print(f"text={report.text}")
    print(f"charged_usd={report.charged_usd:.8f}")
    print(f"cumulative_usd={report.cumulative_usd:.8f}")
    if not report.text:
        print("smoke failed: empty completion")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
