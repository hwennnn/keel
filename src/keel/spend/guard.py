"""Refuse a live call before it is sent, once the ledger says it would not fit.

The defaults are small, so that a first live call cannot spend much by accident:
``KEEL_ACCOUNT_CAP`` is 10 across runs, ``KEEL_SPEND_CAP`` is 1 for one run, and
``KEEL_OPENAI_CAP`` is 10 for ``openai`` rows. The three caps are checked in one
transaction. Raise them in the environment or in the policy.

The estimate is twice the local four-characters-per-token count plus the full
``max_output_tokens`` at the output price, because the Messages API tokenizer is denser and
the output length is unknown. Reserving that maximum lets "would exceed" be decided before
the socket opens; the ledger swaps in the provider's usage after a success.
"""

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from keel.errors import BudgetExceeded, NotSent
from keel.llm.types import CompletionRequest, Message
from keel.policy import Policy
from keel.spend.ledger import ABANDONED, SpendLedger
from keel.spend.pricing import cost_usd

__all__ = [
    "BudgetExceeded",
    "DEFAULT_ACCOUNT_CAP",
    "DEFAULT_LEDGER_PATH",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_SPEND_CAP",
    "SpendGuard",
    "env_account_cap",
    "estimate_input_tokens",
    "ledger_path",
    "max_output_tokens",
    "env_openai_cap",
    "env_spend_cap",
]

_ACCOUNT_CAP = "KEEL_ACCOUNT_CAP"
_SPEND_CAP = "KEEL_SPEND_CAP"
_OPENAI_CAP = "KEEL_OPENAI_CAP"
_LEDGER = "KEEL_LEDGER_PATH"
_MAX_OUTPUT = "KEEL_MAX_OUTPUT_TOKENS"

DEFAULT_ACCOUNT_CAP = 10.0
DEFAULT_SPEND_CAP = 1.0
DEFAULT_OPENAI_CAP = 10.0
DEFAULT_LEDGER_PATH = "keel_spend.sqlite"
DEFAULT_MAX_OUTPUT_TOKENS = 1024


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    return float(raw)


def env_account_cap(env: Mapping[str, str] | None = None) -> float:
    source = os.environ if env is None else env
    return _float(source, _ACCOUNT_CAP, DEFAULT_ACCOUNT_CAP)


def env_spend_cap(env: Mapping[str, str] | None = None) -> float:
    source = os.environ if env is None else env
    return _float(source, _SPEND_CAP, DEFAULT_SPEND_CAP)


def env_openai_cap(env: Mapping[str, str] | None = None) -> float:
    source = os.environ if env is None else env
    return _float(source, _OPENAI_CAP, DEFAULT_OPENAI_CAP)


def ledger_path(env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    raw = source.get(_LEDGER, "").strip()
    return raw or DEFAULT_LEDGER_PATH


def max_output_tokens(env: Mapping[str, str] | None = None) -> int:
    source = os.environ if env is None else env
    raw = source.get(_MAX_OUTPUT, "").strip()
    if not raw:
        return DEFAULT_MAX_OUTPUT_TOKENS
    return int(raw)


def estimate_input_tokens(request: CompletionRequest) -> int:
    """Guess high: twice the character estimate, at least one token."""

    text = "\n".join(message_text(message) for message in request.messages)
    for spec in request.tools:
        text += f"\n{spec.name} {spec.description}"
    return max(1, estimate_tokens(text) * 2)


class SpendGuard:
    """Authorize, then settle or release; the ledger is the only memory of spend."""

    def __init__(
        self,
        ledger: SpendLedger,
        *,
        account_cap: float,
        spend_cap: float,
        max_output_tokens: int,
        env: Mapping[str, str] | None = None,
        openai_cap: float = DEFAULT_OPENAI_CAP,
    ) -> None:
        self.ledger = ledger
        self.account_cap = account_cap
        self.spend_cap = spend_cap
        self.openai_cap = openai_cap
        self.max_output_tokens = max_output_tokens
        self.env = env

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "SpendGuard":
        source = os.environ if env is None else env
        policy = None
        if source.get("KEEL_ROLE") or source.get("KEEL_POLICY"):
            policy = Policy.from_env(source)
        # Read every cap before the ledger opens: a bad variable raises, and must not leave a
        # connection behind.
        account_cap = env_account_cap(source)
        spend_cap = env_spend_cap(source)
        openai_cap = env_openai_cap(source)
        output = max_output_tokens(source)
        return cls(
            SpendLedger(ledger_path(source), policy=policy),
            account_cap=account_cap,
            spend_cap=spend_cap,
            openai_cap=openai_cap,
            max_output_tokens=output,
            env=source,
        )

    def authorize(self, *, run_id: str, provider: str, model: str, input_tokens: int) -> int:
        """Reserve the estimate or raise before any socket opens.

        Cap checks and insert share one ledger transaction, checked account, run, then OpenAI.
        The reservation has no lease and nothing marks it live: call ``settle`` or
        ``release`` when the call ends. Until then it counts toward every cap, so a call left
        unsettled is never free. For an hour after it was made it counts in every cap window;
        after that it is a stuck hold (``keel runs health``), counted in the window it was made
        in and in lifetime caps until ``keel runs release-hold`` takes it. A call that runs past
        midnight for more than that hour is no longer in the new day's window: for a call that
        may run longer, use ``with guard.authorized(...) as row_id:``, which keeps it live.
        """

        return self._reserve(run_id, provider, model, input_tokens, None)

    @contextmanager
    def authorized(
        self, *, run_id: str, provider: str, model: str, input_tokens: int
    ) -> Iterator[int]:
        """``authorize`` for the length of a ``with`` block, which gets the row id.

        While the block runs, this process marks the reservation live every few minutes
        (``SpendLedger.keep_loose``), so a long call counts in every cap window and is never
        listed as a stuck hold, for at most ``LOOSE_MAX_SECONDS``. Call ``settle`` in the block
        once the call answers.

        The block never loses money. A row the block leaves reserved is:

        - released only when the provider was never reached: the block raised ``NotSent``
          (``NetworkDisabled`` is one) and every error it was raised while handling proves
          no bill either (another ``NotSent``, a connection that never opened, an error
          answer with a status), or the block called ``release`` itself. A ``NotSent`` from
          a fallback tried after the first call failed in another way settles the row: only
          the call that raised it was not sent;
        - settled at the full reserved estimate in every other case: an exception after the
          request may have been sent (a timeout, a mapper error after the provider
          answered, the caller's own parsing), a cancel, or a block that ended without a
          settle. The outcome is unknown, so the provider may have billed it.
        """

        alive = _Call()
        row_id = self._reserve(run_id, provider, model, input_tokens, alive)
        try:
            yield row_id
        except NotSent as unsent:
            if not _only_unsent(unsent):
                # Raised while another try's error was handled (a fallback after a primary
                # that answered): that try may have been billed, so the row is settled.
                self._settle_unknown(run_id, row_id)
                raise
            # Only a row still reserved is released: a settle in the block stands.
            self.ledger.release(row_id)
            raise
        except BaseException:
            self._settle_unknown(run_id, row_id)
            raise
        else:
            self._settle_unknown(run_id, row_id)
        finally:
            self.ledger.stop_loose(row_id)

    def _settle_unknown(self, run_id: str, row_id: int) -> None:
        """Settle a row still reserved at its estimate: the call's outcome is unknown.

        A row an operator released by hand meanwhile (``abandoned``) is settled too, marked
        ``late_billed`` (``SpendLedger.settle``): releasing it never loses the charge."""

        self.ledger.stop_loose(row_id)
        row = next(
            (
                row
                for row in self.ledger.rows(run_id)
                if row.id == row_id and row.status in ("reserved", ABANDONED)
            ),
            None,
        )
        if row is not None:
            self.ledger.settle(
                row_id,
                input_tokens=row.input_tokens,
                output_tokens=row.output_tokens,
                cost_usd=row.cost_usd,
            )

    def _reserve(
        self, run_id: str, provider: str, model: str, input_tokens: int, alive: object
    ) -> int:
        estimate = cost_usd(model, input_tokens, self.max_output_tokens, self.env)
        provider_cap = self.openai_cap if provider == "openai" else None
        row_id = self.ledger.reserve_within(
            account_cap=self.account_cap,
            spend_cap=self.spend_cap,
            run_id=run_id,
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=self.max_output_tokens,
            cost_usd=estimate,
            provider_cap=provider_cap,
            keep_alive=alive,
        )
        return row_id

    def settle(self, row_id: int, *, model: str, input_tokens: int, output_tokens: int) -> float:
        """Write the provider's usage and return the settled dollars."""

        actual = cost_usd(model, input_tokens, output_tokens, self.env)
        self.ledger.settle(
            row_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=actual,
        )
        return actual

    def release(self, row_id: int) -> None:
        self.ledger.release(row_id)


class _Call:
    """What a block opened by ``SpendGuard.authorized`` holds while it runs."""


def _only_unsent(unsent: NotSent) -> bool:
    """True when ``unsent`` and every error behind it (its cause and the error it was raised
    while handling, and theirs) prove the provider billed nothing (``never_billed``)."""

    from keel.llm.retry import never_billed

    seen: list[BaseException] = []
    todo: list[BaseException | None] = [unsent]
    while todo:
        item = todo.pop()
        if item is None or any(item is one for one in seen):
            continue
        if len(seen) >= 32 or not never_billed(item):
            return False
        seen.append(item)
        todo += [item.__cause__, item.__context__]
    return True


# A real tokenizer depends on the model, which Keel does not pick. Four characters per token is
# a rough scale that does not change between processes; caps and tests compare these numbers
# with each other, not with a provider's invoice.
def estimate_tokens(text: str) -> int:
    """Return 0 for an empty string, otherwise about one token per four characters."""

    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def message_text(message: Message) -> str:
    """Every field that would be sent for this message, in a stable order."""

    parts = [message.role, message.content, message.tool_call_id]
    for call in message.tool_calls:
        parts.append(call.call_id)
        parts.append(call.name)
        parts.append(call.arguments)
    return "\n".join(parts)
