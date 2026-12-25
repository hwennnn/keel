"""Refuse a live call before it is sent, once the ledger says it would not fit.

The defaults are small, so that a first live call cannot spend much by accident:
``DEFAULT_ACCOUNT_CAP`` is 10 per UTC day across runs, ``KEEL_SPEND_CAP`` is 1 for one run,
and ``KEEL_OPENAI_CAP`` is 10 for ``openai`` rows. The three caps are checked in one
transaction. The account default holds every model call and priced tool call of a store, in a
wrapped loop and in ``run()`` too, until an account cap is given anywhere: in the
environment, a policy, an argument or the server's flag (``account_cap_for``).

The estimate is twice the local four-characters-per-token count of everything the call
sends (messages, the system prompt, tool schemas, documents; a picture counts a flat
``IMAGE_TOKENS``) plus the full ``max_output_tokens`` at the output price, because the
Messages API tokenizer is denser and the output length is unknown. Reserving that maximum
lets "would exceed" be decided before the socket opens; the ledger swaps in the provider's
usage after a success.
"""

import json
import math
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from keel.errors import BudgetExceeded, NotSent, PolicyError
from keel.llm.types import CompletionRequest, Message
from keel.policy import Policy, operator_account_cap
from keel.spend.caps import (
    FROM_ARGUMENT,
    FROM_DEFAULT,
    FROM_ENV,
    FROM_POLICY,
    FROM_POLICY_FILE,
    Cap,
    cap_source,
    given_by,
    held_account_caps,
    tightest,
)
from keel.spend.ledger import ABANDONED, SpendLedger
from keel.spend.pricing import FAKE, cost_usd, require_price

__all__ = [
    "BudgetExceeded",
    "DEFAULT_ACCOUNT_CAP",
    "DEFAULT_LEDGER_PATH",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_SPEND_CAP",
    "SpendGuard",
    "account_cap_for",
    "env_account_cap",
    "estimate_input_tokens",
    "estimate_payload_tokens",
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

# The amount and the window of the built-in account cap, here and nowhere else: a refusal reads
# them from the cap it was given.
DEFAULT_ACCOUNT_CAP = Cap(10.0, per="day")
DEFAULT_SPEND_CAP = 1.0
DEFAULT_OPENAI_CAP = 10.0
DEFAULT_LEDGER_PATH = "keel_spend.sqlite"
DEFAULT_MAX_OUTPUT_TOKENS = 1024


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    """``name`` as a cap in dollars, ``default`` when it is unset or empty.

    Raises ``PolicyError`` for a value that is no finite number of dollars 0 or more:
    ``nan`` or ``-1`` would refuse every call, and ``inf`` would be no cap at all.
    """

    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        amount = float(raw)
    except ValueError:
        amount = math.nan
    if not math.isfinite(amount) or amount < 0:
        raise PolicyError(
            f"{name} must be a finite number of dollars 0 or more, got {raw!r}. "
            "Use a value such as 5 or 0.50, or unset it."
        )
    return amount


def env_account_cap(env: Mapping[str, str] | None = None) -> float:
    """``KEEL_ACCOUNT_CAP``, a number of dollars over all time, or ``DEFAULT_ACCOUNT_CAP``, a
    ``Cap`` per day, when it is unset. The cap a call is held to is ``account_cap_for``'s, which
    reads every other place one can be given too."""

    source = os.environ if env is None else env
    return _float(source, _ACCOUNT_CAP, DEFAULT_ACCOUNT_CAP)


def account_cap_for(
    store: object = None,
    schema: str | None = None,
    *,
    policy: Policy | None = None,
    argument: float | None = None,
    env: Mapping[str, str] | None = None,
) -> float:
    """The account cap a spender on ``store`` is held to. Every spender asks this one rule:

    Every account cap that was given holds, so the smallest refuses; the built-in
    ``DEFAULT_ACCOUNT_CAP`` holds only when none was given.

    A cap can be given in the environment (``KEEL_ACCOUNT_CAP``, or else ``account_cap`` in the
    ``KEEL_POLICY`` file), by the server or run around the call (``keel serve --account-cap``,
    ``run(account_cap=)``), in ``policy``, or as ``argument``. Caps over different windows
    all hold. Each part of the result says where it was given (``CapSource``), and a refusal
    repeats it.
    """

    source = os.environ if env is None else env
    set_here = bool(source.get(_ACCOUNT_CAP, "").strip())
    variable = env_account_cap(source) if set_here else None
    given: list[float] = []
    operator = operator_account_cap(source, variable=variable)
    if operator is not None:
        given += given_by(operator, FROM_ENV if set_here else FROM_POLICY_FILE)
    if store is not None:
        given += held_account_caps(store, schema)
    if policy is not None and policy.account_cap is not None:
        given += given_by(policy.account_cap, FROM_POLICY)
    if argument is not None:
        given += given_by(argument, FROM_ARGUMENT)
    # A cap handed on from here may be the default itself: it is still not one anybody gave.
    chosen = tightest(cap for cap in given if cap_source(cap) != FROM_DEFAULT)
    return given_by(DEFAULT_ACCOUNT_CAP, FROM_DEFAULT)[0] if chosen is None else chosen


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
    try:
        tokens = int(raw)
    except ValueError:
        tokens = 0
    if tokens <= 0:
        raise PolicyError(
            f"{_MAX_OUTPUT} must be a whole number of tokens above 0, got {raw!r}. "
            "Use a value such as 1024, or unset it."
        )
    return tokens


def estimate_input_tokens(request: CompletionRequest) -> int:
    """Guess high: twice the character estimate, at least one token.

    Counted: every message, and each tool's name, description and parameter schema. A caller
    that sends more than the request holds (a client wrapper's ``system=``, documents,
    pictures and every other argument of the call) counts it all itself and passes the
    count as ``request.input_estimate`` (``estimate_payload_tokens``); the larger of the two
    is reserved.
    """

    text = "\n".join(message_text(message) for message in request.messages)
    for spec in request.tools:
        text += f"\n{spec.name} {spec.description}"
        if spec.parameters:
            text += "\n" + json.dumps(spec.parameters, sort_keys=True, default=str)
    counted = max(1, estimate_tokens(text) * 2)
    given = getattr(request, "input_estimate", None)
    if isinstance(given, int) and not isinstance(given, bool) and given > counted:
        return given
    return counted


# What one picture in a request is counted as, in input tokens. A provider bills a picture by
# its size in pixels, which Keel does not read: this is above the most either provider's
# documents give for one picture (about 4,800 tokens for a large one on the newest models).
IMAGE_TOKENS = 5_000
# The ``type`` of a content block that holds a picture, in the Messages, Chat Completions and
# Responses APIs.
_PICTURES = frozenset({"image", "image_url", "input_image"})


def estimate_payload_tokens(payload: object) -> int:
    """Guess high how many input tokens a provider call's arguments are, at least one.

    ``payload`` is everything the call sends, as plain values (dicts, lists, text, numbers):
    the messages, the system prompt or instructions, the tools with their schemas, documents
    and any other argument. Twice the four-characters-per-token count of every text and
    number in it, as ``estimate_input_tokens`` counts messages; the names in a tool's schema
    and in a tool call's arguments count too. A picture counts ``IMAGE_TOKENS``, whatever
    its bytes. A document or a file sent as base64 counts by its base64 length.

    Not counted, because the call does not hold it: what a URL or a file id points to, and
    the earlier turns a Responses ``previous_response_id`` continues.
    """

    chars, pictures = _sized(payload, 0)
    return max(1, estimate_tokens("x" * chars) * 2 + pictures * IMAGE_TOKENS)


def _sized(value: object, depth: int) -> tuple[int, int]:
    """``(characters, pictures)`` in ``value``."""

    if isinstance(value, str):
        return len(value), 0
    if value is None or isinstance(value, bool):
        return 0, 0
    if isinstance(value, (int, float)):
        return len(str(value)), 0
    if depth > 200:
        return len(str(value)), 0
    chars = pictures = 0
    if isinstance(value, Mapping):
        # In a tool's schema ``type`` can be a parameter's name, with a schema as its value.
        kind = value.get("type")
        if isinstance(kind, str) and kind in _PICTURES:
            return 0, 1
        # A block has a ``type`` and a message a ``role``: their keys are the API's own words,
        # not text the model reads.
        named = not (isinstance(kind, str) or isinstance(value.get("role"), str))
        for key, item in value.items():
            more, seen = _sized(item, depth + 1)
            chars += more + (len(str(key)) if named else 0)
            pictures += seen
        return chars, pictures
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            more, seen = _sized(item, depth + 1)
            chars += more
            pictures += seen
        return chars, pictures
    return len(str(value)), 0


# Names that are no model id: none given, and FakeLLM's.
_NO_ID = ("", "unknown", FAKE)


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
        account_cap = account_cap_for(ledger_path(source), policy=policy, env=source)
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

        A ``model`` that is an id with no price raises ``UnknownPrice`` and reserves nothing. Set
        ``KEEL_PRICE_IN_PER_MTOK`` and ``KEEL_PRICE_OUT_PER_MTOK`` for one. An empty name or
        ``"unknown"`` is held at $15 in and $75 out per million tokens.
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

        alive = LooseCall()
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
        if model.strip().lower() not in _NO_ID:
            require_price(model, "Pass the id the provider lists.", self.env)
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


class LooseCall:
    """The token a loose call holds for as long as it runs (``SpendLedger.keep_loose``)."""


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
