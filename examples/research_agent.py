"""A research task on the public plug-in API.

Plan, fetch four notes, summarise them, then answer from the summary. Each model
step gets the goal, its prompt and every earlier step's output, so ``summarise``
reads the notes the fetches stored and ``answer`` reads the summary. Each fetch
appends one line to a local file, keyed by ``current_step_key()``, so a crash during
the fetch does not write a second line. The model is scripted unless you opt in.
This file is not in the installed wheel.

    python -m examples.research_agent --store research.sqlite --effects notes.txt

A live model needs both flags. ``--spend-cap`` is the spend cap in dollars.
If you set ``KEEL_POLICY`` or ``KEEL_TOOL_ALLOW``, include
``sources``, or the tool step is denied.

    python -m examples.research_agent --live --i-understand-this-spends \\
        --spend-cap 0.25
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from keel import (
    App,
    MissingExtra,
    MissingProviderConfig,
    Step,
    StepInput,
    Tool,
    current_step_key,
    provider_client,
    run_status,
)

DATA = Path(__file__).resolve().parent / ".data"


def _kept(name: str) -> str:
    """A path in ``examples/.data/`` (ignored by git), the same from any process."""

    DATA.mkdir(exist_ok=True)
    return str(DATA / name)


GOAL = "Find out why the nightly job queue backs up, and what to do about it"
# What each source says; the fetch tool returns it, like a search or a docs read.
NOTES = {
    "alpha": "batch jobs all start at 02:00, so the queue spikes at once",
    "beta": "most retries come from one flaky payments endpoint",
    "gamma": "the cache TTL was cut to 30 s last week, doubling p95 latency",
    "delta": "two extra workers cleared the backlog in a staging test",
}
SOURCES = tuple(NOTES)
PROMPTS = {
    "plan": "Say which sources to read and in what order",
    "summarise": "Summarize the notes in 3 bullets",
    "answer": "Answer the goal in two sentences, from the summary",
}
MODEL_STEPS = ("plan", "summarise", "answer")
CALL_COST = 0.01
FULL_COST = CALL_COST * len(MODEL_STEPS)
DEFAULT_CAP = 1.0


def crash_points() -> tuple[str, ...]:
    """Enter and mid points for every step, in run order."""

    names = (
        "plan",
        *(f"fetch_{source}" for source in SOURCES),
        "summarise",
        "answer",
    )
    return tuple(
        point for name in names for point in (f"enter:{name}", f"mid:{name}")
    )


def _park(point: str) -> None:
    if os.environ.get("RESEARCH_CRASH_AT", "") != point:
        return
    ready = os.environ.get("RESEARCH_READY", "")
    if not ready:
        return
    Path(ready).write_text(point)
    while Path(ready).exists():
        time.sleep(0.02)


def _remember(path: Path, key: str, text: str) -> str:
    """One line per step key. A repeat returns the first line."""

    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        for line in handle.read().splitlines():
            found, _, saved = line.partition("\t")
            if found == key:
                return saved
        handle.write(f"{key}\t{text}\n")
        handle.flush()
        os.fsync(handle.fileno())
    return text


def scripted(step: StepInput) -> str:
    """Stand in for the model. It only rearranges what the step receives, so the
    output shows what each step was given: the notes for ``summarise``, the summary
    for ``answer``."""

    if step.step == "plan":
        return f"Read {', '.join(SOURCES)} in order, then summarise and answer."
    if step.step == "summarise":
        notes = [
            out["value"]
            for name, out in step.prior.items()
            if name.startswith("fetch_")
        ]
        bullets = (
            f"Load: {notes[0]}.",
            f"Errors: {notes[1]}; {notes[2]}.",
            f"Fix tried: {notes[3]}.",
        )
        return "\n".join(f"- {line}" for line in bullets)
    load, errors, fix = (
        line.split(": ", 1)[1].rstrip(".")
        for line in step.prior["summarise"]["text"].splitlines()
    )
    return (
        f"The queue backs up because {load}, and {errors}. "
        f"Stagger the 02:00 start and fix the payments endpoint; {fix}."
    )


def build(
    store: str, effects: Path, *, spend_cap: float, live: bool = False
) -> App:
    """The task on the scripted model or, if ``live``, the configured provider."""

    def fetch(source: str) -> str:
        step = f"fetch_{source}"
        key = current_step_key()
        _park(f"enter:{step}")
        text = _remember(effects, key, NOTES[source])
        _park(f"mid:{step}")
        return text

    def reply(step: StepInput) -> str:
        _park(f"enter:{step.step}")
        text = scripted(step)
        _park(f"mid:{step.step}")
        return text

    # A live client gets StepInput.messages(); spend_cap is checked on each call.
    model = provider_client() if live else reply

    steps = [Step("plan", prompt=PROMPTS["plan"])]
    steps.extend(
        Step(
            f"fetch_{source}",
            tool="fetch",
            args={"source": source},
            system="sources",
        )
        for source in SOURCES
    )
    steps.extend(
        (
            Step("summarise", prompt=PROMPTS["summarise"]),
            Step("answer", prompt=PROMPTS["answer"]),
        )
    )
    return App(
        name="research",
        goal=GOAL,
        steps=tuple(steps),
        spend_cap=spend_cap,
        tools=(Tool("fetch", fetch),),
        store=store,
        model=model,
        call_cost=CALL_COST,
        tool_allow=frozenset({"sources"}),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the research task.")
    parser.add_argument("--store", default=None)
    parser.add_argument("--effects", default=None)
    parser.add_argument("--run-id", default="research-1")
    parser.add_argument("--spend-cap", type=float, default=None)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--i-understand-this-spends", action="store_true")
    parser.add_argument("--crash-at", default="")
    parser.add_argument("--ready", default="")
    args = parser.parse_args(argv)
    args.store = args.store or _kept("research.sqlite")
    args.effects = args.effects or _kept("research-notes.txt")
    if args.live:
        if not args.i_understand_this_spends:
            print(
                "refusing a live model without --i-understand-this-spends",
                file=sys.stderr,
            )
            return 2
        if args.spend_cap is None or args.spend_cap <= 0:
            print("a live model needs --spend-cap above 0", file=sys.stderr)
            return 2
        os.environ["KEEL_ALLOW_NETWORK"] = "1"
    elif args.spend_cap is not None and args.spend_cap <= 0:
        print("--spend-cap must be above 0", file=sys.stderr)
        return 2
    cap = DEFAULT_CAP if args.spend_cap is None else args.spend_cap
    if args.crash_at:
        os.environ["RESEARCH_CRASH_AT"] = args.crash_at
    else:
        os.environ.pop("RESEARCH_CRASH_AT", None)
    if args.ready:
        os.environ["RESEARCH_READY"] = args.ready
    else:
        os.environ.pop("RESEARCH_READY", None)
    try:
        app = build(args.store, Path(args.effects), spend_cap=cap, live=args.live)
    except MissingProviderConfig:
        print("set ANTHROPIC_API_KEY or OPENAI_API_KEY for --live", file=sys.stderr)
        return 2
    except MissingExtra as missing:
        print(missing, file=sys.stderr)
        return 2
    try:
        result = app.run(args.run_id)
    except Exception as exc:
        if type(exc).__name__ != "BudgetExceeded":
            raise
        status = run_status(args.store, args.run_id, spend_cap=cap)
        print("stopped")
        print(
            f"failed={status.failed} settled={status.settled_usd:.6f} "
            f"cap={status.spend_cap:.6f} over={status.over_cap}",
            file=sys.stderr,
        )
        return 0
    print(result.outputs["summarise"]["text"])
    print(result.outputs["answer"]["text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
