"""The ``--store`` flag and the ``--spend-cap`` value, the same on every ``keel`` subcommand."""

from __future__ import annotations

import argparse
import math
import os

from keel._checks import as_dollars

STORE_ENV = "KEEL_STORE"
# The default task queue of ``keel temporal worker``. It lives here so that the command's
# help prints without the temporal extra installed.
TEMPORAL_TASK_QUEUE = "keel"


def add_store(parser: argparse.ArgumentParser, note: str = "") -> None:
    """Add ``--store PATH``, which falls back to ``KEEL_STORE``."""

    parser.add_argument(
        "--store",
        default=os.environ.get(STORE_ENV) or None,
        metavar="PATH",
        help=f"A SQLite file or a Postgres URL. Default: {STORE_ENV}. {note}".strip(),
    )


def need_store(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str:
    """Return the store, or exit 2 when neither the flag nor the variable names one."""

    if args.store is None:
        parser.error(f"pass --store PATH or set {STORE_ENV}")
    return str(args.store)


def named_store(argv: list[str]) -> str | None:
    """The store a command line names: ``--store X``, ``--store=X``, or ``KEEL_STORE``."""

    for index, word in enumerate(argv):
        if word == "--store" and index + 1 < len(argv):
            return argv[index + 1]
        if word.startswith("--store="):
            return word.split("=", 1)[1]
    return os.environ.get(STORE_ENV) or None


def cap_arg(text: str) -> float:
    """``--spend-cap``: a finite number of dollars, 0 or more."""

    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if as_dollars(value, zero_ok=True) is None:
        raise argparse.ArgumentTypeError(f"cap must be a finite number >= 0, not {text!r}")
    return value
