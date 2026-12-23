"""The ``keel`` command: one entry point for every operator subcommand.

    keel runs list --store agent.sqlite
    keel serve --app examples.serve_tasks:TASKS --store agent.sqlite
    keel migrate --store postgresql://migrator@db/app --mode verify
    keel grants --schema keel
    keel temporal worker --app examples.production_quickstart:TASKS
    keel traces RUN_ID --store agent.sqlite

Each subcommand hands the rest of the command line to its module's ``main``, so
``keel runs --help`` prints the runs help. A module is imported only when its subcommand
runs: ``keel runs`` never loads the HTTP server, and ``keel temporal`` is the only one
that needs the temporal extra.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from collections.abc import Callable

from keel._cli import TEMPORAL_TASK_QUEUE, named_store
from keel._printed import printable
from keel.errors import MissingExtra, install_hint


# Each subcommand imports its module only when it runs, so one command does not load the
# others: serve, the Temporal worker and the Postgres driver are not needed by `keel runs`.
def _runs(argv: list[str]) -> int | None:
    from keel.ops.cli import main

    return main(argv)


def _serve(argv: list[str]) -> int | None:
    from keel.serve.cli import main

    return main(argv)


def _migrate(argv: list[str]) -> int | None:
    from keel.store.migrate import main

    main(["migrate", *argv])
    return None


def _grants(argv: list[str]) -> int | None:
    from keel.store.migrate import main

    main(["grants", *argv])
    return None


def temporal_parser() -> argparse.ArgumentParser:
    """The ``keel temporal`` flags, built here so that the help prints without the extra."""

    parser = argparse.ArgumentParser(
        prog="keel temporal",
        description="Run tasks as Temporal workflows. Needs the temporal extra.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    worker = commands.add_parser(
        "worker",
        help="Run the tasks in --app as Temporal workflows.",
        description=(
            "Run the tasks in --app as Temporal workflows. TEMPORAL_ADDRESS (default "
            "localhost:7233) and TEMPORAL_NAMESPACE (default 'default') pick the server."
        ),
    )
    worker.add_argument(
        "--app",
        required=True,
        metavar="MODULE:ATTR",
        help="A dict of task name to App. A task function is refused.",
    )
    worker.add_argument(
        "--task-queue",
        default=TEMPORAL_TASK_QUEUE,
        metavar="NAME",
        help=f"The Temporal task queue to poll. Default {TEMPORAL_TASK_QUEUE}.",
    )
    return parser


def _temporal(argv: list[str]) -> int | None:
    # Parsed first: --help and a usage error need no extra.
    args = temporal_parser().parse_args(argv)
    try:
        from keel.temporal.cli import run_worker
    except ImportError as exc:
        print(
            f"keel temporal: {exc}. Install the temporal extra: {install_hint('temporal')}",
            file=sys.stderr,
        )
        return 1
    return run_worker(args)


def _traces(argv: list[str]) -> int | None:
    from keel.store.traces import main

    return main(argv)


COMMANDS: dict[str, tuple[Callable[[list[str]], int | None], str]] = {
    "runs": (_runs, "List, inspect, signal, approve, retry or cancel stored runs."),
    "serve": (_serve, "Serve a task table over HTTP."),
    "migrate": (_migrate, "Create or verify the store's tables."),
    "grants": (_grants, "Print, or apply, the Postgres GRANT statements for each role."),
    "temporal": (_temporal, "Run tasks as Temporal workflows (needs the temporal extra)."),
    "traces": (_traces, "Print one run's span tree."),
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="keel",
        description="Keel: guardrails for AI agents. Spend caps, approvals, loop limits, and a "
        "record of every step.",
        epilog="Run 'keel COMMAND --help' for a command's flags.",
    )
    parser.add_argument(
        "--version", action="version", version=f"keel {_version()}", help="Print the version."
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    for name, (_, summary) in COMMANDS.items():
        sub.add_parser(name, help=summary, add_help=False)
    return parser


def _version() -> str:
    from keel import __version__

    return __version__


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    # Only the command name is parsed here; its flags belong to the subcommand.
    command = _parser().parse_args(args[:1]).command
    try:
        code = COMMANDS[command][0](args[1:])
        # Inside the try, so a reader that left (``keel runs list | head``) is met here and
        # not when the interpreter flushes at exit.
        sys.stdout.flush()
    except BrokenPipeError:
        return _reader_left()
    except MissingExtra as exc:
        # A Postgres URL without the postgres extra: the install line, not a traceback.
        print(printable(f"keel {command}: {exc}"), file=sys.stderr)
        return 1
    except Exception as exc:
        # The store's own failure, in one line: a Postgres server that refuses, is not there
        # or drops the session, a role that may not do this, a SQLite file that is not a
        # database, is read-only or stayed locked. Any other error keeps its traceback.
        from keel.store.dialect import connect_failure, hide_store_password, store_failure

        store = named_store(args[1:])
        message = store_failure(store, exc)
        if message is None:
            raise
        print(printable(f"keel {command}: {message}"), file=sys.stderr)
        # An error inside a running command may be Keel's own bug: KEEL_DEBUG=1 shows where.
        if os.environ.get("KEEL_DEBUG") == "1" and not connect_failure(exc):
            shown = "".join(traceback.format_exception(exc))
            print(hide_store_password(store, shown), file=sys.stderr, end="")
        return 1
    return 0 if code is None else code


def _reader_left() -> int:
    """The command's output went to a pipe whose reader closed it, as ``head`` does once it
    has its lines. Nothing more can be printed there, and that is not an error to report:
    stdout is pointed at the null device so that the flush at exit raises nothing, and the
    exit code is the one a shell gives a command ended by ``SIGPIPE``."""

    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (OSError, ValueError):
        pass
    return 141
