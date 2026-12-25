"""``keel temporal worker --app MODULE:ATTR``: host ``RunWorkflow``.

``ATTR`` is a dict from task name to ``App``. ``TEMPORAL_ADDRESS``
(default ``localhost:7233``) and ``TEMPORAL_NAMESPACE`` (default
``default``) pick the server. SIGTERM or SIGINT drains: a running
attempt stops at its next step boundary and Temporal retries it on
another worker.

The command connects with the address and namespace only. For a ``TracingInterceptor``, a
data converter or payload codec, TLS or an API key, connect the ``Client`` yourself and pass
it to ``keel.temporal.build_worker``.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import sys

from keel.cli import temporal_parser
from keel.errors import MissingExtra, PolicyError
from keel.runtime.drain import drain_seconds, request_drain
from keel.runtime.run import App
from keel.runtime.tasks import load_tasks


def load_apps(spec: str) -> dict[str, App]:
    """Import ``MODULE:ATTR`` as the worker's table. Raises ``ValueError`` for anything else."""

    tasks = load_tasks(spec, apps_only="keel temporal worker")
    return {name: task for name, task in tasks.items() if isinstance(task, App)}


class _NoServer(Exception):
    """The Temporal server did not answer; the message is for the person at the shell."""


async def _serve(apps: dict[str, App], task_queue: str) -> None:
    from temporalio.client import Client

    from keel.temporal.worker import build_worker

    address = os.environ.get("TEMPORAL_ADDRESS", "localhost:7233")
    try:
        client = await Client.connect(
            address, namespace=os.environ.get("TEMPORAL_NAMESPACE", "default")
        )
    except RuntimeError as exc:  # what the SDK raises for a server that is not there
        raise _NoServer(
            f"cannot connect to the Temporal server {address}. Start it, or set "
            f"TEMPORAL_ADDRESS. {exc}"
        ) from exc
    worker = build_worker(client, apps, task_queue=task_queue)
    print(f"keel temporal: {', '.join(apps)} on {task_queue}", flush=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)
    running = asyncio.ensure_future(worker.run())
    stopping = asyncio.ensure_future(stop.wait())
    await asyncio.wait({running, stopping}, return_when=asyncio.FIRST_COMPLETED)
    if not running.done():
        request_drain()
        await worker.shutdown()
    stopping.cancel()
    await running


def main(argv: list[str] | None = None) -> int:
    return run_worker(temporal_parser().parse_args(argv))


def run_worker(args: argparse.Namespace) -> int:
    """Run the worker that ``keel temporal worker`` was asked for."""

    from keel.temporal.worker import need_store_drivers

    try:
        apps = load_apps(args.app)
        # Before the worker says it is up: a Postgres store with no driver fails every run.
        need_store_drivers(apps)
        # Read on SIGTERM: a bad value would fail the drain.
        drain_seconds()
    except (ValueError, PolicyError, MissingExtra) as exc:
        print(f"keel temporal: {exc}", file=sys.stderr)
        return 1
    try:
        asyncio.run(_serve(apps, args.task_queue))
    except _NoServer as exc:
        print(f"keel temporal: {exc}", file=sys.stderr)
        return 1
    return 0
