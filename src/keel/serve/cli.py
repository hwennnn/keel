"""The ``keel serve`` command: parse the flags, build the ``Service``, bind, drain on a signal.

The server and its dashboard need the ``serve`` extra (Jinja2). The flags and ``--help`` do
not: this module imports the server only once the flags are parsed and the extra is there.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
from http.server import ThreadingHTTPServer
from typing import TYPE_CHECKING

from keel._checks import as_dollars
from keel._cli import add_store, need_store
from keel.errors import PolicyError, install_hint
from keel.policy import check_operator_policy
from keel.runtime.drain import drain_seconds, draining, request_drain
from keel.runtime.tasks import check_app_stores, load_tasks
from keel.serve.options import (
    ServeError,
    allowed_hosts_value,
    is_loopback,
    lease_value,
    max_requests_value,
    prepare_store,
    print_stderr,
    queue_size_value,
    request_seconds_value,
    require_public,
    resolve_host,
    resolve_token,
    workers_value,
)
from keel.spend.guard import env_account_cap
from keel.store.dialect import redact_dsn
from keel.store.patience import store_wait

if TYPE_CHECKING:
    from keel.serve.app import Service


def _warn_public(host: str) -> None:
    if is_loopback(host):
        return
    print(
        "WARNING: keel serve is listening off loopback; "
        "every request except /healthz requires the bearer token; there is no TLS.",
        file=sys.stderr,
    )


def _install_signals() -> None:
    """Drain on the first SIGINT or SIGTERM instead of raising KeyboardInterrupt.

    ``install_term_stop`` would forward SIGINT to ``default_int_handler``, which raises, and
    the server must stay up until the in-flight step settles and its response is written.
    """

    def _handler(signum: int, frame: object) -> None:
        del frame
        if draining():
            # SystemExit would still join non-daemon request threads; a second signal must not.
            os._exit(128 + int(signum))
        request_drain()

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


def _cap_arg(text: str) -> float:
    try:
        value = float(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"cap must be a finite number >= 0, not {text!r}") from err
    if as_dollars(value, zero_ok=True) is None:
        raise argparse.ArgumentTypeError(f"cap must be a finite number >= 0, not {text!r}")
    return value


def _port_arg(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = -1
    if not 0 <= value <= 65535:
        raise argparse.ArgumentTypeError(f"port must be a number from 0 to 65535, not {text!r}")
    return value


def _account_cap_arg(text: str) -> float:
    value = _cap_arg(text)
    if value == 0:
        raise argparse.ArgumentTypeError("account cap must be greater than 0; omit it for no cap")
    return value


def main(argv: list[str] | None = None) -> int:
    """Bind the runner and serve until a drain signal."""

    parser = _parser()
    args = parser.parse_args(argv)
    try:
        import jinja2  # noqa: F401
    except ImportError:
        print(
            "keel serve: the HTTP API and the dashboard need the serve extra. "
            f"Install it: {install_hint('serve')}",
            file=sys.stderr,
        )
        return 1
    from keel.serve.handler import bind

    need_store(parser, args)
    if args.policy:
        # The same file the runs read: the served Apps, the tenant caps the dashboard shows.
        os.environ["KEEL_POLICY"] = args.policy
    try:
        # Before anything is bound: a server whose policy file is missing or misread would
        # run every tenant with no cap and show "no spend cap known" for each.
        check_operator_policy()
        # A setting is read when it is needed: a bad one would fail every run, or the drain.
        env_account_cap()
        store_wait()
        drain_seconds()
    except (PolicyError, ValueError) as exc:
        print(f"keel serve: {exc}", file=sys.stderr)
        return 1
    try:
        host = resolve_host(args.host)
    except ServeError as exc:
        parser.error(exc.message)
    service = _build_service(args, host)
    if service is None:
        return 1
    _install_signals()
    try:
        service.httpd = httpd = bind(host, args.port, service._handler(), service)
    except OSError as exc:
        print(f"keel serve: cannot bind {host}:{args.port}: {exc}", file=sys.stderr)
        return 1
    print(_banner(service, httpd), flush=True)
    try:
        service.serve_forever()
    except KeyboardInterrupt:
        request_drain()
    finally:
        if service.httpd is not None:
            try:
                service.httpd.shutdown()
            except Exception:
                pass
            # Joins the request threads, so an in-flight response is written first. A client
            # still sending its request when the drain grace ends is closed instead.
            service.httpd.server_close()
    return 0


_APP_HINT = (
    "For the offline demo tasks, run from the repo root with --app examples.serve_tasks:TASKS."
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="keel serve",
        description=(
            "Serve the task table that --app names on 127.0.0.1. A bearer token is "
            "optional on loopback. Any other host requires one, and --allowed-host. "
            "Without --app it starts no run: it serves the dashboard, the run reads and "
            "the decisions (approve, deny, cancel, retry, label, pause, resume) for runs "
            "started elsewhere."
        ),
    )
    add_store(parser)
    parser.add_argument(
        "--app",
        default=None,
        metavar="MODULE:ATTR",
        help=(
            "A dict of task name to App or task function, which POST /runs starts. "
            f"Leave it out to serve the dashboard and the decisions only. {_APP_HINT}"
        ),
    )
    parser.add_argument(
        "--port", type=_port_arg, default=0, help="Port, 0 to 65535. Default 0: a free one."
    )
    parser.add_argument("--host", default=None, help="Address to bind. Default 127.0.0.1.")
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=None,
        metavar="NAME",
        help=(
            "A Host name or address the service answers, besides the loopback names. "
            "Repeatable. Required when --host is not loopback."
        ),
    )
    parser.add_argument("--schema", default=None, help="Postgres schema the runs are stored in.")
    parser.add_argument(
        "--spend-cap",
        type=_cap_arg,
        default=1.0,
        metavar="USD",
        help="The spend cap each task gets as call.spend_cap. Default 1.",
    )
    parser.add_argument(
        "--policy",
        default=None,
        metavar="PATH",
        help="The policy file your runs use, as KEEL_POLICY names it. The dashboard then "
        "shows the tenant caps it sets. Default: KEEL_POLICY.",
    )
    parser.add_argument(
        "--account-cap",
        type=_account_cap_arg,
        default=None,
        metavar="USD",
        help="A cap across every run in the store. With no account cap given here, in "
        "KEEL_ACCOUNT_CAP or in a policy, the built-in $10 per day holds.",
    )
    parser.add_argument(
        "--workers", default="8", metavar="N", help="Runs at once in this process. Default 8."
    )
    parser.add_argument(
        "--lease-seconds",
        default="30",
        metavar="N",
        help="Step lease, and how long a queued job is skipped when another process holds its "
        "run. Default 30.",
    )
    parser.add_argument(
        "--queue",
        action="store_true",
        help="Store each POST /runs and answer 202; a worker runs it.",
    )
    parser.add_argument(
        "--queue-size",
        default=None,
        metavar="N",
        help="Most jobs in the queue, with --queue. Default 256.",
    )
    parser.add_argument(
        "--request-seconds",
        default="10",
        metavar="N",
        help="Seconds a client has to send one whole request, headers and body. Default 10.",
    )
    parser.add_argument(
        "--max-requests",
        default=None,
        metavar="N",
        help=(
            "Connections served at once; one more gets 503. "
            "Default 32, or --workers plus 8 when that is more."
        ),
    )
    parser.add_argument("--token", default=None, help="Bearer token. Visible in ps.")
    parser.add_argument(
        "--token-file",
        default=None,
        help="File whose trimmed contents are the bearer token.",
    )
    return parser


def _build_service(args: argparse.Namespace, host: str) -> Service | None:
    """The configured service, or None after printing why the arguments are refused."""

    from keel.serve.app import Service

    environ = os.environ.get("KEEL_SERVE_TOKEN")
    try:
        workers = workers_value(args.workers)
        lease_seconds = lease_value(args.lease_seconds)
        request_seconds = request_seconds_value(args.request_seconds)
        max_requests = max_requests_value(args.max_requests, workers)
        if args.queue_size is not None:
            queue_size = queue_size_value(args.queue_size)
            if not args.queue:
                raise ValueError("--queue-size requires --queue")
        else:
            queue_size = 256
        # No --app, or an empty table: the dashboard, the reads and the decisions only.
        tasks = {} if args.app is None else load_tasks(args.app, allow_empty=True)
        check_app_stores(tasks, args.store, args.schema)
    except (ValueError, PolicyError) as exc:
        print_stderr(f"keel serve: {exc}", one_line=True)
        return None
    try:
        token = resolve_token(text=args.token, path=args.token_file, environ=environ)
        allowed_hosts = allowed_hosts_value(
            args.allowed_host, os.environ.get("KEEL_SERVE_ALLOWED_HOSTS")
        )
        require_public(host, token, allowed_hosts)
    except ServeError as exc:
        print_stderr(f"keel serve: {exc.message}", one_line=True)
        return None
    try:
        store = prepare_store(args.store)
    except ServeError as exc:
        print_stderr(f"keel serve: {exc.message}", args.store, one_line=True)
        return None
    _warn_public(host)
    return Service(
        store,
        host=host,
        port=args.port,
        schema=args.schema,
        spend_cap=args.spend_cap,
        account_cap=args.account_cap,
        token=token,
        allowed_hosts=allowed_hosts,
        workers=workers,
        lease_seconds=lease_seconds,
        queue=bool(args.queue),
        queue_size=queue_size,
        request_seconds=request_seconds,
        max_requests=max_requests,
        tasks=tasks,
    )


def _banner(service: Service, httpd: ThreadingHTTPServer) -> str:
    bound = httpd.server_address
    shown = str(bound[0])
    if ":" in shown and not shown.startswith("["):
        shown = f"[{shown}]"
    banner = (
        f"keel serve http://{shown}:{bound[1]}/  "
        f"store={redact_dsn(service.store)}  workers={service.workers}  "
        f"lease={service.lease_seconds:g}"
    )
    if service.queue:
        banner += f"  queue={service.queue_size}"
    if service.allowed_hosts:
        banner += f"  allowed-hosts={','.join(sorted(service.allowed_hosts))}"
    return banner
