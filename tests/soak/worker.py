"""One process that starts or continues one soak run with ``run()`` and exits.

The driver uses it to start a run from two processes at once, beside the ``keel serve
--queue`` workers. It prints one JSON line: the status ``run()`` returned, or the error it
raised. ``SIGTERM`` drains: the step in flight finishes and the run is handed back.
"""

from __future__ import annotations

import argparse
import json
import sys

from tests.soak.workflow import external_from_env, onboard

from keel.runtime.drain import install_term_stop


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.soak.worker")
    parser.add_argument("--store", required=True)
    parser.add_argument("--schema", default=None)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--input", required=True, help="The run's input, as JSON.")
    parser.add_argument("--spend-cap", type=float, required=True)
    parser.add_argument("--account-cap", type=float, default=None)
    parser.add_argument("--lease-seconds", type=float, required=True)
    args = parser.parse_args(argv)
    install_term_stop()
    try:
        result = onboard(
            store=args.store,
            run_id=args.run_id,
            input=json.loads(args.input),
            external=external_from_env(),
            spend_cap=args.spend_cap,
            account_cap=args.account_cap,
            lease_seconds=args.lease_seconds,
            schema=args.schema,
        )
    except Exception as exc:
        # The store already holds why the run stopped; the driver reads it from there.
        print(json.dumps({"run_id": args.run_id, "error": type(exc).__name__}), flush=True)
        return 0
    print(json.dumps({"run_id": args.run_id, "status": result.status}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
