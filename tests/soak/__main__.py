"""``python -m tests.soak`` runs one soak and exits 1 when an invariant fails."""

from __future__ import annotations

import argparse
import signal
from pathlib import Path
from types import FrameType

from tests.soak.driver import Options, run_soak


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tests.soak",
        description="Run onboarding runs on real workers under random failure, then audit them.",
    )
    parser.add_argument("--seed", type=int, default=1, help="Fixes the plan, chaos and faults.")
    parser.add_argument("--duration", type=float, default=30.0, help="Seconds of chaos.")
    parser.add_argument("--runs", type=int, default=24)
    parser.add_argument("--workers", type=int, default=6, help="keel serve --queue processes.")
    parser.add_argument("--store", default=None, help="SQLite path or Postgres URL.")
    parser.add_argument("--dir", type=Path, default=None, help="Where the soak keeps its files.")
    parser.add_argument("--lease-seconds", type=float, default=3.0)
    parser.add_argument(
        "--drop-connections",
        action="store_true",
        help="On Postgres, also terminate the soak's store connections at random.",
    )
    parser.add_argument(
        "--drain-timeout",
        type=float,
        default=Options.drain_timeout,
        help="Most seconds to drive the runs to rest after the chaos; the summary says how long.",
    )
    parser.add_argument("--keep", action="store_true", help="Keep the files after a pass too.")
    args = parser.parse_args(argv)
    # SIGTERM ends the soak as Ctrl-C does: the workers are stopped and the database dropped.
    signal.signal(signal.SIGTERM, _stop)
    result = run_soak(
        Options(
            seed=args.seed,
            duration=args.duration,
            runs=args.runs,
            workers=args.workers,
            store=args.store,
            work_dir=args.dir,
            lease_seconds=args.lease_seconds,
            drop_connections=args.drop_connections,
            drain_timeout=args.drain_timeout,
            keep=args.keep,
        )
    )
    return 0 if result.ok else 1


def _stop(signum: int, frame: FrameType | None) -> None:
    del frame
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    raise SystemExit(main())
