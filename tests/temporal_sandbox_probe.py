"""A workflow that reports which module objects the sandbox gave it.

The sandbox imports this module afresh for each workflow run. A module it passes through is the
worker's own object; one it does not is a new copy.
"""

from __future__ import annotations

import sys

from temporalio import workflow

import keel
import keel.temporal.workflow  # noqa: F401


@workflow.defn(name="keel-sandbox-probe")
class Probe:
    @workflow.run
    async def run(self) -> dict[str, int]:
        return {name: id(sys.modules[name]) for name in sorted(sys.modules) if _ours(name)}


def _ours(name: str) -> bool:
    return name == keel.__name__ or name.startswith("keel.")
