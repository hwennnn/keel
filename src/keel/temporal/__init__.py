"""Run tasks as Temporal workflows. Needs the ``temporal`` extra.

The runtime's store stays the source of truth for checkpoints, spend
and leases. Temporal schedules attempts, retries them with backoff,
spreads them across workers, and wakes a waiting run on a signal or at
its wait deadline. The "Run on Temporal" guide on the documentation site walks through it.
"""

from keel.temporal.worker import Activities, build_worker, start_task, workflow_runner
from keel.temporal.workflow import (
    TASK_QUEUE,
    Decision,
    Delivery,
    RunOutcome,
    RunRequest,
    RunWorkflow,
    WaitSignal,
)

__all__ = [
    "TASK_QUEUE",
    "Activities",
    "Decision",
    "Delivery",
    "RunOutcome",
    "RunRequest",
    "RunWorkflow",
    "WaitSignal",
    "build_worker",
    "start_task",
    "workflow_runner",
]
