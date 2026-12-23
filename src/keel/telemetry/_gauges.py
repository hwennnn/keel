"""Gauges read from the store when the metric reader collects: approvals waiting, runs by status.

They are a state, not something a run does, so no run reports them. The reader's thread opens
each known store read-only, scans it the way the dashboard's overview does, and closes it.
A run never waits on this. One scan serves the three gauges of a collection.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from opentelemetry.metrics import CallbackOptions, Meter, Observation

from keel.telemetry import names as n

# The most stores scanned, and how long one scan's numbers are reused.
MAX_STORES = 4
REUSE_SECONDS = 5.0


class StoreGauges:
    """Observable gauges over the stores this process used, or the one ``instrument`` named."""

    def __init__(self, meter: Meter, stores: Iterable[str] = ()) -> None:
        self._stores: list[tuple[str, str | None]] = []
        self._lock = threading.Lock()
        self._read_at = 0.0
        self._lines: list[Any] = []
        for path in stores:
            self.add(path)
        meter.create_observable_gauge(
            n.METRIC_RUNS,
            callbacks=[self._runs],
            unit="{run}",
            description="Runs in the store, by status.",
        )
        meter.create_observable_gauge(
            n.METRIC_APPROVALS_WAITING,
            callbacks=[self._waiting],
            unit="{approval}",
            description="Runs waiting for a person's approval.",
        )
        meter.create_observable_gauge(
            n.METRIC_APPROVALS_AGE,
            callbacks=[self._age],
            unit="s",
            description="Seconds since the longest-waiting approval's run last did anything.",
        )

    def add(self, path: str, schema: str | None = None) -> None:
        """Count the runs of the store at ``path``, in the Postgres ``schema`` it names."""

        store = (path, schema)
        with self._lock:
            if store not in self._stores and len(self._stores) < MAX_STORES:
                self._stores.append(store)

    def _scan(self) -> list[Any]:
        with self._lock:
            if time.monotonic() - self._read_at < REUSE_SECONDS:
                return self._lines
            stores = list(self._stores)
        lines: list[Any] = []
        for path, schema in stores:
            try:
                from keel.ops.overview import scan
                from keel.store.readonly import open_readonly

                with open_readonly(path, schema=schema) as reader:
                    lines.extend(scan(reader, brief=True).runs)
            except Exception:
                # A store that is gone, busy or from another version reports nothing.
                continue
        with self._lock:
            self._lines = lines
            self._read_at = time.monotonic()
        return lines

    def _runs(self, options: CallbackOptions) -> Iterable[Observation]:
        counts: dict[tuple[str, str], int] = {}
        for line in self._scan():
            key = (str(line.status), str(line.tenant))
            counts[key] = counts.get(key, 0) + 1
        return [
            Observation(count, _attributes(tenant, status))
            for (status, tenant), count in sorted(counts.items())
        ]

    def _approvals(self) -> dict[str, list[float]]:
        """Each tenant's waiting approvals, as seconds since the run last did anything."""

        now = datetime.now(UTC)
        ages: dict[str, list[float]] = {}
        for line in self._scan():
            if line.status != "waiting" or line.waiting_kind != "approval":
                continue
            age = max((now - line.last).total_seconds(), 0.0) if line.last is not None else 0.0
            ages.setdefault(str(line.tenant), []).append(age)
        return ages

    def _waiting(self, options: CallbackOptions) -> Iterable[Observation]:
        found = sorted(self._approvals().items())
        return [Observation(len(ages), _attributes(tenant)) for tenant, ages in found]

    def _age(self, options: CallbackOptions) -> Iterable[Observation]:
        found = sorted(self._approvals().items())
        return [Observation(max(ages), _attributes(tenant)) for tenant, ages in found]


def _attributes(tenant: str, status: str = "") -> dict[str, str]:
    attributes = {}
    if tenant:
        attributes[n.TENANT] = tenant
    if status:
        attributes[n.RUN_STATUS] = status
    return attributes
