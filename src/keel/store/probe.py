"""Tell whether two store arguments reach the same tables, by writing to one and reading the other.

Comparing what two arguments say they are (a URL, a role, a path) misses a second spelling: a
pooler, a Unix socket, another role, a symlink. A row committed through one and read through
the other cannot be missed that way. A copy of a store (a copied SQLite file, a restored dump)
does not see the row, so it counts as another store.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from keel.errors import UnknownStore
from keel.policy import Policy
from keel.store.db import Store, open_store
from keel.store.dialect import is_postgres, missing_relation
from keel.store.patience import rerun
from keel.store.readonly import open_readonly
from keel.store.types import Params

# Every row of a run is keyed ``{run}:...`` and ``check_run_id`` strips every run id, so a key
# with a leading space and no ``:`` is never read as a run's row: not by ``list_runs``, the
# dashboard, a report or a status read.
PROBE_HEAD = " store-probe "


@dataclass(frozen=True)
class Tables:
    """A store argument and the layout in it, as ``Store`` opens them."""

    store: str
    schema: str | None = None


def shares_tables(written: Tables, read: Tables, *, policy: Policy | None = None) -> bool:
    """Commit a probe row to ``written`` and return whether ``read`` sees it.

    Until the answer is known, the probe row is all that is written: ``written``'s catalog is
    not checked, created or upgraded. A ``written`` with no tables yet cannot be ``read``'s
    store; it then gets the catalog ``run()`` would create under ``policy``. The row is deleted
    before this returns, whatever happens. A ``read`` with no store or no tables yet sees
    nothing.
    """

    key = f"{PROBE_HEAD}{uuid.uuid4().hex}"
    if is_postgres(written.store) or Path(written.store).is_file():
        with Store(
            written.store,
            migrate="off",
            schema=written.schema,
            policy=policy,
        ) as db:
            try:
                _write(
                    db,
                    "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                    "VALUES (?, 'probe', 'completed', NULL, ?)",
                    (key, db.clock().isoformat()),
                )
            except Exception as err:
                if not missing_relation(err):
                    raise
            else:
                try:
                    return _sees(read, key)
                finally:
                    _write(db, "DELETE FROM idempotency WHERE key = ?", (key,))
    open_store(written.store, policy=policy, schema=written.schema).close()
    return False


@rerun
def _write(db: Store, sql: str, params: Params) -> None:
    with db.transaction() as conn:
        conn.execute(sql, params)


def _sees(read: Tables, key: str) -> bool:
    try:
        with open_readonly(read.store, schema=read.schema) as reader:
            return reader.fetchone("SELECT 1 FROM idempotency WHERE key = ?", (key,)) is not None
    except UnknownStore:
        return False
    except Exception as err:
        if missing_relation(err):
            return False
        raise
