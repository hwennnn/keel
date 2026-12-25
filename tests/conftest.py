"""Stop a test from opening a real HTTP client.

The provider client is part of the tree so the loop has somewhere to
grow. Nothing in this suite is allowed to construct one. Patching
``httpx`` here fails the run if a future test calls ``complete``.

Spend files are isolated too. ``HOME`` is a temp directory so a test
cannot write ``~/.keel_spend.sqlite``. ``KEEL_LEDGER_PATH``
points at a temp file so the cwd default, ``keel_spend.sqlite``,
is not created in the repo. ``PYTHONUSERBASE`` stays on the real user
base so a subprocess can still import the tools installed there.
"""

import os
import sys
from pathlib import Path

import httpx
import pytest


class _BlockedClient:
    def __init__(self, *args, **kwargs) -> None:
        raise AssertionError("tests must not open an HTTP client")


_SESSION_DB_PREFIX = "keel_test_"


def reset_shared_postgres_spend(dsn: str | None = None) -> None:
    """Delete spend rows in the database this test session created.

    The account cap sums every non-released row in that database, so a
    charge left by one test would refuse a later one. Only the
    ``keel`` schema's ``spend`` table is
    cleared, and only in a database named ``keel_test_*``.
    """

    if dsn is None:
        dsn = os.environ.get("KEEL_TEST_POSTGRES", "").strip()
    if not dsn:
        return
    import psycopg
    from psycopg import sql

    with psycopg.connect(dsn, autocommit=True, connect_timeout=2) as conn:
        (name,) = conn.execute("SELECT current_database()").fetchone()
        if not str(name).startswith(_SESSION_DB_PREFIX):
            raise RuntimeError(f"refusing to clear spend in {name!r}: not a session test database")
        tables = conn.execute(
            """
            SELECT table_name FROM information_schema.tables
            WHERE table_type = 'BASE TABLE' AND table_schema = 'keel'
              AND right(table_name, 5) = 'spend'
            """
        ).fetchall()
        for (table,) in tables:
            conn.execute(sql.SQL("DELETE FROM keel.{}").format(sql.Identifier(table)))


@pytest.fixture(scope="session", autouse=True)
def _postgres_session_database():
    """Point ``KEEL_TEST_POSTGRES`` at a database this session creates and drops."""

    admin = os.environ.get("KEEL_TEST_POSTGRES", "").strip()
    if not admin:
        yield
        return
    import uuid
    from urllib.parse import urlsplit, urlunsplit

    import psycopg
    from psycopg import sql

    name = f"{_SESSION_DB_PREFIX}{uuid.uuid4().hex[:12]}"
    with psycopg.connect(admin, autocommit=True, connect_timeout=2) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    os.environ["KEEL_TEST_POSTGRES"] = urlunsplit(urlsplit(admin)._replace(path=f"/{name}"))
    try:
        yield
    finally:
        os.environ["KEEL_TEST_POSTGRES"] = admin
        with psycopg.connect(admin, autocommit=True, connect_timeout=2) as conn:
            conn.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )


@pytest.fixture(autouse=True)
def _scope_postgres_account_spend(_postgres_session_database) -> None:
    """Each test starts with an empty account in the session database."""

    reset_shared_postgres_spend()


@pytest.fixture(autouse=True)
def _isolate_spend(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No test writes the default spend file in the repo or the real home."""

    root = tmp_path_factory.mktemp("spend-home")
    home = root / "home"
    home.mkdir()
    user_base = os.environ.get("PYTHONUSERBASE", str(Path.home() / ".local"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PYTHONUSERBASE", user_base)
    monkeypatch.setenv("KEEL_LEDGER_PATH", str(root / "keel_spend.sqlite"))


@pytest.fixture
def clock():
    """A clock this process reads leases with, which the test moves forward without sleeping.

    A subprocess keeps the wall clock, so use it only where this process decides what is due.
    """

    from tests.support import FakeClock

    from keel._clock import override_clock

    fake = FakeClock()
    with override_clock(fake.now):
        yield fake


@pytest.fixture
def layout(tmp_path: Path, backend: str):
    """``(store, schema)`` for ``backend``, with a catalog no other test sees.

    SQLite gets a file under ``tmp_path``. Postgres gets the session database and a schema of
    its own, dropped afterwards, so a test may change that schema's catalog.
    """

    if backend == "sqlite":
        yield str(tmp_path / "store.sqlite"), None
        return
    import uuid

    import psycopg
    from psycopg import sql

    from postgres_dsn import require_postgres

    dsn = require_postgres()
    schema = f"own_{uuid.uuid4().hex[:8]}"
    try:
        yield dsn, schema
    finally:
        with psycopg.connect(dsn, autocommit=True, connect_timeout=5) as conn:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request: pytest.FixtureRequest) -> str:
    """Each store the test runs on: SQLite always, Postgres when ``KEEL_TEST_POSTGRES`` is set."""

    if request.param == "postgres":
        from postgres_dsn import require_postgres

        require_postgres()
    return request.param


@pytest.fixture(autouse=True)
def no_operator_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset the operator tool list and policy file, so the test's own ``tool_allow`` decides."""

    monkeypatch.delenv("KEEL_TOOL_ALLOW", raising=False)
    monkeypatch.delenv("KEEL_POLICY", raising=False)


@pytest.fixture(autouse=True)
def _queue_claims_released():
    """A test that held ``keel serve``'s queue claims in this process lets them go after it."""

    yield
    if "keel.serve.app" in sys.modules:
        from tests.serve_support import _hold_claims

        _hold_claims(None)


@pytest.fixture(autouse=True)
def _no_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "AsyncClient", _BlockedClient)
    monkeypatch.setattr(httpx, "Client", _BlockedClient)


def pytest_report_header(config) -> str:
    """Which stores this run will execute, and which part. Postgres is opt-in."""

    del config
    stores = "sqlite, postgres" if os.environ.get("KEEL_TEST_POSTGRES", "").strip() else "sqlite"
    return f"stores: {stores}, shard: {os.environ.get('KEEL_TEST_SHARD', '').strip() or 'all'}"


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep the tests of ``KEEL_TEST_SHARD`` only, when it is set: ci.yml splits the suite.

    The variable is taken away: a test that runs pytest on one test must get that test.
    """

    shard = os.environ.pop("KEEL_TEST_SHARD", "").strip()
    if not shard:
        return
    from tests.support import in_shard

    kept = set(in_shard([item.nodeid for item in items], shard))
    config.hook.pytest_deselected(
        items=[item for place, item in enumerate(items) if place not in kept]
    )
    items[:] = [item for place, item in enumerate(items) if place in kept]


@pytest.fixture(autouse=True)
def _patient_dev_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """``start_local`` waits 60s and retries a startup timeout. Other errors stay."""

    try:
        from temporalio.testing import WorkflowEnvironment
    except ImportError:
        return
    from tests.dev_server import start_local_with_retry

    original = WorkflowEnvironment.start_local

    async def start_local(**kwargs):
        return await start_local_with_retry(original, **kwargs)

    monkeypatch.setattr(WorkflowEnvironment, "start_local", start_local)


def pytest_configure(config: pytest.Config) -> None:
    """Give the session one seed for its property tests, so a failure can name it."""

    if config.getoption("hypothesis_seed", None) is None:
        import random

        config.option.hypothesis_seed = str(random.SystemRandom().randrange(2**32))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):
    """Print the seed under a property test that failed: the next run draws other cases."""

    report = (yield).get_result()
    if report.failed and getattr(getattr(item, "obj", None), "is_hypothesis_test", False):
        seed = item.config.getoption("hypothesis_seed")
        report.sections.append(
            ("property seed", f"Draw the same cases again: pytest --hypothesis-seed={seed}")
        )
