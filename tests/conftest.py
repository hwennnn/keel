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

import asyncio
import os
import sys
from pathlib import Path

import httpx
import pytest


class _BlockedClient:
    def __init__(self, *args, **kwargs) -> None:
        raise AssertionError("tests must not open an HTTP client")


_SESSION_DB_PREFIX = "keel_test_"


def reset_shared_postgres_spend() -> None:
    """Delete spend rows in the database this test session created.

    The account cap sums every non-released row in that database, so a
    charge left by one test would refuse a later one. Only ``keel.spend`` is cleared, and only
    in a database named ``keel_test_*``.
    """

    dsn = os.environ.get("KEEL_TEST_POSTGRES", "").strip()
    if not dsn:
        return
    import psycopg

    with psycopg.connect(dsn, autocommit=True, connect_timeout=2) as conn:
        (name,) = conn.execute("SELECT current_database()").fetchone()
        if not str(name).startswith(_SESSION_DB_PREFIX):
            raise RuntimeError(f"refusing to clear spend in {name!r}: not a session test database")
        (table,) = conn.execute("SELECT to_regclass('keel.spend')").fetchone()
        if table is not None:
            conn.execute("DELETE FROM keel.spend")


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


_loops: list[asyncio.BaseEventLoop] = []
_make_loop = asyncio.BaseEventLoop.__init__


def _noted_loop(self: asyncio.BaseEventLoop, *args, **kwargs) -> None:
    _make_loop(self, *args, **kwargs)
    _loops.append(self)


asyncio.BaseEventLoop.__init__ = _noted_loop  # type: ignore[method-assign]


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    """Fail the test that left an event loop open. Without this the warning comes when the loop
    is collected, and fails whichever later test runs then."""

    left = [loop for loop in _loops if not loop.is_closed()]
    _loops.clear()
    if left:
        for loop in left:
            if not loop.is_running():
                loop.close()
        pytest.fail(f"{item.name} left {len(left)} event loop(s) open: use asyncio.run()")


@pytest.fixture(autouse=True)
def _provider_clients_closed(monkeypatch: pytest.MonkeyPatch):
    """Close the SDK clients Keel built in the test. The SDK closes one that was dropped open
    when it is collected, which fails whichever later test runs then: Temporal, for one, refuses
    it while it evicts a workflow."""

    from keel.llm import factory

    build, made = factory.build_provider_client, []

    def noted(*args, **kwargs):
        client = build(*args, **kwargs)
        model = client._model
        made.append(model.client if hasattr(model, "client") else model._client)
        return client

    monkeypatch.setattr(factory, "build_provider_client", noted)
    yield
    if made:

        async def close() -> None:
            for sdk_client in made:
                await sdk_client.close()

        asyncio.run(close())


@pytest.fixture(autouse=True)
def _no_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "AsyncClient", _BlockedClient)
    monkeypatch.setattr(httpx, "Client", _BlockedClient)


def pytest_report_header(config) -> str:
    """Which stores this run will execute, and which part. Postgres is opt-in."""

    del config
    stores = "sqlite, postgres" if os.environ.get("KEEL_TEST_POSTGRES", "").strip() else "sqlite"
    return f"stores: {stores}, shard: {os.environ.get('KEEL_TEST_SHARD', '').strip() or 'all'}"


def _shard() -> str:
    return os.environ.get("KEEL_TEST_SHARD", "").strip()


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Do not even open the test files another shard runs."""

    if not _shard():
        return None
    from tests.shards import is_test_file, own_files

    if not is_test_file(collection_path):
        return None
    file = collection_path.relative_to(config.rootpath).as_posix()
    return (
        True
        if collection_path.is_file() and file not in own_files(_shard(), tuple(config.args))
        else None
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep the tests of ``KEEL_TEST_SHARD`` only, when it is set: ci.yml splits the suite.

    The variable is taken away: a test that runs pytest on one test must get that test.
    """

    shard = _shard()
    os.environ.pop("KEEL_TEST_SHARD", None)
    if not shard:
        return
    from tests.shards import in_order, own_files, split

    by_file: dict[str, list[pytest.Item]] = {}
    for item in items:
        by_file.setdefault(item.nodeid.partition("::")[0], []).append(item)
    own = own_files(shard, tuple(config.args))
    kept, dropped = [], []
    for file, mine in by_file.items():
        if file not in own:  # pytest opens a file named on its command line all the same
            dropped += mine
            continue
        part, parts = own[file]
        for item, runs_in in zip(mine, split(file, [i.nodeid for i in mine], parts), strict=True):
            (kept if runs_in == part else dropped).append(item)
    config.hook.pytest_deselected(items=dropped)
    workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    items[:] = [kept[place] for place in in_order([item.nodeid for item in kept], workers)]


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
