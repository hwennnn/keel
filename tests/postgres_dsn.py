"""The Postgres URL the suite uses. A server answering on 5432 is not opt-in."""

import os

import pytest


def require_postgres() -> str:
    """``KEEL_TEST_POSTGRES``. Skip when it is unset or blank."""

    dsn = os.environ.get("KEEL_TEST_POSTGRES", "").strip()
    if not dsn:
        pytest.skip("KEEL_TEST_POSTGRES is not set")
    return dsn
