"""The Postgres URL the suite uses.

Unset and blank skip. A server answering on 5432 is not opt-in.
``KEEL_TEST_POSTGRES`` has to be a non-blank URL. Tests share
``require_postgres`` for that skip.
"""

import os

DEFAULT_POSTGRES = "postgresql://keel@127.0.0.1:5432/postgres"
_NAME = "KEEL_TEST_POSTGRES"


def postgres_admin_dsn(*, default: str | None = None) -> str | None:
    """The admin DSN, or ``default`` when the variable is unset or blank.

    ``default`` is None. Callers that want a server must opt in with the
    environment variable. A listening local Postgres is not enough.
    """

    raw = os.environ.get(_NAME)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def require_postgres() -> str:
    """The opted-in admin DSN. Skip when the variable is unset or blank."""

    import pytest

    dsn = postgres_admin_dsn()
    if not dsn:
        pytest.skip("KEEL_TEST_POSTGRES is not set")
    return dsn
