"""Apply or check the catalog, and print Postgres grants.

    keel migrate --store agent.sqlite
    keel migrate --store postgresql://app@db/app --mode verify --role writer
    keel grants
    keel grants --apply --store postgresql://migrator@db/app

``create`` is the default: it makes a missing catalog and builds a
missing index again, and prints what it changed. ``verify`` raises when
the database has no catalog or another version, or lacks a table, column
or index of the catalog, naming each, or has no spend totals, and does not
write DDL. ``off``
connects and does not look at the schema. ``--role`` enforces that
choice: a writer cannot ``create``, and a reader cannot migrate.
``grants`` prints GRANT statements. It applies them only with
``--apply``.
"""

import argparse
import sys
from pathlib import Path

from keel._cli import add_store, need_store
from keel.errors import PolicyError
from keel.policy import Policy
from keel.store.catalog import LATEST, Changes, SchemaMismatch, has_other_parts, totals_state
from keel.store.db import Store
from keel.store.dialect import is_postgres, refuse_keyword_dsn
from keel.store.grants import MIGRATOR, READER, WRITER, grant_statements
from keel.store.names import resolve_schema

# What ``verify`` says of the spend totals. A store without them opens and its caps are right, but
# they are something ``keel migrate`` would build, as a missing index is, so it fails the check.
_NO_TOTALS = (
    "the spend totals are missing, or an older Keel made them, so each cap check reads the whole "
    "ledger. Caps are still right. Run `keel migrate` on this store as its owner to add them; "
    "on Postgres run `keel grants --apply` after it"
)
_TOTALS_NOTES = {
    "unreadable": "This role may not read the spend totals, so its cap checks read the whole "
    "ledger. Run `keel grants --apply` on this store.",
    "newer": "A newer version of Keel keeps the spend totals, so cap checks of this version "
    "read the whole ledger.",
}
_OTHER_PARTS = (
    "Keel's tables here are not quite as Keel makes them: an index or a column of your own, for "
    "example. That works, but each opening of the store then takes its write lock and is slower."
)
_ROLES = ("reader", "writer", "migrator")


def main(argv: list[str] | None = None) -> None:
    """``main(["migrate", ...])`` or ``main(["grants", ...])``; ``keel`` passes the name."""

    parser = _parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else list(argv))
    if args.command == "grants":
        _grants(args)
        return
    url, mode = need_store(parser, args), args.mode
    try:
        # Before a SQLite file is created or a connection opened.
        resolve_schema(args.schema)
        refuse_keyword_dsn(url)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    if not is_postgres(url) and mode != "create" and url != ":memory:" and not Path(url).is_file():
        raise SystemExit(f"database file does not exist: {url}")
    try:
        changes, totals, other = _open(url, mode, args.schema, args.role)
    except (SchemaMismatch, PolicyError) as err:
        raise SystemExit(str(err)) from err
    if totals == "missing":
        raise SystemExit(_NO_TOTALS)
    lines = _said(changes, is_postgres(url)) or [_unchanged(mode)]
    if totals in _TOTALS_NOTES:
        lines.append(_TOTALS_NOTES[totals])
    if other:
        lines.append(_OTHER_PARTS)
    sys.stdout.write("".join(f"{line}\n" for line in lines))


def _unchanged(mode: str) -> str:
    """What a migration that changed nothing says, so a repeat is told from a silent failure."""

    if mode == "off":
        return "connected; the catalog was not checked (--mode off)"
    if mode == "verify":
        return f"catalog {LATEST} verified, nothing changed"
    return f"catalog {LATEST}, nothing to do"


def _said(changes: Changes, postgres: bool) -> list[str]:
    """One line for each kind of change a migration made; none when it changed nothing."""

    lines = []
    if changes.tables:
        lines.append(f"created tables: {', '.join(changes.tables)}")
    if changes.versions:
        versions = ", ".join(str(version) for version in changes.versions)
        lines.append(f"created catalog version {versions}")
    if changes.indexes:
        lines.append(f"built missing indexes again: {', '.join(changes.indexes)}")
    if changes.totals:
        lines.append("added spend totals: a cap no longer reads the whole ledger")
        if postgres:
            lines.append(
                "Run `keel grants --apply` on this store again, so the reader and the writer "
                "can read them. Until then their caps still read the whole ledger."
            )
    if changes.tables and postgres:
        lines.append(
            "No role but this one can use the new tables yet. Run `keel grants --apply` "
            "on this store again to grant them to the reader and the writer."
        )
    return lines


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="keel")
    sub = parser.add_subparsers(dest="command", required=True)

    migrate = sub.add_parser(
        "migrate",
        help="Create or verify the store's tables.",
        description="Create or verify the store's tables.",
    )
    add_store(migrate)
    migrate.add_argument(
        "--mode",
        choices=("create", "verify", "off"),
        default="create",
        help="create makes the catalog in a store that has none and builds a missing index "
        "again, verify only checks, off only connects. Default create.",
    )
    migrate.add_argument("--schema", default=None, help="Postgres schema.")
    migrate.add_argument("--role", choices=_ROLES, default=None, help="Enforce this role's rights.")

    grants = sub.add_parser(
        "grants",
        help="Print, or apply, the Postgres GRANT statements for each role.",
        description="Print, or with --apply run, the Postgres GRANT statements for each role.",
    )
    grants.add_argument(
        "--schema",
        default=None,
        help="Postgres schema. Default: keel.",
    )
    grants.add_argument("--reader", default=READER, help="Reader role name.")
    grants.add_argument("--writer", default=WRITER, help="Writer role name.")
    grants.add_argument("--migrator", default=MIGRATOR, help="Migrator role name.")
    grants.add_argument("--role", choices=_ROLES, default=None, help="Only this role's statements.")
    grants.add_argument("--apply", action="store_true", help="Run the statements against --store.")
    add_store(grants, "Only --apply needs it.")
    return parser


def _policy(role: str | None) -> Policy | None:
    if role is None:
        return None
    return Policy(
        role=role,
        spend_cap=None if role == "reader" else 1,
        migrate=frozenset({"create", "verify", "off"}),
    )


def _open(url: str, mode: str, schema: str | None, role: str | None) -> tuple[Changes, str, bool]:
    """What opening the store changed, for ``verify`` the state of its spend totals, and whether
    a Postgres store has parts that are not Keel's (``has_other_parts``)."""

    policy = _policy(role)
    if policy is not None:
        policy.require_migrate(mode)
    if is_postgres(url):
        from keel.store.pgconn import open_postgres  # imports psycopg

        connection = open_postgres(
            url,
            migrate=mode,
            schema=resolve_schema(schema),
        )
        try:
            totals = (
                totals_state(connection, postgres=True, schema=resolve_schema(schema))
                if mode == "verify"
                else ""
            )
            other = mode != "off" and has_other_parts(connection, resolve_schema(schema))
            return connection.catalog_changes, totals, other
        finally:
            connection.close()
    with Store(url, migrate=mode, schema=schema, policy=policy) as store:
        checked = mode == "verify"
        totals = totals_state(store._conn, postgres=False) if checked else ""
        return store.catalog_changes, totals, False


def _grants(args: argparse.Namespace) -> None:
    schema, role, apply = args.schema, args.role, args.apply
    url = args.store or ""
    reader, writer, migrator = args.reader, args.writer, args.migrator
    if apply and not url:
        raise SystemExit("grants --apply needs --store. Printing does not.")
    if apply and not is_postgres(url):
        raise SystemExit("grants --apply is for a Postgres URL. The statements were not run.")
    try:
        statements = grant_statements(
            schema=resolve_schema(schema),
            reader=reader,
            writer=writer,
            migrator=migrator,
            roles=None if role is None else frozenset({role}),
        )
    except ValueError as err:
        raise SystemExit(str(err)) from err
    printed = "".join(f"{statement};\n" for statement in statements)
    if apply:
        _apply(url, statements, printed)
    else:
        sys.stdout.write(printed)


def _apply(url: str, statements: list[str], printed: str = "") -> None:
    """Print ``printed`` and run ``statements`` in one transaction, so a failure leaves no
    earlier GRANT behind. The session opens first: without the driver nothing is printed.

    ``grant_statements`` already rejected any name that is not a single identifier.
    """

    from keel.store.pgconn import open_session

    with open_session(url) as conn:
        sys.stdout.write(printed)
        for statement in statements:
            conn.execute(statement)
