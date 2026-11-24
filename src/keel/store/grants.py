"""Least-privilege Postgres grants for one schema.

The statements name that schema and the catalog tables in it, never another schema,
``ALL TABLES IN SCHEMA`` or the schema's default privileges: each of those would cover tables
outside this catalog. ``keel grants`` prints
them and ``--apply`` runs them.

The migrator becomes owner of the catalog tables, so a later ``ALTER`` runs as that role. The
writer reads ``schema_migrations`` and does not write it: only a migration records a version.
A table a later migration adds is granted to nobody until the grants are run again, so run
them after every migration that adds a table; ``keel migrate`` says so when it adds one.

Releases before catalog 19 granted the writer ``INSERT`` and ``UPDATE`` on
``schema_migrations`` and set default privileges for the whole schema. The statements here
take both back, so running them on a store set up by an older release is the upgrade.
"""

from __future__ import annotations

from keel.store.catalog import TABLES as CATALOG_TABLES
from keel.store.names import check_ident, quote_ident

# Table names. Indexes are not granted.
TABLES: tuple[str, ...] = tuple(sorted(("schema_migrations", *CATALOG_TABLES)))

# Only a migration writes this table. The writer reads it to check the catalog version.
VERSIONS_TABLE = "schema_migrations"

# Tables the runtime deletes from. The writer gets DELETE on these only.
WRITER_DELETE: tuple[str, ...] = ("idempotency", "spend")

READER = "keel_reader"
WRITER = "keel_writer"
MIGRATOR = "keel_migrator"


def grant_statements(
    *,
    schema: str = "keel",
    reader: str = READER,
    writer: str = WRITER,
    migrator: str = MIGRATOR,
    roles: frozenset[str] | None = None,
) -> list[str]:
    """Build GRANT statements for the requested roles, without trailing semicolons.

    The reader gets ``SELECT``. The writer gets ``SELECT``, ``INSERT`` and ``UPDATE`` on every
    catalog table but ``schema_migrations``, which it only reads, and ``DELETE`` on the tables
    the runtime deletes from, but no ``CREATE``. The migrator gets ``CREATE`` on the schema, all
    four on the tables (it records ``schema_migrations``), and ownership of each catalog
    table, which ``ALTER`` requires. No statement sets default privileges. ``REVOKE``
    statements take back what releases before catalog 19 granted more widely; they change
    nothing on a store that never had those grants.

    Args:
        roles: Any of ``reader``, ``writer`` and ``migrator``; ``None`` means all three.

    Raises:
        ValueError: An unknown role, a role name that is not a single identifier (one with
            ``;`` or a quote, say), or a schema the store itself refuses, before
            any statement is built.
    """

    # The store's own rules, so no grant names a table the store could not have.
    schema_sql = quote_ident(schema, "schema")
    wanted = roles if roles is not None else frozenset({"reader", "writer", "migrator"})
    unknown = wanted - {"reader", "writer", "migrator"}
    if unknown:
        name = sorted(unknown)[0]
        raise ValueError(f"unknown role {name!r}. Grants are reader, writer, or migrator.")
    tables = _tables(schema_sql, TABLES)
    lines: list[str] = []
    if "reader" in wanted:
        who = quote_ident(check_ident(reader, "role"), "role")
        lines.append(f"GRANT USAGE ON SCHEMA {schema_sql} TO {who}")
        lines.append(f"GRANT SELECT ON TABLE {tables} TO {who}")
    if "writer" in wanted:
        who = quote_ident(check_ident(writer, "role"), "role")
        versions = _tables(schema_sql, (VERSIONS_TABLE,))
        written = tuple(name for name in TABLES if name != VERSIONS_TABLE)
        lines.append(f"GRANT USAGE ON SCHEMA {schema_sql} TO {who}")
        lines.append(
            f"GRANT SELECT, INSERT, UPDATE ON TABLE {_tables(schema_sql, written)} TO {who}"
        )
        lines.append(f"GRANT DELETE ON TABLE {_tables(schema_sql, WRITER_DELETE)} TO {who}")
        lines.append(f"GRANT SELECT ON TABLE {versions} TO {who}")
        lines.append(f"REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON TABLE {versions} FROM {who}")
    if "migrator" in wanted:
        who = quote_ident(check_ident(migrator, "role"), "role")
        lines.append(f"GRANT USAGE, CREATE ON SCHEMA {schema_sql} TO {who}")
        lines.append(f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {tables} TO {who}")
        for name in TABLES:
            table = f"{schema_sql}.{quote_ident(name, 'table')}"
            lines.append(f"ALTER TABLE {table} OWNER TO {who}")
        # What a release before catalog 19 set for every table the migrator would create in
        # the schema. Taking it back twice is not an error.
        for role, label in ((reader, "reader"), (writer, "writer")):
            if label in wanted:
                other = quote_ident(check_ident(role, "role"), "role")
                lines.append(
                    f"ALTER DEFAULT PRIVILEGES FOR ROLE {who} IN SCHEMA {schema_sql} "
                    f"REVOKE ALL ON TABLES FROM {other}"
                )
    return lines


def _tables(schema_sql: str, names: tuple[str, ...]) -> str:
    return ", ".join(f"{schema_sql}.{quote_ident(name, 'table')}" for name in names)


def grants_sql(
    *,
    schema: str = "keel",
    reader: str = READER,
    writer: str = WRITER,
    migrator: str = MIGRATOR,
    roles: frozenset[str] | None = None,
) -> str:
    """The same statements as :func:`grant_statements`, one per line."""

    statements = grant_statements(
        schema=schema,
        reader=reader,
        writer=writer,
        migrator=migrator,
        roles=roles,
    )
    return "".join(f"{statement};\n" for statement in statements)
