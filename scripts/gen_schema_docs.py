"""Write the column tables on the site's store schema page from the catalog DDL.

    python -m scripts.gen_schema_docs           # rewrite the page
    python -m scripts.gen_schema_docs --check   # exit 1 when it is stale

Each table's columns sit between the invisible link lines
``[//]: # (columns:NAME)`` and ``[//]: # (/columns:NAME)``, which Markdown
and MDX both drop. The prose around them is hand-written.
"""

import re
import sys
from pathlib import Path

from keel.store.catalog import MIGRATIONS_DDL, POSTGRES_DDL, ddl, totals_ddl

DOC = Path(__file__).resolve().parents[1] / "website/content/docs/reference/schema.mdx"
_TABLE = re.compile(r"CREATE TABLE (?:IF NOT EXISTS )?(\w+) \((.*)\)\s*$", re.DOTALL)
# A key over several columns, which is not a column.
_TABLE_KEY = re.compile(r", PRIMARY KEY \([^)]*\)\s*$")
_INDEX = re.compile(r"CREATE (?:UNIQUE )?INDEX IF NOT EXISTS \w+ ON (\w+)")
_BLOCK = re.compile(r"(\[//\]: # \(columns:(\w+)\)\n).*?(\[//\]: # \(/columns:\2\))", re.DOTALL)


def _columns(body: str) -> list[tuple[str, str]]:
    body = _TABLE_KEY.sub("", body)
    parts = [" ".join(part.split()) for part in body.split(",")]
    return [tuple(part.split(" ", 1)) for part in parts if part]


def _made() -> list[tuple[str, str]]:
    """The tables and indexes of the spend totals on SQLite, without their triggers, and what
    Postgres has for each: ``""`` for a table it does not have."""

    def named(postgres: bool) -> dict[str, str]:
        made = totals_ddl(postgres=postgres)
        found = [(_TABLE.match(one) or _INDEX.match(one), one) for one in made]
        return {match.group(1): one for match, one in found if match is not None}

    there = named(postgres=True)
    return [(one, there.get(name, "")) for name, one in named(postgres=False).items()]


def tables() -> dict[str, str]:
    """Markdown for each table: a column table, then its indexes."""

    columns: dict[str, list[tuple[str, str, str]]] = {}
    indexes: dict[str, list[str]] = {}
    keys: dict[str, str] = {}
    sqlite_only: set[str] = set()
    sqlite = (MIGRATIONS_DDL, *ddl(postgres=False))
    postgres = (MIGRATIONS_DDL, *ddl(postgres=True))
    pairs = [
        *zip(sqlite, postgres[: len(sqlite)], strict=True),
        *_made(),
    ]
    for lite, pg in pairs:
        table = _TABLE.match(lite)
        if table is not None:
            key = _TABLE_KEY.search(table.group(2))
            if key is not None:
                keys[table.group(1)] = key.group().lstrip(", ").strip()
            pg_columns = _columns(_TABLE.match(pg or lite).group(2))
            if not pg:
                sqlite_only.add(table.group(1))
            columns[table.group(1)] = [
                (name, kind, pg_kind)
                for (name, kind), (_same, pg_kind) in zip(
                    _columns(table.group(2)), pg_columns, strict=True
                )
            ]
            continue
        index = _INDEX.match(lite)
        indexes.setdefault(index.group(1), []).append(" ".join(lite.split()))
    for added in POSTGRES_DDL:
        indexes.setdefault(_INDEX.match(added).group(1), []).append(added)
    rendered = {}
    for name, rows in columns.items():
        lines = ["| Column | SQLite | Postgres |", "| --- | --- | --- |"]
        for column, kind, pg_kind in rows:
            shown = "same" if pg_kind == kind else f"`{pg_kind}`"
            if name in sqlite_only:
                shown = "no such table"
            lines.append(f"| `{column}` | `{kind}` | {shown} |")
        if name in keys:
            lines += ["", f"Key: `{keys[name]}`"]
        for statement in indexes.get(name, []):
            lines.append("")
            note = " (Postgres only)" if statement in POSTGRES_DDL else ""
            lines.append(f"Index: `{statement}`{note}")
        # Blank lines keep the marker lines out of the table.
        rendered[name] = "\n" + "\n".join(lines) + "\n\n"
    return rendered


def render(text: str) -> str:
    """``text`` with every columns block rewritten. An unknown name raises."""

    known = tables()

    def block(match: re.Match[str]) -> str:
        return match.group(1) + known[match.group(2)] + match.group(3)

    return _BLOCK.sub(block, text)


def main(argv: list[str]) -> int:
    current = DOC.read_text()
    fresh = render(current)
    if "--check" in argv:
        if fresh != current:
            print(f"{DOC} is stale: run python -m scripts.gen_schema_docs")
            return 1
        return 0
    DOC.write_text(fresh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
