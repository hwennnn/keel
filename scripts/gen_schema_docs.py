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

from keel.store.catalog import MIGRATIONS_DDL, POSTGRES_DDL, ddl

DOC = Path(__file__).resolve().parents[1] / "website/content/docs/reference/schema.mdx"
_TABLE = re.compile(r"CREATE TABLE IF NOT EXISTS (\w+) \((.*)\)\s*$", re.DOTALL)
_INDEX = re.compile(r"CREATE (?:UNIQUE )?INDEX IF NOT EXISTS \w+ ON (\w+)")
_BLOCK = re.compile(r"(\[//\]: # \(columns:(\w+)\)\n).*?(\[//\]: # \(/columns:\2\))", re.DOTALL)


def _columns(body: str) -> list[tuple[str, str]]:
    parts = [" ".join(part.split()) for part in body.split(",")]
    return [tuple(part.split(" ", 1)) for part in parts if part]


def tables() -> dict[str, str]:
    """Markdown for each table: a column table, then its indexes."""

    columns: dict[str, list[tuple[str, str, str]]] = {}
    indexes: dict[str, list[str]] = {}
    sqlite = (MIGRATIONS_DDL, *ddl(postgres=False))
    postgres = (MIGRATIONS_DDL, *ddl(postgres=True))
    for lite, pg in zip(sqlite, postgres[: len(sqlite)], strict=True):
        table = _TABLE.match(lite)
        if table is not None:
            pg_columns = _columns(_TABLE.match(pg).group(2))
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
            lines.append(f"| `{column}` | `{kind}` | {shown} |")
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
