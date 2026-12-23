"""Small pieces every dashboard page uses: masking, the report's Markdown, words and times.

The templates escape every value they put on a page (``keel.serve.ui.layout``).
"""

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from markupsafe import Markup, escape

from keel._money import usd
from keel.runtime.secret_names import mask_secrets

# No cap in the policy file, on a served App or recorded by a run. A cap that only code
# sets, and that no wrapped or SDK run has recorded yet, cannot be read here.
_NO_CAP = "no spend cap known to this page (one set only in the program's code is not shown)"
# A tenant cap stopped a run, and this server cannot read the cap: code set it.
_CODE_CAP = (
    "cap set in code: start keel serve with --policy (or KEEL_POLICY) naming the same "
    "policy file to show it"
)


def _redact(value: Any) -> Any:
    """Broad masking (``mask_secrets``) for a value a page shows. The approver's view of a
    waiting request comes from ``approval_calls`` and is not masked again here."""

    return mask_secrets(value)


def _cls(text: str) -> str:
    return re.sub(r"[^a-z0-9_-]", "", text.lower())


_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`([^`]+)`")
_ITEM = re.compile(r"^( *)(-|\d+\.) (.*)$")


def report_html(markdown: str) -> Markup:
    """The run report's Markdown as HTML: headings, lists, bold and code, and nothing else.

    Every character of the report is escaped before a tag is added, so text a run stored
    cannot put markup on the page. A list item indented under another is its child.
    """

    def inline(text: str) -> str:
        return _CODE.sub(r"<code>\1</code>", _BOLD.sub(r"<b>\1</b>", str(escape(text))))

    out: list[str] = []
    open_lists: list[tuple[int, str]] = []  # (indent, tag), outermost first

    def close(to: int) -> None:
        while open_lists and open_lists[-1][0] >= to:
            out.append("</li></" + open_lists.pop()[1] + ">")

    for line in markdown.splitlines():
        item = _ITEM.match(line)
        if item is not None:
            indent = len(item.group(1))
            tag = "ul" if item.group(2) == "-" else "ol"
            if open_lists and open_lists[-1][0] == indent:
                out.append("</li><li>")
            else:
                close(indent + 1)
                if open_lists and open_lists[-1][0] == indent:
                    out.append("</li><li>")
                else:
                    out.append("<" + tag + "><li>")
                    open_lists.append((indent, tag))
            out.append(inline(item.group(3)))
            continue
        if not line.strip():
            continue
        close(0)
        if line.startswith("## "):
            out.append("<h4>" + inline(line[3:]) + "</h4>")
        elif line.startswith("# "):
            out.append("<h3>" + inline(line[2:]) + "</h3>")
        else:
            out.append("<p>" + inline(line) + "</p>")
    close(0)
    return Markup("".join(out))


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _parse(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _stamp(moment: datetime | None) -> str:
    if moment is None:
        return "—"
    utc = moment.astimezone(UTC)
    return f"{utc:%b} {utc.day}, {utc:%H:%M} UTC"


def _relative(moment: datetime, now: datetime) -> str:
    seconds = (moment - now).total_seconds()
    size = abs(seconds)
    if size < 60:
        amount = "under a minute"
    elif size < 3600:
        amount = f"{size / 60:.0f} min"
    elif size < 48 * 3600:
        amount = f"{size / 3600:.0f} h"
    else:
        amount = f"{size / 86400:.0f} d"
    return f"in {amount}" if seconds >= 0 else f"{amount} ago"


def _clip(name: str, limit: int = 42) -> str:
    if len(name) <= limit:
        return name
    return name[: limit - 1] + "…"


def _first_line(text: str, limit: int = 140) -> str:
    """The first line of ``text`` that has words, its spaces made single, cut at a word to
    ``limit`` characters. ``…`` ends it when anything was left out."""

    lines = [" ".join(line.split()) for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""
    first, cut = lines[0], len(lines) > 1
    if len(first) > limit:
        head = first[: limit - 1]
        space = head.rfind(" ")
        # A long unbroken value is cut where the limit falls.
        first, cut = (head[:space] if space >= limit // 2 else head), True
    return first.rstrip(" ,;:") + "…" if cut else first


def usd_cell(amount: float, cap: float | None = None) -> str:
    """Dollars for a cell of a list, where amounts are read down a column: ``usd`` to the
    cent, and ``<$0.01`` for an amount under a cent. The cell's ``title`` has the amount as
    ``usd`` prints it. Under a cap of less than a cent every amount keeps its digits."""

    value = float(amount)
    if cap is not None and 0 < float(cap) < 0.01:
        return usd(value)
    if 0 < value < 0.01:
        return "<$0.01"
    return usd(value)


def took(seconds: float | None, *, estimated: bool = False) -> str:
    """``3.8 s``, ``120 ms``, ``4 h 55 min``; ``about`` before an estimate."""

    if seconds is None:
        return "—"
    if seconds < 1:
        text = f"{seconds * 1000:.0f} ms"
    elif seconds < 60:
        text = f"{seconds:.1f} s"
    elif seconds < 3600:
        minutes, rest = divmod(int(round(seconds)), 60)
        text = f"{minutes} min" if minutes >= 10 or not rest else f"{minutes} min {rest} s"
    elif seconds < 48 * 3600:
        hours, rest = divmod(int(round(seconds)), 3600)
        text = f"{hours} h {rest // 60} min"
    else:
        text = f"{seconds / 86400:.1f} d"
    return ("about " + text) if estimated else text


def tokens(node: Mapping[str, Any]) -> str:
    """``1,200 in · 80 out`` for a trace node, or ``""`` when it reported none."""

    if node.get("tokens_in") is None:
        return ""
    return f"{node['tokens_in']:,} in · {node['tokens_out']:,} out"
