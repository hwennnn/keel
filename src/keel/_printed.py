"""Text a run stored, as a terminal and a report print it.

A model's reply, a tool's arguments and result, an error message and an operator's note are
text Keel did not write. Printed as they are, a newline in one starts a line that reads as
Keel's own (a forged ``## Approvals`` section in ``keel runs report``), and an escape sequence
moves the cursor, erases the line above or hides what follows. So every command that prints
text, and ``render_report``, prints each stored text on the line Keel put it on, with every
control character written out:

- a newline, a carriage return and a tab as ``\\n``, ``\\r`` and ``\\t``;
- any other C0 or C1 control character (ESC, BEL, backspace, ``0x9b``), DEL, a line or
  paragraph separator, a bidirectional override, embedding or isolate (U+202A to U+202E,
  U+2066 to U+2069) and a lone surrogate as ``\\uXXXX``.

Nothing else changes: letters of every script, accents, emoji and the joiners inside them
print as written.
"""

from __future__ import annotations

import re
from typing import Any

_NAMED = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
_CONTROLS = (
    "\x00-\x1f\x7f-\x9f"  # C0, DEL, C1
    "  "  # line and paragraph separators
    "‪-‮⁦-⁩"  # bidirectional embeddings, overrides and isolates
    "\ud800-\udfff"  # lone surrogates, which no terminal encoding can write
)
_CONTROL = re.compile(f"[{_CONTROLS}]")
# The same, less the newline and the tab Keel's own multi-line text is laid out with.
_CONTROL_BUT_LAYOUT = re.compile(f"[{_CONTROLS}]".replace("\x00-\x1f", "\x00-\x08\x0b-\x1f"))


def _written_out(found: re.Match[str]) -> str:
    char = found[0]
    return _NAMED.get(char) or f"\\u{ord(char):04x}"


def one_line(text: object) -> str:
    """``text`` as one printed line: every control character written out (``\\n``,
    ``\\u001b``), so it cannot start a line, move the cursor or reorder what is shown."""

    return _CONTROL.sub(_written_out, str(text))


def printable(text: object) -> str:
    """``text`` of several lines that Keel laid out, each stored text in it already on one
    line (``one_line``): every control character but the newline and the tab written out."""

    return _CONTROL_BUT_LAYOUT.sub(_written_out, str(text))


def one_line_each(value: Any) -> Any:
    """A copy of ``value`` with every text in it, dict keys too, as ``one_line`` writes it,
    through dicts, lists and tuples. A subclass of ``str`` keeps no mark: the copy is for
    printing."""

    if isinstance(value, str):
        return one_line(value)
    if isinstance(value, dict):
        return {one_line_each(key): one_line_each(item) for key, item in value.items()}
    if isinstance(value, list):
        return [one_line_each(item) for item in value]
    if isinstance(value, tuple):
        return tuple(one_line_each(item) for item in value)
    return value
