"""Draw the spend-cap figure from the ledger rows of a real offline run.

Run ``python -m scripts.gen_spend_svg`` from the repo root after a change
to how spend is reserved or settled. ``tests/docs/test_docs.py`` fails when
the committed SVG differs from what ``render()`` draws.

The run has four model steps, a $0.07 cap and a $0.02 estimate per call.
Each step may be tried twice. The first call of ``fetch`` fails and is
released. ``send`` does not fit under the cap, so it is refused before the
call and writes no row.
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from keel import App, Retry, Step
from keel.errors import BudgetExceeded

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "website" / "public" / "img" / "spend-cap.svg"

CAP = 0.07
CALL_COST = 0.02
STEPS = ("plan", "fetch", "draft", "send")
RUN_ID = "cap-1"

_LEFT = 150
_WIDTH = 600
_BAR_HEIGHT = 34


@dataclass(frozen=True)
class Row:
    step: str
    status: str
    cost: float


@dataclass(frozen=True)
class Ledger:
    in_flight: list[Row]
    final: list[Row]
    refused_step: str
    refused_cost: float


def ledger() -> Ledger:
    """Run the scenario in a temporary store and read its spend rows twice."""

    with tempfile.TemporaryDirectory() as tmp:
        store = str(Path(tmp) / "cap.sqlite")
        calls: list[str] = []
        snapshot: list[Row] = []

        def reply(step) -> str:
            calls.append(step.goal)
            if len(calls) == 2:
                raise ConnectionError("provider timeout")
            if len(calls) == 4:
                snapshot.extend(_rows(store))
            return f"text {len(calls)}"

        app = App(
            name="cap",
            goal="Summarise",
            steps=tuple(Step(s, retry=Retry(max_attempts=2)) for s in STEPS),
            spend_cap=CAP,
            tools=(),
            store=store,
            model=reply,
            call_cost=CALL_COST,
        )
        try:
            app.run(RUN_ID)
        except BudgetExceeded:
            pass
        else:
            raise AssertionError("the last step should not fit under the cap")
        final = _rows(store)
    done = {row.step for row in final if row.status == "settled"}
    refused = next(step for step in STEPS if step not in done)
    return Ledger(snapshot, final, refused, CALL_COST)


def _rows(store: str) -> list[Row]:
    db = sqlite3.connect(store)
    try:
        found = db.execute(
            "SELECT step_key, status, cost_usd FROM spend WHERE run_id = ? ORDER BY id",
            (RUN_ID,),
        ).fetchall()
    finally:
        db.close()
    return [Row(key.split(":", 1)[1], status, round(cost, 6)) for key, status, cost in found]


def _x(dollars: float) -> float:
    return round(_LEFT + dollars / CAP * _WIDTH, 2)


def _bar(y: int, label: str, rows: list[Row], refused: tuple[str, float] | None) -> list[str]:
    out = [f'<text x="20" y="{y + 22}" class="sc-label">{escape(label)}</text>']
    out.append(
        f'<rect x="{_LEFT}" y="{y}" width="{_WIDTH}" height="{_BAR_HEIGHT}" rx="6" '
        'class="sc-track" />'
    )
    total = 0.0
    for row in rows:
        if row.status == "released":
            out.append(
                f'<line x1="{_x(total)}" y1="{y - 6}" x2="{_x(total)}" y2="{y + _BAR_HEIGHT + 6}" '
                'class="sc-released" />'
            )
            out.append(
                f'<text x="{_x(total) + 4}" y="{y - 10}" class="sc-note">'
                f"{escape(row.step)}: failed call released, $0</text>"
            )
            continue
        css = "sc-settled" if row.status == "settled" else "sc-reserved"
        start, end = _x(total), _x(total + row.cost)
        out.append(
            f'<rect x="{start}" y="{y}" width="{round(end - start, 2)}" height="{_BAR_HEIGHT}" '
            f'class="{css}" />'
        )
        word = "settled" if row.status == "settled" else "reserved"
        out.append(
            f'<text x="{round((start + end) / 2, 2)}" y="{y + _BAR_HEIGHT + 18}" '
            f'text-anchor="middle" class="sc-note">{escape(row.step)} {word} ${row.cost:.2f}</text>'
        )
        total += row.cost
    if refused is not None:
        step, cost = refused
        start, end = _x(total), _x(total + cost)
        out.append(
            f'<rect x="{start}" y="{y}" width="{round(end - start, 2)}" height="{_BAR_HEIGHT}" '
            'class="sc-refused" />'
        )
        out.append(
            f'<text x="{round((start + end) / 2, 2)}" y="{y + _BAR_HEIGHT + 18}" '
            f'text-anchor="middle" class="sc-refused-text">{escape(step)} refused, '
            "no call</text>"
        )
    return out


def render() -> str:
    """The full text of ``website/public/img/spend-cap.svg``."""

    data = ledger()
    height = 250
    cap_x = _x(CAP)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 {height}" role="img" '
        'aria-labelledby="sc-title sc-desc" class="sc" width="100%">',
        '  <title id="sc-title">Spend against a $0.07 cap</title>',
        '  <desc id="sc-desc">Generated by scripts/gen_spend_svg.py from the spend rows of an '
        "offline run. While draft is in flight its estimate is reserved and counts against the "
        "cap. At the end three steps are settled at $0.02 each, the failed first call of fetch "
        "was released at $0, and send was refused before its call because $0.06 plus $0.02 "
        "exceeds the cap.</desc>",
        "  <defs>",
        '    <pattern id="sc-hatch" width="8" height="8" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)">',
        '      <rect width="8" height="8" class="sc-hatch-bg" />',
        '      <line x1="0" y1="0" x2="0" y2="8" class="sc-hatch-line" />',
        "    </pattern>",
        "  </defs>",
        "  <style>",
        '    .sc { font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }',
        "    .sc text { fill: var(--color-fd-foreground, #18181b); font-size: 13px; }",
        "    .sc .sc-label { font-weight: 600; }",
        "    .sc .sc-note { fill: var(--color-fd-muted-foreground, #71717a); font-size: 12px; }",
        "    .sc .sc-track { fill: var(--color-fd-card, #f4f4f5); "
        "stroke: var(--color-fd-border, #d4d4d8); }",
        "    .sc .sc-settled { fill: var(--keel-accent, #0f766e); "
        "stroke: var(--color-fd-background, #ffffff); stroke-width: 2; }",
        "    .sc .sc-reserved { fill: url(#sc-hatch); stroke: var(--keel-warn, #d97706); }",
        "    .sc .sc-hatch-bg { fill: var(--keel-warn-bg, #fef3c7); }",
        "    .sc .sc-hatch-line { stroke: var(--keel-warn, #d97706); stroke-width: 3; }",
        "    .sc .sc-refused { fill: none; stroke: var(--keel-danger, #dc2626); "
        "stroke-width: 2; stroke-dasharray: 5 4; }",
        "    .sc .sc-refused-text { fill: var(--keel-danger, #dc2626); font-size: 12px; "
        "font-weight: 600; }",
        "    .sc .sc-released { stroke: var(--color-fd-muted-foreground, #71717a); "
        "stroke-width: 1.5; stroke-dasharray: 2 2; }",
        "    .sc .sc-cap { stroke: var(--keel-danger, #dc2626); stroke-width: 2; }",
        "  </style>",
        # The cap line stops above the refused label, so the two never cross.
        f'  <line x1="{cap_x}" y1="24" x2="{cap_x}" y2="{150 + _BAR_HEIGHT + 4}" class="sc-cap" />',
        f'  <text x="{cap_x}" y="18" text-anchor="middle" class="sc-refused-text">'
        f"${CAP:.2f} cap</text>",
    ]
    body = _bar(50, "draft in flight", data.in_flight, None)
    body += _bar(150, "end of run", data.final, (data.refused_step, data.refused_cost))
    lines += [f"  {line}" for line in body]
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(render(), encoding="utf-8")
    print(OUTPUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
