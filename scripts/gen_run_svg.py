"""Draw the README's animated picture of the email loop's run under Keel's checks.

Run ``python -m scripts.gen_run_svg`` from the repo root after changing the story.
``tests/docs/test_docs.py`` fails when the committed SVG differs from what ``render()`` draws.

The picture tells the same story as ``website/components/run-animation.tsx`` and as
``python -m examples.email_loop``: ana's run, tenant north. Each model turn fits the $0.05
run cap, each tool call passes the allow list, and the paid search reserves $0.01. The send,
to a first contact, waits until sam approves. The process dies right after the mail server
took the email. On restart the turns and tools come from the store, ``reconcile`` asks the
mail server and finds the email, so it is sent once; a plain retry would send it twice. The
record holds 8 steps.

GitHub shows an SVG in an ``<img>`` with its CSS animation running, so the animation is CSS
keyframes inside the file. The plain styles are the finished run, which is what a reader who
prefers reduced motion sees. A ``prefers-color-scheme`` block draws it for dark mode.
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "assets" / "keel-run.svg"

LOOP = 14.0  # seconds
FINAL = 13.0  # the frame shown without motion
FADE = 0.15
WIDTH, HEIGHT = 820, 404

# Each row is one event of the loop: name, label, what it is and touches, and Keel's verdict
# over time as (text, kind, start, end).
END = LOOP
ROWS = (
    (
        "turn1",
        "turn 1",
        "model call",
        (
            ("cap: fits · calling", "run", 0.4, 1.2),
            ("cap ok · stored", "done", 1.2, 7.4),
            ("cap ok · replayed $0", "replay", 7.4, END),
        ),
    ),
    (
        "contact",
        "read_contact",
        "crm · read",
        (
            ("allow list: crm read?", "run", 1.3, 1.9),
            ("allowed · stored", "done", 1.9, 7.5),
            ("allowed · replayed", "replay", 7.5, END),
        ),
    ),
    (
        "threads",
        "past_threads",
        "inbox · read",
        (
            ("allow list: inbox read?", "run", 2.0, 2.6),
            ("allowed · stored", "done", 2.6, 7.6),
            ("allowed · replayed", "replay", 7.6, END),
        ),
    ),
    (
        "news",
        "company_news",
        "search · read · $0.01",
        (
            ("cap: $0.01 reserved", "run", 2.7, 3.3),
            ("charged $0.01 · stored", "done", 3.3, 7.7),
            ("cap ok · $0.01 once", "replay", 7.7, END),
        ),
    ),
    (
        "turn2",
        "turn 2",
        "model call",
        (
            ("cap: fits · calling", "run", 3.4, 4.0),
            ("cap ok · stored", "done", 4.0, 7.8),
            ("cap ok · replayed $0", "replay", 7.8, END),
        ),
    ),
    (
        "send",
        "send",
        "mail · write",
        (
            ("approval: waiting", "wait", 4.1, 5.2),
            ("approved by sam", "done", 5.2, 5.6),
            ("sending", "run", 5.6, 6.1),
            ("crash: sent, not stored", "crash", 6.1, 8.0),
            ("reconcile: sent already?", "run", 8.0, 8.6),
            ("approved by sam · sent once", "replay", 8.6, END),
        ),
    ),
    (
        "turn3",
        "turn 3",
        "model call",
        (
            ("cap: fits · calling", "run", 8.7, 9.3),
            ("cap ok · answered", "replay", 9.3, END),
        ),
    ),
)
BANNERS = (
    ("each turn and tool call passes Keel's checks before it runs", "muted", 0.0, 4.1),
    ("send waits: a first contact needs a person's review", "muted", 4.1, 5.2),
    ("sam approves, and the next start sends", "muted", 5.2, 6.1),
    ("crash: the process dies right after the mail server took the email", "crash", 6.1, 7.3),
    ("started again: finished turns and tools come from the store", "muted", 7.3, 9.3),
    ("done: one email, $0.01 spent, 8 steps on the record", "ok", 9.3, END),
)
SPEND = (("$0.00", 0.0, 3.3), ("$0.01", 3.3, END))
SPEND_BAR = (2.7, 3.3, 0.2)  # grows from, to, and the share of the cap it ends at
WITH_KEEL = (("0", 0.0, 6.1), ("1", 6.1, END))
WITHOUT_KEEL = (("0", 0.0, 6.1), ("1", 6.1, 8.6), ("2", 8.6, END))
RECORD = (
    ("0", 0.0, 1.2),
    ("1", 1.2, 1.9),
    ("2", 1.9, 2.6),
    ("3", 2.6, 3.3),
    ("4", 3.3, 4.0),
    ("5", 4.0, 5.2),
    ("6", 5.2, 8.6),
    ("7", 8.6, 9.3),
    ("8", 9.3, END),
)
DIM = (6.2, 7.3)  # the other rows grey out while no process runs

CSS = """
.bg { fill: #ffffff; stroke: #e5e7eb; }
.row { fill: #f9fafb; stroke: #e5e7eb; }
.t { font: 500 15px ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }
.s { font: 13px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #6b7280; }
.h { font: 600 13px ui-sans-serif, system-ui, sans-serif; fill: #6b7280; letter-spacing: .04em; }
.big { font: 600 40px ui-sans-serif, system-ui, sans-serif; fill: #111827; }
.run, .wait { fill: #0b7d73; } .done { fill: #374151; } .replay, .ok { fill: #15803d; }
.crash { fill: #dc2626; } .muted { fill: #6b7280; } .bad { fill: #dc2626; }
.tint-run, .tint-wait { fill: #ccfbf1; } .tint-replay { fill: #dcfce7; }
.tint-crash { fill: #fee2e2; }
.track { fill: #e5e7eb; } .bar { fill: #0b7d73; }
.dim { fill: #ffffff; }
@media (prefers-color-scheme: dark) {
  .bg { fill: #0d1117; stroke: #30363d; }
  .row { fill: #161b22; stroke: #30363d; }
  .t, .big { fill: #e6edf3; } .s, .h, .muted { fill: #8b949e; }
  .run, .wait { fill: #2dd4bf; } .done { fill: #c9d1d9; } .replay, .ok { fill: #4ade80; }
  .crash, .bad { fill: #f87171; }
  .tint-run, .tint-wait { fill: #0f3b37; } .tint-replay { fill: #12351f; }
  .tint-crash { fill: #3d1618; }
  .track { fill: #30363d; } .bar { fill: #2dd4bf; }
  .dim { fill: #0d1117; }
}
.a { animation-duration: %(loop)ss; animation-iteration-count: infinite;
  animation-timing-function: linear; }
.grow { transform-box: fill-box; transform-origin: left center; }
@media (prefers-reduced-motion: reduce) { .a { animation: none !important; } }
"""


def pct(seconds: float) -> str:
    return f"{max(0.0, min(100.0, seconds / LOOP * 100)):.2f}%"


def visible_at(t: float, start: float, end: float) -> bool:
    return start <= t < end or (end >= LOOP and t >= start)


def opacity_frames(start: float, end: float, top: float = 1.0) -> list[tuple[float, float]]:
    """Opacity points for an element shown from ``start`` to ``end`` in each loop."""

    points = [(0.0, top if start <= 0 else 0.0)]
    if start > 0:
        points += [(start - FADE, 0.0), (start, top)]
    if end < LOOP:
        points += [(end, top), (end + FADE, 0.0)]
    points.append((LOOP, top if end >= LOOP else 0.0))
    return points


class Drawing:
    def __init__(self) -> None:
        self.keyframes: list[str] = []
        self.body: list[str] = []

    def animate(self, name: str, prop: str, points: list[tuple[float, str]]) -> str:
        steps = " ".join(f"{pct(t)} {{ {prop}: {value}; }}" for t, value in points)
        self.keyframes.append(f"@keyframes {name} {{ {steps} }}")
        return f'style="animation-name: {name}"'

    def shown(self, name: str, start: float, end: float, top: float = 1.0) -> str:
        """Attributes for an element visible from ``start`` to ``end``; plain style is FINAL."""

        frames = [(t, f"{v:g}") for t, v in opacity_frames(start, end, top)]
        base = top if visible_at(FINAL, start, end) else 0
        steps = " ".join(f"{pct(t)} {{ opacity: {value}; }}" for t, value in frames)
        self.keyframes.append(f"@keyframes {name} {{ {steps} }}")
        return f'opacity="{base:g}" style="animation-name: {name}"'

    def text(self, x: float, y: float, cls: str, words: str, anchor: str = "start", extra=""):
        self.body.append(
            f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}" {extra}>'
            f"{escape(words)}</text>"
        )


ALT = (
    "The email agent's tool loop under Keel, for ana in tenant north. Each model turn fits "
    "the $0.05 run cap, each tool call passes the allow list, and the paid search reserves "
    "$0.01. The send waits until sam approves. The process dies right after the email went "
    "out; on restart the turns come from the store, reconcile finds the email and it is sent "
    "once, where a plain retry would send it twice. The record holds 8 steps and $0.01 spent."
)


def render() -> str:
    d = Drawing()
    d.body.append(
        f'<rect class="bg" x="0.5" y="0.5" width="{WIDTH - 1}" height="{HEIGHT - 1}" rx="14"/>'
    )
    d.text(24, 34, "h", "ONE RUN OF THE EMAIL LOOP, THROUGH KEEL")
    d.text(560, 34, "s", "email-ana · tenant north", anchor="end")

    top, step, height = 52, 42, 34
    send_row = next(index for index, row in enumerate(ROWS) if row[0] == "send")
    for index, (name, label, touches, states) in enumerate(ROWS):
        y = top + index * step
        d.body.append(f'<rect class="row" x="24" y="{y}" width="536" height="{height}" rx="8"/>')
        for n, (_words, kind, start, end) in enumerate(states):
            if kind == "done":
                continue
            attrs = d.shown(f"{name}T{n}", start, end)
            d.body.append(
                f'<rect class="tint-{kind} a" x="24" y="{y}" width="536" height="{height}" '
                f'rx="8" {attrs}/>'
            )
        d.text(40, y + 22, "t", label)
        d.text(166, y + 22, "s", touches)
        for n, (words, kind, start, end) in enumerate(states):
            attrs = d.shown(f"{name}S{n}", start, end)
            d.body.append(
                f'<text x="548" y="{y + 22}" class="s {kind} a" text-anchor="end" {attrs}>'
                f"{escape(words)}</text>"
            )
    # While no process runs, every row but the send greys out.
    for n, (first, last) in enumerate(((0, send_row - 1), (send_row + 1, len(ROWS) - 1))):
        if last < first:
            continue
        y = top + first * step
        tall = (last - first) * step + height
        attrs = d.shown(f"dim{n}", DIM[0], DIM[1], top=0.6)
        d.body.append(f'<rect class="dim a" x="24" y="{y}" width="536" height="{tall}" {attrs}/>')

    # The right column: spend against the cap, emails sent, and steps on the record.
    left = 592
    d.text(left, 66, "h", "SPEND")
    for n, (words, start, end) in enumerate(SPEND):
        attrs = d.shown(f"spend{n}", start, end)
        d.body.append(f'<text x="{left}" y="106" class="big a" {attrs}>{escape(words)}</text>')
    d.body.append(f'<rect class="track" x="{left}" y="118" width="200" height="8" rx="4"/>')
    grow_from, grow_to, share = SPEND_BAR
    grow = [
        (0.0, "scaleX(0)"),
        (grow_from, "scaleX(0)"),
        (grow_to, "scaleX(1)"),
        (LOOP, "scaleX(1)"),
    ]
    attrs = d.animate("bar", "transform", grow)
    d.body.append(
        f'<rect class="bar grow a" x="{left}" y="118" width="{200 * share:.1f}" height="8" '
        f'rx="4" {attrs}/>'
    )
    d.text(left, 146, "s", "of a $0.05 run cap")

    d.text(left, 182, "h", "EMAILS SENT")
    d.text(left, 204, "s", "with Keel")
    d.text(left + 110, 204, "s", "plain retry")
    for n, (words, start, end) in enumerate(WITH_KEEL):
        attrs = d.shown(f"keel{n}", start, end)
        d.body.append(f'<text x="{left}" y="248" class="big a" {attrs}>{escape(words)}</text>')
    for n, (words, start, end) in enumerate(WITHOUT_KEEL):
        cls = "big bad" if words == "2" else "big"
        attrs = d.shown(f"plain{n}", start, end)
        d.body.append(
            f'<text x="{left + 110}" y="248" class="{cls} a" {attrs}>{escape(words)}</text>'
        )

    d.text(left, 290, "h", "ON THE RECORD")
    for n, (words, start, end) in enumerate(RECORD):
        attrs = d.shown(f"record{n}", start, end)
        d.body.append(f'<text x="{left}" y="334" class="big a" {attrs}>{escape(words)}</text>')
    d.text(left + 40, 334, "s", "steps stored")

    for n, (words, kind, start, end) in enumerate(BANNERS):
        attrs = d.shown(f"banner{n}", start, end)
        d.body.append(
            f'<text x="24" y="{HEIGHT - 26}" class="t {kind} a" {attrs}>{escape(words)}</text>'
        )

    css = CSS % {"loop": f"{LOOP:g}"}
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" aria-label="{escape(ALT)}">\n'
        f"<style>{css}{chr(10).join(d.keyframes)}\n</style>\n" + "\n".join(d.body) + "\n</svg>\n"
    )


def main() -> int:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(render(), encoding="utf-8")
    print(OUTPUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
