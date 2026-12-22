"""Draw a trace as a tree beside a waterfall: one row per node, one bar per row.

Bars are inline SVG placed by ``x`` and ``width`` in percent, which the page's policy allows
and which keeps text unstretched. Each bar is drawn twice: once on the real time axis and
once on an axis that squeezes long idle stretches (a person deciding, a crashed worker), so a
five hour approval does not flatten every other bar. A class on the trace picks which shows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from markupsafe import Markup

from keel._money import usd
from keel.serve.ui.layout import render
from keel.serve.ui.parts import _cls, _parse, _stamp, tokens, took

__all__ = ["Axis", "render_trace", "took"]

# Width of a squeezed idle stretch, in percent of the axis.
_GAP = 3.0
# The narrowest bar, in percent, so an instant still shows.
_MIN = 0.35
# Kinds drawn as time with no work.
WAITING = ("approval", "wait")
_ICON = {
    "run": "R",
    "model": "M",
    "tool": "T",
    "approval": "A",
    "wait": "W",
    "try": "·",
    "step": "S",
    "earlier": "!",
}
_KIND_WORD = {
    "run": "run",
    "model": "model",
    "tool": "tool",
    "approval": "approval",
    "wait": "wait",
    "try": "try",
    "earlier": "a failure from before a retry",
}
_TICKS = (
    0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800,
    21600, 43200, 86400, 172800, 604800,
)  # fmt: skip


class Axis:
    """Seconds since the run began, mapped to percent of the waterfall's width."""

    def __init__(self, start: datetime, end: datetime, busy: Sequence[tuple[float, float]]):
        self.start = start
        self.total = max((end - start).total_seconds(), 1e-3)
        self.real = [(0.0, self.total, 0.0, 100.0)]
        self.squeezed = self._squeeze(busy)

    def _squeeze(
        self, busy: Sequence[tuple[float, float]]
    ) -> list[tuple[float, float, float, float]]:
        spans = sorted((max(0.0, a), min(self.total, max(a, b))) for a, b in busy)
        worked = sum(b - a for a, b in spans)
        if not spans or worked <= 0:
            return self.real
        # An idle stretch longer than this is squeezed.
        limit = max(2.0, 0.25 * worked)
        merged: list[list[float]] = []
        for a, b in spans:
            if merged and a - merged[-1][1] <= limit:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        if merged[0][0] > limit:
            merged.insert(0, [0.0, 0.0])
        else:
            merged[0][0] = 0.0
        if self.total - merged[-1][1] > limit:
            merged.append([self.total, self.total])
        else:
            merged[-1][1] = self.total
        gaps = len(merged) - 1
        if gaps == 0:
            return self.real
        kept = sum(b - a for a, b in merged)
        scale = (100.0 - gaps * _GAP) / kept if kept > 0 else 0.0
        out: list[tuple[float, float, float, float]] = []
        x = 0.0
        for index, (a, b) in enumerate(merged):
            out.append((a, b, x, x + (b - a) * scale))
            x += (b - a) * scale
            if index < gaps:
                following = merged[index + 1][0]
                out.append((b, following, x, x + _GAP))
                x += _GAP
        return out

    def seconds(self, moment: datetime | None) -> float | None:
        if moment is None:
            return None
        return min(max((moment - self.start).total_seconds(), 0.0), self.total)

    def x(self, seconds: float, squeezed: bool) -> float:
        for a, b, xa, xb in self.squeezed if squeezed else self.real:
            if a <= seconds <= b:
                if b <= a:
                    return xa
                return xa + (seconds - a) / (b - a) * (xb - xa)
        return 100.0

    def gaps(self) -> list[tuple[float, float, float, float]]:
        """The squeezed stretches: ``(from, to, x, x end)``."""

        segments = self.squeezed
        return [seg for index, seg in enumerate(segments) if index % 2 == 1]


def _short(seconds: float) -> str:
    if seconds == 0:
        return "0"
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:g}s"
    if seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.0f}m" if minutes >= 10 else f"{minutes:.1f}m".replace(".0m", "m")
    if seconds < 86400:
        return f"{seconds / 3600:.1f}h".replace(".0h", "h")
    return f"{seconds / 86400:.1f}d".replace(".0d", "d")


def _ticks(axis: Axis) -> list[float]:
    step = next((s for s in _TICKS if axis.total / s <= 6), _TICKS[-1])
    count = int(axis.total // step)
    return [step * n for n in range(count + 1)]


def render_trace(trace: Mapping[str, Any], *, squeeze: bool | None = None) -> Markup:
    """The tree and the waterfall of ``trace`` (``build_trace``), as HTML.

    ``squeeze`` picks the axis shown first; by default the squeezed one when idle time is
    more than half the run.
    """

    nodes: list[Mapping[str, Any]] = list(trace["nodes"])
    start, end = _parse(trace.get("start")), _parse(trace.get("end"))
    if start is None or end is None or len(nodes) <= 1:
        return render("trace.html", rows=[])
    axis = Axis(start, end, _busy(nodes, start))
    idle = sum(b - a for a, b, _xa, _xb in axis.gaps())
    if squeeze is None:
        squeeze = idle > 0.5 * axis.total
    children = {node["parent"] for node in nodes if node["parent"]}
    closed = _closed(nodes, children)
    hidden = _hidden(nodes, closed)
    markers = [
        (marker.get("kind", ""), seconds, marker.get("label", "") + " · " + _stamp(at))
        for marker in trace.get("markers") or []
        if (seconds := axis.seconds(at := _parse(marker.get("at")))) is not None
    ]
    modes = [_mode(axis, False, markers), _mode(axis, True, markers)]
    rows = []
    for node in nodes:
        kind = str(node["kind"])
        hint = _KIND_WORD.get(kind, kind)
        if kind == "model" and node.get("model") and node["model"] != "scripted":
            hint += " · " + str(node["model"])
        if tokens(node):
            hint += " · " + tokens(node)
        cost = usd(float(node["cost"] or 0.0)) if node["cost"] else "—"
        if node.get("held"):
            cost += " +" + usd(float(node["held"])) + " held"
        spent = took(node["took"], estimated=bool(node["estimated"]))
        rows.append(
            {
                "node": node,
                "folds": node["id"] in children,
                "closed": node["id"] in closed,
                "hidden": node["id"] in hidden,
                "kind": _KIND_WORD.get(kind, kind),
                "icon": _ICON.get(kind, "·"),
                "hint": hint,
                "cost": cost,
                "tip": f"{node['name']} · {spent} · from {_stamp_s(node['start'])}"
                + (" to " + _stamp_s(node["end"]) if node["end"] else ", still open"),
                "label": spent if node["took"] is not None else "",
                "bars": [_bar(node, axis, False), _bar(node, axis, True)],
            }
        )
    measured = (
        "Measured from each step's start."
        if trace.get("measured")
        else "“about”: estimated, as this run was recorded before Keel kept when each try began."
    )
    return render(
        "trace.html",
        rows=rows,
        modes=modes,
        squeeze=squeeze,
        gaps=bool(axis.gaps()),
        idle=idle,
        measured=measured,
    )


def _mode(axis: Axis, squeezed: bool, markers: Sequence[tuple[str, float, str]]) -> dict[str, Any]:
    """The time labels, grid lines, squeezed stretches and markers of one axis."""

    if squeezed:
        points = [(a, xa) for a, _b, xa, _xb in axis.squeezed[::2]]
    else:
        points = [(tick, axis.x(tick, False)) for tick in _ticks(axis)]
    gaps = axis.gaps() if squeezed else []
    return {
        "cls": "m-sq" if squeezed else "m-real",
        "labels": [(x, _short(round(seconds, 1))) for seconds, x in points],
        "grid": [x for _seconds, x in points][1:],
        "gapmarks": [{"x": xa, "width": xb - xa, "idle": b - a} for a, b, xa, xb in gaps],
        "markers": [(kind, axis.x(at, squeezed), title) for kind, at, title in markers],
    }


def _busy(nodes: Sequence[Mapping[str, Any]], start: datetime) -> list[tuple[float, float]]:
    found = []
    for node in nodes:
        if node["depth"] == 0 or node["kind"] in WAITING or node["kind"] == "try":
            continue
        a, b = _parse(node["start"]), _parse(node["end"])
        if a is None:
            continue
        s = (a - start).total_seconds()
        e = (b - start).total_seconds() if b is not None else s
        found.append((s, max(s, e)))
    return found


def _closed(nodes: Sequence[Mapping[str, Any]], children: set[str]) -> set[str]:
    """Steps shown folded: those with tries that all simply finished."""

    found = set()
    for node in nodes:
        if node["id"] not in children or node["depth"] == 0:
            continue
        kids = [item for item in nodes if item["parent"] == node["id"]]
        if all(item["tone"] in ("done", "skipped") for item in kids):
            found.add(node["id"])
    return found


def _hidden(nodes: Sequence[Mapping[str, Any]], closed: set[str]) -> set[str]:
    parent = {node["id"]: node["parent"] for node in nodes}
    found = set()
    for node in nodes:
        up = node["parent"]
        while up:
            if up in closed:
                found.add(node["id"])
                break
            up = parent.get(up)
    return found


def _bar(node: Mapping[str, Any], axis: Axis, squeezed: bool) -> dict[str, Any] | None:
    """Where ``node``'s bar and its label go on one axis, or None for a node not started."""

    a = axis.seconds(_parse(node["start"]))
    b = axis.seconds(_parse(node["end"]))
    if a is None:
        return None
    if b is None:
        b = axis.total if node["open"] else a
    xa, xb = axis.x(a, squeezed), axis.x(b, squeezed)
    width = max(xb - xa, _MIN)
    if xa + width > 100:
        xa = max(0.0, 100 - width)
    kind = str(node["kind"])
    classes = ["wb", "k-" + _cls(kind), "t-" + _cls(str(node["tone"]))]
    if kind in WAITING:
        classes.append("wait")
    if node["estimated"]:
        classes.append("est")
    if node["open"]:
        classes.append("open")
    right = xa + width
    if right < 84:
        place, x = "", right + 0.6
    elif xa > 16:
        place, x = "end", xa - 0.6
    else:
        # No room on either side: inside the bar, at its right end.
        place, x = "in", right - 0.8
    return {"classes": " ".join(classes), "x": xa, "width": width, "place": place, "text_x": x}


def _stamp_s(value: object) -> str:
    moment = _parse(value)
    if moment is None:
        return "—"
    return _stamp(moment).replace(" UTC", "") + f":{moment.second:02d} UTC"
