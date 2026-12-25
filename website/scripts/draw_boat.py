"""Draws the boat of the home page from a hull model and writes components/boat-paths.ts.

Run from website/: uv run --no-project --with shapely --with numpy python scripts/draw_boat.py

The hull is a small table of offsets, as a shipbuilder writes one: for ten stations, the
half-breadth of the deck, the height of the sheer and the depth of the rabbet. The script
heels it, turns it, projects it level with the sea and keeps the lines a viewer to windward
sees. Only paths come out: colours, words and links are in components/boat.tsx.
"""

import math
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import linemerge, unary_union

OUT = Path(__file__).resolve().parent.parent / "components" / "boat-paths.ts"

# Table of offsets. s runs from the transom (0) to the stem (1); lengths are in metres.
LOA = 10.0
DECK = [
    (0, 0.98),
    (0.12, 1.3),
    (0.3, 1.58),
    (0.48, 1.66),
    (0.66, 1.46),
    (0.82, 1.0),
    (0.93, 0.45),
    (1, 0.03),
]
SHEER = [(0, 1.32), (0.2, 1.08), (0.42, 1.0), (0.62, 1.12), (0.82, 1.45), (1, 2.0)]
RABBET = [
    (0, 0.12),
    (0.1, -0.22),
    (0.25, -0.68),
    (0.45, -0.95),
    (0.65, -0.92),
    (0.8, -0.68),
    (0.9, -0.28),
    (0.96, 0.45),
    (1, 2.0),
]
FULL = [(0, 1.9), (0.25, 2.5), (0.48, 2.7), (0.7, 2.0), (0.88, 1.35), (1, 1.05)]
BOOT = 0.1  # the painted line, a hand above the load waterline


def spline(table):
    """A monotone cubic through the offsets, the way a batten bends through its weights."""
    xs = np.array([p[0] for p in table], float)
    ys = np.array([p[1] for p in table], float)
    h = np.diff(xs)
    d = np.diff(ys) / h
    m = np.zeros(len(xs))
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(xs) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

    def at(x):
        i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(h) - 1))
        t = (x - xs[i]) / h[i]
        return (
            (2 * t**3 - 3 * t**2 + 1) * ys[i]
            + (t**3 - 2 * t**2 + t) * h[i] * m[i]
            + (-2 * t**3 + 3 * t**2) * ys[i + 1]
            + (t**3 - t**2) * h[i] * m[i + 1]
        )

    return at


deck, sheer, rabbet, full = spline(DECK), spline(SHEER), spline(RABBET), spline(FULL)


def shell(s, t, side=-1):
    """A point of the planking: t is 0 at the rabbet and 1 at the sheer."""
    n = full(s)
    y = deck(s) * (1 - (1 - t) ** n) ** (1 / (1 + (n - 1) * 0.42))
    return np.array([(s - 0.5) * LOA, side * y, rabbet(s) + (sheer(s) - rabbet(s)) * t])


def t_at(s, z):
    return (z - rabbet(s)) / (sheer(s) - rabbet(s))


class View:
    """Heel to leeward, turn the bow right and a little nearer, look level with the sea."""

    def __init__(self, heel, yaw, scale, ox, oy, sink):
        self.h, self.w = math.radians(heel), math.radians(yaw)
        self.k, self.ox, self.oy, self.sink = scale, ox, oy, sink

    def __call__(self, p):
        x, y, z = p
        far = y * math.cos(self.h) + z * math.sin(self.h)
        up = z * math.cos(self.h) - y * math.sin(self.h) - self.sink
        return (
            self.ox + self.k * (x * math.cos(self.w) + far * math.sin(self.w)),
            self.oy - self.k * up,
        )

    def line(self, pts):
        return [self(p) for p in pts]


def bezier(pts, closed, tol):
    """Few points, smooth between them, and a corner where the line really turns."""
    line = LineString(pts).simplify(tol)
    c = list(line.coords)
    if closed:
        c = c[:-1]
        if len(c) < 3:
            return ""
    n = len(c)
    if n < 2:
        return ""
    get = (lambda i: c[i % n]) if closed else (lambda i: c[max(0, min(n - 1, i))])

    def corner(i):
        if not closed and i in (0, n - 1):
            return True
        a, b, d = get(i - 1), get(i), get(i + 1)
        u, v = (b[0] - a[0], b[1] - a[1]), (d[0] - b[0], d[1] - b[1])
        lu, lv = math.hypot(*u), math.hypot(*v)
        return lu == 0 or lv == 0 or (u[0] * v[0] + u[1] * v[1]) / (lu * lv) < 0.86

    def tangent(i):
        a, d = get(i - 1), get(i + 1)
        length = math.hypot(d[0] - a[0], d[1] - a[1]) or 1
        return (d[0] - a[0]) / length, (d[1] - a[1]) / length

    def f(v):
        s = f"{v:.1f}".rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s

    def join(nums):
        out = ""
        for v in nums:
            s = f(v)
            out += s if not out or s.startswith("-") else " " + s
        return out

    px, py = round(c[0][0], 1), round(c[0][1], 1)
    d = f"M{join((px, py))}"
    for i in range(n if closed else n - 1):
        a, b = get(i), get(i + 1)
        span = math.hypot(b[0] - a[0], b[1] - a[1]) / 3
        ca, cb = corner(i), corner((i + 1) % n if closed else i + 1)
        bx, by = round(b[0], 1), round(b[1], 1)
        if ca and cb:
            d += f"l{join((bx - px, by - py))}"
        else:
            ta = (
                tangent(i)
                if not ca
                else ((b[0] - a[0]) / (3 * span or 1), (b[1] - a[1]) / (3 * span or 1))
            )
            tb = (
                tangent(i + 1)
                if not cb
                else ((b[0] - a[0]) / (3 * span or 1), (b[1] - a[1]) / (3 * span or 1))
            )
            nums = (
                a[0] + ta[0] * span - px,
                a[1] + ta[1] * span - py,
                b[0] - tb[0] * span - px,
                b[1] - tb[1] * span - py,
                bx - px,
                by - py,
            )
            d += f"c{join(nums)}"
        px, py = bx, by
    return d + ("z" if closed else "")


def path(geom, tol=0.35, least=3):
    """The path data of any shape: areas are closed, lines are open."""
    if geom.is_empty:
        return ""
    if isinstance(geom, Polygon):
        rings = [geom.exterior, *geom.interiors]
        return "".join(bezier(list(r.coords), True, tol) for r in rings if Polygon(r).area > least)
    if isinstance(geom, LineString):
        return bezier(list(geom.coords), False, tol) if geom.length > least else ""
    if isinstance(geom, MultiLineString):
        merged = linemerge(geom)
        parts = merged.geoms if isinstance(merged, MultiLineString) else [merged]
        return "".join(path(g, tol, least) for g in parts)
    return "".join(path(g, tol, least) for g in geom.geoms)


def quads(view, s_range, t_range, side):
    """The planking as small tiles, only those that face the viewer."""
    for i in range(len(s_range) - 1):
        for j in range(len(t_range) - 1):
            a, b = s_range[i], s_range[i + 1]
            c, d = t_range[j], t_range[j + 1]
            p = [shell(a, c, side), shell(b, c, side), shell(b, d, side), shell(a, d, side)]
            n = np.cross(p[2] - p[0], p[3] - p[1])
            length = np.linalg.norm(n)
            if length < 1e-9:
                continue
            n = n / length * (1 if side < 0 else -1)
            if n[1] * side < 0:
                n = -n
            far = n[1] * math.cos(view.h) + n[2] * math.sin(view.h)
            depth = -n[0] * math.sin(view.w) + far * math.cos(view.w)
            q = Polygon(view.line(p))
            if depth < 0 and q.is_valid and q.area > 0:
                yield q.buffer(0.15, join_style=2)


def _up(view, s, t):
    """How much the planking at this point looks at the sky: 1 is a deck, -1 a flat bottom."""
    e = 1e-3
    n = np.cross(shell(s + e, t) - shell(s - e, t), shell(s, t + e) - shell(s, t - e))
    n = n / (np.linalg.norm(n) or 1)
    n = n if n[1] < 0 else -n
    return n[2] * math.cos(view.h) - n[1] * math.sin(view.h)


def solid(view, outline, half):
    """The near face and the edges of a flat part that lies in the middle plane."""
    near = Polygon(view.line([(x, -half(z), z) for x, z in outline]))
    edges = []
    for (x1, z1), (x2, z2) in zip(outline, outline[1:] + outline[:1], strict=False):
        e = Polygon(
            view.line(
                [(x1, -half(z1), z1), (x2, -half(z2), z2), (x2, half(z2), z2), (x1, half(z1), z1)]
            )
        )
        if e.is_valid and e.area > 0.5:
            edges.append(e)
    return near, unary_union(edges).difference(near.buffer(0.2)) if edges else Polygon()


def draw(view, station_count=11):
    out = {}
    S = np.linspace(0, 1, 91)
    T = np.linspace(0, 1, 41) ** 1.5

    near = list(quads(view, S, T, -1))
    beyond = list(quads(view, S, T, 1))
    hull = unary_union(near + beyond).buffer(0.4).buffer(-0.5)

    # Red lead below the painted line, topsides above it.
    def paint(side):
        line = []
        for s in np.linspace(0, 1, 91):
            t = t_at(s, BOOT)
            if 0 <= t <= 1:
                line.append(view(shell(s, t, side)))
        return line

    boot = paint(-1)
    low = Polygon(
        [*boot, (4000, boot[-1][1]), (4000, 4000), (-4000, 4000), (-4000, boot[0][1])]
    ).buffer(0)
    out["topsides"] = hull.difference(low)
    out["bottom"] = hull.intersection(low)

    # Flat tones: where the planking turns from the sky.
    turn = []
    for s in np.linspace(0.02, 0.975, 70):
        ts = np.linspace(0.004, 0.99, 160)
        ups = [_up(view, s, t) + 0.6 for t in ts]
        at = 0.0
        for t0, t1, u0, u1 in zip(ts, ts[1:], ups, ups[1:], strict=False):
            if u0 < 0 <= u1:
                at = t0 + (t1 - t0) * u0 / (u0 - u1)
                break
        turn.append((s, at))
    keel_line = [shell(s, 0) for s in np.linspace(0, 1, 91)]
    near_side = Polygon(
        view.line([shell(s, 1) for s in np.linspace(0, 1, 91)] + keel_line[::-1])
    ).buffer(0)
    under = Polygon(
        view.line([shell(s, t) for s, t in turn] + [shell(s, 0) for s, _ in turn[::-1]])
    ).buffer(0)
    out["bottomShade"] = (
        unary_union([under, hull.difference(near_side.buffer(0.3))])
        .buffer(1)
        .buffer(-1)
        .intersection(out["bottom"])
    )

    # The keel: five castings, hooked into one another, on the middle line.
    aft, fore = -3.75, 3.1

    def root(x):
        return rabbet(x / LOA + 0.5) + 0.02

    def foot(x):
        return -2.98 + (x - aft) * 0.035

    def half(z):
        return float(np.interp(z, [-3.0, -2.2, -1.2, 0], [0.4, 0.34, 0.17, 0.13]))

    cuts = np.linspace(aft, fore, 6)
    hook = 0.16

    def seam(i, x):
        """The hooked scarf between two castings, from the root down."""
        if i == 0:
            return [(x + 0.1, root(x + 0.1)), (x, foot(x))]
        if i == 5:
            xs = [
                (x + 0.55, root(x + 0.55)),
                (x + 0.2, -1.5),
                (x - 0.12, -2.2),
                (x - 0.42, -2.62),
                (x - 0.85, foot(x - 0.85)),
            ]
            return list(LineString(xs).coords)
        mid = (root(x) + foot(x)) / 2 - 0.12
        return [
            (x + hook, root(x + hook)),
            (x + hook, mid),
            (x - hook, mid - 0.1),
            (x - hook, foot(x - hook)),
        ]

    _castings, faces, feet = [], [], []
    for i in range(5):
        a, b = seam(i, cuts[i]), seam(i + 1, cuts[i + 1])
        x0, x1 = a[0][0], b[0][0]
        top = [(x, root(x)) for x in np.linspace(x0, x1, 9)][1:-1]
        outline = [*a[::-1], *top, *b]
        face, edge = solid(view, outline, half)
        faces.append(face)
        # The underside is one strip under each casting.
        fx0, fx1 = a[-1][0], b[-1][0]
        under = Polygon(
            view.line(
                [
                    (fx0, -half(foot(fx0)), foot(fx0)),
                    (fx1, -half(foot(fx1)), foot(fx1)),
                    (fx1, half(foot(fx1)), foot(fx1)),
                    (fx0, half(foot(fx0)), foot(fx0)),
                ]
            )
        )
        feet.append(under.difference(face))
    keel = unary_union(faces + feet)
    out["faces"] = faces
    out["feet"] = feet
    # Its leading edge, seen from the bow.
    a = seam(5, cuts[5])
    lead = [
        Polygon(
            view.line(
                [(x1, -half(z1), z1), (x2, -half(z2), z2), (x2, half(z2), z2), (x1, half(z1), z1)]
            )
        )
        for (x1, z1), (x2, z2) in zip(a, a[1:], strict=False)
    ]
    out["keelEnd"] = unary_union([q.buffer(0.2) for q in lead if q.is_valid]).difference(
        unary_union(faces)
    )

    out["centres"] = []
    for i in range(5):
        c = (cuts[i] + cuts[i + 1]) / 2 - (0.12 if i == 4 else 0)
        z = foot(c) + 0.42
        out["centres"].append(view((c, -half(z), z)))
    out["soles"] = [
        view(((cuts[i] + cuts[i + 1]) / 2 - (0.4 if i == 4 else 0.16), half(-2.9), foot(cuts[i])))
        for i in range(5)
    ]
    bolts = []
    for i in range(5):
        for f in (0.32, 0.68):
            x = cuts[i] + (cuts[i + 1] - cuts[i]) * f
            z = root(x) - 0.2
            bolts.append(Point(view((x, -half(z), z))).buffer(view.k * 0.035))
    out["bolts"] = bolts

    # The rudder hangs behind the keel and on the transom.
    low_blade = [
        (-3.86, rabbet(0.114) + 0.1),
        (-3.8, -2.92),
        (-4.72, -2.86),
        (-4.98, -2.2),
        (-5.06, -1.1),
        (-5.17, 0.1),
        (-4.93, 0.1),
        (-4.5, rabbet(0.05) + 0.1),
    ]
    stock = [(-4.93, 0.1), (-5.17, 0.1), (-5.32, 1.62), (-5.08, 1.62)]
    for name, blade in (("rudder", low_blade), ("stock", stock)):
        out[name], edge = solid(view, blade, lambda z: 0.07)
        out[name + "Edge"] = edge.difference(out[name])

    # Lines of the drawing: stations, waterlines and the runs of the planks.
    def seen(pts_fn, params, side=-1):
        pts = LineString(view.line([pts_fn(p) for p in params]))
        return pts

    clip = hull.buffer(-0.6).difference(keel.buffer(0.6))
    facing = unary_union(near).buffer(0.3)
    stations = [
        seen(lambda t, s=s: shell(s, t), np.linspace(0, 1, 40) ** 1.6)
        for s in np.linspace(0.08, 0.95, station_count)
    ]
    st = MultiLineString(stations)
    out["stationsLow"] = st.intersection(clip).intersection(facing).intersection(low)
    if view.h == 0:
        out["stationsHigh"] = st.intersection(clip).intersection(facing).difference(low)
    wls = []
    for z in (-0.2, -0.45, -0.7):
        ss = [s for s in np.linspace(0, 1, 120) if 0.001 < t_at(s, z) < 1]
        wls.append(LineString(view.line([shell(s, t_at(s, z)) for s in ss])))
    out["waterlines"] = MultiLineString(wls).intersection(clip).intersection(facing)
    planks = [
        LineString(
            view.line(
                [
                    shell(s, t_at(s, BOOT) + (1 - t_at(s, BOOT)) * f)
                    for s in np.linspace(0, 0.955, 80)
                ]
            )
        )
        for f in (0.36, 0.68)
    ]
    out["planks"] = MultiLineString(planks).intersection(hull)
    out["boot"] = LineString(boot)

    # Rig: a gaff mainsail and a jib, sheeted to leeward, hollow to windward.
    MX, MZ = 1.25, 6.35

    def mast(z):
        return np.array([MX - 0.035 * z, 0, z])

    def spar(p, q, r0, r1):
        return _spar(view, p, q, r0, r1)

    out["mast"] = spar(mast(0.6), mast(MZ), 0.1, 0.06)

    def swing(p, length, up, out_deg):
        """The end of a spar that starts at p, points aft and is let out to leeward."""
        a = math.radians(out_deg)
        flat = length * math.cos(math.radians(up))
        return np.array(
            [
                p[0] - flat * math.cos(a),
                p[1] + flat * math.sin(a),
                p[2] + length * math.sin(math.radians(up)),
            ]
        )

    tack, throat = mast(2.35), mast(5.0)
    clew, peak = swing(tack, 5.7, 3, 20), swing(throat, 4.1, 36, 27)
    out["boom"] = spar(tack + [0.12, 0, -0.1], clew + [-0.25, 0.05, -0.1], 0.07, 0.06)
    out["gaff"] = spar(throat + [0.12, 0, 0.06], peak + [-0.15, 0.03, 0.12], 0.07, 0.05)

    def cloth(a, b, c, d, belly):
        """A sail between its foot a-b and its head d-c."""

        def at(u, v):
            p = (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v
            chord = np.linalg.norm((b - a) * (1 - v) + (c - d) * v)
            push = (
                belly
                * chord
                * math.sin(math.pi * u**0.8)
                * (0.35 + 0.65 * math.sin(math.pi * min(1, 0.12 + v * 0.85)))
            )
            return p + np.array([0.0, push, 0])

        return at

    U = np.linspace(0, 1, 25)

    def sail(at, seams, shade):
        edge = (
            [at(u, 0) for u in U]
            + [at(1, v) for v in U]
            + [at(u, 1) for u in U[::-1]]
            + [at(0, v) for v in U[::-1]]
        )
        area = Polygon(view.line(edge)).buffer(0)
        lines = MultiLineString([LineString(view.line([at(u, v) for u in U])) for v in seams])
        tone = Polygon(
            view.line([at(shade(v), v) for v in U] + [at(0, v) for v in U[::-1]])
        ).buffer(0)
        return area, lines, tone

    main = cloth(tack, clew, peak, throat, 0.13)
    out["main"], out["mainSeams"], out["mainShade"] = sail(
        main, (0.2, 0.4, 0.6, 0.8), lambda v: 0.2 + 0.1 * math.sin(v * 3)
    )
    reefs = [
        LineString(view.line([main(u, 0.2), main(u, 0.2) - np.array([0, 0.02, 0.28])]))
        for u in np.linspace(0.08, 0.94, 11)
    ]
    out["reefs"] = MultiLineString(reefs)

    np.array([4.98, 0, 1.95])
    sprit = np.array([7.1, 0, 2.5])
    out["sprit"] = spar(np.array([4.2, 0, 1.75]), sprit, 0.09, 0.05)
    hoist = mast(5.85)
    j_tack = sprit + [-0.15, 0, 0.08]
    j_clew = np.array([1.75, 1.0, 2.0])
    j_head = hoist + [0.25, 0.05, -0.15]
    jib = cloth(j_tack, j_clew, j_head + [-0.06, 0.02, 0], j_head, 0.12)
    out["jib"], out["jibSeams"], out["jibShade"] = sail(
        jib, (0.18, 0.38, 0.58, 0.78), lambda v: 0.26
    )
    out["mainSeams"] = out["mainSeams"].intersection(out["main"])

    def rail_at(s, side=-1):
        return shell(s, 1, side)

    rope = [
        [mast(5.9), rail_at(0.56)],
        [mast(5.9), rail_at(0.5)],
        [hoist, sprit],
        [mast(6.2), throat * 0.45 + peak * 0.55 + np.array([0, 0, 0.1])],
        [sprit, shell(0.985, 0.35)],
    ]
    out["rigging"] = MultiLineString([LineString(view.line(r)) for r in rope])

    # A long pennant, straight out to leeward.
    top = mast(MZ + 0.1)
    flag = []
    for u in np.linspace(0, 1, 16):
        flag.append((u, 0.17 * (1 - u) + 0.02, 0.09 * math.sin(u * 7) * u))
    up_edge = [top + np.array([0.9 * u, 2.1 * u, w + h - 0.1]) for u, h, w in flag]
    lo_edge = [top + np.array([0.9 * u, 2.1 * u, w - h - 0.1]) for u, h, w in flag]
    out["pennant"] = Polygon(view.line(up_edge + lo_edge[::-1])).buffer(0)

    # Cargo on deck: two crates and a mail bag's worth of boxes, lashed before the mast.
    crates = []
    for x0, x1, y0, y1, z1 in (
        (-3.7, -2.3, -0.7, 0.2, 2.2),
        (-2.05, -0.95, -0.75, 0.2, 2.0),
        (-0.7, 0.5, -0.75, 0.2, 2.2),
    ):
        z0 = 0.7
        face = Polygon(view.line([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]))
        end = Polygon(view.line([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)]))
        slats = [LineString(view.line([(x0, y0, z), (x1, y0, z)])) for z in (z1 - 0.52,)]
        o, ex, ez = view((x0, y0, z1)), view((x1, y0, z1)), view((x0, y0, z0))
        w, h = x1 - x0, z1 - z0
        m = [
            (ex[0] - o[0]) / w,
            (ex[1] - o[1]) / w,
            (ez[0] - o[0]) / h,
            (ez[1] - o[1]) / h,
            o[0],
            o[1],
        ]
        crates.append(
            {
                "face": face,
                "end": end.difference(face.buffer(0.1)),
                "slats": MultiLineString(slats),
                "matrix": m,
            }
        )
    out["crates"] = crates

    return out, hull, keel


def lines_plan(scale, ox, oy, down):
    """The same hull at rest, as a builder draws it: the side view, and the half plan under it."""
    art, *_ = draw(View(heel=0, yaw=0, scale=scale, ox=ox, oy=oy, sink=0), 9)
    keep = (
        "topsides",
        "bottom",
        "stationsLow",
        "stationsHigh",
        "waterlines",
        "planks",
        "faces",
        "centres",
        "rudder",
        "stock",
    )
    plan = {k: art[k] for k in keep}
    half = []
    for z in (-0.6, -0.3, 0.1, 0.5):
        ss = [s for s in np.linspace(0, 0.999, 160) if 0.001 < t_at(s, z) < 1]
        half.append(
            LineString(
                [
                    (ox + (s - 0.5) * LOA * scale, down + shell(s, t_at(s, z), 1)[1] * scale)
                    for s in ss
                ]
            )
        )
    half.append(
        LineString(
            [(ox + (s - 0.5) * LOA * scale, down + deck(s) * scale) for s in np.linspace(0, 1, 80)]
        )
    )
    end = ox - LOA / 2 * scale
    half.append(LineString([(end, down), (end, down + deck(0) * scale)]))
    plan["half"] = MultiLineString(half)
    return plan


def midship(scale, ox, oy):
    """The widest section, for the small boat that leans with the run."""
    s, ts = 0.48, np.linspace(0, 1, 40) ** 1.6
    side = [shell(s, t, 1) for t in ts]

    def at(y, z):
        return (ox + y * scale, oy - z * scale)

    ring = [at(-p[1], p[2]) for p in side[::-1]] + [at(p[1], p[2]) for p in side]
    body, cut = Polygon(ring), box(-999, -999, 999, oy)
    keel = [(-0.24, -0.7), (-0.28, -1.4), (-0.42, -2.45), (0.42, -2.45), (0.28, -1.4), (0.24, -0.7)]
    lead = unary_union([body.difference(cut), Polygon([at(y, z) for y, z in keel])])
    return {"top": body.intersection(cut), "low": lead}


def _spar(view, p, q, r0, r1):
    a, b = view(np.asarray(p, float)), view(np.asarray(q, float))
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy)
    u = (-dy / n * view.k, dx / n * view.k)
    return Polygon(
        [
            (a[0] + u[0] * r0, a[1] + u[1] * r0),
            (b[0] + u[0] * r1, b[1] + u[1] * r1),
            (b[0] - u[0] * r1, b[1] - u[1] * r1),
            (a[0] - u[0] * r0, a[1] - u[1] * r0),
        ]
    )


def emit(name, art, tol):
    def value(v):
        if isinstance(v, list):
            return "[" + ", ".join(value(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{k}: {value(x)}" for k, x in v.items()) + " }"
        if isinstance(v, tuple):
            return f"[{v[0]:.0f}, {v[1]:.0f}]"
        if isinstance(v, (int, float)):
            return f"{v:.3f}" if abs(v) < 200 else f"{v:.1f}"
        return "'" + path(v, tol) + "'"

    rows = "".join(f"  {k}: {value(v)},\n" for k, v in art.items())
    return f"export const {name} = {{\n{rows}}};\n"


if __name__ == "__main__":
    wide, hull, keel = draw(View(heel=23, yaw=33, scale=73.5, ox=856, oy=440, sink=0.42))
    tall, *_ = draw(View(heel=23, yaw=42, scale=36, ox=170, oy=248, sink=0.42), 9)
    for part in ("hull", "keel"):
        print(part, [round(v) for v in locals()[part].bounds])
    for name, art in (("wide", wide), ("tall", tall)):
        print(
            name,
            "boom ends",
            round(art["boom"].bounds[2]),
            "sprit ends",
            round(art["sprit"].bounds[2]),
            "rudder",
            [round(v) for v in art["rudder"].bounds],
            "peak",
            round(art["gaff"].bounds[1]),
        )
    print(
        "main",
        [round(v) for v in wide["main"].bounds],
        "pennant",
        [round(v) for v in wide["pennant"].bounds],
        "centres",
        wide["centres"],
    )
    OUT.write_text(
        "// Written by scripts/draw_boat.py: change the model there, not the numbers here.\n\n"
        + emit("wide", wide, 0.3)
        + "\n"
        + emit("tall", tall, 0.2)
        + "\n"
        + emit("plan", lines_plan(64, 350, 140, 380), 0.3)
        + "\n"
        + emit("midship", midship(38, 130, 100), 0.2),
        encoding="utf-8",
    )
    print(OUT.stat().st_size)
