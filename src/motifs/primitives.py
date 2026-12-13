"""Reusable Chinese painting stroke primitives (stateless, explicit RNG).

Includes the reconstructed core primitives (`sun_disk`, `sun_glow`, `bamboo_stalk`,
`bamboo_leaf`, `bamboo_wind_branch`, `swallow_motif`) plus side-brush `cun_stroke`
for rock/bark texture.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from ink_engine.brush import (
    BrushStroke,
    cubic,
    make_stroke,
    polar,
    prof_bone,
    prof_cun,
    prof_leaf,
    prof_line,
    quad,
)


def jit(rng: np.random.Generator, amp: float = 1.0) -> float:
    """Centered uniform jitter in `[-amp, amp]`."""
    return float(rng.uniform(-amp, amp))


def line(
    pts: Sequence[tuple[float, float]],
    p0: float,
    p1: float,
    paint: str = "sepia",
    tone: str = "dense",
    tail: float = 0.0,
    **kw,
) -> BrushStroke:
    return make_stroke(pts, prof_line(p0, p1, tail), paint, tone=tone, **kw)


def dab(
    c: tuple[float, float],
    ang: float,
    length: float,
    press: float,
    paint: str,
    tone: str = "dense",
    water: float = 0.0,
    at: float = 0.4,
    **kw,
) -> BrushStroke:
    if "soft" in kw and water == 0.0:
        water = kw.pop("soft")
    else:
        kw.pop("soft", None)
    a = polar(c, ang, -length * 0.5)
    b = polar(c, ang, length * 0.5)
    return make_stroke([a, b], prof_leaf(press, at, 0.15, 0.9), paint, tone=tone, water=water, **kw)


def dot(
    c: tuple[float, float],
    press: float,
    paint: str = "sepia",
    tone: str = "dense",
    **kw,
) -> BrushStroke:
    return make_stroke([c, (c[0] + 0.15, c[1] + 0.15)], lambda _t: press, paint, tone=tone, **kw)


def ellipse_pts(
    c: tuple[float, float],
    rx: float,
    ry: float,
    a0: float = 0.0,
    a1: float = 360.0,
    rot: float = 0.0,
    n: int | None = None,
) -> list[tuple[float, float]]:
    n = n or max(8, int(abs(a1 - a0) / 6.0))
    out: list[tuple[float, float]] = []
    cr, sr = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    for a in np.linspace(a0, a1, n):
        x, y = rx * math.cos(math.radians(a)), ry * math.sin(math.radians(a))
        out.append((c[0] + x * cr - y * sr, c[1] + x * sr + y * cr))
    return out


def inset_poly(poly: Sequence[tuple[float, float]], d: float) -> list[tuple[float, float]]:
    """Inset a closed polygon inward by `d` mm."""
    P = np.asarray(poly, dtype=np.float64)
    if len(P) > 1 and np.allclose(P[0], P[-1]):
        P = P[:-1]
    area = 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    sgn = 1.0 if area > 0 else -1.0
    out: list[tuple[float, float]] = []
    n = len(P)
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        n1 = np.array([-(b - a)[1], (b - a)[0]]) / (np.linalg.norm(b - a) + 1e-9) * sgn
        n2 = np.array([-(c - b)[1], (c - b)[0]]) / (np.linalg.norm(c - b) + 1e-9) * sgn
        m = n1 + n2
        k = 1.0 + float(np.dot(n1, n2))
        pt = b + d * m / max(k, 0.3)
        out.append((float(pt[0]), float(pt[1])))
    return out


def fill_poly(
    poly: Sequence[tuple[float, float]],
    angle: float = 0.0,
    spacing: float = 2.4,
    p: float = 0.6,
    paint: str = "sepia",
    tone: str = "pale",
    water: float = 0.2,
    inset: float = 0.6,
    rows_per_dip: int = 5,
) -> list[BrushStroke]:
    """Continuous serpentine wash fill inside a polygon (robot-executable)."""
    water_eff = max(water, 0.5)
    p = max(p, (spacing * 1.5 - 0.35) / 4.4)
    a = math.radians(angle)
    ca, sa = math.cos(-a), math.sin(-a)
    rot = [(x * ca - y * sa, x * sa + y * ca) for x, y in poly]
    ys = [q[1] for q in rot]
    rows: list[tuple[float, float, float]] = []
    y = min(ys) + spacing * 0.5
    while y < max(ys):
        xs: list[float] = []
        for (x0, y0), (x1, y1) in zip(rot, rot[1:] + rot[:1]):
            if (y0 <= y < y1) or (y1 <= y < y0):
                xs.append(x0 + (y - y0) * (x1 - x0) / (y1 - y0))
        xs.sort()
        if len(xs) >= 2 and xs[-1] - xs[0] - 2.0 * inset > 0.4:
            rows.append((xs[0] + inset, xs[-1] - inset, y))
        y += spacing

    ca_b, sa_b = math.cos(a), math.sin(a)
    back = lambda q: (q[0] * ca_b - q[1] * sa_b, q[0] * sa_b + q[1] * ca_b)
    out: list[BrushStroke] = []
    for c0 in range(0, len(rows), rows_per_dip):
        path: list[tuple[float, float]] = []
        for k, (xa, xb, yy) in enumerate(rows[c0: c0 + rows_per_dip]):
            path += [(xa, yy), (xb, yy)] if (c0 + k) % 2 == 0 else [(xb, yy), (xa, yy)]
        path = [back(q) for q in path]
        if len(path) >= 2:
            out.append(make_stroke(path, lambda _t, p=p: p, paint, tone=tone, water=water_eff, dip=True, reach=400.0))
    return out


def solid_fill(
    poly: Sequence[tuple[float, float]],
    paint: str,
    angle: float = 0.0,
    spacing: float = 1.6,
    dip: bool = True,
) -> list[BrushStroke]:
    """Crisp flat fill for `flat=True` mode: inset serpentine fill + outline rounding pass."""
    out = fill_poly(inset_poly(poly, 1.1), angle, spacing, 0.4, paint, "dense", 0.0, inset=0.6, rows_per_dip=99)
    for st in out:
        st.water = 0.0
    edge = inset_poly(poly, 0.6)
    if len(edge) >= 3:
        out.append(make_stroke(list(edge) + list(edge[:2]), lambda _t: 0.19, paint, tone="dense", water=0.0, dip=False, reach=400.0))
    if out:
        out[0].dip = dip
    return out


def silhouette(poly: Sequence[tuple[float, float]], dip: bool = False) -> list[BrushStroke]:
    """Small ink figure silhouette (narrow fill + clean outline)."""
    out = fill_poly(poly, 90.0, 1.0, 0.22, "sepia", "dense", 0.0, inset=0.15, rows_per_dip=99)
    for st in out:
        st.water = 0.0
    out.append(make_stroke(list(poly) + [poly[0]], lambda _t: 0.06, "sepia", tone="dense", water=0.0, dip=False))
    if out:
        out[0].dip = dip
    return out


def grass_tuft(
    base: tuple[float, float],
    n: int = 3,
    h: float = 4.0,
    spread_mm: float = 1.6,
    seed: int = 0,
    paint: str = "bronze",
    tone: str = "mid",
) -> list[BrushStroke]:
    out: list[BrushStroke] = []
    for i in range(n):
        a = -90.0 + (i - (n - 1) / 2.0) * 22.0
        b = (base[0] + (i - (n - 1) / 2.0) * spread_mm * 0.4, base[1])
        hi = h * (0.8 + 0.2 * ((i + seed) % 2))
        out.append(
            make_stroke(
                quad(b, polar(b, a + 8.0, hi * 0.5), polar(b, a, hi)),
                prof_line(0.14, 0.0, tail=0.6),
                paint,
                tone=tone,
                dip=(i == 0),
            )
        )
    return out


def cun_stroke(
    pts: Sequence[tuple[float, float]],
    peak: float = 0.45,
    tilt: float = 0.65,
    azimuth_deg: float | None = None,
    paint: str = "sepia",
    tone: str = "mid",
    reach: float = 18.0,
    load: float = 0.62,
    dip: bool = False,
    tag: str = "",
) -> BrushStroke:
    """Side-brush textured rock/bark stroke (`侧锋皴擦`) with controlled dry-brush release."""
    return make_stroke(
        pts,
        prof_cun(peak=peak, dry_tail=0.32),
        paint,
        tone=tone,
        tilt=tilt,
        azimuth=azimuth_deg,
        water=0.0,
        reach=reach,
        load=load,
        dip=dip,
        tag=tag,
    )


# ---------------------------------------------------------------- Reconstructed hero primitives
def sun_disk(c: tuple[float, float], r: float) -> list[BrushStroke]:
    """Warm sunset red sun disk painted via soft wet fill + clean rim."""
    poly = ellipse_pts(c, r * 0.76, r * 0.76, 0, 360, 0, 32)[:-1]
    out = fill_poly(poly, angle=0.0, spacing=1.6, p=0.38, paint="scarlet", tone="mid", water=0.65, inset=0.85, rows_per_dip=99)
    rim = ellipse_pts(c, r * 0.76, r * 0.76, 0, 368, 0, 28)
    out.append(make_stroke(rim, lambda _t: 0.34, "scarlet", tone="dense", water=0.45, dip=False, reach=300.0))
    return out


def sun_glow(c: tuple[float, float], r: float) -> list[BrushStroke]:
    """Sunset glow halo + warm horizon mist bands."""
    out: list[BrushStroke] = []
    halo = ellipse_pts(c, r * 1.18, r * 1.15, 0, 368, 0, 32)
    out.append(make_stroke(halo, lambda _t: 0.48, "lemon", tone="pale", water=1.0, dip=True, reach=400.0))
    for dy, L, tone in [(r + 3.0, 24.0, "pale"), (r + 5.8, 15.0, "faint")]:
        p0 = (c[0] - L * 0.5, c[1] + dy)
        p1 = (c[0] + L * 0.5, c[1] + dy - 0.5)
        out.append(
            make_stroke(
                quad(p0, (c[0], p0[1] + 0.5), p1, 18),
                prof_leaf(0.45, 0.45, 0.06, 0.9),
                "scarlet",
                tone=tone,
                water=0.85,
                dip=False,
            )
        )
    return out


def bamboo_stalk(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    nodes: Sequence[float],
    base_p: float,
    top_p: float,
    paint: str = "sepia",
    tone: str = "dense",
    tag: str = "plant",
) -> tuple[list[BrushStroke], Callable[[float], tuple[float, float]]]:
    """Segmented bamboo stalk along a cubic Bezier curve with concealed-end internodes and node rings."""
    dense_pts = np.asarray(cubic(p0, p1, p2, p3, n=120), dtype=np.float64)
    ts = np.linspace(0.0, 1.0, len(dense_pts))

    def at(t: float) -> tuple[float, float]:
        tc = max(0.0, min(1.0, float(t)))
        return (float(np.interp(tc, ts, dense_pts[:, 0])), float(np.interp(tc, ts, dense_pts[:, 1])))

    def tangent_deg(t: float) -> float:
        eps = 0.015
        a = at(max(0.0, t - eps))
        b = at(min(1.0, t + eps))
        return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))

    strokes: list[BrushStroke] = []
    node_list = list(nodes)
    # 1. Internode segments (`竹节间`), with tiny ~1.2 mm gap to show joints crisply
    for k in range(len(node_list) - 1):
        t0, t1 = float(node_list[k]), float(node_list[k + 1])
        gap = 0.012
        ta = t0 + (gap if k > 0 else 0.0)
        tb = t1 - (gap if k + 1 < len(node_list) - 1 else 0.0)
        if tb <= ta + 0.005:
            continue
        seg_pts = [at(u) for u in np.linspace(ta, tb, 12)]
        tm = 0.5 * (t0 + t1)
        p_mid = base_p + (top_p - base_p) * tm
        strokes.append(
            make_stroke(
                seg_pts,
                prof_bone(p_mid, bulge=0.18),
                paint,
                tone=tone,
                dip=True,
                reach=90.0,
                solid=True,
                tag=tag,
            )
        )

    # 2. Bamboo joint rings (`竹节横挑`)
    for k in range(1, len(node_list) - 1):
        tk = float(node_list[k])
        c = at(tk)
        ang = tangent_deg(tk)
        perp = ang + 90.0
        half_w = 1.6 + 1.1 * (1.0 - tk)
        left = polar(c, perp, half_w)
        right = polar(c, perp + 180.0, half_w)
        ctrl = polar(c, ang + 180.0, 0.45)  # slight downward/upward joint bow
        strokes.append(
            make_stroke(
                quad(left, ctrl, right, 10),
                prof_bone(0.11, bulge=0.22),
                paint,
                tone=tone,
                dip=False,
                solid=True,
                tag=tag,
            )
        )
    return strokes, at


def bamboo_leaf(
    origin: tuple[float, float],
    ang: float,
    length: float,
    peak: float = 0.42,
    bend: float = -0.12,
    paint: str = "sepia",
    tone: str = "dense",
    dip: bool = False,
    tag: str = "plant",
) -> BrushStroke:
    """Single pointed bamboo leaf (`个/介字` stroke)."""
    tip = polar(origin, ang, length)
    mid_base = (0.5 * (origin[0] + tip[0]), 0.5 * (origin[1] + tip[1]))
    ctrl = polar(mid_base, ang + 90.0, length * bend)
    return make_stroke(
        quad(origin, ctrl, tip, 16),
        prof_leaf(peak=peak, at=0.32, p0=0.06, tip=1.35),
        paint,
        tone=tone,
        dip=dip,
        solid=False,
        tag=tag,
    )


def bamboo_wind_branch(
    origin: tuple[float, float],
    ang: float,
    length: float,
    rng: np.random.Generator,
    wind: float = 22.0,
    leaves: Sequence[float] = (0.6, 1.0),
    n_leaf: Sequence[int] = (2, 3),
    size: float = 1.0,
    back: bool = False,
    paint: str = "sepia",
    tone: str = "dense",
    tag: str = "plant",
) -> tuple[list[BrushStroke], list[BrushStroke]]:
    """Generate a slender bamboo twig (`solid=True`) and wind-swept leaf clusters."""
    # Convert abstract angle into rightward-upward twig angle on canvas (+x right, +y down)
    twig_ang = -45.0 + ang * 0.72
    tip = polar(origin, twig_ang, length)
    ctrl = polar((0.5 * (origin[0] + tip[0]), 0.5 * (origin[1] + tip[1])), twig_ang - 90.0, length * 0.14)
    branch_st = make_stroke(
        quad(origin, ctrl, tip, 14),
        prof_line(0.20 * size, 0.06 * size),
        paint,
        tone=tone,
        dip=False,
        solid=True,
        tag=tag,
    )

    leaf_strokes: list[BrushStroke] = []
    # Wind leans leaves toward the right-downward breeze (`wind` degrees)
    base_leaf_ang = wind * 0.85 + 10.0
    for idx, (frac, cnt) in enumerate(zip(leaves, n_leaf)):
        anchor = (
            origin[0] + (tip[0] - origin[0]) * frac,
            origin[1] + (tip[1] - origin[1]) * frac,
        )
        spread_step = 20.0
        for j in range(cnt):
            offset = (j - (cnt - 1) / 2.0) * spread_step + jit(rng, 5.0)
            la = base_leaf_ang + offset
            L_leaf = (8.5 + jit(rng, 1.6)) * size * (0.85 if back else 1.0)
            pk = (0.34 if back else 0.42) * min(1.05, size)
            leaf_strokes.append(
                bamboo_leaf(
                    anchor,
                    la,
                    L_leaf,
                    peak=pk,
                    bend=0.09 if offset >= 0 else -0.09,
                    paint=paint,
                    tone=tone,
                    dip=(idx == 0 and j == 0),
                    tag=tag,
                )
            )
    return [branch_st], leaf_strokes


def swallow_motif(
    center: tuple[float, float],
    heading_deg: float,
    scale: float = 1.0,
    tag: str = "creature",
) -> list[BrushStroke]:
    """Reconstructed 6-stroke flying swallow (scarlet throat + ink body, wings & forked tail)."""
    h = heading_deg
    throat_pt = polar(center, h, 0.6 * scale)
    throat = make_stroke(
        [throat_pt, polar(throat_pt, h, 0.7 * scale)],
        lambda _t: 0.15 * scale,
        "scarlet",
        tone="dense",
        dip=True,
        tag=tag,
    )

    # Body: head -> tail root
    b0 = polar(center, h, 1.0 * scale)
    b1 = polar(center, h + 180.0, 4.2 * scale)
    body = make_stroke(
        [b0, polar(center, h + 180.0, 1.2 * scale), b1],
        prof_leaf(0.36 * scale, 0.30, 0.22 * scale, 1.2),
        "sepia",
        tone="dense",
        dip=True,
        tag=tag,
    )

    # Swept sickle wings
    shoulder = polar(center, h + 180.0, 0.5 * scale)
    wings: list[BrushStroke] = []
    for side in (-1, 1):
        w_ang = h + side * 62.0
        w_tip = polar(shoulder, h + side * 88.0, 8.2 * scale)
        w_ctrl = polar(shoulder, w_ang, 4.8 * scale)
        wings.append(
            make_stroke(
                quad(shoulder, w_ctrl, w_tip, 14),
                prof_leaf(0.32 * scale, 0.35, 0.18 * scale, 1.3),
                "sepia",
                tone="dense",
                dip=False,
                tag=tag,
            )
        )

    # Forked tail blades
    tails: list[BrushStroke] = []
    for side in (-1, 1):
        t_tip = polar(b1, h + 180.0 + side * 24.0, 3.8 * scale)
        tails.append(
            make_stroke(
                [b1, t_tip],
                prof_line(0.11 * scale, 0.02 * scale),
                "sepia",
                tone="dense",
                dip=False,
                tag=tag,
            )
        )

    return [throat, body, wings[0], tails[0], wings[1], tails[1]]
