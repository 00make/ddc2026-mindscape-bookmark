"""Sky motifs (8 traditional celestial & weather elements), centered at `(0, 0)` in local mm."""
from __future__ import annotations

import math

import numpy as np

from ink_engine.brush import BrushStroke, make_stroke, polar, prof_leaf, prof_line, quad
from .base import MotifStyle, Transform2D, tag_strokes
from .primitives import dab, dot, ellipse_pts, line, solid_fill, sun_disk, sun_glow

# Original design anchor `(22.0, 27.0)` subtracted so all sky motifs center around (0, 0)
_SKY_ANCHOR = (22.0, 27.0)


def _center_shift(strokes: list[BrushStroke], anchor: tuple[float, float] = _SKY_ANCHOR) -> list[BrushStroke]:
    return Transform2D(x=-anchor[0], y=-anchor[1]).apply_strokes(strokes, press_scale=1.0, reach_scale=1.0, layer=0)


def sky_sunset(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """夕阳：红日 + 暖霞（flat 模式改平涂红日 + 细霞线）。"""
    c = (0.0, 0.0)
    if style.flat:
        r = 7.2
        out = solid_fill(ellipse_pts(c, r, r, 0, 360, 0, 48)[:-1], "scarlet")
        for dy, L, pk in [(r + 2.6, 22.0, 0.16), (r + 5.0, 13.0, 0.12)]:
            p0, p1 = (c[0] - L * 0.5, c[1] + dy), (c[0] + L * 0.5, c[1] + dy - 0.6)
            out.append(make_stroke(quad(p0, (c[0], p0[1] + 0.5), p1), prof_leaf(pk, 0.45, 0.03, 0.9), "scarlet", dip=False))
        return tag_strokes(out, "sky", layer=0)
    return tag_strokes(sun_disk(c, 8.8) + sun_glow(c, 8.8), "sky", layer=0)


def sky_moon(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """明月：柠檬黄满月 + 紫群青薄晕/流云。"""
    c = (0.0, 0.0)
    if style.flat:
        r = 7.0
        out = solid_fill(ellipse_pts(c, r, r, 0, 360, 0, 48)[:-1], "lemon")
        out.append(make_stroke(quad((c[0] - 12, c[1] + r + 2.2), (c[0] - 2, c[1] + r + 0.8), (c[0] + 9, c[1] + r + 2.0)),
                               prof_leaf(0.20, 0.4, 0.03, 1.0), "violet"))
        out.append(make_stroke(quad((c[0] - 5, c[1] + r + 4.6), (c[0] + 3, c[1] + r + 3.6), (c[0] + 12, c[1] + r + 4.8)),
                               prof_leaf(0.14, 0.4, 0.03, 1.0), "violet", dip=False))
        return tag_strokes(out, "sky", layer=0)

    r = 7.6
    out: list[BrushStroke] = []
    ring = [polar(c, a, r + 1.8 + 0.4 * math.sin(math.radians(a * 3))) for a in range(90, 90 + 368, 8)]
    out.append(make_stroke(ring, lambda _t: 0.55, "violet", tone="faint", water=1.25, reach=400.0, dip=True))
    rim = [polar(c, a, r - 1.0) for a in range(200, 200 + 368, 10)]
    out.append(make_stroke(rim, lambda _t: 0.50, "lemon", tone="pale", water=0.60, reach=400.0, dip=True))
    for dy in (-4.2, -1.4, 1.4, 4.2):
        dx = math.sqrt(max(0.0, (r - 1.6) ** 2 - dy ** 2))
        out.append(make_stroke([(c[0] - dx, c[1] + dy), (c[0] + dx, c[1] + dy)], lambda _t: 0.72, "lemon", tone="pale",
                               water=0.80, reach=400.0, dip=False))
    out.append(make_stroke([(c[0] - 2.6, c[1] - 0.4), (c[0] + 2.4, c[1] + 0.2)], lambda _t: 0.80, "lemon", tone="mid",
                           water=0.95, dip=False))
    return tag_strokes(out, "sky", layer=0)


def sky_clouds(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """流云：三道两头尖的天蓝青长笔（flat 模式下带祥云小卷）。"""
    c = (0.0, 0.0)
    out: list[BrushStroke] = []
    if style.flat:
        for k, (dx, dy, L, pk) in enumerate([(-2, -5, 24, 0.30), (4, 1, 28, 0.34), (-4, 7, 18, 0.24)]):
            p0 = (c[0] + dx - L * 0.5, c[1] + dy)
            p1 = (c[0] + dx + L * 0.5, c[1] + dy - 0.8)
            out.append(make_stroke(quad(p0, ((p0[0] + p1[0]) * 0.5, p0[1] - 1.4), p1, 20),
                                   prof_leaf(pk, 0.3, 0.03, 1.4), "sky", dip=True))
            rc = 1.5 + 0.2 * k
            cc = (p0[0] + rc, p0[1])
            out.append(make_stroke([polar(cc, a, rc * (1 - 0.25 * (a - 180) / 250.0)) for a in range(180, 431, 25)],
                                   lambda _t: 0.08, "sky", dip=False))
        return tag_strokes(out, "sky", layer=0)

    for dx, dy, L, tone in [(-2, -5, 26, "pale"), (4, 1, 30, "pale"), (-4, 7, 20, "faint")]:
        p0 = (c[0] + dx - L * 0.5, c[1] + dy)
        p1 = (c[0] + dx + L * 0.5, c[1] + dy - 0.8)
        mid = ((p0[0] + p1[0]) * 0.5, p0[1] - 1.4)
        out.append(make_stroke(quad(p0, mid, p1, 20), prof_leaf(0.55, 0.3, 0.04, 1.6), "sky", tone=tone,
                               water=0.60, reach=200.0, dip=True))
    out.append(make_stroke([(c[0] - 6, c[1] - 4.5), (c[0] + 4, c[1] - 5.2)], prof_leaf(0.5, 0.5, 0.1, 1.0),
                           "lemon", tone="faint", water=1.0))
    return tag_strokes(out, "sky", layer=0)


def sky_dawn(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """朝霞：柠檬黄初日 + 两道猩红霞光。"""
    c = (0.0, 0.0)
    if style.flat:
        out = solid_fill(ellipse_pts((c[0] + 2, c[1] - 3), 4.2, 4.2, 0, 360, 0, 36)[:-1], "lemon")
        for dy, L, pk in [(3.5, 24, 0.22), (7.0, 16, 0.15)]:
            p0, p1 = (c[0] - L * 0.5 - 2, c[1] + dy), (c[0] + L * 0.5 + 2, c[1] + dy - 1.5)
            out.append(make_stroke(quad(p0, ((p0[0] + p1[0]) * 0.5, p0[1] + 0.8), p1),
                                   prof_leaf(pk, 0.4, 0.03, 0.9), "scarlet", dip=True))
        return tag_strokes(out, "sky", layer=0)

    out: list[BrushStroke] = []
    ring = [polar((c[0] + 2, c[1] - 3), a, 4.3) for a in range(0, 361, 15)]
    out.append(make_stroke(ring, lambda _t: 0.75, "lemon", tone="mid", water=0.5, reach=200.0))
    out.append(make_stroke([(c[0] - 0.5, c[1] - 3), (c[0] + 4.5, c[1] - 3)], lambda _t: 0.9, "lemon", tone="mid",
                           water=0.6, dip=False))
    for dy, L, tone in [(3.5, 24, "pale"), (8.0, 18, "faint")]:
        p0, p1 = (c[0] - L * 0.5 - 2, c[1] + dy), (c[0] + L * 0.5 + 2, c[1] + dy - 1.5)
        out.append(make_stroke(quad(p0, ((p0[0] + p1[0]) * 0.5, p0[1] + 0.8), p1),
                               prof_leaf(0.8, 0.4, 0.1, 0.8), "scarlet", tone=tone, water=0.9, reach=200.0))
    return tag_strokes(out, "sky", layer=0)


def sky_crescent(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """新月：变宽柠檬黄月牙 +（湿画模式下）极淡紫群青烘染。"""
    c, r = (0.0, 0.0), 7.5
    out: list[BrushStroke] = []
    if not style.flat:
        for k, a0 in enumerate((110, 250)):
            arc = [polar(c, a, r + 3.5) for a in range(a0, a0 + 130, 8)]
            out.append(make_stroke(arc, prof_leaf(0.9, 0.5, 0.2, 0.7), "violet", tone="faint", water=1.1, dip=(k == 0)))
    c2, r2 = (c[0] + 3.4, c[1] - 1.5), r - 0.5
    pts: list[tuple[float, float]] = []
    press: list[float] = []
    w2p = lambda w: max(0.02, min(1.0, (w - 0.35) / 4.4))
    for a in range(60, 301, 5):
        u = (math.cos(math.radians(a)), math.sin(math.radians(a)))
        bx, by = c[0] - c2[0], c[1] - c2[1]
        b = bx * u[0] + by * u[1]
        disc = b * b - (bx * bx + by * by - r2 * r2)
        s = -b + math.sqrt(disc) if disc > 0 else 0.0
        th = r - s
        if th > 0.3:
            m = (r + s) * 0.5
            pts.append((round(c[0] + m * u[0], 2), round(c[1] + m * u[1], 2)))
            press.append(round(w2p(th), 3))
    out.append(BrushStroke(pts, press, "lemon", tone="mid", dip=True))
    return tag_strokes(out, "sky", layer=0)


def sky_stars(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """星斗：北斗七星与伴星。"""
    c = (0.0, 0.0)
    stars = [(-13.0, -7.0), (-8.5, -5.5), (-4.0, -3.2), (0.0, -1.8), (1.2, 4.6), (9.2, 5.6), (9.8, -0.4)]
    out: list[BrushStroke] = []
    if not style.flat:
        for k, (dx, dy) in enumerate(stars):
            out.append(dab((c[0] + dx, c[1] + dy), 0, 3.4, 0.95, "lemon", tone="pale", water=1.3, dip=(k == 0)))
    star_p = 0.42 if style.flat else 0.34
    for dx, dy in stars:
        out.append(dot((c[0] + dx, c[1] + dy), star_p, "lemon", "dense"))
    for dx, dy in [(-12, 6), (-4, 9), (5, -9), (13, -6), (-9, -12)]:
        out.append(dot((c[0] + dx, c[1] + dy), 0.10, "sky", "mid"))
    for dx, dy in [(0.0, -1.8), (9.2, 5.6)]:
        p = (c[0] + dx, c[1] + dy)
        out.append(line([polar(p, 90, 1.8), polar(p, 270, 1.8)], 0.05, 0.02, "lemon", "mid", dip=False))
        out.append(line([polar(p, 0, 1.8), polar(p, 180, 1.8)], 0.05, 0.02, "lemon", "mid", dip=False))
    return tag_strokes(out, "sky", layer=0)


def sky_rain(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """细雨：顶云 + 斜斜天蓝青细雨丝。"""
    c = (0.0, 0.0)
    out: list[BrushStroke] = []
    if style.flat:
        pts: list[tuple[float, float]] = []
        for k, (cx, r) in enumerate([(-9.5, 3.0), (-3.5, 4.0), (3.0, 3.4), (8.8, 2.6)]):
            pts += [polar((c[0] + cx, c[1] - 8.5), a, r) for a in range(180, 361, 20)][(1 if k else 0):]
        out.append(make_stroke(pts, prof_line(0.10, 0.07), "violet", dip=True))
        out.append(make_stroke([(c[0] - 12.5, c[1] - 8.4), (c[0] + 11.4, c[1] - 8.6)],
                               prof_leaf(0.12, 0.5, 0.03, 0.8), "violet", dip=False))
    else:
        out.append(make_stroke(quad((c[0] - 14, c[1] - 9), (c[0], c[1] - 12), (c[0] + 14, c[1] - 9.5)),
                               prof_leaf(0.9, 0.5, 0.2, 0.6), "violet", tone="faint", water=1.0))
        out.append(make_stroke(quad((c[0] - 9, c[1] - 6.5), (c[0] + 2, c[1] - 8), (c[0] + 11, c[1] - 6)),
                               prof_leaf(0.7, 0.5, 0.2, 0.6), "sepia", tone="faint", water=1.0))

    r_rng = np.random.default_rng(5)
    for k in range(18):
        x = c[0] - 13.0 + k * 1.55 + float(r_rng.uniform(-0.6, 0.6))
        y = c[1] - 4.0 + float(r_rng.uniform(-1.5, 9.0))
        L = float(r_rng.uniform(4.5, 8.5))
        out.append(line([(x, y), polar((x, y), 106.0, L)], 0.10, 0.02, "sky", "pale" if k % 3 else "mid", dip=(k % 6 == 0)))
    return tag_strokes(out, "sky", layer=0)


def sky_rainbow(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """虹：三道同心弧（红/黄/天蓝青）。"""
    c = (2.0, 16.0)
    out: list[BrushStroke] = []
    if style.flat:
        for r, paint in [(17.0, "scarlet"), (14.6, "lemon"), (12.2, "sky")]:
            arc = [polar(c, a, r) for a in range(198, 343, 5)]
            out.append(make_stroke(arc, prof_leaf(0.40, 0.5, 0.04, 0.8), paint, dip=True))
    else:
        for r, paint, tone in [(17.0, "scarlet", "pale"), (14.6, "lemon", "mid"), (12.2, "sky", "pale")]:
            arc = [polar(c, a, r) for a in range(198, 343, 5)]
            out.append(make_stroke(arc, prof_leaf(0.55, 0.5, 0.05, 0.8), paint, tone=tone, water=0.6, dip=True))
    return tag_strokes(out, "sky", layer=0)
