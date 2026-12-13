"""Creature motifs (7 traditional birds, insects, and fish), centered around `(0, 0)`."""
from __future__ import annotations

import math

import numpy as np

from ink_engine.brush import BrushStroke, make_stroke, polar, prof_leaf, prof_line, quad
from .base import MotifStyle, Transform2D, tag_strokes
from .primitives import dab, dot, ellipse_pts, fill_poly, line, swallow_motif

_CR_ANCHOR = (21.5, 69.0)


def _spread(p: tuple[float, float], style: MotifStyle) -> tuple[float, float]:
    k = style.spread
    cy = _CR_ANCHOR[1]
    return (p[0], cy + (p[1] - cy) * k) if k != 1.0 else p


def _grow(s: float, ref: float, style: MotifStyle) -> float:
    keep = style.small
    return s if keep == 1.0 else ref - (ref - s) * keep


def _shift(strokes: list[BrushStroke]) -> list[BrushStroke]:
    return Transform2D(x=-_CR_ANCHOR[0], y=-_CR_ANCHOR[1]).apply_strokes(strokes, press_scale=1.0, reach_scale=1.0, layer=2)


def cr_swallows(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """燕子：双燕齐飞，朱红颌点 + 剪刀尾羽。"""
    p1 = _spread((26.0, 66.0), style)
    p2 = _spread((15.0, 80.0), style)
    s2 = _grow(0.80, 1.0, style)
    out = swallow_motif(p1, 205.0, 1.0) + swallow_motif(p2, 210.0, s2)
    return tag_strokes(_shift(out), "creature", layer=2)


def cr_dragonfly(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """红蜻蜓：淡天蓝青四翅 + 猩红腹 + 墨色头胸、眼、翅脉。"""
    c, heading = (0.5, 3.0), -25.0
    d = np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading))])
    out: list[BrushStroke] = []
    thorax = np.array(c)
    for side in (1, -1):
        for k, (base_off, ang, L) in enumerate([(0.6, 78, 12.5), (-0.6, 102, 11.5)]):
            b = tuple(thorax + d * base_off)
            tip = polar(b, heading + side * ang, L)
            out.append(make_stroke([b, polar(b, heading + side * (ang - 4), L * 0.5), tip],
                                   prof_leaf(0.62, 0.45, 0.25, 0.7), "sky", tone="pale", water=0.25,
                                   dip=(k == 0 and side == 1)))
    tail = thorax - d * 15.0
    out.append(make_stroke([tuple(thorax - d * 1.5), tuple(thorax - d * 8.0), tuple(tail)],
                           prof_line(0.32, 0.18, tail=0.15), "scarlet", tone="dense", dip=True))
    out.append(make_stroke([tuple(thorax + d * 1.2), tuple(thorax - d * 1.5)], lambda _t: 0.5, "sepia", dip=True))
    head = thorax + d * 2.9
    for side in (1, -1):
        e = head + np.array([-d[1], d[0]]) * side * 0.9
        out.append(make_stroke([tuple(e), tuple(e + d * 0.3)], lambda _t: 0.3, "sepia", dip=False))
    for i in range(1, 6):
        p = thorax - d * (2.5 + i * 2.2)
        n = np.array([-d[1], d[0]])
        out.append(make_stroke([tuple(p - n * 0.7), tuple(p + n * 0.7)], lambda _t: 0.06, "sepia", dip=False))
    for side in (1, -1):
        for base_off, ang, L in [(0.6, 78, 12.5), (-0.6, 102, 11.5)]:
            b = tuple(thorax + d * base_off)
            out.append(make_stroke([b, polar(b, heading + side * (ang - 4), L * 0.5), polar(b, heading + side * ang, L)],
                                   prof_line(0.06, 0.02), "sepia", tone="mid", dip=False))
    return tag_strokes(out, "creature", layer=2)


def cr_butterfly(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """蝴蝶：前翅紫群青 + 后翅猩红（flat）或翅尖猩红湿晕，墨身触角点斑。"""
    c, axis = (0.5, 5.0), -70.0
    out: list[BrushStroke] = []
    ink: list[BrushStroke] = []

    if style.flat:
        for side in (1, -1):
            for k, (da, L, pk) in enumerate([(62, 12.5, 0.9), (82, 13.0, 1.0), (102, 11.0, 0.95)]):
                a = axis + side * da
                b = polar(c, axis, 1.2)
                out.append(make_stroke([b, polar(b, a - side * 5, L * 0.5), polar(b, a, L)],
                                       prof_leaf(pk * 0.75, 0.62, 0.3, 0.5), "violet", dip=(k == 0)))
            for k, (da, L) in enumerate([(128, 8.5), (150, 7.5)]):
                a = axis + side * da
                b = polar(c, axis + 180, 0.8)
                out.append(make_stroke([b, polar(b, a, L)], prof_leaf(0.75, 0.6, 0.3, 0.45), "scarlet", dip=(k == 0)))
    else:
        for side in (1, -1):
            for k, (da, L, pk) in enumerate([(62, 12.5, 0.9), (82, 13.0, 1.0), (102, 11.0, 0.95)]):
                a = axis + side * da
                b = polar(c, axis, 1.2)
                out.append(make_stroke([b, polar(b, a - side * 5, L * 0.5), polar(b, a, L)],
                                       prof_leaf(pk, 0.62, 0.35, 0.5), "violet", tone="pale", water=0.25, dip=(k == 0)))
            for da, L in [(128, 8.5), (150, 7.5)]:
                a = axis + side * da
                b = polar(c, axis + 180, 0.8)
                out.append(make_stroke([b, polar(b, a, L)], prof_leaf(1.0, 0.6, 0.4, 0.45), "violet", tone="pale", water=0.25))
        for side in (1, -1):
            a = axis + side * 78
            out.append(make_stroke([polar(c, a - side * 6, 9.5), polar(c, a + side * 10, 10.5)], lambda _t: 0.8,
                                   "scarlet", tone="mid", water=0.9, dip=(side == 1)))
            out.append(make_stroke([polar(c, axis + side * 135, 5.5), polar(c, axis + side * 140, 7.0)], lambda _t: 0.5,
                                   "scarlet", tone="pale", water=0.7))

    head = polar(c, axis, 2.6)
    ink.append(make_stroke([head, polar(c, axis + 180, 5.5)], prof_leaf(0.34, 0.25, 0.25, 0.9), "sepia", dip=True))
    for side in (1, -1):
        tip = polar(head, axis + side * 22, 7.5)
        ink.append(make_stroke([head, polar(head, axis + side * 12, 4.0), tip], prof_line(0.06, 0.04), "sepia", dip=False))
        ink.append(dot(tip, 0.22 if style.flat else 0.22, "sepia", dip=False))
        for da in (70, 84, 98):
            p = polar(polar(c, axis, 1.2), axis + side * da, 12.0 - abs(da - 84) * 0.06)
            ink.append(dot(p, 0.16, "sepia", dip=False))
    return tag_strokes(out + ink, "creature", layer=2)


def cr_flock(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """归鸟：一行斜飞小鸟，近大远小。"""
    out: list[BrushStroke] = []
    specs = [(31, 88, 3.4), (25, 80, 3.0), (30, 74, 2.6), (19, 70, 2.4), (24, 63, 2.0), (14, 59, 1.8)]
    for i, (x, y, s) in enumerate(specs):
        (x, y), s = _spread((x, y), style), _grow(s, 3.4, style)
        for side in (-1, 1):
            out.append(make_stroke(
                quad((x, y), (x + side * s * 0.45, y - s * 0.5), (x + side * s, y - s * 0.1), 10),
                prof_line(0.22, 0.05), "sepia", dip=(i % 3 == 0 and side == -1),
            ))
    return tag_strokes(_shift(out), "creature", layer=1)


def _fish(head: tuple[float, float], heading: float, s: float = 1.0, curl: float = 12.0) -> tuple[list[BrushStroke], list[BrushStroke]]:
    d = heading
    body = [head]
    p = head
    for _ in range(6):
        p = polar(p, d + 180.0, 1.9 * s)
        body.append(p)
        d += curl / 6.0
    tail = body[-1]
    tail_dir = d + 180.0
    out = [
        make_stroke(body, prof_leaf(0.75 * s, 0.28, 0.4, 1.0), "scarlet", tone="mid", dip=True),
        dab(polar(head, heading + 180, 1.4 * s), heading, 2.6 * s, 0.55 * s, "scarlet", tone="dense"),
    ]
    for side in (1, -1):
        tp = polar(tail, tail_dir + side * 28.0, 5.0 * s)
        out.append(make_stroke([tail, polar(tail, tail_dir + side * 14.0, 2.6 * s), tp],
                               prof_leaf(0.6, 0.6, 0.3, 0.5), "scarlet", tone="pale", water=0.4))
        fin = polar(head, heading + 180.0, 3.2 * s)
        out.append(dab(polar(fin, heading + 180.0 + side * 60.0, 1.6 * s),
                       heading + 180.0 + side * 50.0, 3.0 * s, 0.4, "scarlet", tone="pale", water=0.3))
    eye = polar(polar(head, heading + 180.0, 0.9 * s), heading + 90.0, 0.6 * s)
    ink = [dot(eye, 0.12, "sepia", "dense", dip=True),
           line(body[1:5], 0.04, 0.02, "sepia", "mid", dip=False)]
    return out, ink


def cr_fish(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """游鱼：双红鱼戏水 + 天蓝青水纹。"""
    a, ia = _fish(_spread((31.0, 59.0), style), 22.0, 1.35, 26.0)
    b, ib = _fish(_spread((13.0, 80.0), style), 202.0, 1.20, 26.0)
    w1, w2 = _spread((26.0, 88.0), style), _spread((15.0, 54.0), style)
    water = [
        make_stroke(quad((w1[0] - 6, w1[1]), (w1[0], w1[1] - 1.2), (w1[0] + 6, w1[1])),
                    prof_leaf(0.15, 0.5, 0.05), "sky", tone="pale", dip=True),
        make_stroke(quad((w2[0] - 6, w2[1]), (w2[0], w2[1] - 1.2), (w2[0] + 6, w2[1])),
                    prof_leaf(0.15, 0.5, 0.05), "sky", tone="pale"),
    ]
    return tag_strokes(_shift(a + b + water + ia + ib), "creature", layer=2)


def cr_crane(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """鹤：飞鹤白身白翼留纸，翼缘浓墨飞羽，朱顶长腿。"""
    O, R, S = (4.0, 7.0), -14.0, 1.0
    cr, sr = math.cos(math.radians(R)), math.sin(math.radians(R))
    T = lambda p: (O[0] + S * (p[0] * cr - p[1] * sr), O[1] + S * (p[0] * sr + p[1] * cr))
    TT = lambda pts: [T(p) for p in pts]
    out: list[BrushStroke] = [dot(T((12.7, -4.0)), 0.32, "scarlet", "dense", dip=True)]
    for tip, scale, tone in [((-11.0, -14.5), 0.8, "pale"), ((-6.0, -18.0), 1.0, "mid")]:
        sh, root = (1.5, -1.6), (-3.2, -1.0)
        lead = quad(sh, (0.5 * (sh[0] + tip[0]) + 3.2, 0.5 * (sh[1] + tip[1]) - 1.2), tip, 16)
        trail = quad(root, (0.5 * (root[0] + tip[0]) + 1.2, 0.5 * (root[1] + tip[1]) + 2.0), tip, 16)
        out.append(make_stroke(TT(lead), prof_line(0.08, 0.03), "sepia", tone=tone, dip=False))
        out.append(make_stroke(TT(trail[:9]), prof_line(0.05, 0.04), "sepia", tone="pale", dip=False))
        band = [lead[9], lead[13], tip] + [trail[k] for k in (15, 12, 9, 6)] + [
            (trail[6][0] + 1.8, trail[6][1] - 1.6), (lead[9][0] + 0.5, lead[9][1] + 1.0)
        ]
        out += fill_poly(TT(band), angle=R - 60, spacing=1.2, p=0.3, paint="sepia",
                         tone=tone if scale < 1 else "dense", water=0.0, inset=0.2)
        for k in (7, 10, 13):
            p = trail[k]
            out.append(make_stroke(TT([p, (p[0] - 2.4 * scale, p[1] + 1.8 * scale)]),
                                   prof_leaf(0.24, 0.3, 0.15, 1.2), "sepia", dip=False))
    body = TT(ellipse_pts((0, 0), 5.2, 2.0, 0, 360, 0, 24))
    out.append(make_stroke(body[:13], prof_line(0.07, 0.05), "sepia", tone="mid", dip=True))
    out.append(make_stroke(body[12:], prof_line(0.05, 0.04), "sepia", tone="pale", dip=False))
    out.append(make_stroke(TT([(4.2, -0.8), (8.0, -2.6), (12.2, -3.8)]), prof_line(0.28, 0.20), "sepia", dip=False))
    out.append(dab(T((12.6, -3.6)), R, 1.8, 0.4, "sepia"))
    out.append(make_stroke(TT([(13.4, -3.6), (17.2, -2.8)]), prof_line(0.10, 0.03), "sepia", tone="mid", dip=False))
    out.append(dab(T((-5.8, 0.2)), R + 180, 3.2, 0.5, "sepia"))
    for dy in (0.3, 1.0):
        out.append(make_stroke(TT([(-4.5, dy), (-14.5, dy + 1.6)]), prof_line(0.06, 0.04), "sepia", dip=False))
    return tag_strokes(out, "creature", layer=2)


def cr_firefly(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """萤火：七点流萤沿弧线轻舞。"""
    pts = [_spread(p, style) for p in [(12, 84), (17, 76), (14, 66), (22, 61), (29, 70), (26, 54), (33, 50)]]
    out: list[BrushStroke] = []
    if style.flat:
        for k, p in enumerate(pts):
            out.append(dab(p, -60 + k * 23, 2.0, 0.34, "lemon", dip=(k == 0)))
        for k, p in enumerate(pts):
            out.append(dab(polar(p, -60 + k * 23, 1.3), -60 + k * 23, 1.4, 0.18, "sepia", dip=(k == 0)))
    else:
        for k, p in enumerate(pts):
            out.append(dab(p, 0, 4.6, 1.0, "lemon", tone="pale", water=1.35, dip=(k == 0)))
        for p in pts:
            out.append(dot(p, 0.36, "lemon", "dense"))
        for k, p in enumerate(pts):
            out.append(dab(polar(p, -60 + k * 23, 1.1), -60 + k * 23, 1.4, 0.18, "sepia", dip=(k == 0)))
    return tag_strokes(_shift(out), "creature", layer=2)
