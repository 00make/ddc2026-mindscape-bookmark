"""Plant motifs (9 classic botanical elements) in local coordinates.

Growth plants (`竹`, `兰`, `梅`, `芦苇`, `松`, `荷`, `菊`) are anchored at root `(0, 0)`
growing upward (`-y`); hanging plants (`柳`, `紫藤`) are anchored at top branch `(0, 0)`
draping downward (`+y`).
"""
from __future__ import annotations

import math

import numpy as np

from ink_engine.brush import BrushStroke, cubic, make_stroke, polar, prof_leaf, prof_line, prof_orchid, quad
from .base import MotifStyle, Transform2D, tag_strokes
from .primitives import (
    bamboo_leaf,
    bamboo_stalk,
    bamboo_wind_branch,
    cun_stroke,
    dab,
    dot,
    ellipse_pts,
    fill_poly,
    jit,
    line,
)

# Design reference root `(55.0, 157.0)` for upward plants; top `(60.0, 12.0)` for hanging plants
_PLANT_ROOT = (55.0, 157.0)
_HANG_TOP = (60.0, 12.0)


def _shift_plant(strokes: list[BrushStroke], anchor: tuple[float, float] = _PLANT_ROOT) -> list[BrushStroke]:
    return Transform2D(x=-anchor[0], y=-anchor[1]).apply_strokes(strokes, press_scale=1.0, reach_scale=1.0, layer=2)


def plant_bamboo(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """竹：远/中/近三竿修竹，分节藏锋 + 风枝竹叶（无全局状态）。"""
    S: list[BrushStroke] = []
    wind = style.wind + jit(rng, 8.0)
    ds = style.detail_scale
    P = lambda p: p

    # Far bamboo (bronze)
    fx = 41.0 + jit(rng, 1.5)
    sc, at_c = bamboo_stalk(
        P((fx, 156)), P((fx - 0.5, 138)), P((fx + 1.5, 120)), P((fx + 2.5, 100 + jit(rng, 4))),
        [0, 0.22, 0.45, 0.66, 0.85, 1.0], 0.36, 0.26, tone="pale", tag="plant", paint="bronze",
    )
    S += sc
    for t, ang, Lb in [(1.0, -60, 6), (0.85, -30, 8), (0.45, -15, 7)]:
        br, lv = bamboo_wind_branch(at_c(t), ang + jit(rng, 8), Lb * ds, rng, wind=wind,
                                    leaves=(0.6, 1.0), n_leaf=(2, 3), size=0.8 * ds, back=True,
                                    paint="bronze", tone="pale")
        S += br + lv
    n_far = len(S)

    # Mid bamboo (sepia mid / flat -> bronze)
    bx = 66.0 + jit(rng, 1.5)
    sb, at_b = bamboo_stalk(
        P((bx, 156)), P((bx + 0.5, 130)), P((bx - 3, 108)), P((bx - 4, 84 + jit(rng, 5))),
        [0, 0.18, 0.36, 0.53, 0.69, 0.85, 0.95], 0.46, 0.32, tone="mid", tag="plant",
    )
    S += sb
    back: list[BrushStroke] = []
    for t, ang, Lb in [(0.95, -55, 7), (0.85, -40, 9), (0.68, -28, 8), (0.53, -30, 8)]:
        br, lv = bamboo_wind_branch(at_b(t), ang + jit(rng, 8), Lb * ds, rng, wind=wind,
                                    leaves=(0.6, 1.0), n_leaf=(2, 3), size=0.85 * ds, back=True, tone="pale")
        S += br
        back += lv
    S += back
    n_mid = len(S)

    # Near primary bamboo (dense sepia)
    top = (42.0 + jit(rng, 2.5), 16.0 + jit(rng, 2.0))
    sa, at_a = bamboo_stalk(
        P((50 + jit(rng, 2), 157)), P((53 + jit(rng, 2), 118)), P((41 + jit(rng, 3), 74)), P(top),
        [0, 0.10, 0.21, 0.32, 0.43, 0.53, 0.62, 0.71, 0.79, 0.86, 0.92, 0.96, 1.0], 0.72, 0.30,
    )
    S += sa
    specs = [
        (0.96, -55, 8, ((0.6, 1.0), (2, 3)), 0.80),
        (0.92, -40, 13, ((0.45, 0.8, 1.0), (2, 2, 3)), 0.95),
        (0.86, -25, 17, ((0.4, 0.7, 1.0), (2, 3, 3)), 1.00),
        (0.79, -15, 16, ((0.5, 0.8, 1.0), (2, 2, 3)), 1.00),
        (0.71, -10, 13, ((0.6, 1.0), (2, 3)), 0.95),
        (0.62, 0, 10, ((0.7, 1.0), (2, 2)), 0.90),
        (0.43, 5, 12, ((0.6, 1.0), (2, 3)), 0.95),
        (0.32, 10, 9, ((1.0,), (3,)), 0.85),
    ]
    keep = sorted(rng.choice(len(specs), size=6, replace=False))
    front: list[BrushStroke] = []
    for i in keep:
        t, ang, Lb, lv_spec, size = specs[int(i)]
        br, lv = bamboo_wind_branch(
            at_a(t), ang + jit(rng, 6), Lb * (1.0 + jit(rng, 0.15)) * ds, rng, wind=wind,
            leaves=lv_spec[0], n_leaf=lv_spec[1], size=size * ds,
        )
        S += br
        front += lv
    S += front
    S += [
        bamboo_leaf(top, -70 + jit(rng, 5), 8 * ds, 0.42, -0.12, dip=True),
        bamboo_leaf(top, -40, 9 * ds, 0.42, -0.10),
    ]

    if style.flat:
        for st in S[n_far:n_mid]:
            st.paint = "bronze"
        S = S[n_far:]
    return tag_strokes(_shift_plant(S), "plant", layer=2)


def plant_orchid(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """兰：螳螂肚长叶凤眼交错 + 淡绿花茎 + 兰花点心。"""
    S_col: list[BrushStroke] = []
    ink: list[BrushStroke] = []
    B = (54.0 + jit(rng, 2.0), 150.0)
    leaves = [
        ((50, 96), (36, 48), (35, 60), "dense"),
        ((64, 104), (78, 66), (71, 76), "dense"),
        ((60, 118), (77, 102), (73, 124), "mid"),
        ((46, 124), (34, 112), (33, 128), "mid"),
        ((46, 112), (58, 72), (67, 60), "dense"),
        ((56, 120), (50, 96), (43, 88), "mid"),
        ((58, 132), (68, 127), (72, 137), "mid"),
        ((56, 100), (51, 56), (61, 22), "dense"),
        ((49, 104), (40, 60), (46, 30), "mid"),
    ]
    for c1, c2, tip, tone in leaves:
        j = lambda p: (p[0] + jit(rng, 2.5), p[1] + jit(rng, 3.0))
        b = (B[0] + jit(rng, 2.5), B[1] + jit(rng, 0.8))
        pts = cubic(b, j(c1), j(c2), j(tip), 50)
        S_col.append(make_stroke(pts, prof_orchid(0.55 + jit(rng, 0.08)), "violet", tone=tone, dip=True, reach=400.0))

    for a in (-100, -70):
        S_col.append(make_stroke([B, polar(B, a + jit(rng, 8), 5.0)], prof_leaf(0.4, 0.4, 0.15), "violet", tone="dense"))

    stem = cubic((B[0] - 3, 150), (B[0] - 4, 112), (B[0] - 13 + jit(rng, 2), 84), (B[0] - 11 + jit(rng, 2), 54 + jit(rng, 3)), 40)
    S_col.append(make_stroke(stem, prof_line(0.16, 0.08), "bronze", tone="mid", dip=True, solid=True))
    petals, hearts = [], []
    for ti, side in [(0.55, 1), (0.70, -1), (0.85, 1), (1.0, -1)]:
        c = stem[min(len(stem) - 1, int(ti * (len(stem) - 1)))]
        fc = (c[0] + side * 2.2, c[1] - 1.0)
        face = -90.0 + side * 35.0 + jit(rng, 10.0)
        for da, Lp in [(-62, 5.6), (-8, 6.2), (52, 5.4), (118, 4.2)]:
            petals.append(make_stroke(
                quad(fc, polar(fc, face + da + 14 * side, Lp * 0.55), polar(fc, face + da, Lp), 10),
                prof_leaf(0.3, 0.3, 0.12, 1.3), "violet", tone="faint", water=0.1, dip=(da == -62),
            ))
        hearts.append(make_stroke([fc, polar(fc, face + 60, 1.6)], prof_leaf(0.22, 0.4, 0.1), "lemon", tone="mid"))
        for dd in ((-0.9, -0.4), (0.9, -0.4), (0.0, 0.7)):
            p = (fc[0] + dd[0], fc[1] + dd[1])
            ink.append(make_stroke([p, (p[0] + 0.3, p[1] + 0.5)], lambda _t: 0.14, "sepia", tone="dense", dip=(dd[0] < 0)))

    return tag_strokes(_shift_plant(petals + S_col + hearts + ink), "plant", layer=2)


def plant_plum(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """梅：分段顿笔老干 + 飞白枯笔侧锋 + 猩红花朵花蕊苔点。"""
    J = lambda p, a=1.8: (p[0] + jit(rng, a), p[1] + jit(rng, a))
    limbs = [
        ([(72, 157), J((64, 136)), J((66, 118)), (60, 104)], 1.0, 0.7),
        ([(60, 104), J((55, 92)), J((58, 80)), (53, 66)], 0.6, 0.4),
        ([(53, 66), J((49, 54)), J((53, 42)), (50, 30)], 0.42, 0.18),
        ([(50, 30), (47, 20)], 0.16, 0.04),
        ([(64, 116), J((70, 104)), (74, 90)], 0.34, 0.1),
        ([(57, 86), J((49, 84)), (43, 76)], 0.3, 0.08),
        ([(54, 70), J((62, 60)), (67, 46)], 0.24, 0.06),
        ([(52, 46), (44, 41)], 0.16, 0.05),
        ([(66, 130), J((58, 126)), (50, 129)], 0.26, 0.08),
    ]
    ink, blossoms, dots = [], [], []
    for li, (pts, p0, p1) in enumerate(limbs):
        n = len(pts) - 1
        for k in range(n):
            a, b = pts[k], pts[k + 1]
            pa = p0 + (p1 - p0) * k / n
            pb = p0 + (p1 - p0) * (k + 1) / n
            prof = lambda t, pa=pa, pb=pb: (pa + (pb - pa) * t) * (0.8 + 0.2 * min(1.0, t / 0.12))
            if k > 0:
                d = np.subtract(b, a)
                d = d / (np.linalg.norm(d) + 1e-9)
                a = tuple(np.add(a, d * (0.35 + 0.5 * pa)))
            ink.append(make_stroke([a, b], prof, "sepia", tone="dense", dip=(k == 0),
                                   reach=45.0 if p0 > 0.5 else 90.0, load=0.95, solid=True))
            if li == 0:
                ink.append(make_stroke(
                    [(a[0] + 1.3, a[1] + 0.2), (b[0] + 1.3, b[1] + 0.2)],
                    lambda _t, pa=pa: pa * 0.72, "sepia", tone="mid", tilt=0.45,
                    dip=False, reach=22.0, load=0.68, solid=True,
                ))
    for p in [(67, 126), (62, 140), (57, 97), (56, 82), (51, 58)]:
        q = J(p, 1.0)
        dots.append(make_stroke([q, (q[0] + 0.4, q[1] + 0.2)], prof_leaf(0.22, 0.4, 0.1, 0.8), "sepia", dip=False))

    flowers = [
        ((48, 22), "bud"), ((52, 31), "full"), ((45, 42), "side"), ((56, 46), "full"), ((66, 49), "full"),
        ((68, 43), "bud"), ((61, 60), "side"), ((50, 64), "full"), ((44, 78), "full"), ((41, 74), "bud"),
        ((72, 92), "full"), ((70, 101), "side"), ((61, 82), "bud"), ((52, 127), "full"), ((48, 131), "bud"),
        ((58, 109), "full"), ((54, 54), "bud"),
    ]
    for c, kind in flowers:
        c = J(c, 1.0)
        tone = ["pale", "mid", "mid", "dense"][int(rng.integers(4))]
        if kind == "bud":
            blossoms.append(make_stroke([c, (c[0] + 0.3, c[1] - 0.5)], lambda _t: 0.4, "scarlet", tone="dense", dip=False))
            dots.append(make_stroke([(c[0] - 0.1, c[1] + 1.2), (c[0] + 0.2, c[1] + 1.6)], lambda _t: 0.18, "sepia", dip=False))
            continue
        rot = jit(rng, 36.0)
        angs = [rot + k * 72 for k in range(5)] if kind == "full" else [rot - 50, rot - 90, rot - 130]
        for i, a in enumerate(angs):
            blossoms.append(make_stroke([polar(c, a, 1.1), polar(c, a + 25, 1.5)], lambda _t: 0.48,
                                        "scarlet", tone=tone, dip=(i == 0), water=0.1))
        n_st = 5 if kind == "full" else 3
        for i in range(n_st):
            a = -90 + (i - (n_st - 1) / 2.0) * 32 + jit(rng, 8.0)
            tip = polar(c, a, 1.8)
            dots.append(make_stroke([polar(c, a, 0.3), tip], prof_line(0.04, 0.02), "sepia", dip=False))
            dots.append(make_stroke([tip, (tip[0] + 0.1, tip[1] + 0.1)], lambda _t: 0.07, "sepia", dip=False))
    return tag_strokes(_shift_plant(blossoms + ink + dots), "plant", layer=2)


def plant_reed(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """芦苇：墨茎迎风弯曲 + 芦花暖染与细丝 + 折折青铜绿长叶。"""
    color, ink, stems = [], [], []
    for k, (bx, top) in enumerate([(50, (56, 34)), (54, (63, 46)), (46, (47, 28)), (58, (68, 64)), (52, (57, 60))]):
        b = (bx + jit(rng, 1.5), 156.0)
        t = (top[0] + jit(rng, 2.0), top[1] + jit(rng, 3.0))
        pts = cubic(b, (b[0] + 0.5, b[1] - 45), (t[0] - 3, t[1] + 30), t, 40)
        stems.append(pts)
        ink.append(make_stroke(pts, prof_line(0.20, 0.08), "sepia", tone="dense" if k < 3 else "mid",
                               dip=True, reach=300.0, solid=True))
    for k, pts in enumerate(stems[:4]):
        n = len(pts)
        seg = pts[int(n * 0.72):]
        if not style.flat:
            color.append(make_stroke(seg, prof_leaf(0.9, 0.45, 0.3, 0.7), "lemon", tone="pale", water=0.9, dip=True))
            color.append(make_stroke(seg[len(seg) // 3:], prof_leaf(0.55, 0.5, 0.2, 0.8), "scarlet", tone="faint", water=1.0))
        for i in range(1, len(seg) - 1):
            p, q = seg[i], seg[i + 1]
            ang = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
            frac = i / len(seg)
            side = 1 if i % 2 else -1
            ln = 3.6 * (1.0 - 0.6 * frac) + jit(rng, 0.4)
            ink.append(make_stroke([p, polar(p, ang + side * 32 + 6 + jit(rng, 6), ln)],
                                   prof_leaf(0.13, 0.25, 0.04, 1.2), "sepia",
                                   tone="dense" if k < 2 else "mid", dip=(i == 1)))
    for k, (b, c1, tip, fold) in enumerate([
        ((50, 154), (44, 120), (38, 104), None),
        ((53, 154), (62, 122), (70, 100), (74, 114)),
        ((48, 154), (42, 138), (36, 134), None),
        ((56, 154), (66, 136), (74, 126), None),
        ((51, 154), (54, 118), (57, 92), (64, 102)),
    ]):
        tipj = (tip[0] + jit(rng, 2.0), tip[1] + jit(rng, 3.0))
        pts = quad(b, c1, tipj, 30)
        color.append(make_stroke(pts, prof_leaf(0.48, 0.3, 0.15, 1.0) if not fold else prof_line(0.45, 0.25),
                                 "bronze", tone="dense" if k % 2 == 0 else "mid", dip=True, reach=300.0))
        if fold:
            color.append(make_stroke([tipj, fold], prof_line(0.3, 0.0, tail=0.6), "bronze", tone="mid"))
    return tag_strokes(_shift_plant(color + ink), "plant", layer=2)


def plant_willow(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """柳：顶锚垂柳老枝 + 飘逸长柳丝与细长柳叶。"""
    out, leaves = [], []
    br1 = cubic((76, 9), (68, 12 + jit(rng, 1)), (58, 13 + jit(rng, 2)), (46 + jit(rng, 2), 21 + jit(rng, 2)), 30)
    br2 = cubic(br1[12], (64, 22), (62, 30), (60 + jit(rng, 2), 38), 20)
    anchors = [br1[i] for i in (6, 14, 21, 27)] + [br2[i] for i in (7, 13, 19)]
    out.append(make_stroke(br1, prof_line(0.5, 0.14), "sepia", dip=True, reach=60.0, load=0.9, solid=True))
    out.append(make_stroke(br2, prof_line(0.24, 0.08), "sepia", dip=False, solid=True))
    for k, s in enumerate(anchors):
        if k in style.skip:
            continue
        Ls = 75.0 + jit(rng, 25.0) + (25.0 if k in (1, 4) else 0.0)
        sway = (7.0 + jit(rng, 4.0)) * style.sway
        strand = cubic(s, (s[0] - 1.5, s[1] + Ls * 0.3), (s[0] + sway * 0.8, s[1] + Ls * 0.65),
                       (s[0] + sway, s[1] + Ls), 50)
        strand = [p for p in strand if p[1] < 150.0]
        if len(strand) < 5:
            continue
        out.append(make_stroke(strand, prof_line(0.09, 0.03), "bronze", tone="mid", dip=(k % 3 == 0), reach=250.0, solid=True))
        n = len(strand)
        for i in range(4, n - 1, 2):
            p, q = strand[i], strand[i + 1]
            ang = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
            side = 1 if (i // 2) % 2 else -1
            la = ang - side * 22.0 + jit(rng, 5.0)
            Ln = (5.0 - 1.5 * i / n) * (0.8 + jit(rng, 0.2))
            leaves.append(make_stroke(
                [p, polar(p, la + side * 5, Ln * 0.5), polar(p, la, Ln)],
                prof_leaf(0.30, 0.30, 0.06, 1.3), "bronze",
                tone="dense" if (i + k) % 4 else "mid", dip=(len(leaves) % 10 == 0),
            ))
    return tag_strokes(_shift_plant(out + leaves, anchor=_HANG_TOP), "plant", layer=2)


def plant_pine(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """松：苍劲斜干 + 侧锋粗干飞白/鳞皴 + 扇形墨松针与苍翠衬底。"""
    ink, color = [], []
    L = cubic((62, 157), (64, 128), (54, 108), (58 + jit(rng, 2), 70), 30)
    R = [(x + 5.5 - 2.5 * i / 29.0, y + 0.5) for i, (x, y) in enumerate(L)]
    top = cubic(L[-1], (60, 58), (55, 50), (52 + jit(rng, 2), 42), 12)
    if not style.flat:
        color += fill_poly(L + R[::-1], angle=80, spacing=2.2, p=0.55, paint="sepia", tone="mid", water=0.3)

    ink.append(make_stroke(L, prof_line(0.32, 0.20), "sepia", dip=True, reach=140.0 if style.flat else 50.0, load=0.9, solid=True))
    ink.append(make_stroke(R, prof_line(0.26, 0.14), "sepia", tone="mid", dip=True, reach=140.0 if style.flat else 40.0, load=0.8, solid=True))
    ink.append(make_stroke(top, prof_line(0.22, 0.08), "sepia", dip=False, solid=True))

    if style.flat:
        mid = [((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5) for a, b in zip(L, R)] + top[1:6]
        n = len(mid)
        for k, (i0, i1) in enumerate([(0, n // 3 + 1), (n // 3, 2 * n // 3 + 1), (2 * n // 3, n)]):
            p0, p1 = 0.62 - 0.1 * k, 0.52 - 0.12 * k
            ink.insert(k, make_stroke(mid[i0:i1], prof_line(p0, p1), "sepia", tilt=0.52, dip=True, reach=55.0, load=0.92, solid=True))

    # Pine bark scales using side-brush texture
    for i in range(4, 28, 3):
        c = ((L[i][0] + R[i][0]) * 0.5 + jit(rng, 0.8), (L[i][1] + R[i][1]) * 0.5 + jit(rng, 0.8))
        ink.append(cun_stroke(
            [polar(c, 200, 1.3), polar(c, 270, 0.6), polar(c, 340, 1.3)],
            peak=0.14, tilt=0.50, paint="sepia", tone="mid", reach=24.0, load=0.72, dip=False,
        ))

    branches = [
        (L[19], (47, 88), (40 + jit(rng, 2), 86)),
        (R[14], (66, 100), (69, 95)),
        (L[27], (64, 62), (68, 57)),
        (top[8], (46, 44), (42, 40)),
    ]
    tufts = []
    for a, m, b in branches:
        pts = quad(a, (m[0] + jit(rng, 1.5), m[1] + jit(rng, 1.5)), b, 16)
        ink.append(make_stroke(pts, prof_line(0.28, 0.08), "sepia", dip=False, solid=True))
        tufts += [b, pts[9]]
    tufts.append(top[-1])

    for c in tufts:
        c = (c[0] + jit(rng, 1.0), c[1] - 1.5 + jit(rng, 1.0))
        color.append(make_stroke(
            [polar(c, 195, 6.5), polar(c, 270, 5.5), polar(c, 345, 6.5)],
            lambda _t: 0.48 if style.flat else 0.95,
            "bronze", tone="mid", water=0.6, dip=True,
        ))
        for k in range(13):
            a = -170 + k * 13 + jit(rng, 4.0)
            ink.append(line([c, polar(c, a, 7.0 + jit(rng, 0.8))], 0.10, 0.02, "sepia", dip=(k == 0)))
    return tag_strokes(_shift_plant(color + ink), "plant", layer=2)


def plant_lotus(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """荷：宽阔青铜绿荷叶 + 墨脉 + 粉红荷花与花苞。"""
    color, ink = [], []
    lcd = (60.0 + jit(rng, 2.0), 106.0 + jit(rng, 2.0))
    rx, ry, rot = 17.0, 8.5, -8.0 + jit(rng, 4.0)
    rim = ellipse_pts(lcd, rx, ry, 0, 360, rot, 25)
    color += fill_poly(rim, angle=rot, spacing=2.6, p=0.6, paint="bronze", tone="mid", water=0.5)
    if not style.flat:
        for k, p in enumerate(rim[1:-1:3]):
            color.append(make_stroke([lcd, (lcd[0] + (p[0] - lcd[0]) * 0.9, lcd[1] + (p[1] - lcd[1]) * 0.9)],
                                     prof_leaf(0.45, 0.6, 0.1, 0.8), "bronze", tone="faint", water=0.8, dip=(k == 0)))
    vein_paint = "sepia" if style.flat else "bronze"
    for k, p in enumerate(rim[1:-1:3]):
        ink.append(line([lcd, (lcd[0] + (p[0] - lcd[0]) * 0.75, lcd[1] + (p[1] - lcd[1]) * 0.75)],
                        0.03, 0.01, vein_paint, "dense", dip=(k == 0)))

    stem1 = quad((lcd[0] + 1, lcd[1] + 3), (lcd[0] + 3, 135), (58, 157), 20)
    fcd = (52.0 + jit(rng, 2.0), 58.0 + jit(rng, 2.0))
    stem2 = quad((fcd[0] + 1, fcd[1] + 8), (fcd[0] + 8, 110), (55, 157), 30)
    budd = (69.0 + jit(rng, 1.5), 78.0 + jit(rng, 2.0))
    stem3 = quad((budd[0], budd[1] + 6), (budd[0] - 2, 120), (60, 157), 24)
    for st in (stem1, stem2, stem3):
        color.append(make_stroke(st, prof_line(0.26, 0.20), "bronze", tone="dense", dip=True, reach=200.0, solid=True))
        for i in range(3, len(st) - 2, 4):
            ink.append(dot((st[i][0] + 0.7 * (1 if i % 8 else -1), st[i][1]), 0.08, "sepia", "mid", dip=False))

    base = (fcd[0], fcd[1] + 8.0)
    for k, (a, L, tone) in enumerate([(-122, 14, "pale"), (-58, 14, "pale"), (-90, 15.5, "pale"),
                                      (-145, 11, "pale"), (-35, 11, "pale")]):
        tip = polar(base, a + jit(rng, 4), L)
        mid = polar(base, a + jit(rng, 4), L * 0.5)
        color.append(make_stroke([base, mid, tip], prof_leaf(1.0, 0.55, 0.35, 0.55), "scarlet", tone=tone, water=0.2, dip=(k == 0)))
        color.append(dab(polar(base, a, L * 0.84), a, 4.0, 0.6, "scarlet", tone="mid", water=0.3))
    color.append(dab((base[0], base[1] - 4.5), 0, 3.6, 0.55, "lemon", tone="mid"))
    color.append(make_stroke([(budd[0], budd[1] + 5), (budd[0] - 0.5, budd[1] - 4)],
                             prof_leaf(0.8, 0.45, 0.25, 0.9), "scarlet", tone="pale", water=0.2, dip=True))
    color.append(dab((budd[0] - 0.4, budd[1] - 2.5), -95, 3.5, 0.45, "scarlet", tone="mid", water=0.3))
    return tag_strokes(_shift_plant(color + ink), "plant", layer=2)


def plant_wisteria(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """紫藤：顶锚老藤垂挂，花穗上浓下淡紫群青 + 羽状绿叶。"""
    ink, color = [], []
    vine = cubic((78, 12), (66, 6 + jit(rng, 2)), (58, 24 + jit(rng, 2)), (44 + jit(rng, 2), 18 + jit(rng, 2)), 36)
    vine2 = cubic(vine[10], (68, 28), (72, 36), (66, 46), 16)
    ink.append(make_stroke(vine, prof_line(0.5, 0.15), "sepia", dip=True, reach=50.0, load=0.9, solid=True))
    ink.append(make_stroke(vine2, prof_line(0.28, 0.08), "sepia", dip=False, solid=True))
    ink.append(make_stroke(cubic(vine2[-1], (65, 54), (68, 60), (67, 66), 10),
                           prof_line(0.12, 0.04), "sepia", tone="mid", dip=False, solid=True))
    racemes = [
        (vine[30], 38), (vine[22], 50), (vine[16], 44), (vine2[10], 34),
        (vine[6], 30), ((67, 66), 64), (vine[19], 72),
    ]
    for r, (top, L) in enumerate(racemes):
        if r in style.skip:
            continue
        L += jit(rng, 5.0)
        sway = 3.0 + jit(rng, 2.0)
        axis = cubic(top, (top[0] + 0.5, top[1] + L * 0.4), (top[0] + sway, top[1] + L * 0.75),
                     (top[0] + sway * 1.3, top[1] + L), 30)
        n = max(18, int(L / 2.4))
        for i in range(n):
            f = i / (n - 1)
            p = axis[int(f * 29)]
            wid = 3.4 * (1.0 - 0.7 * f)
            off = wid * (0.5 if i % 2 else -0.5) + jit(rng, 0.4)
            c = (p[0] + off, p[1])
            tone = "dense" if f < 0.35 else ("mid" if f < 0.7 else "pale")
            color.append(dab(c, 90 + (25 if i % 2 else -25), 2.2 * (1.0 - 0.4 * f),
                             0.5 * (1.0 - 0.45 * f) * style.dot_scale, "violet", tone=tone, dip=(i % 6 == 0)))
        ink.append(line(axis[:8], 0.06, 0.03, "sepia", "mid", dip=False))
    for k, base in enumerate([vine[26], vine[12], vine2[6]]):
        ang = 60 + jit(rng, 20) if k != 1 else 120 + jit(rng, 10)
        rach = [base, polar(base, ang, 6), polar(base, ang + 8, 12)]
        color.append(line(rach, 0.08, 0.04, "bronze", "mid", dip=True))
        for i in range(1, 6):
            pt = quad(*rach, 6)[i]
            for side in (1, -1):
                color.append(dab(polar(pt, ang + side * 55, 2.4), ang + side * 55, 4.2, 0.4, "bronze", tone="mid"))
    return tag_strokes(_shift_plant(color + ink, anchor=_HANG_TOP), "plant", layer=2)


def plant_chrys(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """菊：内外重瓣黄菊透视 + 三裂叶墨筋 + 花苞。"""
    color, ink = [], []
    flowers = [((55.0 + jit(rng, 2), 58.0 + jit(rng, 2)), 10.5), ((66.0 + jit(rng, 1.5), 90.0 + jit(rng, 2)), 8.0)]
    bud = (46.0 + jit(rng, 1.5), 80.0 + jit(rng, 2))
    base = (57.0, 156.0)
    for j, (fc, r) in enumerate(flowers + [(bud, 3.0)]):
        st = cubic((fc[0], fc[1] + r * 0.45), (fc[0] + 1, fc[1] + 25), (base[0] - 2, base[1] - 30), base, 30)
        ink.append(make_stroke(st, prof_line(0.22, 0.15), "sepia", tone="mid", dip=True, reach=200.0, solid=True))
        for k, i in enumerate((9, 16, 23) if j < 2 else (14,)):
            p = st[i]
            side = 1 if (k + j) % 2 else -1
            ang = (-25 if side > 0 else -155) + jit(rng, 10)
            for da, Lf in [(0, 9.0), (-38, 6.5), (38, 6.5)]:
                color.append(make_stroke([p, polar(p, ang + da, Lf * 0.6), polar(p, ang + da, Lf)],
                                         prof_leaf(0.85, 0.5, 0.2, 0.7), "bronze",
                                         tone="mid" if da else "dense", water=0.25, dip=(da == 0)))
            ink.append(line([p, polar(p, ang, 7.5)], 0.06, 0.02, "sepia", "mid", dip=False))

    for fc, r in flowers:
        for ring, (n, f, pk, tone) in enumerate([(24, 1.0, 0.36, "mid"), (18, 0.62, 0.34, "dense"), (10, 0.35, 0.30, "dense")]):
            for k in range(n):
                a = k * 360.0 / n + ring * 9.0 + jit(rng, 5.0)
                front = math.sin(math.radians(a))
                L = r * f * (1.0 - 0.3 * max(0.0, front)) * (0.88 + jit(rng, 0.12))
                tip = (fc[0] + L * math.cos(math.radians(a)), fc[1] + L * 0.78 * math.sin(math.radians(a)))
                p0 = polar(fc, a, 0.8)
                mid = polar(((p0[0] + tip[0]) * 0.5, (p0[1] + tip[1]) * 0.5), a + 90.0, 0.6 * (1 if k % 2 else -1))
                color.append(make_stroke([p0, mid, tip], prof_leaf(pk, 0.6, 0.2, 0.9), "lemon", tone=tone, dip=(k % 10 == 0)))
        color.append(dab(fc, 0, 2.2, 0.45, "scarlet", tone="pale", water=0.4))
        for k in range(5):
            ink.append(dot(polar(fc, k * 72 + 20, 0.9), 0.08, "sepia", "mid", dip=False))

    color.append(make_stroke([(bud[0], bud[1] + 2.5), (bud[0], bud[1] - 3.0)], prof_leaf(0.8, 0.5, 0.3, 0.8),
                             "lemon", tone="mid", dip=True))
    ink.append(make_stroke([(bud[0] - 1.8, bud[1] + 2.4), (bud[0], bud[1] + 1.0), (bud[0] + 1.8, bud[1] + 2.4)],
                           prof_line(0.12, 0.05), "sepia", tone="mid", dip=False))
    return tag_strokes(_shift_plant(color + ink), "plant", layer=2)
