"""Ground / architectural / landscape motifs (9 elements), bottom-centered at `(0, 0)`."""
from __future__ import annotations

import math

import numpy as np

from ink_engine.brush import BrushStroke, cubic, make_stroke, polar, prof_leaf, prof_line, quad
from .base import MotifStyle, Transform2D, tag_strokes
from .primitives import cun_stroke, dab, dot, ellipse_pts, fill_poly, grass_tuft, line, silhouette, solid_fill

_GROUND_ANCHOR = (22.0, 148.0)


def _no_fill(strokes: list[BrushStroke], paints: tuple[str, ...] | None = None) -> list[BrushStroke]:
    return [s for s in strokes if not (s.reach >= 390.0 and s.water >= 0.49 and (paints is None or s.paint in paints))]


def _shift(strokes: list[BrushStroke]) -> list[BrushStroke]:
    return Transform2D(x=-_GROUND_ANCHOR[0], y=-_GROUND_ANCHOR[1]).apply_strokes(strokes, press_scale=1.0, reach_scale=1.0, layer=2)


def g_rock(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """石：太湖石轮廓顿挫 + 侧锋干笔皴擦暗面 + 苔点小草。"""
    poly = [(6.5, 146), (7.5, 140.5), (10, 136.5), (14, 134), (16.5, 130), (21, 128.5), (24.5, 131), (29, 130),
            (33.5, 133), (36.5, 137.5), (38.5, 142), (39, 146)]
    out: list[BrushStroke] = []
    if not style.flat:
        out += fill_poly([(21, 129.5), (24.5, 132), (29, 131), (33.5, 134), (36.5, 138.5), (38.3, 145.5), (18, 145.5),
                          (19, 137)], 80, 2.4, 0.5, "sepia", "pale")
        out += fill_poly([(8, 145.5), (8.5, 141), (11, 137.5), (15, 135), (17.5, 131), (20, 130), (19, 137), (18, 145.5)],
                         80, 2.4, 0.5, "sepia", "faint")
    for a, b, p0, p1 in [(0, 4, 0.32, 0.2), (4, 8, 0.26, 0.16), (8, 12, 0.22, 0.12)]:
        out.append(make_stroke(poly[a:b + 1], prof_line(p0, p1), "sepia", dip=(a == 0), reach=35.0, load=0.85, solid=True))
    out.append(make_stroke([(21, 129), (19.5, 134), (18.5, 139), (19.5, 145.5)], prof_line(0.18, 0.06), "sepia",
                           dip=False, reach=30.0, load=0.8, solid=True))
    out.append(make_stroke([(29, 130.5), (27, 134), (27.5, 138)], prof_line(0.12, 0.04), "sepia", tone="mid", dip=False))

    # Side-brush rock texture (`侧锋斧劈/折带皴`)
    for x, y, L in [(32, 138, 3.5), (35, 141.5, 3.0), (24, 140, 3.5), (29, 142.5, 2.5)]:
        out.append(cun_stroke([(x, y), (x - 1.2, y + L)], peak=0.24, tilt=0.58, paint="sepia", tone="mid", reach=12.0, load=0.58))
    if style.flat:
        for x, y, L in [(10.5, 140.5, 3.6), (13.5, 138, 3.2), (16.5, 135.5, 3.0), (15, 141.5, 2.6)]:
            out.append(cun_stroke([(x, y), (x - 1.0, y + L)], peak=0.22, tilt=0.52, paint="sepia", tone="dense", reach=10.0, load=0.55))

    out.append(make_stroke([(6, 146.5), (40, 146.5)], prof_leaf(0.12, 0.5, 0.03), "sepia", tone="pale", dip=False))
    for p in [(13, 134.2), (17.5, 129.6), (22.5, 129.2), (28, 130.4), (32, 132.2)]:
        out.append(dot(p, 0.32, "bronze", "dense", dip=(p[0] == 13)))
    for b, a, L in [((8, 146), -110, 6), ((9.5, 146), -75, 8), ((38.5, 146), -70, 6.5), ((37, 146), -100, 5)]:
        out.append(make_stroke(quad(b, polar(b, a + 10, L * 0.5), polar(b, a, L)), prof_line(0.18, 0.0, 0.6),
                               "bronze", tone="mid", dip=False))
    return tag_strokes(_shift(out), "ground", layer=2)


def g_pavilion(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """小亭：飞檐瓦顶 +（flat 模式含亭中静坐剪影与野草）。"""
    apex = (22, 109)
    out: list[BrushStroke] = []
    if not style.flat:
        out += fill_poly([(6, 147.5), (12, 139), (22, 136.5), (32, 139), (40, 147.5)], 0, 2.4, 0.55, "bronze", "faint", 0.5)
    roof = [(9, 119.5), (13, 117.5), (18, 113), apex, (26, 113), (31, 117.5), (35, 119.5)]
    out += fill_poly(roof, 0, 1.8, 0.4, "sepia", "pale", 0.1, inset=0.4)
    out.append(make_stroke([(7.5, 117.5), (9, 119.5), (16, 119.8)], prof_line(0.12, 0.2), "sepia", dip=True))
    out.append(make_stroke([(28, 119.8), (35, 119.5), (36.5, 117.5)], prof_line(0.2, 0.1), "sepia", dip=False))
    out.append(make_stroke([(9, 119.5), (14, 116.5), (19, 111.5), apex], prof_line(0.1, 0.16), "sepia", dip=False))
    out.append(make_stroke([apex, (25, 111.5), (30, 116.5), (35, 119.5)], prof_line(0.16, 0.1), "sepia", dip=False))
    out.append(make_stroke([(16, 119.8), (28, 119.8)], prof_line(0.18, 0.18), "sepia", dip=False))
    out.append(line([(22, 109), (22, 106.5)], 0.12, 0.06, dip=False))
    for x in (12.5, 19, 25, 31.5):
        out.append(line([(x, 120.5), (x, 134)], 0.14, 0.12, dip=False))
    out.append(line([(12.5, 129), (31.5, 129)], 0.07, 0.07, "sepia", "mid", dip=False))
    out.append(line([(9.5, 134.5), (34.5, 134.5)], 0.2, 0.18, dip=False))
    out.append(line([(11, 136.5), (33, 136.5)], 0.1, 0.1, "sepia", "mid", dip=False))

    if style.flat:
        out += silhouette([(21.4, 127.6), (22.6, 127.6), (24.5, 133.7), (19.5, 133.7)])
        out.append(dot((22.0, 126.5), 0.3, dip=False))
        out.append(make_stroke([(6.5, 138.6), (37.5, 138.6)], prof_leaf(0.1, 0.5, 0.02, 0.8), "sepia", dip=False))
        for b in [(8.5, 138.3), (36, 138.3)]:
            out += grass_tuft(b, 3, 3.2)
    return tag_strokes(_shift(out), "ground", layer=2)


def g_boat(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """小舟：一叶渔舟，乌篷蓑笠垂钓。"""
    hull_bot = quad((7, 131.5), (22, 141.5), (37.5, 129.5), 24)
    hull_top = quad((7, 131.5), (22, 135.5), (37.5, 129.5), 24)
    out = fill_poly(hull_top + hull_bot[::-1], 0, 1.8, 0.4, "sepia", "pale", 0.1, inset=0.3)
    cabin = ellipse_pts((21, 134.5), 6.5, 7.0, 180, 360, 0, 16)
    out += fill_poly(cabin, 90, 1.6, 0.35, "bronze", "pale", 0.1, inset=0.3)
    out.append(make_stroke(hull_bot, prof_line(0.3, 0.18), "sepia", dip=True))
    out.append(make_stroke(hull_top, prof_line(0.12, 0.1), "sepia", dip=False))
    out.append(make_stroke(cabin, prof_line(0.14, 0.1), "sepia", dip=False))
    for x in (17, 21, 25):
        out.append(line([(x, 128.2 + abs(x - 21) * 0.25), (x, 134.6)], 0.05, 0.05, "sepia", "mid", dip=False))
    if not style.flat:
        out.append(line([(33.5, 131), (39, 108)], 0.1, 0.06, dip=False))
    for y, x0, x1 in [(140.5, 6, 18), (143.5, 14, 30), (141.5, 27, 39), (146, 9, 21)]:
        out.insert(0, make_stroke(quad((x0, y), ((x0 + x1) * 0.5, y - 0.6), (x1, y)),
                                  prof_leaf(0.16, 0.5, 0.04, 0.8), "sky", tone="pale", dip=(y == 140.5)))

    if style.flat:
        out += silhouette([(30.6, 125.6), (32.0, 125.6), (33.9, 131.2), (28.9, 131.2)])
        out.append(dot((31.3, 124.9), 0.28, dip=False))
        out.append(make_stroke([(28.6, 124.5), (31.3, 122.3), (34.0, 124.5)], prof_line(0.16, 0.16), "sepia", dip=False))
        out.append(make_stroke([(28.2, 124.6), (34.4, 124.6)], prof_line(0.12, 0.12), "sepia", dip=False))
        out.append(make_stroke([(33.2, 127.6), (39.3, 117.2)], prof_line(0.07, 0.02), "sepia", dip=False))
        out.append(make_stroke([(39.3, 117.2), (39.6, 139.4)], prof_line(0.02, 0.02), "sepia", dip=False))
    return tag_strokes(_shift(out), "ground", layer=2)


def g_teaset(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """茶具：青瓷茶壶与茶盏，热气氤氲。"""
    pc = (17, 133)
    body = ellipse_pts(pc, 7.5, 5.8, 0, 360, 0, 30)
    out = fill_poly(body, 70, 1.9, 0.45, "sky", "pale", 0.25)
    cup = [(28.5, 138.5), (36.5, 138.5), (35.5, 142.5), (33.5, 144), (31.5, 144), (29.5, 142.5)]
    out += fill_poly(cup, 0, 1.6, 0.35, "sky", "pale", 0.2, inset=0.2)
    out.append(make_stroke(ellipse_pts(pc, 7.5, 5.8, 175, 365, 0), prof_line(0.12, 0.16), "sepia", dip=True))
    out.append(make_stroke(ellipse_pts(pc, 7.5, 5.8, 5, 175, 0), prof_line(0.16, 0.1), "sepia", tone="mid", dip=False))
    out.append(make_stroke(ellipse_pts((pc[0], pc[1] - 5.2), 3.2, 1.0, 0, 360, 0, 16), prof_line(0.07, 0.07), "sepia", dip=False))
    out.append(dot((pc[0], pc[1] - 7.0), 0.25))
    out.append(make_stroke([(24, 131.5), (27.5, 129.5), (29.5, 125.5)], prof_line(0.2, 0.1), "sepia", dip=False))
    out.append(make_stroke([(10, 130), (6.8, 129.5), (6.5, 134), (9.8, 136)], prof_line(0.12, 0.12), "sepia", dip=False))
    out.append(make_stroke([cup[0], cup[1]], prof_line(0.07, 0.07), "sepia", dip=False))
    out.append(make_stroke(cup[1:] + [cup[0]], prof_line(0.12, 0.08), "sepia", dip=False))
    for x in (31.5, 34):
        out.append(make_stroke([(x, 136.5), (x - 1.0, 134), (x + 0.6, 131), (x - 0.4, 128)],
                               prof_line(0.05, 0.01), "sepia", tone="pale", dip=False))
    out.append(make_stroke([(5.5, 145.5), (39, 145.5)], prof_line(0.1, 0.03), "sepia", tone="pale", dip=False))
    return tag_strokes(_shift(out), "ground", layer=2)


def g_lantern(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """灯笼：朱红灯身 + 提杆垂穗。"""
    lc = (31.5, 126)
    if style.flat:
        out = solid_fill(ellipse_pts(lc, 6.2, 7.5, 0, 360, 0, 40)[:-1], "scarlet", angle=90)
    else:
        body = ellipse_pts(lc, 6.2, 7.5, 0, 360, 0, 30)
        out = fill_poly(body, 90, 1.9, 0.48, "scarlet", "mid", 0.2)
        for dx in (-3.2, 0, 3.2):
            rib = [(lc[0] + dx * math.cos(math.radians(a)), lc[1] + 7.2 * math.sin(math.radians(a)))
                   for a in range(-80, 81, 10)]
            out.append(make_stroke(rib, prof_line(0.08, 0.08), "scarlet", tone="dense", dip=(dx == -3.2)))

    out.append(line([(8, 147.5), (17, 128), (30, 107.5)], 0.2, 0.1, dip=True))
    out.append(line([(29.8, 108.2), (31.5, 117.8)], 0.05, 0.05, dip=False))
    out.append(line([(28.5, 118.6), (34.5, 118.6)], 0.28, 0.28, dip=False))
    out.append(line([(28.5, 133.5), (34.5, 133.5)], 0.28, 0.28, dip=False))
    for dx in (-0.8, 0, 0.8):
        out.append(line([(lc[0] + dx, 134.5), (lc[0] + dx * 1.6, 141)], 0.07, 0.02, dip=False))
    if style.flat:
        for dx in (-3.4, 0, 3.4):
            rib = [(lc[0] + dx * math.cos(math.radians(a)), lc[1] + 7.0 * math.sin(math.radians(a)))
                   for a in range(-80, 81, 10)]
            out.append(make_stroke(rib, prof_line(0.035, 0.035), "sepia", dip=False))
    return tag_strokes(_shift(out), "ground", layer=2)


def g_ripples(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """涟漪：平湖水纹 + 落花 / 远山（flat 含远山脊线）。"""
    c = (22, 131)
    out: list[BrushStroke] = []
    if style.flat:
        far = cubic((5.5, 121.5), (13, 109.5), (22, 117.5), (27, 111.5), 24)
        far += cubic(far[-1], (31, 108.5), (35, 118.5), (39.5, 120.5), 16)[1:]
        back = cubic((14.5, 116.8), (18.5, 111.0), (21.5, 110.5), (24.5, 113.0), 14)
        out.append(make_stroke(far, prof_leaf(0.12, 0.45, 0.03, 0.9), "violet", dip=True))
        out.append(make_stroke(back, prof_leaf(0.08, 0.5, 0.03, 0.9), "violet", dip=False))

    rings: list[BrushStroke] = []
    for k, r in enumerate((3.5, 7.5, 12.0, 17.0)):
        if style.flat and k == 0:
            continue
        tone = ["mid", "mid", "pale", "pale"][k]
        for a0, a1 in [(200, 330), (20, 160)]:
            a0 += k * 9
            a1 -= k * 5
            rings.append(make_stroke(ellipse_pts(c, r, r * 0.34, a0, a1, 0),
                                     prof_leaf(0.22 - k * 0.03, 0.5, 0.03, 0.8), "sky", tone=tone,
                                     dip=(a0 < 220 and k % 2 == 0)))
    petals = [
        dab((c[0] + 1.6, c[1] + 0.2), -15, 2.4, 0.5, "scarlet", tone="pale"),
        dab((c[0] - 0.6, c[1] - 0.3), 20, 2.8, 0.55, "scarlet", tone="mid"),
    ]
    return tag_strokes(_shift(out + petals + rings), "ground", layer=1)


def g_bridge(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """小桥：石拱桥与水波倒影。"""
    deck = quad((6, 125), (22, 115.5), (39.5, 125), 24)
    arch = quad((11, 136), (22, 119.5), (33, 136), 24)
    side = deck + [(39.5, 136), (33, 136)] + arch[::-1] + [(11, 136), (6, 136)]
    out: list[BrushStroke] = []
    if not style.flat:
        out += fill_poly(side, 80, 2.0, 0.45, "sepia", "faint", 0.3)
    for y, x0, x1, tone in [(138.5, 5, 14, "pale"), (139, 30, 40, "pale"), (142.5, 9, 35, "faint"), (146, 6, 26, "faint")]:
        out.append(make_stroke([(x0, y), (x1, y - 0.2)], prof_leaf(0.2, 0.5, 0.04, 0.8), "sky", tone=tone, dip=(y == 138.5)))
    refl = quad((12, 137.5), (22, 145.5), (32, 137.5), 16)
    out.append(make_stroke(refl, prof_leaf(0.16, 0.5, 0.03, 0.8), "sky", tone="faint", water=0.3))
    out.append(make_stroke(deck, prof_line(0.22, 0.22), "sepia", dip=True))
    out.append(make_stroke(arch, prof_line(0.26, 0.26), "sepia", dip=False))
    rail = [(x, y - 2.8) for x, y in deck[2:-2]]
    out.append(make_stroke(rail, prof_line(0.08, 0.08), "sepia", tone="mid", dip=False))
    for i in range(2, 23, 4):
        x, y = deck[i]
        out.append(line([(x, y), (x, y - 2.8)], 0.08, 0.08, "sepia", "mid", dip=False))
    out.append(line([(6, 125), (5.5, 136)], 0.14, 0.1, dip=False))
    out.append(line([(39.5, 125), (40, 136)], 0.14, 0.1, dip=False))

    if style.flat:
        out += silhouette([(18.9, 114.9), (19.6, 114.9), (20.8, 119.6), (17.5, 119.6)])
        out.append(dot((19.25, 113.8), 0.28, dip=False))
        out.append(make_stroke([(18.3, 119.5), (17.6, 120.3)], prof_line(0.06, 0.05), "sepia", dip=False))
        out.append(make_stroke([(20.0, 119.5), (20.8, 120.3)], prof_line(0.06, 0.05), "sepia", dip=False))
        out.append(make_stroke([(18.6, 115.3), (22.4, 114.3)], prof_line(0.06, 0.05), "sepia", dip=False))
        out.append(make_stroke([(22.3, 114.4), (22.5, 116.0)], prof_leaf(0.3, 0.5, 0.2, 0.8), "sepia", dip=False))
    return tag_strokes(_shift(out), "ground", layer=2)


def g_umbrella(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """油纸伞：红伞面与细竹骨伞柄。"""
    if style.flat:
        O, R = (23.0, 128.5), -12.0
        cr, sr = math.cos(math.radians(R)), math.sin(math.radians(R))
        T = lambda p: (O[0] + p[0] * cr - p[1] * sr, O[1] + p[0] * sr + p[1] * cr)
        TT = lambda pts: [T(p) for p in pts]
        W2, Hh = 14.0, 9.6
        apex = (0.0, -Hh)
        th = np.linspace(-90, 90, 6)
        rim = [(W2 * math.sin(math.radians(t)), 1.4 * math.cos(math.radians(t))) for t in th]
        left = cubic(rim[0], (-W2 + 0.4, -5.2), (-6.8, -Hh), apex, 18)
        right = cubic(apex, (6.8, -Hh), (W2 - 0.4, -5.2), rim[-1], 18)
        scallops = [quad(a, ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5 - 1.1), b, 8) for a, b in zip(rim, rim[1:])]
        bottom = [p for sc in scallops[::-1] for p in sc[::-1][1:]]
        canopy = left + right[1:] + bottom[1:-1]
        out = solid_fill(TT(canopy), "scarlet", angle=R)
        ink: list[BrushStroke] = []
        for k, q in enumerate(rim[1:-1]):
            ctrl = (q[0] * 0.62, -Hh * 0.62 + q[1] * 0.4)
            ink.append(make_stroke(TT(quad(apex, ctrl, q, 14)), prof_line(0.05, 0.035), "sepia", dip=(k == 0)))
        for sc in scallops:
            ink.append(make_stroke(TT(sc), prof_line(0.08, 0.08), "sepia", dip=False))
        ink.append(make_stroke(TT(left), prof_line(0.06, 0.04), "sepia", dip=False))
        ink.append(make_stroke(TT(right), prof_line(0.04, 0.06), "sepia", dip=False))
        ink.append(make_stroke(TT([apex, (0, -Hh - 2.0)]), prof_line(0.16, 0.08), "sepia", dip=False))
        ink.append(make_stroke(TT([(0, 1.6), (0, 15.0)]), prof_line(0.12, 0.1), "sepia", dip=False))
        ink.append(make_stroke(TT(quad((0, 15.0), (0.2, 17.6), (2.7, 17.2), 10)), prof_line(0.12, 0.08), "sepia", dip=False))
        ink.append(make_stroke([(9, 147.6), (37, 147.6)], prof_leaf(0.1, 0.5, 0.02, 0.8), "sepia", dip=False))
        for b in [(12, 147.3), (33, 147.3)]:
            ink += grass_tuft(b, 3, 3.0)
        return tag_strokes(_shift(out + ink), "ground", layer=2)

    apex = (24.5, 111.5)
    rim = [(8, 125), (12, 128.5), (17, 130.5), (22, 131.5), (27, 131), (32, 129), (37, 125.5), (39.5, 122)]
    out = []
    for k, p in enumerate(rim):
        nxt = rim[k + 1] if k + 1 < len(rim) else p
        for q in (p, ((p[0] + nxt[0]) * 0.5, (p[1] + nxt[1]) * 0.5)):
            out.append(make_stroke([apex, q], lambda t: 0.25 + 0.6 * t, "scarlet", tone="mid", water=0.2, dip=(k % 3 == 0)))
    for k, p in enumerate(rim):
        out.append(line([apex, p], 0.04, 0.05, "sepia", "mid", dip=(k == 0)))
    for a, b in zip(rim, rim[1:]):
        m = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5 - 0.9)
        out.append(make_stroke([a, m, b], prof_line(0.07, 0.07), "sepia", dip=False))
    out.append(line([(apex[0] - 0.5, apex[1] - 0.3), (apex[0] - 1.2, apex[1] - 3.5)], 0.14, 0.08, dip=False))
    out.append(make_stroke([(23.5, 131), (25.5, 141), (26.8, 146), (28.5, 147.5), (29.8, 146.2)],
                           prof_line(0.2, 0.16), "sepia", dip=False))
    out.append(make_stroke([(5.5, 147.8), (39, 147.8)], prof_line(0.08, 0.02), "sepia", tone="pale", dip=False))
    return tag_strokes(_shift(out), "ground", layer=2)


def g_hut(rng: np.random.Generator, style: MotifStyle) -> list[BrushStroke]:
    """茅屋：黄茅草顶 + 门窗炊烟。"""
    out: list[BrushStroke] = []
    if not style.flat:
        out += fill_poly([(5.5, 147.5), (12, 141), (24, 139.5), (36, 141), (40, 147.5)], 0, 2.2, 0.5, "bronze", "faint", 0.5)
    roof = [(7, 124.5), (13.5, 113), (30, 113), (36, 124.5)]
    out += fill_poly(roof, 0, 1.9, 0.45, "lemon", "pale", 0.2)
    out += fill_poly([(19.5, 131), (24.5, 131), (24.5, 140.5), (19.5, 140.5)], 90, 1.5, 0.3, "sepia", "mid", 0.0, inset=0.2)
    out += fill_poly([(27.5, 128), (31, 128), (31, 131.5), (27.5, 131.5)], 0, 1.2, 0.25, "sepia", "pale", 0.0, inset=0.2)
    out.append(make_stroke([(6.5, 125), (13.5, 112.8), (30, 112.8), (36.5, 125)], prof_line(0.16, 0.12), "sepia", dip=True))
    out.append(make_stroke([(6.5, 125), (36.5, 125)], prof_line(0.12, 0.12), "sepia", tone="mid", dip=False))
    for i in range(9):
        x = 11 + i * 2.6
        out.append(make_stroke([(x, 114), (x - 1.2, 119), (x - 2.0, 124)], prof_line(0.06, 0.02),
                               "sepia", tone="mid", dip=False))
    out.append(line([(11, 125.5), (11, 140.5)], 0.14, 0.12, dip=False))
    out.append(line([(33, 125.5), (33, 140.5)], 0.14, 0.12, dip=False))
    out.append(line([(9.5, 141), (35, 141)], 0.18, 0.1, dip=False))
    out.append(make_stroke([(28, 112.5), (29.5, 108), (27.5, 104.5), (29.5, 101)],
                           prof_line(0.05, 0.01), "sepia", tone="faint", water=0.3, dip=False))
    if style.flat:
        out.append(make_stroke([(6, 146.8), (39, 146.8)], prof_leaf(0.1, 0.5, 0.02, 0.8), "sepia", dip=False))
        for b in [(8, 146.5), (14.5, 146.5), (30, 146.5), (37, 146.5)]:
            out += grass_tuft(b, 3, 3.2)
    return tag_strokes(_shift(out), "ground", layer=2)
