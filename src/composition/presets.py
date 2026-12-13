"""Preset compositions for bookmark and large-scale scroll/square formats."""
from __future__ import annotations

import math

from ink_engine import BrushStroke, guard_strokes
from motifs import MotifStyle, Transform2D, generate_motif, root_to_y

from .canvas_spec import BOOKMARK, SCROLL_H, SCROLL_V, SQUARE
from .scene import Placement, Scene

# Bookmark legacy plant per-species styling & scaling overrides
_BOOKMARK_PLANT_OVER: dict[str, dict] = {
    "菊": dict(ky_mul=1.15, dx=-1.5),
    "荷": dict(ky_mul=1.20, dx=-2.0, ds_mul=0.70),
    "兰": dict(ky_mul=1.05, kx_mul=1.10, dx=-0.5),
    "蘭": dict(ky_mul=1.05, kx_mul=1.10, dx=-0.5),
    "柳": dict(kx_mul=1.50, dx=-1.5, skip=(4, 5, 6), sway=0.40),
    "紫藤": dict(kx_mul=1.60, dx=-0.5, skip=(2, 4), dot_scale=0.85),
}


class BookmarkScene(Scene):
    """Specialized bookmark scene keeping classic 4-slot layout + plant zone avoidance."""

    def __init__(
        self,
        sky: str | None = None,
        plant: str | None = None,
        creature: str | None = None,
        ground: str | None = None,
        seed: int = 1,
        flat: bool = False,
        seal_name: str | None = None,
    ) -> None:
        super().__init__(
            spec=BOOKMARK,
            placements=[],
            flat=flat,
            seal_name=seal_name,
            seal_pos_mm=(5.0, 96.0, 6.2),
            title=f"{sky or '—'}·{plant or '—'}·{creature or '—'}·{ground or '—'}",
        )
        self.sky = sky
        self.plant = plant
        self.creature = creature
        self.ground = ground
        self.seed = int(seed)

    def build_strokes(self) -> list[BrushStroke]:
        spec = BOOKMARK
        x0, y0, x1, y1 = spec.safe_box()
        bw, bh = x1 - x0, y1 - y0
        area = spec.to_safe_area()

        s_sky = min(0.80, bw / 55.0)
        s_cr = min(0.88, bw / 50.0)
        s_gr = min(0.84, bw / 53.0)
        s_boat = min(0.90, bw / 49.0)
        s_lan = min(0.82, bw / 54.0)

        sky_dst = (x0 + 15.0 * s_sky, y0 + 13.0 * s_sky + 1.0)
        gr_dst = (x0 + 16.0 * s_gr + 0.3, y1 - 0.3)
        sky_bottom = sky_dst[1] + 13.0 * s_sky
        gr_top = gr_dst[1] - 44.0 * s_gr
        cr_dst = (x0 + 14.5 * s_cr + 0.3, (sky_bottom + gr_top) * 0.5 - 3.0)

        all_strokes: list[BrushStroke] = []

        if self.sky:
            st = MotifStyle(flat=self.flat)
            loc = generate_motif("sky", self.sky, seed=self.seed, style=st)
            xf = Transform2D(x=sky_dst[0], y=sky_dst[1], scale_x=s_sky, scale_y=s_sky)
            all_strokes.extend(xf.apply_strokes(loc, press_scale=0.45 + 0.55 * s_sky, layer=0))

        if self.creature:
            st = MotifStyle(flat=self.flat, spread=1.30, small=0.45)
            loc = generate_motif("creature", self.creature, seed=self.seed, style=st)
            xf = Transform2D(x=cr_dst[0], y=cr_dst[1], scale_x=s_cr, scale_y=s_cr)
            all_strokes.extend(xf.apply_strokes(loc, press_scale=0.45 + 0.55 * s_cr, layer=2))

        if self.ground:
            st = MotifStyle(flat=self.flat)
            loc = generate_motif("ground", self.ground, seed=self.seed, style=st)
            if self.ground == "小舟":
                gs, gx, gy = s_boat, x0 + 15.0 * s_boat + 0.3, y1 - 0.3
            elif self.ground in ("灯笼", "燈籠"):
                gs, gx, gy = s_lan, x0 + 14.0 * s_lan + 0.9, y1 - 0.3
            else:
                gs, gx, gy = s_gr, gr_dst[0], gr_dst[1]
            xf = Transform2D(x=gx, y=gy, scale_x=gs, scale_y=gs)
            gr_placed = xf.apply_strokes(loc, press_scale=0.45 + 0.55 * gs, layer=2)
            all_strokes.extend(root_to_y(gr_placed, target_bottom_y=y1 - 0.02))

        if self.plant:
            over = _BOOKMARK_PLANT_OVER.get(self.plant, {})
            kx = (bw - 0.5) / 88.0 * over.get("kx_mul", 1.0)
            ky = (bh - 0.5) / 151.0 * over.get("ky_mul", 1.0)
            ds = min(0.86, 0.50 + bw / 100.0) * over.get("ds_mul", 1.0)
            dx = over.get("dx", 0.0)
            is_hang = self.plant in ("柳", "紫藤")
            p_style = MotifStyle(
                flat=self.flat,
                detail_scale=ds,
                sway=over.get("sway", 1.0),
                skip=over.get("skip", ()),
                dot_scale=over.get("dot_scale", 1.0),
            )
            loc = generate_motif("plant", self.plant, seed=self.seed, style=p_style)
            if is_hang:
                # Hanging anchor was (60, 12); map toward top-right inside bookmark frame
                anchor_x = (x1 - 0.5 + dx) - (78.0 - 60.0) * kx
                anchor_y = (y0 + 0.5) + (12.0 - 6.0) * ky
                xf = Transform2D(x=anchor_x, y=anchor_y, scale_x=kx, scale_y=ky)
                pl_placed = xf.apply_strokes(loc, press_scale=0.92, layer=2)
            else:
                anchor_x = (x1 - 0.5 + dx) - (78.0 - 55.0) * kx
                anchor_y = y1
                xf = Transform2D(x=anchor_x, y=anchor_y, scale_x=kx, scale_y=ky)
                pl_placed = root_to_y(xf.apply_strokes(loc, press_scale=0.92, layer=2), target_bottom_y=y1 - 0.02)

            # Zone avoidance for delicate plant leaves/petals (never drop solid skeletons)
            sky_c = sky_dst
            sky_r = 13.0 * s_sky
            cr_rect = (
                cr_dst[0] - 14.5 * s_cr,
                cr_dst[1] - 21.0 * 1.3 * s_cr,
                cr_dst[0] + 14.5 * s_cr,
                cr_dst[1] + 21.0 * 1.3 * s_cr,
            )
            gr_rect = (
                gr_dst[0] - 16.0 * s_gr,
                gr_dst[1] - 44.0 * s_gr,
                gr_dst[0] + 18.0 * s_gr,
                gr_dst[1],
            )
            seal_box = (x0 - 2.0, gr_top - 13.0, x0 + 7.5, gr_top - 3.5)

            def _in_core(p: tuple[float, float], margin: float = -5.0) -> bool:
                if math.dist(p, sky_c) < sky_r + margin:
                    return True
                for rx0, ry0, rx1, ry1 in (cr_rect, gr_rect):
                    if rx0 - margin < p[0] < rx1 + margin and ry0 - margin < p[1] < ry1 + margin:
                        return True
                if seal_box[0] < p[0] < seal_box[2] and seal_box[1] < p[1] < seal_box[3]:
                    return True
                return False

            filtered: list[BrushStroke] = []
            for s in pl_placed:
                if area.hole and any(area.in_hole(p, 1.0) for p in s.pts):
                    continue
                protected = s.solid or s.length_mm() > 30.0
                if not protected and math.dist(s.pts[0], s.pts[-1]) <= 22.0:
                    if not all(area.in_box(p, 0.3) for p in s.pts):
                        continue
                if not protected and sum(_in_core(p) for p in s.pts) >= 0.35 * len(s.pts):
                    continue
                filtered.append(s)
            all_strokes.extend(filtered)

        return guard_strokes(all_strokes, area)


def make_bookmark_scene(
    sky: str | None = "夕阳",
    plant: str | None = "竹",
    creature: str | None = "燕子",
    ground: str | None = "小舟",
    seed: int = 1,
    flat: bool = False,
    seal: str | None = None,
) -> BookmarkScene:
    return BookmarkScene(sky=sky, plant=plant, creature=creature, ground=ground, seed=seed, flat=flat, seal_name=seal)


def make_square_scene(seed: int = 1, flat: bool = False, seal: str | None = "藏巧于拙") -> Scene:
    """斗方示范《松石清音》(220×220 mm)."""
    placements = [
        Placement("sky", "夕阳", x=56.0, y=54.0, scale_x=1.45, scale_y=1.45, seed=seed, layer=0, press_scale=0.95),
        Placement("sky", "流云", x=106.0, y=58.0, scale_x=1.60, scale_y=1.35, seed=seed, layer=0, press_scale=0.95),
        Placement("creature", "鹤", x=76.0, y=104.0, scale_x=1.65, scale_y=1.65, seed=seed, layer=1, press_scale=1.0),
        Placement("plant", "松", x=156.0, y=200.0, scale_x=1.25, scale_y=1.18, seed=seed, layer=2, grounded_y=200.0, press_scale=1.0),
        Placement("ground", "石", x=112.0, y=200.0, scale_x=1.55, scale_y=1.45, seed=seed, layer=2, grounded_y=200.0, press_scale=1.0),
        Placement("ground", "茶具", x=62.0, y=200.0, scale_x=1.20, scale_y=1.20, seed=seed, layer=2, grounded_y=200.0, press_scale=0.95),
    ]
    return Scene(
        spec=SQUARE,
        placements=placements,
        flat=flat,
        seal_name=seal,
        seal_pos_mm=(22.0, 184.0, 14.0),
        title="斗方 · 松石清音",
    )


def make_scroll_vertical_scene(seed: int = 1, flat: bool = False, seal: str | None = "随缘") -> Scene:
    """立轴示范《溪山清远》(180×360 mm)."""
    placements = [
        Placement("sky", "明月", x=54.0, y=58.0, scale_x=1.40, scale_y=1.40, seed=seed, layer=0, press_scale=0.95),
        Placement("creature", "归鸟", x=96.0, y=92.0, scale_x=1.55, scale_y=1.55, seed=seed, layer=0, press_scale=0.95),
        Placement("plant", "柳", x=142.0, y=42.0, scale_x=1.35, scale_y=1.45, seed=seed, layer=1, press_scale=0.95),
        Placement("ground", "小亭", x=52.0, y=195.0, scale_x=1.35, scale_y=1.35, seed=seed, layer=1, press_scale=0.95),
        Placement("ground", "涟漪", x=95.0, y=250.0, scale_x=1.90, scale_y=1.50, seed=seed, layer=1, press_scale=0.95),
        Placement("ground", "小舟", x=76.0, y=306.0, scale_x=1.60, scale_y=1.55, seed=seed, layer=2, press_scale=1.0),
        Placement("plant", "竹", x=138.0, y=334.0, scale_x=1.15, scale_y=1.25, seed=seed, layer=2, grounded_y=334.0, press_scale=1.0),
        Placement("ground", "石", x=122.0, y=334.0, scale_x=1.40, scale_y=1.30, seed=seed, layer=2, grounded_y=334.0, press_scale=1.0),
    ]
    return Scene(
        spec=SCROLL_V,
        placements=placements,
        flat=flat,
        seal_name=seal,
        seal_pos_mm=(22.0, 316.0, 14.0),
        title="立轴 · 溪山清远",
    )


def make_scroll_horizontal_scene(seed: int = 1, flat: bool = False, seal: str | None = "青云直上") -> Scene:
    """横幅手卷示范《烟波泛舟卷》(380×150 mm)."""
    placements = [
        Placement("sky", "朝霞", x=58.0, y=42.0, scale_x=1.30, scale_y=1.25, seed=seed, layer=0, press_scale=0.95),
        Placement("sky", "流云", x=128.0, y=44.0, scale_x=1.45, scale_y=1.15, seed=seed, layer=0, press_scale=0.95),
        Placement("ground", "小舟", x=76.0, y=126.0, scale_x=1.35, scale_y=1.35, seed=seed, layer=1, press_scale=0.95),
        Placement("ground", "涟漪", x=142.0, y=132.0, scale_x=1.55, scale_y=1.20, seed=seed, layer=1, press_scale=0.90),
        Placement("creature", "燕子", x=190.0, y=62.0, scale_x=1.30, scale_y=1.30, seed=seed, layer=2, press_scale=0.95),
        Placement("ground", "小桥", x=212.0, y=132.0, scale_x=1.35, scale_y=1.30, seed=seed, layer=2, grounded_y=132.0, press_scale=0.95),
        Placement("ground", "茅屋", x=286.0, y=132.0, scale_x=1.35, scale_y=1.30, seed=seed, layer=2, grounded_y=132.0, press_scale=0.95),
        Placement("plant", "梅", x=336.0, y=132.0, scale_x=0.95, scale_y=0.80, seed=seed, layer=2, grounded_y=132.0, press_scale=0.95),
        Placement("ground", "石", x=316.0, y=132.0, scale_x=1.15, scale_y=1.10, seed=seed, layer=2, grounded_y=132.0, press_scale=0.95),
    ]
    return Scene(
        spec=SCROLL_H,
        placements=placements,
        flat=flat,
        seal_name=seal,
        seal_pos_mm=(26.0, 114.0, 13.0),
        title="横幅 · 烟波泛舟卷",
    )


PRESET_FACTORIES = {
    "bookmark_classic": ("书签 · 夕阳竹燕舟", make_bookmark_scene),
    "square": ("斗方 · 松石清音", make_square_scene),
    "scroll_v": ("立轴 · 溪山清远", make_scroll_vertical_scene),
    "scroll_h": ("横幅 · 烟波泛舟卷", make_scroll_horizontal_scene),
}


def build_preset(name: str, seed: int = 1, flat: bool = False, seal: str | None = None) -> Scene:
    key = name.strip().lower()
    if key not in PRESET_FACTORIES:
        raise KeyError(f"Unknown preset: {name!r}")
    _, fn = PRESET_FACTORIES[key]
    if seal is not None:
        return fn(seed=seed, flat=flat, seal=seal)
    return fn(seed=seed, flat=flat)
