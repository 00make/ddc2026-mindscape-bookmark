"""Local-coordinate transforms, motif style options, and shared placement helpers."""
from __future__ import annotations

import math
from dataclasses import dataclass

from ink_engine.brush import BrushStroke


@dataclass(frozen=True)
class Transform2D:
    """2D affine placement mapping motif-local mm coordinates onto canvas mm coordinates."""

    x: float = 0.0
    y: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    rot_deg: float = 0.0
    flip_x: bool = False

    def apply_pt(self, p: tuple[float, float]) -> tuple[float, float]:
        lx = (-p[0] if self.flip_x else p[0]) * self.scale_x
        ly = p[1] * self.scale_y
        if abs(self.rot_deg) > 1e-6:
            a = math.radians(self.rot_deg)
            ca, sa = math.cos(a), math.sin(a)
            lx, ly = lx * ca - ly * sa, lx * sa + ly * ca
        return (self.x + lx, self.y + ly)

    def apply_strokes(
        self,
        strokes: list[BrushStroke],
        press_scale: float | None = None,
        reach_scale: float | None = None,
        layer: int | None = None,
    ) -> list[BrushStroke]:
        avg_s = 0.5 * (abs(self.scale_x) + abs(self.scale_y))
        if press_scale is None:
            # Keep brush pressure legible even when motifs scale moderately
            press_scale = 0.45 + 0.55 * min(1.5, avg_s) if abs(avg_s - 1.0) > 1e-4 else 1.0
        if reach_scale is None:
            reach_scale = max(0.35, avg_s)
        out: list[BrushStroke] = []
        for st in strokes:
            s2 = st.transformed(
                self.apply_pt,
                scale_press=press_scale,
                scale_reach=reach_scale,
                rot_deg=self.rot_deg,
                flip_x=self.flip_x,
            )
            if layer is not None:
                s2.layer = int(layer)
            out.append(s2)
        return out


@dataclass(frozen=True)
class MotifStyle:
    """Style knobs passed into motif generators (no global mutable state)."""

    flat: bool = False
    paint_override: str | None = None
    wind: float = 22.0
    detail_scale: float = 1.0
    sway: float = 1.0
    skip: tuple[int, ...] = ()
    dot_scale: float = 1.0
    spread: float = 1.0
    small: float = 1.0


def tag_strokes(strokes: list[BrushStroke], tag: str, layer: int = 0) -> list[BrushStroke]:
    """Attach category/motif tag and depth layer to every stroke."""
    for s in strokes:
        s.tag = tag
        s.layer = layer
    return strokes


def root_to_y(strokes: list[BrushStroke], target_bottom_y: float = 0.0) -> list[BrushStroke]:
    """Shift a motif vertically so its lowest ink edge (including brush half-width) lands on `target_bottom_y`."""
    from ink_engine.brush import brush_footprint

    if not strokes:
        return strokes
    low = -1e9
    for st in strokes:
        tilts = [float(st.tilt)] * len(st.pts) if isinstance(st.tilt, (int, float)) else st.tilt
        for p, w, ti in zip(st.pts, st.press, tilts):
            maj, _ = brush_footprint(w, ti)
            low = max(low, p[1] + maj * 0.5)
    dy = target_bottom_y - low
    for st in strokes:
        st.pts = [(round(x, 2), round(y + dy, 2)) for x, y in st.pts]
    return strokes
