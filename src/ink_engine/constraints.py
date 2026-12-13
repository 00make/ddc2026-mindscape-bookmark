"""Strict physical safety & ink-budget constraints for real brush robotics."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

from .brush import DAVINCI_NO4, BrushSpec, BrushStroke, brush_footprint
from .palette import PIGMENTS, TONE_DENSITY


@dataclass(frozen=True)
class SafeCanvasArea:
    """Physical canvas dimensions and forbidden zones (margins, clamp, lanyard hole)."""

    w_mm: float
    h_mm: float
    box_mm: tuple[float, float, float, float] | None = None
    hole: tuple[float, float, float] | None = None   # (cx, cy, keep_out_radius)
    clamp_mm: float = 0.0

    def in_box(self, p: tuple[float, float], pad: float = 0.0) -> bool:
        if not self.box_mm:
            return pad <= p[0] <= self.w_mm - pad and pad <= p[1] <= self.h_mm - pad
        x0, y0, x1, y1 = self.box_mm
        return x0 + pad <= p[0] <= x1 - pad and y0 + pad <= p[1] <= y1 - pad

    def in_hole(self, p: tuple[float, float], pad: float = 0.0) -> bool:
        return bool(self.hole) and math.dist(p, self.hole[:2]) < self.hole[2] + pad

    def in_clamp(self, p: tuple[float, float], pad: float = 0.0) -> bool:
        return self.clamp_mm > 0.0 and p[1] >= (self.h_mm - self.clamp_mm - pad)


def guard_strokes(
    strokes: list[BrushStroke],
    area: SafeCanvasArea,
    spec: BrushSpec = DAVINCI_NO4,
) -> list[BrushStroke]:
    """Clip strokes against safe margins, clamp region, and lanyard hole (accounting for brush half-width)."""
    out: list[BrushStroke] = []
    for st in strokes:
        if len(st.pts) < 2:
            continue
        tilts = [float(st.tilt)] * len(st.pts) if isinstance(st.tilt, (int, float)) else list(st.tilt)
        az_list = list(st.azimuth) if isinstance(st.azimuth, list) else None

        run_idx: list[int] = []
        first_seg = True
        for i, (p, w, ti) in enumerate(zip(st.pts, st.press, tilts)):
            maj, _ = brush_footprint(w, ti, spec)
            r = maj * 0.5
            ok = area.in_box(p, r) and not area.in_hole(p, r) and not area.in_clamp(p, r)
            if ok:
                run_idx.append(i)
            else:
                if len(run_idx) >= 2:
                    sub = _slice_stroke(st, run_idx, keep_dip=first_seg, az_list=az_list)
                    out.append(sub)
                    first_seg = False
                run_idx = []
        if len(run_idx) >= 2:
            out.append(_slice_stroke(st, run_idx, keep_dip=first_seg, az_list=az_list))
    return out


def _slice_stroke(
    st: BrushStroke,
    indices: list[int],
    keep_dip: bool,
    az_list: list[float] | None,
) -> BrushStroke:
    s2 = copy.copy(st)
    s2.pts = [st.pts[i] for i in indices]
    s2.press = [st.press[i] for i in indices]
    if isinstance(st.tilt, list):
        s2.tilt = [st.tilt[i] for i in indices]
    if az_list is not None:
        s2.azimuth = [az_list[i] for i in indices]
    if not keep_dip:
        s2.dip = False
    return s2


def enforce_ink_budget(strokes: list[BrushStroke], threshold_ratio: float = 0.92) -> list[BrushStroke]:
    """Ensure long same-color sequences re-dip before the brush runs completely dry."""
    out: list[BrushStroke] = []
    used_since_dip = 0.0
    prev_paint: str | None = None
    for st in strokes:
        s2 = copy.copy(st)
        if s2.paint != prev_paint:
            s2.dip = True
        if s2.dip:
            used_since_dip = 0.0
        L = s2.length_mm()
        if used_since_dip + L > s2.reach * threshold_ratio and not s2.dip:
            s2.dip = True
            used_since_dip = 0.0
        used_since_dip += L
        prev_paint = s2.paint
        out.append(s2)
    return out


def validate_strokes(
    strokes: list[BrushStroke],
    area: SafeCanvasArea,
    spec: BrushSpec = DAVINCI_NO4,
    tol_mm: float = 0.05,
) -> list[str]:
    """Verify every stroke obeys hard robot kinematics, safety bounds, and schema invariants."""
    errors: list[str] = []
    for idx, st in enumerate(strokes):
        if len(st.pts) < 2:
            errors.append(f"stroke[{idx}] has fewer than 2 points")
            continue
        if len(st.pts) != len(st.press):
            errors.append(f"stroke[{idx}] pts/press length mismatch ({len(st.pts)} vs {len(st.press)})")
        if st.paint not in PIGMENTS:
            errors.append(f"stroke[{idx}] unknown paint {st.paint!r}")
        if st.tone not in TONE_DENSITY:
            errors.append(f"stroke[{idx}] unknown tone {st.tone!r}")
        tilts = [float(st.tilt)] * len(st.pts) if isinstance(st.tilt, (int, float)) else list(st.tilt)
        for p_i, ((x, y), pr, ti) in enumerate(zip(st.pts, st.press, tilts)):
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(pr) and math.isfinite(ti)):
                errors.append(f"stroke[{idx}][{p_i}] non-finite coordinate/pressure")
                break
            if not (0.0 <= pr <= 1.0):
                errors.append(f"stroke[{idx}][{p_i}] press {pr} out of [0,1]")
                break
            if not (0.0 <= ti <= 1.0):
                errors.append(f"stroke[{idx}][{p_i}] tilt {ti} out of [0,1]")
                break
            maj, _ = brush_footprint(pr, ti, spec)
            r = max(0.0, maj * 0.5 - tol_mm)
            if not area.in_box((x, y), r):
                errors.append(f"stroke[{idx}][{p_i}] ({x},{y}) r={r:.2f} violates safe box {area.box_mm}")
                break
            if area.in_hole((x, y), r):
                errors.append(f"stroke[{idx}][{p_i}] ({x},{y}) violates hole {area.hole}")
                break
            if area.in_clamp((x, y), r):
                errors.append(f"stroke[{idx}][{p_i}] ({x},{y}) violates clamp {area.clamp_mm}")
                break
    return errors
