"""Brush specification, trajectory IR (`BrushStroke`), and calligraphy curve helpers.

Every visible mark on the painting must originate from a physically executable
`BrushStroke` with millimeter coordinates, normalized pressure [0, 1], center/side
brush tilt [0, 1], azimuth, and ink/water budgets.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class BrushSpec:
    """Physical geometry parameters of a round-tipped watercolor/calligraphy brush."""

    name: str
    tip_mm: float
    belly_mm: float
    max_tilt_aspect: float = 3.2
    min_width_mm: float = 0.30


DAVINCI_NO4 = BrushSpec(
    name="Da Vinci #4 Round",
    tip_mm=0.35,
    belly_mm=4.40,
    max_tilt_aspect=3.2,
    min_width_mm=0.30,
)

# Single versatile long-tip mixed-hair landscape brush (长锋大兼毫: 笔锋0.65mm, 笔腹14.5mm, 卧笔侧锋宽达30mm+)
SHANSHUI_JIANHAO = BrushSpec(
    name="Shanshui Long-Tip Jianhao (Single-Brush)",
    tip_mm=0.65,
    belly_mm=14.50,
    max_tilt_aspect=4.2,
    min_width_mm=0.55,
)


def brush_width(press: float, spec: BrushSpec = DAVINCI_NO4) -> float:
    """Compute center-brush circular footprint diameter (mm) from pressure [0, 1]."""
    p = max(0.0, min(1.0, float(press)))
    return spec.tip_mm + spec.belly_mm * p


def brush_footprint(press: float, tilt: float = 0.0, spec: BrushSpec = DAVINCI_NO4) -> tuple[float, float]:
    """Return elliptical footprint `(major_mm, minor_mm)` given pressure and brush tilt.

    `tilt = 0` gives a circular upright center-tip (`中锋`);
    `tilt -> 1` elongates along the brush-belly axis (`侧锋/卧笔`) while slightly narrowing minor width.
    """
    w = brush_width(press, spec)
    t = max(0.0, min(1.0, float(tilt)))
    if t <= 1e-4:
        return (w, w)
    aspect = 1.0 + (spec.max_tilt_aspect - 1.0) * (t ** 1.15) * (0.35 + 0.65 * max(0.0, min(1.0, float(press))))
    major = w * math.sqrt(aspect)
    minor = max(spec.min_width_mm, w / (aspect ** 0.35))
    return (major, minor)


def _expand_scalar_or_seq(val: float | Sequence[float], n: int) -> list[float]:
    if isinstance(val, (int, float)):
        return [float(val)] * n
    seq = [float(v) for v in val]
    if len(seq) == n:
        return seq
    if len(seq) == 0:
        return [0.0] * n
    xs = np.linspace(0.0, 1.0, len(seq))
    xi = np.linspace(0.0, 1.0, n)
    return [float(v) for v in np.interp(xi, xs, seq)]


@dataclass
class BrushStroke:
    """Physically executable single brush trajectory on paper."""

    pts: list[tuple[float, float]]
    press: list[float]
    paint: str
    tone: str = "dense"
    tilt: float | list[float] = 0.0
    azimuth: float | list[float] | None = None
    water: float = 0.0
    reach: float = 70.0
    load: float = 1.0
    dip: bool = True
    solid: bool = False
    tag: str = ""
    layer: int = 0
    wash_before: bool = False

    def __post_init__(self) -> None:
        self.pts = [(float(p[0]), float(p[1])) for p in self.pts]
        self.press = [max(0.0, min(1.0, float(v))) for v in self.press]
        if len(self.pts) != len(self.press) and len(self.pts) > 0:
            self.press = _expand_scalar_or_seq(self.press, len(self.pts))
        self.water = max(0.0, min(1.5, float(self.water)))
        self.reach = max(1.0, float(self.reach))
        self.load = max(0.05, min(1.0, float(self.load)))

    @property
    def soft(self) -> float:
        """Backward-compatible alias for `water`."""
        return self.water

    @soft.setter
    def soft(self, value: float) -> None:
        self.water = max(0.0, min(1.5, float(value)))

    def length_mm(self) -> float:
        """Total polyline arc length in millimeters."""
        if len(self.pts) < 2:
            return 0.0
        return sum(math.dist(a, b) for a, b in zip(self.pts, self.pts[1:]))

    def max_tilt(self) -> float:
        if isinstance(self.tilt, (int, float)):
            return float(self.tilt)
        return max((float(v) for v in self.tilt), default=0.0)

    def max_half_width(self, spec: BrushSpec = DAVINCI_NO4) -> float:
        """Conservative bounding half-width (mm) over all points."""
        if not self.press:
            return spec.tip_mm * 0.5
        tilts = _expand_scalar_or_seq(self.tilt, len(self.press))
        return max(brush_footprint(p, t, spec)[0] * 0.5 for p, t in zip(self.press, tilts))

    def is_reversible(self, tol: float = 0.08) -> bool:
        """Check whether the stroke can be executed in reverse without ruining brush tip dynamics."""
        if len(self.press) < 2:
            return False
        if abs(float(self.press[0]) - float(self.press[-1])) >= float(tol):
            return False
        # Asymmetric side-brush with explicit azimuth is direction-sensitive
        if self.max_tilt() > 0.25 and self.azimuth is not None:
            return False
        return True

    def reversed_copy(self) -> BrushStroke:
        """Return a shallow copy with reversed trajectory and per-point profiles."""
        s2 = copy.copy(self)
        s2.pts = list(self.pts[::-1])
        s2.press = list(self.press[::-1])
        if isinstance(self.tilt, list):
            s2.tilt = list(self.tilt[::-1])
        if isinstance(self.azimuth, list):
            s2.azimuth = list(self.azimuth[::-1])
        return s2

    def transformed(
        self,
        fn_pt: Callable[[tuple[float, float]], tuple[float, float]],
        scale_press: float = 1.0,
        scale_reach: float = 1.0,
        rot_deg: float = 0.0,
        flip_x: bool = False,
    ) -> BrushStroke:
        """Return a transformed copy of this stroke in new canvas coordinates."""
        s2 = copy.copy(self)
        s2.pts = [(round(nx, 2), round(ny, 2)) for nx, ny in (fn_pt(p) for p in self.pts)]
        if scale_press != 1.0:
            s2.press = [round(max(0.0, min(1.0, p * scale_press)), 3) for p in self.press]
        else:
            s2.press = list(self.press)
        if isinstance(self.tilt, list):
            s2.tilt = list(self.tilt)
        if self.azimuth is not None:
            def _xform_az(a: float) -> float:
                na = (180.0 - a) if flip_x else a
                return (na + rot_deg) % 360.0
            if isinstance(self.azimuth, (int, float)):
                s2.azimuth = round(_xform_az(float(self.azimuth)), 2)
            else:
                s2.azimuth = [round(_xform_az(float(a)), 2) for a in self.azimuth]
        if scale_reach != 1.0:
            s2.reach = max(2.0, round(self.reach * scale_reach, 2))
        return s2

    def to_dict(self) -> dict:
        """Serialize to JSON-ready robot trajectory dictionary."""
        d = {
            "paint": self.paint,
            "tone": self.tone,
            "dip": bool(self.dip),
            "wash_before": bool(self.wash_before),
            "water": round(self.water, 3),
            "reach": round(self.reach, 2),
            "load": round(self.load, 3),
            "solid": bool(self.solid),
            "tag": self.tag,
            "layer": int(self.layer),
            "pts": [[round(x, 2), round(y, 2)] for x, y in self.pts],
            "press": [round(p, 3) for p in self.press],
            "tilt": (
                round(float(self.tilt), 3)
                if isinstance(self.tilt, (int, float))
                else [round(float(v), 3) for v in self.tilt]
            ),
        }
        if self.azimuth is not None:
            d["azimuth"] = (
                round(float(self.azimuth), 2)
                if isinstance(self.azimuth, (int, float))
                else [round(float(v), 2) for v in self.azimuth]
            )
        return d


# ---------------------------------------------------------------- Geometry helpers
def chaikin(pts: Sequence[tuple[float, float]], n: int = 2) -> list[tuple[float, float]]:
    """Corner-cutting curve smoothing."""
    out = [tuple(p) for p in pts]
    for _ in range(n):
        if len(out) < 3:
            break
        nxt = [out[0]]
        for a, b in zip(out, out[1:]):
            nxt.append((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]))
            nxt.append((0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))
        nxt.append(out[-1])
        out = nxt
    return out


def resample(pts: Sequence[tuple[float, float]], step: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly arc-length resample polyline points, returning `(pts_arr, cumulative_s)`."""
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    if len(arr) == 1:
        return arr[:1], np.array([0.0], dtype=np.float64)
    seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return arr[:1], np.array([0.0], dtype=np.float64)
    n = max(2, int(s[-1] / max(1e-3, step)) + 1)
    si = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(si, s, arr[:, 0]), np.interp(si, s, arr[:, 1])], axis=1), si


def cubic(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    n: int = 30,
) -> list[tuple[float, float]]:
    """Sample a cubic Bezier curve into `n` points."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    a, b, c, d = map(lambda q: np.asarray(q, dtype=np.float64), (p0, p1, p2, p3))
    pts = (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t ** 3 * d
    return [(float(x), float(y)) for x, y in pts]


def quad(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    n: int = 24,
) -> list[tuple[float, float]]:
    """Sample a quadratic Bezier curve into `n` points."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    a, b, c = map(lambda q: np.asarray(q, dtype=np.float64), (p0, p1, p2))
    pts = (1 - t) ** 2 * a + 2 * (1 - t) * t * b + t * t * c
    return [(float(x), float(y)) for x, y in pts]


def polar(p: tuple[float, float], deg: float, r: float) -> tuple[float, float]:
    """Offset point `p` by distance `r` at angle `deg` (degrees, +y down)."""
    a = math.radians(deg)
    return (p[0] + r * math.cos(a), p[1] + r * math.sin(a))


def rotate_pt(p: tuple[float, float], center: tuple[float, float], deg: float) -> tuple[float, float]:
    """Rotate `p` around `center` by `deg` degrees."""
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    dx, dy = p[0] - center[0], p[1] - center[1]
    return (center[0] + dx * ca - dy * sa, center[1] + dx * sa + dy * ca)


# ---------------------------------------------------------------- Calligraphy pressure profiles
def prof_leaf(peak: float = 0.7, at: float = 0.3, p0: float = 0.1, tip: float = 1.4) -> Callable[[float], float]:
    """Bamboo/orchid leaf stroke: light entry -> press -> slow lift to sharp tip."""
    def f(t: float) -> float:
        if t < at:
            return p0 + (peak - p0) * math.sin(math.pi / 2.0 * t / max(1e-4, at))
        return peak * max(0.0, math.cos(math.pi / 2.0 * min(1.0, (t - at) / max(1e-4, 1.0 - at)))) ** tip
    return f


def prof_bone(base: float = 0.8, bulge: float = 0.2) -> Callable[[float], float]:
    """Bamboo internode: slightly heavier concealed ends, uniform middle."""
    return lambda t: min(1.0, base * (1.0 + bulge * abs(2.0 * t - 1.0) ** 4))


def prof_line(p_start: float, p_end: float, tail: float = 0.0) -> Callable[[float], float]:
    """Linear pressure transition with optional sharp tail lift."""
    def f(t: float) -> float:
        p = p_start + (p_end - p_start) * t
        if tail and t > 1.0 - tail:
            p *= max(0.05, (1.0 - t) / tail)
        return p
    return f


def prof_orchid(turn: float = 0.58) -> Callable[[float], float]:
    """Orchid leaf ('mantis belly'): thin start -> swell -> narrow inflection -> swell -> tip."""
    def f(t: float) -> float:
        p = 0.08 + 0.30 * math.sin(math.pi * min(1.0, t / 0.9)) ** 0.7
        p *= 1.0 - 0.50 * math.exp(-((t - turn) / 0.07) ** 2)
        if t > 0.85:
            p *= max(0.0, (1.0 - t) / 0.15) ** 0.8
        return p
    return f


def prof_cun(peak: float = 0.75, dry_tail: float = 0.30) -> Callable[[float], float]:
    """Side-brush texture ('cun') profile: crisp start -> broad drag -> wispy release."""
    def f(t: float) -> float:
        if t < 0.14:
            return peak * (0.45 + 0.55 * (t / 0.14))
        if t < 1.0 - dry_tail:
            return peak * (1.0 - 0.18 * ((t - 0.14) / max(1e-4, 0.86 - dry_tail)))
        rem = max(0.0, (1.0 - t) / max(1e-4, dry_tail))
        return peak * 0.82 * (rem ** 1.35)
    return f


def make_stroke(
    pts: Sequence[tuple[float, float]],
    prof: Callable[[float], float],
    paint: str,
    smooth_passes: int = 2,
    **kw,
) -> BrushStroke:
    """Create a smoothed `BrushStroke` from control points and a pressure function `prof(t)`."""
    if "soft" in kw and "water" not in kw:
        kw["water"] = kw.pop("soft")
    else:
        kw.pop("soft", None)
    kw.pop("n", None)

    pts_out = chaikin(pts, smooth_passes) if (len(pts) > 2 and smooth_passes > 0) else [tuple(p) for p in pts]
    if len(pts_out) == 2:
        p0, p1 = np.asarray(pts_out[0], dtype=np.float64), np.asarray(pts_out[1], dtype=np.float64)
        pts_out = [(float(p0[0] + (p1[0] - p0[0]) * t), float(p0[1] + (p1[1] - p0[1]) * t))
                   for t in np.linspace(0.0, 1.0, 12)]
    elif len(pts_out) == 1:
        p0 = pts_out[0]
        pts_out = [p0, (p0[0] + 0.15, p0[1] + 0.15)]

    k = max(1, len(pts_out) - 1)
    press = [round(max(0.0, min(1.0, float(prof(i / k)))), 3) for i in range(k + 1)]
    clean_pts = [(round(float(x), 2), round(float(y), 2)) for x, y in pts_out]
    return BrushStroke(clean_pts, press, paint, **kw)
