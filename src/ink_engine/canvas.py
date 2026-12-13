"""Physical Xuan-paper and ink-water interaction canvas (`XuanCanvas`).

Key improvements over the legacy renderer:
1. Seamless 256x256 tileable procedural textures (paper grain, fiber anisotropy,
   pigment flow, 12-direction bristle streaks) -> >95% memory reduction on large scrolls.
2. Center-tip & side-brush elliptical footprints (`tilt` + `azimuth`) with realistic
   bristle splitting and paper-tooth dry-brush (`飞白`).
3. Active paper wetness field (`wetness`, `wet_rgb`, `wet_mass`) supporting capillary
   spread, wet-in-wet ink collision (`破墨/撞色`), coffee-ring edge settling, and
   time-driven evaporation during strokes and brush washes.
4. Supports both transparent dyes and semi-opaque mineral pigments (`朱砂`/`石青`/`石绿`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .brush import DAVINCI_NO4, BrushSpec, BrushStroke, brush_footprint, resample
from .palette import get_pigment, tone_density

TILE_SIZE = 256


def _periodic_noise(rng: np.random.Generator, size: int, freq: int) -> np.ndarray:
    """Generate seamless periodic value noise on a `size x size` grid."""
    small = rng.random((freq, freq), dtype=np.float32)
    # Pad periodically by 1 pixel on each side for seamless bicubic upsampling
    padded = np.pad(small, 1, mode="wrap")
    up = cv2.resize(
        padded,
        (size + 2 * (size // max(1, freq)), size + 2 * (size // max(1, freq))),
        interpolation=cv2.INTER_CUBIC,
    )
    pad_px = size // max(1, freq)
    crop = up[pad_px: pad_px + size, pad_px: pad_px + size]
    if crop.shape != (size, size):
        crop = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    return crop.astype(np.float32)


def _sample_tile(tile: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Tile-sample a 2D array over `[y0:y1, x0:x1]` in O(ROI) memory."""
    ys = np.arange(y0, y1) % TILE_SIZE
    xs = np.arange(x0, x1) % TILE_SIZE
    return tile[np.ix_(ys, xs)]


class _TileTextures:
    """Cached procedural 256x256 tileable Xuan-paper & bristle texture set."""

    def __init__(self, seed: int = 1) -> None:
        rng = np.random.default_rng(seed)
        T = TILE_SIZE
        # Multi-octave seamless paper fiber grain
        n2 = _periodic_noise(rng, T, 96)
        n5 = _periodic_noise(rng, T, 42)
        n14 = _periodic_noise(rng, T, 16)
        self.grain = (0.50 * n2 + 0.30 * n5 + 0.20 * n14) - 0.5

        # Capillary fiber edge roughness
        e6 = _periodic_noise(rng, T, 36)
        e18 = _periodic_noise(rng, T, 12)
        self.edge_n = (0.62 * e6 + 0.38 * e18) - 0.5

        # Macro pigment settling flow
        f30 = _periodic_noise(rng, T, 8)
        f70 = _periodic_noise(rng, T, 4)
        self.flow = (0.55 * f30 + 0.45 * f70) - 0.5

        # 12 directional bristle streak tiles with circular wrapping (no edge seams)
        base = rng.random((T, T), dtype=np.float32)
        self.streak: dict[int, np.ndarray] = {}
        for ang in range(0, 180, 15):
            k = np.zeros((37, 37), dtype=np.float32)
            c = 18
            dx, dy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            cv2.line(
                k,
                (int(round(c - dx * 18)), int(round(c - dy * 18))),
                (int(round(c + dx * 18)), int(round(c + dy * 18))),
                1.0,
                1,
            )
            ksum = float(k.sum())
            if ksum > 0:
                k /= ksum
            s = cv2.filter2D(base, -1, k, borderType=cv2.BORDER_WRAP)
            self.streak[ang] = ((s - float(s.mean())) / (float(s.std()) + 1e-6)).astype(np.float32)


def _expand_profile(val: float | list[float], n_ctrl: int, s: np.ndarray) -> np.ndarray:
    """Interpolate a scalar or per-control-point profile along arc length `s`."""
    if isinstance(val, (int, float)):
        return np.full(len(s), float(val), dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros(len(s), dtype=np.float64)
    if len(arr) == 1:
        return np.full(len(s), float(arr[0]), dtype=np.float64)
    s_max = float(s[-1]) if len(s) > 0 and s[-1] > 0 else 1.0
    return np.interp(s, np.linspace(0.0, s_max, len(arr)), arr)


@dataclass
class _PaperConfig:
    color: tuple[float, float, float] = (0.955, 0.930, 0.875)
    evap_per_sec: float = 0.055  # ~18s full drying time


class XuanCanvas:
    """Physical Xuan-paper & multi-brush ink simulator."""

    def __init__(
        self,
        w_mm: float,
        h_mm: float,
        px_per_mm: float = 16.0,
        paper: tuple[float, float, float] = (0.955, 0.930, 0.875),
        seed: int = 1,
        spec: BrushSpec = DAVINCI_NO4,
    ) -> None:
        self.w_mm = float(w_mm)
        self.h_mm = float(h_mm)
        self.px_per_mm = float(px_per_mm)
        self.W = max(16, int(round(self.w_mm * self.px_per_mm)))
        self.H = max(16, int(round(self.h_mm * self.px_per_mm)))
        self.paper_cfg = _PaperConfig(color=paper)
        self.spec = spec
        self.tex = _TileTextures(seed=seed)

        # Base paper image modulated by tileable fiber grain
        ys = np.arange(self.H) % TILE_SIZE
        xs = np.arange(self.W) % TILE_SIZE
        grain_full = self.tex.grain[np.ix_(ys, xs)]
        self.dry_rgb = np.ones((self.H, self.W, 3), dtype=np.float32) * np.asarray(paper, dtype=np.float32)
        self.dry_rgb *= (1.0 + 0.032 * grain_full[..., None])

        # Active wet layer (for capillary spread, wet-in-wet collision & drying)
        self.wetness = np.zeros((self.H, self.W), dtype=np.float32)
        self.wet_mass = np.zeros((self.H, self.W), dtype=np.float32)
        self.wet_rgb = np.zeros((self.H, self.W, 3), dtype=np.float32)
        self.wet_opacity = np.zeros((self.H, self.W), dtype=np.float32)
        self._active_wet_bbox: tuple[int, int, int, int] | None = None

        # Recorded physical strokes
        self.strokes: list[BrushStroke] = []
        self._guide_rgb: np.ndarray | None = None

    @property
    def img(self) -> np.ndarray:
        """Composite current dry + wet layers as float32 RGB [0, 1]."""
        if self._active_wet_bbox is None:
            return self.dry_rgb
        out = self.dry_rgb.copy()
        y0, y1, x0, x1 = self._active_wet_bbox
        sl = (slice(y0, y1), slice(x0, x1))
        m = np.clip(self.wet_mass[sl], 0.0, 1.0)[..., None]
        if float(m.max()) > 1e-4:
            out[sl] = self._composite_pigment(out[sl], self.wet_rgb[sl], m, self.wet_opacity[sl][..., None])
        return out

    @staticmethod
    def _composite_pigment(
        base_rgb: np.ndarray,
        pig_rgb: np.ndarray,
        mass: np.ndarray,
        opacity: np.ndarray,
    ) -> np.ndarray:
        """Blend transparent dye (multiplicative) and semi-opaque mineral pigment."""
        trans = base_rgb * (1.0 - mass * (1.0 - pig_rgb))
        cover = base_rgb * (1.0 - mass) + pig_rgb * mass
        return trans * (1.0 - opacity) + cover * opacity

    def _expand_wet_bbox(self, y0: int, y1: int, x0: int, x1: int) -> None:
        if self._active_wet_bbox is None:
            self._active_wet_bbox = (y0, y1, x0, x1)
        else:
            ay0, ay1, ax0, ax1 = self._active_wet_bbox
            self._active_wet_bbox = (min(ay0, y0), max(ay1, y1), min(ax0, x0), max(ax1, x1))

    def _commit_wet_region(self, sl: tuple[slice, slice], fraction: np.ndarray) -> None:
        """Fix a fraction [0..1] of wet pigment permanently onto `dry_rgb`."""
        wm = self.wet_mass[sl]
        deposit = np.clip(wm * fraction, 0.0, 1.0)
        if float(deposit.max()) <= 1e-5:
            return
        self.dry_rgb[sl] = self._composite_pigment(
            self.dry_rgb[sl],
            self.wet_rgb[sl],
            deposit[..., None],
            self.wet_opacity[sl][..., None],
        )
        self.wet_mass[sl] = np.maximum(0.0, wm - deposit)

    def evaporate(self, dt_sec: float = 1.0) -> None:
        """Advance paper drying over active wet areas by `dt_sec` seconds."""
        if self._active_wet_bbox is None or dt_sec <= 0.0:
            return
        y0, y1, x0, x1 = self._active_wet_bbox
        sl = (slice(y0, y1), slice(x0, x1))
        w = self.wetness[sl]
        dw = float(self.paper_cfg.evap_per_sec * dt_sec)
        w_new = np.maximum(0.0, w - dw)

        # Portion that dries out settles into the dry layer
        prev_pos = w > 1e-4
        frac = np.zeros_like(w)
        # Gradual settling proportional to moisture loss; remaining mass commits fully when w_new == 0
        ratio = np.where(prev_pos, np.clip((w - w_new) / np.maximum(w, 1e-5), 0.0, 1.0), 0.0)
        frac = np.where(w_new <= 1e-3, 1.0, ratio * 0.72)
        self._commit_wet_region(sl, frac)
        self.wetness[sl] = w_new

        if float(w_new.max()) <= 1e-3 and float(self.wet_mass[sl].max()) <= 1e-4:
            self.wetness[sl] = 0.0
            self.wet_mass[sl] = 0.0
            self.wet_rgb[sl] = 0.0
            self.wet_opacity[sl] = 0.0
            self._active_wet_bbox = None

    def dry_all(self) -> None:
        """Force all remaining wet pigment to dry onto the paper."""
        if self._active_wet_bbox is None:
            return
        y0, y1, x0, x1 = self._active_wet_bbox
        sl = (slice(y0, y1), slice(x0, x1))
        self._commit_wet_region(sl, np.ones_like(self.wet_mass[sl]))
        self.wetness[sl] = 0.0
        self.wet_mass[sl] = 0.0
        self.wet_rgb[sl] = 0.0
        self.wet_opacity[sl] = 0.0
        self._active_wet_bbox = None

    def paint(self, st: BrushStroke, dt_after: float | None = None) -> None:
        """Execute a single `BrushStroke` onto the paper with physical brush & wetness simulation."""
        self.strokes.append(st)
        if len(st.pts) < 1:
            return
        if st.wash_before:
            # Washing the brush takes ~20s, allowing existing wet areas to dry naturally
            self.evaporate(20.0)

        step_mm = max(0.06, 0.45 / max(1.0, self.px_per_mm))
        pts, s = resample(st.pts, step=step_mm)
        if len(pts) == 0:
            return

        press = _expand_profile(st.press, len(st.pts), s)
        tilts = _expand_profile(st.tilt, len(st.pts), s)

        # Tangents along trajectory
        if len(pts) >= 2:
            diffs = np.gradient(pts, axis=0)
            tangents_deg = np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0]))
        else:
            tangents_deg = np.zeros(1, dtype=np.float64)

        if st.azimuth is None:
            az_deg = tangents_deg
        else:
            az_deg = _expand_profile(st.azimuth, len(st.pts), s)

        footprints = [brush_footprint(float(p), float(t), self.spec) for p, t in zip(press, tilts)]
        max_r_mm = max((maj * 0.5 for maj, _ in footprints), default=1.0)
        wet_bleed_mm = 0.35 + st.water * (1.2 + 7.5 * (max(0.0, st.water - 0.45) ** 1.35))
        pad_mm = max_r_mm + 2.5 + wet_bleed_mm * 2.6
        px = self.px_per_mm

        x0 = max(0, int(math.floor((float(pts[:, 0].min()) - pad_mm) * px)))
        x1 = min(self.W, int(math.ceil((float(pts[:, 0].max()) + pad_mm) * px)))
        y0 = max(0, int(math.floor((float(pts[:, 1].min()) - pad_mm) * px)))
        y1 = min(self.H, int(math.ceil((float(pts[:, 1].max()) + pad_mm) * px)))
        if x1 <= x0 or y1 <= y0:
            return

        h, w = y1 - y0, x1 - x0
        mask = np.zeros((h, w), dtype=np.float32)
        smap = np.zeros((h, w), dtype=np.float32)
        tilt_map = np.zeros((h, w), dtype=np.float32)

        shift = 4  # 1/16 subpixel precision for cv2
        scale_sub = 1 << shift
        for (x, y), (maj, minr), ang_d, si, ti in zip(pts, footprints, az_deg, s, tilts):
            cx = int(round((x * px - x0) * scale_sub))
            cy = int(round((y * px - y0) * scale_sub))
            ax_maj = max(1, int(round(maj * 0.5 * px * scale_sub)))
            ax_min = max(1, int(round(minr * 0.5 * px * scale_sub)))
            cv2.ellipse(mask, (cx, cy), (ax_maj, ax_min), float(ang_d), 0.0, 360.0, 1.0, -1, cv2.LINE_AA, shift)
            cv2.ellipse(smap, (cx, cy), (ax_maj, ax_min), float(ang_d), 0.0, 360.0, float(si), -1, cv2.LINE_8, shift)
            if ti > 0.05:
                cv2.ellipse(
                    tilt_map, (cx, cy), (ax_maj, ax_min), float(ang_d), 0.0, 360.0, float(ti), -1, cv2.LINE_8, shift
                )

        if float(mask.max()) <= 1e-4:
            return

        grain = _sample_tile(self.tex.grain, y0, y1, x0, x1)
        edge_n = _sample_tile(self.tex.edge_n, y0, y1, x0, x1)
        flow = _sample_tile(self.tex.flow, y0, y1, x0, x1)
        sl = (slice(y0, y1), slice(x0, x1))

        # Local wetness boost from already-wet paper under this ROI
        local_wet = self.wetness[sl]
        eff_water = float(st.water) + 0.45 * float(np.mean(local_wet[mask > 0.1])) if float(local_wet.max()) > 0.02 else float(st.water)

        # 1. Organic capillary edge & physical millimeter-scaled wet wash feathering
        wet_bleed_mm = 0.25 + eff_water * (0.85 + 6.8 * (max(0.0, eff_water - 0.45) ** 1.35))
        blur_sigma = max(0.35, wet_bleed_mm * px)
        m_blur = cv2.GaussianBlur(mask, (0, 0), blur_sigma) if blur_sigma > 0.12 else mask.copy()
        support = np.clip(m_blur * (10.0 / (1.0 + 1.2 * eff_water)), 0.0, 1.0)
        sharpness = 3.0 / (1.0 + 2.0 * eff_water)
        m_crisp = np.clip((m_blur + 0.22 * edge_n / (1.0 + 1.5 * eff_water) - 0.5) * sharpness + 0.5, 0.0, 1.0) * support
        # Smooth transition to silky wet-ink mist washes for water > 0.48
        feather = max(0.0, min(1.0, (eff_water - 0.45) / 0.40))
        m_soft = np.clip(m_blur * (1.0 + 0.12 * edge_n), 0.0, 1.0)
        m = m_crisp * (1.0 - feather) + m_soft * feather

        # 2. Ink load depletion -> dry-brush flying white (`飞白`) & dry/semi-dry side-brush bristle splits
        load_map = np.clip(st.load - smap / max(1.0, st.reach), 0.0, 1.0)
        dry_load = np.clip((0.46 - load_map) / 0.46, 0.0, 1.0) * np.clip((0.85 - eff_water) / 0.50, 0.0, 1.0)
        # Wet side-brush washes (water >= 0.55) glide smoothly without dry scratchy bristle splitting
        side_dry = (
            np.clip((tilt_map - 0.22) / 0.78, 0.0, 1.0)
            * 0.65
            * np.clip((0.55 - eff_water) / 0.40, 0.0, 1.0)
        )
        dry = np.clip(np.maximum(dry_load, dry_load * 0.5 + side_dry), 0.0, 1.0) * (mask > 0.01)

        if float(dry.max()) > 0.01:
            if len(pts) >= 2:
                dvec = pts[-1] - pts[0]
                ang_dom = int(round(math.degrees(math.atan2(dvec[1], dvec[0])) % 180.0 / 15.0)) * 15 % 180
            else:
                ang_dom = 0
            stk = _sample_tile(self.tex.streak[ang_dom], y0, y1, x0, x1)
            # Combine directional bristle streaks with paper tooth (`grain` peaks catch ink)
            tooth = stk * 0.75 + grain * 1.15
            keep = np.clip((tooth - (dry * 2.45 - 1.25)) * 2.1, 0.0, 1.0)
            m = m * (1.0 - dry + dry * keep)

        # 3. Coffee-ring edge settling (stronger on crisp/semi-dry strokes)
        inner_sigma = max(0.3, 0.30 * px * (1.0 + eff_water))
        inner = cv2.GaussianBlur(m, (0, 0), inner_sigma)
        edge = np.clip(m - inner, 0.0, 1.0)

        pig = get_pigment(st.paint)
        base_tone = tone_density(st.tone)
        dens = m * base_tone * (0.76 + 0.24 * load_map)
        # Subtle watercolor edge settling (avoids hollow dark worm outlines on overlapping ink masses)
        dens *= (1.0 + 0.38 * max(0.0, 1.0 - 1.8 * eff_water) * edge)
        dens *= (1.0 + 0.28 * flow) * (1.0 + (0.16 + 0.26 * pig.granulation) * grain)
        dens = np.clip(dens, 0.0, 1.0)

        col = np.asarray(pig.rgb, dtype=np.float32)

        # 4. Dry vs. Wet-in-Wet physical deposition
        if eff_water < 0.14 and float(local_wet.max()) < 0.05:
            # Direct crisp adhesion onto paper
            self.dry_rgb[sl] = self._composite_pigment(
                self.dry_rgb[sl],
                col[None, None, :],
                dens[..., None],
                np.full((*dens.shape, 1), pig.opacity, dtype=np.float32),
            )
        else:
            # Deposit onto active wet field, triggering ink-water collision (`破墨/撞色`)
            existing_m = self.wet_mass[sl]
            existing_w = self.wetness[sl]
            if float(existing_m.max()) > 0.01 and float(existing_w.max()) > 0.05:
                # Incoming water pushes existing wet pigment slightly outward toward stroke boundary
                push_mask = np.clip(dens * (0.35 + 0.5 * st.water), 0.0, 0.85)
                blurred_prev = cv2.GaussianBlur(existing_m, (0, 0), max(0.5, 0.25 * px * (1.0 + eff_water)))
                existing_m = existing_m * (1.0 - push_mask * 0.45) + blurred_prev * (push_mask * 0.45)

            new_m = np.clip(existing_m + dens * (1.0 - 0.35 * existing_m), 0.0, 1.0)
            w_prev = existing_m
            w_cur = dens
            w_tot = np.maximum(w_prev + w_cur, 1e-5)

            self.wet_rgb[sl] = (self.wet_rgb[sl] * w_prev[..., None] + col[None, None, :] * w_cur[..., None]) / w_tot[..., None]
            self.wet_opacity[sl] = (self.wet_opacity[sl] * w_prev + pig.opacity * w_cur) / w_tot
            self.wet_mass[sl] = new_m
            added_wet = np.clip(m * (0.28 + 0.72 * min(1.0, eff_water)), 0.0, 1.0)
            self.wetness[sl] = np.clip(np.maximum(existing_w, added_wet), 0.0, 1.0)
            self._expand_wet_bbox(y0, y1, x0, x1)

        # Advance drying time according to physical stroke execution duration
        if dt_after is None:
            dt_after = st.length_mm() / 25.0 + 0.8 + (2.0 if st.dip else 0.0)
        self.evaporate(dt_after)

    def draw_guides(
        self,
        box_mm: tuple[float, float, float, float] | None = None,
        hole: tuple[float, float, float] | None = None,
        clamp_mm: float = 0.0,
        hole_draw_r: float = 2.0,
    ) -> None:
        """Render non-robot preview guides (safe box, lanyard hole, clamp zone)."""
        img = np.clip(self.img * 255.0, 0, 255).astype(np.uint8)
        px = self.px_per_mm
        if box_mm:
            x0, y0, x1, y1 = (int(round(v * px)) for v in box_mm)
            dash = max(4, int(round(1.2 * px)))
            col = (205, 192, 170)
            th = max(1, int(px // 12))
            for x in range(x0, x1, 2 * dash):
                for y in (y0, y1):
                    cv2.line(img, (x, y), (min(x1, x + dash), y), col, th, cv2.LINE_AA)
            for y in range(y0, y1, 2 * dash):
                for x in (x0, x1):
                    cv2.line(img, (x, y), (x, min(y1, y + dash)), col, th, cv2.LINE_AA)
        if clamp_mm > 0.0:
            y0 = int(round((self.h_mm - clamp_mm) * px))
            band = img[y0:].astype(np.float32)
            img[y0:] = (band * np.array((0.93, 0.92, 0.90), dtype=np.float32)).astype(np.uint8)
            step = max(4, int(round(1.6 * px)))
            for x in range(0, self.W, step):
                cv2.line(img, (x, y0), (min(self.W, x + step // 2), y0), (178, 165, 145), max(1, int(px // 10)), cv2.LINE_AA)
        if hole:
            c = (int(round(hole[0] * px)), int(round(hole[1] * px)))
            r = max(2, int(round(hole_draw_r * px)))
            cv2.circle(img, c, r, (222, 214, 200), -1, cv2.LINE_AA)
            cv2.circle(img, c, r, (170, 155, 132), max(1, int(px // 8)), cv2.LINE_AA)
        self._guide_rgb = img.astype(np.float32) / 255.0

    def stamp_seal(
        self,
        seal_path: str | Path,
        x_mm: float,
        y_mm: float,
        size_mm: float,
        strength: float = 0.90,
    ) -> None:
        """Overlay a real carved seal PNG onto the preview canvas (not part of robot strokes)."""
        from PIL import Image

        p = Path(seal_path)
        if not p.is_file():
            return
        self.dry_all()
        im = Image.open(p).convert("RGBA")
        # Preserve aspect ratio within size_mm box
        w0, h0 = im.size
        target = max(12, int(round(size_mm * self.px_per_mm)))
        if w0 >= h0:
            tw, th = target, max(8, int(round(target * h0 / max(1, w0))))
        else:
            th, tw = target, max(8, int(round(target * w0 / max(1, h0))))
        im = im.resize((tw, th), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32) / 255.0

        px_x = int(round(x_mm * self.px_per_mm))
        px_y = int(round(y_mm * self.px_per_mm))
        x0, y0 = max(0, px_x), max(0, px_y)
        x1, y1 = min(self.W, px_x + tw), min(self.H, px_y + th)
        if x1 <= x0 or y1 <= y0:
            return
        sx0, sy0 = x0 - px_x, y0 - px_y
        sub = arr[sy0: sy0 + (y1 - y0), sx0: sx0 + (x1 - x0)]
        grain = _sample_tile(self.tex.grain, y0, y1, x0, x1)
        alpha = np.clip(sub[..., 3] * strength * (0.90 + 0.35 * grain), 0.0, 1.0)[..., None]
        seal_rgb = sub[..., :3]
        self.dry_rgb[y0:y1, x0:x1] = self.dry_rgb[y0:y1, x0:x1] * (1.0 - alpha) + seal_rgb * alpha

    def render_rgb_u8(self) -> np.ndarray:
        """Return final composited image as `uint8` RGB `(H, W, 3)`."""
        base = self._guide_rgb if self._guide_rgb is not None else self.img
        return np.clip(base * 255.0, 0.0, 255.0).astype(np.uint8)

    def save(self, path: str | Path, scale: float = 1.0) -> Path:
        """Save rendered painting to image file (PNG/JPG)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bgr = self.render_rgb_u8()[..., ::-1]
        if abs(scale - 1.0) > 1e-3:
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_path), bgr)
        return out_path

    def encode_png(self, scale: float = 1.0) -> bytes:
        """Encode rendered painting as PNG bytes."""
        bgr = self.render_rgb_u8()[..., ::-1]
        if abs(scale - 1.0) > 1e-3:
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("Failed to encode PNG")
        return buf.tobytes()

    def encode_jpeg(self, scale: float = 1.0, quality: int = 88) -> bytes:
        """Encode rendered painting as JPEG bytes."""
        bgr = self.render_rgb_u8()[..., ::-1]
        if abs(scale - 1.0) > 1e-3:
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise RuntimeError("Failed to encode JPEG")
        return buf.tobytes()
