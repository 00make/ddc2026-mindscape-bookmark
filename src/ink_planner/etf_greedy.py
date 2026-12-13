"""Classical ETF-guided streamline & multi-scale residual greedy ink planner (single-brush)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ink_engine.brush import BrushSpec, BrushStroke, SHANSHUI_JIANHAO, brush_footprint, resample
from ink_engine.palette import PIGMENTS, tone_density
from .preprocess import TargetAnalysis


@dataclass(frozen=True)
class GreedyPassSpec:
    """Configuration for one coarse-to-fine ETF greedy pass."""

    name: str
    max_strokes: int
    min_need: float
    press_range: tuple[float, float]
    tilt_range: tuple[float, float]
    tone: str
    water: float
    min_len_px: float
    max_len_px: float
    layer_id: int
    solid: bool = True
    void_limit: float = 0.28
    over_penalty: float = 2.6
    force_horizontal: bool = False
    side_angle_deg: float = 90.0


def trace_etf_streamline(
    an: TargetAnalysis,
    seed_x: float,
    seed_y: float,
    need_map: np.ndarray,
    region_mask: np.ndarray | None,
    step_px: float = 2.0,
    max_len_px: float = 55.0,
    min_need: float = 0.05,
    void_limit: float = 0.28,
    force_horizontal: bool = False,
) -> list[tuple[float, float]]:
    """Trace a bidirectional streamline aligned with ETF, halting cleanly before void/waterfalls."""
    H, W = an.work_h, an.work_w
    max_half_steps = max(2, int(round((0.5 * max_len_px) / max(0.5, step_px))))

    def _walk(sign: float) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        x, y = float(seed_x), float(seed_y)
        px_vx, px_vy = 0.0, 0.0
        for step_i in range(max_half_steps):
            ix = int(round(max(0.0, min(W - 1.0, x))))
            iy = int(round(max(0.0, min(H - 1.0, y))))
            if force_horizontal:
                vx, vy = 1.0, 0.0
            else:
                vx = float(an.etf_tx[iy, ix])
                vy = float(an.etf_ty[iy, ix])
            if step_i == 0:
                vx *= sign
                vy *= sign
            else:
                if vx * px_vx + vy * px_vy < 0.0:
                    vx, vy = -vx, -vy
            # Smooth turning rate for robot-friendly curves
            if step_i > 0:
                vx = 0.65 * vx + 0.35 * px_vx
                vy = 0.65 * vy + 0.35 * px_vy
                nrm = math.hypot(vx, vy) + 1e-6
                vx /= nrm
                vy /= nrm

            nx = x + vx * step_px
            ny = y + vy * step_px
            if not (2.0 <= nx <= W - 3.0 and 2.0 <= ny <= H - 3.0):
                break
            nix, niy = int(round(nx)), int(round(ny))
            if float(an.void_mask[niy, nix]) > void_limit:
                break
            if region_mask is not None and float(region_mask[niy, nix]) < 0.15:
                break
            if float(need_map[niy, nix]) < min_need * 0.45:
                break
            pts.append((nx, ny))
            x, y = nx, ny
            px_vx, px_vy = vx, vy
        return pts

    back = _walk(-1.0)
    fwd = _walk(1.0)
    return list(reversed(back)) + [(float(seed_x), float(seed_y))] + fwd


def _splat_stroke_to_canvas_gray(
    cur_gray: np.ndarray,
    pts_px: list[tuple[float, float]],
    press: list[float],
    tilt: float,
    tone: str,
    water: float,
    an: TargetAnalysis,
    spec: BrushSpec,
    side_angle_deg: float = 90.0,
) -> None:
    """Fast analytical subtractive splat onto working grayscale canvas for greedy residual tracking."""
    H, W = cur_gray.shape
    px_per_mm = (W - 1) / max(1e-6, an.w_mm)
    arr = np.asarray(pts_px, dtype=np.float64)
    if len(arr) < 2:
        return
    diffs = np.gradient(arr, axis=0)
    az_deg = np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0])) + float(side_angle_deg)

    maj_max = max(brush_footprint(p, tilt, spec)[0] for p in press) * 0.5 * px_per_mm
    wet_bleed_mm = 0.25 + water * (0.85 + 6.8 * (max(0.0, water - 0.45) ** 1.35))
    sigma = max(0.35, wet_bleed_mm * px_per_mm)
    pad = int(math.ceil(maj_max + 2.0 + sigma * 2.8))
    x0 = max(0, int(math.floor(arr[:, 0].min())) - pad)
    x1 = min(W, int(math.ceil(arr[:, 0].max())) + pad + 1)
    y0 = max(0, int(math.floor(arr[:, 1].min())) - pad)
    y1 = min(H, int(math.ceil(arr[:, 1].max())) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return

    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    for (x, y), p, ang in zip(arr, press, az_deg):
        maj, minr = brush_footprint(float(p), tilt, spec)
        ax1 = max(1, int(round(maj * 0.5 * px_per_mm)))
        ax2 = max(1, int(round(minr * 0.5 * px_per_mm)))
        cv2.ellipse(mask, (int(round(x - x0)), int(round(y - y0))), (ax1, ax2), float(ang), 0.0, 360.0, 1.0, -1, cv2.LINE_AA)

    if sigma > 0.2:
        mask = cv2.GaussianBlur(mask, (0, 0), sigma)

    dens = np.clip(mask * tone_density(tone) * 0.85, 0.0, 1.0)
    ink_lum = float(np.mean(PIGMENTS["ink"].rgb))
    sl = (slice(y0, y1), slice(x0, x1))
    cur_gray[sl] = cur_gray[sl] * (1.0 - dens * (1.0 - ink_lum))


def run_etf_greedy_passes(
    an: TargetAnalysis,
    passes: list[GreedyPassSpec],
    cur_gray: np.ndarray | None = None,
    region_masks: dict[str, np.ndarray | None] | None = None,
    spec: BrushSpec = SHANSHUI_JIANHAO,
) -> tuple[list[BrushStroke], np.ndarray]:
    """Execute one or more coarse-to-fine ETF greedy residual passes on a single physical brush."""
    H, W = an.work_h, an.work_w
    px_per_mm = (W - 1) / max(1e-6, an.w_mm)
    if cur_gray is None:
        cur_gray = np.full((H, W), 0.945, dtype=np.float32)
    else:
        cur_gray = cur_gray.astype(np.float32).copy()

    # Keep a thin safe border margin inside paper
    margin_x = max(4, int(round(16.0 * px_per_mm)))
    margin_y = max(4, int(round(14.0 * px_per_mm)))
    border_ok = np.zeros((H, W), dtype=np.float32)
    border_ok[margin_y: H - margin_y, margin_x: W - margin_x] = 1.0

    strokes: list[BrushStroke] = []
    ink_lum = float(np.mean(PIGMENTS["ink"].rgb))

    for ps in passes:
        rmask = region_masks.get(ps.name) if region_masks else None
        tone_d = tone_density(ps.tone)
        # Expected single-stroke darkening factor
        expected_drop = tone_d * (1.0 - ink_lum) * 0.72
        blur_k = max(3.0, (ps.press_range[0] + ps.press_range[1]) * 0.5 * spec.belly_mm * px_per_mm * 0.6)
        suppress_rad = max(3, int(round(blur_k * 0.75)))
        visited = np.zeros((H, W), dtype=np.float32)

        for _ in range(ps.max_strokes):
            # Positive residual = still too bright (needs ink)
            need = np.clip(cur_gray - an.clean_gray, 0.0, 1.0)
            # Suppress seeds near already-over-darkened areas or void barriers
            over = np.clip(an.clean_gray - cur_gray, 0.0, 1.0)
            score = need - ps.over_penalty * over - 2.5 * an.void_mask
            if rmask is not None:
                score = score * rmask
            score = score * border_ok * (1.0 - 0.85 * visited)
            score_s = cv2.GaussianBlur(score.astype(np.float32), (0, 0), max(1.5, blur_k * 0.45))

            max_val = float(score_s.max())
            if max_val < ps.min_need:
                break

            iy, ix = np.unravel_index(int(np.argmax(score_s)), score_s.shape)
            cv2.circle(visited, (int(ix), int(iy)), suppress_rad, 1.0, -1)

            pts_px = trace_etf_streamline(
                an,
                seed_x=float(ix),
                seed_y=float(iy),
                need_map=need,
                region_mask=rmask,
                step_px=max(1.5, blur_k * 0.35),
                max_len_px=ps.max_len_px,
                min_need=ps.min_need,
                void_limit=ps.void_limit,
                force_horizontal=ps.force_horizontal,
            )
            if len(pts_px) < 2:
                continue
            arc_px = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts_px, pts_px[1:]))
            if arc_px < ps.min_len_px:
                continue

            # Compute local need and local distance to void -> adapt pressure so we never bleed into waterfalls!
            void_bin = (an.void_mask > ps.void_limit).astype(np.uint8)
            dist_void = cv2.distanceTransform(1 - void_bin, cv2.DIST_L2, 3)

            n = len(pts_px)
            p_lo, p_hi = ps.press_range
            t_lo, t_hi = ps.tilt_range
            press_list: list[float] = []
            for k, (px_x, px_y) in enumerate(pts_px):
                u = k / max(1, n - 1)
                taper = 0.55 + 0.45 * math.sin(math.pi * u)
                cix = int(round(max(0, min(W - 1, px_x))))
                ciy = int(round(max(0, min(H - 1, px_y))))
                loc_need = float(need[ciy, cix])
                # Cap width safely below distance to nearest void/waterfall edge
                safe_r_mm = max(0.8, (float(dist_void[ciy, cix]) - 1.0) / px_per_mm)
                max_p_safe = max(0.05, min(1.0, (safe_r_mm * 1.75 - spec.tip_mm) / max(1.0, spec.belly_mm)))
                raw_p = p_lo + (p_hi - p_lo) * min(1.0, loc_need / max(0.08, expected_drop * 1.4))
                press_list.append(max(0.04, min(max_p_safe, raw_p * taper)))

            # Choose tilt from coherence & pass range (stronger side-brush on crags/washes)
            mid_x, mid_y = pts_px[n // 2]
            coh = float(an.etf_coherence[int(round(mid_y)), int(round(mid_x))])
            tilt = float(t_lo + (t_hi - t_lo) * (0.4 + 0.6 * coh))

            # Quick safety verification: build explicit broadside azimuth matching side_angle_deg
            pts_mm = [an.px_to_mm(x, y) for x, y in pts_px]
            pts_rs, s_arr = resample(pts_mm, step=max(2.0, 5.0 * (1.0 - 0.4 * ps.water)))
            if len(pts_rs) < 2:
                continue
            s_max = float(s_arr[-1]) if s_arr[-1] > 0 else 1.0
            p_rs = np.interp(s_arr, np.linspace(0.0, s_max, len(press_list)), press_list)
            diffs_mm = np.gradient(pts_rs, axis=0)
            az_list = [float(a + ps.side_angle_deg) for a in np.degrees(np.arctan2(diffs_mm[:, 1], diffs_mm[:, 0]))]

            # Update analytical running canvas
            pts_rs_px = [an.mm_to_px(float(x), float(y)) for x, y in pts_rs]
            _splat_stroke_to_canvas_gray(
                cur_gray, pts_rs_px, [float(v) for v in p_rs], tilt, ps.tone, ps.water, an, spec, ps.side_angle_deg
            )

            strokes.append(
                BrushStroke(
                    pts=[(float(x), float(y)) for x, y in pts_rs],
                    press=[float(v) for v in p_rs],
                    paint="ink",
                    tone=ps.tone,
                    tilt=tilt,
                    azimuth=az_list if tilt > 0.12 else None,
                    water=ps.water,
                    reach=max(120.0, 180.0 + 200.0 * ps.water),
                    layer=ps.layer_id,
                    solid=ps.solid,
                )
            )
    return strokes, cur_gray


def plan_etf_greedy_baseline(
    an: TargetAnalysis,
    spec: BrushSpec = SHANSHUI_JIANHAO,
) -> list[BrushStroke]:
    """C1 baseline: pure ETF streamline multi-scale greedy planner (broadside washes + crisp cun)."""
    passes = [
        GreedyPassSpec("G0_mist_wash", max_strokes=65, min_need=0.035, press_range=(0.55, 0.96), tilt_range=(0.65, 0.95), tone="clear", water=0.88, min_len_px=12.0, max_len_px=105.0, layer_id=8, solid=True, void_limit=0.35, over_penalty=2.2, side_angle_deg=90.0),
        GreedyPassSpec("G1_faint_wash", max_strokes=80, min_need=0.045, press_range=(0.45, 0.92), tilt_range=(0.55, 0.90), tone="faint", water=0.80, min_len_px=10.0, max_len_px=90.0, layer_id=14, solid=True, void_limit=0.32, over_penalty=2.4, side_angle_deg=90.0),
        GreedyPassSpec("G2_pale_mass", max_strokes=95, min_need=0.06, press_range=(0.30, 0.78), tilt_range=(0.35, 0.80), tone="pale", water=0.58, min_len_px=8.0, max_len_px=72.0, layer_id=22, solid=True, void_limit=0.30, over_penalty=2.6, side_angle_deg=72.0),
        GreedyPassSpec("G3_mid_cun", max_strokes=105, min_need=0.08, press_range=(0.18, 0.56), tilt_range=(0.25, 0.72), tone="mid", water=0.25, min_len_px=6.0, max_len_px=52.0, layer_id=32, solid=True, void_limit=0.30, over_penalty=2.8, side_angle_deg=58.0),
        GreedyPassSpec("G4_dense_rock", max_strokes=85, min_need=0.10, press_range=(0.12, 0.48), tilt_range=(0.15, 0.62), tone="dense", water=0.14, min_len_px=4.5, max_len_px=40.0, layer_id=42, solid=False, void_limit=0.32, over_penalty=3.0, side_angle_deg=45.0),
        GreedyPassSpec("G5_charred_accent", max_strokes=55, min_need=0.12, press_range=(0.05, 0.28), tilt_range=(0.0, 0.35), tone="charred", water=0.08, min_len_px=3.0, max_len_px=26.0, layer_id=50, solid=False, void_limit=0.34, over_penalty=3.2, side_angle_deg=0.0),
    ]
    strokes, _ = run_etf_greedy_passes(an, passes, spec=spec)
    return strokes
