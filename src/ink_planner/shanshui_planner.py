"""Authentic Chinese ink brushwork planner (`生宣渗流 + 一笔墨分五色 + 破墨/水线/积墨/飞白/点苔`) & A1-A6 ablation suite."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_fn

from composition.canvas_spec import FOUR_CHI_QUARTER, CanvasSpec
from ink_engine.brush import BrushSpec, BrushStroke, SHANSHUI_JIANHAO, resample
from ink_engine.canvas import XuanCanvas
from ink_engine.constraints import guard_strokes
from ink_engine.planner import plan_execution
from ink_engine.xuan_fluid import GradedInkStroke, XuanFluidCanvas
from .detail_vectorize import extract_detail_strokes
from .diff_brush import DiffStageConfig, get_lpips_model, optimize_diff_stage
from .etf_greedy import plan_etf_greedy_baseline, trace_etf_streamline
from .preprocess import TargetAnalysis


@dataclass
class XuanAblationResult:
    """Quantitative metrics measured on the live rendered painting (`XuanFluidCanvas` or watercolor baseline)."""

    combo_id: str
    label_zh: str
    physics_engine: str
    strokes_count: int
    ink_drops_count: int
    plan_wall_s: float
    ssim: float
    detail_ssim: float
    lpips_dist: float
    l1_err: float
    void_bleed: float
    waterfall_white: float
    image_path: str

    def to_dict(self) -> dict:
        return asdict(self)


def _live_gray_on_analysis_grid(fluid: XuanFluidCanvas, an: TargetAnalysis) -> np.ndarray:
    """Read live normalized luminance of `XuanFluidCanvas` onto `(an.work_h, an.work_w)`."""
    rgb = fluid.render_rgb_u8()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    small = cv2.resize(gray, (an.work_w, an.work_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    p_hi = max(0.85, float(np.percentile(small, 97.5)))
    return np.clip(small / p_hi, 0.0, 1.0)


def _dark_gradient_field(an: TargetAnalysis) -> tuple[np.ndarray, np.ndarray]:
    """Compute smoothed darkness gradient `(gx, gy)` pointing FROM bright/mist TOWARD dark rock/crest."""
    dark = cv2.GaussianBlur(an.target_dark, (0, 0), 3.0)
    gx = cv2.Sobel(dark, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dark, cv2.CV_32F, 0, 1, ksize=3)
    return gx, gy


def _choose_tip_azimuths(
    pts_px: list[tuple[float, float]],
    gx: np.ndarray,
    gy: np.ndarray,
    force_tip_up: bool = False,
) -> list[float]:
    """Orient brush tip (`+major`) toward the darker side (`向暗取锋、向明铺水`) perpendicular to stroke."""
    H, W = gx.shape
    arr = np.asarray(pts_px, dtype=np.float64)
    diffs = np.gradient(arr, axis=0)
    tan_rad = np.arctan2(diffs[:, 1], diffs[:, 0])

    # Determine consistent sign (+90 vs -90 deg) along the stroke by voting with darkness gradient
    vote = 0.0
    for (x, y), tr in zip(arr, tan_rad):
        ix = int(round(max(0, min(W - 1, x))))
        iy = int(round(max(0, min(H - 1, y))))
        nx = -math.sin(tr)
        ny = math.cos(tr)
        if force_tip_up:
            # Prefer pointing upward (-Y) toward mountain crests / away from lower mist
            vote += -ny
        else:
            vote += nx * float(gx[iy, ix]) + ny * float(gy[iy, ix])

    sign = 1.0 if vote >= 0.0 else -1.0
    return [float(math.degrees(tr) + sign * 90.0) for tr in tan_rad]


def _paint_live_xuan_pass(
    fluid: XuanFluidCanvas,
    an: TargetAnalysis,
    gx: np.ndarray,
    gy: np.ndarray,
    *,
    max_strokes: int,
    min_need: float,
    press_bounds: tuple[float, float],
    tilt_val: float,
    water_tip: float,
    water_belly: float,
    ink_scale: float,
    graded: bool,
    speed_mm_s: float,
    settle_steps: int,
    min_len_px: float,
    max_len_px: float,
    layer_id: int,
    region_mask: np.ndarray | None = None,
    void_limit: float = 0.35,
    force_horizontal: bool = False,
    force_tip_up: bool = False,
    tag: str = "",
) -> list[GradedInkStroke]:
    """Execute one traditional brushwork pass directly on live `XuanFluidCanvas` with real percolation feedback."""
    H, W = an.work_h, an.work_w
    px_per_mm = (W - 1) / max(1e-6, an.w_mm)
    mx = max(4, int(round(16.0 * px_per_mm)))
    my = max(4, int(round(14.0 * px_per_mm)))
    border_ok = np.zeros((H, W), dtype=np.float32)
    border_ok[my: H - my, mx: W - mx] = 1.0

    # Distance to forbidden waterfalls + pure paper void (prevents bleeding into waterfalls!)
    hard_void = ((an.waterfall_mask > 0.22) | (an.void_mask > max(0.55, void_limit + 0.20))).astype(np.uint8)
    dist_void_px = cv2.distanceTransform(1 - hard_void, cv2.DIST_L2, 3)

    emitted: list[GradedInkStroke] = []
    visited = np.zeros((H, W), dtype=np.float32)
    p_lo, p_hi = press_bounds
    sup_r = max(4, int(round((p_lo + p_hi) * 0.5 * fluid.spec.belly_mm * px_per_mm * 0.70)))

    for _ in range(max_strokes):
        cur = _live_gray_on_analysis_grid(fluid, an)
        need = np.clip(cur - an.clean_gray, 0.0, 1.0)
        over = np.clip(an.clean_gray - cur, 0.0, 1.0)

        # Strongly discourage seeding inside or right next to waterfalls / over-darkened zones
        score = need - 2.2 * over - 3.5 * an.waterfall_mask - 1.6 * an.void_mask
        if region_mask is not None:
            score = score * region_mask
        score = score * border_ok * (1.0 - 0.80 * visited)
        score_s = cv2.GaussianBlur(score.astype(np.float32), (0, 0), max(1.8, sup_r * 0.45))

        if float(score_s.max()) < min_need:
            break

        iy, ix = np.unravel_index(int(np.argmax(score_s)), score_s.shape)
        cv2.circle(visited, (int(ix), int(iy)), sup_r, 1.0, -1)

        pts_px = trace_etf_streamline(
            an,
            seed_x=float(ix),
            seed_y=float(iy),
            need_map=need,
            region_mask=region_mask,
            step_px=max(2.0, sup_r * 0.38),
            max_len_px=max_len_px,
            min_need=min_need * 0.75,
            void_limit=void_limit,
            force_horizontal=force_horizontal,
        )
        if len(pts_px) < 2:
            continue
        arc_px = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts_px, pts_px[1:]))
        if arc_px < min_len_px:
            continue

        # Measure real dark/bright cross-section around stroke to calibrate tip_ink & belly_ink ("一笔墨分五色")
        az_list = _choose_tip_azimuths(pts_px, gx, gy, force_tip_up=force_tip_up)
        n = len(pts_px)
        press_list: list[float] = []
        tip_needs: list[float] = []
        belly_needs: list[float] = []

        for k, ((px_x, px_y), az_d) in enumerate(zip(pts_px, az_list)):
            u = k / max(1, n - 1)
            taper = 0.62 + 0.38 * math.sin(math.pi * u)
            cix = int(round(max(0, min(W - 1, px_x))))
            ciy = int(round(max(0, min(H - 1, px_y))))
            # Safe width strictly constrained so capillary bloom doesn't invade waterfalls
            safe_r_mm = max(1.0, (float(dist_void_px[ciy, cix]) - 1.5 - water_belly * 2.2) / px_per_mm)
            max_p_safe = max(0.05, min(1.0, (safe_r_mm * 1.35 - fluid.spec.tip_mm) / max(1.0, fluid.spec.belly_mm)))
            loc_need = float(need[ciy, cix])
            raw_p = p_lo + (p_hi - p_lo) * min(1.0, 0.25 + loc_need * 1.4)
            p_k = max(0.05, min(max_p_safe, raw_p * taper))
            press_list.append(p_k)

            # Sample residual 6px toward tip (+az) vs 8px toward belly (-az)
            rad = math.radians(az_d)
            off = max(3.0, p_k * fluid.spec.belly_mm * px_per_mm * 0.55)
            tx_i = int(round(max(0, min(W - 1, px_x + math.cos(rad) * off))))
            ty_i = int(round(max(0, min(H - 1, px_y + math.sin(rad) * off))))
            bx_i = int(round(max(0, min(W - 1, px_x - math.cos(rad) * off))))
            by_i = int(round(max(0, min(H - 1, px_y - math.sin(rad) * off))))
            tip_needs.append(max(loc_need, float(need[ty_i, tx_i])))
            belly_needs.append(float(need[by_i, bx_i]))

        mean_tip_need = float(np.mean(tip_needs))
        mean_belly_need = float(np.mean(belly_needs))
        if mean_tip_need < min_need * 0.65:
            continue

        # Convert residual lightness need -> optical carbon concentration (inverse Beer-Lambert calibration)
        tip_ink = float(np.clip(-math.log(max(0.08, 1.0 - min(0.88, mean_tip_need * ink_scale))) * 0.52, 0.08, 1.55))
        if graded:
            belly_ink = float(np.clip(-math.log(max(0.12, 1.0 - min(0.82, mean_belly_need * ink_scale * 0.65))) * 0.42, 0.02, tip_ink * 0.72))
        else:
            belly_ink = tip_ink * 0.92

        pts_mm = [an.px_to_mm(x, y) for x, y in pts_px]
        pts_rs, s_arr = resample(pts_mm, step=2.8)
        if len(pts_rs) < 2:
            continue
        s_max = float(s_arr[-1]) if s_arr[-1] > 0 else 1.0
        p_rs = np.interp(s_arr, np.linspace(0.0, s_max, len(press_list)), press_list)
        az_rs = np.interp(s_arr, np.linspace(0.0, s_max, len(az_list)), az_list)

        st = GradedInkStroke(
            pts=[(float(x), float(y)) for x, y in pts_rs],
            press=[float(v) for v in p_rs],
            tilt=tilt_val,
            azimuth=[float(a) for a in az_rs] if tilt_val > 0.12 else None,
            tip_ink=tip_ink,
            belly_ink=belly_ink,
            tip_water=water_tip,
            belly_water=water_belly if graded else water_tip,
            speed_mm_s=speed_mm_s,
            reach_mm=max(140.0, float(s_max) * 1.45),
            settle_steps=settle_steps,
            dry_after=False,
            layer=layer_id,
            tag=tag,
        )
        fluid.paint_graded_stroke(st)
        emitted.append(st)

    return emitted


def _apply_wet_pomo_strokes(
    fluid: XuanFluidCanvas,
    an: TargetAnalysis,
    gx: np.ndarray,
    gy: np.ndarray,
    *,
    region_mask: np.ndarray,
    max_dark_strokes: int = 26,
    max_water_slashes: int = 8,
    layer_id: int = 28,
) -> tuple[list[GradedInkStroke], int]:
    """Authentic wet-on-wet `破墨短皴`: short directional dark strokes blooming inside wet cliffs + water slashes (`水线`)."""
    H, W = an.work_h, an.work_w
    px_per_mm = (W - 1) / max(1e-6, an.w_mm)
    wet_grid = cv2.resize(fluid.water.cpu().numpy(), (W, H), interpolation=cv2.INTER_AREA)
    hard_void = ((an.waterfall_mask > 0.20) | (an.void_mask > 0.48)).astype(np.uint8)
    dist_void_px = cv2.distanceTransform(1 - hard_void, cv2.DIST_L2, 3)

    emitted: list[GradedInkStroke] = []
    water_slashes = 0

    # 1. Directional wet-on-wet `浓破淡` short crag strokes (NOT circular polka dots!)
    visited_d = np.zeros((H, W), dtype=np.float32)
    for _ in range(max_dark_strokes):
        cur = _live_gray_on_analysis_grid(fluid, an)
        need = np.clip(cur - an.clean_gray, 0.0, 1.0)
        wet_ok = np.clip((wet_grid - 0.08) / 0.22, 0.0, 1.0)
        safe_ok = (dist_void_px > 3.5).astype(np.float32)
        sc = cv2.GaussianBlur((need * region_mask * wet_ok * safe_ok * (1.0 - visited_d)).astype(np.float32), (0, 0), 2.2)
        if float(sc.max()) < 0.085:
            break
        iy, ix = np.unravel_index(int(np.argmax(sc)), sc.shape)
        cv2.circle(visited_d, (int(ix), int(iy)), 8, 1.0, -1)

        pts_px = trace_etf_streamline(
            an, float(ix), float(iy), need_map=need, region_mask=region_mask,
            step_px=2.0, max_len_px=28.0, min_need=0.05, void_limit=0.30,
        )
        if len(pts_px) < 2:
            continue
        az_list = _choose_tip_azimuths(pts_px, gx, gy)
        pts_mm = [an.px_to_mm(x, y) for x, y in pts_px]
        pts_rs, s_arr = resample(pts_mm, step=2.2)
        if len(pts_rs) < 2:
            continue
        s_max = float(s_arr[-1]) if s_arr[-1] > 0 else 1.0
        az_rs = np.interp(s_arr, np.linspace(0.0, s_max, len(az_list)), az_list)
        max_r_mm = max(1.8, float(dist_void_px[iy, ix]) / px_per_mm * 0.55)
        p_peak = min(0.46, max(0.14, (max_r_mm * 1.15 - fluid.spec.tip_mm) / max(1.0, fluid.spec.belly_mm)))
        u = s_arr / max(1e-6, s_max)
        p_prof = [float(p_peak * (0.45 + 0.55 * math.sin(math.pi * ui))) for ui in u]

        loc_n = float(need[iy, ix])
        st = GradedInkStroke(
            pts=[(float(x), float(y)) for x, y in pts_rs],
            press=p_prof,
            tilt=0.72,
            azimuth=[float(a) for a in az_rs],
            tip_ink=float(np.clip(0.85 + loc_n * 1.45, 0.85, 1.55)),
            belly_ink=float(np.clip(0.18 + loc_n * 0.50, 0.12, 0.65)),
            tip_water=0.78,
            belly_water=1.20,
            speed_mm_s=34.0,
            settle_steps=16,
            layer=layer_id,
            tag="pomo_dark_cun",
        )
        fluid.paint_graded_stroke(st)
        emitted.append(st)

    # 2. Directional clear-water `水破墨 / 水线` strokes along over-darkened stone facets
    visited_w = np.zeros((H, W), dtype=np.float32)
    for _ in range(max_water_slashes):
        cur = _live_gray_on_analysis_grid(fluid, an)
        over = np.clip(an.clean_gray - cur, 0.0, 1.0)
        wet_ok = np.clip((wet_grid - 0.14) / 0.24, 0.0, 1.0)
        sc = cv2.GaussianBlur((over * region_mask * wet_ok * (1.0 - visited_w)).astype(np.float32), (0, 0), 2.5)
        if float(sc.max()) < 0.11:
            break
        iy, ix = np.unravel_index(int(np.argmax(sc)), sc.shape)
        cv2.circle(visited_w, (int(ix), int(iy)), 12, 1.0, -1)
        pts_px = trace_etf_streamline(
            an, float(ix), float(iy), need_map=over, region_mask=region_mask,
            step_px=2.2, max_len_px=26.0, min_need=0.06, void_limit=0.95,
        )
        if len(pts_px) < 2:
            continue
        pts_mm = [an.px_to_mm(x, y) for x, y in pts_px]
        st_w = GradedInkStroke(
            pts=pts_mm,
            press=[0.30] * len(pts_mm),
            tilt=0.65,
            tip_ink=0.0,
            belly_ink=0.0,
            tip_water=1.85,
            belly_water=1.95,
            speed_mm_s=28.0,
            settle_steps=20,
            layer=layer_id + 1,
            tag="pomo_waterline",
        )
        fluid.paint_graded_stroke(st_w)
        emitted.append(st_w)
        water_slashes += 1

    if emitted:
        fluid.step_diffusion(n_steps=32)
    return emitted, water_slashes


def _apply_moss_dots(fluid: XuanFluidCanvas, an: TargetAnalysis, max_dots: int = 26) -> list[GradedInkStroke]:
    """Traditional `焦墨点苔` along high-contrast dark foreground rock ridges (dry paper)."""
    cur = _live_gray_on_analysis_grid(fluid, an)
    need = np.clip(cur - an.clean_gray, 0.0, 1.0)
    ridge = an.grad_mag * an.layers["L4_near_rocks"] * np.clip((an.target_dark - 0.55) / 0.25, 0.0, 1.0)
    sc = (ridge * (0.35 + 0.65 * need)).astype(np.float32)

    H, W = an.work_h, an.work_w
    visited = np.zeros((H, W), dtype=np.float32)
    dots: list[GradedInkStroke] = []
    for _ in range(max_dots):
        work = sc * (1.0 - visited)
        if float(work.max()) < 0.16:
            break
        iy, ix = np.unravel_index(int(np.argmax(work)), work.shape)
        cv2.circle(visited, (int(ix), int(iy)), 7, 1.0, -1)
        x_mm, y_mm = an.px_to_mm(ix, iy)
        st = GradedInkStroke(
            pts=[(x_mm - 1.2, y_mm + 0.4), (x_mm + 1.4, y_mm - 0.5)],
            press=[0.18, 0.09],
            tilt=0.15,
            tip_ink=1.45,
            belly_ink=1.20,
            tip_water=0.06,
            belly_water=0.06,
            speed_mm_s=50.0,
            settle_steps=2,
            layer=48,
            tag="moss_dot",
        )
        fluid.paint_graded_stroke(st)
        dots.append(st)
    return dots


def run_traditional_shanshui_pipeline(
    an: TargetAnalysis,
    *,
    graded: bool = True,
    use_pomo: bool = True,
    use_diff_refine: bool = False,
    use_lpips: bool = False,
    include_l5: bool = True,
    canvas_spec: CanvasSpec = FOUR_CHI_QUARTER,
    brush_spec: BrushSpec = SHANSHUI_JIANHAO,
    px_per_mm: float = 1.6,
    seed: int = 1,
) -> tuple[XuanFluidCanvas, list[GradedInkStroke], int]:
    """Execute authentic multi-stage Raw Xuan Chinese Ink Landscape painting on `XuanFluidCanvas`."""
    fluid = XuanFluidCanvas(canvas_spec.w_mm, canvas_spec.h_mm, px_per_mm=px_per_mm, spec=brush_spec, seed=seed)
    gx, gy = _dark_gradient_field(an)
    all_strokes: list[GradedInkStroke] = []
    total_drops = 0

    # ---- Stage 1: 远山淡岚 + 静水烟波 (Broad saturated wet washes -> capillary diffusion melts edges into mist!)
    # Distant pale peaks (tip toward dark crest, watery belly fading down into mist)
    s1_dist = _paint_live_xuan_pass(
        fluid, an, gx, gy,
        max_strokes=52, min_need=0.045, press_bounds=(0.60, 0.98), tilt_val=0.92,
        water_tip=1.15, water_belly=1.80, ink_scale=0.95, graded=graded,
        speed_mm_s=24.0, settle_steps=26, min_len_px=12.0, max_len_px=115.0,
        layer_id=10, region_mask=an.layers["L1_distant"], void_limit=0.52,
        force_tip_up=True, tag="L1_distant",
    )
    all_strokes.extend(s1_dist)
    fluid.step_diffusion(n_steps=45)

    # Calm misty lake washes (broad horizontal pale sweeps blending smoothly across lake)
    s1_water = _paint_live_xuan_pass(
        fluid, an, gx, gy,
        max_strokes=38, min_need=0.040, press_bounds=(0.65, 0.98), tilt_val=0.94,
        water_tip=1.25, water_belly=1.85, ink_scale=0.90, graded=graded,
        speed_mm_s=24.0, settle_steps=24, min_len_px=16.0, max_len_px=155.0,
        layer_id=16, region_mask=an.layers["L2_water"], void_limit=0.58,
        force_horizontal=True, tag="L2_water",
    )
    all_strokes.extend(s1_water)
    fluid.dry_all(settle_steps=40)

    # ---- Stage 2: 中景飞瀑群峰 — 峰脊卧笔 + 绕瀑垂直皴染 + 湿中湿「浓破淡」
    s2_peaks = _paint_live_xuan_pass(
        fluid, an, gx, gy,
        max_strokes=82, min_need=0.060, press_bounds=(0.24, 0.72), tilt_val=0.84,
        water_tip=0.72, water_belly=1.45, ink_scale=1.08, graded=graded,
        speed_mm_s=30.0, settle_steps=20, min_len_px=7.0, max_len_px=74.0,
        layer_id=26, region_mask=an.layers["L3_mid_peaks"], void_limit=0.32,
        tag="L3_mid_peaks",
    )
    all_strokes.extend(s2_peaks)
    if use_pomo:
        pm_st, pm_w = _apply_wet_pomo_strokes(fluid, an, gx, gy, region_mask=an.layers["L3_mid_peaks"], max_dark_strokes=26, max_water_slashes=4, layer_id=28)
        all_strokes.extend(pm_st)
        total_drops += len(pm_st)
    fluid.dry_all(settle_steps=32)

    # ---- Stage 3: 近景重石坡岸 — 浓墨铺势 + 破墨「浓破淡 / 水破墨水线」
    s3_rocks = _paint_live_xuan_pass(
        fluid, an, gx, gy,
        max_strokes=86, min_need=0.075, press_bounds=(0.28, 0.85), tilt_val=0.84,
        water_tip=0.80, water_belly=1.40, ink_scale=1.18, graded=graded,
        speed_mm_s=28.0, settle_steps=18, min_len_px=6.5, max_len_px=78.0,
        layer_id=34, region_mask=an.layers["L4_near_rocks"], void_limit=0.36,
        tag="L4_near_rocks",
    )
    all_strokes.extend(s3_rocks)
    if use_pomo:
        pm_st2, pm_w2 = _apply_wet_pomo_strokes(fluid, an, gx, gy, region_mask=an.layers["L4_near_rocks"], max_dark_strokes=26, max_water_slashes=8, layer_id=36)
        all_strokes.extend(pm_st2)
        total_drops += len(pm_st2)
    fluid.dry_all(settle_steps=34)

    # ---- Optional GPU Differentiable Residual Refinement (A5 without LPIPS / A6 with LPIPS)
    if use_diff_refine:
        cur_g = _live_gray_on_analysis_grid(fluid, an)
        ref_cfg = DiffStageConfig(
            name="Diff_Refine",
            n_strokes=75,
            n_iters=165,
            lr=0.038,
            press_bounds=(0.14, 0.68),
            tilt_bounds=(0.25, 0.85),
            water_bounds=(0.30, 0.78),
            alpha_bounds=(0.16, 0.92),
            allowed_tones=("faint", "pale", "soft", "mid", "dense", "charred"),
            layer_id=40,
            solid=True,
            max_len_px=70.0,
            use_etf_init=True,
            asymmetric_void=True,
            etf_dir_weight=0.035,
            grad_weight=0.35,
            lpips_weight=(0.065 if use_lpips else 0.0),
            over_weight=2.0,
            void_weight=9.5,
            waterfall_weight=28.0,
            side_angle_deg=90.0,
        )
        diff_st, _ = optimize_diff_stage(an, cur_g, ref_cfg, region_mask=None, spec=brush_spec, opt_width=280, seed=seed + 77)
        for st in diff_st:
            fluid.paint_stroke(st, settle_steps=16)
            all_strokes.append(fluid.strokes[-1])
        fluid.dry_all(settle_steps=26)

    # ---- Stage 4: 干纸积墨勾骨与斧劈皴（飞白）+ 湖面水平微澜 + 焦墨点苔
    rock_and_peak = np.clip(an.layers["L3_mid_peaks"] + an.layers["L4_near_rocks"], 0.0, 1.0)
    # 4a. Crisp dry-on-dry cliff bone ridges (`勾骨/皱理` giving Song/Yuan rock structure!)
    bone_mask = np.clip(rock_and_peak * (0.35 + 1.4 * an.grad_mag), 0.0, 1.0)
    s4_bone = _paint_live_xuan_pass(
        fluid, an, gx, gy,
        max_strokes=55, min_need=0.075, press_bounds=(0.06, 0.24), tilt_val=0.42,
        water_tip=0.22, water_belly=0.20, ink_scale=1.22, graded=graded,
        speed_mm_s=44.0, settle_steps=4, min_len_px=5.0, max_len_px=42.0,
        layer_id=42, region_mask=bone_mask, void_limit=0.28,
        tag="L4_cliff_bone",
    )
    all_strokes.extend(s4_bone)

    # 4b. Fast dry-brush Feibai axe-cut `皴擦`
    s4_cun = _paint_live_xuan_pass(
        fluid, an, gx, gy,
        max_strokes=65, min_need=0.085, press_bounds=(0.10, 0.40), tilt_val=0.76,
        water_tip=0.14, water_belly=0.11, ink_scale=1.18, graded=graded,
        speed_mm_s=74.0, settle_steps=3, min_len_px=5.0, max_len_px=46.0,
        layer_id=44, region_mask=rock_and_peak, void_limit=0.30,
        tag="L4_dry_cun",
    )
    all_strokes.extend(s4_cun)

    # Subtle dry-pale horizontal lake ripples
    s4_rip = _paint_live_xuan_pass(
        fluid, an, gx, gy,
        max_strokes=24, min_need=0.055, press_bounds=(0.08, 0.28), tilt_val=0.65,
        water_tip=0.22, water_belly=0.32, ink_scale=0.80, graded=graded,
        speed_mm_s=62.0, settle_steps=5, min_len_px=10.0, max_len_px=80.0,
        layer_id=46, region_mask=an.layers["L2_water"], void_limit=0.50,
        force_horizontal=True, tag="L2_ripples",
    )
    all_strokes.extend(s4_rip)

    if use_pomo:
        all_strokes.extend(_apply_moss_dots(fluid, an, max_dots=26))

    fluid.dry_all(settle_steps=10)

    # ---- Stage 5: 湖心小亭 & 群飞远鸟 (Dry Xuan paper -> crisp solid jet-black 0.65mm fine-tip!)
    if include_l5:
        for st in extract_detail_strokes(an, spec=brush_spec, layer_id=50):
            g_det = GradedInkStroke(
                pts=st.pts,
                press=st.press,
                tilt=0.0,
                tip_ink=1.55 if st.tone in ("dense", "charred") else 1.05,
                belly_ink=1.35,
                tip_water=0.18,
                belly_water=0.18,
                speed_mm_s=32.0,
                settle_steps=2,
                layer=50,
                tag="L5_detail",
            )
            fluid.paint_graded_stroke(g_det)
            all_strokes.append(g_det)

    fluid.dry_all(settle_steps=6)
    return fluid, all_strokes, total_drops


def _score_rgb_against_target(
    rgb_u8: np.ndarray,
    an: TargetAnalysis,
    combo_id: str,
    label_zh: str,
    physics_engine: str,
    strokes_count: int,
    drops_count: int,
    plan_s: float,
    out_png: Path,
) -> XuanAblationResult:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))

    ren_gray_full = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    ren_gray = cv2.resize(ren_gray_full, (an.work_w, an.work_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    ren_norm = np.clip(ren_gray / max(0.85, float(np.percentile(ren_gray, 97.5))), 0.0, 1.0)
    tgt = an.clean_gray

    full_ssim = float(ssim_fn(tgt, ren_norm, data_range=1.0))
    l1_err = float(np.mean(np.abs(tgt - ren_norm)))

    ys, xs = np.nonzero(an.detail_roi_mask > 0.25)
    if len(ys) > 20:
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        detail_ssim = float(ssim_fn(tgt[y0:y1, x0:x1], ren_norm[y0:y1, x0:x1], data_range=1.0))
    else:
        detail_ssim = full_ssim

    v_idx = an.void_mask > 0.40
    void_bleed = float(np.mean(np.maximum(0.0, 0.96 - ren_norm[v_idx]))) if np.any(v_idx) else 0.0
    wf_idx = an.waterfall_mask > 0.30
    waterfall_white = float(np.mean(ren_norm[wf_idx])) if np.any(wf_idx) else 1.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = get_lpips_model(device)
    with torch.no_grad():
        t1 = torch.tensor(tgt, device=device)[None, None, :, :].expand(1, 3, an.work_h, an.work_w) * 2.0 - 1.0
        t2 = torch.tensor(ren_norm, device=device)[None, None, :, :].expand(1, 3, an.work_h, an.work_w) * 2.0 - 1.0
        lpips_val = float(lpips_fn(t1, t2).item())

    return XuanAblationResult(
        combo_id=combo_id,
        label_zh=label_zh,
        physics_engine=physics_engine,
        strokes_count=strokes_count,
        ink_drops_count=drops_count,
        plan_wall_s=round(plan_s, 2),
        ssim=round(full_ssim, 4),
        detail_ssim=round(detail_ssim, 4),
        lpips_dist=round(lpips_val, 4),
        l1_err=round(l1_err, 4),
        void_bleed=round(void_bleed, 4),
        waterfall_white=round(waterfall_white, 4),
        image_path=str(out_png),
    )


def run_xuan_ablation_suite(
    an: TargetAnalysis,
    out_dir: str | Path,
    canvas_spec: CanvasSpec = FOUR_CHI_QUARTER,
    brush_spec: BrushSpec = SHANSHUI_JIANHAO,
    seed: int = 1,
) -> tuple[list[XuanAblationResult], Path]:
    """Run controlled A1-A6 ablation contrasting old watercolor vs real raw-Xuan Chinese ink planning."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    results: list[XuanAblationResult] = []
    panels: list[np.ndarray] = []
    tile_w, tile_h = 640, 315

    tgt_u8 = np.clip(an.clean_gray * 255.0, 0, 255).astype(np.uint8)
    tgt_bgr = cv2.resize(cv2.cvtColor(tgt_u8, cv2.COLOR_GRAY2BGR), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
    cv2.putText(tgt_bgr, "TARGET (690x340mm, Cleaned)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 40, 210), 2)

    specs_to_run = [
        ("A1_Watercolor_Baseline", "A1: 旧水彩笔逻辑(均匀浓淡/静态模糊)", "watercolor"),
        ("A2_Xuan_Uniform_NoGrad", "A2: 生宣渗流 + 均匀蓄墨(无一笔墨分五色/无破墨)", "xuan_fluid"),
        ("A3_Xuan_Graded_NoPoMo",  "A3: 生宣渗流 + 笔尖浓/笔腹清一笔出浓淡 + L5亭鸟", "xuan_fluid"),
        ("A4_Xuan_Graded_PoMo",    "A4: A3 + 湿破墨短皴/水线 + 焦墨点苔", "xuan_fluid"),
        ("A5_Xuan_PoMo_DiffOpt",   "A5: A4 + RTX5090非对称可微残差精修(无LPIPS)", "xuan_fluid"),
        ("A6_Xuan_PoMo_DiffLPIPS", "A6: 全量组合(A5 + LPIPS感知损失)", "xuan_fluid"),
        ("A7_Champion_A3_DiffOpt", "A7: 冠军精简组合(A3生宣分级+GPU非对称可微精修,剔除冗余破墨与LPIPS)", "xuan_fluid"),
    ]

    for cid, label_zh, eng in specs_to_run:
        t0 = time.perf_counter()
        if cid == "A1_Watercolor_Baseline":
            raw_st = plan_etf_greedy_baseline(an, spec=brush_spec)
            guarded = guard_strokes(raw_st, canvas_spec.to_safe_area())
            planned, _ = plan_execution(guarded, start_xy=canvas_spec.start_xy(), flat=False, preserve_layer=True)
            wc = XuanCanvas(canvas_spec.w_mm, canvas_spec.h_mm, px_per_mm=1.6, seed=seed, spec=brush_spec)
            for st in planned:
                wc.paint(st, dt_after=0.10)
            wc.dry_all()
            rgb_u8 = wc.render_rgb_u8()
            n_st, n_dr = len(planned), 0
        elif cid == "A2_Xuan_Uniform_NoGrad":
            fluid, sts, drs = run_traditional_shanshui_pipeline(
                an, graded=False, use_pomo=False, use_diff_refine=False, use_lpips=False, include_l5=False,
                canvas_spec=canvas_spec, brush_spec=brush_spec, seed=seed,
            )
            rgb_u8, n_st, n_dr = fluid.render_rgb_u8(), len(sts), drs
        elif cid == "A3_Xuan_Graded_NoPoMo":
            fluid, sts, drs = run_traditional_shanshui_pipeline(
                an, graded=True, use_pomo=False, use_diff_refine=False, use_lpips=False, include_l5=True,
                canvas_spec=canvas_spec, brush_spec=brush_spec, seed=seed,
            )
            rgb_u8, n_st, n_dr = fluid.render_rgb_u8(), len(sts), drs
        elif cid == "A4_Xuan_Graded_PoMo":
            fluid, sts, drs = run_traditional_shanshui_pipeline(
                an, graded=True, use_pomo=True, use_diff_refine=False, use_lpips=False, include_l5=True,
                canvas_spec=canvas_spec, brush_spec=brush_spec, seed=seed,
            )
            rgb_u8, n_st, n_dr = fluid.render_rgb_u8(), len(sts), drs
        elif cid == "A5_Xuan_PoMo_DiffOpt":
            fluid, sts, drs = run_traditional_shanshui_pipeline(
                an, graded=True, use_pomo=True, use_diff_refine=True, use_lpips=False, include_l5=True,
                canvas_spec=canvas_spec, brush_spec=brush_spec, seed=seed,
            )
            rgb_u8, n_st, n_dr = fluid.render_rgb_u8(), len(sts), drs
        elif cid == "A6_Xuan_PoMo_DiffLPIPS":
            fluid, sts, drs = run_traditional_shanshui_pipeline(
                an, graded=True, use_pomo=True, use_diff_refine=True, use_lpips=True, include_l5=True,
                canvas_spec=canvas_spec, brush_spec=brush_spec, seed=seed,
            )
            rgb_u8, n_st, n_dr = fluid.render_rgb_u8(), len(sts), drs
        else:
            fluid, sts, drs = run_traditional_shanshui_pipeline(
                an, graded=True, use_pomo=False, use_diff_refine=True, use_lpips=False, include_l5=True,
                canvas_spec=canvas_spec, brush_spec=brush_spec, seed=seed,
            )
            rgb_u8, n_st, n_dr = fluid.render_rgb_u8(), len(sts), drs

        plan_s = time.perf_counter() - t0
        res = _score_rgb_against_target(
            rgb_u8, an, cid, label_zh, eng, n_st, n_dr, plan_s, out_root / f"{cid}.png"
        )
        results.append(res)
        print(
            f"[xuan-ablation] {cid:23s} | SSIM={res.ssim:.4f} | DetSSIM={res.detail_ssim:.4f} | "
            f"LPIPS={res.lpips_dist:.4f} | L1={res.l1_err:.4f} | Void={res.void_bleed:.4f} | "
            f"WF={res.waterfall_white:.3f} | st={res.strokes_count:3d} dr={res.ink_drops_count:2d} | {res.plan_wall_s:5.1f}s",
            flush=True,
        )

        bgr = cv2.resize(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        banner = f"{cid} | SSIM={res.ssim:.3f} LP={res.lpips_dist:.3f} WF={res.waterfall_white:.2f} N={res.strokes_count}+{res.ink_drops_count}"
        cv2.rectangle(bgr, (0, 0), (tile_w, 30), (248, 244, 236), -1)
        cv2.putText(bgr, banner, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (20, 35, 195), 2)
        panels.append(bgr)

    # Assemble 4x2 comparison sheet (Target + A1..A6 + Scorecard tile)
    all_tiles = [tgt_bgr] + panels
    if len(all_tiles) % 2 != 0:
        blank = np.full((tile_h, tile_w, 3), 245, dtype=np.uint8)
        y_off = 36
        cv2.putText(blank, "Raw Xuan Ink Ablation (69x34cm, Single Brush)", (14, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (20, 35, 180), 2)
        for r in results:
            y_off += 38
            line = f"{r.combo_id[:20]:20s} SSIM={r.ssim:.3f} LP={r.lpips_dist:.3f} L1={r.l1_err:.3f} WF={r.waterfall_white:.2f}"
            cv2.putText(blank, line, (14, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (30, 30, 30), 1)
        all_tiles.append(blank)

    rows = [np.hstack(all_tiles[i: i + 2]) for i in range(0, len(all_tiles), 2)]
    grid = np.vstack(rows)
    grid_path = out_root / "xuan_ablation_grid.png"
    cv2.imwrite(str(grid_path), grid)
    (out_root / "xuan_ablation_scores.json").write_text(
        json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return results, grid_path
