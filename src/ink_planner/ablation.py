"""Controlled C1-C6 factorial ablation suite for single-brush Chinese ink landscape planning."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_fn

from composition.canvas_spec import FOUR_CHI_QUARTER, CanvasSpec
from ink_engine.brush import BrushSpec, BrushStroke, SHANSHUI_JIANHAO
from ink_engine.canvas import XuanCanvas
from ink_engine.constraints import guard_strokes
from ink_engine.planner import plan_execution
from .detail_vectorize import extract_detail_strokes
from .diff_brush import DiffStageConfig, get_lpips_model, optimize_diff_stage
from .etf_greedy import GreedyPassSpec, plan_etf_greedy_baseline, run_etf_greedy_passes
from .preprocess import TargetAnalysis


@dataclass
class AblationResult:
    """Quantitative metrics measured strictly on the REAL `XuanCanvas` rendered painting."""

    combo_id: str
    label_zh: str
    strokes_count: int
    dips: int
    est_robot_min: float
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


def _render_strokes_to_gray(
    strokes: list[BrushStroke],
    canvas: XuanCanvas,
    an: TargetAnalysis,
) -> np.ndarray:
    """Paint strokes sequentially onto a live `XuanCanvas` and return normalized grayscale on `an` grid."""
    for st in strokes:
        canvas.paint(st, dt_after=0.12 if st.water > 0.45 else 0.06)
    canvas.evaporate(8.0)
    rgb = np.clip(canvas.img, 0.0, 1.0)
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    return cv2.resize(gray, (an.work_w, an.work_h), interpolation=cv2.INTER_AREA).astype(np.float32)


def _run_staged_diff(
    an: TargetAnalysis,
    stages: list[tuple[DiffStageConfig, np.ndarray | None]],
    canvas_spec: CanvasSpec,
    brush_spec: BrushSpec,
    include_l5: bool = False,
    seed: int = 1,
) -> list[BrushStroke]:
    """Run staged PyTorch optimization with REAL `XuanCanvas` closed-loop state between stages."""
    # Lightweight feedback canvas (1.2 px/mm -> 828x408) to keep real XuanCanvas in the loop accurately & fast
    fb_canvas = XuanCanvas(canvas_spec.w_mm, canvas_spec.h_mm, px_per_mm=1.2, seed=seed, spec=brush_spec)
    cur_gray = np.full((an.work_h, an.work_w), 0.945, dtype=np.float32)
    all_strokes: list[BrushStroke] = []

    for s_idx, (cfg, rmask) in enumerate(stages):
        st_batch, _ = optimize_diff_stage(
            an,
            init_gray=cur_gray,
            cfg=cfg,
            region_mask=rmask,
            spec=brush_spec,
            opt_width=280,
            seed=seed + s_idx * 17,
        )
        all_strokes.extend(st_batch)
        cur_gray = _render_strokes_to_gray(st_batch, fb_canvas, an)

    if include_l5:
        all_strokes.extend(extract_detail_strokes(an, spec=brush_spec, layer_id=50))
    return all_strokes


def build_combo_strokes(
    combo_id: str,
    an: TargetAnalysis,
    canvas_spec: CanvasSpec = FOUR_CHI_QUARTER,
    brush_spec: BrushSpec = SHANSHUI_JIANHAO,
    seed: int = 1,
) -> tuple[str, list[BrushStroke]]:
    """Generate physical single-brush `BrushStroke` list for one of the 6 controlled combinations C1..C6."""
    if combo_id == "C1_ETF_Greedy":
        return ("C1: 纯ETF流线+贪心残差", plan_etf_greedy_baseline(an, spec=brush_spec))

    if combo_id == "C2_Diff_Sym_Rand":
        stages = [
            (DiffStageConfig("S1_wash", 95, 160, 0.048, (0.45, 0.96), (0.45, 0.92), (0.65, 0.94), (0.06, 0.38), ("mist", "clear", "faint", "pale"), 10, True, 95.0, False, False, False, 0.0, 0.0, 0.0, side_angle_deg=90.0), None),
            (DiffStageConfig("S2_mid", 145, 175, 0.042, (0.20, 0.70), (0.20, 0.80), (0.22, 0.58), (0.22, 0.70), ("faint", "pale", "soft", "mid"), 25, True, 68.0, False, False, False, 0.0, 0.0, 0.0, side_angle_deg=65.0), None),
            (DiffStageConfig("S3_dark", 150, 180, 0.036, (0.06, 0.48), (0.0, 0.55), (0.06, 0.25), (0.48, 1.00), ("soft", "mid", "dense", "charred"), 40, False, 48.0, False, False, False, 0.0, 0.0, 0.0, side_angle_deg=45.0), None),
        ]
        return ("C2: 纯可微(对称L1/随机初始化)", _run_staged_diff(an, stages, canvas_spec, brush_spec, include_l5=False, seed=seed))

    if combo_id == "C3_ETF_Diff_Asym":
        stages = [
            (DiffStageConfig("S1_wash", 115, 175, 0.048, (0.50, 0.98), (0.55, 0.96), (0.72, 0.96), (0.06, 0.42), ("mist", "clear", "faint", "pale"), 10, True, 115.0, False, True, True, 0.030, 0.22, 0.0, over_weight=1.6, void_weight=7.0, waterfall_weight=24.0, side_angle_deg=90.0), None),
            (DiffStageConfig("S2_mid", 145, 185, 0.042, (0.22, 0.74), (0.25, 0.84), (0.30, 0.68), (0.24, 0.78), ("faint", "pale", "soft", "mid"), 25, True, 76.0, False, True, True, 0.040, 0.32, 0.0, over_weight=1.9, void_weight=9.0, waterfall_weight=26.0, side_angle_deg=68.0), None),
            (DiffStageConfig("S3_dark", 145, 185, 0.036, (0.08, 0.54), (0.05, 0.62), (0.14, 0.40), (0.48, 1.00), ("soft", "mid", "dense", "charred"), 40, False, 54.0, False, True, True, 0.035, 0.36, 0.0, over_weight=2.1, void_weight=11.0, waterfall_weight=28.0, side_angle_deg=55.0), None),
        ]
        return ("C3: ETF+非对称可微(无分层)", _run_staged_diff(an, stages, canvas_spec, brush_spec, include_l5=False, seed=seed))

    if combo_id == "C4_Sem_ETF_Diff_Asym":
        stages = [
            (DiffStageConfig("L1_dist", 80, 175, 0.048, (0.55, 0.98), (0.58, 0.96), (0.76, 0.97), (0.06, 0.40), ("mist", "clear", "faint", "pale"), 10, True, 118.0, False, True, True, 0.030, 0.18, 0.0, over_weight=1.5, void_weight=6.5, waterfall_weight=24.0, side_angle_deg=90.0), an.layers["L1_distant"]),
            (DiffStageConfig("L2_water", 70, 170, 0.046, (0.50, 0.98), (0.62, 0.96), (0.74, 0.96), (0.06, 0.36), ("mist", "clear", "faint", "pale"), 18, True, 140.0, True, True, True, 0.060, 0.18, 0.0, over_weight=1.6, void_weight=7.5, waterfall_weight=22.0, side_angle_deg=90.0), an.layers["L2_water"]),
            (DiffStageConfig("L3_peaks", 135, 185, 0.042, (0.20, 0.68), (0.25, 0.86), (0.26, 0.62), (0.26, 0.88), ("faint", "pale", "soft", "mid", "dense"), 30, True, 72.0, False, True, True, 0.045, 0.35, 0.0, over_weight=1.9, void_weight=10.0, waterfall_weight=28.0, side_angle_deg=68.0), an.layers["L3_mid_peaks"]),
            (DiffStageConfig("L4_rocks", 130, 185, 0.038, (0.18, 0.78), (0.18, 0.82), (0.18, 0.50), (0.45, 1.00), ("soft", "mid", "dense", "charred"), 40, True, 66.0, False, True, True, 0.035, 0.36, 0.0, over_weight=2.0, void_weight=11.0, waterfall_weight=28.0, side_angle_deg=65.0), an.layers["L4_near_rocks"]),
        ]
        return ("C4: 语义分层+ETF+非对称可微+L5骨架", _run_staged_diff(an, stages, canvas_spec, brush_spec, include_l5=True, seed=seed))

    if combo_id == "C5_Sem_ETF_Diff_LPIPS":
        stages = [
            (DiffStageConfig("L1_dist", 80, 175, 0.048, (0.55, 0.98), (0.58, 0.96), (0.76, 0.97), (0.06, 0.40), ("mist", "clear", "faint", "pale"), 10, True, 118.0, False, True, True, 0.030, 0.18, 0.045, over_weight=1.5, void_weight=6.5, waterfall_weight=24.0, side_angle_deg=90.0), an.layers["L1_distant"]),
            (DiffStageConfig("L2_water", 70, 170, 0.046, (0.50, 0.98), (0.62, 0.96), (0.74, 0.96), (0.06, 0.36), ("mist", "clear", "faint", "pale"), 18, True, 140.0, True, True, True, 0.060, 0.18, 0.045, over_weight=1.6, void_weight=7.5, waterfall_weight=22.0, side_angle_deg=90.0), an.layers["L2_water"]),
            (DiffStageConfig("L3_peaks", 135, 185, 0.042, (0.20, 0.68), (0.25, 0.86), (0.26, 0.62), (0.26, 0.88), ("faint", "pale", "soft", "mid", "dense"), 30, True, 72.0, False, True, True, 0.045, 0.35, 0.065, over_weight=1.9, void_weight=10.0, waterfall_weight=28.0, side_angle_deg=68.0), an.layers["L3_mid_peaks"]),
            (DiffStageConfig("L4_rocks", 130, 185, 0.038, (0.18, 0.78), (0.18, 0.82), (0.18, 0.50), (0.45, 1.00), ("soft", "mid", "dense", "charred"), 40, True, 66.0, False, True, True, 0.035, 0.36, 0.065, over_weight=2.0, void_weight=11.0, waterfall_weight=28.0, side_angle_deg=65.0), an.layers["L4_near_rocks"]),
        ]
        return ("C5: 全量组合(C4+LPIPS感知损失)", _run_staged_diff(an, stages, canvas_spec, brush_spec, include_l5=True, seed=seed))

    if combo_id == "C6_Hybrid_Tailored":
        # Tailored per-layer hybrid: Global broad wet underpainting -> ETF crisp crags & lake ripples -> compact dark polish -> L5 skeleton
        fb_canvas = XuanCanvas(canvas_spec.w_mm, canvas_spec.h_mm, px_per_mm=1.2, seed=seed, spec=brush_spec)
        cur_gray = np.full((an.work_h, an.work_w), 0.945, dtype=np.float32)
        all_strokes: list[BrushStroke] = []

        # 1. Global lush wet underpainting (covers distant pale peaks, lake gradient & soft cloud transitions seamlessly!)
        wash_stages = [
            (DiffStageConfig("S1_global_wash", 115, 190, 0.048, (0.55, 0.98), (0.60, 0.96), (0.76, 0.98), (0.06, 0.42), ("mist", "clear", "faint", "pale"), 10, True, 125.0, False, True, True, 0.030, 0.18, 0.0, over_weight=1.5, void_weight=6.5, waterfall_weight=26.0, side_angle_deg=90.0), None),
            (DiffStageConfig("S2_mass_depth", 115, 190, 0.042, (0.28, 0.82), (0.35, 0.88), (0.44, 0.78), (0.24, 0.78), ("faint", "pale", "soft", "mid"), 22, True, 85.0, False, True, True, 0.038, 0.30, 0.0, over_weight=1.8, void_weight=9.0, waterfall_weight=28.0, side_angle_deg=75.0), None),
        ]
        for s_idx, (cfg, rmask) in enumerate(wash_stages):
            batch, _ = optimize_diff_stage(an, cur_gray, cfg, rmask, spec=brush_spec, opt_width=280, seed=seed + s_idx * 17)
            all_strokes.extend(batch)
            cur_gray = _render_strokes_to_gray(batch, fb_canvas, an)

        # 2. Mid/near mountain ETF calligraphic cun-strokes + horizontal lake ripples
        cun_passes = [
            GreedyPassSpec("L2_lake_ripples", 36, 0.045, (0.14, 0.42), (0.45, 0.85), "faint", 0.55, 10.0, 95.0, 26, True, 0.36, 2.0, True, 90.0),
            GreedyPassSpec("L3_mid_cun", 75, 0.070, (0.14, 0.48), (0.28, 0.78), "mid", 0.28, 5.0, 48.0, 32, True, 0.30, 2.2, False, 60.0),
            GreedyPassSpec("L4_dense_rock", 75, 0.085, (0.16, 0.56), (0.20, 0.70), "dense", 0.24, 5.0, 46.0, 40, True, 0.32, 2.4, False, 60.0),
        ]
        rmasks = {
            "L2_lake_ripples": an.layers["L2_water"],
            "L3_mid_cun": np.clip(an.layers["L3_mid_peaks"] + an.layers["L4_near_rocks"] * 0.5, 0.0, 1.0),
            "L4_dense_rock": an.layers["L4_near_rocks"],
        }
        cun_strokes, _ = run_etf_greedy_passes(an, cun_passes, cur_gray=cur_gray, region_masks=rmasks, spec=brush_spec)
        all_strokes.extend(cun_strokes)
        cur_gray = _render_strokes_to_gray(cun_strokes, fb_canvas, an)

        # 3. Targeted differentiable dark-rock & ridge contrast polish
        polish_cfg = DiffStageConfig("L4_polish", 80, 180, 0.036, (0.08, 0.52), (0.08, 0.62), (0.12, 0.34), (0.45, 1.00), ("soft", "mid", "dense", "charred"), 44, False, 52.0, False, True, True, 0.035, 0.38, 0.0, over_weight=2.1, void_weight=11.0, waterfall_weight=28.0, side_angle_deg=55.0)
        pol_strokes, _ = optimize_diff_stage(an, cur_gray, polish_cfg, None, spec=brush_spec, opt_width=280, seed=seed + 99)
        all_strokes.extend(pol_strokes)

        # 4. L5 pavilion & flying birds fine-tip skeleton strokes
        all_strokes.extend(extract_detail_strokes(an, spec=brush_spec, layer_id=50))
        return ("C6: 全局可微底染+山石水波ETF皴+深墨精修+L5骨架", all_strokes)

    raise ValueError(f"Unknown combo_id: {combo_id!r}")


def evaluate_rendered_painting(
    combo_id: str,
    label_zh: str,
    strokes: list[BrushStroke],
    plan_wall_s: float,
    an: TargetAnalysis,
    out_png: Path,
    canvas_spec: CanvasSpec = FOUR_CHI_QUARTER,
    brush_spec: BrushSpec = SHANSHUI_JIANHAO,
    render_px_per_mm: float = 1.6,
    seed: int = 1,
) -> tuple[AblationResult, np.ndarray]:
    """Run real guard + planner + `XuanCanvas` rendering and compute all objective quality metrics."""
    safe = canvas_spec.to_safe_area()
    guarded = guard_strokes(strokes, safe)
    planned, stats = plan_execution(guarded, start_xy=canvas_spec.start_xy(), flat=False, preserve_layer=True)

    canvas = XuanCanvas(canvas_spec.w_mm, canvas_spec.h_mm, px_per_mm=render_px_per_mm, seed=seed, spec=brush_spec)
    for st in planned:
        if st.wash_before:
            canvas.evaporate(18.0)
        canvas.paint(st, dt_after=0.14 if st.water > 0.45 else 0.07)
    canvas.dry_all()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)

    rgb_u8 = canvas.render_rgb_u8()
    ren_gray_full = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    ren_gray = cv2.resize(ren_gray_full, (an.work_w, an.work_h), interpolation=cv2.INTER_AREA).astype(np.float32)

    # Normalize rendered paper-white to match cleaned target's paper-white scale for fair optical metrics
    ren_norm = np.clip(ren_gray / max(0.85, float(np.percentile(ren_gray, 97.5))), 0.0, 1.0)
    tgt = an.clean_gray

    full_ssim = float(ssim_fn(tgt, ren_norm, data_range=1.0))
    l1_err = float(np.mean(np.abs(tgt - ren_norm)))

    # Detail ROI SSIM (bounding box around pavilion, birds & waterfalls)
    ys, xs = np.nonzero(an.detail_roi_mask > 0.25)
    if len(ys) > 20:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        detail_ssim = float(ssim_fn(tgt[y0:y1, x0:x1], ren_norm[y0:y1, x0:x1], data_range=1.0))
    else:
        detail_ssim = full_ssim

    # Negative-space void bleed & waterfall whiteness
    v_idx = an.void_mask > 0.40
    void_bleed = float(np.mean(np.maximum(0.0, 0.96 - ren_norm[v_idx]))) if np.any(v_idx) else 0.0
    wf_idx = an.waterfall_mask > 0.30
    waterfall_white = float(np.mean(ren_norm[wf_idx])) if np.any(wf_idx) else 1.0

    # Perceptual LPIPS distance on GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = get_lpips_model(device)
    with torch.no_grad():
        t1 = torch.tensor(tgt, device=device)[None, None, :, :].expand(1, 3, an.work_h, an.work_w) * 2.0 - 1.0
        t2 = torch.tensor(ren_norm, device=device)[None, None, :, :].expand(1, 3, an.work_h, an.work_w) * 2.0 - 1.0
        lpips_val = float(lpips_fn(t1, t2).item())

    res = AblationResult(
        combo_id=combo_id,
        label_zh=label_zh,
        strokes_count=stats.strokes_count,
        dips=stats.dip_count,
        est_robot_min=round(stats.est_time_sec / 60.0, 2),
        plan_wall_s=round(plan_wall_s, 2),
        ssim=round(full_ssim, 4),
        detail_ssim=round(detail_ssim, 4),
        lpips_dist=round(lpips_val, 4),
        l1_err=round(l1_err, 4),
        void_bleed=round(void_bleed, 4),
        waterfall_white=round(waterfall_white, 4),
        image_path=str(out_png),
    )
    return res, rgb_u8


def run_ablation_suite(
    an: TargetAnalysis,
    out_dir: str | Path,
    combos: list[str] | None = None,
    canvas_spec: CanvasSpec = FOUR_CHI_QUARTER,
    brush_spec: BrushSpec = SHANSHUI_JIANHAO,
    seed: int = 1,
) -> tuple[list[AblationResult], Path]:
    """Run all selected C1..C6 combinations, save individual renders, JSON scorecard & comparison grid."""
    if combos is None:
        combos = [
            "C1_ETF_Greedy",
            "C2_Diff_Sym_Rand",
            "C3_ETF_Diff_Asym",
            "C4_Sem_ETF_Diff_Asym",
            "C5_Sem_ETF_Diff_LPIPS",
            "C6_Hybrid_Tailored",
        ]
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    results: list[AblationResult] = []
    panels: list[np.ndarray] = []

    # Target reference tile (top-left of grid)
    tile_w, tile_h = 640, 315
    tgt_u8 = np.clip(an.clean_gray * 255.0, 0, 255).astype(np.uint8)
    tgt_bgr = cv2.resize(cv2.cvtColor(tgt_u8, cv2.COLOR_GRAY2BGR), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
    cv2.putText(tgt_bgr, "TARGET (690x340mm, Cleaned)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 40, 210), 2)

    for cid in combos:
        t0 = time.perf_counter()
        label_zh, raw_strokes = build_combo_strokes(cid, an, canvas_spec=canvas_spec, brush_spec=brush_spec, seed=seed)
        plan_s = time.perf_counter() - t0
        png_path = out_root / f"{cid}.png"
        res, rgb_u8 = evaluate_rendered_painting(
            cid, label_zh, raw_strokes, plan_s, an, png_path, canvas_spec=canvas_spec, brush_spec=brush_spec, seed=seed
        )
        results.append(res)
        print(
            f"[ablation] {cid:22s} | SSIM={res.ssim:.4f} | DetSSIM={res.detail_ssim:.4f} | "
            f"LPIPS={res.lpips_dist:.4f} | L1={res.l1_err:.4f} | VoidBleed={res.void_bleed:.4f} | "
            f"WF_W={res.waterfall_white:.3f} | strokes={res.strokes_count:3d} | plan={res.plan_wall_s:5.1f}s",
            flush=True,
        )

        bgr = cv2.resize(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        banner = f"{cid} | SSIM={res.ssim:.3f} LPIPS={res.lpips_dist:.3f} WF={res.waterfall_white:.2f} N={res.strokes_count}"
        cv2.rectangle(bgr, (0, 0), (tile_w, 30), (248, 244, 236), -1)
        cv2.putText(bgr, banner, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 35, 195), 2)
        panels.append(bgr)

    # Assemble 4x2 comparison sheet (Target + 6 combos + summary legend tile)
    all_tiles = [tgt_bgr] + panels
    while len(all_tiles) % 2 != 0:
        blank = np.full((tile_h, tile_w, 3), 245, dtype=np.uint8)
        y_off = 38
        cv2.putText(blank, "Ablation Scorecard (Single Brush 69x34cm)", (16, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 35, 180), 2)
        for r in results:
            y_off += 36
            line = f"{r.combo_id[:16]:16s} SSIM={r.ssim:.3f} LP={r.lpips_dist:.3f} WF={r.waterfall_white:.2f} N={r.strokes_count}"
            cv2.putText(blank, line, (16, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1)
        all_tiles.append(blank)

    rows = [np.hstack(all_tiles[i: i + 2]) for i in range(0, len(all_tiles), 2)]
    grid = np.vstack(rows)
    grid_path = out_root / "ablation_grid.png"
    cv2.imwrite(str(grid_path), grid)

    score_path = out_root / "ablation_scores.json"
    score_path.write_text(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2), encoding="utf-8")
    return results, grid_path
