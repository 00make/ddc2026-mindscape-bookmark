"""Automated tests for Raw Xuan capillary percolation physics & Chinese ink planning modules."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from composition.canvas_spec import FOUR_CHI_QUARTER  # noqa: E402
from ink_engine import GradedInkStroke, SHANSHUI_JIANHAO, XuanFluidCanvas  # noqa: E402
from ink_planner import analyze_target_image, extract_detail_strokes, run_traditional_shanshui_pipeline  # noqa: E402


class TestXuanFluidAndPlanner(unittest.TestCase):
    def test_single_droplet_capillary_expansion(self) -> None:
        c = XuanFluidCanvas(80.0, 80.0, px_per_mm=2.0, spec=SHANSHUI_JIANHAO, seed=7)
        c.drop_ink(40.0, 40.0, radius_mm=3.0, ink_conc=1.2, water_amt=2.2, settle_steps=2)
        dark_t0 = int(((c.fix_ink + c.mob_ink) > 0.08).sum().item())
        c.step_diffusion(n_steps=80)
        dark_t1 = int(((c.fix_ink + c.mob_ink) > 0.08).sum().item())
        # Verify real raw Xuan paper capillary expansion over time
        self.assertGreater(dark_t1, dark_t0 * 1.35)

    def test_graded_stroke_tip_vs_belly_contrast(self) -> None:
        c = XuanFluidCanvas(140.0, 80.0, px_per_mm=2.0, spec=SHANSHUI_JIANHAO, seed=11)
        st = GradedInkStroke(
            pts=[(25.0, 40.0), (115.0, 40.0)],
            press=[0.85, 0.85],
            tilt=0.92,
            azimuth=-90.0,  # tip UP (-Y), watery belly DOWN (+Y)
            tip_ink=1.30,
            belly_ink=0.05,
            tip_water=0.70,
            belly_water=1.60,
            settle_steps=45,
        )
        c.paint_graded_stroke(st)
        c.dry_all()
        rgb = c.render_rgb_u8()
        gray = rgb.mean(axis=-1)
        # Upper tip side (y < 40mm) must be significantly darker than lower belly mist side (y > 40mm)
        upper_mean = float(gray[50:78, 70:210].mean())
        lower_mean = float(gray[84:112, 70:210].mean())
        self.assertLess(upper_mean, lower_mean - 15.0)

    def test_target_landscape_analysis_and_detail_extraction(self) -> None:
        target = ROOT / "assets" / "targets" / "ink_landscape_target.jpg"
        self.assertTrue(target.exists(), f"Missing target image: {target}")
        an = analyze_target_image(target, w_mm=FOUR_CHI_QUARTER.w_mm, h_mm=FOUR_CHI_QUARTER.h_mm, work_width=320)
        self.assertGreater(float((an.waterfall_mask > 0.25).mean()), 0.005)
        self.assertGreater(float((an.void_mask > 0.35).mean()), 0.15)
        det = extract_detail_strokes(an, spec=SHANSHUI_JIANHAO)
        self.assertGreaterEqual(len(det), 8)

    def test_single_brush_shanshui_pipeline_smoke(self) -> None:
        target = ROOT / "assets" / "targets" / "ink_landscape_target.jpg"
        an = analyze_target_image(target, w_mm=FOUR_CHI_QUARTER.w_mm, h_mm=FOUR_CHI_QUARTER.h_mm, work_width=320)
        fluid, strokes, _ = run_traditional_shanshui_pipeline(
            an,
            graded=True,
            use_pomo=False,
            use_diff_refine=False,
            use_lpips=False,
            include_l5=True,
            canvas_spec=FOUR_CHI_QUARTER,
            brush_spec=SHANSHUI_JIANHAO,
            px_per_mm=0.8,
            seed=1,
        )
        self.assertGreater(len(strokes), 100)
        rgb = fluid.render_rgb_u8()
        self.assertEqual(rgb.shape[2], 3)
        # Ensure strong dark ink contrast and preserved bright paper highlights
        self.assertLess(int(rgb.min()), 80)
        self.assertGreater(int(np.percentile(rgb, 95)), 220)


if __name__ == "__main__":
    unittest.main()
