"""Tests for MuJoCo 4.1.0 7-DOF arm + flexible brush closed-loop painting simulation."""
from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from composition.canvas_spec import CANVAS_SPECS  # noqa: E402
from composition.presets import make_bookmark_scene  # noqa: E402
from sim_mujoco import (  # noqa: E402
    DLSBrushIK,
    build_painting_scene,
    simulate_to_video,
    simulate_web_viewer,
)
from studio import server as studio_server  # noqa: E402


class TestSimMuJoCo(unittest.TestCase):
    def test_scene_compile_all_formats_and_robots(self) -> None:
        for robot in ("xarm7", "parametric"):
            for fmt_name in ("bookmark", "square", "scroll_v", "scroll_h"):
                with self.subTest(robot=robot, fmt=fmt_name):
                    spec = CANVAS_SPECS[fmt_name]
                    model, layout = build_painting_scene(spec, robot=robot, tex_max_dim=256)
                    data = mujoco.MjData(model)

                    self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_ferrule"), 0)
                    self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_tip"), 0)
                    self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, layout.paper_geom_name), 0)
                    self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, layout.paper_tex_name), 0)

                    ik = DLSBrushIK(model, layout)
                    ik.reset_to_home(data)
                    ax_z = float(data.site_xmat[ik.ferrule_site_id].reshape(3, 3)[2, 2])
                    self.assertLess(ax_z, -0.95)

    def test_ik_corner_reachability_all_formats(self) -> None:
        for fmt_name in ("bookmark", "square", "scroll_v", "scroll_h"):
            with self.subTest(fmt=fmt_name):
                spec = CANVAS_SPECS[fmt_name]
                model, layout = build_painting_scene(spec, robot="xarm7", tex_max_dim=256)
                data = mujoco.MjData(model)
                ik = DLSBrushIK(model, layout)
                paper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, layout.paper_geom_name)
                bristle_ids = {
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bristle_geom_{i}")
                    for i in range(4)
                }
                fbuf = np.zeros(6, dtype=np.float64)

                targets_mm = [
                    (spec.w_mm * 0.50, spec.h_mm * 0.50),
                    (spec.w_mm * 0.10, spec.h_mm * 0.10),
                    (spec.w_mm * 0.90, spec.h_mm * 0.10),
                    (spec.w_mm * 0.10, spec.h_mm * 0.90),
                    (spec.w_mm * 0.90, spec.h_mm * 0.90),
                ]
                for x_mm, y_mm in targets_mm:
                    ik.reset_to_home(data)
                    tip_world = layout.paper_frame.mm_to_world(x_mm, y_mm, z_above_mm=0.0)
                    fpos, fax = ik.compute_ferrule_target(
                        tip_world,
                        tilt=0.15,
                        azimuth_deg=0.0,
                        press=0.45,
                        bristle_len_m=layout.bristle_length_m,
                    )
                    err_mm = 999.0
                    for _ in range(60):
                        _, err_mm = ik.solve_ik_step(data, fpos, fax, phase="DRAW")
                        for _ in range(5):
                            mujoco.mj_step(model, data)

                    fz = 0.0
                    for ci in range(data.ncon):
                        con = data.contact[ci]
                        if (con.geom1 == paper_id and con.geom2 in bristle_ids) or (
                            con.geom2 == paper_id and con.geom1 in bristle_ids
                        ):
                            mujoco.mj_contactForce(model, data, ci, fbuf)
                            fz += abs(float(fbuf[0]))

                    self.assertLess(err_mm, 3.5, f"{fmt_name} corner ({x_mm:.1f}, {y_mm:.1f}) err={err_mm:.2f}mm")
                    self.assertGreater(fz, 0.01, f"{fmt_name} corner ({x_mm:.1f}, {y_mm:.1f}) Fz={fz:.4f}N")

    def test_closed_loop_physics_ink_deposition(self) -> None:
        scene = make_bookmark_scene(sky="夕阳", plant="竹", creature="燕子", ground="小舟", seed=1)
        with tempfile.TemporaryDirectory() as td:
            out_mp4 = Path(td) / "bm_test.mp4"
            telem, paper_png, telem_json = simulate_to_video(
                scene,
                out_mp4=out_mp4,
                robot="xarm7",
                camera="desk_hero",
                width=320,
                height=180,
                fps=12,
                fast_mode=True,
                max_strokes=5,
                seed=1,
            )
            self.assertTrue(out_mp4.exists())
            self.assertGreater(out_mp4.stat().st_size, 5000)
            self.assertTrue(paper_png.exists())
            self.assertTrue(telem_json.exists())
            self.assertGreaterEqual(telem.strokes_drawn, 4)
            self.assertGreater(telem.max_contact_force_N, 0.02)
            self.assertGreater(telem.max_bristle_bend_deg, 0.5)
            self.assertLess(telem.mean_tracking_err_mm, 5.0)

            img = cv2.imread(str(paper_png))
            self.assertIsNotNone(img)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            self.assertLess(int(gray.min()), 220)

    def test_web_viewer_smoke(self) -> None:
        scene = make_bookmark_scene(sky="夕阳", plant="竹", creature="燕子", ground="小舟", seed=1)
        result_box: dict = {}
        err_box: list[BaseException] = []

        def _run() -> None:
            try:
                result_box["telem"] = simulate_web_viewer(
                    scene,
                    robot="parametric",
                    max_strokes=2,
                    port=8094,
                    open_browser=False,
                    max_seconds=2.5,
                    hold_when_done=False,
                )
            except BaseException as exc:  # pragma: no cover
                err_box.append(exc)

        th = threading.Thread(target=_run, daemon=True)
        th.start()

        deadline = time.perf_counter() + 2.5
        got_root = False
        got_model = False
        while time.perf_counter() < deadline:
            try:
                if not got_root:
                    with urllib.request.urlopen("http://127.0.0.1:8094/", timeout=1.5) as r1:
                        got_root = (r1.status == 200 and len(r1.read()) > 0)
                if not got_model:
                    with urllib.request.urlopen("http://127.0.0.1:8094/model", timeout=1.5) as r2:
                        got_model = (r2.status == 200 and len(r2.read()) > 0)
                if got_root and got_model:
                    break
            except Exception:
                time.sleep(0.12)

        th.join(timeout=8.0)
        self.assertFalse(th.is_alive(), "WebViewer thread did not exit cleanly")
        self.assertEqual(err_box, [])
        self.assertTrue(got_root, "GET / did not return HTTP 200")
        self.assertTrue(got_model, "GET /model did not return HTTP 200")
        self.assertIn("telem", result_box)
        self.assertGreater(result_box["telem"].sim_steps, 0)

    def test_studio_sim_record_endpoint(self) -> None:
        meta = studio_server.render_request(
            {
                "kind": "bookmark",
                "picks": {"sky": "夕阳", "plant": "竹", "creature": "燕子", "ground": "小舟"},
                "seed": 1,
            }
        )
        rid = meta["render_id"]
        sim_key = f"{rid}_parametric_desk_hero_3"
        try:
            res = studio_server.sim_record_request(
                {
                    "render_id": rid,
                    "robot": "parametric",
                    "camera": "desk_hero",
                    "max_strokes": 3,
                }
            )
            self.assertTrue(res["ok"])
            self.assertIn("video_url", res)
            self.assertIn("paper_url", res)
            self.assertGreaterEqual(res["telemetry"]["strokes_drawn"], 2)
            mp4_file = studio_server.SIM_CACHE_DIR / f"{sim_key}.mp4"
            self.assertTrue(mp4_file.exists())
            self.assertGreater(mp4_file.stat().st_size, 5000)
        finally:
            with studio_server._CACHE_LOCK:
                studio_server._SIM_CACHE.pop(sim_key, None)
            for suffix in (".mp4", "_paper.png", "_telemetry.json"):
                p = studio_server.SIM_CACHE_DIR / f"{sim_key}{suffix}"
                if p.exists():
                    p.unlink()


if __name__ == "__main__":
    unittest.main()
