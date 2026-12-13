"""Automated verification suite for ink physics, 33 motifs, constraints, and studio API."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from composition import (  # noqa: E402
    PRESET_FACTORIES,
    available_seals,
    build_preset,
    make_bookmark_scene,
)
from ink_engine import (  # noqa: E402
    air_travel_mm,
    export_trajectory,
    paint_rank,
    plan_execution,
    validate_strokes,
)
from motifs import MotifStyle, generate_motif, list_catalog  # noqa: E402
from studio import render_request  # noqa: E402


class TestMotifLibrary(unittest.TestCase):
    def test_all_33_motifs_wet_and_flat(self) -> None:
        cat = list_catalog()
        total = sum(len(v) for v in cat.values())
        self.assertEqual(total, 33)
        for c, names in cat.items():
            for name in names:
                for flat in (False, True):
                    st = generate_motif(c, name, seed=1, style=MotifStyle(flat=flat))
                    self.assertGreater(len(st), 0, f"{c}/{name} flat={flat} produced 0 strokes")
                    for s in st:
                        self.assertGreaterEqual(len(s.pts), 2)
                        self.assertEqual(len(s.pts), len(s.press))
                        if flat:
                            self.assertEqual(s.tone, "dense")
                            self.assertEqual(s.water, 0.0)

    def test_aliases_and_concurrent_determinism(self) -> None:
        s_simp = generate_motif("sky", "夕阳", seed=7)
        s_trad = generate_motif("sky", "夕陽", seed=7)
        self.assertEqual(len(s_simp), len(s_trad))
        self.assertEqual(s_simp[0].pts, s_trad[0].pts)

        # Concurrent motif generation with different seeds must never interfere
        def _run(args: tuple[str, str, int]) -> list[tuple[float, float]]:
            c, n, sd = args
            return generate_motif(c, n, seed=sd)[0].pts

        ref_bamboo = _run(("plant", "竹", 42))
        ref_orchid = _run(("plant", "兰", 99))
        tasks = [("plant", "竹", 42), ("plant", "兰", 99)] * 8
        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_run, tasks))
        for i, pts in enumerate(results):
            expected = ref_bamboo if i % 2 == 0 else ref_orchid
            self.assertEqual(pts, expected)


class TestPlannerAndConstraints(unittest.TestCase):
    def test_presets_zero_validation_errors_and_invariants(self) -> None:
        for pname in PRESET_FACTORIES:
            for flat in (False, True):
                scene = build_preset(pname, seed=1, flat=flat)
                raw = scene.build_strokes()
                self.assertGreater(len(raw), 10, f"{pname} flat={flat} too few strokes")

                planned, stats = plan_execution(raw, start_xy=scene.spec.start_xy(), flat=flat)
                errs = validate_strokes(planned, scene.spec.to_safe_area())
                self.assertEqual(errs, [], f"{pname} flat={flat} validation errors: {errs}")

                # Monotonic air travel & light-to-dark paint ordering
                self.assertLessEqual(stats.air_after_mm, stats.air_before_mm + 0.1)
                ranks = [paint_rank(s.paint) for s in planned]
                self.assertEqual(ranks, sorted(ranks), f"{pname} paint order violated")

                # First stroke of every color batch must wash & dip
                prev_p = None
                for st in planned:
                    if st.paint != prev_p:
                        self.assertTrue(st.wash_before)
                        self.assertTrue(st.dip)
                    prev_p = st.paint

    def test_irreversible_strokes_never_flipped(self) -> None:
        scene = make_bookmark_scene("夕阳", "竹", "燕子", "小舟", seed=3, flat=False)
        raw = scene.build_strokes()
        irrev_before = {
            (round(s.pts[0][0], 2), round(s.pts[0][1], 2), round(s.pts[-1][0], 2), round(s.pts[-1][1], 2))
            for s in raw
            if not s.is_reversible()
        }
        planned, _ = plan_execution(raw, start_xy=scene.spec.start_xy(), flat=False)
        for s in planned:
            if not s.is_reversible():
                sig = (round(s.pts[0][0], 2), round(s.pts[0][1], 2), round(s.pts[-1][0], 2), round(s.pts[-1][1], 2))
                self.assertIn(sig, irrev_before, "An irreversible stroke was flipped or altered")

    def test_trajectory_export_json(self) -> None:
        scene = make_bookmark_scene("明月", "松", "鹤", "石", seed=2, flat=True)
        res = scene.plan_and_render(px_per_mm=6.0, seed=2)
        self.assertEqual(res.validation_errors, [])
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "traj.json"
            payload = export_trajectory(res.strokes, res.spec.to_safe_area(), res.stats, path=out_json)
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema"], "mindscape-ink-trajectory/v2")
            self.assertEqual(len(loaded["strokes"]), len(res.strokes))
            self.assertEqual(loaded["stats"]["strokes_count"], payload["stats"]["strokes_count"])


class TestSealsAndStudio(unittest.TestCase):
    def test_seals_present_and_render_request(self) -> None:
        seals = available_seals()
        self.assertEqual(len(seals), 12)
        meta = render_request({
            "kind": "bookmark",
            "picks": {"sky": "夕阳", "plant": "竹", "creature": "燕子", "ground": "小舟"},
            "seed": 1,
            "flat": False,
            "seal": seals[0],
            "px_per_mm": 6.0,
        })
        self.assertTrue(meta["ok"])
        self.assertEqual(meta["validation_errors"], [])
        self.assertGreater(len(meta["strokes_preview"]), 20)


if __name__ == "__main__":
    unittest.main()
