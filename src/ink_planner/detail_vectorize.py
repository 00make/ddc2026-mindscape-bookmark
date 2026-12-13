"""L5 micro-detail vectorization (pavilion silhouette skeleton & flying birds) for single-brush tip execution."""
from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.morphology import skeletonize

from ink_engine.brush import BrushStroke, BrushSpec, SHANSHUI_JIANHAO, resample
from .preprocess import TargetAnalysis


def _trace_skeleton_paths(skel: np.ndarray) -> list[list[tuple[int, int]]]:
    """Trace connected 8-neighbor skeleton pixels into ordered polylines."""
    H, W = skel.shape
    pts_set = {(int(x), int(y)) for y, x in np.argwhere(skel > 0)}
    if not pts_set:
        return []

    def neighbors(x: int, y: int) -> list[tuple[int, int]]:
        out = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nb = (x + dx, y + dy)
                if nb in pts_set:
                    out.append(nb)
        return out

    deg = {p: len(neighbors(p[0], p[1])) for p in pts_set}
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    visited_pts: set[tuple[int, int]] = set()
    paths: list[list[tuple[int, int]]] = []

    # Start from endpoints (deg==1) and branch junctions (deg>=3) first
    starts = [p for p, d in deg.items() if d == 1] + [p for p, d in deg.items() if d >= 3]
    for st in starts:
        for nb in neighbors(st[0], st[1]):
            edge = (st, nb) if st < nb else (nb, st)
            if edge in visited_edges:
                continue
            path = [st, nb]
            visited_edges.add(edge)
            visited_pts.add(st)
            visited_pts.add(nb)
            prev, cur = st, nb
            while deg.get(cur, 0) == 2:
                nbs = [q for q in neighbors(cur[0], cur[1]) if q != prev]
                if not nbs:
                    break
                nxt = nbs[0]
                e2 = (cur, nxt) if cur < nxt else (nxt, cur)
                if e2 in visited_edges:
                    break
                visited_edges.add(e2)
                visited_pts.add(nxt)
                path.append(nxt)
                prev, cur = cur, nxt
            paths.append(path)

    # Any leftover closed loops or isolated dots
    for p in list(pts_set - visited_pts):
        nbs = neighbors(p[0], p[1])
        if not nbs:
            paths.append([p])
            visited_pts.add(p)
        else:
            path = [p]
            visited_pts.add(p)
            cur = p
            while True:
                unvis = [q for q in neighbors(cur[0], cur[1]) if q not in visited_pts]
                if not unvis:
                    break
                cur = unvis[0]
                visited_pts.add(cur)
                path.append(cur)
            paths.append(path)

    return paths


def extract_detail_strokes(
    an: TargetAnalysis,
    spec: BrushSpec = SHANSHUI_JIANHAO,
    layer_id: int = 50,
) -> list[BrushStroke]:
    """Convert L5 micro-details (hilltop pavilion & flying birds) into crisp single-brush tip strokes."""
    l5 = an.layers["L5_details"]
    if float(l5.max()) < 0.2:
        return []

    # Crisp dark mask inside L5
    dark_bin = ((l5 > 0.25) & (an.clean_gray < 0.78)).astype(np.uint8)
    num_lbl, lbl_img, stats, centroids = cv2.connectedComponentsWithStats(dark_bin, connectivity=8)
    dist_map = cv2.distanceTransform(dark_bin, cv2.DIST_L2, 5)
    mm_per_px = an.w_mm / max(1, an.work_w - 1)

    strokes: list[BrushStroke] = []
    for cid in range(1, num_lbl):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 2:
            continue
        comp = (lbl_img == cid).astype(np.uint8)
        cx, cy = float(centroids[cid][0]), float(centroids[cid][1])

        if area <= 32:
            # Tiny flying bird: fit oriented crescent / wing flick using PCA of dark pixels
            ys, xs = np.nonzero(comp)
            pts_px = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
            mean = pts_px.mean(axis=0)
            centered = pts_px - mean
            if len(pts_px) >= 3:
                cov = (centered.T @ centered) / max(1, len(pts_px))
                vals, vecs = np.linalg.eigh(cov)
                major = vecs[:, 1]
                minor = vecs[:, 0]
                span = max(1.4, min(5.5, 2.2 * math.sqrt(max(0.2, float(vals[1])))))
            else:
                major = np.array([1.0, -0.35], dtype=np.float64)
                major /= np.linalg.norm(major)
                minor = np.array([0.35, 1.0], dtype=np.float64)
                span = 1.6

            p_l = mean - major * span
            p_m = mean - minor * (0.28 * span)
            p_r = mean + major * span
            pts_mm = [an.px_to_mm(p_l[0], p_l[1]), an.px_to_mm(p_m[0], p_m[1]), an.px_to_mm(p_r[0], p_r[1])]
            pts_rs, _ = resample(pts_mm, step=0.6)
            n = len(pts_rs)
            # Gentle wing press peaking at bird body
            u = np.linspace(0.0, 1.0, n)
            press_scale = max(0.04, min(0.14, (math.sqrt(area) * mm_per_px - spec.tip_mm) / max(1.0, spec.belly_mm) * 0.55))
            press = [max(0.025, float(press_scale * (0.35 + 0.65 * math.sin(math.pi * ui)))) for ui in u]
            mean_dark = float(an.target_dark[comp > 0].mean())
            tone = "charred" if mean_dark > 0.60 else ("dense" if mean_dark > 0.38 else "mid")
            strokes.append(
                BrushStroke(
                    pts=[(float(x), float(y)) for x, y in pts_rs],
                    press=press,
                    paint="ink",
                    tone=tone,
                    tilt=0.0,
                    water=0.04,
                    reach=90.0,
                    layer=layer_id,
                    solid=False,
                )
            )
            continue

        # Larger micro-structure (hilltop pavilion): skeletonize and trace crisp architectural strokes
        skel = skeletonize(comp > 0).astype(np.uint8)
        raw_paths = _trace_skeleton_paths(skel)
        for path in raw_paths:
            if len(path) == 1:
                x0, y0 = path[0]
                p0 = an.px_to_mm(x0, y0)
                p1 = an.px_to_mm(x0 + 0.8, y0 + 0.4)
                pts_mm = [p0, p1]
                widths_mm = [max(spec.tip_mm, 1.6 * float(dist_map[y0, x0]) * mm_per_px)] * 2
            else:
                pts_mm = [an.px_to_mm(x, y) for x, y in path]
                widths_mm = [max(spec.tip_mm, 1.85 * float(dist_map[y, x]) * mm_per_px) for x, y in path]

            pts_rs, s_arr = resample(pts_mm, step=0.8)
            if len(pts_rs) < 2:
                continue
            s_max = float(s_arr[-1]) if s_arr[-1] > 0 else 1.0
            w_interp = np.interp(s_arr, np.linspace(0.0, s_max, len(widths_mm)), widths_mm)
            press = [
                max(0.03, min(0.24, float((wi - spec.tip_mm) / max(1.0, spec.belly_mm))))
                for wi in w_interp
            ]
            # Sample average darkness along path
            dark_vals = [float(an.target_dark[y, x]) for x, y in path]
            mean_dark = float(np.mean(dark_vals)) if dark_vals else 0.65
            tone = "charred" if mean_dark > 0.62 else ("dense" if mean_dark > 0.42 else "mid")
            strokes.append(
                BrushStroke(
                    pts=[(float(x), float(y)) for x, y in pts_rs],
                    press=press,
                    paint="ink",
                    tone=tone,
                    tilt=0.08,
                    water=0.06,
                    reach=85.0,
                    layer=layer_id,
                    solid=True,
                )
            )
    return strokes
