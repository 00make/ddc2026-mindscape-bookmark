"""Pure local physical execution planner for brush strokes.

No cloud quantum solver required:
1. Enforces light-to-dark `PAINT_ORDER` (minimizes brush washes and prevents color pollution).
2. Within each pigment batch, sorts dilutions light-to-dark (`TONE_ORDER`) unless `flat=True`.
3. Preserves structural partial order (`solid=True` skeleton strokes before `solid=False` details).
4. Optimizes air-travel distance inside each homogeneous subset using bidirectional
   nearest-neighbor + O(M) direction DP + prefix-sum accelerated reversible 2-opt/Or-opt,
   strictly respecting `BrushStroke.is_reversible()`.
5. Re-checks ink budget (`enforce_ink_budget`) and tags `wash_before` / `dip`.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .brush import BrushStroke
from .constraints import SafeCanvasArea, enforce_ink_budget
from .palette import paint_rank, tone_rank

DRAW_SPEED_MM_S = 25.0
AIR_SPEED_MM_S = 35.0
HOP_SEC = 0.8
DIP_SEC = 2.0
WASH_SEC = 20.0


@dataclass
class ExecutionStats:
    strokes_count: int
    wash_count: int
    dip_count: int
    draw_mm: float
    air_before_mm: float
    air_after_mm: float
    air_saved_mm: float
    air_saved_pct: float
    est_time_sec: float
    plan_elapsed_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


def air_travel_mm(
    strokes: list[BrushStroke],
    start_xy: tuple[float, float] | None = (0.0, 0.0),
    end_xy: tuple[float, float] | None = None,
) -> float:
    """Compute total lifted air-travel distance (mm) across a stroke sequence."""
    if not strokes:
        return 0.0
    total = 0.0
    if start_xy is not None:
        total += math.dist(start_xy, strokes[0].pts[0])
    for a, b in zip(strokes, strokes[1:]):
        total += math.dist(a.pts[-1], b.pts[0])
    if end_xy is not None:
        total += math.dist(strokes[-1].pts[-1], end_xy)
    return total


def _optimize_directions_dp(
    seq: list[BrushStroke],
    start_xy: tuple[float, float] | None = None,
    end_xy: tuple[float, float] | None = None,
) -> list[BrushStroke]:
    """O(M) DP choosing optimal forward/reverse direction for reversible strokes."""
    n = len(seq)
    if n == 0:
        return []
    rev_ok = [s.is_reversible() for s in seq]
    pts_se = [(s.pts[0], s.pts[-1]) for s in seq]

    def entry_pt(i: int, d: int) -> tuple[float, float]:
        return pts_se[i][1] if d == 1 else pts_se[i][0]

    def exit_pt(i: int, d: int) -> tuple[float, float]:
        return pts_se[i][0] if d == 1 else pts_se[i][1]

    inf = 1e18
    dp = [[inf, inf] for _ in range(n)]
    parent = [[0, 0] for _ in range(n)]

    for d0 in (0, 1):
        if d0 == 1 and not rev_ok[0]:
            continue
        dp[0][d0] = math.dist(start_xy, entry_pt(0, d0)) if start_xy is not None else 0.0

    for k in range(1, n):
        for dk in (0, 1):
            if dk == 1 and not rev_ok[k]:
                continue
            ek = entry_pt(k, dk)
            c0 = dp[k - 1][0] + math.dist(exit_pt(k - 1, 0), ek)
            c1 = dp[k - 1][1] + math.dist(exit_pt(k - 1, 1), ek) if rev_ok[k - 1] else inf
            if c1 < c0:
                dp[k][dk] = c1
                parent[k][dk] = 1
            else:
                dp[k][dk] = c0
                parent[k][dk] = 0

    if end_xy is not None:
        for d_last in (0, 1):
            if dp[n - 1][d_last] < inf:
                dp[n - 1][d_last] += math.dist(exit_pt(n - 1, d_last), end_xy)

    cur_d = 1 if (rev_ok[n - 1] and dp[n - 1][1] < dp[n - 1][0]) else 0
    dirs = [0] * n
    for k in range(n - 1, -1, -1):
        dirs[k] = cur_d
        cur_d = parent[k][cur_d]

    return [s.reversed_copy() if d == 1 else s for s, d in zip(seq, dirs)]


def _greedy_nn_order(
    strokes: list[BrushStroke],
    start_xy: tuple[float, float] | None = None,
) -> list[BrushStroke]:
    """Bidirectional nearest-neighbor construction."""
    n = len(strokes)
    if n <= 1:
        return list(strokes)
    rev_ok = [s.is_reversible() for s in strokes]
    unused = list(range(n))
    cur = start_xy if start_xy is not None else strokes[0].pts[0]
    built: list[BrushStroke] = []

    while unused:
        best_pos = 0
        best_flip = False
        best_d = 1e18
        for pos, idx in enumerate(unused):
            s = strokes[idx]
            df = math.dist(cur, s.pts[0])
            if df < best_d:
                best_d = df
                best_pos = pos
                best_flip = False
            if rev_ok[idx]:
                dr = math.dist(cur, s.pts[-1])
                if dr < best_d:
                    best_d = dr
                    best_pos = pos
                    best_flip = True
        chosen = unused.pop(best_pos)
        st = strokes[chosen].reversed_copy() if best_flip else strokes[chosen]
        built.append(st)
        cur = st.pts[-1]
    return built


def _reversible_2opt_polish(
    seq: list[BrushStroke],
    start_xy: tuple[float, float] | None = None,
    end_xy: tuple[float, float] | None = None,
    max_rounds: int = 4,
) -> list[BrushStroke]:
    """O(1) prefix-sum accelerated reversible 2-opt + Or-opt local search."""
    n = len(seq)
    if n <= 1:
        return _optimize_directions_dp(list(seq), start_xy=start_xy, end_xy=end_xy)

    cur = _optimize_directions_dp(list(seq), start_xy=start_xy, end_xy=end_xy)
    rev_ok = [s.is_reversible() for s in cur]

    for _ in range(max_rounds):
        improved = False
        p0s = [s.pts[0] for s in cur]
        p1s = [s.pts[-1] for s in cur]
        r_en = [p1s[k] if rev_ok[k] else p0s[k] for k in range(n)]
        r_ex = [p0s[k] if rev_ok[k] else p1s[k] for k in range(n)]

        fwd_pref = [0.0] * n
        rev_pref = [0.0] * n
        for k in range(n - 1):
            fwd_pref[k + 1] = fwd_pref[k] + math.dist(p1s[k], p0s[k + 1])
            rev_pref[k + 1] = rev_pref[k] + math.dist(r_ex[k + 1], r_en[k])

        best_gain = 1e-6
        best_ij: tuple[int, int] | None = None
        for i in range(n - 1):
            pb = start_xy if i == 0 else p1s[i - 1]
            re_i = r_ex[i]
            c_pb_old = math.dist(pb, p0s[i]) if pb is not None else 0.0
            fi, ri = fwd_pref[i], rev_pref[i]
            for j in range(i + 1, n):
                pa = end_xy if j == n - 1 else p0s[j + 1]
                old_c = c_pb_old + (fwd_pref[j] - fi) + (math.dist(p1s[j], pa) if pa is not None else 0.0)
                new_c = (
                    (math.dist(pb, r_en[j]) if pb is not None else 0.0)
                    + (rev_pref[j] - ri)
                    + (math.dist(re_i, pa) if pa is not None else 0.0)
                )
                gain = old_c - new_c
                if gain > best_gain:
                    best_gain = gain
                    best_ij = (i, j)

        if best_ij is not None:
            bi, bj = best_ij
            cur[bi: bj + 1] = [cur[k].reversed_copy() if rev_ok[k] else cur[k] for k in range(bj, bi - 1, -1)]
            rev_ok[bi: bj + 1] = list(reversed(rev_ok[bi: bj + 1]))
            improved = True
            p0s = [s.pts[0] for s in cur]
            p1s = [s.pts[-1] for s in cur]

        # Or-opt single-stroke relocation
        best_or_gain = 1e-6
        best_or_move: tuple[int, int, BrushStroke, bool] | None = None
        for i in range(n):
            pb = start_xy if i == 0 else p1s[i - 1]
            pa = end_xy if i == n - 1 else p0s[i + 1]
            rem_saved = (
                (math.dist(pb, p0s[i]) if pb is not None else 0.0)
                + (math.dist(p1s[i], pa) if pa is not None else 0.0)
                - (math.dist(pb, pa) if (pb is not None and pa is not None) else 0.0)
            )
            if rem_saved <= 0.5:
                continue
            rk = rev_ok[i]
            s_cur = cur[i]
            sp0, sp1 = p0s[i], p1s[i]
            for ins in range(n + 1):
                if ins == i or ins == i + 1:
                    continue
                lp = start_xy if ins == 0 else p1s[ins - 1]
                rp = end_xy if ins == n else p0s[ins]
                base_b = math.dist(lp, rp) if (lp is not None and rp is not None) else 0.0
                add_fwd = (math.dist(lp, sp0) if lp is not None else 0.0) + (math.dist(sp1, rp) if rp is not None else 0.0)
                g_fwd = rem_saved - (add_fwd - base_b)
                if g_fwd > best_or_gain:
                    best_or_gain = g_fwd
                    best_or_move = (i, ins, s_cur, rk)
                if rk:
                    add_rev = (math.dist(lp, sp1) if lp is not None else 0.0) + (math.dist(sp0, rp) if rp is not None else 0.0)
                    g_rev = rem_saved - (add_rev - base_b)
                    if g_rev > best_or_gain:
                        best_or_gain = g_rev
                        best_or_move = (i, ins, s_cur.reversed_copy(), rk)

        if best_or_move is not None:
            src_i, dst_ins, moved_st, moved_rk = best_or_move
            cur.pop(src_i)
            rev_ok.pop(src_i)
            adj_ins = dst_ins - 1 if dst_ins > src_i else dst_ins
            cur.insert(adj_ins, moved_st)
            rev_ok.insert(adj_ins, moved_rk)
            improved = True

        if not improved:
            break

    return _optimize_directions_dp(cur, start_xy=start_xy, end_xy=end_xy)


def _optimize_subset(sub: list[BrushStroke], start_xy: tuple[float, float]) -> list[BrushStroke]:
    if len(sub) <= 1:
        return _optimize_directions_dp(list(sub), start_xy=start_xy)
    nn = _greedy_nn_order(sub, start_xy=start_xy)
    pol_nn = _reversible_2opt_polish(nn, start_xy=start_xy)
    pol_orig = _reversible_2opt_polish(list(sub), start_xy=start_xy)
    c_nn = air_travel_mm(pol_nn, start_xy=start_xy)
    c_or = air_travel_mm(pol_orig, start_xy=start_xy)
    c_raw = air_travel_mm(sub, start_xy=start_xy)
    best = pol_nn if c_nn <= c_or else pol_orig
    if c_raw + 1e-6 < air_travel_mm(best, start_xy=start_xy):
        best = list(sub)
    return best


def plan_execution(
    strokes: list[BrushStroke],
    start_xy: tuple[float, float] = (27.25, 165.0),
    flat: bool = False,
    preserve_layer: bool = False,
) -> tuple[list[BrushStroke], ExecutionStats]:
    """Order strokes into a collision-free, wash-minimal, low-air-travel robot trajectory."""
    t0 = time.perf_counter()
    if not strokes:
        return [], ExecutionStats(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Normalize flat mode (single undiluted concentration per color, crisp edges)
    normalized: list[BrushStroke] = []
    for st in strokes:
        s2 = copy.copy(st)
        if flat:
            s2.tone = "dense"
            s2.water = 0.0
        normalized.append(s2)

    # Baseline ordering (same light-to-dark grouping before spatial optimization)
    if preserve_layer:
        key_fn = lambda s: (s.layer, paint_rank(s.paint), tone_rank(s.tone), 0 if s.solid else 1)
    else:
        key_fn = lambda s: (paint_rank(s.paint), tone_rank(s.tone), 0 if s.solid else 1)

    baseline = sorted(normalized, key=key_fn)
    air_before = air_travel_mm(baseline, start_xy=start_xy)

    # Group contiguous homogeneous buckets (layer/paint/tone/solid) and optimize path per bucket
    ordered: list[BrushStroke] = []
    cur_xy = start_xy
    i = 0
    while i < len(baseline):
        k_cur = key_fn(baseline[i])
        j = i + 1
        while j < len(baseline) and key_fn(baseline[j]) == k_cur:
            j += 1
        bucket = baseline[i:j]
        i = j
        opt_bucket = _optimize_subset(bucket, start_xy=cur_xy)
        ordered.extend(opt_bucket)
        cur_xy = opt_bucket[-1].pts[-1]

    # Guarantee monotonicity against baseline
    air_after_cand = air_travel_mm(ordered, start_xy=start_xy)
    if air_after_cand > air_before + 1e-6:
        ordered = baseline
        air_after = air_before
    else:
        air_after = air_after_cand

    # Enforce wash_before on paint switches and ink budget re-dips
    planned = enforce_ink_budget(ordered)
    prev_paint: str | None = None
    wash_count = 0
    dip_count = 0
    draw_mm = 0.0
    for st in planned:
        if st.paint != prev_paint:
            st.wash_before = True
            st.dip = True
            wash_count += 1
        else:
            st.wash_before = False
        if st.dip:
            dip_count += 1
        draw_mm += st.length_mm()
        prev_paint = st.paint

    saved_mm = max(0.0, air_before - air_after)
    saved_pct = (saved_mm / air_before * 100.0) if air_before > 1e-6 else 0.0
    est_time = (
        wash_count * WASH_SEC
        + dip_count * DIP_SEC
        + len(planned) * HOP_SEC
        + draw_mm / DRAW_SPEED_MM_S
        + air_after / AIR_SPEED_MM_S
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    stats = ExecutionStats(
        strokes_count=len(planned),
        wash_count=wash_count,
        dip_count=dip_count,
        draw_mm=round(draw_mm, 1),
        air_before_mm=round(air_before, 1),
        air_after_mm=round(air_after, 1),
        air_saved_mm=round(saved_mm, 1),
        air_saved_pct=round(saved_pct, 1),
        est_time_sec=round(est_time, 1),
        plan_elapsed_ms=elapsed_ms,
    )
    return planned, stats


def export_trajectory(
    strokes: list[BrushStroke],
    area: SafeCanvasArea,
    stats: ExecutionStats | None = None,
    path: str | Path | None = None,
    meta: dict | None = None,
) -> dict:
    """Build (and optionally save) the canonical robot-executable JSON payload."""
    payload = {
        "schema": "mindscape-ink-trajectory/v2",
        "canvas_mm": [area.w_mm, area.h_mm],
        "safe_box_mm": list(area.box_mm) if area.box_mm else [0.0, 0.0, area.w_mm, area.h_mm],
        "hole": list(area.hole) if area.hole else None,
        "clamp_mm": area.clamp_mm,
        "stats": stats.to_dict() if stats else None,
        "meta": meta or {},
        "strokes": [s.to_dict() for s in strokes],
    }
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
