"""Stage 1: Watermark suppression, negative-space void mask, ETF orientation field & 5-layer decomposition."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class TargetAnalysis:
    """Structured multi-layer analysis of a target Chinese ink painting."""

    source_path: Path
    w_mm: float
    h_mm: float
    work_w: int
    work_h: int
    raw_gray: np.ndarray            # (H, W) float32 [0, 1]
    clean_gray: np.ndarray          # (H, W) float32 [0, 1], watermark-suppressed & paper-normalized
    target_dark: np.ndarray         # (H, W) float32 [0, 1], 1 - clean_gray
    void_mask: np.ndarray           # (H, W) float32 [0, 1], sky + mist + 4 waterfalls
    waterfall_mask: np.ndarray      # (H, W) float32 [0, 1], thin bright waterfalls inside peaks
    etf_tx: np.ndarray              # (H, W) float32 unit tangent X
    etf_ty: np.ndarray              # (H, W) float32 unit tangent Y
    etf_coherence: np.ndarray       # (H, W) float32 [0, 1] orientation strength
    grad_mag: np.ndarray            # (H, W) float32 [0, 1] normalized gradient magnitude
    layers: dict[str, np.ndarray]   # soft masks [0, 1] for L1_distant..L5_details
    detail_roi_mask: np.ndarray     # (H, W) float32 ROI mask around pavilion, birds & waterfalls

    def px_to_mm(self, x_px: float, y_px: float) -> tuple[float, float]:
        return (
            float(x_px) * (self.w_mm / max(1, self.work_w - 1)),
            float(y_px) * (self.h_mm / max(1, self.work_h - 1)),
        )

    def mm_to_px(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        return (
            float(x_mm) * ((self.work_w - 1) / max(1e-6, self.w_mm)),
            float(y_mm) * ((self.work_h - 1) / max(1e-6, self.h_mm)),
        )


def suppress_watermarks(gray: np.ndarray) -> np.ndarray:
    """Suppress faint low-contrast diagonal stock watermarks while preserving ink edges & micro-details."""
    g = np.clip(gray.astype(np.float32), 0.0, 1.0)
    # 1. Edge-preserving base estimate (smooths faint watermark lettering, preserves cliff/bird contrast)
    base = cv2.bilateralFilter(g, d=9, sigmaColor=0.065, sigmaSpace=7.0)
    detail = g - base

    # 2. Soft-threshold weak micro-contrast residual (watermarks live at |detail| ~ 0.015..0.045)
    thresh = 0.036
    shrunk = np.sign(detail) * np.maximum(0.0, np.abs(detail) - thresh)
    # Restore crisp small dark features (birds, pavilion) via local contrast boost
    strong = np.clip((np.abs(detail) - 0.065) / 0.06, 0.0, 1.0)
    clean = base + shrunk * (1.0 - strong) + detail * strong

    # 3. Gentle paper-white normalization (96th percentile sky -> 1.0, darks untouched)
    p_hi = float(np.percentile(clean, 96.5))
    if p_hi > 0.88:
        clean = np.clip(clean / p_hi, 0.0, 1.0)
    return clean.astype(np.float32)


def compute_etf(gray: np.ndarray, sigma_grad: float = 1.6, sigma_tensor: float = 4.5, iters: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth Edge Tangent Flow (ETF) via iterative structure-tensor refinement."""
    blur = cv2.GaussianBlur(gray, (0, 0), sigma_grad)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    gmag_norm = gmag / (float(np.percentile(gmag, 99.0)) + 1e-6)
    gmag_norm = np.clip(gmag_norm, 0.0, 1.0).astype(np.float32)

    # Structure tensor J = G * [gx^2, gx*gy; gx*gy, gy^2]
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma_tensor)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma_tensor)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma_tensor)

    # Minor eigenvector of J gives tangent direction along edges/contours
    diff = jxx - jyy
    root = np.hypot(diff, 2.0 * jxy)
    lam1 = 0.5 * (jxx + jyy + root)
    lam2 = 0.5 * (jxx + jyy - root)
    coherence = np.clip((lam1 - lam2) / (lam1 + lam2 + 1e-6), 0.0, 1.0).astype(np.float32)

    # Principal gradient angle -> tangent = angle + pi/2
    grad_ang = 0.5 * np.arctan2(2.0 * jxy, diff)
    tan_ang = grad_ang + 0.5 * math.pi

    # Double-angle vector field smoothing (orientation-invariant across 180 deg)
    c2 = np.cos(2.0 * tan_ang) * (0.2 + 0.8 * coherence)
    s2 = np.sin(2.0 * tan_ang) * (0.2 + 0.8 * coherence)
    for _ in range(max(1, iters)):
        c2 = cv2.GaussianBlur(c2, (0, 0), 3.5)
        s2 = cv2.GaussianBlur(s2, (0, 0), 3.5)
    smooth_ang = 0.5 * np.arctan2(s2, c2)
    tx = np.cos(smooth_ang).astype(np.float32)
    ty = np.sin(smooth_ang).astype(np.float32)

    # Gently guide very low-coherence horizontal lake bottom toward horizontal water ripples
    H, W = gray.shape
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    water_hint = np.clip((yy - 0.68) / 0.16, 0.0, 1.0) * (1.0 - np.clip(coherence * 1.5, 0.0, 1.0))
    tx = tx * (1.0 - water_hint) + 1.0 * water_hint
    ty = ty * (1.0 - water_hint)
    nrm = np.hypot(tx, ty) + 1e-6
    return (tx / nrm).astype(np.float32), (ty / nrm).astype(np.float32), coherence, gmag_norm


def extract_void_and_waterfalls(clean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Detect pure-paper negative space (sky, mist belt) AND narrow vertical white waterfalls."""
    H, W = clean.shape
    # 1. Pure-paper sky / central mist belt (keep >0.945 so pale distant peaks at 0.78-0.93 stay paintable!)
    bright = np.clip((clean - 0.942) / 0.045, 0.0, 1.0).astype(np.float32)

    # 2. Local bright vertical ribbons inside darker peaks -> catches narrow 2-6 px waterfalls!
    # Horizontal-only blur compares each pixel to left/right neighboring cliff darkness
    horiz_bg = cv2.GaussianBlur(clean, (0, 0), sigmaX=max(8.0, W * 0.022), sigmaY=1.5)
    vert_smooth = cv2.GaussianBlur(clean, (0, 0), sigmaX=1.0, sigmaY=max(4.0, H * 0.018))
    ribbon = (vert_smooth - horiz_bg)
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    upper_band = np.clip((0.62 - yy) / 0.08, 0.0, 1.0)

    wf = np.clip((ribbon - 0.14) / 0.14, 0.0, 1.0) * np.clip((clean - 0.78) / 0.14, 0.0, 1.0) * upper_band
    # Keep vertically elongated waterfall structures via vertical morphological open
    k_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(9, int(H * 0.045))))
    wf_bin = (wf > 0.34).astype(np.uint8)
    wf_bin = cv2.morphologyEx(wf_bin, cv2.MORPH_OPEN, k_vert)
    # Require dark cliff presence on BOTH left and right sides so open sky edges aren't tagged as waterfalls
    num_wf, wf_lbl, wf_stats, _ = cv2.connectedComponentsWithStats(wf_bin, connectivity=8)
    wf_clean = np.zeros_like(wf_bin)
    for cid in range(1, num_wf):
        x = int(wf_stats[cid, cv2.CC_STAT_LEFT])
        y = int(wf_stats[cid, cv2.CC_STAT_TOP])
        bw = int(wf_stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(wf_stats[cid, cv2.CC_STAT_HEIGHT])
        if bh < max(12, int(H * 0.06)) or bw > int(W * 0.08):
            continue
        xl0, xl1 = max(0, x - max(6, int(W * 0.025))), max(1, x)
        xr0, xr1 = min(W - 1, x + bw), min(W, x + bw + max(6, int(W * 0.025)))
        left_dark = float(1.0 - np.mean(clean[y:y + bh, xl0:xl1]))
        right_dark = float(1.0 - np.mean(clean[y:y + bh, xr0:xr1]))
        if left_dark > 0.16 and right_dark > 0.16:
            wf_clean[wf_lbl == cid] = 1
    wf_mask = cv2.GaussianBlur(wf_clean.astype(np.float32), (0, 0), 1.1)
    wf_mask = np.clip(wf_mask * 1.4, 0.0, 1.0).astype(np.float32)

    void_mask = np.clip(np.maximum(bright, wf_mask), 0.0, 1.0).astype(np.float32)
    return void_mask, wf_mask


def decompose_five_layers(clean: np.ndarray, void_mask: np.ndarray, wf_mask: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Decompose monochrome landscape into 5 traditional Chinese ink painting semantic/depth layers."""
    H, W = clean.shape
    dark = np.clip(1.0 - clean, 0.0, 1.0).astype(np.float32)
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]

    # --- L5_details: crisp small dark silhouettes isolated against bright mist (pavilion + flying birds)
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(15, int(W * 0.036)), max(15, int(W * 0.036))))
    bg_open = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_small)
    local_dark_contrast = np.clip(bg_open - clean, 0.0, 1.0)
    isolated_cand = (local_dark_contrast > 0.18) & (bg_open > 0.80) & (yy > 0.24) & (yy < 0.64) & (xx > 0.26) & (xx < 0.68)
    num_lbl, lbl_img, stats, _ = cv2.connectedComponentsWithStats(isolated_cand.astype(np.uint8), connectivity=8)
    l5_bin = np.zeros((H, W), dtype=np.float32)
    max_bird_area = int(H * W * 0.0008)
    max_pavilion_area = int(H * W * 0.0045)
    ring_k_out = np.ones((9, 9), np.uint8)
    ring_k_in = np.ones((3, 3), np.uint8)
    for cid in range(1, num_lbl):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        top_y = int(stats[cid, cv2.CC_STAT_TOP])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        if area < 3 or area > max_pavilion_area:
            continue
        comp = (lbl_img == cid).astype(np.uint8)
        ring = (cv2.dilate(comp, ring_k_out) > 0) & (cv2.dilate(comp, ring_k_in) == 0)
        if not np.any(ring):
            continue
        bright_ring_frac = float((clean[ring] > 0.84).mean())
        # Case A: tiny flying birds (surrounded almost completely by bright sky/mist)
        if area <= max_bird_area and bright_ring_frac > 0.78:
            l5_bin[comp > 0] = 1.0
        # Case B: compact silhouette perched on a misty hillock (pavilion: bright top/sides, compact aspect)
        elif top_y > int(H * 0.42) and bh < int(H * 0.14) and bw < int(W * 0.07) and (bw / max(1.0, bh)) < 1.8:
            upper_ring = ring.copy()
            upper_ring[top_y + int(bh * 0.72):, :] = False
            if np.any(upper_ring) and float((clean[upper_ring] > 0.84).mean()) > 0.75:
                l5_bin[comp > 0] = 1.0
    l5_mask = np.clip(cv2.dilate(l5_bin, np.ones((3, 3), np.uint8)), 0.0, 1.0).astype(np.float32)

    # --- L4_near_rocks: heavy foreground ink masses (lower-left slope, foreground boulders, dark water islets)
    heavy = np.clip((dark - 0.50) / 0.22, 0.0, 1.0)
    lower_fg = np.clip((yy - 0.36) / 0.18, 0.0, 1.0) * np.clip((0.56 - xx) / 0.16, 0.0, 1.0)
    water_rocks = np.clip((yy - 0.58) / 0.08, 0.0, 1.0) * np.clip((dark - 0.36) / 0.18, 0.0, 1.0)
    l4_raw = np.maximum(heavy * (0.45 + 0.55 * lower_fg), water_rocks)
    l4_mask = np.clip(cv2.GaussianBlur(l4_raw, (0, 0), 2.0) * (1.0 - void_mask * 0.9) * (1.0 - l5_mask), 0.0, 1.0)

    # --- L2_water: calm rippling lake & soft reflections in lower third (excluding foreground rocks)
    water_zone = np.clip((yy - 0.62) / 0.10, 0.0, 1.0)
    l2_mask = np.clip(
        water_zone * (1.0 - np.clip(l4_mask * 1.6, 0.0, 1.0)) * np.clip((dark - 0.02) / 0.08, 0.0, 1.0) * (1.0 - void_mask * 0.7),
        0.0,
        1.0,
    ).astype(np.float32)

    # --- L1_distant: pale misty distant mountain washes in upper/mid canvas
    upper_zone = np.clip((0.66 - yy) / 0.10, 0.0, 1.0)
    pale_band = np.clip((dark - 0.03) / 0.08, 0.0, 1.0) * np.clip((0.52 - dark) / 0.22, 0.0, 1.0)
    l1_mask = np.clip(
        cv2.GaussianBlur(upper_zone * pale_band, (0, 0), 2.5) * (1.0 - void_mask) * (1.0 - l5_mask),
        0.0,
        1.0,
    ).astype(np.float32)

    # --- L3_mid_peaks: craggy midground waterfall peaks & textured cliff bodies
    mid_band = np.clip((dark - 0.20) / 0.16, 0.0, 1.0) * upper_zone
    l3_mask = np.clip(
        mid_band * (1.0 - np.clip(l4_mask * 0.85, 0.0, 1.0)) * (1.0 - void_mask) * (1.0 - l5_mask),
        0.0,
        1.0,
    ).astype(np.float32)

    # Detail evaluation ROI: union of L5 (pavilion + birds) and dilated waterfalls
    wf_roi = np.clip(cv2.dilate((wf_mask > 0.2).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32), 0.0, 1.0)
    l5_roi = np.clip(cv2.dilate((l5_mask > 0.2).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(np.float32), 0.0, 1.0)
    detail_roi = np.clip(np.maximum(wf_roi, l5_roi), 0.0, 1.0).astype(np.float32)

    layers = {
        "L1_distant": l1_mask,
        "L2_water": l2_mask,
        "L3_mid_peaks": l3_mask,
        "L4_near_rocks": l4_mask,
        "L5_details": l5_mask,
    }
    return layers, detail_roi


def analyze_target_image(
    image_path: str | Path,
    w_mm: float = 690.0,
    h_mm: float = 340.0,
    work_width: int = 512,
) -> TargetAnalysis:
    """Run full Stage-1 preprocessing and multi-layer structural analysis on a target ink image."""
    p = Path(image_path)
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read target image: {p}")
    raw_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # Resize to target working grid preserving exact physical paper aspect ratio
    work_w = int(work_width)
    work_h = max(32, int(round(work_w * (h_mm / max(1e-6, w_mm)))))
    raw = cv2.resize(raw_full, (work_w, work_h), interpolation=cv2.INTER_AREA).astype(np.float32)

    clean = suppress_watermarks(raw)
    target_dark = np.clip(1.0 - clean, 0.0, 1.0).astype(np.float32)
    void_mask, wf_mask = extract_void_and_waterfalls(clean)
    tx, ty, coh, gmag = compute_etf(clean)
    layers, detail_roi = decompose_five_layers(clean, void_mask, wf_mask)

    return TargetAnalysis(
        source_path=p,
        w_mm=float(w_mm),
        h_mm=float(h_mm),
        work_w=work_w,
        work_h=work_h,
        raw_gray=raw,
        clean_gray=clean,
        target_dark=target_dark,
        void_mask=void_mask,
        waterfall_mask=wf_mask,
        etf_tx=tx,
        etf_ty=ty,
        etf_coherence=coh,
        grad_mag=gmag,
        layers=layers,
        detail_roi_mask=detail_roi,
    )


def save_analysis_sheet(an: TargetAnalysis, out_path: str | Path) -> Path:
    """Render a 2x3 diagnostic contact sheet visualizing watermark cleanup, void/waterfalls, ETF & 5 layers."""
    H, W = an.work_h, an.work_w

    def _gray_bgr(img: np.ndarray, title: str) -> np.ndarray:
        u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
        cv2.putText(bgr, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 40, 210), 2)
        return bgr

    # Panel 1: Cleaned target
    p1 = _gray_bgr(an.clean_gray, "1. Cleaned Target (Watermark Suppressed)")

    # Panel 2: Void mask (blue = mist/sky void, bright cyan/red = waterfalls)
    p2 = cv2.cvtColor(np.clip(an.clean_gray * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    p2[an.void_mask > 0.35] = (p2[an.void_mask > 0.35] * 0.45 + np.array([240, 170, 50]) * 0.55).astype(np.uint8)
    p2[an.waterfall_mask > 0.25] = (0, 60, 255)
    cv2.putText(p2, "2. Void Mask (Blue) & Waterfalls (Red)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 40, 210), 2)

    # Panel 3: ETF orientation field + quiver streamlines
    ang = (np.arctan2(an.etf_ty, an.etf_tx) % math.pi) / math.pi * 180.0
    hsv = np.zeros((H, W, 3), dtype=np.uint8)
    hsv[..., 0] = np.clip(ang, 0, 179).astype(np.uint8)
    hsv[..., 1] = np.clip((0.35 + 0.65 * an.etf_coherence) * 255, 0, 255).astype(np.uint8)
    hsv[..., 2] = np.clip((0.35 + 0.65 * an.target_dark) * 255, 40, 255).astype(np.uint8)
    p3 = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    step = max(12, W // 34)
    for y in range(step // 2, H, step):
        for x in range(step // 2, W, step):
            if an.target_dark[y, x] > 0.06:
                dx = float(an.etf_tx[y, x]) * (step * 0.42)
                dy = float(an.etf_ty[y, x]) * (step * 0.42)
                cv2.line(p3, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(p3, "3. ETF Orientation Field (Brush Flow)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)

    # Panel 4: L1 distant (cyan) + L2 water (blue)
    p4 = np.full((H, W, 3), 245, dtype=np.uint8)
    l1 = an.layers["L1_distant"][..., None]
    l2 = an.layers["L2_water"][..., None]
    p4 = np.clip(p4 * (1.0 - 0.75 * l1) + np.array([180, 160, 70]) * (0.75 * l1), 0, 255).astype(np.uint8)
    p4 = np.clip(p4 * (1.0 - 0.75 * l2) + np.array([210, 120, 40]) * (0.75 * l2), 0, 255).astype(np.uint8)
    cv2.putText(p4, "4. L1 Distant Mist (Teal) + L2 Water (Blue)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 40, 210), 2)

    # Panel 5: L3 mid peaks (green-olive) + L4 near rocks (dark purple)
    p5 = np.full((H, W, 3), 245, dtype=np.uint8)
    l3 = an.layers["L3_mid_peaks"][..., None]
    l4 = an.layers["L4_near_rocks"][..., None]
    p5 = np.clip(p5 * (1.0 - 0.8 * l3) + np.array([60, 130, 60]) * (0.8 * l3), 0, 255).astype(np.uint8)
    p5 = np.clip(p5 * (1.0 - 0.9 * l4) + np.array([110, 35, 95]) * (0.9 * l4), 0, 255).astype(np.uint8)
    cv2.putText(p5, "5. L3 Mid Peaks (Green) + L4 Near Rocks (Purple)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 40, 210), 2)

    # Panel 6: L5 micro-details (pavilion & birds in red on faint target)
    p6 = cv2.cvtColor(np.clip((0.55 + 0.45 * an.clean_gray) * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    p6[an.layers["L5_details"] > 0.25] = (0, 0, 235)
    cv2.putText(p6, "6. L5 Micro Details (Pavilion & Birds in Red)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 40, 210), 2)

    grid = np.vstack([np.hstack([p1, p2, p3]), np.hstack([p4, p5, p6])])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid)
    return out
