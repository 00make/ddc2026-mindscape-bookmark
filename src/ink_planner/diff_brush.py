"""RTX 5090 PyTorch differentiable subtractive ink renderer & brush trajectory optimizer."""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ink_engine.brush import BrushSpec, BrushStroke, SHANSHUI_JIANHAO, quad, resample
from ink_engine.palette import TONE_DENSITY
from .etf_greedy import trace_etf_streamline
from .preprocess import TargetAnalysis

_LPIPS_SINGLETON = None


def get_lpips_model(device: torch.device):
    """Lazily load cached SqueezeNet LPIPS perceptual network onto CUDA."""
    global _LPIPS_SINGLETON
    if _LPIPS_SINGLETON is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import lpips

            _LPIPS_SINGLETON = lpips.LPIPS(net="squeeze", verbose=False).to(device).eval()
            for p in _LPIPS_SINGLETON.parameters():
                p.requires_grad_(False)
    return _LPIPS_SINGLETON


@dataclass(frozen=True)
class DiffStageConfig:
    """Hyperparameters for a single differentiable ink optimization stage."""

    name: str
    n_strokes: int
    n_iters: int
    lr: float
    press_bounds: tuple[float, float]
    tilt_bounds: tuple[float, float]
    water_bounds: tuple[float, float]
    alpha_bounds: tuple[float, float]
    allowed_tones: tuple[str, ...]
    layer_id: int
    solid: bool = True
    max_len_px: float = 80.0
    force_horizontal: bool = False
    use_etf_init: bool = True
    asymmetric_void: bool = True
    etf_dir_weight: float = 0.04
    grad_weight: float = 0.35
    lpips_weight: float = 0.0
    over_weight: float = 2.6
    void_weight: float = 10.0
    waterfall_weight: float = 22.0
    side_angle_deg: float = 90.0


def _logit(x: np.ndarray | float) -> np.ndarray:
    c = np.clip(np.asarray(x, dtype=np.float32), 1e-4, 1.0 - 1e-4)
    return np.log(c / (1.0 - c))


def _snap_tone(alpha_val: float, allowed_tones: tuple[str, ...]) -> str:
    best_t = allowed_tones[0]
    best_d = 1e9
    for t in allowed_tones:
        d = abs(TONE_DENSITY[t] - alpha_val)
        if d < best_d:
            best_d = d
            best_t = t
    return best_t


def _init_strokes_for_stage(
    an: TargetAnalysis,
    init_gray: np.ndarray,
    cfg: DiffStageConfig,
    region_mask: np.ndarray | None,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Initialize N quadratic Bezier strokes via ETF streamlines on residual peaks or uniform grid."""
    rng = np.random.default_rng(seed)
    H, W = an.work_h, an.work_w
    need = np.clip(init_gray - an.clean_gray, 0.0, 1.0)
    if region_mask is not None:
        score = need * region_mask
    else:
        score = need.copy()
    if cfg.asymmetric_void:
        score = score * np.clip(1.0 - an.void_mask * 1.4, 0.0, 1.0)

    # Safe margin inside paper
    mx = max(4, int(round(16.0 * (W - 1) / an.w_mm)))
    my = max(4, int(round(14.0 * (H - 1) / an.h_mm)))
    score[:my, :] = 0.0
    score[H - my:, :] = 0.0
    score[:, :mx] = 0.0
    score[:, W - mx:] = 0.0

    # Smooth score and pick top residual seeds with spatial suppression
    score_s = cv2.GaussianBlur(score.astype(np.float32), (0, 0), 3.0)
    sup_r = max(4, int(round(math.sqrt((H * W * 0.45) / max(1, cfg.n_strokes)) * 0.48)))

    pts_norm = np.zeros((cfg.n_strokes, 3, 2), dtype=np.float32)  # P0, P1, P2 in [0, 1]
    press_init = np.zeros((cfg.n_strokes, 3), dtype=np.float32)
    tilt_init = np.zeros((cfg.n_strokes,), dtype=np.float32)
    water_init = np.zeros((cfg.n_strokes,), dtype=np.float32)
    alpha_init = np.zeros((cfg.n_strokes,), dtype=np.float32)

    p_lo, p_hi = cfg.press_bounds
    t_lo, t_hi = cfg.tilt_bounds
    w_lo, w_hi = cfg.water_bounds
    a_lo, a_hi = cfg.alpha_bounds

    # Pick seed coordinates
    seeds: list[tuple[float, float]] = []
    if cfg.use_etf_init:
        work_s = score_s.copy()
        for _ in range(cfg.n_strokes):
            mv = float(work_s.max())
            if mv < 0.015:
                # Fallback random weighted by positive residual
                flat = np.maximum(score.ravel(), 1e-6)
                flat /= flat.sum()
                idx = int(rng.choice(len(flat), p=flat))
                iy, ix = divmod(idx, W)
            else:
                iy, ix = np.unravel_index(int(np.argmax(work_s)), work_s.shape)
                cv2.circle(work_s, (int(ix), int(iy)), sup_r, 0.0, -1)
            seeds.append((float(ix), float(iy)))
    else:
        # Non-ETF grid + jitter initialization (used for C2 control ablation)
        cols = max(2, int(round(math.sqrt(cfg.n_strokes * (W / max(1, H))))))
        rows = max(2, int(math.ceil(cfg.n_strokes / cols)))
        xs = np.linspace(mx + 4, W - mx - 5, cols)
        ys = np.linspace(my + 4, H - my - 5, rows)
        grid = [(float(x + rng.uniform(-6, 6)), float(y + rng.uniform(-5, 5))) for y in ys for x in xs]
        rng.shuffle(grid)
        seeds = grid[: cfg.n_strokes]

    for i, (sx, sy) in enumerate(seeds):
        if cfg.use_etf_init:
            sl = trace_etf_streamline(
                an,
                seed_x=sx,
                seed_y=sy,
                need_map=need,
                region_mask=region_mask,
                step_px=2.2,
                max_len_px=cfg.max_len_px,
                min_need=0.025,
                void_limit=0.30 if cfg.asymmetric_void else 0.99,
                force_horizontal=cfg.force_horizontal,
            )
            if len(sl) >= 3:
                p0 = sl[0]
                p1 = sl[len(sl) // 2]
                p2 = sl[-1]
            else:
                ix = int(round(max(0, min(W - 1, sx))))
                iy = int(round(max(0, min(H - 1, sy))))
                vx = 1.0 if cfg.force_horizontal else float(an.etf_tx[iy, ix])
                vy = 0.0 if cfg.force_horizontal else float(an.etf_ty[iy, ix])
                hl = 0.25 * cfg.max_len_px
                p0 = (sx - vx * hl, sy - vy * hl)
                p1 = (sx, sy)
                p2 = (sx + vx * hl, sy + vy * hl)
        else:
            ang = float(rng.uniform(0.0, math.pi))
            hl = float(rng.uniform(0.18, 0.35) * cfg.max_len_px)
            vx, vy = math.cos(ang), math.sin(ang)
            p0 = (sx - vx * hl, sy - vy * hl)
            p1 = (sx + rng.uniform(-4, 4), sy + rng.uniform(-4, 4))
            p2 = (sx + vx * hl, sy + vy * hl)

        pts_norm[i, 0] = [np.clip(p0[0] / (W - 1), 0.03, 0.97), np.clip(p0[1] / (H - 1), 0.04, 0.96)]
        pts_norm[i, 1] = [np.clip(p1[0] / (W - 1), 0.03, 0.97), np.clip(p1[1] / (H - 1), 0.04, 0.96)]
        pts_norm[i, 2] = [np.clip(p2[0] / (W - 1), 0.03, 0.97), np.clip(p2[1] / (H - 1), 0.04, 0.96)]

        ix = int(round(max(0, min(W - 1, sx))))
        iy = int(round(max(0, min(H - 1, sy))))
        loc_need = float(need[iy, ix])
        p_mid = p_lo + (p_hi - p_lo) * min(0.85, 0.25 + loc_need)
        press_init[i] = [max(p_lo, p_mid * 0.65), p_mid, max(p_lo, p_mid * 0.65)]
        tilt_init[i] = 0.5 * (t_lo + t_hi)
        water_init[i] = 0.5 * (w_lo + w_hi)
        alpha_init[i] = min(a_hi, max(a_lo, loc_need * 1.15))

    return pts_norm, press_init, tilt_init, water_init, alpha_init


def _render_subtractive_batch(
    init_t: torch.Tensor,         # (H, W) float32
    pts_norm: torch.Tensor,       # (N, 3, 2) in [0, 1]
    press: torch.Tensor,          # (N, 3) in [0, 1]
    tilt: torch.Tensor,           # (N,) in [0, 1]
    water: torch.Tensor,          # (N,) in [0, 1]
    alpha: torch.Tensor,          # (N,) in [0, 1]
    grid_x: torch.Tensor,         # (H, W) mm
    grid_y: torch.Tensor,         # (H, W) mm
    w_mm: float,
    h_mm: float,
    spec: BrushSpec,
    side_angle_deg: float = 90.0,
    n_samples: int = 12,
    chunk_size: int = 24,
) -> torch.Tensor:
    """Differentiably render N broadside/center-tip elliptical Bezier ink strokes via Beer-Lambert compositing."""
    device = init_t.device
    N = pts_norm.shape[0]
    u = torch.linspace(0.0, 1.0, n_samples, device=device)  # (K,)
    b0 = (1.0 - u) ** 2
    b1 = 2.0 * (1.0 - u) * u
    b2 = u ** 2

    # Bezier sample positions in mm: (N, K, 2)
    P0 = pts_norm[:, 0:1, :]
    P1 = pts_norm[:, 1:2, :]
    P2 = pts_norm[:, 2:3, :]
    pos = b0[None, :, None] * P0 + b1[None, :, None] * P1 + b2[None, :, None] * P2
    px_mm = pos[:, :, 0] * w_mm
    py_mm = pos[:, :, 1] * h_mm

    # Analytical Bezier tangents rotated by side_angle_deg (e.g., +90 deg for broadside wash sweep!)
    dpos = 2.0 * (1.0 - u)[None, :, None] * (P1 - P0) + 2.0 * u[None, :, None] * (P2 - P1)
    dx_mm = dpos[:, :, 0] * w_mm
    dy_mm = dpos[:, :, 1] * h_mm
    nrm = torch.sqrt(dx_mm * dx_mm + dy_mm * dy_mm + 1e-6)
    ca_t = dx_mm / nrm
    sa_t = dy_mm / nrm
    sr = math.radians(float(side_angle_deg))
    cs, sn = math.cos(sr), math.sin(sr)
    cos_a = ca_t * cs - sa_t * sn
    sin_a = sa_t * cs + ca_t * sn

    # Interpolated pressure along curve: (N, K)
    pr = b0[None, :] * press[:, 0:1] + b1[None, :] * press[:, 1:2] + b2[None, :] * press[:, 2:3]
    bw = spec.tip_mm + spec.belly_mm * pr  # diameter in mm
    t_col = tilt[:, None]
    aspect = 1.0 + (spec.max_tilt_aspect - 1.0) * (t_col.clamp(1e-4, 1.0) ** 1.15) * (0.35 + 0.65 * pr)
    r_maj = 0.5 * bw * torch.sqrt(aspect)  # (N, K)
    r_min = torch.clamp(0.5 * bw / (aspect ** 0.35), min=spec.min_width_mm * 0.5)
    r_geo = torch.sqrt(r_maj * r_min)

    # Physical millimeter wet bleed sigma matching XuanCanvas Gaussian feathering
    wet_bleed_mm = 0.40 + water[:, None] * (1.0 + 7.2 * (torch.relu(water[:, None] - 0.45) ** 1.35))
    sigma_mm = torch.clamp(wet_bleed_mm * 1.25, min=0.75)

    # Multiplicative Beer-Lambert transmittance product (chunked to keep VRAM compact & super fast)
    log_trans = torch.zeros_like(init_t)
    ink_absorb = 0.875  # 1 - mean(PIGMENTS["ink"].rgb)

    for s0 in range(0, N, chunk_size):
        s1 = min(N, s0 + chunk_size)
        cx = px_mm[s0:s1, :, None, None]
        cy = py_mm[s0:s1, :, None, None]
        ca = cos_a[s0:s1, :, None, None]
        sa = sin_a[s0:s1, :, None, None]
        rmaj = r_maj[s0:s1, :, None, None]
        rmin = r_min[s0:s1, :, None, None]
        rg = r_geo[s0:s1, :, None, None]
        sig = sigma_mm[s0:s1, :, None, None]

        rx = grid_x[None, None, :, :] - cx
        ry = grid_y[None, None, :, :] - cy
        lx = rx * ca + ry * sa
        ly = -rx * sa + ry * ca
        # Approximate signed distance outside brush ellipse (mm)
        d = torch.sqrt((lx / rmaj) ** 2 + (ly / rmin) ** 2 + 1e-4)
        out_mm = torch.relu(d - 1.0) * rg
        out_min = out_mm.amin(dim=1)  # (C, H, W)
        stroke_mask = torch.exp(-0.5 * (out_min / sig[:, 0, :, :]) ** 2)

        a_c = alpha[s0:s1, None, None] * ink_absorb
        atten = torch.clamp(1.0 - a_c * stroke_mask, min=0.04, max=1.0)
        log_trans = log_trans + torch.log(atten).sum(dim=0)

    return torch.clamp(init_t * torch.exp(log_trans), 0.03, 1.0)


def _sobel_grad(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = img[None, None, :, :]
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img.device).view(1, 1, 3, 3) * 0.25
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=img.device).view(1, 1, 3, 3) * 0.25
    gx = F.conv2d(x, kx, padding=1)[0, 0]
    gy = F.conv2d(x, ky, padding=1)[0, 0]
    return gx, gy


def optimize_diff_stage(
    an: TargetAnalysis,
    init_gray: np.ndarray,
    cfg: DiffStageConfig,
    region_mask: np.ndarray | None = None,
    spec: BrushSpec = SHANSHUI_JIANHAO,
    opt_width: int = 280,
    seed: int = 1,
) -> tuple[list[BrushStroke], np.ndarray]:
    """Optimize a batch of single-brush Bezier ink strokes on RTX 5090 CUDA."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Downscale optimization canvas cleanly for rapid GPU backprop
    ow = int(opt_width)
    oh = max(32, int(round(ow * (an.h_mm / an.w_mm))))

    tgt_np = cv2.resize(an.clean_gray, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32)
    init_np = cv2.resize(init_gray.astype(np.float32), (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32)
    void_np = cv2.resize(an.void_mask, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32)
    wf_np = cv2.resize(an.waterfall_mask, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32)
    tx_np = cv2.resize(an.etf_tx, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    ty_np = cv2.resize(an.etf_ty, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    if region_mask is not None:
        rm_np = cv2.resize(region_mask.astype(np.float32), (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        rm_np = np.ones((oh, ow), dtype=np.float32)

    pts0, press0, tilt0, water0, alpha0 = _init_strokes_for_stage(an, init_gray, cfg, region_mask, seed=seed)

    # Unconstrained parameters mapped via sigmoid into exact physical bounds
    p_lo, p_hi = cfg.press_bounds
    t_lo, t_hi = cfg.tilt_bounds
    w_lo, w_hi = cfg.water_bounds
    a_lo, a_hi = cfg.alpha_bounds

    pts_raw = torch.tensor(_logit(pts0), device=device, requires_grad=True)
    press_raw = torch.tensor(_logit((press0 - p_lo) / max(1e-4, p_hi - p_lo)), device=device, requires_grad=True)
    tilt_raw = torch.tensor(_logit((tilt0 - t_lo) / max(1e-4, t_hi - t_lo)), device=device, requires_grad=True)
    water_raw = torch.tensor(_logit((water0 - w_lo) / max(1e-4, w_hi - w_lo)), device=device, requires_grad=True)
    alpha_raw = torch.tensor(_logit((alpha0 - a_lo) / max(1e-4, a_hi - a_lo)), device=device, requires_grad=True)

    tgt_t = torch.tensor(tgt_np, device=device)
    init_t = torch.tensor(init_np, device=device)
    void_t = torch.tensor(void_np, device=device)
    wf_t = torch.tensor(wf_np, device=device)
    rm_t = torch.tensor(rm_np, device=device)
    tx_t = torch.tensor(tx_np, device=device)
    ty_t = torch.tensor(ty_np, device=device)

    xs_mm = torch.linspace(0.0, an.w_mm, ow, device=device)
    ys_mm = torch.linspace(0.0, an.h_mm, oh, device=device)
    grid_y, grid_x = torch.meshgrid(ys_mm, xs_mm, indexing="ij")

    # Asymmetric spatial weights: under-darkening inside region vs over-darkening + strong waterfall barrier
    if cfg.asymmetric_void:
        w_under = 0.25 + 0.75 * rm_t
        w_over = (
            cfg.over_weight * (0.75 + 0.25 * (1.0 - rm_t))
            + cfg.void_weight * void_t
            + cfg.waterfall_weight * wf_t
        )
    else:
        w_under = torch.ones_like(rm_t)
        w_over = torch.ones_like(rm_t)

    tgt_gx, tgt_gy = _sobel_grad(tgt_t)
    lpips_fn = get_lpips_model(device) if cfg.lpips_weight > 0.0 else None
    tgt_3ch = tgt_t[None, None, :, :].expand(1, 3, oh, ow) * 2.0 - 1.0 if lpips_fn is not None else None

    opt = torch.optim.Adam([pts_raw, press_raw, tilt_raw, water_raw, alpha_raw], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.n_iters), eta_min=cfg.lr * 0.15)
    margin_x = 16.0 / an.w_mm
    margin_y = 14.0 / an.h_mm

    for it in range(cfg.n_iters):
        opt.zero_grad()
        pts = torch.sigmoid(pts_raw)
        pts_clamped = torch.stack(
            [
                margin_x + pts[:, :, 0] * (1.0 - 2.0 * margin_x),
                margin_y + pts[:, :, 1] * (1.0 - 2.0 * margin_y),
            ],
            dim=-1,
        )
        pr = p_lo + torch.sigmoid(press_raw) * (p_hi - p_lo)
        tl = t_lo + torch.sigmoid(tilt_raw) * (t_hi - t_lo)
        wt = w_lo + torch.sigmoid(water_raw) * (w_hi - w_lo)
        al = a_lo + torch.sigmoid(alpha_raw) * (a_hi - a_lo)

        pred = _render_subtractive_batch(
            init_t, pts_clamped, pr, tl, wt, al, grid_x, grid_y, an.w_mm, an.h_mm, spec, side_angle_deg=cfg.side_angle_deg
        )

        # 1. Subtractive ink reconstruction loss (symmetric or asymmetric void-preserving)
        under = torch.relu(pred - tgt_t)
        over = torch.relu(tgt_t - pred)
        loss = (w_under * under + w_over * over).mean()

        # 2. Structural gradient alignment (keeps mountain ridges & waterfall edges crisp)
        if cfg.grad_weight > 0.0:
            pgx, pgy = _sobel_grad(pred)
            g_loss = ((pgx - tgt_gx).abs() + (pgy - tgt_gy).abs()).mean()
            loss = loss + cfg.grad_weight * g_loss

        # 3. Optional LPIPS perceptual loss (computed every 2 steps for speed)
        if lpips_fn is not None and (it % 2 == 0 or it == cfg.n_iters - 1):
            pred_3ch = pred[None, None, :, :].expand(1, 3, oh, ow) * 2.0 - 1.0
            loss = loss + cfg.lpips_weight * lpips_fn(pred_3ch, tgt_3ch).mean()

        # 4. ETF tangent alignment & physical smoothness regularization
        p0_mm = torch.stack([pts_clamped[:, 0, 0] * an.w_mm, pts_clamped[:, 0, 1] * an.h_mm], dim=-1)
        p1_mm = torch.stack([pts_clamped[:, 1, 0] * an.w_mm, pts_clamped[:, 1, 1] * an.h_mm], dim=-1)
        p2_mm = torch.stack([pts_clamped[:, 2, 0] * an.w_mm, pts_clamped[:, 2, 1] * an.h_mm], dim=-1)
        chord = p2_mm - p0_mm
        chord_len = torch.sqrt((chord * chord).sum(dim=-1) + 1e-4)

        # Prevent wildly huge strokes (>160 mm) or sharp hairpins
        mid_dev = p1_mm - 0.5 * (p0_mm + p2_mm)
        curv_pen = (torch.sqrt((mid_dev * mid_dev).sum(dim=-1) + 1e-4) / (chord_len + 8.0)).mean()
        len_pen = torch.relu(chord_len - 155.0).mean() * 0.004 + torch.relu(5.0 - chord_len).mean() * 0.005
        loss = loss + 0.012 * curv_pen + len_pen

        if cfg.etf_dir_weight > 0.0:
            # Sample ETF vector at stroke midpoint via grid_sample
            mid_g = (pts_clamped[:, 1, :] * 2.0 - 1.0).view(1, cfg.n_strokes, 1, 2)
            etf_field = torch.stack([tx_t, ty_t], dim=0)[None, :, :, :]  # (1, 2, oh, ow)
            etf_s = F.grid_sample(etf_field, mid_g, align_corners=True)[0, :, :, 0].T  # (N, 2)
            dir_u = chord / (chord_len[:, None] + 1e-4)
            align = (dir_u * etf_s).sum(dim=-1).abs()
            loss = loss + cfg.etf_dir_weight * (1.0 - align).mean()

        loss.backward()
        opt.step()
        sched.step()

    # Decode optimized GPU tensors back into physical `BrushStroke` list
    with torch.no_grad():
        pts = torch.sigmoid(pts_raw)
        pts_clamped = torch.stack(
            [
                margin_x + pts[:, :, 0] * (1.0 - 2.0 * margin_x),
                margin_y + pts[:, :, 1] * (1.0 - 2.0 * margin_y),
            ],
            dim=-1,
        )
        pr = (p_lo + torch.sigmoid(press_raw) * (p_hi - p_lo)).cpu().numpy()
        tl = (t_lo + torch.sigmoid(tilt_raw) * (t_hi - t_lo)).cpu().numpy()
        wt = (w_lo + torch.sigmoid(water_raw) * (w_hi - w_lo)).cpu().numpy()
        al = (a_lo + torch.sigmoid(alpha_raw) * (a_hi - a_lo)).cpu().numpy()
        pred_final = _render_subtractive_batch(
            init_t,
            pts_clamped,
            p_lo + torch.sigmoid(press_raw) * (p_hi - p_lo),
            t_lo + torch.sigmoid(tilt_raw) * (t_hi - t_lo),
            w_lo + torch.sigmoid(water_raw) * (w_hi - w_lo),
            a_lo + torch.sigmoid(alpha_raw) * (a_hi - a_lo),
            grid_x,
            grid_y,
            an.w_mm,
            an.h_mm,
            spec,
            side_angle_deg=cfg.side_angle_deg,
        ).cpu().numpy()
        pts_np = pts_clamped.cpu().numpy()

    strokes: list[BrushStroke] = []
    for i in range(cfg.n_strokes):
        if float(al[i]) < max(0.045, a_lo * 1.02):
            continue
        p0 = (float(pts_np[i, 0, 0] * an.w_mm), float(pts_np[i, 0, 1] * an.h_mm))
        p1 = (float(pts_np[i, 1, 0] * an.w_mm), float(pts_np[i, 1, 1] * an.h_mm))
        p2 = (float(pts_np[i, 2, 0] * an.w_mm), float(pts_np[i, 2, 1] * an.h_mm))
        raw_curve = quad(p0, p1, p2, n=18)
        pts_rs, s_arr = resample(raw_curve, step=3.2)
        if len(pts_rs) < 2 or float(s_arr[-1]) < 3.0:
            continue
        s_max = float(s_arr[-1])
        u = s_arr / max(1e-6, s_max)
        p_prof = ((1.0 - u) ** 2) * pr[i, 0] + 2.0 * (1.0 - u) * u * pr[i, 1] + (u ** 2) * pr[i, 2]
        tone = _snap_tone(float(al[i]), cfg.allowed_tones)
        diffs_mm = np.gradient(pts_rs, axis=0)
        az_list = [float(a + cfg.side_angle_deg) for a in np.degrees(np.arctan2(diffs_mm[:, 1], diffs_mm[:, 0]))]
        strokes.append(
            BrushStroke(
                pts=[(float(x), float(y)) for x, y in pts_rs],
                press=[float(np.clip(v, 0.03, 0.98)) for v in p_prof],
                paint="ink",
                tone=tone,
                tilt=float(tl[i]),
                azimuth=az_list if float(tl[i]) > 0.12 else None,
                water=float(wt[i]),
                reach=max(120.0, 180.0 + 200.0 * float(wt[i])),
                layer=cfg.layer_id,
                solid=cfg.solid,
            )
        )

    pred_full = cv2.resize(pred_final, (an.work_w, an.work_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return strokes, pred_full
