"""Physically-based Raw Xuan Paper (`生宣`) capillary percolation, Darcy advection & graded-brush ink simulator.

Implements two-phase porous-media transport on RTX 5090 CUDA (with automatic CPU fallback):
1. Multi-layer raw Xuan paper state:
   - `W`: Free mobile water inside porous Xuan fibers
   - `C`: Suspended mobile carbon particles (advected by Darcy water velocity `v = -K * grad(W)`)
   - `F`: Permanently fixed carbon trapped in fibers (enables dry-over-dry `积墨`)
   - `perm`: High-contrast anisotropic sandalwood/straw capillary network (creates organic irregular `墨晕`)
2. Authentic Chinese ink physics:
   - Single ink drop naturally percolating 3x-5x outward over time (`水在前、墨在后`)
   - Pointed-cone graded brush loading (`笔尖浓墨、笔腹清水` -> `一笔墨分五色`)
   - Wet-on-wet `浓破淡` (rapid carbon blooming inside wet veins) & `水破墨/淡破浓` (Darcy-advected `水线` waterlines!)
   - Dry-on-dry `积墨` + directional split-bristle `干笔飞白` + `焦墨点苔`
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .brush import BrushSpec, BrushStroke, SHANSHUI_JIANHAO, brush_footprint, resample
from .palette import tone_density


@dataclass
class GradedInkStroke:
    """Traditional Chinese ink stroke with separate tip/belly ink & water loading (`一笔墨分五色`)."""

    pts: list[tuple[float, float]]          # polyline in mm
    press: list[float]                      # normalized pressure [0..1]
    tilt: float | list[float] = 0.0         # 0=中锋 upright tip, 1=卧笔 laid-down belly
    azimuth: float | list[float] | None = None  # angle (deg) of brush TIP direction (+major axis)
    tip_ink: float = 0.90                   # carbon load at brush tip [0..1.5]
    belly_ink: float = 0.12                 # carbon load at brush belly/root [0..1.5]
    tip_water: float = 0.45                 # water load at tip [0..1.5]
    belly_water: float = 0.95               # water load at belly [0..1.5]
    speed_mm_s: float = 40.0                # slower -> heavier soak/bloom; faster -> dry `飞白`
    reach_mm: float = 180.0                 # ink depletion arc length (mm)
    settle_steps: int = 40                  # capillary percolation steps simulated right after stroke
    dry_after: bool = False                 # wait until paper dries before next layer (`积墨`/`点景`)
    layer: int = 0
    tag: str = ""

    def to_brush_stroke(self) -> BrushStroke:
        """Convert to canonical `BrushStroke` IR for robot trajectory planner / MuJoCo execution."""
        mean_ink = 0.65 * self.tip_ink + 0.35 * self.belly_ink
        if mean_ink < 0.11:
            tone = "mist"
        elif mean_ink < 0.18:
            tone = "clear"
        elif mean_ink < 0.30:
            tone = "faint"
        elif mean_ink < 0.46:
            tone = "pale"
        elif mean_ink < 0.62:
            tone = "soft"
        elif mean_ink < 0.78:
            tone = "mid"
        elif mean_ink < 0.94:
            tone = "dense"
        else:
            tone = "charred"
        return BrushStroke(
            pts=list(self.pts),
            press=list(self.press),
            paint="ink",
            tone=tone,
            tilt=self.tilt,
            azimuth=self.azimuth,
            water=max(0.0, min(1.4, 0.5 * (self.tip_water + self.belly_water))),
            reach=max(40.0, float(self.reach_mm)),
            load=min(1.0, max(0.15, float(self.tip_ink))),
            layer=self.layer,
            solid=(self.layer <= 40),
            tag=self.tag,
        )


def _make_xuan_paper_fields(H: int, W: int, seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate procedural raw Xuan paper porous capillary network, paper tooth & subtle fiber grain."""
    rng = np.random.default_rng(seed)

    def fbm(scales: list[tuple[int, float]]) -> np.ndarray:
        acc = np.zeros((H, W), dtype=np.float32)
        for freq, wt in scales:
            fh = max(4, int(round(freq * H / max(1, W))))
            fw = max(4, int(freq))
            noise = rng.random((fh, fw), dtype=np.float32)
            up = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)
            acc += wt * up
        acc -= float(acc.min())
        acc /= (float(acc.max()) + 1e-6)
        return acc

    # High-contrast multi-scale fiber permeability + sparse capillary veins -> ragged organic `生宣` halos!
    macro = fbm([(10, 0.28), (24, 0.28), (58, 0.24), (130, 0.20)])
    fine = rng.random((H, W), dtype=np.float32)
    fibers = np.zeros((H, W), dtype=np.float32)
    for ang, klen in ((14.0, 17), (72.0, 15), (134.0, 17)):
        k = np.zeros((klen, klen), dtype=np.float32)
        c = klen // 2
        dx, dy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        cv2.line(k, (int(round(c - dx * c)), int(round(c - dy * c))), (int(round(c + dx * c)), int(round(c + dy * c))), 1.0, 1)
        k /= max(1e-6, float(k.sum()))
        fibers += cv2.filter2D(fine, -1, k, borderType=cv2.BORDER_REFLECT) / 3.0
    fibers = (fibers - float(fibers.min())) / (float(fibers.max()) - float(fibers.min()) + 1e-6)

    # Strong non-linear permeability contrast produces realistic dendritic capillary percolation (not smooth airbrush)
    raw_p = 0.52 * macro + 0.48 * fibers
    perm = np.clip(0.05 + 0.95 * (raw_p ** 1.85), 0.05, 1.0).astype(np.float32)
    tooth = np.clip(0.58 * fibers + 0.32 * macro + 0.10 * fine, 0.0, 1.0).astype(np.float32)
    grain = (tooth - 0.5).astype(np.float32)
    return perm, tooth, grain


class XuanFluidCanvas:
    """Real-time GPU-accelerated Raw Xuan Paper (`生宣`) Darcy advection & capillary percolation simulator."""

    def __init__(
        self,
        w_mm: float = 690.0,
        h_mm: float = 340.0,
        px_per_mm: float = 1.6,
        spec: BrushSpec = SHANSHUI_JIANHAO,
        seed: int = 1,
        paper_rgb: tuple[float, float, float] = (0.960, 0.942, 0.900),
        device: str | None = None,
    ) -> None:
        self.w_mm = float(w_mm)
        self.h_mm = float(h_mm)
        self.px_per_mm = float(px_per_mm)
        self.W = max(32, int(round(self.w_mm * self.px_per_mm)))
        self.H = max(32, int(round(self.h_mm * self.px_per_mm)))
        self.spec = spec
        self.seed = int(seed)
        self.paper_rgb = paper_rgb

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        perm_np, tooth_np, grain_np = _make_xuan_paper_fields(self.H, self.W, seed=seed)
        self.perm = torch.tensor(perm_np, device=self.device, dtype=torch.float32)
        self.tooth = torch.tensor(tooth_np, device=self.device, dtype=torch.float32)
        self.grain = torch.tensor(grain_np, device=self.device, dtype=torch.float32)

        # Precompute 8-neighbor permeability edges on GPU for vectorized Darcy percolation
        self._nbr_weights = torch.tensor(
            [0.7071, 1.0, 0.7071, 1.0, 1.0, 0.7071, 1.0, 0.7071],
            device=self.device,
            dtype=torch.float32,
        ).view(8, 1, 1)
        self._nbr_offsets: tuple[tuple[int, int], ...] = (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        )
        Kp = F.pad(self.perm[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        Kn_all = torch.stack(
            [Kp[1 + dy: 1 + dy + self.H, 1 + dx: 1 + dx + self.W] for dy, dx in self._nbr_offsets],
            dim=0,
        )
        self._K_edge = 0.5 * (self.perm[None] + Kn_all) * self._nbr_weights  # (8, H, W)
        # Strong invasion-percolation pore pinning contrast -> ragged natural Xuan paper blooms
        self._pin_self_base = (0.15 + 2.6 * ((1.0 - self.perm) ** 1.8))[None]
        self._pin_n_base = 0.15 + 2.6 * ((1.0 - Kn_all) ** 1.8)
        # Non-periodic 1D bristle-bundle density profile for organic dry-brush `飞白`
        br_rng = np.random.default_rng(seed + 997)
        br_prof = br_rng.random(256, dtype=np.float32)
        br_prof = cv2.GaussianBlur(br_prof.reshape(1, -1), (1, 5), 0.9).ravel()
        br_prof = (br_prof - br_prof.min()) / (br_prof.max() - br_prof.min() + 1e-6)
        self._bristle_1d = torch.tensor(br_prof, device=self.device, dtype=torch.float32)

        # Dynamic physical fluid & carbon fields (H, W)
        self.water = torch.zeros((self.H, self.W), device=self.device, dtype=torch.float32)
        self.mob_ink = torch.zeros((self.H, self.W), device=self.device, dtype=torch.float32)
        self.fix_ink = torch.zeros((self.H, self.W), device=self.device, dtype=torch.float32)
        self.sim_time_s: float = 0.0
        self.strokes: list[GradedInkStroke] = []

    def reset(self) -> None:
        self.water.zero_()
        self.mob_ink.zero_()
        self.fix_ink.zero_()
        self.sim_time_s = 0.0
        self.strokes.clear()

    def clone_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        return (self.water.clone(), self.mob_ink.clone(), self.fix_ink.clone(), self.sim_time_s)

    def restore_state(self, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]) -> None:
        w, c, f, t = state
        self.water.copy_(w)
        self.mob_ink.copy_(c)
        self.fix_ink.copy_(f)
        self.sim_time_s = t

    @torch.no_grad()
    def step_diffusion(
        self,
        n_steps: int = 35,
        dt: float = 0.08,
        evap_rate: float = 0.0045,
        pin_thresh: float = 0.032,
        fix_rate: float = 0.034,
        ink_mobility: float = 0.78,
    ) -> None:
        """Advance raw Xuan paper two-phase Darcy percolation, upwind carbon advection & waterline settling."""
        if n_steps <= 0 or float(self.water.max().item()) < 1e-4:
            return

        W = self.water
        C = self.mob_ink
        F_ink = self.fix_ink
        K_edge = self._K_edge
        tooth = self.tooth
        H, Wid = self.H, self.W

        # Explicit stability bound: sum(weights)=6.83 -> keep rate_w <= 0.135
        rate_w = 0.132
        evap_step = evap_rate * dt
        pin_self = pin_thresh * self._pin_self_base
        pin_n = pin_thresh * self._pin_n_base

        for _ in range(int(n_steps)):
            Wp = F.pad(W[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            Cp = F.pad(C[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]

            Wn = torch.stack([Wp[1 + dy: 1 + dy + H, 1 + dx: 1 + dx + Wid] for dy, dx in self._nbr_offsets], dim=0)
            Cn = torch.stack([Cp[1 + dy: 1 + dy + H, 1 + dx: 1 + dx + Wid] for dy, dx in self._nbr_offsets], dim=0)

            W_c = W[None]
            conc = C[None] / (W_c + 1e-3)
            cn = Cn / (Wn + 1e-3)

            dry_self = (W_c < 0.015).float()
            dry_n = (Wn < 0.015).float()

            # 1. Capillary water flux (Darcy gradient + active dry-fiber capillary suction on raw Xuan paper)
            # Raw Xuan paper fibers pull water across wet-dry front once pressure exceeds local fiber pinning
            active_out = (W_c > pin_n * 1.15).float() * dry_n * 0.042 * self._K_edge
            active_in = (Wn > pin_self * 1.15).float() * dry_self * 0.042 * self._K_edge
            flux_out = (rate_w * K_edge * torch.relu(W_c - Wn - dry_n * pin_n) + active_out) * torch.clamp(W_c / 0.08, 0.0, 1.0)
            flux_in = (rate_w * K_edge * torch.relu(Wn - W_c - dry_self * pin_self) + active_in) * torch.clamp(Wn / 0.08, 0.0, 1.0)
            dW = (flux_in - flux_out).sum(dim=0)

            # 2. Carbon advection:
            #    (a) Water wicks faster than heavy carbon -> dark core + smoky pale halo ("水在前、墨在后")
            #    (b) Clear water surging into a dark wet pool sweeps carbon outward (pressure-wave displacement!)
            #        forming luminous Chinese `水线` waterlines where the front decelerates!
            visc_inv = 1.0 / (1.0 + 0.85 * conc.clamp(0.0, 3.0))
            vn = 1.0 / (1.0 + 0.85 * cn.clamp(0.0, 3.0))

            c_out = flux_out * conc * ink_mobility * visc_inv
            c_in = flux_in * cn * ink_mobility * vn

            # Upwind Darcy velocity push: when net inflow from clean water pushes against an already-inked cell,
            # displace a fraction of local mobile carbon downstream along -grad(W)
            gx = 0.5 * (Wp[1:1 + H, 2:2 + Wid] - Wp[1:1 + H, 0:Wid])
            gy = 0.5 * (Wp[2:2 + H, 1:1 + Wid] - Wp[0:H, 1:1 + Wid])
            # Velocity v = -K * grad(W) (pixels/step)
            vx = torch.clamp(-0.55 * self.perm * gx, -0.45, 0.45)
            vy = torch.clamp(-0.55 * self.perm * gy, -0.45, 0.45)

            # First-order conservative upwind advection of mobile carbon C by (vx, vy)
            vp_x = torch.relu(vx)
            vm_x = torch.relu(-vx)
            vp_y = torch.relu(vy)
            vm_y = torch.relu(-vy)
            C_l = Cp[1:1 + H, 0:Wid]
            C_r = Cp[1:1 + H, 2:2 + Wid]
            C_u = Cp[0:H, 1:1 + Wid]
            C_d = Cp[2:2 + H, 1:1 + Wid]
            vx_l = F.pad(vp_x[:, :-1], (1, 0), value=0.0)
            vx_r = F.pad(vm_x[:, 1:], (0, 1), value=0.0)
            vy_u = F.pad(vp_y[:-1, :], (0, 0, 1, 0), value=0.0)
            vy_d = F.pad(vm_y[1:, :], (0, 0, 0, 1), value=0.0)
            adv_c = (C_l * vx_l + C_r * vx_r + C_u * vy_u + C_d * vy_d) - C * (vp_x + vm_x + vp_y + vm_y)

            # Connected wet-pool Fickian carbon blooming (`浓破淡` inside shared wet water!)
            w_min = torch.minimum(W_c, Wn)
            both_wet = torch.clamp(w_min / 0.10, 0.0, 1.0)
            fick_c = 0.075 * K_edge * both_wet * (cn - conc) * torch.clamp(w_min, 0.0, 0.65)

            dC = (c_in - c_out + fick_c).sum(dim=0) + 0.45 * adv_c

            W_new = torch.clamp(W + dW, 0.0, 2.8)
            C_new = torch.clamp(C + dC, 0.0, 4.5)

            # 3. Carbon settling into fibers: minimal while drenched (so ink keeps blooming!), fast as water thins
            wet_ret = torch.clamp(W_new / 0.35, 0.0, 1.0)
            # Slightly stronger fixation right at decelerating wet rim -> authentic subtle ink halo edge
            rim = torch.clamp((0.28 - W_new) / 0.24, 0.0, 1.0) * (W_new > 0.015).float()
            dep_frac = torch.clamp(fix_rate * dt * (1.25 - 0.92 * wet_ret + 0.85 * rim) * (0.65 + 0.70 * tooth), 0.0, 0.45)
            deposited = C_new * dep_frac
            F_ink = F_ink + deposited
            C_new = C_new - deposited

            # 4. Evaporation & permanent dry locking
            W_after = torch.relu(W_new - evap_step)
            dried = (W_after <= 1e-4).float()
            F_ink = F_ink + C_new * dried
            C_new = C_new * (1.0 - dried)

            W, C = W_after, C_new
            self.sim_time_s += dt

        self.water = W
        self.mob_ink = C
        self.fix_ink = F_ink

    @torch.no_grad()
    def dry_all(self, settle_steps: int = 24) -> None:
        """Let remaining free water finish capillary settling, then lock all carbon permanently into fibers."""
        if settle_steps > 0 and float(self.water.max().item()) > 1e-3:
            self.step_diffusion(n_steps=settle_steps, dt=0.08, evap_rate=0.028)
        self.fix_ink = self.fix_ink + self.mob_ink
        self.mob_ink.zero_()
        self.water.zero_()

    @torch.no_grad()
    def drop_ink(
        self,
        x_mm: float,
        y_mm: float,
        radius_mm: float = 4.0,
        ink_conc: float = 0.90,
        water_amt: float = 1.40,
        settle_steps: int = 55,
    ) -> None:
        """Drop a physical droplet of ink or clear water onto raw Xuan paper and simulate capillary percolation."""
        cx = x_mm * self.px_per_mm
        cy = y_mm * self.px_per_mm
        r_px = max(1.4, radius_mm * self.px_per_mm)
        pad = int(math.ceil(r_px * 2.0)) + 2
        x0, x1 = max(0, int(cx) - pad), min(self.W, int(cx) + pad + 1)
        y0, y1 = max(0, int(cy) - pad), min(self.H, int(cy) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return

        yy, xx = torch.meshgrid(
            torch.arange(y0, y1, device=self.device, dtype=torch.float32),
            torch.arange(x0, x1, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        dist = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        prof = torch.exp(-0.5 * (dist / max(0.8, r_px * 0.62)) ** 2) * (dist <= r_px * 1.65).float()

        w_add = prof * float(water_amt)
        c_add = prof * float(ink_conc) * (0.40 + 0.60 * float(water_amt))
        self.water[y0:y1, x0:x1] = torch.clamp(self.water[y0:y1, x0:x1] + w_add, 0.0, 2.8)
        self.mob_ink[y0:y1, x0:x1] = torch.clamp(self.mob_ink[y0:y1, x0:x1] + c_add, 0.0, 4.5)

        if settle_steps > 0:
            self.step_diffusion(n_steps=settle_steps)

    @torch.no_grad()
    def paint_graded_stroke(self, st: GradedInkStroke) -> None:
        """Deposit a pointed-cone graded Chinese brush stroke (`笔尖浓墨、笔腹清水`) + capillary percolation."""
        self.strokes.append(st)
        if len(st.pts) == 0:
            return

        step_mm = max(0.6, min(2.0, 1.2 / max(0.5, self.px_per_mm)))
        pts_rs, s_arr = resample(st.pts, step=step_mm)
        if len(pts_rs) == 0:
            return

        s_max = float(s_arr[-1]) if len(s_arr) > 0 and s_arr[-1] > 0 else 1.0
        press = np.interp(s_arr, np.linspace(0.0, s_max, len(st.press)), st.press) if len(st.press) > 1 else np.full(len(pts_rs), float(st.press[0]))
        if isinstance(st.tilt, (int, float)):
            tilts = np.full(len(pts_rs), float(st.tilt), dtype=np.float64)
        else:
            tilts = np.interp(s_arr, np.linspace(0.0, s_max, len(st.tilt)), st.tilt)

        if len(pts_rs) >= 2:
            diffs = np.gradient(pts_rs, axis=0)
            tan_deg = np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0]))
        else:
            tan_deg = np.zeros(1, dtype=np.float64)

        if st.azimuth is None:
            az_deg = tan_deg
        elif isinstance(st.azimuth, (int, float)):
            az_deg = np.full(len(pts_rs), float(st.azimuth), dtype=np.float64)
        else:
            az_deg = np.interp(s_arr, np.linspace(0.0, s_max, len(st.azimuth)), st.azimuth)

        footprints = [brush_footprint(float(p), float(t), self.spec) for p, t in zip(press, tilts)]
        max_r_mm = max((maj * 0.5 for maj, _ in footprints), default=1.5)
        px = self.px_per_mm
        pad_px = int(math.ceil((max_r_mm + 2.5) * px)) + 3
        x0 = max(0, int(math.floor(float(pts_rs[:, 0].min()) * px)) - pad_px)
        x1 = min(self.W, int(math.ceil(float(pts_rs[:, 0].max()) * px)) + pad_px)
        y0 = max(0, int(math.floor(float(pts_rs[:, 1].min()) * px)) - pad_px)
        y1 = min(self.H, int(math.ceil(float(pts_rs[:, 1].max()) * px)) + pad_px)
        if x1 <= x0 or y1 <= y0:
            return

        h_roi, w_roi = y1 - y0, x1 - x0
        yy, xx = torch.meshgrid(
            torch.arange(y0, y1, device=self.device, dtype=torch.float32) / px,
            torch.arange(x0, x1, device=self.device, dtype=torch.float32) / px,
            indexing="ij",
        )

        speed_factor = float(np.clip(38.0 / max(8.0, st.speed_mm_s), 0.35, 2.2))

        pts_t = torch.tensor(pts_rs, device=self.device, dtype=torch.float32)
        s_t = torch.tensor(s_arr, device=self.device, dtype=torch.float32)
        pr_t = torch.tensor(press, device=self.device, dtype=torch.float32)
        tl_t = torch.tensor(tilts, device=self.device, dtype=torch.float32)
        az_rad = torch.tensor(np.radians(az_deg), device=self.device, dtype=torch.float32)

        bw = self.spec.tip_mm + self.spec.belly_mm * pr_t
        aspect = 1.0 + (self.spec.max_tilt_aspect - 1.0) * (tl_t.clamp(1e-4, 1.0) ** 1.15) * (0.35 + 0.65 * pr_t)
        rmaj = 0.5 * bw * torch.sqrt(aspect)
        rmin = torch.clamp(0.5 * bw / (aspect ** 0.35), min=self.spec.min_width_mm * 0.5)
        depl = torch.clamp(1.0 - s_t / max(20.0, float(st.reach_mm)), 0.14, 1.0)

        w_dep = torch.zeros((h_roi, w_roi), device=self.device, dtype=torch.float32)
        c_dep = torch.zeros((h_roi, w_roi), device=self.device, dtype=torch.float32)
        dry_dep = torch.zeros((h_roi, w_roi), device=self.device, dtype=torch.float32)

        tooth_roi = self.tooth[y0:y1, x0:x1]
        chunk = 32
        N = len(pts_rs)
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            cx = pts_t[i0:i1, 0, None, None]
            cy = pts_t[i0:i1, 1, None, None]
            ca = torch.cos(az_rad[i0:i1])[:, None, None]
            sa = torch.sin(az_rad[i0:i1])[:, None, None]
            rj = rmaj[i0:i1, None, None]
            rn = rmin[i0:i1, None, None]
            tl = tl_t[i0:i1, None, None]
            dp = depl[i0:i1, None, None]

            rx = xx[None] - cx
            ry = yy[None] - cy
            # lx along brush major axis (+rj = pointed tip `笔尖`, -rj = round belly `笔腹`)
            lx = rx * ca + ry * sa
            ly = -rx * sa + ry * ca

            # UNCLAMPED coordinates for exact teardrop/pointed-brush cone footprint!
            u_raw = lx / (rj + 1e-4)
            # Teardrop taper: narrows cleanly toward the tip (+1) when tilted
            taper_w = torch.clamp(1.0 - 0.52 * tl * torch.relu(u_raw), 0.28, 1.15)
            v_raw = ly / (rn * taper_w + 1e-4)
            d = torch.sqrt(u_raw * u_raw + v_raw * v_raw + 1e-5)

            inside = torch.sigmoid(9.0 * (1.0 - d)) * (d < 1.25).float()

            # Cross-section tip-to-belly gradient (clamped ONLY for color/water interpolation, never geometry!)
            u_clamped = torch.clamp(u_raw, -1.0, 1.0)
            tip_frac = 0.5 * (1.0 + u_clamped)
            tip_blend = tip_frac * tl + (1.0 - tl)

            loc_water = (st.belly_water + (st.tip_water - st.belly_water) * tip_blend) * dp * speed_factor
            loc_ink = (st.belly_ink + (st.tip_ink - st.belly_ink) * (tip_blend ** 1.45)) * dp

            # Authentic non-periodic bristle-bundle split `飞白` streaks on fast/tilted dry strokes
            # (slow upright `中锋` fine-tip details like pavilion & birds remain crisp solid black!)
            speed_dry = float(np.clip((st.speed_mm_s - 38.0) / 36.0, 0.0, 1.0))
            dryness = torch.clamp((0.34 - loc_water) / 0.34, 0.0, 1.0) * (0.12 + 0.88 * tl) * (0.25 + 0.75 * speed_dry)
            b_idx = torch.clamp(((u_clamped + 1.0) * 127.0).long(), 0, 255)
            bristle_clump = self._bristle_1d[b_idx]
            dry_tex = 0.52 * bristle_clump + 0.48 * tooth_roi[None]
            tooth_gate = torch.clamp((dry_tex - (0.14 + 0.60 * dryness)) * 4.5, 0.0, 1.0)
            contact = inside * (1.0 - dryness + dryness * tooth_gate)

            wet_part = torch.clamp(loc_water / 0.30, 0.0, 1.0)
            w_sample = contact * loc_water * 1.05
            c_mob_sample = contact * loc_ink * wet_part * (0.45 + 0.55 * torch.clamp(loc_water, 0.0, 1.5))
            c_dry_sample = contact * loc_ink * (1.0 - wet_part) * 1.05

            w_dep = torch.maximum(w_dep, w_sample.amax(dim=0))
            c_dep = torch.maximum(c_dep, c_mob_sample.amax(dim=0))
            dry_dep = torch.maximum(dry_dep, c_dry_sample.amax(dim=0))

        self.water[y0:y1, x0:x1] = torch.clamp(self.water[y0:y1, x0:x1] + w_dep, 0.0, 2.8)
        self.mob_ink[y0:y1, x0:x1] = torch.clamp(self.mob_ink[y0:y1, x0:x1] + c_dep, 0.0, 4.5)
        self.fix_ink[y0:y1, x0:x1] = torch.clamp(self.fix_ink[y0:y1, x0:x1] + dry_dep, 0.0, 4.5)

        if st.settle_steps > 0:
            self.step_diffusion(n_steps=st.settle_steps)
        if st.dry_after:
            self.dry_all(settle_steps=18)

    def paint_stroke(self, st: BrushStroke, settle_steps: int | None = None) -> None:
        """Compatibility bridge: execute a standard `BrushStroke` through raw Xuan fluid physics."""
        d = tone_density(st.tone)
        w_val = float(st.water)
        is_side = st.max_tilt() > 0.25
        g = GradedInkStroke(
            pts=st.pts,
            press=st.press,
            tilt=st.tilt,
            azimuth=st.azimuth,
            tip_ink=d * 1.08,
            belly_ink=d * (0.35 if (is_side and w_val > 0.35) else 0.85),
            tip_water=w_val * 0.90,
            belly_water=w_val * 1.30,
            speed_mm_s=34.0 if w_val > 0.4 else 52.0,
            reach_mm=st.reach,
            settle_steps=(int(round(12 + 48 * w_val)) if settle_steps is None else settle_steps),
            dry_after=False,
            layer=st.layer,
            tag=st.tag,
        )
        self.paint_graded_stroke(g)

    @torch.no_grad()
    def render_rgb_u8(self) -> np.ndarray:
        """Render current physical paper + fixed & mobile carbon density to uint8 RGB."""
        total_carbon = self.fix_ink + 0.88 * self.mob_ink
        trans = 0.055 + 0.945 * torch.exp(-2.25 * total_carbon)
        paper = torch.tensor(self.paper_rgb, device=self.device, dtype=torch.float32).view(1, 1, 3)
        paper_tex = paper * (1.0 + 0.028 * self.grain[..., None])
        wet_darken = 1.0 - 0.025 * torch.clamp(self.water / 0.5, 0.0, 1.0)[..., None]
        rgb = torch.clamp(paper_tex * trans[..., None] * wet_darken, 0.0, 1.0)
        return (rgb.cpu().numpy() * 255.0).round().astype(np.uint8)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        rgb = self.render_rgb_u8()
        cv2.imwrite(str(out), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return out
