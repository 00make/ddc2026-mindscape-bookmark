"""7-DOF Damped Least-Squares IK controller & robotic calligraphy state machine."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import mujoco
import numpy as np

from ink_engine.brush import BrushStroke, resample
from .scene_builder import PALETTE_WELL_ORDER, WorkstationLayout

SAFE_Z_ABOVE_MM = 42.0
DRAW_APPROACH_Z_MM = 9.0


class DLSBrushIK:
    """7-DOF redundancy-resolving DLS IK driving brush ferrule pose."""

    def __init__(self, model: mujoco.MjModel, layout: WorkstationLayout) -> None:
        self.model = model
        self.layout = layout
        self.qpos_idx = np.array(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in layout.arm_joint_names],
            dtype=np.int32,
        )
        self.dof_idx = np.array(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in layout.arm_joint_names],
            dtype=np.int32,
        )
        self.act_idx = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, an) for an in layout.arm_actuator_names],
            dtype=np.int32,
        )
        self.gripper_act_idx: int | None = (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, layout.gripper_actuator_name)
            if layout.gripper_actuator_name
            else None
        )
        self.jnt_range = np.array(
            [model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in layout.arm_joint_names],
            dtype=np.float64,
        )
        self.ferrule_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_ferrule")
        self.tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_tip")
        self.q_home = layout.q_home.copy()

        # Internal kinematic scratch data for smooth reference joint solving
        self._kin_data = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)
        self._gravity_trim = np.zeros(3, dtype=np.float64)

    def reset_to_home(self, data: mujoco.MjData) -> None:
        """Snap arm joints to `q_home`, close gripper, and synchronize internal IK state."""
        data.qpos[self.qpos_idx] = self.q_home
        data.qvel[:] = 0.0
        data.ctrl[self.act_idx] = self.q_home
        if self.gripper_act_idx is not None:
            data.ctrl[self.gripper_act_idx] = self.layout.gripper_closed_ctrl
        mujoco.mj_forward(self.model, data)
        self._kin_data.qpos[:] = data.qpos
        mujoco.mj_forward(self.model, self._kin_data)
        self._gravity_trim[:] = 0.0

    @staticmethod
    def compute_ferrule_target(
        tip_world: np.ndarray,
        tilt: float,
        azimuth_deg: float,
        press: float,
        bristle_len_m: float,
        plunge_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute rigid ferrule `(pos_world, unit_axis_down)` from desired tip & brush posture."""
        t = max(0.0, min(1.0, float(tilt)))
        p = max(0.0, min(1.0, float(press)))

        # Tilt brush slightly away from travel azimuth so the belly flexes cleanly instead of
        # jamming vertically at a 0-deg hinge singularity
        eff_t = max(0.08, t) if p > 0.0 else t
        tilt_rad = eff_t * math.radians(32.0)
        az_rad = math.radians(float(azimuth_deg))
        # Canvas +x_mm -> +y_world, +y_mm -> +x_world
        horiz_x = math.sin(az_rad)   # d_y_mm -> world X
        horiz_y = math.cos(az_rad)   # d_x_mm -> world Y
        axis = np.array([
            -math.sin(tilt_rad) * horiz_x,
            -math.sin(tilt_rad) * horiz_y,
            -math.cos(tilt_rad),
        ], dtype=np.float64)
        axis /= max(1e-9, float(np.linalg.norm(axis)))

        # Physical plunge calibrated for 16 mm bristle: 1.6..5.0 mm gentle elastic flex
        plunge_m = (0.0016 + 0.0034 * p) * plunge_scale if p > 0.0 else 0.0
        eff_len = max(0.008, bristle_len_m - plunge_m)
        ferrule_pos = np.asarray(tip_world, dtype=np.float64) - axis * eff_len
        return ferrule_pos, axis

    def solve_ik_step(
        self,
        data: mujoco.MjData,
        target_pos: np.ndarray,
        target_axis: np.ndarray,
        n_iters: int = 6,
        use_feedback_trim: bool = True,
        phase: str = "DRAW",
    ) -> tuple[np.ndarray, float]:
        """Solve 5-DOF ferrule IK on kinematic scratch state + send PD target to `data.ctrl`."""
        actual_pos = data.site_xpos[self.ferrule_site_id]
        actual_err = target_pos - actual_pos
        if use_feedback_trim:
            self._gravity_trim[:2] = 0.0
            if phase in ("DRAW", "LOWER") and abs(float(actual_err[2])) < 0.008:
                self._gravity_trim[2] = float(
                    np.clip(self._gravity_trim[2] + 0.08 * float(actual_err[2]), -0.004, 0.004)
                )
            else:
                self._gravity_trim[2] *= 0.94
        goal_pos = target_pos + self._gravity_trim

        q_prev = self._kin_data.qpos[self.qpos_idx].copy()
        q = q_prev.copy()
        w_rot = 0.24
        lam = 0.030

        for _ in range(n_iters):
            self._kin_data.qpos[self.qpos_idx] = q
            mujoco.mj_kinematics(self.model, self._kin_data)
            mujoco.mj_comPos(self.model, self._kin_data)

            cur_pos = self._kin_data.site_xpos[self.ferrule_site_id]
            cur_axis = self._kin_data.site_xmat[self.ferrule_site_id].reshape(3, 3)[:, 2]
            e_pos = goal_pos - cur_pos
            e_rot = np.cross(cur_axis, target_axis)
            if float(np.linalg.norm(e_pos)) < 4e-5 and float(np.linalg.norm(e_rot)) < 1e-3:
                break

            mujoco.mj_jacSite(self.model, self._kin_data, self._jacp, self._jacr, self.ferrule_site_id)
            Jp = self._jacp[:, self.dof_idx]
            Jr = self._jacr[:, self.dof_idx]
            J = np.vstack([Jp, w_rot * Jr])
            err = np.concatenate([e_pos, w_rot * e_rot])

            JJt = J @ J.T + (lam ** 2) * np.eye(6)
            J_pinv = J.T @ np.linalg.inv(JJt)
            null_proj = np.eye(7) - J_pinv @ J
            dq_null = null_proj @ (0.14 * (self.q_home - q))
            dq = np.clip(J_pinv @ err + dq_null, -0.10, 0.10)
            q = np.clip(q + dq, self.jnt_range[:, 0], self.jnt_range[:, 1])

        self._kin_data.qpos[self.qpos_idx] = q
        # Gentle velocity lead compensation cancels PD position-servo tracking lag (~25-35 ms)
        dq_lead = np.clip(2.4 * (q - q_prev), -0.06, 0.06) if use_feedback_trim else 0.0
        data.ctrl[self.act_idx] = np.clip(q + dq_lead, self.jnt_range[:, 0], self.jnt_range[:, 1])
        if self.gripper_act_idx is not None:
            data.ctrl[self.gripper_act_idx] = self.layout.gripper_closed_ctrl

        track_err_mm = float(np.linalg.norm(actual_err) * 1000.0)
        return q, track_err_mm


@dataclass(frozen=True)
class WaypointCmd:
    """Single control sample emitted by `PaintingSequencer`."""

    phase: str              # "WASH" | "SPONGE" | "DIP" | "TRAVEL" | "LOWER" | "DRAW" | "LIFT" | "HOME"
    tip_world: np.ndarray
    press: float
    tilt: float
    azimuth_deg: float
    stroke_idx: int         # -1 for non-stroke phases
    paint: str
    tone: str
    water: float
    reach: float
    load: float
    wash_triggered: bool = False
    dip_triggered: bool = False


def _smoothstep(u: float) -> float:
    c = max(0.0, min(1.0, float(u)))
    return c * c * (3.0 - 2.0 * c)


class PaintingSequencer:
    """Expand planned `BrushStroke` list into a smooth 100 Hz robot control timeline."""

    def __init__(
        self,
        strokes: Sequence[BrushStroke],
        layout: WorkstationLayout,
        ctrl_hz: float = 100.0,
        fast_mode: bool = True,
    ) -> None:
        self.strokes = list(strokes)
        self.layout = layout
        self.ctrl_hz = float(ctrl_hz)
        self.fast_mode = bool(fast_mode)
        self.commands: list[WaypointCmd] = self._build_timeline()

    def _interp_move(
        self,
        out: list[WaypointCmd],
        p_start: np.ndarray,
        p_end: np.ndarray,
        duration_s: float,
        phase: str,
        press0: float = 0.0,
        press1: float = 0.0,
        tilt0: float = 0.0,
        tilt1: float = 0.0,
        az_deg: float = 0.0,
        stroke_idx: int = -1,
        paint: str = "sepia",
        tone: str = "dense",
        water: float = 0.0,
        reach: float = 70.0,
        load: float = 1.0,
        wash_flag: bool = False,
        dip_flag: bool = False,
    ) -> None:
        n = max(2, int(round(duration_s * self.ctrl_hz)))
        for k in range(1, n + 1):
            u = _smoothstep(k / n)
            pos = p_start + (p_end - p_start) * u
            out.append(
                WaypointCmd(
                    phase=phase,
                    tip_world=pos,
                    press=press0 + (press1 - press0) * u,
                    tilt=tilt0 + (tilt1 - tilt0) * u,
                    azimuth_deg=az_deg,
                    stroke_idx=stroke_idx,
                    paint=paint,
                    tone=tone,
                    water=water,
                    reach=reach,
                    load=load,
                    wash_triggered=(wash_flag and k == 1),
                    dip_triggered=(dip_flag and k == 1),
                )
            )

    def _build_timeline(self) -> list[WaypointCmd]:
        cmds: list[WaypointCmd] = []
        pf = self.layout.paper_frame
        safe_z_m = pf.center_xyz[2] + SAFE_Z_ABOVE_MM * 0.001

        # Start from actual home brush tip hover (eliminating step jump at t=0)
        cur_pos = pf.mm_to_world(pf.w_mm * 0.5, pf.h_mm * 0.5, z_above_mm=270.0)

        t_move_scale = 0.45 if self.fast_mode else 1.0
        draw_speed_mm_s = 46.0 if self.fast_mode else 26.0

        for s_idx, st in enumerate(self.strokes):
            if len(st.pts) < 2:
                continue

            # 1. Wash & sponge dry on paint change
            if st.wash_before:
                bowl = self.layout.wash_target
                bowl_hi = np.array([bowl[0], bowl[1], safe_z_m + 0.035], dtype=np.float64)
                self._interp_move(cmds, cur_pos, bowl_hi, 0.55 * t_move_scale, "WASH", paint=st.paint, wash_flag=True)
                self._interp_move(cmds, bowl_hi, bowl, 0.35 * t_move_scale, "WASH", paint=st.paint)
                # Circular swirl inside water bowl
                swirl_n = max(12, int(round((0.8 if self.fast_mode else 2.2) * self.ctrl_hz)))
                prev_sw = bowl.copy()
                for k in range(1, swirl_n + 1):
                    ang = 2.0 * math.pi * 1.5 * (k / swirl_n)
                    sw = np.array([bowl[0] + 0.014 * math.cos(ang), bowl[1] + 0.014 * math.sin(ang), bowl[2]], dtype=np.float64)
                    cmds.append(WaypointCmd("WASH", sw, 0.0, 0.0, 0.0, -1, st.paint, st.tone, 0.0, st.reach, st.load))
                    prev_sw = sw
                self._interp_move(cmds, prev_sw, bowl_hi, 0.30 * t_move_scale, "WASH", paint=st.paint)

                spg = self.layout.sponge_target
                spg_hi = np.array([spg[0], spg[1], safe_z_m + 0.025], dtype=np.float64)
                self._interp_move(cmds, bowl_hi, spg_hi, 0.32 * t_move_scale, "SPONGE", paint=st.paint)
                self._interp_move(cmds, spg_hi, spg, 0.25 * t_move_scale, "SPONGE", press1=0.35, paint=st.paint)
                self._interp_move(cmds, spg, spg_hi, 0.25 * t_move_scale, "SPONGE", press0=0.35, paint=st.paint)
                cur_pos = spg_hi

            # 2. Dip pigment in matching palette well
            if st.dip or st.wash_before:
                well = self.layout.wells.get(st.paint, self.layout.wells["sepia"])
                well_hi = np.array([well[0], well[1], safe_z_m + 0.025], dtype=np.float64)
                self._interp_move(cmds, cur_pos, well_hi, 0.42 * t_move_scale, "DIP", paint=st.paint, dip_flag=True)
                self._interp_move(cmds, well_hi, well, 0.26 * t_move_scale, "DIP", press1=0.25, paint=st.paint)
                self._interp_move(cmds, well, well_hi, 0.26 * t_move_scale, "DIP", press0=0.25, paint=st.paint)
                cur_pos = well_hi

            # 3. Travel at safe height to stroke start
            p0 = st.pts[0]
            start_hi = pf.mm_to_world(p0[0], p0[1], z_above_mm=SAFE_Z_ABOVE_MM)
            dist_m = float(np.linalg.norm(start_hi - cur_pos))
            t_trav = max(0.14, (dist_m / 0.35) * t_move_scale)
            self._interp_move(cmds, cur_pos, start_hi, t_trav, "TRAVEL", paint=st.paint, tone=st.tone)

            # 4. Lower smoothly to paper entry
            pts_rs, s_arr = resample(st.pts, step=max(0.4, draw_speed_mm_s / self.ctrl_hz))
            if len(pts_rs) < 2:
                cur_pos = start_hi
                continue
            s_max = float(s_arr[-1]) if s_arr[-1] > 0 else 1.0
            press_rs = np.interp(s_arr, np.linspace(0.0, s_max, len(st.press)), st.press)
            if isinstance(st.tilt, (int, float)):
                tilt_rs = np.full(len(pts_rs), float(st.tilt), dtype=np.float64)
            else:
                tilt_rs = np.interp(s_arr, np.linspace(0.0, s_max, len(st.tilt)), st.tilt)

            diffs = np.gradient(pts_rs, axis=0)
            tan_deg = np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0]))
            if st.azimuth is None:
                az_rs = tan_deg
            elif isinstance(st.azimuth, (int, float)):
                az_rs = np.full(len(pts_rs), float(st.azimuth), dtype=np.float64)
            else:
                az_rs = np.interp(s_arr, np.linspace(0.0, s_max, len(st.azimuth)), st.azimuth)

            entry_world = pf.mm_to_world(float(pts_rs[0, 0]), float(pts_rs[0, 1]), z_above_mm=0.0)
            approach_world = pf.mm_to_world(float(pts_rs[0, 0]), float(pts_rs[0, 1]), z_above_mm=DRAW_APPROACH_Z_MM)
            self._interp_move(cmds, start_hi, approach_world, max(0.08, 0.16 * t_move_scale), "TRAVEL", paint=st.paint, tone=st.tone)
            self._interp_move(
                cmds, approach_world, entry_world, max(0.11, 0.22 * t_move_scale), "LOWER",
                press0=0.0, press1=float(press_rs[0]),
                tilt0=0.0, tilt1=float(tilt_rs[0]),
                az_deg=float(az_rs[0]), stroke_idx=s_idx,
                paint=st.paint, tone=st.tone, water=st.water, reach=st.reach, load=st.load,
            )
            # 2-tick touchdown settle ensures bristle contacts paper cleanly before DRAW begins
            for _ in range(2):
                cmds.append(
                    WaypointCmd(
                        phase="LOWER",
                        tip_world=entry_world,
                        press=float(press_rs[0]),
                        tilt=float(tilt_rs[0]),
                        azimuth_deg=float(az_rs[0]),
                        stroke_idx=s_idx,
                        paint=st.paint,
                        tone=st.tone,
                        water=st.water,
                        reach=st.reach,
                        load=st.load,
                    )
                )

            # 5. Execute stroke along paper
            for i in range(len(pts_rs)):
                wp = pf.mm_to_world(float(pts_rs[i, 0]), float(pts_rs[i, 1]), z_above_mm=0.0)
                cmds.append(
                    WaypointCmd(
                        phase="DRAW",
                        tip_world=wp,
                        press=float(press_rs[i]),
                        tilt=float(tilt_rs[i]),
                        azimuth_deg=float(az_rs[i]),
                        stroke_idx=s_idx,
                        paint=st.paint,
                        tone=st.tone,
                        water=st.water,
                        reach=st.reach,
                        load=st.load,
                    )
                )

            # 6. 1-tick end settle + lift cleanly
            end_world = pf.mm_to_world(float(pts_rs[-1, 0]), float(pts_rs[-1, 1]), z_above_mm=0.0)
            cmds.append(
                WaypointCmd(
                    phase="DRAW",
                    tip_world=end_world,
                    press=float(press_rs[-1]),
                    tilt=float(tilt_rs[-1]),
                    azimuth_deg=float(az_rs[-1]),
                    stroke_idx=s_idx,
                    paint=st.paint,
                    tone=st.tone,
                    water=st.water,
                    reach=st.reach,
                    load=st.load,
                )
            )
            end_hi = pf.mm_to_world(float(pts_rs[-1, 0]), float(pts_rs[-1, 1]), z_above_mm=SAFE_Z_ABOVE_MM)
            self._interp_move(
                cmds, end_world, end_hi, max(0.08, 0.16 * t_move_scale), "LIFT",
                press0=float(press_rs[-1]), press1=0.0,
                tilt0=float(tilt_rs[-1]), tilt1=0.0,
                az_deg=float(az_rs[-1]), stroke_idx=s_idx,
                paint=st.paint, tone=st.tone,
            )
            cur_pos = end_hi

        # Return smoothly above center
        home_hover = pf.mm_to_world(pf.w_mm * 0.5, pf.h_mm * 0.5, z_above_mm=85.0)
        self._interp_move(cmds, cur_pos, home_hover, 0.45, "HOME")
        return cmds
