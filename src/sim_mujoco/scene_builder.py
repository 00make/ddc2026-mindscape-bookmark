"""MuJoCo 4.1.0 scene builder: 7-DOF arm + 8-DOF flexible brush + dynamic Xuan-paper workstation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np

from composition.canvas_spec import CanvasSpec
from ink_engine.palette import PIGMENTS
from .robot_assets import build_parametric_arm_xml, ensure_xarm7

# 12 pigment wells on the right-side 2x6 ceramic palette (matching ink_engine.palette keys)
PALETTE_WELL_ORDER: tuple[str, ...] = (
    "lemon", "gamboge", "scarlet", "cinnabar", "ochre", "sky",
    "malachite", "azurite", "violet", "bronze", "indigo", "sepia",
)

# Paper thickness & board geometry (desk surface is z=0.0)
BOARD_THICKNESS_M = 0.005
PAPER_THICKNESS_M = 0.002
PAPER_SURFACE_Z = BOARD_THICKNESS_M + PAPER_THICKNESS_M  # 0.007 m

BRISTLE_SEGMENTS = 4
BRISTLE_SEG_LEN_M = 0.0040
BRISTLE_TOTAL_LEN_M = BRISTLE_SEGMENTS * BRISTLE_SEG_LEN_M  # 16 mm (Da Vinci #4 Round)


@dataclass(frozen=True)
class PaperFrame:
    """Coordinate mapping between 2D painting mm `(x_mm, y_mm)` and 3D MuJoCo world meters."""

    w_mm: float
    h_mm: float
    center_xyz: tuple[float, float, float]

    def mm_to_world(self, x_mm: float, y_mm: float, z_above_mm: float = 0.0) -> np.ndarray:
        """Map canvas `(x_mm, y_mm)` + height above paper (mm) to 3D world meters.

        Canvas `+x_mm` (left->right) maps to `+y_world`;
        Canvas `+y_mm` (top->bottom) maps to `+x_world`.
        """
        cx, cy, cz = self.center_xyz
        wx = cx + (float(y_mm) - self.h_mm * 0.5) * 0.001
        wy = cy + (float(x_mm) - self.w_mm * 0.5) * 0.001
        wz = cz + float(z_above_mm) * 0.001
        return np.array([wx, wy, wz], dtype=np.float64)

    def world_to_mm(self, pos_xyz: np.ndarray | tuple[float, float, float]) -> tuple[float, float, float]:
        """Map 3D world meters `(x, y, z)` back to `(x_mm, y_mm, z_above_paper_mm)`."""
        cx, cy, cz = self.center_xyz
        x_mm = self.w_mm * 0.5 + (float(pos_xyz[1]) - cy) * 1000.0
        y_mm = self.h_mm * 0.5 + (float(pos_xyz[0]) - cx) * 1000.0
        z_above_mm = (float(pos_xyz[2]) - cz) * 1000.0
        return (x_mm, y_mm, z_above_mm)


@dataclass
class WorkstationLayout:
    """Compiled workstation geometry, joint/actuator names, and ink/wash coordinates."""

    spec: CanvasSpec
    robot_kind: str
    paper_frame: PaperFrame
    wells: dict[str, np.ndarray]
    wash_target: np.ndarray
    sponge_target: np.ndarray
    arm_joint_names: list[str]
    arm_actuator_names: list[str]
    gripper_actuator_name: str | None
    gripper_closed_ctrl: float
    bristle_length_m: float
    paper_tex_name: str
    paper_geom_name: str
    tex_size: tuple[int, int]   # (width_px, height_px)
    q_home: np.ndarray


def canvas_rgb_to_mj_tex(rgb_u8: np.ndarray, tex_w: int, tex_h: int) -> np.ndarray:
    """Resize canvas RGB `(H, W, 3)` uint8 to exact `paper_tex` buffer shape `(tex_h, tex_w, 3)`."""
    if rgb_u8.shape[0] != tex_h or rgb_u8.shape[1] != tex_w:
        interp = cv2.INTER_AREA if (rgb_u8.shape[1] > tex_w) else cv2.INTER_LINEAR
        resized = cv2.resize(rgb_u8, (tex_w, tex_h), interpolation=interp)
    else:
        resized = rgb_u8
    return np.ascontiguousarray(resized, dtype=np.uint8)


def _find_arm_mount_body(spec: mujoco.MjSpec) -> mujoco.MjsBody:
    """Locate the distal tool/gripper body on which to mount the paintbrush."""
    for candidate in ("xarm_gripper_base_link", "hand", "panda_hand", "link7", "link_7"):
        try:
            b = spec.body(candidate)
            if b is not None:
                return b
        except Exception:
            pass
    # Fallback: walk deepest linear body chain
    cur = spec.worldbody.first_body()
    while cur is not None:
        nxt = cur.first_body()
        if nxt is None:
            return cur
        cur = nxt
    raise RuntimeError("Could not locate wrist/gripper body in robot MJCF")


def _detect_arm_joints_and_actuators(spec: mujoco.MjSpec) -> tuple[list[str], list[str], str | None, float]:
    """Identify the 7 arm joints, their actuators, and optional gripper actuator."""
    arm_joints: list[str] = []
    for jnt in spec.joints:
        jname = jnt.name
        if not jname:
            continue
        if any(k in jname.lower() for k in ("finger", "knuckle", "driver", "bristle", "brush")):
            continue
        arm_joints.append(jname)
    if len(arm_joints) < 7:
        raise RuntimeError(f"Expected >= 7 arm joints in robot MJCF, found {arm_joints}")
    arm_joints = arm_joints[:7]

    act_by_joint: dict[str, str] = {}
    gripper_act: str | None = None
    for act in spec.actuators:
        aname = act.name or ""
        tname = act.target or ""
        if "gripper" in aname.lower() or "split" in tname.lower():
            gripper_act = aname
        elif tname in arm_joints:
            act_by_joint[tname] = aname

    arm_acts: list[str] = []
    for idx, jn in enumerate(arm_joints):
        if jn in act_by_joint:
            arm_acts.append(act_by_joint[jn])
        else:
            # Add a clean position actuator if external XML omitted one
            aname = f"arm_pos_{idx + 1}"
            a = spec.add_actuator(name=aname, target=jn)
            a.trntype = mujoco.mjtTrn.mjTRN_JOINT
            a.gainprm[0] = 800.0
            a.biasprm[1] = -800.0
            a.biasprm[2] = -80.0
            arm_acts.append(aname)

    gripper_closed = 200.0 if gripper_act else 0.0
    return arm_joints, arm_acts, gripper_act, gripper_closed


def _attach_flexible_brush(mount_body: mujoco.MjsBody, mount_z_offset: float = 0.0) -> None:
    """Attach bamboo handle + brass ferrule + 4-segment 8-DOF flexible bristle chain."""
    brush_root = mount_body.add_body(name="brush_root", pos=[0.0, 0.0, mount_z_offset])

    # Handle (held between gripper pads around z = 0.13..0.15 m in gripper frame)
    brush_root.add_geom(
        name="brush_handle",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.085, 0.0, 0.0, 0.208],
        size=[0.0040, 0.0, 0.0],
        rgba=[0.18, 0.42, 0.24, 1.0],
        mass=0.018,
        contype=0,
        conaffinity=0,
    )
    # Brass ferrule collar
    brush_root.add_geom(
        name="brush_ferrule_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        fromto=[0.0, 0.0, 0.208, 0.0, 0.0, 0.226],
        size=[0.0044, 0.0, 0.0],
        rgba=[0.72, 0.62, 0.34, 1.0],
        mass=0.008,
        contype=0,
        conaffinity=0,
    )
    brush_root.add_site(
        name="brush_ferrule",
        pos=[0.0, 0.0, 0.226],
        size=[0.002, 0.002, 0.002],
        rgba=[0.2, 0.8, 0.9, 0.8],
    )

    # 4-segment flexible bristle chain (8-DOF orthogonal spring-damped hinges)
    radii = [0.0032, 0.0025, 0.0017, 0.00095]
    stiffnesses = [0.045, 0.028, 0.016, 0.008]
    dampings = [0.0040, 0.0028, 0.0018, 0.0010]
    shades = [
        [0.14, 0.11, 0.09, 1.0],
        [0.12, 0.10, 0.08, 1.0],
        [0.10, 0.08, 0.07, 1.0],
        [0.08, 0.06, 0.05, 1.0],
    ]

    parent = brush_root
    for i in range(BRISTLE_SEGMENTS):
        z_anchor = 0.226 if i == 0 else BRISTLE_SEG_LEN_M
        seg = parent.add_body(name=f"bristle_seg_{i}", pos=[0.0, 0.0, z_anchor])
        if i == 0:
            # Axial bristle bundle compression compliance (eliminates rigid vertical column buckling spikes)
            jc = seg.add_joint(
                name="bristle_compress",
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                axis=[0.0, 0.0, -1.0],
                range=[0.0, 0.009],
            )
            jc.stiffness = [140.0, 0.0, 0.0]
            jc.damping = [6.0, 0.0, 0.0]
            jc.armature = 1e-4
        for ax_name, ax_vec in (("rx", [1.0, 0.0, 0.0]), ("ry", [0.0, 1.0, 0.0])):
            j = seg.add_joint(
                name=f"bristle_{i}_{ax_name}",
                type=mujoco.mjtJoint.mjJNT_HINGE,
                axis=ax_vec,
                range=[-1.45, 1.45],
            )
            j.stiffness = [stiffnesses[i], 0.0, 0.0]
            j.damping = [dampings[i], 0.0, 0.0]
            j.armature = 3e-5
        seg.add_geom(
            name=f"bristle_geom_{i}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.0, 0.0, 0.0, 0.0, 0.0, BRISTLE_SEG_LEN_M],
            size=[radii[i], 0.0, 0.0],
            rgba=shades[i],
            mass=0.0012,
            contype=2,
            conaffinity=1,
            friction=[0.12, 0.003, 0.0001],
            solref=[0.030, 1.0],
            solimp=[0.75, 0.90, 0.003, 0.5, 2.0],
        )
        parent = seg

    parent.add_site(
        name="brush_tip",
        pos=[0.0, 0.0, BRISTLE_SEG_LEN_M],
        size=[0.0015, 0.0015, 0.0015],
        rgba=[0.9, 0.2, 0.2, 0.8],
    )


def _tex_dims_for_spec(spec: CanvasSpec, max_dim: int = 768) -> tuple[int, int]:
    """Choose crisp texture dimensions `(tex_w, tex_h)` preserving aspect ratio."""
    aspect = spec.w_mm / max(1.0, spec.h_mm)
    if aspect >= 1.0:
        tw = max_dim
        th = max(128, int(round(max_dim / aspect)))
    else:
        th = max_dim
        tw = max(128, int(round(max_dim * aspect)))
    # Round to multiple of 4 for clean GPU texture uploads
    tw = max(64, (tw // 4) * 4)
    th = max(64, (th // 4) * 4)
    return (tw, th)


def build_painting_scene(
    spec: CanvasSpec,
    robot: str = "xarm7",
    robot_xml: str | Path | None = None,
    tex_max_dim: int = 768,
) -> tuple[mujoco.MjModel, WorkstationLayout]:
    """Assemble a complete 3D painting studio scene in MuJoCo 4.1.0 and compile it."""
    robot_kind = robot.strip().lower()
    if robot_xml is not None:
        mjspec = mujoco.MjSpec.from_file(str(robot_xml))
        robot_kind = Path(robot_xml).stem
    elif robot_kind == "xarm7":
        xml_path = ensure_xarm7()
        mjspec = mujoco.MjSpec.from_file(str(xml_path))
    elif robot_kind == "parametric":
        mjspec = mujoco.MjSpec.from_string(build_parametric_arm_xml())
    else:
        raise ValueError(f"Unsupported robot type: {robot!r} (expected 'xarm7', 'parametric', or --robot-xml)")

    # Physics options: 500 Hz implicitfast
    mjspec.option.timestep = 0.002
    mjspec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    mjspec.option.gravity = [0.0, 0.0, -9.81]
    mjspec.visual.quality.shadowsize = 4096
    mjspec.visual.quality.offsamples = 4
    mjspec.visual.global_.offwidth = max(int(mjspec.visual.global_.offwidth), 1920)
    mjspec.visual.global_.offheight = max(int(mjspec.visual.global_.offheight), 1080)

    # Pedestal under link_base (link_base starts at z=0.12 in xArm7)
    try:
        lb = mjspec.body("link_base")
        base_z = float(lb.pos[2]) if lb is not None else 0.12
    except Exception:
        base_z = 0.12

    arm_joints, arm_acts, gripper_act, gripper_closed = _detect_arm_joints_and_actuators(mjspec)
    # Tune collaborative arm inner position-servo bandwidth cleanly within physical forcerange
    for aname in arm_acts:
        try:
            a = mjspec.actuator(aname)
            if a is not None and a.gainprm[0] > 0:
                kp = max(3600.0, float(a.gainprm[0]) * 3.0)
                kv = max(90.0, kp * 0.032)
                a.gainprm[0] = kp
                a.biasprm[1] = -kp
                a.biasprm[2] = -kv
        except Exception:
            pass
    # Enable gravity compensation on robot arm links (matching real collaborative arm controllers)
    for b in mjspec.bodies:
        if b.name != "world":
            b.gravcomp = 1.0
    mount_body = _find_arm_mount_body(mjspec)
    _attach_flexible_brush(mount_body, mount_z_offset=0.0)

    # ---- Materials & dynamic Xuan paper texture
    tex_w, tex_h = _tex_dims_for_spec(spec, max_dim=tex_max_dim)
    paper_tex = mjspec.add_texture(
        name="paper_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        width=tex_w,
        height=tex_h,
        rgb1=[0.955, 0.930, 0.875],
    )
    paper_mat = mjspec.add_material(name="paper_mat", specular=0.04, shininess=0.08, roughness=0.92)
    paper_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "paper_tex"

    wood_tex = mjspec.add_texture(
        name="wood_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        width=256,
        height=256,
        rgb1=[0.36, 0.23, 0.14],
        rgb2=[0.33, 0.20, 0.12],
    )
    wood_mat = mjspec.add_material(name="wood_mat", specular=0.18, shininess=0.25, texrepeat=[6.0, 6.0])
    wood_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "wood_tex"

    # ---- Studio lighting & background
    wb = mjspec.worldbody
    wb.add_light(pos=[0.25, -0.35, 1.35], dir=[0.12, 0.20, -1.0], diffuse=[0.85, 0.82, 0.78], specular=[0.25, 0.25, 0.25], castshadow=True)
    wb.add_light(pos=[0.70, 0.45, 1.05], dir=[-0.30, -0.30, -0.9], diffuse=[0.42, 0.44, 0.48], specular=[0.10, 0.10, 0.10], castshadow=False)

    # Walnut desk & pedestal
    wb.add_geom(name="desk_top", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.34, 0.0, -0.020], size=[0.62, 0.75, 0.020], material="wood_mat", contype=0, conaffinity=0)
    wb.add_geom(name="studio_wall", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.38, 0.0, 0.45], size=[0.02, 1.10, 0.65], rgba=[0.14, 0.13, 0.12, 1.0], contype=0, conaffinity=0)
    if base_z > 0.005:
        wb.add_geom(
            name="arm_pedestal",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            fromto=[0.0, 0.0, 0.0, 0.0, 0.0, base_z],
            size=[0.072, 0.0, 0.0],
            rgba=[0.12, 0.12, 0.13, 1.0],
            contype=0,
            conaffinity=0,
        )

    # ---- Painting board & Xuan paper
    paper_center = (0.40, 0.0, PAPER_SURFACE_Z)
    paper_frame = PaperFrame(w_mm=spec.w_mm, h_mm=spec.h_mm, center_xyz=paper_center)
    half_w_m = spec.w_mm * 0.5 * 0.001
    half_h_m = spec.h_mm * 0.5 * 0.001

    board_body = wb.add_body(name="board_anchor", pos=[paper_center[0], paper_center[1], 0.0])
    board_pad_m = 0.022
    board_body.add_geom(
        name="painting_board",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, BOARD_THICKNESS_M * 0.5],
        size=[half_h_m + board_pad_m, half_w_m + board_pad_m, BOARD_THICKNESS_M * 0.5],
        rgba=[0.10, 0.10, 0.11, 1.0],
        contype=0,
        conaffinity=0,
    )
    # Paper box rotated +90 deg around Z so texture UV aligns directly with (tex_h, tex_w)
    paper_geom = wb.add_geom(
        name="paper_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[paper_center[0], paper_center[1], BOARD_THICKNESS_M + PAPER_THICKNESS_M * 0.5],
        quat=[0.7071068, 0.0, 0.0, 0.7071068],
        size=[half_w_m, half_h_m, PAPER_THICKNESS_M * 0.5],
        material="paper_mat",
        contype=1,
        conaffinity=2,
        friction=[0.12, 0.003, 0.0001],
        solref=[0.030, 1.0],
        solimp=[0.75, 0.90, 0.003, 0.5, 2.0],
    )
    del paper_geom  # keep linter happy

    if spec.clamp_mm > 0.0:
        clamp_h = spec.clamp_mm * 0.001
        wb.add_geom(
            name="paper_clamp",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[paper_center[0] + half_h_m - clamp_h * 0.45, paper_center[1], PAPER_SURFACE_Z + 0.0015],
            size=[clamp_h * 0.45, half_w_m + 0.004, 0.0015],
            rgba=[0.52, 0.54, 0.56, 1.0],
            contype=0,
            conaffinity=0,
        )

    # ---- Right-side 2x6 pigment palette (`+y`)
    pal_y = half_w_m + 0.095
    pal_x = 0.39
    well_pitch = 0.032
    wb.add_geom(
        name="palette_tray",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[pal_x, pal_y, 0.006],
        size=[0.105, 0.040, 0.006],
        rgba=[0.90, 0.89, 0.86, 1.0],
        contype=0,
        conaffinity=0,
    )
    wells: dict[str, np.ndarray] = {}
    for idx, pkey in enumerate(PALETTE_WELL_ORDER):
        row = idx % 6
        col = idx // 6
        wx = pal_x + (row - 2.5) * well_pitch
        wy = pal_y + (col - 0.5) * well_pitch
        rgb = PIGMENTS[pkey].rgb
        wb.add_geom(
            name=f"well_{pkey}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[wx, wy, 0.0115],
            size=[0.0125, 0.0015, 0.0],
            rgba=[float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0],
            contype=0,
            conaffinity=0,
        )
        # Target dip coordinate (tip 3 mm below well rim)
        wells[pkey] = np.array([wx, wy, 0.010], dtype=np.float64)

    # ---- Left-side stainless wash bowl & dual-layer absorbent sponge (`-y`)
    left_y = -(half_w_m + 0.105)
    bowl_x = 0.33
    sponge_x = 0.44
    wb.add_geom(
        name="wash_bowl_outer",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[bowl_x, left_y, 0.016],
        size=[0.044, 0.016, 0.0],
        rgba=[0.56, 0.58, 0.60, 1.0],
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="wash_water",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[bowl_x, left_y, 0.025],
        size=[0.040, 0.008, 0.0],
        rgba=[0.66, 0.78, 0.84, 0.82],
        contype=0,
        conaffinity=0,
    )
    wash_target = np.array([bowl_x, left_y, 0.020], dtype=np.float64)

    wb.add_geom(
        name="sponge_green",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[sponge_x, left_y, 0.007],
        size=[0.032, 0.024, 0.007],
        rgba=[0.22, 0.50, 0.24, 1.0],
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="sponge_yellow",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[sponge_x, left_y, 0.018],
        size=[0.032, 0.024, 0.005],
        rgba=[0.90, 0.76, 0.22, 1.0],
        contype=0,
        conaffinity=0,
    )
    sponge_target = np.array([sponge_x, left_y, 0.021], dtype=np.float64)

    # ---- Cameras: 45° desk_hero, paper_top, brush_closeup
    span = max(0.36, half_h_m * 2.2, half_w_m * 2.4)
    cam_dist = span * 1.62
    hero_target = wb.add_body(name="hero_target", pos=[paper_center[0] - 0.08, paper_center[1], 0.07])
    del hero_target
    wb.add_camera(
        name="desk_hero",
        pos=[paper_center[0] + cam_dist * 0.96, -cam_dist * 0.54, cam_dist * 0.78 + 0.16],
        targetbody="hero_target",
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
    )
    top_z = max(0.36, max(half_w_m * 2.6, half_h_m * 2.5) * 1.15)
    wb.add_camera(
        name="paper_top",
        pos=[0.40, 0.0, top_z],
        xyaxes=[0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
    )
    wb.add_camera(
        name="brush_closeup",
        pos=[0.40 + 0.19, -0.15, 0.14],
        targetbody="brush_root",
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
    )

    model = mjspec.compile()
    q_home = np.array([0.0, -0.247, 0.0, 0.909, 0.0, 1.15644, 0.0], dtype=np.float64)
    layout = WorkstationLayout(
        spec=spec,
        robot_kind=robot_kind,
        paper_frame=paper_frame,
        wells=wells,
        wash_target=wash_target,
        sponge_target=sponge_target,
        arm_joint_names=arm_joints,
        arm_actuator_names=arm_acts,
        gripper_actuator_name=gripper_act,
        gripper_closed_ctrl=gripper_closed,
        bristle_length_m=BRISTLE_TOTAL_LEN_M,
        paper_tex_name=paper_tex.name,
        paper_geom_name="paper_geom",
        tex_size=(tex_w, tex_h),
        q_home=q_home,
    )
    return model, layout
