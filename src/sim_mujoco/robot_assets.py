"""Robot asset management: UFACTORY xArm7 (Menagerie) downloader & parametric 7-DOF fallback."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ROBOTS_DIR = REPO_ROOT / "assets" / "robots"
XARM7_DIR = ROBOTS_DIR / "xarm7"

XARM7_RAW_BASE = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/ufactory_xarm7"
XARM7_ASSET_NAMES = (
    "base_link.stl",
    "end_tool.stl",
    "left_finger.stl",
    "left_inner_knuckle.stl",
    "left_outer_knuckle.stl",
    "link1.stl",
    "link2.stl",
    "link3.stl",
    "link4.stl",
    "link5.stl",
    "link6.stl",
    "link7.stl",
    "link_base.stl",
    "right_finger.stl",
    "right_inner_knuckle.stl",
    "right_outer_knuckle.stl",
)


def _download_file(url: str, dst: Path, timeout: float = 20.0, retries: int = 3) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mindscape-ink-mujoco/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) < 32:
                raise RuntimeError(f"Downloaded file unexpectedly small ({len(data)} B): {url}")
            dst.write_bytes(data)
            return
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def is_xarm7_cached() -> bool:
    """Return True if xarm7.xml and all 16 STL meshes exist locally."""
    if not (XARM7_DIR / "xarm7.xml").is_file():
        return False
    return all((XARM7_DIR / "assets" / name).is_file() for name in XARM7_ASSET_NAMES)


def ensure_xarm7(force: bool = False, quiet: bool = False) -> Path:
    """Ensure UFACTORY xArm7 MJCF + STL meshes are cached under `assets/robots/xarm7/`."""
    if not force and is_xarm7_cached():
        return XARM7_DIR / "xarm7.xml"

    files = ["xarm7.xml", "LICENSE"] + [f"assets/{n}" for n in XARM7_ASSET_NAMES]
    for idx, rel in enumerate(files, 1):
        dst = XARM7_DIR / rel
        if not force and dst.is_file() and dst.stat().st_size > 32:
            continue
        url = f"{XARM7_RAW_BASE}/{rel}"
        if not quiet:
            print(f"[xarm7] ({idx}/{len(files)}) downloading {rel}...", flush=True)
        _download_file(url, dst)
    return XARM7_DIR / "xarm7.xml"


def build_parametric_arm_xml() -> str:
    """Zero-dependency 7-DOF industrial arm MJCF (~700 mm reach) matching xArm7 kinematics."""
    return """<mujoco model="parametric_7dof_arm">
  <compiler angle="radian"/>
  <option integrator="implicitfast" timestep="0.002"/>
  <default>
    <default class="p_arm">
      <joint armature="0.08" damping="4.5" frictionloss="0.3"/>
      <geom type="capsule" rgba="0.88 0.89 0.91 1" contype="0" conaffinity="0"/>
      <position kp="650" kv="45" forcerange="-80 80"/>
    </default>
  </default>
  <worldbody>
    <body name="link_base" pos="0 0 0" childclass="p_arm">
      <geom type="cylinder" size="0.068 0.060" pos="0 0 0.060" rgba="0.18 0.19 0.21 1"/>
      <body name="link1" pos="0 0 0.267">
        <inertial pos="0 0 0" mass="2.2" diaginertia="0.01 0.01 0.01"/>
        <joint name="joint1" axis="0 0 1" range="-6.283 6.283"/>
        <geom type="cylinder" size="0.052 0.075" pos="0 0 -0.075" rgba="0.85 0.86 0.88 1"/>
        <body name="link2" pos="0 0 0" quat="0.707107 -0.707107 0 0">
          <inertial pos="0 -0.14 0" mass="2.0" diaginertia="0.015 0.015 0.008"/>
          <joint name="joint2" axis="0 0 1" range="-2.059 2.0944"/>
          <geom fromto="0 0 0 0 -0.293 0" size="0.044"/>
          <body name="link3" pos="0 -0.293 0" quat="0.707107 0.707107 0 0">
            <inertial pos="0.02 0 0" mass="1.6" diaginertia="0.01 0.01 0.006"/>
            <joint name="joint3" axis="0 0 1" range="-6.283 6.283"/>
            <geom fromto="0 0 0 0.0525 0 0" size="0.040"/>
            <body name="link4" pos="0.0525 0 0" quat="0.707107 0.707107 0 0">
              <inertial pos="0.04 -0.17 0" mass="1.6" diaginertia="0.012 0.012 0.006"/>
              <joint name="joint4" axis="0 0 1" range="-0.192 3.927"/>
              <geom fromto="0 0 0 0.0775 -0.3425 0" size="0.036"/>
              <body name="link5" pos="0.0775 -0.3425 0" quat="0.707107 0.707107 0 0">
                <inertial pos="0 0 0" mass="1.2" diaginertia="0.006 0.006 0.004"/>
                <joint name="joint5" axis="0 0 1" range="-6.283 6.283"/>
                <geom type="cylinder" size="0.034 0.045" pos="0 0 0" rgba="0.22 0.23 0.26 1"/>
                <body name="link6" pos="0 0 0" quat="0.707107 0.707107 0 0">
                  <inertial pos="0.03 0.04 0" mass="1.0" diaginertia="0.005 0.005 0.003"/>
                  <joint name="joint6" axis="0 0 1" range="-1.693 3.1416"/>
                  <geom fromto="0 0 0 0.076 0.097 0" size="0.030"/>
                  <body name="link7" pos="0.076 0.097 0" quat="0.707107 -0.707107 0 0">
                    <inertial pos="0 0 0.02" mass="0.6" diaginertia="0.002 0.002 0.002"/>
                    <joint name="joint7" axis="0 0 1" range="-6.283 6.283"/>
                    <geom type="cylinder" size="0.028 0.016" pos="0 0 0.016" rgba="0.18 0.19 0.21 1"/>
                    <body name="xarm_gripper_base_link" pos="0 0 0.032">
                      <inertial pos="0 0 0.03" mass="0.4" diaginertia="0.001 0.001 0.001"/>
                      <geom type="box" size="0.026 0.038 0.026" pos="0 0 0.026" rgba="0.18 0.20 0.22 1"/>
                      <geom type="box" size="0.010 0.006 0.038" pos="0 -0.016 0.080" rgba="0.25 0.27 0.30 1"/>
                      <geom type="box" size="0.010 0.006 0.038" pos="0 0.016 0.080" rgba="0.25 0.27 0.30 1"/>
                      <site name="link_tcp" pos="0 0 0.112" size="0.003"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act1" joint="joint1" class="p_arm"/>
    <position name="act2" joint="joint2" class="p_arm"/>
    <position name="act3" joint="joint3" class="p_arm"/>
    <position name="act4" joint="joint4" class="p_arm"/>
    <position name="act5" joint="joint5" class="p_arm"/>
    <position name="act6" joint="joint6" class="p_arm"/>
    <position name="act7" joint="joint7" class="p_arm"/>
  </actuator>
</mujoco>
"""
