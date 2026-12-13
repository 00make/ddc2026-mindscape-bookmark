"""MuJoCo 4.1.0 7-DOF robotic calligraphy physics simulator, MP4 exporter & WebViewer."""
from .ik_controller import DLSBrushIK, PaintingSequencer, WaypointCmd
from .robot_assets import build_parametric_arm_xml, ensure_xarm7, is_xarm7_cached
from .runner import InkTrailViewerPlugin, SimTelemetry, simulate_to_video, simulate_web_viewer
from .scene_builder import (
    PALETTE_WELL_ORDER,
    PaperFrame,
    WorkstationLayout,
    build_painting_scene,
    canvas_rgb_to_mj_tex,
)

__all__ = [
    "DLSBrushIK",
    "PaintingSequencer",
    "WaypointCmd",
    "build_parametric_arm_xml",
    "ensure_xarm7",
    "is_xarm7_cached",
    "InkTrailViewerPlugin",
    "SimTelemetry",
    "simulate_to_video",
    "simulate_web_viewer",
    "PALETTE_WELL_ORDER",
    "PaperFrame",
    "WorkstationLayout",
    "build_painting_scene",
    "canvas_rgb_to_mj_tex",
]
