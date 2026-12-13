"""500 Hz closed-loop MuJoCo simulation, dynamic Xuan-paper ink deposition, MP4 export & WebViewer."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np
from mujoco.studio import launch_web, messages, plugin, viewer_protocol

from composition.scene import Scene
from ink_engine.brush import BrushStroke, brush_width
from ink_engine.canvas import XuanCanvas
from ink_engine.palette import PIGMENTS, tone_density
from ink_engine.planner import plan_execution

from .ik_controller import DLSBrushIK, PaintingSequencer, WaypointCmd
from .scene_builder import WorkstationLayout, build_painting_scene, canvas_rgb_to_mj_tex

MAX_WEB_TRAIL_GEOMS = 900


@dataclass
class SimTelemetry:
    """Quantitative closed-loop physical verification telemetry."""

    robot: str
    canvas_format: str
    canvas_mm: list[float]
    sim_steps: int
    sim_time_s: float
    strokes_planned: int
    strokes_drawn: int
    washes: int
    dips: int
    air_ink_events: int
    mean_tracking_err_mm: float
    max_tracking_err_mm: float
    max_contact_force_N: float
    max_bristle_bend_deg: float
    elapsed_wall_s: float

    def to_dict(self) -> dict:
        return asdict(self)


class _ClosedLoopInkBridge:
    """Couple MuJoCo 500 Hz bristle contact physics directly into `XuanCanvas`."""

    def __init__(
        self,
        model: mujoco.MjModel,
        layout: WorkstationLayout,
        seed: int = 1,
        px_per_mm: float | None = None,
        trail_sink: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], float]] | None = None,
        trail_lock: threading.Lock | None = None,
    ) -> None:
        self.model = model
        self.layout = layout
        self.pf = layout.paper_frame
        if px_per_mm is None:
            px_per_mm = 10.0 if layout.spec.w_mm <= 80.0 else 4.5
        self.canvas = XuanCanvas(layout.spec.w_mm, layout.spec.h_mm, px_per_mm=px_per_mm, seed=seed)

        self.paper_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, layout.paper_geom_name)
        self.bristle_geom_ids = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bristle_geom_{i}")
            for i in range(4)
        }
        self.ferrule_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_ferrule")
        self.tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "brush_tip")
        self.paper_tex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, layout.paper_tex_name)

        self._fbuf = np.zeros(6, dtype=np.float64)
        self._prev_mm: tuple[float, float] | None = None
        self._prev_press: float = 0.0
        self._active_stroke_idx: int = -1
        self._drawn_strokes: set[int] = set()
        self._arc_since_dip_mm: float = 0.0
        self.tex_dirty: bool = True

        # Continuous-stroke trajectory buffer + pre-stroke canvas snapshot (prevents micro-segment seams)
        self._buf_pts: list[tuple[float, float]] = []
        self._buf_press: list[float] = []
        self._buf_tilt: list[float] = []
        self._buf_az: list[float] = []
        self._buf_cmd: WaypointCmd | None = None
        self._buf_start_load: float = 1.0
        self._snap: tuple | None = None
        self._active_dirty: bool = False

        self.washes = 0
        self.dips = 0
        self.air_ink_events = 0
        self.max_contact_force_n = 0.0
        self.max_bristle_bend_deg = 0.0
        self._trail_sink = trail_sink
        self._trail_lock = trail_lock

    def _take_snapshot(self) -> None:
        c = self.canvas
        self._snap = (
            c.dry_rgb.copy(),
            c.wetness.copy(),
            c.wet_mass.copy(),
            c.wet_rgb.copy(),
            c.wet_opacity.copy(),
            c._active_wet_bbox,
            len(c.strokes),
        )

    def _restore_snapshot(self) -> None:
        if self._snap is None:
            return
        dry, wet, wmass, wrgb, wop, bbox, n_strokes = self._snap
        c = self.canvas
        c.dry_rgb[:] = dry
        c.wetness[:] = wet
        c.wet_mass[:] = wmass
        c.wet_rgb[:] = wrgb
        c.wet_opacity[:] = wop
        c._active_wet_bbox = bbox
        del c.strokes[n_strokes:]

    def _render_active_stroke(self, finalize: bool) -> None:
        if not self._buf_pts or self._buf_cmd is None:
            self._active_dirty = False
            if finalize:
                self._snap = None
            return

        self._restore_snapshot()
        pts = list(self._buf_pts)
        press = list(self._buf_press)
        tilt = list(self._buf_tilt)
        az = list(self._buf_az)
        if len(pts) == 1:
            if not finalize:
                return
            x0, y0 = pts[0]
            x1 = min(self.pf.w_mm, max(0.0, x0 + 0.30))
            y1 = min(self.pf.h_mm, max(0.0, y0 + 0.30))
            pts.append((x1, y1))
            press.append(press[0])
            tilt.append(tilt[0])
            az.append(az[0])

        meta = self._buf_cmd
        stroke = BrushStroke(
            pts=pts,
            press=press,
            paint=meta.paint,
            tone=meta.tone,
            tilt=tilt,
            azimuth=az,
            water=meta.water,
            reach=meta.reach,
            load=self._buf_start_load,
            dip=False,
        )
        self.canvas.paint(stroke, dt_after=0.14 if finalize else 0.0)
        self.tex_dirty = True
        self._active_dirty = False

        if finalize:
            self._buf_pts.clear()
            self._buf_press.clear()
            self._buf_tilt.clear()
            self._buf_az.clear()
            self._buf_cmd = None
            self._snap = None

    def finalize_pending(self) -> None:
        """Flush any buffered active physical stroke onto `XuanCanvas`."""
        if self._buf_pts:
            self._render_active_stroke(finalize=True)
        self._prev_mm = None
        self._active_stroke_idx = -1

    def _measure_contact_and_bend(
        self, data: mujoco.MjData
    ) -> tuple[float, float, float, np.ndarray | None]:
        tot_fz = 0.0
        wpos = np.zeros(3, dtype=np.float64)
        for ci in range(data.ncon):
            con = data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 == self.paper_geom_id and g2 in self.bristle_geom_ids) or (
                g2 == self.paper_geom_id and g1 in self.bristle_geom_ids
            ):
                mujoco.mj_contactForce(self.model, data, ci, self._fbuf)
                fz_i = abs(float(self._fbuf[0]))
                if fz_i > 1e-6:
                    tot_fz += fz_i
                    wpos += fz_i * con.pos

        contact_pos = (wpos / tot_fz) if tot_fz > 1e-5 else None

        ferrule_pos = data.site_xpos[self.ferrule_site_id]
        tip_pos = data.site_xpos[self.tip_site_id]
        vec = tip_pos - ferrule_pos
        nrm = float(np.linalg.norm(vec))
        bend_deg = 0.0
        if nrm > 1e-6:
            cos_down = max(-1.0, min(1.0, float(-vec[2] / nrm)))
            bend_deg = math.degrees(math.acos(cos_down))

        ferrule_axis = data.site_xmat[self.ferrule_site_id].reshape(3, 3)[:, 2]
        ferrule_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-ferrule_axis[2])))))
        return tot_fz, bend_deg, ferrule_tilt_deg, contact_pos

    def step_observe(self, data: mujoco.MjData, cmd: WaypointCmd) -> None:
        """Observe physical state at 100 Hz control tick and deposit ink only on real paper contact."""
        if cmd.wash_triggered:
            self.washes += 1
            self.canvas.evaporate(20.0)
            self.tex_dirty = True
        if cmd.dip_triggered:
            self.dips += 1
            self._arc_since_dip_mm = 0.0

        fz, bend_deg, ferrule_tilt_deg, contact_pos = self._measure_contact_and_bend(data)
        self.max_contact_force_n = max(self.max_contact_force_n, fz)
        self.max_bristle_bend_deg = max(self.max_bristle_bend_deg, bend_deg)

        sample_pos = contact_pos if contact_pos is not None else data.site_xpos[self.tip_site_id]
        x_mm, y_mm, z_above_mm = self.pf.world_to_mm(sample_pos)

        # Check stray contact outside drawing phases
        if cmd.phase in ("TRAVEL", "HOME", "DIP", "WASH", "SPONGE") and fz > 1e-3:
            self.air_ink_events += 1

        if cmd.phase != "DRAW":
            self.finalize_pending()
            return

        # Physical contact criterion (bristle tip capsule radius is 0.95 mm -> ~0.95 mm when touching)
        in_contact = (fz > 1e-4) or (z_above_mm <= 1.35 and cmd.press > 0.01)
        if not in_contact:
            if z_above_mm > 2.5:
                self.air_ink_events += 1
            self.finalize_pending()
            return

        if not (0.0 <= x_mm <= self.pf.w_mm and 0.0 <= y_mm <= self.pf.h_mm):
            self.finalize_pending()
            return

        cur_mm = (x_mm, y_mm)
        ferrule_tilt_norm = max(0.0, min(1.0, (ferrule_tilt_deg - 3.2) / 28.8))
        excess_splay = max(0.0, (bend_deg - ferrule_tilt_deg - 42.0) / 60.0)
        phys_tilt = min(1.0, ferrule_tilt_norm + excess_splay)
        if self._active_stroke_idx != cmd.stroke_idx or self._prev_mm is None:
            if self._buf_pts:
                self._render_active_stroke(finalize=True)
            self._active_stroke_idx = cmd.stroke_idx
            self._prev_mm = cur_mm
            self._prev_press = cmd.press
            self._drawn_strokes.add(cmd.stroke_idx)

            self._take_snapshot()
            self._buf_cmd = cmd
            self._buf_start_load = max(0.08, cmd.load - self._arc_since_dip_mm / max(1.0, cmd.reach))
            self._buf_pts = [cur_mm]
            self._buf_press = [cmd.press]
            self._buf_tilt = [phys_tilt]
            self._buf_az = [cmd.azimuth_deg]
            self._active_dirty = True
            self.tex_dirty = True
            return

        seg_len = math.dist(self._prev_mm, cur_mm)
        if seg_len < 0.28:
            # Update final sample pressure/tilt in place so dwell modulates width without zero-len clutter
            if self._buf_press:
                self._buf_press[-1] = max(self._buf_press[-1], cmd.press)
                self._buf_tilt[-1] = phys_tilt
            return

        self._buf_pts.append(cur_mm)
        self._buf_press.append(cmd.press)
        self._buf_tilt.append(phys_tilt)
        self._buf_az.append(cmd.azimuth_deg)
        self._active_dirty = True
        self.tex_dirty = True

        if self._trail_sink is not None and self._trail_lock is not None:
            p0_w = self.pf.mm_to_world(self._prev_mm[0], self._prev_mm[1], z_above_mm=0.6)
            p1_w = self.pf.mm_to_world(cur_mm[0], cur_mm[1], z_above_mm=0.6)
            rgb = PIGMENTS[cmd.paint].rgb
            alpha = max(0.35, min(0.95, tone_density(cmd.tone)))
            rad_m = max(0.00035, 0.5 * brush_width(0.5 * (self._prev_press + cmd.press)) * 0.001)
            with self._trail_lock:
                self._trail_sink.append((p0_w, p1_w, (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha)), rad_m))
                if len(self._trail_sink) > MAX_WEB_TRAIL_GEOMS:
                    # Uniformly decimate oldest half of dense trail segments to stay under MAX_EXTRA_GEOMS
                    keep = self._trail_sink[::2]
                    self._trail_sink[:] = keep

        self._arc_since_dip_mm += seg_len
        self._prev_mm = cur_mm
        self._prev_press = cmd.press

    def upload_texture(self, renderer: mujoco.Renderer) -> None:
        """Push latest `XuanCanvas` image onto MuJoCo's GPU paper texture."""
        if self._active_dirty:
            self._render_active_stroke(finalize=False)
        if not self.tex_dirty:
            return
        tex_w, tex_h = self.layout.tex_size
        rgb_u8 = self.canvas.render_rgb_u8()
        tex_buf = canvas_rgb_to_mj_tex(rgb_u8, tex_w, tex_h)
        adr = int(self.model.tex_adr[self.paper_tex_id])
        nbytes = tex_w * tex_h * int(self.model.tex_nchannel[self.paper_tex_id])
        self.model.tex_data[adr: adr + nbytes] = tex_buf.ravel()
        mujoco.mjr_uploadTexture(self.model, renderer._mjr_context, self.paper_tex_id)
        self.tex_dirty = False


def _prepare_strokes(scene: Scene, max_strokes: int | None = None) -> list[BrushStroke]:
    raw = scene.build_strokes()
    planned, _ = plan_execution(
        raw,
        start_xy=scene.spec.start_xy(),
        flat=scene.flat,
        preserve_layer=scene.preserve_layer,
    )
    if max_strokes is not None and max_strokes > 0 and len(planned) > max_strokes:
        planned = planned[: int(max_strokes)]
    return planned


def simulate_to_video(
    scene: Scene,
    out_mp4: str | Path,
    robot: str = "xarm7",
    robot_xml: str | Path | None = None,
    camera: str = "desk_hero",
    width: int = 960,
    height: int = 540,
    fps: int = 24,
    fast_mode: bool = True,
    max_strokes: int | None = None,
    seed: int = 1,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[SimTelemetry, Path, Path]:
    """Run 500 Hz MuJoCo physics + closed-loop XuanCanvas and encode an H.264 MP4 video."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found in PATH")

    t_wall0 = time.perf_counter()
    planned = _prepare_strokes(scene, max_strokes=max_strokes)
    model, layout = build_painting_scene(scene.spec, robot=robot, robot_xml=robot_xml)
    data = mujoco.MjData(model)
    ik = DLSBrushIK(model, layout)
    ik.reset_to_home(data)

    ctrl_hz = 100.0
    substeps = max(1, int(round((1.0 / ctrl_hz) / model.opt.timestep)))
    seq = PaintingSequencer(planned, layout, ctrl_hz=ctrl_hz, fast_mode=fast_mode)
    bridge = _ClosedLoopInkBridge(model, layout, seed=seed)

    # Settle brush briefly at home before recording
    for _ in range(40):
        mujoco.mj_step(model, data)

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paper_png = out_path.with_name(f"{out_path.stem}_paper.png")
    telem_json = out_path.with_name(f"{out_path.stem}_telemetry.json")

    cmd_ffmpeg = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{int(width)}x{int(height)}",
        "-r", str(int(fps)),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "fast",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd_ffmpeg, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), int(width))
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), int(height))
    renderer = mujoco.Renderer(model, height=int(height), width=int(width))

    sim_steps = 0
    err_sum = 0.0
    err_max = 0.0
    draw_err_sum = 0.0
    draw_err_max = 0.0
    draw_err_count = 0
    ticks_per_frame = max(1, int(round(ctrl_hz / max(1, int(fps)))))
    total_cmds = len(seq.commands)

    try:
        for idx, cmd in enumerate(seq.commands):
            fpos, fax = ik.compute_ferrule_target(
                cmd.tip_world,
                tilt=cmd.tilt,
                azimuth_deg=cmd.azimuth_deg,
                press=cmd.press,
                bristle_len_m=layout.bristle_length_m,
            )
            _, err_mm = ik.solve_ik_step(data, fpos, fax, phase=cmd.phase)
            err_sum += err_mm
            err_max = max(err_max, err_mm)
            if cmd.phase == "DRAW":
                draw_err_sum += err_mm
                draw_err_max = max(draw_err_max, err_mm)
                draw_err_count += 1

            for _ in range(substeps):
                mujoco.mj_step(model, data)
                sim_steps += 1

            bridge.step_observe(data, cmd)

            if (idx % ticks_per_frame == 0) or (idx == total_cmds - 1):
                bridge.upload_texture(renderer)
                renderer.update_scene(data, camera=camera)
                frame_rgb = renderer.render()
                assert proc.stdin is not None
                proc.stdin.write(frame_rgb.tobytes())
                if progress_cb is not None:
                    progress_cb(idx + 1, total_cmds)

        # Hold final 12 frames (~0.5 s) showing finished painting
        bridge.finalize_pending()
        bridge.canvas.dry_all()
        bridge.tex_dirty = True
        bridge.upload_texture(renderer)
        renderer.update_scene(data, camera=camera)
        final_rgb = renderer.render()
        assert proc.stdin is not None
        for _ in range(max(6, int(fps * 0.5))):
            proc.stdin.write(final_rgb.tobytes())
    finally:
        renderer.close()
        if proc.stdin is not None:
            proc.stdin.close()
        stderr_bytes = b""
        if proc.stderr is not None:
            stderr_bytes = proc.stderr.read()
            proc.stderr.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with {rc}: {stderr_bytes.decode('utf-8', 'ignore')}")

    bridge.canvas.save(paper_png)
    telem = SimTelemetry(
        robot=layout.robot_kind,
        canvas_format=scene.spec.name,
        canvas_mm=[scene.spec.w_mm, scene.spec.h_mm],
        sim_steps=sim_steps,
        sim_time_s=round(sim_steps * model.opt.timestep, 2),
        strokes_planned=len(planned),
        strokes_drawn=len(bridge._drawn_strokes),
        washes=bridge.washes,
        dips=bridge.dips,
        air_ink_events=bridge.air_ink_events,
        mean_tracking_err_mm=round(
            (draw_err_sum / draw_err_count) if draw_err_count > 0 else (err_sum / max(1, total_cmds)), 3
        ),
        max_tracking_err_mm=round(draw_err_max if draw_err_count > 0 else err_max, 3),
        max_contact_force_N=round(bridge.max_contact_force_n, 4),
        max_bristle_bend_deg=round(bridge.max_bristle_bend_deg, 2),
        elapsed_wall_s=round(time.perf_counter() - t_wall0, 2),
    )
    telem_json.write_text(json.dumps(telem.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return telem, paper_png, telem_json


class InkTrailViewerPlugin(plugin.ViewerPlugin):
    """MuJoCo 4.1.0 WebViewer plugin streaming live ink trails onto the 3D Xuan paper."""

    def __init__(
        self,
        trail_sink: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], float]],
        trail_lock: threading.Lock,
    ) -> None:
        self._trail_sink = trail_sink
        self._trail_lock = trail_lock
        self._eye3 = np.eye(3, dtype=np.float64).ravel()
        self._zero3 = np.zeros(3, dtype=np.float64)

    @messages.handler
    def on_update(self, _event: messages.UpdateEvent) -> None:
        with self._trail_lock:
            snapshot = list(self._trail_sink[:MAX_WEB_TRAIL_GEOMS])
        geoms: list[mujoco.MjvGeom] = []
        for p0, p1, rgba, rad_m in snapshot:
            g = mujoco.MjvGeom()
            col = np.array(rgba, dtype=np.float32)
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, self._zero3, self._zero3, self._eye3, col)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, float(rad_m), p0, p1)
            # Flatten slightly vertically to sit cleanly on the paper
            g.size[2] = max(0.00015, g.size[2])
            geoms.append(g)
        self.viewer.extra_geoms = geoms


def simulate_web_viewer(
    scene: Scene,
    robot: str = "xarm7",
    robot_xml: str | Path | None = None,
    port: int = 8090,
    open_browser: bool = True,
    fast_mode: bool = True,
    max_strokes: int | None = None,
    seed: int = 1,
    max_seconds: float | None = None,
    hold_when_done: bool = True,
    stop_event: threading.Event | None = None,
) -> SimTelemetry:
    """Launch MuJoCo 4.1.0 native Filament WASM WebViewer and run live 500 Hz simulation."""
    t_wall0 = time.perf_counter()
    planned = _prepare_strokes(scene, max_strokes=max_strokes)
    model, layout = build_painting_scene(scene.spec, robot=robot, robot_xml=robot_xml, tex_max_dim=512)
    data = mujoco.MjData(model)
    ik = DLSBrushIK(model, layout)
    ik.reset_to_home(data)

    ctrl_hz = 100.0
    substeps = max(1, int(round((1.0 / ctrl_hz) / model.opt.timestep)))
    seq = PaintingSequencer(planned, layout, ctrl_hz=ctrl_hz, fast_mode=fast_mode)

    trail_sink: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], float]] = []
    trail_lock = threading.Lock()
    bridge = _ClosedLoopInkBridge(model, layout, seed=seed, trail_sink=trail_sink, trail_lock=trail_lock)
    ink_plugin = InkTrailViewerPlugin(trail_sink, trail_lock)

    cfg = viewer_protocol.ViewerConfig(
        title=f"心境水墨 · {scene.title or scene.spec.title}",
        gfx="web",
        http_port=int(port),
        open_browser=bool(open_browser),
    )

    sim_steps = 0
    err_sum = 0.0
    err_max = 0.0
    draw_err_sum = 0.0
    draw_err_max = 0.0
    draw_err_count = 0
    total_cmds = len(seq.commands)
    sync_every = 2  # ~50 Hz WebSocket sync to browser

    with launch_web.launch(cfg, plugins=[ink_plugin]) as handle:
        handle.set_model(model, data=data)
        cmd_idx = 0
        next_sync_t = time.perf_counter()

        while handle.is_running():
            if stop_event is not None and stop_event.is_set():
                break
            if max_seconds is not None and (time.perf_counter() - t_wall0) >= float(max_seconds):
                break

            if cmd_idx < total_cmds:
                cmd = seq.commands[cmd_idx]
                fpos, fax = ik.compute_ferrule_target(
                    cmd.tip_world,
                    tilt=cmd.tilt,
                    azimuth_deg=cmd.azimuth_deg,
                    press=cmd.press,
                    bristle_len_m=layout.bristle_length_m,
                )
                _, err_mm = ik.solve_ik_step(data, fpos, fax, phase=cmd.phase)
                err_sum += err_mm
                err_max = max(err_max, err_mm)
                if cmd.phase == "DRAW":
                    draw_err_sum += err_mm
                    draw_err_max = max(draw_err_max, err_mm)
                    draw_err_count += 1

                for _ in range(substeps):
                    mujoco.mj_step(model, data)
                    sim_steps += 1
                bridge.step_observe(data, cmd)
                cmd_idx += 1

                if (cmd_idx % sync_every == 0) or (cmd_idx == total_cmds):
                    handle.sync()
                    now = time.perf_counter()
                    sleep_dt = next_sync_t + (sync_every / ctrl_hz) - now
                    if sleep_dt > 0:
                        time.sleep(min(sleep_dt, 0.05))
                    next_sync_t = time.perf_counter()
            else:
                if not hold_when_done:
                    break
                handle.sync()
                time.sleep(0.05)

    return SimTelemetry(
        robot=layout.robot_kind,
        canvas_format=scene.spec.name,
        canvas_mm=[scene.spec.w_mm, scene.spec.h_mm],
        sim_steps=sim_steps,
        sim_time_s=round(sim_steps * model.opt.timestep, 2),
        strokes_planned=len(planned),
        strokes_drawn=len(bridge._drawn_strokes),
        washes=bridge.washes,
        dips=bridge.dips,
        air_ink_events=bridge.air_ink_events,
        mean_tracking_err_mm=round(
            (draw_err_sum / draw_err_count) if draw_err_count > 0 else (err_sum / max(1, max(1, cmd_idx))), 3
        ),
        max_tracking_err_mm=round(draw_err_max if draw_err_count > 0 else err_max, 3),
        max_contact_force_N=round(bridge.max_contact_force_n, 4),
        max_bristle_bend_deg=round(bridge.max_bristle_bend_deg, 2),
        elapsed_wall_s=round(time.perf_counter() - t_wall0, 2),
    )
