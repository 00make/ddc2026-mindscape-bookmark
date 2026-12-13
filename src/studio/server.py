"""Minimal local HTTP studio server for Chinese ink simulation & robot trajectory export."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from composition import (  # noqa: E402
    CANVAS_SPECS,
    PRESET_FACTORIES,
    available_seals,
    build_preset,
    make_bookmark_scene,
)
from ink_engine import PIGMENTS, brush_width, export_trajectory  # noqa: E402
from motifs import CAT_ZH, list_catalog  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
SIM_CACHE_DIR = Path(tempfile.gettempdir()) / "mindscape_sim_cache"

_CACHE_LOCK = threading.Lock()
_RENDER_CACHE: dict[str, dict] = {}
_SIM_CACHE: dict[str, dict] = {}
_MAX_CACHE = 64

_WEB_LOCK = threading.Lock()
_WEB_STOP: threading.Event | None = None
_WEB_THREAD: threading.Thread | None = None


def _strokes_preview_payload(strokes) -> list[dict]:
    """Compact per-stroke vector preview for HTML5 Canvas playback + air-travel inspection."""
    out = []
    for st in strokes:
        pts = st.pts
        # Downsample very dense curves slightly for snappy browser replay while keeping endpoints
        if len(pts) > 28:
            step = max(1, len(pts) // 24)
            idxs = list(range(0, len(pts) - 1, step)) + [len(pts) - 1]
        else:
            idxs = list(range(len(pts)))
        p_rgb = [int(round(c * 255)) for c in PIGMENTS[st.paint].rgb]
        out.append({
            "p": st.paint,
            "rgb": p_rgb,
            "t": st.tone,
            "d": 1 if st.dip else 0,
            "w_b": 1 if st.wash_before else 0,
            "tilt": round(st.max_tilt(), 2),
            "pts": [[round(pts[i][0], 2), round(pts[i][1], 2)] for i in idxs],
            "w": [round(brush_width(st.press[i]), 2) for i in idxs],
        })
    return out


def render_request(payload: dict) -> dict:
    """Render a preset or custom bookmark combination and cache PNG + trajectory JSON."""
    mode_kind = str(payload.get("kind", "bookmark")).strip().lower()
    seed = int(payload.get("seed", 1))
    flat = bool(payload.get("flat", False))
    seal = payload.get("seal") or None
    show_guides = bool(payload.get("guides", False))
    px_per_mm = payload.get("px_per_mm")
    px_per_mm = float(px_per_mm) if px_per_mm else None

    cache_key = hashlib.md5(
        json.dumps(
            {
                "kind": mode_kind,
                "preset": payload.get("preset"),
                "picks": payload.get("picks"),
                "seed": seed,
                "flat": flat,
                "seal": seal,
                "guides": show_guides,
                "px_per_mm": px_per_mm,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:16]

    with _CACHE_LOCK:
        cached = _RENDER_CACHE.get(cache_key)
        if cached is not None:
            return cached["meta"]

    if mode_kind == "preset":
        preset_name = str(payload.get("preset", "scroll_v"))
        scene = build_preset(preset_name, seed=seed, flat=flat, seal=seal)
    else:
        picks = payload.get("picks") or {}
        scene = make_bookmark_scene(
            sky=picks.get("sky"),
            plant=picks.get("plant"),
            creature=picks.get("creature"),
            ground=picks.get("ground"),
            seed=seed,
            flat=flat,
            seal=seal,
        )

    res = scene.plan_and_render(px_per_mm=px_per_mm, show_guides=show_guides, stamp_seal=True, seed=seed)
    png_bytes = res.canvas.encode_png()
    traj = export_trajectory(
        res.strokes,
        res.spec.to_safe_area(),
        res.stats,
        meta={"title": scene.title, "flat": flat, "seed": seed, "seal": seal},
    )
    traj_bytes = json.dumps(traj, ensure_ascii=False, indent=2).encode("utf-8")

    meta = {
        "ok": True,
        "render_id": cache_key,
        "title": scene.title,
        "format": res.spec.name,
        "format_title": res.spec.title,
        "canvas_mm": [res.spec.w_mm, res.spec.h_mm],
        "safe_box_mm": list(res.spec.safe_box()),
        "image_url": f"/api/render/{cache_key}.png",
        "export_url": f"/api/export/{cache_key}.json",
        "stats": res.stats.to_dict(),
        "validation_errors": res.validation_errors,
        "strokes_preview": _strokes_preview_payload(res.strokes),
    }

    with _CACHE_LOCK:
        _RENDER_CACHE[cache_key] = {
            "png": png_bytes,
            "json": traj_bytes,
            "meta": meta,
            "scene": scene,
            "seed": seed,
        }
        while len(_RENDER_CACHE) > _MAX_CACHE:
            oldest = next(iter(_RENDER_CACHE))
            _RENDER_CACHE.pop(oldest, None)

    return meta


def sim_record_request(payload: dict) -> dict:
    """Run 500 Hz MuJoCo simulation for a cached `render_id` and encode MP4."""
    from sim_mujoco import simulate_to_video

    rid = str(payload.get("render_id", "")).strip()
    robot = str(payload.get("robot", "xarm7")).strip()
    camera = str(payload.get("camera", "desk_hero")).strip()
    max_strokes = payload.get("max_strokes")
    max_strokes = int(max_strokes) if max_strokes else None

    with _CACHE_LOCK:
        entry = _RENDER_CACHE.get(rid)
    if not entry:
        raise KeyError("render_id not found; please render first")

    sim_key = f"{rid}_{robot}_{camera}_{max_strokes or 'all'}"
    with _CACHE_LOCK:
        cached_sim = _SIM_CACHE.get(sim_key)
        if cached_sim is not None:
            return cached_sim["meta"]

    SIM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = SIM_CACHE_DIR / f"{sim_key}.mp4"
    telem, paper_png, _ = simulate_to_video(
        entry["scene"],
        out_mp4=out_mp4,
        robot=robot,
        camera=camera,
        width=800,
        height=450,
        fps=24,
        fast_mode=True,
        max_strokes=max_strokes,
        seed=int(entry["seed"]),
    )
    meta = {
        "ok": True,
        "sim_id": sim_key,
        "video_url": f"/api/sim/{sim_key}.mp4",
        "paper_url": f"/api/sim/{sim_key}_paper.png",
        "telemetry": telem.to_dict(),
    }
    with _CACHE_LOCK:
        _SIM_CACHE[sim_key] = {
            "mp4": out_mp4.read_bytes(),
            "paper_png": paper_png.read_bytes(),
            "meta": meta,
        }
    return meta


def sim_web_request(payload: dict) -> dict:
    """Launch MuJoCo 4.1.0 native Filament WebViewer in background for a cached `render_id`."""
    global _WEB_STOP, _WEB_THREAD
    from sim_mujoco import simulate_web_viewer

    rid = str(payload.get("render_id", "")).strip()
    robot = str(payload.get("robot", "xarm7")).strip()
    port = int(payload.get("port", 8090))

    with _CACHE_LOCK:
        entry = _RENDER_CACHE.get(rid)
    if not entry:
        raise KeyError("render_id not found; please render first")

    with _WEB_LOCK:
        if _WEB_STOP is not None:
            _WEB_STOP.set()
        if _WEB_THREAD is not None and _WEB_THREAD.is_alive():
            _WEB_THREAD.join(timeout=3.0)

        stop_ev = threading.Event()
        _WEB_STOP = stop_ev
        scene = entry["scene"]
        seed = int(entry["seed"])

        def _bg() -> None:
            try:
                simulate_web_viewer(
                    scene,
                    robot=robot,
                    port=port,
                    open_browser=False,
                    fast_mode=True,
                    seed=seed,
                    hold_when_done=True,
                    stop_event=stop_ev,
                )
            except Exception as exc:
                print(f"[sim-web] stopped: {exc}", flush=True)

        th = threading.Thread(target=_bg, daemon=True)
        _WEB_THREAD = th
        th.start()

    # Wait briefly for WebViewer HTTP port to become ready
    url = f"http://127.0.0.1:{port}/"
    for _ in range(30):
        try:
            with urllib.request.urlopen(url, timeout=0.4) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.15)
    return {"ok": True, "url": url}


def catalog_payload() -> dict:
    return {
        "catalog": list_catalog(),
        "cat_zh": CAT_ZH,
        "formats": {k: {"name": v.name, "title": v.title, "w_mm": v.w_mm, "h_mm": v.h_mm} for k, v in CANVAS_SPECS.items()},
        "presets": {k: {"name": k, "title": title} for k, (title, _) in PRESET_FACTORIES.items()},
        "seals": available_seals(),
    }


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes | dict | list, ctype: str = "application/json; charset=utf-8") -> None:
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/" or path == "/index.html":
            index_file = STATIC_DIR / "index.html"
            return self._send(200, index_file.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/catalog":
            return self._send(200, catalog_payload())
        if path.startswith("/api/render/") and path.endswith(".png"):
            rid = path.split("/")[-1][:-4]
            with _CACHE_LOCK:
                entry = _RENDER_CACHE.get(rid)
            if entry:
                return self._send(200, entry["png"], "image/png")
            return self._send(404, {"error": "render not found"})
        if path.startswith("/api/export/") and path.endswith(".json"):
            rid = path.split("/")[-1][:-5]
            with _CACHE_LOCK:
                entry = _RENDER_CACHE.get(rid)
            if entry:
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="trajectory_{rid}.json"')
                self.send_header("Content-Length", str(len(entry["json"])))
                self.end_headers()
                self.wfile.write(entry["json"])
                return
            return self._send(404, {"error": "export not found"})
        if path.startswith("/api/sim/") and path.endswith("_paper.png"):
            sid = path.split("/")[-1][:-10]
            with _CACHE_LOCK:
                entry = _SIM_CACHE.get(sid)
            if entry:
                return self._send(200, entry["paper_png"], "image/png")
            return self._send(404, {"error": "sim paper not found"})
        if path.startswith("/api/sim/") and path.endswith(".mp4"):
            sid = path.split("/")[-1][:-4]
            with _CACHE_LOCK:
                entry = _SIM_CACHE.get(sid)
            if entry:
                return self._send(200, entry["mp4"], "video/mp4")
            return self._send(404, {"error": "sim video not found"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        n = int(self.headers.get("Content-Length") or 0)
        data = json.loads(self.rfile.read(n) or b"{}")
        if path == "/api/render":
            try:
                return self._send(200, render_request(data))
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        if path == "/api/sim/record":
            try:
                return self._send(200, sim_record_request(data))
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        if path == "/api/sim/web":
            try:
                return self._send(200, sim_web_request(data))
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        self._send(404, {"error": "not found"})


def serve(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, int(port)), StudioHandler)
    return srv
