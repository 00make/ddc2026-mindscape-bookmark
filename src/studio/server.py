"""Minimal local HTTP studio server for Chinese ink simulation & robot trajectory export."""
from __future__ import annotations

import hashlib
import json
import sys
import threading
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

_CACHE_LOCK = threading.Lock()
_RENDER_CACHE: dict[str, dict] = {}
_MAX_CACHE = 64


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
        _RENDER_CACHE[cache_key] = {"png": png_bytes, "json": traj_bytes, "meta": meta}
        while len(_RENDER_CACHE) > _MAX_CACHE:
            oldest = next(iter(_RENDER_CACHE))
            _RENDER_CACHE.pop(oldest, None)

    return meta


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
        self._send(404, {"error": "not found"})


def serve(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, int(port)), StudioHandler)
    return srv
