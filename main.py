"""Unified CLI entrypoint for Chinese ink physics simulation & robot trajectory export."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from composition import build_preset, make_bookmark_scene  # noqa: E402
from ink_engine import export_trajectory  # noqa: E402
from motifs import CAT_ZH, list_catalog  # noqa: E402
from studio import serve  # noqa: E402


def _resolve_ui_font(size: int = 28) -> ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/STKAITI.TTF"),
        Path("C:/Windows/Fonts/simkai.ttf"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("/usr/share/fonts/truetype/arphic-bkai00mp/bkai00mp.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"),
    ]
    for p in candidates:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def cmd_render(args: argparse.Namespace) -> None:
    scene = build_preset(args.preset, seed=args.seed, flat=args.flat, seal=args.seal)
    res = scene.plan_and_render(px_per_mm=args.px_per_mm, show_guides=args.guides, seed=args.seed)
    if res.validation_errors:
        raise RuntimeError(f"Validation failed: {res.validation_errors[0]}")
    out_img = res.canvas.save(args.out)
    print(
        f"[render] {scene.title} -> {out_img} | "
        f"strokes={res.stats.strokes_count}, washes={res.stats.wash_count}, "
        f"air={res.stats.air_before_mm}->{res.stats.air_after_mm}mm (-{res.stats.air_saved_pct}%)"
    )
    if args.export_json:
        export_trajectory(
            res.strokes,
            res.spec.to_safe_area(),
            res.stats,
            path=args.export_json,
            meta={"title": scene.title, "flat": args.flat, "seed": args.seed},
        )
        print(f"[export] trajectory -> {args.export_json}")


def cmd_bookmark(args: argparse.Namespace) -> None:
    scene = make_bookmark_scene(
        sky=args.sky,
        plant=args.plant,
        creature=args.creature,
        ground=args.ground,
        seed=args.seed,
        flat=args.flat,
        seal=args.seal,
    )
    res = scene.plan_and_render(px_per_mm=args.px_per_mm, show_guides=args.guides, seed=args.seed)
    if res.validation_errors:
        raise RuntimeError(f"Validation failed: {res.validation_errors[0]}")
    out_img = res.canvas.save(args.out)
    print(
        f"[bookmark] {scene.title} -> {out_img} | "
        f"strokes={res.stats.strokes_count}, washes={res.stats.wash_count}, "
        f"air={res.stats.air_before_mm}->{res.stats.air_after_mm}mm (-{res.stats.air_saved_pct}%)"
    )
    if args.export_json:
        export_trajectory(
            res.strokes,
            res.spec.to_safe_area(),
            res.stats,
            path=args.export_json,
            meta={"title": scene.title, "flat": args.flat, "seed": args.seed},
        )
        print(f"[export] trajectory -> {args.export_json}")


def cmd_catalog(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    font = _resolve_ui_font(30)
    cat = list_catalog()
    for cat_key, names in cat.items():
        tiles: list[Image.Image] = []
        for name in names:
            kw = {cat_key: name, "sky": None, "plant": None, "creature": None, "ground": None}
            kw[cat_key] = name
            scene = make_bookmark_scene(**kw, seed=args.seed, flat=args.flat)
            res = scene.plan_and_render(px_per_mm=8.0, show_guides=True, stamp_seal=False, seed=args.seed)
            rgb = res.canvas.render_rgb_u8()
            pil_bm = Image.fromarray(rgb)
            tile = Image.new("RGB", (pil_bm.width + 20, pil_bm.height + 54), "white")
            tile.paste(pil_bm, (10, 46))
            ImageDraw.Draw(tile).text((12, 8), f"{name} ({res.stats.strokes_count}笔)", font=font, fill=(40, 35, 30))
            tiles.append(tile)
        cols = 5
        w, h = tiles[0].size
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * w, rows * h), "white")
        for idx, t in enumerate(tiles):
            sheet.paste(t, ((idx % cols) * w, (idx // cols) * h))
        p = out_dir / f"catalog_{cat_key}.png"
        sheet.save(p)
        print(f"[catalog] {CAT_ZH[cat_key]} ({len(names)} items) -> {p}")


def cmd_serve(args: argparse.Namespace) -> None:
    srv = serve(host=args.host, port=args.port)
    print(f"Studio server running at http://{args.host}:{args.port}/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        srv.server_close()


def cmd_bench(_args: argparse.Namespace) -> None:
    cases = [
        ("bookmark_wet", make_bookmark_scene("夕阳", "竹", "燕子", "小舟", seed=1, flat=False), None),
        ("bookmark_flat", make_bookmark_scene("夕阳", "竹", "燕子", "小舟", seed=1, flat=True), None),
        ("square_220x220", build_preset("square", seed=1, flat=False), 7.0),
        ("scroll_v_180x360", build_preset("scroll_v", seed=1, flat=False), 6.0),
        ("scroll_h_380x150", build_preset("scroll_h", seed=1, flat=False), 6.0),
    ]
    for label, scene, px in cases:
        t0 = time.perf_counter()
        res = scene.plan_and_render(px_per_mm=px, show_guides=False, seed=1)
        dt = time.perf_counter() - t0
        assert not res.validation_errors, f"{label}: {res.validation_errors}"
        print(
            f"[bench] {label:18s} | {res.canvas.W}x{res.canvas.H}px | "
            f"strokes={res.stats.strokes_count:3d} | plan={res.stats.plan_elapsed_ms:5.1f}ms | "
            f"render_total={dt:.3f}s | air_saved=-{res.stats.air_saved_pct}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chinese Ink Painting Physics & Robot Trajectory Engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ren = sub.add_parser("render", help="Render a preset large-scale or bookmark composition")
    p_ren.add_argument("--preset", default="scroll_v", help="bookmark_classic | square | scroll_v | scroll_h")
    p_ren.add_argument("--seed", type=int, default=1)
    p_ren.add_argument("--flat", action="store_true", help="Single undiluted concentration mode")
    p_ren.add_argument("--seal", default=None, help="Optional seal name from assets/seals")
    p_ren.add_argument("--guides", action="store_true")
    p_ren.add_argument("--px-per-mm", type=float, default=None)
    p_ren.add_argument("--out", default="out/render.png")
    p_ren.add_argument("--export-json", default=None)
    p_ren.set_defaults(func=cmd_render)

    p_bm = sub.add_parser("bookmark", help="Render a custom 4-element bookmark")
    p_bm.add_argument("sky")
    p_bm.add_argument("plant")
    p_bm.add_argument("creature")
    p_bm.add_argument("ground")
    p_bm.add_argument("--seed", type=int, default=1)
    p_bm.add_argument("--flat", action="store_true")
    p_bm.add_argument("--seal", default=None)
    p_bm.add_argument("--guides", action="store_true")
    p_bm.add_argument("--px-per-mm", type=float, default=None)
    p_bm.add_argument("--out", default="out/bookmark.png")
    p_bm.add_argument("--export-json", default=None)
    p_bm.set_defaults(func=cmd_bookmark)

    p_cat = sub.add_parser("catalog", help="Render contact sheets for all 33 motifs")
    p_cat.add_argument("--seed", type=int, default=1)
    p_cat.add_argument("--flat", action="store_true")
    p_cat.add_argument("--out", default="out/catalog")
    p_cat.set_defaults(func=cmd_catalog)

    p_srv = sub.add_parser("serve", help="Start local preview & trajectory replay studio")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.set_defaults(func=cmd_serve)

    p_b = sub.add_parser("bench", help="Benchmark bookmark and large scroll rendering performance")
    p_b.set_defaults(func=cmd_bench)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
