"""Declarative multi-layer scene composition, robot trajectory planning, and rendering."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from ink_engine import (
    BrushStroke,
    ExecutionStats,
    XuanCanvas,
    guard_strokes,
    plan_execution,
    validate_strokes,
)
from motifs import MotifStyle, Transform2D, generate_motif, root_to_y

from .canvas_spec import CanvasSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
SEALS_DIR = REPO_ROOT / "assets" / "seals"


def available_seals() -> list[str]:
    """Return sorted stems of available real carved seal PNG files."""
    if not SEALS_DIR.is_dir():
        return []
    return sorted(p.stem for p in SEALS_DIR.glob("*.png"))


@dataclass(frozen=True)
class Placement:
    """Single motif placement inside a multi-motif painting scene."""

    cat: str
    name: str
    x: float
    y: float
    scale_x: float = 1.0
    scale_y: float = 1.0
    rot_deg: float = 0.0
    flip_x: bool = False
    seed: int = 0
    layer: int = 1
    style: MotifStyle | None = None
    grounded_y: float | None = None
    press_scale: float | None = None
    reach_scale: float | None = None


@dataclass
class RenderResult:
    canvas: XuanCanvas
    strokes: list[BrushStroke]
    stats: ExecutionStats
    validation_errors: list[str]
    spec: CanvasSpec


@dataclass
class Scene:
    """Complete painting scene specification across any physical canvas format."""

    spec: CanvasSpec
    placements: list[Placement] = field(default_factory=list)
    flat: bool = False
    seal_name: str | None = None
    seal_pos_mm: tuple[float, float, float] | None = None   # (x, y, size_mm)
    preserve_layer: bool = False
    title: str = ""

    def build_strokes(self) -> list[BrushStroke]:
        """Generate, transform, ground, and safety-guard all motif strokes."""
        area = self.spec.to_safe_area()
        all_strokes: list[BrushStroke] = []
        for pl in self.placements:
            base_style = pl.style or MotifStyle(flat=self.flat)
            if base_style.flat != self.flat:
                base_style = MotifStyle(
                    flat=self.flat,
                    paint_override=base_style.paint_override,
                    wind=base_style.wind,
                    detail_scale=base_style.detail_scale,
                    sway=base_style.sway,
                    skip=base_style.skip,
                    dot_scale=base_style.dot_scale,
                    spread=base_style.spread,
                    small=base_style.small,
                )
            local = generate_motif(pl.cat, pl.name, seed=pl.seed, style=base_style)
            xform = Transform2D(
                x=pl.x,
                y=pl.y,
                scale_x=pl.scale_x,
                scale_y=pl.scale_y,
                rot_deg=pl.rot_deg,
                flip_x=pl.flip_x,
            )
            placed = xform.apply_strokes(
                local,
                press_scale=pl.press_scale,
                reach_scale=pl.reach_scale,
                layer=pl.layer,
            )
            if pl.grounded_y is not None:
                placed = root_to_y(placed, target_bottom_y=pl.grounded_y)
            all_strokes.extend(placed)

        return guard_strokes(all_strokes, area)

    def plan_and_render(
        self,
        px_per_mm: float | None = None,
        show_guides: bool = False,
        stamp_seal: bool = True,
        seed: int = 1,
        clamp_guide: bool = False,
    ) -> RenderResult:
        """Plan robot-safe execution sequence, validate bounds, and physically render."""
        area = self.spec.to_safe_area()
        raw = self.build_strokes()
        planned, stats = plan_execution(
            raw,
            start_xy=self.spec.start_xy(),
            flat=self.flat,
            preserve_layer=self.preserve_layer,
        )
        errors = validate_strokes(planned, area)

        px = float(px_per_mm or self.spec.default_px_per_mm)
        cv = XuanCanvas(self.spec.w_mm, self.spec.h_mm, px_per_mm=px, seed=seed)
        for st in planned:
            cv.paint(st)
        cv.dry_all()

        if stamp_seal and self.seal_name:
            seal_path = SEALS_DIR / f"{self.seal_name}.png"
            if seal_path.is_file():
                if self.seal_pos_mm is not None:
                    sx, sy, ssz = self.seal_pos_mm
                else:
                    x0, y0, x1, y1 = self.spec.safe_box()
                    ssz = min(14.0, max(6.0, self.spec.w_mm * 0.08))
                    sx, sy = x0 + 2.0, y1 - ssz - 2.0
                cv.stamp_seal(seal_path, sx, sy, ssz)

        if show_guides:
            cv.draw_guides(
                box_mm=self.spec.safe_box(),
                hole=self.spec.hole,
                clamp_mm=self.spec.clamp_mm if clamp_guide else 0.0,
            )

        return RenderResult(
            canvas=cv,
            strokes=planned,
            stats=stats,
            validation_errors=errors,
            spec=self.spec,
        )
