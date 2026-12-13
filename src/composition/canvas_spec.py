"""Multi-format physical canvas specifications (bookmark, square, vertical/horizontal scroll)."""
from __future__ import annotations

from dataclasses import dataclass

from ink_engine.constraints import SafeCanvasArea


@dataclass(frozen=True)
class CanvasSpec:
    """Physical paper format and safe painting margins (all lengths in mm)."""

    name: str
    title: str
    w_mm: float
    h_mm: float
    pad_side: float
    pad_top: float
    pad_bottom: float
    clamp_mm: float = 0.0
    hole: tuple[float, float, float] | None = None
    default_px_per_mm: float = 10.0

    def safe_box(self) -> tuple[float, float, float, float]:
        return (self.pad_side, self.pad_top, self.w_mm - self.pad_side, self.h_mm - self.pad_bottom)

    def start_xy(self) -> tuple[float, float]:
        return (self.w_mm * 0.5, max(self.pad_top + 5.0, self.h_mm - max(8.0, self.pad_bottom)))

    def to_safe_area(self) -> SafeCanvasArea:
        return SafeCanvasArea(
            w_mm=self.w_mm,
            h_mm=self.h_mm,
            box_mm=self.safe_box(),
            hole=self.hole,
            clamp_mm=self.clamp_mm,
        )


BOOKMARK = CanvasSpec(
    name="bookmark",
    title="书签 (54.5×173 mm)",
    w_mm=54.5,
    h_mm=173.0,
    pad_side=5.0,
    pad_top=14.0,
    pad_bottom=15.0,
    clamp_mm=15.0,
    hole=(27.25, 6.5, 5.5),
    default_px_per_mm=16.0,
)

SQUARE = CanvasSpec(
    name="square",
    title="斗方 (220×220 mm)",
    w_mm=220.0,
    h_mm=220.0,
    pad_side=16.0,
    pad_top=16.0,
    pad_bottom=16.0,
    clamp_mm=0.0,
    hole=None,
    default_px_per_mm=7.0,
)

SCROLL_V = CanvasSpec(
    name="scroll_v",
    title="立轴 (180×360 mm)",
    w_mm=180.0,
    h_mm=360.0,
    pad_side=16.0,
    pad_top=22.0,
    pad_bottom=22.0,
    clamp_mm=0.0,
    hole=None,
    default_px_per_mm=6.0,
)

SCROLL_H = CanvasSpec(
    name="scroll_h",
    title="横幅手卷 (380×150 mm)",
    w_mm=380.0,
    h_mm=150.0,
    pad_side=20.0,
    pad_top=14.0,
    pad_bottom=14.0,
    clamp_mm=0.0,
    hole=None,
    default_px_per_mm=6.0,
)

FOUR_CHI_QUARTER = CanvasSpec(
    name="four_chi_4",
    title="四尺四开横幅 (690×340 mm)",
    w_mm=690.0,
    h_mm=340.0,
    pad_side=16.0,
    pad_top=14.0,
    pad_bottom=14.0,
    clamp_mm=0.0,
    hole=None,
    default_px_per_mm=3.0,
)

CANVAS_SPECS: dict[str, CanvasSpec] = {
    BOOKMARK.name: BOOKMARK,
    SQUARE.name: SQUARE,
    SCROLL_V.name: SCROLL_V,
    SCROLL_H.name: SCROLL_H,
    FOUR_CHI_QUARTER.name: FOUR_CHI_QUARTER,
}


def get_canvas_spec(name: str) -> CanvasSpec:
    key = name.strip().lower()
    if key not in CANVAS_SPECS:
        raise KeyError(f"Unknown canvas spec: {name!r}")
    return CANVAS_SPECS[key]
