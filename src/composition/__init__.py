"""Multi-format composition specs, scene graph, and presets."""
from .canvas_spec import (
    BOOKMARK,
    CANVAS_SPECS,
    FOUR_CHI_QUARTER,
    SCROLL_H,
    SCROLL_V,
    SQUARE,
    CanvasSpec,
    get_canvas_spec,
)
from .presets import (
    PRESET_FACTORIES,
    BookmarkScene,
    build_preset,
    make_bookmark_scene,
    make_scroll_horizontal_scene,
    make_scroll_vertical_scene,
    make_square_scene,
)
from .scene import Placement, RenderResult, Scene, available_seals

__all__ = [
    "BOOKMARK",
    "CANVAS_SPECS",
    "FOUR_CHI_QUARTER",
    "SCROLL_H",
    "SCROLL_V",
    "SQUARE",
    "CanvasSpec",
    "get_canvas_spec",
    "PRESET_FACTORIES",
    "BookmarkScene",
    "build_preset",
    "make_bookmark_scene",
    "make_scroll_horizontal_scene",
    "make_scroll_vertical_scene",
    "make_square_scene",
    "Placement",
    "RenderResult",
    "Scene",
    "available_seals",
]
