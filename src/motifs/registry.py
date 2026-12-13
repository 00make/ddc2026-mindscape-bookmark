"""Unified registry for all 33 Chinese painting motifs (with Simplified & Traditional aliases)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ink_engine.brush import BrushStroke
from .base import MotifStyle, Transform2D
from .creatures import cr_butterfly, cr_crane, cr_dragonfly, cr_firefly, cr_fish, cr_flock, cr_swallows
from .ground import g_boat, g_bridge, g_hut, g_lantern, g_pavilion, g_ripples, g_rock, g_teaset, g_umbrella
from .plants import (
    plant_bamboo,
    plant_chrys,
    plant_lotus,
    plant_orchid,
    plant_pine,
    plant_plum,
    plant_reed,
    plant_willow,
    plant_wisteria,
)
from .sky import sky_clouds, sky_crescent, sky_dawn, sky_moon, sky_rainbow, sky_rain, sky_stars, sky_sunset

MotifFn = Callable[[np.random.Generator, MotifStyle], list[BrushStroke]]


@dataclass(frozen=True)
class MotifEntry:
    cat: str
    name: str
    aliases: tuple[str, ...]
    fn: MotifFn
    anchor_type: str  # "center", "root", "top", "bottom"


MOTIF_ENTRIES: list[MotifEntry] = [
    # Sky (8)
    MotifEntry("sky", "夕阳", ("夕陽",), sky_sunset, "center"),
    MotifEntry("sky", "明月", (), sky_moon, "center"),
    MotifEntry("sky", "流云", ("流雲",), sky_clouds, "center"),
    MotifEntry("sky", "朝霞", (), sky_dawn, "center"),
    MotifEntry("sky", "新月", (), sky_crescent, "center"),
    MotifEntry("sky", "星斗", (), sky_stars, "center"),
    MotifEntry("sky", "细雨", ("細雨",), sky_rain, "center"),
    MotifEntry("sky", "虹", (), sky_rainbow, "center"),
    # Plants (9)
    MotifEntry("plant", "竹", (), plant_bamboo, "root"),
    MotifEntry("plant", "兰", ("蘭",), plant_orchid, "root"),
    MotifEntry("plant", "梅", (), plant_plum, "root"),
    MotifEntry("plant", "芦苇", ("蘆葦",), plant_reed, "root"),
    MotifEntry("plant", "柳", (), plant_willow, "top"),
    MotifEntry("plant", "松", (), plant_pine, "root"),
    MotifEntry("plant", "荷", (), plant_lotus, "root"),
    MotifEntry("plant", "紫藤", (), plant_wisteria, "top"),
    MotifEntry("plant", "菊", (), plant_chrys, "root"),
    # Creatures (7)
    MotifEntry("creature", "燕子", (), cr_swallows, "center"),
    MotifEntry("creature", "红蜻蜓", ("紅蜻蜓",), cr_dragonfly, "center"),
    MotifEntry("creature", "蝴蝶", (), cr_butterfly, "center"),
    MotifEntry("creature", "归鸟", ("歸鳥",), cr_flock, "center"),
    MotifEntry("creature", "游鱼", ("游魚",), cr_fish, "center"),
    MotifEntry("creature", "鹤", ("鶴",), cr_crane, "center"),
    MotifEntry("creature", "萤火", ("螢火",), cr_firefly, "center"),
    # Ground (9)
    MotifEntry("ground", "石", (), g_rock, "bottom"),
    MotifEntry("ground", "小亭", (), g_pavilion, "bottom"),
    MotifEntry("ground", "小舟", (), g_boat, "bottom"),
    MotifEntry("ground", "茶具", (), g_teaset, "bottom"),
    MotifEntry("ground", "灯笼", ("燈籠",), g_lantern, "bottom"),
    MotifEntry("ground", "涟漪", ("漣漪",), g_ripples, "bottom"),
    MotifEntry("ground", "小桥", ("小橋",), g_bridge, "bottom"),
    MotifEntry("ground", "油纸伞", ("油紙傘",), g_umbrella, "bottom"),
    MotifEntry("ground", "茅屋", (), g_hut, "bottom"),
]

CAT_ZH: dict[str, str] = {"sky": "天色", "plant": "植物", "creature": "小生灵", "ground": "地景"}

_BY_KEY: dict[tuple[str, str], MotifEntry] = {}
for _e in MOTIF_ENTRIES:
    _BY_KEY[(_e.cat, _e.name)] = _e
    for _al in _e.aliases:
        _BY_KEY[(_e.cat, _al)] = _e


def get_motif(cat: str, name: str) -> MotifEntry:
    """Lookup motif entry by category and Simplified/Traditional name."""
    key = (cat.strip().lower(), name.strip())
    if key not in _BY_KEY:
        raise KeyError(f"Unknown motif: cat={cat!r}, name={name!r}")
    return _BY_KEY[key]


def list_catalog() -> dict[str, list[str]]:
    """Return canonical Simplified names grouped by category."""
    out: dict[str, list[str]] = {"sky": [], "plant": [], "creature": [], "ground": []}
    for e in MOTIF_ENTRIES:
        out[e.cat].append(e.name)
    return out


def generate_motif(
    cat: str,
    name: str,
    seed: int = 0,
    style: MotifStyle | None = None,
    transform: Transform2D | None = None,
) -> list[BrushStroke]:
    """Generate strokes for a single motif in local (or transformed) coordinates."""
    entry = get_motif(cat, name)
    st = style or MotifStyle()
    rng = np.random.default_rng(int(seed))
    strokes = entry.fn(rng, st)
    if st.flat:
        for s in strokes:
            s.tone = "dense"
            s.water = 0.0
    if transform is not None:
        strokes = transform.apply_strokes(strokes)
    return strokes
