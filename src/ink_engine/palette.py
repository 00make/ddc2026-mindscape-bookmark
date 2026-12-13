"""Traditional Chinese painting & watercolor pigment catalog.

Maintains strict compatibility with the 6-color real-robot transparent dye order
(`lemon -> scarlet -> sky -> violet -> bronze -> sepia`) while extending the
palette with classic mineral/plant pigments (`gamboge`, `cinnabar`, `rouge`,
`ochre`, `malachite`, `azurite`, `indigo`, `ink`) and five-tone ink density.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pigment:
    """Definition of a painting pigment in linear RGB [0, 1]."""

    key: str
    name_zh: str
    rgb: tuple[float, float, float]
    opacity: float        # < 0.5: transparent dye; >= 0.5: mineral semi-opaque
    granulation: float    # 0..1 paper-grain settling tendency
    order: int            # Wash-free light-to-dark sequence rank


PIGMENTS: dict[str, Pigment] = {
    # ---- Core 6-color robot watercolor palette (strictly ordered light -> dark)
    "lemon":     Pigment("lemon",     "柠檬黄",   (0.99, 0.88, 0.16), 0.10, 0.08, 10),
    "gamboge":   Pigment("gamboge",   "藤黄",     (0.94, 0.72, 0.12), 0.18, 0.12, 15),
    "scarlet":   Pigment("scarlet",   "猩红",     (0.87, 0.17, 0.12), 0.14, 0.12, 20),
    "cinnabar":  Pigment("cinnabar",  "朱砂",     (0.84, 0.24, 0.16), 0.78, 0.45, 24),
    "rouge":     Pigment("rouge",     "胭脂",     (0.68, 0.14, 0.24), 0.20, 0.15, 28),
    "ochre":     Pigment("ochre",     "赭石",     (0.66, 0.38, 0.20), 0.38, 0.35, 32),
    "sky":       Pigment("sky",       "天蓝青",   (0.08, 0.60, 0.84), 0.12, 0.12, 36),
    "malachite": Pigment("malachite", "石绿",     (0.24, 0.58, 0.42), 0.75, 0.50, 42),
    "azurite":   Pigment("azurite",   "石青",     (0.16, 0.36, 0.64), 0.72, 0.52, 46),
    "violet":    Pigment("violet",    "紫群青",   (0.30, 0.25, 0.64), 0.16, 0.22, 50),
    "bronze":    Pigment("bronze",    "青铜绿",   (0.40, 0.47, 0.17), 0.16, 0.22, 56),
    "indigo":    Pigment("indigo",    "花青",     (0.14, 0.23, 0.36), 0.24, 0.28, 62),
    "sepia":     Pigment("sepia",     "深乌贼墨", (0.25, 0.18, 0.13), 0.22, 0.30, 70),
    "ink":       Pigment("ink",       "松烟墨",   (0.10, 0.10, 0.11), 0.25, 0.35, 80),
}

# Canonical light-to-dark paint ordering
PAINT_ORDER: list[str] = [p.key for p in sorted(PIGMENTS.values(), key=lambda x: x.order)]
ROBOT_6_PAINTS: tuple[str, ...] = ("lemon", "scarlet", "sky", "violet", "bronze", "sepia")

# Ink / dilution densities (雾/清 -> 极淡 -> 淡 -> 浅中 -> 中 -> 浓 -> 焦)
TONE_DENSITY: dict[str, float] = {
    "mist":    0.07,
    "clear":   0.13,
    "faint":   0.22,
    "pale":    0.36,
    "soft":    0.50,
    "mid":     0.66,
    "dense":   0.88,
    "charred": 1.00,
}

TONE_ORDER: dict[str, int] = {
    "mist": 0,
    "clear": 1,
    "faint": 2,
    "pale": 3,
    "soft": 4,
    "mid": 5,
    "dense": 6,
    "charred": 7,
}


def get_pigment(key: str) -> Pigment:
    """Return Pigment by key, raising KeyError if unknown."""
    if key not in PIGMENTS:
        raise KeyError(f"Unknown pigment: {key!r}")
    return PIGMENTS[key]


def paint_rank(key: str) -> int:
    """Return light-to-dark sort rank for a pigment key."""
    return PIGMENTS[key].order if key in PIGMENTS else 999


def tone_rank(key: str) -> int:
    """Return dilution sort rank (light -> dark) for a tone key."""
    return TONE_ORDER.get(key, 99)


def tone_density(key: str) -> float:
    """Return optical density [0, 1] for a tone key."""
    return TONE_DENSITY.get(key, 0.92)
