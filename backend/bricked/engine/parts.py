"""LEGO colours and pieces that can actually be bought, from ``parts.json``."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

BRICK_HEIGHT = 1.2          # in studs
PLATE_HEIGHT = 0.4
STUD_MM = 8.0


@lru_cache(maxsize=1)
def catalogue() -> dict:
    return json.loads((Path(__file__).parent / "parts.json").read_text())


@lru_cache(maxsize=1)
def colours() -> list[dict]:
    return catalogue()["colours"]


@lru_cache(maxsize=1)
def palette_rgb() -> np.ndarray:
    return np.array([[int(c["hex"][i:i + 2], 16) for i in (1, 3, 5)] for c in colours()], np.uint8)


@lru_cache(maxsize=1)
def palette_lab() -> np.ndarray:
    return to_lab(palette_rgb())


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 sRGB (n, 3) to CIELAB."""
    return cv2.cvtColor((np.asarray(rgb, np.float32) / 255).reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0]


def difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """CIEDE2000 colour difference between LAB arrays (broadcasting)."""
    L1, a1, b1 = np.moveaxis(np.asarray(a, np.float64), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(b, np.float64), -1, 0)
    mean_c = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(mean_c ** 7 / (mean_c ** 7 + 25.0 ** 7)))
    a1, a2 = a1 * (1 + g), a2 * (1 + g)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    dh = (h2 - h1 + 180) % 360 - 180
    grey = c1 * c2 == 0
    dh = np.where(grey, 0, dh)
    dL, dC, dH = L2 - L1, c2 - c1, 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh / 2))
    L, C = (L1 + L2) / 2, (c1 + c2) / 2
    h = np.where(grey, h1 + h2, (h1 + dh / 2) % 360)
    t = (1 - 0.17 * np.cos(np.radians(h - 30)) + 0.24 * np.cos(np.radians(2 * h))
         + 0.32 * np.cos(np.radians(3 * h + 6)) - 0.20 * np.cos(np.radians(4 * h - 63)))
    sL = 1 + 0.015 * (L - 50) ** 2 / np.sqrt(20 + (L - 50) ** 2)
    sC, sH = 1 + 0.045 * C, 1 + 0.015 * C * t
    rot = -2 * np.sqrt(C ** 7 / (C ** 7 + 25.0 ** 7)) * np.sin(np.radians(60 * np.exp(-((h - 275) / 25) ** 2)))
    return np.sqrt((dL / sL) ** 2 + (dC / sC) ** 2 + (dH / sH) ** 2 + rot * (dC / sC) * (dH / sH))
