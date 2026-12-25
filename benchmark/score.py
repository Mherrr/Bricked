"""How close a result is to the real object. Used for both the old and the new version."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

GRID = 64


def _fit(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Scale points so that their box is centred and its longest side runs from -1 to 1."""
    return (points - (lo + hi) / 2) / ((hi - lo).max() / 2 + 1e-9)


def _grid(points: np.ndarray) -> np.ndarray:
    g = np.zeros((GRID,) * 3, bool)
    g[tuple(np.clip(((points + 1) / 2 * GRID).astype(int), 0, GRID - 1).T)] = True
    return g


def overlap(points: np.ndarray, truth: np.ndarray) -> float:
    """Shared volume divided by total volume (IoU), after scaling both to the same box.

    ``points`` are positions inside the result, at least 64 to its longest side.
    """
    if len(points) < 8:
        return 0.0
    ours = ndimage.binary_fill_holes(_grid(_fit(points, points.min(0), points.max(0))))
    cells = np.argwhere(truth).astype(float)
    real = _grid(_fit(cells + 0.5, cells.min(0), cells.max(0) + 1))
    return float((ours & real).sum() / (ours | real).sum())


def turned(points: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack([c * points[:, 0] + s * points[:, 2], points[:, 1], c * points[:, 2] - s * points[:, 0]])


def colour_error(cells: np.ndarray, colours: np.ndarray, height: float, yaw: float, real_points: np.ndarray, real_lab: np.ndarray) -> float:
    """Average colour difference (CIEDE2000) between the outside of the model and the object it stands for.

    ``cells`` are the model's visible cells with their LAB ``colours``. Each is
    compared with the closest spot on the real surface, so a colour in the
    wrong place counts as wrong.
    """
    from bricked.engine.parts import difference

    size = np.array([1.0, height, 1.0])
    lo, hi = cells.min(0) * size, (cells.max(0) + 1) * size
    middle = turned(_fit((cells + 0.5) * size, lo, hi), yaw)
    real = _fit(real_points, real_points.min(0), real_points.max(0))
    _, nearest = cKDTree(real).query(middle, k=6)
    return float(np.median(difference(colours[:, None], real_lab[nearest]), axis=1).mean())
