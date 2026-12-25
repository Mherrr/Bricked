import numpy as np

from bricked.engine.sample import H, W, cameras, photograph, teapot  # noqa: F401 - re-exported for the tests


def overlap(a: np.ndarray, b: np.ndarray, res: int = 48) -> float:
    """Best intersection over union of two solids scaled to the same box.

    The engine turns objects to line them up with the brick grid, so every
    quarter turn's worth of angles is tried. A mirror image still scores low.
    """
    def fit(p):
        p = (p - (p.min(0) + p.max(0)) / 2) / (np.ptp(p, axis=0).max() / 2)
        g = np.zeros((res,) * 3, bool)
        g[tuple(np.clip(((p + 1) / 2 * res).astype(int), 0, res - 1).T)] = True
        return g

    target = fit(np.argwhere(b).astype(float))
    pts, best = np.argwhere(a).astype(float), 0.0
    for angle in np.radians(np.arange(-45, 46, 3)):
        c, s = np.cos(angle), np.sin(angle)
        g = fit(np.column_stack([c * pts[:, 0] + s * pts[:, 2], pts[:, 1], c * pts[:, 2] - s * pts[:, 0]]))
        best = max(best, (g & target).sum() / (g | target).sum())
    return best
