"""Small made-up objects and a tiny camera, so the engine can be tested without photos or the cut-out model."""

import numpy as np
from numba import njit

from bricked.engine.cameras import Cameras
from bricked.engine.photos import Shot, focal_pixels
from bricked.engine.shape import Shape, surface

W, H = 480, 640


def teapot(n: int = 72) -> Shape:
    """A lopsided pot: round body, a spout, a lid and a coloured band. No two sides look alike."""
    x, y, z = np.meshgrid(*[(np.arange(n) + 0.5) / n * 2 - 1] * 3, indexing="ij")
    body = (x ** 2 + z ** 2 < 0.36) & (y > -0.6) & (y < 0.35)
    spout = (np.abs(z) < 0.13) & (x > 0.4) & (x < 0.95) & (np.abs(y - 0.1 - (x - 0.5) * 0.5) < 0.12)
    handle = (np.abs(x + 0.1) < 0.12) & (z < -0.5) & (z > -0.8) & (np.abs(y) < 0.3)
    lid = (x ** 2 + z ** 2 < 0.05) & (y >= 0.35) & (y < 0.6)
    solid = body | spout | handle | lid
    colour = np.zeros((n, n, n, 3), np.uint8)
    colour[:] = (240, 240, 240)
    colour[(np.abs(y + 0.1) < 0.15)] = (200, 30, 20)
    colour[spout & (x > 0.55)] = (20, 90, 190)
    colour[lid] = (30, 30, 30)
    return Shape(solid, colour)


@njit(cache=True)
def _splat(P, pts, rgb, half, image, depth):
    for q in range(len(pts)):
        x, y, z = pts[q]
        w = P[2, 0] * x + P[2, 1] * y + P[2, 2] * z + P[2, 3]
        c = (P[0, 0] * x + P[0, 1] * y + P[0, 2] * z + P[0, 3]) / w
        r = (P[1, 0] * x + P[1, 1] * y + P[1, 2] * z + P[1, 3]) / w
        s = half / w
        for i in range(max(0, int(r - s + 0.5)), min(image.shape[0], int(r + s + 0.5) + 1)):
            for j in range(max(0, int(c - s + 0.5)), min(image.shape[1], int(c + s + 0.5) + 1)):
                if w < depth[i, j]:
                    depth[i, j] = w
                    image[i, j] = rgb[q]


def cameras(n_low: int = 8, n_high: int = 8, seed: int = 0, direction: int = 1, wobble: float = 4.0) -> Cameras:
    """Hand-held positions: uneven turns, uneven tilt, the object never quite centred."""
    rng = np.random.default_rng(seed)
    n = n_low + n_high
    turn = np.concatenate([np.arange(k) / k for k in (n_low, n_high) if k]) * 2 * np.pi * direction
    turn = turn + np.radians(wobble) * rng.normal(size=n)
    turn -= turn[0]
    tilt = np.radians(np.where(np.arange(n) < n_low, 10, 38) + rng.normal(size=n))
    f = focal_pixels(25, W, H)
    return Cameras.build(np.full(n, f), np.full(n, W / 2), np.full(n, H / 2), turn, tilt,
                         W / 2 + rng.normal(0, 12, n), H / 2 + rng.normal(0, 12, n), 4.2 + rng.normal(0, 0.05, n))


def photograph(shape: Shape, cams: Cameras, know_tilt: bool = True, backdrop=(120, 140, 120)):
    """Photos, exact outlines, and what a phone would have recorded about each shot."""
    n = max(shape.solid.shape)
    idx = np.argwhere(surface(shape.solid))
    pts = (idx + 0.5) / n * 2 - np.array(shape.solid.shape) / n
    rgb = shape.colour[tuple(idx.T)][:, ::-1].astype(np.uint8)
    shots, masks = [], []
    for i, P in enumerate(cams.matrices()):
        image = np.full((H, W, 3), backdrop, np.uint8)
        depth = np.full((H, W), np.inf, np.float32)
        _splat(P, pts, rgb, cams.f[i] / n * 1.02, image, depth)
        shots.append(Shot(image, float(cams.f[i]), True, float(cams.p[i, 1]) if know_tilt else None, 0.0 if know_tilt else None))
        masks.append(np.where(np.isfinite(depth), 255, 0).astype(np.uint8))
    return shots, masks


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
