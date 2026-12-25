"""A solid, coloured 3D shape: what every source produces and every brick model starts from."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

FACES = ndimage.generate_binary_structure(3, 1)


@dataclass
class Shape:
    """Voxels with Y up. ``colour`` is sRGB and only meaningful on the surface."""

    solid: np.ndarray               # bool (nx, ny, nz)
    colour: np.ndarray              # uint8 (nx, ny, nz, 3)
    voxel_mm: float | None = None   # real size of one voxel, when it is known

    def surface(self) -> np.ndarray:
        return surface(self.solid)

    def save(self) -> bytes:
        """Compact bytes: packed occupancy plus the colours of surface voxels only."""
        skin = self.surface()
        out = io.BytesIO()
        np.savez_compressed(
            out, dims=np.array(self.solid.shape), solid=np.packbits(self.solid),
            colour=self.colour[skin], voxel_mm=np.float64(self.voxel_mm or 0),
        )
        return out.getvalue()

    @classmethod
    def load(cls, data: bytes) -> "Shape":
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            dims = tuple(int(d) for d in z["dims"])
            solid = np.unpackbits(z["solid"], count=int(np.prod(dims))).astype(bool).reshape(dims)
            colour = np.zeros(dims + (3,), np.uint8)
            colour[surface(solid)] = z["colour"]
            mm = float(z["voxel_mm"])
        return cls(solid, spread(colour, surface(solid)), mm or None)


def surface(solid: np.ndarray) -> np.ndarray:
    padded = np.pad(solid, 1)
    return solid & ~ndimage.binary_erosion(padded, FACES)[1:-1, 1:-1, 1:-1]


def spread(colour: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Give every voxel the colour of the nearest voxel that has one."""
    if not known.any():
        return np.full_like(colour, 160)
    idx = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    return colour[tuple(idx)]


def biggest(solid: np.ndarray) -> np.ndarray:
    label, count = ndimage.label(solid, ndimage.generate_binary_structure(3, 3))
    if count < 2:
        return solid
    return label == 1 + int(np.argmax(np.bincount(label.ravel())[1:]))


def trim(solid: np.ndarray, *others: np.ndarray):
    """Crop arrays to the occupied box."""
    idx = np.argwhere(solid)
    lo, hi = idx.min(0), idx.max(0) + 1
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    return (solid[box], *(o[box] for o in others))


def best_yaw(solid: np.ndarray, gain: float = 0.015) -> float:
    """Turn about the vertical axis that lines the object up with a square grid.

    Bricks only come in right angles, so an object photographed a little askew
    would otherwise get jagged diagonal sides. The best turn is the one with
    the tightest bounding rectangle; round objects are left alone.
    """
    xz = np.argwhere(solid.any(axis=1)).astype(float)
    xz -= xz.mean(0)
    angles = np.radians(np.arange(-45, 45, 1.0))
    c, s = np.cos(angles), np.sin(angles)
    a = xz[:, :1] * c - xz[:, 1:] * s
    b = xz[:, :1] * s + xz[:, 1:] * c
    # Percentiles ignore the odd stray voxel.
    span = lambda t: np.percentile(t, 99.5, axis=0) - np.percentile(t, 0.5, axis=0)
    area = span(a) * span(b)
    here = area[45]
    best = int(np.argmin(area + here * 0.002 * np.abs(np.arange(-45, 45)) / 45))
    return float(angles[best]) if area[best] < here * (1 - gain) else 0.0
