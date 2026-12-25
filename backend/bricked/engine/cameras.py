"""Camera model and the numba kernels that move voxels through it.

World frame: +Y is up and the origin sits near the middle of the object.
Camera frame: +X is image right, +Y is image down, +Z looks into the scene.

A photo's camera is described by six numbers that match how people shoot:

    azimuth    which side of the object the camera is on (radians)
    elevation  how far the lens is tilted down (radians)
    roll       how far the phone is rotated about the lens (radians)
    u, v       the pixel where the world origin lands
    distance   depth of the world origin

Using the pixel position instead of a 3D translation keeps the unknowns nearly
independent, which is what makes the calibration search converge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

AZ, EL, ROLL, U, V, LOGD = range(6)


def rotation(az: float, el: float, roll: float = 0.0) -> np.ndarray:
    """World-to-camera rotation for a camera at (az, el) looking at the origin."""
    ce, se, ca, sa = np.cos(el), np.sin(el), np.cos(az), np.sin(az)
    forward = np.array([-ce * sa, -se, -ce * ca])
    right = np.array([ca, 0.0, -sa])
    down = np.cross(forward, right)
    if roll:
        cr, sr = np.cos(roll), np.sin(roll)
        right, down = cr * right - sr * down, sr * right + cr * down
    return np.stack([right, down, forward])


@dataclass
class Cameras:
    """A set of pinhole cameras. ``p`` is (n, 6): az, el, roll, u, v, log distance."""

    f: np.ndarray
    cx: np.ndarray
    cy: np.ndarray
    p: np.ndarray

    @classmethod
    def build(cls, f, cx, cy, az, el, u, v, distance, roll=0.0) -> "Cameras":
        n = len(np.atleast_1d(az))
        cols = [np.broadcast_to(np.asarray(c, float), (n,)) for c in (az, el, roll, u, v, np.log(distance))]
        full = [np.array(np.broadcast_to(np.asarray(c, float), (n,))) for c in (f, cx, cy)]
        return cls(*full, np.stack(cols, axis=1))

    def __len__(self) -> int:
        return len(self.p)

    def copy(self) -> "Cameras":
        return Cameras(self.f.copy(), self.cx.copy(), self.cy.copy(), self.p.copy())

    def subset(self, index) -> "Cameras":
        return Cameras(self.f[index], self.cx[index], self.cy[index], self.p[index])

    def scaled(self, s: float) -> "Cameras":
        """The same cameras for images resized by ``s``."""
        p = self.p.copy()
        p[:, U] *= s
        p[:, V] *= s
        return Cameras(self.f * s, self.cx * s, self.cy * s, p)

    def extrinsics(self) -> tuple[np.ndarray, np.ndarray]:
        R = np.stack([rotation(a, e, r) for a, e, r in self.p[:, :3]])
        d = np.exp(self.p[:, LOGD])
        t = np.stack([(self.p[:, U] - self.cx) / self.f * d, (self.p[:, V] - self.cy) / self.f * d, d], axis=1)
        return R, t

    def matrices(self) -> np.ndarray:
        """(n, 3, 4) projection matrices: pixel ~ P @ [x, y, z, 1]."""
        R, t = self.extrinsics()
        K = np.zeros((len(self), 3, 3))
        K[:, 0, 0] = K[:, 1, 1] = self.f
        K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = self.cx, self.cy, 1.0
        return K @ np.concatenate([R, t[..., None]], axis=2)

    def centres(self) -> np.ndarray:
        R, t = self.extrinsics()
        return -np.einsum("nji,nj->ni", R, t)


def from_matrices(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> Cameras:
    """Express known extrinsics in this module's six-number form."""
    n = len(R)
    forward = R[:, 2]
    el = np.arcsin(np.clip(-forward[:, 1], -1, 1))
    az = np.arctan2(-forward[:, 0], -forward[:, 2])
    roll = np.zeros(n)
    for i in range(n):
        base = rotation(az[i], el[i])
        roll[i] = np.arctan2(R[i, 0] @ -base[1], R[i, 0] @ base[0])
    K = np.broadcast_to(K, (n, 3, 3))
    f, cx, cy = K[:, 0, 0], K[:, 0, 2], K[:, 1, 2]
    u, v = f * t[:, 0] / t[:, 2] + cx, f * t[:, 1] / t[:, 2] + cy
    return Cameras.build(f, cx, cy, az, el, u, v, t[:, 2], roll)


@njit(parallel=True, fastmath=True, cache=True, nogil=True)
def score_grid(P, images, xs, ys, zs, floor):
    """Sum over views of the log-evidence image under every voxel centre.

    ``images`` holds, per pixel, log(probability that the pixel is object).
    ``floor`` is what a voxel outside the frame gets.
    """
    n, H, W = images.shape
    nx, ny, nz = len(xs), len(ys), len(zs)
    out = np.zeros((nx, ny, nz), np.float32)
    for i in prange(nx):
        for v in range(n):
            p = P[v]
            for j in range(ny):
                a0 = p[0, 0] * xs[i] + p[0, 1] * ys[j] + p[0, 3]
                b0 = p[1, 0] * xs[i] + p[1, 1] * ys[j] + p[1, 3]
                c0 = p[2, 0] * xs[i] + p[2, 1] * ys[j] + p[2, 3]
                for k in range(nz):
                    w = c0 + p[2, 2] * zs[k]
                    if w <= 1e-6:
                        out[i, j, k] += floor
                        continue
                    col = int((a0 + p[0, 2] * zs[k]) / w + 0.5)
                    row = int((b0 + p[1, 2] * zs[k]) / w + 0.5)
                    if 0 <= row < H and 0 <= col < W:
                        out[i, j, k] += images[v, row, col]
                    else:
                        out[i, j, k] += floor
    return out
