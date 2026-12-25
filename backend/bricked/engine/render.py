"""Draw a brick model: step pictures, parts pictures and previews, with no graphics card.

An orthographic ray caster that walks the brick grid. It draws studs, thin
lines between pieces, soft corner shading and, for instructions, an outline
around the pieces that are new in a step.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit, prange

from .bricks import COLOUR, D, H, W, X, Y, Z
from .model import owners
from .parts import PLATE_HEIGHT, palette_rgb

STUD_RADIUS, STUD_HEIGHT = 0.3, 0.21
NOTHING = -1


@njit(cache=True, nogil=True, fastmath=True)
def _taller(grid, i, j, k):
    nx, ny, nz = grid.shape
    return 0 <= i < nx and 0 <= j < ny and 0 <= k < nz and grid[i, j, k] >= 0


@njit(cache=True, nogil=True, fastmath=True)
def _corner_shade(grid, i, j, k, axis, sign, u, v):
    """Darken towards corners where neighbours stand taller (voxel ambient occlusion)."""
    n = [i, j, k]
    n[axis] += sign
    a1, a2 = (1, 2) if axis == 0 else (0, 2) if axis == 1 else (0, 1)
    shade = 0.0
    for du in (-1, 1):
        for dv in (-1, 1):
            p = [n[0], n[1], n[2]]
            p[a1] += du
            s1 = _taller(grid, p[0], p[1], p[2])
            p[a2] += dv
            c = _taller(grid, p[0], p[1], p[2])
            p[a1] -= du
            s2 = _taller(grid, p[0], p[1], p[2])
            open_ = 0.0 if (s1 and s2) else 3.0 - s1 - s2 - c
            wu = u if du > 0 else 1 - u
            wv = v if dv > 0 else 1 - v
            shade += wu * wv * open_ / 3.0
    return 0.72 + 0.28 * shade


@njit(parallel=True, cache=True, nogil=True, fastmath=True)
def _cast(grid, rgb, tint, o, fwd, right, down, Wd, Hg, px, hy, line):
    nx, ny, nz = grid.shape
    top = ny + 1                                    # one open layer above, for the highest studs
    img = np.zeros((Hg, Wd, 3), np.uint8)
    ids = np.full((Hg, Wd), NOTHING, np.int32)
    size = (float(nx), top * hy, float(nz))
    cs = (1.0, hy, 1.0)
    light = np.array([0.42, 0.80, 0.55])
    light /= np.sqrt((light ** 2).sum())
    for r in prange(Hg):
        p, i, t_next, dt, st = np.zeros(3), np.zeros(3, np.int64), np.zeros(3), np.zeros(3), np.zeros(3, np.int64)
        for c in range(Wd):
            for a in range(3):
                p[a] = o[a] + right[a] * (c + 0.5 - Wd / 2) * px + down[a] * (r + 0.5 - Hg / 2) * px
            t0, t1, axis = -1e18, 1e18, 1
            for a in range(3):
                if abs(fwd[a]) < 1e-12:
                    if p[a] < 0 or p[a] > size[a]:
                        t1 = -1e19
                    continue
                e0, e1 = (0 - p[a]) / fwd[a], (size[a] - p[a]) / fwd[a]
                if e0 > e1:
                    e0, e1 = e1, e0
                if e0 > t0:
                    t0, axis = e0, a
                t1 = min(t1, e1)
            if t0 >= t1:
                continue
            t = t0
            for a in range(3):
                q = p[a] + fwd[a] * (t0 + 1e-7)
                n = nx if a == 0 else top if a == 1 else nz
                i[a] = min(max(int(q / cs[a]), 0), n - 1)
                st[a] = 1 if fwd[a] > 0 else -1
                if abs(fwd[a]) < 1e-12:
                    t_next[a], dt[a] = 1e18, 1e18
                else:
                    t_next[a] = ((i[a] + (fwd[a] > 0)) * cs[a] - p[a]) / fwd[a]
                    dt[a] = cs[a] / abs(fwd[a])
            for _ in range(4 * (nx + top + nz)):
                here = grid[i[0], i[1], i[2]] if i[1] < ny else NOTHING
                leave = min(t_next[0], t_next[1], t_next[2])
                if here >= 0:                       # a face of a brick
                    q0 = [p[a] + fwd[a] * t for a in range(3)]
                    a1, a2 = (1, 2) if axis == 0 else (0, 2) if axis == 1 else (0, 1)
                    u = min(max(q0[a1] / cs[a1] - i[a1], 0.0), 1.0)
                    v = min(max(q0[a2] / cs[a2] - i[a2], 0.0), 1.0)
                    face = -st[axis]
                    lit = 0.60 + 0.44 * max(0.0, face * light[axis])
                    lit *= _corner_shade(grid, i[0], i[1], i[2], axis, face, u, v)
                    edge = False
                    for a, w in ((a1, u), (a2, v)):
                        room = (w if w < 0.5 else 1 - w) * cs[a]
                        if room < line:
                            m = [i[0], i[1], i[2]]
                            m[a] += -1 if w < 0.5 else 1
                            ok = 0 <= m[0] < nx and 0 <= m[1] < ny and 0 <= m[2] < nz
                            if not ok or grid[m[0], m[1], m[2]] != here:
                                edge = True
                    ids[r, c] = here
                    for a in range(3):
                        s = rgb[here, a] * lit
                        # Lines go lighter on dark bricks so that black pieces stay readable.
                        if edge:
                            s = s * 0.62 if rgb[here].sum() > 150 else s + 46
                        img[r, c, a] = int(min(255, s * tint[here] + 255 * (1 - tint[here])))
                    break
                below = grid[i[0], i[1] - 1, i[2]] if i[1] > 0 else NOTHING
                if below >= 0:                      # maybe a stud standing in this open cell
                    cx, cz, base = i[0] + 0.5, i[2] + 0.5, i[1] * hy
                    dx, dz = p[0] - cx, p[2] - cz
                    A = fwd[0] ** 2 + fwd[2] ** 2
                    B = dx * fwd[0] + dz * fwd[2]
                    C = dx * dx + dz * dz - STUD_RADIUS ** 2
                    hit, lit = 1e18, 0.0
                    disc = B * B - A * C
                    if A > 1e-12 and disc > 0:
                        s = (-B - np.sqrt(disc)) / A
                        h = p[1] + fwd[1] * s - base
                        if s >= t - 1e-9 and s <= leave + 1e-9 and 0 <= h <= STUD_HEIGHT:
                            hit = s
                            nxn, nzn = (dx + fwd[0] * s) / STUD_RADIUS, (dz + fwd[2] * s) / STUD_RADIUS
                            lit = 0.58 + 0.42 * max(0.0, nxn * light[0] + nzn * light[2])
                            if h > STUD_HEIGHT - line * 0.8:
                                lit *= 0.86
                    if abs(fwd[1]) > 1e-12:
                        s = (base + STUD_HEIGHT - p[1]) / fwd[1]
                        rr = (dx + fwd[0] * s) ** 2 + (dz + fwd[2] * s) ** 2
                        if t - 1e-9 <= s <= leave + 1e-9 and s < hit and rr <= STUD_RADIUS ** 2:
                            hit = s
                            lit = 1.0 if rr < (STUD_RADIUS - line) ** 2 else 0.80
                    if hit < 1e17:
                        ids[r, c] = below
                        for a in range(3):
                            s = rgb[below, a] * lit + (14 if rgb[below].sum() < 150 else 0)
                            img[r, c, a] = int(min(255, s * tint[below] + 255 * (1 - tint[below])))
                        break
                axis = 0 if t_next[0] <= t_next[1] and t_next[0] <= t_next[2] else 1 if t_next[1] <= t_next[2] else 2
                t = t_next[axis]
                t_next[axis] += dt[axis]
                i[axis] += st[axis]
                if i[axis] < 0 or i[axis] >= (nx if axis == 0 else top if axis == 1 else nz):
                    break
    return img, ids


def _view(azimuth: float, elevation: float):
    ce, se, ca, sa = math.cos(elevation), math.sin(elevation), math.cos(azimuth), math.sin(azimuth)
    fwd = np.array([-ce * sa, -se, -ce * ca])
    right = np.array([ca, 0.0, -sa])
    return fwd, right, np.cross(fwd, right)


def frame(dims, width: int, height: int, azimuth: float, elevation: float, margin: float = 0.05) -> tuple[np.ndarray, float]:
    """Centre and studs per pixel that fit a model of these dimensions into a picture."""
    fwd, right, down = _view(azimuth, elevation)
    x, y, z = dims[0], dims[1] * PLATE_HEIGHT + STUD_HEIGHT, dims[2]
    corners = np.array([[a, b, c] for a in (0, x) for b in (0, y) for c in (0, z)], float)
    u, v = corners @ right, corners @ down
    px = max(np.ptp(u) / (width * (1 - 2 * margin)), np.ptp(v) / (height * (1 - 2 * margin)))
    centre = right * (u.min() + u.max()) / 2 + down * (v.min() + v.max()) / 2
    return centre, px


def draw(bricks: np.ndarray, width: int, height: int, azimuth: float = math.radians(35), elevation: float = math.radians(30),
         new: np.ndarray | None = None, view=None, smooth: int = 2, grid: np.ndarray | None = None) -> np.ndarray:
    """RGBA picture of a model. ``new`` marks pieces to outline while the rest fades back.

    ``grid`` says which piece fills each cell, for drawing only some of them.
    """
    if grid is None:
        grid = owners(bricks)
    dims = grid.shape
    centre, px = view or frame(dims, width, height, azimuth, elevation)
    fwd, right, down = _view(azimuth, elevation)
    rgb = palette_rgb()[bricks[:, COLOUR]].astype(np.float64)
    tint = np.ones(len(bricks))
    if new is not None:
        tint[~new] = 0.62
    k = smooth
    img, ids = _cast(grid, rgb, tint, centre, fwd, right, down, width * k, height * k, px / k, PLATE_HEIGHT, max(0.022, 0.7 * px))
    alpha = (ids >= 0).astype(np.uint8) * 255
    if new is not None and new.any():
        # Red outline with a white line inside it, so it also shows on red models.
        area = ((ids >= 0) & new[np.maximum(ids, 0)]).astype(np.uint8)
        wide = k * max(1, round(min(width, height) / 450))
        for r, line in ((2 * wide, (225, 38, 28)), (wide, (255, 255, 255))):
            ring = cv2.dilate(area, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > area
            img[ring] = line
            alpha[ring] = 255
    img[alpha == 0] = 255
    out = cv2.resize(np.dstack([img, alpha]), (width, height), interpolation=cv2.INTER_AREA)
    return out


def flatten(rgba: np.ndarray, background=(255, 255, 255)) -> np.ndarray:
    a = rgba[..., 3:].astype(np.float32) / 255
    # Transparent pixels were stored white, so undo that before blending.
    solid = np.where(a > 0, (rgba[..., :3] - 255.0 * (1 - a)) / np.maximum(a, 1e-3), 0)
    return np.clip(solid * a + np.array(background, np.float32) * (1 - a), 0, 255).astype(np.uint8)


def png(rgb: np.ndarray) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGRA if rgb.shape[2] == 4 else cv2.COLOR_RGB2BGR)
    return cv2.imencode(".png", bgr)[1].tobytes()


def jpeg(rgb: np.ndarray, quality: int = 88) -> bytes:
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
