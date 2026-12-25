"""Carve a solid from outlines, then paint it from the photos."""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit, prange
from scipy import ndimage

from .cameras import EL, LOGD, Cameras
from .cutout import MAYBE, SURE
from .shape import Shape, best_yaw, biggest, spread, surface, trim

DETAIL = 160                # voxels along the longest side
REACH = 1.7                 # half-width of the search box, in calibration units
SLACK = 1.5 / 1280          # outline tolerance as a share of the photo's long side


@njit(parallel=True, fastmath=True, cache=True, nogil=True)
def _inside_all(P, masks, dims, xs, ys, zs):
    """True where a voxel centre lands inside every outline."""
    n = len(P)
    out = np.zeros((len(xs), len(ys), len(zs)), np.bool_)
    for i in prange(len(xs)):
        for j in range(len(ys)):
            for k in range(len(zs)):
                ok = True
                for v in range(n):
                    p = P[v]
                    w = p[2, 0] * xs[i] + p[2, 1] * ys[j] + p[2, 2] * zs[k] + p[2, 3]
                    c = (p[0, 0] * xs[i] + p[0, 1] * ys[j] + p[0, 2] * zs[k] + p[0, 3]) / w + 0.5
                    r = (p[1, 0] * xs[i] + p[1, 1] * ys[j] + p[1, 2] * zs[k] + p[1, 3]) / w + 0.5
                    if w <= 0 or c < 0 or r < 0 or c >= dims[v, 1] or r >= dims[v, 0] or not masks[v, int(r), int(c)]:
                        ok = False
                        break
                out[i, j, k] = ok
    return out


def _stack(masks: list[np.ndarray], grow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outlines as one array, each widened by ``grow`` pixels."""
    dims = np.array([m.shape for m in masks])
    out = np.zeros((len(masks), *dims.max(0)), np.bool_)
    for i, m in enumerate(masks):
        away = cv2.distanceTransform((m < MAYBE).astype(np.uint8), cv2.DIST_L2, 5)
        out[i, :m.shape[0], :m.shape[1]] = away <= grow[i]
    return out, dims


def _turned(cams: Cameras, yaw: float) -> Cameras:
    """The same scene after turning the world by ``yaw`` about the vertical axis."""
    out = cams.copy()
    out.p[:, 0] += yaw
    return out


def carve(cams: Cameras, masks: list[np.ndarray], detail: int = DETAIL) -> tuple[np.ndarray, list[np.ndarray], float, Cameras]:
    """Solid voxels, the coordinates of their centres, voxel size, and cameras in the same frame."""
    slack = np.array([SLACK * max(m.shape) for m in masks])
    pixels_per_unit = cams.f / np.exp(cams.p[:, LOGD])

    def hull(cams, axes, step=0.0):
        # On a coarse grid, widen the outlines by half a voxel's diagonal so
        # that legs thinner than a voxel still register.
        stack, dims = _stack(masks, slack + 0.87 * step * pixels_per_unit)
        return _inside_all(cams.matrices(), stack, dims, *axes)

    def grid(lo, hi, n):
        step = float((hi - lo).max() / n)
        return [np.arange(lo[a] + step / 2, hi[a], step) for a in range(3)], step

    def box(cams, lo, hi, n):
        axes, step = grid(lo, hi, n)
        solid = hull(cams, axes, step)
        if solid.sum() < 8:
            raise ValueError("The outlines have no solid in common.")
        idx = np.argwhere(solid)
        lo, hi = (np.array([axes[a][f(idx[:, a])] for a in range(3)]) for f in (np.min, np.max))
        return solid, lo - step, hi + step

    whole = np.full(3, REACH)
    _, lo, hi = box(cams, -whole, whole, 56)
    rough, lo, hi = box(cams, lo, hi, 72)
    yaw = best_yaw(rough)
    if yaw:
        cams = _turned(cams, yaw)
        _, lo, hi = box(cams, -whole, whole, 56)
        _, lo, hi = box(cams, lo, hi, 72)
    axes, step = grid(lo, hi, detail)
    return real_pieces(hull(cams, axes), axes, step, cams, masks), axes, step, cams


@njit(fastmath=True, cache=True, nogil=True)
def _entry_heights(P, f, pts, step, shape, scale):
    """Per view and pixel, the index of the highest voxel seen there (-1 for none)."""
    n = len(P)
    H, W = shape
    top = np.full((n, H, W), -1, np.int32)
    for v in range(n):
        p = P[v]
        for q in range(len(pts)):
            x, y, z = pts[q]
            w = p[2, 0] * x + p[2, 1] * y + p[2, 2] * z + p[2, 3]
            c = (p[0, 0] * x + p[0, 1] * y + p[0, 2] * z + p[0, 3]) / w * scale[v]
            r = (p[1, 0] * x + p[1, 1] * y + p[1, 2] * z + p[1, 3]) / w * scale[v]
            h = 0.6 * f[v] * step / w * scale[v]
            for i in range(max(0, int(r - h)), min(H, int(r + h) + 1)):
                for j in range(max(0, int(c - h)), min(W, int(c + h) + 1)):
                    if top[v, i, j] < 0 or y > pts[top[v, i, j], 1]:
                        top[v, i, j] = q
    return top


def real_pieces(solid, axes, step, cams: Cameras, masks) -> np.ndarray:
    """Keep the main body plus any loose piece the photos can't do without.

    Carving can leave ghosts: spots that happen to fall inside every outline
    but were never there. A ghost always hides behind the real object, while a
    real loose piece (a lamp on a thin chain) covers outline pixels that
    nothing else explains.
    """
    label, count = ndimage.label(solid, ndimage.generate_binary_structure(3, 3))
    if count < 2:
        return solid
    size = np.bincount(label.ravel())
    size[0] = 0
    main = int(np.argmax(size))
    keep = np.zeros(count + 1, bool)
    keep[main] = True
    side = 480
    scale = np.array([side / max(m.shape) for m in masks])
    P = cams.matrices()

    def footprint(piece):
        idx = np.argwhere(piece)
        pts = np.stack([axes[a][idx[:, a]] for a in range(3)], axis=1)
        return _entry_heights(P, cams.f, pts, step, (side, side), scale) >= 0

    body = footprint(surface(label == main))
    sure = np.zeros_like(body)
    for v, m in enumerate(masks):
        small = cv2.resize(m, None, fx=scale[v], fy=scale[v], interpolation=cv2.INTER_AREA) >= SURE
        sure[v, :small.shape[0], :small.shape[1]] = small
    pixels = lambda area: area.reshape(len(P), -1).sum(1)
    for k in np.argsort(-size):
        if k == main or size[k] < 0.002 * size[main]:
            continue
        own = footprint(label == k)
        # Only photos that see the piece beside the body can say anything about it.
        beside = own & ~body
        telling = pixels(beside) > 0.3 * pixels(own)
        seen = pixels(beside & sure) > 0.5 * pixels(beside)
        keep[k] = telling.sum() >= 2 and seen[telling].mean() >= 0.25
    return keep[label]


def explained(solid, axes, step, cams: Cameras, masks) -> np.ndarray:
    """Share of each outline that the solid covers: near 1 when the photos agree."""
    skin = np.argwhere(surface(solid))
    pts = np.stack([axes[a][skin[:, a]] for a in range(3)], axis=1)
    side = 320
    scale = np.array([side / max(m.shape) for m in masks])
    seen = _entry_heights(cams.matrices(), cams.f, pts, step, (side, side), scale) >= 0
    out = np.zeros(len(masks))
    for v, m in enumerate(masks):
        small = cv2.resize(m, None, fx=scale[v], fy=scale[v], interpolation=cv2.INTER_AREA) >= SURE
        out[v] = (seen[v][:small.shape[0], :small.shape[1]] & small).sum() / max(small.sum(), 1)
    return out


def find_floor(solid, axes, step, cams: Cameras, masks) -> float:
    """Height of the surface the object stands on.

    No photo sees the underside, so carving leaves a false bulge below the real
    base. Slicing the model at a rising height costs nothing while it only
    removes bulge, because the front of the base still explains every outline.
    The first slice that would leave outline pixels unexplained touches the
    real base, and each view shows where that happens along its near side.
    """
    skin = np.argwhere(surface(solid))
    pts = np.stack([axes[a][skin[:, a]] for a in range(3)], axis=1)
    side = 480
    scale = np.array([side / max(m.shape) for m in masks])
    top = _entry_heights(cams.matrices(), cams.f, pts, step, (side, side), scale)
    touch, tilt = [], []
    for v, m in enumerate(masks):
        small = cv2.resize(m, None, fx=scale[v], fy=scale[v], interpolation=cv2.INTER_AREA) >= SURE
        seen = top[v][:small.shape[0], :small.shape[1]][small]
        heights = np.sort(pts[seen[seen >= 0], 1])
        if len(heights) >= 50:
            touch.append(np.median(heights[: max(6, int(0.004 * len(heights)))]))
            tilt.append(cams.p[v, EL])
    if not touch:
        return float(pts[:, 1].min())
    # A lens looking down meets a rounded base above the table, so the flattest
    # views give the truest height.
    flat = np.array(tilt) <= min(tilt) + math.radians(8)
    # Drawn voxels overlap their neighbours, which reads about two voxels high.
    return float(np.median(np.array(touch)[flat])) - 2 * step


def above(solid, axes, step, height: float) -> np.ndarray:
    return solid & (axes[1] >= height - 0.5 * step)[None, :, None]
