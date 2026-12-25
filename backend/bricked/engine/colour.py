"""Paint a carved solid from the photos."""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit, prange
from scipy import ndimage

from .cameras import Cameras
from .shape import spread, surface



@njit(fastmath=True, cache=True, nogil=True)
def _nearest_depth(p, f, pts, step, H, W, scale):
    """Depth buffer of the solid at reduced size."""
    out = np.full((H, W), np.inf, np.float32)
    for q in range(len(pts)):
        x, y, z = pts[q]
        w = p[2, 0] * x + p[2, 1] * y + p[2, 2] * z + p[2, 3]
        c = (p[0, 0] * x + p[0, 1] * y + p[0, 2] * z + p[0, 3]) / w * scale
        r = (p[1, 0] * x + p[1, 1] * y + p[1, 2] * z + p[1, 3]) / w * scale
        h = 0.7 * f * step / w * scale
        for i in range(max(0, int(r - h)), min(H, int(r + h) + 1)):
            for j in range(max(0, int(c - h)), min(W, int(c + h) + 1)):
                if w < out[i, j]:
                    out[i, j] = w
    return out


@njit(parallel=True, fastmath=True, cache=True, nogil=True)
def _look_up(p, pts, normals, centre, near, scale, inner, lab, step, colour, weight):
    """Colour and trust for every surface point in one photo."""
    H, W = inner.shape
    for q in prange(len(pts)):
        x, y, z = pts[q]
        w = p[2, 0] * x + p[2, 1] * y + p[2, 2] * z + p[2, 3]
        c = (p[0, 0] * x + p[0, 1] * y + p[0, 2] * z + p[0, 3]) / w
        r = (p[1, 0] * x + p[1, 1] * y + p[1, 2] * z + p[1, 3]) / w
        ci, ri = int(c + 0.5), int(r + 0.5)
        if ci < 0 or ri < 0 or ci >= W or ri >= H or inner[ri, ci] <= 0:
            continue
        i, j = min(int(r * scale), near.shape[0] - 1), min(int(c * scale), near.shape[1] - 1)
        if w > near[i, j] + 2.5 * step:
            continue
        dx, dy, dz = centre[0] - x, centre[1] - y, centre[2] - z
        facing = (dx * normals[q, 0] + dy * normals[q, 1] + dz * normals[q, 2]) / np.sqrt(dx * dx + dy * dy + dz * dz)
        if facing < 0.15:
            continue
        # Pixels right at the outline mix in background, so they count for less.
        weight[q] = facing * facing * min(1.0, inner[ri, ci] / 8.0)
        for k in range(3):
            colour[q, k] = lab[ri, ci, k]


def _exposure(colour: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Per-photo brightness offsets (in L) that make shared surface points agree.

    Phones pick a new exposure for every shot, so the same spot gets lighter
    and darker around the object. Alternating means solve for both the true
    lightness of each spot and the offset of each photo.
    """
    L = colour[..., 0]
    W = np.where(weight > 0.1, weight, 0.0)
    shared = (W > 0).sum(0) >= 2
    if shared.sum() < 200:
        return np.zeros(len(L))
    L, W = L[:, shared], W[:, shared]
    offset = np.zeros(len(L))
    for _ in range(12):
        true = (W * (L - offset[:, None])).sum(0) / W.sum(0)
        offset = (W * (L - true)).sum(1) / (W.sum(1) + 0.05 * W.sum() / len(L))
        offset -= offset.mean()
    return np.clip(offset, -14, 14)


def paint(solid, axes, step, cams: Cameras, images: list[np.ndarray], masks: list[np.ndarray]) -> np.ndarray:
    """sRGB colour for every voxel, sampled from the photos that see it best."""
    skin = surface(solid)
    idx = np.argwhere(skin)
    pts = np.stack([axes[a][idx[:, a]] for a in range(3)], axis=1)
    soft = ndimage.gaussian_filter(solid.astype(np.float32), 2.0)
    normals = -np.stack([g[skin] for g in np.gradient(soft)], axis=1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)

    P, centres, n = cams.matrices(), cams.centres(), len(images)
    colour = np.zeros((n, len(pts), 3), np.float32)
    weight = np.zeros((n, len(pts)), np.float32)
    for v in range(n):
        H, W = masks[v].shape
        scale = 400 / max(H, W)
        near = _nearest_depth(P[v], cams.f[v], pts, step, int(H * scale) + 1, int(W * scale) + 1, scale)
        inner = cv2.distanceTransform((masks[v] >= 128).astype(np.uint8), cv2.DIST_L2, 5)
        # One voxel covers several pixels: average them instead of picking one.
        blur = max(0.6, 0.45 * cams.f[v] * step / float(np.median(near[np.isfinite(near)])))
        lab = cv2.cvtColor(cv2.GaussianBlur(images[v], (0, 0), blur).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        _look_up(P[v], pts, normals, centres[v], near, scale, inner, lab, step, colour[v], weight[v])
    colour[..., 0] -= _exposure(colour, weight)[:, None]

    # Highlights only ever add light, and each shows up in one or two photos.
    # So start from the middle value by lightness, then blend what agrees with it.
    best = weight.max(0)
    use = np.where(weight >= 0.25 * best, weight, 0.0)
    order = np.argsort(np.where(use > 0, colour[..., 0], np.inf), axis=0)
    ranked = np.take_along_axis(use, order, 0).cumsum(0)
    middle = np.take_along_axis(order, (ranked >= 0.5 * ranked[-1]).argmax(0)[None], 0)[0]
    typical = colour[middle, np.arange(len(pts))]
    away = np.linalg.norm(colour - typical, axis=2)
    use = use ** 2 / (1 + (away / 8) ** 2) ** 2
    mean = (use[..., None] * colour).sum(0) / np.maximum(use.sum(0), 1e-9)[:, None]
    mean[:, 0] = np.clip(mean[:, 0], 0, 100)

    seen = best > 0.02
    mean[seen] = unlit(mean[seen], normals[seen])
    rgb = cv2.cvtColor(mean[None].astype(np.float32), cv2.COLOR_LAB2RGB)[0]
    out = np.zeros(solid.shape + (3,), np.uint8)
    known = np.zeros(solid.shape, bool)
    at = tuple(idx[seen].T)
    out[at] = (np.clip(rgb[seen], 0, 1) * 255 + 0.5).astype(np.uint8)
    known[at] = True
    return spread(out, known)


def unlit(lab: np.ndarray, normals: np.ndarray, strongest: float = 0.45) -> np.ndarray:
    """Even out light and shade, as if every side faced the lamp.

    Undersides photograph darker, and a darker yellow is a different brick. The
    fit asks how lightness varies with surface direction within groups of
    similar hue, so a white belly under a brown back isn't mistaken for light.
    """
    if len(lab) < 500:
        return lab
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    hue = np.floor((np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360) / 45).astype(int)
    group = np.where(chroma < 12, 8 + (lab[:, 0] > 45), hue)
    y = np.log(np.maximum(lab[:, 0], 6.0))
    w = np.ones(len(y))
    push = np.zeros(3)
    for _ in range(8):
        base = np.bincount(group, w * (y - normals @ push), minlength=10) / np.maximum(np.bincount(group, w, minlength=10), 1e-9)
        # Remove each group's average before fitting the shared direction.
        mean_n = np.stack([np.bincount(group, w * normals[:, k], minlength=10) for k in range(3)], 1)
        mean_n /= np.maximum(np.bincount(group, w, minlength=10), 1e-9)[:, None]
        n, t = normals - mean_n[group], y - (base + mean_n @ push)[group]
        A = (n * w[:, None]).T @ n + 0.02 * len(y) * np.eye(3)
        push = np.linalg.solve(A, (n * w[:, None]).T @ t)
        w = 1 / (1 + ((y - base[group] - normals @ push) / 0.2) ** 2)
    size = np.linalg.norm(push)
    if size > strongest:
        push *= strongest / size
        size = strongest
    out = lab.copy()
    out[:, 0] = np.clip(np.exp(np.log(np.maximum(lab[:, 0], 1.0)) - normals @ push + 0.85 * size), 0, 100)
    return out
