"""Recover where each photo was taken from, using only the object's outlines.

The idea: the ray through a point on one photo's outline grazes the object, so
somewhere along that ray there has to be a point that lands inside the outline
in every other photo. When the cameras are wrong there is no such point, and
the best candidate misses another outline by some number of pixels. That miss,
in pixels, is the residual. It is smooth, it is non-zero even for thin parts
that a wrongly posed hull has already lost, and it goes to zero at the truth,
so ordinary Levenberg-Marquardt can bundle-adjust the cameras.

Everything known in advance (phone tilt from the photo's metadata, an even turn
between shots, a phone that stayed put) enters as a prior with a spread.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from numba import njit, prange

from .cameras import AZ, EL, LOGD, ROLL, U, V, Cameras
from .cutout import MAYBE, SURE

NP = 6
WORK_SIZE = 384
PAD = 0.35


@dataclass
class Priors:
    """Expected camera parameters and how far each may stray (one sigma)."""

    mean: np.ndarray            # (n, 6)
    sigma: np.ndarray           # (n, 6)
    ring: np.ndarray            # (n,) ring index per view
    ring_sigma: np.ndarray      # (6,) spread of the per-ring shared offset
    focal_sigma: float = 0.03   # spread of a shared log focal correction


@dataclass
class Fit:
    cameras: Cameras
    miss: np.ndarray            # (n,) typical outline miss per view, in WORK_SIZE pixels
    cost: float
    focal_scale: float = 1.0
    notes: dict = field(default_factory=dict)


@dataclass
class Outlines:
    """Signed distance images and outline samples, all at one working scale."""

    sdf: np.ndarray             # (n, H, W) float32, positive inside, in pixels
    points: np.ndarray          # (m, 2) outline samples, in unpadded pixels
    owner: np.ndarray           # (m,) which view each sample came from
    pad: int
    scale: float


def outlines(alphas: list[np.ndarray], per_view: int = 160, size: int = WORK_SIZE) -> Outlines:
    H, W = alphas[0].shape
    s = size / max(H, W)
    h, w = round(H * s), round(W * s)
    pad = int(PAD * size)
    sdf, pts, own = [], [], []
    for i, a in enumerate(alphas):
        m = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA) >= SURE
        loose = cv2.resize(((a >= MAYBE) & (a < SURE)).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_AREA) >= 128
        # Extending the border means a cropped object reads as "carries on out
        # of frame" rather than "ends exactly here". Landing on an uncertain bit
        # is no contradiction, but its outline isn't evidence either.
        b = cv2.copyMakeBorder((m | loose).astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        inside = cv2.distanceTransform(b, cv2.DIST_L2, 5)
        outside = cv2.distanceTransform(1 - b, cv2.DIST_L2, 5)
        sdf.append(np.where(b > 0, inside - 0.5, 0.5 - outside).astype(np.float32))
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        c = np.concatenate([k[:, 0] for k in cs if len(k) > 12] or [k[:, 0] for k in cs]).astype(np.float64)
        keep = (c[:, 0] > 1) & (c[:, 1] > 1) & (c[:, 0] < w - 2) & (c[:, 1] < h - 2)
        c = c[keep] if keep.sum() > 20 else c
        c = c[np.linspace(0, len(c) - 1, min(per_view, len(c))).round().astype(int)]
        pts.append(c)
        own.append(np.full(len(c), i))
    return Outlines(np.stack(sdf), np.concatenate(pts), np.concatenate(own).astype(np.int64), pad, s)


@njit(fastmath=True, cache=True, nogil=True)
def _axes(p, A):
    ce, se, ca, sa = np.cos(p[EL]), np.sin(p[EL]), np.cos(p[AZ]), np.sin(p[AZ])
    cr, sr = np.cos(p[ROLL]), np.sin(p[ROLL])
    rx, ry, rz = ca, 0.0, -sa
    dx, dy, dz = -se * sa, -ce, -se * ca
    # down = forward x right
    fx, fy, fz = -ce * sa, -se, -ce * ca
    dx, dy, dz = fy * rz - fz * ry, fz * rx - fx * rz, fx * ry - fy * rx
    A[0, 0], A[0, 1], A[0, 2] = cr * rx - sr * dx, cr * ry - sr * dy, cr * rz - sr * dz
    A[1, 0], A[1, 1], A[1, 2] = sr * rx + cr * dx, sr * ry + cr * dy, sr * rz + cr * dz
    A[2, 0], A[2, 1], A[2, 2] = fx, fy, fz


@njit(fastmath=True, cache=True, nogil=True)
def _world(p, A, f, cx, cy, px, py, z, X):
    """World point seen at pixel (px, py) at camera depth ``z``."""
    d = np.exp(p[LOGD])
    a = (px - cx) / f * z - (p[U] - cx) / f * d
    b = (py - cy) / f * z - (p[V] - cy) / f * d
    c = z - d
    for k in range(3):
        X[k] = A[0, k] * a + A[1, k] * b + A[2, k] * c


@njit(fastmath=True, cache=True, nogil=True)
def _pixel(p, A, f, cx, cy, X):
    d = np.exp(p[LOGD])
    a = A[0, 0] * X[0] + A[0, 1] * X[1] + A[0, 2] * X[2] + (p[U] - cx) / f * d
    b = A[1, 0] * X[0] + A[1, 1] * X[1] + A[1, 2] * X[2] + (p[V] - cy) / f * d
    c = A[2, 0] * X[0] + A[2, 1] * X[1] + A[2, 2] * X[2] + d
    if c < 1e-3:
        c = 1e-3
    return f * a / c + cx, f * b / c + cy


@njit(fastmath=True, cache=True, nogil=True)
def _sample(D, u, v, pad):
    """Bilinear signed distance; beyond the padded image it keeps falling."""
    H, W = D.shape
    x, y = u + pad, v + pad
    extra = 0.0
    if x < 0:
        extra += -x; x = 0.0
    elif x > W - 1.001:
        extra += x - (W - 1.001); x = W - 1.001
    if y < 0:
        extra += -y; y = 0.0
    elif y > H - 1.001:
        extra += y - (H - 1.001); y = H - 1.001
    c, r = int(x), int(y)
    a, b = x - c, y - r
    return ((D[r, c] * (1 - a) + D[r, c + 1] * a) * (1 - b)
            + (D[r + 1, c] * (1 - a) + D[r + 1, c + 1] * a) * b) - extra


@njit(fastmath=True, cache=True, nogil=True)
def _along(L, sdf, pad, f, cx, cy, order, count, z, floor):
    """Lowest signed distance over the other views at depth ``z`` on one ray.

    Stops as soon as the value drops to ``floor``: the search only wants the
    highest such minimum, so anything below the best so far can't matter. The
    view that caused the stop moves to the front, where it will usually stop
    the next sample too.
    """
    low = 1e9
    for k in range(count):
        j = order[k]
        c = L[j, 4] + L[j, 5] * z
        if c < 1e-3:
            c = 1e-3
        s = _sample(sdf[j], f[j] * (L[j, 0] + L[j, 1] * z) / c + cx[j], f[j] * (L[j, 2] + L[j, 3] * z) / c + cy[j], pad)
        if s < low:
            low = s
            if low <= floor:
                order[k] = order[0]
                order[0] = j
                return low
    return low


@njit(parallel=True, fastmath=True, cache=True, nogil=True)
def misses(P, f, cx, cy, sdf, pad, pts, owner, active, samples, reach):
    """For each outline sample: the best achievable miss, its depth, and which views limit it."""
    n, m = len(P), len(pts)
    A = np.zeros((n, 3, 3))
    T = np.zeros((n, 3))
    for i in range(n):
        _axes(P[i], A[i])
        d = np.exp(P[i, LOGD])
        T[i, 0], T[i, 1], T[i, 2] = (P[i, U] - cx[i]) / f[i] * d, (P[i, V] - cy[i]) / f[i] * d, d
    out = np.zeros(m)
    depth = np.zeros(m)
    limit = np.full((m, 2), -1)
    mix = np.zeros(m)
    for q in prange(m):
        i = owner[q]
        if not active[i]:
            continue
        # A point on this ray is X0 + z * X1, so in every other camera its
        # coordinates are straight lines in z: six numbers per view.
        a, b = (pts[q, 0] - cx[i]) / f[i], (pts[q, 1] - cy[i]) / f[i]
        L = np.zeros((n, 6))
        order = np.zeros(n, np.int64)
        count = 0
        for j in range(n):
            if j == i or not active[j]:
                continue
            order[count] = j
            count += 1
            for r in range(3):
                x0 = x1 = 0.0
                for k in range(3):
                    x0 -= A[j, r, k] * (A[i, 0, k] * T[i, 0] + A[i, 1, k] * T[i, 1] + A[i, 2, k] * T[i, 2])
                    x1 += A[j, r, k] * (A[i, 0, k] * a + A[i, 1, k] * b + A[i, 2, k])
                L[j, 2 * r], L[j, 2 * r + 1] = x0 + T[j, r], x1
        d = T[i, 2]
        lo, step = d - reach, 2 * reach / (samples - 1)
        best, at = -1e9, d
        for k in range(samples):
            z = lo + k * step
            if z < 1e-2:
                continue
            s = _along(L, sdf, pad, f, cx, cy, order, count, z, best)
            if s > best:
                best, at = s, z
        # The field along the ray is close to piecewise linear: shrink around the peak.
        for _ in range(7):
            step *= 0.5
            for z in (at - step, at + step):
                if z < 1e-2:
                    continue
                s = _along(L, sdf, pad, f, cx, cy, order, count, z, best)
                if s > best:
                    best, at = s, z
        out[q], depth[q] = best, at
        if best >= 0:
            mix[q] = 1.0
            continue
        # At the peak two outlines trade off: one is entered while the other is left.
        h = 2e-3 * reach
        g = np.zeros(n)
        val = np.full(n, 1e9)
        for k in range(count):
            j = order[k]
            z = at + h
            c = max(L[j, 4] + L[j, 5] * z, 1e-3)
            up = _sample(sdf[j], f[j] * (L[j, 0] + L[j, 1] * z) / c + cx[j], f[j] * (L[j, 2] + L[j, 3] * z) / c + cy[j], pad)
            z = at - h
            c = max(L[j, 4] + L[j, 5] * z, 1e-3)
            dn = _sample(sdf[j], f[j] * (L[j, 0] + L[j, 1] * z) / c + cx[j], f[j] * (L[j, 2] + L[j, 3] * z) / c + cy[j], pad)
            g[j], val[j] = (up - dn) / (2 * h), 0.5 * (up + dn)
        j1 = int(np.argmin(val))
        j2, v2 = -1, 1e9
        for k in range(count):
            j = order[k]
            if j != j1 and g[j] * g[j1] < 0 and val[j] < v2:
                j2, v2 = j, val[j]
        limit[q, 0] = j1
        if j2 >= 0 and v2 < val[j1] + 1.5:
            limit[q, 1] = j2
            mix[q] = g[j2] / (g[j2] - g[j1])
        else:
            mix[q] = 1.0
    return out, depth, limit, mix


@njit(parallel=True, fastmath=True, cache=True, nogil=True)
def _jacobian(P, f, cx, cy, sdf, pad, pts, owner, depth, limit, mix, active):
    """d(miss)/d(parameters) as three sparse 6-blocks plus one focal column."""
    n, m = len(P), len(pts)
    A = np.zeros((n, 3, 3))
    for i in range(n):
        _axes(P[i], A[i])
    J = np.zeros((m, 3, NP))
    F = np.zeros(m)
    eps = np.array([2e-3, 2e-3, 2e-3, 0.5, 0.5, 2e-3])
    for q in prange(m):
        i = owner[q]
        if not active[i] or limit[q, 0] < 0:      # already consistent: no pull
            continue
        X = np.zeros(3)
        B = np.zeros((3, 3))
        p = np.zeros(NP)
        for side in range(2):
            j = limit[q, side]
            lam = mix[q] if side == 0 else 1 - mix[q]
            if j < 0 or lam == 0:
                continue
            _world(P[i], A[i], f[i], cx[i], cy[i], pts[q, 0], pts[q, 1], depth[q], X)
            for a in range(NP):
                val = 0.0
                for sgn in (1, -1):
                    p[:] = P[j]
                    p[a] += sgn * eps[a]
                    _axes(p, B)
                    u, v = _pixel(p, B, f[j], cx[j], cy[j], X)
                    val += sgn * _sample(sdf[j], u, v, pad)
                J[q, 1 + side, a] = lam * val / (2 * eps[a])
            for a in range(NP):
                val = 0.0
                for sgn in (1, -1):
                    p[:] = P[i]
                    p[a] += sgn * eps[a]
                    _axes(p, B)
                    # keep the sample at the same distance beyond the origin plane
                    z = depth[q] - np.exp(P[i, LOGD]) + np.exp(p[LOGD])
                    _world(p, B, f[i], cx[i], cy[i], pts[q, 0], pts[q, 1], z, X)
                    u, v = _pixel(P[j], A[j], f[j], cx[j], cy[j], X)
                    val += sgn * _sample(sdf[j], u, v, pad)
                J[q, 0, a] += lam * val / (2 * eps[a])
            val = 0.0
            for sgn in (1, -1):
                k = 1 + sgn * 2e-3
                _world(P[i], A[i], f[i] * k, cx[i], cy[i], pts[q, 0], pts[q, 1], depth[q], X)
                u, v = _pixel(P[j], A[j], f[j] * k, cx[j], cy[j], X)
                val += sgn * _sample(sdf[j], u, v, pad)
            F[q] += lam * val / 4e-3
    return J, F


@njit(fastmath=True, cache=True, nogil=True)
def _normal(J, F, r, w, owner, limit, n, dim, ring, rings):
    """Accumulate J'WJ and J'Wr over per-view, per-ring and focal unknowns."""
    M = np.zeros((dim, dim))
    b = np.zeros(dim)
    idx = np.zeros(6 * NP + 1, np.int64)
    val = np.zeros(6 * NP + 1)
    for q in range(len(r)):
        if w[q] == 0:
            continue
        c = 0
        for block in range(3):
            j = owner[q] if block == 0 else limit[q, block - 1]
            if j < 0:
                continue
            for a in range(NP):
                idx[c], val[c] = j * NP + a, J[q, block, a]; c += 1
                idx[c], val[c] = (n + ring[j]) * NP + a, J[q, block, a]; c += 1
        idx[c], val[c] = dim - 1, F[q]; c += 1
        for a in range(c):
            wa = w[q] * val[a]
            if wa == 0:
                continue
            b[idx[a]] += wa * r[q]
            for e in range(c):
                M[idx[a], idx[e]] += wa * val[e]
    return M, b


def _solve(o: Outlines, f, cx, cy, pri: Priors, start=None, active=None,
           iterations=40, samples=64, reach=1.6, noise=1.0, clip=6.0, stride=1):
    """Levenberg-Marquardt over view offsets + ring offsets + focal, from the prior mean."""
    n, rings = len(pri.mean), int(pri.ring.max()) + 1
    dim = (n + rings) * NP + 1
    active = np.ones(n, np.bool_) if active is None else active
    pts, owner = o.points[::stride], o.owner[::stride]
    count = np.bincount(owner, minlength=n)
    per_point = 160.0 / np.maximum(count, 1)[owner]          # every view counts the same
    sig = np.concatenate([pri.sigma.ravel(), np.tile(pri.ring_sigma, rings), [pri.focal_sigma]])
    lock = sig <= 0
    info = np.where(lock, 0.0, 1.0 / np.where(lock, 1.0, sig) ** 2)
    x = np.zeros(dim) if start is None else start.copy()

    def unpack(x):
        view = x[:n * NP].reshape(n, NP) + x[n * NP:-1].reshape(rings, NP)[pri.ring]
        return pri.mean + view, f * np.exp(x[-1])

    def evaluate(x):
        P, ff = unpack(x)
        s, depth, limit, mix = misses(P, ff, cx, cy, o.sdf, o.pad, pts, owner, active, samples, reach)
        r = np.minimum(s, 0.0) / noise
        r[~active[owner]] = 0.0
        # Cauchy-like: a shadow stuck to one cut-out must not drag every camera.
        rho = clip ** 2 * np.log1p((r / clip) ** 2)
        cost = float((per_point * rho).sum() + (info * x * x).sum())
        return cost, r, depth, limit, mix

    lam, state = 1e-2, evaluate(x)
    for _ in range(iterations):
        cost, r, depth, limit, mix = state
        P, ff = unpack(x)
        J, F = _jacobian(P, ff, cx, cy, o.sdf, o.pad, pts, owner, depth, limit, mix, active)
        w = per_point / (1 + (r / clip) ** 2)
        w = np.where(r < 0, w, 0.0)
        M, b = _normal(J / noise, F / noise, r, w, owner, limit, n, dim, pri.ring, rings)
        M[np.diag_indices(dim)] += info
        b += info * x
        improved = False
        for _ in range(6):
            D = M.copy()
            D[np.diag_indices(dim)] += lam * np.maximum(np.diag(M), 1e-9)
            D[lock], D[:, lock] = 0.0, 0.0
            D[lock, lock] = 1.0
            step = -np.linalg.solve(D, np.where(lock, 0.0, b))
            trial = evaluate(x + step)
            if trial[0] < cost:
                x, gain, state = x + step, cost - trial[0], trial
                lam = max(lam * 0.3, 1e-7)
                improved = True
                break
            lam *= 5
        if not improved or gain < 1e-4 * max(cost, 1.0):
            break
    return x, state[0], unpack(x)


def view_miss(o: Outlines, P, f, cx, cy, active=None, samples=96, reach=1.6) -> np.ndarray:
    """Root-mean-square outline miss for each view, in working pixels."""
    n = len(P)
    active = np.ones(n, np.bool_) if active is None else active
    s, *_ = misses(P, f, cx, cy, o.sdf, o.pad, o.points, o.owner, active, samples, reach)
    r = np.minimum(s, 0.0) ** 2
    return np.sqrt(np.bincount(o.owner, r, minlength=n) / np.maximum(np.bincount(o.owner, minlength=n), 1))
