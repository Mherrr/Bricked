"""From photos and outlines to calibrated cameras.

Builds the priors the outline calibration starts from, tries both turn
directions when nobody recorded which way the object was turned, and drops
photos that contradict all the others.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import calibrate as cal
from .cameras import AZ, EL, LOGD, ROLL, U, V, Cameras
from .photos import Shot

MIN_VIEWS = 4
LOW, HIGH = math.radians(12), math.radians(40)
RING_GAP = math.radians(12)
OUTLINE_POINTS = 160
HOPELESS = 0.012        # outline error, as a share of the object, that no real set of photos reaches
BLAME_FLOOR = 1.0       # working pixels; below this every photo agrees well enough
DROP_GAIN = 0.65        # removing a photo has to cut the disagreement by a third


class CaptureError(ValueError):
    """The photos can't be turned into a shape. The message is safe to show."""


@dataclass
class Solution:
    cameras: Cameras            # for the photos that were used, at photo scale
    used: list[int]             # their positions in the input list
    dropped: list[int]          # photos that contradicted the others
    miss: float                 # average outline miss, as a share of the object's size
    direction: int              # +1 or -1: which way the object went round
    direction_sure: bool        # False when both directions explain the outlines


def assign_rings(shots: list[Shot]) -> np.ndarray:
    """Group photos by camera height: as told, else by recorded tilt, else by count."""
    if all(s.ring is not None for s in shots):
        _, ring = np.unique([s.ring for s in shots], return_inverse=True)
        return ring
    tilt = np.array([np.nan if s.tilt is None else s.tilt for s in shots])
    n = len(shots)
    if not np.isnan(tilt).any():
        order = np.sort(tilt)
        gap = np.diff(order)
        k = int(np.argmax(gap)) if n > 1 else 0
        if n >= 8 and gap[k] > RING_GAP and 3 <= k + 1 <= n - 3:
            return (tilt > (order[k] + order[k + 1]) / 2).astype(int)
        return np.zeros(n, int)
    # The original Bricked upload: sixteen photos are two laps of eight.
    return np.repeat([0, 1], n // 2) if n >= 12 and n % 2 == 0 else np.zeros(n, int)


def _planned_angles(shots: list[Shot], ring: np.ndarray) -> np.ndarray:
    """Even steps around each ring unless an angle was recorded."""
    az = np.zeros(len(shots))
    for r in range(ring.max() + 1):
        idx = np.flatnonzero(ring == r)
        for k, i in enumerate(idx):
            s = shots[i]
            az[i] = s.heading if s.heading is not None else s.angle if s.angle is not None else 2 * math.pi * k / len(idx)
    return az


def _box(mask: np.ndarray) -> tuple[float, float, float]:
    ys, xs = np.nonzero(mask >= 128)
    return (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, float(max(np.ptp(xs), np.ptp(ys), 1))


def _setup(shots, masks, ring, direction, scale, turntable, low=LOW, high=HIGH):
    n, rings = len(shots), int(ring.max()) + 1
    sensed = np.array([s.heading is not None for s in shots])
    az = _planned_angles(shots, ring) * np.where(sensed, 1, direction)
    default = np.linspace(low, high, rings) if rings > 1 else np.array([low * 1.4])
    level = np.array([s.tilt is not None for s in shots])
    el = np.array([s.tilt if s.tilt is not None else default[r] for s, r in zip(shots, ring)])
    roll = np.array([s.roll or 0.0 for s in shots])
    f = np.array([s.focal for s in shots])
    size = np.array([s.image.shape[:2] for s in shots])
    u, v, extent = np.array([_box(m) for m in masks]).T
    distance = np.array([np.median(f[ring == r] / extent[ring == r]) * 1.6 for r in ring])
    cams = Cameras.build(f, size[:, 1] / 2, size[:, 0] / 2, az, el, u, v, distance, roll).scaled(scale)

    deg = math.radians
    sigma = np.zeros((n, cal.NP))
    sigma[:, AZ] = np.where(sensed, deg(4), deg(7))
    sigma[:, EL] = np.where(level, deg(1.5), deg(3))
    sigma[:, ROLL] = np.where(level, deg(1.5), deg(3))
    sigma[:, U] = sigma[:, V] = 25
    sigma[:, LOGD] = 0.04 if turntable else 0.15
    sigma[0, AZ] = 0                                     # "front" is wherever photo 1 was
    ring_sigma = np.array([deg(8) if rings > 1 else 0, deg(2) if level.all() else deg(12), deg(1), 0, 0, 0.25])
    focal_sigma = 0.03 if all(s.focal_known for s in shots) else 0.15
    return cams, cal.Priors(cams.p.copy(), sigma, ring, ring_sigma, focal_sigma)


def _fit(o, cams, priors, start=None, active=None, coarse=False):
    kw = dict(stride=4, samples=40, iterations=25) if coarse else dict(stride=1, samples=64, iterations=15)
    return cal._solve(o, cams.f, cams.cx, cams.cy, priors, start=start, active=active, **kw)


def _blame(o, P, f, cams, active):
    """How much of the total disagreement each photo is involved in."""
    n = len(P)
    s, _, limit, _ = cal.misses(P, f, cams.cx, cams.cy, o.sdf, o.pad, o.points, o.owner, active, 64, 1.6)
    r = np.minimum(s, 0.0) ** 2
    r[~active[o.owner]] = 0
    per_view = np.maximum(np.bincount(o.owner, minlength=n), 1)
    own = np.bincount(o.owner, r, minlength=n)
    seen = limit[:, 0] >= 0
    caused = np.bincount(limit[seen, 0], r[seen], minlength=n)
    return np.sqrt((own + caused) / per_view)


def solve(shots: list[Shot], masks: list[np.ndarray], turntable: bool = True, report=lambda text: None) -> Solution:
    """Find every camera. ``masks`` are uint8 alphas the size of each photo."""
    if len(shots) < MIN_VIEWS:
        raise CaptureError(f"At least {MIN_VIEWS} usable photos are needed; {len(shots)} worked.")
    # One frame size for all, so photos from different cameras can be mixed.
    side = max(max(s.image.shape[:2]) for s in shots)
    framed, moved = [], []
    for s, m in zip(shots, masks):
        k = side / max(m.shape)
        m = cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        h, w = m.shape
        top, left = (side - h) // 2, (side - w) // 2
        framed.append(cv2.copyMakeBorder(m, top, side - h - top, left, side - w - left, cv2.BORDER_REPLICATE))
        moved.append((k, left, top))
    o = cal.outlines(framed, OUTLINE_POINTS)
    square = [Shot(np.empty((side, side, 0), np.uint8), s.focal * k, s.focal_known, s.tilt, s.roll, s.heading, s.ring, s.angle)
              for s, (k, _, _) in zip(shots, moved)]
    ring = assign_rings(shots)
    n = len(shots)

    known_way = all(s.heading is not None for s in shots)
    heights = [(LOW, HIGH)]
    if any(s.tilt is None for s in shots):               # no level recorded: try a few
        heights += [(math.radians(5), math.radians(25)), (math.radians(25), math.radians(55))]
    tries = []
    for direction in ((1,) if known_way else (1, -1)):
        for low, high in heights:
            cams, priors = _setup(square, framed, ring, direction, o.scale, turntable, low, high)
            x, cost, _ = _fit(o, cams, priors, coarse=True)
            tries.append((cost, direction, cams, priors, x))
    best = min(tries, key=lambda t: t[0])
    other = min((t[0] for t in tries if t[1] != best[1]), default=math.inf)
    sure = other > 1.5 * best[0] + 10
    if not sure and best[1] != 1:                        # a tie: trust the instructions
        best = min((t for t in tries if t[1] == 1), key=lambda t: t[0])
    _, direction, cams, priors, x = best

    active = np.ones(n, np.bool_)
    x, cost, (P, f) = _fit(o, cams, priors, x, active)
    for _ in range(n // 4):                              # leave out photos that fight the rest
        blame = np.where(active, _blame(o, P, f, cams, active), -1.0)
        if blame.max() < BLAME_FLOOR or active.sum() <= MIN_VIEWS:
            break
        found = None
        for i in np.argsort(-blame)[:3]:
            trial = active.copy()
            trial[i] = False
            x2, cost2, fit2 = _fit(o, cams, priors, x, trial, coarse=True)
            if found is None or cost2 < found[1]:
                found = (x2, cost2, fit2, trial)
        # The coarse fit uses fewer outline points, so compare like with like.
        if found[1] > DROP_GAIN * _fit(o, cams, priors, x, active, coarse=True)[1]:
            break
        active = found[3]
        x, cost, (P, f) = _fit(o, cams, priors, found[0], active)

    miss = cal.view_miss(o, P, f, cams.cx, cams.cy, active)[active]
    extent = np.median([_box(m)[2] for m in framed]) * o.scale
    share = float(miss.mean() / extent)
    if share > HOPELESS:
        raise CaptureError("These photos don't fit together. Keep the object still, take them in order "
                           "around it, and keep all of it in the frame.")
    # Back from the shared square frame to each photo's own pixels.
    cx, cy, p = cams.cx / o.scale, cams.cy / o.scale, P.copy()
    p[:, [U, V]] /= o.scale
    f = f / o.scale
    for i, (k, left, top) in enumerate(moved):
        f[i] /= k
        cx[i], p[i, U] = (cx[i] - left) / k, (p[i, U] - left) / k
        cy[i], p[i, V] = (cy[i] - top) / k, (p[i, V] - top) / k
    keep = np.flatnonzero(active)
    return Solution(Cameras(f, cx, cy, p).subset(keep), keep.tolist(), np.flatnonzero(~active).tolist(), share, direction, sure)
