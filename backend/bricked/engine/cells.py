"""Resample a fine shape into stud-sized cells and give each visible cell a LEGO colour."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import ndimage

from .parts import colours, difference, palette_lab, to_lab
from .shape import FACES, Shape

SMOOTH = 5.0                # how much two touching cells prefer to match, in colour-difference units
FAR = 30.0                  # beyond this a colour is simply wrong; more wrong doesn't matter


@dataclass
class Cells:
    solid: np.ndarray       # bool (nx, ny, nz)
    colour: np.ndarray      # int16 index into the palette; -1 where nobody can see it
    height: float           # cell height in studs
    studs_per_voxel: float


def _fractions(solid: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    """Filled share of every cell, exact for cells that cut through voxels."""
    table = np.zeros(tuple(n + 1 for n in solid.shape), np.float64)
    table[1:, 1:, 1:] = solid.astype(np.float64).cumsum(0).cumsum(1).cumsum(2)
    for axis, e in enumerate(edges):
        e = np.clip(e, 0, solid.shape[axis])
        low = np.minimum(e.astype(int), solid.shape[axis] - 1)
        t = (e - low).reshape([-1 if a == axis else 1 for a in range(3)])
        table = np.take(table, low, axis) * (1 - t) + np.take(table, low + 1, axis) * t
    volume = np.prod([e[1] - e[0] for e in edges])
    return np.diff(np.diff(np.diff(table, axis=0), axis=1), axis=2) / volume


@njit(cache=True)
def _cover_thin(vox, cell_of, size, on, frac, shape):
    """Turn on cells for parts too thin to fill half of one (legs, rims, wires).

    A voxel counts as covered when it is within half a cell of a cell that is
    on. While a cell still holds an uncovered piece at least half a cell long,
    the cell with the most of it is switched on.
    """
    n = len(vox)
    nx, ny, nz = shape
    covered = np.zeros(n, np.bool_)

    def mark(cx, cy, cz):
        for q in range(n):
            if covered[q]:
                continue
            p = vox[q]
            if (cx - 0.5 <= p[0] <= cx + 1.5) and (cy - 0.5 <= p[1] <= cy + 1.5) and (cz - 0.5 <= p[2] <= cz + 1.5):
                covered[q] = True

    # Start from the cells that are already on.
    for q in range(n):
        p = vox[q]
        for i in range(max(0, int(np.floor(p[0] - 0.5))), min(nx, int(np.floor(p[0] + 0.5)) + 1)):
            for j in range(max(0, int(np.floor(p[1] - 0.5))), min(ny, int(np.floor(p[1] + 0.5)) + 1)):
                for k in range(max(0, int(np.floor(p[2] - 0.5))), min(nz, int(np.floor(p[2] + 0.5)) + 1)):
                    if on[i, j, k]:
                        covered[q] = True
    added = 0
    while added < 4000:
        lo = np.full((nx * ny * nz, 3), 1e9)
        hi = np.full((nx * ny * nz, 3), -1e9)
        count = np.zeros(nx * ny * nz, np.int64)
        for q in range(n):
            if not covered[q]:
                c = cell_of[q]
                count[c] += 1
                for a in range(3):
                    lo[c, a] = min(lo[c, a], vox[q, a])
                    hi[c, a] = max(hi[c, a], vox[q, a])
        best, at = 0.0, -1
        for c in range(nx * ny * nz):
            if count[c]:
                length = max(hi[c, 0] - lo[c, 0] + size[0], hi[c, 1] - lo[c, 1] + size[1], hi[c, 2] - lo[c, 2] + size[2])
                if length >= 0.5 and length + 0.001 * count[c] > best:
                    best, at = length + 0.001 * count[c], c
        if at < 0:
            break
        x, y, z = at // (ny * nz), at // nz % ny, at % nz
        on[x, y, z] = True
        mark(x, y, z)
        added += 1
    return added


def _join(on: np.ndarray, frac: np.ndarray, drop: float = 0.01) -> np.ndarray:
    """Link separate parts through the cells that hold the most material between them."""
    while True:
        label, count = ndimage.label(on, FACES)
        if count < 2:
            return on
        size = np.bincount(label.ravel())
        size[0] = 0
        main = int(np.argmax(size))
        # Dijkstra from the main part; stepping through a fuller cell is cheaper.
        cost = np.full(on.shape, np.inf)
        back = np.full(on.shape + (3,), -1, np.int16)
        heap = []
        for p in zip(*np.nonzero(label == main)):
            cost[p] = 0.0
            heap.append((0.0, *map(int, p)))
        heapq.heapify(heap)
        end = None
        while heap:
            c, x, y, z = heapq.heappop(heap)
            if c > cost[x, y, z]:
                continue
            if label[x, y, z] not in (0, main):
                end = (x, y, z)
                break
            if c > 14:
                break
            for dx, dy, dz in ((0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)):
                p = (x + dx, y + dy, z + dz)
                if min(p) < 0 or any(p[a] >= on.shape[a] for a in range(3)):
                    continue
                step = c + (0.0 if on[p] else 1.3 - frac[p])
                if step < cost[p]:
                    cost[p] = step
                    back[p] = (x, y, z)
                    heapq.heappush(heap, (step, *p))
        if end is None:                      # too far away to reach: leave it out
            return label == main
        if size[label[end]] < max(2, drop * size[main]) and cost[end] > 1.5:
            on[label == label[end]] = False
            continue
        while label[end] != main:
            on[end] = True
            end = tuple(int(v) for v in back[end])


def _exposed(solid: np.ndarray) -> np.ndarray:
    padded = np.pad(solid, 1)
    hidden = ndimage.binary_erosion(padded, FACES)[1:-1, 1:-1, 1:-1]
    return solid & ~hidden


def _layout(shape: Shape, size: float, height: float):
    """Cell boundaries in voxel units, for the grid position that keeps the most shape."""
    dims = np.array(shape.solid.shape, float)
    per_stud = dims.max() / size
    best = None
    edges_y = np.arange(0, int(np.ceil(dims[1] / (per_stud * height))) + 1) * per_stud * height
    for px in (0.0, 0.5):
        for pz in (0.0, 0.5):
            edges = [None, edges_y, None]
            for a, phase in ((0, px), (2, pz)):
                half = int(np.ceil(dims[a] / 2 / per_stud + phase))
                edges[a] = dims[a] / 2 + (np.arange(-half, half + 1) + phase) * per_stud
            frac = _fractions(shape.solid, edges)
            fit = np.abs(frac - (frac >= 0.5)).sum()
            if best is None or fit < best[0] - 1e-9:
                best = (fit, frac, edges)
    return best[1], best[2], per_stud


def to_cells(shape: Shape, size: int, height: float) -> tuple[Cells, np.ndarray]:
    """Cells for a model ``size`` studs along its longest side, and each cell's colour costs."""
    frac, edges, per_stud = _layout(shape, size, height)
    on = frac >= 0.5
    scale = np.array([per_stud, per_stud * height, per_stud])
    origin = np.array([e[0] for e in edges])
    vox = (np.argwhere(shape.solid) + 0.5 - origin) / scale
    cell = np.minimum(np.maximum(vox.astype(np.int64), 0), np.array(on.shape) - 1)
    flat = cell[:, 0] * on.shape[1] * on.shape[2] + cell[:, 1] * on.shape[2] + cell[:, 2]
    _cover_thin(vox, flat, 1 / scale, on, frac, on.shape)
    on = _join(on, frac)
    box = [np.flatnonzero(on.any(axis=tuple(b for b in range(3) if b != a))) for a in range(3)]
    crop = tuple(slice(b[0], b[-1] + 1) for b in box)
    offset = np.array([b[0] for b in box])
    on = on[crop]
    cost = _colour_costs(shape, on, origin + offset * scale, scale)
    return Cells(on, np.full(on.shape, -1, np.int16), height, 1 / per_stud), cost


def _vivid(lab: np.ndarray) -> np.ndarray:
    """Push photo colours towards how plastic looks.

    Toy bricks are more saturated than photographs of things, while a faint
    tint on a white or grey object is only the room's light.
    """
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    wanted = np.maximum(1.3 * chroma - 3.0, 0.0)
    return np.column_stack([lab[:, 0], lab[:, 1:] * (wanted / np.maximum(chroma, 1e-6))[:, None]])


def _contrast(dims, skin: np.ndarray, lab: np.ndarray, per_stud: float) -> np.ndarray:
    """Weight surface voxels by how much they differ from their surroundings.

    An eye covers a fraction of one stud. Counted by area it loses to the skin
    around it; counted by contrast it keeps its cell.
    """
    sigma = 0.9 * per_stud
    amount = ndimage.gaussian_filter(skin.astype(np.float32), sigma, truncate=2)[skin]
    around = np.empty_like(lab)
    field = np.zeros(dims, np.float32)
    for k in range(3):
        field[skin] = lab[:, k]
        around[:, k] = ndimage.gaussian_filter(field, sigma, truncate=2)[skin] / np.maximum(amount, 1e-6)
    return 4.0 + np.minimum(np.linalg.norm(lab - around, axis=1), 60.0)


def _colour_costs(shape: Shape, on: np.ndarray, origin: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """For every visible cell, how badly each palette colour fits what the photos show there.

    Averaging the difference (capped) instead of the colour keeps edges crisp:
    a cell that is half black and half white becomes one of the two, not grey.
    """
    skin = shape.surface()
    at = (np.argwhere(skin) + 0.5 - origin) / scale
    lab = to_lab(shape.colour[skin])
    # Work on 4,096 or so distinct colours instead of every voxel.
    key = np.round(lab / np.array([2.5, 3.0, 3.0])).astype(np.int32)
    distinct, index = np.unique(key, axis=0, return_inverse=True)
    index = index.ravel()
    centre = np.stack([np.bincount(index, lab[:, k]) for k in range(3)], 1) / np.bincount(index)[:, None]
    fit = np.minimum(difference(_vivid(centre)[:, None], palette_lab()[None]), FAR)
    stand_out = _contrast(shape.solid.shape, skin, lab, float(scale[0]))

    exposed = _exposed(on)
    n_cells = on.size
    total = np.zeros((n_cells, fit.shape[1]))
    weight = np.zeros(n_cells)
    shape3 = np.array(on.shape)
    inside = np.floor(at).astype(np.int64)
    # A surface voxel belongs to its own cell, or to the nearest visible neighbour.
    for shift in [(0, 0, 0)] + [tuple(s * int(k == a) for k in range(3)) for a in range(3) for s in (-1, 1)]:
        c = inside + np.array(shift)
        ok = ((c >= 0) & (c < shape3)).all(1)
        ok[ok] = exposed[tuple(c[ok].T)]
        gap = np.maximum(np.maximum(c - at, at - c - 1), 0).max(1)
        ok &= gap < 0.5
        w = np.where(shift == (0, 0, 0), 1.0, 0.15)
        f = c[ok] @ np.array([on.shape[1] * on.shape[2], on.shape[2], 1])
        for k in range(fit.shape[1]):
            total[:, k] += np.bincount(f, w * stand_out[ok] * fit[index[ok], k], minlength=n_cells)
        weight += np.bincount(f, w * stand_out[ok], minlength=n_cells)
    known = weight > 0
    total[known] /= weight[known, None]
    total = total.reshape(on.shape + (-1,))
    known = known.reshape(on.shape)
    if not known.all():
        idx = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
        total = total[tuple(idx)]
    return total


@njit(cache=True)
def _smooth(cost, exposed, choice, pick, strength, rounds):
    """Let each cell reconsider its colour given its neighbours (iterated conditional modes)."""
    nx, ny, nz, _ = cost.shape
    for _ in range(rounds):
        changed = 0
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    if not exposed[x, y, z]:
                        continue
                    best, low = choice[x, y, z], 1e18
                    for k in pick:
                        e = cost[x, y, z, k]
                        for dx in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                for dz in (-1, 0, 1):
                                    m = abs(dx) + abs(dy) + abs(dz)
                                    if m == 0 or m > 2:
                                        continue
                                    i, j, l = x + dx, y + dy, z + dz
                                    if 0 <= i < nx and 0 <= j < ny and 0 <= l < nz and exposed[i, j, l] and choice[i, j, l] != k:
                                        e += strength * (0.2 if m == 1 else 0.1)
                        if e < low - 1e-9:
                            low, best = e, k
                    if best != choice[x, y, z]:
                        choice[x, y, z] = best
                        changed += 1
        if changed == 0:
            break
    return choice


def choose_colours(cells: Cells, cost: np.ndarray, usable: np.ndarray, limit: int = 12, smooth: float = SMOOTH) -> Cells:
    """Pick a small set of colours that suits the whole model, then colour every visible cell.

    ``usable`` marks palette colours that exist in the pieces being used.
    """
    exposed = _exposed(cells.solid)
    c = cost[exposed]
    options = np.flatnonzero(usable)
    chosen: list[int] = []
    current = np.full(len(c), FAR * 2)
    # Greedy: keep adding the colour that helps most until another barely helps.
    while len(chosen) < limit:
        gain = np.maximum(current[:, None] - c[:, options], 0).sum(0)
        k = int(np.argmax(gain))
        if chosen and gain[k] < 30 + 0.02 * len(c):
            break
        chosen.append(int(options[k]))
        current = np.minimum(current, c[:, options[k]])
    pick = np.array(chosen)
    choice = np.full(cells.solid.shape, -1, np.int16)
    choice[exposed] = pick[np.argmin(c[:, pick], axis=1)]
    choice = _smooth(cost, exposed, choice, pick.astype(np.int64), smooth, 8)
    return Cells(cells.solid, choice, cells.height, cells.studs_per_voxel)


def usable_colours(kind: str) -> np.ndarray:
    """Colours that come as a 1x1 of this kind, so that any single cell can be filled."""
    kinds = ("brick", "plate") if kind == "plates" else ("brick",)
    return np.array([any("1x1" in c[k] for k in kinds[-1:]) for c in colours()])
