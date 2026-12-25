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
NOTICEABLE = 5.0            # colour differences smaller than this look the same on a model
RARE = 3.0                  # handicap for a colour made in hardly any sizes
FAR = 30.0                  # beyond this a colour is simply wrong; more wrong doesn't matter


@dataclass
class Cells:
    solid: np.ndarray       # bool (nx, ny, nz)
    colour: np.ndarray      # int16 index into the palette; -1 where nobody can see it
    height: float           # cell height in studs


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


@njit(cache=True, nogil=True)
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


def _keep_sheets(on: np.ndarray, solid: np.ndarray, edges: list[np.ndarray], frac: np.ndarray) -> np.ndarray:
    """Turn on one layer of cells along thin walls (a cup, a sail, a glass door).

    A sheet thinner than half a cell never fills one, yet it crosses the whole
    cell. Seen along its normal it covers most of the cell's face.
    """
    starts = [np.searchsorted(np.arange(n) + 0.5, e[:-1]).clip(0, n - 1) for n, e in zip(solid.shape, edges)]
    out = on.copy()
    for a in range(3):
        face = np.logical_or.reduceat(solid, starts[a], axis=a).astype(np.float32)
        for b in range(3):
            if b != a:
                size = np.diff(np.append(starts[b], solid.shape[b]))
                shape = [-1 if k == b else 1 for k in range(3)]
                face = np.add.reduceat(face, starts[b], axis=b) / np.maximum(size, 1).reshape(shape)
        thin = np.moveaxis((face >= 0.6) & ~on, a, 0)
        solid_line, fill, target = np.moveaxis(on, a, 0), np.moveaxis(frac, a, 0), np.moveaxis(out, a, 0)
        n = len(thin)
        for i in range(n):
            here = thin[i]
            if not here.any():
                continue
            before = solid_line[i - 1] if i else np.zeros_like(here)
            after = solid_line[i + 1] if i < n - 1 else np.zeros_like(here)
            # A sheet that straddles two cells goes to the fuller one.
            left = np.where(thin[i - 1], fill[i - 1], -1) if i else np.full(here.shape, -1.0)
            right = np.where(thin[i + 1], fill[i + 1], -1) if i < n - 1 else np.full(here.shape, -1.0)
            target[i] |= here & ~before & ~after & (fill[i] >= left) & (fill[i] > right)
    return out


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


def _ground_feet(on: np.ndarray, reach: int) -> np.ndarray:
    """Lengthen legs that end just short of the table, so the model doesn't wobble."""
    for y in range(1, min(reach, on.shape[1] - 1) + 1):
        label, count = ndimage.label(on[:, y])
        resting = np.unique(label[on[:, y] & on[:, y - 1]])
        for k in range(1, count + 1):
            if k not in resting:
                on[:, :y][np.repeat((label == k)[:, None], y, axis=1)] = True
    return on


def _snap(solid: np.ndarray, axis: int, cell: float, resting: bool) -> np.ndarray:
    """Cell boundaries along one axis, nudged so that flat faces fall between bricks.

    A wall that ends halfway through a stud is a coin toss for every stud along
    it and comes out striped. Stretching the grid by up to 4% and sliding it
    makes most walls land on a boundary, and nobody can see the difference.
    """
    n = solid.shape[axis]
    lines = np.moveaxis(solid, axis, 0).reshape(n, -1).astype(np.float32)
    table = np.vstack([np.zeros((1, lines.shape[1]), np.float32), lines.cumsum(0)])
    best = None
    for stretch in (1.0, 0.98, 1.02, 0.96, 1.04):
        step = cell * stretch
        for phase in (0.0,) if resting else np.arange(8) / 8:
            if resting:
                edges = np.arange(0, np.ceil(n / step - 1e-6) + 1) * step
            else:
                half = np.ceil(n / 2 / step) + 1
                edges = n / 2 + (np.arange(-half, half + 1) + phase) * step
            e = np.clip(edges, 0, n)
            low = np.minimum(e.astype(int), n - 1)
            t = (e - low)[:, None].astype(np.float32)
            share = np.diff(table[low] * (1 - t) + table[low + 1] * t, axis=0) / step
            unsure = np.minimum(share, 1 - share).sum() * step + abs(stretch - 1) * 0.25 * lines.sum() / n * cell
            if best is None or unsure < best[0] - 1e-6:
                best = (unsure, edges)
    edges = best[1]
    inside = np.flatnonzero((edges[1:] > 0) & (edges[:-1] < n))
    return edges[inside[0]:inside[-1] + 2]


def _layout(shape: Shape, size: float, height: float):
    """Filled share of every cell, and the cell boundaries in voxel units."""
    per_stud = max(shape.solid.shape) / size
    edges = [_snap(shape.solid, a, per_stud * (height if a == 1 else 1), a == 1) for a in range(3)]
    return _fractions(shape.solid, edges), edges


def to_cells(shape: Shape, size: int, height: float) -> tuple[Cells, np.ndarray]:
    """Cells for a model ``size`` studs along its longest side, and each cell's colour costs."""
    frac, edges = _layout(shape, size, height)
    on = _keep_sheets(frac >= 0.5, shape.solid, edges, frac)
    scale = np.array([e[1] - e[0] for e in edges])
    origin = np.array([e[0] for e in edges])
    vox = (np.argwhere(shape.solid) + 0.5 - origin) / scale
    cell = np.minimum(np.maximum(vox.astype(np.int64), 0), np.array(on.shape) - 1)
    flat = cell[:, 0] * on.shape[1] * on.shape[2] + cell[:, 1] * on.shape[2] + cell[:, 2]
    _cover_thin(vox, flat, 1 / scale, on, frac, on.shape)
    on = _join(on, frac)
    first = int(np.flatnonzero(on.any(axis=(0, 2)))[0])
    on[:, first:] = _ground_feet(on[:, first:], 1 if height > 1 else 2)
    box = [np.flatnonzero(on.any(axis=tuple(b for b in range(3) if b != a))) for a in range(3)]
    crop = tuple(slice(b[0], b[-1] + 1) for b in box)
    offset = np.array([b[0] for b in box])
    on = on[crop]
    cost = _colour_costs(shape, on, origin + offset * scale, scale)
    return Cells(on, np.full(on.shape, -1, np.int16), height), cost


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


@njit(cache=True, nogil=True)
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


def _worth(better: np.ndarray) -> np.ndarray:
    """Value of a colour improvement: nothing if it can't be noticed, more if it is striking (an eye)."""
    return np.maximum(better - NOTICEABLE, 0) * (1 + np.maximum(better, 0) / 10)


def choose_colours(cells: Cells, cost: np.ndarray, style: str, limit: int = 12, smooth: float = SMOOTH) -> Cells:
    """Pick a small set of colours that suits the whole model, then colour every visible cell."""
    exposed = _exposed(cells.solid)
    kind = "plate" if style == "plates" else "brick"
    # Only colours sold as a 1x1, so that any single cell can be filled. Colours
    # that come in few sizes cost more pieces and are harder to find.
    options = np.array([i for i, c in enumerate(colours()) if "1x1" in c[kind]])
    sizes = np.array([len(colours()[i][kind]) for i in options])
    c = cost[exposed][:, options] + RARE * (1 - sizes / sizes.max())
    price = 20 + 0.008 * len(c)                         # what one more colour has to be worth

    # Greedy: keep adding the colour that helps most until another barely helps.
    # Improvements too small to notice don't count, or a plain yellow duck
    # would come out in patches of two nearly identical yellows.
    chosen: list[int] = []
    current = np.full(len(c), FAR * 2)
    while len(chosen) < limit:
        gain = _worth(current[:, None] - c).sum(0) if chosen else (current[:, None] - c).sum(0)
        k = int(np.argmax(gain))
        if chosen and gain[k] < price:
            break
        chosen.append(k)
        current = np.minimum(current, c[:, k])
    # The first picks were made before the others were known, so reconsider each.
    for _ in range(3):
        before = list(chosen)
        for i in range(len(chosen)):
            rest = chosen[:i] + chosen[i + 1:]
            base = c[:, rest].min(1) if rest else np.full(len(c), FAR * 2)
            total = np.minimum(base[:, None], c).sum(0)
            total[rest] = np.inf
            k = int(np.argmin(total))
            if total[k] < total[chosen[i]] - 1e-6:
                chosen[i] = k
        i = 0
        while len(chosen) > 1 and i < len(chosen):
            rest = c[:, chosen[:i] + chosen[i + 1:]].min(1)
            if _worth(rest - c[:, chosen[i]]).sum() < price:
                chosen.pop(i)
            else:
                i += 1
        if chosen == before:
            break

    pick = options[chosen]
    choice = np.full(cells.solid.shape, -1, np.int16)
    choice[exposed] = pick[np.argmin(c[:, chosen], axis=1)]
    choice = _smooth(cost, exposed, choice, pick.astype(np.int64), smooth, 8)
    return Cells(cells.solid, choice, cells.height)


def hollow(cells: Cells) -> Cells:
    """Leave out the middle of thick parts, as brick sculptors do. It saves pieces, and nobody can see it.

    Walls, floor and roof stay two studs thick, or three on large models. The
    roof closes by one stud a layer, so each piece of it rests on the one below.
    """
    solid = np.pad(cells.solid, 1)
    wall = 2 if max(cells.solid.shape[0], cells.solid.shape[2]) < 32 else 3
    slab = max(2, round(wall / cells.height))
    square = np.ones((3, 1, 3), bool)
    hole = ndimage.binary_erosion(solid, square, iterations=wall)
    near = ndimage.binary_erosion(solid, square)
    for k in range(1, slab + 1):                        # nothing but material this far above and below
        hole[:, k:-k] &= near[:, 2 * k:] & near[:, :-2 * k] if hole.shape[1] > 2 * k else False
        hole[:, :k] = hole[:, -k:] = False
    # Slits and pockets too small to save a piece only weaken the walls.
    hole = ndimage.binary_opening(hole, np.ones((2, 1, 2), bool))
    label, count = ndimage.label(hole, FACES)
    size = np.bincount(label.ravel(), minlength=count + 1)
    hole &= (size >= 16 * slab)[label]
    fill = solid & ~hole
    for y in range(solid.shape[1] - 2, 0, -1):
        if not hole[:, y].any():
            continue
        away = ndimage.distance_transform_edt(~fill[:, y])
        held = ndimage.binary_dilation(fill[:, y], np.ones((3, 3), bool))
        for x, z in np.argwhere(fill[:, y + 1] & hole[:, y] & ~held):
            near_by = away[x - 1:x + 2, z - 1:z + 2]    # step towards the closest wall
            i, k = np.unravel_index(np.argmin(near_by), near_by.shape)
            fill[x - 1 + i, y, z - 1 + k] = True
    left = fill[1:-1, 1:-1, 1:-1]
    return Cells(left, np.where(left, cells.colour, -1).astype(np.int16), cells.height)
