"""Fill coloured cells with real LEGO pieces so that the result can be built and holds together.

1. Tile the cells greedily with the biggest pieces that fit.
2. Improve by simulated annealing: lift out a few neighbouring pieces, tile the
   gap again, keep the change if it uses fewer pieces, locks more neighbours
   together, or leaves fewer pieces hanging in the air.
3. Join whatever is still separate, so the model comes out as one piece.

Coordinates are cells: x and z in studs, y in layers (bricks or plates).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .cells import Cells
from .parts import BRICK_HEIGHT, PLATE_HEIGHT, catalogue, colours

EMPTY, ANY = -2, -1
X, Y, Z, W, D, H, COLOUR, PIECE = range(8)
BOND = 0.35                 # value of locking onto one more neighbour, in pieces


@dataclass
class Style:
    """The set of pieces a model may use."""

    name: str
    layer: float            # layer height in studs
    pieces: list[tuple[str, str]]       # (kind, size), e.g. ("brick", "2x4")
    height: list[int]       # height of each piece in layers


def style(name: str) -> Style:
    bricks = [("brick", s) for s in catalogue()["bricks"]]
    if name == "bricks":
        return Style(name, BRICK_HEIGHT, bricks, [1] * len(bricks))
    if name == "plates":
        plates = [("plate", s) for s in catalogue()["plates"]]
        return Style(name, PLATE_HEIGHT, bricks + plates, [3] * len(bricks) + [1] * len(plates))
    raise ValueError(f"unknown style {name!r}")


@dataclass
class Packing:
    bricks: np.ndarray      # (n, 8) ints: x, y, z, width, depth, height, colour, piece
    style: Style
    dims: tuple[int, int, int]
    parts: int              # separate parts left (1 = holds together)
    recoloured: int         # visible cells whose colour changed to make joints
    removed: int            # cells left out because nothing could hold them
    added: int              # extra cells used as straps under one-layer parts


@njit(cache=True, nogil=True)
def _fit(want, owner, mark, now, x, y, z, w, d, h):
    """Colour a piece at this spot would need, ANY if hidden, or -3 if it doesn't fit."""
    nx, ny, nz = want.shape
    if x < 0 or y < 0 or z < 0 or x + w > nx or y + h > ny or z + d > nz:
        return -3
    colour = ANY
    for i in range(x, x + w):
        for j in range(y, y + h):
            for k in range(z, z + d):
                if owner[i, j, k] != -1 or mark[i, j, k] != now:
                    return -3
                c = want[i, j, k]
                if c >= 0:
                    if colour < 0:
                        colour = c
                    elif colour != c:
                        return -3
    return colour


@njit(cache=True, nogil=True)
def _neighbours(owner, b, level, seen):
    """Distinct pieces touching ``b`` in the layer just below (-1) or above (+1)."""
    y = b[Y] - 1 if level < 0 else b[Y] + b[H]
    if y < 0 or y >= owner.shape[1]:
        return 0
    n = 0
    for i in range(b[X], b[X] + b[W]):
        for k in range(b[Z], b[Z] + b[D]):
            o = owner[i, y, k]
            if o < 0:
                continue
            new = True
            for q in range(n):
                if seen[q] == o:
                    new = False
                    break
            if new:
                seen[n] = o
                n += 1
    return n


@njit(cache=True, nogil=True)
def _cost(bricks, owner, ids, count, bond):
    """Cost of a group of pieces together with every joint they take part in."""
    seen = np.zeros(64, np.int32)
    total = 0.0
    for q in range(count):
        b = bricks[ids[q]]
        total += 1.0 + (0.25 if b[W] * b[D] == 1 else 0.0)
        below = _neighbours(owner, b, -1, seen)
        total -= bond * min(below, 4)
        above = _neighbours(owner, b, 1, seen)
        if below == 0 and b[Y] > 0:
            total += 1.5 if above else 12.0         # hangs, or touches nothing at all
        elif above == 0 and b[Y] == 0 and owner.shape[1] > b[H]:
            total += 4.0                            # sits on the table on its own
        for s in range(above):
            outside = True
            for r in range(count):
                if ids[r] == seen[s]:
                    outside = False
                    break
            if outside:
                total -= bond
    return total


@njit(cache=True, nogil=True)
def _put(bricks, alive, owner, slot, x, y, z, w, d, h, colour, piece):
    b = bricks[slot]
    b[X], b[Y], b[Z], b[W], b[D], b[H], b[COLOUR], b[PIECE] = x, y, z, w, d, h, colour, piece
    alive[slot] = True
    owner[x:x + w, y:y + h, z:z + d] = slot


@njit(cache=True, nogil=True)
def _lift(bricks, alive, owner, slot):
    b = bricks[slot]
    alive[slot] = False
    owner[b[X]:b[X] + b[W], b[Y]:b[Y] + b[H], b[Z]:b[Z] + b[D]] = -1


@njit(cache=True, nogil=True)
def _tile(want, owner, mark, now, cells, sizes, allowed, filler, bricks, alive, free, top, out, wild):
    """Fill the marked cells. Returns the number of pieces, or -1 if some cell can't be filled."""
    n = len(cells)
    fx, fz = (1 if np.random.random() < 0.5 else -1), (1 if np.random.random() < 0.5 else -1)
    first_x = np.random.random() < 0.5
    key = np.zeros(n, np.int64)
    for q in range(n):
        a, b = 512 + fx * cells[q, 0], 512 + fz * cells[q, 2]
        key[q] = cells[q, 1] * 1048576 + (a * 1024 + b if first_x else b * 1024 + a)
    placed = 0
    for q in np.argsort(key):
        cx, cy, cz = cells[q]
        if owner[cx, cy, cz] != -1:
            continue
        best, pick, pc = -1e9, -1, 0
        for s in range(len(sizes)):
            w, d, h = sizes[s, 0], sizes[s, 1], sizes[s, 2]
            x = cx if fx > 0 else cx - w + 1
            z = cz if fz > 0 else cz - d + 1
            c = _fit(want, owner, mark, now, x, cy, z, w, d, h)
            if c == -3:
                continue
            c = filler[s] if c == ANY else c
            if c < 0 or not allowed[c, sizes[s, 3]]:
                continue
            value = (w * d * h) ** 0.7 * (1 + wild * np.random.random())
            if value > best:
                best, pick, pc = value, s, c
        if pick < 0 or placed >= len(out) or top[0] == 0:
            return -1 - placed
        w, d, h = sizes[pick, 0], sizes[pick, 1], sizes[pick, 2]
        top[0] -= 1
        slot = free[top[0]]
        _put(bricks, alive, owner, slot, cx if fx > 0 else cx - w + 1, cy, cz if fz > 0 else cz - d + 1, w, d, h, pc, sizes[pick, 3])
        out[placed] = slot
        placed += 1
    return placed


@njit(cache=True, nogil=True)
def _group(bricks, alive, owner, start, extra, limit, ids):
    """``start`` plus a few pieces that touch it."""
    nx, ny, nz = owner.shape
    ids[0] = start
    count = 1
    size = bricks[start, W] * bricks[start, D] * bricks[start, H]
    for _ in range(extra * 3):
        if count > extra:
            break
        b = bricks[ids[np.random.randint(count)]]
        i = b[X] + np.random.randint(b[W])
        j = b[Y] + np.random.randint(b[H])
        k = b[Z] + np.random.randint(b[D])
        side = np.random.randint(10)
        if side < 2:
            i = b[X] - 1
        elif side < 4:
            i = b[X] + b[W]
        elif side < 6:
            k = b[Z] - 1
        elif side < 8:
            k = b[Z] + b[D]
        elif side == 8:
            j = b[Y] - 1
        else:
            j = b[Y] + b[H]
        if i < 0 or j < 0 or k < 0 or i >= nx or j >= ny or k >= nz:
            continue
        o = owner[i, j, k]
        if o < 0:
            continue
        new = True
        for q in range(count):
            if ids[q] == o:
                new = False
        more = bricks[o, W] * bricks[o, D] * bricks[o, H]
        if new and size + more <= limit:
            ids[count] = o
            count += 1
            size += more
    return count


@njit(cache=True, nogil=True)
def _cells_of(bricks, ids, count, mark, now):
    total = 0
    for q in range(count):
        b = bricks[ids[q]]
        total += b[W] * b[D] * b[H]
    out = np.zeros((total, 3), np.int64)
    n = 0
    for q in range(count):
        b = bricks[ids[q]]
        for i in range(b[X], b[X] + b[W]):
            for j in range(b[Y], b[Y] + b[H]):
                for k in range(b[Z], b[Z] + b[D]):
                    out[n, 0], out[n, 1], out[n, 2] = i, j, k
                    mark[i, j, k] = now
                    n += 1
    return out


@njit(cache=True, nogil=True)
def _anneal(want, sizes, allowed, filler, moves, seed, bond):
    np.random.seed(seed)
    solid = np.argwhere(want != EMPTY)
    cap = len(solid) + 64
    bricks = np.zeros((cap, 8), np.int32)
    alive = np.zeros(cap, np.bool_)
    free = np.arange(cap - 1, -1, -1).astype(np.int64)
    top = np.array([cap])
    owner = np.full(want.shape, -1, np.int32)
    mark = np.zeros(want.shape, np.int32)
    for q in range(len(solid)):
        mark[solid[q, 0], solid[q, 1], solid[q, 2]] = 1
    everything = np.zeros(cap, np.int64)
    n = _tile(want, owner, mark, 1, solid, sizes, allowed, filler, bricks, alive, free, top, everything, 0.1)
    if n < 0:
        return bricks, alive, owner, False
    ids, new = np.zeros(8, np.int64), np.zeros(256, np.int64)
    old = np.zeros((8, 8), np.int32)
    now, high = 1, n
    for m in range(moves):
        t = 0.6 * (1 - m / moves) ** 2 + 0.02
        start = np.random.randint(high)
        if not alive[start]:
            continue
        count = _group(bricks, alive, owner, start, 1 + np.random.randint(4), 96, ids)
        before = _cost(bricks, owner, ids, count, bond)
        now += 1
        cells = _cells_of(bricks, ids, count, mark, now)
        for q in range(count):
            old[q] = bricks[ids[q]]
            _lift(bricks, alive, owner, ids[q])
            free[top[0]] = ids[q]
            top[0] += 1
        placed = _tile(want, owner, mark, now, cells, sizes, allowed, filler, bricks, alive, free, top, new,
                       0.3 + 1.2 * np.random.random())
        ok = placed > 0
        if ok:
            after = _cost(bricks, owner, new, placed, bond)
            ok = after <= before or np.random.random() < np.exp((before - after) / t)
        if ok:
            for q in range(placed):
                high = max(high, new[q] + 1)
            continue
        # Undo, returning slots in reverse so the free list ends up as it was.
        for q in range((placed if placed > 0 else -1 - placed) - 1, -1, -1):
            _lift(bricks, alive, owner, new[q])
            free[top[0]] = new[q]
            top[0] += 1
        for q in range(count):
            b = old[q]
            _put(bricks, alive, owner, ids[q], b[X], b[Y], b[Z], b[W], b[D], b[H], b[COLOUR], b[PIECE])
        top[0] -= count
    return bricks, alive, owner, True


@njit(cache=True, nogil=True)
def _components(bricks, owner):
    """Label pieces joined through studs. Returns labels and sizes in cells."""
    n = len(bricks)
    root = np.arange(n)

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    nx, ny, nz = owner.shape
    for i in range(nx):
        for j in range(ny - 1):
            for k in range(nz):
                a, b = owner[i, j, k], owner[i, j + 1, k]
                if a >= 0 and b >= 0 and a != b:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        root[ra] = rb
    size = np.zeros(n, np.int64)
    label = np.zeros(n, np.int64)
    for a in range(n):
        label[a] = find(a)
        size[label[a]] += bricks[a, W] * bricks[a, D] * bricks[a, H]
    return label, size


@njit(cache=True, nogil=True)
def _parts(bricks, alive, owner):
    label, size = _components(bricks, owner)
    n = 0
    for a in range(len(bricks)):
        if alive[a] and label[a] == a:
            n += 1
    return n, label, size


@njit(cache=True, nogil=True)
def _span(want, owner, mark, now, p, q, sizes, allowed, filler, wild):
    """A random piece that covers both cells ``p`` and ``q``: (size index, x, y, z, colour)."""
    best, out = -1.0, (-1, 0, 0, 0, 0)
    x0, x1 = min(p[0], q[0]), max(p[0], q[0])
    z0, z1 = min(p[2], q[2]), max(p[2], q[2])
    for s in range(len(sizes)):
        w, d, h = sizes[s, 0], sizes[s, 1], sizes[s, 2]
        for x in range(x1 - w + 1, x0 + 1):
            for z in range(z1 - d + 1, z0 + 1):
                for y in range(p[1] - h + 1, p[1] + 1):
                    c = _fit(want, owner, mark, now, x, y, z, w, d, h)
                    if c == -3:
                        continue
                    c = filler[s] if c == ANY else c
                    if c < 0 or not allowed[c, sizes[s, 3]]:
                        continue
                    v = (w * d * h) ** 0.5 * (1 + wild * np.random.random())
                    if v > best:
                        best, out = v, (s, x, y, z, c)
    return out


@njit(cache=True, nogil=True)
def _gaps(bricks, alive, owner, label, part):
    """Pairs of side-by-side cells where ``part`` stands next to another part: rows of i, j, k, u, v."""
    nx, ny, nz = owner.shape
    out = np.zeros((4096, 5), np.int64)
    n = 0
    for a in range(len(bricks)):
        if not alive[a] or label[a] != part:
            continue
        b = bricks[a]
        for i in range(b[X], b[X] + b[W]):
            for j in range(b[Y], b[Y] + b[H]):
                for k in range(b[Z], b[Z] + b[D]):
                    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        u, v = i + dx, k + dz
                        if 0 <= u < nx and 0 <= v < nz and owner[u, j, v] >= 0 and label[owner[u, j, v]] != part and n < len(out):
                            out[n, 0], out[n, 1], out[n, 2], out[n, 3], out[n, 4] = i, j, k, u, v
                            n += 1
    return out[:n]


@njit(cache=True, nogil=True)
def _bridge(want, cost, bricks, alive, owner, mark, now, sizes, allowed, filler, free, top, p, q, loosen, parts):
    """Re-tile the pieces at ``p`` and ``q`` with one piece across both. Undone unless it joins parts."""
    wp, wq = want[p], want[q]
    clash = wp >= 0 and wq >= 0 and wp != wq
    if clash:                                       # repaint whichever cell minds less
        if cost[p][wq] - cost[p][wp] < cost[q][wp] - cost[q][wq]:
            want[p] = wq
        else:
            want[q] = wp
    ids, new = np.zeros(8, np.int64), np.zeros(512, np.int64)
    old = np.zeros((8, 8), np.int32)
    ids[0], ids[1] = owner[p], owner[q]
    count = 2
    if loosen:                                      # free a neighbour too, for more room
        extra = np.zeros(8, np.int64)
        if _group(bricks, alive, owner, ids[np.random.randint(2)], 1, 96, extra) == 2 and extra[1] != ids[0] and extra[1] != ids[1]:
            ids[2] = extra[1]
            count = 3
    cells = _cells_of(bricks, ids, count, mark, now)
    for r in range(count):
        old[r] = bricks[ids[r]]
        _lift(bricks, alive, owner, ids[r])
        free[top[0]] = ids[r]
        top[0] += 1
    s, x, y, z, c = _span(want, owner, mark, now, p, q, sizes, allowed, filler, 1.0)
    placed, first = 0, -1
    if s >= 0:
        top[0] -= 1
        first = free[top[0]]
        _put(bricks, alive, owner, first, x, y, z, sizes[s, 0], sizes[s, 1], sizes[s, 2], c, sizes[s, 3])
        placed = _tile(want, owner, mark, now, cells, sizes, allowed, filler, bricks, alive, free, top, new, 0.8)
        if placed >= 0 and _parts(bricks, alive, owner)[0] < parts:
            return True, clash
    for r in range((placed if placed >= 0 else -1 - placed) - 1, -1, -1):
        _lift(bricks, alive, owner, new[r])
        free[top[0]] = new[r]
        top[0] += 1
    if first >= 0:
        _lift(bricks, alive, owner, first)
        free[top[0]] = first
        top[0] += 1
    for r in range(count):
        b = old[r]
        _put(bricks, alive, owner, ids[r], b[X], b[Y], b[Z], b[W], b[D], b[H], b[COLOUR], b[PIECE])
    top[0] -= count
    want[p], want[q] = wp, wq
    return False, False


@njit(cache=True, nogil=True)
def _strap(want, bricks, alive, owner, sizes, allowed, filler, free, top, strap, gaps):
    """Hold a flat, one-layer part with a small piece under (or over) both sides of a gap."""
    nx, ny, nz = want.shape
    best, spot = 1e18, (-1, 0, 0, 0, 0, 0)
    for g in range(len(gaps)):
        i, j, k, u, v = gaps[g]
        for step in (-1, 1):
            y = j + step
            if y < 0 or y >= ny or want[i, y, k] != EMPTY or want[u, y, v] != EMPTY:
                continue
            for c in (want[i, j, k], want[u, j, v]):
                c = filler[strap] if c == ANY else c
                if not allowed[c, sizes[strap, 3]]:
                    continue
                # Prefer underneath, tucked against something, in a colour already there.
                price = (0.0 if step < 0 else 3.0) + (0.0 if want[i, j, k] == want[u, j, v] else 1.0) + 0.1 * np.random.random()
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    for a, b in ((i, k), (u, v)):
                        if 0 <= a + dx < nx and 0 <= b + dz < nz and want[a + dx, y, b + dz] != EMPTY:
                            price -= 0.4
                if price < best:
                    best, spot = price, (i, y, k, u, v, c)
    i, y, k, u, v, c = spot
    if i < 0:
        return False
    s = strap if u != i else strap + 1
    top[0] -= 1
    _put(bricks, alive, owner, free[top[0]], min(i, u), y, min(k, v), sizes[s, 0], sizes[s, 1], sizes[s, 2], c, sizes[s, 3])
    want[i, y, k] = want[u, y, v] = c
    return True


@njit(cache=True, nogil=True)
def _join(want, cost, bricks, alive, owner, sizes, allowed, filler, strap, dot, seed, crumb):
    """Join separate parts until one is left, starting with the smallest.

    In order of preference: one piece across a gap; the same with one cell
    repainted; a strap underneath; a filled corner that gives a piece room to
    cross; and, for crumbs nothing can hold, leaving them out.
    """
    np.random.seed(seed)
    cap = len(bricks)
    free = np.zeros(cap, np.int64)
    top = np.array([0])
    for a in range(cap - 1, -1, -1):
        if not alive[a]:
            free[top[0]] = a
            top[0] += 1
    mark = np.zeros(want.shape, np.int32)
    given_up = np.zeros(cap, np.bool_)
    now = recoloured = removed = added = 0
    ny = want.shape[1]
    while True:
        parts, label, size = _parts(bricks, alive, owner)
        if parts <= 1:
            break
        small = main = -1
        for a in range(cap):
            if alive[a] and label[a] == a and (main < 0 or size[a] > size[main]):
                main = a
        for a in range(cap):
            if alive[a] and label[a] == a and a != main and not given_up[a] and (small < 0 or size[a] < size[small]):
                small = a
        if small < 0:
            break
        gaps = _gaps(bricks, alive, owner, label, small)
        done = False
        tries = 0 if len(gaps) == 0 else 30 + 6 * min(len(gaps), 60)
        for t in range(tries):
            i, j, k, u, v = gaps[np.random.randint(len(gaps))]
            p, q = (i, j, k), (u, j, v)
            if t < tries // 3 and want[p] >= 0 and want[q] >= 0 and want[p] != want[q]:
                continue                            # first look for a joint that keeps every colour
            now += 1
            done, clash = _bridge(want, cost, bricks, alive, owner, mark, now, sizes, allowed, filler, free, top, p, q, t % 3 > 0, parts)
            if done:
                recoloured += clash
                break
        if not done and len(gaps) and _strap(want, bricks, alive, owner, sizes, allowed, filler, free, top, strap, gaps):
            added += 2
            done = True
        if not done:
            for t in range(min(4 * len(gaps), 200)):
                i, j, k, u, v = gaps[np.random.randint(len(gaps))]
                y = j - 1 if t % 2 else j + 1
                if y < 0 or y >= ny:
                    continue
                e, f = (i, y, k), (u, y, v)         # the cells below (or above) the gap
                if want[e] != EMPTY:
                    e, f = f, e
                if want[e] != EMPTY or want[f] == EMPTY:
                    continue
                c = want[i, j, k] if e == (i, y, k) else want[u, j, v]
                c = filler[dot] if c == ANY else c
                want[e] = c
                top[0] -= 1
                slot = free[top[0]]
                _put(bricks, alive, owner, slot, e[0], e[1], e[2], 1, 1, 1, c, sizes[dot, 3])
                now += 1
                done, clash = _bridge(want, cost, bricks, alive, owner, mark, now, sizes, allowed, filler, free, top, e, f, t % 3 > 0, parts)
                if done:
                    added += 1
                    recoloured += clash
                    break
                _lift(bricks, alive, owner, slot)
                free[top[0]] = slot
                top[0] += 1
                want[e] = EMPTY
        if done:
            given_up[:] = False
        elif size[small] <= crumb:
            for a in range(cap):
                if alive[a] and label[a] == small:
                    b = bricks[a].copy()
                    _lift(bricks, alive, owner, a)
                    want[b[X]:b[X] + b[W], b[Y]:b[Y] + b[H], b[Z]:b[Z] + b[D]] = EMPTY
                    free[top[0]] = a
                    top[0] += 1
                    removed += b[W] * b[D] * b[H]
        else:
            given_up[small] = True
    return parts, recoloured, removed, added


def _tables(st: Style, want: np.ndarray):
    """Piece sizes in both directions, which colours each comes in, and a colour for hidden pieces."""
    allowed = np.array([[size in c[kind] for kind, size in st.pieces] for c in colours()])
    sizes = []
    for i, ((_, size), h) in enumerate(zip(st.pieces, st.height)):
        a, b = map(int, size.split("x"))
        sizes += ([(b, a, h, i)] if a != b else []) + [(a, b, h, i)]     # long side along x first
    sizes = np.array(sizes, np.int64)
    # Hidden pieces take the model's most common colour, so they add no new lots to buy.
    used = np.bincount(want[want >= 0], minlength=len(allowed)) + 1e-3 * allowed.sum(1)
    filler = np.array([int(np.argmax(np.where(allowed[:, i], used, -1))) if allowed[:, i].any() else -1 for i in sizes[:, 3]])
    return sizes, allowed, filler


def pack(cells: Cells, cost: np.ndarray, name: str = "bricks", effort: float = 1.0, seed: int = 1) -> Packing:
    """Tile ``cells`` with real pieces. ``cost`` is each cell's price for each palette colour."""
    st = style(name)
    if abs(st.layer - cells.height) > 1e-6:
        raise ValueError("cells were sampled for a different layer height")
    want = np.where(cells.solid, np.where(cells.colour >= 0, cells.colour, ANY), EMPTY).astype(np.int32)
    sizes, allowed, filler = _tables(st, want)
    small = [i for i, (k, s) in enumerate(st.pieces) if s == "1x1" and st.height[i] == 1][0]
    bad = [c for c in np.unique(want[want >= 0]) if not allowed[c, small]]
    if bad:
        raise ValueError(f"no 1x1 exists in {[colours()[c]['name'] for c in bad]}")
    n = int(cells.solid.sum())
    moves = int(effort * np.clip(90 * n, 30_000, 500_000))
    bricks, alive, owner, ok = _anneal(want, sizes, allowed, filler, moves, seed, BOND)
    if not ok:
        raise RuntimeError("the cells could not be tiled")
    # The strap is a one-layer 1x2, stored as a (2 along x) row followed by its turned twin.
    strap = next(i for i, (w, d, h, _) in enumerate(sizes) if (w, d, h) == (2, 1, 1))
    dot = next(i for i, (w, d, h, _) in enumerate(sizes) if (w, d, h) == (1, 1, 1))
    parts, recoloured, removed, added = _join(want, cost.astype(np.float32), bricks, alive, owner, sizes, allowed, filler,
                                              strap, dot, seed, max(3, int(0.02 * n)))
    out = bricks[alive]
    out = out[np.lexsort((out[:, Z], out[:, X], out[:, Y]))]
    low = out[:, [X, Y, Z]].min(0)
    out[:, [X, Y, Z]] -= low
    dims = tuple(int(v) for v in (out[:, [X, Y, Z]] + out[:, [W, H, D]]).max(0))
    return Packing(out, st, dims, int(parts), int(recoloured), int(removed), int(added))


def check(p: Packing) -> list[str]:
    """Everything that must be true of a buildable model; returns what is wrong."""
    wrong = []
    grid = np.zeros(p.dims, np.int32)
    for i, b in enumerate(p.bricks):
        spot = grid[b[X]:b[X] + b[W], b[Y]:b[Y] + b[H], b[Z]:b[Z] + b[D]]
        if spot.size != b[W] * b[D] * b[H]:
            wrong.append(f"piece {i} is out of bounds")
        if spot.any():
            wrong.append(f"piece {i} overlaps another")
        spot[...] = i + 1
        kind, size = p.style.pieces[b[PIECE]]
        if sorted(map(int, size.split("x"))) != sorted((b[W], b[D])) or p.style.height[b[PIECE]] != b[H]:
            wrong.append(f"piece {i} is not a {size}")
        if size not in colours()[b[COLOUR]][kind]:
            wrong.append(f"{kind} {size} is not made in {colours()[b[COLOUR]]['name']}")
    alive = np.ones(len(p.bricks), bool)
    parts, _, _ = _parts(p.bricks, alive, grid - 1)
    if parts != 1:
        wrong.append(f"the model is in {parts} parts")
    return wrong
