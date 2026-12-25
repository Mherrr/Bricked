"""A finished brick model: pieces in build order, a parts list, and whether it stands up.

Heights are in plates here (a brick is three plates), so that bricks, plates
and a stand can share one grid.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property, lru_cache

import numpy as np

from .bricks import COLOUR, D, H, PIECE, W, X, Y, Z, Packing
from .parts import STUD_MM, catalogue, colours

PLATE_MM = 3.2
GRAMS_PER_CELL = 0.105      # one stud by one plate, averaged over common pieces


@lru_cache(maxsize=1)
def pieces() -> list[dict]:
    """Every piece the app can use; a piece's position in this list is its number."""
    table = catalogue()
    out = []
    for group, kind, height in (("bricks", "brick", 3), ("plates", "plate", 1), ("stands", "stand", 1)):
        for size, codes in table[group].items():
            a, b = map(int, size.split("x"))
            out.append({"kind": kind, "size": size, "a": a, "b": b, "height": height, **codes})
    return out


@dataclass
class Model:
    bricks: np.ndarray          # (n, 8) ints: x, y, z, width, depth, height, colour, piece
    step: np.ndarray            # (n,) which build step places the piece
    under: np.ndarray           # (n,) True when it clips on from below
    section: np.ndarray         # (steps,) what each step builds: 0 the model itself, 1, 2, ... a section to join on later
    joins: list                 # for section 1, 2, ...: (the section it goes into, the step in which it does)
    size: int
    style: str
    notes: dict = field(default_factory=dict)

    @property
    def dims(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in (self.bricks[:, [X, Y, Z]] + self.bricks[:, [W, H, D]]).max(0))

    @property
    def millimetres(self) -> tuple[int, int, int]:
        x, y, z = self.dims
        return round(x * STUD_MM), round(y * PLATE_MM), round(z * STUD_MM)

    @property
    def steps(self) -> int:
        return int(self.step.max()) + 1 if len(self.step) else 0

    @cached_property
    def grid(self) -> np.ndarray:
        return owners(self.bricks)

    def _within(self, section: int, last: int) -> np.ndarray:
        """Pieces that are part of ``section`` once step ``last`` is done, joined sections included."""
        inside = np.zeros(len(self.joins) + 1, bool)
        for k in range(len(inside)):
            at = k
            while at != section and at > 0 and self.joins[at - 1][1] <= last:
                at = self.joins[at - 1][0]
            inside[k] = at == section
        return (self.step <= last) & inside[self.section[self.step]]

    def shown(self, step: int) -> np.ndarray:
        """Pieces on the table after a step: the model so far, or the section being built."""
        return self._within(self.section[step], step)

    def added(self, step: int) -> np.ndarray:
        """Pieces that are new in a step, with any finished section that goes on in it."""
        return self.shown(step) & ~self._within(self.section[step], step - 1)

    def joining(self, step: int) -> list[int]:
        """Sections that go on in this step."""
        return [k for k, (_, at) in enumerate(self.joins, 1) if at == step]

    def box(self, section: int) -> tuple[np.ndarray, np.ndarray]:
        """Lowest and highest corner of a finished section."""
        b = self.bricks[self._within(section, self.joins[section - 1][1] - 1 if section else self.steps)]
        return b[:, [X, Y, Z]].min(0), (b[:, [X, Y, Z]] + b[:, [W, H, D]]).max(0)

    def parts_list(self) -> list[dict]:
        """What to buy, biggest pieces first within each colour."""
        count = Counter((int(b[COLOUR]), int(b[PIECE])) for b in self.bricks)
        used = Counter(int(c) for c in self.bricks[:, COLOUR])
        rows = []
        for (c, p), n in sorted(count.items(), key=lambda t: (-used[t[0][0]], t[0][0], pieces()[t[0][1]]["kind"], -t[0][1])):
            piece, colour = pieces()[p], colours()[c]
            kind = "Plate" if piece["kind"] != "brick" else "Brick"
            rows.append({"quantity": n, "name": f"{kind} {piece['size'].replace('x', ' × ')}", "colour": colour["name"],
                         "hex": colour["hex"], "piece": p, "colour_index": c, "part": piece["part"],
                         "bricklink": piece["bricklink"], "bricklink_colour": colour["bricklink"],
                         "ldraw": piece["ldraw"], "ldraw_colour": colour["ldraw"], "rebrickable_colour": colour["id"]})
        return rows

    def to_json(self) -> dict:
        used = sorted({int(c) for c in self.bricks[:, COLOUR]})
        kinds = sorted({int(p) for p in self.bricks[:, PIECE]})
        rows = np.column_stack([self.bricks, self.step, self.under.astype(int)])
        return {
            "version": 1, "size": self.size, "style": self.style, "dims": self.dims, "millimetres": self.millimetres,
            "steps": self.steps, "step_section": self.section.tolist(), "joins": [list(j) for j in self.joins], "notes": self.notes,
            "colours": {str(c): {k: colours()[c][k] for k in ("name", "hex")} for c in used},
            "pieces": {str(p): {k: pieces()[p][k] for k in ("kind", "size", "part")} for p in kinds},
            "bricks": rows.astype(int).ravel().tolist(),
        }

    @classmethod
    def from_json(cls, data: dict) -> "Model":
        rows = np.array(data["bricks"], np.int32).reshape(-1, 10)
        return cls(rows[:, :8], rows[:, 8], rows[:, 9].astype(bool), np.array(data["step_section"], np.int32),
                   [tuple(j) for j in data["joins"]], data["size"], data["style"], data["notes"])


def section_name(k: int) -> str:
    """A, B, ... Z, AA, AB, ... for section 1, 2, ..."""
    name = ""
    while k > 0:
        k, letter = divmod(k - 1, 26)
        name = chr(65 + letter) + name
    return name


def owners(bricks: np.ndarray) -> np.ndarray:
    dims = (bricks[:, [X, Y, Z]] + bricks[:, [W, H, D]]).max(0)
    grid = np.full(tuple(dims), -1, np.int32)
    for i, b in enumerate(bricks):
        grid[b[X]:b[X] + b[W], b[Y]:b[Y] + b[H], b[Z]:b[Z] + b[D]] = i
    return grid


def joints(bricks: np.ndarray) -> tuple[list[list[int]], list[list[int]]]:
    """For each piece, the pieces it stands on and the pieces standing on it."""
    grid = owners(bricks)
    below: list[set[int]] = [set() for _ in bricks]
    above: list[set[int]] = [set() for _ in bricks]
    lower, upper = grid[:, :-1], grid[:, 1:]
    touch = (lower >= 0) & (upper >= 0) & (lower != upper)
    for a, b in set(zip(lower[touch].tolist(), upper[touch].tolist())):
        below[b].add(a)
        above[a].add(b)
    return [sorted(s) for s in below], [sorted(s) for s in above]


def _hull(points: np.ndarray) -> np.ndarray:
    pts = sorted(set(map(tuple, points.tolist())))
    def half(seq):
        out = []
        for p in seq:
            while len(out) > 1 and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) <= (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]):
                out.pop()
            out.append(p)
        return out[:-1]
    return np.array(half(pts) + half(reversed(pts)), float)


def balance(bricks: np.ndarray) -> tuple[float, float]:
    """How well it stands: studs from the centre of mass to the nearest tipping edge, and the
    angle in degrees it can be tilted before it falls. Negative means it falls on its own."""
    volume = (bricks[:, W] * bricks[:, D] * bricks[:, H]).astype(float)
    middle = bricks[:, [X, Y, Z]] + bricks[:, [W, H, D]] / 2
    centre = (middle * volume[:, None]).sum(0) / volume.sum()
    feet = bricks[bricks[:, Y] == 0]
    corners = np.concatenate([feet[:, [X, Z]] + feet[:, [W, D]] * np.array(o) for o in ((0, 0), (1, 0), (0, 1), (1, 1))])
    ring = _hull(corners)
    nxt = np.roll(ring, -1, axis=0)
    edge = nxt - ring
    inside = (edge[:, 0] * (centre[2] - ring[:, 1]) - edge[:, 1] * (centre[0] - ring[:, 0])) / np.linalg.norm(edge, axis=1)
    margin = float(inside.min())
    height = centre[1] * PLATE_MM / STUD_MM
    return margin, float(np.degrees(np.arctan2(margin, max(height, 1e-6))))


def _slab(w: int, d: int, colour: int) -> np.ndarray:
    """A ``w`` by ``d`` stand too big for one plate: two layers of large plates.

    Sides are multiples of 8. The second layer is shifted by half a plate both
    ways, so each of its plates covers a corner where four lower ones meet.
    """
    number = {(p["a"], p["b"]): i for i, p in enumerate(pieces()) if p["kind"] == "stand"}

    def runs(length: int, first: int):
        at, run = 0, first
        while at < length:
            run = min(run, length - at)
            yield at, run
            at, run = at + run, 16

    out = []
    for y, first in ((0, 16), (1, 8)):
        for x, a in runs(w, first):
            for z, b in runs(d, first):
                out.append((x, y, z, a, b, 1, colour, number[min(a, b), max(a, b)]))
    return np.array(out, np.int32)


def add_stand(bricks: np.ndarray, colour: int, steady: float = 12.0) -> np.ndarray:
    """Put the smallest stand under the model that keeps it up when it is nudged."""
    feet = bricks[bricks[:, Y] == 0]
    lo, hi = feet[:, [X, Z]].min(0), (feet[:, [X, Z]] + feet[:, [W, D]]).max(0)
    volume = (bricks[:, W] * bricks[:, D] * bricks[:, H]).astype(float)
    middle = (bricks[:, [X, Y, Z]] + bricks[:, [W, H, D]] / 2)
    centre = (middle * volume[:, None]).sum(0) / volume.sum()
    need = max(1.0, np.tan(np.radians(steady)) * (centre[1] + 1) * PLATE_MM / STUD_MM)
    lo = np.minimum(lo, np.floor(centre[[0, 2]] - need)).astype(int)
    hi = np.maximum(hi, np.ceil(centre[[0, 2]] + need)).astype(int)
    span = hi - lo
    have = colours()[colour]["stand"]
    fits = []
    for i, p in enumerate(pieces()):
        if p["kind"] == "stand" and p["size"] in have:
            for w, d in ((p["a"], p["b"]), (p["b"], p["a"])):
                if w >= span[0] and d >= span[1]:
                    fits.append((w * d, i, w, d))
    if fits:
        _, i, w, d = min(fits)
        plate = np.array([[0, 0, 0, w, d, 1, colour, i]], bricks.dtype)
    else:
        w, d = (int(np.ceil(s / 8)) * 8 for s in span)
        plate = _slab(w, d, colour)
    plate[:, X] += lo[0] - (w - span[0]) // 2
    plate[:, Z] += lo[1] - (d - span[1]) // 2
    out = bricks.copy()
    out[:, Y] += plate[:, Y].max() + 1
    out = np.vstack([plate, out])
    out[:, [X, Z]] -= out[:, [X, Z]].min(0)
    return out


def stand_colours() -> list[int]:
    """Colours a stand can be, plain ones first."""
    first = ["Dark Bluish Gray", "Black", "Light Bluish Gray", "Tan", "White"]
    names = [c["name"] for c in colours()]
    return [names.index(n) for n in first if len(colours()[names.index(n)]["stand"]) >= 6]


def finish(p: Packing, size: int, stand: str = "auto") -> Model:
    """Turn a packing into a model: common units, a stand if it needs one, and build steps.

    ``stand`` is "auto", "always" or "never".
    """
    from .steps import plan

    unit = 3 if p.style.name == "bricks" else 1
    bricks = p.bricks.copy()
    bricks[:, [Y, H]] *= unit
    margin, angle = balance(bricks)
    on_stand = False
    if stand == "always" or (stand == "auto" and (margin < 0.4 or angle < 6.0)):
        used = np.bincount(bricks[:, COLOUR], minlength=len(colours()))
        choice = sorted(stand_colours(), key=lambda c: used[c] > 0.5 * len(bricks))
        bricks, on_stand = add_stand(bricks, choice[0]), True
        margin, angle = balance(bricks)
    order = plan(bricks)
    notes = {"stand": on_stand, "tips_at_degrees": round(angle, 1), "stands": margin > 0.1,
             "straps": p.added, "repainted": p.recoloured, "left_out": p.removed, "separate_parts": p.parts,
             "grams": round(float((bricks[:, W] * bricks[:, D] * bricks[:, H]).sum()) * GRAMS_PER_CELL)}
    return Model(bricks[order.bricks], np.array(order.step, np.int32), np.array(order.under, bool),
                 np.array(order.section, np.int32), order.joins, size, p.style.name, notes)
