"""Work out an order in which a person can actually put the pieces together."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bricks import D, H, W, X, Y, Z
from .model import joints

CLIP = 3        # up to this many joined pieces are clipped on from below; more become a section of their own


@dataclass
class Order:
    bricks: list[int] = field(default_factory=list)     # positions in the input, in the order they go on
    step: list[int] = field(default_factory=list)       # the step of each of those
    under: list[bool] = field(default_factory=list)     # True when it clips on from below
    section: list[int] = field(default_factory=list)    # for each step, the section it builds; 0 is the model itself
    joins: list[tuple[int, int]] = field(default_factory=list)  # for section 1, 2, ...: what it goes into, and in which step


def plan(bricks: np.ndarray) -> Order:
    """Build order for a model.

    Pieces go on layer by layer, so nothing is ever in the way of the next one.
    A piece with nothing beneath it waits for the first piece that can hold it
    from above. If only a few pieces are waiting there, they are clipped under
    that piece before it goes on, which lets a wide overhang such as a chair
    seat grow outwards from its legs. If it is a whole tower, it is built first,
    on its own and in the same way, and then joined on: a section.
    """
    n = len(bricks)
    below, above = joints(bricks)
    placed, waiting = np.zeros(n, bool), np.zeros(n, bool)
    middle = bricks[:, [X, Z]] + bricks[:, [W, D]] / 2
    # Large models have large, plain layers, where more pieces to a step are still easy to follow.
    limit = int(np.clip(round(n / 45), 3, 12) + np.clip((n - 1500) // 500, 0, 8))
    out = Order()

    def new_step(section: int) -> int:
        out.section.append(section)
        return len(out.section) - 1

    def add(step: int, piece: int, under: bool = False) -> None:
        out.bricks.append(piece)
        out.step.append(step)
        out.under.append(under)
        placed[piece] = True

    def hanging(piece: int) -> list[list[int]]:
        """The groups of joined, waiting pieces that ``piece`` picks up."""
        groups = []
        for first in below[piece]:
            group, todo = [], [first]
            while todo:
                j = todo.pop()
                if waiting[j]:
                    waiting[j] = False
                    group.append(j)
                    todo += below[j] + above[j]
            if group:
                groups.append(sorted(group, key=lambda j: -bricks[j, Y]))
        return groups

    def build(members: np.ndarray, section: int) -> None:
        now, room, last = -1, 0, None
        layers = np.unique(bricks[members, Y])
        for y in layers:
            left = set(members[bricks[members, Y] == y].tolist())
            ready = {i for i in left if y == layers[0] or any(placed[j] for j in below[i])}
            here = None
            while ready:
                # Carry on next to the last piece, so that each step stays in one area.
                i = min(ready, key=lambda i: (abs(middle[i] - here).sum() if here is not None else middle[i].sum(), i))
                ready.discard(i)
                left.discard(i)
                here = middle[i]
                groups = hanging(i)
                clips = [j for g in groups if len(g) <= CLIP for j in g]
                towers = [g for g in groups if len(g) > CLIP]
                joining = []
                for g in towers:
                    out.joins.append((section, -1))
                    joining.append(len(out.joins))
                    build(np.array(g), len(out.joins))
                if towers:                          # a step just for joining them on
                    now, room = new_step(section), 0
                    for k in joining:
                        out.joins[k - 1] = (section, now)
                elif now < 0 or 1 + len(clips) > room or (y != last and room < limit - 2):
                    now, room = new_step(section), limit
                for j in clips:
                    add(now, j, under=True)
                add(now, i)
                room -= 1 + len(clips)
                last = y
                for g in groups:                    # these can now carry others in this layer
                    for j in g:
                        ready.update(k for k in above[j] if k in left)
            waiting[list(left)] = True

    build(np.arange(n), 0)
    for i in np.flatnonzero(~placed):               # only if the model is in several parts
        add(new_step(0), int(i))
    return out
