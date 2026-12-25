"""Work out an order in which a person can actually put the pieces together."""

from __future__ import annotations

import numpy as np

from .bricks import D, H, W, X, Y, Z
from .model import joints


def plan(bricks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build order, step number and "clips on from below" flag for every piece.

    Pieces go on layer by layer, so nothing is ever in the way of the next one.
    A piece with nothing beneath it waits for the first piece that can hold it
    from above. The two are pressed together first and go on in the same step,
    which lets a wide overhang such as a chair seat grow outwards from its legs.
    """
    n = len(bricks)
    below, above = joints(bricks)
    placed, waiting = np.zeros(n, bool), np.zeros(n, bool)
    middle = bricks[:, [X, Z]] + bricks[:, [W, D]] / 2
    sequence: list[tuple[int, list[int]]] = []      # (piece, pieces clipped under it first)

    def hanging(piece: int) -> list[int]:
        """Waiting pieces that ``piece`` picks up, and whatever is joined to those."""
        group: list[int] = []
        todo = [j for j in below[piece] if waiting[j]]
        while todo:
            j = todo.pop()
            if waiting[j]:
                waiting[j], placed[j] = False, True
                group.append(j)
                todo += [k for k in below[j] + above[j] if waiting[k]]
        return sorted(group, key=lambda j: -bricks[j, Y])

    for y in np.unique(bricks[:, Y]):
        left = {int(i) for i in np.flatnonzero(bricks[:, Y] == y)}
        ready = {i for i in left if y == 0 or any(placed[j] for j in below[i])}
        here = None
        while ready:
            # Carry on next to the last piece, so that each step stays in one area.
            i = min(ready, key=lambda i: (abs(middle[i] - here).sum() if here is not None else middle[i].sum(), i))
            ready.discard(i)
            left.discard(i)
            here = middle[i]
            placed[i] = True
            held = hanging(i)
            sequence.append((i, held))
            for j in held:                          # these can now carry others in this layer
                ready.update(k for k in above[j] if k in left)
        waiting[list(left)] = True
    sequence += [(int(i), []) for i in np.flatnonzero(~placed)]     # only if the model is in several parts

    limit = int(np.clip(round(n / 45), 3, 12))
    order, step, under = [], [], []
    now, room, last = 0, limit, None
    for i, held in sequence:
        y = bricks[i, Y]
        new_layer = last is not None and y != last
        if order and (1 + len(held) > room or (new_layer and room < limit - 2)):
            now, room = now + 1, limit
        order += held + [i]
        step += [now] * (len(held) + 1)
        under += [True] * len(held) + [False]
        room -= 1 + len(held)
        last = y
    return np.array(order, np.int64), np.array(step, np.int32), np.array(under, bool)
