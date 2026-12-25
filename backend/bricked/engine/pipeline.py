"""The whole journey: photos or a scan, to a shape, to a brick model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import carve, colour
from .bricks import pack
from .cells import choose_colours, to_cells
from .cutout import Cutout, cut_out
from .model import Model, finish
from .parts import BRICK_HEIGHT, PLATE_HEIGHT
from .photos import Shot, sharpness
from .shape import Shape, trim
from .solve import MIN_VIEWS, CaptureError, solve

SIZES = (10, 48)
STYLES = ("bricks", "plates")
BLURRED = 25.0
ROUGH_FIT, ROUGH_COVER = 0.006, 0.98

Progress = Callable[[str, float], None]


@dataclass
class Report:
    """What happened to each photo, in words a person can act on."""

    problems: dict[int, str] = field(default_factory=dict)      # photo position -> what was wrong
    used: list[int] = field(default_factory=list)
    fit: float = 0.0                # outline error as a share of the object's size
    explained: float = 1.0          # share of the outlines the finished shape accounts for
    direction: int = 1
    direction_sure: bool = True

    @property
    def rough(self) -> bool:
        """The photos only partly agree, so the model may be off."""
        return self.fit > ROUGH_FIT or self.explained < ROUGH_COVER


def reconstruct(shots: list[Shot], turntable: bool = True, progress: Progress = lambda stage, share: None,
                cut: Callable[[np.ndarray], Cutout] = cut_out, on_cutout: Callable[[int, Cutout], None] | None = None,
                ) -> tuple[Shape, Report]:
    """Build a coloured 3D shape from photos taken in order around an object."""
    report = Report()
    masks: dict[int, np.ndarray] = {}
    for i, shot in enumerate(shots):
        found = cut(shot.image)
        if on_cutout:
            on_cutout(i, found)
        if found.problem:
            report.problems[i] = found.problem
        # A slightly cropped object still helps; an empty or full frame doesn't.
        if found.share >= 0.004 and found.share <= 0.95 and found.cropped < 0.25:
            masks[i] = found.mask
            if found.problem is None and sharpness(shot.image, found.mask) < BLURRED:
                report.problems[i] = "This photo is blurry."
        progress("cutout", (i + 1) / len(shots))
    if len(masks) < MIN_VIEWS:
        raise CaptureError(f"We could only find the object in {len(masks)} of {len(shots)} photos. "
                           "Use a plain background, good light, and keep the whole object in the frame.")

    progress("cameras", 0.0)
    order = sorted(masks)
    found = solve([shots[i] for i in order], [masks[i] for i in order], turntable)
    report.used = [order[i] for i in found.used]
    for i in found.dropped:
        report.problems.setdefault(order[i], "This photo didn't match the others, so it was left out.")
    report.fit, report.direction, report.direction_sure = found.miss, found.direction, found.direction_sure
    progress("cameras", 1.0)

    outlines = [masks[i] for i in report.used]
    progress("shape", 0.0)
    try:
        solid, axes, step, cams = carve.carve(found.cameras, outlines)
    except ValueError as e:
        raise CaptureError("These photos don't show one solid object from all sides. Try again on a plain background.") from e
    report.explained = float(np.median(carve.explained(solid, axes, step, cams, outlines)))
    solid = carve.above(solid, axes, step, carve.find_floor(solid, axes, step, cams, outlines))
    progress("shape", 0.5)
    paint = colour.paint(solid, axes, step, cams, [shots[i].image for i in report.used], outlines)
    solid, paint = trim(solid, paint)
    progress("shape", 1.0)
    return Shape(solid, paint), report


def build(shape: Shape, size: int = 20, style: str = "bricks", stand: str = "auto", seed: int = 1) -> Model:
    """Turn a shape into a brick model ``size`` studs along its longest side."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    size = int(np.clip(size, *SIZES))
    cells, cost = to_cells(shape, size, BRICK_HEIGHT if style == "bricks" else PLATE_HEIGHT)
    cells = choose_colours(cells, cost, style)
    return finish(pack(cells, cost, style, seed=seed), size, stand)
