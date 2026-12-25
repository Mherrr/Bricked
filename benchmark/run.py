"""Run the engine over rendered scenes and score it.

    cd backend && python ../benchmark/run.py ../scenes --models ../models --json ../benchmark/results/v2.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "benchmark")]

from score import colour_error, overlap, turned  # noqa: E402

from bricked.engine import carve, colour, model  # noqa: E402
from bricked.engine.bricks import COLOUR, D, H, W, X, Y, Z  # noqa: E402
from bricked.engine.cutout import assess, clean, predict  # noqa: E402
from bricked.engine.parts import PLATE_HEIGHT, palette_lab, to_lab  # noqa: E402
from bricked.engine.photos import Shot  # noqa: E402
from bricked.engine.pipeline import build  # noqa: E402
from bricked.engine.scan import _load, _samples  # noqa: E402
from bricked.engine.shape import Shape, trim  # noqa: E402
from bricked.engine.solve import CaptureError, solve  # noqa: E402


SIDES = [(axis, step) for axis in range(3) for step in (-1, 1)]


def visible(bricks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cells that can be seen from outside, and their colours. The hollow inside doesn't count."""
    grid = model.owners(bricks)
    outside = np.pad(~ndimage.binary_fill_holes(grid >= 0), 1, constant_values=True)
    open_side = np.logical_or.reduce([np.roll(outside, step, axis)[1:-1, 1:-1, 1:-1] for axis, step in SIDES])
    cells = np.argwhere((grid >= 0) & open_side)
    return cells, palette_lab()[bricks[grid[tuple(cells.T)], COLOUR]]


def inside(bricks: np.ndarray) -> np.ndarray:
    """Points throughout the finished brick model, close enough together for the score's grid."""
    cells = np.argwhere(model.owners(bricks) >= 0)
    steps = np.linspace(0, 1, 1 + int(np.ceil(100 / ((cells.max(0) + 1) * [1, PLATE_HEIGHT, 1]).max())))
    spots = np.stack(np.meshgrid(steps, [0.0, 0.5, 1.0], steps, indexing="ij"), -1).reshape(-1, 3)
    return ((cells[:, None] + spots[None]) * [1, PLATE_HEIGHT, 1]).reshape(-1, 3)


def run(scene: Path, models: Path, size: int, style: str, metadata: bool, cache: Path | None = None) -> dict:
    facts = json.loads((scene / "shots.json").read_text())
    photos = [cv2.imread(str(p)) for p in sorted((scene / "images").glob("*.jpg"))]
    truth = np.load(scene / "truth.npz")["solid"]
    out = {"name": scene.name}
    saved = cache / f"{scene.name}.npz" if cache else None
    if saved and saved.exists():
        cuts = [assess(clean(m)) for m in np.load(saved)["raw"]]
    else:
        start = time.perf_counter()
        raw = [predict(p) for p in photos]
        cuts = [assess(clean(m)) for m in raw]
        out["seconds_cutout"] = time.perf_counter() - start
        if saved:
            cache.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(saved, raw=np.stack(raw))
    exact = [cv2.imread(str(p), 0) >= 128 for p in sorted((scene / "masks").glob("*.png"))]
    out["outline_overlap"] = float(np.mean([((c.mask >= 128) & e).sum() / ((c.mask >= 128) | e).sum() for c, e in zip(cuts, exact)]))
    keep = [i for i, c in enumerate(cuts) if 0.004 <= c.share <= 0.95 and c.cropped < 0.25]
    shots = [Shot(photos[i], facts["focal"], metadata, *((facts["shots"][i]["tilt"], facts["shots"][i]["roll"]) if metadata else (None, None))) for i in keep]
    start = time.perf_counter()
    try:
        found = solve(shots, [cuts[i].mask for i in keep])
    except CaptureError as e:
        return {**out, "failed": str(e), "overlap": 0.0}
    masks = [cuts[keep[i]].mask for i in found.used]
    solid, axes, step, cams = carve.carve(found.cameras, masks)
    solid = carve.above(solid, axes, step, carve.find_floor(solid, axes, step, cams, masks))
    paint = colour.paint(solid, axes, step, cams, [photos[keep[i]] for i in found.used], masks)
    shape = Shape(*trim(solid, paint))
    made = build(shape, size, style)
    out["seconds_rest"] = time.perf_counter() - start
    yaw = -float(cams.p[0, 0] - found.cameras.p[0, 0])          # undo the turn that lines the object up with the studs
    out["overlap"] = overlap(turned(np.argwhere(solid).astype(float), yaw), truth)
    out["photos_used"], out["pieces"] = len(found.used), len(made.bricks)
    out["separate_parts"], out["steps"] = made.notes["separate_parts"], made.steps
    volume = int((made.bricks[:, W] * made.bricks[:, D] * made.bricks[:, H]).sum())
    out["studs_per_piece"] = volume / (3 if style == "bricks" else 1) / len(made.bricks)
    body = made.bricks[made.bricks[:, Y] > 0] if made.notes["stand"] else made.bricks       # the stand isn't part of the object
    body = body.copy()
    body[:, [X, Y, Z]] -= body[:, [X, Y, Z]].min(0)
    out["model_overlap"] = overlap(turned(inside(body), yaw), truth)
    points, _, rgb = _samples(_load((models / f"{scene.name}.glb").read_bytes(), "glb"))
    pick = np.random.default_rng(0).choice(len(points), 60_000, replace=False)
    out["colour_error"] = colour_error(*visible(body), PLATE_HEIGHT, yaw, points[pick], to_lab(rgb[pick]))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenes", type=Path)
    p.add_argument("--models", type=Path, required=True, help="folder with the original .glb files")
    p.add_argument("--size", type=int, default=20)
    p.add_argument("--style", default="bricks", choices=("bricks", "plates"))
    p.add_argument("--no-metadata", action="store_true", help="pretend the photos came without lens and tilt details")
    p.add_argument("--cache", type=Path, help="keep cut-outs here, to try other settings quickly")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    rows = []
    for scene in sorted(d for d in a.scenes.iterdir() if d.is_dir()):
        rows.append(run(scene, a.models, a.size, a.style, not a.no_metadata, a.cache))
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    numbers = [k for k in rows[0] if k not in ("name", "failed")]
    mean = {k: round(float(np.mean([r[k] for r in rows if k in r])), 4) for k in numbers}
    print("mean", mean)
    if a.json:
        a.json.write_text(json.dumps({"size": a.size, "style": a.style, "metadata": not a.no_metadata, "mean": mean, "objects": rows}, indent=1) + "\n")
