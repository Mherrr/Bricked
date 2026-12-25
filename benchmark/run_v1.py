"""Score the original Bricked on the same photos, with the same rules.

    git worktree add ../bricked-v1 8863581
    pip install ultralytics open3d motor scikit-image      # what it needs beyond this version
    python benchmark/run_v1.py ../bricked-v1 scenes --models models --json benchmark/results/v1.json

Its code is used as it was, one stage after another, without its database.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "benchmark")]

from score import colour_error, overlap  # noqa: E402

from bricked.engine.parts import BRICK_HEIGHT, colours, to_lab  # noqa: E402
from bricked.engine.scan import _load, _samples  # noqa: E402


def separate_parts(bricks: list[dict]) -> int:
    """How many pieces the model falls into when you pick it up."""
    owner = {(b["x"] + i, b["y"], b["z"] + k): n for n, b in enumerate(bricks) for i in range(b["width"]) for k in range(b["depth"])}
    root = list(range(len(bricks)))

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    for (x, y, z), n in owner.items():
        above = owner.get((x, y + 1, z))
        if above is not None:
            root[find(n)] = find(above)
    return len({find(n) for n in range(len(bricks))})


def sold(bricks: list[dict]) -> float:
    """Share of the pieces that LEGO has put in sets since 2020 in that colour."""
    known = {c["hex"].lower(): set(c["brick"]) for c in colours()}
    ok = [f"{min(b['width'], b['depth'])}x{max(b['width'], b['depth'])}" in known.get(b["color"].lower(), ()) for b in bricks]
    return float(np.mean(ok)) if ok else 0.0


def measure(name: str, found: dict, truth: np.ndarray, models: Path) -> dict:
    """Turn the old version's output into the same numbers ``run.py`` reports."""
    out = {"name": name, **{k: found[k] for k in ("photos_used", "outline_overlap", "seconds_cutout", "seconds_rest")}}
    out["overlap"] = overlap(np.asarray(found["points"], float).reshape(-1, 3), truth)
    bricks = found["bricks"]
    if not bricks:
        return {**out, "failed": "no model"}
    out["pieces"], out["separate_parts"], out["sold"] = len(bricks), separate_parts(bricks), sold(bricks)
    out["studs_per_piece"] = sum(b["width"] * b["depth"] for b in bricks) / len(bricks)
    spots = np.stack(np.meshgrid(*[np.linspace(0, 1, 5)] * 3, indexing="ij"), -1).reshape(-1, 3)
    filled = np.array(sorted({(b["x"] + i, b["y"], b["z"] + k) for b in bricks for i in range(b["width"]) for k in range(b["depth"])}))
    out["model_overlap"] = overlap(((filled[:, None] + spots[None]) * [1, BRICK_HEIGHT, 1]).reshape(-1, 3), truth)
    colour_of = {(b["x"] + i, b["y"], b["z"] + k): b["color"] for b in bricks for i in range(b["width"]) for k in range(b["depth"])}
    sides = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    cells = [c for c in colour_of if any((c[0] + a, c[1] + b, c[2] + d) not in colour_of for a, b, d in sides)]
    rgb = np.array([[int(colour_of[c][i:i + 2], 16) for i in (1, 3, 5)] for c in cells], np.uint8)
    points, _, real = _samples(_load((models / f"{name}.glb").read_bytes(), "glb"))
    pick = np.random.default_rng(0).choice(len(points), 60_000, replace=False)
    out["colour_error"] = colour_error(np.array(cells), to_lab(rgb), BRICK_HEIGHT, 0.0, points[pick], to_lab(real[pick]))
    return out


def run(scene: Path) -> dict:
    from app.services import lego_service, reconstruction_service, segmentation_service, voxel_service

    paths, masks, photos, used, outline = sorted((scene / "images").glob("*.jpg")), [], [], [], []
    start = time.perf_counter()
    for i, p in enumerate(paths):
        try:
            png, _ = segmentation_service._segment_image(p.read_bytes())
        except Exception:  # noqa: BLE001 - it rejects photos by raising
            outline.append(0.0)
            continue
        mask, _ = reconstruction_service._extract_silhouette(png)
        exact = cv2.imread(str(scene / "masks" / (p.stem + ".png")), 0) >= 128
        outline.append(float(((mask > 0) & exact).sum() / max(((mask > 0) | exact).sum(), 1)))
        masks.append(mask)
        photos.append(cv2.imread(str(p)))
        used.append(i)
    middle = time.perf_counter()
    points, bricks = np.zeros((0, 3)), []
    if len(used) >= 2:
        points, colour = reconstruction_service.carve_views(used, len(paths), masks, photos)
        if len(points):
            bricks = lego_service._pack_bricks(voxel_service._build_voxel_grid(reconstruction_service.to_point_list(points, colour)))
    return {"photos_used": len(used), "outline_overlap": float(np.mean(outline)), "points": points, "bricks": bricks,
            "seconds_cutout": middle - start, "seconds_rest": time.perf_counter() - middle}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("v1", type=Path, help="a checkout of the original version")
    p.add_argument("scenes", type=Path)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.v1 / "backend"))
    rows = []
    for scene in sorted(d for d in a.scenes.iterdir() if d.is_dir()):
        rows.append(measure(scene.name, run(scene), np.load(scene / "truth.npz")["solid"], a.models))
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    mean = {k: round(float(np.mean([r[k] for r in rows if k in r])), 4) for k in rows[1] if k not in ("name", "failed")}
    print("mean", mean)
    if a.json:
        a.json.write_text(json.dumps({"commit": "8863581", "mean": mean, "objects": rows}, indent=1) + "\n")
