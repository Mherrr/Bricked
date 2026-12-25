"""Turn photos or a 3D scan into a brick model from the command line.

    python -m bricked photos/*.jpg --out mug --size 24 --style plates
    python -m bricked scan.glb --out chair
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from .engine import export, render
from .engine.booklet import booklet
from .engine.photos import load_shot
from .engine.pipeline import STYLES, build, reconstruct
from .engine.scan import TYPES, read_scan


def natural(path: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def main() -> None:
    p = argparse.ArgumentParser(prog="bricked", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path, help="photos in the order they were taken, or one 3D file")
    p.add_argument("--out", type=Path, default=Path("bricked-model"))
    p.add_argument("--size", type=int, default=20, help="studs along the longest side (10 to 48)")
    p.add_argument("--style", choices=STYLES, default="bricks")
    p.add_argument("--stand", choices=("auto", "always", "never"), default="auto")
    p.add_argument("--walked", action="store_true", help="you walked around the object instead of turning it")
    p.add_argument("--no-pdf", action="store_true")
    a = p.parse_args()
    start = time.time()
    kind = a.files[0].suffix.lower().lstrip(".")
    if len(a.files) == 1 and kind in TYPES:
        shape = read_scan(a.files[0].read_bytes(), kind)
    else:
        files = sorted(a.files, key=natural)
        shape, report = reconstruct([load_shot(f.read_bytes()) for f in files], turntable=not a.walked,
                                    progress=lambda s, v: print(f"\r{s:<8} {v:4.0%}", end="", flush=True))
        print(f"\nused {len(report.used)} of {len(files)} photos, outline error {report.fit:.2%}")
        for i, why in sorted(report.problems.items()):
            print(f"  {files[i].name}: {why}")
    model = build(shape, a.size, a.style, a.stand)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "shape.npz").write_bytes(shape.save())
    (a.out / "model.json").write_text(json.dumps(model.to_json()))
    (a.out / "model.ldr").write_text(export.ldraw(model, a.out.name), newline="")
    (a.out / "bricklink.xml").write_text(export.bricklink_xml(model))
    (a.out / "parts.csv").write_text(export.parts_csv(model))
    (a.out / "preview.png").write_bytes(render.png(render.draw(model.bricks, 1200, 1200)))
    if not a.no_pdf:
        (a.out / "instructions.pdf").write_bytes(booklet(model, a.out.name))
    x, y, z = model.millimetres
    print(f"{len(model.bricks)} pieces, {model.steps} steps, {x / 10:.0f} x {z / 10:.0f} x {y / 10:.0f} cm, "
          f"{time.time() - start:.0f} s -> {a.out}/")


if __name__ == "__main__":
    main()
