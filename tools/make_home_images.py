"""Draw the front page's pictures from the sample photos in TestImageSet.

    cd backend && python ../tools/make_home_images.py
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from bricked.engine import render  # noqa: E402
from bricked.engine.booklet import step_picture  # noqa: E402
from bricked.engine.cutout import cut_out  # noqa: E402
from bricked.engine.photos import load_shot  # noqa: E402
from bricked.engine.pipeline import build, reconstruct  # noqa: E402

OUT = ROOT / "frontend/public/home"
VIEW = (np.radians(35), np.radians(24))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    photos = sorted((ROOT / "TestImageSet").glob("*.jpg"), key=lambda p: int(p.stem))
    shots = [load_shot(p.read_bytes()) for p in photos]
    cuts = [cut_out(s.image) for s in shots]
    for i, (shot, cut) in enumerate(zip(shots, cuts)):
        ys, xs = np.nonzero(cut.mask >= 128)
        half = (ys.max() - ys.min()) * 0.56
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        a = np.array([[200 / half, 0, 150 - cx * 200 / half], [0, 200 / half, 200 - cy * 200 / half]])
        image = cv2.warpAffine(shot.image, a, (300, 400), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.warpAffine(cut.mask, a, (300, 400), flags=cv2.INTER_AREA)[..., None] / 255
        cv2.imwrite(str(OUT / f"cut-{i}.jpg"), (image * mask + 255 * (1 - mask)).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 80])
    shape, _ = reconstruct(shots, cutouts=cuts)

    hero = build(shape, 26, "plates")
    (OUT / "cup.json").write_text(json.dumps(hero.to_json(), separators=(",", ":")))

    # Three sizes at one scale, standing on the same line.
    models = [build(shape, n, "plates") for n in (12, 20, 32)]
    _, px = render.frame(models[-1].dims, 800, 1190, *VIEW, 0.01)
    canvas = np.zeros((1240, 2400, 4), np.uint8)
    for m, x in zip(models, (560, 1080, 1720)):
        centre, _ = render.frame(m.dims, 700, 1200, *VIEW, 0.01)
        picture = render.draw(m.bricks, 700, 1200, *VIEW, view=(centre, px))
        ys, _ = np.nonzero(picture[..., 3])
        cut = picture[: ys.max() + 1]
        top = 1225 - len(cut)
        canvas[max(top, 0):1225, x - 350:x + 350] = cut[max(-top, 0):]
    (OUT / "sizes.png").write_bytes(render.png(cv2.resize(canvas, (1200, 620), interpolation=cv2.INTER_AREA)))

    step = int(hero.steps * 0.62)
    picture, _ = step_picture(hero, step, 1200, 1240)
    flat = render.flatten(picture)
    top = max(np.nonzero((flat < 250).any((1, 2)))[0][0] - 40, 0)
    (OUT / "step.png").write_bytes(render.png(flat[top:top + 620]))
    print(f"{len(hero.bricks)} pieces, {[len(m.bricks) for m in models]}, step {step + 1} of {hero.steps}")


if __name__ == "__main__":
    main()
