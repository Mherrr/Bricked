import numpy as np
import pytest
from scipy import ndimage

from bricked.engine import carve, colour
from bricked.engine.cameras import rotation
from bricked.engine.photos import Shot
from bricked.engine.pipeline import reconstruct
from bricked.engine.cutout import MAYBE, assess, clean
from bricked.engine.shape import Shape, best_yaw
from bricked.engine.solve import CaptureError, assign_rings, solve

from .synth import cameras, overlap, photograph, teapot


@pytest.fixture(scope="module")
def pot():
    return teapot()


def camera_error(found, true) -> float:
    """Average angle between recovered and true viewing directions, once the two worlds are lined up."""
    a = np.stack([rotation(*p[:3]) for p in found.p])
    b = np.stack([rotation(*p[:3]) for p in true.p])
    u, _, v = np.linalg.svd(np.einsum("nij,nik->jk", a, b))
    turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v
    cos = (np.einsum("nij,jk,nik->n", a, turn, b) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())


def rebuild(shots, masks):
    found = solve(shots, masks)
    outlines = [masks[i] for i in found.used]
    solid, axes, step, cams = carve.carve(found.cameras, outlines, detail=96)
    floor = carve.find_floor(solid, axes, step, cams, outlines)
    return found, carve.above(solid, axes, step, floor), axes, step, cams


def test_cameras_and_shape_are_recovered_from_uneven_turns(pot):
    true = cameras(seed=1, wobble=5)
    shots, masks = photograph(pot, true)
    found, solid, *_ = rebuild(shots, masks)
    assert camera_error(found.cameras, true) < 1.5
    assert found.dropped == [] and found.miss < 0.003
    assert overlap(solid, pot.solid) > 0.85


def test_works_without_any_metadata(pot):
    shots, masks = photograph(pot, cameras(seed=2), know_tilt=False)
    for s in shots:
        s.focal *= 1.1
        s.focal_known = False
    found, solid, *_ = rebuild(shots, masks)
    assert overlap(solid, pot.solid) > 0.8


def test_turning_the_other_way_does_not_mirror_the_model(pot):
    shots, masks = photograph(pot, cameras(seed=3, direction=-1))
    found, solid, *_ = rebuild(shots, masks)
    assert (found.direction, found.direction_sure) == (-1, True)
    assert overlap(solid, pot.solid) > 0.85
    assert overlap(solid[:, :, ::-1], pot.solid) < overlap(solid, pot.solid) - 0.05


def test_one_bad_outline_is_found_and_left_out(pot):
    shots, masks = photograph(pot, cameras(seed=4))
    masks[5] = masks[5].copy()
    masks[5][:, : int(np.nonzero(masks[5])[1].mean())] = 0
    found, solid, *_ = rebuild(shots, masks)
    assert found.dropped == [5]
    assert overlap(solid, pot.solid) > 0.85


def test_photos_out_of_order_are_refused(pot):
    shots, masks = photograph(pot, cameras(seed=5))
    mixed = np.random.default_rng(0).permutation(len(shots))
    with pytest.raises(CaptureError, match="don't fit together"):
        solve([shots[i] for i in mixed], [masks[i] for i in mixed])


def test_too_few_photos_are_refused(pot):
    shots, masks = photograph(pot, cameras(3, 0))
    with pytest.raises(CaptureError, match="At least"):
        solve(shots, masks)


def test_flat_base_loses_its_false_bulge(pot):
    shots, masks = photograph(pot, cameras(seed=6))
    found = solve(shots, masks)
    outlines = [masks[i] for i in found.used]
    solid, axes, step, cams = carve.carve(found.cameras, outlines, detail=96)
    floor = carve.find_floor(solid, axes, step, cams, outlines)
    cut = carve.above(solid, axes, step, floor)
    first = lambda s: s[:, np.flatnonzero(s.any(axis=(0, 2)))[0]].sum()
    widest = solid.sum(axis=(0, 2)).max()
    assert first(solid) < 0.1 * widest          # carving alone leaves a point underneath
    assert first(cut) > 0.4 * widest            # the pot stands on a wide, flat base


def test_paint_lands_on_the_right_side(pot):
    shots, masks = photograph(pot, cameras(seed=7))
    found, solid, axes, step, cams = rebuild(shots, masks)
    paint = colour.paint(solid, axes, step, cams, [shots[i].image for i in found.used], [masks[i] for i in found.used])
    skin = Shape(solid, paint).surface()
    rgb = paint[skin].astype(int)
    red = (rgb[:, 0] - rgb[:, 2] > 60).mean()
    blue = (rgb[:, 2] - rgb[:, 0] > 50).mean()
    assert 0.1 < red < 0.45 and 0.01 < blue < 0.2
    where = np.argwhere(skin)[rgb[:, 2] - rgb[:, 0] > 50]
    middle = np.argwhere(skin).mean(0)
    assert np.linalg.norm((where.mean(0) - middle)[[0, 2]]) > 0.25 * solid.shape[0]     # on the spout, off to one side


def test_rings_come_from_tilt_when_nobody_says():
    blank = np.zeros((10, 10, 3), np.uint8)
    shots = [Shot(blank, 100, tilt=t) for t in [0.1, 0.12, 0.09, 0.11, 0.6, 0.62, 0.58, 0.61]]
    assert assign_rings(shots).tolist() == [0] * 4 + [1] * 4
    assert assign_rings([Shot(blank, 100) for _ in range(16)]).tolist() == [0] * 8 + [1] * 8
    assert assign_rings([Shot(blank, 100, ring=r) for r in (2, 2, 5, 5)]).tolist() == [0, 0, 1, 1]


def test_pipeline_reports_what_to_fix(pot):
    shots, masks = photograph(pot, cameras(seed=8))
    masks[3] = np.zeros_like(masks[3])
    stages = []
    shape, report = reconstruct(shots, cutouts=[assess(m) for m in masks], progress=lambda s, v: stages.append(s))
    assert "couldn't find" in report.problems[3] and 3 not in report.used and len(report.used) == 15
    assert list(dict.fromkeys(stages)) == ["cutout", "cameras", "shape"]
    assert overlap(shape.solid, pot.solid) > 0.8 and not report.rough


def test_shape_survives_a_round_trip(pot):
    again = Shape.load(pot.save())
    assert (again.solid == pot.solid).all()
    skin = pot.surface()
    assert (again.colour[skin] == pot.colour[skin]).all()


def test_crooked_box_is_straightened():
    x, z = np.meshgrid(np.arange(120) - 60, np.arange(120) - 60, indexing="ij")
    a = np.radians(20)
    inside = (np.abs(x * np.cos(a) - z * np.sin(a)) < 40) & (np.abs(x * np.sin(a) + z * np.cos(a)) < 20)
    solid = np.repeat(inside[:, None], 10, axis=1)
    assert abs(abs(np.degrees(best_yaw(solid))) - 20) <= 2
    disc = np.repeat((x ** 2 + z ** 2 < 40 ** 2)[:, None], 10, axis=1)
    assert best_yaw(disc) == 0


@pytest.mark.parametrize("attached, kept", [(range(0, 16, 2), True), ([], False)])
def test_loose_bits_need_enough_photos_that_show_them_attached(attached, kept):
    """A lamp on a thin chain comes loose in some cut-outs; a coin on the table is loose in all of them."""
    n = 72
    x, y, z = np.meshgrid(*[(np.arange(n) + 0.5) / n * 2 - 1] * 3, indexing="ij")
    body = (np.abs(x + 0.2) < 0.3) & (np.abs(z) < 0.2) & (np.abs(y) < 0.7)
    bit = (x - 0.55) ** 2 + (y - 0.1) ** 2 + z ** 2 < 0.17 ** 2
    both, alone = (Shape(s, np.full((n, n, n, 3), 90, np.uint8)) for s in (body | bit, body))
    cams = cameras(seed=9)
    shots, masks = photograph(both, cams)
    _, bodies = photograph(alone, cams)
    for i, (m, b) in enumerate(zip(masks, bodies)):
        if i not in attached:
            m[(m > 0) & (b == 0)] = MAYBE
    found, solid, *_ = rebuild(shots, masks)
    assert found.dropped == []
    pieces = ndimage.label(solid)[1]
    assert (pieces == 2) is kept


def test_clean_marks_nearby_bits_and_ignores_distant_ones():
    alpha = np.zeros((400, 400), np.uint8)
    alpha[100:300, 150:250] = 255
    alpha[180:200, 270:290] = 255       # close by
    alpha[5:25, 5:25] = 255             # far corner
    alpha[100:300, 249] = 140           # soft edge
    out = clean(alpha)
    assert (out[185, 275], out[10, 10], out[200, 200], out[150, 249]) == (MAYBE, 0, 255, 140)
