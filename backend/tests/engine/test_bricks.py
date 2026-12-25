import csv
import io
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy import ndimage

from bricked.engine import export, model as M
from bricked.engine.booklet import booklet, note
from bricked.engine.bricks import COLOUR, D, H, PIECE, W, X, Y, Z, check, pack
from bricked.engine.cells import Cells, choose_colours, hollow, to_cells
from bricked.engine.parts import BRICK_HEIGHT, PLATE_HEIGHT, catalogue, colours, difference
from bricked.engine.pipeline import build
from bricked.engine.shape import Shape

from .synth import teapot

NAMES = [c["name"] for c in colours()]
SIZES = {"bricks": BRICK_HEIGHT, "plates": PLATE_HEIGHT}


def block(solid: np.ndarray, colour=(200, 30, 20)) -> Shape:
    """A shape with ten voxels to every True cell."""
    big = np.repeat(np.repeat(np.repeat(solid, 10, 0), 10, 1), 10, 2)
    return Shape(big, np.full(big.shape + (3,), colour, np.uint8))


def buildable(m: M.Model) -> None:
    """Walk through the steps like a person would and fail on anything impossible."""
    below, above = M.joints(m.bricks)
    assert (np.diff(m.step) >= 0).all() and m.step[0] == 0 and len(m.section) == m.steps
    assert np.bincount(m.step).max() <= 40, "too many pieces in one step"
    for s in range(m.steps):
        shown, new = m.shown(s), m.added(s)
        before = shown & ~new
        lowest = m.bricks[shown, Y].min()
        mine = np.flatnonzero(m.step == s)
        for i in mine:
            b = m.bricks[i]
            held = b[Y] == lowest or any(shown[j] for j in below[i] + above[i])
            assert held, f"piece {i} has nothing to hold on to when it is placed"
            if not m.under[i]:                              # it comes from above, so nothing may be in the way
                over = m.grid[b[X]:b[X] + b[W], b[Y] + b[H]:, b[Z]:b[Z] + b[D]]
                blocking = {int(j) for j in np.unique(over) if j >= 0 and before[j]}
                assert not blocking, f"piece {i} would have to pass through {blocking}"
        # Whatever was built on its own is joined on by the pieces of this very step.
        for k in m.joining(s):
            theirs = m._within(k, s - 1)
            assert theirs.any() and any(theirs[j] for i in mine for j in below[i])
            assert (new & theirs).sum() == theirs.sum()
    assert m.shown(m.steps - 1).all(), "something was built but never joined on"


@pytest.fixture(scope="module", params=["bricks", "plates"])
def pot_model(request):
    return build(teapot(), 18, request.param)


def test_a_model_can_be_built(pot_model):
    buildable(pot_model)
    assert pot_model.notes["separate_parts"] == 1 and pot_model.notes["stands"]
    assert 80 < len(pot_model.bricks) < 1200


@pytest.mark.parametrize("style", ["bricks", "plates"])
@pytest.mark.parametrize("seed", range(4))
def test_random_blobs_become_one_solid_piece(style, seed):
    rng = np.random.default_rng(seed)
    field = rng.random((9, 9, 9))
    for axis in range(3):
        field = field + np.roll(field, 1, axis)
    solid = field > np.quantile(field, 0.55)
    shape = block(solid)
    shape.colour[:] = np.repeat(np.repeat(np.repeat(rng.integers(0, 255, (3, 3, 3, 3)), 30, 0), 30, 1), 30, 2).astype(np.uint8)
    cells, cost = to_cells(shape, 12, SIZES[style])
    cells = choose_colours(cells, cost, style)
    p = pack(cells, cost, style, effort=0.3, seed=seed)
    assert check(p) == []
    volume = int((p.bricks[:, W] * p.bricks[:, D] * p.bricks[:, H]).sum())
    assert volume == int(cells.solid.sum()) + p.added - p.removed
    buildable(M.finish(p, 12))


def test_a_flat_sheet_is_strapped_together():
    """One layer of bricks side by side falls apart; it has to gain something underneath."""
    solid = np.zeros((14, 3, 14), bool)
    solid[:, 1] = True
    solid[6:8, 0, 6:8] = True
    cells = Cells(solid, np.where(solid, NAMES.index("Red"), -1).astype(np.int16), BRICK_HEIGHT)
    p = pack(cells, np.zeros(solid.shape + (len(NAMES),)), "bricks", effort=0.2)
    assert check(p) == [] and p.added > 0


@pytest.mark.parametrize("size", [14, 20, 26])
@pytest.mark.parametrize("style", ["bricks", "plates"])
def test_a_leaning_straw_keeps_its_length(size, style):
    """Where it crosses from one stud to the next it fills neither of them."""
    x, y, z = np.mgrid[:60, :150, :60]
    cup = (np.hypot(x - 30, z - 30) < 24) & (y < 90)
    straw = np.hypot(x - (34 - (y - 90) * 0.12), z - 30) < 2.4
    solid = cup | (straw & (y >= 88))
    cells, _ = to_cells(Shape(solid, np.zeros(solid.shape + (3,), np.uint8)), size, SIZES[style])
    assert ndimage.label(cells.solid)[1] == 1
    assert cells.solid.shape[1] * SIZES[style] == pytest.approx(size, abs=1.3)
    top = np.argwhere(cells.solid)[:, 1] > 0.65 * cells.solid.shape[1]
    assert 0 < top.sum() < 0.12 * cells.solid.sum()             # still a straw, not a chimney


def test_thin_legs_and_walls_survive_shrinking():
    solid = np.zeros((100, 100, 100), bool)
    solid[:, 60:72] = True                                      # table top
    for x in (6, 90):
        for z in (6, 90):
            solid[x:x + 4, :60, z:z + 4] = True                 # legs far thinner than a stud
    cells, _ = to_cells(Shape(solid, np.zeros(solid.shape + (3,), np.uint8)), 12, BRICK_HEIGHT)
    assert cells.solid[:, 0].sum() == 4                         # four separate feet reach the floor
    cup = np.zeros((100, 100, 100), bool)
    cup[:, :, :3] = cup[:, :, -3:] = cup[:3] = cup[-3:] = True  # a box with paper-thin sides
    cup[:, :8] = True
    cells, _ = to_cells(Shape(cup, np.zeros(cup.shape + (3,), np.uint8)), 12, BRICK_HEIGHT)
    middle = cells.solid[:, cells.solid.shape[1] // 2]
    assert middle[0].all() and middle[-1].all() and middle[:, 0].all() and middle[:, -1].all() and not middle[4:8, 4:8].any()


def test_a_hanging_tower_is_built_on_its_own_first():
    """A gate whose second pillar doesn't reach the ground: too much to clip on from below."""
    solid = np.zeros((10, 12, 3), bool)
    solid[:3, :, :] = True
    solid[7:, 3:, :] = True
    solid[:, 10:, :] = True
    m = build(block(solid), 12, "bricks", stand="never")
    buildable(m)
    assert len(m.joins) == 1 and m.joins[0][0] == 0
    k, at = 1, m.joins[0][1]
    own = np.flatnonzero(m.section == k)
    assert len(own) and own.max() < at
    lo, hi = m.box(k)
    assert lo[1] > 0 and not m.shown(own[-1])[m.section[m.step] == 0].any()     # only the section is on the table
    text = export.ldraw(m, "Gate")
    assert text.count("0 FILE") == 2 and text.count("section-a.ldr") == 3 and text.count("0 STEP") == m.steps
    assert text.index("0 FILE model.ldr") < text.index("1 16 0 0 0 1 0 0 0 1 0 0 0 1 section-a.ldr") < text.index("0 FILE section-a.ldr")
    assert note(m, int(own[0])).startswith("Section A: build this on its own")
    assert note(m, at).endswith("Press the new piece onto section A, then press it all onto the model.")
    again = M.Model.from_json(json.loads(json.dumps(m.to_json())))
    assert again.joins == m.joins and all((again.shown(s) == m.shown(s)).all() for s in range(m.steps))


def test_sections_are_named_like_columns():
    assert [M.section_name(k) for k in (1, 2, 26, 27, 52, 53, 703)] == ["A", "B", "Z", "AA", "AZ", "BA", "AAA"]


@pytest.mark.parametrize("style", ["bricks", "plates"])
def test_thick_parts_are_hollow_inside(style):
    n = 14 if style == "bricks" else 36
    x, y, z = np.mgrid[:18, :n, :18]
    ball = ((x - 8.5) / 9) ** 2 + ((y - n / 2 + 0.5) / (n / 2)) ** 2 + ((z - 8.5) / 9) ** 2 <= 1
    cells = Cells(ball, np.where(ball, NAMES.index("Red"), -1).astype(np.int16), SIZES[style])
    left = hollow(cells)
    hole = ball & ~left.solid
    assert hole.sum() > 0.15 * ball.sum()
    assert (ndimage.binary_fill_holes(left.solid) == ball).all()                    # nobody can see in
    outside = ~np.pad(ball, 6)
    hole_there = np.pad(hole, 6)
    assert not (hole_there & ndimage.binary_dilation(outside, np.ones((3, 1, 3), bool), iterations=2)).any()
    assert not (hole_there & ndimage.binary_dilation(outside, np.ones((1, 3, 1), bool), iterations=2)).any()
    for layer in range(1, n):                           # its roof rests on the layer below, a stud over at most
        held = ndimage.binary_dilation(left.solid[:, layer - 1], np.ones((3, 3), bool))
        assert held[left.solid[:, layer] & hole[:, layer - 1]].all()
    p = pack(left, np.zeros(ball.shape + (len(NAMES),)), style, effort=0.3)
    assert check(p) == []
    buildable(M.finish(p, 18))


def test_thin_models_stay_solid():
    solid = np.ones((5, 20, 9), bool)
    cells = Cells(solid, np.zeros(solid.shape, np.int16), BRICK_HEIGHT)
    assert (hollow(cells).solid == solid).all()


def test_small_strong_details_keep_their_colour():
    shape = block(np.ones((8, 8, 8), bool), (242, 205, 55))
    shape.colour[76:, 60:68, 30:38] = (10, 10, 10)              # an eye smaller than a stud
    cells, cost = to_cells(shape, 8, PLATE_HEIGHT)
    cells = choose_colours(cells, cost, "plates")
    used = {NAMES[c] for c in np.unique(cells.colour) if c >= 0}
    assert used == {"Yellow", "Black"}


@pytest.mark.parametrize("style", ["bricks", "plates"])
@pytest.mark.parametrize("shift", [0, 3, 5])
def test_an_eye_split_between_pieces_still_gets_one(style, shift):
    """Outvoted in each of the cells it touches, it has to claim one of them."""
    shape = block(np.ones((8, 8, 8), bool), (242, 205, 55))
    height = 10 * SIZES[style]
    middle = round(4 * height) + shift                          # around a corner where four cells meet
    y, z = np.mgrid[:80, :80]
    shape.colour[79][np.hypot(y - middle + 0.5, z - 39.5) < 4.6] = (15, 15, 15)
    cells, cost = to_cells(shape, 8, SIZES[style])
    cells = choose_colours(cells, cost, style)
    dark = np.argwhere(cells.colour == NAMES.index("Black"))
    assert 1 <= len(dark) <= (2 if style == "bricks" else 3)
    assert {NAMES[c] for c in np.unique(cells.colour) if c >= 0} == {"Yellow", "Black"}


@pytest.mark.parametrize("style", ["bricks", "plates"])
@pytest.mark.parametrize("tint, stays", [(0.45, "Yellow"), (0.5, "Yellow"), (0.7, "Orange")])
def test_warm_light_on_a_yellow_duck_leaves_no_specks(style, tint, stays):
    """Opposite an orange beak, a patch in between the two colours needs clear evidence to turn orange."""
    yellow, orange = np.array([242, 205, 55]), np.array([225, 120, 30])
    shape = block(np.ones((8, 8, 8), bool), yellow)
    shape.colour[76:, 20:60, 20:60] = orange
    shape.colour[:4, 20:60, 20:60] = yellow * (1 - tint) + orange * tint
    cells, cost = to_cells(shape, 8, SIZES[style])
    cells = choose_colours(cells, cost, style)
    middle = cells.colour[0, cells.colour.shape[1] // 2 - 1:cells.colour.shape[1] // 2 + 1, 3:5]
    assert {NAMES[c] for c in np.unique(middle)} == {stays}


def test_top_heavy_models_get_a_stand():
    tall = np.zeros((9, 12, 9), bool)
    tall[4, :, 4] = True
    tall[4:, 11, 4] = True
    m = build(block(tall), 12, "bricks")
    assert m.notes["stand"] and m.notes["tips_at_degrees"] > 6
    assert M.pieces()[m.bricks[0, PIECE]]["kind"] == "stand" and m.bricks[0, Y] == 0
    assert not build(block(np.ones((8, 4, 8), bool)), 10, "bricks").notes["stand"]
    assert not build(block(tall), 12, "bricks", stand="never").notes["stand"]


@pytest.mark.parametrize("w, d", [(24, 16), (24, 24), (24, 40), (48, 48)])
def test_large_stands_hold_together(w, d):
    slab = M._slab(w, d, 0)
    grid = M.owners(slab)
    assert (grid >= 0).all() and grid.shape == (w, 2, d)
    below, above = M.joints(slab)
    reached, todo = {0}, [0]
    while todo:
        for j in below[todo[-1]] + above[todo.pop()]:
            if j not in reached:
                reached.add(j)
                todo.append(j)
    assert len(reached) == len(slab)


def test_ldraw_file_describes_the_same_model(pot_model):
    codes = {p["ldraw"]: p for p in M.pieces()}
    text = export.ldraw(pot_model, "Pot\r\n0 bad")
    lines = [line.split() for line in text.splitlines() if line.startswith("1 ") and line.endswith(".dat")]
    assert len(lines) == len(pot_model.bricks)
    assert export.ldraw(pot_model).count("0 STEP") == pot_model.steps
    grid = np.zeros(pot_model.dims, int)
    for t in lines:
        x, y, z = (float(v) for v in t[2:5])
        p = codes[t[-1][:-4]]
        a, b = max(p["a"], p["b"]), min(p["a"], p["b"])
        w, d = (a, b) if t[5] == "1" else (b, a)
        x0, z0, y0 = round(x / 20 - w / 2), round(-z / 20 - d / 2), round(-y / 8) - p["height"]
        spot = grid[x0:x0 + w, y0:y0 + p["height"], z0:z0 + d]
        assert spot.size == w * d * p["height"] and not spot.any()
        spot += 1 + [c["ldraw"] for c in colours()].index(int(t[1]))
    own = M.owners(pot_model.bricks)
    assert (np.where(own >= 0, pot_model.bricks[own, COLOUR] + 1, 0) == grid).all()


def test_shopping_lists_add_up(pot_model):
    n = len(pot_model.bricks)
    rows = pot_model.parts_list()
    assert sum(r["quantity"] for r in rows) == n
    items = ET.fromstring(export.bricklink_xml(pot_model))
    assert sum(int(i.findtext("MINQTY")) for i in items) == n
    assert {(i.findtext("ITEMID"), i.findtext("COLOR")) for i in items} == {(r["bricklink"], str(r["bricklink_colour"])) for r in rows}
    for text in (export.rebrickable_csv(pot_model), export.parts_csv(pot_model)):
        table = list(csv.DictReader(io.StringIO(text)))
        assert sum(int(r["Quantity"]) for r in table) == n


def test_json_round_trip(pot_model):
    again = M.Model.from_json(json.loads(json.dumps(pot_model.to_json())))
    assert (again.bricks == pot_model.bricks).all() and (again.step == pot_model.step).all()
    assert again.notes == pot_model.notes and again.style == pot_model.style


def test_instructions_are_a_pdf():
    m = build(block(np.ones((4, 3, 4), bool)), 10, "bricks")
    seen = []
    data = booklet(m, "Tiny <block> & more", progress=seen.append)
    assert data.startswith(b"%PDF") and seen[-1] == 1


def test_same_input_gives_the_same_model():
    a, b = build(teapot(), 14, "bricks"), build(teapot(), 14, "bricks")
    assert a.to_json() == b.to_json()


def test_catalogue_is_consistent():
    table = catalogue()
    assert len({c["bricklink"] for c in table["colours"]}) == len(table["colours"]) == len({c["ldraw"] for c in table["colours"]})
    for c in table["colours"]:
        assert set(c["brick"]) <= set(table["bricks"]) and set(c["plate"]) <= set(table["plates"])
    by_name = {c["name"]: c for c in table["colours"]}
    assert (by_name["White"]["bricklink"], by_name["Black"]["bricklink"], by_name["Red"]["bricklink"]) == (1, 11, 5)


def test_colour_difference_matches_published_values():
    """Reference pairs from Sharma, Wu and Dalal (2005)."""
    pairs = [((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425), ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0),
             ((50, 2.5, 0), (73, 25, -18), 27.1492), ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082)]
    for a, b, want in pairs:
        assert difference(np.array(a), np.array(b)) == pytest.approx(want, abs=1e-3)
