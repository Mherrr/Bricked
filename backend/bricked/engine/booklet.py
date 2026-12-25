"""Printable building instructions: cover, parts list, and one drawing per step."""

from __future__ import annotations

import io
import math
from collections import Counter

import numpy as np
from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen import canvas

from . import render
from .bricks import COLOUR, D, H, PIECE, W
from .model import Model, pieces, section_name
from .parts import PLATE_HEIGHT

rl_config.useA85 = 0        # store pictures as they are, not as text, which takes a quarter more room
INK, SOFT, LINE, PALE = HexColor("#1b1b1f"), HexColor("#6b6b73"), HexColor("#d9d7d2"), HexColor("#eaf4fa")
AZIMUTHS = [math.radians(a) for a in (35, 125, 215, 305)]
TILT = math.radians(30)
DISCLAIMER = "LEGO® is a trademark of the LEGO Group, which does not sponsor, authorise or endorse this model."


def piece_picture(piece: int, colour: int, width: int = 180, height: int = 130) -> np.ndarray:
    """A single piece on a transparent background, always drawn at the same scale."""
    p = pieces()[piece]
    w, d = max(p["a"], p["b"]), min(p["a"], p["b"])
    brick = np.array([[0, 0, 0, w, d, p["height"], colour, piece]], np.int32)
    centre, fit = render.frame((w, p["height"], d), width, height, AZIMUTHS[0], TILT, 0.03)
    return render.draw(brick, width, height, AZIMUTHS[0], TILT, view=(centre, max(fit, 5.2 / width)))


def step_picture(model: Model, step: int, width: int, height: int, azimuth: float | None = None) -> tuple[np.ndarray, float]:
    """The model after ``step``, or the section it builds, with the new pieces outlined, from a side where they show."""
    lo, hi = model.box(model.section[step])
    grid = model.grid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    grid = np.where((grid >= 0) & model.shown(step)[grid], grid, -1).astype(np.int32)
    n = len(model.bricks)
    best = None
    for a in AZIMUTHS if azimuth is None else [azimuth] + [a for a in AZIMUTHS if a != azimuth]:
        # A small draft is enough to see whether every new piece is visible.
        fwd, right, down = render._view(a, TILT)
        centre, px = render.frame(grid.shape, 160, 160, a, TILT)
        _, ids = render._cast(grid, np.zeros((n, 3)), np.ones(n), centre, fwd, right, down, 160, 160, px, PLATE_HEIGHT, px)
        seen = np.bincount(ids[ids >= 0], minlength=n)[model.step == step]
        score = (seen >= 3).mean()
        if best is None or score > best[0] + 0.15:      # turn the model only when it really helps
            best = (score, a)
        if score == 1:
            break
    a = best[1]
    centre, px = render.frame(grid.shape, width, height, a, TILT, 0.03)
    view = (centre, max(px, 20 / width))                # a small section doesn't have to fill the picture
    return render.draw(model.bricks, width, height, a, TILT, new=model.added(step) if step else None, view=view, grid=grid), a


def note(model: Model, step: int) -> str:
    """What to know about a step that its picture doesn't say."""
    own, name = int(model.section[step]), section_name
    under, joining = int(model.under[model.step == step].sum()), [name(k) for k in model.joining(step)]
    out = []
    if own:
        first = not (model.section[:step] == own).any()
        out.append(f"Section {name(own)}: build this on its own." if first else f"Section {name(own)}.")
    if under:
        out.append(f"First clip {under} piece{'s' if under > 1 else ''} to the underside.")
    if joining:
        names = f"section{'s' if len(joining) > 1 else ''} {' and '.join(joining)}"
        out.append(f"Press the new piece onto {names}, then press it all onto {f'section {name(own)}' if own else 'the model'}.")
    return " ".join(out)


def _image(rgba: np.ndarray, pale: bool = False) -> ImageReader:
    paper = (234, 244, 250) if pale else (255, 255, 255)
    return ImageReader(io.BytesIO(render.jpeg(render.flatten(rgba, paper), 86)))


def booklet(model: Model, title: str = "", paper: str = "letter", progress=lambda share: None) -> bytes:
    page = letter if paper == "letter" else A4
    W_, H_ = page
    m = 36
    out = io.BytesIO()
    c = canvas.Canvas(out, pagesize=page, pageCompression=1)
    title = " ".join(title.split())[:60] or "Your brick model"
    c.setTitle(f"{title} – building instructions")
    c.setAuthor("Bricked")
    pictures: dict[tuple[int, int, bool], ImageReader] = {}

    def piece_image(p, k, pale=False):
        if (p, k, pale) not in pictures:
            pictures[p, k, pale] = _image(piece_picture(p, k), pale)
        return pictures[p, k, pale]

    def footer():
        c.setFont("Helvetica", 8)
        c.setFillColor(SOFT)
        c.drawRightString(W_ - m, 20, str(c.getPageNumber()))
        c.drawString(m, 20, title)

    # Cover
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 30)
    c.drawString(m, H_ - 74, title)
    c.setFont("Helvetica", 12)
    c.setFillColor(SOFT)
    x, y, z = (v / 10 for v in model.millimetres)
    c.drawString(m, H_ - 96, f"{len(model.bricks):,} pieces   ·   {model.steps} steps   ·   {x:.0f} × {z:.0f} × {y:.0f} cm")
    side = W_ - 2 * m
    c.drawImage(_image(render.draw(model.bricks, 1100, 1100)), m, (H_ - side) / 2 - 10, side, side)
    c.setFont("Helvetica", 7.5)
    c.drawString(m, 20, DISCLAIMER)
    c.showPage()

    # Parts list
    rows = model.parts_list()
    columns, cell_w, cell_h = 5, (W_ - 2 * m) / 5, 74
    per_page = columns * int((H_ - 2 * m - 50) // cell_h)
    for start in range(0, len(rows), per_page):
        c.setFillColor(INK)
        c.setFont("Helvetica-Bold", 18)
        c.drawString(m, H_ - m - 14, "Parts" if start == 0 else "Parts (continued)")
        for i, r in enumerate(rows[start:start + per_page]):
            x0, y0 = m + (i % columns) * cell_w, H_ - m - 50 - (i // columns + 1) * cell_h + 14
            c.drawImage(piece_image(r["piece"], r["colour_index"]), x0 + 4, y0 + 22, 62, 45)
            c.setFillColor(INK)
            c.setFont("Helvetica-Bold", 11)
            c.drawString(x0 + 70, y0 + 40, f"{r['quantity']}×")
            c.setFont("Helvetica", 6.8)
            c.setFillColor(SOFT)
            c.drawString(x0 + 4, y0 + 13, r["name"])
            c.drawString(x0 + 4, y0 + 4, f"{r['colour']} · {r['part']}")
        footer()
        c.showPage()

    # Steps, six to a page
    gap = 12
    box_w, box_h = (W_ - 2 * m - gap) / 2, (H_ - 2 * m - 2 * gap - 8) / 3
    facing: dict[int, float] = {}                       # the side each section was last seen from
    for s in range(model.steps):
        slot = s % 6
        x0 = m + (slot % 2) * (box_w + gap)
        y0 = H_ - m - (slot // 2 + 1) * box_h - (slot // 2) * gap
        own = int(model.section[s])
        c.setStrokeColor(LINE)
        c.setLineWidth(0.8)
        c.setFillColor(PALE)
        c.roundRect(x0, y0, box_w, box_h, 8, fill=int(own > 0))
        lots = sorted(Counter((int(b[PIECE]), int(b[COLOUR])) for b in model.bricks[model.step == s]).items(), key=lambda t: -t[0][0])
        # Steps with many kinds of pieces get smaller pictures of them, so the drawing keeps its room.
        for f in (1, 0.85, 0.7, 0.6, 0.5, 0.4, 0.3):
            across = int((box_w - 54) / (42 * f))
            room = 34 * f * math.ceil(len(lots) / across) + 6
            if room < 0.45 * box_h:
                break
        c.setFillColor(INK)
        c.setFont("Helvetica-Bold", 22 if s < 99 else 17 if s < 999 else 13)
        c.drawString(x0 + 10, y0 + box_h - 27, str(s + 1))
        for i, ((p, k), n) in enumerate(lots):
            px, py = x0 + 46 + (i % across) * 42 * f, y0 + box_h - 6 - 26 * f - (i // across) * 34 * f
            c.drawImage(piece_image(p, k, own > 0), px, py, 36 * f, 26 * f)
            c.setFont("Helvetica-Bold", 7.5 * max(f, 0.7))
            c.drawString(px + 1, py - 4 * f, f"{n}×")
        words = simpleSplit(note(model, s), "Helvetica", 8, box_w - 20)
        extra = 10 * len(words)
        c.setFont("Helvetica", 8)
        for i, line in enumerate(reversed(words)):
            c.drawString(x0 + 10, y0 + 8 + 10 * i, line)
        w, h = box_w - 16, box_h - room - 12 - extra
        picture, side_shown = step_picture(model, s, int(w * 2.4), int(h * 2.4), facing.get(own))
        c.drawImage(_image(picture, own > 0), x0 + 8, y0 + 6 + extra, w, h)
        if facing.setdefault(own, side_shown) != side_shown:
            c.setFont("Helvetica-Bold", 8)
            c.setFillColor(HexColor("#c4281c"))
            c.drawRightString(x0 + box_w - 10, y0 + 8 + extra, "Turn the model" if own == 0 else "Turn it round")
        facing[own] = side_shown
        if slot == 5 or s == model.steps - 1:
            footer()
            c.showPage()
        progress((s + 1) / model.steps)
    c.save()
    return out.getvalue()
