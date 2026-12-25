"""Printable building instructions: cover, parts list, and one drawing per step."""

from __future__ import annotations

import io
import math
from collections import Counter

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from . import render
from .bricks import COLOUR, D, H, PIECE, W
from .model import Model, pieces
from .parts import PLATE_HEIGHT

INK, SOFT, LINE = HexColor("#1b1b1f"), HexColor("#6b6b73"), HexColor("#d9d7d2")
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
    """The model as it stands after ``step``, new pieces outlined, from a side where they show."""
    shown = model.step <= step
    bricks, new = model.bricks[shown], (model.step == step)[shown]
    best = None
    order = AZIMUTHS if azimuth is None else [azimuth] + [a for a in AZIMUTHS if a != azimuth]
    for a in order:
        # A small draft is enough to see whether every new piece is visible.
        grid = render.owners(bricks)
        fwd, right, down = render._view(a, TILT)
        centre, px = render.frame(model.dims, 160, 160, a, TILT)
        _, ids = render._cast(grid, np.zeros((len(bricks), 3)), np.ones(len(bricks)), centre, fwd, right, down, 160, 160, px, PLATE_HEIGHT, px)
        seen = np.bincount(ids[ids >= 0], minlength=len(bricks))[new]
        score = (seen >= 3).mean()
        if best is None or score > best[0] + 0.15:      # turn the model only when it really helps
            best = (score, a)
        if score == 1:
            break
    a = best[1]
    view = render.frame(model.dims, width, height, a, TILT, 0.03)
    return render.draw(bricks, width, height, a, TILT, new=new if step else None, view=view), a


def _image(rgba: np.ndarray) -> ImageReader:
    return ImageReader(io.BytesIO(render.jpeg(render.flatten(rgba), 86)))


def booklet(model: Model, title: str = "", paper: str = "letter", progress=lambda share: None) -> bytes:
    page = letter if paper == "letter" else A4
    W_, H_ = page
    m = 36
    out = io.BytesIO()
    c = canvas.Canvas(out, pagesize=page, pageCompression=1)
    title = " ".join(title.split())[:60] or "Your brick model"
    c.setTitle(f"{title} – building instructions")
    c.setAuthor("Bricked")
    pictures: dict[tuple[int, int], ImageReader] = {}

    def piece_image(p, k):
        if (p, k) not in pictures:
            pictures[p, k] = _image(piece_picture(p, k))
        return pictures[p, k]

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
    azimuth = None
    for s in range(model.steps):
        slot = s % 6
        x0 = m + (slot % 2) * (box_w + gap)
        y0 = H_ - m - (slot // 2 + 1) * box_h - (slot // 2) * gap
        c.setStrokeColor(LINE)
        c.setLineWidth(0.8)
        c.roundRect(x0, y0, box_w, box_h, 8)
        mine = model.step == s
        lots = sorted(Counter((int(b[PIECE]), int(b[COLOUR])) for b in model.bricks[mine]).items(), key=lambda t: -t[0][0])
        lines = math.ceil(len(lots) / 5)
        room = 34 * lines + 6
        c.setFillColor(INK)
        c.setFont("Helvetica-Bold", 22)
        c.drawString(x0 + 10, y0 + box_h - 27, str(s + 1))
        for i, ((p, k), n) in enumerate(lots):
            px, py = x0 + 46 + (i % 5) * 42, y0 + box_h - 32 - (i // 5) * 34
            c.drawImage(piece_image(p, k), px, py, 36, 26)
            c.setFont("Helvetica-Bold", 7.5)
            c.drawString(px + 1, py - 4, f"{n}×")
        extra = 0
        if model.under[mine].any():
            c.setFont("Helvetica-Oblique", 7.5)
            c.setFillColor(SOFT)
            n = int(model.under[mine].sum())
            c.drawString(x0 + 10, y0 + 8, f"Clip {n} piece{'s' if n > 1 else ''} to the underside before you press this step on.")
            extra = 10
        w, h = box_w - 16, box_h - room - 12 - extra
        picture, turned = step_picture(model, s, int(w * 2.4), int(h * 2.4), azimuth)
        c.drawImage(_image(picture), x0 + 8, y0 + 6 + extra, w, h)
        if azimuth is not None and turned != azimuth:
            c.setFont("Helvetica-Bold", 8)
            c.setFillColor(HexColor("#c4281c"))
            c.drawRightString(x0 + box_w - 10, y0 + 8 + extra, "Turn the model")
        azimuth = turned
        if slot == 5 or s == model.steps - 1:
            footer()
            c.showPage()
        progress((s + 1) / model.steps)
    c.save()
    return out.getvalue()
