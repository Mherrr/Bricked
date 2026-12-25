"""Files other tools can read: LDraw, BrickLink wanted list, Rebrickable and plain CSV."""

from __future__ import annotations

import csv
import io
from xml.sax.saxutils import escape

from .bricks import COLOUR, D, H, PIECE, W, X, Y, Z
from .model import Model, pieces, section_name
from .parts import colours

LDU_STUD, LDU_PLATE = 20, 8


def ldraw(model: Model, title: str = "Bricked model") -> str:
    """An LDraw file with build steps, for BrickLink Studio, LeoCAD and other LDraw tools.

    Sections that are built on their own become submodels, as they do in those tools.
    """
    title = " ".join(title.split())[:80] or "Bricked model"
    file = lambda k: f"section-{section_name(k).lower()}.ldr" if k else "model.ldr"
    pieces_in: dict[int, list[int]] = {}
    for i, step in enumerate(model.step):
        pieces_in.setdefault(int(step), []).append(i)
    out = []
    for k in range(len(model.joins) + 1):
        if model.joins:
            out.append(f"0 FILE {file(k)}")
        out += [f"0 {f'Section {section_name(k)}' if k else title}", f"0 Name: {file(k)}", "0 Author: Bricked", ""]
        for step in (int(s) for s in (model.section == k).nonzero()[0]):
            # Every section uses the model's own coordinates, so it goes in without being moved.
            out += [f"1 16 0 0 0 1 0 0 0 1 0 0 0 1 {file(j)}" for j in model.joining(step)]
            for b in model.bricks[pieces_in[step]]:
                # LDraw has -Y up, and a part's origin is the middle of its top face.
                x = (b[X] + b[W] / 2) * LDU_STUD
                z = -(b[Z] + b[D] / 2) * LDU_STUD
                y = -(b[Y] + b[H]) * LDU_PLATE
                # LDraw parts lie with their long side along X.
                turn = "1 0 0 0 1 0 0 0 1" if b[W] >= b[D] else "0 0 1 0 1 0 -1 0 0"
                out.append(f"1 {colours()[b[COLOUR]]['ldraw']} {x:g} {y:g} {z:g} {turn} {pieces()[b[PIECE]]['ldraw']}.dat")
            out.append("0 STEP")
        if model.joins:
            out += ["0 NOFILE", ""]
    return "\r\n".join(out + [""])


def bricklink_xml(model: Model) -> str:
    """Paste into BrickLink > Want > Upload > "Upload BrickLink XML format"."""
    rows = "".join(
        f"<ITEM><ITEMTYPE>P</ITEMTYPE><ITEMID>{escape(r['bricklink'])}</ITEMID><COLOR>{r['bricklink_colour']}</COLOR>"
        f"<MINQTY>{r['quantity']}</MINQTY></ITEM>\n" for r in model.parts_list())
    return f"<INVENTORY>\n{rows}</INVENTORY>\n"


def rebrickable_csv(model: Model) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["Part", "Color", "Quantity"])
    w.writerows([r["part"], r["rebrickable_colour"], r["quantity"]] for r in model.parts_list())
    return out.getvalue()


def parts_csv(model: Model) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["Quantity", "Piece", "Colour", "LEGO part number", "BrickLink colour number"])
    w.writerows([r["quantity"], r["name"], r["colour"], r["part"], r["bricklink_colour"]] for r in model.parts_list())
    return out.getvalue()
