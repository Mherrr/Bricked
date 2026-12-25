"""Files other tools can read: LDraw, BrickLink wanted list, Rebrickable and plain CSV."""

from __future__ import annotations

import csv
import io
from xml.sax.saxutils import escape

from .bricks import COLOUR, D, H, PIECE, W, X, Y, Z
from .model import Model, pieces
from .parts import colours

LDU_STUD, LDU_PLATE = 20, 8


def ldraw(model: Model, title: str = "Bricked model") -> str:
    """An .ldr file with build steps, for BrickLink Studio, LeoCAD and other LDraw tools."""
    title = " ".join(title.split())[:80] or "Bricked model"
    out = [f"0 {title}", "0 Name: model.ldr", "0 Author: Bricked", "0 !LICENSE Licensed under CC BY 4.0 : see CAreadme.txt", ""]
    out = [line for line in out if "!LICENSE" not in line]
    now = 0
    for b, step in zip(model.bricks, model.step):
        if step != now:
            out.append("0 STEP")
            now = step
        # LDraw has -Y up, and a part's origin is the middle of its top face.
        x = (b[X] + b[W] / 2) * LDU_STUD
        z = -(b[Z] + b[D] / 2) * LDU_STUD
        y = -(b[Y] + b[H]) * LDU_PLATE
        # LDraw parts lie with their long side along X.
        turn = "1 0 0 0 1 0 0 0 1" if b[W] >= b[D] else "0 0 1 0 1 0 -1 0 0"
        out.append(f"1 {colours()[b[COLOUR]]['ldraw']} {x:g} {y:g} {z:g} {turn} {pieces()[b[PIECE]]['ldraw']}.dat")
    return "\r\n".join(out + ["0 STEP", ""])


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
