"""Regenerate backend/bricked/engine/parts.json from Rebrickable's catalogue.

    python tools/build_parts_table.py rb.db

``rb.db`` is an SQLite build of Rebrickable's public downloads
(https://rebrickable.com/downloads), for example from
https://github.com/ojuuji/rb.db/releases. A shape and colour pair is listed
only if LEGO put it in at least ``MIN_SETS`` sets since ``SINCE``, so every
brick the app asks for can actually be bought.
"""

import json
import sqlite3
import sys
from pathlib import Path

SINCE, MIN_SETS = 2020, 2
# width x length: every mould number that counts as the same piece, usual one first
BRICKS = {
    "1x1": ["3005"], "1x2": ["3004"], "1x3": ["3622"], "1x4": ["3010"], "1x6": ["3009"], "1x8": ["3008"],
    "2x2": ["3003"], "2x3": ["3002"], "2x4": ["3001"], "2x6": ["2456", "44237"], "2x8": ["3007", "93888"],
}
PLATES = {
    "1x1": ["3024"], "1x2": ["3023"], "1x3": ["3623"], "1x4": ["3710"], "1x6": ["3666"], "1x8": ["3460"],
    "2x2": ["3022"], "2x3": ["3021"], "2x4": ["3020"], "2x6": ["3795"], "2x8": ["3034"],
    "4x4": ["3031"], "4x6": ["3032"], "4x8": ["3035"],
}
# single plates big enough to stand a model on
STANDS = {
    "4x4": ["3031"], "4x6": ["3032"], "4x8": ["3035"], "6x6": ["3958"], "6x8": ["3036"], "6x10": ["3033"], "6x12": ["3028"],
    "8x8": ["41539"], "6x14": ["3456"], "6x16": ["3027"], "8x16": ["92438"], "16x16": ["91405"],
}
OUT = Path(__file__).resolve().parents[1] / "backend/bricked/engine/parts.json"


def main(path: str) -> None:
    db = sqlite3.connect(path)

    def code(table: str, key: str, value, system: str):
        rows = db.execute(
            f"select ext_id from {table} where {key}=? and ext_system=? order by is_export_id desc, rowid", (value, system)
        ).fetchall()
        codes = [r[0] for r in rows]
        return value if value in codes else codes[0] if codes else None

    sets = {}
    for part, colour, n in db.execute(
        """select ip.part_num, ip.color_id, count(distinct s.set_num) from inventory_parts ip
           join inventories i on i.id = ip.inventory_id join sets s on s.set_num = i.set_num
           where s.year >= ? and ip.is_spare = 0 group by 1, 2""", (SINCE,)):
        sets[part, colour] = n

    colours = []
    for cid, name, rgb in db.execute("select id, name, rgb from colors where is_trans = 0 and id >= 0 and id < 9999 order by id"):
        if any(w in name for w in ("Chrome", "Glitter", "Metallic", "Pearl", "Glow", "Speckle", "Modulex", "Flat Silver", "HO ", "Milky", "Duplo", "[")):
            continue
        have = {kind: [s for s, nums in shapes.items() if sum(sets.get((p, cid), 0) for p in nums) >= MIN_SETS]
                for kind, shapes in (("brick", BRICKS), ("plate", PLATES), ("stand", STANDS))}
        bl, ld = code("color_mappings", "id", cid, "BL"), code("color_mappings", "id", cid, "LD")
        if ("1x1" not in have["brick"] and "1x1" not in have["plate"]) or bl is None or ld is None:
            continue
        colours.append({"id": cid, "name": name, "hex": f"#{rgb.lower()}", "bricklink": bl, "ldraw": ld, **have})

    def parts(shapes):
        return {s: {"part": n[0], "bricklink": code("part_mappings", "part_num", n[0], "BL") or n[0],
                    "ldraw": n[0]} for s, n in shapes.items()}      # old numbers redirect to current files

    table = {"source": "Rebrickable catalogue (rebrickable.com/downloads)", "since": SINCE,
             "bricks": parts(BRICKS), "plates": parts(PLATES), "stands": parts(STANDS), "colours": colours}
    text = json.dumps(table, indent=1)
    OUT.write_text(text + "\n")
    print(f"{len(colours)} colours, {sum(len(c['brick']) for c in colours)} bricks and "
          f"{sum(len(c['plate']) for c in colours)} plates written to {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
