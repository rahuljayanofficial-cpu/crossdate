"""python -m crossdate.judge UNROLLING --lines relative_windings.json --out result.json"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from . import table
from .axis import Axis
from .locate import Unrolling, all_turns, closest, locate_all
from .marks import read_beside, read_lines
from .pieces import Pieces
from .turns import Kept, Table, in_fit, renumber


def arguments(argv=None):
    p = argparse.ArgumentParser(prog="python -m crossdate.judge", description="Measure an unrolling on what people marked and checked by hand. "
                                "The team's generation 19 was fitted with those marks and pieces: they favour it.")
    p.add_argument("unrolling", help="folder with one tifxyz folder per winding (w064, ...) or an .npz of crossdate.surface")
    p.add_argument("--against", metavar="OTHER", help="a second unrolling; both are measured on the same pairs, points and places")
    p.add_argument("--table", nargs="+", help=".npz with the places of corrected turns in UNROLLING (crossdate.judge.turns), or several, each for "
                   "its own heights: judges the corrected unrolling, against UNROLLING as it is")
    p.add_argument("--heights", choices=("scan", "fit"), help="with --table: whose heights the table's are, if the file says nothing or "
                   "something else (default: the fit's)")
    p.add_argument("--fit", help="with --table: the fit behind UNROLLING, as crossdate.fit.model reads it, for the angles of the table")
    p.add_argument("--keep", help="with --table: file for what UNROLLING and the fit have at the points; the next table needs only this file")
    p.add_argument("--lines", help="the team's counting lines (relative_windings.json of the spiral dataset)")
    p.add_argument("--beside", help=".npz with places beside the marks, on the same sheets")
    p.add_argument("--beside-distance", type=float, default=16.0, metavar="VOXELS", help="which of its distances (default 16)")
    p.add_argument("--pieces", help="hand-checked pieces, written by crossdate.judge.sample_pieces")
    p.add_argument("--held-back", action="store_true", help="only the half of the pieces that `crossdate.number solve --hold-back` has left out")
    p.add_argument("--umbilicus", help="umbilicus.json of the spiral dataset; without it the middle of the innermost winding is the axis")
    p.add_argument("--only", help="use only these counting lines (held back from a fit, say): numbers, or a file with numbers")
    p.add_argument("--windings", help="read only these windings, such as 46-129")
    p.add_argument("--bands", default="10,46,64", help="where the winding ranges of the tables begin (default 10,46,64)")
    p.add_argument("--limit", type=float, default=10.0, help="a turn belongs to a mark if it passes within this many voxels (default 10)")
    p.add_argument("--step", type=int, default=1, help="read every n-th row and column. Published grids have a point every 20 voxels and "
                   "need all of them: every second one already changes the result")
    p.add_argument("--scale", type=float, default=1.0, help="multiplies the unrolling's coordinates (4 for a grid of 38.4 um)")
    p.add_argument("--voxel-um", type=float, default=9.6)
    p.add_argument("--out", help="write all numbers to this .json")
    return p.parse_args(argv)


def judge(a) -> tuple[dict, str]:
    """All numbers, and the tables as text."""
    began = time.time()
    windings = None
    if a.windings:
        first, _, last = a.windings.partition("-")
        windings = range(int(first), int(last or first) + 1)
    only = None
    if a.only:
        only = {int(n) for n in re.findall(r"\d+", Path(a.only).read_text("utf-8") if Path(a.only).is_file() else a.only)}
    axis, old, new, kept = Axis.from_json(a.umbilicus) if a.umbilicus else None, None, None, Kept(a.keep)
    if a.against:
        old = Unrolling(a.against, windings, a.step, a.scale, axis)
        axis = old.axis
    if not a.table or axis is None or Path(a.unrolling).exists():
        new = Unrolling(a.unrolling, windings, a.step, a.scale, axis)
        axis = new.axis

    parts = {}
    if a.lines:
        parts["lines"] = read_lines(a.lines, axis, only, a.limit)
    if a.beside:
        parts["beside"] = read_beside(a.beside, axis, a.beside_distance, only, a.limit)
    if a.pieces:
        parts["pieces"] = Pieces.read(a.pieces, axis, a.voxel_um, a.held_back)
    asked = [(name, q) for name, part in parts.items() for q in part.questions()]
    questions = [q for _, q in asked]
    names = [Path(a.unrolling).name, a.against and Path(a.against).name]
    before = old and locate_all(old, questions)
    if a.table:
        todo = [q for q in questions if q not in kept]
        if todo:
            for q, r in zip(todo, all_turns(new, todo)):
                kept.put(q, r, in_fit(q["points"], q["angle"], a.fit, a.umbilicus), new.checked)
            kept.save()
        got, tables, checked = [kept.get(q) for q in questions], [Table.load(t, a.heights) for t in a.table], kept.checked
        if not old:
            before, names = _places(questions, [r for r, _ in got]), [f"{names[0]} with {Path(a.table[0]).stem}", names[0]]
        found = _places(questions, [renumber(tables, r, q["angle"], there, q["points"][:, 0]) for q, (r, there) in zip(questions, got)])
    else:
        found, checked = locate_all(new, questions), new.checked
    bands = table.bands([int(v) for v in a.bands.split(",")])
    out = dict(unrolling=names[0], against=names[1], surface=checked, surface_against=old and old.checked,
               settings=dict(limit_voxels=a.limit, step=a.step, voxel_um=a.voxel_um, bands=[b[2] for b in bands]))
    read = f", the table at the heights of the {' and the '.join(sorted({t.heights for t in tables}))}" if a.table else ""
    say = [f"{names[0]}: windings {checked['first']} to {checked['last']}, {checked['points']:,} points, "
           f"{checked['jumps']} jumps of the turn number between neighbouring points{read}"]
    for name, part in parts.items():
        mine = [i for i, (n, _) in enumerate(asked) if n == name]
        out[name] = part.judge([found[i] for i in mine], before and [before[i] for i in mine], bands)
        say += part.show(out[name], names[1])
    out["seconds"] = round(time.time() - began, 1)
    return out, "\n\n".join(say)


def _places(questions, rows):
    return [closest(len(q["points"]), r) for q, r in zip(questions, rows)]


def main(argv=None) -> None:
    a = arguments(argv)
    result, words = judge(a)
    print(words)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1), "utf-8")
        print(f"\nAll numbers in {a.out} ({result['seconds']} s)")


if __name__ == "__main__":
    main()
