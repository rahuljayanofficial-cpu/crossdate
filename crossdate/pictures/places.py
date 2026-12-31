"""Where to look, chosen by a rule and not by eye.

The team's people marked lines across the scroll, one mark on every papyrus sheet. The rule: of the lines that go on for
at least three sheets at winding 64 or further out in the first unrolling, sorted by their number in the team's file, take every fifth, from
the first on. Only that outer part of a line is shown.

    python -m crossdate.pictures.places BEFORE --out places.json

Where only some heights were worked on, --heights FROM TO keeps those of the chosen places that lie between them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .scan import CT, MARKS, UMBILICUS, read_json
from .shape import Axis, by_angle, each_winding


def load_marks(source=MARKS) -> dict[int, np.ndarray]:
    """People's counting lines: number of the line -> [marks, 4] with the count and z, y, x, in the order of the count."""
    lines = {}
    for number, line in read_json(source)["collections"].items():
        m = np.array([(p["wind_a"], *p["p"][::-1]) for p in line["points"].values() if p.get("wind_a") is not None], float)
        if len(m) > 1:
            lines[int(number)] = m[np.lexsort((m[:, 1], m[:, 0]))]
    return lines


def turn_numbers(path, axis: Axis, points, step: int = 4, cells: int = 180) -> np.ndarray:
    """The place of points [n, 3] (z, y, x) among the turns of an unrolling: winding + angle + part of the way to the next turn; NaN outside."""
    z = points[:, 0]
    heights = np.arange(z.min() - 80, z.max() + 160, 80.0)
    angles = (np.arange(cells) + 0.5) / cells
    names, radius = [], []
    cy, cx = axis.at(heights)
    for w, grid in each_winding(path, step=step):
        p = by_angle(grid, axis, heights, angles)
        names.append(w)
        radius.append(np.hypot(p[1] - cy[:, None], p[2] - cx[:, None]))
    names, radius = np.array(names), np.array(radius)              # [windings, heights, angles]
    angle = axis.angle(*points.T)
    cy, cx = axis.at(z)
    r = np.hypot(points[:, 1] - cy, points[:, 2] - cx)
    i = np.clip(((z - heights[0]) / 80).astype(int), 0, len(heights) - 2)
    t = (z - heights[i]) / 80
    k = np.clip(np.rint(angle * cells - 0.5).astype(int), 0, cells - 1)
    here = np.where(t < 1e-6, radius[:, i, k], radius[:, i, k] * (1 - t) + radius[:, i + 1, k] * t)      # [windings, points]
    out = np.full(len(points), np.nan)
    for j in range(len(names) - 1):
        with np.errstate(invalid="ignore"):
            inside = (here[j] <= r) & (r < here[j + 1]) & (names[j + 1] == names[j] + 1) & np.isnan(out)
        out[inside] = names[j] + angle[inside] + ((r - here[j]) / (here[j + 1] - here[j]))[inside]
    return out


def choose(path, axis: Axis, marks: dict[int, np.ndarray], first: int = 64, least: int = 3, every: int = 5) -> tuple[list[dict], list[int]]:
    """The places of the rule, and the numbers of all lines the rule chooses from."""
    numbers = sorted(marks)
    owner = np.concatenate([np.full(len(marks[n]), n) for n in numbers])
    turn = turn_numbers(path, axis, np.concatenate([marks[n][:, 1:] for n in numbers]))
    outer = {}
    for n in numbers:
        there = turn[owner == n]
        far = np.nan_to_num(there) >= first
        if far.any() and np.ptp(marks[n][far, 0]) >= least:
            outer[n] = line_place(n, marks[n][far], round(float(there[far].mean()), 1))
    return list(outer.values())[::every], list(outer)


def line_place(number: int, marks: np.ndarray, winding=None) -> dict:
    """A marked line, or the part of it given by `marks`, as a place: the middle mark is its centre."""
    return dict(name=f"line_{number}", line=int(number), winding=winding, counts=[float(marks[0, 0]), float(marks[-1, 0])],
                zyx=[round(float(v), 1) for v in marks[len(marks) // 2, 1:]])


def add_arguments(parser: argparse.ArgumentParser, places: bool = True) -> None:
    """The arguments that all pictures share."""
    parser.add_argument("before", help="unrolling: folder with one tifxyz folder per winding, or .npz")
    parser.add_argument("after", help="unrolling to compare with, same formats")
    parser.add_argument("--names", nargs=2, default=["before", "after"], help="what to write above the two pictures")
    parser.add_argument("--axis", default=UMBILICUS, help="umbilicus.json, address or file")
    parser.add_argument("--threads", type=int, default=6, help="chunks loaded at the same time; each needs up to 14 MB of memory")
    parser.add_argument("--laid-on-sheets", action="store_true", help="say in the picture that AFTER was itself laid on the surface prediction")
    parser.add_argument("--keep-mb", type=float, default=60, help="memory for chunks that may be needed again")
    if places:
        parser.add_argument("--places", help="JSON file from crossdate.pictures.places")
        parser.add_argument("--line", type=int, nargs="+", default=[], help="numbers of people's marked lines")
        parser.add_argument("--at", type=float, nargs=3, action="append", default=[], metavar=("Z", "Y", "X"), help="a place in voxels of the fit volume")
        parser.add_argument("--marks", default=MARKS, help="people's marked lines, address or file")
        parser.add_argument("--ct", default=CT, help="the scan, address or folder of an OME-Zarr")
        parser.add_argument("--ct-um", type=float, default=2.4, help="voxel size of the scan's level 0")
        parser.add_argument("--out", default="pictures", help="folder for the pictures")


def from_arguments(args) -> tuple[list[dict], dict[int, np.ndarray]]:
    marks = load_marks(args.marks)
    places = json.loads(Path(args.places).read_text("utf-8")) if args.places else []
    places = places["places"] if isinstance(places, dict) else places
    places += [line_place(n, marks[n]) for n in args.line]
    places += [dict(name="z{:.0f}_y{:.0f}_x{:.0f}".format(*p), zyx=p) for p in args.at]
    if not places:
        raise SystemExit("no place given: use --places, --line or --at")
    return places, marks


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("before")
    p.add_argument("--first", type=int, default=64, help="innermost winding that counts")
    p.add_argument("--least", type=int, default=3, help="sheets a line has to cross")
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--heights", type=float, nargs=2, metavar=("FROM", "TO"), help="keep only the chosen places between these z")
    p.add_argument("--marks", default=MARKS)
    p.add_argument("--axis", default=UMBILICUS)
    p.add_argument("--out", default="places.json")
    a = p.parse_args(argv)
    places, outer = choose(a.before, Axis.load(a.axis), load_marks(a.marks), a.first, a.least, a.every)
    rule = f"every {a.every}th of the {len(outer)} marked lines that go on for {a.least} or more sheets at winding {a.first} or further out, in the order of their numbers"
    if a.heights:
        places = [q for q in places if a.heights[0] <= q["zyx"][0] < a.heights[1]]
        rule += f"; of these the ones at z {a.heights[0]:g} to {a.heights[1]:g}"
        if not places:
            raise SystemExit(f"no place of the rule lies at z {a.heights[0]:g} to {a.heights[1]:g}")
    Path(a.out).write_text(json.dumps(dict(rule=rule, lines=outer, places=places), indent=1), "utf-8")
    print(f"{len(places)} places: {rule}")


if __name__ == "__main__":
    main()
