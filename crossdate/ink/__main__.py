"""python -m crossdate.ink UNROLLING [--against OTHER]

How much of the published 3D ink prediction does the surface of an unrolling catch? UNROLLING is a folder with one tifxyz folder per winding, or a
compact .npz (see crossdate/surface.py). Reads random cubes of the ink volume over the net (a few MB each); prints a table and, with --out, writes a
JSON file. Only sums leave this program, never a picture.

  caught           share of the ink between the middle to the inner and the middle to the outer neighbour that lies in a thin layer along the surface;
                   "strokes": every stroke counted once, at the depth where it is strongest
  chance           what a surface lying anywhere between its neighbours would catch: the mean over the surface itself and its copies moved by 1/4 and by
                   1/2 of the way to its neighbours
  caught / chance  clearly above 1: the surface runs along the written sheets; 1: it lies anywhere
  sheets' lead     the same measure for surfaces laid right on the team's predicted sheets shows what can be reached with this ink and this scan; the
                   column says how far the unrolling gets on the way from chance to there: 0% = lies anywhere, 100% = as good as the predicted sheets
  shared places    with --against: both once more, only where both have a surface and numbered like the first, and the difference of their caught / chance;
                   beside it the area of both, because a place left empty is not a place put right
  drawn ink        share of the area that shows ink in a rendering as the team makes it (maximum within 58 um on both sides)
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..surface import Surface
from .measure import KINDS, Profiles, Settings, Windings, along, bands, bundle, difference, pick_cubes, shared_places, sheet_crossings, table, tally
from .volume import SETS, Volume


def measure_cubes(unrollings, ink, cubes, s=Settings(), axis=None, sheets=None, threads=2):
    """Measure several unrollings (dict of name: Surface) in the same cubes, and the predicted sheets if their volume is given.
    Returns {name: [result of `tally` for every cube]}, the reference under "sheets", numbered by the windings of the first unrolling. The others keep
    their own numbers; under (first, name) and (name, first) stand both at the places they share, numbered like the first."""
    where = {name: Windings(u, axis) for name, u in unrollings.items()}
    axis = next(iter(where.values())).axis
    for w in where.values():
        w.axis = axis

    def one(corner):
        b = bundle(corner, axis, s)
        if b is None:
            return {}
        p, res, first = Profiles(along(ink, b), b, s), {}, None
        for name, w in where.items():
            c = w.crossings(b)
            res[name] = tally(p, c, s)
            if first is None:
                first, ref = name, c
            else:
                one, other = shared_places(ref, c, b)
                res[first, name], res[name, first] = tally(p, one, s), tally(p, other, s)
        if sheets is not None:
            res["sheets"] = tally(p, sheet_crossings(along(sheets, b), b, ref), s)
        return res

    with ThreadPoolExecutor(threads) as pool:
        got = [g for g in pool.map(one, cubes) if g]
    return {name: [g[name] for g in got] for name in (got[0] if got else {})}


def area(cubes, lo, hi):
    """cm2 judged in a band of windings."""
    return sum(x["cm2"] for q in cubes for w, x in q.items() if lo <= int(w) <= hi)


def main(argv=None):
    a = argparse.ArgumentParser(prog="python -m crossdate.ink", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("unrolling")
    a.add_argument("--against", help="a second unrolling, measured in the same cubes")
    a.add_argument("--sheets", default="sheets-recto", help="the predicted sheets to compare with: sheets-recto, sheets-m7 or none")
    a.add_argument("--ink", default="student-v12A", help="student-v12A, v3-78k-fullsup or the address of a zarr (v2, uint8) of 9.6 um with its level, such as folder.zarr/2")
    a.add_argument("--bands", default="10-45,46-63,64-129", help="bands of windings, one row each")
    a.add_argument("--cubes", type=int, default=60, help="cubes per band (2.5 mm wide)")
    a.add_argument("--layer", type=float, nargs=2, default=Settings.layer, metavar=("FROM", "TO"), help="um along the normal, negative = towards the axis")
    a.add_argument("--axis", help="JSON with control_points x, y, z (the team's umbilicus file); without it the middle of the innermost windings")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--threads", type=int, default=2, help="cubes at a time; each takes about 150 MB")
    a.add_argument("--out", help="JSON file for the results")
    o = a.parse_args(argv)
    edges = [tuple(int(v) for v in b.split("-")) for b in o.bands.split(",")]
    ink = Volume.published(o.ink) if o.ink in SETS else Volume(*o.ink.rstrip("/").rsplit("/", 1))
    s, axis = Settings(layer=tuple(o.layer)), None
    if o.axis:
        axis = np.array(sorted((p["z"], p["y"], p["x"]) for p in json.load(open(o.axis, encoding="utf-8"))["control_points"]), float)
    unrollings = {name: Surface.load(name) for name in [o.unrolling] + ([o.against] if o.against else [])}
    cubes = list(dict.fromkeys(c for e in edges for c in pick_cubes(unrollings[o.unrolling], o.cubes, e, o.seed, s)))
    got = measure_cubes(unrollings, ink, cubes, s, axis, None if o.sheets == "none" else Volume.published(o.sheets), o.threads)
    result = {"ink": ink.name, "layer_um": list(s.layer), "cubes": cubes}
    for name in [n for n in got if isinstance(n, str)]:
        result[name] = {"bands": [r for kind in KINDS for r in bands(got[name], edges, kind, None if name == "sheets" else got.get("sheets"))], "by_cube": got[name]}
        print(f"\n{name}\n{table(result[name]['bands'])}")
    if o.against:
        one, other = got[o.unrolling, o.against], got[o.against, o.unrolling]
        result["difference"] = [r for kind in KINDS for r in difference(one, other, edges, kind)]
        print("\nThe tables above use each unrolling's own winding numbers, so their rows can lie at different places: don't compare them.\n"
              "Compare these: only the places where both have a surface, numbered like the first.")
        result["shared"] = {}
        for name, cells in ((o.unrolling, one), (o.against, other)):
            result["shared"][name] = [r for kind in KINDS for r in bands(cells, edges, kind)]
            print(f"\n{name}, shared places\n{table(result['shared'][name])}")
        print("\ncaught / chance, second minus first, at the shared places")
        for r in result["difference"]:
            r["cm2"] = dict(zip(("first", "second", "shared"), (round(area(q, *r["windings"]), 1) for q in (got[o.unrolling], got[o.against], one))))
            print(f"{r['windings'][0]:3d}-{r['windings'][1]:<3d} {r['kind']:8s} {r['cubes']:5d} cubes  {r['more']:+.2f}  [{r['range'][0]:+.2f} to {r['range'][1]:+.2f}]   cm2 judged: first {r['cm2']['first']}, "
                  f"second {r['cm2']['second']}, both {r['cm2']['shared']}")
    if o.out:
        json.dump(result, open(o.out, "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
