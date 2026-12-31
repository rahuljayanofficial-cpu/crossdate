"""Write an unrolling as one tifxyz folder per winding, ready for VC3D and for the spiral fit.

    python -m crossdate.export new.npz out --windings 64-129
    python -m crossdate.export new.npz out --windings 64-129 --base old.npz --open 71,88-90
    python -m crossdate.export turns.npz out --windings 64-129 --axis umbilicus.json --base MESH --base-fit checkpoint_autosave.ckpt
    python -m crossdate.export corrected.ckpt out --windings 64-129 --axis umbilicus.json --base MESH --base-fit checkpoint_autosave.ckpt
    python -m crossdate.export MESH out --axis umbilicus.json          # MESH: spiral-output-generation-19/mesh/intermediate/tifxyz_normalized

SOURCE: a compact .npz, a folder with one tifxyz folder per winding, one mesh with all windings (the published generation 19), or a
fit (the team's checkpoint, or its numbers as .npz). With --base, windings named by --open, places marked open in SOURCE (`open`,
bool [windings, rows, columns] in the .npz) and places without a point keep the points of BASE; both must lie on the same grid.
With --base-fit, SOURCE is a corrected fit, and BASE, the mesh of the fit it started from, is carried over to it: the same grid with
the same even spacing, every point moved only where the fit has moved. SOURCE may then also be a recount, a table of turns
(crossdate.export.turns; crossdate.export.lay makes one from numbered crossings): points go onto the recounted sheets, and places where
nobody has seen the sheet become holes. OUT gets w064, w065, ..., windings.csv (for every winding its area and whose points it carries)
and a README.md with the licence. With --one-mesh FOLDER, FOLDER gets BASE again as one mesh
on the published grid, with the new windings in their places.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from .. import __version__
from . import sources
from .carry import carry
from .turns import BEYOND, JUMP, ON, SMALL, UNSEEN, Turns, laid_calm, paper_end, without_islands
from .onemesh import OneMesh
from .tifxyz import FITTED, Layout, distance, merge, quad_areas, spacing, touching, write_winding

COLUMNS = ["winding", "rows", "columns", "points", "area_cm2", "share_new", "share_base", "new_cm2", "base_cm2", "largest_shift_um",
           "share_on_next_inward", "base_share_on_next_inward", "uncut_cm2", "share_seen"]
REST = {BEYOND: "beyond_cm2", UNSEEN: "unseen_cm2", JUMP: "jump_cm2", SMALL: "small_cm2"}      # what a recount leaves out, and why
COLUMNS += REST.values()
SURE = ("0: nothing known. Otherwise 53 to 100: how likely this place carries the number that the rest of its piece of papyrus carries. The figure holds for the "
        "papyrus within 1 to 3 cm of a point. It can't see a whole turn that is missing or doubled all the way round.")
CM2 = FITTED["voxel_size_um"] ** 2 * 1e-8                                       # of a square voxel

README = """# {title}

{count} windings of PHercParis4 (Scroll 1), w{first:03d} to w{last:03d}, {area:,.0f} cm2: one tifxyz folder for each winding.

- **Coordinates:** voxels of 9.6 um in the volume 20260411134726 (level 2 of the 2.4 um scan; 18946 x 8174 x 8174 in z, y, x), one point every {step:g} voxels.
- **How a grid runs:** row 0 is the top of the scroll, column 0 the outer end of the winding, as in the published generation 19. Points without a surface are -1 in x, y and z.
- **`windings.csv`:** the area of every winding{whose} `share_on_next_inward` is the share that lies within 30 um of the next winding inward.

{one}{sure}## Open it

- **VC3D:** `File > Stores > Import from Folder...`, kind "tifxyz surfaces", this folder. The scale is 0.25 for the 2.4 um scan 20260411134726 (stored units for one voxel of the open volume), and 1 for a volume of 9.6 um. The surfaces are called `{tag} w{first:03d}` to `{tag} w{last:03d}`.
- **Spiral fit:** put this folder into the fit's object store, with the volume name that the store's other objects carry:

      vc_object_ingest --db dataset.vcobj --author "$USER" --volume-uuid VOLUME --scale-factor 1 --tag {tag} --surface THIS_FOLDER

- **Python:** `crossdate.surface.Surface.load("THIS_FOLDER")`, or `load_tifxyz("w{first:03d}")` of villa's `spiral-fitting/tifxyz.py`.

## Licence

CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/. Made from: Vesuvius Challenge - CT Scans of Herculaneum Papyri (Angelotti et al.), CC BY-NC 4.0, and its unrolling `20260926044226-spiral-output-generation-19`. Changed by Crossdate {version}: {changed}
"""


def numbers(text: str) -> list[int]:
    """'64-66,70' -> [64, 65, 66, 70]"""
    out: set[int] = set()
    for part in filter(None, text.replace(" ", "").split(",")):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


def open_places(source) -> dict[int, np.ndarray]:
    """The `open` array of a compact .npz, by winding"""
    if isinstance(source, Turns) or Path(source).suffix != ".npz":
        return {}
    with np.load(source) as f:
        return dict(zip(f["winding"].tolist(), f["open"].astype(bool))) if "open" in f.files else {}


def export(source, out, windings=None, *, base=None, base_fit=None, open_windings=(), axis=None, layout: Layout = Layout(), heights=None,
           one_mesh=None, crop=False, places=None, end=None, calm=None, title="Crossdate: recounted windings", origin="crossdate", log=print) -> list[dict]:
    """Write `source` winding by winding into the new folder `out`; returns the rows of windings.csv. `base` may also be a stream of
    (winding, grid); `places` then says at which row and column of the published grid every winding begins. `calm`: the fit's map without its
    peaks, if crossdate.export.lay has kept it (a table that was laid in it needs it, and it takes some minutes to make)."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    whole = OneMesh(base, one_mesh) if one_mesh else None
    marked, rows, start, inner = open_places(source), [], time.time(), (None, None, None)
    keys = {"axis": axis, "step": layout.step, "heights": heights}
    middle, table = None if axis is None else sources.read_axis(axis), None
    places = places or sources.places(source if base is None else base)
    if base_fit is not None:
        was = sources.load_fit(base_fit, axis, heights)
        table = source if isinstance(source, Turns) else Turns.load(source, _map(source, was, calm)) if sources.is_table(source) else None
        if end is not None:
            table.end = paper_end(end, axis)
        if table is not None and heights is not None:
            table.low, table.high = max(table.low, heights[0]), min(table.high, heights[1])
        if table is None:
            now = sources.load_fit(source, axis, heights, base=was)
            triples = _carried(base, windings, lambda g, w, own: carry(g, w, was, now, heights, own),
                               None if windings is None else getattr(now, "turns", 0) - 1, fit=was, **keys)
        else:
            def move(grid, winding, own):
                sure = None if table.sure is None else np.zeros(grid.shape[1:], np.uint8)
                return *table.carry(grid, winding, own, sure=sure), sure
            triples = _carried(base, windings, move, table.last, fit=was, **keys)
    else:                                                                       # like: the seams and turns of the base, so that both share a grid
        grids = sources.iter_windings(source, windings, like=base, **keys)
        if heights is not None and not sources.is_fit(source):                  # a fit is laid out between them already
            grids = ((w, np.where((g[0] >= heights[0]) & (g[0] < heights[1]), g, np.nan)) for w, g in grids)
        triples = _paired(grids,
                          None if base is None else sources.iter_windings(base, windings, **keys))
    for w, grid, under in triples:
        if grid is None:                                                        # SOURCE lacks this winding: all of it is open
            grid = np.full_like(under, np.nan)
        before, parts, sure = under, None, None
        if isinstance(grid, tuple):                                             # a recount says what every point is
            grid, what, sure = grid
            if under is not None:
                before = np.where(what > 0, under, np.nan)                      # only between the heights of the table
            what[(what > 0) if w in set(open_windings) else (what == ON) & without_islands(what == ON, what > 0)] = ON + 10
            what[what == ON] = SMALL
            what[what == ON + 10] = ON
            grid = np.where(what == ON, grid, np.nan)
            if under is not None:
                parts, under = _parts(before, what), np.where(what == ON, before, np.nan)
        largest, from_base = float("nan"), np.zeros(grid.shape[1:], bool)
        if under is not None:
            shift = distance(grid, under)
            is_open = np.ones(grid.shape[1:], bool) if w in set(open_windings) else marked.get(w)
            grid, from_base = merge(grid, under, is_open)
            from_base |= np.isfinite(grid).all(0) & (shift == 0)                # the same point bit for bit is the base's
            kept = np.isfinite(grid).all(0) & ~from_base & np.isfinite(shift)
            largest = float(shift[kept].max()) if kept.any() else 0.0
            if sure is not None and is_open is not None:                        # the base's points: a recount says nothing about them
                sure[is_open] = 0
        elif w in set(open_windings) or w in marked:
            raise ValueError(f"w{w:03d} has open places: say with --base whose points they keep")
        if sure is not None:
            sure[~np.isfinite(grid).all(0)] = 0
        if whole and before is not None:
            whole.put(w, grid, before, sure)
        elif whole:
            log(f"w{w:03d}: the one mesh has no place for this number")
        area = quad_areas(grid) * CM2
        total = float(area.sum())
        if not total:
            log(f"w{w:03d}: no surface here")
            continue
        row = dict(winding=w, rows=grid.shape[1], columns=grid.shape[2], points=int(np.isfinite(grid).all(0).sum()), area_cm2=round(total, 3))
        if under is not None:
            kept_cm2 = float((area * _corners(from_base)).sum())
            row.update(share_new=round(1 - kept_cm2 / total, 4), share_base=round(kept_cm2 / total, 4), new_cm2=round(total - kept_cm2, 3),
                       base_cm2=round(kept_cm2, 3), largest_shift_um=round(largest * FITTED["voxel_size_um"], 1))
        elif base is not None:                                                  # a number that the base doesn't have
            row.update(share_new=1.0, share_base=0.0, new_cm2=round(total, 3), base_cm2=0.0)
        if parts is not None:
            row.update(uncut_cm2=round(float(parts.sum()), 3), share_seen=round(float(parts[ON] / parts.sum()), 4),
                       **{name: round(float(parts[k]), 3) for k, name in REST.items()})
        if inner[0] == w - 1:
            on, was_on = (None if g is None else round(touching(g, i), 4) for g, i in ((grid, inner[1]), (under, inner[2])))
            row["share_on_next_inward"], row["base_share_on_next_inward"] = on, was_on
            if was_on is not None and on > was_on + 0.01:
                log(f"w{w:03d}: {on:.1%} of it lies on the sheet of w{w - 1:03d}, in the base {was_on:.1%}")
        inner = (w, grid, under)
        ours = {k: row[k] for k in COLUMNS if k in row and k not in ("rows", "columns", "points")}
        there, part = np.isfinite(grid).all(0), (slice(None), slice(None))
        if crop:                                                                # empty rows and columns at the edges
            part = tuple(slice(int(v[0]), int(v[-1]) + 1) for v in (np.flatnonzero(there.any(k)) for k in (1, 0)))
            ours["part_of_turn"] = [round(v / there.shape[1], 6) for v in (part[1].start, part[1].stop)]      # where a scrap lies in its turn: the judge asks for it
        if w in places:
            ours["published_grid"] = {n: [p + s.indices(size)[0], p + s.indices(size)[1]] for n, p, s, size in zip(("rows", "columns"), places[w], part, there.shape)}
        if sure is not None:
            ours["sure.tif"] = SURE
        cut = grid[(slice(None), *part)]
        way = layout.way(cut, middle)
        write_winding(out / f"w{w:03d}", cut[(slice(None), *way)], layout=layout, name=f"{origin} w{w:03d}", source=f"{origin} {__version__}",
                      extra={"crossdate": ours}, images=None if sure is None else {"sure": sure[part][way]})
        apart = spacing(grid)
        if any(abs(v / layout.step - 1) > 0.25 for v in apart if np.isfinite(v)):
            log(f"w{w:03d}: points lie {apart[0]:.1f} (rows) and {apart[1]:.1f} voxels (columns) apart, --step says {layout.step:g}; "
                "--base-fit keeps the even spacing of a published mesh")
        rows.append(row)
        log(f"w{w:03d}  {grid.shape[1]} x {grid.shape[2]}  {total:8.1f} cm2" + (f"  new {row['share_new']:6.1%}" if under is not None else "")
            + f"  {time.time() - start:6.0f} s")
    if not rows:
        raise ValueError("none of these windings has a surface in SOURCE")
    if table is not None and table.peaks:
        log(f"{table.peaks} points lie beside a peak of the fit's map, not on it")
    if whole:
        done = [r["winding"] for r in rows]
        whole.close(f"{origin} all windings", f"{origin} {__version__}", {"crossdate": {"windings": done, "new_cm2": round(sum(r["new_cm2"] for r in rows), 1)}})
    with open(out / "windings.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, COLUMNS)
        table.writeheader()
        table.writerows(rows)
    _readme(out, rows, layout, title, origin, base is not None, one_mesh, any((out / f"w{r['winding']:03d}" / "sure.tif").exists() for r in rows))
    return rows


def _carried(base, windings, move, last, **keys):
    """(winding, the base's grid moved to its new place, the base's grid) for all `windings` of the base. Numbers beyond its last one,
    up to `last`, take the grid of that one, because `move` knows where they lie; the base has no points for them (None)."""
    there, own, grid = sources.winding_numbers(base), None, None
    if windings is not None and there:
        lost = [w for w in windings if w not in there and not there[-1] < w <= (last or 0)]
        if lost:
            raise ValueError(f"asked for w{lost[0]:03d} to w{lost[-1]:03d}, but there are only w{there[0]:03d} to w{max(there[-1], last or 0):03d}")
    asked = None if windings is None else set(windings)
    for own, grid in sources.iter_windings(base, asked if not asked or not there or max(asked) <= there[-1] else asked | {there[-1]}, **keys):
        if asked is None or own in asked:
            yield own, move(grid, own, own), grid
    if own is not None and last:
        for w in range(own + 1, last + 1):
            if asked is None or w in asked:
                yield w, move(grid, w, own), None


def _map(table, fit, kept):
    """The map in which a table of turns was laid: the fit's own, or the one without its peaks"""
    with np.load(table) as f:
        if not laid_calm(f) or getattr(fit, "without_peaks", False):
            return fit
    from ..fit.calm import Calm, calm
    return calm(fit) if kept is None else Calm.load(kept, fit)


def _parts(grid: np.ndarray, what: np.ndarray) -> np.ndarray:
    """cm2 of the cells of a grid by what the worst of their corners is"""
    worst = np.maximum(np.maximum(what[:-1, :-1], what[1:, :-1]), np.maximum(what[:-1, 1:], what[1:, 1:]))
    return np.bincount(worst.ravel(), np.asarray(quad_areas(grid), np.float64).ravel(), BEYOND + 1) * CM2


def _corners(mark: np.ndarray) -> np.ndarray:
    """For every cell the share of its four corners that are marked"""
    m = mark.astype(np.float64)
    return (m[:-1, :-1] + m[1:, :-1] + m[:-1, 1:] + m[1:, 1:]) / 4


def _paired(new, old):
    """(winding, new grid or None, base grid or None) from two ascending streams"""
    if old is None:
        yield from ((w, g, None) for w, g in new)
        return
    a, b = next(new, None), next(old, None)
    while a or b:
        if b is None or (a and a[0] < b[0]):
            raise ValueError(f"the base has no winding {a[0]}")
        if a is None or b[0] < a[0]:
            yield b[0], None, b[1]
        else:
            yield a[0], a[1], b[1]
            a = next(new, None)
        b = next(old, None)


def _readme(out, rows, layout, title, origin, has_base, one_mesh, sure):
    ids = [r["winding"] for r in rows]
    total, new = sum(r["area_cm2"] for r in rows), sum(r.get("new_cm2", 0) for r in rows)
    whose = (f", the share that lies on the recounted sheets (`share_new`, {new:,.0f} cm2 in all) and the share that keeps generation 19's points "
             f"(`share_base`, {total - new:,.0f} cm2).") if has_base else "."
    changed = "windings moved onto the recounted papyrus sheets." if has_base else "written as one folder for each winding."
    if any("uncut_cm2" in r for r in rows):                                                  # a recount
        whose += (" Every winding covers the sheets that were seen in the scan with its number; everything else is a hole. `area_cm2` is the area on "
                  "these sheets, `uncut_cm2` the area of the winding in generation 19 between the same heights, `share_seen` the share of it that was seen. "
                  "The rest is `beyond_cm2`, outside the last sheet of the scroll, `unseen_cm2`, where no crossing nearby has this number, `jump_cm2`, where the "
                  "count goes over from one sheet to the next, and `small_cm2`, pieces under 0.1 cm2. Numbers above w135 are windings that generation 19 "
                  "counted together with their neighbours.")
        changed = "windings moved onto the recounted papyrus sheets, with holes where no sheet was seen."
    one = (f"- **`{Path(one_mesh).name}`** holds the same surface as one mesh of the whole scroll, in the form and on the grid of the published generation 19: "
           "`windings.tif`, `winding_bounds` and the pixels of the published renders fit both.\n") if one_mesh else ""
    sure = f"- **`sure.tif`**, one value of 8 bits for every point, a channel of the surface in VC3D. {SURE}\n\n" if sure else ""
    (out / "README.md").write_text(README.format(title=title, one=one if sure else one and one + "\n", sure=sure, count=len(ids), first=ids[0], last=ids[-1], area=total,
                                                 step=layout.step, whose=whose, tag=origin, version=__version__, changed=changed), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m crossdate.export", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source")
    p.add_argument("out")
    p.add_argument("--windings", type=numbers, help="for example 64-129 or 64,70-75 (default: all)")
    p.add_argument("--base", help="unrolling on the same grid whose points fill the open places")
    p.add_argument("--base-fit", help="the fit that BASE was made with; SOURCE is then a corrected fit that BASE is carried over to")
    p.add_argument("--one-mesh", metavar="FOLDER", help="also write BASE as one mesh with the new windings in it (650 MB for the whole scroll)")
    p.add_argument("--crop", action="store_true", help="leave out empty rows and columns at the edges (for a part of the scroll)")
    p.add_argument("--open", type=numbers, default=[], dest="open_windings", help="windings that keep the points of BASE as a whole")
    p.add_argument("--end", metavar="FILE", help="for a recount: where the papyrus ends, a .csv (angle_from, place, and z_from if it changes with the height) or "
                   "an .npz (z, angle, radius, radius_error); beyond it are holes")
    p.add_argument("--calm", metavar="FILE", help="for a table of crossdate.export.lay: the map without peaks that it has kept (default: made anew)")
    p.add_argument("--axis", help="villa's umbilicus.json; needed for a fit, and for the exact seam between the windings of one mesh")
    p.add_argument("--heights", type=lambda t: tuple(float(v) for v in t.split("-")), help="only between these voxels in z, for example 15000-16100; with BASE, its points stay outside of them")
    p.add_argument("--step", type=float, default=Layout.step, help="voxels between two grid points (default 20)")
    p.add_argument("--top", choices=("high", "low"), default="high", help="is the scroll's top at the highest or the lowest z? (PHercParis4: high)")
    p.add_argument("--outward", choices=("CW", "ACW"), default="CW", help="villa's spiral_outward_sense (PHercParis4: CW)")
    p.add_argument("--title", default="Crossdate: recounted windings")
    p.add_argument("--name", default="crossdate", dest="origin", help="goes into the names of the surfaces")
    a = vars(p.parse_args(argv))
    if a["base_fit"] and not a["base"]:
        p.error("--base-fit needs --base")
    if a["end"] and not (a["axis"] and a["base_fit"] and sources.is_table(a["source"])):
        p.error("--end needs a table of turns as SOURCE, --base-fit and --axis")
    if a["one_mesh"] and not (a["base"] and (Path(a["base"]) / "x.tif").exists()):
        p.error("--one-mesh needs --base, one mesh with all windings")
    layout = Layout(a.pop("step"), a.pop("top") == "low", a.pop("outward"))
    rows = export(a.pop("source"), a.pop("out"), a.pop("windings"), layout=layout, **a)
    print(f"{len(rows)} windings, {sum(r['area_cm2'] for r in rows):,.1f} cm2" +
          (f", of it new {sum(r['new_cm2'] for r in rows):,.1f} cm2" if a["base"] else ""))


if __name__ == "__main__":
    main()
