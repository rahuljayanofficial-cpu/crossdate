"""Lay the released sheets through chosen crossings: one tifxyz folder for each winding, holes left open and marked in layer.tif.
    python -m crossdate.release.lay --crossings loose_14200.npz --tables DIR --fit checkpoint.ckpt --axis umbilicus.json --mesh DIR --out DIR

--crossings   ray, level, number, certainty (80 or more), from crossdate.release.choose
--tables      the table_*.npz of the count (ray, level, winding, turn, z)
--fit, --mesh the published fit and the published mesh (one tifxyz folder), --axis the umbilicus
Out: sheets.zip, summary.json, turns_calm.npz. The released sheets are this program run once for every stretch of height, then crossdate.release.merge."""
import argparse, csv, gc, json, os, pathlib, shutil, subprocess, sys, tempfile, time, zipfile

import numpy as np
import tifffile

T0 = time.time(); HERE = pathlib.Path(__file__).parent
say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)
OUTSIDE, CROSSINGS, BRIDGE, SECOND, HOLE, STEP, SCRAP = 0, 1, 2, 3, 10, 11, 12
LAYERS = {"0": "no papyrus here, or outside the heights that were counted", "1": "surface, laid through sure crossings within 48 voxels", "2": "kept free for BRIDGES: a hole that was crossed without a crossing. None in this file",
          "3": "kept free for SECOND: a number that is seconded but not sure, only from w100 outward. None in this file", "10": "hole: papyrus, but no sure crossing with this number within 48 voxels", "11": "hole: here the count goes over from one sheet to another", "12": "hole: a piece under 0.1 cm2 was left out"}

def numbers(crossings, folder, out):
    """ray, level, n of every row of the crossing tables: the chosen number, or -9999"""
    tabs = sorted(pathlib.Path(folder).rglob("table_*.npz"), key=lambda p: int(p.stem.split("_")[1])); c = {k: [] for k in ("ray", "level")}
    for p in tabs:
        with np.load(p) as g:
            for k in c: c[k].append(g[k])
    c = {k: np.concatenate(v) for k, v in c.items()}; key = c["ray"].astype(np.int64) * 1024 + c["level"]; key, i = np.unique(key, return_index=True)
    with np.load(crossings) as g: rk, num, cert = g["ray"].astype(np.int64) * 1024 + g["level"], g["number"].astype(np.int16), g["certainty"]
    j = np.searchsorted(key, rk); assert (key[np.minimum(j, len(key) - 1)] == rk).all() and len(np.unique(rk)) == len(rk) and cert.min() >= 80, "the crossings don't belong to these tables"
    n = np.full(len(key), -9999, np.int16); n[j] = num
    np.savez(out, ray=c["ray"][i], level=c["level"][i], n=n); say("rows", len(key), "with a sure number", int((n > -9999).sum())); return tabs

def pieces(there):
    """names of the joined pieces of a winding (cells with four points, joined over their edges), by cell; 0: no surface"""
    from scipy.ndimage import label
    return label(there[1:, 1:] & there[1:, :-1] & there[:-1, 1:] & there[:-1, :-1])

def ends(grid, names, whole):
    """The surface at both ends of a winding, row by row: its place and its piece at the first and at the last column that the winding has in that row (0: a hole there)"""
    import numpy as np
    rows, width = np.arange(whole.shape[0]), whole.shape[1]; p = np.zeros(whole.shape, np.int32)
    for a in (0, 1):
        for b in (0, 1): p[a:p.shape[0] - 1 + a, b:p.shape[1] - 1 + b] = np.maximum(p[a:p.shape[0] - 1 + a, b:p.shape[1] - 1 + b], names)
    out = []
    for col in (whole.argmax(1), width - 1 - whole[:, ::-1].argmax(1)): out += [np.where(np.isfinite(grid[:, rows, col]), grid[:, rows, col], -1e6), np.where(whole.any(1), p[rows, col], 0)]
    return out

def worker(a, k, ws):
    from ..export import load_fit, sources, __main__ as M; from ..export.turns import Turns, paper_end, without_islands, ON, SMALL, JUMP, UNSEEN, BEYOND; from ..export.tifxyz import Layout, quad_areas, write_winding
    from ..fit.calm import Calm
    DATA, OUT, axis = pathlib.Path(a.tmp), pathlib.Path(a.out), a.axis; CALM, TABLE = str(DATA / "calm.npz"), str(DATA / "turns.npz")
    fit = load_fit(a.fit, axis); T = Turns.load(TABLE, Calm.load(CALM, fit)); T.end = paper_end(a.end, axis); say(k, "table laid out"); base, layout, middle = a.mesh, Layout(), sources.read_axis(axis)
    place, rows, edge = sources.places(base), [], {}; lost = max(sources.winding_numbers(base))
    move = lambda grid, w, own: (*T.carry(grid, w, own), None)
    for w, (grid, what, _), under in M._carried(base, ws, move, T.last, fit=fit, axis=axis, step=layout.step, heights=None):
        what = what.copy(); good = (what == ON) & without_islands(what == ON, what > 0); what[(what == ON) & ~good] = SMALL
        worst = np.maximum(np.maximum(what[:-1, :-1], what[1:, :-1]), np.maximum(what[:-1, 1:], what[1:, 1:])); a = np.asarray(quad_areas(np.where(what > 0, grid if under is None else under, np.nan)), np.float64) * M.CM2; cm2 = np.bincount(worst.ravel(), a.ravel(), BEYOND + 1)
        bins = np.nan_to_num((grid[0][:-1, :-1] + grid[0][1:, 1:]) / 2); by = np.zeros((BEYOND + 1, 190)); ok = a > 0; np.add.at(by, (worst[ok], np.clip(bins[ok] // 100, 0, 189).astype(int)), a[ok])
        layer = np.select([what == ON, what == UNSEEN, what == JUMP, what == SMALL], [CROSSINGS, HOLE, STEP, SCRAP], OUTSIDE).astype(np.uint8); surface = np.where(what == ON, grid, np.nan).astype(np.float32); there = what == ON; row = dict(winding=w)
        names, many = pieces(there); area = quad_areas(surface) * M.CM2; size = np.bincount(names.ravel(), area.ravel(), many + 1); edge[f"size{w}"] = size
        for name, v in zip(("outer", "outer_piece", "inner", "inner_piece"), ends(surface, names, what > 0)): edge[f"{name}{w}"] = v          # column 0 is the outer end of the turn
        row.update(surface_cm2=round(float(area.sum()), 3), open_cm2=round(float(cm2[[SMALL, JUMP, UNSEEN]].sum()), 3), no_crossing_cm2=round(float(cm2[UNSEEN]), 3), count_steps_cm2=round(float(cm2[JUMP]), 3), scraps_cm2=round(float(cm2[SMALL]), 3), outside_papyrus_cm2=round(float(cm2[BEYOND]), 3),
                   pieces=int((size[1:] > 0).sum()), largest_piece_cm2=round(float(size[1:].max()), 3) if many else 0.0, points=int(there.sum()), by_height=np.round(by, 3).tolist())
        if under is not None: row["same_point_as_published_cm2"] = round(float((area * M._corners(there & (np.nan_to_num(surface - under, nan=1).__abs__().max(0) == 0))).sum()), 3)
        if there.any() and area.sum() > 0:
            part = tuple(slice(int(v[0]), int(v[-1]) + 1) for v in (np.flatnonzero((layer > 0).any(q)) for q in (1, 0))); cut = surface[(slice(None), *part)]; way = layout.way(cut, middle); d = OUT / "sheets" / f"w{w:03d}"
            extra = {k_: v for k_, v in row.items() if k_ != "by_height"} | {"layer.tif": LAYERS, "part_of_turn": [round(v / there.shape[1], 6) for v in (part[1].start, part[1].stop)]}
            if w in place: extra["published_grid"] = {q: [p + s.start, p + s.stop] for q, p, s in zip(("rows", "columns"), place[w], part)}
            write_winding(d, cut[(slice(None), *way)], layout=layout, name=f"crossdate w{w:03d}", source="crossdate, sure crossings only", extra={"crossdate": extra}); tifffile.imwrite(d / "layer.tif", layer[part][way], photometric="minisblack")
        rows.append(row); say(k, f"w{w:03d} surface {row['surface_cm2']:7.1f} cm2, open {row['open_cm2']:7.1f}, pieces {row['pieces']}, largest {row['largest_piece_cm2']:.1f}")
    np.savez(DATA / f"edge{k}.npz", **edge); (DATA / f"rows{k}.json").write_text(json.dumps(rows)); say(k, "done; points put beside a peak of the map", T.peaks)

def joined(rows, DATA, workers):
    """Areas of the joined pieces of all windings: a piece goes on in the next winding where both have a surface at the seam, in the same row, no more than two steps of the grid apart"""
    import numpy as np
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    E = {k: v for q in range(workers) for k, v in np.load(DATA / f"edge{q}.npz").items()}; ws = [r["winding"] for r in rows]; start = dict(zip(ws, np.cumsum([0] + [len(E[f"size{w}"]) for w in ws]))); size = np.concatenate([E[f"size{w}"] for w in ws]); pair = []
    for w in ws:
        if w + 1 not in start: continue
        a, b = E[f"outer_piece{w}"], E[f"inner_piece{w + 1}"]; m = min(len(a), len(b)); near = np.linalg.norm(E[f"outer{w}"][:, :m] - E[f"inner{w + 1}"][:, :m], axis=0) <= 40; k = near & (a[:m] > 0) & (b[:m] > 0); pair.append(np.unique(np.c_[start[w] + a[:m][k], start[w + 1] + b[:m][k]], axis=0))
    pair = np.concatenate(pair) if pair else np.zeros((0, 2), int); n = len(size); _, name = connected_components(coo_matrix((np.ones(len(pair)), pair.T), (n, n)), directed=False); total = np.bincount(name, size); whose = np.concatenate([np.full(len(E[f"size{w}"]), w) for w in ws]); top = np.argsort(-total)[:10]
    summary = lambda v: dict(pieces=int((v > 0).sum()), largest_cm2=round(float(v.max()), 1), **{f"over_{q}_cm2": [int((v > q).sum()), round(float(v[v > q].sum()), 1)] for q in (1, 10, 100)})
    return dict(within_one_winding=summary(np.concatenate([E[f"size{w}"][1:] for w in ws])), joined_over_the_seam=summary(total), ten_largest=[dict(cm2=round(float(total[t]), 1), windings=[int(whose[(name == t) & (size > 0)].min()), int(whose[(name == t) & (size > 0)].max())]) for t in top if total[t] > 0], seams_joined=len(pair))

README = """# Crossdate: the outer sheets of Scroll 1 (PHercParis4), windings {a} to {b}

{n} windings, {area:,.1f} cm2 with a number, {open:,.1f} cm2 left open. One tifxyz folder for each winding, in the form of the published generation 19.

- **What the surface is.** It goes only through sure crossings: places where a ray meets a sheet and the count of the sheet has a certainty of 80 or more. A point has such a crossing with its number within 48 voxels (0.46 mm) along the sheet. Between crossings it follows the shape of the published fit. Nothing is drawn across a hole.
- **Holes stay open and are marked.** x, y and z are -1 there. `layer.tif` says for every point of the grid what it is. VC3D shows it as a channel of the surface.

{layers}
- **Two layers may come later:** 2 (BRIDGES) and 3 (SECOND, only from w100 outward). They will lie on the same grids, and they can only fill points that are holes here. This set has none.
- **Coordinates:** voxels of 9.6 um in the volume 20260411134726 (level 2 of the 2.4 um scan), one point every 20 voxels. Row 0 is the top of the scroll, column 0 the outer end of the winding.
- **`windings.csv`:** the areas of every winding. **`pieces.json`:** how large the joined pieces are.
- **VC3D:** `File > Stores > Import from Folder...`, kind "tifxyz surfaces", this folder. The scale is 0.25 for the 2.4 um scan and 1 for a volume of 9.6 um.

## Licence

CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/. Made from: Vesuvius Challenge - CT Scans of Herculaneum Papyri (Angelotti et al.), CC BY-NC 4.0, and its unrolling `20260926044226-spiral-output-generation-19`. Changed by Crossdate: windings laid anew through recounted sheet crossings.
"""

def main(argv=None):
    p = argparse.ArgumentParser(prog="crossdate.release.lay", description="Lay sheets through chosen crossings.")
    for name in ("crossings", "tables", "fit", "axis", "mesh", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--end", default=str(HERE / "paper_end.npz"), help="radius of the last sheet: beyond it there is no papyrus")
    p.add_argument("--first", type=int, default=58); p.add_argument("--last", type=int, default=146)
    p.add_argument("--workers", type=int, default=4); p.add_argument("--tmp", help="folder for work files")
    p.add_argument("--part", nargs=2, help=argparse.SUPPRESS)
    argv = sys.argv[1:] if argv is None else list(argv); a = p.parse_args(argv)
    if a.part:
        return worker(a, int(a.part[0]), [int(w) for w in a.part[1].split(",")])
    FIRST, LAST = a.first, a.last
    DATA = pathlib.Path(a.tmp or tempfile.mkdtemp()); OUT = pathlib.Path(a.out); DATA.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True); CALM, TABLE = str(DATA / "calm.npz"), str(DATA / "turns.npz")
    tabs = numbers(a.crossings, a.tables, DATA / "numbers.npz")
    from ..export import lay
    lay.main([str(DATA / "numbers.npz"), TABLE, "--crossings", *map(str, tabs), "--fit", a.fit, "--axis", a.axis, "--calm", CALM]); say("table laid")
    with np.load(TABLE) as f: t = {k: f[k] for k in f.files}
    np.savez_compressed(OUT / "turns_calm.npz", **{**t, "place": np.round(t["place"] * 512) / 512, "seen": np.round(t["seen"] * 8) / 8}); first, n = int(t["first"]), t["place"].shape[0]; say("turns", first, "to", first + n - 1, "angles, heights", t["place"].shape[1:]); del t; gc.collect()
    ws = list(range(FIRST, min(LAST, first + n - 1) + 1)); cost = np.cumsum([min(w, 136) for w in ws]); groups = [[w for w, c in zip(ws, cost) if k * cost[-1] / a.workers < c <= (k + 1) * cost[-1] / a.workers] for k in range(a.workers)]; say("groups", [(g[0], g[-1]) for g in groups])
    bad = [p.wait() for p in [subprocess.Popen([sys.executable, "-u", "-m", "crossdate.release.lay", *argv, "--tmp", str(DATA), "--part", str(k), ",".join(map(str, g or [FIRST]))]) for k, g in enumerate(groups)]]; say("exit codes", bad)
    rows = sorted((r for k in range(a.workers) if (DATA / f"rows{k}.json").exists() for r in json.loads((DATA / f"rows{k}.json").read_text())), key=lambda r: r["winding"]); by = {r["winding"]: r.pop("by_height") for r in rows}; U = OUT / "sheets"; J = joined(rows, DATA, a.workers)
    from crossdate.surface import Surface
    wrong = [r["winding"] for r in rows if r["surface_cm2"] > 0 and abs(Surface.load(U, [r["winding"]]).area_cm2(r["winding"]) - r["surface_cm2"]) > max(1e-3 * r["surface_cm2"], 2e-3)]; say("read back, wrong:", wrong)
    for r in rows:                                                               # a point exactly where layer.tif says so
        d = U / f"w{r['winding']:03d}"
        if d.exists(): l = tifffile.imread(d / "layer.tif"); x = tifffile.imread(d / "x.tif"); assert l.shape == x.shape and ((l == CROSSINGS) == (x != -1)).all(), d
    total = lambda k, q=rows: round(sum(r.get(k) or 0 for r in q), 1); keys = [k for k in rows[0] if k.endswith("cm2") and k != "largest_piece_cm2"]
    s = dict(windings=sum(r["surface_cm2"] > 0 for r in rows), first=ws[0], last=ws[-1], exit_codes=bad, wrong=wrong, seconds=round(time.time() - T0), **{k: total(k) for k in keys}, bands={f"{a}-{b}": {k: total(k, [r for r in rows if a <= r["winding"] <= b]) for k in ("surface_cm2", "open_cm2")} for a, b in ((58, 63), (64, 79), (80, 99), (100, 129), (130, 146))}, pieces=J)
    (OUT / "summary.json").write_text(json.dumps({**s, "rows": rows, "by_height": {"voxels": 100, "what": ["no point", "on", "small", "jump", "unseen", "beyond"], "cm2": by}})); say(json.dumps(s)); (U / "pieces.json").write_text(json.dumps(J, indent=1))
    with open(U / "windings.csv", "w", newline="", encoding="utf-8") as h: c = csv.DictWriter(h, list(rows[0])); c.writeheader(); c.writerows(rows)
    (U / "README.md").write_text(README.format(a=ws[0], b=ws[-1], n=s["windings"], area=s["surface_cm2"], open=s["open_cm2"], layers="\n".join(f"  - {k}: {v}." for k, v in LAYERS.items()) + "\n"), encoding="utf-8")
    with zipfile.ZipFile(OUT / "sheets.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z: [z.write(p, p.relative_to(U).as_posix()) for p in sorted(U.rglob("*")) if p.is_file()]
    say("sheets.zip", (OUT / "sheets.zip").stat().st_size); shutil.rmtree(U); return int(bool(max(bad) or wrong))

if __name__ == "__main__":
    sys.exit(main())
