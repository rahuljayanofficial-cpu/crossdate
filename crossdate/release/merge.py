"""The released sheets out of the parts by height and layer.
    python -m crossdate.release.merge --parts DIR --out DIR
Two layers were laid by themselves: s = the mark, l = clean certainty 80 with the mark (<parts>/sheets_<s|l><from>/sheets.zip). A point is the mark's where the mark has one, else the loose layer's. marked.tif says for every point what it may be called:
 1 SURE       the mark: 100 up, all heights but 12,100-13,200
 2 LIKELY     the mark: 100 up in 12,100-13,200; 80-99 from 13,200 up
 3 LIKELY     certainty 80 alone: 100 up, all heights but the slab (15,000-16,100) and 12,100-13,200
 5 UNCERTAIN  the mark at 58-79 from 13,200 up: too few tests (3 pieces)
 6 UNCERTAIN  everything else with a number                                                         (4 is not used)
A cell is called by its worst corner. Where both layers have a point more than 6 voxels apart they contradict each other: loose points within 3 steps of such a place are left out."""
import argparse, io, json, sys, warnings, zipfile
from pathlib import Path
import numpy as np, tifffile
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
from ..export.tifxyz import write_winding, quad_areas
from . import check_tifxyz
from .choose import MARK_PARTS as S_, LOOSE_PARTS as L_

CM2 = (9.6e-4) ** 2
NAMES = {1: "SURE, the mark", 2: "LIKELY, the mark", 3: "LIKELY, certainty 80 alone", 5: "UNCERTAIN, too few tests", 6: "UNCERTAIN"}; BANDS = ((58, 80), (80, 100), (100, 130), (130, 147))


def main(argv=None):
    q = argparse.ArgumentParser(prog="crossdate.release.merge", description="Join the sheets that were laid by heights into one folder per winding, with marked.tif.")
    q.add_argument("--parts", required=True); q.add_argument("--out", required=True)
    a_ = q.parse_args(argv); out = Path(a_.out); assert not out.exists() or not any(out.iterdir()), "the out folder is not empty"
    merge([(kind, a, b, Path(a_.parts) / f"sheets_{kind}{a}" / "sheets.zip") for kind, C in (("s", S_), ("l", L_)) for a, b in zip(C, C[1:])], out)


def merge(parts, out):
    Z = []
    for kind, a, b, f in parts:
        z = zipfile.ZipFile(f); names = {}
        for n in z.namelist():
            q = n.split("/")
            if len(q) >= 2 and q[-2][:1] == "w" and q[-2][1:].isdigit(): names.setdefault(int(q[-2][1:]), {})[q[-1]] = n
        Z.append((kind, a, b, z, names))
    def read(z, n):
        img = lambda k: tifffile.imread(io.BytesIO(z.read(n[k]))); g = np.stack([img(c + ".tif") for c in "zyx"]).astype(np.float32); return np.where(g > 0, g, np.nan).astype(np.float32), img("layer.tif"), json.loads(z.read(n["meta.json"]))["crossdate"]
    def shift(ref, g):
        """rows to move g so that its points fall on the same grid points of ref (both have the whole turn's columns): the offset on which the points that lie on each other agree.
        (A row offset is tried whatever the rows' heights: the outermost rows are tilted.)"""
        P, Q = (v.reshape(3, -1).T for v in (ref, g)); a, b = (np.flatnonzero(np.isfinite(v[:, 0])) for v in (P, Q))
        if not len(a) or not len(b): return None
        d, i = cKDTree(P[a]).query(Q[b], distance_upper_bound=.5); k = np.isfinite(d)
        if k.sum() < 100: return None
        r, c = np.divmod(a[i[k]], ref.shape[2]); r_, c_ = np.divmod(b[k], g.shape[2]); o, n = np.unique(np.stack([r - r_, c - c_], 1), axis=0, return_counts=True); j = n.argmax()
        return (float(np.median(d[k])), int(o[j, 0]), int(n[j])) if n[j] >= .95 * k.sum() and o[j, 1] == 0 else None
    by = np.zeros((147, 7, 190)); papyrus = np.zeros((147, 190)); report = dict(aligned={}, contradictions={}, windings={}); out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", RuntimeWarning)
    for w in range(58, 147):
        got = [(kind, a, b, *read(z, n[w])) for kind, a, b, z, n in Z if w in n]
        if not got: continue
        placed, wide = [], None
        if all("published_grid" in m for *_, m in got): r0 = min(m["published_grid"]["rows"][0] for *_, m in got); c0 = min(m["published_grid"]["columns"][0] for *_, m in got); placed = [(k, a, b, g, l, m["published_grid"]["rows"][0] - r0, m["published_grid"]["columns"][0] - c0) for k, a, b, g, l, m in got]
        else:                                                                                              # outside the published mesh: the columns from part_of_turn, the rows by the points themselves
            wide = [round(l.shape[1] / (m["part_of_turn"][1] - m["part_of_turn"][0])) for *_, l, m in got]; assert max(wide) - min(wide) <= 1, (w, wide); full = max(wide); todo = [(k, a, b, g, l, round(m["part_of_turn"][0] * full)) for k, a, b, g, l, m in got]; todo.sort(key=lambda q: (q[0] != "l", q[1])); R = np.full((3, 1600, full + 2), np.nan, np.float32); said = []
            while todo:
                hit = None
                for i, (k, a, b, g, l, c) in enumerate(todo):
                    if not placed: hit = (i, 0.0, 700, 0); break
                    G = np.full((3, l.shape[0], full + 2), np.nan, np.float32); G[:, :, c:c + l.shape[1]] = g; s = shift(R, G)
                    if s and s[0] < 3 and (hit is None or s[0] < hit[1]): hit = (i, *s)
                if hit is None: said.append("NOT PLACED " + ", ".join(f"{q[0]}{q[1]}" for q in todo)); break
                i, off, s, n = hit; k, a, b, g, l, c = todo.pop(i); placed.append((k, a, b, g, l, s, c)); q = R[:, s:s + l.shape[0], c:c + l.shape[1]]; R[:, s:s + l.shape[0], c:c + l.shape[1]] = np.where(np.isfinite(q), q, g); said.append([k + str(a), round(off, 2), s, n])
            report["aligned"][w] = said; r0 = min(q[5] for q in placed); placed = [(k, a, b, g, l, r - r0, c) for k, a, b, g, l, r, c in placed]
        size = (max(r + l.shape[0] for *_, l, r, c in placed), max(c + l.shape[1] for *_, l, r, c in placed)); G = {k: np.full((3, *size), np.nan, np.float32) for k in "sl"}; hole = {k: np.zeros(size, np.uint8) for k in "sl"}; rowz = np.full(size, np.nan)
        for k, a, b, g, l, r, c in placed:                                                                # a row belongs to the part in whose heights it lies; the row's height from its points
            q = np.nanmedian(g[0], 1); i = np.arange(len(q)); ok = np.isfinite(q)
            if not ok.any(): continue
            if ok.sum() > 1: p = np.polyfit(i[ok], q[ok], 1); lin = np.polyval(p, i)
            else: lin = np.full(len(q), q[ok][0])
            zz = np.where(np.isfinite(g[0]), g[0], np.where(ok, q, lin)[:, None]); own = (zz >= a) & (zz < b); t = (slice(r, r + l.shape[0]), slice(c, c + l.shape[1])); G[k][(slice(None), *t)] = np.where(own & np.isfinite(g[0]), g, G[k][(slice(None), *t)]); hole[k][t] = np.where(own & (hole[k][t] == 0), l, hole[k][t]); rowz[t] = np.where(np.isfinite(rowz[t]), rowz[t], zz)
        s, l = np.isfinite(G["s"][0]), np.isfinite(G["l"][0]); d = np.linalg.norm(G["s"] - G["l"], axis=0); apart = s & l & (d > 6); drop = l & ~s & binary_dilation(apart, np.ones((3, 3)), iterations=3); l &= ~drop; g = np.where(s, G["s"], np.where(l, G["l"], np.nan)).astype(np.float32); z = np.where(np.isfinite(g[0]), g[0], rowz); report["contradictions"][w] = [int(apart.sum()), int((s & l).sum()), int(drop.sum())]
        slab, twelve = (z >= 15000) & (z < 16100), (z >= 12100) & (z < 13200); v = np.full(size, 6, np.uint8)
        if w >= 100: v[s] = np.where(twelve, 2, 1)[s]; v[~s] = np.where(slab | twelve, 6, 3)[~s]
        else: v[s] = np.where(z >= 13200, 2 if w >= 80 else 5, 6)[s]
        on = np.isfinite(g[0]); v[~on] = 0; layer = np.where(on, 1, np.where(hole["l"] == 1, 10, np.where(hole["l"] > 0, hole["l"], np.where(hole["s"] == 1, 10, hole["s"])))).astype(np.uint8)
        cells = on[1:, 1:] & on[1:, :-1] & on[:-1, 1:] & on[:-1, :-1]
        if not cells.any(): continue
        worst = np.maximum(np.maximum(v[1:, 1:], v[1:, :-1]), np.maximum(v[:-1, 1:], v[:-1, :-1])); area = quad_areas(g) * CM2; zc = np.nan_to_num((g[0][:-1, :-1] + g[0][1:, 1:]) / 2); np.add.at(by, (w, worst[cells], np.clip(zc[cells] // 100, 0, 189).astype(int)), area[cells]); total = {int(c): round(float(area[cells & (worst == c)].sum()), 3) for c in np.unique(worst[cells])}
        legend = {"0": "no point", **{str(c): n for c, n in NAMES.items() if c != 4}}; d_ = out / f"w{w:03d}"; write_winding(d_, g, name=f"crossdate w{w:03d}", source="crossdate, clean counts: the mark, and certainty 80 where marked.tif says so", extra={"crossdate": dict(winding=w, surface_cm2=round(float(area.sum()), 3), cm2_by_marked=total, **{"marked.tif": legend, "layer.tif": {"0": "no papyrus here, or outside the heights that were counted", "1": "surface", "10": "hole: papyrus, but no crossing with this number within 48 voxels", "11": "hole: here the count goes over from one sheet to another", "12": "hole: a piece under 0.1 cm2 was left out"}})})
        tifffile.imwrite(d_ / "layer.tif", layer, photometric="minisblack"); tifffile.imwrite(d_ / "marked.tif", v, photometric="minisblack"); report["windings"][w] = total
    mended = [check_tifxyz.fix(d, write=True, rescale=True) for d in sorted(out.glob("w*"))]; print("scale: mended folders", sum(bool(f) for f, _ in mended), "of", len(mended))
    E_ = (7300, 9900, 12100, 13200, 15000, 16100, 17700); table = {n: {f"{a}-{b - 1}": {f"{lo}-{hi}": round(float(by[a:b, c, lo // 100:hi // 100].sum()), 1) for lo, hi in zip(E_, E_[1:])} for a, b in BANDS} for c, n in NAMES.items() if c != 4}
    con = np.array(list(report["contradictions"].values())); print("windings", len(report["windings"]), "points of both layers more than 6 voxels apart %", round(100 * con[:, 0].sum() / max(con[:, 1].sum(), 1), 2), "loose points left out", int(con[:, 2].sum())); print("placed by their points:", json.dumps(report["aligned"]))
    for n, t in table.items(): print(f"{n:36s}", {k: round(sum(v.values()), 1) for k, v in t.items()}, "together", round(sum(sum(v.values()) for v in t.values()), 1))
    (out / "cm2.json").write_text(json.dumps(dict(table=table, by_winding_marked_100=np.round(by, 3).tolist(), **report)))


if __name__ == "__main__":
    main()
