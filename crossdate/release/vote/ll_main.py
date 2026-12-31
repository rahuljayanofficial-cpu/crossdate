"""Crossings, v3's cubes and the graph of a stretch of heights."""
import glob, json, os, subprocess, sys, time, zipfile; from functools import lru_cache; import numpy as np
IN, OUT, TMP = os.environ.get("IN", "/kaggle/input"), os.environ.get("OUT", "/kaggle/working/"), os.environ.get("TMPD", "/tmp/world/"); REGION = os.environ.get("REGION", "15000 16100"); POOL = int(os.environ.get("POOL", 4)); SCALE = float(os.environ.get("SCALE", 1)); MIN = int(os.environ.get("MIN_CUBE", 50)); DR, NONE, EDGE, LOW = 14.95, -9999, 176, 8; T0 = time.time(); say = lambda *a: print(f"[{time.time() - T0:6.0f} s]", *a, flush=True); find = lambda n: sorted(glob.glob(f"{IN}/**/{n}", recursive=True))
MODES = dict(A="held_lr.2_x2_s4_h", F="held_lr.2_x2_s4_h_f", M="held_0.3_x2"); LINK = dict(A=4., F=1., M=1.); KM = [x * SCALE for x in (312.5, 625., 1041.7, 1562.5)]


def load(f):
    with np.load(f) as g: return {k: g[k] for k in g.files}


def places(T):
    ""
    p = np.full((len(T["ray"]), 3), np.nan, np.float32)
    for f in find("rays_m7*.npz"):
        with np.load(f) as z:
            o = z["official_ray"]; m = np.flatnonzero(np.isin(T["official"], o) & np.isnan(p[:, 0]))
            if not len(m): continue
            r = {k: z[k] for k in ("crossing_offsets", "crossing_t", "crossing_level", "ray_origin_zyx", "ray_step_zyx")}
        top = int(max(o.max(), T["official"].max())) + 1; c = np.bincount(o, minlength=top); alone = np.full(top, -1, np.int64); k = c[o] == 1; alone[o[k]] = np.flatnonzero(k); x = alone[T["official"][m]]; v, c = np.unique((T["ray"][m] - x)[x >= 0], return_counts=True); first = int(v[c.argmax()]); g = T["ray"][m] - first; ok = (g >= 0) & (g < len(o)); m, g = m[ok], g[ok]; ok = o[g] == T["official"][m]; say(os.path.basename(f), "crossings", len(m), "fit", round(float(ok.mean()), 5)); m, g = m[ok], g[ok]
        off = r["crossing_offsets"]; c_ = off[g] + T["level"][m] - r["crossing_level"][off[g]]; assert (c_ < off[g + 1]).all(); p[m] = r["ray_origin_zyx"][g] + r["crossing_t"][c_, None] * r["ray_step_zyx"][g]
    return p


@lru_cache(4)
def layer(z):
    f = find(f"cubes_{LAYER[z]}.zarr.zip") if z in LAYER else []; return (zipfile.ZipFile(f[0]), set(zipfile.ZipFile(f[0]).namelist())) if f else (None, ())


@lru_cache(45)
def chunk(z, y, x):
    f, names = layer(z); n = f"sheet/{z}.{y}.{x}"
    if n not in names: return None
    import numcodecs as c; return np.asarray(c.PackBits().decode(c.Zstd(3).decode(f.read(n)))).reshape(EDGE, EDGE, EDGE).astype(np.uint8)


def one(job):
    import sheetcut as C; lo, where = job; M = np.zeros((256,) * 3, np.uint8); a = [range((l - LOW) // EDGE, (l + 255 - LOW) // EDGE + 1) for l in lo]
    for z in a[0]:
        for y in a[1]:
            for x in a[2]:
                h = chunk(z, y, x)
                if h is None: continue
                s, t = [], []
                for l, c in zip(lo, (z, y, x)): b = LOW + c * EDGE - l; u, v = max(b, 0), min(b + EDGE, 256); s.append(slice(u, v)); t.append(slice(u - b, v - b))
                M[tuple(s)] = h[tuple(t)]
    return C.cube(M, np.array(lo), where)


def common(job):
    a, b = job; ca, cb = RES[a]["cell"], RES[b]["cell"]; _, i, j = np.intersect1d(ca, cb, assume_unique=True, return_indices=True)
    assert (np.diff(ca) != 0).all() and len(np.unique(ca)) == len(ca)
    if len(i) < 30: return a, b, np.zeros((0, 3), np.int64)
    w, n = np.unique(RES[a]["label"][i].astype(np.int64) * 100000 + RES[b]["label"][j], return_counts=True); x, y = w // 100000, w % 100000; k = (n >= 30) & (n >= .8 * np.bincount(x, n)[x]) & (n >= .8 * np.bincount(y, n)[y]); return a, b, np.stack([x[k], y[k], n[k]], 1)


def sheets(p, use):
    ""
    global RES, LAYER; import multiprocessing as mp, sheetcut as C; LAYER = {}
    for f in find("cubes_*.zarr.zip"):
        n = [x for x in zipfile.ZipFile(f).namelist() if x.startswith("sheet/") and not x.split("/")[1].startswith(".")]
        if n: LAYER[int(n[0].split("/")[1].split(".")[0])] = os.path.basename(f)[6:-9]
    say("layers of blocks", len(LAYER)); r = np.flatnonzero(use & np.isfinite(p[:, 0])); k = np.floor((p[r] - 48) / C.STRIDE).astype(np.int64); key = (k[:, 0] << 40) | (k[:, 1] << 20) | k[:, 2]; o = np.argsort(key, kind="stable"); r, key = r[o], key[o]; st = np.flatnonzero(np.r_[True, np.diff(key) != 0]); en = np.r_[st[1:], len(key)]; jobs, rows, at = [], [], {}
    for s, e in zip(st, en):
        if e - s >= MIN: q = key[s]; q = (int(q >> 40), int((q >> 20) & (2**20 - 1)), int(q & (2**20 - 1))); at[q] = len(jobs); rows.append(r[s:e]); jobs.append((tuple(C.STRIDE * x for x in q), p[r[s:e]].astype(np.float64)))
    say("cubes", len(jobs), "crossings in them", sum(map(len, rows))); C.cube((np.add.outer(np.add.outer(np.arange(256), np.arange(256)), np.zeros(256, int)) % 24 < 5).astype(np.uint8), np.zeros(3, int), np.zeros((0, 3))); RES = []; ctx = mp.get_context("fork") if POOL else None; pool = ctx.Pool(POOL) if POOL else None
    for n, x in enumerate(pool.imap(one, jobs, chunksize=8) if pool else map(one, jobs)):
        RES.append(x)
        if n % 200 == 0: say("cube", n, "pieces", x["n"], "points", len(x.get("cell", ())), "thickness", x["thick"], "refused joins", x.get("refused"))
    if pool: pool.close()
    off = np.cumsum([0] + [x["n"] for x in RES]); pairs = [(a, at[u]) for q, a in at.items() for ax in range(3) if (u := tuple(v + (i == ax) for i, v in enumerate(q))) in at and RES[a]["n"] and RES[at[u]]["n"]]; pool = ctx.Pool(POOL) if POOL else None; J = [np.c_[x[:, 0] + off[a], x[:, 1] + off[b], x[:, 2]] for a, b, x in (pool.imap(common, pairs, chunksize=32) if pool else map(common, pairs))]; J = np.concatenate(J) if J else np.zeros((0, 3), np.int64); pool and pool.close()
    J = J[np.argsort(-J[:, 2], kind="stable")]; B = np.concatenate([x["beside"] + off[c] for c, x in enumerate(RES) if x["n"]]).astype(np.int64); P, no = C.join(int(off[-1]), J[:, 0], J[:, 1], B[:, 0], B[:, 1]); g, gap = np.full(len(p), -1, np.int64), np.full(len(p), 99, np.float32)
    for c, (x, q) in enumerate(zip(RES, rows)):
        if x["n"]: v = x["piece"]; g[q] = np.where(v >= 0, P[np.maximum(v, 0) + off[c]], -1); gap[q] = x["gap"]
    size = np.bincount(P, np.concatenate([x["size"] for x in RES if x["n"]]), int(off[-1])); say("pieces in cubes", int(off[-1]), "pairs of cubes", len(pairs), "joins", len(J), "refused", int(no), "joined pieces", len(np.unique(P)), "largest, points of 4 voxels", np.sort(size)[-6:].astype(int).tolist(), "| crossings on a piece %", round(100 * float((g[r] >= 0).mean()), 1)); RES = None; return g, gap


def long_links(t, g):
    ""
    from scipy.spatial import cKDTree; r = np.flatnonzero(g >= 0); w = t["winding"].astype(np.float64)[r]; a = t["turn"].astype(np.float64)[r]; z = t["z"].astype(np.float64)[r]; R = (w + a) * DR; at = lambda a, z, R, h: np.c_[h * 1e5, z, R * np.sin(2 * np.pi * a), R * np.cos(2 * np.pi * a)]; h = np.unique(g[r], return_inverse=True)[1]; tree = cKDTree(at(a, z, R, h), balanced_tree=False, compact_nodes=False); rng = np.random.default_rng(26); have = np.zeros(len(r), int); I, J = [], []
    for go in range(5):
        k = np.flatnonzero(have < 2)
        if not len(k): break
        d, f = rng.uniform(KM[0], KM[3], len(k)), rng.uniform(0, 2 * np.pi, len(k)); da = d * np.cos(f) / (2 * np.pi * R[k]); e, q = tree.query(at(a[k] + da, z[k] + d * np.sin(f), R[k] + 0 * da, h[k]), distance_upper_bound=60 * SCALE, workers=4); ok = np.isfinite(e); k, q = k[ok], q[ok]; x = (a[k] - a[q] + .5) % 1 - .5; s = np.hypot(x * np.pi * (R[k] + R[q]), z[k] - z[q]); ok = (s >= KM[0]) & (s < KM[3]); I.append(k[ok]); J.append(q[ok]); have[k[ok]] += 1
    I, J = np.concatenate(I), np.concatenate(J); c = np.unique(np.minimum(I, J) * len(r) + np.maximum(I, J)); I, J = c // len(r), c % len(r); x = (a[I] - a[J] + .5) % 1 - .5; s = np.hypot(x * np.pi * (R[I] + R[J]), z[I] - z[J]); return r[I].astype(np.int32), r[J].astype(np.int32), np.round(a[I] - a[J]).astype(np.int8), s


def wrong(t, i, j, d, piece):
    ""
    import ties as B; c, p, m = B.on_piece({k: t[k] for k in ("winding", "turn", "z", "ray")}, piece); m = m.astype(np.int64); p = p.astype(np.int64); judged, right = np.zeros(len(i), bool), np.zeros(len(i), bool); o = np.argsort(c, kind="stable"); c, p, m = c[o], p[o], m[o]; ray = t["ray"].astype(np.int64); big = lambda p, x, m: (p * 4_000_003 + x) * 512 + m + 256; there = np.unique(big(p, ray[c], m)); exact = np.unique(p * 2**33 + c); full = np.unique((p * 2**33 + c) * 512 + m + 256) if p.max() < 2**20 else None; isin = lambda x, s: s[np.minimum(np.searchsorted(s, x), len(s) - 1)] == x
    for a, b, dd in ((i.astype(np.int64), j.astype(np.int64), d.astype(np.int64)), (j.astype(np.int64), i.astype(np.int64), -d.astype(np.int64))):
        lo, hi = np.searchsorted(c, a), np.searchsorted(c, a, side="right")
        for s in range(3):
            k = np.flatnonzero((lo + s < hi) & ~judged); e = lo[k] + s; q, want = p[e], m[e] + dd[k]; cover = isin(big(q, ray[b[k]], want), there); mine = isin(q * 2**33 + b[k], exact); good = isin((q * 2**33 + b[k]) * 512 + want + 256, full); judged[k] = cover | mine; right[k] = good
    return judged, right & judged


def solve(name, graph, more):
    import blocks, cuts, exact, sure as U; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    E = load(TMP + f"graph_{graph}.npz"); n = int(E["m"]); k = E["kind"] == 1; assert (E["up"][k] == 1).all(); price = LINK[graph]; E["up"][k] = price; E["down"][k] = price
    if more: L = load(TMP + "long.npz"); q = L["w"] > 0; v = (L["w"][q] * price).astype(np.float32); E.update(i=np.r_[E["i"], L["i"][q]], j=np.r_[E["j"], L["j"][q]], d=np.r_[E["d"], L["d"][q]], up=np.r_[E["up"], v], down=np.r_[E["down"], v], kind=np.r_[E["kind"], np.full(int(q.sum()), 5, np.int8)])
    kind = E["kind"]; G = cuts.Graph({k: E[k] for k in ("i", "j", "d", "up", "down", "kind", "fixed", "value", "nodes")}); num, y, rep = blocks.solve(G, E["begin"], E["part"], say, int(os.environ.get("THREADS", 2))); c, b = exact.check(G, num, y); r = num[G.j] - num[G.i] - G.d; say(name, "COST", c, "LOWER BOUND", b, "proven" if c == b else "NOT PROVEN", "| broken % by kind", {int(q): round(100 * float((r[kind == q] != 0).mean()), 2) for q in np.unique(kind)})
    comp = connected_components(coo_matrix((np.ones(len(G.i), np.int8), (G.i, G.j)), shape=(G.n, G.n)), directed=False)[1][:n]; ok = np.zeros(comp.max() + 1, bool); ok[comp[E["fixed"]]] = True; num = np.where(ok[comp], num[:n], NONE); out = dict(n=num.astype(np.int16))
    if graph == "A": q = kind == 1; X = U.marks(num, E["i"][q], E["j"][q], E["d"][q], NONE); W = json.load(open("sure_weights.json")); out["sure"] = np.where(num == NONE, 255, np.round(100 * U.sure(X, E["z"], W["bands"], W["floor"]))).astype(np.uint8)
    np.savez_compressed(OUT + f"n_{name}.npz", **out); json.dump(dict(cost=float(c), bound=float(b), proven=bool(c == b), no_number=int((num == NONE).sum())), open(OUT + f"solve_{name}.json", "w"))


def area(E, names):
    ""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; V = [load(OUT + f"n_{x}.npz") for x in names]; N = [v["n"].astype(np.int64) for v in V]; m = len(N[0]); s = V[0]["sure"].astype(int); s[s == 255] = -1; good = s >= 80
    for v in N: good &= v != NONE
    q = E["kind"] == 1; i, j, d = E["i"][q], E["j"][q], E["d"][q].astype(np.int64); bad = np.zeros(len(i), bool)
    for v in N: bad |= v[j] - v[i] != d
    good[i[bad]] = False; good[j[bad]] = False; same = np.r_[False, E["ray"][1:] == E["ray"][:-1]]; f = np.flatnonzero(same); x = [v[f] - v[f - 1] for v in N]; e = f[(x[0] != x[1]) | (x[0] != x[2])]; good[e] = False; good[e - 1] = False; w, z = E["w"].astype(float), E["z"].astype(float); band = (w >= 63.5) & (w < 129.5); C = 64.; cell = ((N[0] + 50) << 40) + (np.floor(E["turn"].astype(float) * 2 * np.pi * np.rint(w) * DR / C).astype(np.int64) << 20) + np.floor(z / C).astype(np.int64); k = np.flatnonzero(band & (N[0] != NONE)); inv, cnt = np.unique(cell[k], return_inverse=True, return_counts=True)[1:]; a = np.zeros(m); a[k] = (C * 9.6e-4) ** 2 / cnt[inv]
    h = good[i] & good[j]; comp = connected_components(coo_matrix((np.ones(int(h.sum()), np.int8), (i[h], j[h])), shape=(m, m)), directed=False)[1]; size = np.bincount(comp, a * good); use = good & (size[comp] >= 1); return dict(sure_cm2=float(a[use].sum()), sure_cm2_any_patch=float(a[good].sum()), all_cm2=float(a.sum()), patches=int((size >= 1).sum()))


def main():
    run = lambda *a, **env: subprocess.run([sys.executable, "-u", *a], env={**os.environ, **env}).returncode
    if not os.environ.get("READY"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numcodecs"]); assert run("all_heights.py", "world") == 0
        for k, m in MODES.items(): assert run("all_heights.py", "solve", m, REGION=REGION, NAME=k) == 0
    E = load(TMP + "graph_A.npz"); n = int(E["m"]); T = load(TMP + "T.npz"); key = T["ray"].astype(np.int64) * 1024 + T["level"]; mine = E["ray"].astype(np.int64) * 1024 + E["level"]; row = np.searchsorted(key, mine); assert (key[row] == mine).all(); t = {k: v[row] for k, v in T.items()}; del T, key; np.savez_compressed(OUT + "rows.npz", ray=t["ray"], level=t["level"])
    for k in "FM":
        with np.load(TMP + f"graph_{k}.npz") as g: assert int(g["m"]) == n and (g["ray"] == E["ray"]).all() and (g["level"] == E["level"]).all()
    ctrl = [subprocess.Popen([sys.executable, "-u", "ll_main.py", "solve", f"{k}0", k, "0"]) for k in "AFM"] if not os.environ.get("READY") else []; [x.wait() for x in ctrl]
    g, gap = sheets(places(t), t["winding"] >= 57); np.savez_compressed(OUT + "on_pieces.npz", g=g.astype(np.int32), gap=gap.astype(np.float16)); i, j, d, s = long_links(t, g); say("long links", len(i), "through angle 0", int((d != 0).sum())); P = load(TMP + "pieces.npz"); sub = np.load("split_first.npz")["sub"]; q = (P["half"] == 0) & (sub[np.minimum(P["part"], len(sub) - 1)] == 0); judged, right = wrong(t, i, j, d, {k: v[q] for k, v in P.items()}); near = np.minimum(gap[i], gap[j]) < 10; kind = (np.digitize(s, KM[1:3]) * 2 + near).astype(np.int8); w = np.zeros(len(i), np.float32); R = {}
    for k in range(6):
        c = kind == k; m = int((c & judged).sum()); x = float((c & judged & ~right).sum() / max(m, 1)); w[c] = np.log((1 - x) / max(x, 1e-4)) / 6.6 if m >= 200 and x < .3 else 0; R[k] = dict(mm=("3-6", "6-10", "10-15")[k // 2], next_sheet_nearer_than_10=bool(k % 2), links=int(c.sum()), judged_on_half_A=m, wrong=x, weight=float(w[c][0]) if c.any() else 0); say("KIND", json.dumps(R[k]))
    np.savez(TMP + "long.npz", i=i, j=j, d=d, w=w); json.dump(R, open(OUT + "kinds.json", "w"), indent=1); os.environ["THREADS"] = "2"; new = [subprocess.Popen([sys.executable, "-u", "ll_main.py", "solve", f"{k}1", k, "1"]) for k in "AF"]; [x.wait() for x in new]; Z = {}
    for nm, v in (("control", "A0 F0 M0"), ("test", "A1 F1 M0")):
        if all(os.path.exists(OUT + f"n_{x}.npz") for x in v.split()): Z[nm] = area(E, v.split()); say("AREA", nm, json.dumps(Z[nm]))
    json.dump(Z, open(OUT + "area.json", "w")); say("DONE")


if __name__ == "__main__": solve(sys.argv[2], sys.argv[3], sys.argv[4] == "1") if len(sys.argv) > 2 else main()
