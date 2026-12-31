"""The inner turns, 15 to 57, in one solve.

COUNT=A     (default) the released count: half A of the hand-checked pieces ties it, windings 15 to 17 keep the published numbers. -> numbers_A.npz
COUNT=auto  the automatic count: no hand-checked piece; one published number, on one small patch at turn 16, says from where to count.
            -> numbers_auto.npz, its numbers in the angle about the scroll's axis
STRETCH="13340 14460" takes this stretch alone (60 voxels more than the heights wanted on either side), PARTS=g4,g5 the slabs that hold it."""
import os
MODE = os.environ.get("COUNT", "A")
STRETCH = tuple(float(z) for z in os.environ["STRETCH"].split()) if os.environ.get("STRETCH") else None
PARTS = ('g0', 'low2', 'g1', 'low1', 'g2', 'g3', 'g4', 'g5', 'inner', 'g6')
BANDS = [('g0', 7300.0, 8000.0), ('low2', 8000.0, 9100.0), ('g1', 9100.0, 9900.0), ('low1', 9900.0, 11000.0), ('g2', 11000.0, 12100.0), ('g3', 12100.0, 13200.0), ('g4', 13200.0, 14100.0), ('g5', 14100.0, 15000.0), ('slab', 15000.0, 16100.0), ('g6', 16100.0, 17650.0)]
import sys, json, glob, time, shutil
PARTS = tuple(os.environ["PARTS"].split(",")) if os.environ.get("PARTS") else PARTS
T0 = time.time(); IN, OUT, W0 = os.environ.get("IN", "/kaggle/input"), os.environ.get("OUT", "/kaggle/working/"), os.environ.get("W0", "/tmp/w/")
def say(*a): print(f"[{time.time() - T0:6.0f} s]", *a, flush=True)
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
for src, dst in [("world.py", "a/b/world.py"), ("sure.py", "a/b/sure.py"), ("sure_weights.json", "sure_weights.json"), ("split_all.npz", "split_all.npz"), ("check.py", "check.py")] + [(f"lib/{m}.py", f"a/b/lib/{m}.py") for m in ("cuts", "exact", "prices", "numbers_ties", "ties")]:
    os.makedirs(os.path.dirname(W0 + dst), exist_ok=True); shutil.copy(HERE + src, W0 + dst)
shutil.copy(sorted(glob.glob(IN + "/**/umbilicus.json", recursive=True))[0], W0 + "umbilicus.json")
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation
sys.path[:0] = [W0 + "a/b", W0 + "a/b/lib"]

def find(name):
    f = sorted(glob.glob(IN + "/**/" + name, recursive=True)); assert f, "missing input " + name
    return f[0]

def merge():
    cols = ("winding", "turn", "z", "level", "official", "t", "p"); got = {c: [] for c in cols + ("key", "rk")}; L = []
    for tag in PARTS:
        with np.load(find(f"table_{tag}.npz")) as g: T = {k: g[k] for k in cols + ("ray",)}
        key = T["official"].astype(np.int64) * 100000 + np.rint(T["t"] * 4).astype(np.int64); first = np.r_[True, T["ray"][1:] != T["ray"][:-1]]
        for c in cols: got[c].append(T[c])
        got["key"].append(key); got["rk"].append(key[np.flatnonzero(first)][np.cumsum(first) - 1])
        with np.load(find(f"links_B_{tag}.npz")) as g: L.append((key[g["i"]], key[g["j"]], g["dist"], g["miss"]))
        say(tag, "crossings", len(key), "links", len(L[-1][0]))
    G = {c: np.concatenate(v) for c, v in got.items()}; del got
    keys, at = np.unique(G["key"], return_index=True)
    G = {c: v[at] for c, v in G.items()}; o = np.lexsort((G["t"], G["level"], G["rk"])); G = {c: v[o] for c, v in G.items()}; n = len(o)
    where = np.empty(n, np.int64); where[o] = np.arange(n)
    first = np.r_[True, G["rk"][1:] != G["rk"][:-1]]; G["ray"] = (np.cumsum(first) - 1).astype(np.int32)
    say("merged: crossings", n, "rays", int(first.sum()), "steps along a ray that are not one level", round(100 * float((np.diff(G["level"].astype(int))[~first[1:]] != 1).mean()), 3), "%")
    I, J, D, M = (np.concatenate(v) for v in zip(*L)); del L
    i = where[np.searchsorted(keys, I)].astype(np.int32); del I; j = where[np.searchsorted(keys, J)].astype(np.int32); del J
    a, b = np.minimum(i, j), np.maximum(i, j); u = np.unique(a.astype(np.int64) * n + b, return_index=True)[1]; u = np.sort(u[a[u] != b[u]]); i, j, D, M = i[u], j[u], D[u], M[u]; say("links, each pair once", len(i))
    if STRETCH:
        G["keep"] = (G["p"][:, 0] >= STRETCH[0]) & (G["p"][:, 0] < STRETCH[1]); q = G["keep"][i] & G["keep"][j]; i, j, D, M = i[q], j[q], D[q], M[q]; say("links inside the stretch", len(i))
    np.savez("/tmp/table.npz" if "IN" not in os.environ else OUT + "table_tmp.npz", ray=G["ray"], winding=G["winding"], turn=G["turn"], z=G["z"], level=G["level"], p=G["p"])
    np.savez((OUT if "IN" in os.environ else "/tmp/") + "links_tmp.npz", i=i, j=j, dist=D, miss=M)
    return G

def pieces(G):
    ""
    from scipy.spatial import cKDTree
    import ties as B
    DR = 14.95; at_ = lambda w, a, z: np.c_[z, (w + a) * DR * np.sin(2 * np.pi * a), (w + a) * DR * np.cos(2 * np.pi * a)].astype(np.float32)
    with np.load(find("pieces_all.npz")) as g: P = dict(winding=g["w200"].astype(np.float32) / 200, turn=g["a65536"].astype(np.float32) / 65536, z_scan=g["z4"].astype(np.float32) / 3, part=g["piece"].astype(np.int64), turns=g["turns"].astype(np.int32)); w200 = g["w200"]
    with np.load(find("fitz_pieces.npz")) as g: zf, chk = g["z4"].astype(np.float32) / 3, g["check_w200"]
    m = len(w200); k = np.sort(np.random.default_rng(0).choice(m, len(zf), replace=False)) if len(zf) != m else np.arange(m); assert len(w200[k][::1000]) == len(chk) and (w200[k][::1000] == chk).all()
    X = at_(P["winding"], P["turn"], P["z_scan"]); off = zf - P["z_scan"][k]; fill = lambda known, val, x: (lambda d, q: ((val[q] / (d + 2)).sum(1) / (1 / (d + 2)).sum(1)).astype(np.float32))(*cKDTree(X[known]).query(x, k=4, workers=4))
    P["z"] = P["z_scan"] + (fill(k, off, X) if len(k) != m else off); P["z"][k] = zf
    np_ = int(P["part"].max()) + 1; c = np.maximum(np.bincount(P["part"], minlength=np_), 1); mean = lambda v: np.bincount(P["part"], v, np_) / c; ang = np.arctan2(mean(np.sin(2 * np.pi * P["turn"])), mean(np.cos(2 * np.pi * P["turn"]))) / 2 / np.pi % 1
    block = (np.floor(ang * 12) * 7919 + np.floor((mean(P["z"]) - 15000) / 220) * 104729 + np.floor(mean(P["winding"]) / 8) * 1299709).astype(np.int64); half = np.random.default_rng(5).integers(0, 2, 1 << 16)[(block * 2654435761 >> 8) % (1 << 16)]
    with np.load(W0 + "split_all.npz") as g: ph = g["part_half"]
    inside = np.bincount(P["part"], (P["z_scan"] > 14950) & (P["z_scan"] < 16150), np_) > 0; ph = np.r_[ph, np.full(max(0, np_ - len(ph)), -1, np.int8)][:np_]; half = np.where(ph >= 0, ph, np.where(inside, 2, half)); H = half[P["part"]].astype(np.int8)
    use = (P["winding"] < 65) & (P["z"] > G["z"].min() - 40) & (P["z"] < G["z"].max() + 40); T = {k_: G[k_] for k_ in ("ray", "winding", "z")} | {"turn": np.clip(G["turn"], 0, 1 - 1e-7).astype(np.float32)}; out = []
    for h in (0, 1, 2):
        q = use & (H == h)
        if not q.any(): continue
        r, c_, mm = B.on_piece(T, {k_: P[k_][q] for k_ in ("winding", "turn", "z", "part", "turns")}); out.append((r, c_, mm, np.full(len(r), h))); say("pieces half", h, "points", int(q.sum()), "crossings on them", len(np.unique(r)), "parts", len(np.unique(c_)))
    r, part, turns, h = [np.concatenate(v) for v in zip(*out)]
    return dict(row=r.astype(np.int64), part=part.astype(np.int64), turns=turns.astype(np.int64), half=h)

def start(W):
    """the automatic count's one given number: a patch of turn 16, a 36th of a turn wide and 200 voxels high in the middle of the heights, the first from three tenths of a turn on with more than 12 crossings"""
    middle = sum(STRETCH) / 2 if STRETCH else (W.p[:, 0].min() + W.p[:, 0].max()) / 2
    at = (np.flatnonzero((np.round(W.w) == 16) & (np.abs(W.w - np.round(W.w)) < .15) & (np.mod(W.geo - .30 - j / 36, 1) < 1 / 36) & (np.abs(W.p[:, 0] - middle) < 100)) for j in range(36))
    k = next(q for q in at if len(q) > 12); v = W.true[k]; k = k[v == np.bincount(v).argmax()]; assert 10 < len(k) < 400
    W.fixed, W.value = k.astype(np.int32), W.true[k].astype(np.int16); say("one patch of", len(k), "crossings gets the number", np.unique(W.value))

def tied(o, new, shift):
    """half A's pieces (all of them with COUNT=all): the crossings on one piece tied to the one in its middle"""
    q = ((o["half"] == 0) if MODE == "A" else np.ones(len(o["half"]), bool)) & (new[o["row"]] >= 0); r, c, m = new[o["row"][q]], o["part"][q], o["turns"][q]; m = m + shift[r]
    s = np.argsort(c, kind="stable"); r, c, m = r[s], c[s], m[s]; st = np.flatnonzero(np.r_[True, np.diff(c) != 0]); n_ = np.diff(np.r_[st, len(c)]); hub = np.repeat(st + n_ // 2, n_); k = (np.repeat(n_, n_) >= 3) & (hub != np.arange(len(c)))
    say("ties to pieces", int(k.sum()), "parts", len(st))
    return (r[hub][k].astype(np.int32), r[k].astype(np.int32), (m - m[hub])[k].astype(np.int8))

def main():
    assert MODE in ("A", "all", "auto"), MODE
    G = merge(); o = pieces(G) if MODE != "auto" else None
    os.environ["TABLE"] = "/tmp/table.npz" if "IN" not in os.environ else OUT + "table_tmp.npz"
    import world, sure
    N = len(G["ray"]); W = world.World("B", link_file=(OUT if "IN" in os.environ else "/tmp/") + "links_tmp.npz", keep=G.get("keep"))
    new = np.full(N, -1, np.int64); new[W.row] = np.arange(W.n); shift = np.rint(W.fit_turn - W.geo).astype(np.int64)
    if MODE == "auto": start(W); ties = None
    else: ties = tied(o, new, shift)
    links = W.links_of("walk"); say("links in the graph", len(links[0]))
    n = {}
    STEP = globals().get("STEP", os.environ.get("STEP", "cd"))
    for price in "cd":
        if STEP == "merge":
            with np.load(find(f"n_{MODE}_{price}.npz")) as g: assert np.array_equal(g["row"], W.row), "not the same table"; n[price] = g["n"].astype(np.int32)
        elif price in STEP:
            x, rep = W.solve(price, ties, links=links, tell=True); say("solved", price, json.dumps(rep)); n[price] = np.where(x <= world.UNSURE, -9999, x).astype(np.int32)
            np.savez(OUT + f"n_{MODE}_{price}.npz", n=n[price].astype(np.int16), row=W.row)
    if STEP in ("c", "d"):
        for f in glob.glob(OUT + "*_tmp.npz"): os.remove(f)
        return say("done, count", STEP, "only")
    S = json.load(open(W0 + "sure_weights.json")); p = sure.sure(sure.marks(n["c"], links[0], links[1], links[2]), W.z, S["bands"], S.get("floor", 0.)); cert = np.where(n["c"] != -9999, np.rint(100 * p), 255).astype(np.int32)
    say("certainty done; with a number", int((n["c"] != -9999).sum()), "80 or more", int(((cert >= 80) & (cert != 255)).sum()), "of", W.n)
    if MODE == "auto":
        np.savez_compressed(OUT + "numbers_auto.npz", official=G["official"][W.row], t=G["t"][W.row], c=n["c"].astype(np.int16), d=n["d"].astype(np.int16), cert=cert.astype(np.uint8), geo=W.geo.astype(np.float32), shift=shift.astype(np.int8), p=G["p"][W.row], winding=G["winding"][W.row])
        for f in glob.glob(OUT + "*_tmp.npz"): os.remove(f)
        return say("numbers written")
    full = lambda v, fill: (lambda a: (a.__setitem__(W.row, v), a)[1])(np.full(N, fill, np.int32))
    NUM, NUM_d = (full(np.where(n[k] != -9999, n[k] - shift, -9999), -9999) for k in "cd"); CERT = full(cert, 255)
    np.savez_compressed(OUT + f"numbers_{MODE}.npz", num=NUM.astype(np.int16), num_d=NUM_d.astype(np.int16), cert=CERT.astype(np.uint8), ray=G["ray"], level=G["level"], winding=G["winding"], turn=G["turn"], z=G["z"], p=G["p"], official=G["official"], t=G["t"])
    say("numbers written")
    for f in glob.glob(OUT + "*_tmp.npz"): os.remove(f)
    read(G, o, NUM, NUM_d, CERT)

def read(G, o, NUM, NUM_d, CERT):
    pub = G["winding"].astype(float); turn = np.clip(G["turn"].astype(float), 0, 1 - 1e-7); xyz = G["p"].astype(float); zz = xyz[:, 0]; R = {"mode": MODE, "bands": {}}
    src = open(W0 + "check.py", encoding="utf-8").read(); exec(src[src.index("def pairs("):src.index("with np.load(H + \"crossings.npz\")")], g := {"np": np}); pairs = g["pairs"]
    body = src[src.index("def reading("):src.index("n_, m7_, h_, c_ = (")].replace("    def interval(k, right):\n", "    def interval(k, right):\n        if not k.sum(): return [None, None, None, 0, 0]\n")
    usedA = np.zeros(len(pub), bool); usedA[o["row"][o["half"] == 0]] = True
    def reading(lo, hi, without=None):
        q = (o["half"] == 1) & (pub[o["row"]] >= 13.5) & (pub[o["row"]] < 57.5) & (zz[o["row"]] >= lo) & (zz[o["row"]] < hi)
        if without is not None: q &= ~without[o["row"]]
        r = o["row"][q]; part = o["part"][q]; m = o["turns"][q]
        if len(r) < 500: return None
        Nn = NUM[r].astype(np.int64); counted = (NUM[r] != -9999) & (NUM_d[r] != -9999); listed = counted & (CERT[r] >= 80) & (CERT[r] != 255); P = pub[r]; D = dict(z=G["z"][r].astype(float), w=P, ray=G["ray"][r], published=P)
        u = np.unique(part); b1 = dict(zip(u.tolist(), (np.random.default_rng(77).random(len(u)) < .5).tolist())); ns = {"np": np, "pairs": pairs, "m": m, "part": part, "P": P, "turn": turn[r], "D": D, "inb1": np.array([b1[x] for x in part.tolist()])}
        od = np.lexsort((P, D["ray"])); rr = D["ray"][od]; X, Y = [], []
        for k in range(1, 25): s_ = np.flatnonzero(rr[k:] == rr[:-k]); X.append(od[s_]); Y.append(od[s_ + k])
        ns["RAY_A"], ns["RAY_B"] = np.concatenate(X), np.concatenate(Y); exec(body, ns); E = ns["reading"](Nn, counted, listed, np.zeros(len(r), int), (NUM_d[r] - NUM[r]).astype(np.int64))
        return {k_: v for k_, v in E.items() if k_.startswith("B ") or k_.startswith("across")} | {"entries": len(r)}
    ax = np.array(sorted((q["z"], q["y"], q["x"]) for q in json.load(open(W0 + "umbilicus.json"))["control_points"]), float)
    rad = np.hypot(xyz[:, 1] - np.interp(zz, ax[:, 0], ax[:, 1]), xyz[:, 2] - np.interp(zz, ax[:, 0], ax[:, 2])); SEL = (NUM != -9999) & (NUM == NUM_d) & (CERT >= 80) & (CERT != 255); spiral = NUM + turn
    k = np.flatnonzero(SEL); order = k[np.argsort(NUM[k], kind="stable")]; key = NUM[order]
    def coverage(z0, z1):
        cov = {}; rows = np.arange(z0, z1, 24.); NK = max(1, int(round((z1 - z0) / 24))); dzr = (z1 - z0) / NK; pz = 4
        for n in range(14, 58):
            at = (zz >= z0) & (zz < z1) & (np.rint(pub) == max(n, 15))
            if at.sum() < 20: continue
            r_w = float(np.median(rad[at])) * (1 if n >= 15 else 14.5 / 15.5); NA = int(round(2 * np.pi * r_w / 16)); arc = 2 * np.pi * r_w / NA; pa = int(np.ceil(96 / arc)); lo, hi = np.searchsorted(key, [n - 1, n + 2]); c = order[lo:hi]
            a = np.floor((spiral[c] - n) * NA).astype(int) + pa; h = np.floor((zz[c] - z0) / dzr).astype(int) + pz; ok = (a >= 0) & (a < NA + 2 * pa) & (h >= 0) & (h < NK + 2 * pz); occ = np.zeros((NA + 2 * pa, NK + 2 * pz), bool); occ[a[ok], h[ok]] = True
            depth = distance_transform_edt(~occ, sampling=(arc, dzr)) if occ.any() else np.full(occ.shape, 1e9); reach = (int(round(48 / arc)), int(round(48 / dzr))); holes = binary_dilation(depth > 48, np.ones((2 * reach[0] + 1, 2 * reach[1] + 1), bool)) & ~occ
            cut = (slice(pa, pa + NA), slice(pz, pz + NK)); node = arc * dzr * 9.6e-4 ** 2; cov[n] = [NA * NK * node, float((~holes[cut]).sum()) * node, float((depth[cut] <= 48).sum()) * node]
        def pool(lo, hi):
            v = np.sum([cov[n] for n in cov if lo <= n <= hi] or [[1e-9, 0, 0]], axis=0); return [round(float(v[0]), 1), round(float(100 * v[1] / v[0]), 1), round(float(100 * v[2] / v[0]), 1)]
        return {f"{a}-{b}": pool(a, b) for a, b in ((20, 57), (15, 19), (20, 29), (30, 39), (40, 49), (50, 57), (15, 57))}
    j = np.flatnonzero(SEL & (pub >= 52) & (pub < 66))
    np.savez_compressed(OUT + f"join_{MODE}.npz", p=xyz[j].astype(np.float32), num=NUM[j].astype(np.int16), turn=turn[j].astype(np.float32), published=pub[j].astype(np.float32))
    R["sheet_crossings"] = int(SEL.sum()); R["two_counts_alike_%"] = round(100 * float((NUM == NUM_d)[(NUM != -9999) & (CERT >= 80) & (CERT != 255)].mean()), 2); say("sheet crossings", R["sheet_crossings"], "alike among certain %", R["two_counts_alike_%"])
    for name, z0, z1 in BANDS:
        e = dict(z=[z0, z1], right=reading(z0, z1), coverage=coverage(z0, z1)); w = reading(z0, z1, usedA)
        e["right_without_shared"] = w; R["bands"][name] = e; say(name, z0, z1, "| right", json.dumps(e["right"]), "| coverage (cm2 grid, covered %, within 48 %)", json.dumps(e["coverage"]))
        json.dump(R, open(OUT + f"read_{MODE}.json", "w"), indent=1)
    say("done")

main()
