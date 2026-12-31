"""A count of the sheets from v3's position alone, and its vote."""
import glob, json, os, subprocess, sys, time, zipfile; from functools import lru_cache; import numpy as np, numba as nb, ll_main as L
OUT, TMP, POOL = L.OUT, L.TMP, L.POOL; TEST = bool(os.environ.get("TEST")); M, SUB, CUT = 44, 4, 11; say = L.say; Z0, Z1 = (float(x) for x in L.REGION.split())


@lru_cache(6)
def archive(z): f = L.find(f"cubes_{LAY[z]}.zarr.zip")[0]; return zipfile.ZipFile(f)


def tile(job):
    ""
    import numcodecs as nc; from scipy.ndimage import map_coordinates; b, p, axis = job; f = archive(b[0]); n = ".".join(map(str, b)); x = nc.Blosc().decode(f.read("position/" + n)); x = nc.Delta("<i2").decode(np.frombuffer(x, "<i2").copy()); h = np.asarray(nc.FixedScaleOffset(0, 64, "<f4", "<i2").decode(x), np.float32).reshape(M, M, M)
    try: s = np.asarray(nc.PackBits().decode(nc.Zstd(3).decode(f.read("sheet/" + n)))).reshape(176, 176, 176).reshape(M, 4, M, 4, M, 4).any((1, 3, 5))
    except KeyError: s = np.zeros((M, M, M), bool)
    if TEST: s[:] = True
    G = np.stack(np.gradient(h), -1) / 4; k = np.round(h).astype(np.int64); low = int(k.min()); q = np.argwhere((np.abs(h - k) < .25) & s); e = (q[:, 0], q[:, 1], q[:, 2]); c = q // CUT; key = ((c[:, 0] * SUB + c[:, 1]) * SUB + c[:, 2]) * 1024 + (k[e] - low); ok = k[e] - low < 1024; q, key = q[ok], key[ok]; u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); mean = lambda v: np.bincount(inv, v, len(u)) / cnt; at = np.stack([mean(q[:, a].astype(float)) for a in range(3)], 1); g = np.stack([mean(G[q[:, 0], q[:, 1], q[:, 2], a]) for a in range(3)], 1); far = ((q - at[inv]) ** 2).sum(1); o = np.lexsort((far, inv)); first = o[np.r_[True, np.diff(inv[o]) != 0]] if len(o) else o
    big = cnt >= 6; corner = 10 + 176 * np.array(b); at = corner + 4. * q[first]; out = dict(key=u[big], at=at[big].astype(np.float32), g=g[big].astype(np.float32), cnt=cnt[big], low=low, face=np.stack([np.stack([np.take(h, i, a) for i in t]) for a in range(3) for t in ((0, 1), (M - 1, M - 2))]))
    if len(p): y = (p - corner) / 4; v = map_coordinates(h, y.T, order=1, mode="nearest"); r = np.round(v); c = np.clip(np.round(y).astype(int), 0, M - 1) // CUT; out["cross"] = np.where((np.abs(v - r) < .35) & (r - low >= 0) & (r - low < 1024), ((c[:, 0] * SUB + c[:, 1]) * SUB + c[:, 2]) * 1024 + (r - low).astype(np.int64), -1)
    if len(p): out["res"] = np.abs(v - r)
    return out


@nb.njit(cache=True)
def tree(n, i, j, d):
    ""
    P = np.arange(n); V = np.zeros(n, np.int64)
    def root(a):
        r = a; s = 0
        while P[r] != r: s += V[r]; r = P[r]
        while P[a] != r and a != r: b = P[a]; t = V[a]; P[a] = r; V[a] = s; s -= t; a = b
        return r
    for a, b, x in zip(i, j, d):
        p, q = root(a), root(b)
        if p != q: V[q] = (V[a] if a != p else 0) + x - (V[b] if b != q else 0); P[q] = p
    for a in range(n): root(a)
    for a in range(n):
        if P[a] == a: V[a] = 0
    return P, V


def build(T, p):
    ""
    global LAY; import multiprocessing as mp; LAY = {}
    for f in L.find("cubes_*.zarr.zip"):
        n = [x for x in zipfile.ZipFile(f).namelist() if x.startswith("position/") and not x.split("/")[1].startswith(".")]
        if n: LAY[int(n[0].split("/")[1].split(".")[0])] = os.path.basename(f)[6:-9]
    there = {tuple(map(int, x[9:].split("."))) for z in LAY for x in archive(z).namelist() if x.startswith("position/") and x[9] != "."} if len(LAY) < 7 else None
    r = np.flatnonzero(np.isfinite(p[:, 0]) & (T["winding"] >= 57)); b = np.floor((p[r] - 8) / 176).astype(np.int64); key = (b[:, 0] << 40) | (b[:, 1] << 20) | b[:, 2]; o = np.argsort(key, kind="stable"); r, key, b = r[o], key[o], b[o]; st = np.flatnonzero(np.r_[True, np.diff(key) != 0]); en = np.r_[st[1:], len(key)]; J, rows = [], []
    names = {}
    for s, e in zip(st, en):
        q = tuple(int(v) for v in b[s])
        if e - s < (1 if TEST else 10) or q[0] not in LAY: continue
        if q[0] not in names: names[q[0]] = set(archive(q[0]).namelist())
        if "position/" + ".".join(map(str, q)) in names[q[0]]: J.append((q, p[r[s:e]].astype(np.float64), None)); rows.append(r[s:e])
    if TEST: have = {q for q, *_ in J}; extra = [q for q in sorted(there) if q not in have]; J += [(q, np.zeros((0, 3)), None) for q in extra]; rows += [np.zeros(0, int)] * len(extra)
    archive.cache_clear(); say("tiles", len(J), "crossings in them", sum(map(len, rows))); pool = mp.get_context("fork").Pool(POOL) if POOL else None; R = list(pool.imap(tile, J, chunksize=8) if pool else map(tile, J)); pool and pool.close(); at = {q: n for n, (q, *_) in enumerate(J)}
    N = np.concatenate([x["key"] + (n << 20) for n, x in enumerate(R)]); X = np.concatenate([x["at"] for x in R]).astype(float); G = np.concatenate([x["g"] for x in R]).astype(float); C = np.concatenate([x["cnt"] for x in R]); B = N >> 20; low = np.array([x["low"] for x in R]); assert (np.diff(N) > 0).all(); seek = lambda k: (lambda q: np.where(N[q] == k, q, -1))(np.minimum(np.searchsorted(N, k), len(N) - 1))
    g = G[:, 1:] / np.maximum(np.linalg.norm(G[:, 1:], axis=1), 1e-6)[:, None]; e = np.stack([-g[:, 1], g[:, 0]], 1); keep = np.ones(len(N), bool)
    for _ in range(5): A = (e[keep].T * C[keep]) @ e[keep]; c = np.linalg.solve(A, (e[keep].T * C[keep]) @ (e[keep] * X[keep, 1:]).sum(1)); off = np.abs((e * (X[:, 1:] - c)).sum(1)); keep = off < np.percentile(off, 60)
    y = X[:, 1:] - c; w_ = p[r, 1:] - c; w_ = np.arctan2(w_[:, 0], w_[:, 1]) / 2 / np.pi; hand = 1 if abs(np.exp(2j * np.pi * (w_ - T["turn"][r])).mean()) >= abs(np.exp(2j * np.pi * (w_ + T["turn"][r])).mean()) else -1; say("winding direction as the known one:", hand); turn = hand * np.arctan2(y[:, 0], y[:, 1]) / 2 / np.pi % 1; rad = np.hypot(*y.T); say("patches", len(N), "axis y, x", c.round(0).tolist(), "radius of patches 1/50/99%", np.percentile(rad, (1, 50, 99)).round(0))
    F, S = [], []
    for a, (q, *_) in enumerate(J):
        for ax in range(3):
            w = at.get(tuple(v + (i == ax) for i, v in enumerate(q)))
            if w is None: continue
            u, v = R[a]["face"][2 * ax + 1], R[w]["face"][2 * ax]; xa, xb = u[0] + (u[0] - u[1]) / 2, v[0] + (v[0] - v[1]) / 2; fit = [abs(np.exp(2j * np.pi * (xa - s * xb)).mean()) for s in (1, -1)]; S.append((a, w, fit[0] - fit[1])); ka, kb = np.round(xa), np.round(xb); i, j = np.nonzero((np.abs(xa - ka) < .3) & (np.abs(xb - kb) < .3)); o = [z for z in range(3) if z != ax]; sa = [None] * 3; sb = [None] * 3; sa[ax], sb[ax] = 3, 0
            sa[o[0]] = sb[o[0]] = i // CUT; sa[o[1]] = sb[o[1]] = j // CUT; la, lb = (ka[i, j] - low[a]).astype(np.int64), (kb[i, j] - low[w]).astype(np.int64); ok = (la >= 0) & (lb >= 0) & (la < 1024) & (lb < 1024); m = seek((a << 20) + ((sa[0] * SUB + sa[1]) * SUB + sa[2]) * 1024 + la); n = seek((w << 20) + ((sb[0] * SUB + sb[1]) * SUB + sb[2]) * 1024 + lb); ok &= (m >= 0) & (n >= 0); z, k = np.unique(m[ok] * len(N) + n[ok], return_counts=True); F.append(np.c_[z // len(N), z % len(N), k])
    F = np.concatenate(F + [np.zeros((0, 3), np.int64)]); S = np.array(S, float).reshape(-1, 3); P, V = tree(len(J), S[(o := np.argsort(-np.abs(S[:, 2])))][:, 0].astype(np.int64), S[o][:, 1].astype(np.int64), (S[o][:, 2] < 0).astype(np.int64)); out = np.bincount(B, C * ((G[:, 1:] * y).sum(1) / np.maximum(rad, 1)), len(J)); sg = np.where(V % 2 == 0, 1, -1); pol = np.sign(np.bincount(P, sg * out, len(J)))[P]; sg = sg * np.where(pol == 0, 1, pol); say("face votes", len(F), "median sharpness of the better sign", np.median(np.abs(S[:, 2])).round(3), "| tiles whose own normals point the same way as their sign %", round(100 * float((np.sign(out) == sg).mean()), 1))
    E = []; k = N & 1023; sub = (N >> 10) & 63; s3 = np.stack([sub // 16, sub // 4 % 4, sub % 4], 1); idx = np.arange(len(N)); slope = np.linalg.norm(G, axis=1)
    def add(i, j, d, up, down, kind): E.append((i, j, d, up.astype(np.float32), down.astype(np.float32), np.full(len(i), kind, np.int8)))
    seam = lambda i, j: np.round(turn[i] - turn[j]).astype(np.int64)
    for v in ((0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 1, 1), (0, 1, -1), (1, 0, 1), (1, 0, -1), (1, 1, 0), (1, -1, 0)):
        t = s3 + v; ok = ((t >= 0) & (t < 4)).all(1); i = idx[ok]; j = seek((B[i] << 20) + ((t[i, 0] * 4 + t[i, 1]) * 4 + t[i, 2]) * 1024 + k[i]); ok = j >= 0; i, j = i[ok], j[ok]; w = np.minimum(1, np.minimum(C[i], C[j]) / 20) / np.linalg.norm(v); add(i, j, seam(i, j), w, w, 0)
    for v in ((0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 0, -1), (0, -1, 0), (-1, 0, 0)):
        t = s3 + v; ok = ((t >= 0) & (t < 4)).all(1); i = idx[ok]; j = seek((B[i] << 20) + ((t[i, 0] * 4 + t[i, 1]) * 4 + t[i, 2]) * 1024 + k[i] + 1); ok = j >= 0; i, j = i[ok], j[ok]; w = np.minimum(1, np.minimum(C[i], C[j]) / 20) * (1. if v == (0, 0, 0) else .5); s = sg[B[i]]; a, b = np.where(s > 0, i, j), np.where(s > 0, j, i); wide = 2 / np.maximum(slope[i] + slope[j], 1e-3); med = np.median(wide); add(a, b, 1 + seam(a, b), w * np.where(wide > 1.6 * med, .1, .35), w * np.where(wide < .6 * med, .4, 1.), 1)
    i, j = F[:, 0], F[:, 1]; w = 2.5 * np.minimum(1, F[:, 2] / 12); add(i, j, seam(i, j), w, w, 2); i, j, d, up, down, kind = (np.concatenate(v) for v in zip(*E)); say("votes by kind (sheet, next sheet, face)", np.bincount(kind).tolist(), "distance of two sheets, median", round(float(med), 1)); cross = np.full(len(p), -1, np.int64); res = np.ones(len(p), np.float32)
    for n, (x, q) in enumerate(zip(R, rows)):
        if len(q): c_ = x["cross"]; res[q] = x["res"]; cross[q] = np.where(c_ >= 0, seek((n << 20) + np.maximum(c_, 0)), -1)
    np.savez(TMP + "votes.npz", i=i, j=j, d=d, up=up, down=down, kind=kind, turn=turn, rad=rad, z=X[:, 0], at=X, cnt=C, res=res); return dict(turn=turn, rad=rad, at=X, axis=c, hand=hand), cross


def solve(name):
    ""
    import blocks, cuts, exact; V = L.load(TMP + "votes.npz"); n = len(V["turn"])
    if name != "phase": Q = L.load(TMP + "along.npz"); w = np.full(len(Q["i"]), .5, np.float32); V.update(i=np.r_[V["i"], Q["i"]], j=np.r_[V["j"], Q["j"]], d=np.r_[V["d"], Q["d"]], up=np.r_[V["up"], w], down=np.r_[V["down"], w], kind=np.r_[V["kind"], np.full(len(w), 3, np.int8)])
    i, j, d = (V[k].astype(np.int64) for k in "ijd"); up, down = V["up"], V["down"]
    for go in range(3 if name == "again" else 1):
        o = np.argsort(-(np.minimum(up, down) + .01 * (V["kind"] == 2)), kind="stable"); P, start = tree(n, i[o], j[o], d[o]); fixed = np.flatnonzero(P == np.arange(n)); start = num.astype(np.int64) if go else start; E = dict(i=i.astype(np.int32), j=j.astype(np.int32), d=d.astype(np.int8), up=np.maximum(up, .002), down=np.maximum(down, .002), kind=V["kind"], fixed=fixed.astype(np.int32), value=start[fixed].astype(np.int16), nodes=np.int64(n)); part = np.floor((V["z"] - V["z"].min()) / 200).astype(np.int16); G = cuts.Graph(E); num, y, rep = blocks.solve(G, start.astype(np.int32), part, say if not go else (lambda *a: None), int(os.environ.get("THREADS", 2))); c, b = exact.check(G, num, y); r = num[j] - num[i] - d; say(name, go, "COST", c, "LOWER BOUND", b, "proven" if c == b else "NOT PROVEN", "| parts", len(fixed), "largest", int(np.bincount(P).max()), "of", n, "| broken % by kind", {int(q): round(100 * float((r[V["kind"] == q] != 0).mean()), 2) for q in np.unique(V["kind"])})
        if name == "again": w = np.minimum(V["up"], V["down"]); x = lambda v: np.bincount(i, v[0] * w, n) + np.bincount(j, v[1] * w, n); a = x((np.ones(len(i)),) * 2) + 1e-6; bad = x(((r != 0),) * 2) / a; bad = (bad + x((bad[j], bad[i])) / a) / 2; f = np.maximum((1 - bad[i]) * (1 - bad[j]), .05).astype(np.float32) ** 2; up, down = V["up"] * f, V["down"] * f
    np.savez(TMP + f"v_{name}.npz", n=num.astype(np.int16), part=P)
    if name == "again":
        import sure as U; k = V["kind"] != 1; X = U.marks(num, i[k], j[k], d[k], L.NONE); k = ~k; a = np.bincount(i[k], minlength=n) + np.bincount(j[k], minlength=n) + 1e-6; b = (np.bincount(i[k], r[k] != 0, n) + np.bincount(j[k], r[k] != 0, n)) / a; k = V["kind"] == 0; m = np.bincount(i[k], minlength=n) + np.bincount(j[k], minlength=n) + 1.
        for _ in range(2): b = (b + np.bincount(i[k], b[j[k]], n) + np.bincount(j[k], b[i[k]], n)) / m
        np.savez(TMP + "marks3.npz", X=np.c_[X, b, np.log(V["cnt"])].astype(np.float32))


def main():
    if not os.environ.get("READY"): subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numcodecs"]); assert subprocess.run([sys.executable, "-u", "all_heights.py", "world"]).returncode == 0
    T = L.load(TMP + "T.npz"); q = (T["z"] >= Z0) & (T["z"] < Z1); T = {k: v[q] for k, v in T.items()}; p = L.places(T); D, cross = build(T, p); on = cross >= 0; say("crossings with a patch %", round(100 * float(on[T["winding"] >= 58].mean()), 1)); first = subprocess.Popen([sys.executable, "-u", "vote3_main.py", "solve", "phase"])
    if not os.environ.get("NOCUT"):
        g = np.load("patch_piece.npz")["g"].astype(np.int64) if os.path.exists("patch_piece.npz") else L.sheets(D["at"], np.ones(len(D["at"]), bool))[0]; assert len(g) == len(D["at"]); i, j, d, s = L.long_links(dict(winding=D["rad"] / L.DR - D["turn"], turn=D["turn"], z=D["at"][:, 0]), g); np.savez(TMP + "along.npz", i=i, j=j, d=d); say("links along v3's joined sheets", len(i)); np.savez_compressed(OUT + "patch_piece.npz", g=g.astype(np.int32))
    first.wait(); names = ["phase"] + ([] if os.environ.get("NOCUT") else ["both", "again"]); more = [subprocess.Popen([sys.executable, "-u", "vote3_main.py", "solve", x]) for x in names[1:]]; [x.wait() for x in more]
    y = p[:, 1:] - D["axis"]; t = D["hand"] * np.arctan2(y[:, 0], y[:, 1]) / 2 / np.pi % 1; a = T["turn"].astype(float); x = np.exp(2j * np.pi * (t - a)); f = np.angle(x[on].mean()) / 2 / np.pi; rest = (t - a - f + .5) % 1 - .5; say("own angle minus the fit's, less the mean (sharpness, 1/50/99%)", abs(x[on].mean()).round(3), np.percentile(rest[on], (1, 50, 99)).round(3)); H = dict(ray=T["ray"], level=T["level"])
    for nm in names:
        if not os.path.exists(TMP + f"v_{nm}.npz"): continue
        v = L.load(TMP + f"v_{nm}.npz"); c = np.maximum(cross, 0); own = D["turn"][c]; n = v["n"][c] + np.round(own - t) + np.round(t - a - f); H["n_" + nm] = np.where(on, n, L.NONE).astype(np.int16); H["part_" + nm] = np.where(on, v["part"][c], -1).astype(np.int32)
    if os.path.exists(TMP + "marks3.npz"): X = L.load(TMP + "marks3.npz")["X"][np.maximum(cross, 0)]; res = L.load(TMP + "votes.npz")["res"]; H["marks"] = np.where(on[:, None], np.c_[X, res], 0).astype(np.float16)
    np.savez_compressed(OUT + "vote3.npz", **H); half_a(T, H, names); say("DONE")


def half_a(T, H, names):
    ""
    import sure_b as S, ties as B; P = L.load(TMP + "pieces.npz"); sub = np.load("split_first.npz")["sub"]; q = (P["half"] == 0) & (sub[np.minimum(P["part"], len(sub) - 1)] == 0); c, part, m = B.on_piece({k: T[k] for k in ("winding", "turn", "z", "ray")}, {k: v[q] for k, v in P.items()}); q = T["winding"][c] >= 58; c, part, m = c[q], part[q].astype(np.int64), m[q].astype(np.int64); a, b, j = S.pairs(c, m.astype(float), T["z"][c].astype(float), T["winding"][c].astype(float), part, T["turn"][c].astype(float)); w = T["winding"][c[a]]; R = {}
    pub = np.round(T["winding"][c]); H = dict(H, n_published=np.round(T["winding"]).astype(np.int16), part_published=np.zeros(len(T["winding"]), np.int32))
    for nm in names + ["published"]:
        if "n_" + nm not in H: continue
        n, g = H["n_" + nm][c].astype(np.int64), H["part_" + nm][c]; has = (n[a] != L.NONE) & (n[b] != L.NONE) & (g[a] == g[b]); ok = n[b] - n[a] == m[b] - m[a]; R[nm] = {f"{d}, turns {lo}-{hi}": [int(k.sum()), round(100 * float(has[k].mean()), 1), round(100 * float(ok[k & has].mean()), 1)] for e, d in ((1, "3-10 mm"), (2, "1-3 cm"), (3, "over 3 cm")) for lo, hi in ((58, 200), (58, 80), (80, 100), (100, 200)) if (k := (j == e) & (w >= lo) & (w < hi)).any() and (k & has).any()}
        k = j == 2; R[nm]["score"] = round(100 * float((has & ok)[k].mean() - 5 * (has & ~ok)[k].mean()), 2) if k.any() else None; say("HALF A", nm, json.dumps(R[nm]))
    json.dump(R, open(OUT + "half_a.json", "w"), indent=1)


if __name__ == "__main__": solve(sys.argv[2]) if len(sys.argv) > 2 else main()
