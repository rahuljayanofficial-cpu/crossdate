"""Fit of the certainty curve: every crossing on a left-out hand-checked piece is judged with weights that never saw its piece (five parts by lot, whole pieces); then the weights on all of them (sure_weights.json).
    python -m crossdate.release.certainty.fit_weights --half-b .. --solution .. --marks .. --rows .. --out .."""
import json, os, sys, numpy as np; from ..common import sure as U; NONE = -9999; LOW, HIGH = -1e9, 1e9; BANDS = [LOW, 11500., 14754., HIGH]; CLASSES = ((.98, 1.01), (.95, .98), (.9, .95), (.8, .9), (.7, .8), (.5, .7), (0, .5))


def rising(p, y):
    """the rising curve nearest to the shares of right numbers (pool adjacent violators), as a function"""
    x, k = np.unique(np.round(p, 3), return_inverse=True); c, d, B = np.bincount(k).astype(float), np.bincount(k, y), []
    for e, r, v in zip(d, c, x):
        B.append([e, r, v * r])
        while len(B) > 1 and B[-2][0] / B[-2][1] >= B[-1][0] / B[-1][1]: t = B.pop(); B[-1] = [B[-1][q] + t[q] for q in range(3)]
    at, to = np.array([b[2] / b[1] for b in B]), np.array([b[0] / b[1] for b in B]); return lambda q: np.interp(q, at, to)


def pairs(i, m, z, w, p, turn, seed=24):
    """at most 400 pairs of crossings a piece and distance (under 3 mm, 3 to 10 mm, 1 to 3 cm, over 3 cm), every pair as its two rows in the given lists"""
    along = turn + m; o = np.argsort(p, kind="stable"); st = np.r_[np.flatnonzero(np.r_[True, np.diff(p[o]) != 0]), len(o)]; r = np.random.default_rng(seed); A, B, J = [], [], []
    for s, e in zip(st[:-1], st[1:]):
        if e - s < 3: continue
        c = 20000 if e - s > 150 else (e - s) ** 2; x, y = o[r.integers(s, e, c)], o[r.integers(s, e, c)]; t = x != y; x, y = x[t], y[t]; j = np.digitize(np.hypot((along[x] - along[y]) * np.pi * (w[x] + w[y]) * 14.95, z[x] - z[y]), (300, 1000, 3000))
        for q in range(4): f = np.flatnonzero(j == q)[:400]; A.append(x[f]); B.append(y[f]); J.append(j[f])
    return (np.concatenate(v) for v in (A, B, J))


def choose(F, h, n, row, cert, D):
    """c by the rule of 13:09"""
    at = np.minimum(np.searchsorted(row, D["i"]), len(row) - 1); q = (row[at] == D["i"]) & (n[D["i"]] != NONE); q[q] &= cert[at[q]] < 200; i, m, z, w, s = D["i"][q], D["m"][q].astype(float), D["z"][q].astype(float), D["w"][q].astype(float), cert[at[q]]; p = np.unique(D["part"][q], return_inverse=True)[1]; N = int(p.max()) + 1; v = n[i] - m; W = np.stack([np.bincount(np.random.default_rng(300 + k).integers(0, N, N), minlength=N) for k in range(2000)]).astype(np.float32); R, chosen = {}, None; print("\n| c | share of half B's crossings | 1 to 3 cm: pairs, pieces | agree, % (5 to 95%) | over 3 cm: pairs, pieces | agree, % |\n|---|---|---|---|---|---|")
    for c in (0, 80, 90, 95, 98):
        k = np.flatnonzero(s >= c); a, b, j = pairs(i[k], m[k], z[k], w[k], p[k], h["turn"][i[k]].astype(float)); o = []
        for e in (2, 3): g = j == e; pa = p[k][a[g]]; ok = v[k][a[g]] == v[k][b[g]]; d, y = np.bincount(pa, minlength=N).astype(np.float32), np.bincount(pa, ok, N).astype(np.float32); lo, hi = np.percentile(100 * (W @ y) / np.maximum(W @ d, 1), (5, 95)); o.append((int(g.sum()), int((d > 0).sum()), 100 * float(ok.mean()) if g.any() else 0., float(lo), float(hi)))
        R[c] = dict(share=float(len(k) / len(s)), one_to_three=o[0], over=o[1]); print(f"| {c or 'all'} | {100 * len(k) / len(s):.1f}% | {o[0][0]:,}, {o[0][1]} | {o[0][2]:.1f} ({o[0][3]:.1f} to {o[0][4]:.1f}) | {o[1][0]:,}, {o[1][1]} | {o[1][2]:.1f} ({o[1][3]:.1f} to {o[1][4]:.1f}) |")
        if c and chosen is None and o[0][2] >= 95 and o[0][3] >= 93: chosen = c
    print("c =", chosen); json.dump(dict(c=chosen, table=R), open(F + "c.json", "w"), indent=1)


def main(F, D, g, M, h_):
    """F: folder for the results; D: crossings on half B (rows i, part, m, z, w); g: the solution (ray, level, n); M: marks of the rows; h_: ray, level, turn of the held rows"""
    n = g["n"].astype(np.int64); assert (h_["ray"] == g["ray"]).all() and (h_["level"] == g["level"]).all(); row, X = M["row"], M["marks"].astype(np.float32); at = np.minimum(np.searchsorted(row, D["i"]), len(row) - 1); ok = (row[at] == D["i"]) & (n[D["i"]] != NONE); i, m, z, at = D["i"][ok], D["m"][ok], D["z"][ok], at[ok]; p = np.unique(D["part"][ok], return_inverse=True)[1].astype(np.int64); print("crossings on half B", len(D["i"]), "with marks and a number", len(i))
    v = n[i] - m; u, iv, cnt = np.unique(p * 4096 + v + 2048, return_inverse=True, return_counts=True); o = np.lexsort((cnt, u // 4096)); last = np.r_[np.flatnonzero(np.diff(u[o] // 4096)), len(o) - 1]; best = np.zeros(int(p.max()) + 1, np.int64); best[u[o][last] // 4096] = u[o][last] % 4096 - 2048; N = len(best); keep = np.bincount(p)[p] >= 3; y, p, z, at = (v == best[p])[keep].astype(float), p[keep], z[keep], at[keep]; x = X[at]
    lot = np.random.default_rng(12).integers(0, 5, N); fold = lot[p]; band = np.digitize(z, BANDS[1:-1]); P = {k: np.zeros(len(y)) for k in "ABC"}; every = {k: np.zeros(len(row), np.float64) for k in "ABC"}; many = np.zeros(len(row)); floors = []
    for q in range(5):
        t, e = fold != q, fold == q; w, c = U.fit(x[t], y[t]); A = [U.fit(x[t & (band == h)], y[t & (band == h)], w, c)[0] for h in range(3)]; B = [U.fit(x[t & (band == h)], y[t & (band == h)], w) for h in range(3)]; ba = [dict(low=BANDS[h], high=BANDS[h + 1], weights=A[h]) for h in range(3)]; pa = U.sure(x, z, ba, c); pb = np.select([band == h for h in range(3)], [U.curve(x, B[h][0], B[h][1]) for h in range(3)]); pc = pa.copy()
        for s in (z < 12000, z >= 12000): pc[s] = rising(pa[t & s], y[t & s])(pa[s])
        for k, v in zip("ABC", (pa, pb, pc)): P[k][e] = v[e]; np.add.at(every[k], at[e], v[e])
        np.add.at(many, at[e], 1); floors.append((round(float(c), 3), [round(float(b[1]), 3) for b in B])); print("part", q, "floor: common, by band", floors[-1], flush=True)
    W = np.stack([np.bincount(np.random.default_rng(60 + k).integers(0, N, N), minlength=N) for k in range(500)]).astype(np.float32); R = dict(floors=floors)
    print(f"\ncrossings {len(y):,} on {len(np.unique(p)):,} pieces, right {100 * y.mean():.2f}%")
    for k in "ABC":
        q = P[k]; R[k] = []; worst = 0; bad = []; print(f"\n**{k}** (surprise {float(-np.where(y > .5, np.log(np.clip(q, 1e-6, 1)), np.log(np.clip(1 - q, 1e-6, 1))).mean()):.4f})\n\n| certainty | under 12,000: share, pieces, foreseen / right (5 to 95%) | 12,000 and up |\n|---|---|---|")
        for lo, hi in CLASSES:
            o = []
            for nm, s in (("under", z < 12000), ("up", z >= 12000)):
                r = s & (q >= lo) & (q < hi); a, b = np.bincount(p[r], minlength=N).astype(np.float32), np.bincount(p[r], y[r], N).astype(np.float32); pcs = int((a > 0).sum())
                if r.sum() < 1000 or pcs < 50: o.append(f"{int(r.sum())} crossings, {pcs} pieces"); continue
                f, g_ = 100 * q[r].mean(), 100 * y[r].mean(); e = np.percentile(100 * (W @ b) / np.maximum(W @ a, 1), (5, 95)); off = f - g_; verdict = "" if abs(off) <= 2 else " **not decided**" if e[0] <= f <= e[1] else " **OFF**"; R[k].append([lo, nm, float(r.sum() / s.sum()), pcs, float(f), float(g_), float(e[0]), float(e[1])]); o.append(f"{100 * r.sum() / s.sum():.1f}%, {pcs}, {f:.1f} / {g_:.1f} ({e[0]:.1f} to {e[1]:.1f}){verdict}"); bad += [verdict] if verdict else []
            print(f"| {100 * lo:.0f} to {100 * min(hi, 1):.0f} | " + " | ".join(o) + " |")
        print(f"cells off by more than 2 points: {len(bad)}, of them clearly off: {sum('OFF' in b for b in bad)} ->", "PASSED" if not bad else "not passed", flush=True)
        np.save(F + f"cross_{k}.npy", np.where(many > 0, 100 * every[k] / np.maximum(many, 1), 255).astype(np.float32))
    json.dump(R, open(F + "cross.json", "w"), indent=1)
    w, c = U.fit(x, y); ba = [dict(low=BANDS[h], high=BANDS[h + 1], weights=U.fit(x[band == h], y[band == h], w, c)[0].tolist()) for h in range(3)]; json.dump(dict(marks=U.NAMES, floor=float(c), bands=ba, common=w.tolist(), made_from="half B of the voting pieces, solution with half A only"), open(F + "sure_weights.json", "w"), indent=1); print("floor", round(float(c), 4))
    choose(F, h_, n, M["row"], np.load(F + "cross_A.npy"), D)


if __name__ == "__main__":
    import argparse
    q = argparse.ArgumentParser(prog="crossdate.release.certainty.fit_weights", description="Fit the certainty curve on the half of the hand-checked pieces that the solution never saw.")
    for name, text in (("half-b", "crossings on the left-out pieces: rows i, part, m, z, w"), ("solution", "n_second.npz of the main count"), ("marks", "marks_b.npz: row, marks"), ("rows", "ray, level, turn of every row"), ("out", "folder for the results")):
        q.add_argument(f"--{name}", required=True, help=text)
    a = q.parse_args(); F = a.out.rstrip("/\\") + "/"; os.makedirs(F, exist_ok=True)
    main(F, dict(np.load(a.half_b)), np.load(a.solution), np.load(a.marks), np.load(a.rows))
