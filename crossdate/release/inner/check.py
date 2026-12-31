"""How the inner numbers are read against the left-out pieces."""
import glob, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
def pairs(i, m, z, w, p, turn, seed=24):
    ""
    along = turn + m; o = np.argsort(p, kind="stable"); st = np.r_[np.flatnonzero(np.r_[True, np.diff(p[o]) != 0]), len(o)]; r = np.random.default_rng(seed); A, B, J = [], [], []
    for s, e in zip(st[:-1], st[1:]):
        if e - s < 3: continue
        c = 20000 if e - s > 150 else (e - s) ** 2; x, y = o[r.integers(s, e, c)], o[r.integers(s, e, c)]; t = x != y; x, y = x[t], y[t]; j = np.digitize(np.hypot((along[x] - along[y]) * np.pi * (w[x] + w[y]) * 14.95, z[x] - z[y]), (300, 1000, 3000))
        for q in range(4): f = np.flatnonzero(j == q)[:400]; A.append(x[f]); B.append(y[f]); J.append(j[f])
    return np.concatenate(A), np.concatenate(B), np.concatenate(J)

with np.load(H + "crossings.npz") as g: C = {k: g[k] for k in ("z", "y", "x", "ray", "level", "number", "offset_m7", "offset_heights", "certainty", "turn")}
with np.load(H + "check/half_b.npz") as g: D = {k: g[k] for k in g.files}
assert (C["certainty"] >= 80).all()
key = C["ray"].astype(np.int64) * 1024 + C["level"]; assert (np.diff(key) > 0).all(), "crossings.npz: not sorted by ray and level, or a crossing twice"
mine = D["ray"].astype(np.int64) * 1024 + D["level"]; at = np.minimum(np.searchsorted(key, mine), len(key) - 1); listed = key[at] == mine
m, part = D["m"].astype(np.int64), D["piece"].astype(np.int64); P = D["published"].astype(float);
turn = D["turn"].astype(float)
u = np.unique(part); b1 = dict(zip(u.tolist(), (np.random.default_rng(77).random(len(u)) < .5).tolist())); inb1 = np.array([b1[p] for p in part.tolist()])
o = np.lexsort((D["published"], D["ray"])); r = D["ray"][o]; X, Y = [], []
for k in range(1, 25): s_ = np.flatnonzero(r[k:] == r[:-k]); X.append(o[s_]); Y.append(o[s_ + k])
RAY_A, RAY_B = np.concatenate(X), np.concatenate(Y)

def reading(N, counted, listed, om, of):
    ""
    R = {}
    q = np.flatnonzero(counted); a, b, j = pairs(q, m[q].astype(float), D["z"][q].astype(float), D["w"][q].astype(float), part[q], turn[q]); a, b = q[a], q[b]
    def sure(a, b): return listed[a] & listed[b] & (om[a] == om[b]) & (of[a] == of[b])
    def interval(k, right):
        pc = np.unique(part[a[k]], return_inverse=True)[1]; M = pc.max() + 1; r = np.random.default_rng(3).integers(0, M, (600, M)); x, c = np.bincount(pc, right[k], M), np.bincount(pc, minlength=M); z = 100 * x[r].sum(1) / c[r].sum(1)
        return [round(100 * float(right[k].mean()), 2), round(float(np.percentile(z, 5)), 2), round(float(np.percentile(z, 95)), 2), int(k.sum()), int(M)]
    ours = (N[b] - N[a]) == (m[b] - m[a]); theirs = np.rint(P[b] - P[a]) == (m[b] - m[a]); g = sure(a, b)
    for half, hn in ((None, "B"), (True, "B1"), (False, "B2")):
        for e, en in ((1, "3 to 10 mm"), (2, "1 to 3 cm"), (3, "over 3 cm")):
            t = (j == e) if half is None else (j == e) & (inb1[a] == half); k = t & g
            R[f"{hn} {en}"] = dict(answered=round(100 * float(k.sum() / t.sum()), 2), ours=interval(k, ours), published=interval(k, theirs))
    a, b = RAY_A, RAY_B; t = (part[a] != part[b]) & counted[a] & counted[b]; a, b = a[t], b[t]; f = part[a] > part[b]; a, b = np.where(f, b, a), np.where(f, a, b)
    st = np.abs(N[b] - N[a]); t = (st >= 1) & (st <= 5); a, b = a[t], b[t]
    key2 = part[a] * 1_000_000 + part[b]; p = np.random.default_rng(5).permutation(len(key2)); p = p[np.argsort(key2[p], kind="stable")]; a, b, key2 = a[p], b[p], key2[p]; g = sure(a, b)
    def off(rel):
        uu, s0, c = np.unique(key2[g], return_index=True, return_counts=True); idx = np.flatnonzero(g); rank = np.arange(len(idx)) - np.repeat(s0, c); keep = idx[np.repeat(c >= 20, c) & (rank < 60)]
        k, v = key2[keep], rel[keep]; un, inv, cc = np.unique(k, return_inverse=True, return_counts=True); v = v - v.min(); w = v.max() + 1; x, y = np.unique(inv * w + v, return_counts=True); best = np.zeros(len(un), int); np.maximum.at(best, x // w, y)
        return [round(100 * float((cc - best).sum() / cc.sum()), 3), int(cc.sum()), int(len(un))]
    def off_place(x):
        ""
        uu, s0, c = np.unique(key2[g], return_index=True, return_counts=True); idx = np.flatnonzero(g); rank = np.arange(len(idx)) - np.repeat(s0, c); keep = idx[np.repeat(c >= 20, c) & (rank < 60)]
        un, inv, cc = np.unique(key2[keep], return_inverse=True, return_counts=True); v = x[keep]; o = np.lexsort((v, inv)); s = np.r_[0, np.cumsum(cc)[:-1]]; bad = np.abs(v - v[o][s + (cc - 1) // 2][inv]) > .5 + 1e-6
        return [round(100 * float(bad.mean()), 3), int(len(v)), int(len(un))]
    R["across 1 to 5 sheets"] = dict(answered=round(100 * float(g.mean()), 2), ours_off=off((N[b] - m[b]) - (N[a] - m[a])), published_off=off_place(P[b] - P[a] - (m[b] - m[a])))
    return R

n_, m7_, h_, c_ = (D[k].astype(np.int64) for k in ("clean_number", "clean_m7", "clean_heights", "clean_certainty"))
counted_ = (n_ != -9999) & (m7_ != -9999) & (h_ != -9999)
clean = reading(n_, counted_, counted_ & (c_ >= 80) & (c_ != 255), m7_ - n_, h_ - n_)
N = D["number"].astype(np.int64); N[listed] = C["number"][at[listed]]
R = dict(clean=clean, released_flattered=reading(N, D["counted"], listed, np.where(listed, C["offset_m7"][at], 0), np.where(listed, C["offset_heights"][at], 0)))

xyz = np.round(np.stack([C["x"], C["y"], C["z"]], 1).astype(float), 2); order = np.argsort(xyz[:, 0], kind="stable"); xs = xyz[order, 0]
bad = npts = 0
for path in sorted(glob.glob(H + "fit/*.json")):
    for col in json.load(open(path))["collections"].values():
        pts = list(col["points"].values()); rows = []
        for pt in pts:
            lo, hi = np.searchsorted(xs, pt["p"][0] - .005), np.searchsorted(xs, pt["p"][0] + .005); c = order[lo:hi]; c = c[np.abs(xyz[c] - pt["p"]).max(1) < .02] if len(c) else c
            rows.append(int(c[0]) if len(c) else -1)
        npts += len(pts); rows = np.array(rows)
        if (rows < 0).any(): bad += len(pts); continue
        d = turn_s = C["turn"][rows].astype(float) - float(C["turn"][rows[0]]); seam = np.rint(d - ((d + .5) % 1 - .5))
        want = C["number"][rows].astype(float) + seam; got = np.array([pt["wind_a"] for pt in pts])
        same = (C["offset_m7"][rows] == C["offset_m7"][rows[0]]) & (C["offset_heights"][rows] == C["offset_heights"][rows[0]])
        bad += int(((got - got[0]) != (want - want[0])).sum() + (~same).sum())

NOTED = {"B 3 to 10 mm": (97.2, 47), "B 1 to 3 cm": (95.5, 41), "B over 3 cm": (80.6, 13), "across 1 to 5 sheets": (1.23, 76)}
missed = []
print("Clean reading, half B whole (same recipe made without the judging pieces; easy pieces weigh more, pairs are drawn first):")
for k, (value, answered) in NOTED.items():
    v = clean[k]; got = v["ours_off"][0] if "ours_off" in v else v["ours"][0]; pub = v["published_off"][0] if "ours_off" in v else v["published"][0]
    interval = "" if "ours_off" in v else f" ({v['ours'][1]:.1f} to {v['ours'][2]:.1f})"
    ok = abs(got - value) <= .1 and abs(v["answered"] - answered) <= .5; missed += [] if ok else [k]
    print(f"  {k:22s} {'off' if 'ours_off' in v else 'right'} {got:6.2f}{interval}  answered {v['answered']:5.1f}%  | noted {value} / {answered}: {'ok' if ok else 'DIFFERS'} | published unrolling, same pairs {pub:.2f}")
print(f"json files: {npts:,} points, {bad} disagree with crossings.npz")
if "--record" in sys.argv:
    json.dump(R, open(H + "expected.json", "w"), indent=1); print("recorded in expected.json"); sys.exit(1 if missed or bad else 0)
E = json.load(open(H + "expected.json")); diff = [f"{part_}: {k}" for part_ in E for k in E[part_] if E[part_][k] != R.get(part_, {}).get(k)]
if diff or bad or missed: print("FAILED:", "differs from expected.json in " + ", ".join(diff) if diff else "", f"| {bad} json points disagree" if bad else "", f"| clean reading not reproduced: {missed}" if missed else ""); sys.exit(1)
print("passed: clean reading reproduced, every figure as recorded, json files agree with crossings.npz")
