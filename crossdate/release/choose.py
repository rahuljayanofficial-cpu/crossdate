"""Which crossings the sheets go through: the marked ones (mark.py's rule on the three counts and the voted count), and those of certainty 80.
    python -m crossdate.release.choose --rows held_rows.npz --main n_second.npz --m7 n_m7.npz --heights n_heights.npz --certainty sure_clean_all.npz --vote DIR --out DIR
--vote holds one folder per stretch of heights with its vote.npz (h1 to h7, fresh, slab). Out: clean_whole.npz and clean_<from>.npz (marked), loose_<from>.npz (certainty 80 or marked)."""
import argparse, json, os
from pathlib import Path
import numpy as np
from ..number.mark import marks, NONE

STRETCHES = dict(h1=(7300, 8700), h2=(8500, 9900), h3=(9700, 11100), h4=(10900, 12300), fresh=(12100, 13200), h5=(13000, 14200), h6=(14000, 15200), slab=(15000, 16100), h7=(15900, 17700))
MARK_PARTS = [7300, 9900, 12100, 13500, 14900, 17700]
LOOSE_PARTS = [7300, 9000, 10700, 12100, 13100, 14200, 15400, 17700]


def vote_features(X):
    X = X.astype(np.float64); X[:, 12] *= 4; X[:, 11] /= 5
    return X


def stitch(key, z, vote_dir, weights):
    """the voted count of all stretches in one numbering: each stretch is moved onto the ones before it where they overlap; a crossing takes the stretch in whose middle it lies most"""
    N = len(key); o = np.argsort(key, kind="stable"); ks = key[o]
    n3, nP = np.full(N, NONE, np.int32), np.full(N, NONE, np.int32)
    part = np.full(N, -1, np.int32); v = np.zeros(N, np.float32); far = np.full(N, -1, np.float32); base = 0
    for s, (lo, hi) in STRETCHES.items():
        with np.load(Path(vote_dir) / s / "vote3.npz") as g:
            k = g["ray"].astype(np.int64) * 1024 + g["level"]; j = np.minimum(np.searchsorted(ks, k), N - 1); hit = ks[j] == k; r = o[j[hit]]
            a, ph, p = g["n_again"][hit].astype(np.int32), g["n_phase"][hit].astype(np.int32), g["part_again"][hit].astype(np.int64)
            c = 1 / (1 + np.exp(-vote_features(g["marks"][hit]) @ np.array(weights)))
        u, p = np.unique(p, return_inverse=True); p = p + base; main = np.bincount(p - base).argmax() + base
        both = (n3[r] != NONE) & (a != NONE) & (p == main); txt = "no overlap"
        if both.sum() > 1000:
            d, m = np.unique(n3[r][both] - a[both], return_counts=True); shift = int(d[m.argmax()]); a = np.where(a != NONE, a + shift, a)
            q = both & (ph != NONE) & (nP[r] != NONE); d2, m2 = np.unique(nP[r][q] - ph[q], return_counts=True); ph = np.where(ph != NONE, ph + int(d2[m2.argmax()]), ph)
            old = np.bincount(part[r][both]).argmax(); p = np.where(p == main, old, p)
            txt = f"overlap {both.sum()}, shift {shift} holds for {100 * m.max() / m.sum():.1f}%"
        edge = np.minimum(z[r] - lo, hi - z[r]).astype(np.float32); take = edge > far[r]; w = r[take]
        n3[w], nP[w], part[w], v[w], far[w] = a[take], ph[take], p[take], c[take], edge[take]; base += len(u)
        print(f"{s} {lo}-{hi}: rows {len(r)} | {txt}", flush=True)
    return n3, nP, part, v, far


def main(argv=None):
    q = argparse.ArgumentParser(prog="crossdate.release.choose", description=__doc__.splitlines()[0])
    for name in ("rows", "main", "m7", "heights", "certainty", "vote", "out"):
        q.add_argument(f"--{name}", required=True)
    q.add_argument("--weights", default=os.path.join(os.path.dirname(__file__), "choose_weights.json"))
    a = q.parse_args(argv)
    Q = json.load(open(a.weights))
    with np.load(a.rows) as g:
        T = {k: g[k] for k in ("z", "winding", "turn", "ray", "level")}
    for name, f, key in (("main", a.main, "n"), ("m7", a.m7, "n"), ("heights", a.heights, "n"), ("cert", a.certainty, "sure")):
        with np.load(f) as g:
            assert np.array_equal(g["ray"], T["ray"]) and np.array_equal(g["level"], T["level"]), f"{name} has other rows"
            T[name] = g[key]
    z = T["z"].astype(float)
    n3, nP, part, v, far = stitch(T["ray"].astype(np.int64) * 1024 + T["level"], z, a.vote, Q["vote3"])
    counted = (T["main"] != NONE) & (T["m7"] != NONE) & (T["heights"] != NONE)
    sure = counted & (T["cert"] >= 80) & (T["cert"] != 255)
    cert = T["cert"].astype(float); cert[cert == 255] = 0
    rows = np.flatnonzero((far >= 0) & (T["winding"] >= 57.5)); g = lambda x: x[rows].astype(np.int64)
    on = marks(Q["pair"], Q["threshold"], g(T["main"]), g(T["m7"]), g(T["heights"]), n3[rows].astype(np.int64), part[rows], nP[rows].astype(np.int64), cert[rows] / 100,
               v[rows].astype(float), T["winding"][rows].astype(float), T["turn"][rows].astype(float), z[rows])[0]
    f = rows[on]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    turns = (T["main"] >= 58) & (T["main"] <= 146)

    def put(name, k, certainty):
        np.savez_compressed(out / f"{name}.npz", ray=T["ray"][k], level=T["level"][k], number=T["main"][k].astype(np.int16), certainty=np.full(len(k), certainty, np.uint8))
        print(name, len(k), flush=True)

    marked = f[turns[f]]
    put("clean_whole", marked, 90)
    for lo, hi in zip(MARK_PARTS, MARK_PARTS[1:]):
        put(f"clean_{lo}", marked[(z[marked] >= lo - 200) & (z[marked] < hi + 200)], 90)
    loose = sure.copy(); loose[f] = True; loose &= turns
    for lo, hi in zip(LOOSE_PARTS, LOOSE_PARTS[1:]):
        put(f"loose_{lo}", np.flatnonzero(loose & (z >= lo - 200) & (z < hi + 200)), 80)


if __name__ == "__main__":
    main()
