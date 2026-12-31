"""Ties from the hand-checked pieces."""
import numpy as np
from scipy.spatial import cKDTree


def read_pieces(path):
    ""
    with np.load(path) as f:
        return dict(winding=f["w200"].astype(np.float32) / 200, turn=f["a65536"].astype(np.float32) / 65536, z=f["z4"].astype(np.float32) / 3, part=f["piece"].astype(np.int64), turns=f["turns"].astype(np.int32))


def on_piece(table, pieces, dr=14.95, reach=24., most=.15, sure=.35, near=12, part=100_000):
    ""
    w, a, z, r = (np.asarray(table[k]) for k in ("winding", "turn", "z", "ray"))
    place = lambda w, a, z: np.c_[z, (w + a) * dr * np.sin(2 * np.pi * a), (w + a) * dr * np.cos(2 * np.pi * a)].astype(np.float32)
    tree = cKDTree(place(pieces["winding"], pieces["turn"], pieces["z"]), leafsize=32, balanced_tree=False, compact_nodes=False)
    rho = w.astype(np.float64) + a
    step = np.where(r[1:] == r[:-1], np.abs(np.diff(rho) - ((np.diff(a.astype(np.float64)) + .5) % 1 - .5)), np.inf)
    gap = np.minimum(np.r_[np.inf, step], np.r_[step, np.inf])
    gap = np.where(np.isfinite(gap), gap, .8)
    out = ([], [], [])
    for c in range(0, len(w), part):
        e = slice(c, c + part)
        d, q = tree.query(place(w[e], a[e], z[e]), k=near, distance_upper_bound=reach, workers=2)
        i, k = np.nonzero(np.isfinite(d))
        q, d, i = q[i, k], d[i, k], i + c
        da = pieces["turn"][q].astype(np.float64) - a[i]
        da -= np.round(da)
        dw = pieces["winding"][q].astype(np.float64) + pieces["turn"][q] - rho[i] - da
        turns = pieces["turns"][q] - np.round(a[i] + da - pieces["turn"][q]).astype(np.int32)
        ok = np.abs(dw) < .45
        i, d, dw, turns, p = i[ok], d[ok], dw[ok], turns[ok], pieces["part"][q[ok]]
        o = np.lexsort((turns, p, i))
        i, d, dw, turns, p = i[o], d[o], dw[o], turns[o], p[o]
        if not len(i):
            continue
        f = np.flatnonzero(np.r_[True, (np.diff(i) != 0) | (np.diff(p) != 0) | (np.diff(turns) != 0)])
        v = 1 / (d + 3.) ** 2
        off = np.abs(np.add.reduceat(v * dw, f) / np.add.reduceat(v, f))
        ok = (off < most) & (off < sure * gap[i[f]])
        for x, y in zip(out, (i[f], p[f], turns[f])):
            x.append(y[ok])
    return tuple(np.concatenate(x) for x in out)


def ties(table, pieces, dr=14.95, weight=1.5, least=4, **keys):
    ""
    i, p, m = on_piece(table, pieces, dr, **keys)
    o = np.lexsort((np.asarray(table["winding"])[i], p))
    i, p, m = i[o], p[o], m[o]
    st = np.flatnonzero(np.r_[True, np.diff(p) != 0])
    n = np.diff(np.r_[st, len(p)])
    hub = np.repeat(st + n // 2, n)
    k = (np.repeat(n, n) >= least) & (hub != np.arange(len(p))) & (np.abs(m - m[hub]) < 100)
    times = max(int(np.ceil(weight)), 1)
    i, j, d = i[hub][k].astype(np.int32), i[k].astype(np.int32), (m - m[hub])[k].astype(np.int8)
    return np.tile(i, times), np.tile(j, times), np.tile(d, times), np.full(len(i) * times, weight / times, np.float32)
