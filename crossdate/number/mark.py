"""The stricter mark of a crossing: the released sheets' certainty classes rest on it and on the certainty of crossdate.number.certainty.

    on, p, island = marks(w["pair"], w["threshold"], n_main, n_m7, n_heights, n_vote, part_vote, n_published_wraps, certainty, v, winding, turn, z)

The three counts and the voted count give a crossing its numbers; where all have one, a pair model (mark_weights.json) says how likely the number is
right between it and a partner of its own kind 2,000 voxels along the same turn. Marked are those of .89 or more that lie on the island most
frequent in their cell of 1 cm, where that island holds at least 80 percent of them.
"""
import numpy as np

NONE = -9999; DR = 14.95; lg = lambda p: np.log(np.clip(p, .01, .995) / (1 - np.clip(p, .01, .995)))
def mode_near(label, use, w, t, z, cell, winds=1):
    """for every crossing: the label most frequent among the used ones of its cell (arc x height x winding, voxels), its share there, and how many there are"""
    r = np.maximum(w, 1) * DR; c = np.stack([np.floor(w / winds), np.floor(t * np.maximum(1, np.rint(2 * np.pi * r / cell))), np.floor(z / cell)], 1).astype(np.int64); k = (c[:, 0] << 40) | (c[:, 1] << 20) | c[:, 2]; u, ci = np.unique(k, return_inverse=True); lu, li = np.unique(label, return_inverse=True); pair = ci[use] * len(lu) + li[use]; q, n = np.unique(pair, return_counts=True); o = np.lexsort((n, q // len(lu))); q, n = q[o], n[o]; last = np.flatnonzero(np.r_[np.diff(q // len(lu)) != 0, True]) if len(q) else np.zeros(0, int); best = np.full(len(u), -1); share = np.zeros(len(u)); total = np.bincount(ci[use], minlength=len(u)); best[q[last] // len(lu)] = q[last] % len(lu); share[q[last] // len(lu)] = n[last]; return (best[ci] == li) & (best[ci] >= 0), share[ci] / np.maximum(total[ci], 1), total[ci]
def marks(b, thr, nA, nM, nF, n3, part3, nP, s, v, w, t, z, far=2000., cell=1042., share=.8, winds=1):
    """b: mark_weights.json's pair weights. Returns the mark, the certainty of a crossing with one of its own kind `far` voxels away, and its island (equal: numbers may be compared)"""
    ok = (nA != NONE) & (nM != NONE) & (nF != NONE) & (n3 != NONE); isl = np.where(ok, (part3.astype(np.int64) << 20) + (nA.astype(np.int64) - n3 + 5000), -1); near = lambda n: np.where(ok, nA.astype(np.int64) - n, 0)
    f = [mode_near(near(n), ok, w, t, z, cell, winds)[0].astype(float) for n in (nM, nF, nP)]
    p = np.zeros(len(w)); b = np.asarray(b)
    for c in range(0, len(w), 1_000_000):                                                                     # in parts of a million rows: the table of the ten marks for all rows at once takes 0.7 GB
        e = slice(c, c + 1_000_000); F = np.stack([np.ones(len(w[e])), lg(s[e]), lg(s[e]), lg(v[e]), lg(v[e]), *(x[e] for x in f), np.full(len(w[e]), np.log(far / 1000)), (w[e] - 80) / 20], 1); p[e] = np.where(ok[e], 1 / (1 + np.exp(-F @ b)), 0)
    del f
    on = p >= thr; same, sh, _ = mode_near(isl, on, w, t, z, cell, winds); return on & same & (sh >= share), p, isl
