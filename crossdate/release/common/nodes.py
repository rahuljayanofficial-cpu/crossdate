"""One more node for every sheet that v3 sees in a block."""
import numpy as np


def sheet_nodes(row, block, phi, turn, n_crossings, numbers, weight=2., near=((.2, 1.), (.3, .5), (.4, .2)), least=3):
    row = np.asarray(row); u, b = np.unique(np.asarray(block), return_inverse=True); n = len(u); p = np.asarray(phi, np.float64); a = np.asarray(turn, np.float64)[row]
    mean = lambda x: np.angle(np.bincount(b, np.cos(2 * np.pi * x), n) + 1j * np.bincount(b, np.sin(2 * np.pi * x), n)) / (2 * np.pi)
    x = p - mean(p)[b]; k = np.round(x); f = np.abs(x - k); low = np.full(n, np.inf); np.minimum.at(low, b, k); k -= low[b]; shift = np.round(mean(a)[b] - a)
    w = np.select([f < q for q, _ in near], [v for _, v in near], 0.) * weight; key = b.astype(np.int64) * 256 + k.astype(np.int64); good = (w > 0) & (k < 256); un, c = np.unique(key[good], return_inverse=True); many = np.bincount(c) >= least; keep = np.flatnonzero(good)[many[c]]
    un, c = np.unique(key[keep], return_inverse=True); row, d, w = row[keep].astype(np.int32), shift[keep].astype(np.int8), w[keep].astype(np.float32); v = np.asarray(numbers)[row] - d; o = np.lexsort((v, c)); first = np.searchsorted(c[o], np.arange(len(un))); start = np.r_[np.asarray(numbers), v[o][first + np.bincount(c) // 2]].astype(np.int32)
    return (n_crossings + c).astype(np.int32), row, d, w, n_crossings + len(un), start


if __name__ == '__main__':
    import os, sys; H = os.path.dirname(os.path.abspath(__file__)) + '/'; sys.path.insert(0, H); import phi_lib, star; R, Q, V, C, _ = phi_lib.load(); T = np.load(H + '../../../whole/dl/table_m7.npz'); row = np.load(H + '../held.npz')['row']; n0 = len(row); num = np.load(H + 'dl/tune_sh2_s20.npz')['n'].astype(np.int32); i, j, d, w, m, st = sheet_nodes(R, Q, V, T['turn'][row], n0, num); print('nodes', m - n0, 'edges', len(i), 'sum', w.sum(), 'broken by the numbers of sh2_s20 %', round(100 * float((st[j] - st[i] != d).mean()), 2)); sgn = np.where(np.random.default_rng(0).random(len(C)) < .5, -1, 1); i2, j2, d2, w2, m2, _ = sheet_nodes(R, Q, V * sgn[Q] + 7.3 * Q, T['turn'][row], n0, num); print('the same with free signs and offsets:', m2 == m, bool((np.sort(j2) == np.sort(j)).all()), len(i2) == len(i))
