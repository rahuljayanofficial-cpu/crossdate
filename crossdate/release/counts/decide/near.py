"""Nearness of crossings."""
import numba as nb, numpy as np


@nb.njit(parallel=True)
def near_odds(off, piece, start, to, odds):
    ""
    n = len(piece); total, many = np.zeros(n, np.float32), np.zeros(n, np.int16)
    for r in nb.prange(len(off) - 1):
        for i in range(off[r] + 1, off[r + 1]):
            for x in range(start[i], start[i + 1]):
                for y in range(start[i - 1], start[i]):
                    p, q = to[x], to[y]
                    if piece[p] != piece[q] or abs(p - q) != 1: continue
                    v = odds[max(p, q)]
                    if v == v: total[i] += v; many[i] += 1
    return total, many
