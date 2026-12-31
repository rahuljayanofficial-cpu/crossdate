"""Prices for the lower heights."""
import numpy as np

B = dict(dl="lower2_fit.json")


def knots(L): return np.clip(L, -2.5, -1) + 1, np.clip(L, -1, 1), np.clip(L, 1, 4) - 1


def odds(L, Ls, Lm, b):
    ""
    L = np.nan_to_num(L.astype(np.float64), nan=-.8); Lm = Lm.astype(np.float64); near = (Ls - 2.4) / (Lm + 2); e = np.full(len(L), b[0])
    for x, k in zip(b[1:7], (*knots(L), *knots(near))): e += x * k
    return e + b[7] * (Lm < 1)


CELL = (1000., 12, 8.)


def cell(z, turn, w): return (np.floor(z / CELL[0]).astype(np.int64) * CELL[1] + np.floor(turn * CELL[1]).astype(np.int64) % CELL[1]) * 32 + np.clip(np.floor(w / CELL[2]).astype(np.int64), 0, 31)


def rate(num, run, turn, w):
    ""
    k = (np.floor(turn * CELL[1]).astype(np.int64) % CELL[1]) * 32 + np.clip(np.floor(w / CELL[2]).astype(np.int64), 0, 31); a, b = np.bincount(k, num, CELL[1] * 32), np.bincount(k, run, CELL[1] * 32)
    A, S = a.reshape(CELL[1], 32), b.reshape(CELL[1], 32); m = A.sum(0) / np.maximum(S.sum(0), 1); return ((A + 200 * m) / (S + 200)), S


def constants(e, step, run, k, R, double=.022, most=4., weak=1.):
    ""
    weak = np.broadcast_to(np.asarray(weak, np.float64), e.shape)
    u, q = np.unique(k, return_inverse=True); want = R[(u // 32) % CELL[1], u % 32] * np.bincount(q, run, len(u)) - (1 - double) * np.bincount(q, step, len(u)); lo, hi = np.zeros(len(u)), np.full(len(u), most)
    for _ in range(18): c = (lo + hi) / 2; got = np.bincount(q, 1 / (1 + np.exp(-(e + c[q] * weak))), len(u)); hi = np.where(got > want, c, hi); lo = np.where(got > want, lo, c)
    return u, np.where(np.bincount(q, 1 / (1 + np.exp(-e)), len(u)) > want, 0., (lo + hi) / 2), q
