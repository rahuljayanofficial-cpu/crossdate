"""Which sheets lie around a place in the scan, and how far off is each? Read from the crossings of all rays that pass within 1.7 mm.

Crossings with one number lie on one sheet. The way across the sheets is the one in which the crossings of one number spread least. A smooth surface is
then laid through the crossings of every number, the near ones with more weight, and the distance of a sheet is the distance of that surface.

Crossings less than 0.1 mm beside the place have no say. The published map, which gave the crossings their windings, has needles a few voxels wide at
some places, and a place inside one would only hear what the needle says.

A number holds for a whole turn, from angle 0 to angle 0. A crossing at 0.98 of a turn with number 60 lies on the same sheet as one at 0.02 with
number 61. So every number is said as it reads from the angle of the place that asks.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from ..number.crossings import NONE

NEAR, FAR = 10.4, 177.0                                        # voxels of 9.6 um: crossings from 0.1 mm (along the sheets) to 1.7 mm are asked
SIDE = 70.0                                                    # voxels along the sheets: a crossing at this distance weighs 1/e
REACH = 40.0                                                   # voxels: sheets farther off than this aren't looked at
RIDGE = 0.02                                                   # holds the surface flat where there are few crossings


@nb.njit(cache=True)
def _directions(c):
    """Eigenvectors of a symmetric 3 x 3 matrix as columns, the one with the smallest value first (Jacobi's method)."""
    a, v = c.copy(), np.eye(3)
    for _ in range(30):
        p, q, big = 0, 1, abs(a[0, 1])
        if abs(a[0, 2]) > big:
            p, q, big = 0, 2, abs(a[0, 2])
        if abs(a[1, 2]) > big:
            p, q, big = 1, 2, abs(a[1, 2])
        if big < 1e-12 * (abs(a[0, 0]) + abs(a[1, 1]) + abs(a[2, 2]) + 1e-30):
            break
        h = (a[q, q] - a[p, p]) / (2 * a[p, q])
        t = (1.0 if h >= 0 else -1.0) / (abs(h) + math.sqrt(h * h + 1))
        c_ = 1 / math.sqrt(t * t + 1)
        s = t * c_
        for k in range(3):
            x, y = a[k, p], a[k, q]
            a[k, p], a[k, q] = c_ * x - s * y, s * x + c_ * y
        for k in range(3):
            x, y = a[p, k], a[q, k]
            a[p, k], a[q, k] = c_ * x - s * y, s * x + c_ * y
        for k in range(3):
            x, y = v[k, p], v[k, q]
            v[k, p], v[k, q] = c_ * x - s * y, s * x + c_ * y
    return v[:, np.argsort(np.array([a[0, 0], a[1, 1], a[2, 2]]))]


@nb.njit(cache=True)
def _solve(a, b):
    """a c = b for a small positive definite matrix (Cholesky). Overwrites both."""
    n = len(b)
    for j in range(n):
        for k in range(j):
            a[j, j] -= a[j, k] * a[j, k]
        a[j, j] = math.sqrt(max(a[j, j], 1e-14))
        for i in range(j + 1, n):
            for k in range(j):
                a[i, j] -= a[i, k] * a[j, k]
            a[i, j] /= a[j, j]
    for i in range(n):
        for k in range(i):
            b[i] -= a[i, k] * b[k]
        b[i] /= a[i, i]
    for i in range(n - 1, -1, -1):
        for k in range(i + 1, n):
            b[i] -= a[k, i] * b[k]
        b[i] /= a[i, i]
    return b


@nb.njit(cache=True)
def _within(x, place, start, low, shape):
    """The crossings within FAR of x. They lie cell by cell, so three cells next to each other are one piece."""
    c = [int((x[k] - low[k]) // FAR) for k in range(3)]
    out, m = np.empty(4096, np.int64), 0
    x0, x1, x2, far = x[0], x[1], x[2], FAR * FAR
    k0, k1 = max(c[2] - 1, 0), min(c[2] + 2, shape[2])
    if k1 <= k0:
        return out[:0]
    for i in range(max(c[0] - 1, 0), min(c[0] + 2, shape[0])):
        for j in range(max(c[1] - 1, 0), min(c[1] + 2, shape[1])):
            q = (i * shape[1] + j) * shape[2]
            a, b = start[q + k0], start[q + k1]
            if m + b - a > len(out):
                more = np.empty(2 * (m + b - a), np.int64)
                more[:m] = out[:m]
                out = more
            for s in range(a, b):
                d = (place[s, 0] - x0) ** 2 + (place[s, 1] - x1) ** 2 + (place[s, 2] - x2) ** 2
                out[m] = s
                m += 1 if d < far else 0
    return out[:m]


@nb.njit(cache=True)
def _frame(r, v):
    """Across the sheets, and two ways along them: from how the crossings of every number spread about their middle. And how many crossings had a say."""
    a = v.min()
    n = v.max() - a + 1
    count, middle, c, many = np.zeros(n), np.zeros((n, 3)), np.zeros((3, 3)), 0
    for i in range(len(v)):
        count[v[i] - a] += 1
        for k in range(3):
            middle[v[i] - a, k] += r[i, k]
    for i in range(len(v)):
        g = v[i] - a
        if count[g] >= 8:
            many += 1
            e0, e1, e2 = r[i, 0] - middle[g, 0] / count[g], r[i, 1] - middle[g, 1] / count[g], r[i, 2] - middle[g, 2] / count[g]
            c[0, 0] += e0 * e0
            c[0, 1] += e0 * e1
            c[0, 2] += e0 * e2
            c[1, 1] += e1 * e1
            c[1, 2] += e1 * e2
            c[2, 2] += e2 * e2
    c[1, 0], c[2, 0], c[2, 1] = c[0, 1], c[0, 2], c[1, 2]
    return _directions(c), many


@nb.njit(cache=True)
def _height(p, q, h, base):
    """Height at p = q = 0 of a surface h(p, q), bent once in every direction, through crossings with these weights. Those far off it lose their weight."""
    w, c = base.copy(), np.zeros(6)
    g, a, b = np.empty(6), np.empty((6, 6)), np.empty(6)
    for _ in range(5):
        a[:] = 0.0
        b[:] = 0.0
        for i in range(len(h)):
            if w[i] <= 0:
                continue
            g[0], g[1], g[2], g[3], g[4], g[5] = 1.0, p[i], q[i], p[i] * p[i], p[i] * q[i], q[i] * q[i]
            for j in range(6):
                b[j] += w[i] * g[j] * h[i]
                for k in range(j + 1):
                    a[j, k] += w[i] * g[j] * g[k]
        a[0, 0] += 1e-9
        for j in range(1, 6):
            a[j, j] += RIDGE * (0.01 if j < 3 else 1.0) + 1e-9
        c = _solve(a, b)
        for i in range(len(h)):
            e = h[i] - (c[0] + p[i] * c[1] + q[i] * c[2] + p[i] * p[i] * c[3] + p[i] * q[i] * c[4] + q[i] * q[i] * c[5])
            w[i] = base[i] / (1 + (e / 3) ** 2)
    return c[0]


@nb.njit(cache=True)
def _around(x, turn, place, angle, number, start, low, shape):
    """The crossings around x as they look from there: which, their numbers, height across the sheets, place along them (0.96 mm), weight."""
    ids, k, none = _within(x, place, start, low, shape), 0, np.empty(0)
    for i in ids:
        if number[i] > NONE:
            ids[k] = i
            k += 1
    ids = ids[:k]
    r, v = np.empty((k, 3)), np.empty(k, np.int64)
    for i in range(k):
        v[i] = number[ids[i]] + int(np.round(angle[ids[i]] - turn))
        for j in range(3):
            r[i, j] = place[ids[i], j] - x[j]
    if k < 8:
        return ids, v, none, none, none, none
    e, many = _frame(r, v)
    if many < 8:
        return ids, v, none, none, none, none
    h, p, q = r @ np.ascontiguousarray(e[:, 0]), r @ np.ascontiguousarray(e[:, 2]) / 100, r @ np.ascontiguousarray(e[:, 1]) / 100
    if ((v - v.mean()) * (h - h.mean())).sum() < 0:                        # numbers rise outwards
        h = -h
    s = np.hypot(p, q) * 100
    return ids, v, h, p, q, np.where(s > NEAR, np.exp(-(s / SIDE) ** 2), 0.0)


@nb.njit(cache=True)
def _winding(ids, h, b, winding, angle, turn):
    """The published winding at the place: a line through the windings of the crossings against their height. Those far off it lose their weight."""
    o, t = np.empty(len(ids)), b * np.exp(-(h / 30) ** 2)
    for k in range(len(ids)):
        o[k] = winding[ids[k]] + np.round(angle[ids[k]] - turn)
    u, a0 = t.copy(), 0.0
    if u.sum() <= 0.3:
        return np.nan
    for _ in range(6):
        s, mh, mo = u.sum() + 1e-12, (u * h).sum(), (u * o).sum()
        mh /= s
        mo /= s
        a1 = (u * (h - mh) * (o - mo)).sum() / ((u * (h - mh) ** 2).sum() + 1.0)
        a0 = mo - a1 * mh
        u = t / (1 + ((o - a0 - a1 * h) / 0.3) ** 2)
    return a0


@nb.njit(cache=True, parallel=True)
def _sheets(at, turn, place, angle, number, winding, start, low, shape, most):
    m = len(at)
    found, away = np.full((m, most), NONE, np.int64), np.full((m, most), np.nan)
    where, many = np.full(m, np.nan), np.zeros(m, np.int64)
    for i in nb.prange(m):
        ids, v, h, p, q, b = _around(at[i], turn[i], place, angle, number, start, low, shape)
        many[i] = len(ids)
        if len(h) == 0:
            continue
        if len(winding):
            where[i] = _winding(ids, h, b, winding, angle, turn[i])
        first, last = 1 << 30, -(1 << 30)
        for k in range(len(ids)):
            if abs(h[k]) < REACH and b[k] > 0:
                first, last = min(first, v[k]), max(last, v[k])
        if last < first:
            continue
        begin = np.zeros(last - first + 2, np.int64)                       # the crossings sheet by sheet, each in their old order
        for k in range(len(ids)):
            if first <= v[k] <= last:
                begin[v[k] - first + 1] += 1
        begin = np.cumsum(begin)
        to, slot = begin.copy(), np.empty(begin[-1], np.int64)
        for k in range(len(ids)):
            if first <= v[k] <= last:
                slot[to[v[k] - first]] = k
                to[v[k] - first] += 1
        c = 0
        for g in range(first, last + 1):
            z = slot[begin[g - first]:begin[g - first + 1]]
            heavy = 0
            for k in z:
                heavy += b[k] > 0.1
            if heavy < 5:
                continue
            d = -_height(p[z], q[z], h[z], b[z])
            if abs(d) > REACH:
                continue
            if c < most:
                found[i, c], away[i, c] = g, d
                c += 1
            else:                                                          # keep the nearest
                f = int(np.argmax(np.abs(away[i])))
                if abs(d) < abs(away[i, f]):
                    found[i, f], away[i, f] = g, d
    return found, away, where, many


class Sheets:
    """The crossings of all rays, ready to be asked about the sheets around any place.

    place [n, 3] z, y, x in the scan, in voxels of 9.6 um; turn, the angle, 0 to 1; winding, where they lie in the published fit, not rounded"""

    def __init__(self, place, turn, winding):
        place = np.asarray(place, np.float32)
        first = place.min(0)
        self.low = first.astype(np.float64) - 1
        cell = ((place - self.low) // FAR).astype(np.int64)
        self.shape = cell.max(0) + 1
        code = (cell[:, 0] * self.shape[1] + cell[:, 1]) * self.shape[2] + cell[:, 2]
        self.order = np.argsort(code, kind="stable").astype(np.int64)
        self.start = np.r_[0, np.cumsum(np.bincount(code, minlength=int(self.shape.prod())))].astype(np.int64)
        self.place, self.turn, self.winding = place[self.order], np.asarray(turn, np.float64)[self.order], np.asarray(winding, np.float64)[self.order]

    def around(self, at, turn, number, most: int = 16):
        """The sheets within REACH of places [m, 3] at these turns, by numbers for all crossings (NONE: has none) -> the sheets' numbers [m, most], NONE
        where there is no further one, and the distance of the place from each, outwards positive"""
        return self._ask(at, turn, number, self.winding[:0], most)[:2]

    def winding_at(self, at, turn, number):
        """The published winding at these places, by the crossings around them; and how many crossings that are"""
        return self._ask(at, turn, number, self.winding, 1)[2:]

    def _ask(self, at, turn, number, winding, most):
        return _sheets(np.asarray(at, np.float64), np.asarray(turn, np.float64), self.place, self.turn, np.asarray(number, np.int64)[self.order], winding,
                       self.start, self.low, self.shape, most)
