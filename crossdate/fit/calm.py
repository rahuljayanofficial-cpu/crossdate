"""The map of a spiral fit without its peaks.

The published fit was pulled to marks that people had set, and its map has peaks there: a few voxels wide and up to three sheet
distances high. A winding number read on a peak belongs to another sheet than the one beside it, and a turn that is drawn through a
peak gets a spike. The peaks sit in the first stage of the map, the widths of the gaps between the turns, as single numbers that stand
out from those around them; the flow behind it has none.

    still = calm(fit)                                                   # the same map with another first stage
    winding = renumber(fit, still, winding, turn, height)               # the same places of the scan, numbered in the calm map

The first stage gives every turn its radius at every angle and height. Here this radius is kept itself, on nodes STEP voxels apart along the
turn and at the heights of the fit's own numbers, 24 voxels apart. Every node lies on a gently bent surface through the 5 x 5 nodes
around it that follows most of them and not the single one. All later stages stay the fit's. So a place of the scan
keeps its turn and its height, only its winding is another number, and no place is lost: both maps lead to the same scan.
"""
from __future__ import annotations

import copy
import math

import numba as nb
import numpy as np

from .model import FLOOR, TAU, SpiralMap, _gap, _soft

STEP, SIDE = 11.0, 2                                            # voxels between two nodes along a turn; so many nodes to each side make a surface
ANGLES = 4096                                                   # at which the fit's own radius is summed up
SCALE, ROUNDS = 2.0, 6                                          # voxels: a node that lies farther off the surface soon counts for nothing
INNER = 3                                                       # these innermost turns stay as they are


class Calm(SpiralMap):
    """A SpiralMap whose first stage is `radius` [nodes, rows]: turn w has the nodes start[w] to start[w + 1], evenly spaced in angle"""

    without_peaks = True                                        # crossdate.export asks for it

    def _apply_gaps(self, x, back):
        t = np.zeros(len(x), np.int64)
        y = _stage(x, back, self.dr, self.radius, self.start, self.gap_first, self.gap_rows, self.low[0], self.size[0], t)
        self.outside += int(t.sum())
        return y

    def save(self, path):
        np.savez(path, radius=self.radius, start=self.start, first=self.gap_first)

    @classmethod
    def load(cls, path, fit):
        """The calm map of `fit`, written by save()"""
        with np.load(path) as f:
            first, rows = int(f["first"]), f["radius"].shape[1]
            a = fit.gap_first - first
            if a < 0 or a + len(fit.gaps) > rows:
                raise ValueError(f"{path} doesn't hold all the heights of this fit")
            return _with(cls, fit, f["radius"][:, a:a + len(fit.gaps)], f["start"])


def _with(cls, fit, radius, start):
    o = copy.copy(fit)
    o.__class__ = cls
    o.radius, o.start, o.outside = np.ascontiguousarray(radius), start, 0
    return o


def calm(fit: SpiralMap) -> Calm:
    """The fit's map without its peaks"""
    nodes = np.maximum(np.rint(TAU * (np.arange(fit.turns) + 0.5) * fit.dr / STEP), 8).astype(np.int64)
    start = np.concatenate([[0], np.cumsum(nodes)])
    radius = _radius(start, fit.dr, fit.index, fit.gaps, fit.scale)
    radius = _middle(radius, start[INNER])
    _in_order(radius, start)
    return _with(Calm, fit, radius, start)


def renumber(fit, still, winding, turn, height, part=500_000):
    """The windings (not rounded) of places given in the fit's map -> their windings in the calm map. Turn and height stay the same."""
    w, a, z = (np.asarray(v, float).ravel() for v in np.broadcast_arrays(winding, turn, height))
    out = np.empty(len(w))
    for i in range(0, len(w), part):
        e = slice(i, i + part)
        q = still._apply_gaps(fit._apply_gaps(fit.on(w[e], a[e], z[e]), False), True)
        out[e] = np.hypot(q[:, 1], q[:, 2]) / fit.dr - a[e]
    return out


@nb.njit(cache=True, parallel=True)
def _radius(start, dr, index, logits, scale):
    """The fit's own radius before the flow at every node [nodes, rows]"""
    s4, rows = _soft(4.0), len(logits)
    out = np.empty((start[-1], rows), np.float32)
    for k in nb.prange(rows):
        row = min(np.int64(k), rows - 2)
        f = 0.0 if row == k else 1.0
        edge = np.empty(ANGLES + 1)
        for m in range(ANGLES + 1):
            edge[m] = dr * m / ANGLES
        for w in range(len(start) - 1):
            for i in range(start[w], start[w + 1]):
                u = (i - start[w]) / (start[w + 1] - start[w]) * ANGLES
                m = int(u)
                out[i, k] = (1 - (u - m)) * edge[m] + (u - m) * edge[m + 1]
            for m in range(ANGLES + 1):
                edge[m] += _gap(w, TAU * m / ANGLES, row, f, dr, index, logits, scale, s4)
    return out


@nb.njit(cache=True)
def _solve(a, b):
    """x of a x = b for a small symmetric matrix, in b"""
    n = len(b)
    for i in range(n):
        for j in range(i + 1):
            s = a[i, j]
            for k in range(j):
                s -= a[i, k] * a[j, k]
            a[i, j] = math.sqrt(max(s, 1e-12)) if i == j else s / a[j, j]
    for i in range(n):
        for k in range(i):
            b[i] -= a[i, k] * b[k]
        b[i] /= a[i, i]
    for i in range(n - 1, -1, -1):
        for k in range(i + 1, n):
            b[i] -= a[k, i] * b[k]
        b[i] /= a[i, i]


@nb.njit(cache=True, parallel=True)
def _middle(field, first):
    """Every node from `first` on goes to the middle of a surface, bent once, through the nodes around it: least squares over and over, in which
    a node counts the less the farther it lies off the surface, first at a wide scale and in the end at SCALE"""
    n, rows = field.shape
    out, many = field.copy(), (2 * SIDE + 1) ** 2
    terms = np.empty((many, 6))
    for p in range(-SIDE, SIDE + 1):
        for q in range(-SIDE, SIDE + 1):
            x, y = p / SIDE, q / SIDE
            terms[(p + SIDE) * (2 * SIDE + 1) + q + SIDE] = np.array([1.0, x, y, x * x, x * y, y * y])
    for node in nb.prange(first, n):
        i, value, weight, a, b = np.int64(node), np.empty(many), np.empty(many), np.empty((6, 6)), np.empty(6)
        for k in range(rows):
            c = 0
            for p in range(-SIDE, SIDE + 1):
                j = min(max(i + p, 0), n - 1)
                for q in range(-SIDE, SIDE + 1):
                    value[c] = field[j, min(max(k + q, 0), rows - 1)] - field[i, k]
                    weight[c] = 1.0
                    c += 1
            for r in range(ROUNDS):
                a[:] = 0.0
                b[:] = 0.0
                for c in range(many):
                    for d in range(6):
                        t = weight[c] * terms[c, d]
                        b[d] += t * value[c]
                        for e in range(d + 1):
                            a[d, e] += t * terms[c, e]
                for d in range(6):
                    a[d, d] += 1e-6
                _solve(a, b)
                scale = SCALE * 2.0 ** max(ROUNDS - 2 - r, 0)
                for c in range(many):
                    off = value[c]
                    for d in range(6):
                        off -= b[d] * terms[c, d]
                    weight[c] = 1 / (1 + (off / scale) ** 2) ** 2
            out[i, k] = field[i, k] + b[0]
    return out


@nb.njit(cache=True, inline="always")
def _read(radius, start, w, a, k, f):
    """Radius of turn w at angle a (0 to 1), between rows k and k + 1"""
    u = start[w] + a * (start[w + 1] - start[w])
    i = min(int(u), len(radius) - 2)
    g = u - i
    return (1 - f) * ((1 - g) * radius[i, k] + g * radius[i + 1, k]) + f * ((1 - g) * radius[i, k + 1] + g * radius[i + 1, k + 1])


@nb.njit(cache=True, parallel=True)
def _in_order(radius, start):
    """No gap narrower than the fit allows, from the inside outwards"""
    for k in nb.prange(radius.shape[1]):
        for w in range(1, len(start) - 1):
            for i in range(start[w], start[w + 1]):
                u = start[w - 1] + (i - start[w]) / (start[w + 1] - start[w]) * (start[w] - start[w - 1])
                j = int(u)
                radius[i, k] = max(radius[i, k], (1 - (u - j)) * radius[j, k] + (u - j) * radius[j + 1, k] + FLOOR)


@nb.njit(cache=True, parallel=True)
def _stage(x, back, dr, radius, start, first, rows, low, size, out):
    y = np.empty_like(x)
    last = len(start) - 2                                                       # beyond the last turn the gaps are dr wide
    for i in nb.prange(len(x)):
        a = (math.atan2(x[i, 1], x[i, 2]) / TAU) % 1.0
        r = math.hypot(x[i, 1], x[i, 2])
        c = min(max((x[i, 0] - low) / size * (rows - 1), 0.0), rows - 1.0)
        k = min(int(c), rows - 2)
        f = c - k
        k -= first
        if k < 0 or k + 1 >= radius.shape[1]:
            out[i] = 1
            k = min(max(k, 0), radius.shape[1] - 2)
        if back:
            w, over = 0, last + 1
            while over - w > 1:
                m = (w + over) // 2
                if _read(radius, start, m, a, k, f) <= r:
                    w = m
                else:
                    over = m
        else:
            w = min(max(int(math.floor(r / dr - a)), 0), last)
        inner = _read(radius, start, w, a, k, f)
        gap = dr if w == last else _read(radius, start, w + 1, a, k, f) - inner
        q = (w + (r - inner) / gap + a) * dr if back else inner + (r / dr - a - w) * gap
        m = q / max(r, 1e-9)
        y[i, 0], y[i, 1], y[i, 2] = x[i, 0], x[i, 1] * m, x[i, 2] * m
    return y
