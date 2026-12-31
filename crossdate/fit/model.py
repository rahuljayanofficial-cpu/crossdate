"""The map of a villa spiral fit, in both directions, on processors only.

A fit keeps one smooth map between the scan and an ideal spiral. In the spiral, winding w at turn a (0 to 1) has the radius
(w + a) * dr. On the way to the scan come, in this order: a width for every gap between two turns, a flow (two stages of
Runge-Kutta steps through two cylindrical B-spline grids), a linear 2 x 2 map for every height, and the scroll's axis.

    m = SpiralMap.load("fit.npz", "umbilicus.json")            # arrays written by save_arrays() or rows of them
    zyx = m.surface(winding, turn, height)                      # points of the unrolled surface in the scan
    winding, turn = m.number(m.to_spiral(zyx))                  # which turn lies at a point of the scan? (winding not rounded)

Points are z, y, x in voxels of the volume that the fit used. The formulas are those of villa's spiral-fitting, commit ecd2c46e.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numba as nb
import numpy as np
from scipy.ndimage import gaussian_filter1d

TAU = 2 * math.pi
COARSE, FINE, GAPS, LINEAR = "flow_field.flows.0", "flow_field.flows.1", "gap_expander_params.logits", "linear_logits"
MARGIN, RADIUS = 160.0, 3200.0                                 # the grids reach this far beyond the fit's heights, and this far out
FLOOR = 2.5                                                    # no gap between two turns is narrower (voxels)
GAP_LR = 0.3                                                   # the fit's learning-rate factor of the gaps, part of the stored numbers
STEPS = 3                                                      # Runge-Kutta steps of each flow stage in the published fit
AXIS_SIGMA = 75.0                                              # the fit smooths the axis over its own heights


def softplus(x):
    return np.logaddexp(0, x)


GAP_SCALE = 200.0 * 16 / 13.5 * float(softplus(4.0)) * (1 + math.exp(-4.0))


@nb.njit(cache=True, inline="always")
def _spline(f):
    g = 1 - f
    return g * g * g / 6, (3 * f * f * f - 6 * f * f + 4) / 6, (-3 * f * f * f + 3 * f * f + 3 * f + 1) / 6, f * f * f / 6


@nb.njit(cache=True)
def _velocity(z, a, b, stage, grid, cells, start, first, rows, out):
    """The flow at one point (0..1 in all three directions) from one cylindrical grid [stage, row, cell, 3]."""
    qy, qx = 2 * a - 1, 2 * b - 1
    r = min(math.hypot(qy, qx), 1.0)
    phi = math.atan2(qy, qx)
    ph = phi % TAU
    rings = len(cells)
    zc = min(max(z * (rows - 1), 0.0), rows - 1.0)
    rc = r * (rings - 1)
    z0, r0 = math.floor(zc), math.floor(rc)
    wz, wr = _spline(zc - z0), _spline(rc - r0)
    o0 = o1 = o2 = 0.0
    for i in range(4):
        ring = min(max(int(r0) + i - 1, 0), rings - 1)
        if ring == 0:
            continue
        n = cells[ring]
        pc = ph * n / TAU
        p0 = math.floor(pc)
        wp = _spline(pc - p0)
        for k in range(4):
            row = min(max(int(z0) + k - 1, 0), rows - 1) - first
            if row < 0 or row >= grid.shape[1]:
                out[0] += 1
                row = min(max(row, 0), grid.shape[1] - 1)
            for j in range(4):
                c = start[ring] + (int(p0) + j - 1) % n
                w = wz[k] * wr[i] * wp[j]
                o0 += w * grid[stage, row, c, 0]
                o1 += w * grid[stage, row, c, 1]
                o2 += w * grid[stage, row, c, 2]
    s, c = math.sin(phi), math.cos(phi)
    return o0, o1 * s + o2 * c, o1 * c - o2 * s


@nb.njit(cache=True)
def velocity(z, a, b, stage, coarse, fine, out):
    p = _velocity(z, a, b, stage, *coarse, out)
    q = _velocity(z, a, b, stage, *fine, out)
    return p[0] + q[0], p[1] + q[1], p[2] + q[2]


@nb.njit(cache=True, parallel=True)
def _flow(x, back, steps, low, size, coarse, fine, out):
    y = np.empty_like(x)
    h = (-1.0 if back else 1.0) / steps
    for i in nb.prange(len(x)):
        z, a, b = (x[i, 0] - low[0]) / size[0], (x[i, 1] - low[1]) / size[1], (x[i, 2] - low[2]) / size[2]
        t = np.zeros(1, np.int64)
        for s in range(2):
            stage = 1 - s if back else s
            for _ in range(steps):
                k = velocity(z, a, b, stage, coarse, fine, t)
                l = velocity(z + h / 2 * k[0], a + h / 2 * k[1], b + h / 2 * k[2], stage, coarse, fine, t)
                m = velocity(z + h / 2 * l[0], a + h / 2 * l[1], b + h / 2 * l[2], stage, coarse, fine, t)
                n = velocity(z + h * m[0], a + h * m[1], b + h * m[2], stage, coarse, fine, t)
                z += h / 6 * (k[0] + 2 * l[0] + 2 * m[0] + n[0])
                a += h / 6 * (k[1] + 2 * l[1] + 2 * m[1] + n[1])
                b += h / 6 * (k[2] + 2 * l[2] + 2 * m[2] + n[2])
        y[i, 0], y[i, 1], y[i, 2] = z * size[0] + low[0], a * size[1] + low[1], b * size[2] + low[2]
        out[i] = t[0]
    return y


@nb.njit(cache=True, inline="always")
def _soft(x):
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


@nb.njit(cache=True, inline="always")
def _gap(w, th, a, fz, dr, index, logits, scale, s4):
    """Width of the gap outside turn w at angle th, between rows a and a + 1 of the logits."""
    top = index[-1]
    v = min(max((index[w] + (index[w + 1] - index[w]) * th / TAU) / top * (top - 1), 0.0), top - 1.0)
    k = min(int(math.floor(v)), int(top) - 2)
    f = v - k
    g00 = 0.0 if k == 0 else logits[a, k]
    g10 = 0.0 if k == 0 else logits[a + 1, k]
    l = (g00 * (1 - f) + logits[a, k + 1] * f) * (1 - fz) + (g10 * (1 - f) + logits[a + 1, k + 1] * f) * fz
    return FLOOR + (dr - FLOOR) * _soft(4.0 + scale * l * GAP_LR) / s4


@nb.njit(cache=True, parallel=True)
def _gaps(x, back, dr, index, logits, first, rows, low, size, scale, out):
    y = np.empty_like(x)
    turns = len(index) - 1
    s4 = _soft(4.0)
    for i in nb.prange(len(x)):
        th = math.atan2(x[i, 1], x[i, 2]) % TAU
        r = math.hypot(x[i, 1], x[i, 2])
        base = dr * th / TAU
        c = min(max((x[i, 0] - low) / size * (rows - 1), 0.0), rows - 1.0)
        a = min(int(math.floor(c)), rows - 2)
        fz = c - a
        a -= first
        if a < 0 or a + 1 >= len(logits):
            out[i] = 1
            a = min(max(a, 0), len(logits) - 2)
        want = turns - 1 if back else min(max(int(math.floor(max(r - base, 0.0) / dr)), 0), turns - 1)
        edge = base
        q = 0.0
        for w in range(turns):
            d = _gap(w, th, a, fz, dr, index, logits, scale, s4)
            if back:
                if r <= edge + d or w == turns - 1:
                    q = base + (w + (r - edge) / d) * dr
                    break
            elif w == want:
                q = edge + d * ((r - base) / dr - w)
                break
            edge += d
        m = q / max(r, 1e-9)
        y[i, 0], y[i, 1], y[i, 2] = x[i, 0], x[i, 1] * m, x[i, 2] * m
    return y


@nb.njit(cache=True, parallel=True)
def _radii(th, z, dr, index, logits, first, rows, low, size, scale):
    turns = len(index) - 1
    s4 = _soft(4.0)
    o = np.empty((len(th), turns + 1))
    for i in nb.prange(len(th)):
        c = min(max((z[i] - low) / size * (rows - 1), 0.0), rows - 1.0)
        a = min(int(math.floor(c)), rows - 2)
        fz = c - a
        a = min(max(a - first, 0), len(logits) - 2)
        edge = dr * th[i] / TAU
        o[i, 0] = edge
        for w in range(turns):
            edge += _gap(w, th[i], a, fz, dr, index, logits, scale, s4)
            o[i, w + 1] = edge
    return o


def smooth_axis(points, z0, z1, sigma=AXIS_SIGMA):
    """The axis as the fit uses it: control points joined by straight lines and smoothed over the heights z0..z1.
    points: [[z, y, x], ...]. Returns the heights and [y, x]. A fit of a slab smooths over the slab only, so near the slab's
    ends its axis is another one than that of the whole scroll."""
    p = np.array(sorted(map(tuple, points)), float)
    z = np.arange(z0, z1, dtype=float)
    i = np.clip(np.searchsorted(p[:, 0], z) - 1, 0, len(p) - 2)
    t = (z - p[i, 0]) / (p[i + 1, 0] - p[i, 0])
    line = [(p[i, k] + (p[i + 1, k] - p[i, k]) * t).astype(np.float32).astype(float) for k in (1, 2)]
    return z, np.stack([gaussian_filter1d(v, sigma, mode="nearest") for v in line], 1)


def read_axis(path):
    """villa's umbilicus.json as [[z, y, x], ...]"""
    return [(p["z"], p["y"], p["x"]) for p in json.loads(Path(path).read_text("utf-8"))["control_points"]]


class SpiralMap:
    """See the module's text. `arrays` holds the fit's numbers under villa's own names; a grid may be a part of the rows,
    then "<name>.first_row" and "<name>.rows" say where it belongs. `heights` keeps only the rows that these heights need."""

    def __init__(self, arrays, axis, heights=None, steps=STEPS):
        d = arrays
        self.z_range = (int(d["z_begin"]), int(d["z_end"])) if "z_begin" in d else (4000, 17750)
        self.low = np.array([self.z_range[0] - MARGIN, -RADIUS, -RADIUS])
        self.size = np.array([self.z_range[1] + MARGIN, RADIUS, RADIUS]) - self.low
        self.steps, self.scale, self.outside = steps, GAP_SCALE, 0
        self.dr = FLOOR + float(softplus(float(d["dr_per_winding_logit"]) * 12))
        self.linear_logits = np.asarray(d[LINEAR], float) * 40.0
        self.index = np.asarray(d["gap_expander_params.winding_first_logit_idx"], float)
        self.turns = len(self.index) - 1

        def rows(name, count):
            first, total = (int(d[name + ".first_row"]), int(d[name + ".rows"])) if name + ".first_row" in d else (0, count)
            if heights is None:
                return first, total, 0, count
            at = [(h - self.low[0]) / self.size[0] * (total - 1) for h in heights]
            a, b = max(0, int(at[0]) - 7 - first), min(count, int(at[1]) + 9 - first)
            return first + a, total, a, b

        def flow(name, cells, start, cut):
            g = d[name]
            first, total, a, b = rows(name, g.shape[2]) if cut else (0, g.shape[2], 0, g.shape[2])
            g = np.ascontiguousarray(np.transpose(g[:, :, a:b], (0, 2, 3, 1))).astype(np.float32, copy=False)
            return g, np.asarray(d["flow_field." + cells], np.int64), np.asarray(d["flow_field." + start], np.int64), first, total

        self.coarse = flow(COARSE, "_lr_num_phi", "_lr_offsets", False)
        self.fine = flow(FINE, "_hr_num_phi", "_hr_offsets", True)
        g = d[GAPS][0, 0]
        self.gap_first, self.gap_rows, a, b = rows(GAPS, len(g))
        self.gaps = np.array(g[a:b], np.float32)
        self.axis_z, self.axis = smooth_axis(axis, *self.z_range)

    @classmethod
    def load(cls, path, axis, **keys):
        """path: .npz with the arrays; axis: villa's umbilicus.json or [[z, y, x], ...]"""
        with np.load(path) as d:
            return cls(d, axis if not isinstance(axis, (str, Path)) else read_axis(axis), **keys)

    def with_gaps(self, logits):
        """The same fit with other gap numbers (the rows as loaded). The big grids are shared."""
        o = copy.copy(self)
        o.gaps = np.asarray(logits, np.float32)
        return o

    def gap_heights(self):
        """Height of every loaded row of the gaps"""
        return self.low[0] + self.size[0] * (self.gap_first + np.arange(len(self.gaps))) / (self.gap_rows - 1)

    def centre(self, z):
        return np.stack([np.interp(z, self.axis_z, self.axis[:, k]) for k in (0, 1)], 1)

    def _apply_flow(self, x, back):
        t = np.zeros(len(x), np.int64)
        y = _flow(x, back, self.steps, self.low, self.size, self.coarse, self.fine, t)
        self.outside += int((t > 0).sum())
        return y

    def _apply_gaps(self, x, back):
        t = np.zeros(len(x), np.int64)
        y = _gaps(x, back, self.dr, self.index, self.gaps, self.gap_first, self.gap_rows, self.low[0], self.size[0], self.scale, t)
        self.outside += int(t.sum())
        return y

    def _apply_linear(self, x, back):
        k = len(self.linear_logits) - 1
        c = np.clip((x[:, 0] - self.low[0]) / self.size[0] * k, 0, k)
        i = np.minimum(np.floor(c), k - 1).astype(int)
        f = (c - i)[:, None, None]
        l = (self.linear_logits[i] * (1 - f) + self.linear_logits[i + 1] * f) * (-1 if back else 1)
        t = (l[:, 0, 0] + l[:, 1, 1]) / 2                                             # matrix exponential of a 2 x 2 matrix
        a = l - t[:, None, None] * np.eye(2)
        q = np.sqrt((-(a[:, 0, 0] * a[:, 1, 1] - a[:, 0, 1] * a[:, 1, 0])).astype(complex))
        small = np.abs(q) < 1e-9
        s = np.where(small, 1.0, (np.sinh(q) / np.where(small, 1, q)).real)
        m = np.exp(t)[:, None, None] * (np.cosh(q).real[:, None, None] * np.eye(2) + s[:, None, None] * a)
        return np.concatenate([x[:, :1], np.einsum("nij,nj->ni", m, x[:, 1:])], 1)

    def to_scan(self, points, part=50_000):
        """Spiral points -> scan"""
        p = np.asarray(points, float).reshape(-1, 3)
        o = np.empty_like(p)
        for i in range(0, len(p), part):
            x = self._apply_linear(self._apply_flow(self._apply_gaps(p[i:i + part], False), False), False)
            x[:, 1:] += self.centre(x[:, 0])
            o[i:i + part] = x
        return o

    def to_spiral(self, points, part=50_000):
        """Scan points -> spiral"""
        p = np.asarray(points, float).reshape(-1, 3)
        o = np.empty_like(p)
        for i in range(0, len(p), part):
            x = p[i:i + part].copy()
            x[:, 1:] -= self.centre(x[:, 0])
            o[i:i + part] = self._apply_gaps(self._apply_flow(self._apply_linear(x, True), True), True)
        return o

    def on(self, winding, turn, height):
        """Spiral points [n, 3] on winding (whole or not) at turn 0..1 and height z; the three are broadcast"""
        w, a, z = np.broadcast_arrays(np.asarray(winding, float), np.asarray(turn, float), np.asarray(height, float))
        r = (w + a) * self.dr
        return np.stack([z, r * np.sin(TAU * a), r * np.cos(TAU * a)], -1).reshape(-1, 3)

    def surface(self, winding, turn, height):
        """Scan points [n, 3] of a winding at turns 0..1 and spiral heights"""
        return self.to_scan(self.on(winding, turn, height))

    def number(self, spiral_points):
        """Winding (not rounded) and turn 0..1 of spiral points. Over the seam the turn starts again and the winding goes up by one."""
        q = spiral_points
        a = np.arctan2(q[:, 1], q[:, 2]) / TAU % 1
        return np.hypot(q[:, 1], q[:, 2]) / self.dr - a, a

    def radii(self, turn, height):
        """Radius before the flow of every turn 0 .. turns: [n, turns + 1]"""
        t, z = np.broadcast_arrays(np.asarray(turn, float), np.asarray(height, float))
        return _radii(t.ravel() * TAU, z.ravel(), self.dr, self.index, self.gaps, self.gap_first, self.gap_rows, self.low[0], self.size[0], self.scale)


def gap_logits(gap, dr):
    """The stored numbers that give gaps of these widths"""
    y = np.maximum((np.asarray(gap, float) - FLOOR) / (dr - FLOOR) * softplus(4.0), 1e-9)
    return (np.where(y > 20, y, np.log(np.expm1(np.minimum(y, 20)))) - 4.0) / (GAP_SCALE * GAP_LR)
