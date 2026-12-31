"""From numbered sheet crossings to a table of turns (crossdate.export.turns), laid in the fit's map without its peaks (crossdate.fit.calm).

    python -m crossdate.export.lay numbers.npz turns.npz --crossings a.npz b.npz --fit checkpoint_autosave.ckpt --axis umbilicus.json

numbers.npz   ray, level, n: which turn the crossing with this level on this ray lies on; numbers below -9000 say that nobody knows. With
              `choice` [versions, turns] and `d` [versions, crossings] the file holds several versions, n + d. --choice 0110 says which one to
              lay, a 0 or 1 for every turn of the file's `name`.
crossings     ray, level, winding, turn, z: where the crossings lie in the fit's own map. The files may overlap, and they may hold more
              crossings than have a number.

Between its crossings a turn follows the calm map. How far it lies beside the map at a node of the table comes from the crossings around it:
first a gently bent surface that most of them lie on, then, for what is left, kriging: the best even course through scattered points whose
differences grow with their distance as those of the crossings do. A crossing that stands out from those around it counts little, one that lies
on another sheet not at all. All this is measured in voxels of the scan, across the sheets, not in windings: the gaps between the turns of the map are
from 4 to 34 voxels wide, and the flow behind them presses the sheets together at one place and draws them apart at the next.

Two turns can't lie on one sheet, and they can't change places. Where the numbers say so, the turns with the most crossings stay, and the others
are not measured there. They go on evenly from the nodes around, as every turn does where nobody has measured it, but never closer to another turn
than two sheets can come.

Where the numbers of the crossings change, a turn goes over from one sheet to another. `torn` marks these cells of the table: there the turn moves
farther between two nodes than the inclination of the sheets on either side explains. A few torn cells with whole ones all around come from a few
wrong numbers, and the turn goes on evenly across them.

--sure FILE (ray, level, sure) says how sure the number of each crossing is, 0 to 100. The table then says it for every node: the mean over the
crossings that the node was laid through, each with the weight it had there.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numba as nb
import numpy as np

from ..fit.calm import _read, _solve

UNKNOWN = -9000                                                 # numbers below say nothing
ANGLES, HEIGHT = 720, 12.0                                      # nodes of the table in a turn; voxels between two nodes in height
REACH, SOFT = 60.0, 12.0                                        # voxels: crossings so far away are asked; within so many they say which sheet it is
SPREAD, RANGE, NOISE = 5.2, 100.0, 0.1                          # voxels^2, voxels, voxels^2: two crossings d apart on one turn differ by
                                                                # 2 SPREAD (1 - exp(-d / RANGE)) + 2 NOISE in the mean square, without the outliers
MOST, ROUNDS = 16, 3                                            # so many crossings, the nearest, make a node; so often are outliers looked for
ELSEWHERE = 0.45                                                # sheet distances: what lies farther from the middle is another sheet
WIDE, LOOSE = 40.0, 3.0                                         # voxels: how far around a node the bent surface looks; crossings so far beside it count half
STIFF, SURE = 0.05, 0.8                                         # keeps the surface flat where little speaks for a bend; so many of the crossings on it make
                                                                # its inclination a known one
STILL = 0.05                                                    # voxels: a surface that moves less from one round to the next is done
HOP, WITHIN = 0.6, 24.0                                         # a turn that moves by so many sheet distances within so many voxels, beyond its inclination,
                                                                # has gone over to another sheet
SPECK = 16                                                      # cells: so few torn ones, with whole ones all around them, are closed
MEASURED, CLOSE = 0.05, 5.0                                     # weight that makes a node a measured one; voxels: two sheets are never closer (on a ray m7
                                                                # finds them 7 or more apart), two turns that are closer lie on one
ACROSS, SWEEPS = 0.05, 150                                      # places that nobody has measured: how much the turns inside and outside have to say
AROUND, OTHER = 4, 0.5                                          # a node that lies so far (sheet distances) beside the middle of the measured ones, so many
                                                                # nodes to each side, is on another sheet and goes to that middle
EVERY, LEAST = 2, 1.0                                           # nodes of the calm map, 11 voxels apart, between two at which its gaps are measured in
                                                                # the scan; voxels: no gap is taken to be narrower
NODE = 24.0 / 360 / 1.235                                       # makes `seen` ask for as many crossings around a node as in tables with nodes 24 voxels
                                                                # and 1/360 of a turn apart


def lay(winding, turn, height, number, dr, first=None, last=None, z0=None, z1=None, angles=ANGLES, dz=HEIGHT, still=None, sure=None) -> dict:
    """The table of turns `first` to `last` between the heights z0 and z1 through crossings at (winding, turn, height) of the calm map `still`
    (without one: of a map whose turns are dr voxels apart everywhere). Returns place, seen, torn, first, z0, dz as crossdate.export.turns wants
    them. `sure`: how sure each number is, 0 to 100; then there is a further array `sure`, 1 to 100, 0 where nothing is known."""
    n = np.asarray(number, np.int64)
    known = np.flatnonzero(n > UNKNOWN)
    first, last = int(n[known].min() if first is None else first), int(n[known].max() if last is None else last)
    use = known[(n[known] >= first) & (n[known] <= last)]
    w, a, z = (np.asarray(v, np.float64)[use] for v in (winding, turn, height))
    n, a = n[use] - first, np.clip(a, 0, 1 - 1e-12)
    z0, z1 = float(z.min() if z0 is None else z0), float(z.max() if z1 is None else z1)
    shape = (last - first + 1, angles, int(np.ceil((z1 - z0) / dz)) + 1)
    field = _even(dr, int(max(w.max(), last))) if still is None else _gaps(still)
    column = n * angles + (a * angles).astype(np.int64)
    order = np.lexsort((z, column))
    start = np.searchsorted(column[order], np.arange(shape[0] * angles + 1))
    each = np.zeros(0, np.float32) if sure is None else np.asarray(sure, np.float32)[use][order]
    shift, seen, mass, along, up, trust = _through((w - n - first)[order], a[order], z[order], each, start, first, shape, z0, dz, dr, *field)
    turns = np.arange(first, last + 1, dtype=np.float32)[:, None, None]
    shift[seen < MEASURED] = np.nan
    shift[~_one_each(_far_out(shift + turns, z0, dz, *field), mass, CLOSE)] = np.nan
    known = np.isfinite(shift)
    _between(shift, known)
    whole = _together(shift, known, first, z0, dz, OTHER * dr, *field)
    moved = whole != shift
    tears = lambda: _torn(whole, np.where(moved, 0, along), np.where(moved, 0, up), first, z0, dz, dr, HOP * dr, *field)
    moved |= _close(whole, tears())
    mass[moved] = 0                                                             # such a node gives way to one that lies on its own crossings
    known &= _one_each(_far_out(np.where(known, whole + turns, np.nan), z0, dz, *field), mass, CLOSE)
    place = _apart(whole + turns, known, z0, dz, *field)
    moved |= place != whole + turns
    whole = place - turns
    torn = tears()
    seen = np.where(known, seen * (dz / angles / NODE), 0)
    out = dict(place=place.astype(np.float32), seen=seen.astype(np.float32), torn=torn, first=first, z0=z0, dz=float(dz))
    if sure is not None:                                                        # a node that was moved doesn't lie where its own crossings say
        out["sure"] = np.where(known & ~moved, np.clip(np.rint(trust), 1, 100), 0).astype(np.uint8)
    return out


def _gaps(still, part=16):
    """How far every turn of the calm map lies from the next one inside, across the sheets in the scan: [nodes, rows], where every turn begins, the
    height of the first row and of a step. The flow behind the first stage of the map presses the sheets together or draws them apart, by up to three
    times, and otherwise from one turn to the next. So what counts is measured behind it."""
    many = np.maximum(np.diff(still.start) // EVERY, 8)
    start = np.concatenate([[0], np.cumsum(many)])
    w = np.repeat(np.arange(len(many)), many)
    a = (np.arange(len(w)) - start[w]) / many[w]
    rows, step = still.radius.shape[1], still.size[0] / (still.gap_rows - 1)
    low = still.low[0] + step * still.gap_first
    gap = np.empty((len(w), rows), np.float32)
    for begin in range(0, rows, part):
        r = np.arange(max(begin - 1, 0), min(begin + part + 1, rows))           # with one more on either side: they show how a sheet lies
        x = still.surface(np.repeat(w, len(r)), np.repeat(a, len(r)), np.tile(low + step * r, len(w))).reshape(len(w), len(r), 3)
        _across(x, start, begin - r[0], gap[:, begin:begin + part])
    return gap, start, low, step


@nb.njit(cache=True, parallel=True)
def _across(x, start, first, gap):
    """Into gap: the way from every node of a spiral in the scan (x, some rows of it) to the turn inside, across the sheet that the node lies on"""
    for node in nb.prange(len(x)):
        i = np.int64(node)
        w = np.searchsorted(start, i, side="right") - 1
        u = start[w - 1] + (i - start[w]) / (start[w + 1] - start[w]) * (start[w] - start[w - 1]) if w else 0.0
        j, before, after = int(u), max(i - 1, 0), min(i + 1, len(x) - 1)
        for c in range(gap.shape[1]):
            k = first + c
            below, above = max(k - 1, 0), min(k + 1, x.shape[1] - 1)
            along, up = x[after, k] - x[before, k], x[i, above] - x[i, below]
            inside = (1 - u + j) * x[j, k] + (u - j) * x[j + 1, k]
            across = np.array([along[1] * up[2] - along[2] * up[1], along[2] * up[0] - along[0] * up[2], along[0] * up[1] - along[1] * up[0]])
            size = np.sqrt((across ** 2).sum())
            gap[i, c] = max(abs(((x[i, k] - inside) * across).sum()) / max(size, 1e-9), LEAST) if w else LEAST


def _even(dr, last):
    return np.full((last + 8, 2), dr, np.float32), np.arange(last + 8), 0.0, 1e9


@nb.njit(cache=True)
def _radii(gap, start, low, step, w, a, z, out):
    """Into out: how far out four whole windings around winding w lie, from the lowest of them on, at angle a and height z. Returns the lowest."""
    c = min(max((z - low) / step, 0.0), gap.shape[1] - 1.0)
    k = min(int(c), gap.shape[1] - 2)
    lowest = min(max(int(np.floor(w)) - 1, 0), len(start) - 5)
    out[0] = 0.0
    for q in range(1, 4):
        out[q] = out[q - 1] + _read(gap, start, lowest + q, a, k, c - k)
    return lowest


@nb.njit(cache=True)
def _all_radii(gap, start, low, step, a, z, out):
    """Into out: how far out every whole winding lies at angle a and height z, across the sheets"""
    c = min(max((z - low) / step, 0.0), gap.shape[1] - 1.0)
    k = min(int(c), gap.shape[1] - 2)
    out[0] = 0.0
    for w in range(1, len(out)):
        out[w] = out[w - 1] + _read(gap, start, w, a, k, c - k)


@nb.njit(cache=True, parallel=True)
def _far_out(place, z0, dz, gap, start, low, step):
    """Voxels from the axis to every node, across the sheets; NaN where place is NaN"""
    turns, angles, heights = place.shape
    far = np.full(place.shape, np.nan, np.float32)
    for j in nb.prange(angles):
        out = np.empty(len(start) - 1)
        for k in range(heights):
            _all_radii(gap, start, low, step, (j + 0.5) / angles, z0 + k * dz, out)
            for n in range(turns):
                if not np.isnan(place[n, j, k]):
                    q = min(max(int(np.floor(place[n, j, k])), 0), len(out) - 2)
                    far[n, j, k] = out[q] + (place[n, j, k] - q) * (out[q + 1] - out[q])
    return far


@nb.njit(cache=True, parallel=True)
def _apart(place, known, z0, dz, gap, start, low, step):
    """The places of all nodes, where those that nobody has measured keep CLOSE voxels away from the turns inside and outside. The measured ones, which
    do so already, stay."""
    turns, angles, heights = place.shape
    new = place.astype(np.float32)
    for j in nb.prange(angles):
        out, far, at = np.empty(len(start) - 1), np.empty(turns), np.empty(turns)
        for k in range(heights):
            _all_radii(gap, start, low, step, (j + 0.5) / angles, z0 + k * dz, out)
            for n in range(turns):
                q = min(max(int(np.floor(place[n, j, k])), 0), len(out) - 2)
                at[n] = far[n] = out[q] + (place[n, j, k] - q) * (out[q + 1] - out[q])
            for n in range(1, turns):
                if not known[n, j, k]:
                    at[n] = max(at[n], at[n - 1] + CLOSE)
            for n in range(turns - 2, -1, -1):
                if not known[n, j, k]:
                    at[n] = min(at[n], at[n + 1] - CLOSE)
            for n in range(turns):
                if at[n] != far[n]:
                    q = min(max(np.searchsorted(out, at[n], side="right") - 1, 0), len(out) - 2)
                    new[n, j, k] = q + (at[n] - out[q]) / (out[q + 1] - out[q])
    return new


@nb.njit(cache=True, inline="always")
def _out(radii, lowest, w):
    """Voxels from the axis to winding w"""
    q = min(max(int(np.floor(w)) - lowest, 0), 2)
    return radii[q] + (w - lowest - q) * (radii[q + 1] - radii[q])


@nb.njit(cache=True, inline="always")
def _at(radii, lowest, r):
    """The winding that lies r voxels from the axis"""
    q = 0
    while q < 2 and radii[q + 1] < r:
        q += 1
    return lowest + q + (r - radii[q]) / (radii[q + 1] - radii[q])


@nb.njit(cache=True)
def _node(x, y, v, many, like, guess, own):
    """The value at the origin from values v at the points x, y (voxels) by kriging, with outliers held back. `like`: how alike values are,
    by their distance in quarter voxels. `guess`: a first idea of it. Into own: the weight of each point."""
    c, t, b, one = np.empty((many, many)), np.empty(many), np.empty(many), np.empty(many)
    for _ in range(ROUNDS):
        clean = True
        for i in range(many):
            near = like[int(4 * np.hypot(x[i], y[i]))]
            off, usual = (v[i] - guess) ** 2, 4 * (2 * (SPREAD - near) + NOISE)
            t[i] = NOISE + max(0.0, off - usual)
            clean &= off <= usual
            b[i], one[i] = near, 1.0
            for j in range(i):
                c[i, j] = like[int(4 * np.hypot(x[i] - x[j], y[i] - y[j]))]
            c[i, i] = SPREAD + t[i]
        for i in range(many):                                                   # c = l l', then both right sides
            for j in range(i + 1):
                s = c[i, j]
                for k in range(j):
                    s -= c[i, k] * c[j, k]
                c[i, j] = np.sqrt(max(s, 1e-9)) if i == j else s / c[j, j]
        for r in (b, one):
            for i in range(many):
                for k in range(i):
                    r[i] -= c[i, k] * r[k]
                r[i] /= c[i, i]
            for i in range(many - 1, -1, -1):
                for k in range(i + 1, many):
                    r[i] -= c[k, i] * r[k]
                r[i] /= c[i, i]
        rest = (1 - b[:many].sum()) / one[:many].sum()                          # the weights add up to one
        guess = 0.0
        for i in range(many):
            own[i] = b[i] + rest * one[i]
            guess += own[i] * v[i]
        if clean:
            break
    return guess


@nb.njit(cache=True)
def _surface(x, y, v, many, out):
    """A gently bent surface that most of the points (x, y, v) around the origin lie on: least squares over and over, in which a point counts the less
    the farther it lies off. Begun twice, from a flat one and from all points; the one that more points follow is taken. Into out: its height at
    the origin, its inclination along x and y, and three numbers for the bend. Returns the share of the points that lie on it, and how much they weigh."""
    near, weight, b, best = np.empty(many), np.empty(many), np.empty(6), -1.0
    a, t, before = np.empty((6, 6)), np.empty((many, 6)), np.zeros(6)
    for i in range(many):
        p, q = x[i] / WIDE, y[i] / WIDE
        near[i] = np.exp(-p * p - q * q)
        t[i, 0], t[i, 1], t[i, 2], t[i, 3], t[i, 4], t[i, 5] = 1.0, p, q, p * p, p * q, q * q
    for begin in range(2):
        for i in range(many):
            weight[i] = near[i] if begin else near[i] / (1 + (v[i] / LOOSE) ** 2)
        for _ in range(ROUNDS * 2):
            a[:], b[:] = 0.0, 0.0
            for i in range(many):
                for c in range(6):
                    f = weight[i] * t[i, c]
                    b[c] += f * v[i]
                    for d in range(c + 1):
                        a[c, d] += f * t[i, d]
            a[0, 0] += 1e-6
            for c in range(1, 6):
                a[c, c] += STIFF
            _solve(a, b)
            for i in range(many):
                off = v[i]
                for c in range(6):
                    off -= b[c] * t[i, c]
                weight[i] = near[i] / (1 + (off / LOOSE) ** 2)
            moved = np.abs(b - before).max()
            before[:] = b
            if moved < STILL:
                break
        if weight.sum() > best:
            best = weight.sum()
            out[:] = b
        if best > 0.9 * near.sum():                                             # nearly all lie on it: no need to begin again
            break
    on = 0.0
    for i in range(many):
        off = v[i]
        for c in range(6):
            off -= out[c] * t[i, c]
        if abs(off) < 1.5 * LOOSE:
            on += near[i]
    return on / max(near.sum(), 1e-9), on


@nb.njit(cache=True, parallel=True)
def _through(w, a, z, sure, start, first, shape, z0, dz, dr, radius, begin, low, step):
    """How far every node of every turn lies beside the map (winding minus number, NaN: no crossing within REACH), how much the crossings close to it
    weigh, how many lie on it farther around, its inclination to the map along the turn and upwards (0 where the crossings don't agree on one), and how
    sure the numbers of its crossings are. The crossings come sorted by turn, column of angles and height, their winding minus their number."""
    turns, angles, heights = shape
    shift, seen, mass = np.full(shape, np.nan, np.float32), np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    along, up = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    trust = np.zeros(shape if len(sure) else (0, 0, 0), np.float32)
    like = SPREAD * np.exp(-np.arange(int(8 * REACH * 1.5)) / 4 / RANGE)
    radii, lowest = np.empty((len(w), 4), np.float32), np.empty(len(w), np.int32)
    for p in nb.prange(turns * angles):
        for i in range(start[p], start[p + 1]):
            lowest[i] = _radii(radius, begin, low, step, w[i] + np.int64(p) // angles + first, a[i], z[i], radii[i])
    for p in nb.prange(turns * angles):
        m = np.int64(p)
        n, j = m // angles, m % angles
        angle = (j + 0.5) / angles
        around = 2 * np.pi * (n + first + angle) * dr                           # voxels in a turn
        side = int(np.ceil(REACH / (around / angles)))
        many = 0
        for c in range(m - side, m + side + 1):                                 # over the seam the neighbouring turn goes on
            if 0 <= c < turns * angles:
                many += start[c + 1] - start[c]
        if many == 0:
            continue
        x, y, v, who, number = np.empty(many), np.empty(many), np.empty(many), np.empty(many, np.int64), np.empty(many, np.int64)
        k = 0
        for c in range(m - side, m + side + 1):
            if 0 <= c < turns * angles:
                for i in range(start[c], start[c + 1]):
                    x[k], y[k], v[k], who[k], number[k] = (c // angles - n + a[i] - angle) * around, z[i], w[i], i, c // angles + first
                    k += 1
        order = np.argsort(y)
        x, y, v, who, number = x[order], y[order], v[order], who[order], number[order]
        dist, weight, by = np.empty(many), np.empty(many), np.empty(many, np.int64)
        px, py, pv, own, pc = np.empty(MOST), np.empty(MOST), np.empty(MOST), np.empty(MOST), np.empty(MOST, np.int64)
        qx, qy, off, bend, here = np.empty(many), np.empty(many), np.empty(many), np.empty(6), np.empty(4)
        lowest_y = 0
        for h in range(heights):
            at = z0 + h * dz
            while lowest_y < many and y[lowest_y] < at - REACH:
                lowest_y += 1
            k, i = 0, lowest_y
            while i < many and y[i] <= at + REACH:
                d = x[i] ** 2 + (y[i] - at) ** 2
                if d < REACH ** 2:
                    dist[k], weight[k], by[k] = d, 1 / (1 + d / SOFT ** 2) ** 2, i
                    k += 1
                i += 1
            if k == 0:
                continue
            half, s, middle = weight[:k].sum() / 2, 0.0, 0.0
            for i in np.argsort(v[by[:k]]):                                     # their weighted middle says which sheet it is
                s += weight[i]
                middle = v[by[i]]
                if s >= half:
                    break
            for i in range(k):                                                  # voxels that they lie outside of the map's turn through this middle
                c = by[i]
                r, b = radii[who[c]], lowest[who[c]]
                qx[i], qy[i], off[i] = x[c], y[c] - at, _out(r, b, number[c] + v[c]) - _out(r, b, number[c] + middle)
            share, mass[n, j, h] = _surface(qx, qy, off, k, bend)
            s = total = 0.0
            for i in range(k):
                p1, p2 = qx[i] / WIDE, qy[i] / WIDE
                off[i] -= bend[0] + bend[1] * p1 + bend[2] * p2 + bend[3] * p1 * p1 + bend[4] * p1 * p2 + bend[5] * p2 * p2
                if abs(off[i]) < 2 * ELSEWHERE / 3 * dr:
                    s += weight[i] * off[i]
                    total += weight[i]
            if total == 0:
                continue
            q = 0
            for i in np.argsort(dist[:k]):
                if abs(off[i]) < ELSEWHERE * dr:
                    px[q], py[q], pv[q], pc[q] = qx[i], qy[i], off[i], who[by[i]]
                    q += 1
                    if q == MOST:
                        break
            seen[n, j, h] = total
            b = _radii(radius, begin, low, step, n + first + middle, angle, at, here)
            r = _out(here, b, n + first + middle) + bend[0] + _node(px, py, pv, q, like, s / total, own)
            shift[n, j, h] = _at(here, b, r) - n - first
            if share >= SURE:
                along[n, j, h], up[n, j, h] = bend[1] / WIDE, bend[2] / WIDE
            if len(sure):
                s = total = 0.0
                for i in range(q):
                    s += max(own[i], 0.0) * sure[pc[i]]
                    total += max(own[i], 0.0)
                trust[n, j, h] = s / total
    return shift, seen, mass, along, up, trust


@nb.njit(cache=True, parallel=True)
def _torn(shift, along, up, first, z0, dz, dr, hop, radius, begin, low, step):
    """Cells of the table (between nodes j, j + 1 and k, k + 1) in which a turn goes over from one sheet to another: it moves by more than `hop` voxels
    within WITHIN voxels, beyond its inclination there, and this step has a good share in that"""
    turns, angles, heights = shift.shape
    torn = np.zeros((turns, angles, max(heights - 1, 1)), np.bool_)
    for t in nb.prange(turns):
        n = np.int64(t)
        d = 2 * np.pi * (n + first + 0.5) * dr / angles                         # voxels between two nodes along the turn
        far_along, far_up = max(1, int(np.ceil(WITHIN / d - 0.25))), max(1, int(np.ceil(WITHIN / dz - 0.25)))
        wide = angles + 2 * far_along
        s, slope, number = np.zeros((wide, heights)), np.zeros((wide, heights)), np.full(wide, -1)
        radii, lowest = np.empty((wide, heights, 4)), np.empty((wide, heights), np.int64)
        for c in range(wide):                                                   # over the seam the neighbouring turn goes on
            i = n * angles + c - far_along
            if 0 <= i < turns * angles:
                number[c] = i // angles + first
                for k in range(heights):
                    s[c, k], slope[c, k] = shift[i // angles, i % angles, k], along[i // angles, i % angles, k]
                    lowest[c, k] = _radii(radius, begin, low, step, number[c] + s[c, k], (i % angles + 0.5) / angles, z0 + k * dz, radii[c, k])
        moved = np.zeros((wide, heights))                                       # from node c to the next one along the turn
        for c in range(wide - 1):
            if number[c] >= 0 and number[c + 1] >= 0:
                for k in range(heights):
                    moved[c, k] = _moved(radii, lowest, number, s, slope, c, k, c + 1, k, d)
        hops = _hops(moved, far_along, hop)
        for j in range(angles):
            for k in range(heights - 1):
                torn[n, j, k] = hops[j + far_along, k] or hops[j + far_along, k + 1]
        if heights == 1:
            continue
        for c in range(wide):
            i = n * angles + c - far_along
            if 0 <= i < turns * angles:
                for k in range(heights):
                    slope[c, k] = up[i // angles, i % angles, k]
        rise = np.zeros((heights, wide))
        for c in range(wide):
            if number[c] >= 0:
                for k in range(heights - 1):
                    rise[k, c] = _moved(radii, lowest, number, s, slope, c, k, c, k + 1, dz)
        hops = _hops(rise, far_up, hop)
        for j in range(angles):
            for k in range(heights - 1):
                torn[n, j, k] |= hops[k, j + far_along] or hops[k, j + far_along + 1]
    return torn


@nb.njit(cache=True, parallel=True)
def _close(shift, torn):
    """Closes small tears: where a turn lies on one sheet all around a few torn cells, a few wrong numbers have torn it, and it goes on evenly
    across them. Returns the nodes that were moved."""
    turns, angles, heights = shift.shape
    new = np.zeros(shift.shape, np.bool_)
    for t in nb.prange(turns):
        n = np.int64(t)
        cell, line = torn[n].copy(), np.empty(torn[n].size, np.int64)
        for wanted in (False, True):                                            # first whole cells that tears enclose: they belong to them
            seen = np.zeros(cell.shape, np.bool_)
            for j0 in range(angles):
                for k0 in range(cell.shape[1]):
                    if cell[j0, k0] != wanted or seen[j0, k0]:
                        continue
                    seen[j0, k0], line[0] = True, j0 * cell.shape[1] + k0
                    done, many, rim = 0, 1, False
                    while done < many:
                        j, k = line[done] // cell.shape[1], line[done] % cell.shape[1]
                        done += 1
                        rim |= j == 0 or j == angles - 1                        # over the seam the next turn goes on: left alone
                        for u in range(-1, 2):
                            for v in range(-1, 2):
                                jj, kk = j + u, k + v
                                if (wanted or u == 0 or v == 0) and 0 <= jj < angles and 0 <= kk < cell.shape[1] and cell[jj, kk] == wanted and not seen[jj, kk]:
                                    seen[jj, kk], line[many] = True, jj * cell.shape[1] + kk
                                    many += 1
                    if many > SPECK or rim:
                        continue
                    for i in range(many):
                        j, k = line[i] // cell.shape[1], line[i] % cell.shape[1]
                        if wanted:
                            new[n, j:j + 2, k:k + 2] = True
                        else:
                            cell[j, k] = True
        where = np.argwhere(new[n])
        for r in range(60):
            for i in range(len(where)):
                j, k = where[i]
                s = f = 0.0
                for u, v in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    if 0 <= j + u < angles and 0 <= k + v < heights and (r > 0 or not new[n, j + u, k + v]):
                        s, f = s + shift[n, j + u, k + v], f + 1
                if f:
                    shift[n, j, k] = s / f
    return new


@nb.njit(cache=True, inline="always")
def _moved(radii, lowest, number, s, slope, c, k, c2, k2, d):
    """Voxels that a turn moves against the map from one node to the next, without what its inclination on both sides explains"""
    a, b = s[c, k], s[c2, k2]
    one = _out(radii[c, k], lowest[c, k], number[c] + b) - _out(radii[c, k], lowest[c, k], number[c] + a)
    two = _out(radii[c2, k2], lowest[c2, k2], number[c2] + b) - _out(radii[c2, k2], lowest[c2, k2], number[c2] + a)
    return (one + two) / 2 - (slope[c, k] + slope[c2, k2]) / 2 * d


@nb.njit(cache=True)
def _hops(moved, far, hop):
    """Between which rows i and i + 1 does a turn go over to another sheet?"""
    out = np.zeros(moved.shape, np.bool_)
    for i in range(moved.shape[0] - far):
        for k in range(moved.shape[1]):
            total = 0.0
            for q in range(far):
                total += moved[i + q, k]
            if abs(total) > hop:
                for q in range(far):
                    out[i + q, k] |= abs(moved[i + q, k]) > hop / 2 / far
    return out


@nb.njit(cache=True, parallel=True)
def _one_each(far, mass, close):
    """At every angle and height the measured turns come in the order of their numbers, each on a sheet of its own, `close` voxels or more apart. `far`:
    how far out a node lies, NaN where nobody has measured it. Of all ways to leave out some of them so that this holds, the one that keeps the most
    crossings (`mass`). Returns which nodes stay."""
    turns, angles, heights = far.shape
    stays = np.zeros(far.shape, np.bool_)
    for j in nb.prange(angles):
        at, sum_, back, of = np.empty(turns), np.empty(turns), np.empty(turns, np.int64), np.empty(turns, np.int64)
        for k in range(heights):
            r, last = 0, -1
            for n in range(turns):
                if np.isnan(far[n, j, k]):
                    continue
                at[r], of[r], back[r], most = far[n, j, k] - close * n, n, -1, 0.0
                for i in range(r):
                    if at[i] <= at[r] and sum_[i] > most:
                        back[r], most = i, sum_[i]
                sum_[r] = most + mass[n, j, k] + 1e-6
                if last < 0 or sum_[r] > sum_[last]:
                    last = r
                r += 1
            while last >= 0:
                stays[of[last], j, k] = True
                last = back[last]
    return stays


@nb.njit(cache=True, parallel=True)
def _between(shift, known):
    """Nodes that nobody has measured take the even course between those around them on the turn and, weaker, on the turns inside and outside"""
    turns, angles, heights = shift.shape
    for j in nb.prange(angles):                                                 # to begin with, evenly between the measured turns inside and outside
        for k in range(heights):
            last, inner = -1, 0.0
            for n in range(turns + 1):
                if n == turns or known[n, j, k]:
                    outer = inner if n == turns else shift[n, j, k]
                    for q in range(last + 1, n):
                        shift[q, j, k] = outer if last < 0 else inner + (outer - inner) * (q - last) / (n - last)
                    last, inner = n, outer
    moved = np.empty(turns)
    for sweep in range(SWEEPS):
        for odd in (0, 1):                                                      # the turns next to a turn hold still while it moves
            for q in nb.prange((turns + 1 - odd) // 2):
                n, most = np.int64(2 * q + odd), 0.0
                for i in range(angles):
                    j = i if sweep % 2 == 0 else angles - 1 - i
                    for k in range(heights):
                        if known[n, j, k]:
                            continue
                        s = f = 0.0
                        for side in (-1, 1):
                            jj, nn = j + side, n
                            if jj < 0 or jj >= angles:                          # over the seam
                                jj, nn = jj % angles, n + side
                            if 0 <= nn < turns:
                                s, f = s + shift[nn, jj, k], f + 1
                            if 0 <= k + side < heights:
                                s, f = s + shift[n, j, k + side], f + 1
                            if 0 <= n + side < turns:
                                s, f = s + ACROSS * shift[n + side, j, k], f + ACROSS
                        d = s / f - shift[n, j, k]
                        shift[n, j, k] += 1.6 * d
                        most = max(most, abs(d))
                moved[n] = most
        if moved.max() < 0.003:
            break


@nb.njit(cache=True, parallel=True)
def _together(shift, known, first, z0, dz, other, radius, begin, low, step):
    """The table without its single nodes, or few of them, that a wrong number has put on another sheet than all those around them: `other` voxels
    or more beside their middle"""
    turns, angles, heights = shift.shape
    out = shift.copy()
    for c in nb.prange(turns * angles):
        n, j = np.int64(c) // angles, np.int64(c) % angles
        values, radii = np.empty((2 * AROUND + 1) ** 2), np.empty(4)
        for k in range(heights):
            own = first + n + shift[n, j, k]
            lowest = _radii(radius, begin, low, step, own, (j + 0.5) / angles, z0 + k * dz, radii)
            here, many, like = _out(radii, lowest, own), 0, 0
            for i in range(max(j - AROUND + n * angles, 0), min(j + AROUND + n * angles, turns * angles - 1) + 1):        # over the seam the neighbouring turn goes on
                nn, jj = i // angles, i % angles
                for h in range(max(k - AROUND, 0), min(k + AROUND, heights - 1) + 1):
                    if known[nn, jj, h]:
                        values[many] = _out(radii, lowest, first + n + shift[nn, jj, h]) - here
                        like += abs(values[many]) <= other
                        many += 1
            if many < 3 or 2 * like > many:                                     # most of them lie where it lies: so does their middle
                continue
            v = np.sort(values[:many])
            inner, outer = v[(many - 1) // 2], v[many // 2]
            middle = inner if outer - inner > other else (inner + outer) / 2    # never halfway between two sheets
            if abs(middle) > other:
                out[n, j, k] = _at(radii, lowest, here + middle) - first - n
    return out


def in_fit(table, still, fit) -> np.ndarray:
    """The places of a table laid in the calm map `still`, in the fit's own numbers, peaks and all"""
    from ..fit.calm import renumber
    _, angles, heights = table["place"].shape
    a, z = np.repeat((np.arange(angles) + 0.5) / angles, heights), np.tile(table["z0"] + table["dz"] * np.arange(heights), angles)
    return np.stack([renumber(still, fit, p.ravel(), a, z).reshape(angles, heights) for p in table["place"]]).astype(np.float32)


def read_numbers(path, choice: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Key (ray and level) and turn number of every crossing that has one"""
    with np.load(path) as f:
        n, key = f["n"].astype(np.int32), _key(f["ray"], f["level"])
        if choice is not None:
            row = np.flatnonzero((f["choice"] == np.array([c == "1" for c in choice])).all(1)) if f["choice"].shape[1] == len(choice) else []
            if len(row) != 1:
                raise ValueError(f"{path} has no version {choice}: a 0 or 1 for each of {f['name'].tolist()}")
            n = np.where(n > UNKNOWN, n + f["d"][row[0]], n)
        elif "choice" in f.files:
            raise ValueError(f"{path} holds {len(f['choice'])} versions: say with --choice which one")
    return key[n > UNKNOWN], n[n > UNKNOWN]


def read_crossings(paths, key, number) -> dict[str, np.ndarray]:
    """Place in the fit's own map (winding, turn, height) and number of all crossings that have one"""
    order = np.argsort(key)
    key, number, found = key[order], np.asarray(number)[order], np.zeros(len(key), bool)
    if (key[1:] == key[:-1]).any():
        raise ValueError("a crossing has two numbers")
    out = {k: np.empty(len(key), t) for k, t in (("winding", np.float32), ("turn", np.float32), ("z", np.float32))}
    for path in paths:
        with np.load(path) as f:
            mine = _key(f["ray"], f["level"])
            at = np.minimum(np.searchsorted(key, mine), len(key) - 1)
            here = np.flatnonzero(key[at] == mine)
            for name, v in out.items():
                v[at[here]] = f[name][here]
            found[at[here]] = True
    if not found.all():
        raise ValueError(f"{(~found).sum()} of {len(found)} numbered crossings are not in the files with the crossings")
    return dict(winding=out["winding"], turn=out["turn"], height=out["z"], number=number)


def read_sure(path, key) -> np.ndarray:
    """How sure (0 to 100) the numbers of the crossings with these keys are"""
    with np.load(path) as f:
        mine, sure = _key(f["ray"], f["level"]), f["sure"]
    order = np.argsort(mine)
    at = order[np.minimum(np.searchsorted(mine, key, sorter=order), len(mine) - 1)]
    if (mine[at] != key).any() or (sure[at] > 100).any():
        raise ValueError(f"{path} doesn't say for {int(((mine[at] != key) | (sure[at] > 100)).sum())} of {len(key)} numbers how sure they are")
    return sure[at]


def _key(ray, level):
    return ray.astype(np.int64) * 1024 + level


def main(argv=None):
    from ..fit.calm import calm, renumber
    from .sources import load_fit
    p = argparse.ArgumentParser(prog="python -m crossdate.export.lay", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("numbers")
    p.add_argument("out", help="the table of turns, a source for crossdate.export")
    p.add_argument("--crossings", nargs="+", required=True)
    p.add_argument("--fit", required=True)
    p.add_argument("--axis", required=True)
    p.add_argument("--choice")
    p.add_argument("--calm", metavar="FILE", help="keep the calm map in this .npz, for crossdate.export --calm")
    p.add_argument("--own", metavar="FILE", help="write the table in the fit's own numbers too, for crossdate.judge, crossdate.pictures and crossdate.weigh: they don't know the calm map")
    p.add_argument("--sure", metavar="FILE", help="how sure each number is, .npz with ray, level, sure (0 to 100)")
    p.add_argument("--heights", type=lambda t: tuple(float(v) for v in t.split("-")), help="only between these voxels in z; the same as for crossdate.export")
    a = p.parse_args(argv)
    fit = load_fit(a.fit, a.axis, a.heights)
    still = calm(fit)
    if a.calm:
        still.save(a.calm)
    key, number = read_numbers(a.numbers, a.choice)
    x = read_crossings(a.crossings, key, number)
    if a.sure:
        x["sure"] = read_sure(a.sure, np.sort(key))
    if a.heights:                                                               # the fit was read a little beyond them
        low, high = fit.gap_heights()[[0, -1]]
        x = {k: v[(x["height"] > low) & (x["height"] < high)] for k, v in x.items()}
    x["winding"] = renumber(fit, still, x["winding"], x["turn"], x["height"])
    table = lay(**x, dr=fit.dr, still=still)
    np.savez(Path(a.out), **table, map="calm")
    if a.own:
        np.savez(Path(a.own), **{k: v for k, v in table.items() if k != "torn"} | {"place": in_fit(table, still, fit)})
    if a.choice is not None:
        with np.load(a.numbers) as f:
            print(f"version {a.choice}:", ", ".join(f"{name} {'in' if c == '1' else 'out'}" for name, c in zip(f["name"], a.choice)))
    print(f"{len(x['number'])} crossings, turns {table['first']} to {table['first'] + len(table['place']) - 1}, {table['place'].shape} nodes")


if __name__ == "__main__":
    main()
