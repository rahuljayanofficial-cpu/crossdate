# Earlier solver, kept until the final numbers are in. crossdate.number has taken its place.
"""The parent: a fit with the right number of turns, made on processors only.

A fit can be smooth, close to papyrus everywhere and still have counted a turn too many or too few; every turn outside of the
place is then on the wrong sheet. A fitting program rarely finds the way back, because all outer turns would have to move by a
whole turn at once. Here they are moved: winding rays say how many sheets lie between two places. Every ray is given a whole number,
from the trusted inside outwards; from there on it says which turn each of its crossings is; and every turn is put where the crossings
with its number are.

    parent, turns, report = correct(fit, rays, first=58)        # fit: model.SpiralMap; rays: load_rays("rays.npz")
    turns.at(winding, turn, z)                                  # the number at a place given in the fit's coordinates

- Turns up to `first` stay where they are. Flow, axis, linear map and dr stay as they are for all; only the gaps change.
- All places are in the fit's own coordinates (winding, turn, height), before its flow: the height there is not the height in the scan.
- `turns.seen` says how many crossings carry a turn's number at a place; 0 means that nobody saw it there and it only shares the room
  between its neighbours. `turns.outermost()` is the last turn that was seen.
- The number of turns out to the fit's last one is free: `report` says which number comes out there.

From the command line:

    python -m crossdate.fit.parent checkpoint_autosave.ckpt umbilicus.json RAYS.npz PARENT.npz --heights 15000 16100
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass

import numba as nb
import numpy as np

from .model import FLOOR, GAP_LR, GAPS, _soft

GRIDS = ((90, 96.0), (180, 48.0), (360, 24.0))  # nodes along the turn, voxels of height between nodes: from coarse to fine
BEYOND = 6                                     # windings outside the last one that take part (a missing turn needs a place to go)
LEAST_GAP = 0.3                                # two turns never come closer than this part of their old distance


@dataclass
class Turns:
    """Where the turns lie, in the coordinates of the fit: turn first + n is at the fit's winding first + n + shift[n, angle, height]. The angle
    node j lies at (j + 0.5) / their number of a turn, the height node k at z0 + k dz (height in the fit, as `SpiralMap.to_spiral` gives it). seen: how many crossings carry the turn's number there."""
    shift: np.ndarray
    seen: np.ndarray
    first: int
    z0: float
    dz: float

    def columns(self, turn, z):
        """The fit's winding for all turns at these places: [place, turn]. Turns never cross."""
        a, z = (np.asarray(v, float).ravel() for v in np.broadcast_arrays(turn, z))
        ni, nj, nk = self.shift.shape
        c = np.clip((z - self.z0) / self.dz, 0, max(nk - 1.001, 0))
        k, y = c.astype(int), a * nj - 0.5
        j, k1, n = np.floor(y).astype(int), np.minimum(c.astype(int) + 1, nk - 1), np.arange(ni)
        fj, fk = (y - j)[:, None], (c - k)[:, None]
        out = np.zeros((len(a), ni))
        for dj in (0, 1):
            jj = j + dj
            nn = np.clip(n[None] + (jj >= nj)[:, None] - (jj < 0)[:, None], 0, ni - 1)                     # the turn closes on its neighbour
            out += np.abs(1 - dj - fj) * ((1 - fk) * self.shift[nn, (jj % nj)[:, None], k[:, None]] + fk * self.shift[nn, (jj % nj)[:, None], k1[:, None]])
        return np.maximum.accumulate(out + n * (1 - LEAST_GAP), 1) + n * LEAST_GAP + self.first

    def outermost(self):
        """The last turn that crossings were found on, by angle and height"""
        ni = len(self.seen)
        return self.first + ni - 1 - np.argmax(self.seen[::-1] > 0, 0)

    def at(self, winding, turn, z, part=4000):
        """The number at a place given in the fit's coordinates: whole on a turn, in between a fraction"""
        w, a, z = (np.asarray(v, float).ravel() for v in np.broadcast_arrays(winding, turn, z))
        out, n = w.copy(), np.arange(self.shift.shape[0]) + self.first
        for q in range(0, len(w), part):
            i = slice(q, q + part)
            c, y = self.columns(a[i], z[i]), w[i]
            m = np.sum(c <= y[:, None], 1) - 1
            r, t = np.arange(len(y)), np.clip(m, 0, len(n) - 2)
            low, high = c[r, t], c[r, t + 1]
            v = n[t] + np.minimum((y - low) / (high - low), 1.0)
            v = np.where(y > c[:, -1], n[-1] + y - c[:, -1], v)
            inside = self.first - 1.0                                                          # from here inwards the fit's own numbers
            v = np.where(m < 0, inside + (y - inside) / np.maximum(c[:, 0] - inside, 1e-3), v)
            out[i] = np.where(y <= inside, y, v)
        return out


def load_rays(path, heights=None):
    """Winding rays: ray_origin_zyx, ray_step_zyx, crossing_offsets, crossing_t, crossing_level (only differences within a ray count).
    `heights` keeps the rays that touch this range."""
    with np.load(path) as f:
        o, u, off, t, v = (f[k] for k in ("ray_origin_zyx", "ray_step_zyx", "crossing_offsets", "crossing_t", "crossing_level"))
    if heights is not None:
        a, b = (o[:, 0] + t[i] * u[:, 0] for i in (off[:-1], off[1:] - 1))
        k = np.flatnonzero((np.maximum(a, b) >= heights[0]) & (np.minimum(a, b) < heights[1]))
        n = np.diff(off)[k]
        new = np.r_[0, np.cumsum(n)]
        c = np.repeat(off[:-1][k] - new[:-1], n) + np.arange(new[-1])
        o, u, off, t, v = o[k], u[k], new, t[c], v[c]
    return dict(origin=o, step=u, offsets=off, t=t, level=v)


def crossings(fit, rays, inner, part=50_000):
    """Every crossing in the fit's own coordinates: ray, winding (not rounded), turn, z (the height before the flow, not the scan's), level; those
    inside winding `inner` are left out."""
    off = np.asarray(rays["offsets"], np.int64)
    out, first = {k: [] for k in ("ray", "winding", "turn", "z", "level")}, 0
    while first < len(off) - 1:
        last = max(int(np.searchsorted(off, off[first] + part, "right")) - 1, first + 1)
        c = slice(off[first], off[last])
        r = np.repeat(np.arange(first, last, dtype=np.int32), np.diff(off[first:last + 1]))
        p = rays["origin"][r].astype(float) + rays["t"][c, None] * rays["step"][r]
        s = fit.to_spiral(p)
        w, a = fit.number(s)
        k = w >= inner
        for name, v in zip(out, (r, w, np.minimum(a, 1 - 1e-7), s[:, 0], rays["level"][c])):
            out[name].append(v[k].astype(v.dtype if v.dtype.kind == "i" else np.float32))
        first = last
    return {k: np.concatenate(v) for k, v in out.items()}


FIRST_LOOKS = ((2, 2.0, 1.2), (2, 2.0, 1.2), (1, 2.0, 1.2), (2, 1.5, 0.8), (1, 1.5, 0.8), (2, 1.5, 0.8), (1, 1.2, 0.6), (0, 1.5, 0.8), (1, 1.0, 0.5), (0, 1.0, 0.5))
#   the way outwards, the surest rays first: grid, what the crossings of a ray have to say together for its number, and by how much more than for any other
WIDE = (0.5, 0.4, 0.3)                         # on every grid: from how many sheets away a crossing says nothing for a turn
INNER, NO = 12, -10_000                       # windings inside `first` that hold the rays; a ray that has no number yet


def _outwards(table):
    """The crossings ray by ray, every ray running outwards: offsets, the ray's count in the numbering of the place it is at (a turn's number
    rises by one where it passes turn 0), the fit's winding minus that count, and the places along the turn and the height."""
    ray, w, a, z = table["ray"], table["winding"], table["turn"], table["z"]
    level = table["level"].astype(np.int32)
    off = np.r_[0, np.flatnonzero(np.diff(ray)) + 1, len(ray)]
    n, start = np.diff(off), off[:-1]
    same = np.r_[False, ray[1:] == ray[:-1]]
    da = np.r_[0, (np.diff(a.astype(float)) + 0.5) % 1 - 0.5] * same
    run = np.r_[0, np.diff(w.astype(float) + a)] * same - da                          # the fit's windings from crossing to crossing
    inwards = np.add.reduceat(run * np.r_[0, np.diff(level)] * same, start) < 0
    way = np.cumsum(da)
    seam = np.round(way - np.repeat(way[start], n) + np.repeat(a[start], n) - a).astype(np.int32)
    del way, run, da
    turned = np.repeat(inwards, n)
    count = np.where(turned, -level, level) + seam
    at = np.where(turned, np.repeat(off[:-1] + off[1:] - 1, n) - np.arange(len(ray)), np.arange(len(ray)))
    count = (count - np.repeat(count[at[start]], n))[at].astype(np.int32)
    return off, count, (w[at] - count).astype(np.float32), a[at], z[at]


def _nodes(a, z, grid, z0, nk):
    return np.minimum((a * grid[0]).astype(np.int16), grid[0] - 1), np.clip(np.round((z - z0) / grid[1]), 0, nk - 1).astype(np.int16)


def _finer(v, old, new, nk):
    """The numbers of a coarser grid read at the nodes of a finer one, along turn and height"""
    j = (np.arange(new[0]) + 0.5) * old[0] / new[0] - 0.5
    j0, f = np.floor(j).astype(int), j - np.floor(j)
    k = np.minimum(np.arange(nk) * new[1] / old[1], v.shape[2] - 1.001)
    k0, g = k.astype(int), k - k.astype(int)
    out = np.empty((v.shape[0], new[0], nk), np.float32)
    for n in range(len(v)):
        inside, outside = v[max(n - 1, 0)], v[min(n + 1, len(v) - 1)]
        row = np.concatenate([inside[-1:], v[n], outside[:1]])                       # the turn closes on its neighbours
        row = row[j0 + 1] * (1 - f)[:, None] + row[j0 + 2] * f[:, None]
        out[n] = row[:, k0] * (1 - g) + row[:, k0 + 1] * g
    return out


@nb.njit(cache=True)
def _around(shift, many, n, j, k, inner):
    """Where turn n lies here (fit's winding minus the turn's number), from the crossings in this node and the eight beside it, and
    how many they are. Turns of the trusted inside lie where the fit has them."""
    ni, nj, nk = many.shape
    if n < inner:
        return 0.0, 50.0
    s = c = 0.0
    for dj in (-1, 0, 1):
        jj, nn = j + dj, n
        if jj < 0:
            jj, nn = jj + nj, n - 1                                              # the turn goes on in the one before
        elif jj >= nj:
            jj, nn = jj - nj, n + 1
        if nn < 0 or nn >= ni:
            continue
        for dk in (-1, 0, 1):
            kk = k + dk
            if 0 <= kk < nk and many[nn, jj, kk] > 0:
                f = (2 - abs(dj)) * (2 - abs(dk)) / 4.0
                s += f * shift[nn, jj, kk]
                c += f * many[nn, jj, kk]
    return (s / c if c > 0 else 0.0), c


@nb.njit(cache=True)
def _word(x, n, j, k, shift, many, inner, ready, wide=0.5):
    """How well a crossing fits to turn n: 1 = it lies on it, 0 = `wide` sheets away or farther, or nothing is known here"""
    if n >= many.shape[0]:
        return 0.0
    if ready:
        s, c = (shift[n, j, k], many[n, j, k]) if n >= inner else (0.0, 50.0)
    else:
        s, c = _around(shift, many, n, j, k, inner)
    if c < 1:
        return 0.0
    lo = hi = 0.0
    a = b = 0
    if ready:
        if n - 1 < inner:
            lo, a = 0.0, 1
        elif many[n - 1, j, k] >= 1:
            lo, a = shift[n - 1, j, k], 1
        if n + 1 < many.shape[0] and many[n + 1, j, k] >= 1:
            hi, b = shift[n + 1, j, k], 1
    space = 1.0 + ((hi - lo) / 2 if a and b else s - lo if a else hi - s if b else 0.0)
    e = abs(x - s) / max(space, 0.5)
    e /= wide
    return c / (c + 1.0) * max(1 - e * e, 0.0)


@nb.njit(cache=True)
def _march(order, off, count, x, j, k, shift, many, inner, number, sure, lead, wide):
    """From the inside outwards: a ray gets its number as soon as two of its crossings lie on turns that are already placed, and from then
    on it places the turns further out itself. sure, lead: what the crossings have to say together for the best number, and by how much more
    than for any other. shift, many: sums that grow on the way. Returns how many rays got a number."""
    new = 0
    for r in order:
        if number[r] != NO:
            continue
        a, b = off[r], off[r + 1]
        best, second, at = 0.0, 0.0, NO
        for c in range(max(int(x[a]) - 45, 0), int(x[a]) + 11):
            v = 0.0
            for q in range(a, min(b, a + 8)):
                if c + count[q] >= 0:
                    v += _word(x[q] - c, c + count[q], j[q], k[q], shift, many, inner, False, wide)
            if v > best:
                second, best, at = best, v, c
            elif v > second:
                second = v
        if best >= sure and best - second >= lead:
            number[r] = at
            new += 1
            for q in range(a, b):
                n = at + count[q]
                if inner <= n < many.shape[0]:
                    shift[n, j[q], k[q]] += x[q] - at
                    many[n, j[q], k[q]] += 1
    return new


@nb.njit(cache=True)
def _places(start, order, x, shape, inner, shift, many):
    """The place of every turn at every node: the middle of all crossings that carry its number here and in the eight nodes around"""
    ni, nj, nk = shape
    v, f = np.empty(4000), np.empty(4000)
    for n in range(inner, ni):
        for j in range(nj):
            for k in range(nk):
                m = 0
                for dj in (-1, 0, 1):
                    jj, nn = j + dj, n
                    if jj < 0:
                        jj, nn = jj + nj, n - 1
                    elif jj >= nj:
                        jj, nn = jj - nj, n + 1
                    if nn < inner or nn >= ni:
                        continue
                    for dk in (-1, 0, 1):
                        kk = k + dk
                        if not 0 <= kk < nk:
                            continue
                        node = (nn * nj + jj) * nk + kk
                        for q in range(start[node], start[node + 1]):
                            if m < 4000:
                                v[m], f[m] = x[order[q]], (2 - abs(dj)) * (2 - abs(dk)) / 4.0
                                m += 1
                if m == 0:
                    many[n, j, k] = 0
                    continue
                o = np.argsort(v[:m])
                half, s = f[:m].sum() / 2, 0.0
                for q in o:
                    s += f[q]
                    if s >= half:
                        mid = v[q]
                        break
                s = c = 0.0
                for q in range(m):
                    if abs(v[q] - mid) < 0.6:
                        s += f[q] * v[q]
                        c += f[q]
                shift[n, j, k], many[n, j, k] = s / c, c


@nb.njit(cache=True)
def _lay(off, count, x, j, k, shift, many, inner, number, turn, slip, wide_):
    """Lays every ray on the turns again. A ray may lose or gain a turn on its way (its own mistake) at the price of `slip` crossings.
    turn: the number of every crossing. Returns how many crossings changed."""
    changed, wide = 0, 3
    m = 2 * wide + 1
    for r in range(len(off) - 1):
        a, n = off[r], off[r + 1] - off[r]
        mid = number[r]
        if mid == NO:                                                            # not laid yet: look at all numbers
            best = 0.6
            for c in range(max(int(x[a]) - 45, 0), int(x[a]) + 11):
                v = 0.0
                for q in range(a, a + n):
                    if c + count[q] >= 0:
                        v += _word(x[q] - c, c + count[q], j[q], k[q], shift, many, inner, True, wide_)
                if v > best:
                    best, mid = v, c
            if mid == NO:
                continue
        gain, back = np.zeros((n, m)), np.zeros((n, m), np.int8)
        for q in range(n):
            for c in range(m):
                t = mid + c - wide + count[a + q]
                here = _word(x[a + q] - (mid + c - wide), t, j[a + q], k[a + q], shift, many, inner, True, wide_) if t >= 0 else 0.0
                if q == 0:
                    gain[q, c] = here
                    continue
                best, at = gain[q - 1, c], c
                for e in range(m):
                    v = gain[q - 1, e] - slip * abs(e - c)
                    if v > best + 1e-9:
                        best, at = v, e
                gain[q, c], back[q, c] = best + here, at
        c = wide
        for e in range(m):
            if gain[n - 1, e] > gain[n - 1, c] + 1e-9:
                c = e
        for q in range(n - 1, -1, -1):
            t = mid + c - wide + count[a + q]
            changed += t != turn[a + q]
            turn[a + q] = t
            if q == n // 2:
                number[r] = mid + c - wide
            c = back[q, c]
    return changed


@nb.njit(cache=True)
def _column(w, c, inner, least, chain):
    """Of all turns seen at a node the heaviest chain in which every turn lies outside the one before. w: places, c: crossings."""
    m = 1
    chain[0] = inner - 1
    for n in range(inner, len(w)):
        if c[n] >= least:
            chain[m] = n
            m += 1
    best, back = np.empty(m), np.empty(m, np.int64)
    for q in range(m):
        sure = c[chain[q]] / (c[chain[q]] + 4) if q else 100.0
        best[q], back[q] = sure, -1
        for e in range(q):
            if w[chain[q]] - w[chain[e]] >= 0.2 * (chain[q] - chain[e]) and best[e] + sure > best[q]:
                best[q], back[q] = best[e] + sure, e
    q, n, keep = int(np.argmax(best)), 0, np.empty(m, np.int64)
    while q >= 0:
        keep[n], q = chain[q], back[q]
        n += 1
    chain[:n] = keep[:n][::-1]
    return n


@nb.njit(cache=True)
def _complete(shift, many, inner, least):
    """Places for all turns: between two turns that were seen the others share the room evenly, outside the last one they follow with the
    fit's own distances. seen (many) stays 0 for all that nobody saw."""
    nt, nj, nk = many.shape
    w, chain = np.zeros(nt), np.empty(nt + 1, np.int64)
    for j in range(nj):
        for k in range(nk):
            for n in range(nt):
                w[n] = n + (shift[n, j, k] if n >= inner else 0.0)
            m = _column(w, many[:, j, k], inner, least, chain)
            for q in range(m):
                a = chain[q]
                b = chain[q + 1] if q + 1 < m else nt
                for n in range(a, b):
                    part = (n - a) / (b - a) * (w[b] - b - w[a] + a) if q + 1 < m else 0.0
                    if n != a:
                        many[n, j, k] = 0
                    if n >= inner:
                        shift[n, j, k] = w[a] - a + part


def solve(table, first, last, z_range=None, grids=GRIDS, looks=FIRST_LOOKS, rounds=(1, 1, 6), slip=1.2, least=0.7, say=None):
    """The places of the turns from the crossings (see `crossings`).

    Every ray gets a whole number: from there on it says which turn each of its crossings is. The numbers start in the trusted inside and
    go outwards from ray to ray (`_march`). Then two steps take turns until nothing changes: every turn is placed in the middle of the
    crossings that carry its number (`_places`), and every ray is laid on the turns again, with its own mistakes allowed for (`_lay`).
    Whole numbers can't drift, and as the turns are placed at the crossings themselves they come to lie on the sheets. This is done on a
    coarse grid first and then on finer ones, each leaning on the one before where it has few crossings. Returns Turns and a report."""
    z0, z1 = z_range or (float(table["z"].min()), float(table["z"].max()))
    base = first - INNER
    rows = lambda grid: max(int(math.ceil((z1 - z0) / grid[1])) + 1, 2)
    off, count, x, a, z = _outwards(table)
    x -= base                                                                    # turn n of the arrays is the turn first - INNER + n
    turns, inner = last + BEYOND + 1 - base, INNER
    number = np.full(len(off) - 1, NO, np.int32)
    ray = np.repeat(np.arange(len(number), dtype=np.int32), np.diff(off))
    order = np.argsort((x + count)[np.minimum(off[:-1] + 1, off[1:] - 1)], kind="stable")
    for g, sure, lead in looks:
        grid = grids[min(g, len(grids) - 1)]
        shape = (turns, grid[0], rows(grid))
        j, k = _nodes(a, z, grid, z0, shape[2])
        c = number[ray]
        q = np.flatnonzero((c != NO) & (c + count >= inner) & (c + count < turns))
        node = ((c + count)[q].astype(np.int64) * shape[1] + j[q]) * shape[2] + k[q]
        many = np.bincount(node, minlength=int(np.prod(shape))).reshape(shape).astype(np.float32)
        shift = np.bincount(node, (x[q] - c[q]), minlength=int(np.prod(shape))).reshape(shape).astype(np.float32)
        new = _march(order, off, count, x, j, k, shift, many, inner, number, sure, lead, WIDE[min(g, len(grids) - 1)])
        if say:
            say(f"turns: grid {grid}, {new} more rays have a number, {int((number != NO).sum())} of {len(number)}")
    c = number[ray]
    turn = np.where(c == NO, NO, c + count).astype(np.int32)
    del ray, c, order
    wide = None
    for g, grid in enumerate(grids):
        shape = (turns, grid[0], rows(grid))
        j, k = _nodes(a, z, grid, z0, shape[2])
        if g:
            wide = _finer(shift, grids[g - 1], grid, shape[2]), _finer(many, grids[g - 1], grid, shape[2])
        shift, many = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        for s in range(rounds[g]):
            ok = np.flatnonzero((turn >= inner) & (turn < shape[0]))
            node = (turn[ok].astype(np.int64) * shape[1] + j[ok]) * shape[2] + k[ok]
            o = np.argsort(node, kind="stable")
            start = np.searchsorted(node[o], np.arange(shape[0] * shape[1] * shape[2] + 1))
            value = x + count - turn                                                      # the fit's winding minus the turn's number
            _places(start, ok[o], value, shape, inner, shift, many)
            if wide is not None:                                                          # few crossings: lean on the coarser grid
                c = np.minimum(wide[1], 1.0)
                shift = np.where(many + c > 0, (many * shift + c * wide[0]) / np.maximum(many + c, 1e-6), 0).astype(np.float32)
                many = many + c
            if s == rounds[g] - 1:
                break
            changed = _lay(off, count, x, j, k, shift, many, inner, number, turn, slip, WIDE[min(g, 2)])
            if say:
                say(f"turns: grid {grid}, round {s + 1}, {changed} of {len(turn)} crossings changed, {int((number != NO).sum())} rays have a number")
            if changed < 3e-3 * len(turn):
                break
    e = np.abs(value - shift[np.clip(turn, 0, turns - 1), j, k])[(turn >= inner) & (turn < turns)]
    _complete(shift, many, inner, least)
    return Turns(shift[inner:], many[inner:], first, z0, grids[-1][1]), dict(rays=len(number), crossings=len(turn), rays_with_a_number=int((number != NO).sum()), crossings_less_than_half_a_turn_from_their_turn=round(float((e < 0.5).mean()), 4))


@nb.njit(cache=True)
def _line(v, a):
    """A row given at angles 0 .. 1, read at a"""
    q = min(max(a, 0.0), 1.0) * (len(v) - 1)
    i = min(int(q), len(v) - 2)
    return v[i] + (q - i) * (v[i + 1] - v[i])


@nb.njit(cache=True)
def _width(l, dr, scale, s4):
    return FLOOR + (dr - FLOOR) * _soft(4.0 + scale * l * GAP_LR) / s4


@nb.njit(cache=True)
def _number(want, dr, scale, s4):
    y = max((want - FLOOR) / (dr - FLOOR) * s4, 1e-9)
    return ((y if y > 20 else math.log(math.expm1(y))) - 4.0) / (scale * GAP_LR)


@nb.njit(cache=True)
def _gap_at(row, index, w, a, dr, scale, s4):
    """The gap outside turn w at angle a as the fit reads it from its row of numbers"""
    top = index[-1]
    v = min((index[w] + (index[w + 1] - index[w]) * a) / top * (top - 1), top - 1.0)
    k = min(int(v), int(top) - 2)
    return _width(row[k] * (1 - v + k) + row[k + 1] * (v - k), dr, scale, s4)


@nb.njit(cache=True)
def _wind(row, index, first, here, goal, dr, scale, least):
    """Sets one row of gap numbers from turn `first` outwards so that every turn comes to lie where `goal` [angle, turn] wants it. A gap is
    always measured from where the turn inside really lies, so small errors of the grid never add up. here: radius of turn `first`."""
    na, turns, top, s4 = goal.shape[0], len(index) - 1, index[-1], _soft(4.0)
    old, forced, m, ready = row.copy(), 0, 0, True                              # the first number belongs to the end of the turn inside, too: it stays
    while m * top / (top - 1) < index[first]:
        m += 1
    for w in range(first, turns):
        while m < top and m * top / (top - 1) < index[w + 1]:
            if not ready:
                a = (m * top / (top - 1) - index[w]) / (index[w + 1] - index[w])
                want = _line(goal[:, w + 1], a) - _line(here, a)
                forced += want < least
                want = max(want, least)
                if abs(want - _width(old[m], dr, scale, s4)) > 1e-3:
                    row[m] = _number(want, dr, scale, s4)
            ready = False
            m += 1
        if w + 1 < turns and m < top:                                            # the end of this turn reads the first number of the next
            a = (m * top / (top - 1) - index[w + 1]) / (index[w + 2] - index[w + 1])
            want = max(_line(goal[:, w + 2], a) - _line(here, a) - _gap_at(row, index, w, a, dr, scale, s4), least)
            if abs(want - _width(old[m], dr, scale, s4)) > 1e-3:
                row[m] = _number(want, dr, scale, s4)
            ready = True
        for j in range(na):
            here[j] += _gap_at(row, index, w, min(j / (na - 1.0), 1 - 1e-9), dr, scale, s4)
    return forced


def regap(fit, turns):
    """New gap numbers for the fit: every turn goes to its place. Returns them and how many gaps had to be kept open by force."""
    first, last, na = turns.first, fit.turns, 361
    logits, forced = fit.gaps.astype(np.float64), 0
    ta = np.minimum(np.arange(na) / (na - 1.0), 1 - 1e-9)
    n = np.minimum(np.arange(last + 1 - first), len(turns.shift) - 1)
    more = np.arange(last + 1 - first) - n                                               # turns outside the last one that has a place
    for g, z in enumerate(fit.gap_heights()):
        place = turns.columns(ta, np.clip(z, turns.z0, turns.z0 + turns.dz * (turns.shift.shape[2] - 1)))[:, n] + more
        r = fit.radii(ta, z)
        goal = r.copy()
        for j in range(na):
            goal[j, first:] = np.interp(place[j], np.arange(last + 1), r[j]) + np.maximum(place[j] - last, 0) * fit.dr
        forced += _wind(logits[g], fit.index, first, r[:, first].copy(), goal, fit.dr, float(fit.scale), 2.6)
    return logits.astype(np.float32), forced


def tell(turns, last):
    """What was changed, for the report: whole turns added or taken out by winding of the fit, and the number at the fit's last turn"""
    ni, nj, nk = turns.shift.shape
    a, z = (v.ravel() for v in np.meshgrid((np.arange(nj)[:: max(nj // 90, 1)] + 0.5) / nj, turns.z0 + turns.dz * np.arange(nk)[:: max(nk // 60, 1)], indexing="ij"))
    ws = np.arange(turns.first, last + 1)
    add = np.stack([turns.at(float(w), a, z) - w for w in ws])
    by = {f"{w}-{min(w + 9, last)}": dict(more=round(float((add[w - ws[0]:w - ws[0] + 10] >= 0.5).mean()), 3), fewer=round(float((add[w - ws[0]:w - ws[0] + 10] <= -0.5).mean()), 3), middle=round(float(np.median(add[w - ws[0]:w - ws[0] + 10])), 2)) for w in range(ws[0], last + 1, 10)}
    n = np.round(add[-1] + last).astype(int)
    v, c = np.unique(n, return_counts=True)
    return dict(turns_added_by_winding=by, number_at_the_last_turn=dict(turn=last, share_of_places={str(int(k)): round(float(m / n.size), 4) for k, m in zip(v, c)}, median=float(np.median(n)), by_tenth_of_the_turn=[round(float(np.median(x)), 1) for x in np.array_split(n.reshape(-1, len(np.unique(z))), 10)]))


def finish(fit, turns, report, last=135):
    """From the places of the turns to the corrected fit: new gaps, and what the report has to say about them"""
    logits, forced = regap(fit, turns)
    report.update(first=turns.first, gaps_kept_open=forced, **tell(turns, last))
    return fit.with_gaps(logits), report


def correct(fit, rays, first=58, last=135, say=None, **keys):
    """rays: load_rays(...). Returns the corrected fit (SpiralMap), the places of its turns (Turns), and a report. Where memory is short, call
    crossings(), solve() and finish() one after the other: solve() doesn't need the fit."""
    turns, report = solve(crossings(fit, rays, first - INNER), first, last, say=say, **keys)
    parent, report = finish(fit, turns, report, last)
    return parent, turns, report


def save(path, parent, turns, report):
    """The parent as numbers: the gap rows (villa's name, with their place in the whole grid) and the places of the turns. Everything else is
    the fit's."""
    np.savez_compressed(path, **{GAPS: parent.gaps[None, None], GAPS + ".first_row": parent.gap_first, GAPS + ".rows": parent.gap_rows}, shift=turns.shift.astype(np.float16), seen=np.minimum(turns.seen, 1000).astype(np.float16), first=turns.first, z0=turns.z0, dz=turns.dz, report=json.dumps(report))


def load(path, fit):
    """The parent that `save` wrote, on top of the fit it was made from: the corrected fit and the places of its turns"""
    with np.load(path) as f:
        g, first, rows = f[GAPS][0, 0], int(f[GAPS + ".first_row"]), int(f[GAPS + ".rows"])
        turns = Turns(f["shift"].astype(np.float32), f["seen"].astype(np.float32), int(f["first"]), float(f["z0"]), float(f["dz"]))
    if rows != fit.gap_rows or g.shape[1] != fit.gaps.shape[1]:
        raise ValueError("this parent belongs to a fit with another grid")
    out = fit.gaps.copy()
    a, b = max(first, fit.gap_first), min(first + len(g), fit.gap_first + len(out))
    out[a - fit.gap_first:b - fit.gap_first] = g[a - first:b - first]
    return fit.with_gaps(out), turns


def main():
    p = argparse.ArgumentParser(prog="python -m crossdate.fit.parent", description="Set a fit's number of turns right from winding rays")
    p.add_argument("fit"), p.add_argument("axis"), p.add_argument("rays"), p.add_argument("out")
    p.add_argument("--heights", nargs=2, type=float), p.add_argument("--first", type=int, default=58), p.add_argument("--last", type=int, default=135)
    a = p.parse_args()
    from ..export.sources import load_fit                                                 # reads the published checkpoint and a file of its numbers
    fit = load_fit(a.fit, a.axis, None if a.heights is None else (a.heights[0] - 100, a.heights[1] + 100))
    parent, turns, report = correct(fit, load_rays(a.rays, a.heights), a.first, a.last, print)
    save(a.out, parent, turns, report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
