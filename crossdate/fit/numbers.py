# Earlier solver, kept until the final numbers are in. crossdate.number has taken its place.
"""Every sheet crossing gets the number of its turn, and the turns are laid through the crossings.

Short pieces of winding rays know the count from sheet to sheet, but not which turn they start on. Neighbouring rays cross the same
sheets a few voxels away, so the pieces can be tied to each other, all the way in to windings whose numbers are trusted:

1. links between crossings of different rays that lie on one sheet beyond doubt (close along the sheet, nearly the same winding);
2. single steps of a ray that most of its neighbours contradict take the neighbours' count;
3. pieces join from the surest votes on; then all sets of pieces that break less weight one turn up or down move together (minimum cuts,
   from coarse clusters to single pieces: the best solution, as the cost is convex); then every piece may break where that is cheaper;
4. each turn is a robust middle of the crossings that carry its number; turns keep their order.

    table = dict(ray=..., winding=..., turn=..., z=..., level=...)     # crossings, piece after piece, in a fit's own numbering
    n, report = solve(table, inner=57.5)                               # whole numbers; NONE where nothing ties a crossing to the inside
    turns = surface(table, n, first=46, last=150)                      # dict: place [turn, angle, height], seen, first, z0, dz
    x = number(turns, winding, turn, z)                                # between which two turns does a place lie? (whole number plus share)

Winding: not rounded, turn w of the fit lies where it is the whole number w.  Turn (0 to 1) is the angle; turn 1 of winding w is turn 0 of w + 1.
"""
from __future__ import annotations

import math
import time

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from ..nearest import nearest

NONE = -9999                                   # the number of a crossing that nothing ties to the inside
LEVELS = ((8., .97), (4., .95), (2.5, .95), (1.5, .9), (1., .85), (.6, .8), (.3, .7), (.1, .6), (.01, .5), (.001, 0.))   # votes needed to join, and their share


# ---------------------------------------------------------------- rays and links

def steps(table):
    """Along every piece: change of the number from the crossing before (0 at its start), whether there is one before, offsets of the pieces,
    and the windings of the next crossings inside and outside on the ray (NaN at its ends)."""
    r, w, a, level = table["ray"], table["winding"].astype(np.float64), table["turn"].astype(np.float64), table["level"].astype(np.int64)
    same = np.r_[False, r[1:] == r[:-1]]
    off = np.r_[np.flatnonzero(~same), len(r)]
    da = np.r_[0, np.diff(a)]
    wrapped = (da + .5) % 1 - .5
    run = np.r_[0, np.diff(w + a)] * same - wrapped * same                       # windings of the fit from crossing to crossing
    dl = np.r_[0, np.diff(level)] * same
    way = np.where(np.add.reduceat(dl * run, off[:-1]) < 0, -1, 1)               # does the ray count inwards or outwards?
    step = (dl * np.repeat(way, np.diff(off)) + np.round(wrapped - da) * same).astype(np.int32)
    before = np.where(same, w - run, np.nan)
    after = np.where(np.r_[same[1:], False], w + np.r_[run[1:], 0], np.nan)
    lo, hi = np.fmin(before, after), np.fmax(before, after)
    return step, same, off, np.where(lo < w, lo, np.nan).astype(np.float32), np.where(hi > w, hi, np.nan).astype(np.float32)


def _sureness(w, i, j, dw, lo, hi):
    """Winding difference in parts of the gap between sheets there (0 = the same place, 0.5 = halfway to the next sheet)"""
    wi = w[i].astype(np.float64)
    wj = wi + dw
    shift, out = wj - w[j], dw >= 0
    a, b = np.where(out, hi[i] - wi, wi - lo[i]), np.where(out, wj - (lo[j] + shift), (hi[j] + shift) - wj)       # towards each other
    c, d = np.where(out, wi - lo[i], hi[i] - wi), np.where(out, (hi[j] + shift) - wj, wj - (lo[j] + shift))       # the other side, where a ray ends
    g = np.fmin(a, b)
    g = np.where(np.isnan(g), np.fmin(c, d), g)
    return (np.abs(dw) / np.clip(np.where(np.isnan(g), .8, g), .1, 1.2)).astype(np.float32)


def links(table, lo, hi, dr, k=12, reach=60., most=.2, sure=.45, far=30., scale=70., part=40_000, workers=2):
    """Pairs of crossings of different rays on one sheet: i, j, number of j minus number of i (0, or 1 or -1 across turn 0), weight 0 to 1.
    Only pairs under `most` windings and under `sure` gaps apart; `reach`, `far` in voxels along the sheet; `scale`: voxels a winding counts in the search."""
    w, a, z, r = (table[n] for n in ("winding", "turn", "z", "ray"))
    n, radius = len(w), 94 * dr
    g0, g1 = np.flatnonzero(a < .02), np.flatnonzero(a > .98)
    ids = np.r_[np.arange(n), g0, g1].astype(np.int32)
    jump = np.r_[np.zeros(n, np.int8), np.full(len(g0), 1, np.int8), np.full(len(g1), -1, np.int8)]
    x = np.c_[(a[ids].astype(np.float64) + jump) * math.tau * radius, z[ids], (w[ids] - jump) * scale]
    tree = cKDTree(x, leafsize=32, balanced_tree=False, compact_nodes=False)
    last, out = np.zeros(n, np.float32), ([], [], [], [])
    for c in range(0, n, part):
        m = min(part, n - c)
        d, j = nearest(tree, x[c:c + m], k + 1, reach, workers)
        last[c:c + m] = np.where(np.isfinite(d[:, -1]), d[:, -1], 1e9)
        i, j, d = np.repeat(np.arange(c, c + m, dtype=np.int32), k + 1), j.ravel(), d.ravel()
        ok = j < len(ids)
        i, j, d = i[ok], j[ok], d[ok]
        t = ids[j]
        ok = (r[i] != r[t]) & ((i < t) | (d > last[t] + 1e-3))                   # every pair once
        i, j, t = i[ok], j[ok], t[ok]
        dw = (x[j, 2] - x[i, 2]) / scale
        ok = np.abs(dw) < most
        i, j, t, dw = i[ok], j[ok], t[ok], dw[ok]
        u = _sureness(w, i, t, dw, lo, hi)
        ds = np.hypot((x[j, 0] - x[i, 0]) / radius * (w[i] + .5) * dr, x[j, 1] - x[i, 1])
        ok = u < sure
        for o, v in zip(out, (i, t, jump[j], ((1 - 2 * u) * np.exp(-.5 * (ds / far) ** 2)).astype(np.float32))):
            o.append(v[ok])
    return tuple(np.concatenate(v) for v in out)


def on_pieces(table, z, points, dr, reach=20., most=.15, sure=.35, scale=70., near=3, workers=2):
    """Which crossings lie on which hand-checked pieces of papyrus?  z: the crossings' height in the points' coordinates; points = dict(winding, turn, z, piece, turns):
    places on the pieces in the fit's numbering, with the turns made along the piece.  Returns crossing, piece, turns made along the piece there"""
    _, _, _, lo, hi = steps(table)
    w, a, radius = table["winding"], table["turn"], 94 * dr
    pw, pa, m = points["winding"], points["turn"].astype(np.float64), points["turns"].astype(np.int32)
    g0, g1 = np.flatnonzero(pa < .02), np.flatnonzero(pa > .98)
    ids, s = np.r_[np.arange(len(pw)), g0, g1], np.r_[np.zeros(len(pw), int), np.ones(len(g0), int), np.full(len(g1), -1)]
    x = np.c_[(pa[ids] + s) * math.tau * radius, points["z"][ids], (pw[ids] - s) * scale]
    tree, out = cKDTree(x, leafsize=32, balanced_tree=False, compact_nodes=False), []
    for c in range(0, len(w), 200_000):
        q = slice(c, c + 200_000)
        d, k = nearest(tree, np.c_[a[q].astype(np.float64) * math.tau * radius, z[q], w[q].astype(np.float64) * scale], near, reach, workers)
        i, n = np.nonzero(np.isfinite(d))
        k, i = k[i, n], i + c
        dw = x[k, 2] / scale - w[i]
        up, down = hi[i] - w[i], w[i] - lo[i]                                    # gaps to the next sheets on the ray
        gap = np.clip(np.where(np.isnan(np.where(dw >= 0, up, down)), np.where(np.isnan(np.fmin(up, down)), .8, np.fmin(up, down)), np.where(dw >= 0, up, down)), .1, 1.2)
        ok = (np.abs(dw) < most) & (np.abs(dw) < sure * gap)
        i, k, n = i[ok], k[ok], n[ok]
        piece = points["piece"][ids[k]]
        o = np.lexsort((n, piece, i))
        i, k, piece = i[o], k[o], piece[o]
        first = np.r_[True, (np.diff(i) != 0) | (np.diff(piece) != 0)] if len(i) else np.zeros(0, bool)
        out.append((i[first], piece[first], (m[ids[k]] - s[k])[first]))
    return tuple(np.concatenate(v) for v in zip(*out))


def ties_to_pieces(table, z, points, dr, weight=1., least=3, **how):
    """A hand-checked piece is one sheet: its crossings are tied to one in its middle (i, j, number of j minus number of i, weight), for `solve(ties=...)`"""
    i, piece, m = on_pieces(table, z, points, dr, **how)
    o = np.argsort(piece, kind="stable")
    i, piece, m = i[o], piece[o], m[o]
    start = np.flatnonzero(np.r_[True, np.diff(piece) != 0])
    n = np.diff(np.r_[start, len(piece)])
    hub = np.repeat(start + n // 2, n)
    k = (np.repeat(n, n) >= least) & (i[hub] != i)
    return i[hub][k].astype(np.int32), i[k].astype(np.int32), (m - m[hub])[k].astype(np.int32), np.full(int(k.sum()), weight, np.float32)


@nb.njit(cache=True)
def _both_ways(n, i, j, d, wt):
    """The links by crossing, in both directions: start, other end, difference, weight"""
    start = np.zeros(n + 1, np.int64)
    for x in range(len(i)):
        start[i[x] + 1] += 1
        start[j[x] + 1] += 1
    for x in range(n):
        start[x + 1] += start[x]
    at = start[:-1].copy()
    to, dd, ww = np.empty(start[-1], np.int32), np.empty(start[-1], np.int8), np.empty(start[-1], np.float32)
    for x in range(len(i)):
        for p, q, e in ((i[x], j[x], np.int8(d[x])), (j[x], i[x], np.int8(-d[x]))):
            to[at[p]] = q
            dd[at[p]] = e
            ww[at[p]] = wt[x]
            at[p] += 1
    return start, to, dd, ww


@nb.njit(cache=True)
def _step_votes(step, off, piece, count, start, to, dd, ww):
    """What neighbouring rays say about every step of a ray: weight for its count, for the best other count, and by how much that differs"""
    n = len(step)
    own, other, by, h = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.int8), np.zeros(9)
    for r in range(len(off) - 1):
        for i in range(off[r] + 1, off[r + 1]):
            h[:] = 0
            for x in range(start[i], start[i + 1]):
                for y in range(start[i - 1], start[i]):
                    if piece[to[y]] != piece[to[x]]:
                        continue
                    e = (count[to[x]] - count[to[y]]) - (step[i] + dd[x] - dd[y])
                    if -4 <= e <= 4:
                        h[e + 4] += min(ww[x], ww[y])
            own[i] = h[4]
            h[4] = -1
            b = int(np.argmax(h))
            other[i] = h[b]
            by[i] = b - 4
    return own, other, by


def _steps_put_right(step, off, both, rounds=3, clear=1.6, least=.5):
    """Steps that most of the neighbouring rays contradict take their count.  Returns the steps, and the weight for and against each"""
    step, piece, changed = step.copy(), np.repeat(np.arange(len(off) - 1, dtype=np.int32), np.diff(off)), 0
    for k in range(rounds + 1):
        c = np.cumsum(step)
        own, other, by = _step_votes(step, off, piece, (c - c[off[:-1]][piece]).astype(np.int32), *both)
        wrong = (other > clear * own) & (other > least)
        if k == rounds or not wrong.any():
            return step, own, other, changed
        step[wrong] += by[wrong]
        changed += int(wrong.sum())


# ---------------------------------------------------------------- clusters with a common number

@nb.njit(cache=True)
def _find(up, add, i):
    r, p = i, 0
    while up[r] != r:
        p += add[r]
        r = up[r]
    q = p
    while up[i] != i:
        nx, pp = up[i], add[i]
        up[i] = r
        add[i] = q
        q -= pp
        i = nx
    return r, p


@nb.njit(cache=True)
def _join(up, add, size, to, by, order):
    """Join every cluster with its best partner (the partner's number minus its own = by)"""
    n = 0
    for c in order:
        (a, p), (b, q) = _find(up, add, c), _find(up, add, to[c])
        if a == b:
            continue
        d = by[c] + p - q
        if size[a] < size[b]:
            up[a] = b
            add[a] = -d
            size[b] += size[a]
        else:
            up[b] = a
            add[b] = d
            size[a] += size[b]
        n += 1
    return n


@nb.njit(cache=True)
def _flat(up, add):
    r, p = np.empty(len(up), np.int32), np.empty(len(up), np.int32)
    for i in range(len(up)):
        r[i], p[i] = _find(up, add, i)
    return r, p


@nb.njit(cache=True)
def _best(key, wt, nc, votes, share, only0):
    """The best partner of every cluster by its lead over the second-best difference (only0: only partners that fit as they are)"""
    to, by, lead = np.full(nc, -1, np.int32), np.zeros(nc, np.int32), np.zeros(nc, np.float32)
    x, n = 0, len(key)
    while x < n:
        pair, s1, s2, total, d = key[x] >> 10, 0.0, 0.0, 0.0, 0
        while x < n and (key[x] >> 10) == pair:
            total += wt[x]
            if wt[x] > s1:
                s2, s1, d = s1, wt[x], int(key[x] & 1023) - 512
            elif wt[x] > s2:
                s2 = wt[x]
            x += 1
        if s1 - s2 < votes or s1 < share * total or (only0 and d != 0):
            continue
        a, b = int(pair // nc), int(pair % nc)
        for p, q, e in ((a, b, d), (b, a, -d)):
            if s1 - s2 > lead[p]:
                lead[p] = s1 - s2
                to[p] = q
                by[p] = e
    return to, by, lead


@nb.njit(cache=True)
def _keys(i, j, d, wt, root, p, nc, key, kw):
    m = 0
    for x in range(len(i)):
        a, b = root[i[x]], root[j[x]]
        if a == b:
            continue
        e = d[x] + p[i[x]] - p[j[x]]
        if e <= -512 or e >= 512:
            continue
        if a > b:
            a, b, e = b, a, -e
        key[m] = ((np.int64(a) * nc + b) << 10) + e + 512
        kw[m] = wt[x]
        m += 1
    return m


@nb.njit(cache=True)
def _squeeze(key, wt):
    m = 0
    for x in range(len(key)):
        if m and key[m - 1] == key[x]:
            wt[m - 1] += wt[x]
        else:
            key[m] = key[x]
            wt[m] = wt[x]
            m += 1
    return m


def _between(links_, root, p, nc, part=2_000_000):
    """The links between different clusters, summed by pair and difference: sorted keys ((a * nc + b) << 10) + difference + 512, and weights"""
    i, j, d, wt = links_
    keys, sums = np.empty(0, np.int64), np.empty(0, np.float32)
    for c in range(0, max(len(i), 1), part):
        q = slice(c, c + part)
        key, kw = np.empty(len(i[q]), np.int64), np.empty(len(i[q]), np.float32)
        m = _keys(i[q], j[q], d[q], wt[q], root, p, nc, key, kw)
        key, kw = np.r_[keys, key[:m]], np.r_[sums, kw[:m]]
        o = np.argsort(key)
        key, kw = key[o], kw[o]
        m = _squeeze(key, kw)
        keys, sums = key[:m].copy(), kw[:m].copy()
    return keys, sums


def _merge(n, links_, start, ground, ground_number, levels=LEVELS, only0=False):
    """First numbers: clusters join in the order of their votes.  start = (first crossing of the piece, count from there).  Returns numbers (NONE:
    not tied to the ground) and the clusters after every level"""
    nc = n + 1                                                                   # the last one is the ground, with number 0
    up, add = np.r_[start[0], n].astype(np.int32), np.r_[start[1], 0].astype(np.int32)
    size = np.bincount(up, minlength=nc).astype(np.int64)
    if len(ground):
        key = (up[ground].astype(np.int64) << 10) + ground_number - add[ground] + 256
        u, c = np.unique(key, return_counts=True)
        u = u[np.lexsort((-c, u >> 10))]
        u = u[np.r_[True, np.diff(u >> 10) != 0]]                                # the number most of a piece's trusted crossings speak for
        r = (u >> 10).astype(np.int32)
        up[r], add[r] = n, (u & 1023).astype(np.int32) - 256
        size[n] += size[r].sum()
    root, p = _flat(up, add)
    key, kw = _between(links_, root, p, nc)
    kept = []
    for votes, share in levels:
        for _ in range(15):
            if not len(key):
                break
            to, by, lead = _best(key, kw, nc, votes, share, only0)
            c = np.flatnonzero(to >= 0)
            if not len(c):
                break
            joined = _join(up, add, size, to, by, c[np.argsort(-lead[c])].astype(np.int64))
            root, p = _flat(up, add)
            pair = key >> 10
            key, kw = _between(((pair // nc).astype(np.int32), (pair % nc).astype(np.int32), ((key & 1023) - 512).astype(np.int16), kw), root, p, nc)
            if joined < 3:
                break
        kept.append(root[:n].copy())
    return np.where(root[:n] == root[n], p[:n] - p[n], NONE).astype(np.int32), kept


@nb.njit(cache=True)
def _arcs(n, i, j, cap):
    """Both directions of every edge by node: first arc of a node, other end, the same edge seen from there, what is left of its capacity"""
    first = np.zeros(n + 1, np.int64)
    for e in range(len(i)):
        first[i[e] + 1] += 1
        first[j[e] + 1] += 1
    for x in range(n):
        first[x + 1] += first[x]
    at = first[:-1].copy()
    to, twin, left = np.empty(2 * len(i), np.int32), np.empty(2 * len(i), np.int32), np.empty(2 * len(i), np.int32)
    for e in range(len(i)):
        x, y = at[i[e]], at[j[e]]
        at[i[e]] += 1
        at[j[e]] += 1
        to[x], to[y], twin[x], twin[y] = j[e], i[e], y, x
        left[x] = left[y] = cap[e]
    return first, to, twin, left


@nb.njit(cache=True)
def _min_cut(n, i, j, cap, gain):
    """Which nodes move?  Minimum cut between gains (> 0, lost if the node stays) and costs (< 0, paid if it moves), with edges of the same capacity in both
    directions; the search trees of Boykov and Kolmogorov (2004).  The smallest best set moves."""
    free, root, orphan = -1, -2, -3
    first, to, twin, left = _arcs(n, i, j, cap)
    rest = gain.copy()                                                           # what a node still gives (> 0) or takes (< 0)
    up, takes = np.full(n, free, np.int64), np.zeros(n, np.bool_)                # arc to the parent; does the node hang on the taking side?
    stamp, depth = np.zeros(n, np.int64), np.zeros(n, np.int64)
    queue, waiting, head, tail = np.empty(n + 1, np.int64), np.zeros(n, np.bool_), 0, 0
    lost, time_, node = np.empty(4 * n + 10, np.int64), 0, -1
    for x in range(n):
        if rest[x] != 0:
            takes[x], up[x], depth[x] = rest[x] < 0, root, 1
            queue[tail], tail, waiting[x] = x, tail + 1, True
    while True:
        if node >= 0 and up[node] == free:
            node = -1
        while node < 0 and head != tail:
            x = queue[head]
            head, waiting[x] = (head + 1) % (n + 1), False
            if up[x] != free:
                node = x
        if node < 0:
            break
        meet, side = -1, takes[node]
        for e in range(first[node], first[node + 1]):                            # the tree grows, or meets the other one
            if (left[twin[e]] if side else left[e]) <= 0:
                continue
            y = to[e]
            if up[y] != free and takes[y] != side:
                meet = twin[e] if side else e
                break
            if up[y] == free or (stamp[y] <= stamp[node] and depth[y] > depth[node]):
                new = up[y] == free
                takes[y], up[y], stamp[y], depth[y] = side, twin[e], stamp[node], depth[node] + 1
                if new and not waiting[y]:
                    queue[tail], tail, waiting[y] = y, (tail + 1) % (n + 1), True
        time_ += 1
        if meet < 0:
            node = -1
            continue
        a, b, much, orphans = to[twin[meet]], to[meet], left[meet], 0
        x = a
        while up[x] != root:
            much, x = min(much, left[twin[up[x]]]), to[up[x]]
        much, x = min(much, rest[x]), b
        while up[x] != root:
            much, x = min(much, left[up[x]]), to[up[x]]
        much = min(much, -rest[x])
        left[meet] -= much
        left[twin[meet]] += much
        for x, sign in ((a, 1), (b, -1)):                                        # the flow runs along both trees; used-up arcs cut parts of them off
            while up[x] != root:
                e = up[x]
                q = twin[e] if sign > 0 else e
                left[q] -= much
                left[twin[q]] += much
                if left[q] == 0:
                    up[x], lost[orphans], orphans = orphan, x, orphans + 1
                x = to[e]
            rest[x] -= sign * much
            if rest[x] == 0:
                up[x], lost[orphans], orphans = orphan, x, orphans + 1
        h = 0
        while h < orphans:                                                       # they look for a new parent, or become free
            x = lost[h]
            h, best, near, side = h + 1, -1, 1 << 60, takes[lost[h]]
            for e in range(first[x], first[x + 1]):
                y = to[e]
                if (left[e] if side else left[twin[e]]) <= 0 or takes[y] != side or up[y] == free or up[y] == orphan:
                    continue
                d, z, holds = 0, y, True
                while True:
                    if stamp[z] == time_:
                        d += depth[z]
                        break
                    d += 1
                    if up[z] == root:
                        stamp[z], depth[z] = time_, 1
                        break
                    if up[z] == orphan or up[z] == free:
                        holds = False
                        break
                    z = to[up[z]]
                if not holds:
                    continue
                if d < near:
                    near, best = d, e
                z = y
                while stamp[z] != time_:
                    stamp[z], depth[z] = time_, d
                    d, z = d - 1, to[up[z]]
            if best >= 0:
                up[x], stamp[x], depth[x] = best, time_, near + 1
                continue
            up[x], stamp[x] = free, 0
            for e in range(first[x], first[x + 1]):
                y = to[e]
                if takes[y] != side or up[y] == free:
                    continue
                if (left[e] if side else left[twin[e]]) > 0 and not waiting[y]:
                    queue[tail], tail, waiting[y] = y, (tail + 1) % (n + 1), True
                if up[y] >= 0 and to[up[y]] == x:
                    up[y] = orphan
                    if orphans >= len(lost):
                        lost = np.concatenate((lost, np.empty(len(lost), np.int64)))
                    lost[orphans], orphans = y, orphans + 1
    return (up != free) & ~takes


def cut_moves(p, a, b, e, w, fixed, rounds=8, limit=math.inf, scale=100):
    """Whole numbers p that make the sum of w * |p[b] - p[a] - e| smallest: every set that gains by one turn up (or down) moves as one, found by a minimum
    cut, until no set gains.  The best solution if it ends by itself, because the cost is convex; `rounds` (up and down) and `limit` (seconds) end it earlier."""
    n, w, t0, idle, sign = len(p), np.maximum(np.round(w * scale), 1).astype(np.int64), time.time(), 0, 1
    p, held = p.astype(np.int64).copy(), np.where(fixed, 2 ** 40, 0)
    for _ in range(2 * rounds):
        r = np.sign(p[b] - p[a] - e) * sign
        gain = (np.bincount(a, r * w, n) - np.bincount(b, r * w, n)).astype(np.int64) - held
        k = r == 0
        move = _min_cut(n, a[k].astype(np.int32), b[k].astype(np.int32), np.minimum(w[k], 2 ** 30).astype(np.int32), gain)
        p[move] += sign
        idle, sign = 0 if move.any() else idle + 1, -sign
        if idle >= 2 or time.time() - t0 > limit:
            break
    return p


@nb.njit(cache=True)
def _pieces(n, off, step, along, start, to, dd, ww, fixed, reach, two, order):
    """Every piece in turn takes the numbers that break the least weight while its neighbours are held; any of its steps may break (cost: along)"""
    width, moved = 2 * reach + 1, 0
    longest = 1
    for r in range(len(off) - 1):
        longest = max(longest, off[r + 1] - off[r])
    cost, back, best, new = np.empty((longest, width)), np.empty((longest, width), np.int8), np.empty(width), np.empty(width)
    for r in order:
        f, m = off[r], off[r + 1] - off[r]
        for q in range(m):
            i = f + q
            cost[q] = 1e6 if fixed[i] else 1e-4
            cost[q, reach] = 0
            for x in range(start[i], start[i + 1]):
                t = n[to[x]] - dd[x] - n[i]
                for o in range(width):
                    e = abs(o - reach - t)
                    if e:
                        cost[q, o] += ww[x] * (1.0 if e == 1 else two)
        best[:] = cost[0]
        for q in range(1, m):
            broken = n[f + q] - n[f + q - 1] - step[f + q]
            for o in range(width):
                low, at = 1e18, 0
                for p in range(width):
                    e = abs(broken + o - p)
                    c = best[p] + (0.0 if e == 0 else along[f + q] * (1.0 if e == 1 else two))
                    if c < low:
                        low, at = c, p
                new[o] = low + cost[q, o]
                back[q, o] = at
            best[:] = new
        o = int(np.argmin(best))
        for q in range(m - 1, -1, -1):
            if o != reach:
                moved += 1
                n[f + q] += o - reach
            if q:
                o = back[q, o]
    return moved


@nb.njit(cache=True)
def _broken(n, start, to, dd, ww, band, bands):
    b, t = np.zeros(bands), np.zeros(bands)
    for i in range(len(n)):
        if n[i] < -5000:
            continue
        for x in range(start[i], start[i + 1]):
            if n[to[x]] < -5000:
                continue
            t[band[i]] += ww[x] / 2
            if n[to[x]] - n[i] != dd[x]:
                b[band[i]] += ww[x] / 2
    return b, t


BANDS = (58, 64, 78, 92, 108)                  # borders of the windings that the report splits by


def solve(table, known=None, ties=None, inner=57.5, dr=14.95, along=3., two=1.5, cycles=3, limit=40., seconds=math.inf, workers=2, say=None):
    """A whole number for every crossing.  Crossings inside winding `inner` keep the fit's own number, and those with a number in
    `known` (NONE: open) keep that one: so stretches of height solved one after the other fit together.  ties: more pairs of
    crossings known to lie on one sheet, as (i, j, number of j minus number of i, weight); see `ties_to_pieces`.  along: weight of a step of a ray (a side link weighs up
    to 1).  cycles: how often clusters are built (coarse to fine) and moved, then the pieces themselves, then steps broken; limit: seconds for the cuts between pieces.
    Returns numbers (NONE: tied to nothing) and a report."""
    t0, tell, w, n_ = time.time(), say or (lambda *a: None), table["winding"], len(table["ray"])
    step0, same, off, lo, hi = steps(table)
    i, j, d, wt = links(table, lo, hi, dr, workers=workers)
    if ties is not None and len(ties[0]):
        i, j, d, wt = (np.r_[p, np.asarray(q).astype(p.dtype)] for p, q in zip((i, j, d, wt), ties))
    both = _both_ways(n_, i, j, d, wt)
    step, own, other, changed = _steps_put_right(step0, off, both)
    weight = (along * np.clip((own + .5) / (own + other + .5), .1, 1)).astype(np.float32)
    fixed = (w < inner) & (np.abs(w - np.round(w)) < .3)
    trusted = np.where(fixed, np.round(w), NONE).astype(np.int32)
    if known is not None:
        trusted = np.where(known != NONE, known, trusted).astype(np.int32)
        fixed = trusted != NONE
    ground, count, band, after = np.flatnonzero(fixed).astype(np.int32), np.cumsum(step), np.digitize(w, BANDS).astype(np.int8), np.flatnonzero(same)
    none, order = np.empty(0, np.int32), np.arange(len(off) - 1)

    def cluster(hold):                                                           # pieces between disputed steps
        first = np.flatnonzero(~hold)
        st = np.repeat(first, np.diff(np.r_[first, n_])).astype(np.int32)
        return st, (count - count[st]).astype(np.int32), np.flatnonzero(same & ~hold).astype(np.int32)

    def all_links(soft):
        return np.r_[i, soft - 1], np.r_[j, soft], np.r_[d, step[soft].astype(np.int8)], np.r_[wt, weight[soft]]

    def cuts(n, clusters, soft, limit, rounds):
        ids, c = np.unique(clusters, return_inverse=True)
        c, p = c.astype(np.int32), np.zeros(len(ids), np.int64)
        p[c] = n
        rest, held = (n - p[c]).astype(np.int32), np.zeros(len(ids), bool)
        held[c[ground]] = True
        key, kw = _between(all_links(soft), c, rest, len(ids))
        return (cut_moves(p, (key >> 10) // len(ids), (key >> 10) % len(ids), (key & 1023) - 512, kw, held, rounds, min(limit, max(seconds - time.time() + t0, 1)))[c] + rest).astype(np.int32)

    def state(n):
        (b, t), x = _broken(n, *both, band, len(BANDS) + 1), n[after] - n[after - 1] - step[after]
        return dict(cost=round(float((wt * np.abs(n[j] - n[i] - d)).sum() + (weight[after] * np.abs(x)).sum())), side=round(float(b.sum() / max(t.sum(), 1e-9)), 4), side_by_winding=(b / np.maximum(t, 1e-9)).round(3).tolist(), steps=round(float((x != 0).mean()), 4))

    def rebuilt(n, st, soft):                                                    # clusters of what fits together now
        a, b, e, v = all_links(soft)
        return _merge(n_, (a, b, np.clip(e - (n[b] - n[a]), -100, 100).astype(np.int8), v), (st, np.zeros(n_, np.int32)), none, none, only0=True)[1]

    hold = same & (weight > .6 * along)
    st, run, soft = cluster(hold)
    n, kept = _merge(n_, all_links(soft), (st, run), ground, trusted[ground])
    lone = n == NONE
    n[lone] = np.round(w[lone]).astype(np.int32)
    n[ground] = trusted[ground]
    hold &= np.r_[0, np.diff(n)] == step
    st, run, soft = cluster(hold)
    kept = rebuilt(n, st, soft)
    report = dict(crossings=n_, pieces=len(off) - 1, links=len(i), steps_put_right=changed, tied_to_nothing=int(lone.sum()), joined=state(n))
    tell(f"[{time.time() - t0:.0f} s] joined", report)
    for cycle in range(cycles):
        if cycle:
            kept = rebuilt(n, st, soft)
        for level, most, rounds in ((7, 4, 15), (5, 4, 15), (3, 4, 15), (2, 5, 12), (1, 8, 12), (0, 12, 6)):
            n = cuts(n, kept[min(level, len(kept) - 1)], soft, most, rounds)
        tell(f"[{time.time() - t0:.0f} s] cycle {cycle}, clusters", [len(np.unique(k)) for k in kept[:8]], state(n))
        n = cuts(n, st, soft, limit, 8)
        tell(f"[{time.time() - t0:.0f} s] cuts between pieces", state(n))
        for k in range(8):
            if _pieces(n, off, step, weight, *both, fixed, 3, two, order[::1 if k % 2 == 0 else -1].copy()) < 300:
                break
        tell(f"[{time.time() - t0:.0f} s] pieces broken where that is cheaper", state(n))
        if time.time() - t0 > seconds:
            break
        hold &= np.r_[0, np.diff(n)] == step
        st, run, soft = cluster(hold)
    report.update(broken=state(n), seconds=round(time.time() - t0))
    n[lone] = NONE
    return n, report


# ---------------------------------------------------------------- the surface

@nb.njit(cache=True)
def _places(order, start, w, a, z, first, turns, angles, heights, z0, dz, rj, rk, width, dr):
    """Weighted middle (median) of the windings of a turn's crossings around every node"""
    place, seen = np.full((turns, angles, heights), np.nan, np.float32), np.zeros((turns, angles, heights), np.float32)
    v, q = np.empty(6000, np.float32), np.empty(6000, np.float32)
    for m in range(turns):
        around = math.tau * dr * (first + m + .5)
        for j in range(angles):
            for k in range(heights):
                c, total = 0, 0.0
                for dj in range(-rj, rj + 1):
                    jj, mm, sh = j + dj, m, 0.0
                    if jj < 0:
                        jj, mm, sh = jj + angles, m - 1, 1.0                      # the turn goes on in the one before
                    elif jj >= angles:
                        jj, mm, sh = jj - angles, m + 1, -1.0
                    if mm < 0 or mm >= turns:
                        continue
                    for kk in range(max(k - rk, 0), min(k + rk + 1, heights)):
                        b = (mm * angles + jj) * heights + kk
                        for x in range(start[b], start[b + 1]):
                            i = order[x]
                            e = (((a[i] - sh - (j + .5) / angles) * around) ** 2 + (z[i] - z0 - k * dz) ** 2) / (width * width)
                            if e < 9 and c < 6000:
                                v[c] = w[i] + sh
                                q[c] = math.exp(-.5 * e)
                                total += q[c]
                                c += 1
                if total < .02:
                    continue
                o, s, x = np.argsort(v[:c]), 0.0, 0
                while x < c - 1:
                    s += q[o[x]]
                    if s >= total / 2:
                        break
                    x += 1
                place[m, j, k] = v[o[x]]
                seen[m, j, k] = total
    return place, seen


@nb.njit(cache=True)
def _in_order(place, seen, first, least):
    """Turns never cross (those that would are pooled and spread by `least`); turns nobody saw share the gap; outside the last one seen: one winding per turn"""
    turns, angles, heights = place.shape
    for j in range(angles):
        for k in range(heights):
            have = np.flatnonzero(~np.isnan(place[:, j, k]))
            n = len(have)
            if n == 0:
                for m in range(turns):
                    place[m, j, k] = first + m
                continue
            val, wt, cnt, t = np.empty(n), np.empty(n), np.empty(n, np.int64), 0
            for m in have:
                val[t], wt[t], cnt[t] = place[m, j, k] - least * m, max(seen[m, j, k], 1e-3), 1
                t += 1
                while t > 1 and val[t - 2] > val[t - 1]:
                    s = wt[t - 2] + wt[t - 1]
                    val[t - 2] = (val[t - 2] * wt[t - 2] + val[t - 1] * wt[t - 1]) / s
                    wt[t - 2] = s
                    cnt[t - 2] += cnt[t - 1]
                    t -= 1
            x = 0
            for y in range(t):
                for _ in range(cnt[y]):
                    place[have[x], j, k] = val[y] + least * have[x]
                    x += 1
            for m in range(have[0]):
                place[m, j, k] = place[have[0], j, k] - (have[0] - m)
            for x in range(n - 1):
                p, q = have[x], have[x + 1]
                for m in range(p + 1, q):
                    place[m, j, k] = place[p, j, k] + (place[q, j, k] - place[p, j, k]) * (m - p) / (q - p)
            for m in range(have[-1] + 1, turns):
                place[m, j, k] = place[have[-1], j, k] + (m - have[-1])


def surface(table, n, first, last, z0=None, z1=None, angles=360, dz=24., width=12., dr=14.95, least=.12):
    """The turns `first` to `last` on a grid of angles (node j at (j + 0.5) / angles) and heights (z0 + k * dz), in the fit's own windings: dict with place and
    seen [turn, angle, height] (seen: weight of the crossings behind a node, 0 = nobody saw this turn here), first, z0, dz"""
    w, a, z = table["winding"], table["turn"], table["z"]
    z0, z1 = float(z.min()) if z0 is None else float(z0), float(z.max()) if z1 is None else float(z1)
    turns, heights = last - first + 1, int(math.ceil((z1 - z0) / dz)) + 1
    j, k = np.minimum((a * angles).astype(np.int64), angles - 1), np.round((z - z0) / dz).astype(np.int64)
    ok = (n >= first) & (n <= last) & (k >= 0) & (k < heights)
    cells = turns * angles * heights
    b = np.where(ok, ((n.astype(np.int64) - first) * angles + j) * heights + k, cells)
    order, start = np.argsort(b, kind="stable").astype(np.int32), np.r_[0, np.cumsum(np.bincount(b, minlength=cells + 1))].astype(np.int32)
    rj, rk = max(1, math.ceil(2.2 * width / (math.tau * max(first, 1) * dr / angles))), math.ceil(2.2 * width / dz)
    place, seen = _places(order, start, w, a, z, first, turns, angles, heights, z0, dz, rj, rk, width, dr)
    _in_order(place, seen, first, least)
    return dict(place=place, seen=seen, first=first, z0=z0, dz=dz)


@nb.njit(cache=True)
def _number(place, first, z0, dz, w, a, z, out):
    turns, angles, heights = place.shape
    for i in range(len(w)):
        y = a[i] * angles - .5
        j = int(math.floor(y))
        fj, c = y - j, min(max((z[i] - z0) / dz, 0.), heights - 1.001)
        k = int(c)
        fk, before, done = c - k, 0.0, False
        for m in range(turns):
            s = 0.0
            for dj in (0, 1):
                jj, mm, sh = j + dj, m, 0.0
                if jj < 0:
                    jj, mm, sh = jj + angles, m - 1, 1.0
                elif jj >= angles:
                    jj, mm, sh = jj - angles, m + 1, -1.0
                sh += min(mm, 0) + max(mm - turns + 1, 0)
                mm = min(max(mm, 0), turns - 1)
                s += (fj if dj else 1 - fj) * ((1 - fk) * place[mm, jj, k] + fk * place[mm, jj, min(k + 1, heights - 1)] + sh)
            if s > w[i]:
                out[i] = first + m - ((s - w[i]) / (s - before) if m else s - w[i])
                done = True
                break
            before = s
        if not done:
            out[i] = first + turns - 1 + (w[i] - before)
    return out


def number(turns, winding, turn, z):
    """Between which two turns a place (in the fit's own coordinates) lies: whole number plus share of the gap"""
    w, a, z = (np.asarray(v, np.float64).ravel() for v in np.broadcast_arrays(winding, turn, z))
    return _number(turns["place"], int(turns["first"]), float(turns["z0"]), float(turns["dz"]), w, np.clip(a, 0, 1), z, np.empty(len(w)))


# ---------------------------------------------------------------- checks on what was left out

def foreseen(table, x=None, bands=((60, 78), (78, 92), (92, 108), (108, 140), (64, 130))):
    """Share of the counts along (left-out) pieces that numbers x foresee, by winding: from one sheet to the next, and over 3 to 7 sheets.  x = None: the fit itself"""
    w, a, r = table["winding"].astype(np.float64), table["turn"].astype(np.float64), table["ray"]
    step, same, off, _, _ = steps(table)
    c, start = np.cumsum(step), np.repeat(off[:-1], np.diff(off))
    e, out = (w if x is None else x) - (c - c[start]), {}
    for name, gaps in (("next sheet", (1,)), ("3 to 7 sheets", (3, 4, 5, 6, 7))):
        pairs = [(k, k + g) for g in gaps for k in [np.flatnonzero(r[g:] == r[:-g])]]
        ok, m = np.concatenate([np.abs(e[q] - e[p]) < .5 for p, q in pairs]), np.concatenate([(w[p] + w[q]) / 2 for p, q in pairs])
        out[name] = {f"{lo}-{hi - 1}": round(100 * float(ok[(m >= lo) & (m < hi)].mean()), 1) for lo, hi in bands if ((m >= lo) & (m < hi)).any()}
    return out


def torn(points, x):
    """Share of the area of hand-checked pieces that numbers x (at the points, whole number plus share) put on another turn than the piece's main one"""
    n = np.round(x).astype(np.int64) - points["turns"]
    key, area = points["piece"].astype(np.int64) * 1000 + n + 300, points["area"].astype(np.float64)
    u, q = np.unique(key, return_inverse=True)
    each = np.bincount(q, area)
    start = np.flatnonzero(np.r_[True, np.diff(u // 1000) != 0])
    return round(100 * float(1 - np.maximum.reduceat(each, start).sum() / each.sum()), 1)
