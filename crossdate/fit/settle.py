# Earlier solver, kept until the final numbers are in. crossdate.number has taken its place.
"""Settle: every turn of an unrolling onto its papyrus sheet. The number and the order of the turns stay as they are; processors only.

A fit with the right number of turns still runs beside its sheets in places: a turn that was missing lies somewhere between its two
neighbours, and next to such a place all turns are on their way from one sheet to the next. Here all turns are moved at once.

    lines = Lines(place, width, sheets, across, along)       # where the turns are, and the sheets that a surface prediction shows there
    done = settle(lines)                                     # done.place: the turns on their sheets; done.state: ON, BETWEEN or UNSEEN

A line runs outwards through all turns; there is one for every height (row) and every place along the turn (column). Places on it are
numbers u of a smooth surface: 84.0 is turn 84 of the fit, 84.5 halfway to turn 85. Ties are measured in u, so a turn that has to come back
from a step in the corrected fit pays for its real way through the papyrus and not for the step.

- A turn moves at most `reach` of the way to its neighbours (0.5: half the way), and two turns never come closer than `least` of their gap.
- It gains where predictions show a sheet, each with its weight, and pays for every change of place against its neighbours along the turn
  and up the height, and for a gap that becomes wider or narrower than it was: with no sheet in sight a turn keeps its share of the gap.
- One energy for all turns, solved by message passing (TRW-S) and exact passes along every line of the grid; then a smooth step onto the
  middle of the sheets, finer than the steps of the search.
"""
from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np

from .model import FLOOR, GAP_LR, gap_logits, softplus

UNSEEN, ON, BETWEEN = 0, 1, 2
FAR = 1e9
N = 17                                         # places that a turn tries: its own and 8 on either side (a constant, so that the inner loops run eight at a time)


@dataclass
class Sheets:
    """The sheets that one prediction shows: `u[first[l]:first[l + 1]]`, ascending, are the places on line l = row * columns + column."""
    first: np.ndarray
    u: np.ndarray


@dataclass
class Lines:
    place: np.ndarray                          # [turns, rows, columns] where every turn crosses the line, ascending from turn to turn
    width: np.ndarray                          # [turns, rows, columns] voxels to one unit of u there
    sheets: list                               # one Sheets for every prediction
    across: object                             # mm between two columns: one number, or one for every turn
    along: float                               # mm between two rows
    closed: bool = True                        # the last column of turn n lies beside the first column of turn n + 1, one unit further out


@dataclass
class Settings:
    reach: float = 0.5                         # part of the way to a neighbour that a turn may go
    least: float = 0.3                         # two turns keep at least this part of their gap
    sigma: float = 2.0                         # voxels: how near a turn has to be to a sheet
    weights: tuple = (1 / 3, 1 / 3, 1 / 3)     # of the predictions
    tie: float = 0.5                           # mm: price of one unit of u for every mm of border, against 1 for every mm2 on a sheet
    jump: float = 0.4                          # a change of place from one node to the next costs no more than one of this size
    torn: float = 0.25                         # where the turns came in with a step larger than this (a corrected fit has some: there it changes sheets),
    loose: float = 0.4                         # it costs no more than one of this size
    share: float = 0.1                         # price of a gap twice as wide as it was, for every mm2
    rounds: int = 8
    smooth: float = 0.25                       # mm: length over which the last step evens out the surface
    near: float = 3.0                          # voxels: a turn nearer than this to a sheet is on it
    enough: float = 0.6                        # weight of the predictions that have to show a sheet before it counts as seen


@dataclass
class Settled:
    place: np.ndarray                          # [turns, rows, columns] like Lines.place
    state: np.ndarray                          # [turns, rows, columns] ON a sheet, BETWEEN two sheets, or UNSEEN: nothing to go by
    energy: list


@nb.njit(cache=True, nogil=True)
def _x(b, down, up, c):
    return b + c * (up if c > 0 else down)


@nb.njit(cache=True, nogil=True)
def _gains(place, down, up, width, c, first, u, weight, sigma, out):
    """Adds what one prediction says: -weight on the middle of a sheet, less beside it, for every turn and every place it may take"""
    T, R, C = place.shape
    for i in range(R):
        for k in range(C):
            a, b = first[i * C + k], first[i * C + k + 1]
            if a == b:
                continue
            j = a
            for n in range(T):
                f = width[n, i, k] / sigma
                x = _x(place[n, i, k], down[n, i, k], up[n, i, k], c[0])
                while j > a and u[j] > x:
                    j -= 1
                for s in range(len(c)):
                    x = _x(place[n, i, k], down[n, i, k], up[n, i, k], c[s])
                    while j + 1 < b and abs(u[j + 1] - x) <= abs(u[j] - x):
                        j += 1
                    d = (u[j] - x) * f
                    if abs(d) < 4:
                        out[n, i, k, s] -= weight * np.exp(-0.5 * d * d)


@nb.njit(cache=True, nogil=True, fastmath=True)
def _tied(v, x, y, tie, most, out):
    """out[t] = min over s of v[s] + tie * |x[s] - y[t]|, but at most `most` above the lowest v"""
    top = np.float32(FAR)
    for s in range(N):
        top = min(top, v[s])
    top += most
    for t in range(N):
        z, low = y[t], top
        for s in range(N):
            low = min(low, v[s] + tie * abs(x[s] - z))
        out[t] = low


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _spaced(v, x, y, side, gap, cell, share, least, out):
    """out[t] = min over s of v[s] + the price of the gap between x[s] and y[t]; side 1: y lies outside of x, -1: inside"""
    one, f, wall, dear = np.float32(1), side / gap, np.float32(50) * cell, share * cell
    for t in range(N):
        z, low = y[t], np.float32(FAR)
        for s in range(N):
            d = (z - x[s]) * f
            low = min(low, v[s] + (dear * (d - one) * (d - one) if d >= least else wall * (one + least - d)))
        out[t] = low


@nb.njit(cache=True, nogil=True)
def _most(a, b, jump, torn, loose):
    """The largest change of place that is paid for between two neighbours that came in at a and b"""
    return loose if abs(a - b) > torn else jump


@nb.njit(cache=True, nogil=True)
def _gap(x, y, gap, share, least):
    """Price of the gap between two neighbouring turns at x and y that was `gap` wide"""
    d = (y - x) / gap
    return share * (d - 1) ** 2 if d >= least else 50 * (1 + least - d)


@nb.njit(cache=True, nogil=True)
def _add(a, b):
    for s in range(N):
        a[s] += b[s]


@nb.njit(cache=True, nogil=True)
def _toward(a, x, z, tie, most):
    for s in range(N):
        a[s] += min(tie * abs(x[s] - z), most)


@nb.njit(cache=True, nogil=True)
def _places(place, down, up, c, n, i, k, move, out):
    b, lo, hi = place[n, i, k] + move, down[n, i, k], up[n, i, k]
    for s in range(N):
        out[s] = b + c[s] * (hi if c[s] > 0 else lo)


@nb.njit(cache=True, nogil=True)
def _solve(U, place, down, up, c, across, along, tie, jump, torn, loose, share, least, closed, rounds, label):
    """TRW-S over all turns, rows and columns. U: gains [turn, row, column, place]; label: the places taken.
    MK, MI, MN: messages between a place and the next one along the turn, up the height and outwards."""
    T, R, C, S = U.shape
    f4 = np.float32
    over, share4, least4, third = f4(tie * along), f4(share), f4(least), f4(1 / 3)
    MK, MI, MN = np.zeros((T, R, C, S), np.float32), np.zeros((T, R, C, S), np.float32), np.zeros((T, R, C, S), np.float32)
    th, v, o, x, y = np.empty(S, f4), np.empty(S, f4), np.empty(S, f4), np.empty(S, f4), np.empty(S, f4)
    for it in range(rounds):
        for way in (1, -1):
            for i_ in range(R):
                i = i_ if way > 0 else R - 1 - i_
                for n_ in range(T):
                    n = n_ if way > 0 else T - 1 - n_
                    cell, upw = f4(across[n] * along), f4(tie * across[n])
                    for k_ in range(C):
                        k = k_ if way > 0 else C - 1 - k_
                        before = k > 0 or (closed and n > 0)
                        after = k + 1 < C or (closed and n + 1 < T)
                        own, m1, m2 = U[n, i, k], MI[n, i, k], MN[n, i, k]
                        for s in range(N):
                            th[s] = own[s] * cell + m1[s] + m2[s]
                        if after:
                            _add(th, MK[n, i, k])
                        if i > 0:
                            _add(th, MI[n, i - 1, k])
                        if n > 0:
                            _add(th, MN[n - 1, i, k])
                        if before:
                            _add(th, MK[n, i, k - 1] if k > 0 else MK[n - 1, i, C - 1])
                        for s in range(N):
                            th[s] *= third
                        _places(place, down, up, c, n, i, k, -place[n, i, k], x)                 # from here on places count from this turn's own
                        for link in range(3):
                            if link == 0:                                         # along the turn
                                if not (after if way > 0 else before):
                                    continue
                                k2, n2, move = k + way, n, 0.0
                                if k2 == C:
                                    k2, n2, move = 0, n + 1, -1.0
                                elif k2 < 0:
                                    k2, n2, move = C - 1, n - 1, 1.0
                                M = MK[n, i, k] if way > 0 else MK[n2, i, k2]
                                _places(place, down, up, c, n2, i, k2, move - place[n, i, k], y)
                            elif link == 1:                                       # up the height
                                if not 0 <= i + way < R:
                                    continue
                                M = MI[n, i, k] if way > 0 else MI[n, i - 1, k]
                                _places(place, down, up, c, n, i + way, k, -place[n, i, k], y)
                            else:                                                 # to the next turn
                                if not 0 <= n + way < T:
                                    continue
                                M = MN[n, i, k] if way > 0 else MN[n - 1, i, k]
                                _places(place, down, up, c, n + way, i, k, -place[n, i, k], y)
                            for s in range(N):
                                v[s] = th[s] - M[s]
                            if link == 2:
                                _spaced(v, x, y, f4(way), f4(abs(place[n + way, i, k] - place[n, i, k])), f4(across[min(n, n + way)] * along), share4, least4, o)
                            else:
                                w = over if link == 0 else upw
                                there = place[n2, i, k2] + move if link == 0 else place[n, i + way, k]
                                _tied(v, x, y, w, w * f4(_most(place[n, i, k], there, jump, torn, loose)), o)
                            low = o[0]
                            for s in range(N):
                                low = min(low, o[s])
                            for s in range(N):
                                M[s] = o[s] - low
    for i in range(R):                                                            # every node in turn takes the best place, given those before it
        for n in range(T):
            cell, upw = across[n] * along, tie * across[n]
            for k in range(C):
                _places(place, down, up, c, n, i, k, 0.0, x)
                for s in range(S):
                    t = U[n, i, k, s] * cell + MI[n, i, k, s] + MN[n, i, k, s]
                    if k + 1 < C or (closed and n + 1 < T):
                        t += MK[n, i, k, s]
                    if k > 0:
                        t += over * min(abs(x[s] - _at(place, down, up, c, label, n, i, k - 1)), _most(place[n, i, k], place[n, i, k - 1], jump, torn, loose))
                    elif closed and n > 0:
                        t += over * min(abs(x[s] - 1 - _at(place, down, up, c, label, n - 1, i, C - 1)), _most(place[n, i, k] - 1, place[n - 1, i, C - 1], jump, torn, loose))
                    if i > 0:
                        t += upw * min(abs(x[s] - _at(place, down, up, c, label, n, i - 1, k)), _most(place[n, i, k], place[n, i - 1, k], jump, torn, loose))
                    if n > 0:
                        q = _at(place, down, up, c, label, n - 1, i, k)
                        t += across[n - 1] * along * _gap(q, x[s], place[n, i, k] - place[n - 1, i, k], share, least)
                    th[s] = t
                label[n, i, k] = np.argmin(th)


@nb.njit(cache=True, nogil=True)
def _at(place, down, up, c, label, n, i, k):
    return _x(place[n, i, k], down[n, i, k], up[n, i, k], c[label[n, i, k]])


@nb.njit(cache=True, nogil=True)
def _energy(U, place, down, up, c, across, along, tie, jump, torn, loose, share, least, closed, label):
    T, R, C, _ = U.shape
    e = 0.0
    for n in range(T):
        cell = across[n] * along
        for i in range(R):
            for k in range(C):
                x = _at(place, down, up, c, label, n, i, k)
                e += U[n, i, k, label[n, i, k]] * cell
                if k + 1 < C:
                    e += tie * along * min(abs(_at(place, down, up, c, label, n, i, k + 1) - x), _most(place[n, i, k], place[n, i, k + 1], jump, torn, loose))
                elif closed and n + 1 < T:
                    e += tie * along * min(abs(_at(place, down, up, c, label, n + 1, i, 0) - 1 - x), _most(place[n, i, k], place[n + 1, i, 0] - 1, jump, torn, loose))
                if i + 1 < R:
                    e += tie * across[n] * min(abs(_at(place, down, up, c, label, n, i + 1, k) - x), _most(place[n, i, k], place[n, i + 1, k], jump, torn, loose))
                if n + 1 < T:
                    e += cell * _gap(x, _at(place, down, up, c, label, n + 1, i, k), place[n + 1, i, k] - place[n, i, k], share, least)
    return e


@nb.njit(cache=True, nogil=True)
def _node(kind, closed, R, C, l, e):
    """Element e of line l: along the turns (kind 0; one line for every row where the turns are joined), up the height (1), outwards (2)"""
    if kind == 0:
        return (e // C, l, e % C) if closed else (l // R, l % R, e)
    return (l // C, e, l % C) if kind == 1 else (e, l // C, l % C)


@nb.njit(cache=True, nogil=True)
def _passes(U, place, down, up, c, across, along, tie, jump, torn, loose, share, least, closed, label, rounds):
    """The best places for a whole line of the grid at once (all turns of a row, a column of heights, a stack of turns), all others held.
    Never makes the energy worse. Returns the changes of the last round."""
    T, R, C, S = U.shape
    f4 = np.float32
    over, share4, least4, longest = f4(tie * along), f4(share), f4(least), max(T * C, R)
    best, x, y, o, u, changed = np.empty((longest, N), f4), np.empty(N, f4), np.empty(N, f4), np.empty(N, f4), np.empty(N, f4), 0
    for it in range(rounds):
        changed = 0
        for kind in range(3):
            lines = (R if closed else R * T) if kind == 0 else T * C if kind == 1 else R * C
            size = (T * C if closed else C) if kind == 0 else R if kind == 1 else T
            for l in range(lines):
                for e in range(size):
                    n, i, k = _node(kind, closed, R, C, l, e)
                    here, cell, upw, inner = place[n, i, k], f4(across[n] * along), f4(tie * across[n]), f4(across[max(n - 1, 0)] * along)
                    _places(place, down, up, c, n, i, k, -here, x)                            # places count from this turn's own
                    own = U[n, i, k]
                    for s in range(N):
                        u[s] = own[s] * cell
                    if kind != 0:
                        if k + 1 < C:
                            _toward(u, x, f4(_at(place, down, up, c, label, n, i, k + 1) - here), over, over * f4(_most(here, place[n, i, k + 1], jump, torn, loose)))
                        elif closed and n + 1 < T:
                            _toward(u, x, f4(_at(place, down, up, c, label, n + 1, i, 0) - 1 - here), over, over * f4(_most(here, place[n + 1, i, 0] - 1, jump, torn, loose)))
                        if k > 0:
                            _toward(u, x, f4(_at(place, down, up, c, label, n, i, k - 1) - here), over, over * f4(_most(here, place[n, i, k - 1], jump, torn, loose)))
                        elif closed and n > 0:
                            _toward(u, x, f4(_at(place, down, up, c, label, n - 1, i, C - 1) + 1 - here), over, over * f4(_most(here, place[n - 1, i, C - 1] + 1, jump, torn, loose)))
                    if kind != 1:
                        if i + 1 < R:
                            _toward(u, x, f4(_at(place, down, up, c, label, n, i + 1, k) - here), upw, upw * f4(_most(here, place[n, i + 1, k], jump, torn, loose)))
                        if i > 0:
                            _toward(u, x, f4(_at(place, down, up, c, label, n, i - 1, k) - here), upw, upw * f4(_most(here, place[n, i - 1, k], jump, torn, loose)))
                    if kind != 2:
                        if n + 1 < T:
                            q, gap = _at(place, down, up, c, label, n + 1, i, k) - here, place[n + 1, i, k] - here
                            for s in range(N):
                                u[s] += cell * f4(_gap(x[s], q, gap, share, least))
                        if n > 0:
                            q, gap = _at(place, down, up, c, label, n - 1, i, k) - here, here - place[n - 1, i, k]
                            for s in range(N):
                                u[s] += inner * f4(_gap(q, x[s], gap, share, least))
                    if e:
                        n0, i0, k0 = _node(kind, closed, R, C, l, e - 1)
                        _places(place, down, up, c, n0, i0, k0, (1.0 if n0 < n and kind == 0 else 0.0) - here, y)
                        if kind == 2:
                            _spaced(best[e - 1], y, x, f4(1), f4(here - place[n0, i, k]), inner, share4, least4, o)
                        else:
                            w = over if kind == 0 else upw
                            there = place[n0, i0, k0] + (1.0 if n0 < n and kind == 0 else 0.0)
                            _tied(best[e - 1], y, x, w, w * f4(_most(here, there, jump, torn, loose)), o)
                        low = o[0] + u[0]
                        for s in range(N):
                            best[e, s] = o[s] + u[s]
                            low = min(low, best[e, s])
                        for s in range(N):
                            best[e, s] -= low
                    else:
                        best[0] = u
                s = np.argmin(best[size - 1])
                for e in range(size - 1, -1, -1):                                 # and back: which place led here
                    n, i, k = _node(kind, closed, R, C, l, e)
                    if label[n, i, k] != s:
                        label[n, i, k] = s
                        changed += 1
                    if e:
                        n0, i0, k0 = _node(kind, closed, R, C, l, e - 1)
                        seam = 1.0 if n0 < n and kind == 0 else 0.0
                        z, low, arg = _at(place, down, up, c, label, n, i, k) - seam, FAR, 0
                        most = _most(place[n, i, k] - seam, place[n0, i0, k0], jump, torn, loose)
                        for q in range(N):
                            w = _x(place[n0, i0, k0], down[n0, i0, k0], up[n0, i0, k0], c[q])
                            if kind == 2:
                                w = best[e - 1, q] + across[n0] * along * _gap(w, z, place[n, i, k] - place[n0, i, k], share, least)
                            else:
                                w = best[e - 1, q] + (tie * along if kind == 0 else tie * across[n]) * min(abs(w - z), most)
                            if w < low:
                                low, arg = w, q
                        s = arg
        if changed == 0:
            break
    return changed


@nb.njit(cache=True, nogil=True)
def _aims(place, width, first, u, weight, sigma, near, aim, trust, seen):
    """For every turn the nearest sheet of one prediction: adds its place and its weight, and its weight to `seen` where it is near enough"""
    T, R, C = place.shape
    for i in range(R):
        for k in range(C):
            a, b = first[i * C + k], first[i * C + k + 1]
            if a == b:
                continue
            j = a
            for n in range(T):
                x = place[n, i, k]
                while j + 1 < b and abs(u[j + 1] - x) <= abs(u[j] - x):
                    j += 1
                d = (u[j] - x) * width[n, i, k]
                if abs(d) < 3 * sigma:
                    w = weight * np.exp(-0.5 * (d / sigma) ** 2)
                    aim[n, i, k] += w * u[j]
                    trust[n, i, k] += w
                if abs(d) <= near:
                    seen[n, i, k] += weight


@nb.njit(cache=True, nogil=True)
def _even(p, start, aim, trust, low, high, across, along, smooth, jump, share, least, closed, rounds):
    """Moves the turns onto the middles of their sheets and evens them out in between (over-relaxed, red and black)"""
    T, R, C = p.shape
    wi = (smooth / along) ** 2
    for it in range(rounds):
        for colour in (0, 1):
            for n in range(T):
                wk = (smooth / across[n]) ** 2
                for i in range(R):
                    for k in range((n + i + colour) % 2, C, 2):
                        if low[n, i, k] >= high[n, i, k]:
                            continue
                        a, b = trust[n, i, k] * aim[n, i, k] + 1e-6 * p[n, i, k], trust[n, i, k] + 1e-6
                        here = p[n, i, k]
                        for side in range(4):
                            w = wk if side < 2 else wi
                            if side == 0:
                                if k + 1 < C:
                                    q = p[n, i, k + 1]
                                elif closed and n + 1 < T:
                                    q = p[n + 1, i, 0] - 1
                                else:
                                    continue
                            elif side == 1:
                                if k > 0:
                                    q = p[n, i, k - 1]
                                elif closed and n > 0:
                                    q = p[n - 1, i, C - 1] + 1
                                else:
                                    continue
                            else:
                                j = i + 1 if side == 2 else i - 1
                                if not 0 <= j < R:
                                    continue
                                q = p[n, j, k]
                            if abs(q - here) <= jump:
                                a, b = a + w * q, b + w
                        if 0 < n < T - 1:                                         # its old share of the gap between its neighbours
                            q = (start[n, i, k] - start[n - 1, i, k]) / (start[n + 1, i, k] - start[n - 1, i, k])
                            a, b = a + share * (p[n - 1, i, k] + q * (p[n + 1, i, k] - p[n - 1, i, k])), b + share
                        x = p[n, i, k] + 1.5 * (a / b - p[n, i, k])
                        lo, hi = low[n, i, k], high[n, i, k]
                        if n > 0:
                            lo = max(lo, p[n - 1, i, k] + least * (start[n, i, k] - start[n - 1, i, k]))
                        if n + 1 < T:
                            hi = min(hi, p[n + 1, i, k] - least * (start[n + 1, i, k] - start[n, i, k]))
                        if lo <= hi:
                            p[n, i, k] = min(max(x, lo), hi)


@nb.njit(cache=True, nogil=True)
def _merge(first, u, weights, width, start, near, enough):
    """Sheets that predictions of at least `enough` weight show together: places on every line. first: [predictions, lines + 1] into u"""
    T, R, C = start.shape
    keep, count = np.empty(len(u) // 2 + 1, np.float32), np.zeros(R * C + 1, np.int64)
    m, P, at = 0, len(first), np.empty(len(first), np.int64)
    for l in range(R * C):
        i, k, n = l // C, l % C, 0
        at[:] = first[:, l]
        while True:
            low, q = FAR, -1                                                      # the next sheet from inside, of whichever prediction
            for j in range(P):
                if at[j] < first[j, l + 1] and u[at[j]] < low:
                    low, q = u[at[j]], j
            if q < 0:
                break
            while n + 1 < T and start[n + 1, i, k] <= low:
                n += 1
            w, s = 0.0, 0.0
            for j in range(P):
                if at[j] < first[j, l + 1] and (u[at[j]] - low) * width[n, i, k] <= near:
                    w += weights[j]
                    s += weights[j] * u[at[j]]
            if w >= enough:
                keep[m] = s / w
                m += 1
                for j in range(P):
                    if at[j] < first[j, l + 1] and (u[at[j]] - low) * width[n, i, k] <= near:
                        at[j] += 1
            else:
                at[q] += 1
        count[l + 1] = m
    return count, keep[:m]


@nb.njit(cache=True, nogil=True)
def _around(place, first, u, out):
    """Is a sheet seen on both sides of a turn, no farther away than its neighbours?"""
    T, R, C = place.shape
    for i in range(R):
        for k in range(C):
            a, b = first[i * C + k], first[i * C + k + 1]
            for n in range(T):
                x = place[n, i, k]
                lo = place[n - 1, i, k] - 0.3 if n > 0 else x - 1.3
                hi = place[n + 1, i, k] + 0.3 if n + 1 < T else x + 1.3
                j = a + np.searchsorted(u[a:b], x)
                out[n, i, k] = a < j < b and u[j - 1] >= lo and u[j] <= hi


def together(lines: Lines, s: Settings) -> Sheets:
    """The sheets that enough predictions show at the same place"""
    size = np.r_[0, np.cumsum([len(w.u) for w in lines.sheets])]
    first = np.stack([w.first + q for w, q in zip(lines.sheets, size)]).astype(np.int64)
    u = np.concatenate([np.asarray(w.u, np.float32) for w in lines.sheets])
    return Sheets(*_merge(first, u, np.array(s.weights, float), np.asarray(lines.width, float), np.asarray(lines.place, float), s.near, s.enough - 1e-9))


def settle(lines: Lines, fixed: int = 1, settings: Settings | None = None, say=None, **keys) -> Settled:
    """Moves all turns onto their sheets. The first `fixed` turns stay where they are; further keywords are fields of Settings."""
    s = settings or Settings(**keys)
    if len(s.weights) != len(lines.sheets):
        raise ValueError(f"{len(lines.sheets)} predictions, but {len(s.weights)} weights")
    place = np.ascontiguousarray(lines.place, np.float64)
    gap = np.diff(place, axis=0)
    if not (gap > 0).all():
        raise ValueError("the turns are not in ascending order on every line, or a place is missing")
    width = np.ascontiguousarray(lines.width, np.float64)
    down, up = s.reach * np.concatenate([gap[:1], gap]), s.reach * np.concatenate([gap, gap[-1:]])
    down[:fixed], up[:fixed] = 0, 0
    c = np.linspace(-1, 1, N)
    across = np.broadcast_to(np.asarray(lines.across, float), len(place)).copy()
    gains = np.zeros(place.shape + (len(c),), np.float32)
    for w, sheets in zip(s.weights, lines.sheets):
        _gains(place, down, up, width, c, sheets.first, np.asarray(sheets.u, np.float32), w, s.sigma, gains)
    label = np.full(place.shape, N // 2, np.int16)
    grid = (gains, place, down, up, c, across, lines.along, s.tie, s.jump, s.torn, s.loose, s.share, s.least, lines.closed)
    steps = [float(_energy(*grid, label))]                                        # as the turns came in
    _solve(*grid, s.rounds, label)
    steps.append(float(_energy(*grid, label)))
    _passes(*grid, label, 6)
    steps.append(float(_energy(*grid, label)))
    if say:
        say("energy: as it was %.1f, solved %.1f, after the passes %.1f" % tuple(steps))
    del gains
    at = c[label]
    p = place + at * np.where(at > 0, up, down)
    for _ in range(3):                                                            # onto the middle of the sheets, looked up again as it moves
        aim, trust, seen = (np.zeros(place.shape) for _ in range(3))
        for w, sheets in zip(s.weights, lines.sheets):
            _aims(p, width, sheets.first, np.asarray(sheets.u, np.float32), w, s.sigma, s.near, aim, trust, seen)
        aim /= np.maximum(trust, 1e-12)
        _even(p, place, aim, trust, place - down, place + up, across, lines.along, s.smooth, s.jump, 0.02 * s.share, s.least, lines.closed, 60)
    both, state = together(lines, s), np.zeros(place.shape, np.uint8)
    beside, seen = np.zeros(place.shape, bool), np.zeros(place.shape)
    _aims(p, width, both.first.astype(np.int64), both.u, 1.0, s.sigma, s.near, np.zeros(place.shape), np.zeros(place.shape), seen)
    _around(p, both.first, both.u, beside)
    state[beside], state[seen > 0] = BETWEEN, ON
    return Settled(p, state, steps)


def starts(fit, parent, first: int, last: int, height, columns: int = 360):
    """Where the turns first..last of `parent` lie, in the numbers of the `fit` it was made from: [turns, heights, columns], with column c at
    (c + 0.5) / columns of the turn. Both are model.SpiralMap and differ in their gaps only, so two tables of radii are enough."""
    turn, height = (np.arange(columns) + 0.5) / columns, np.asarray(height, float)
    out = np.empty((last - first + 1, len(height), columns))
    for i, z in enumerate(height):
        a, b = fit.radii(turn, z), parent.radii(turn, z)
        for k in range(columns):
            out[:, i, k] = np.interp(b[k, first:last + 1], a[k], np.arange(a.shape[1]))
    return out


def _made(fit, row, w, turn):
    """Gap outside turn w that a row of the fit's gap numbers makes"""
    top = fit.index[-1]
    v = np.clip((fit.index[w] + (fit.index[w + 1] - fit.index[w]) * turn) / top * (top - 1), 0, top - 1)
    k = np.minimum(v.astype(int), int(top) - 2)
    number = np.where(k == 0, 0, row[k]) * (1 - v + k) + row[k + 1] * (v - k)
    return FLOOR + (fit.dr - FLOOR) * softplus(4 + fit.scale * number * GAP_LR) / softplus(4.0)


def into_fit(fit, place, first: int, height, outside=None):
    """The fit with its turns at `place` (as `starts` gives them: turns from `first`, rows at `height`). Only the fit's own gap numbers change, so the
    result is a fit like any other. Every gap is set against the turn inside of it as it really came out: rounding doesn't add up from turn
    to turn. Gaps outside the last of these turns are taken from the fit `outside`."""
    turns, rows, columns = place.shape
    logits, height = (outside or fit).gaps.copy(), np.asarray(height, float)
    logits[:, : int(fit.index[first - 1])] = fit.gaps[:, : int(fit.index[first - 1])]
    way = first + (np.arange(turns * columns) + 0.5) / columns                    # the whole way of the spiral: turn and place along it
    ahead = place - (first + np.arange(turns))[:, None, None]                    # runs on over the seam from one turn to the next
    turn = np.linspace(0, 1, 4 * columns + 1)
    top, spare = fit.index[-1], (height[-1] - height[0]) / max(rows - 1, 1)
    for g, z in enumerate(fit.gap_heights()):
        if not height[0] - spare <= z <= height[-1] + spare:
            continue
        c = np.interp(z, height, np.arange(rows))
        i = min(int(c), max(rows - 2, 0))
        row = (ahead[:, i] * (1 - c + i) + ahead[:, min(i + 1, rows - 1)] * (c - i)).ravel()
        r = fit.radii(np.minimum(turn, 1 - 1e-9), z)
        inner = r[:, first - 1]
        for n in range(first, first + turns):
            u = np.clip(n + np.interp(n + turn, way, row), 0, fit.turns)
            j = np.minimum(u.astype(int), fit.turns - 1)
            at = np.arange(len(turn))
            goal = r[at, j] + (u - j) * (r[at, j + 1] - r[at, j])
            a, b = fit.index[n - 1], fit.index[n]
            low, high = int(a * (top - 1) / top), int(np.ceil(b * (top - 1) / top))         # the gap's own numbers and one more at either end;
            m = np.arange(max(low + 2 if n == first else low, 1), min(high + 1, logits.shape[1]))   # those at the start also belong to the turn inside
            t = (m * top / (top - 1) - a) / (b - a)
            gap = np.maximum(np.interp(t, turn, goal - inner), FLOOR + 0.1)
            logits[g, m] = gap_logits(gap, fit.dr)
            inner = inner + _made(fit, logits[g], n - 1, turn)
    return fit.with_gaps(logits)
