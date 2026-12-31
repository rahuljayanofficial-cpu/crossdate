"""Whole turns, one by one: take one out of a solution, or put one in.

Solutions with other prices differ little from place to place. What tells them apart are whole turns: from some place on, all the way round, one of
them counts one turn more than the other. Such a turn is there or it isn't, and the price of a missed sheet alone doesn't settle that. So each of
these turns is looked at by itself, with what v3 sees around it (circle.py), and can be switched on or off here.

`between` finds the whole turns by which several solutions differ. `switched` prepares one of them to be solved again, with any choice of these turns.
Where all solutions agree on what lies beyond which turn, the crossings keep their numbers, moved by the turns that were switched. Everything else is
free. So what comes out is a graph like any other, with more fixed nodes: exact.solve finds its best numbers, and exact.check proves them.

`forced` puts a turn in by force where none is in question. It shows what a turn looks like that isn't there.
"""
from __future__ import annotations

from typing import NamedTuple

import numba as nb
import numpy as np

from .crossings import NONE, Crossings
from .graph import LINK, SHEET, Graph

COUNTED = (100, 116)                                           # windings of the fit at which solutions are counted against each other: far enough out for
#                                                                every turn in question to lie inside, and full of crossings (Scroll 1)
ROUNDS, FEW = 3, 1e-5                                          # islands are given to the side around them so many times, or until so few are left
FEWEST = 30                                                    # so many edges have to cross a turn in one sector to say where it lies there
HOPS = 2                                                       # crossings so many edges away from a disagreement are free, too
WIDE = 8                                                       # turns among which a forced one finds its cheapest place


class Turn(NamedTuple):
    """A whole turn that one solution has and another one hasn't"""
    fewer: str                                                 # name of the solution without it
    more: str                                                  #   and of the one with it
    beyond: np.ndarray                                         # which crossings lie outside of it. There the numbers are one higher when it is there
    winding: float                                             # where it lies: the winding of the fit, the middle one of all places
    sectors: list                                              #   and in every twelfth of the turn, None where too little is known
    heights: tuple = (0, 0)                                    # nine in ten of the places lie between these heights of the fit

    def __str__(self) -> str:
        by = " ".join("    ." if w is None else f"{w:5.1f}" for w in self.sectors)
        return (f"winding {self.winding:5.1f}, heights {self.heights[0]:,} to {self.heights[1]:,}, in {self.more} and not in {self.fewer} | "
                f"by sectors of 30 degrees {by}")


class Zone(NamedTuple):
    """What has to be solved again after a switch"""
    graph: Graph                                               # everything that may move, and its border, which is fixed
    nodes: np.ndarray                                          # which nodes of the whole graph these are
    n: np.ndarray                                              # numbers of all nodes, moved with the turns: where to start, and what stays outside of the zone

    def numbers(self, found) -> np.ndarray:
        """The numbers of all nodes. found: those of the zone"""
        n = self.n.copy()
        n[self.nodes] = found
        return n


def in_order(solutions: dict, c: Crossings) -> list[str]:
    """The names of the solutions, fewest turns first. solutions: name -> number of every crossing, NONE where there is none"""
    far = _far(c)
    return sorted(solutions, key=lambda k: solutions[k][far & (solutions[k] != NONE)].mean())


def _far(c: Crossings) -> np.ndarray:
    far = (c.winding > COUNTED[0]) & (c.winding < COUNTED[1])
    if not far.any():
        raise ValueError(f"no crossing lies at windings {COUNTED[0]} to {COUNTED[1]}, where solutions are counted against each other (switches.COUNTED)")
    return far


def between(solutions: dict, c: Crossings, g: Graph) -> list[Turn]:
    """The whole turns by which the solutions differ, each solution against the next one that has more. g: a graph of these crossings. A part that no step and
    no link joins to the rest may be moved as a whole: there is no place at which a turn lies, so none is listed"""
    far, names, found = _far(c), in_order(solutions, c), []
    for a, b in zip(names, names[1:]):
        known, more = _difference(solutions[a], solutions[b])
        for k in range(1, int(np.median(more[far & known])) + 1):
            beyond = _without_islands(more >= k, g)
            at = _border(beyond, g.i, g.j, g.kind)
            if not len(at):
                continue
            sector = np.floor(c.turn[at] * 12).astype(int)
            middle = lambda e: round(float(np.median(c.winding[at[e]])), 1)
            found.append(Turn(a, b, beyond, middle(slice(None)), [middle(sector == s) if (sector == s).sum() >= FEWEST else None for s in range(12)],
                              tuple(int(z) for z in np.quantile(c.z[at], (.05, .95)))))
    return found


def switched(g: Graph, n, solutions: list, turns: list[Turn], has, wants) -> Zone:
    """g, n: a graph and its best numbers, for all nodes. solutions: the numbers of all solutions, fewest turns first. turns: what `between` has found.
    has, wants: one yes or no for each turn, is it in n, and shall it be in the new solution?"""
    free = np.zeros(g.nodes, bool)
    for a, b in zip(solutions, solutions[1:]):
        _mark(free, g.i, g.j, g.kind, _difference(a, b)[1])
    for turn in turns:
        _mark(free, g.i, g.j, g.kind, turn.beyond.astype(np.int32))
    for _ in range(HOPS):
        _grow(free, free.copy(), g.i, g.j)
    return _zone(g, free, moved(g, n, turns, has, wants))


def forced(g: Graph, n, low: int) -> Zone:
    """The solution n with a turn more, somewhere between its numbers low and low + WIDE. Everything further out moves by one, everything further in stays"""
    return _zone(g, (n > low) & (n < low + WIDE), n + (n > low + WIDE // 2))


def _zone(g: Graph, free, n) -> Zone:
    """All edges of the free nodes. The nodes at their other ends are fixed at n"""
    free = free & ~g.held
    edges, at = np.flatnonzero(free[g.i] | free[g.j]), np.zeros(g.nodes, bool)
    at[g.i[edges]] = at[g.j[edges]] = True
    nodes = np.flatnonzero(at)
    return Zone(g.part(nodes, edges, ~free, n), nodes, n.astype(np.int32))


def moved(g: Graph, n, turns: list[Turn], has, wants) -> np.ndarray:
    """The numbers n with other turns, before anything is solved. A sheet of v3 goes with its crossings"""
    crossings, shift = len(turns[0].beyond), np.zeros(g.nodes, np.int32)
    for turn, had, will in zip(turns, has, wants, strict=True):
        shift[:crossings] += (int(will) - int(had)) * turn.beyond
    e = np.flatnonzero(g.kind == SHEET)
    many = np.maximum(np.bincount(g.i[e], minlength=g.nodes), 1)
    shift[crossings:] = np.round(np.bincount(g.i[e], shift[g.j[e]], g.nodes) / many).astype(np.int32)[crossings:]
    return np.where(g.held, n, n + shift).astype(np.int32)


def _difference(n, m):
    """Where both solutions have a number, and how many turns more m counts there than n; 0 elsewhere"""
    known = (n != NONE) & (m != NONE)
    return known, np.where(known, m.astype(np.int32) - n, 0)


def _without_islands(side, g: Graph) -> np.ndarray:
    """The two sides of a turn without the small areas that lie on the wrong one: along steps and links only the largest area of each side keeps its side"""
    side = side.copy()
    for _ in range(ROUNDS):
        area = _areas(side, g.i, g.j, g.kind)
        size = np.bincount(area, minlength=len(side))
        island = np.ones(len(side), bool)
        for s in (False, True):
            if (side == s).any():
                island &= area != np.argmax(np.where(side == s, size, -1))
        side[island] = ~side[island]
        if island.mean() < FEW:
            break
    return side


@nb.njit(cache=True)
def _areas(side, i, j, kind):
    """For every crossing the first one of its area. An area: crossings on one side that hang together by steps and links"""
    first = np.arange(len(side), dtype=np.int32)
    for e in range(len(i)):
        a, b = i[e], j[e]
        if kind[e] > LINK or side[a] != side[b]:
            continue
        while first[a] != a:
            first[a] = first[first[a]]
            a = first[a]
        while first[b] != b:
            first[b] = first[first[b]]
            b = first[b]
        first[max(a, b)] = min(a, b)
    for x in range(len(first)):
        first[x] = first[first[x]]
    return first


@nb.njit(cache=True)
def _border(side, i, j, kind):
    """The first ends of all steps and links that lead from one side to the other"""
    return np.array([i[e] for e in range(len(i)) if kind[e] <= LINK and side[i[e]] != side[j[e]]], np.int32)


@nb.njit(cache=True)
def _mark(free, i, j, kind, v):
    """Both ends of every edge between two crossings over which v changes become free"""
    for e in range(len(i)):
        if kind[e] != SHEET and v[i[e]] != v[j[e]]:
            free[i[e]] = free[j[e]] = True


@nb.njit(cache=True)
def _grow(free, was, i, j):
    """So do all nodes at the other end of an edge from a free one"""
    for e in range(len(i)):
        if was[i[e]] or was[j[e]]:
            free[i[e]] = free[j[e]] = True
