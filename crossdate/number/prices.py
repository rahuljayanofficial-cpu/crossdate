"""What everything costs, and the graph that all evidence makes together.

The unit is a link: two crossings of neighbouring rays that one sheet of the surface prediction m7 joins. Numbers that tear it apart by one turn
cost 1. All other prices say how many links an observation is worth (`Prices`).

A step of a ray has a price that isn't the same on both sides. The prediction misses sheets, mostly where two lie close together, but it hardly ever
shows one that isn't there. So one sheet more than counted is cheap, and how cheap depends on what the second model v3 says about this very
step. The second sheet more, and every sheet fewer, cost the full price of the step:

    price
      |  \\                             /        full price on this side
      |    \\                        /
      |      \\                    /              and from the second sheet more on
      |        \\             . /
      |          \\      . '                      the first sheet more: `first`
      |____________\\.'______________
         -2   -1    0    1    2    3             sheets more than counted

This is the sum of two edges between the same two crossings, one at the count and one at a sheet more. `first` may lie below 0, down to minus the
full price: then two sheets are likelier than the one that was counted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .crossings import Crossings, Steps
from .graph import LINK, PIECE, SHEET, STEP, Graph, thousandths
from .votes import votes


@dataclass(frozen=True)
class Prices:
    """In links. How they were chosen: solutions with several prices were held against hand-checked pieces and rays that had been left out; pieces
    on which prices were chosen are not those on which results are reported."""
    link: float = 1.0                                          # the unit
    piece: float = 1.5                                         # a crossing on a hand-checked piece, to the crossing in the piece's middle. More
    #                                                            keeps the pieces whole and tears the rays: 4 breaks 28% of the left-out rays' steps, 1.5 20%
    step: float = 6.0                                          # a step that all neighbouring rays count alike. Where some don't: their share of it,
    least: float = .1                                          #   but never less than this part
    missed: float = .2                                         # share of steps at which m7 is taken to have missed a sheet, before v3 is asked. A setting:
    #                                                            docs/METHOD.md shows the results with 15 and 30%, too
    odds: float = 1.0                                          # one unit of the log odds that a step has missed a sheet
    sheet: float = 4.0                                         # a crossing in a cube of v3, to the sheet that it lies on there


VOTE = 1.0, 1.5                                                # how heavy a link and a tie are when neighbours vote on a step, whatever it costs to tear them
SURE = .3                                                      # windings: a crossing so near to one of the turns up to `trusted` (crossings.py) keeps
#                                                                that turn's number, and all other numbers follow from these

# m7 doesn't miss sheets equally often everywhere. How far the log odds of a missed sheet lie above those at heights 14,754 to 16,362, for every
# height of the scan: counted on turns 46 to 57, whose numbers are known, once as sheets per turn passed and once as steps that pass two turns; the
# lower of both, smoothed over 600 voxels. `Prices.missed` is the share at those heights.
COUNTED_ON = "PHercParis4"
HEIGHTS = np.arange(7500, 17501, 500)
MISSED_THERE = (1.03, .99, .92, .89, 1.0, 1.11, 1.1, .98, .75, .48, .3, .27, .23, .08, -.01, -.02, -.03, -.04, .08, .31, .43)
MOST = .49                                                     # share that no height exceeds: from even odds on, m7's own count would lose without a witness


def average(missed: float, z=None):
    """Log odds against a missed sheet, before v3 is asked. z: heights, for a share that changes with them"""
    odds = lambda share: math.log((1 - share) / share)
    if z is None:
        return odds(missed)
    return np.maximum(odds(missed) - np.interp(z, HEIGHTS, MISSED_THERE), min(odds(missed), odds(MOST)))


def build(c: Crossings, s: Steps, links, ties=None, odds=None, sheets=None, prices: Prices = Prices(), by_height: bool = False, only_seen: bool = False,
          used=slice(None)):
    """The graph of all crossings, and what the neighbours said about the steps (`Votes`).

    links   i, j, d: crossings on one sheet, number of j minus number of i (links.py)
    ties    the same for the crossings on hand-checked pieces (pieces.py)
    odds    one entry per crossing: v3's log odds that the step that ends there has missed a sheet, NaN: v3 hasn't seen it, it is taken as an average
            step, -inf: no doubt about it (witness.log_odds). None: every step has its full price on both sides
    sheets  what witness.on_sheets found: every sheet of every cube becomes a node of its own, after the crossings

    by_height: the share of missed sheets changes with the height (`MISSED_THERE`)
    only_seen: a rule of an earlier solution of one slab. A sheet more is cheap only where v3 has seen the step and the ray doesn't pass angle 0 in it.
    used: a mask over the crossings. The others get no edge of their own ray, and links, ties and sheets must not name them: they hang on nothing"""
    part = np.zeros(len(c), bool)
    part[used] = True
    none = tuple(np.zeros(0, k) for k in (np.int32, np.int32, np.int8))
    ties = none if ties is None else ties
    # A tie votes twice with half its weight. A vote is as heavy as the lighter one of its two links, so this isn't the same as once with all of it.
    i, j, d = (np.r_[a, b, b] for a, b in zip(links, ties))
    said = votes(s, i, j, d, np.r_[np.full(len(links[0]), VOTE[0], np.float32), np.full(2 * len(ties[0]), VOTE[1] / 2, np.float32)])

    ends = np.flatnonzero(s.follows & part).astype(np.int32)                                 # the crossings in which a step ends
    share = np.clip((said.own[ends] + np.float32(.5)) / (said.own[ends] + said.other[ends] + np.float32(.5)), np.float32(prices.least), np.float32(1))
    full, count, way = (np.float32(prices.step) * share).astype(np.float32), said.count[ends], s.way[ends]
    first = full
    if odds is not None:
        o = odds[ends].astype(np.float64)
        first = prices.odds * (average(prices.missed, c.z[ends] if by_height else None) - np.where(np.isnan(o), 0., o))
        if only_seen:
            first, way = np.where(np.isfinite(o) & (np.abs(count) == 1), first, full), np.sign(count)
        first = np.clip(first, -full, full).astype(np.float32)
    of, e, more, less = step_edges(count, way, full, first)

    parts = [(ends[of] - 1, ends[of], e, more, less, STEP), (*links, prices.link, prices.link, LINK), (*ties, prices.piece, prices.piece, PIECE)]
    nodes = len(c)
    if sheets is not None:
        sheet, row, lower, counts = sheets
        parts.append((len(c) + sheet, row, lower, prices.sheet * counts, prices.sheet * counts, SHEET))
        nodes += int(sheet.max()) + 1 if len(sheet) else 0
    size = [len(p[0]) for p in parts]
    column = lambda k, kind: np.concatenate([np.broadcast_to(np.asarray(p[k]), n).astype(kind) for p, n in zip(parts, size)])
    fixed = np.flatnonzero((c.winding < c.trusted + .5) & (np.abs(c.winding - np.round(c.winding)) < np.float32(SURE)) & part)
    return Graph(nodes, column(0, np.int32), column(1, np.int32), column(2, np.int8), *(np.concatenate(
        [np.broadcast_to(thousandths(np.asarray(p[k], np.float32)), n) for p, n in zip(parts, size)]) for k in (3, 4)),
        fixed.astype(np.int32), np.round(c.winding[fixed]).astype(np.int32), column(5, np.int8)), said


def step_edges(count, way, full, first):
    """The edges of steps that are counted as `count`, on rays that run outwards (way 1) or inwards (-1). The first sheet more costs `first`, between
    -full and full, everything else `full`. -> for every edge: which step, its difference, price of every turn more, and of every turn less"""
    dear, cheap = np.maximum(first, 0), np.maximum(-first, 0)
    at = np.flatnonzero((full - dear) + cheap > 1e-4)                                        # where one sheet more has a price of its own
    of = np.r_[np.arange(len(count)), at]
    outer, inner = np.r_[dear, (full - dear)[at]], np.r_[full - cheap, cheap[at]]            # of a turn more along the ray, and of a turn fewer
    e = np.r_[count, (count + way)[at]]
    return of, e.astype(np.int8), np.where(way[of] > 0, outer, inner), np.where(way[of] > 0, inner, outer)


def carry(old: Graph, n, flow, new: Graph) -> np.ndarray:
    """The solution n, flow of a graph of `build` as a start for the graph of the same crossings at other prices: the flow, as far as the new prices allow
    it. Only the steps have changed. What flows over a step is shared out anew among its edges. exact.solve then needs a third of the time or less"""
    a, b = (int(np.searchsorted(g.kind, LINK)) for g in (old, new))                          # the steps stand first, each under the crossing in which it ends
    over = np.bincount(old.j[:a], flow[:a], new.nodes)
    e, rest = slice(0, b), new.rest(n[:new.nodes], slice(0, b))
    y = np.where(rest > 0, new.more[e], np.where(rest < 0, -new.less[e], 0)).astype(np.int32)
    fits = np.flatnonzero(rest == 0)                                                         # not more than one edge of a step
    left = over - np.bincount(new.j[e], y, new.nodes)
    y[fits] = np.clip(left[new.j[fits]], -new.less[fits], new.more[fits])
    return np.r_[y, flow[a:a + len(new.i) - b]]                                              # a graph without v3's sheets ends before them


def begin(c: Crossings, sheets=None) -> np.ndarray:
    """Numbers to start the solver from: the published turn nearest to every crossing. A sheet of v3 begins at the middle one of its crossings"""
    n = np.round(c.winding).astype(np.int32)
    if sheets is None or not len(sheets[0]):
        return n
    sheet, row, lower, _ = sheets
    v = n[row] - lower
    order = np.lexsort((v, sheet))
    many = np.bincount(sheet)
    return np.r_[n, v[order][np.r_[0, np.cumsum(many)[:-1]] + many // 2]].astype(np.int32)
