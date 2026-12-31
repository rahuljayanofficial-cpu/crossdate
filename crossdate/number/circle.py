"""Is a turn there all the way round?

Two solutions often differ by one whole turn: from some place on every number of the one is higher by one, at every angle. Prices hardly decide about
such a turn, because no sheet contradicts it. So it is looked at by itself here, and without any price.

Every ray that crosses the turn is asked. Around the turn lies a zone of 2 turns to either side, and beside the zone lie 3 more turns on each side:

      beside the zone  |      zone       |  beside the zone
      |     |     |    |  |    turn   |  |    |     |     |

A ray has a say only if a witness has followed it through the zone and through all turns beside it, on one side at least, and has seen exactly these
turns there. So it has shown on the spot that it can count. Does it see one turn more inside the zone than the solution without the turn has?

A turn that is there is seen on many rays, whatever the direction. One that isn't there is seen on hardly any. A loose layer or a doubled sheet is
seen in some directions and not in others. So the circle and the heights are cut into cells, and what counts is the share of the cells in which the
turn is `hidden`: fewer than a quarter of the rays there see it.

How much of a turn may be hidden, the scroll says itself. The turns that all solutions have are tested in the same way, each taken out by its number
(`without`), and turns that aren't there, put in by force (switches.forced). `vote` holds a turn in question against both.

The witness is v3, whose wrap position rises by one from sheet to sheet (witness.rises). The count on m7 can stand in for it with `rise=None`.
"""
from __future__ import annotations

from typing import NamedTuple

import numba as nb
import numpy as np

from .crossings import NONE, Crossings

ZONE, BESIDE = 2, 3                                            # turns on each side of the turn, and turns beside the zone
SECTORS, HEIGHT = 12, 800.0                                    # the cells: parts of the circle, and voxels of height
ENOUGH, QUARTER = 12, .25                                      # a cell is judged from so many rays on, and the turn is seen there from this share of them on
ANGLES, HIGH, CLEAN, FEWEST = 24, 200.0, .9, 20                # smaller cells, in which a turn has one place: it lies there where this share of the
#                                                                crossings is on the right side of it, with so many on either side


class Seen(NamedTuple):
    """What the witness says about one turn"""
    at: float                                                  # the turn lies between these two numbers of the solution without it: 80.5 is between 80 and 81
    winding: float                                             #   and near this winding of the fit
    rays: int                                                  # that have a say
    more: float                                                # share of them that see a turn more in the zone than the solution without the turn has
    hidden: float                                              # share of the cells in which the turn is hidden
    cells: int                                                 # that could be judged
    sectors: list                                              # `more` for every twelfth of the circle, None where fewer than ENOUGH rays have a say

    def __str__(self) -> str:
        by = " ".join("  ." if x is None else f"{100 * x:3.0f}" for x in self.sectors)
        return f"{self.rays:6,} rays, {100 * self.more:3.0f}% see it | hidden in {100 * self.hidden:3.0f}% of {self.cells:3d} cells | % by sectors of 30 degrees {by}"


class Witness:
    """The crossings ray by ray, and what the witness counts between any two of them on one ray"""

    def __init__(self, c: Crossings, rise=None):
        """rise: of the witness over the step that ends in each crossing, NaN where it hasn't seen the step. None: every step counts one, as m7 says"""
        step = np.r_[False, (c.ray[1:] == c.ray[:-1]) & (np.diff(c.level.astype(np.int32)) == 1)]
        known = step if rise is None else step & np.isfinite(rise)
        rise = np.ones(len(c)) if rise is None else np.abs(np.nan_to_num(rise)).astype(np.float64)
        self.c, self.ray = c, np.r_[0, np.cumsum(c.ray[1:] != c.ray[:-1])].astype(np.int32)
        self.count = np.cumsum(np.where(known, rise, 0.))
        self.gaps = np.cumsum(~known).astype(np.int32)         # two crossings with the same figure here: every step between them is known
        self.over = np.cumsum(np.where(step, np.round(np.r_[0, np.diff(c.turn.astype(np.float64))]), 0)).astype(np.int32)         # passes of angle 0
        self.low = float(np.floor(c.z.min() / HIGH) * HIGH)    # height at which the lowest layer of cells begins
        self.cell = np.floor(c.turn * ANGLES).astype(np.int32) + ANGLES * np.floor((c.z - self.low) / HIGH).astype(np.int32)

    def place(self, n, beyond) -> np.ndarray:
        """Between which two numbers of n the turn lies, for every crossing. One answer for each of the smaller cells, NaN where a cell has no clean border.
        beyond: which crossings lie outside of the turn"""
        ok = (n != NONE) & (n >= 0)
        cells, top = int(self.cell.max()) + 1, int(n[ok].max(initial=0)) + 1
        inside, outside = (np.bincount(self.cell[k].astype(np.int64) * top + n[k], minlength=cells * top).reshape(cells, top) for k in (ok & ~beyond, ok & beyond))
        right = np.cumsum(inside, 1) + outside.sum(1)[:, None] - np.cumsum(outside, 1)      # crossings on the right side of a border behind this number
        at, all_ = right.argmax(1), inside.sum(1) + outside.sum(1)
        clean = (right.max(1) >= CLEAN * np.maximum(all_, 1)) & (inside.sum(1) >= FEWEST) & (outside.sum(1) >= FEWEST)
        return np.where(clean, at + .5, np.nan)[self.cell]

    def more(self, n, p, q) -> np.ndarray:
        """How many turns more than n the witness counts between the crossings p and q (-1: none), NaN where it hasn't followed the ray all the way"""
        ok = (p >= 0) & (q >= 0) & (p != q)
        p, q = np.where(ok, np.minimum(p, q), 0), np.where(ok, np.maximum(p, q), 0)
        ok &= self.gaps[p] == self.gaps[q]
        return np.where(ok, self.count[q] - self.count[p] - np.abs(n[q] - n[p] + self.over[q] - self.over[p]), np.nan)

    def ask(self, n, beyond):
        """n: numbers of a solution without the turn. beyond: which crossings lie outside of it, where the solution with the turn counts one more.
        -> the crossings at which the rays that have a say enter the zone, how many turns more than n they see in it, and the place of the turn there"""
        turn = self.place(n, beyond)
        ends = [_nearest(self.ray, n, turn + k) for k in (-ZONE - BESIDE, -ZONE, ZONE, ZONE + BESIDE)]
        before, within, behind = (self.more(n, p, q) for p, q in zip(ends, ends[1:]))
        fits = lambda more: np.isnan(more) | (np.abs(more) < .5)
        say = np.isfinite(within) & (np.isfinite(before) | np.isfinite(behind)) & fits(before) & fits(behind)
        row = ends[1][say]
        return row, np.round(within[say]).astype(np.int32), turn[row]

    def seen(self, n, beyond) -> Seen:
        """Is the turn seen, and in how much of the scroll? Arguments as for `ask`"""
        return self.judge(*self.ask(n, beyond))

    def judge(self, row, more, turn) -> Seen:
        """The same from the answer of `ask`"""
        if not len(row):
            return Seen(np.nan, np.nan, 0, np.nan, np.nan, 0, [None] * SECTORS)
        yes, sector = more > 0, np.minimum(np.floor(self.c.turn[row] * SECTORS), SECTORS - 1).astype(np.int64)
        cell = sector + SECTORS * np.maximum(np.floor((self.c.z[row] - self.low) / HEIGHT), 0).astype(np.int64)
        share = lambda place: (np.bincount(place, yes) / np.maximum(np.bincount(place), 1), np.bincount(place) >= ENOUGH)
        (by_cell, judged), (by, known) = share(cell), share(sector)
        return Seen(float(np.median(turn)), float(np.median(self.c.winding[row])) + ZONE + .5, len(row), float(yes.mean()),
                    float((by_cell[judged] < QUARTER).mean()) if judged.any() else np.nan, int(judged.sum()),
                    [float(by[s]) if s < len(by) and known[s] else None for s in range(SECTORS)])


def without(n, turn: int):
    """A solution n without its turn number `turn`: the numbers that are left, and which crossings lie beyond the place. Arguments for `Witness.seen`"""
    return np.where(n == NONE, NONE, n - (n > turn)), n > turn


def vote(hidden: float, true, false) -> int | None:
    """hidden: of a turn in question. true, false: the same share for turns that are there, and for turns that aren't. 1: it is hidden no more than the true
    ones are (all but the worst 5% of them). -1: it is hidden more, by more than the range of the true ones, and is more like the false ones. 0: open"""
    if not np.isfinite(hidden):
        return None
    low, high = np.nanpercentile(true, (5, 95))
    if hidden <= high:
        return 1
    return -1 if hidden > 2 * high - low and abs(hidden - np.nanmedian(false)) < abs(hidden - np.nanmedian(true)) else 0


@nb.njit(cache=True)
def _nearest(ray, n, goal):
    """On every ray the crossing whose number comes nearest to its goal, not more than one turn off; -1 if there is none"""
    best, off = np.full(ray[-1] + 1, -1, np.int64), np.full(ray[-1] + 1, np.inf)
    for x in range(len(ray)):
        far = abs(n[x] - goal[x])                              # NaN where the turn has no place
        if n[x] != NONE and far <= 1 and far < off[ray[x]]:
            best[ray[x]], off[ray[x]] = x, far
    return best
