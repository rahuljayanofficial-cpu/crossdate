"""Hand-checked pieces of papyrus, and which crossings lie on them.

A piece is one sheet that people have looked at. Along it the number of the turn changes only where the piece itself passes angle 0. So all
crossings on a piece belong together, however far apart they lie, and each of them is tied to one crossing in the piece's middle (`ties`). A
piece that does jump from one sheet to the next can still break there: every crossing beyond the jump then pays for its tie.

The points of the pieces come from the open bucket: `python -m crossdate.judge.sample_pieces --for-number quarter.npz` draws them, one in four of
meshes with 20 voxels from point to point.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from ..nearest import nearest
from .crossings import TRUSTED, Crossings

NEAR, REACH = 12, 24.0                                         # a crossing is held against so many points of pieces, up to so many voxels away
OWN = .45                                                      # windings: what lies farther from the crossing is the piece's next turn
MOST, SURE = .15, .35                                          # on a piece: at most .15 windings from it, and .35 of the gap to the next sheet
GAP = .8                                                       # that gap in windings where the ray has no other crossing
LEAST = 4                                                      # a piece with fewer crossings ties none
END = 131.0                                                    # generation 19 has no turn from here on: what it says about places further out is no winding


class Points(NamedTuple):
    """Places on the pieces, in the coordinates of the fit (see crossings.py)"""
    winding: np.ndarray
    turn: np.ndarray
    z: np.ndarray
    piece: np.ndarray                                          # which piece; every part of one that has come apart is a piece of its own
    turns: np.ndarray                                          # how often the piece has passed angle 0 up to here, seen from any place on it

    def take(self, rows) -> Points:
        return Points(*(v[rows] for v in self))


def read(path, fit, hold_back: bool = False, trusted: float = TRUSTED, part: int = 50_000) -> Points:
    """The points of sample_pieces.py: place in the scan, angle followed along the piece, and the piece. hold_back: without those kept for the judge.
    Up to turn `trusted` the numbers are known, so a few of the points are enough there"""
    with np.load(path) as f:
        k = ~f["held_back"] if hold_back else slice(None)
        zyx, followed, piece, few = f["zyx"][k], f["angle"][k].astype(np.float64), f["piece"][k].astype(np.int64), f["few"][k]
    spiral = np.concatenate([fit.to_spiral(zyx[a:a + part]) for a in range(0, len(zyx), part)])
    winding, turn = fit.number(spiral)
    k = (few | (winding > trusted + .5)) & (winding < END)
    return Points(winding.astype(np.float32), turn.astype(np.float32), spiral[:, 0].astype(np.float32), piece,
                  np.round(followed - turn).astype(np.int32)).take(k)


def on_spiral(winding, turn, z, dr: float) -> np.ndarray:
    """The places [n, 3] on the fit's ideal spiral, where turn w ends as turn w + 1 begins. dr: voxels from turn to turn"""
    return np.c_[z, (winding + turn) * dr * np.sin(math.tau * turn), (winding + turn) * dr * np.cos(math.tau * turn)].astype(np.float32)


def on_pieces(c: Crossings, points: Points, part: int = 100_000, threads: int = 2):
    """Which crossing lies on which piece: crossing, piece, and how often the piece has passed angle 0 up to there"""
    tree = cKDTree(on_spiral(points.winding, points.turn, points.z, c.dr), leafsize=32, balanced_tree=False, compact_nodes=False)
    out, gap, found = c.winding.astype(np.float64) + c.turn, _gaps(c), ([], [], [])                                 # out: windings from the axis
    for a in range(0, len(c), part):
        e = slice(a, a + part)
        far, q = nearest(tree, on_spiral(c.winding[e], c.turn[e], c.z[e], c.dr), NEAR, REACH, threads)
        i, k = np.nonzero(np.isfinite(far))
        far, q, i = far[i, k], q[i, k], i + a
        ahead = points.turn[q].astype(np.float64) - c.turn[i]
        ahead -= np.round(ahead)                                                            # angle from the crossing to the point, the short way
        off = points.winding[q].astype(np.float64) + points.turn[q] - out[i] - ahead        # windings that the piece lies outside of the crossing
        turns = points.turns[q] - np.round(c.turn[i] + ahead - points.turn[q]).astype(np.int32)
        k = np.abs(off) < OWN
        i, far, off, turns, piece = i[k], far[k], off[k], turns[k], points.piece[q[k]]
        order = np.lexsort((turns, piece, i))
        i, far, off, turns, piece = i[order], far[order], off[order], turns[order], piece[order]
        if not len(i):
            continue
        first = np.flatnonzero(np.r_[True, (np.diff(i) != 0) | (np.diff(piece) != 0) | (np.diff(turns) != 0)])
        weight = 1 / (far + 3.) ** 2
        off = np.abs(np.add.reduceat(weight * off, first) / np.add.reduceat(weight, first))
        k = (off < MOST) & (off < SURE * gap[i[first]])
        for o, v in zip(found, (i, piece, turns)):
            o.append(v[first][k])
    return tuple(np.concatenate(v) if v else np.zeros(0, np.int64) for v in found)


def _gaps(c: Crossings) -> np.ndarray:
    """Windings from every crossing to the nearer of its two neighbours on the ray"""
    a = c.turn.astype(np.float64)
    step = np.abs(np.diff(c.winding.astype(np.float64) + c.turn) - ((np.diff(a) + .5) % 1 - .5))
    step = np.where(c.ray[1:] == c.ray[:-1], step, np.inf)
    gap = np.minimum(np.r_[np.inf, step], np.r_[step, np.inf])
    return np.where(np.isfinite(gap), gap, GAP)


def ties(c: Crossings, i, piece, turns):
    """What `on_pieces` found as pairs of crossings: i in the middle of its piece, j, and number of j minus number of i"""
    order = np.lexsort((c.winding[i], piece))
    i, piece, turns = i[order], piece[order], turns[order]
    first = np.flatnonzero(np.r_[True, np.diff(piece) != 0]) if len(piece) else np.zeros(0, np.int64)
    many = np.diff(np.r_[first, len(piece)])
    middle = np.repeat(first + many // 2, many)
    k = (np.repeat(many, many) >= LEAST) & (middle != np.arange(len(piece)))
    return i[middle][k].astype(np.int32), i[k].astype(np.int32), (turns - turns[middle])[k].astype(np.int8)
