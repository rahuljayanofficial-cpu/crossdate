"""crossdate.judge.fibres with the published unrolling read as places, not whole numbers.

    python -m crossdate.judge.fibres_fair  (the arguments of crossdate.judge.fibres)

A fit says where a crossing lies (60.4, 60.6), not which sheet it is. fibres.py rounds every crossing by itself, so where the fit lies half a gap beside
the sheets, one sheet falls apart into two numbers: false changes and unread places, on the published side only. Here the offset of the fit from whole
numbers is taken out first (the circular middle of the fractions of the crossings nearest to each point of the line, followed along the fibre), and the rounding is done once,
against the fibre's own usual offset. A true step, or a slow drift of more than half a gap from that usual offset, still counts. Rule, pass marks and the
reading of whole numbers (ours) are those of fibres.py, bit for bit.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import fibres as F
from ..number.crossings import NONE

BINS, NEAREST, SIDE = 20, 16, 12.0                                         # steps of the offset per gap; so many crossings say it, those this far (voxels) 1/e
_whole_numbers = F.distances


def offset(place, w, at):
    """How far the windings `w` of the crossings nearest to the points `at` lie from whole numbers, -0.5 to 0.5: the circular middle of the fractions. A step
    of a whole turn leaves it as it was, so it can't swallow one"""
    d, i = cKDTree(place).query(at, k=min(NEAREST, len(place)))
    d, i = d.reshape(len(at), -1), i.reshape(len(at), -1)
    weight = np.exp(-(d ** 2 - d[:, :1] ** 2) / SIDE ** 2)
    out = np.angle((weight * np.exp(2j * np.pi * (w - np.floor(w)))[i]).sum(1)) / (2 * np.pi)
    return np.where(np.abs(out) < 1e-6, 0.0, out)


def placed(place, w, has, line, line_fibre, around):
    """What `around(points, numbers)` finds at the points of the lines, when every point reads the places `w` of the crossings (`has`: which have one)
    against the offset of the crossings beside it (`place`: theirs) -> numbers [points, K] that stay the same along a fibre, distances [points, K]"""
    phi = offset(place[has], w[has], line)
    followed, level = np.empty_like(phi), np.empty_like(phi)
    for g in np.unique(line_fibre):
        k = np.flatnonzero(line_fibre == g)
        followed[k] = np.unwrap(phi[k], period=1.0)
        level[k] = np.median(followed[k])
    add = (np.round(followed - level) - np.round(followed - phi) + np.round(level)).astype(np.int64)
    step = np.round(phi * BINS).astype(np.int64)
    found = away = None
    for b in np.unique(step):
        k = np.flatnonzero(step == b)
        v, d = around(k, np.where(has, np.rint(np.where(has, w, 0) - b / BINS), NONE).astype(np.int64))
        if found is None:
            found, away = np.full((len(phi), v.shape[1]), NONE, np.int64), np.full((len(phi), v.shape[1]), np.nan)
        found[k], away[k] = v, d
    return np.where(found > NONE, found + add[:, None], NONE), away


def distances(f, sheets, numbers):
    """fibres.distances. Numbers that are the rounded windings of the fit are read as the windings themselves"""
    numbers = np.asarray(numbers, np.int64)
    w, place = np.empty(len(numbers)), np.empty((len(numbers), 3))
    w[sheets.order], place[sheets.order] = sheets.winding, sheets.place
    has = numbers > NONE
    if not (has.any() and np.array_equal(numbers[has], np.rint(w[has]))):
        return _whole_numbers(f, sheets, numbers)
    turn = f.turn[f.nearest]
    found, away = placed(place, w, has, f.line, f.line_fibre, lambda k, n: sheets.around(f.line[k], turn[k], n))
    name = np.where(found > NONE, found - f.passed[f.nearest][:, None], NONE)
    return F._along(f.fibre, f.mm, f.line_fibre, f.line_mm, name, away, F.WOBBLE, 24, F.SEEN)


def main(argv=None) -> None:
    F.distances = distances
    try:
        F.main(argv)
    finally:
        F.distances = _whole_numbers


if __name__ == "__main__":
    main()
