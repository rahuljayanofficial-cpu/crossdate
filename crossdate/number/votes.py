"""What the neighbouring rays say about every step of a ray.

Two crossings that follow each other on a ray are linked to crossings of rays beside it. Where both links lead to the same other ray, that ray
has counted the same step. Its count is a vote, as heavy as the lighter one of the two links.
"""
from __future__ import annotations

from typing import NamedTuple

import numba as nb
import numpy as np

from .crossings import Steps

ROUNDS = 3                                                     # so often the steps are put right
CLEAR, LEAST = 1.6, .5                                         # another count is taken if it has over 1.6 times the votes, and over half a link
WHOLE = 255                                                    # weights are kept in one byte each, this is a whole link


class Votes(NamedTuple):
    count: np.ndarray                                          # the steps of the rays (Steps.count), put right
    own: np.ndarray                                            # votes for that count
    other: np.ndarray                                          # votes for the best other one
    put_right: int                                             # how many steps were changed


def votes(steps: Steps, i, j, d, weight) -> Votes:
    """i, j, d, weight: links between crossings of different rays, d = number of j minus number of i, weight up to 1. A step that its neighbours
    contradict takes their count, and then all are asked again."""
    count, start = steps.count.copy(), steps.start
    ray, put_right = np.repeat(np.arange(len(start) - 1, dtype=np.int32), np.diff(start)), 0
    beside = _by_crossing(len(count), i, j, np.asarray(d, np.int8), np.clip(np.round(np.asarray(weight) * WHOLE), 1, WHOLE).astype(np.uint8))
    for k in range(ROUNDS + 1):
        along = np.cumsum(count)
        own, other, by = _ask(count, start, ray, (along - along[start[:-1]][ray]).astype(np.int32), *beside)
        wrong = (other > CLEAR * own) & (other > LEAST)
        if k == ROUNDS or not wrong.any():
            return Votes(count, own, other, put_right)
        count[wrong] += by[wrong]
        put_right += int(wrong.sum())


@nb.njit(cache=True)
def _by_crossing(n, i, j, d, weight):
    """The links of every crossing, seen from it: where they start, the other ends, differences, weights"""
    first = np.zeros(n + 1, np.int64)
    for q in range(len(i)):
        first[i[q] + 1] += 1
        first[j[q] + 1] += 1
    for x in range(n):
        first[x + 1] += first[x]
    at = first[:-1].copy()
    to, diff, heavy = np.empty(first[-1], np.int32), np.empty(first[-1], np.int8), np.empty(first[-1], np.uint8)
    for q in range(len(i)):
        for x, y, e in ((i[q], j[q], np.int8(d[q])), (j[q], i[q], np.int8(-d[q]))):
            to[at[x]], diff[at[x]], heavy[at[x]] = y, e, weight[q]
            at[x] += 1
    return first, to, diff, heavy


@nb.njit(cache=True)
def _ask(count, start, ray, along, first, to, diff, heavy):
    n = len(count)
    own, other, by, votes_ = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.int8), np.zeros(9)
    for r in range(len(start) - 1):
        for x in range(start[r] + 1, start[r + 1]):
            votes_[:] = 0
            for p in range(first[x], first[x + 1]):
                for q in range(first[x - 1], first[x]):
                    if ray[to[p]] != ray[to[q]]:
                        continue
                    e = (along[to[p]] - along[to[q]]) - (count[x] + diff[p] - diff[q])         # turns more than this ray has counted
                    if -4 <= e <= 4:
                        votes_[e + 4] += min(heavy[p], heavy[q]) / WHOLE
            own[x] = votes_[4]
            votes_[4] = -1
            best = int(np.argmax(votes_))
            other[x], by[x] = votes_[best], best - 4
    return own, other, by
