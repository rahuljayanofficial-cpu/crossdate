"""How sure is each number?

One figure for every crossing, 0 to 100: how likely it carries the number that the rest of its piece of papyrus carries. 98 says: of 100 such crossings on
hand-checked pieces, 98 had the number that most of their piece had. It is a label for whoever reads the numbers, and nothing is left out because of it.

It is made of the finished numbers and the links of m7 (links.py), and of nothing else. So any set of numbers can be asked, whoever has made it. A link
says that two crossings lie on one sheet. Where their numbers say otherwise, it is broken. A crossing with many links, none of them broken there or
around it, is sure of its number. One with few links, or with broken ones close by, is less so, and so is one on a small island: a few crossings that
links join to each other and to no others. How much less is counted on hand-checked pieces that the numbering had not seen. Where every mark is bad, the
number is still the right one in 53 of 100 cases, so the figure never falls below that.

The figure holds up to whole turns. One that is missing or doubled all the way round breaks no link, because all crossings outside of it move together.
Whole turns are asked for in circle.py.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .crossings import NONE

UNKNOWN = 255                                                  # the figure of a crossing without a number
MOST = 20                                                      # more links than that say no more
ROUNDS = (0, 1, 3, 7)                                          # the share of broken links: a crossing's own, and averaged so many times over those around it
FAR = 13                                                       # so many links away, or more: no broken link is near
BIG = 1000                                                     # crossings on an island: from so many on it is no island any more

# Weights of the ten marks, one curve for every band of heights in the fit: from, to, weights. And how likely a number is right where every mark is bad. Both
# were fitted on hand-checked pieces that the test version of the numbers had not seen, and tried on others that the fit had not seen either.
BANDS: tuple = (
    (-np.inf, 11500.0, (-3.9814, 0.7240, 2.2552, -1.3144, -3.4114, 12.6497, -18.1216, 0.0194, 0.1156, 4.1688)),
    (11500.0, 14754.0, (-5.2381, 0.9135, 2.6570, -1.3171, -3.0940, 12.6674, -18.7642, 0.7818, 0.6006, 5.4093)),
    (14754.0, np.inf, (-3.9935, 0.3108, 2.0317, -1.5511, -3.2867, 12.7651, -18.4082, 1.2462, 1.4279, 5.8427)))
FLOOR = 0.5254


def marks(n, i, j, d) -> np.ndarray:
    """What the figure is made of, [crossings, 10]: 1; the logarithm of 1 + the links; has it none? the roots of the four shares in ROUNDS; how many links
    away the next broken one is, as a part of FAR; is it FAR? the logarithm of how many crossings whole links join to it, itself included, as a part of
    that of BIG.
    n: the numbers, NONE where there is none. i, j, d: links, the number of j minus the number of i has to be d"""
    both = (n[i] != NONE) & (n[j] != NONE)
    i, j, broken = i[both], j[both], (n[j] - n[i] != d)[both]
    links = np.bincount(i, minlength=len(n)) + np.bincount(j, minlength=len(n))

    def mean(at_i, at_j):
        """For every crossing the mean over its links: at_i counts for their first crossing, at_j for their second"""
        return ((np.bincount(i, at_i, len(n)) + np.bincount(j, at_j, len(n))) / np.maximum(links, 1)).astype(np.float32)

    share = [mean(broken, broken)]
    for _ in range(max(ROUNDS)):
        share.append(mean(share[-1][j], share[-1][i]))         # what the crossings at the other ends have
    away = np.where(share[0] > 0, 0, FAR)
    for k in range(1, FAR):
        next_to = np.zeros(len(n), bool)
        next_to[i[away[j] == k - 1]] = True
        next_to[j[away[i] == k - 1]] = True
        away[next_to & (away > k)] = k
    whole = coo_matrix((np.ones(int((~broken).sum()), np.int8), (i[~broken], j[~broken])), shape=(len(n), len(n)))
    island = connected_components(whole, directed=False)[1]
    size = np.bincount(island)[island]
    return np.stack([np.ones(len(n)), np.log1p(np.minimum(links, MOST)), links == 0, *(np.sqrt(share[k]) for k in ROUNDS), away / FAR, away == FAR,
                     np.log(np.minimum(size, BIG)) / np.log(BIG)], axis=1, dtype=np.float32, casting="unsafe")


def sure(n, z, i, j, d, bands, floor: float = 0.) -> np.ndarray:
    """The figure of every crossing, 0 to 100, and UNKNOWN where there is no number. z: heights in the fit. bands, floor: BANDS and FLOOR, or others like
    them"""
    x, out = marks(n, i, j, d), np.zeros(len(n))
    for low, high, weights in bands:
        k = (z >= low) & (z < high)
        out[k] = 100 * (floor + (1 - floor) / (1 + np.exp(-(x[k] @ np.asarray(weights, float)))))
    return np.where(n == NONE, UNKNOWN, np.rint(out)).astype(np.uint8)
