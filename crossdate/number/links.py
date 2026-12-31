"""Crossings of neighbouring rays that lie on one sheet.

First the crossings that lie so near to each other in the fit's coordinates that they can only be on one sheet (`near`): their windings
differ by little, and by little of the gap to the next sheet on either ray. Then the surface prediction m7 is asked (`joined`): a walk along its
sheet, from one crossing towards the other, has to arrive there. A link is made where it does.

How often is that right? Pairs of crossings on hand-checked pieces, 8,000 on one sheet and 2,731 on neighbouring ones, at heights 15,490 to
15,640: the walk arrives in 99.6% of the first and in 5.3% of the second. On 11,874 pairs at 55 random places it arrives in 95.4%.
"""
from __future__ import annotations

import math
import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from ..nearest import nearest
from .crossings import Crossings, Steps

NEAREST, REACH = 12, 60.0                                      # so many neighbours are looked at, up to so many voxels away along the sheet
MOST, SURE = .2, .45                                           # they lie at most .2 windings apart, and at most .45 of the gap to the next sheet
SCALE = 70.0                                                   # voxels that a winding counts in the search, so that neighbours lie along the sheet
ROLL = 94.0                                                    # winding at whose radius the search lays the turns flat
PLACES, ACROSS = 12, 7                                         # the walk: so many stretches, and at each place so many voxels to both sides
PLAY, HOLES = 2.5, 2                                           # voxels it may miss its goal by, or jump; places at which it may find no sheet
THICK = 6                                                      # in a run of more voxels than this the walk keeps its own place, not the middle
CELL, MARGIN = 192, 38                                         # voxels: the walks are done cube by cube, and a cube is read with so much around it
OFTEN = 60.                                                    # seconds between two notes of how far it is


def near(c: Crossings, s: Steps, part: int = 40_000, threads: int = 2):
    """Pairs of crossings of different rays that can only be on one sheet: i, j, d = number of j minus number of i (0; 1 or -1 across angle 0)"""
    n, radius = len(c), ROLL * c.dr
    low, high = np.flatnonzero(c.turn < .02), np.flatnonzero(c.turn > .98)
    row = np.r_[np.arange(n), low, high].astype(np.int32)      # what lies near angle 0 stands on both ends of the unrolled turn
    d = np.r_[np.zeros(n, np.int8), np.full(len(low), 1, np.int8), np.full(len(high), -1, np.int8)]
    x = np.c_[(c.turn[row].astype(np.float64) + d) * math.tau * radius, c.z[row], (c.winding[row] - d) * SCALE]
    tree = cKDTree(x, leafsize=32, balanced_tree=False, compact_nodes=False)
    farthest, found = np.zeros(n, np.float32), ([], [], [])
    for a in range(0, n, part):
        b = min(a + part, n)
        far, k = nearest(tree, x[a:b], NEAREST + 1, REACH, threads)
        farthest[a:b] = np.where(np.isfinite(far[:, -1]), far[:, -1], 1e9)
        i, k, far = np.repeat(np.arange(a, b, dtype=np.int32), NEAREST + 1), k.ravel(), far.ravel()
        there = k < len(row)
        i, k, far = i[there], k[there], far[there]
        j = row[k]
        once = (c.ray[i] != c.ray[j]) & ((i < j) | (far > farthest[j] + 1e-3))                  # every pair once: j has not looked as far as i
        i, k, j = i[once], k[once], j[once]
        apart = (x[k, 2] - x[i, 2]) / SCALE
        k_ = np.abs(apart) < MOST
        i, k, j, apart = i[k_], k[k_], j[k_], apart[k_]
        ok = _in_gaps(c.winding, i, j, apart, s.inside, s.outside) < SURE
        for o, v in zip(found, (i, j, d[k])):
            o.append(v[ok])
    return tuple(np.concatenate(v) for v in found)


def _in_gaps(w, i, j, apart, inside, outside):
    """How far apart two crossings lie, in parts of the gap between sheets there: 0 is the same place, .5 half way to the next sheet"""
    wi = w[i].astype(np.float64)
    wj = wi + apart
    shift, out = wj - w[j], apart >= 0
    a, b = np.where(out, outside[i] - wi, wi - inside[i]), np.where(out, wj - (inside[j] + shift), (outside[j] + shift) - wj)     # towards each other
    p, q = np.where(out, wi - inside[i], outside[i] - wi), np.where(out, (outside[j] + shift) - wj, wj - (inside[j] + shift))     # on the other side,
    gap = np.fmin(a, b)
    gap = np.where(np.isnan(gap), np.fmin(p, q), gap)          # where a ray ends between them
    return (np.abs(apart) / np.clip(np.where(np.isnan(gap), .8, gap), .1, 1.2)).astype(np.float32)


def joined(c: Crossings, i, j, sheets, threads: int = 4, keep=None, say=None) -> np.ndarray:
    """For every pair: does m7's sheet run from crossing i to crossing j? sheets: the prediction, crossdate.recount.volume.Volume. keep: a file; the
    answers so far go there every `OFTEN` seconds, and a run that was cut off goes on from it."""
    ways, yes, done = _Ways(c, i, j), np.zeros(len(i), bool), 0
    order = np.argsort(ways.cell, kind="stable")
    cut = np.r_[0, np.flatnonzero(np.diff(ways.cell[order])) + 1, len(order)] if len(order) else np.zeros(1, int)
    mark = zlib.crc32(np.ascontiguousarray(j).data, zlib.crc32(np.ascontiguousarray(i).data, zlib.crc32(sheets.address.encode())))
    if keep is not None and Path(keep).exists():
        with np.load(keep) as f:
            if int(f["mark"]) == mark:
                yes, done = f["yes"], int(f["done"])

    def one(q):
        rows = order[cut[q]:cut[q + 1]]
        a, b, across = ways.ends(rows)
        corner = np.floor((a[0] + b[0]) / 2 / CELL).astype(np.int64) * CELL - MARGIN
        box = sheets.box(corner, CELL + 2 * MARGIN)
        yes[rows] = _walk(box, corner.astype(np.float64), a.astype(np.float64), b.astype(np.float64), across.astype(np.float64))

    with ThreadPoolExecutor(threads) as pool:
        noted = time.time()
        for q in range(done, len(cut) - 1, 4 * threads):
            upto = min(q + 4 * threads, len(cut) - 1)
            list(pool.map(one, range(q, upto)))
            if time.time() - noted < OFTEN and upto < len(cut) - 1:
                continue
            noted = time.time()
            if keep is not None:
                part = Path(keep).with_suffix(".new.npz")
                np.savez(part, yes=yes, done=upto, mark=mark)
                os.replace(part, keep)
            if say:
                say(f"m7 walked through in {upto:,} of {len(cut) - 1:,} cubes")
    return yes


class _Ways:
    """The straight ways between the crossings of pairs, sorted into cubes"""

    def __init__(self, c: Crossings, i, j, part: int = 1_000_000):
        self.c, self.i, self.j, self.cell = c, i, j, np.empty(len(i), np.int64)
        for q in range(0, len(i), part):
            e = slice(q, q + part)
            k = np.floor((c.place(i[e]) + c.place(j[e])) / 2 / CELL).astype(np.int64)
            self.cell[e] = (k[:, 0] << 40) | (k[:, 1] << 20) | k[:, 2]

    def ends(self, rows):
        """Both ends of the ways, and the direction across the sheet: that of both rays together"""
        c, i, j = self.c, self.i[rows], self.j[rows]
        u, v = c.step[c.ray[i]], c.step[c.ray[j]]
        across = u + v * np.sign((u * v).sum(1, keepdims=True))
        return c.place(i), c.place(j), across / np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-6)


@nb.njit(cache=True, nogil=True)
def _walk(box, corner, a, b, across):
    """From every a towards its b, always on the piece of sheet that lies nearest to where the walk is. Does it arrive, with a sheet on nearly all of
    the way?"""
    size, width = box.shape[0], 2 * ACROSS + 1
    on, yes = np.zeros(width, np.bool_), np.zeros(len(a), np.bool_)
    for q in range(len(a)):
        at, empty = float(ACROSS), 0
        for k in range(PLACES + 1):
            f = k / PLACES
            z, y, x = (a[q, 0] + f * (b[q, 0] - a[q, 0]) - corner[0], a[q, 1] + f * (b[q, 1] - a[q, 1]) - corner[1], a[q, 2] + f * (b[q, 2] - a[q, 2]) - corner[2])
            for m in range(width):
                v = (int(np.rint(z + (m - ACROSS) * across[q, 0])), int(np.rint(y + (m - ACROSS) * across[q, 1])), int(np.rint(x + (m - ACROSS) * across[q, 2])))
                on[m] = box[min(max(v[0], 0), size - 1), min(max(v[1], 0), size - 1), min(max(v[2], 0), size - 1)] > 0
            best, far, m = -1., 1e9, 0
            while m < width:
                if on[m]:
                    e = m
                    while e + 1 < width and on[e + 1]:
                        e += 1
                    middle = min(max(at, float(m)), float(e)) if e - m > THICK else (m + e) / 2.
                    if abs(middle - at) < far:
                        best, far = middle, abs(middle - at)
                    m = e + 1
                m += 1
            if best < 0 or far > PLAY:
                empty += 1
            else:
                at = best
        yes[q] = empty <= HOLES and abs(at - ACROSS) <= PLAY
    return yes
