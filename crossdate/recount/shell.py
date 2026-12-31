"""Where the paper ends: the number of the last sheet, by angle and height.

A scroll that has lost outer layers has no outermost turn: its outline cuts through many of them. A fit that gives the whole outline one
number squeezes or stretches what lies inside. This module counts on straight rays outward from a turn whose number is known:

    sheets_between   sheets between two places of a ray, from the faces a surface model shows there; `gap_table` learns from places that
                     people counted how many sheets a gap between two faces stands for
    last_face        the last face on a ray that is a sheet
    chain            numbers for checked pieces of sheet: two pieces that follow each other on a ray lie as many sheets apart as
                     `sheets_between` says. Pressed places hide sheets, so each pair is judged where it lies farthest apart
    Correction       what a way of counting still misses or doubles, by band of windings and height, measured where people counted
    by_cell          the table: number of the last sheet, its range, and the number a spiral has at the shell mesh

Lengths are in voxels along the ray, angles in turns (0 to 1), numbers rise outward.
"""
from __future__ import annotations

import csv

import numpy as np
from scipy.optimize import nnls
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

GAPS = np.array([0, 5, 8, 11, 14, 17, 20, 24, 28, 34, 42, 55, 80, np.inf])         # classes of gaps between two faces, voxels of 9.6 um
USUAL = np.array([0, .2, .7, .95, 1, 1, 1, 1, 1.05, 1.2, 1.5, 2, 3])               # sheets a gap stands for where nothing was learned


def gap_table(places, sheets, gaps=GAPS, usual=USUAL, hold: float = 2.0) -> np.ndarray:
    """Sheets per class of gaps. `places`: for every step that people counted the places along it (mark, faces, mark); `sheets`: their count."""
    seen = np.array([np.histogram(np.diff(p), gaps)[0] for p in places], float)
    return nnls(np.vstack([seen, np.sqrt(hold) * np.eye(len(usual))]), np.r_[np.asarray(sheets, float), np.sqrt(hold) * usual])[0]


def sheets_between(faces, start: float, end: float, table=USUAL, gaps=GAPS, touch: float = 5.0) -> float:
    """Whole sheets from the sheet at `start` to the sheet at `end`; places closer than `touch` are one sheet."""
    if end - start < touch:
        return 0.0
    faces = np.asarray(faces, float)
    along = np.r_[start, faces[(faces > start + touch) & (faces < end - touch)], end]
    return float(np.round(table[np.searchsorted(gaps, np.diff(along), "right") - 1].sum()))


def last_face(start, length, longest: float = 40.0, outline: float = np.inf) -> float:
    """Middle of the last face inside `outline`. Longer faces are no sheets: models paint blobs at the edge of a masked scan."""
    start, length = np.asarray(start, float), np.asarray(length, float)
    middle = (start + length / 2)[(length <= longest) & (start + length / 2 <= outline)]
    return float(middle.max()) if len(middle) else np.nan


def chain(lower, upper, sheets, apart, root: int, number: float = 0.0, widest: float = 0.3, least: int = 3, quantile: float = 0.5,
          rounds: int = 40) -> dict:
    """Numbers of pieces, {piece: number}, from steps between neighbours on rays, so that one wrong step moves nothing else.

    lower, upper   pieces on both sides of a step
    sheets, apart  sheets between them and their distance on that ray
    root, number   the piece that is known and its number
    widest, least  share of a pair's rays that count, the farthest apart first, and how many at least
    Pieces that do not hang together with the root are left out."""
    lower, upper, sheets, apart = (np.asarray(x) for x in (lower, upper, sheets, apart))
    names, ends = np.unique(np.r_[lower, upper], return_inverse=True)
    a, b = ends[:len(lower)].astype(np.int64), ends[len(lower):].astype(np.int64)
    order = np.lexsort((-apart, a * len(names) + b))
    pair, first, rays = np.unique((a * len(names) + b)[order], return_index=True, return_counts=True)
    step, weight = np.zeros(len(pair)), np.zeros(len(pair))
    for j, (s, n) in enumerate(zip(first, rays)):
        v = np.sort(sheets[order[s:s + max(min(n, least), int(np.ceil(n * widest)))]])
        step[j] = v[min(len(v) - 1, int(len(v) * quantile))]
        weight[j] = min(n, 30) / (1 + 2 * (v[3 * len(v) // 4] - v[len(v) // 4]))
    a, b, at = pair // len(names), pair % len(names), int(np.searchsorted(names, root))
    island = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(names),) * 2), directed=False)[1]
    keep = island[a] == island[at]
    a, b, step, weight = a[keep], b[keep], step[keep], weight[keep]
    n, w, x = len(names), weight.copy(), np.zeros(len(names))
    hold = np.where(np.arange(n) == at, 1e6, 1e-9)
    for _ in range(rounds):                                 # least absolute misfit by weighted least squares
        m = coo_matrix((np.r_[w, w, -w, -w], (np.r_[a, b, a, b], np.r_[a, b, b, a])), (n, n)) + diags(hold)
        right = np.bincount(b, w * step, n) - np.bincount(a, w * step, n)
        right[at] += 1e6 * number
        x = spsolve(m.tocsc(), right)
        w = weight / np.maximum(np.abs(x[b] - x[a] - step), 0.03)
    return {int(p): float(v) for p, v, i in zip(names, x, island) if i == island[at]}


class Correction:
    """Ratio of a count to the people's, by band of windings, smooth over the height.

    height, winding   of each step that people counted (middle of the step)
    people, counted   their sheets and the counter's
    line              which line the step belongs to; chance is judged by drawing lines
    bands             edges of the bands; a band without steps takes the mean of the two before it
    reach, hold       width of the smoothing (voxels) and the weight, in sheets, of the ratio of all heights"""

    def __init__(self, height, winding, people, counted, line, bands=(57, 70, 84, 100, 116, 136), reach: float = 1200.0, hold: float = 15.0,
                 draws: int = 80, seed: int = 0):
        self.height, self.people, self.counted = (np.asarray(x, float) for x in (height, people, counted))
        self.bands, self.reach, self.hold = np.asarray(bands, float), reach, hold
        self.band = np.clip(np.searchsorted(self.bands, winding, "right") - 1, 0, len(bands) - 2)
        line = np.unique(line, return_inverse=True)[1]
        n, r = line.max() + 1, np.random.default_rng(seed)
        self.times = [np.ones(len(line))] + [np.bincount(r.integers(0, n, n), minlength=n)[line].astype(float) for _ in range(draws)]

    def at(self, height: float) -> np.ndarray:
        """[1 + draws, bands]: the ratio itself first, then its chance values."""
        near, out = np.exp(-0.5 * ((self.height - height) / self.reach) ** 2), np.ones((len(self.times), len(self.bands) - 1))
        for d, times in enumerate(self.times):
            for j in range(out.shape[1]):
                g = self.band == j
                p, c = self.people[g] * times[g], self.counted[g] * times[g]
                everywhere = c.sum() / p.sum() if p.sum() >= 8 and j < 4 else out[d, max(0, j - 2):j].mean() if j else 1.0
                out[d, j] = ((near[g] * c).sum() + self.hold * everywhere) / ((near[g] * p).sum() + self.hold)
        return np.clip(out, 0.6, 1.5)

    def split(self, winding) -> np.ndarray:
        """[..., bands]: turns that lie in each band from the first edge out to `winding`."""
        w = np.asarray(winding, float)[..., None]
        return np.clip(np.minimum(w, self.bands[1:]) - self.bands[:-1], 0, None)

    def number(self, steps, height: float) -> np.ndarray:
        """[1 + draws, rays]: number of the last sheet from the steps by band [rays, bands]."""
        return self.bands[0] + (1 / self.at(height)) @ np.asarray(steps, float).T


def by_cell(angle, numbers, mesh=None, cells: int = 72, least: int = 30, sheet: float = 17.5) -> list[dict]:
    """One row for each part of the circle at one height.

    angle     of each ray
    numbers   list of [1 + draws, rays], one for each way of counting (`Correction.number`)
    mesh      distance from the last sheet to the shell mesh on each ray, NaN where there is none
    sheet     usual distance of two sheets, to go on counting to the mesh"""
    rows, part = [], np.floor(np.asarray(angle, float) % 1 * cells).astype(int)
    mesh = np.full(len(part), np.nan) if mesh is None else np.asarray(mesh, float)
    for c in range(cells):
        g = part == c
        if g.sum() < least:
            continue
        middle = np.array([np.median(n[:, g], 1) for n in numbers])                # [ways, 1 + draws]
        number, there = middle[:, 0].mean(), np.isfinite(mesh[g]).mean() > 0.5
        rows.append(dict(angle_from=c / cells, angle_to=(c + 1) / cells, last_sheet=number, low=np.quantile(middle[:, 1:], 0.1, 1).min(),
                         high=np.quantile(middle[:, 1:], 0.9, 1).max(), ways=[float(v) for v in middle[:, 0]],
                         at_the_mesh=number + np.nanmedian(mesh[g]) / sheet if there else np.nan))
    return rows


def write(path, rows: list[dict]) -> None:
    """The rows of `by_cell`, with any fields added to them, as a table."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(rows[0])
        w.writerows([[" ".join(f"{x:.1f}" for x in v) if isinstance(v, list) else round(float(v), 4) for v in r.values()] for r in rows])
