"""Where the turns of an unrolling lie at given points: the nearest turn, and the next one on either side.

The turn number of a point is its angle about the axis (in turns) plus a whole number. Seen from a point with angle a, a turn's number is the whole
number k for which the turn passes at k + a. Two points on neighbouring sheets of one ray must get numbers that differ by 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..surface import _NAME, Surface
from .axis import Axis, follow


def _median(v):
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else np.nan


class Unrolling:
    """An unrolling (folder of tifxyz folders or .npz, as crossdate.surface reads them) handed out by halves of windings, with a turn number at every point."""

    def __init__(self, path, windings=None, step: int = 1, scale: float = 1.0, axis: Axis | None = None):
        self.path, self.step, self.scale, self._all = Path(path), step, scale, None
        if self.path.suffix == ".npz":
            self._all = Surface.load(self.path, windings, step, scale)
            self.numbers = self._all.windings()
        else:
            found = {int(m.group(1)) for d in self.path.iterdir() if (m := _NAME.search(d.name)) and (d / "x.tif").exists()}
            self.numbers = sorted(found if windings is None else found & {int(w) for w in windings})
        if not self.numbers:
            raise FileNotFoundError(f"no winding to read in {path}")
        self.axis = axis or Axis.from_winding(self._grid(self.numbers[0]))
        self.checked = None

    def _grid(self, w):
        return self._read(w)[0]

    def _read(self, w):
        """A winding's grid, and which part of its turn the columns cover: the whole of it, unless crossdate.export cropped it and noted the part"""
        s = self._all or Surface.load(self.path, [w], self.step, self.scale)
        return s.grid(w), s.meta.get(w, {}).get("crossdate", {}).get("part_of_turn", (0.0, 1.0))

    def halves(self):
        """Yields winding, points [rows, columns, 3] (z y x) and turn numbers [rows, columns]; both NaN where the sheet has no point."""
        seam, before, points, spans, jumps, joined = None, None, 0, [], 0, 0
        for w in self.numbers:
            g, part = self._read(w)
            g = np.moveaxis(g, 0, -1)
            ok = np.isfinite(g).all(-1)
            if ok.sum() < 4:
                before = None
                continue
            angle = self.axis.angle(np.where(ok[..., None], g, 0.0))
            d = np.where(ok[:, 1:] & ok[:, :-1], np.diff(angle, axis=1), np.nan)
            inner, outer = (0, -1) if _median(d - np.round(d)) >= 0 else (-1, 0)     # columns at the two ends of the winding
            along = part[0] + (part[1] - part[0]) * (np.arange(g.shape[1]) + 0.5) / g.shape[1]
            along = along if inner == 0 else 1 - along
            turn = follow(angle - along, ok)                                 # how far the angle is from an even winding; small, so gaps do no harm
            m = _median(turn)
            seam = m - np.round(m) if seam is None else seam + (m - seam) - np.round(m - seam)
            turn += along + w + np.round(seam - m)
            points += int(ok.sum())
            spans.append(np.nanmax(turn) - np.nanmin(turn))
            jumps += int((np.abs(np.diff(turn, axis=0)) > 0.5).sum() + (np.abs(np.diff(turn, axis=1)) > 0.5).sum())
            end = (w, g[:, outer].copy(), turn[:, outer].copy())
            if before is not None and before[0] == w - 1 and len(before[1]) == len(g):
                gap = _median(np.linalg.norm(g[:, inner] - before[1], axis=-1))
                width = _median(np.linalg.norm(g[:, inner] - g[:, 1 if inner == 0 else -2], axis=-1))
                if 0.2 * width < gap < 3 * width and abs(_median(turn[:, inner] - before[2])) < 0.5:
                    side = 1 if inner == 0 else -1                           # close the gap to the winding before
                    g = np.concatenate([before[1][:, None], g][::side], 1)
                    turn = np.concatenate([before[2][:, None], turn][::side], 1)
                    joined += 1
            before, half = end, g.shape[1] // 2
            yield w, g[:, :half + 1], turn[:, :half + 1]
            yield w, g[:, half:], turn[:, half:]
        self.checked = dict(windings=len(self.numbers), first=self.numbers[0], last=self.numbers[-1], points=points, jumps=jumps, seams_joined=joined,
                            turns_per_folder=[round(float(np.median(spans)), 2), round(float(max(spans)), 2)])
        if np.median(spans) > 1.5:
            raise ValueError(f"the folders of {self.path.name} hold {np.median(spans):.1f} turns each; one folder per winding is needed")


@dataclass
class Places:
    """What `locate` found at n points. Distances in voxels, negative = the turn lies inside the point; NaN = no turn within reach."""
    turn: np.ndarray                 # the nearest turn's number
    distance: np.ndarray             # its distance
    at: np.ndarray                   # its number with the angle, so floor(at) is the winding
    inside: np.ndarray               # the next turn on the axis' side, and its distance
    inside_distance: np.ndarray
    outside: np.ndarray              # the next turn on the other side
    outside_distance: np.ndarray
    least_across: np.ndarray | None = None       # the turn by the rule of LeastAcross, if it was asked for

    def nearest(self, limit: float):
        """Turn number where a turn lies within `limit` voxels, else NaN."""
        return np.where(np.abs(self.distance) <= limit, self.turn, np.nan)

    def between(self):
        """Turn number with its fraction: 64.5 is halfway between turns 64 and 65. NaN where a neighbour is missing."""
        a, b = self.inside_distance, self.outside_distance
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.inside + (self.outside - self.inside) * (-a) / (b - a)

    def spacing(self):
        """Distance (voxels) between the turns on either side."""
        return self.outside_distance - self.inside_distance

    def part(self, index) -> "Places":
        return Places(*(None if (v := getattr(self, k)) is None else v[index] for k in self.__dataclass_fields__))


class LeastAcross:
    """Another way to say which turn a point lies on: of all grid points within 45 voxels the one that lies least far
    across the sheet. It looks past a narrow dent of the surface at the point itself."""

    def __init__(self, points, angle, reach: float = 45.0):
        self.points, self.angle, self.reach, self.tree = points, angle, reach, cKDTree(points)
        self.far, self.turn = np.full(len(points), np.inf), np.full(len(points), np.nan)

    def look(self, g, turn) -> None:
        r, c = np.nonzero(np.isfinite(turn))
        k = np.isfinite(self.tree.query(g[r, c], distance_upper_bound=self.reach)[0])
        if not k.any():
            return
        r, c = r[k], c[k]
        v = g[r, c].astype(float)
        normal = np.cross(_slope(g, r, c, 1, 0), _slope(g, r, c, 0, 1))
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
        near = self.tree.query_ball_point(v, self.reach)
        i, q = np.repeat(np.arange(len(v)), [len(n) for n in near]), np.concatenate([np.asarray(n, int) for n in near])
        off = np.abs(((v[i] - self.points[q]) * normal[i]).sum(1))
        off[np.linalg.norm(normal, axis=1)[i] < 0.5] = np.inf                # a single row or column of points has no direction across
        order = np.lexsort((off, q))
        order = order[np.r_[True, q[order][1:] != q[order][:-1]]]
        order = order[off[order] < self.far[q[order]]]
        self.far[q[order]], self.turn[q[order]] = off[order], np.round(turn[r, c][i[order]] - self.angle[q[order]])


def _slope(g, r, c, down, right):
    """Difference of the two neighbours of grid points along one direction; at a rim or a hole the point itself stands in for the missing one."""
    here, ends = g[r, c].astype(float), []
    for s in (1, -1):
        y, x = r + s * down, c + s * right
        inside = (y >= 0) & (y < g.shape[0]) & (x >= 0) & (x < g.shape[1])
        p = g[np.clip(y, 0, g.shape[0] - 1), np.clip(x, 0, g.shape[1] - 1)]
        ends.append(np.where((inside & np.isfinite(p).all(1))[:, None], p, here))
    return ends[0] - ends[1]


def locate(unrolling: Unrolling, points, angle, **how) -> Places:
    """`locate_all` for one set of points [n, 3] z y x with their angles [n]."""
    return locate_all(unrolling, [dict(points=points, angle=angle, **how)])[0]


def locate_all(unrolling: Unrolling, asked, reach: float = 60.0) -> list[Places]:
    """Reads the unrolling once and answers several sets of points: dicts with points [n, 3] (z y x) and angle [n] in turns, followed along
    whatever connects the points. The foot on each turn is the closest point on the triangles of the grid, `window` cells to each side of the
    closest vertex, which is looked for from `starts` first guesses (3 and 3 find the exact foot; 1 and 2 are enough for many points)."""
    rules = [LeastAcross(a["points"], a["angle"]) if a.get("across") else None for a in asked]
    out = [closest(len(a["points"]), rows) for a, rows in zip(asked, all_turns(unrolling, asked, reach, [r for r in rules if r]))]
    for places, rule in zip(out, rules):
        places.least_across = rule and rule.turn
    return out


def all_turns(unrolling: Unrolling, asked, reach: float = 60.0, also=()) -> list[np.ndarray]:
    """For every set of points the rows (point, turn number, signed distance, number with angle): one for each turn within `reach` voxels.
    `also`: whatever else wants to look at the surface while it is read."""
    asked = [dict(starts=3, window=3) | a | dict(points=np.asarray(a["points"], float).reshape(-1, 3), angle=np.asarray(a["angle"], float))
             for a in asked]
    found = [[np.zeros((0, 4))] for _ in asked]
    for _, g, turn in unrolling.halves():
        for other in also:
            other.look(g, turn)
        for a, rows in zip(asked, found):
            rows.append(_feet(g, turn, a["points"], a["angle"], unrolling.axis, reach, a["starts"], a["window"]))
    out = []
    for rows in found:
        r = np.concatenate(rows)
        r = r[np.lexsort((np.abs(r[:, 2]), r[:, 1], r[:, 0]))]               # of every turn the closest foot
        out.append(r[np.r_[True, (r[1:, :2] != r[:-1, :2]).any(1)]] if len(r) else r)
    return out


def closest(n: int, rows) -> Places:
    """Rows of `all_turns` for n points -> the nearest turn of each point and its neighbours."""
    q, k, d, f = rows.T
    q, out = q.astype(int), Places(*(np.full(n, np.nan) for _ in range(7)))
    for keep, names in ((np.ones(len(q), bool), (("turn", k), ("distance", d), ("at", f))),
                        (d < 0, (("inside", k), ("inside_distance", d))), (d >= 0, (("outside", k), ("outside_distance", d)))):
        i = np.flatnonzero(keep)
        i = i[np.lexsort((np.abs(d[i]), q[i]))][::-1]                        # the closest is written last
        for name, v in names:
            getattr(out, name)[q[i]] = v[i]
    return out


def _feet(g, turn, points, angle, axis, reach, starts, window):
    """Rows (point, turn number, signed distance, number with angle): the closest foot of each point on this half winding, if within reach."""
    ok = np.isfinite(turn)
    if not ok.any():
        return np.zeros((0, 4))
    size = np.nanmax([_median(np.linalg.norm(np.diff(g, axis=a), axis=-1)) for a in (0, 1) if g.shape[a] > 1])
    n = max(1, int(round(80 / size)))                                        # rough look: one vertex for every n x n cells
    r, c = _one_per_block(ok, n)
    z = g[r, c, 0]
    near = np.flatnonzero((points[:, 0] > z.min() - 2 * reach) & (points[:, 0] < z.max() + 2 * reach))
    if not len(near):
        return np.zeros((0, 4))
    starts = min(starts, len(r))
    dist, j = cKDTree(g[r, c]).query(points[near], k=starts, distance_upper_bound=reach + max(0.8 * n, 1) * size)
    dist, j = dist.reshape(len(near), starts), j.reshape(len(near), starts)
    i, s = np.nonzero(np.isfinite(dist))
    rows = []
    for a in range(0, len(i), 1500):
        b = slice(a, a + 1500)
        q, r0, c0 = near[i[b]], r[j[i[b], s[b]]], c[j[i[b], s[b]]]
        for half in (n + 1, 3):
            r0, c0, v = _closest_vertex(g, points[q], r0, c0, half)
        best = np.lexsort((v, q))
        best = best[np.r_[True, q[best][1:] != q[best][:-1]]]
        q, r0, c0 = q[best], r0[best], c0[best]
        foot, normal, ref = _on_triangles(g, turn, points[q], r0, c0, window)
        d = np.linalg.norm(foot, axis=1)
        keep = d <= reach
        q, foot, normal, d, ref = q[keep], foot[keep], normal[keep], d[keep], ref[keep]
        where = foot + points[q]
        normal = normal * np.sign((normal * axis.outward(where)).sum(1, keepdims=True))
        at = axis.angle(where)
        at = at + np.round(ref - at)
        rows.append(np.stack([q, np.round(at - angle[q]), np.where((foot * normal).sum(1) < 0, -d, d), at], 1))
    return np.concatenate(rows) if rows else np.zeros((0, 4))


def _one_per_block(ok, n):
    """Row and column of the valid vertex nearest to the middle of every n x n block."""
    rows, cols = -(-ok.shape[0] // n), -(-ok.shape[1] // n)
    full = np.zeros((rows * n, cols * n), bool)
    full[:ok.shape[0], :ok.shape[1]] = ok
    b = full.reshape(rows, n, cols, n).transpose(0, 2, 1, 3).reshape(rows, cols, -1)
    y, x = np.divmod(np.arange(n * n), n)
    order = np.argsort((y - (n - 1) / 2) ** 2 + (x - (n - 1) / 2) ** 2, kind="stable")
    b = b[..., order]
    i, j = np.nonzero(b.any(-1))
    k = order[b[i, j].argmax(-1)]
    return i * n + y[k], j * n + x[k]


def _window(r, c, half, shape):
    o = np.arange(-half, half + 1)
    y, x = (v.ravel() for v in np.meshgrid(o, o, indexing="ij"))
    return np.clip(r[:, None] + y, 0, shape[0] - 1), np.clip(c[:, None] + x, 0, shape[1] - 1)


def _closest_vertex(g, p, r, c, half):
    y, x = _window(r, c, half, g.shape)
    d = np.linalg.norm(g[y, x] - p[:, None], axis=-1)
    d = np.where(np.isfinite(d), d, np.inf)
    k = d.argmin(1)
    i = np.arange(len(p))
    return y[i, k], x[i, k], d[i, k]


def _on_triangles(g, turn, p, r, c, half):
    """Closest point on the cells around vertex (r, c), relative to p; the triangle's normal; the turn number of one of its corners."""
    o = np.arange(-half, half)
    y, x = (v.ravel() for v in np.meshgrid(o, o, indexing="ij"))
    y, x = r[:, None] + y, c[:, None] + x
    out = (y < 0) | (x < 0) | (y >= g.shape[0] - 1) | (x >= g.shape[1] - 1)
    y, x = np.clip(y, 0, max(g.shape[0] - 2, 0)), np.clip(x, 0, max(g.shape[1] - 2, 0))
    a, b, d, e = (g[y + i, x + j].astype(float) - p[:, None] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    out |= ~np.isfinite(a + b + d + e).all(-1)
    A, B, C = np.concatenate([a, e], 1), np.concatenate([b, d], 1), np.concatenate([d, b], 1)
    foot = _closest_to_origin(A, B, C)
    dist = (foot ** 2).sum(-1)
    dist[np.concatenate([out, out], 1)] = np.inf
    i, k = np.arange(len(p)), dist.argmin(1)
    A, B, C, foot = A[i, k], B[i, k], C[i, k], foot[i, k]
    normal = np.cross(B - A, C - A)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    foot[~np.isfinite(dist[i, k])] = np.inf
    m = k % y.shape[1]
    return foot, normal, turn[y[i, m], x[i, m]]


def _closest_to_origin(a, b, c):
    """Point of the triangles a b c [..., 3] that is closest to the origin."""
    def dot(u, v):
        return np.einsum("...i,...i->...", u, v)
    ab, ac, bc = b - a, c - a, c - b
    d1, d2, d3, d4, d5, d6 = -dot(ab, a), -dot(ac, a), -dot(ab, b), -dot(ac, b), -dot(ab, c), -dot(ac, c)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    whole = va + vb + vc
    in_face = (va >= 0) & (vb >= 0) & (vc >= 0) & (whole > 0)
    whole = np.where(whole > 0, whole, 1.0)
    face = a + ab * (vb / whole)[..., None] + ac * (vc / whole)[..., None]
    sides = np.stack([p + e * np.clip(-dot(p, e) / np.maximum(dot(e, e), 1e-9), 0, 1)[..., None] for p, e in ((a, ab), (a, ac), (b, bc))])
    best = np.where(np.isfinite(sides).all(-1), dot(sides, sides), np.inf).argmin(0)
    side = np.take_along_axis(sides, best[None, ..., None], 0)[0]
    return np.where(in_face[..., None], face, side)
