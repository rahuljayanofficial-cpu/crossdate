"""Shapes of the turns: cut at heights, laid flat, and asked whether they lie on a sheet.

Points are z, y, x in voxels of the fit volume (9.6 um). Heights are z. Angles are parts of a turn around the scroll's axis.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from ..surface import _NAME, Surface
from .scan import read_json

UNKNOWN, ON, BETWEEN, NOTHING = 0, 1, 2, 3                       # the answers of `sheet_state`


class Axis:
    """The scroll's axis: y and x for every height."""

    def __init__(self, z, y, x):
        by = np.argsort(z)
        self.z, self.y, self.x = (np.asarray(v, float)[by] for v in (z, y, x))

    @classmethod
    def load(cls, source) -> "Axis":
        """From the team's umbilicus.json (address or file)."""
        p = read_json(source)["control_points"]
        return cls(*([q[k] for q in p] for k in "zyx"))

    def at(self, z):
        return np.interp(z, self.z, self.y), np.interp(z, self.z, self.x)

    def angle(self, z, y, x):
        """Angle in turns, 0 to 1, growing from x towards y."""
        cy, cx = self.at(z)
        return (np.arctan2(y - cy, x - cx) / (2 * np.pi)) % 1.0


def windings_in(path) -> list[int]:
    """The winding numbers of an unrolling, without reading its points."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as f:
            return sorted(int(w) for w in f["winding"])
    found = (_NAME.search(d.name) for d in path.iterdir() if (d / "x.tif").exists())
    return sorted(int(m.group(1)) for m in found if m)


def each_winding(path, windings=None, step: int = 1):
    """(winding, grid) one after the other, so that only one winding is in memory."""
    if Path(path).suffix == ".npz":
        yield from Surface.load(path, windings, step).grids.items()
        return
    for w in windings_in(path):
        if windings is None or w in windings:
            yield w, Surface.load(path, [w], step).grid(w)


def closed(windings):
    """The same windings, each with one more column where the next one goes on. The columns of an unrolling are shared out among its windings,
    so the cell between the last column of one and the first of the next belongs to neither, and a line through it would miss a turn."""
    held = None
    for w, grid in windings:
        if held is not None:
            yield held[0], _go_on(held[1], grid) if w == held[0] + 1 else held[1]
        held = w, grid
    if held is not None:
        yield held


def _go_on(grid, after):
    if grid.shape[1] != after.shape[1]:
        return grid
    cell = float(np.nanmedian(np.linalg.norm(np.diff(grid, axis=2), axis=0)))
    for end, start, left in ((-1, 0, False), (0, -1, True)):
        away = np.linalg.norm(grid[:, :, end] - after[:, :, start], axis=0)
        near = np.nan_to_num(away, nan=np.inf) < 3 * cell
        if near.sum() > 0.5 * np.isfinite(away).sum() > 0:
            more = np.where(near, after[:, :, start], np.nan)[:, :, None].astype(grid.dtype)
            return np.concatenate([more, grid] if left else [grid, more], 2)
    return grid


def _between(xp, values, x, widest):
    """Linear interpolation of the rows of `values` at x; NaN outside of xp and across steps of xp wider than `widest`."""
    j = np.searchsorted(xp, x, "right").clip(1, len(xp) - 1)
    d = xp[j] - xp[j - 1]
    t = (x - xp[j - 1]) / np.maximum(d, 1e-9)
    out = values[:, j - 1] * (1 - t) + values[:, j] * t
    out[:, (t < 0) | (t > 1) | (d > widest)] = np.nan
    return out


def by_height(grid, heights) -> np.ndarray:
    """One winding [3, rows, columns] cut at heights: y and x as [2, heights, columns], NaN where the winding has no surface.
    More layers behind z, y, x are cut along with them."""
    z = grid[0]
    with np.errstate(invalid="ignore"):
        rise = np.diff(z, axis=0)
    if np.nanmedian(rise) < 0:
        grid, z = grid[:, ::-1], z[::-1]
    widest = 3 * abs(float(np.nanmedian(rise)))
    out = np.full((len(grid) - 1, len(heights), z.shape[1]), np.nan, np.float32)
    good = np.isfinite(grid).all(0)
    for c in np.flatnonzero(good.sum(0) > 1):
        r = good[:, c]
        out[:, :, c] = _between(np.maximum.accumulate(z[r, c].astype(float)), grid[1:, r, c], heights, widest)
    return out


def by_angle(grid, axis: Axis, heights, angles) -> np.ndarray:
    """One winding at regular heights and angles (0 to 1): points [3, heights, angles]."""
    cut = by_height(grid, heights)
    out = np.full((3, len(heights), len(angles)), np.nan, np.float32)
    for i, h in enumerate(heights):
        there = np.flatnonzero(np.isfinite(cut[0, i]))
        if len(there) < 3:
            continue
        q = cut[:, i][:, there]
        a = axis.angle(h, *q)
        by, gap = np.diff(a), np.diff(there)
        by -= np.round(by)
        by += np.round(np.median(by[gap == gap.min()]) * gap - by)         # across a hole the angle goes on as beside it, also past half a turn
        a = a[0] + np.concatenate([[0], np.cumsum(by)])
        if a[-1] < a[0]:
            a, q = a[::-1], q[:, ::-1]
        a -= np.floor((a[0] + a[-1]) / 2)
        out[0, i], out[1:, i] = h, _between(np.maximum.accumulate(a), q, angles, 5 * max(np.median(np.diff(a)), 1e-4))
    out[0][np.isnan(out[1])] = np.nan
    return out


def closest(grid, point) -> tuple[float, np.ndarray]:
    """Distance (voxels) from a point to one winding, and the nearest point of that winding."""
    d = ((grid - np.asarray(point, np.float32)[:, None, None]) ** 2).sum(0)
    if not np.isfinite(d).any():
        return np.inf, np.full(3, np.nan)
    r, c = np.unravel_index(np.nanargmin(d), d.shape)
    part = grid[:, max(0, r - 2):r + 3, max(0, c - 2):c + 3]
    if min(part.shape[1:]) < 2:
        return float(np.sqrt(d[r, c])), grid[:, r, c]
    q = np.meshgrid(*(np.linspace(0, n - 1, (n - 1) * 24 + 1) for n in part.shape[1:]), indexing="ij")
    fine = np.stack([map_coordinates(v, q, order=1) for v in part])
    e = np.sqrt(((fine - np.asarray(point)[:, None, None]) ** 2).sum(0))
    e[~np.isfinite(e)] = np.inf
    k = np.unravel_index(e.argmin(), e.shape)
    return (float(e[k]), fine[(slice(None), *k)]) if np.isfinite(e[k]) else (float(np.sqrt(d[r, c])), grid[:, r, c])


def _in_order(parts, axis: Axis, heights):
    """Turn the columns of neighbouring windings so that the end of one touches the beginning of the next."""
    mid = np.argsort(np.abs(np.arange(len(heights)) - len(heights) // 2))
    ends = []
    for k, p in enumerate(parts):
        if p is None:
            ends.append(None)
            continue
        i = next((i for i in mid if np.isfinite(p[0, i]).sum() > 2), None)
        if i is None:
            parts[k] = None
            ends.append(None)
            continue
        q = p[:, i][:, np.isfinite(p[0, i])]
        a = np.unwrap(axis.angle(heights[i], *q), period=1.0)
        if a[-1] < a[0]:
            parts[k], q = p[:, :, ::-1], q[:, ::-1]
        ends.append((q[:, 0], q[:, -1]))
    votes = [np.linalg.norm(a[0] - b[1]) - np.linalg.norm(a[1] - b[0]) for a, b in zip(ends, ends[1:]) if a and b]
    if votes and np.sum(votes) < 0:                              # winding numbers grow against the angle
        parts = [None if p is None else p[:, :, ::-1] for p in parts]
    return parts


def laid_flat(parts, axis: Axis, centre, heights, length, widest: float = 80.0) -> np.ndarray:
    """A piece of a winding laid flat: points [3, heights, length].

    parts: the winding before, the winding itself, the one after it (None if missing), each from `by_height` at `heights`.
    centre: a point z, y, x on the winding; it comes to lie in the middle. length: distances along the winding from the middle, in voxels.
    Every row keeps its true length; steps wider than `widest` voxels stay empty."""
    parts = _in_order(list(parts), axis, heights)
    out = np.full((3, len(heights), len(length)), np.nan, np.float32)
    start = int(np.abs(np.asarray(heights) - centre[0]).argmin())
    for way in (range(start, len(heights)), range(start - 1, -1, -1)):
        here, share = np.asarray(centre[1:], float), None
        if way.step == -1 and np.isfinite(out[1, start]).any():
            here, share = middle
        for i in way:
            rows = [p[:, i][:, np.isfinite(p[0, i])] if p is not None else np.zeros((2, 0)) for p in parts]
            q = np.concatenate(rows, 1).astype(float)
            if q.shape[1] < 3:
                continue
            step = np.linalg.norm(np.diff(q, axis=1), axis=0)
            s = np.r_[0.0, np.cumsum(step)]
            d = np.diff(q, axis=1)
            t = np.clip(((here[:, None] - q[:, :-1]) * d).sum(0) / np.maximum(step ** 2, 1e-9), 0, 1)
            far = np.linalg.norm(q[:, :-1] + t * d - here[:, None], axis=0)
            if share is None:                                    # the first row: only the winding itself
                k = np.arange(len(far))
                n0 = rows[0].shape[1]
                far = np.where((k >= n0) & (k < n0 + rows[1].shape[1]), far, np.inf)
            else:                                                # later rows: stay on this turn
                far = np.where(np.abs(s[:-1] / s[-1] - share) < 0.12, far, np.inf)
            k = int(far.argmin())
            if not far[k] < 3 * widest:
                continue
            s0 = s[k] + t[k] * step[k]
            here, share = q[:, k] + t[k] * d[:, k], s0 / s[-1]
            if i == start:
                middle = (here, share)
            keep = np.r_[True, step > 1e-6]
            out[0, i], out[1:, i] = heights[i], _between(s[keep], q[:, keep], s0 + length, widest)
    out[0][np.isnan(out[1])] = np.nan
    return out


def normals(points) -> np.ndarray:
    """Unit vectors across the sheet for a grid of points [3, rows, columns]."""
    a, b = (np.gradient(points, axis=k) for k in (1, 2))
    n = np.cross(a, b, axis=0)
    return n / np.maximum(np.linalg.norm(n, axis=0), 1e-9)


def finer(points, rows: int, columns: int, part=(slice(None), slice(None))) -> np.ndarray:
    """The same grid of points with more rows and columns, or a part of that finer grid; empty wherever a corner is empty."""
    r, c = points.shape[1:]
    q = np.meshgrid(np.linspace(0, r - 1, rows)[part[0]], np.linspace(0, c - 1, columns)[part[1]], indexing="ij")
    return np.stack([map_coordinates(v, q, order=1) for v in points.astype(np.float32)])


def sheet_state(sheets, points, across, near: float = 2.0, reach: int = 25, anywhere: bool = False):
    """What the team's surface prediction says about every point of a surface.

    ON: a predicted sheet within `near` voxels (19 um) along the normal. BETWEEN: not on a sheet, predicted sheets on both sides within
    `reach` voxels (0.24 mm), and further than a quarter of their distance from both. UNKNOWN: everything else. NOTHING: no surface here.
    anywhere: also return, for every point, the share of the places along its normal that count as on a sheet. That is what a surface lying
    anywhere between these sheets would reach by chance, and what a share "on a sheet" has to be compared with."""
    far = reach + 1
    away = np.arange(-reach, reach + 1)
    ways = np.stack([points + k * across for k in away], 1)
    hit = np.nan_to_num(sheets.at(ways, order=0)) > 127
    size = np.abs(away).reshape(-1, *[1] * (hit.ndim - 1))
    inner = np.where(hit[: reach + 1], size[: reach + 1], far).min(0)
    outer = np.where(hit[reach:], size[reach:], far).min(0)
    least = np.minimum(inner, outer)
    state = np.full(least.shape, UNKNOWN, np.uint8)
    state[(inner < far) & (outer < far) & (least > np.maximum(near, 0.25 * (inner + outer)))] = BETWEEN
    state[least <= near] = ON
    state[~np.isfinite(points + across).all(0)] = NOTHING
    if not anywhere:
        return state
    n, end = int(near), len(hit) - int(near)
    wide = hit[n:end].copy()
    for k in range(1, n + 1):
        wide |= hit[n - k:end - k] | hit[n + k:end + k]
    return state, wide.mean(0, dtype=np.float32)


def shares(state, weight=None, anywhere=None) -> dict:
    """Shares of the whole area, holes included: on a sheet, between two sheets, unknown, nothing (no surface). They add up to 1.
    anywhere: from `sheet_state`; gives the share that a surface with the same holes would have on a sheet by chance."""
    w = np.ones(state.shape) if weight is None else np.broadcast_to(weight, state.shape)
    total = float(w.sum())
    share = lambda part: round(float(part.sum()) / total, 4) if total else 0.0
    out = {name: share(w[state == s]) for name, s in (("on", ON), ("between", BETWEEN), ("unknown", UNKNOWN), ("nothing", NOTHING))}
    if anywhere is not None:
        out["anywhere"] = share((w * anywhere)[state != NOTHING])
    return out
