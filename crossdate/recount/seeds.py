"""Places for new rays on an unrolling: evenly spread over chosen turns, or along the edge of the papyrus, straight across the sheet there.

The unrolling is used for places and directions only, never for its count, so it may be wrong about the turns."""
from __future__ import annotations

import numpy as np

HALF = 192.0                                                # samples from a ray's start to its seed
REACH = 40                                                  # voxels: the edge lies so close to the outermost turn of an unrolling, or closer


def _spread(a: np.ndarray, axis: int) -> float:
    d = np.linalg.norm(np.diff(a, axis=axis), axis=-1)
    return float(np.nanmedian(d)) if np.isfinite(d).any() else np.inf


def _resample(a: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """a [rows, columns, 3] at fractional rows and columns, linear in between; NaN where one of the four corners is missing."""
    r, c = np.minimum(rows.astype(int), a.shape[0] - 2), np.minimum(cols.astype(int), a.shape[1] - 2)
    f, g = (rows - r)[:, None, None], (cols - c)[None, :, None]
    at = lambda i, j: a[np.ix_(r + i, c + j)]
    return (1 - f) * ((1 - g) * at(0, 0) + g * at(0, 1)) + f * ((1 - g) * at(1, 0) + g * at(1, 1))


def on_surface(surface, windings, spacing: float = 32.0, heights=None, smooth: float = 100.0) -> dict:
    """Rays through the given turns of a `crossdate.surface.Surface`, about `spacing` voxels apart along the turn and in height, pointing
    outward. Their direction is the surface's own over `smooth` voxels to each side (at least one grid step). Returns the same keys as a
    ray file without crossings; `official_ray` is -1."""
    o, u, w = [], [], []
    for n in windings:
        g = np.moveaxis(surface.grid(n), 0, -1).astype(np.float64)                              # rows, columns, z y x
        apart = [_spread(g, k) for k in (0, 1)]                                                 # voxels between grid points, down and along
        a, b = (max(1, round(smooth / x)) if np.isfinite(x) else 1 for x in apart)
        if g.shape[0] <= 2 * a + 1 or g.shape[1] <= 2 * b + 1 or not np.isfinite(apart).all():
            continue
        rows, cols = np.arange(0, g.shape[0] - 2 * a - 1, spacing / apart[0]), np.arange(0, g.shape[1] - 2 * b - 1, spacing / apart[1])
        down, along = g[2 * a:, b:-b] - g[:-2 * a, b:-b], g[a:-a, 2 * b:] - g[a:-a, :-2 * b]
        p, v = _resample(g[a:-a, b:-b], rows, cols), _resample(np.cross(down, along), rows, cols)
        v = v / np.linalg.norm(v, axis=-1, keepdims=True)
        seen = np.isfinite(g).sum(1)
        middle = np.where(seen > 0, np.nansum(g, axis=1) / np.maximum(seen, 1), np.nan)[a:-a]   # of the turn, at every height
        axis = np.stack([np.interp(rows, np.arange(len(middle)), middle[:, k]) for k in (1, 2)], -1)[:, None]
        v *= np.where(((p[..., 1:] - axis) * v[..., 1:]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
        ok = np.isfinite(p).all(-1) & np.isfinite(v).all(-1)
        if heights is not None:
            ok &= (p[..., 0] >= heights[0]) & (p[..., 0] < heights[1])
        o.append(p[ok] - HALF * v[ok])
        u.append(v[ok])
        w.append(np.full(int(ok.sum()), n))
    if not o:
        o, u, w = [np.zeros((0, 3))], [np.zeros((0, 3))], [np.zeros(0, int)]
    w = np.concatenate(w)
    return dict(ray_origin_zyx=np.concatenate(o).astype(np.float32), ray_step_zyx=np.concatenate(u).astype(np.float32),
                seed_winding=w.astype(np.int16), official_ray=np.full(len(w), -1, np.int64))


def at_the_edge(surface, outside, samples: int, spacing: float = 32.0, heights=None, smooth: float = 100.0) -> dict:
    """Rays that end where the papyrus ends, `samples` voxels long: about one for every `spacing` x `spacing` voxels of its outline, straight across the
    outermost turn that the unrolling has there. outside(points, None): which points lie beyond the edge, `export.turns.paper_end`. The same keys as
    `on_surface`; `official_ray` is -1, -2, -3 ..., a number of its own for every ray."""
    found = []
    for n in surface.windings():
        r = on_surface(surface, [n], spacing, heights, smooth)
        step, winding = r["ray_step_zyx"].astype(np.float64), r["seed_winding"]
        place = r["ray_origin_zyx"] + HALF * step
        k = np.flatnonzero(~outside(place, None) & outside(place + REACH * step, None)) if len(place) else []
        if len(k):
            way = np.stack([outside(place[k] + t * step[k], None) for t in range(1, REACH + 1)]).argmax(0) + 1
            found.append((way, place[k] + way[:, None] * step[k], step[k], winding[k]))
    if not found:
        raise ValueError(f"no turn of {surface.name} lies less than {REACH} voxels below the edge")
    way, end, step, winding = (np.concatenate(v) for v in zip(*found))
    side = np.array([spacing, *[spacing * 4 / np.pi] * 2])                                      # a line across a square grid meets 4 / pi cells per side
    order = np.argsort(way, kind="stable")                                                      # where two turns lie near the edge: the outer one
    k = np.sort(order[np.unique(np.floor(end[order] / side), axis=0, return_index=True)[1]])
    return dict(ray_origin_zyx=(end[k] - samples * step[k]).astype(np.float32), ray_step_zyx=step[k].astype(np.float32),
                seed_winding=winding[k].astype(np.int16), official_ray=-1 - np.arange(len(k), dtype=np.int64))
