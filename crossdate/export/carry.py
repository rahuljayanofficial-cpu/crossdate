"""Carry a mesh over from the fit it was made with to a corrected fit.

The published generation 19 is a mesh with evenly spaced points that lies a few micrometres beside its own fit, because it follows the
verified patches. Here every point keeps its winding, its turn, its height and its place in the grid; it only moves where the
corrected fit has moved that spot. Where it has not, the point stays the same bit for bit.
"""
from __future__ import annotations

import numpy as np

STILL = 1e-3                              # voxels: less than this is rounding, the point stays
SEAM = 0.15                               # this near to the seam (in turns) a point may belong to the neighbour's count


def carry(grid: np.ndarray, winding: int, old, new, heights=None, own: int | None = None) -> np.ndarray:
    """`grid` [3, rows, columns] of one winding on the fit `old` -> the same grid on the fit `new` (both like fit.model.SpiralMap).

    A point's own small distance to the old fit is kept where the fits agree and fades out until they are a quarter of a turn's
    distance apart; beyond that the point lies on the new fit. `heights` (low, high): points outside get no place (NaN), and merge()
    then keeps the old ones without joining two sheets. `own`: the winding whose grid this is, if the old fit's mesh has no winding
    with this number.
    """
    own = winding if own is None else own
    there = np.isfinite(grid).all(0)
    if heights is not None:
        there &= (grid[0] >= heights[0]) & (grid[0] < heights[1])
    out = np.full_like(grid, np.nan)
    if not there.any():
        return out
    points = grid[:, there].T.astype(np.float64)
    spiral = old.to_spiral(points)
    number, turn = old.number(spiral)
    w = np.full(len(number), float(own))
    w[(turn < SEAM) & (number > own + 0.5)] += 1                                # just over the seam: the next winding's count
    w[(turn > 1 - SEAM) & (number < own - 0.5)] -= 1
    z, up = spiral[:, 0], winding - own
    target = new.to_scan(new.on(w + up, turn, z))
    moved = np.linalg.norm(target - old.to_scan(old.on(w, turn, z)), axis=1)
    keep = np.clip(1 - moved / (new.dr / 4), 0, 1)
    still = moved < STILL
    between = ~still & (keep > 0)
    if between.any():
        target[between] = new.to_scan(new.on((w + up + (number - w) * keep)[between], turn[between], z[between]))
    target = target.astype(np.float32)
    target[still] = grid[:, there].T[still]
    out[:, there] = target.T
    return out
