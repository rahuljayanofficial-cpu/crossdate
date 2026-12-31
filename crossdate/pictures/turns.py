"""A corrected unrolling that comes as a table: where its turns lie between the turns of the published one (form: crossdate.judge.turns).

Its surface around a place is laid between the published turns, never through the fit, because the fit itself bends towards the points it was
given, by up to a good half of the way to the next turn. The fit is only asked for its angle at the published points, in which the table is
written, for its height if the table is written in that, and for the number of a published turn as a whole; angle and height are smoothed, so
that single bends don't come through.
"""
from __future__ import annotations

import numpy as np

from .shape import _between, by_height


def is_table(path) -> bool:
    """A table of turns, and not an unrolling with points?"""
    if not str(path).endswith(".npz"):
        return False
    with np.load(path) as f:
        return "place" in f.files or "shift" in f.files


class CorrectedTurns:
    """The turns of a table. fit: crossdate.fit.model.SpiralMap of the published unrolling. step (turns) and rise (voxels): the grid on which
    the corrected turns are laid; much finer than the published points, so that no bend of the published turns is cut short.
    heights: "fit" or "scan", whose heights the table is written in, if the file doesn't say it."""

    def __init__(self, path, fit, step: float = 0.0003, rise: float = 5.0, heights: str | None = None):
        from ..judge.turns import Table
        self.table, self.fit, self.step, self.rise = Table.load(path), fit, step, rise
        with np.load(path) as f:
            self.seen = f["seen"] > 0 if "seen" in f.files else None
        if heights:
            self.table.heights = heights

    def _read(self, grid, middle: float):
        """For a part of one published winding: the angle of its points from the place, in turns, and how much higher they stand in the fit than
        in the scan, both smooth over rows and columns; and the number that the turn has at the place, one for every column."""
        good = np.isfinite(grid).all(0)
        points = grid[:, good].T.astype(float)
        spiral = self.fit.to_spiral(points)
        w, a = self.fit.number(spiral)
        side, lift, number = np.full((3, *good.shape), np.nan)
        side[good], lift[good] = (a - middle + 0.5) % 1 - 0.5, spiral[:, 0] - points[:, 0]
        number[good] = w + a - middle - side[good]
        number = np.round([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan for v in number.T])
        r, c = (np.linspace(-1, 1, n) for n in good.shape)
        r, c = np.meshgrid(r, c, indexing="ij")
        terms = np.stack([r ** 0, r, c, r * r, r * c, c * c], -1)
        out = []
        for value, least in ((side, 1e-5), (lift, 0.05)):
            smooth = np.full(good.shape, np.nan)
            for n in np.unique(number[np.isfinite(number)]):
                here = good & (number == n)[None]
                use = here & np.isfinite(value)
                if use.sum() < 20:
                    smooth[here] = value[here]
                    continue
                for _ in range(4):
                    fit = np.linalg.lstsq(terms[use], value[use], rcond=None)[0]
                    off = np.abs(terms @ fit - value)
                    use = here & (off <= max(4 * np.median(off[use]), least))
                smooth[here] = (terms @ fit)[here]
            out.append(smooth)
        return *out, number

    def _seen(self, n, angle, z):
        if self.seen is None:
            return np.ones(len(angle), bool)
        t, angles, heights = self.seen.shape
        j = np.clip((angle * angles).astype(int), 0, angles - 1)
        k = np.clip(np.rint((z - self.table.z0) / self.table.dz).astype(int), 0, heights - 1)
        i = n - self.table.first
        return np.where((i >= 0) & (i < t), self.seen[np.clip(i, 0, t - 1), j, k], True)

    def around(self, centre, published: dict[int, np.ndarray], reach: float = 330.0, reach_z: float = 130.0) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """The corrected turns near a place, from the published windings near it (parts of their grids, [3, rows, columns]), up to `reach` voxels to the sides and `reach_z` up and down.

        Returns number -> (grid of points [3, heights, angles], bool grid: does a counted sheet stand behind it?).
        Numbers are those that the turns have at the place."""
        middle = float(self.fit.number(self.fit.to_spiral(np.asarray(centre, float)[None]))[1][0])
        heights = np.arange(centre[0] - reach_z, centre[0] + reach_z + 1, self.rise)
        found: dict[int, list] = {}
        for grid in published.values():
            with np.errstate(invalid="ignore"):
                good = np.hypot(grid[1] - centre[1], grid[2] - centre[2]) < reach + 40
            if good.sum() < 4:
                continue
            side, lift, number = self._read(np.where(good, grid, np.nan), middle)
            cut = by_height(np.where(good, np.concatenate([grid, side[None], lift[None]]), np.nan), heights)
            for k in np.unique(number[np.isfinite(number)]):
                found.setdefault(int(k), []).append(cut[:, :, number == k])
        if not found:
            return {}
        widest = max([float(np.nanmax(np.abs(c[2]))) for cuts in found.values() for c in cuts if np.isfinite(c[2]).any()] or [0.0])
        side = np.arange(0, min(widest, 0.2) + self.step, self.step)
        side = np.concatenate([-side[:0:-1], side])
        numbers = np.arange(min(found), max(found) + 1)
        turns = np.full((len(numbers), 3, len(heights), len(side)), np.nan)      # y, x and lift of the published turns at the fit's angles
        for k, cuts in found.items():
            q = np.concatenate(cuts, 2)
            for i in range(len(heights)):
                there = np.isfinite(q[2, i])
                if there.sum() > 2:
                    by = np.argsort(q[2, i, there])
                    along = np.maximum.accumulate(q[2, i, there][by])
                    steps = np.diff(along)
                    widest = 4 * float(np.median(steps[steps > 1e-7])) if (steps > 1e-7).any() else 0.0
                    turns[k - numbers[0], :, i] = _between(along, q[[0, 1, 3], i][:, there][:, by], side, widest)
        out = {}
        z = np.repeat(heights, len(side))
        flat = turns.transpose(0, 2, 3, 1).reshape(len(numbers), -1, 3)
        in_fit = self.table.heights == "fit"
        usual = float(np.nanmedian(turns[:, 2])) if in_fit and np.isfinite(turns[:, 2]).any() else 0.0
        far = np.tile(side, len(heights))
        for m in range(numbers[0] - 1, numbers[-1] + 25):
            t = m + middle + far
            n = np.floor(t).astype(int)
            i = n - self.table.first
            who, up = np.arange(len(n)), usual                          # `up`: from the scan's height to the one that the table is written in
            for _ in range(2 if in_fit else 1):
                rows = self.table.at(t - n, z + up)                     # places of all turns of the table [turns, points]
                place = np.where(i < 0, n, rows[np.clip(i, 0, len(rows) - 1), who]).astype(float)
                place[i >= len(rows)] = np.nan
                at = place + (t - n) - middle - far - numbers[0]
                at = np.where(np.abs(at - np.rint(at)) < 1e-4, np.rint(at), at)          # on a published turn, also on the outermost ones
                low = np.floor(np.nan_to_num(at, nan=-9)).astype(int)
                part = (at - low)[:, None]
                ok = (low >= 0) & (low + (part[:, 0] > 0) < len(numbers))
                a, b = flat[np.clip(low, 0, len(numbers) - 1), who], flat[np.clip(low + 1, 0, len(numbers) - 1), who]
                yx = np.where(part == 0, a, a * (1 - part) + b * part)
                yx[~ok] = np.nan
                if in_fit:
                    up = np.where(np.isfinite(yx[:, 2]), yx[:, 2], usual)
            yx = yx[:, :2]
            if np.isfinite(yx).any():
                g = np.concatenate([np.where(np.isfinite(yx[:, :1]), z[:, None], np.nan), yx], 1)
                out[int(m)] = g.T.reshape(3, len(heights), len(side)).astype(np.float32), self._seen(n, t - n, z + up).reshape(len(heights), len(side))
        return out
