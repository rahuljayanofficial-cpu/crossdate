"""A recount as the source of the surface: a table that says where every turn lies in the fit it was counted in.

    place[n, angle, height]     turn first + n lies at this winding (not rounded) of the fit
    seen[n, angle, height]      how many counted sheet crossings carry that number there
    first, z0, dz               angle node j lies at (j + 0.5) / angles of a turn, height node k at z0 + k dz

The end of turn n is the beginning of turn n + 1. Where no crossing carries a turn's number nearby, nobody has seen its sheet: the
paper has ended there, or the scan doesn't show it. Such places become holes.

crossdate.export.lay makes such a table from numbered crossings. It lays them in the map of the fit without its peaks and notes that in the
file (map = "calm"); such a table goes with this map only. It also says itself where a turn goes over from one sheet to another:

    torn[n, angle, height]      it does so between these nodes and the next ones

It may say how sure the numbers of the crossings around a node are:

    sure[n, angle, height]      1 to 100, 0 where nothing is known
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import label, uniform_filter1d

from .sources import _turn_about, read_axis

NEAR, FAR = 0.10, 0.25                    # sheet distances: this near to its recounted sheet a point stays, this far away it goes onto it
REACH, LEAST = 48.0, 3                    # a turn is seen where so many crossings lie within so many voxels to each side
HOP = 0.75                                # sheet distances between two neighbouring nodes: a turn that moves farther has gone over to another sheet
ON, SMALL, JUMP, UNSEEN, BEYOND = 1, 2, 3, 4, 5      # what a point of a winding is, see Turns.carry; 0: no point
BESIDE = 11.0                             # voxels, a little more than half the distance of two points in the mesh: no point lies this near to
                                          # the middle of a tear, so that never two neighbours lie on either side of it
AROUND = 2                                # the places seen so many nodes to each side say where a turn lies that has no crossing itself
OTHER = 0.5                               # or one that lies this far beside them, on another sheet
ISLAND = 270                              # pieces of fewer cells than this (0.1 cm2) are left out
SEAM = 0.15                               # this near to the seam (in turns) a point may belong to the neighbour's count
PEAK, ROUND, ROUGH = 3.0, 16.0, 2.0       # voxels: a peak of the fit's map is so high above what the map does so far around it; only points
                                          # that stand out so far from their neighbours in the grid are asked about it


class Turns:
    def __init__(self, fit, place, seen, first: int, z0: float, dz: float, reach: float = REACH, least: float = LEAST, around: int = AROUND, end=None, torn=None, sure=None):
        """`end`: how far out there is papyrus, see paper_end"""
        self.end, self.peaks = end, 0                                           # peaks: points that `carry` has put beside one
        self.fit, self.first, self.z0, self.dz = fit, int(first), float(z0), float(dz)
        n, angles, _ = place.shape
        self.last = self.first + n - 1
        self.shift = np.asarray(place, np.float32) - np.arange(self.first, self.last + 1, dtype=np.float32)[:, None, None]
        self.low, self.high = self.z0 - self.dz / 2, self.z0 + self.dz * (place.shape[2] - 0.5)
        if around:
            self.shift = _steady(self.shift, np.nan_to_num(np.asarray(seen, np.float32)) > 0, around)
        self.seen = np.zeros(place.shape, bool)
        up = int(round(reach / self.dz))
        many = np.nan_to_num(np.asarray(seen, np.float32))
        self.sure = None if sure is None else np.array(sure, np.uint8)
        for i in range(n):
            side = max(1, int(round(reach / (2 * np.pi * (self.first + i + 0.5) * fit.dr / angles))))

            def around_nodes(values):
                """The mean over the nodes within reach"""
                before, after = values[max(i - 1, 0), -side:], values[min(i + 1, n - 1), :side]          # over the seam the neighbour goes on
                v = np.concatenate([before, values[i], after]).astype(np.float32)
                return uniform_filter1d(uniform_filter1d(v, 2 * side + 1, axis=0, mode="constant"), 2 * up + 1, axis=1, mode="constant")[side:-side]
            self.seen[i] = around_nodes(many) * (2 * side + 1) * (2 * up + 1) >= least - 0.01
            if sure is not None:                                                # a node without crossings of its own is as sure as those around it
                known = around_nodes(sure > 0)
                near = np.rint(around_nodes(sure) / np.maximum(known, 1e-9))
                self.sure[i] = np.where(sure[i] > 0, sure[i], np.where(known * (2 * side + 1) * (2 * up + 1) > 0.5, np.clip(near, 1, 100), 0))
        self.seen &= np.isfinite(self.shift)
        self.torn = self._tears(angles) if torn is None else np.asarray(torn, bool)

    @classmethod
    def load(cls, path, fit, **keys):
        with np.load(path) as f:
            if laid_calm(f):
                if not getattr(fit, "without_peaks", False):
                    raise ValueError(f"{path} was laid in the fit's map without its peaks: it needs crossdate.fit.calm.calm(fit)")
                keys = {"around": 0} | keys                                     # crossdate.export.lay has weighed the crossings around every node already
            if "torn" in f.files:
                keys = {"torn": f["torn"]} | keys
            if "sure" in f.files:
                keys = {"sure": f["sure"]} | keys
            return cls(fit, f["place"], f["seen"], f["first"], f["z0"], f["dz"], **keys)

    def _tears(self, angles):
        """Cells of the table (between nodes j, j + 1 and k, k + 1) in which a turn goes over from one sheet to another"""
        s = np.nan_to_num(self.shift)
        n = len(s)
        torn = np.zeros((n, angles, max(s.shape[2] - 1, 1)), bool)
        for i in range(n):
            after = np.concatenate([s[i, 1:], s[i + 1, :1] if i + 1 < n else s[i, -1:]])
            along = np.abs(after - s[i]) > HOP                                      # between j and j + 1, at every height
            up = np.abs(np.diff(s[i], axis=1)) > HOP                                # between k and k + 1, at every angle
            torn[i] = along[:, :-1] | along[:, 1:] | up | np.concatenate([up[1:], up[-1:]]) if s.shape[2] > 1 else along
        return torn

    def _nodes(self, turn, height):
        nk = self.shift.shape[2]
        y = np.asarray(turn, float) * self.shift.shape[1] - 0.5
        c = np.clip((np.asarray(height, float) - self.z0) / self.dz, 0, nk - 1)
        return y, c

    def _index(self, winding, j):
        """Turn and angle node, also over the seam; the first and the last turn go on as they begin and end"""
        n, angles = self.shift.shape[:2]
        i, j = np.asarray(winding, int) - self.first + (j >= angles) - (j < 0), j % angles
        return np.clip(i, 0, n - 1), np.where(i < 0, 0, np.where(i > n - 1, angles - 1, j))

    def at(self, winding, turn, height):
        """The fit's winding (not rounded) at which these turns lie"""
        y, c = self._nodes(turn, height)
        j, k = np.floor(y).astype(int), np.minimum(c.astype(int), max(self.shift.shape[2] - 2, 0))
        k1 = np.minimum(k + 1, self.shift.shape[2] - 1)
        fj, fk = y - j, c - k
        out = np.zeros(len(y))
        for step, part in ((0, 1 - fj), (1, fj)):
            i, jj = self._index(winding, j + step)
            out += part * ((1 - fk) * self.shift[i, jj, k] + fk * self.shift[i, jj, k1])
        return out + winding

    def what(self, winding, turn, height):
        """ON where the sheet of these turns was seen, UNSEEN where no crossing nearby carries their number, JUMP where the turn goes over
        from one sheet to another"""
        y, c = self._nodes(turn, height)
        i, j = self._index(winding, np.rint(y).astype(int))
        there = (np.asarray(winding) >= self.first - (np.asarray(turn) > 1 - SEAM)) & (np.asarray(winding) <= self.last + (np.asarray(turn) < SEAM))
        torn = np.zeros(len(y), bool)
        width = 2 * np.pi * np.maximum(np.asarray(winding) + turn, 1) * self.fit.dr / self.shift.shape[1]
        side, up = np.maximum(BESIDE / width - 0.5, 0), max(BESIDE / self.dz - 0.5, 0)                   # so much wider than its cell is a tear
        for u in (-side, 0, side):
            i0, j0 = self._index(winding, np.floor(y + u).astype(int))
            for v in (-up, 0, up):
                torn |= self.torn[i0, j0, np.clip(np.floor(c + v).astype(int), 0, self.torn.shape[2] - 1)]
        return np.where(~(self.seen[i, j, np.rint(c).astype(int)] & there), UNSEEN, np.where(torn, JUMP, ON)).astype(np.uint8)

    def how_sure(self, winding, turn, height):
        """How sure the numbers of these turns are here, 1 to 100, and 0 where nothing is known: between the four nodes around, without those that
        don't know it"""
        y, c = self._nodes(turn, height)
        j, k = np.floor(y).astype(int), c.astype(int)
        total, weight = np.zeros(len(y)), np.zeros(len(y))
        for step in (0, 1):
            i, jj = self._index(winding, j + step)
            for more in (0, 1):
                value = self.sure[i, jj, np.minimum(k + more, self.sure.shape[2] - 1)]
                part = np.abs(1 - step - (y - j)) * np.abs(1 - more - (c - k)) * (value > 0)
                total += part * value
                weight += part
        return np.rint(total / np.maximum(weight, 1e-9)).astype(np.uint8)

    def carry(self, grid: np.ndarray, winding: int, own: int | None = None, part: int = 100_000, sure: np.ndarray | None = None):
        """A winding's grid [3, rows, columns] of the mesh that the fit made -> the same grid on the recounted sheets, and what every point
        is: ON its sheet, UNSEEN, at a JUMP, or BEYOND the end of the papyrus. A point keeps its turn, its angle, its height and its
        place in the grid. If it lies within NEAR of its recounted sheet, the mesh was right there and the point stays the same bit for
        bit. Points that are not ON a sheet stay too, those above and below the table become NaN. `own`: the winding whose grid this is,
        if the mesh has no winding with this number. `sure`: an array [rows, columns] that gets how sure the number is at every point."""
        own = winding if own is None else own
        out, state, low, high = np.full_like(grid, np.nan), np.zeros(grid.shape[1:], np.uint8), self.low, self.high
        way = np.full(grid.shape, np.nan, np.float32)                           # place, turn and height in the fit of the points that move
        places = np.flatnonzero(np.isfinite(grid).all(0) & (grid[0] >= low - 200) & (grid[0] <= high + 200))
        for s in range(0, len(places), part):
            at = np.unravel_index(places[s:s + part], state.shape)
            old = grid[(slice(None), *at)].T
            spiral = self.fit.to_spiral(old.astype(np.float64))
            inside = (spiral[:, 0] >= low) & (spiral[:, 0] <= high)
            at, old, spiral = tuple(a[inside] for a in at), old[inside], spiral[inside]
            number, turn = self.fit.number(spiral)
            w = np.full(len(number), winding)
            w[(turn < SEAM) & (number > own + 0.5)] += 1                        # just over the seam: the next turn's count
            w[(turn > 1 - SEAM) & (number < own - 0.5)] -= 1
            place = self.at(w, turn, spiral[:, 0])
            keep = np.clip((FAR - np.abs(number - place)) / (FAR - NEAR), 0, 1)
            what = self.what(w, turn, spiral[:, 0])
            what[~np.isfinite(place)] = UNSEEN
            go, goal = (what == ON) & (keep < 1), place + (number - place) * keep
            new = old.copy()
            if go.any():
                new[go] = self.fit.surface(goal[go], turn[go], spiral[go, 0])
                way[(slice(None), *(a[go] for a in at))] = goal[go], turn[go], spiral[go, 0]
            if self.end is not None:
                what[self.end(new, goal)] = BEYOND
            out[(slice(None), *at)] = new.T
            state[at] = what
            if sure is not None:
                sure[at] = self.how_sure(w, turn, spiral[:, 0])
        if not getattr(self.fit, "without_peaks", False):
            self._beside_peaks(out, state, way)
        return out, state

    def _beside_peaks(self, grid, state, way):
        """The fit was pulled to people's marks, and its map has peaks there: a few voxels wide, up to more than a sheet distance high, and the
        published mesh hardly shows them. A turn that is moved through one gets a spike of a single point. Where the map itself, at one and
        the same place of the turn, stands out from the middle of all four pairs of points around it to the same side, the point goes onto
        that middle. What the table says of the sheet is not touched: it may have dents of its own."""
        rough = np.linalg.norm(grid - _middle(np.where(state == ON, grid, np.nan)), axis=0)
        at = np.nonzero((state == ON) & np.isfinite(way[0]) & ~(rough <= ROUGH))
        if not len(at[0]):
            return
        points, way = grid[(slice(None), *at)].T.astype(np.float64), way[(slice(None), *at)].astype(np.float64)

        def pair(ask, along, up):
            """The points of the same turn on both sides"""
            place, turn, height = way[:, ask]
            step = along / (2 * np.pi * (place + turn) * self.fit.dr)
            return [self.fit.surface(place + np.floor(turn + s * step), (turn + s * step) % 1, height + s * up) for s in (1, -1)]

        def stands_out():
            """Which points lie so high above the middle of every pair so far, all to the same side"""
            return (np.min(np.abs(high), 0) > PEAK) & (np.abs(np.sum(np.sign(high), 0)) == len(high))

        left = np.arange(len(points))
        (a, b), (c, d) = pair(left, ROUND, 0), pair(left, 0, ROUND)
        normal = np.cross(a - b, c - d)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        high = [((points - (p + q) / 2) * normal).sum(1) for p, q in ((a, b), (c, d))]
        for slant in (1, -1):
            peak = stands_out()
            left, normal, high = left[peak], normal[peak], [h[peak] for h in high]
            a, b = pair(left, ROUND / 2 ** 0.5, slant * ROUND / 2 ** 0.5)
            high.append(((points[left] - (a + b) / 2) * normal).sum(1))
        peak = stands_out()
        left = left[peak]
        grid[(slice(None), *(k[left] for k in at))] = (points[left] - np.median(high, 0)[peak, None] * normal[peak]).T
        self.peaks += len(left)


def laid_calm(table) -> bool:
    """Does this open .npz hold a table that was laid in the fit's map without its peaks?"""
    return "map" in table.files and str(table["map"]) == "calm"


def paper_end(path, axis, error: float | None = None):
    """How far out there is papyrus: a function (points [n, 3] of the scan, their places in the fit) -> which of them lie outside of it.

    An .npz holds the radius of the last sheet, as measured on rays from the axis: z, angle (turns), radius and radius_error [z, angle] in
    voxels. A point is outside if it lies farther from the axis than radius + radius_error at the nearest height and angle. `error`: so many
    voxels everywhere instead of radius_error.
    A .csv names the place of the last sheet, a winding of the fit: angle_from (turns), place, and z_from if it changes with the height. A
    point is outside if its place is more than half a sheet distance farther out. Where a number is missing, there is no end."""
    if Path(path).suffix == ".npz":
        with np.load(path) as f:
            z, angles, limit = f["z"].astype(float), len(f["angle"]), f["radius"].astype(float) + (f["radius_error"] if error is None else error)
        limit = np.where(np.isfinite(limit), limit, np.inf)
        heights, centre = read_axis(axis)

        def outside(points, place):
            cy, cx = (np.interp(points[:, 0], heights, centre[:, k]) for k in (0, 1))
            y, x = points[:, 1] - cy, points[:, 2] - cx
            k = np.searchsorted((z[1:] + z[:-1]) / 2, points[:, 0])
            return np.hypot(y, x) > limit[k, np.rint(np.arctan2(y, x) / (2 * np.pi) * angles).astype(int) % angles]
        return outside
    if error is not None:
        raise ValueError(f"{path} names places of the fit, not voxels: `error` is for an .npz with the radius of the last sheet")
    with open(path, newline="", encoding="utf-8") as f:
        rows = [(float(r.get("z_from") or 0), float(r["angle_from"]), float(r["place"] or np.inf)) for r in csv.DictReader(f)]
    low, begin = (np.unique([r[k] for r in rows]) for k in range(2))
    last, turn = np.full((len(low), len(begin)), np.inf), _turn_about(axis)
    for z, a, p in rows:
        last[np.searchsorted(low, z), np.searchsorted(begin, a)] = p

    def outside(points, place):
        k = np.maximum(np.searchsorted(low, points[:, 0], side="right") - 1, 0)
        return place > last[k, np.searchsorted(begin, turn(points), side="right") - 1] + 0.5
    return outside


def _middle(grid: np.ndarray) -> np.ndarray:
    """For every point of a grid [3, rows, columns] the middle of its neighbours: the median of the pairs that lie opposite each other, NaN
    if fewer than two are there"""
    g = np.pad(grid, ((0, 0), (1, 1), (1, 1)), constant_values=np.nan)
    pairs = np.sort([(g[:, :-2, 1:-1] + g[:, 2:, 1:-1]) / 2, (g[:, 1:-1, :-2] + g[:, 1:-1, 2:]) / 2,
                     (g[:, :-2, :-2] + g[:, 2:, 2:]) / 2, (g[:, :-2, 2:] + g[:, 2:, :-2]) / 2], axis=0)             # NaN last
    many = np.isfinite(pairs).sum(0)
    low, high = (np.take_along_axis(pairs, k[None], 0)[0] for k in (np.maximum(many - 1, 0) // 2, np.minimum(many // 2, 3)))
    return np.where(many < 2, np.nan, (low + high) / 2)


def _steady(shift: np.ndarray, seen: np.ndarray, around: int) -> np.ndarray:
    """The table with its measured places as they are. Only nodes without a crossing, and single ones whose number puts them on another
    sheet than the nodes around them, go to the middle of the seen nodes around them, if there are three or more."""
    n, angles, heights = shift.shape
    size, out = 2 * around + 1, shift.copy()
    values = np.where(seen, shift, np.nan)
    for i in range(n):
        v = np.concatenate([values[max(i - 1, 0), -around:], values[i], values[min(i + 1, n - 1), :around]])      # over the seam
        v = np.pad(v, ((0, 0), (around, around)), constant_values=np.nan)
        v = np.sort(sliding_window_view(v, (size, size)).reshape(angles * heights, size * size), axis=1)          # NaN last
        many = np.isfinite(v).sum(1)
        row = np.arange(len(v))
        low, high = v[row, np.maximum(many - 1, 0) // 2], v[row, np.minimum(many // 2, size * size - 1)]
        middle = np.where(high - low > OTHER, low, (low + high) / 2)                # never halfway between two sheets
        own = shift[i].ravel()
        out[i] = np.where((many >= 3) & (~seen[i].ravel() | ~(np.abs(own - middle) <= OTHER)), middle, own).reshape(angles, heights)
    return out


def without_islands(there: np.ndarray, whole: np.ndarray, least: int = ISLAND) -> np.ndarray:
    """The points [rows, columns] that belong to a piece of at least so many cells, or to one that reaches an end of the winding and
    goes on in the next one; nothing if they are fewer cells than that all together. `whole`: all points of the winding, before anything
    was cut away."""
    cells = there[1:, 1:] & there[1:, :-1] & there[:-1, 1:] & there[:-1, :-1]
    names, n = label(cells)
    big = np.bincount(names.ravel(), minlength=n + 1) >= least
    column, width = np.arange(whole.shape[1]), whole.shape[1]
    first, last = whole.argmax(1)[:, None], width - 1 - whole[:, ::-1].argmax(1)[:, None]
    ends = whole & ((column < first + 3) | (column > last - 3))
    big[np.unique(names[ends[1:, 1:] | ends[1:, :-1] | ends[:-1, 1:] | ends[:-1, :-1]])] = True
    big[0] = False
    good, out = big[names], np.zeros_like(there)
    if good.sum() < least:                                                      # all of it together is no more than an island
        return out
    for down in (0, 1):
        for right in (0, 1):
            out[down:there.shape[0] - 1 + down, right:there.shape[1] - 1 + right] |= good
    return out
