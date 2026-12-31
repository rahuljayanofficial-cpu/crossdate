"""A corrected unrolling written as a table: where its turns lie between the turns of the unrolling it was made from.

The .npz holds `place` [turns, angles, heights], `first`, `z0` and `dz`. place[n, j, k] is where turn number first + n lies, in the numbers of the
unrolling it was made from (64.3 is three tenths of the way from that one's turn 64 to its turn 65), at (j + 0.5) / angles of a turn in the
fit's own spiral and at height z0 + k * dz of the fit's own spiral, as crossdate.export reads it; an entry `heights` = "scan" says that the heights
are the scan's. NaN = no such turn there. Turns inside `first` stay as they were. Instead of `place` the file may hold `shift` = place - number,
as crossdate.fit.parent writes it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


class Table:
    def __init__(self, place, first: int, z0: float, dz: float, heights: str = "fit"):
        if heights not in ("scan", "fit"):
            raise ValueError(f"heights are those of the scan or of the fit, not {heights!r}")
        place, self.heights = np.asarray(place, np.float32), heights
        self.first, self.z0, self.dz = int(first), float(z0), float(dz)
        # One more angle on either side: turn n at angle 0 goes on as turn n - 1 at angle 1, where all numbers are lower by one.
        t, angles, heights = place.shape
        self.place = np.empty((t, angles + 2, heights), np.float32)
        self.place[:, 1:-1] = place
        self.place[0, 0], self.place[1:, 0] = place[0, 0], place[:-1, -1] + 1
        self.place[-1, -1], self.place[:-1, -1] = place[-1, -1], place[1:, 0] - 1

    @classmethod
    def load(cls, path, heights: str | None = None) -> "Table":
        """`heights` overrides what the file says or does not say."""
        with np.load(path, allow_pickle=False) as f:
            if "map" in f.files and str(f["map"]) == "calm":
                raise ValueError(f"{path} was laid in the fit's map without its peaks, so its places are no numbers of the unrolling itself. "
                                 "crossdate.export writes windings from it, and those can be judged and drawn")
            first = int(f["first"])
            place = f["place"] if "place" in f.files else f["shift"] + np.arange(first, first + len(f["shift"]), dtype=np.float32)[:, None, None]
            heights = heights or (str(f["heights"]) if "heights" in f.files else "fit")
            return cls(place, first, float(f["z0"]), float(f["dz"]), heights)

    def covers(self, z):
        h = (np.asarray(z, float) - self.z0) / self.dz
        return (h >= -0.5) & (h <= self.place.shape[2] - 0.5)

    def at(self, angle, z):
        """Places of all turns [turns, points] at the fit's angle (0 to 1 turn) and height z."""
        _, angles, heights = self.place.shape
        u = np.asarray(angle, float) % 1 * (angles - 2) + 0.5
        h = np.clip((np.asarray(z, float) - self.z0) / self.dz, 0, heights - 1)
        j, k = np.floor(u).astype(int), np.minimum(np.floor(h).astype(int), max(heights - 2, 0))
        f, g, p, k1 = u - j, h - k, self.place, np.minimum(k + 1, heights - 1)
        low = p[:, j, k] * (1 - f) + p[:, j + 1, k] * f
        return low if heights == 1 else low * (1 - g) + (p[:, j, k1] * (1 - f) + p[:, j + 1, k1] * f) * g

    def renumber(self, rows, angle, in_fit, z, part: int = 4_000):
        """Rows (point, turn, signed distance, number with angle) of the unrolling it was made from, one per point and turn -> the same for the
        corrected turns. Between two of the old turns the distance is taken in proportion. `angle`: the points' followed angles about the axis;
        `in_fit`: their angle and height in the fit's spiral; `z`: their height in the scan."""
        out, (fit_angle, fit_z) = [np.zeros((0, 4))], np.asarray(in_fit, float).T
        z = fit_z if self.heights == "fit" else z
        whole = np.round(np.asarray(angle) - fit_angle)                      # a turn's number in the fit = number seen from the point + this
        for a in range(0, len(whole), part):
            r = rows[(rows[:, 0] >= a) & (rows[:, 0] < a + part)]
            if not len(r):
                continue
            q, k = r[:, 0].astype(int) - a, r[:, 1].astype(int)
            b = slice(a, a + part)
            n = len(whole[b])
            lowest = np.full(n, 10 ** 6)
            np.minimum.at(lowest, q, k)
            size = int((k - lowest[q]).max()) + 2
            distance, rest = np.full((n, size), np.nan), np.full((n, size), np.nan)
            distance[q, k - lowest[q]], rest[q, k - lowest[q]] = r[:, 2], r[:, 3] - k
            x = self.at(fit_angle[b], z[b]) - whole[b] - lowest              # [turns, points], in steps from the lowest turn seen
            t, i = np.nonzero((x >= -1e-6) & (x <= size - 1))
            x = x[t, i]
            j = np.clip(np.floor(x + 1e-6).astype(int), 0, size - 2)
            f = np.where(np.abs(x - j) < 1e-5, 0.0, x - j)

            def between(v):
                return np.where(f == 0, v[i, j], v[i, j] * (1 - f) + v[i, j + 1] * f)
            number = self.first + t - whole[b][i]
            new = np.stack([i + a, number, between(distance), number + between(rest)], 1)
            out += [new[np.isfinite(new).all(1)], r[k + whole[b][q] < self.first]]
        return np.concatenate(out)


def renumber(tables, rows, angle, in_fit, z):
    """The same with several tables, each for its own heights. A point that no table covers gets no turn at all."""
    out, free = [np.zeros((0, 4))], np.ones(len(angle), bool)
    for t in tables:
        mine = free & t.covers(in_fit[:, 1] if t.heights == "fit" else z)
        free &= ~mine
        i = np.flatnonzero(mine)
        r = rows[mine[rows[:, 0].astype(int)]].copy()
        r[:, 0] = np.searchsorted(i, r[:, 0])
        r = t.renumber(r, np.asarray(angle)[i], in_fit[i], np.asarray(z)[i])
        r[:, 0] = i[r[:, 0].astype(int)]
        out.append(r)
    return np.concatenate(out)


def in_fit(points, angle, fit=None, umbilicus=None):
    """Angle (0 to 1 turn) and height of scan points in a fit's own spiral [n, 2], by the map of crossdate.fit.model; without a fit these are the
    angle about the axis and the height in the scan."""
    points = np.asarray(points, float).reshape(-1, 3)
    if fit is None:
        return np.stack([np.asarray(angle, float) % 1, points[:, 0]], 1)
    if isinstance(fit, (str, Path)):
        from ..fit.model import SpiralMap
        fit = SpiralMap.load(fit, umbilicus)
    s = fit.to_spiral(points)
    return np.stack([fit.number(s)[1], s[:, 0]], 1)


class Kept:
    """What an unrolling has at the points of a judgement: its turns there, and the points' angle and height in the fit. Kept in a file, so that the next table of
    corrected turns is judged without the unrolling, without the fit and in seconds."""

    def __init__(self, path=None):
        self.path, self.data, self.changed = Path(path) if path else None, {}, False
        if self.path and self.path.exists():
            with np.load(self.path, allow_pickle=False) as f:
                self.data = {k: f[k] for k in f.files}

    @staticmethod
    def _items(points, angle):
        """Every point with its followed angle as one item of 16 bytes."""
        v = np.column_stack([np.asarray(points, np.float32).reshape(-1, 3), np.asarray(angle, np.float32)])
        return np.ascontiguousarray(v).view(np.dtype((np.void, 16))).ravel()

    def _where(self, question):
        """Name of the kept set that holds all points of the question, and their places in it (None = the whole set as it is); or None."""
        items = self._items(question["points"], question["angle"])
        name = hashlib.sha256(items.tobytes()).hexdigest()[:20]
        if name + "_in_fit" in self.data:
            return name, None
        for name in sorted(k.split("_")[0] for k in self.data if k.endswith("_in_fit")):
            at = {v: i for i, v in enumerate(self._items(self.data[name + "_zyx"], self.data[name + "_followed"]).tolist())}
            i = [at.get(v, -1) for v in items.tolist()]
            if i and min(i) >= 0:
                return name, np.array(i)
        return None

    def __contains__(self, question) -> bool:
        return self._where(question) is not None

    def put(self, question, rows, in_fit, checked) -> None:
        items = self._items(question["points"], question["angle"])
        k, self.changed = hashlib.sha256(items.tobytes()).hexdigest()[:20], True
        self.data |= {k + "_zyx": np.asarray(question["points"], np.float32).reshape(-1, 3), k + "_followed": np.asarray(question["angle"], np.float32),
                      k + "_point": rows[:, 0].astype(np.int32), k + "_turn": rows[:, 1].astype(np.int16), k + "_far": rows[:, 2].astype(np.float32),
                      k + "_rest": (rows[:, 3] - rows[:, 1]).astype(np.float32), k + "_in_fit": np.asarray(in_fit, np.float32),
                      "checked": np.array(json.dumps(checked))}

    def get(self, question):
        """Rows (point, turn, signed distance, number with angle), and the points' angle and height in the fit."""
        name, part = self._where(question)
        q, turn, far, rest, in_fit = (self.data[f"{name}_{n}"].astype(float) for n in ("point", "turn", "far", "rest", "in_fit"))
        rows = np.stack([q, turn, far, turn + rest], 1)                      # they stand in the order of the points
        if part is None:
            return rows, in_fit
        first, last = np.searchsorted(q, part, "left"), np.searchsorted(q, part, "right")
        count = last - first
        take = np.arange(count.sum()) + np.repeat(first - np.r_[0, np.cumsum(count)[:-1]], count)
        rows = rows[take]
        rows[:, 0] = np.repeat(np.arange(len(part)), count)
        return rows, in_fit[part]

    @property
    def checked(self) -> dict:
        return json.loads(str(self.data["checked"]))

    def save(self) -> None:
        if self.path and self.changed:
            np.savez_compressed(self.path, **self.data)
