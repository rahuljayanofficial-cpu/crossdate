"""The scroll's axis: its place at every height, and angles about it."""
from __future__ import annotations

import json

import numpy as np


class Axis:
    """Call it with heights z to get the axis' y and x there (voxels); between the given heights it runs straight."""

    def __init__(self, z, y, x):
        order = np.argsort(z)
        self.z, self.y, self.x = (np.asarray(v, float)[order] for v in (z, y, x))

    @classmethod
    def from_json(cls, path) -> "Axis":
        """The spiral dataset's umbilicus.json: {"control_points": [{"x": .., "y": .., "z": ..}, ...]}."""
        with open(path, encoding="utf-8") as f:
            return cls.from_points(json.load(f)["control_points"])

    @classmethod
    def from_points(cls, points) -> "Axis":
        return cls([q["z"] for q in points], [q["y"] for q in points], [q["x"] for q in points])

    @classmethod
    def from_winding(cls, grid, height: float = 100.0) -> "Axis":
        """The middle of one inner winding [3, rows, columns], every `height` voxels. Counts of turns only need an axis inside the innermost turn."""
        p = np.moveaxis(grid, 0, -1).reshape(-1, 3)
        p = p[np.isfinite(p).all(1)].astype(float)
        part = np.floor(p[:, 0] / height)
        mid = []
        for k in np.unique(part):
            q = p[part == k]
            mid.append((q[:, 0].mean(), 0.5 * (q[:, 1].min() + q[:, 1].max()), 0.5 * (q[:, 2].min() + q[:, 2].max())))
        return cls(*np.array(mid).T)

    def __call__(self, z):
        return np.interp(z, self.z, self.y), np.interp(z, self.z, self.x)

    def angle(self, points):
        """Angle in turns, from -0.5 to 0.5, of points [..., 3] given as z, y, x."""
        y, x = self(points[..., 0])
        return np.arctan2(points[..., 1] - y, points[..., 2] - x) / (2 * np.pi)

    def outward(self, points):
        """Unit vectors [..., 3] pointing away from the axis."""
        y, x = self(points[..., 0])
        v = np.stack([np.zeros_like(y), points[..., 1] - y, points[..., 2] - x], -1)
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def follow(angle, valid):
    """Angles [rows, columns] in turns without jumps: followed along each row, each row brought to the whole turn of the row before it. NaN where not valid."""
    columns = np.arange(angle.shape[1])
    last = np.maximum.accumulate(np.where(valid, columns, -1), axis=1)
    last = np.where(last < 0, np.argmax(valid, axis=1)[:, None], last)
    steps = np.diff(np.take_along_axis(angle, last, 1), axis=1)
    out = np.where(valid, angle, np.nan)
    out[:, 1:] -= np.cumsum(np.round(steps), axis=1)
    before = None
    for r in np.flatnonzero(valid.any(1)):
        if before is not None:
            d = out[r] - out[before]
            d = d[np.isfinite(d)]
            out[r] -= np.round(np.median(d) if len(d) else np.nanmedian(out[r]) - np.nanmedian(out[before]))
        before = r
    return out
