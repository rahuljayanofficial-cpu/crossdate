"""The places where winding rays cross papyrus sheets, in the coordinates of the published fit.

A ray here is one run of sure steps along a published winding ray. It knows how many sheets lie between its crossings, but not on which turn it
begins. One entry per crossing, ray after ray, and along each ray in its order:

    ray         number of the ray
    level       the count along it; only differences mean something
    winding     where the crossing lies in the fit, not rounded: turn w of the fit lies where this is the whole number w
    turn        the angle, 0 to 1 of a turn. Turn 1 of winding w is turn 0 of winding w + 1
    z           the height in the fit, in voxels. The scan's differs by the fit's flow, some tens of voxels
    t           place along the ray, in voxels

one entry per ray: `published`, the number of the published ray that it is a part of, and `origin` and `step`, z, y, x in the scan: the ray
passes origin + t * step. And two figures of the fit: `dr`, voxels from turn to turn in its spiral, and `trusted`, the turn up to which its numbers
are taken as right.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from ..recount.rays import take

OF_CROSSINGS = dict(ray=np.int32, level=np.int16, winding=np.float32, turn=np.float32, z=np.float32, t=np.float32)
OF_RAYS = dict(published=np.int32, origin=np.float32, step=np.float32)
OF_THE_FIT = dict(dr=float, trusted=float)
BELOW_ONE = 1 - 1e-7                                           # the largest turn: 1 itself would be 0 of the next winding
TRUSTED = 57.0                                                 # generation 19 of PHercParis4: up to here every count of its turns agrees with it
FIRST = 46                                                     # crossings further in aren't needed
NONE = -9999                                                   # instead of a number: this crossing hangs on none whose number is trusted


@dataclass
class Crossings:
    ray: np.ndarray
    level: np.ndarray
    winding: np.ndarray
    turn: np.ndarray
    z: np.ndarray
    t: np.ndarray | None = None
    published: np.ndarray | None = None
    origin: np.ndarray | None = None
    step: np.ndarray | None = None
    dr: float | None = None
    trusted: float = TRUSTED

    def __post_init__(self):
        for name, kind in {**OF_CROSSINGS, **OF_RAYS}.items():
            v = getattr(self, name)
            if v is not None:
                setattr(self, name, np.asarray(np.clip(v, 0, BELOW_ONE) if name == "turn" else v, kind))

    def __len__(self) -> int:
        return len(self.ray)

    def take(self, rows) -> Crossings:
        """The crossings of these rows (numbers or a mask). The rays keep their numbers"""
        return replace(self, **{k: getattr(self, k)[rows] for k in OF_CROSSINGS if getattr(self, k) is not None})

    def place(self, rows=slice(None)) -> np.ndarray:
        """z, y, x in the scan"""
        ray = self.ray[rows]
        return self.origin[ray] + self.t[rows][:, None] * self.step[ray]

    @property
    def key(self) -> np.ndarray:
        """One whole number for each crossing, from ray and level"""
        return self.ray.astype(np.int64) * 1024 + self.level

    def save(self, path) -> None:
        np.savez(path, **{k: getattr(self, k) for k in (*OF_CROSSINGS, *OF_RAYS, *OF_THE_FIT) if getattr(self, k) is not None})

    @classmethod
    def load(cls, path) -> Crossings:
        with np.load(path) as f:
            return cls(**{k: f[k] for k in (*OF_CROSSINGS, *OF_RAYS) if k in f.files}, **{k: float(f[k]) for k in OF_THE_FIT if k in f.files})


class Steps(NamedTuple):
    """What the rays themselves say from crossing to crossing. One entry per crossing, but for `start`"""
    count: np.ndarray                                          # its number minus that of the crossing before it on its ray; 0 where there is none
    follows: np.ndarray                                        # is there a crossing before it on its ray?
    way: np.ndarray                                            # 1 if its ray runs outwards, -1 if inwards
    inside: np.ndarray                                         # winding of the next crossing further in on the ray, NaN if there is none
    outside: np.ndarray                                        #   and further out
    start: np.ndarray                                          # the first crossing of every ray, and the end


def steps(c: Crossings) -> Steps:
    w, a = c.winding.astype(np.float64), c.turn.astype(np.float64)
    follows = np.r_[False, c.ray[1:] == c.ray[:-1]]
    start = np.r_[np.flatnonzero(~follows), len(c)]
    da = np.r_[0, np.diff(a)]
    around = (da + .5) % 1 - .5                                # the angle from the crossing before, the short way round
    outwards = np.r_[0, np.diff(w + a)] * follows - around * follows           # windings of the fit passed since the crossing before
    levels = np.r_[0, np.diff(c.level.astype(np.int64))] * follows
    way = np.repeat(np.where(np.add.reduceat(levels * outwards, start[:-1]) < 0, -1, 1), np.diff(start))
    count = levels * way + np.round(around - da) * follows     # a turn's number rises by one where it passes angle 0
    before = np.where(follows, w - outwards, np.nan)
    after = np.where(np.r_[follows[1:], False], w + np.r_[outwards[1:], 0], np.nan)
    inside, outside = np.fmin(before, after), np.fmax(before, after)
    return Steps(count.astype(np.int32), follows, way.astype(np.int8), np.where(inside < w, inside, np.nan).astype(np.float32),
                 np.where(outside > w, outside, np.nan).astype(np.float32), start)


def left_out(c: Crossings):
    """Which crossings a test version does without, so that their rays can judge it (foreseen.py). Three masks: the rays that enter one of the holes, blocks
    of 10 degrees by 200 voxels, one block in eleven; what of these rays lies in a hole, where the numbers have to find their way round; and every tenth of the
    other published rays, where the rays beside it are still in. A ray is left out from end to end"""
    hole = (3 * np.floor(c.turn * 36).astype(np.int64) + np.floor((c.z - 14_900) / 200).astype(np.int64)) % 11 == 0
    start = np.flatnonzero(np.r_[True, c.ray[1:] != c.ray[:-1]])
    enters = np.logical_or.reduceat(hole, start)
    single = (c.published[c.ray[start]] % 10 == 0) & ~enters
    enters, single = (np.repeat(v, np.diff(np.r_[start, len(c)])) for v in (enters, single))
    return enters, hole, single


def touching(rays: dict, heights) -> dict:
    """The rays of a ray file that touch these heights, z in voxels of the scan"""
    off = rays["crossing_offsets"]
    a, b = (rays["ray_origin_zyx"][:, 0] + rays["crossing_t"][k] * rays["ray_step_zyx"][:, 0] for k in (off[:-1], off[1:] - 1))
    k = np.flatnonzero((np.maximum(a, b) >= heights[0]) & (np.minimum(a, b) < heights[1]))
    c, new = take(off, k), np.r_[0, np.cumsum(np.diff(off)[k])]
    return {name: new if name == "crossing_offsets" else v[c] if name.startswith("crossing_") else v[k] for name, v in rays.items()}


def in_the_fit(fit, rays: dict, first: float = FIRST, trusted: float = TRUSTED, part: int = 50_000) -> Crossings:
    """The crossings of a ray file (crossdate.recount.rays) in the coordinates of a fit (crossdate.fit.model.SpiralMap). Those inside winding
    `first` are left out."""
    off, a, found = np.asarray(rays["crossing_offsets"], np.int64), 0, {k: [] for k in OF_CROSSINGS}
    while a < len(off) - 1:
        b = max(int(np.searchsorted(off, off[a] + part, "right")) - 1, a + 1)
        c, ray = slice(off[a], off[b]), np.repeat(np.arange(a, b), np.diff(off[a:b + 1]))
        spiral = fit.to_spiral(rays["ray_origin_zyx"][ray].astype(float) + rays["crossing_t"][c, None] * rays["ray_step_zyx"][ray])
        winding, turn = fit.number(spiral)
        k = winding >= first
        for name, v in zip(OF_CROSSINGS, (ray, rays["crossing_level"][c], winding, turn, spiral[:, 0], rays["crossing_t"][c])):
            found[name].append(v[k])
        a = b
    return Crossings(**{k: np.concatenate(v) for k, v in found.items()}, published=rays["official_ray"], origin=rays["ray_origin_zyx"],
                     step=rays["ray_step_zyx"], dr=round(fit.dr, 2), trusted=trusted)
