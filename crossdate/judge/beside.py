"""Places beside people's marks, on the same sheets.

The team's generation 19 was fitted with the marks and its surface bends to them, which favours it at the marks themselves. So unrollings are also
judged beside them. From every mark the sheet is followed up, down and to both sides, voxel by voxel and without any unrolling: once in the
published surface prediction m7, once in the scan alone, where the profile across the sheets is matched with the one a voxel before.

    python -m crossdate.judge.beside --lines relative_windings.json --umbilicus umbilicus.json --out places

writes places_both.npz (m7's places, kept where the scan alone agrees) and places_scan.npz (the scan's places, whether m7 agrees or not), 8 and 16
voxels beside the marks, for `python -m crossdate.judge --beside`. An unrolling that was itself laid on m7 should be judged with places_scan.npz
as well: m7 has no part in it.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from ..ink.volume import SETS, Volume
from .axis import Axis
from .marks import read_lines

SCAN = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr", 2)
DISTANCES = np.array([0, 8, 16])                                           # voxels of 9.6 um beside the mark
LENGTH = 35                                                                # voxels followed in m7
ACROSS = np.arange(-26, 26.5, 0.5)                                         # the profile across the sheets, voxels from the mark
ALIKE = 0.4                                                                # least correlation of two profiles that follow each other


def directions(points, axis: Axis):
    """Outward from the axis [n, 3]; and up, down and the two ways along the sheet [4, n, 3]."""
    out = axis.outward(points)
    up = np.tile([1.0, 0, 0], (len(points), 1))
    side = np.stack([0 * out[:, 0], -out[:, 2], out[:, 1]], 1)
    return out, np.stack([up, -up, side, -side])


def follow_sheets(inside):
    """inside [4, steps, across], true where the prediction sees a sheet -> how far the mark's sheet has moved outward [4, steps], NaN where lost."""
    out = np.full(inside.shape[:2], np.nan)
    for way, profiles in enumerate(inside):
        place, first, missed = None, 0.0, 0
        for step, v in enumerate(profiles):
            e = np.diff(np.r_[0, v.astype(np.int8), 0])
            middle = (ACROSS[np.flatnonzero(e == 1)] + ACROSS[np.flatnonzero(e == -1) - 1]) / 2
            near = np.abs(middle - (place or 0.0))
            if not len(middle) or near.min() > (4.0 if place is None else 2.0):
                missed += 1
                if place is None or missed > 4:
                    out[way] = np.nan
                    break
                continue
            place, missed = middle[near.argmin()], 0
            first = place if step == 0 else first
            out[way, step] = place - first
        seen = np.flatnonzero(np.isfinite(out[way]))
        steps = np.arange(len(profiles))
        out[way] = np.where(steps <= seen[-1] + 2, np.interp(steps, seen, out[way, seen]), np.nan) if len(seen) > 20 else np.nan
    return out


def follow_scan(grey):
    """grey [4, steps, across] -> how far the mark's sheet has moved outward and the likeness of each profile to the one before, both [4, steps]."""
    p = gaussian_filter1d(gaussian_filter1d(grey, 1.0, axis=2), 1.0, axis=1)
    core, shifts = ACROSS[np.abs(ACROSS) <= 10], np.arange(-2, 2.01, 0.25)

    def at(profile, where):
        u = np.clip((where - ACROSS[0]) / (ACROSS[1] - ACROSS[0]), 0, len(ACROSS) - 1)
        i = np.minimum(u.astype(int), len(ACROSS) - 2)
        ways = np.arange(4).reshape(4, *[1] * (where.ndim - 1))
        return profile[ways, i] * (1 - u + i) + profile[ways, i + 1] * (u - i)

    def level(v):
        v = v - v.mean(-1, keepdims=True)
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    moved, alike, r = np.zeros(p.shape[:2]), np.ones(p.shape[:2]), np.zeros(4)
    for step in range(1, p.shape[1]):
        before = level(at(p[:, step - 1], core + r[:, None]))
        now = level(at(p[:, step], core + r[:, None, None] + shifts[:, None]))
        score, w = np.einsum("wsc,wc->ws", now, before), np.arange(4)
        best = score.argmax(1)
        k = np.clip(best, 1, len(shifts) - 2)                              # the top of the parabola through the best shift and its neighbours
        a, b, c = score[w, k - 1], score[w, k], score[w, k + 1]
        top = np.where((k == best) & (a + c < 2 * b), 0.5 * (a - c) / np.minimum(a + c - 2 * b, -1e-9), 0.0) * (shifts[1] - shifts[0])
        r = r + shifts[best] + top
        moved[:, step], alike[:, step] = r, score[w, best]
    return moved, alike


def _marks(job):
    points, out, ways = job
    sheets, scan = Volume(*SETS["sheets-m7"], keep=6), Volume(*SCAN, keep=12)
    found = []
    for x, o, way in zip(points, out, ways):
        p = x + np.arange(LENGTH)[:, None, None] * way[:, None, None] + ACROSS[:, None] * o          # [4, steps, across, 3]
        low = np.floor(p.reshape(-1, 3).min(0)).astype(int) - 1
        size = np.ceil(p.reshape(-1, 3).max(0)).astype(int) + 2 - low
        i = np.round(p - low).astype(int)
        by_sheets = follow_sheets(sheets.read(low, size)[i[..., 0], i[..., 1], i[..., 2]] > 0)
        q = p[:, :DISTANCES[-1] + 1] - low
        grey = map_coordinates(scan.read(low, size).astype(np.float32), np.moveaxis(q, -1, 0).reshape(3, -1), order=1).reshape(q.shape[:3])
        by_scan, alike = follow_scan(grey)
        found.append((by_sheets[:, DISTANCES], by_scan[:, DISTANCES], alike[:, 1:DISTANCES[-1] + 1].min(1)))
    return [np.stack(v, 1) for v in zip(*found)]                                                  # [4, marks, distances] twice, [4, marks]


def spacing(marks, out):
    """Distance (voxels) between a mark's sheet and the nearer of its neighbours on the line, measured outward."""
    gap = np.full(len(marks.line), np.inf)
    i = np.flatnonzero(marks.line[1:] == marks.line[:-1])
    d = np.abs(np.einsum("ni,ni->n", marks.zyx[i + 1] - marks.zyx[i], out[i])) / np.maximum(marks.people[i + 1] - marks.people[i], 1)
    np.minimum.at(gap, i, d)
    np.minimum.at(gap, i + 1, d)
    return gap


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m crossdate.judge.beside", description="Places beside people's marks, on the same sheets.")
    p.add_argument("--lines", required=True, help="relative_windings.json of the spiral dataset")
    p.add_argument("--umbilicus", required=True, help="umbilicus.json of the spiral dataset")
    p.add_argument("--only", help="only these lines, such as 44,54")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", required=True, help="beginning of the two files' names")
    a = p.parse_args(argv)
    began, axis = time.time(), Axis.from_json(a.umbilicus)
    marks = read_lines(a.lines, axis, a.only and {int(v) for v in a.only.split(",")})
    out, ways = directions(marks.zyx, axis)
    order = np.lexsort((*(marks.zyx.T[::-1] // 192),))
    jobs = [(marks.zyx[i], out[i], ways[:, i].transpose(1, 0, 2)) for i in np.array_split(order, min(len(order), 8 * a.workers))]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            got = list(ex.map(_marks, jobs))
    else:
        got = [_marks(j) for j in jobs]
    back = np.argsort(order)
    by_sheets, by_scan, alike = (np.concatenate([g[k] for g in got], 1)[:, back] for k in range(3))
    room = np.maximum(0.25 * spacing(marks, out), 1.5)[None, :, None]
    clear = alike > ALIKE
    followed = np.isfinite(by_sheets).all(2)
    agree = followed & clear & (np.abs(by_sheets - by_scan)[:, :, 1:] <= room).all(2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for name, moved, ok in (("both", by_sheets, agree), ("scan", by_scan, clear)):
        P = marks.zyx[None, :, None] + DISTANCES[:, None] * ways[:, :, None] + np.nan_to_num(moved)[..., None] * out[None, :, None]
        np.savez_compressed(f"{a.out}_{name}.npz", P=(np.round(P * 16) / 16).astype(np.float32), ok=ok, line=marks.line, people=marks.people, dist=DISTANCES)
    print(f"{len(marks.line)} marks on {len(np.unique(marks.line))} lines; followed in m7 {followed.mean():.0%}, in the scan {clear.mean():.0%}, "
          f"both and they agree {agree.mean():.0%} ({time.time() - began:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
