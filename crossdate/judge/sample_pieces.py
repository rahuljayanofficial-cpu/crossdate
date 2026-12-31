"""Take from the hand-checked sheet pieces of the open spiral dataset what the judge and the numbering need.

    python -m crossdate.judge.sample_pieces --out pieces.npz [--for-number quarter.npz]

Every piece lies on one papyrus sheet. Kept are points about `--spacing` voxels apart with the area each stands for, and pairs of points on two
sheets that lie on each other: 0.12 to 0.25 mm apart along the sheet's normal, with no other piece between them. `--for-number` thins every mesh to about 20 voxels from point to point and writes one point in four, by lot:
close enough together for crossdate.number to find the crossings on them.

Every point has its angle about the scroll's axis, followed along the piece: a piece that goes round one and a half times spans 1.5 turns. Where a mesh
falls into parts that don't touch, nothing says how many turns lie between them, so every part counts as a piece of its own.

`held_back` divides the pieces for a fair test. Half of them are kept from the numbering in a test version and judge it afterwards. The judge asks only at
points of theirs that no piece of the other half comes near, not on the same sheet and not on the next. The halves were drawn once, by lot for blocks of
the scroll, and stand in `held_back.txt.gz`: the names of the pieces that are kept. `--lot blocks` draws other halves, for a second trial.

The pieces are read from the open bucket (about 22,600 folders, CC BY-NC 4.0). Meant for a machine with 16 GB of memory.
"""
from __future__ import annotations

import argparse
import functools
import gzip
import http.client
import io
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np

from ..nearest import nearest
from .axis import Axis

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
DATASET = "PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150/"
VOXEL_CM = 9.6e-4
SAME_SHEET, NEXT_SHEET = 6.0, (12.5, 26.0)                        # voxels along the normal: 0.06 mm; 0.12 to 0.25 mm
GRID, QUARTER, FEW = 20.0, 0.25, 0.05                             # --for-number: voxels from point to point, share of these points, and share on turns that need few
CLOUD = 20.0                                                      # voxels between the points of all pieces among which the next sheet is looked for
BLOCK = (1 / 12, 220.0, 120.0)                                    # a lot is drawn for so much of a turn, of the height and of the radius (voxels)
AWAY = 24.0                                                       # voxels: a point held back is asked only if no piece of the other half is so near


def fetch(path: str, tries: int = 8) -> bytes:
    """One object of the bucket, or one page of a listing (path starting with "?")."""
    for n in range(tries):
        try:
            with urllib.request.urlopen(BUCKET + (path if path.startswith("?") else urllib.parse.quote(path)), timeout=30) as r:
                return r.read()
        except (OSError, http.client.HTTPException):
            if n == tries - 1:
                raise
            time.sleep(1.5 ** n)


def list_pieces(limit: int | None = None) -> list[str]:
    names, token, prefix = [], "", DATASET + "verified_patches/"
    while limit is None or len(names) < limit:
        page = fetch(f"?list-type=2&delimiter=/&prefix={urllib.parse.quote(prefix)}" + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")).decode()
        names += re.findall(r"<Prefix>" + re.escape(prefix) + r"([^<]+)/</Prefix>", page)
        more = re.search(r"<NextContinuationToken>([^<]+)<", page)
        if not more:
            break
        token = more.group(1).replace("&amp;", "&")
    return names[:limit]


def by_program(name: str) -> bool:
    """Pieces that a program grew and people only checked."""
    return "band-seed" in name or name.startswith("auto") or "same_wrap" in name


class Mesh:
    """One piece: grid [rows, columns, 3] (z y x, NaN = no point)"""

    def __init__(self, grid, axis: Axis):
        self.grid, self.axis, self.valid = grid, axis, np.isfinite(grid).all(-1)
        self.angle, self.part = walk(axis.angle(np.where(self.valid[..., None], grid, 0.0).astype(np.float64)), self.valid)        # part: which one
        steps = [v[np.isfinite(v)] for v in (np.linalg.norm(np.diff(grid, axis=k), axis=-1) for k in (0, 1))]
        self.steps, self.apart = np.concatenate(steps), [float(np.median(v)) if len(v) else GRID for v in steps]                   # apart: rows, columns

    def every(self, voxels: float) -> int:
        """So many rows or columns are about so many voxels."""
        return max(1, int(round(voxels / np.median(self.steps)))) if len(self.steps) else 1

    def lot(self) -> bool:
        """Does a lot for this block of the scroll keep the piece for the judge? Pieces whose middles lie in one block go the same way."""
        p = self.grid[self.valid].astype(np.float64)
        y, x = self.axis(p[:, 0])
        z, y, x, r = (v.mean() for v in (p[:, 0], p[:, 1] - y, p[:, 2] - x, np.hypot(p[:, 1] - y, p[:, 2] - x)))
        block = np.floor(np.array([np.arctan2(y, x) / (2 * np.pi) % 1, z, r]) / BLOCK).astype(int)
        return bool(np.random.default_rng(block.tolist()).random() < 0.5)

    def sample(self, spacing: float) -> dict:
        """Points `spacing` apart: places, followed angles, parts, outward normals (NaN at rims) and the cm2 that each stands for. And the cloud, denser."""
        grid, valid, every, thin = self.grid, self.valid, self.every(spacing), self.every(CLOUD)
        a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
        cm2 = float(np.nansum(0.5 * np.linalg.norm(np.cross(c - a, d - b), axis=-1))) * VOXEL_CM ** 2
        normal = np.full(grid.shape, np.nan)
        if min(valid.shape) > 2:
            normal[1:-1, 1:-1] = np.cross(grid[2:, 1:-1] - grid[:-2, 1:-1], grid[1:-1, 2:] - grid[1:-1, :-2])
            normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
        pick = np.zeros_like(valid)
        pick[every // 2::every, every // 2::every] = valid[every // 2::every, every // 2::every]
        if not pick.any():
            r, c = np.nonzero(valid)
            k = np.argmin((r - r.mean()) ** 2 + (c - c.mean()) ** 2)
            pick[r[k], c[k]] = True
        q, n = grid[pick].astype(np.float64), normal[pick]
        n *= np.sign((n * self.axis.outward(q)).sum(-1, keepdims=True))
        k = valid[::thin, ::thin]
        return dict(zyx=q.astype(np.float32), angle=self.angle[pick].astype(np.float32), part=self.part[pick], normal=n.astype(np.float32),
                    cm2=np.full(len(q), cm2 / len(q), np.float32), cloud=grid[::thin, ::thin][k].astype(np.float32))

    def thinned(self) -> dict:
        """The mesh with about 20 voxels from point to point, followed on this grid: places, angles, parts."""
        s = tuple(slice(None, None, max(1, round(GRID / max(step, 0.1)))) for step in self.apart)
        k = self.valid[s]
        angle, part = walk(np.where(k, self.angle[s] % 1, 0.0), np.ascontiguousarray(k))
        return dict(zyx=self.grid[s][k].astype(np.float32), angle=angle[k].astype(np.float32), part=part[k])


@nb.njit(cache=True)
def walk(angle, valid, reach=2):
    """Angles [rows, columns] in turns without jumps, followed from every cell to those up to `reach` rows and columns away. So a large hole is gone around
    and never leapt over. -> the angles, NaN where not valid, and the connected part of every cell, -1 where not valid. How many whole turns lie between
    two parts can't be known."""
    rows, columns = angle.shape
    out, part, todo, parts = np.full((rows, columns), np.nan), np.full((rows, columns), -1, np.int32), np.empty((rows * columns, 2), np.int32), 0
    for r in range(rows):
        for c in range(columns):
            if not valid[r, c] or part[r, c] >= 0:
                continue
            out[r, c], part[r, c], todo[0, 0], todo[0, 1], done, known = angle[r, c], parts, r, c, 0, 1
            while done < known:
                i, j = todo[done]
                done += 1
                for u in range(max(i - reach, 0), min(i + reach + 1, rows)):
                    for v in range(max(j - reach, 0), min(j + reach + 1, columns)):
                        if valid[u, v] and part[u, v] < 0:
                            out[u, v], part[u, v] = angle[u, v] - np.round(angle[u, v] - out[i, j]), parts
                            todo[known, 0], todo[known, 1] = u, v
                            known += 1
            parts += 1
    return out, part


@functools.cache
def on_the_list() -> frozenset:
    """The names of the pieces that are kept for the judge, from held_back.txt.gz beside this file. Its first lines say how they were drawn."""
    with gzip.open(Path(__file__).with_name("held_back.txt.gz"), "rt", encoding="utf-8") as f:
        return frozenset(line.strip() for line in f if not line.startswith("#"))


def _batch(job):
    """For some pieces: name, whether it is held back, number of its parts, and the points for the two files"""
    names, axis, spacing, threads, many, blocks = job
    import tifffile

    def one(name):
        z, y, x = (tifffile.imread(io.BytesIO(fetch(f"{DATASET}verified_patches/{name}/{a}.tif"))).astype(np.float32) for a in "zyx")
        g = np.stack([z, y, x], -1)
        g[~((g > 0).all(-1))] = np.nan
        m = Mesh(g, axis)
        return (name, m, m.lot() if blocks else name in on_the_list(), m.sample(spacing)) if m.valid.any() else None
    out = []
    for a in range(0, len(names), 2 * threads):                              # the grids of a few pieces at a time are in memory
        with ThreadPoolExecutor(threads) as ex:
            got = [r for r in ex.map(one, names[a:a + 2 * threads]) if r is not None]
        out += [(name, back, m.part.max() + 1, kept, m.thinned() if many else None) for name, m, back, kept in got]
    return out


def next_sheets(points, normals, cloud, slab: float = 800.0):
    """For each point the distance (voxels, along its normal) to the next piece outside it, NaN where there is none or it is too near or too far to be surely the next sheet."""
    from scipy.spatial import cKDTree
    out = np.full(len(points), np.nan)
    cloud = cloud[np.argsort(cloud[:, 0])]
    ok = np.isfinite(normals).all(1)
    for z0 in np.arange(np.floor(points[:, 0].min()), points[:, 0].max() + 1, slab):
        i = np.flatnonzero(ok & (points[:, 0] >= z0) & (points[:, 0] < z0 + slab))
        a, b = np.searchsorted(cloud[:, 0], [z0 - 40, z0 + slab + 40])
        if not len(i) or b <= a:
            continue
        c = cloud[a:b].astype(np.float64)
        dist, j = cKDTree(c).query(points[i], k=96, distance_upper_bound=NEXT_SHEET[1] + 0.71 * CLOUD)
        d = c[np.minimum(j, len(c) - 1)] - points[i][:, None]
        h = np.einsum("nkc,nc->nk", d, normals[i])
        side = np.sqrt(np.maximum((d ** 2).sum(-1) - h ** 2, 0))
        h[~np.isfinite(dist) | (side > 0.71 * CLOUD) | (h <= SAME_SHEET)] = np.inf
        first = h.min(1)
        out[i] = np.where((first >= NEXT_SHEET[0]) & (first <= NEXT_SHEET[1]), first, np.nan)
    return out


def build(out, spacing: float = 160.0, workers: int = 4, threads: int = 16, limit: int | None = None,
          for_number=None, blocks: bool = False) -> None:
    from scipy.spatial import cKDTree
    axis = Axis.from_points(json.loads(fetch(DATASET + "umbilicus.json"))["control_points"])
    names = list_pieces(limit)
    jobs = max(1, len(names) // 100)
    jobs = [(names[i::jobs], axis, spacing, threads, for_number is not None, blocks) for i in range(jobs)]
    with ProcessPoolExecutor(workers) as ex:
        got = sorted((r for part in ex.map(_batch, jobs) for r in part), key=lambda r: r[0])
    names, back, parts = (np.array([r[k] for r in got]) for k in range(3))

    def together(k, parts, *keys):
        """What all pieces have under these keys, and before that the piece of every entry (0, 1, ... by name) and its part, counted through all pieces."""
        piece = np.repeat(np.arange(len(got)), [len(r[k]["part"]) for r in got])
        part = np.concatenate([r[k]["part"] for r in got]) + np.r_[0, np.cumsum(parts)][piece]
        return [piece, part.astype(np.int32), *(np.concatenate([r[k][q] for r in got]) for q in keys)]
    rounded = lambda zyx, angle: dict(zyx=np.round(zyx * 16) / 16, angle=np.round(angle * 4096) / 4096, followed="from cell to cell")
    cloud = np.concatenate([r[3]["cloud"] for r in got])
    used = cKDTree(cloud[~np.repeat(back, [len(r[3]["cloud"]) for r in got])].reshape(-1, 3))
    alone = lambda zyx: ~np.isfinite(nearest(used, zyx, reach=AWAY)[0])                                        # none of the used ones is near
    if for_number is not None:
        many = np.array([r[4]["part"].max(initial=-1) + 1 for r in got])
        piece, part, zyx, angle = together(4, many, "zyx", "angle")
        lot = np.random.default_rng(0).random(len(piece))
        k = np.flatnonzero(lot < QUARTER)
        np.savez_compressed(for_number, **rounded(zyx[k], angle[k]), piece=part[k], few=lot[k] < FEW, held_back=back[piece[k]], name=np.repeat(names, many))
        print(f"for the numbering {len(k)} of {len(piece)} points on the thinned meshes, in {many.sum()} parts", flush=True)
    piece, part, q, angle, normal, cm2 = together(3, parts, "zyx", "angle", "normal", "cm2")
    far, held = next_sheets(q.astype(np.float64), normal.astype(np.float64), cloud), back[piece] & alone(q)
    k = np.flatnonzero(np.isfinite(far))
    np.savez_compressed(out, **rounded(q, angle), piece=part, cm2=cm2, held_back=held, by_program=np.repeat([by_program(n) for n in names], parts),
                        name=np.repeat(names, parts), pair_from=np.round(q[k] * 16) / 16, pair_to=np.round((q[k] + far[k, None] * normal[k]) * 16) / 16,
                        pair_piece=part[k], pair_held_back=held[k])
    print(f"{len(got)} pieces in {parts.sum()} parts, {cm2.sum():.0f} cm2, {len(q)} points, {len(k)} pairs of neighbouring sheets, {len(cloud)} mesh points read; "
          f"held back: {back.sum()} pieces, {cm2[held].sum():.0f} cm2 of them away from the others", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--out", required=True, help="file to write (.npz)")
    a.add_argument("--for-number", help="second file (.npz): one point in four of all meshes, thinned to 20 voxels, for `crossdate.number solve --pieces`")
    a.add_argument("--lot", choices=("list", "blocks"), default="list", help="the half that is held back: that of held_back.txt.gz, or drawn anew for blocks of the scroll")
    a.add_argument("--spacing", type=float, default=160.0, help="voxels between the points kept (default 160, 1.5 mm)")
    a.add_argument("--workers", type=int, default=4, help="programs side by side")
    a.add_argument("--threads", type=int, default=16, help="downloads at a time in each of them")
    a.add_argument("--limit", type=int, help="only the first n pieces, to try it")
    v = a.parse_args()
    build(v.out, v.spacing, v.workers, v.threads, v.limit, v.for_number, v.lot == "blocks")
