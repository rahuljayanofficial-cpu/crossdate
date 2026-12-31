"""One winding as a tifxyz folder, in the layout of villa's spiral fit (spiral-fitting/tifxyz.py and surface_orientation.py).

    w064/x.tif, y.tif, z.tif    float32, one value for every grid point, not compressed; -1 in all three where there is no surface
    w064/meta.json              scale (grid points per voxel, x then y), box, area, a fresh uuid, voxel size, how the grid runs
    w064/sure.tif               uint8, if a recount says it: how sure the winding's number is at every point. VC3D shows such images as channels

Row 0 is the top of the scroll, column 0 the outer end of the winding. Grids in memory are those of crossdate.surface: float32
[3, rows, columns] as z, y, x, NaN where there is no point.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree

FITTED = {"voxel_size_um": 9.6, "base_shape_zyx": [18946, 8174, 8174]}     # the volume that generation 19 of PHercParis4 was fitted to


@dataclass(frozen=True)
class Layout:
    """How grids run. The defaults are those of the published generation 19 of PHercParis4."""
    step: float = 20.0                    # voxels between two grid points
    z_top_to_bottom: bool = False         # villa's z_direction_is_top_to_bottom: does the scroll's top have the lowest z?
    outward: str = "CW"                   # villa's spiral_outward_sense: "CW" if a turn's radius grows with atan2(y, x)

    def apply(self, grid: np.ndarray, axis=None) -> np.ndarray:
        """The grid with the scroll's top in row 0 and the winding's outer end in column 0, whichever way it ran before."""
        return np.ascontiguousarray(grid[(slice(None), *self.way(grid, axis))])

    def way(self, grid: np.ndarray, axis=None) -> tuple[slice, slice]:
        """How to read the rows and the columns of a grid, and of any image that belongs to it, so that it runs like this. `axis`: heights and
        [y, x] of the scroll's axis. A flat or dented scrap of a winding may seem to run the other way round if it is not known."""
        rise = np.diff(grid[0], axis=0)
        rise = rise[np.isfinite(rise)]
        turned = _turned(grid, axis)
        return (slice(None, None, -1 if len(rise) and (np.median(rise) > 0) != self.z_top_to_bottom else 1),
                slice(None, None, -1 if turned and (turned > 0) == (self.outward == "CW") else 1))


def _turned(grid: np.ndarray, axis=None) -> float:
    """Angle (radians, summed over the rows) that the grid turns from column 0 to the last, around the axis or, without one, around the
    middle of each row."""
    z, y, x = (g.astype(np.float64) for g in grid)
    if axis is None:
        n = np.maximum(np.isfinite(x).sum(1, keepdims=True), 1)
        cy, cx = (np.nansum(v, 1, keepdims=True) / n for v in (y, x))
    else:
        cy, cx = (np.interp(z, axis[0], axis[1][:, k]) for k in (0, 1))
    angle = np.arctan2(y - cy, x - cx)
    d = np.diff(angle, axis=1)
    return float(np.nansum((d + np.pi) % (2 * np.pi) - np.pi))


def quad_areas(grid: np.ndarray) -> np.ndarray:
    """Area in voxels^2 of every cell, 0 where one of its four corners is missing."""
    out = np.zeros((grid.shape[1] - 1, grid.shape[2] - 1))
    for r in range(0, len(out), 64):                                             # some rows at a time: a winding has a million points
        g = np.moveaxis(grid[:, r:r + 65], 0, -1).astype(np.float64)
        a, b, c, d = g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]
        out[r:r + 64] = np.nan_to_num(0.5 * np.linalg.norm(np.cross(c - a, d - b), axis=-1))
    return out


def spacing(grid: np.ndarray) -> tuple[float, float]:
    """Median distance in voxels between neighbours along a column and along a row."""
    d = [distance(grid[:, 1:], grid[:, :-1]), distance(grid[:, :, 1:], grid[:, :, :-1])]
    return tuple(float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan") for v in d)


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How far apart (voxels) the points of two grids of the same size lie; NaN where one of them has none"""
    return np.sqrt(np.square(a - b).sum(0))


def touching(grid: np.ndarray, inner: np.ndarray, closer: float = 3.0, every: int = 5) -> float:
    """Share of a winding that lies closer than `closer` voxels to the next winding inward: two windings on one and the same sheet.
    Looks at every fifth point of every fifth row and measures across the sheet."""
    p = grid[:, ::every, ::every].reshape(3, -1)
    p = p[:, np.isfinite(p).all(0)].T.astype(np.float64)
    a = np.isfinite(inner).all(0)
    a[0] = a[-1] = a[:, 0] = a[:, -1] = False
    for k in (0, 1):                                                             # only points with their four neighbours have a direction
        for side in (-1, 1):
            a &= np.isfinite(np.roll(inner[0], side, k))
    r, c = np.nonzero(a)
    if not len(p) or not len(r):
        return 0.0
    far, i = cKDTree(inner[:, r, c].T).query(p, distance_upper_bound=20.0)
    hit = np.isfinite(far)
    r, c = r[i[hit]], c[i[hit]]
    normal = np.cross((inner[:, r + 1, c] - inner[:, r - 1, c]).T, (inner[:, r, c + 1] - inner[:, r, c - 1]).T).astype(np.float64)
    off = np.abs(((p[hit] - inner[:, r, c].T) * normal).sum(1)) / np.maximum(np.linalg.norm(normal, axis=1), 1e-9)
    return float((off < closer).sum() / len(p))


def merge(new: np.ndarray, base: np.ndarray, is_open: np.ndarray | None = None, tear: float = 4.0):
    """Points of `new`; where it has none, or where is_open [rows, columns] is true, those of `base` on the same grid.

    Returns the grid and a bool array that marks the points taken from `base`. Where the two surfaces lie more than `tear`
    voxels apart, the points of `base` next to a new one are left out, so that no cell bridges two sheets.
    """
    if new.shape != base.shape:
        raise ValueError(f"the two grids differ in size: {new.shape[1:]} and {base.shape[1:]}")
    has_new = np.isfinite(new).all(0)
    if is_open is not None:
        has_new &= ~is_open
    has_old = np.isfinite(base).all(0) & ~has_new
    far = has_new & ~(distance(new, base) <= tear)                               # also true where `base` has nothing to compare with
    near = np.zeros_like(far)
    for down, right in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = (slice(None, -1 if down else None), slice(max(0, -right), -1 if right > 0 else None))
        b = (slice(down, None), slice(max(0, right), -1 if right < 0 else None))
        near[a] |= far[b]
        near[b] |= far[a]
    has_old &= ~near
    out = np.where(has_new, new, np.where(has_old, base, np.nan)).astype(np.float32)
    return out, has_old


def write_winding(folder, grid: np.ndarray, *, layout: Layout = Layout(), name: str | None = None, source: str = "crossdate",
                  volume: dict = FITTED, extra: dict | None = None, images: dict | None = None) -> dict:
    """Write one winding (already in the export layout) and return its meta.json. The folder must not exist yet.

    `extra` holds fields of our own; villa's readers keep fields that they don't know and don't use them. `images`: further values of the points
    by name, uint8 [rows, columns], written as name.tif.
    """
    folder = Path(folder)
    zyx = np.asarray(grid, np.float32)
    there = np.isfinite(zyx).all(0) & (zyx > 0).all(0)                           # the readers disagree on points at or below 0: leave them out
    if not (there[1:, 1:] & there[1:, :-1] & there[:-1, 1:] & there[:-1, :-1]).any():
        raise ValueError(f"{folder.name}: no cell with four points")
    folder.mkdir(parents=True)
    place = np.where(there, zyx, np.float32(-1))
    for axis, image in zip("zyx", place):
        tifffile.imwrite(folder / f"{axis}.tif", image, photometric="minisblack")
    for axis, image in (images or {}).items():
        tifffile.imwrite(folder / f"{axis}.tif", np.where(there, image, 0).astype(np.uint8), photometric="minisblack")
    cells = int((there[1:, 1:] & there[1:, :-1] & there[:-1, 1:] & there[:-1, :-1]).sum())
    points = place[::-1, there]                                                 # x, y, z
    meta = {
        "scale": [1 / layout.step, 1 / layout.step],
        "bbox": [points.min(1).tolist(), points.max(1).tolist()],
        "area_vx2": cells * layout.step ** 2,                                    # villa's area: the number of cells times the step squared
        "area_cm2": cells * layout.step ** 2 * volume["voxel_size_um"] ** 2 / 1e8,
        "format": "tifxyz",
        "type": "seg",
        "uuid": str(uuid.uuid4()),                                               # the object store wants a real UUID, new for every surface
        "name": name or folder.name,
        "source": source,
        "grid_shape": list(there.shape),
        "output_step_vx": layout.step,
        **volume,
        "grid_orientation": {"z_direction_is_top_to_bottom": layout.z_top_to_bottom},
        **(extra or {}),
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=4), encoding="utf-8")
    return meta
