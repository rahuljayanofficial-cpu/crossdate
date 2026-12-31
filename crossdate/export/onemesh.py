"""The form in which generation 19 was published: one mesh with all windings side by side. Some of its windings are replaced here, and
everything else stays: the size of the grid, the place of every winding in it, windings.tif, and the points of the other windings.
A pixel of the published renders therefore shows the same place of the same winding before and after.
"""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import binary_dilation

from .sources import boxes
from .tifxyz import distance

TEAR = 4.0                                                                       # voxels, see tifxyz.merge


class OneMesh:
    """`base`: the published folder (x.tif, y.tif, z.tif, meta.json); `out`: a new folder. put() every winding, then close()."""

    def __init__(self, base, out):
        base, self.out = Path(base), Path(out)
        self.meta = json.loads((base / "meta.json").read_text("utf-8"))
        self.box = boxes(self.meta)
        self.out.mkdir(parents=True)
        self.images = [self._copy(base / f"{a}.tif") for a in "zyx"]
        name = self.meta.get("winding_id_map", "windings.tif")
        found = [p for p in (base / name, base.parent.parent / "spiral-fit" / name) if p.exists()]
        self.labels = self._copy(found[0]) if found else None
        self.state = np.zeros(self.images[0].shape, np.uint8)                    # 1: put here, 2: put here and moved
        self.sure = None

    def _copy(self, path):
        new = self.out / path.name
        with tifffile.TiffFile(path) as f:
            plain = f.pages[0].is_memmappable
        if plain:
            shutil.copyfile(path, new)
        else:
            tifffile.imwrite(new, tifffile.imread(path), photometric="minisblack")
        return tifffile.memmap(new, mode="r+")

    def put(self, winding: int, grid: np.ndarray, before: np.ndarray, sure: np.ndarray | None = None):
        """The new points of a winding, and those it had in the published mesh: [3, rows, columns] as z, y, x, NaN = no point. `sure`: how sure its
        number is there, written as sure.tif"""
        columns = slice(*self.box[winding])
        there = np.isfinite(grid).all(0)
        gone = np.isfinite(before).all(0) & ~there
        state = self.state[:, columns]
        state[there] = 1
        state[there & ~(distance(grid, before) <= TEAR)] = 2
        for image, values in zip(self.images, grid):
            part = image[:, columns]
            part[there] = values[there]
            part[gone] = -1
        if self.labels is not None:
            self.labels[:, columns][gone] = -1
        if sure is not None:
            if self.sure is None:
                self.sure = tifffile.memmap(self.out / "sure.tif", shape=self.state.shape, dtype=np.uint8, photometric="minisblack")
            self.sure[:, columns][there] = sure[there]                           # the boxes of neighbours overlap

    def _cut(self, step: int = 4096):
        """Leave out points that nobody touched where they stand next to a moved one: no cell joins two sheets"""
        for a in range(0, self.state.shape[1], step):
            low, high = max(a - 1, 0), a + step + 1
            part = self.state[:, low:high]
            cut = (binary_dilation(part == 2, np.ones((3, 3))) & (part == 0))[:, a - low:a - low + step]
            for image in self.images + ([] if self.labels is None else [self.labels]):
                image[:, a:a + step][cut] = -1

    def close(self, name: str, source: str, extra: dict) -> dict:
        """Write meta.json: the published one with a new identity, box and area; the settings of the old fit are left out."""
        self._cut()
        low, high, cells = np.full(3, np.inf), np.full(3, -np.inf), 0
        for r in range(0, self.images[0].shape[0], 32):                           # some rows at a time, with the row before
            part = np.stack([np.asarray(i[max(r - 1, 0):r + 32]) for i in self.images[::-1]])
            there = (part != -1).any(0)
            if there.any():
                low, high = np.minimum(low, part[:, there].min(1)), np.maximum(high, part[:, there].max(1))
            cells += int((there[1:, 1:] & there[1:, :-1] & there[:-1, 1:] & there[:-1, :-1]).sum())
        meta = {k: v for k, v in self.meta.items() if k not in ("fit_config", "area_vx2", "area_cm2")}
        area = cells * float(meta.get("output_step_vx", 1 / meta["scale"][0])) ** 2
        meta.update(uuid=str(uuid.uuid4()), name=name, source=source, bbox=[low.tolist(), high.tolist()], area_vx2=area,
                    area_cm2=area * float(meta.get("voxel_size_um", 9.6)) ** 2 / 1e8, made_from=self.meta.get("name", ""), **extra)
        (self.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        for image in self.images + [i for i in (self.labels, self.sure) if i is not None]:
            image.flush()
        return meta
