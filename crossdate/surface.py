"""One unrolling in memory: a grid of 3D points for every winding.

Points are z, y, x in voxels of the volume that the fit used (for PHercParis4: 9.6 um, 18946 x 8174 x 8174).
Rows run along the scroll's axis, columns along the winding.

    s = Surface.load("folder with one tifxyz folder per winding")      # or "unrolling.npz"
    s.windings()            # the winding numbers, ascending
    z, y, x = s.grid(64)    # float32 arrays, NaN where the sheet has no point
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_NAME = re.compile(r"(?:^|[^a-z0-9])w(\d{2,3})(?:[^0-9]|$)", re.I)


@dataclass
class Surface:
    grids: dict[int, np.ndarray]                      # winding -> float32 [3, rows, columns], z y x, NaN = no point
    name: str = "unrolling"
    meta: dict[int, dict] = field(default_factory=dict)

    @classmethod
    def load(cls, path, windings=None, step: int = 1, scale: float = 1.0) -> "Surface":
        """Read a folder of tifxyz folders or a compact .npz. `step` keeps every n-th row and column, `scale` multiplies all coordinates
        (4.0 brings points of a 38.4 um grid to 9.6 um, 0.25 points of the 2.4 um volume)."""
        path = Path(path)
        want = None if windings is None else {int(w) for w in windings}
        if path.suffix == ".npz":
            with np.load(path) as f:
                xyz, ids = f["xyz"], f["winding"]
                valid = f["valid"] if "valid" in f.files else np.isfinite(xyz).all(-1)
            grids = {}
            for i, w in enumerate(ids.tolist()):
                if want is None or w in want:
                    g = np.where(valid[i][..., None], xyz[i], np.nan).astype(np.float32)[::step, ::step]
                    grids[int(w)] = np.moveaxis(g, -1, 0) * scale
            return cls(dict(sorted(grids.items())), path.stem)
        import tifffile
        grids, meta = {}, {}
        for d in sorted(p for p in path.iterdir() if (p / "x.tif").exists()):
            m = _NAME.search(d.name)
            if not m or (want is not None and int(m.group(1)) not in want):
                continue
            z, y, x = (tifffile.imread(d / f"{a}.tif").astype(np.float32)[::step, ::step] for a in "zyx")
            bad = ~(np.isfinite(x) & np.isfinite(y) & np.isfinite(z)) | (x < 0) | (y < 0) | (z < 0)
            if (d / "mask.tif").exists():
                bad |= tifffile.imread(d / "mask.tif")[::step, ::step] == 0
            g = np.stack([z, y, x]) * scale
            g[:, bad] = np.nan
            w = int(m.group(1))
            grids[w] = g
            meta[w] = json.loads((d / "meta.json").read_text("utf-8")) if (d / "meta.json").exists() else {}
        if not grids:
            raise FileNotFoundError(f"no tifxyz folder named after a winding (w064, ...) in {path}")
        return cls(dict(sorted(grids.items())), path.name, meta)

    def save_npz(self, path) -> None:
        """Compact copy; all windings are padded to the same size."""
        r = max(g.shape[1] for g in self.grids.values())
        c = max(g.shape[2] for g in self.grids.values())
        out = np.full((len(self.grids), r, c, 3), np.nan, np.float32)
        for i, g in enumerate(self.grids.values()):
            out[i, : g.shape[1], : g.shape[2]] = np.moveaxis(g, 0, -1)
        np.savez_compressed(path, xyz=out, winding=np.array(list(self.grids), np.int32), valid=np.isfinite(out).all(-1))

    def windings(self) -> list[int]:
        return list(self.grids)

    def grid(self, winding: int) -> np.ndarray:
        return self.grids[int(winding)]

    def points(self, windings=None):
        """All points and their winding numbers: float32 [n, 3] (z, y, x) and int32 [n]."""
        ids = self.windings() if windings is None else [w for w in windings if w in self.grids]
        pts = [np.moveaxis(self.grids[w], 0, -1).reshape(-1, 3) for w in ids]
        keep = [np.isfinite(p).all(-1) for p in pts]
        if not pts:
            return np.zeros((0, 3), np.float32), np.zeros(0, np.int32)
        return (np.concatenate([p[k] for p, k in zip(pts, keep)]),
                np.concatenate([np.full(int(k.sum()), w, np.int32) for w, k in zip(ids, keep)]))

    def area_cm2(self, winding: int, voxel_um: float = 9.6) -> float:
        """Area of one winding, from the cells whose four corners are all present."""
        g = np.moveaxis(self.grids[int(winding)], 0, -1).astype(np.float64)
        a, b, c, d = g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]
        s = 0.5 * np.linalg.norm(np.cross(c - a, d - b), axis=-1)
        return float(np.nansum(s) * (voxel_um * 1e-4) ** 2)
