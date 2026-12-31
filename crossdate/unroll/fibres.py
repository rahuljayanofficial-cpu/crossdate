"""The organisers' automatic fibres of 1 cm and longer that cross the heights, from fibers.afv (SQLite) -> OUT/fibres.npz.
With `hidden` (a folder of traced fibres kept back for judging), fibres that nearly copy one of those are left out."""
import glob
import json
import sqlite3
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

LONG = 1e-2 / 2.4e-6                    # 1 cm in voxels of the 2.4 um level


def resample(x, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    u = np.arange(0, s[-1], step)
    return np.stack([np.interp(u, s, x[:, k]) for k in range(3)], 1) if len(u) else x[:0]


def make(afv, z, out, hidden=None):
    tree = None
    if hidden:
        lines = []
        for g in glob.glob(str(Path(hidden) / "*.json")):
            x = np.array(json.loads(Path(g).read_text())["line_points"], float)[:, ::-1] / 4
            x = x[(x[:, 0] > z[0] - 100) & (x[:, 0] < z[1] + 100)]
            if len(x) > 1:
                lines.append(resample(x, 2.0))
        tree = cKDTree(np.concatenate(lines)) if lines else None
    db = sqlite3.connect(f"file:{Path(afv).as_posix()}?mode=ro", uri=True)
    ids = [r[0] for r in db.execute("select id from fibers where length >= ? and min_z < ? and max_z >= ? order by length desc", (LONG, z[1] * 4, z[0] * 4))]
    parts = []
    for i in ids:
        a = [np.frombuffer(r[0], "<f8").reshape(-1, 3) for r in db.execute("select points from blocks where fiber_id = ? order by first_segment", (i,))]
        x = np.concatenate([a[0]] + [b[1:] for b in a[1:]])[:, ::-1] / 4
        k = np.flatnonzero((x[:, 0] >= z[0]) & (x[:, 0] < z[1]) & (x[:, 1] > 0) & (x[:, 2] > 0))
        if len(k) < 2:
            continue
        x = x[max(np.split(k, np.flatnonzero(np.diff(k) > 1) + 1), key=len)]
        if len(x) < 2:
            continue
        p = resample(x, 8.0)
        if len(p) < 5 or (tree is not None and np.isfinite(tree.query(resample(x, 2.0), distance_upper_bound=4.0)[0]).mean() > .3):
            continue
        parts.append(np.rint(p).astype(np.int32))
    db.close()
    if not parts:
        raise SystemExit("no fibre crosses these heights")
    np.savez(Path(out) / "fibres.npz", zyx=np.concatenate(parts), off=np.r_[0, np.cumsum([len(p) for p in parts])])
    return len(parts)
