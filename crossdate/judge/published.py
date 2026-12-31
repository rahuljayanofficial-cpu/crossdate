"""Fetch the organisers' two unrollings of PHercParis4 and write each as one tifxyz folder per winding.

    python -m crossdate.judge.published september --out g19  [--windings 64-129]        "generation 19" of 26 September 2026
    python -m crossdate.judge.published july --out july                                 the strips w010-027 to w128-129 of 1 July 2026

Points stay as published (z, y, x in voxels of 9.6 um); only the grids are cut where one turn ends and the next begins. Data: Vesuvius Challenge open
data, CC BY-NC 4.0. September needs 700 MB of memory and 650 MB on disk for all windings.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .axis import Axis, follow
from .sample_pieces import DATASET, fetch

SEGMENTS = "PHercParis4/segments/"
SEPTEMBER = SEGMENTS + "20260926044226-spiral-output-generation-19/mesh/intermediate/tifxyz_normalized/"


def write_grid(folder: Path, axis_name: str, grid) -> None:
    import tifffile
    folder.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(folder / f"{axis_name}.tif", np.where(np.isfinite(grid) & (grid > 0), grid, -1.0).astype(np.float32))


def write_meta(folder: Path, scale) -> None:
    (folder / "meta.json").write_text(json.dumps(dict(format="tifxyz", type="seg", uuid=folder.name, scale=scale)), "utf-8")


def read_tif(path: str):
    import tifffile
    return tifffile.imread(io.BytesIO(fetch(path)))


def september(out: Path, wanted) -> None:
    """One large grid; meta.json names the columns of every winding. Neighbours overlap by some columns there: cut in the middle."""
    meta = json.loads(fetch(SEPTEMBER + "meta.json"))
    b = sorted(meta["winding_bounds"], key=lambda q: q["winding"])                  # winding numbers rise as columns fall
    begin, end = (np.array([q[k] for q in b]) for k in ("column_begin", "column_end"))
    cut = (begin[:-1] + end[1:]) // 2
    begin, end = np.r_[cut, begin[-1]], np.r_[end[0], cut]
    for a in "zyx":
        g = read_tif(f"{SEPTEMBER}{a}.tif")
        for q, i, j in zip(b, begin, end):
            if wanted is None or q["winding"] in wanted:
                write_grid(out / f"w{q['winding']:03d}", a, g[:, i:j])
        del g
    for d in out.iterdir():
        write_meta(d, meta.get("scale", [0.05, 0.05]))


def july(out: Path, wanted) -> None:
    """Strips of several windings; each is cut at the columns where the angle about the axis has gone round once more."""
    axis = Axis.from_points(json.loads(fetch(DATASET + "umbilicus.json"))["control_points"])
    page = fetch(f"?list-type=2&delimiter=/&prefix={urllib.parse.quote(SEGMENTS + '202607011831')}").decode()
    for name, first, last in re.findall(r"<Prefix>" + SEGMENTS + r"(\d{14}-w(\d{3})-(\d{3}))/</Prefix>", page):
        first, last = int(first), int(last)
        if wanted is not None and not wanted & set(range(first, last + 1)):
            continue
        base = f"{SEGMENTS}{name}/mesh/intermediate/tifxyz_original/"
        with ThreadPoolExecutor(3) as ex:
            g = np.stack(list(ex.map(lambda a: read_tif(f"{base}{a}.tif").astype(np.float32), "zyx")), -1)
        ok = np.isfinite(g).all(-1) & (g > 0).all(-1)
        g[~ok] = np.nan
        turn = follow(axis.angle(np.where(ok[..., None], g, 0.0)), ok)
        full = ok.sum(1) > 0.5 * ok.shape[1]
        turn += first - np.round(np.median(np.nanmin(turn[full], axis=1)))           # a strip begins with its first winding
        with np.errstate(all="ignore"):
            column = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan for c in turn.T])
        some = np.flatnonzero(np.isfinite(column))
        number = np.clip(np.floor(np.interp(np.arange(len(column)), some, column[some])), first, last).astype(int)
        scale = json.loads(fetch(base + "meta.json")).get("scale", [0.05, 0.05])
        print(f"{name}: turns {np.nanpercentile(turn, 1):.2f} to {np.nanpercentile(turn, 99):.2f}, columns per winding {np.bincount(number)[first:].tolist()}", flush=True)
        for w in range(first, last + 1):
            c = np.flatnonzero(number == w)
            if len(c) > 1 and (wanted is None or w in wanted):
                for k, a in enumerate("zyx"):
                    write_grid(out / f"w{w:03d}", a, g[:, c[0]:c[-1] + 1, k])
                write_meta(out / f"w{w:03d}", scale)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m crossdate.judge.published", description=__doc__.split("\n")[0])
    p.add_argument("which", choices=("september", "july"))
    p.add_argument("--out", required=True, help="folder to write")
    p.add_argument("--windings", help="only these, such as 64-129")
    a = p.parse_args(argv)
    wanted = None
    if a.windings:
        lo, hi = (a.windings.split("-") * 2)[:2]
        wanted = set(range(int(lo), int(hi) + 1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (september if a.which == "september" else july)(out, wanted)
    print(f"{len(list(out.iterdir()))} windings in {out}", flush=True)


if __name__ == "__main__":
    main()
