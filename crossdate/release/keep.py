"""Only the points of the released sheets with the certainty you want, as tifxyz folders that open as they are.

    python -m crossdate.release.keep sheets.zip --marked 1 --turns 100 146 --out sheets_sure
    python -m crossdate.release.keep sheets_inner.zip --without 48 57 14100 --out sheets_inner

--marked takes the values of marked.tif: 1 sure, 2 and 3 likely, 5 and 6 uncertain. Every other point becomes a hole (-1 in x, y and z).
--without 48 57 14100 leaves out turns 48 to 57 below z 14,100. The sheets of sheets_inner.zip have no marked.tif: of them every other point stays.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from ..export.tifxyz import quad_areas
from ..unroll.inputs import folders
from .check_tifxyz import fix


def keep(sheets, out, marked, turns=(0, 999), voxel_um=9.6, without=None):
    """{turn: cm2 that is left}; turns with no whole cell left get no folder"""
    out, left = Path(out), {}
    for turn, read in folders(sheets):
        if not turns[0] <= turn <= turns[1]:
            continue
        grid = np.stack([tifffile.imread(read(c + ".tif")) for c in "zyx"]).astype(np.float32)
        try:
            mark = tifffile.imread(read("marked.tif"))
        except (KeyError, FileNotFoundError):                  # the inner sheets have none
            mark = None
        there = grid[0] >= 0
        if mark is not None:
            there &= np.isin(mark, marked)
        if without and without[0] <= turn <= without[1]:
            there &= grid[0] >= without[2]
        area = quad_areas(np.where(there, grid, np.nan)).sum() * (voxel_um * 1e-4) ** 2
        if not area:
            continue
        folder = out / f"w{turn:03d}"
        folder.mkdir(parents=True)
        for c, g in zip("zyx", grid):
            tifffile.imwrite(folder / f"{c}.tif", np.where(there, g, np.float32(-1)), photometric="minisblack")
        if mark is not None:
            tifffile.imwrite(folder / "marked.tif", np.where(there, mark, 0).astype(mark.dtype), photometric="minisblack")
        meta = json.loads(read("meta.json").read())
        if mark is not None:
            meta["name"] = f"crossdate w{turn:03d}, marked {' '.join(map(str, marked))}"
        (folder / "meta.json").write_text(json.dumps(meta, indent=4), encoding="utf-8")
        fix(folder, write=True)
        left[turn] = float(area)
    return left


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sheets", help="sheets.zip or sheets_inner.zip, or a folder with the wNNN folders")
    p.add_argument("--marked", type=int, nargs="+", default=[1], choices=[1, 2, 3, 5, 6], help="values of marked.tif to keep")
    p.add_argument("--turns", type=int, nargs=2, default=[0, 999], metavar=("FROM", "TO"))
    p.add_argument("--without", type=int, nargs=3, metavar=("FROM", "TO", "Z"), help="leave out turns FROM to TO below this z")
    p.add_argument("--out", required=True, help="a new folder")
    a = p.parse_args(argv)
    if Path(a.out).exists() and any(Path(a.out).iterdir()):
        p.error(f"{a.out} is not empty")
    left = keep(a.sheets, a.out, a.marked, a.turns, without=a.without)
    if not left:
        raise SystemExit("no surface with these marks at these turns")
    print(f"{a.out}: {len(left)} folders, turns {min(left)} to {max(left)}, {sum(left.values()):,.1f} cm2")


if __name__ == "__main__":
    main()
