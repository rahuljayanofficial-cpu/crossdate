"""One place of the scroll laid flat, 30 x 30 mm, read from the scan along two unrollings, side by side in the same grey scale.

Where the surface lies on a papyrus sheet, its fibres run through the picture; where it leaves the sheet, the picture tears or goes dark.
Only the scan is read. The number under each picture is the share of its area that lies on a sheet of the team's surface prediction (m7).

    python -m crossdate.pictures.flat BEFORE AFTER --places places.json --out pictures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..surface import Surface
from . import look
from .places import add_arguments, from_arguments
from .scan import CREDIT, FIT_UM, SHEETS, Volume
from .shape import Axis, by_height, closest, each_winding, finer, laid_flat, normals, shares, sheet_state


def nearest_windings(path, places) -> list[tuple[int, float, np.ndarray]]:
    """For every place the winding that passes closest: its number, the distance in voxels and its nearest point."""
    best = [(None, np.inf, None)] * len(places)
    for w, grid in each_winding(path):
        for i, place in enumerate(places):
            d, point = closest(grid, place["zyx"])
            if d < best[i][1]:
                best[i] = (w, d, point)
    return best


def flatten(path, axis: Axis, winding: int, centre, size_mm: float = 30.0, step: float = 20.0) -> np.ndarray:
    """The surface around a point of a winding as a flat grid [3, n, n], one point every `step` voxels, rows from the highest to the lowest z."""
    half = size_mm * 500 / FIT_UM
    away = np.linspace(-half, half, int(round(2 * half / step)) + 1)
    grids = Surface.load(path, [winding - 1, winding, winding + 1]).grids
    parts = [by_height(grids[w], centre[0] + away) if w in grids else None for w in (winding - 1, winding, winding + 1)]
    return laid_flat(parts, axis, centre, centre[0] + away, away)[:, ::-1, ::-1]


def read_along(scan: Volume, surfaces, pixels: int, layers=(-1.0, 0.0, 1.0), fine: int = 2, rows: int = 64) -> list[np.ndarray]:
    """The scan along several surfaces of the same place, each `pixels` x `pixels`: the mean of thin layers (voxels along the normal) and of
    `fine` x `fine` readings a pixel. Read in strips of `rows` pixels, all surfaces together, so that they share what is loaded."""
    n = pixels * fine
    across = [normals(p) for p in surfaces]
    out = [np.zeros((pixels, pixels), np.float32) for _ in surfaces]
    for r in range(0, pixels, rows):
        part = slice(r * fine, min(r + rows, pixels) * fine), slice(None)
        for p, a, image in zip(surfaces, across, out):
            q, d = finer(p, n, n, part), finer(a, n, n, part)
            grey = np.mean([scan.at(q + k * d) for k in layers], 0)
            image[r:r + rows] = grey.reshape(-1, fine, pixels, fine).mean((1, 3))
    return out


def judge(sheets: Volume, surfaces, cells: int = 400, tile: int = 50) -> list[dict]:
    """For several surfaces of the same place: shares of the area on a predicted sheet, between two and unknown."""
    across = [normals(p) for p in surfaces]
    state = [np.zeros((cells, cells), np.uint8) for _ in surfaces]
    level = [np.zeros((cells, cells), np.float32) for _ in surfaces]
    for r in range(0, cells, tile):
        for c in range(0, cells, tile):
            part = slice(r, r + tile), slice(c, c + tile)
            for p, a, s, v in zip(surfaces, across, state, level):
                s[part], v[part] = sheet_state(sheets, finer(p, cells, cells, part), finer(a, cells, cells, part), anywhere=True)
    return [shares(s, anywhere=v) for s, v in zip(state, level)]


def draw(images, results, names, titles, path, size_mm, headline, window=None, laid_on_sheets=False):
    gap, wide = 26, 880
    top = 150
    page = look.Page(3 * gap + 2 * wide, top + wide + 184)
    seen = np.concatenate([i[np.isfinite(i) & (i > 0)] for i in images])
    low, up = window or (np.percentile(seen, [1, 99.5]) if len(seen) else (0, 255))
    page.text(gap, 18, headline, 22, look.DIM)
    for k, (image, result, name, title) in enumerate(zip(images, results, names, titles)):
        x0 = gap + k * (wide + gap)
        page.text(x0, 50, name, 36, weight="bold")
        page.text(x0, 104, title, 22, look.DIM)
        ax = page.panel(x0, top, wide, wide)
        ax.imshow(np.ma.masked_invalid(image), cmap="gray", vmin=low, vmax=up, extent=[0, size_mm, size_mm, 0], interpolation="antialiased", aspect="auto")
        ax.set_xlim(0, size_mm), ax.set_ylim(size_mm, 0)
        if k == 0:
            look.ruler(ax, size_mm * 0.03, size_mm * 0.965, 5, "5 mm")
        page.text(x0, top + wide + 14, f"{100 * result['on']:.0f}%", 52, weight="bold")
        page.text(x0 + 130, top + wide + 20, "of this square lies on a papyrus sheet", 27)
        page.text(x0 + 130, top + wide + 56, f"{100 * result['between']:.0f}% between two sheets, {100 * result['unknown']:.0f}% can't be told, {100 * result['nothing']:.0f}% no surface", 23, look.DIM)
        page.text(x0 + 130, top + wide + 88, f"by chance, a surface lying anywhere here: {100 * result['anywhere']:.0f}% on a sheet", 23, look.DIM)
    page.text(gap, top + wide + 128, look.judged(names[1] if laid_on_sheets else None), 19, look.DIM)
    page.text(gap, top + wide + 154, CREDIT + ".", 19, look.DIM)
    page.save(path)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(p)
    p.add_argument("--level", type=int, default=3, help="level of the scan: 3 = 19.2 um voxels, about 500 MB a place; 4 loads 4 times less")
    p.add_argument("--sheets", default=SHEETS, help="surface prediction")
    p.add_argument("--sheets-level", type=int, default=0, help="0 = 9.6 um voxels, about 100 MB a place; 1 loads 5 times less")
    p.add_argument("--size", type=float, default=30.0, help="mm")
    p.add_argument("--pixels", type=int, default=880)
    a = p.parse_args(argv)
    axis, (places, _) = Axis.load(a.axis), from_arguments(a)
    scan = Volume(a.ct, a.level, a.ct_um, keep_mb=a.keep_mb, threads=a.threads)
    sheets = Volume(a.sheets, a.sheets_level, voxel_um=FIT_UM, keep_mb=a.keep_mb, threads=a.threads)
    found, table = [nearest_windings(path, places) for path in (a.before, a.after)], []
    for i, place in enumerate(places):
        near = [side[i] for side in found]                       # winding, distance, nearest point
        surfaces = [flatten(path, axis, w, centre, a.size) for path, (w, _, centre) in zip((a.before, a.after), near)]
        images = read_along(scan, surfaces, a.pixels)
        results = [dict(winding=w, distance_um=round(d * FIT_UM), **r) for (w, d, _), r in zip(near, judge(sheets, surfaces))]
        titles = [f"winding {w}, the turn closest to the place ({d * FIT_UM:.0f} um away)" for w, d, _ in near]
        z, y, x = place["zyx"]
        headline = f"PHercParis4, {a.size:.0f} x {a.size:.0f} mm of sheet laid flat at height {z * FIT_UM / 1000:.0f} mm, angle {axis.angle(z, y, x) * 360:.0f} degrees"
        draw(images, results, a.names, titles, Path(a.out) / f"flat_{place['name']}.png", a.size, headline, laid_on_sheets=a.laid_on_sheets)
        table.append(dict(place=place["name"], zyx=place["zyx"], before=results[0], after=results[1]))
        print(json.dumps(table[-1]), flush=True)
    (Path(a.out) / "flat.json").write_text(json.dumps(dict(names=a.names, size_mm=a.size, places=table), indent=1), "utf-8")


if __name__ == "__main__":
    main()
