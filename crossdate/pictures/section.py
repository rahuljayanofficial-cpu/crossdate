"""One cross-section of the scan with the released sheets drawn on it, coloured by certainty, with the turn numbers.

    python -m crossdate.pictures.section sheets.zip sheets_inner.zip --z 14500 --out section.jpg

Takes the wNNN folders of a release, as folders or zips. Sheets with a marked.tif get the colours of its values, the others (turns 15 to 57) one colour.
"""
from __future__ import annotations

import argparse

import numpy as np
import tifffile

from .scan import CT, FIT_UM, Volume

CREDIT = "Vesuvius Challenge - CT Scans of Herculaneum Papyri (Angelotti et al.), CC BY-NC 4.0"
SURE, LIKELY, UNCERTAIN, INNER = 1, 2, 3, 4
KINDS = {SURE: ("#00e187", "sure"), LIKELY: ("#50a5ff", "likely"), UNCERTAIN: ("#ffa528", "uncertain"), INNER: ("#d78cff", "turns 15 to 57")}
OF_MARK = np.array([0, SURE, LIKELY, LIKELY, 0, UNCERTAIN, UNCERTAIN], np.uint8)
LEVEL, GREY = 4, (30, 180)                                      # level of the scan: 38.4 um; grey values shown black and white


def crossing(grid, kind, z):
    """Where one sheet passes the height z: for every column of the grid [x, y] (NaN where it doesn't) and the kind there."""
    h = grid[2]
    with np.errstate(invalid="ignore"):
        cross = ((h[:-1] - z) * (h[1:] - z) <= 0) & (kind[:-1] > 0) & (kind[1:] > 0)
    row, has, c = cross.argmax(0), cross.any(0), np.arange(h.shape[1])
    a, b = grid[:, row, c], grid[:, row + 1, c]
    d = b[2] - a[2]
    part = np.clip(np.divide(z - a[2], d, out=np.zeros(len(c)), where=np.abs(d) > 1e-3), 0, 1)
    p = (a + part * (b - a))[:2].T
    p[~has] = np.nan
    return p, np.where(has, np.maximum(kind[row, c], kind[row + 1, c]), 0)


def sheets_at(sources, z):
    from ..unroll.inputs import folders

    out = {}
    for source in sources:
        for turn, read in folders(source):
            grid = np.stack([tifffile.imread(read(c + ".tif")) for c in "xyz"]).astype(np.float64)
            try:
                kind = OF_MARK[tifffile.imread(read("marked.tif"))]
            except (KeyError, FileNotFoundError):
                kind = np.where(grid[0] >= 0, INNER, 0)
            p, k = crossing(grid, kind, z)
            if (k > 0).any():
                out[turn] = (p, k)
    return out


def labels(sheets, middle, apart, every=10, rays=(-2.6, 0.6, 1.9)):
    """Places for the turn numbers: along a few rays from the middle, none on top of another."""
    taken = []
    for turn in sorted(t for t in sheets if t % every == 0):
        p = sheets[turn][0]
        p = p[np.isfinite(p[:, 0])]
        angle = np.arctan2(p[:, 1] - middle[1], p[:, 0] - middle[0])
        for ray in rays:
            off = np.abs((angle - ray + np.pi) % (2 * np.pi) - np.pi)
            for i in np.argsort(off):
                if off[i] > 0.7:
                    break
                if all(abs(p[i, 0] - q[0]) > apart[0] or abs(p[i, 1] - q[1]) > apart[1] for _, q in taken):
                    taken.append((turn, p[i]))
                    break
    return taken


def draw(sheets, z, ct, out, width=1800, longest=60):
    """The picture; steps of a sheet longer than `longest` voxels are left open."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection

    f = ct.factor
    k = int(round((z + 0.5) * f - 0.5))
    grey = ct.box((k, 0, 0), (k + 1, ct.shape[1], ct.shape[2]))[0].astype(np.float32)
    ys, xs = np.nonzero(grey > 60)
    x0, x1, y0, y1 = (v / f for v in (xs.min() - 20, xs.max() + 20, ys.min() - 20, ys.max() + 20))
    top, foot = 0.075, 0.05                                     # parts of the picture's height
    high = width * (y1 - y0) / (x1 - x0) / (1 - top - foot)
    dpi = 200
    unit = width / 1800 * 72 / dpi                              # points for one pixel of a picture 1800 wide
    fig = plt.figure(figsize=(width / dpi, high / dpi), dpi=dpi, facecolor="white")
    ax = fig.add_axes([0, foot, 1, 1 - top - foot])
    ax.imshow(grey, cmap="gray", vmin=GREY[0], vmax=GREY[1], extent=(-0.5 / f, (grey.shape[1] - 0.5) / f, (grey.shape[0] - 0.5) / f, -0.5 / f), interpolation="bilinear")
    for kind, (colour, _) in KINDS.items():
        lines = []
        for p, of in sheets.values():
            both = np.maximum(of[:-1], of[1:])
            step = np.linalg.norm(p[1:] - p[:-1], axis=1)
            there = np.flatnonzero((both == kind) & (step <= longest))
            lines.append(np.stack([p[there], p[there + 1]], 1))
        ax.add_collection(LineCollection(np.concatenate(lines), colors=colour, linewidths=2.1 * unit, capstyle="round"))
    voxel = (x1 - x0) / 1800
    middle = np.nanmedian(np.concatenate([p for p, _ in sheets.values()]), 0)
    for turn, (x, y) in labels(sheets, middle, (88 * voxel, 46 * voxel)):
        ax.text(x, y, str(turn), fontsize=27 * unit, ha="center", va="center", bbox=dict(facecolor="white", edgecolor="black", linewidth=1.2 * unit, pad=4 * unit))
    ax.set_xlim(x0, x1), ax.set_ylim(y1, y0), ax.axis("off")
    fig.text(0.012, 1 - 0.014, f"One cross-section of the CT scan, {z * FIT_UM / 1e4:.1f} cm up, with the released sheets", fontsize=41 * unit, va="top")
    x, line = 0.012, 1 - 0.057
    for kind, (colour, word) in KINDS.items():
        fig.patches.append(plt.Rectangle((x, line - 0.008), 0.024, 0.016, transform=fig.transFigure, facecolor=colour, edgecolor="#444444", linewidth=unit))
        t = fig.text(x + 0.031, line, word, fontsize=30 * unit, va="center")
        x = t.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width + 0.026
    fig.text(x, line, "numbers: turns, counted outward", fontsize=30 * unit, va="center", color="#444444")
    bar = 1e4 / FIT_UM / (x1 - x0)
    fig.patches.append(plt.Rectangle((0.012, foot * 0.66), bar, 0.004, transform=fig.transFigure, facecolor="black"))
    fig.text(0.02 + bar, foot * 0.7, "1 cm", fontsize=28 * unit, va="center")
    fig.text(0.012, foot * 0.24, CREDIT, fontsize=24 * unit, va="center", color="#444444")
    fig.savefig(out, dpi=dpi, **({"pil_kwargs": {"quality": 88}} if str(out).endswith((".jpg", ".jpeg")) else {}))
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sheets", nargs="+", help="folders or zips with the wNNN folders")
    p.add_argument("--z", type=int, default=14500, help="height in voxels of the fit volume (9.6 um)")
    p.add_argument("--ct", default=CT, help="the scan, address or folder of an OME-Zarr")
    p.add_argument("--ct-um", type=float, default=2.4, help="voxel size of the scan's level 0")
    p.add_argument("--level", type=int, default=LEVEL)
    p.add_argument("--out", default="section.jpg")
    a = p.parse_args(argv)
    sheets = sheets_at(a.sheets, a.z)
    if not sheets:
        raise SystemExit(f"no sheet passes z {a.z}")
    draw(sheets, a.z, Volume(a.ct, a.level, voxel_um=a.ct_um), a.out)
    print(f"{a.out}: turns {min(sheets)} to {max(sheets)}, {len(sheets)} of them at z {a.z}")


if __name__ == "__main__":
    main()
