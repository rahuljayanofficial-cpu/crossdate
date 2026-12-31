"""The outer half of the scroll as one long strip, winding after winding: where does an unrolling lie on a sheet, where between two?

Left the first unrolling, right the second: the outermost winding first, height upwards. Every pixel is 0.77 mm of papyrus. The answer
comes from the team's surface prediction (m7), read along the normal of the surface (see shape.sheet_state).

Two unrollings that count differently give the same papyrus different numbers. So the second is shown from the same inner winding to
its own outermost one, holes count as holes, and the picture tells how much papyrus stands on either side.

    python -m crossdate.pictures.outer BEFORE AFTER --out pictures/outer_half.png
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb

from . import look
from .places import add_arguments
from .scan import CREDIT, FIT_UM, SHEETS, Volume
from .shape import BETWEEN, NOTHING, ON, UNKNOWN, Axis, by_angle, each_winding, shares, sheet_state, windings_in


def lay_out(path, axis: Axis, windings, heights, cell: float):
    """Points and normals of every winding on a regular grid of heights and angles.

    Returns winding -> (points, normals, area), and winding -> number of columns, one every `cell` voxels of its length. Where a winding
    has no surface, its usual area stands, so that holes weigh what they would cover."""
    columns, out = {}, {}
    for w, grid in each_winding(path, windings):
        q = by_angle(grid, axis, heights[::8], (np.arange(90) + 0.5) / 90)[1:]
        length = np.linalg.norm(np.diff(q, axis=2), axis=0)
        if np.isfinite(length).any():
            columns[w] = max(8, int(round(np.nanmedian(length) * 90 / cell)))
        elif columns:
            columns[w] = columns[max(columns)]                      # no surface at any of these heights: a hole as long as the winding before
        else:
            continue
        p = by_angle(grid, axis, heights, (np.arange(columns[w]) + 0.5) / columns[w])
        across = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=2), axis=0)
        size = np.linalg.norm(across, axis=0)
        there = np.isfinite(size)
        usual = np.median(size[there]) if there.any() else cell * cell
        out[w] = p, (across / np.maximum(size, 1e-9)).astype(np.float32), np.where(there, size, usual).astype(np.float32)
    return out, columns


def survey(sheets: Volume, laid: list[dict], band: float = 384.0, sectors: int = 24, jobs: int = 4) -> list[dict]:
    """The state of every point of several unrollings and its chance to be on a sheet (see sheet_state), read place by place so that neighbouring turns share what is loaded."""
    points = [np.concatenate([v[0].reshape(3, -1) for v in side.values()], 1) for side in laid]
    across = [np.concatenate([v[1].reshape(3, -1) for v in side.values()], 1) for side in laid]
    out = [np.full(p.shape[1], NOTHING, np.uint8) for p in points]
    level = [np.zeros(p.shape[1], np.float32) for p in points]
    work = []
    middle = np.nanmean(np.concatenate(points, 1)[1:], axis=1)
    for s, p in enumerate(points):
        there = np.flatnonzero(np.isfinite(p + across[s]).all(0))
        turn = np.arctan2(p[1, there] - middle[0], p[2, there] - middle[1]) / (2 * np.pi) % 1
        key = (p[0, there] // band).astype(int) * sectors + (turn * sectors).astype(int)
        by = np.argsort(key, kind="stable")
        for part in np.split(there[by], np.flatnonzero(np.diff(key[by])) + 1):
            if len(part):
                work.append((int(p[0, part[0]] // band), s, part))
    work.sort(key=lambda j: j[0])

    def one(job):
        _, s, part = job
        for i in range(0, len(part), 20000):
            k = part[i:i + 20000]
            out[s][k], level[s][k] = sheet_state(sheets, points[s][:, k], across[s][:, k], anywhere=True)
    with ThreadPoolExecutor(jobs) as pool:
        for n, _ in enumerate(pool.map(one, work), 1):
            if n % 200 == 0:
                print(f"{n} of {len(work)} places read, {sheets.loaded / 1e6:.0f} MB loaded", flush=True)
    result = []
    for side, state, chance in zip(laid, out, level):
        cuts = np.cumsum([v[2].size for v in side.values()])[:-1]
        result.append({w: (s.reshape(v[2].shape), c.reshape(v[2].shape)) for (w, v), s, c in zip(side.items(), np.split(state, cuts), np.split(chance, cuts))})
    return result


def lines_of(columns: dict[int, int], windings, count: int) -> list[list[int]]:
    """The windings, outermost first, in `count` lines of nearly the same length."""
    order = sorted(windings, reverse=True)
    ends = np.cumsum([columns[w] for w in order])
    which = np.minimum(((ends - 0.5 * np.array([columns[w] for w in order])) / ends[-1] * count).astype(int), count - 1)
    return [[w for w, k in zip(order, which) if k == i] for i in range(count)]


def draw(states, columns, heights, names, results, path, count: int = 8, laid_on_sheets: bool = False):
    """states and columns: for both sides winding -> states, winding -> number of columns."""
    lines = [lines_of(c, c, count) for c in columns]
    wide = max(1250, max(sum(c[w] for w in line) for c, side in zip(columns, lines) for line in side) + 1)
    high, gap, side = len(heights), 60, 74
    top = 330
    page = look.Page(3 * gap + 2 * (wide + side), top + count * (high + 46) + 86)
    color = np.zeros((4, 3), np.float32)
    for s, c in ((ON, look.ON_SHEET), (BETWEEN, look.BETWEEN_SHEETS), (UNKNOWN, look.CANNOT_TELL), (NOTHING, look.PAGE)):
        color[s] = to_rgb(c)
    for k, (state, name, result) in enumerate(zip(states, names, results)):
        x0 = gap + side + k * (wide + side + gap)
        page.text(x0, 24, name, 54, weight="bold")
        page.text(x0, 98, f"{100 * result['on']:.0f}% on a sheet", 44, look.ON_SHEET, "bold")
        page.text(x0 + 400, 98, f"{100 * result['between']:.0f}% between two sheets", 44, look.BETWEEN_SHEETS, "bold")
        page.text(x0, 158, f"{100 * result['unknown']:.0f}% can't be told, {100 * result['nothing']:.0f}% no surface", 34, look.DIM)
        page.text(x0, 206, f"by chance, a surface lying anywhere here: {100 * result['anywhere']:.0f}% on a sheet", 28, look.DIM)
        page.text(x0, 246, f"windings {min(columns[k])} to {max(columns[k])}, {result['cm2']:.0f} cm2 of papyrus", 28, look.DIM)
        for i, line in enumerate(lines[k]):
            y0 = top + i * (high + 46)
            rows = np.concatenate([state[w][::-1, ::-1] for w in line] or [np.full((high, 1), NOTHING, np.uint8)], 1)
            ax = page.panel(x0, y0, rows.shape[1], high)
            ax.imshow(color[rows], interpolation="nearest", aspect="auto")
            x = 0
            for w in line:
                ax.axvline(x - 0.5, color=look.PAGE, lw=1.4)
                page.text(x0 + x + columns[k][w] / 2, y0 - 4, str(w), 22, look.DIM, ha="center", va="bottom")
                x += columns[k][w]
            if k == 0:
                for h, va in ((heights[-1], "top"), (heights[0], "bottom")):
                    page.text(x0 - 10, y0 + (0 if va == "top" else high), f"{h * FIT_UM / 1000:.0f} mm", 22, look.DIM, ha="right", va=va)
    page.text(gap + side, page.h - 74, f"PHercParis4, unrolled into one strip and cut into {count} lines, outermost winding first. {CREDIT}.", 22, look.DIM)
    page.text(gap + side, page.h - 42, look.judged(names[1] if laid_on_sheets else None), 22, look.DIM)
    page.save(path)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(p, places=False)
    p.add_argument("--windings", type=int, nargs=2, default=[64, 129], help="of BEFORE; AFTER goes from the first of them to its own outermost winding")
    p.add_argument("--after-windings", type=int, nargs=2, help="other windings of AFTER")
    p.add_argument("--heights", type=float, nargs=2, default=[38.0, 170.0], help="mm")
    p.add_argument("--cell", type=float, default=0.768, help="mm of papyrus per pixel")
    p.add_argument("--sheets", default=SHEETS, help="surface prediction")
    p.add_argument("--level", type=int, default=0, help="level of the surface prediction: 0 = 9.6 um; 1 loads much less")
    p.add_argument("--jobs", type=int, default=2, help="places read at the same time")
    p.add_argument("--lines", type=int, default=8, help="lines the strip is cut into")
    p.add_argument("--out", default="pictures/outer_half.png")
    a = p.parse_args(argv)
    axis = Axis.load(a.axis)
    first, last = a.windings
    ours = a.after_windings or [first, windings_in(a.after)[-1]]
    cell = a.cell * 1000 / FIT_UM
    heights = np.arange(a.heights[0] * 1000 / FIT_UM, a.heights[1] * 1000 / FIT_UM, cell)
    laid, columns = zip(*(lay_out(path, axis, list(range(w[0], w[1] + 1)), heights, cell) for path, w in ((a.before, (first, last)), (a.after, ours))))
    states = survey(Volume(a.sheets, a.level, voxel_um=FIT_UM, keep_mb=a.keep_mb, threads=a.threads), list(laid), jobs=a.jobs)
    results = []
    for side, state in zip(laid, states):
        flat = lambda parts: np.concatenate([v.ravel() for v in parts])
        area = flat([side[w][2] for w in state])
        now, chance = flat([v[0] for v in state.values()]), flat([v[1] for v in state.values()])
        results.append(dict(shares(now, area, chance), cm2=round(float(area[now != NOTHING].sum()) * (FIT_UM * 1e-4) ** 2, 1), windings=[min(state), max(state)]))
        results[-1]["by_winding"] = {w: shares(v[0], side[w][2], v[1]) for w, v in state.items()}
    out = Path(a.out)
    draw([{w: v[0] for w, v in state.items()} for state in states], columns, heights, a.names, results, out, a.lines, a.laid_on_sheets)
    out.with_suffix(".json").write_text(json.dumps(dict(names=a.names, heights_mm=a.heights, before=results[0], after=results[1]), indent=1), "utf-8")
    for name, r in zip(a.names, results):
        print(name, {k: v for k, v in r.items() if k != "by_winding"})


if __name__ == "__main__":
    main()
