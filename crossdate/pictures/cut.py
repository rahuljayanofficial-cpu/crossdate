"""A slice through the wall of the scroll: the scan in grey, the turns of two unrollings drawn on the same crop.

Left the first unrolling, right the second. Rings are marks that people set, one on every papyrus sheet, numbered as they counted; a ring is
filled where a turn of the unrolling passes within 0.05 mm of the mark, and black where none does. Under the names stands how many turns
each unrolling has between the first and the last mark.

    python -m crossdate.pictures.cut BEFORE AFTER --places places.json --out pictures
    python -m crossdate.pictures.cut BEFORE AFTER --line 44
    python -m crossdate.pictures.cut BEFORE AFTER --at 15466 2900 5100
    python -m crossdate.pictures.cut BEFORE TURNS.npz --fit FIT.npz --line 44       # corrected turns as a table on top of BEFORE
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from contourpy import contour_generator
from scipy.ndimage import map_coordinates

from . import look
from .places import add_arguments, from_arguments
from .scan import CREDIT, FIT_UM, Volume
from .shape import Axis, closed, each_winding
from .turns import CorrectedTurns, is_table


@dataclass
class Plane:
    """A flat cut: `right` and `down` are unit vectors z, y, x; positions in the plane are measured in voxels from `centre`."""
    centre: np.ndarray
    right: np.ndarray
    down: np.ndarray

    @property
    def off(self):
        return np.cross(self.right, self.down)

    def place(self, zyx):
        """Position to the right, downwards and out of the plane of points [3, ...]."""
        q = np.asarray(zyx, float) - self.centre.reshape(3, *[1] * (np.ndim(zyx) - 1))
        return tuple(np.tensordot(e, q, 1) for e in (self.right, self.down, self.off))


def _unit(v):
    return v / np.linalg.norm(v)


def plane_through(marks) -> Plane:
    """Through a line of marks [n, 3], from the first mark on the left to the last on the right; as level as the line allows."""
    middle = (marks[0] + marks[-1]) / 2
    right = np.linalg.svd(marks - marks.mean(0))[2][0]
    right = right * np.sign((marks[-1] - marks[0]) @ right)
    return Plane(middle, right, _unit(np.cross([1.0, 0, 0], right)))


def level_plane(zyx, axis: Axis) -> Plane:
    """At one height, the scroll's centre to the left."""
    zyx = np.asarray(zyx, float)
    cy, cx = axis.at(zyx[0])
    right = _unit(np.array([0, zyx[1] - cy, zyx[2] - cx]))
    return Plane(zyx, right, _unit(np.cross([1.0, 0, 0], right)))


def near_part(grid, plane: Plane, half_w: float, half_h: float, deep: float = 90.0):
    """The rows and columns of one winding [3, rows, columns] that come near the crop, or None."""
    a, b, h = plane.place(grid)
    with np.errstate(invalid="ignore"):
        near = (np.abs(a) < half_w + 140) & (np.abs(b) < half_h + 60) & (np.abs(h) < deep)
    if not near.any():
        return None
    r, c = np.flatnonzero(near.any(1)), np.flatnonzero(near.any(0))
    part = grid[:, max(0, r[0] - 1):r[-1] + 2, max(0, c[0] - 1):c[-1] + 2]
    return part if min(part.shape[1:]) > 1 else None


def traces(grid, plane: Plane, half_w: float, half_h: float, sure=None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Where one winding [3, rows, columns] crosses the plane: lines [n, 2] of positions to the right and downwards, near the crop, and the
    pieces of these lines on which `sure` (bool [rows, columns]) is false."""
    a, b, h = plane.place(grid)
    lines, unsure = [], []
    for line in contour_generator(z=np.ma.masked_invalid(h)).lines(0.0):
        q = np.stack([map_coordinates(v, line.T[::-1], order=1, mode="nearest") for v in (a, b)], 1)
        there = np.isfinite(q).all(1)                              # beside a missing point the position is unknown
        q, line = q[there], line[there]
        inside = (np.abs(q[:, 0]) < half_w + 140) & (np.abs(q[:, 1]) < half_h + 60)
        if len(q) < 2 or not inside.any():
            continue
        lines.append(q)
        if sure is not None:
            r, c = np.rint(line.T[::-1]).astype(int)
            no = ~sure[r, c]
            cuts = np.flatnonzero(np.diff(no)) + 1
            unsure += [q[max(0, k[0] - 1):k[-1] + 2] for k in np.split(np.arange(len(q)), cuts) if no[k[0]] and len(q[max(0, k[0] - 1):k[-1] + 2]) > 1]
    return lines, unsure


def _crossings(path, line) -> np.ndarray:
    """Distances along `path` at which `line` crosses it."""
    p, r, q, s = path[:-1, None], np.diff(path, axis=0)[:, None], line[None, :-1], np.diff(line, axis=0)[None]
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t, u = cross(q - p, s) / cross(r, s), cross(q - p, r) / cross(r, s)
    i, k = np.nonzero((t >= 0) & (t < 1) & (u >= 0) & (u < 1))
    length = np.linalg.norm(np.diff(path, axis=0), axis=1)
    return np.r_[0, np.cumsum(length)][i] + t[i, k] * length[i]


def turns_between(marks_2d, lines: dict[int, list[np.ndarray]], reach: float = 120.0):
    """How many turns an unrolling has from the first to the last mark (whole number), or None if a mark lies outside of its turns."""
    ends = [marks_2d[0] + _unit(marks_2d[0] - marks_2d[1]) * reach, marks_2d[-1] + _unit(marks_2d[-1] - marks_2d[-2]) * reach]
    path = np.vstack([ends[0], marks_2d, ends[1]])
    at = np.sort(np.concatenate([_crossings(path, line) for group in lines.values() for line in group] or [np.zeros(0)]))
    if len(at) < 2:
        return None
    own = np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))[:-1]
    ends = np.array([own[0], own[-1]])
    ends = np.where(np.abs(np.clip(ends, at[0], at[-1]) - ends) < 6, np.clip(ends, at[0], at[-1]), ends)      # a mark on the outermost turn itself
    first, last = np.interp(ends, at, np.arange(len(at)), np.nan, np.nan)
    return None if np.isnan(first + last) else int(round(last - first))


def turn_at(point, lines: dict[int, list[np.ndarray]], near: float = 0.05 * 1000 / FIT_UM):
    """The winding whose line passes closest to a point of the plane, or None if none comes within `near` voxels."""
    best, who = near, None
    for w, group in lines.items():
        for q in group:
            p, d = q[:-1], np.diff(q, axis=0)
            t = np.clip(((point - p) * d).sum(1) / np.maximum((d ** 2).sum(1), 1e-9), 0, 1)
            far = float(np.linalg.norm(p + t[:, None] * d - point, axis=1).min())
            if far <= best:
                best, who = far, w
    return who


def slice_of(scan: Volume, plane: Plane, half_w: float, half_h: float, pixels: int, layers=(-0.5, 0.0, 0.5)) -> np.ndarray:
    """The scan on the plane, `pixels` wide, averaged over a few thin layers."""
    x = (np.arange(pixels) + 0.5) / pixels * 2 * half_w - half_w
    rows = int(round(pixels * half_h / half_w))
    y = (np.arange(rows) + 0.5) / rows * 2 * half_h - half_h
    q = plane.centre[:, None, None] + plane.right[:, None, None] * x[None, None] + plane.down[:, None, None] * y[None, :, None]
    return np.mean([scan.at(q + plane.off[:, None, None] * k) for k in layers], 0)


def caption(people: int, marks: int, before, after, names) -> list[str]:
    """Two plain lines on what the counts say, the same words for the same numbers at every place. before, after: (turns between the outer
    marks, marks with a turn on them). A right number of turns is not yet a turn on every sheet, so both are told."""
    first, second = names
    (b, _), (a, hits) = before, after
    sheets = f"{people} sheet{'s' * (people != 1)}"
    if a is None or b is None:
        return [f"People count {sheets} here.", f"{first if b is None else second} does not reach all the marks."]
    if a != people and b != people:
        return [f"Both are wrong here: people count {sheets}.", f"{first} has {b} turns. {second} has {a}."]
    if a != people:
        return [f"{second} is wrong here: {a} turns where people count {sheets}.", f"{first} has {b}."]
    where = "all" if hits == marks else f"{hits}"
    if b != people:
        return [f"{first} has {b} turn{'s' * (b != 1)} where people count {sheets}.", f"{second} has {a}, on {where} of the {marks} marked sheets."]
    return [f"Both have {a} turns where people count {sheets}.", f"{second} lies on {where} of the {marks} marked sheets."]


def draw(image, sides, plane: Plane, marks, half_w, half_h, names, title, path, window=None, unsure=({}, {})):
    """sides: two dicts winding -> lines of `traces`; unsure: the same for the pieces to draw dashed. marks: (own [n, 4] or None, others [m, 2]).
    Returns for both sides (turns between the outer marks, marks with a turn on them), and the caption."""
    own, others = marks
    gap, wide = 26, 880
    high = int(round(wide * half_h / half_w))
    top = 264 if own is not None else 128
    page = look.Page(3 * gap + 2 * wide, top + high + (170 if own is not None else 124))
    grey = image[np.isfinite(image) & (image > 0)]
    low, up = window or (np.percentile(grey, 2) if len(grey) else 0, np.percentile(grey, 99.3) if len(grey) else 255)
    seen = [q for side in unsure for group in side.values() for q in group if ((np.abs(q[:, 0]) < half_w) & (np.abs(q[:, 1]) < half_h)).any()]
    counts, words, dashed = [], None, sum(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q in seen) > 10
    if own is not None:
        a, b, _ = plane.place(own[:, 1:].T)
        people = int(round(own[-1, 0] - own[0, 0]))
        spots = np.stack([a, b], 1)
        counts = [(turns_between(spots, lines), sum(turn_at(q, lines) is not None for q in spots)) for lines in sides]
        words = caption(people, len(own), *counts, names)
        for i, line in enumerate(words):
            page.text(gap, 20 + 48 * i, line, 38, weight="bold")
    for k, (lines, name) in enumerate(zip(sides, names)):
        x0 = gap + k * (wide + gap)
        ax = page.panel(x0, top, wide, high)
        ax.imshow(image, cmap="gray", vmin=low, vmax=up, extent=[-half_w, half_w, half_h, -half_h], interpolation="bicubic", aspect="auto")
        for w, group in lines.items():
            color = look.TURNS[w % 2]
            for q in group:
                ax.plot(q[:, 0], q[:, 1], color=color, lw=2.8, solid_joinstyle="round", path_effects=look.outlined(5.2), zorder=3)
            for q in unsure[k].get(w, []):
                ax.plot(q[:, 0], q[:, 1], color="black", lw=3.6, ls=(0, (1.6, 1.6)), zorder=3.5)
        _numbers(ax, lines, half_w, half_h)
        for p in others:
            ax.plot(*p, "o", mfc="none", mec="white", ms=9, mew=1.8, path_effects=look.outlined(3.6), zorder=5)
        page.text(x0, top - 128 + 28, name, 42, weight="bold")
        if own is not None:
            for i, (p, q) in enumerate(zip(a, b)):
                w = turn_at(np.array([p, q]), lines)
                ax.plot(p, q, "o", mfc="black" if w is None else look.TURNS[w % 2], mec="white", ms=14, mew=2.6, path_effects=look.outlined(5.4), zorder=6)
                ax.annotate(f"{own[i, 0] - own[0, 0] + 1:.0f}", (p, q), xytext=(0, -13), textcoords="offset points", ha="center", va="top",
                            color="white", fontsize=19, weight="bold", path_effects=look.outlined(4.4), zorder=7)
            n, hits = counts[k]
            page.text(x0, top - 48, f"{'?' if n is None else n} turn{'s' * (n != 1)} for {people} sheets, on {hits} of {len(own)} marks", 33)
        ax.set_xlim(-half_w, half_w), ax.set_ylim(half_h, -half_h)
        look.ruler(ax, -half_w * 0.94, half_h * 0.93, 500 / FIT_UM, "0.5 mm", 26)
    y = top + high + 14
    if own is not None:
        page.text(gap, y, "Numbered rings: sheets marked by people. Black ring: no turn within 0.05 mm of it.", 34)
        y += 46
    page.text(gap, y, "Coloured lines: turns of the unrolling, with their numbers." + (" Dashed: no sheet was counted there." if dashed else ""), 34)
    page.text(gap, y + 54, f"{title}. {CREDIT}", 19, look.DIM)
    page.save(path)
    return counts, words


def _numbers(ax, lines, half_w, half_h):
    """Winding numbers small at the upper edge, where there is room."""
    spots = []
    for w, group in lines.items():
        q = np.concatenate(group)
        q = q[(np.abs(q[:, 0]) < half_w * 0.98) & (np.abs(q[:, 1]) < half_h)]
        if len(q):
            k = q[:, 1].argmin()
            spots.append((q[k, 0], q[k, 1], w))
    taken = []
    for x, y, w in sorted(spots):
        y = max(y, -half_h) + half_h * 0.045
        while any(abs(x - a) < half_w * 0.075 and abs(y - b) < half_h * 0.06 for a, b in taken):
            y += half_h * 0.06
        taken.append((x, y))
        ax.text(x, y, str(w), color=look.TURNS[w % 2], fontsize=16, weight="bold", ha="center", va="center", path_effects=look.outlined(3.4), zorder=8)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(p)
    p.add_argument("--table-heights", choices=("fit", "scan"), help="whose heights a table is written in, if the file doesn't say it itself")
    p.add_argument("--fit", help="needed if AFTER is a table of corrected turns: the fit behind BEFORE, as crossdate.fit.model reads it")
    p.add_argument("--level", type=int, default=1, help="level of the scan: 0 is sharpest, 1 loads 8 times less")
    p.add_argument("--size", type=float, nargs=2, default=[2.0, 1.9], metavar=("WIDTH", "HEIGHT"), help="mm; wider if the marks need it")
    a = p.parse_args(argv)
    axis, (places, marks) = Axis.load(a.axis), from_arguments(a)
    jobs = []
    for place in places:
        own = marks.get(place.get("line"))
        if own is not None and place.get("counts"):
            own = own[(own[:, 0] >= place["counts"][0]) & (own[:, 0] <= place["counts"][1])]
        plane = plane_through(own[:, 1:]) if own is not None else level_plane(place["zyx"], axis)
        half_w = a.size[0] * 500 / FIT_UM
        if own is not None:
            half_w = max(half_w, np.abs(plane.place(own[:, 1:].T)[0]).max() + 28)
        jobs.append((place, own, plane, half_w, half_w * a.size[1] / a.size[0], ({}, {}), ({}, {})))
    corrected = is_table(a.after)
    parts = [{} for _ in jobs]                                     # the published turns near each place, for a table of corrected turns
    for side, path in enumerate((a.before,) if corrected else (a.before, a.after)):
        for w, grid in closed(each_winding(path)):                         # one winding at a time, all places
            for i, (_, _, plane, half_w, half_h, found, _) in enumerate(jobs):
                part = near_part(grid, plane, half_w, half_h, 260 if corrected else 90)
                if part is not None:
                    lines, _ = traces(part, plane, half_w, half_h)
                    if lines:
                        found[side][w] = lines
                    if corrected:
                        parts[i][w] = part.copy()
    if corrected:
        from ..fit.model import SpiralMap
        z = [j[2].centre[0] for j in jobs]
        turns = CorrectedTurns(a.after, SpiralMap.load(a.fit, a.axis, heights=(min(z) - 600, max(z) + 600)), heights=a.table_heights)
        for (_, _, plane, half_w, half_h, found, unsure), part in zip(jobs, parts):
            for n, (grid, behind) in turns.around(plane.centre, part, np.hypot(half_w + 140, half_h + 60)).items():
                lines, no = traces(grid, plane, half_w, half_h, behind)
                if lines:
                    found[1][n], unsure[1][n] = lines, no
    scan, table = Volume(a.ct, a.level, a.ct_um, keep_mb=a.keep_mb, threads=a.threads), []
    everyone = np.concatenate([m[:, 1:] for m in marks.values()])
    for place, own, plane, half_w, half_h, found, unsure in jobs:
        x, y, h = plane.place(everyone.T)
        near = (np.abs(h) < 4) & (np.abs(x) < half_w) & (np.abs(y) < half_h)
        if own is not None:
            near &= ~(everyone[:, None] == own[None, :, 1:]).all(2).any(1)
        image = slice_of(scan, plane, half_w, half_h, 1200)
        title = f"PHercParis4, slice through the wall of the scroll, height {plane.centre[0] * FIT_UM / 1000:.0f} mm" + (f", people's line {place['line']}" if own is not None else "")
        counts, words = draw(image, found, plane, (own, np.stack([x[near], y[near]], 1)), half_w, half_h, a.names, title, Path(a.out) / f"cut_{place['name']}.png",
                      unsure=unsure)
        row = dict(place=place["name"], zyx=[round(float(v), 1) for v in plane.centre])
        if own is not None:
            row.update(marks=len(own), people=int(round(np.ptp(own[:, 0]))), caption=" ".join(words))
            row.update({side: dict(turns=n, marks_with_a_turn=hits) for side, (n, hits) in zip(("before", "after"), counts)})
        table.append(row)
        print(table[-1], flush=True)
    (Path(a.out) / "cut.json").write_text(json.dumps(dict(names=a.names, places=table), indent=1), "utf-8")


if __name__ == "__main__":
    main()
