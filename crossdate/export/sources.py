"""The windings of an unrolling, one after the other, whatever it is stored in.

    a compact .npz or a folder with one tifxyz folder per winding      read by crossdate.surface
    one tifxyz mesh with all windings side by side                     the published generation 19, or the fit's combined preview
    a fit (the team's checkpoint .ckpt, or its numbers as .npz)        sampled as villa's save_mesh does

Every reader yields (winding, grid), grid as in crossdate.surface: float32 [3, rows, columns] as z, y, x, NaN = no point.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile

from ..surface import Surface


def iter_windings(source, windings=None, *, axis=None, step: float = 20.0, heights=None, like=None, fit=None):
    """(winding, grid) of any source, see above. `axis` is villa's umbilicus.json; `heights` limits a fit to these voxels in z;
    `fit` is the fit that one mesh with all windings was made with, it knows the seams exactly.

    `like` is another source of the same kind whose grid this one shall share, so that the two can be compared point by point:
    the seams of one mesh are then those of `like`, and the turns of a fit are sampled at the places where `like` has them.
    """
    if not isinstance(source, (str, Path)):                                     # a stream of (winding, grid) already
        yield from source
        return
    path = Path(source)
    if is_fit(path):
        if windings is None:
            raise ValueError("a fit needs --windings")
        dr = None if like is None or not is_fit(like) else load_fit(like, axis, heights).dr
        yield from fit_windings(load_fit(path, axis, heights), windings, step=step, heights=heights, dr=dr)
    elif path.suffix == ".npz":
        surface = Surface.load(path, windings)
        for w in surface.windings():
            yield w, surface.grid(w)
    elif (path / "x.tif").exists():
        yield from mesh_windings(path, windings, axis=axis, fit=fit, like=like if like is not None and (Path(like) / "x.tif").exists() else None)
    else:
        for w in _numbered(path, windings):
            yield w, Surface.load(path, [w]).grid(w)


def winding_numbers(source) -> list[int]:
    """The windings that a mesh holds, ascending; [] if the source doesn't say (a fit, or a stream of grids)"""
    if not isinstance(source, (str, Path)) or is_fit(source) or is_table(source):
        return []
    path = Path(source)
    if path.suffix == ".npz":
        with np.load(path) as f:
            return sorted(f["winding"].tolist())
    return sorted(boxes(json.loads((path / "meta.json").read_text("utf-8")))) if (path / "x.tif").exists() else _numbered(path, None)


def is_fit(path) -> bool:
    if Path(path).suffix != ".npz":
        return Path(path).suffix in (".ckpt", ".pt", ".pth")
    with np.load(path) as f:
        return "xyz" not in f.files and "place" not in f.files


def is_table(path) -> bool:
    """A recount: a table of turns, see crossdate.export.turns"""
    if Path(path).suffix != ".npz":
        return False
    with np.load(path) as f:
        return "place" in f.files


def load_fit(path, axis, heights=None, base=None):
    """The map of a fit, from its numbers (.npz) or from the team's own checkpoint (then torch is needed to read it). A file with
    nothing but gaps, as crossdate.fit.parent saves it, changes `base`, the fit it was made from."""
    if hasattr(path, "to_spiral"):                                              # it is one already
        return path
    from ..fit.model import FINE, GAPS, SpiralMap
    if Path(path).suffix == ".npz":
        with np.load(path) as f:
            if FINE not in f.files:
                if base is None:
                    raise ValueError(f"{path} holds only changes to a fit: say with --base-fit to which one")
                return _with_gaps(base, f[GAPS][0, 0], int(f[GAPS + ".first_row"]), int(f[GAPS + ".rows"]))
    if axis is None:
        raise ValueError("a fit needs --axis, villa's umbilicus.json")
    keys = {} if heights is None else {"heights": heights}
    if Path(path).suffix == ".npz":
        return SpiralMap.load(path, axis, **keys)
    checkpoint = _checkpoint(path)
    arrays = {k: v.numpy() for k, v in checkpoint["spiral_and_transform"].items()}
    arrays.update({k: int(checkpoint[k]) for k in ("z_begin", "z_end")})
    axis = axis if not isinstance(axis, (str, Path)) else np.column_stack(read_axis(axis))
    return SpiralMap(arrays, axis, **keys)


def _plain_numbers() -> list:
    """What a checkpoint may hold besides tensors: numpy's arrays of numbers and text, no objects"""
    m = np._core.multiarray
    kinds = {type(np.dtype(k)) for k in ("?", *np.typecodes["AllInteger"], *np.typecodes["AllFloat"], "U1", "S1")}
    makers = [(getattr(m, n), f"{p}.multiarray.{n}") for n in ("scalar", "_reconstruct") for p in ("numpy.core", "numpy._core")]
    return [np.dtype, np.ndarray, *kinds, *makers]


def _checkpoint(path) -> dict:
    """A checkpoint read as plain numbers, never as a program"""
    import torch
    with torch.serialization.safe_globals(_plain_numbers()):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _with_gaps(fit, gaps: np.ndarray, first: int, rows: int):
    """The fit with these gap numbers in their rows [first, first + len(gaps)) of the whole grid"""
    if rows != fit.gap_rows or gaps.shape[1] != fit.gaps.shape[1]:
        raise ValueError("these gaps belong to a fit with another grid")
    out = fit.gaps.copy()
    a, b = max(first, fit.gap_first), min(first + len(gaps), fit.gap_first + len(out))
    out[a - fit.gap_first:b - fit.gap_first] = gaps[a - first:b - first]
    return fit.with_gaps(out)


def _numbered(path: Path, windings):
    from ..surface import _NAME
    there = {int(m.group(1)) for d in path.iterdir() if (d / "x.tif").exists() and (m := _NAME.search(d.name))}
    return sorted(there if windings is None else there & {int(w) for w in windings})


# ---- one mesh with all windings side by side

def boxes(meta: dict) -> dict[int, tuple[int, int]]:
    """Columns [begin, end) of every winding in a mesh that holds them all: `winding_bounds` of the published generation 19, or
    `winding_column_ranges` with `component_winding_ids` of the fit's own preview."""
    if "winding_bounds" in meta:
        return {int(b["winding"]): (int(b["column_begin"]), int(b["column_end"])) for b in meta["winding_bounds"]}
    if "winding_column_ranges" in meta:
        return {int(w): (int(a), int(b)) for w, (a, b) in zip(meta["component_winding_ids"], meta["winding_column_ranges"])}
    raise ValueError("this mesh doesn't say which columns belong to which winding")


def places(folder) -> dict[int, tuple[int, int]]:
    """Row and column of the published grid at which every winding of one mesh begins; empty if `folder` isn't such a mesh. A piece cut
    out of the published mesh says with `published_grid_offset` [row, column] where it was."""
    meta = Path(folder) / "meta.json" if isinstance(folder, (str, Path)) else None
    if meta is None or not (Path(folder) / "x.tif").exists():
        return {}
    m = json.loads(meta.read_text("utf-8"))
    row, column = m.get("published_grid_offset", (0, 0))
    return {w: (row, column + begin) for w, (begin, _) in boxes(m).items()} if "winding_bounds" in m else {}


def read_axis(axis):
    """villa's umbilicus.json, or [[z, y, x], ...], as heights and [y, x]"""
    if isinstance(axis, (str, Path)):
        axis = [(p["z"], p["y"], p["x"]) for p in json.loads(Path(axis).read_text("utf-8"))["control_points"]]
    p = np.array(sorted(map(tuple, axis)), float)
    return p[:, 0], p[:, 1:]


def mesh_windings(folder, windings=None, *, axis=None, fit=None, like=None):
    """Cut one mesh with all windings into windings; every point goes to exactly one of them, all rows are kept.

    The published boxes of neighbours overlap by 5 to 69 columns, because the seam between two turns runs a little askew through the
    grid. Inside the overlap the seam is where the turn starts again at 0: in the spiral of the fit the mesh was made with, if `fit`
    is given; else about the axis (the +x direction); without an axis it is the middle of the overlap. `like` is a mesh on the same
    grid that gives the seams instead of this one.
    """
    folder = Path(folder)
    box = boxes(json.loads((folder / "meta.json").read_text("utf-8")))
    images = [_image(folder / f"{a}.tif") for a in "zyx"]
    guide = images if like is None else [_image(Path(like) / f"{a}.tif") for a in "zyx"]
    if guide[0].shape != images[0].shape:
        raise ValueError(f"the two meshes differ in size: {images[0].shape} and {guide[0].shape}")

    def outside(a, b):
        part = np.stack([np.asarray(i[:, a:b], np.float64) for i in guide])
        part[:, (part == -1).all(0)] = np.nan
        return _outside(part, turn_of)

    turn_of = _turn_about(axis) if fit is None and axis is not None else None if fit is None else lambda p: fit.number(fit.to_spiral(p))[1]
    for w in sorted(box if windings is None else {int(w) for w in windings} & set(box)):
        begin, end = box[w]
        grid = np.stack([np.asarray(i[:, begin:end], np.float32) for i in images])
        grid[:, ~((grid != -1).any(0) & np.isfinite(grid).all(0))] = np.nan
        outer, inner = box.get(w + 1), box.get(w - 1)
        if outer and outer[1] > begin:                                          # columns shared with the next winding outward
            grid[:, :, : outer[1] - begin][:, outside(begin, outer[1])] = np.nan
        if inner and inner[0] < end:                                            # and with the next one inward
            grid[:, :, inner[0] - end :][:, ~outside(inner[0], end)] = np.nan
        yield w, grid


def _image(path):
    with tifffile.TiffFile(path) as f:
        plain = f.pages[0].is_memmappable
    return tifffile.memmap(path, mode="r") if plain else tifffile.imread(path)


def _turn_about(axis):
    heights, centre = read_axis(axis)

    def turn(points):
        cy, cx = (np.interp(points[:, 0], heights, centre[:, k]) for k in (0, 1))
        return np.arctan2(points[:, 1] - cy, points[:, 2] - cx) / (2 * np.pi) % 1
    return turn


def _outside(part: np.ndarray, turn_of) -> np.ndarray:
    """Which points of an overlap [3, rows, columns] belong to the outer one of its two windings (bool [rows, columns])"""
    if turn_of is None:
        return np.broadcast_to(np.arange(part.shape[2]) < part.shape[2] // 2, part.shape[1:])
    past = np.isfinite(part).all(0)
    past[past] = turn_of(part[:, past].T) > 0.5                                 # the turn falls along the columns: 0 is followed by the inner winding's end
    return ~np.logical_or.accumulate(past, axis=1)


# ---- a fit

def fit_windings(fit, windings, *, step: float = 20.0, heights=None, margin: float = 160.0, dr: float | None = None):
    """Sample the surface of a fit as villa's save_mesh does: rows `step` voxels apart in the spiral's height, columns `step` voxels
    apart along the ideal turn, points outside the fitted heights left out. `fit` needs dr, z_range and surface(winding, turn, height).
    `dr` is the sheet distance that sets the columns, if it is not the fit's own: two fits sampled with the same one share a grid."""
    low, high = fit.z_range
    rows = np.arange(low - margin, high + margin, step)
    if heights is not None:
        low, high = max(low, heights[0]), min(high, heights[1])
        rows = rows[(rows > low - 2 * margin) & (rows < high + 2 * margin)]
    for w in sorted(windings):
        turn = np.arange(0, 2 * np.pi, step / (w + 0.5) / (dr or fit.dr)) / (2 * np.pi)
        p = np.asarray(fit.surface(float(w), turn[None, :], rows[:, None]), np.float32).reshape(len(rows), len(turn), 3)
        p[(p[..., 0] < low) | (p[..., 0] >= high)] = np.nan
        if np.isfinite(p).all(-1).any():
            yield int(w), np.moveaxis(p, -1, 0)
