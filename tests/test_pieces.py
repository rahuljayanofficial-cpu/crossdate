"""Hand-checked pieces on an invented spiral: they are followed from cell to cell, round their holes, and half of them can be held back for the judge."""
import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import tifffile

from crossdate.judge import sample_pieces as S
from crossdate.judge.axis import Axis
from crossdate.judge.pieces import Pieces
from crossdate.number import pieces as P

MIDDLE, SPACING = 1500.0, 15.0
AXIS = Axis([0, 5000], [MIDDLE, MIDDLE], [MIDDLE, MIDDLE])


def piece(start, end, z=1000.0, high=160.0, holes=()):
    """A piece of the spiral from winding `start` to `end` with a point every 8 voxels or so. holes: (from row, to row, from winding, to winding)"""
    along, h = np.meshgrid(np.arange(start, end, 8 / (2 * np.pi * SPACING * start)), z + np.arange(0, high, 8.0))
    a, r = 2 * np.pi * along, SPACING * along
    grid = np.stack([h, MIDDLE + r * np.sin(a), MIDDLE + r * np.cos(a)], -1).astype(np.float32)
    for top, bottom, left, right in holes:
        grid[top:bottom][(along[top:bottom] > left) & (along[top:bottom] < right)] = np.nan
    return grid, along


def test_a_piece_is_followed_round_its_holes_and_comes_apart_where_nothing_joins_it():
    grid, along = piece(30.2, 32.4, holes=[(3, 20, 30.6, 31.5)])                               # nine tenths of a turn are missing, but for three rows
    m = S.Mesh(grid, AXIS)
    off = (m.angle - along)[m.valid]
    assert m.part.max() == 0 and np.abs(off - np.round(off[0])).max() < 1e-3                   # the same whole number everywhere
    grid, along = piece(30.2, 32.4, holes=[(0, 20, 30.6, 31.5)])
    m = S.Mesh(grid, AXIS)
    assert m.part.max() == 1
    for k in range(2):
        off = (m.angle - along)[m.part == k]
        assert np.abs(off - np.round(off[0])).max() < 1e-3


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """What sample_pieces writes for four invented pieces: `kept` is held back, `used` isn't and lies on the end of it; `far` stands alone; `broken` has two parts"""
    d = tmp_path_factory.mktemp("pieces")
    lot = lambda grid: S.Mesh(grid, AXIS).lot()
    for z in np.arange(500.0, 4000.0, 220.0):                                                  # a height where the lots fall like this
        grids = dict(kept=piece(30.10, 30.40, z)[0], used=piece(30.38, 30.60, z)[0])
        if lot(grids["kept"]) and not lot(grids["used"]):
            break
    grids |= dict(far=piece(50.10, 50.40, z)[0], broken=piece(70.2, 72.4, z, holes=[(0, 20, 70.6, 71.5)])[0])
    made, patch = {}, pytest.MonkeyPatch()
    for name, g in grids.items():
        for k, a in enumerate("zyx"):
            b = io.BytesIO()
            tifffile.imwrite(b, np.nan_to_num(g[..., k], nan=-1.0))
            made[f"{S.DATASET}verified_patches/{name}/{a}.tif"] = b.getvalue()
    made[S.DATASET + "umbilicus.json"] = b'{"control_points": [{"z": 0, "y": 1500, "x": 1500}, {"z": 5000, "y": 1500, "x": 1500}]}'
    patch.setattr(S, "fetch", made.__getitem__)
    patch.setattr(S, "list_pieces", lambda limit: sorted(grids))
    patch.setattr(S, "ProcessPoolExecutor", ThreadPoolExecutor)
    S.build(d / "pieces.npz", spacing=24, workers=1, threads=2, for_number=d / "quarter.npz", blocks=True)
    S.build(d / "listed.npz", spacing=24, workers=1, threads=2)                                # with the halves of the list, on which none of these names stands
    patch.undo()
    return d, lot(grids["far"]), grids


def test_every_part_is_a_piece_of_its_own_with_its_angles_followed(files):
    d, *_ = files
    with np.load(d / "pieces.npz") as f:
        assert f["name"].tolist() == ["broken", "broken", "far", "kept", "used"] and len(np.unique(f["piece"])) == 5
    for name in ("pieces", "quarter"):
        with np.load(d / f"{name}.npz") as f:
            zyx, angle, number = (f[k] for k in ("zyx", "angle", "piece"))
        winding = np.hypot(zyx[:, 1] - MIDDLE, zyx[:, 2] - MIDDLE) / SPACING
        for k in np.unique(number):
            off = (winding - angle)[number == k]
            assert np.abs(off - np.round(off[0])).max() < 0.02
            assert np.ptp(angle[number == k]) == pytest.approx(np.ptp(winding[number == k]), abs=0.02)


def test_one_point_in_four_of_the_thinned_meshes_goes_to_the_numbering(files):
    """The draw can be made again: by name, row by row, on meshes with about 20 voxels from point to point"""
    d, _, grids = files
    thin = []
    for name in sorted(grids):
        g = grids[name][::2, ::2]                                                              # a point every 8 voxels, and 20 / 8 is rounded to 2
        thin.append(g[np.isfinite(g).all(-1)])
    lot = np.random.default_rng(0).random(sum(map(len, thin)))
    with np.load(d / "quarter.npz") as f:
        np.testing.assert_allclose(f["zyx"], np.concatenate(thin)[lot < 0.25], atol=0.04)
        np.testing.assert_array_equal(f["few"], (lot < 0.05)[lot < 0.25])
        assert f["name"].tolist() == ["broken", "broken", "far", "kept", "used"] and f["few"].any()


def test_the_half_on_the_list():
    names = S.on_the_list()
    assert len(names) == 11_643 and all(n == n.strip() and n for n in names)               # of 22,563


def test_the_half_held_back_is_judged_only_away_from_the_other(files):
    d, far_is_back, _ = files
    with np.load(d / "listed.npz") as f:
        assert not f["held_back"].any()
    with np.load(d / "quarter.npz") as f:
        names, back = f["name"][f["piece"]], f["held_back"]
    assert back[names == "kept"].all() and not back[names == "used"].any() and (back[names == "far"] == far_is_back).all()
    for name in ("pieces",):
        with np.load(d / f"{name}.npz") as f, np.load(d / "pieces.npz") as g:
            zyx, back, names = f["zyx"], f["held_back"], g["name"][f["piece"]]
        winding, kept = np.hypot(zyx[:, 1] - MIDDLE, zyx[:, 2] - MIDDLE) / SPACING, names == "kept"
        near = winding > 30.38 - 24 / (2 * np.pi * SPACING * 30)                               # `used` begins at winding 30.38
        assert back[kept & ~near].all() and not back[kept & (winding > 30.38)].any() and not back[names == "used"].any()


def test_both_sides_read_their_half(files):
    d, *_ = files

    class Fit:                                                                                 # the invented spiral itself
        def to_spiral(self, zyx):
            return np.asarray(zyx, float)

        def number(self, zyx):
            turn = np.arctan2(zyx[:, 1] - MIDDLE, zyx[:, 2] - MIDDLE) / (2 * np.pi) % 1
            return np.hypot(zyx[:, 1] - MIDDLE, zyx[:, 2] - MIDDLE) / SPACING - turn, turn
    every, some = (P.read(d / "quarter.npz", Fit(), hold_back=k) for k in (False, True))
    with np.load(d / "quarter.npz") as f:
        winding = np.hypot(f["zyx"][:, 1] - MIDDLE, f["zyx"][:, 2] - MIDDLE) / SPACING - f["angle"] % 1
        there = f["few"] | (winding > 57.5)                                                    # on the turns that are known already only a few
        assert len(every.winding) == there.sum() < len(there) and len(some.winding) == (there & ~f["held_back"]).sum()
        assert not np.isin(some.piece, f["piece"][f["held_back"]]).any()
    for k in np.unique(every.piece):                                                           # turn + turns passed goes with the winding
        off = (np.round(every.winding) - every.turns)[every.piece == k]
        assert (off == off[0]).all()
    for read, name in ((Pieces.read, "pieces"),):
        with np.load(d / f"{name}.npz") as f:
            assert len(read(d / f"{name}.npz", AXIS, held_back=True).zyx) == int(f["held_back"].sum()) < len(read(d / f"{name}.npz", AXIS).zyx)
