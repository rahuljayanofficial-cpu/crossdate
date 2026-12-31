"""The picture programs on an invented scroll: a round spiral of sheets, a scan of it, and two unrollings, one of which leaves out a turn."""
import json
import shutil

import numpy as np
import pytest
import tifffile

from crossdate.pictures import cut, flat, outer, places, turns
from crossdate.pictures.__main__ import main as pictures
from crossdate.pictures.scan import Volume
from crossdate.pictures.shape import BETWEEN, NOTHING, ON, UNKNOWN, Axis, by_angle, by_height, closed, closest, each_winding, shares, sheet_state

STEP, FIRST, CENTRE = 14.0, 64, (100.0, 100.0)                    # voxels between two sheets, first winding, axis y and x
HEIGHT, SIZE, INNER = 64, 200, 40.0


def radius(turn):
    """The sheets of the scroll: turn = winding + angle."""
    return INNER + (turn - FIRST) * STEP


def wrong(turn):
    """An unrolling that follows the sheets for one and a half turns and then slips outwards by one sheet within half a turn."""
    return radius(turn) + STEP * np.clip((turn - FIRST - 1.5) * 2, 0, 1)


def write_unrolling(folder, shape, last, flip=False):
    for w in range(FIRST, last + 1):
        t = w + np.arange(0, 1.0001, 1 / 120)
        z, t = np.meshgrid(np.arange(0.0, HEIGHT, 4), t, indexing="ij")
        r, a = shape(t), 2 * np.pi * t
        grid = [z, CENTRE[0] + r * np.sin(a), CENTRE[1] + r * np.cos(a)]
        d = folder / f"w{w:03d}"
        d.mkdir(parents=True)
        for n, v in zip("zyx", grid):
            tifffile.imwrite(d / f"{n}.tif", (v[::-1, ::-1] if flip else v).astype(np.float32))
    return folder


def write_zarr(folder, volume, chunk=32):
    """A plain zarr of format 2; empty chunks are left out, as in the bucket."""
    d = folder / "0"
    d.mkdir(parents=True)
    (d / ".zarray").write_text(json.dumps(dict(zarr_format=2, shape=volume.shape, chunks=[chunk] * 3, dtype="|u1", compressor=None,
                                               fill_value=0, order="C", filters=None, dimension_separator="/")))
    for z in range(0, volume.shape[0], chunk):
        for y in range(0, volume.shape[1], chunk):
            for x in range(0, volume.shape[2], chunk):
                part = np.zeros((chunk,) * 3, np.uint8)
                v = volume[z:z + chunk, y:y + chunk, x:x + chunk]
                part[tuple(map(slice, v.shape))] = v
                if part.any():
                    f = d / str(z // chunk) / str(y // chunk) / str(x // chunk)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(part.tobytes())
    return folder


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("scroll")
    y, x = np.meshgrid(np.arange(SIZE) - CENTRE[0], np.arange(SIZE) - CENTRE[1], indexing="ij")
    turn = (np.hypot(y, x) - INNER) / STEP + FIRST
    off = (turn - np.arctan2(y, x) / (2 * np.pi) + 0.5) % 1 - 0.5  # distance to the next sheet in turns
    inside = (turn > FIRST - 0.5) & (turn < FIRST + 4.3)
    fibres = 1 + 0.25 * np.sin(np.arange(HEIGHT) * 0.9)[:, None, None]
    scan = np.where(inside, np.where(np.abs(off) * STEP < 3, 150, 12), 0) * fibres
    sheets = np.where(inside & (np.abs(off) * STEP < 1.2), 255, 0)[None].repeat(HEIGHT, 0)
    marks = {k: float(v) for k, v in zip("zyx", (30, 100, 100))}
    along = [dict(p=[CENTRE[1] + radius(FIRST + n + 0.25) * np.cos(np.pi / 2), CENTRE[0] + radius(FIRST + n + 0.25), 30.0], wind_a=float(n)) for n in range(4)]
    (d / "umbilicus.json").write_text(json.dumps(dict(control_points=[dict(marks, z=0), dict(marks, z=60)])))
    (d / "marks.json").write_text(json.dumps(dict(collections={"7": dict(points=dict(enumerate(along)))})))
    write_zarr(d / "scan.zarr", scan.astype(np.uint8))
    write_zarr(d / "sheets.zarr", sheets.astype(np.uint8))
    write_unrolling(d / "right", radius, FIRST + 3, flip=True)
    write_unrolling(d / "wrong", wrong, FIRST + 2)
    return d


def test_reader_gives_the_voxels(world):
    v = Volume(world / "scan.zarr", 0, voxel_um=9.6)
    box = v.box((3, 90, 130), (9, 101, 170))
    q = np.stack(np.meshgrid(np.arange(3, 9), np.arange(90, 101), np.arange(130, 170), indexing="ij")).astype(float)
    np.testing.assert_allclose(v.at(q), box, atol=1e-3)
    assert np.isnan(v.at(np.array([[5.0], [-3.0], [5.0]]))).all()
    half = Volume(world / "scan.zarr", 0, voxel_um=4.8)           # the same file seen as a scan twice as fine
    assert half.at(np.array([[2.0], [50.0], [70.0]]))[0] == pytest.approx(v.at(np.array([[4.5], [100.5], [140.5]]))[0], abs=1e-3)


def test_turns_at_heights_and_angles(world):
    axis = Axis.load(world / "umbilicus.json")
    for side in ("right", "wrong"):
        grid = cut.each_winding(world / side, [FIRST])
        g = next(iter(grid))[1]
        p = by_angle(g, axis, np.array([10.0, 30.0]), np.array([0.1, 0.5, 0.9]))
        np.testing.assert_allclose(np.hypot(p[1] - 100, p[2] - 100), [[radius(FIRST + a) for a in (0.1, 0.5, 0.9)]] * 2, atol=0.05)
    assert np.isnan(by_height(g, np.array([-5.0, 500.0]))).all()
    d, q = closest(g, (30.0, 100 + radius(FIRST + 0.25) + 3, 100.0))
    assert d == pytest.approx(3, abs=0.2) and q[0] == pytest.approx(30, abs=1)


def test_steps_between_marks(world, tmp_path):
    marks = places.load_marks(world / "marks.json")
    out = tmp_path / "p"
    cut.main([str(world / "wrong"), str(world / "right"), "--line", "7", "--marks", str(world / "marks.json"), "--axis", str(world / "umbilicus.json"),
              "--ct", str(world / "scan.zarr"), "--ct-um", "9.6", "--level", "0", "--size", "0.6", "0.6", "--out", str(out)])
    row = json.loads((out / "cut.json").read_text())["places"][0]
    assert (row["people"], row["before"]["turns"], row["after"]["turns"]) == (3, 2, 3) and len(marks) == 1
    assert (row["marks"], row["before"]["marks_with_a_turn"], row["after"]["marks_with_a_turn"]) == (4, 3, 4)
    assert (out / "cut_line_7.png").stat().st_size > 10000


class SimpleFit:
    """Stands for the fit behind the wrong unrolling: its number at a point is linear between its turns, but bends near one place. Its heights
    are 40 voxels above those of the scan."""

    def to_spiral(self, points):
        return points + [40.0, 0, 0]

    def number(self, points):
        points = points - [40.0, 0, 0]
        r, a = np.hypot(*(points[:, 1:] - CENTRE).T), np.arctan2(points[:, 1] - CENTRE[0], points[:, 2] - CENTRE[1]) / (2 * np.pi) % 1
        w = np.array([np.interp(q, wrong(np.arange(60, 72) + t), np.arange(60, 72)) for q, t in zip(r, a)])
        near = np.linalg.norm(points - [30, 100 + radius(FIRST + 1.25), 100], axis=1) < 5
        return np.where(near, w + 0.6, w), a


def test_corrected_turns_from_a_table(world, tmp_path, monkeypatch):
    """The published surface slips by one sheet; the table says where the true turns lie between its turns, and the picture has them back. Below
    height 55 in the fit the table moves nothing, so that it only helps a reader who asks at the right height."""
    from crossdate.fit import model
    numbers, angles = np.arange(FIRST, FIRST + 4), (np.arange(90) + 0.5) / 90
    place = np.stack([[np.interp(radius(n + a), wrong(np.arange(60, 72) + a), np.arange(60, 72)) for a in angles] for n in numbers])
    place = np.where(np.arange(-20, 101, 10) > 55, place[..., None], numbers[:, None, None]).astype(np.float32)
    monkeypatch.setattr(model.SpiralMap, "load", lambda *a, **k: SimpleFit())
    write_unrolling(tmp_path / "longer", wrong, FIRST + 4)
    found = {}
    for heights in ("fit", "scan"):
        np.savez(tmp_path / "turns.npz", place=place, seen=np.ones(place.shape, np.float32), first=FIRST, z0=-20.0, dz=10.0, heights=heights)
        cut.main([str(tmp_path / "longer"), str(tmp_path / "turns.npz"), "--fit", "none", "--line", "7", "--marks", str(world / "marks.json"), "--axis",
                  str(world / "umbilicus.json"), "--ct", str(world / "scan.zarr"), "--ct-um", "9.6", "--level", "0", "--size", "0.6", "0.6", "--out", str(tmp_path)])
        found[heights] = json.loads((tmp_path / "cut.json").read_text())["places"][0]
    row = found["fit"]
    assert (row["people"], row["before"]["turns"], row["after"]["turns"]) == (3, 2, 3)
    assert (row["before"]["marks_with_a_turn"], row["after"]["marks_with_a_turn"]) == (3, 4)
    assert row["caption"] == "before has 2 turns where people count 3 sheets. after has 3, on all of the 4 marked sheets."
    assert found["scan"]["after"] == row["before"]
    np.savez(tmp_path / "silent.npz", place=place, first=FIRST, z0=-20.0, dz=10.0)                 # doesn't say whose heights
    assert turns.CorrectedTurns(tmp_path / "silent.npz", SimpleFit(), heights="fit").table.heights == "fit"


def test_a_winding_goes_on_to_the_next(world):
    """The columns are shared out among the windings; without the cell between two of them a line would miss the turn there."""
    for flipped in (True, False):                                  # "right" is written from the end of each winding to its start
        parts = [(w, g[:, :, 1:] if flipped else g[:, :, ::-1][:, :, :-1]) for w, g in each_winding(world / "right")]
        for (w, g), (_, more) in zip(parts, closed(iter(parts))):
            assert more.shape[2] == g.shape[2] + (w < 67)
            step = np.linalg.norm(np.diff(more, axis=2), axis=0)
            assert step.min() > 0 and step.max() < 1.5 * np.median(step)


def test_captions_say_when_ours_is_wrong():
    names = ("The official unrolling", "Ours")
    say = lambda *numbers: " ".join(cut.caption(*numbers, names))
    assert say(3, 4, (3, 3), (4, 4)) == "Ours is wrong here: 4 turns where people count 3 sheets. The official unrolling has 3."
    assert say(8, 9, (5, 6), (8, 6)) == "The official unrolling has 5 turns where people count 8 sheets. Ours has 8, on 6 of the 9 marked sheets."
    assert say(5, 6, (4, 5), (6, 5)).startswith("Both are wrong here")


def test_rule_for_places(world, tmp_path):
    pictures(["places", str(world / "right"), "--marks", str(world / "marks.json"), "--axis", str(world / "umbilicus.json"), "--out", str(tmp_path / "p.json"), "--least", "2"])
    got = json.loads((tmp_path / "p.json").read_text())
    assert got["lines"] == [7] and got["places"][0]["zyx"][0] == 30.0


def test_places_of_some_heights_only(world, tmp_path):
    where = [str(world / "right"), "--marks", str(world / "marks.json"), "--axis", str(world / "umbilicus.json"), "--out", str(tmp_path / "p.json"), "--least", "2"]
    places.main([*where, "--heights", "30", "31"])
    assert len(json.loads((tmp_path / "p.json").read_text())["places"]) == 1
    with pytest.raises(SystemExit, match="no place of the rule"):
        places.main([*where, "--heights", "31", "40"])


def test_on_a_sheet_or_between(world):
    axis, sheets = Axis.load(world / "umbilicus.json"), Volume(world / "sheets.zarr", 0, voxel_um=9.6)
    a = 2 * np.pi * np.linspace(0.05, 0.95, 30)
    r = radius(FIRST + 1 + a / (2 * np.pi))
    out = np.stack([0 * a, np.sin(a), np.cos(a)])
    at = lambda r: np.stack([0 * a + 30, CENTRE[0] + r * np.sin(a), CENTRE[1] + r * np.cos(a)])
    assert (sheet_state(sheets, at(r), out) == ON).all()
    assert (sheet_state(sheets, at(r + STEP / 2), out) == BETWEEN).mean() > 0.9
    assert (sheet_state(sheets, at(r + STEP * 6), out) == UNKNOWN).all()


def test_map_and_flat_place_see_the_fault(world, tmp_path):
    common = ["--axis", str(world / "umbilicus.json"), "--sheets", str(world / "sheets.zarr")]
    outer.main([str(world / "wrong"), str(world / "right"), *common, "--windings", "64", "66", "--heights", "0.05", "0.55", "--cell", "0.03", "--lines", "3", "--out", str(tmp_path / "map.png")])
    got = json.loads((tmp_path / "map.json").read_text())
    assert got["after"]["on"] > 0.95 and got["before"]["on"] < 0.93
    assert got["after"]["windings"] == [64, 67] and got["before"]["windings"] == [64, 66]            # one turn more on the same papyrus
    assert abs(got["after"]["cm2"] / got["before"]["cm2"] - 1) < 0.12
    assert 0.2 < got["after"]["anywhere"] < 0.6
    assert got["before"]["by_winding"]["64"]["on"] > 0.95 and got["before"]["by_winding"]["65"]["on"] < 0.8
    assert got["before"]["by_winding"]["66"]["on"] > 0.95         # past the fault the wrong turn lies on a sheet again: the next one
    a = 1.75
    where = [30.0, CENTRE[0] + wrong(FIRST + a) * np.sin(2 * np.pi * a), CENTRE[1] + wrong(FIRST + a) * np.cos(2 * np.pi * a)]
    flat.main([str(world / "wrong"), str(world / "right"), *common, "--ct", str(world / "scan.zarr"), "--ct-um", "9.6", "--level", "0", "--marks", str(world / "marks.json"),
               "--at", *map(str, where), "--size", "0.4", "--pixels", "60", "--out", str(tmp_path)])
    row = json.loads((tmp_path / "flat.json").read_text())["places"][0]
    assert row["after"]["on"] > 0.9 and row["before"]["on"] < 0.8


def test_holes_and_chance_are_told():
    state = np.array([[ON, ON, BETWEEN, NOTHING], [ON, UNKNOWN, NOTHING, NOTHING]])
    assert shares(state) == dict(on=0.375, between=0.125, unknown=0.125, nothing=0.375)
    assert shares(state, anywhere=np.full(state.shape, 0.4))["anywhere"] == 0.25          # with the same holes


def test_a_hole_in_a_winding_weighs_what_it_would_cover(world, tmp_path):
    (tmp_path / "holes").mkdir()
    for w in range(64, 68):
        shutil.copytree(world / "right" / f"w{w:03d}", tmp_path / "holes" / f"w{w:03d}")
    for n in "zyx":
        v = tifffile.imread(tmp_path / "holes" / "w066" / f"{n}.tif")
        v[:, 30:90] = np.nan
        tifffile.imwrite(tmp_path / "holes" / "w066" / f"{n}.tif", v)
    axis, heights = Axis.load(world / "umbilicus.json"), np.arange(8.0, 52.0, 4)
    whole, _ = outer.lay_out(world / "right", axis, [66], heights, 4.0)
    part, _ = outer.lay_out(tmp_path / "holes", axis, [66], heights, 4.0)
    gone = ~np.isfinite(part[66][0]).all(0)
    assert 0.4 < gone.mean() < 0.6 and abs(part[66][2].sum() / whole[66][2].sum() - 1) < 0.05


def test_laid_flat_keeps_lengths_across_the_seam(world):
    axis = Axis.load(world / "umbilicus.json")
    point = (32.0, CENTRE[0], CENTRE[1] + radius(FIRST + 2.0))     # where winding 65 ends and 66 begins
    for w in (65, 66):
        p = flat.flatten(world / "right", axis, w, point, size_mm=0.4, step=4.0)
        assert np.isfinite(p).all()
        np.testing.assert_allclose(np.linalg.norm(np.diff(p, axis=2), axis=0), 0.4 * 1000 / 9.6 / 10, rtol=0.03)
