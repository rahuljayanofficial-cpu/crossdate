"""Ink measure on an invented scroll: 24 written sheets, one spiral, ink on the side that faces the axis."""
import json
from functools import lru_cache

import numpy as np

from crossdate.ink.__main__ import area, measure_cubes
from crossdate.ink.measure import Settings, Windings, bands, bundle, by_place, difference, find_axis, pick_cubes, shares, table
from crossdate.ink.volume import Volume, sample
from crossdate.surface import Surface

MID, PITCH, R0 = 470.0, 15.0, 90.0                                # voxels of 9.6 um
AXIS = np.array([[0, MID, MID], [192, MID, MID]])
SMALL = dict(cube=64, rays=10)


class Scroll:
    """Stands in for a published volume; boxes are worked out when asked for. sheets=True: the sheets instead of the ink."""
    scale, name = 1.0, "invented"

    def __init__(self, sheets=False):
        self.sheets = sheets

    def read(self, lo, size):
        z, y, x = np.meshgrid(*(np.arange(n) + k for k, n in zip(lo, size)), indexing="ij")
        r, a = np.hypot(y - MID, x - MID), np.arctan2(y - MID, x - MID) / (2 * np.pi) % 1
        t = (r - R0) / PITCH - a
        n = np.round(t)
        depth, real = (t - n) * PITCH, (n >= 0) & (n < 24)        # voxels outwards from the nearest sheet
        if self.sheets:
            return np.where((np.abs(depth) < 1.6) & real, 255, 0).astype(np.uint8)
        letters = np.sin(z / 5.0) * np.sin((a + n) * R0) > 0.2
        noise = np.random.default_rng(int(sum(lo))).random(z.shape) < 0.01
        return np.where((depth > -3.6) & (depth < -0.4) & letters & real, 220, np.where(noise, 150, 0)).astype(np.uint8)


def spiral(turns, sheets=24.0, step=4):
    """An unrolling with this many turns laid over the 24 sheets: with 24 it follows them, with fewer it cuts across."""
    a, z, grids = np.linspace(0, 1, 181), np.arange(0, 192, step, dtype=np.float32), {}
    for w in range(turns):
        r = R0 + PITCH * (w + a) * sheets / turns
        flat = (z[:, None], MID + r * np.sin(2 * np.pi * a), MID + r * np.cos(2 * np.pi * a))
        grids[w + 10] = np.stack([np.broadcast_to(v, (len(z), len(a))) for v in flat]).astype(np.float32)
    return Surface(grids)


@lru_cache
def measured(turns, layer, sheets):
    s, u = Settings(layer=layer, **SMALL), spiral(turns)
    return measure_cubes({"it": u}, Scroll(), pick_cubes(u, 6, (12, 30), s=s), s, AXIS, Scroll(sheets=True) if sheets else None)


def result(turns, layer=(-40.0, 0.0), kind="ink", sheets=False):
    return [bands(v, [(12, 30)], kind, draws=300)[0] for v in measured(turns, layer, sheets).values()]


def test_surface_on_the_sheets_catches_its_ink():
    for kind in ("ink", "strokes"):
        b = result(24, kind=kind)[0]
        assert b["caught"] > 0.75 and b["peak"] > 2.5 and b["peak_range"][0] > 2
        assert abs(b["gap_um"] - PITCH * 9.6) < 6
        assert sum(b["curve"][8:16]) > 0.75 * sum(b["curve"])      # on the inner side, next to the surface


def test_one_turn_too_few_loses_the_peak():
    wrong, sheets = result(22, sheets=True)
    assert wrong["peak"] < 1.4 and sheets["peak"] > 2.5 and sheets["caught"] > 0.7


def test_before_and_after_are_compared_at_the_same_places():
    s, before, after = Settings(**SMALL), spiral(22), spiral(24)
    got = measure_cubes({"before": before, "after": after}, Scroll(), pick_cubes(before, 6, (12, 28), s=s), s, AXIS, Scroll(sheets=True))
    d = difference(got["before", "after"], got["after", "before"], [(12, 28)], "strokes", 300)[0]
    a, b = (bands(got[k], [(12, 28)], "strokes", got["sheets"], 300)[0] for k in ("before", "after"))
    assert d["range"][0] > 1 and a["reached"] < 0.2 and b["reached"] > 0.8 and "%" in table([a, b])


def test_chance_is_what_a_surface_lying_anywhere_catches():
    s, right, got = Settings(cube=64, rays=8), spiral(24), []
    cubes = pick_cubes(right, 3, (12, 28), s=s)
    for f in (0, 0.25, 0.5, 0.75):                                # the same unrolling at four places between two sheets
        g = {}
        for w in right.windings():
            z, y, x = right.grid(w)
            k = 1 + f * PITCH / np.hypot(y - MID, x - MID)
            g[w] = np.stack([z, MID + (y - MID) * k, MID + (x - MID) * k])
        got.append(bands(measure_cubes({"it": Surface(g)}, Scroll(), cubes, s, AXIS)["it"], [(12, 28)], "strokes", draws=50)[0])
    anywhere = np.mean([b["caught"] for b in got])
    assert abs(got[0]["chance"] - anywhere) < 0.08 and abs(anywhere - 40 / (PITCH * 9.6)) < 0.08


def test_a_hole_is_no_improvement():
    s, before = Settings(**SMALL), spiral(22)
    holes = Surface({w: np.where((np.arange(before.grid(w).shape[2]) % 60 < 30) & (w % 2 == 0), np.nan, before.grid(w)).astype(np.float32) for w in before.windings()})
    got = measure_cubes({"before": before, "holes": holes}, Scroll(), pick_cubes(before, 5, (12, 28), s=s), s, AXIS)
    d = difference(got["before", "holes"], got["holes", "before"], [(12, 28)], "strokes", 50)[0]
    assert d["more"] == 0 and area(got["holes"], 12, 28) < 0.8 * area(got["before"], 12, 28)


def test_the_side_matters():
    assert result(24, layer=(0.0, 40.0))[0]["caught"] < 0.25


def test_axis_and_crossings():
    u, s = spiral(24), Settings(**SMALL)
    assert np.abs(find_axis(u)[:, 1:] - MID).max() < 8
    b = bundle((64, 576, 704), AXIS, s)
    c = Windings(u, AXIS).crossings(b)
    want = R0 + PITCH * (c["w"] - 10 + b.angles[c["j"]] / (2 * np.pi) % 1)
    assert len(want) > 500 and np.abs(c["r"] - want).max() < 0.1 and c["cos"].min() > 0.98
    np.testing.assert_allclose(c["inn"], PITCH, atol=0.1)


def test_by_place_takes_the_nearest_number():
    b = bundle((64, 576, 704), AXIS, Settings(**SMALL))
    first = dict(w=np.array([5, 6, 9]), i=np.array([0, 0, 2]), j=np.array([1, 1, 3]), r=np.array([300.0, 315.0, 300.0]), cos=np.array([0.9, 0.8, 0.7]))
    c = dict(w=np.zeros(4, int), i=np.array([0, 0, 0, 2]), j=np.array([1, 1, 2, 3]), r=np.array([303.0, 314.0, 303.0, 500.0]), cos=np.array([np.nan, 1.0, 1.0, 1.0]))
    got = by_place(c, first, b)
    assert got["w"].tolist() == [5, 6] and got["cos"].tolist() == [0.9, 1.0]


def test_sample_is_linear_and_knows_its_border():
    v = sample(np.arange(27, dtype=np.uint8).reshape(3, 3, 3), np.array([[1.0, 1.0, 1.0], [0.5, 0.0, 0.0], [2.5, 0.0, 0.0]], np.float32))
    assert np.allclose(v[:2], [13, 4.5]) and np.isnan(v[2])


def test_volume_reads_boxes_from_a_folder(tmp_path):
    import numcodecs
    a = np.random.default_rng(0).integers(1, 255, (8, 8, 8), np.uint8)
    d = tmp_path / "v.zarr" / "0"
    (d / "0" / "0").mkdir(parents=True)
    (d / ".zarray").write_text(json.dumps(dict(shape=[8, 8, 14], chunks=[8, 8, 8], dtype="|u1", order="C", dimension_separator="/", compressor={"id": "blosc"}, zarr_format=2)))
    (d / "0" / "0" / "0").write_bytes(numcodecs.Blosc().encode(a))
    v = Volume(str(tmp_path / "v.zarr"), 0).read((-1, 2, 3), (6, 4, 16))
    assert v.shape == (6, 4, 16) and (v[0] == 0).all() and (v[1:, :, :5] == a[:5, 2:6, 3:]).all() and (v[:, :, 5:] == 0).all()


def test_shares():
    s, chance, peak = shares(np.array([[1, 2, 4, 2, 1], [1, 1, 1, 1, 1]], float), np.array([10.0, 10.0]))
    assert np.isclose(s[2], 0.25) and np.isclose(chance, (0.1 + 0.15 + 0.25 + 0.15) / 4) and np.isclose(peak, 0.25 / 0.1625)
