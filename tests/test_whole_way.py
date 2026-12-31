"""The whole way on an invented scroll, from one command to the next, through the files that they hand to each other:

    published rays -> recount m7 ────────────┐
    readings along rays -> recount count ──► number solve -> export -> judge -> read back with crossdate.surface

The scroll is one long sheet, wound up thirteen times, pressed a little flat, around an axis that leans. Its formula stands here (`on_sheet`,
`sheet_at`) and uses nothing of the package. The published unrolling is a fit of the same scroll that has jumped over sheet 8 in one part of
the turn and of the height: there every turn from 8 on lies one sheet too far out. What the judge has to find follows from that.
"""
import base64
import csv
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest
import tifffile

from crossdate.export.__main__ import main as export
from crossdate.fit.model import gap_logits
from crossdate.judge.__main__ import main as judge
from crossdate.judge.axis import Axis
from crossdate.judge.sample_pieces import Mesh
from crossdate.number import foreseen, how_sure
from crossdate.number.__main__ import main as number
from crossdate.number.crossings import NONE, Crossings
from crossdate.number.crossings import left_out as rays_left_out
from crossdate.recount import m7
from crossdate.recount import rays as R
from crossdate.recount.__main__ import main as recount
from crossdate.recount.sweep import bundle_offsets
from crossdate.surface import Surface

SPACING, SHEETS, LOW, HIGH = 15.0, 13, 200, 600                            # voxels between sheets; wound sheets; heights
FIRST, SKIPPED, LAST = 5, 8, 12                                            # turns below 5 are taken as right; the sheet left out; the last turn
BOUNDS = ["--first", "2", "--trusted", str(FIRST), "--last", str(LAST + 1)]   # for the numbering
STEPS = ("crossings", "links", "ties", "v3", "graph", "solution", "numbers", "calm", "turns")
BLOCK, FROM, RAMP, RISE = (0.5, 0.8), 360.0, 0.08, 40.0                    # where it is left out: part of the turn, upwards from this height; its borders
SPLIT, UNSEEN = (0.10, 0.14), (0.30, 0.34)                                 # where v3 takes one sheet (10) for two on every third ray, and where m7 misses one (6)
AXIS = [(0.0, 400.0, 440.0), (800.0, 424.0, 424.0)]                        # z, y, x
PRESS = np.array([[0.07, 0.04], [0.04, -0.07]])                            # logarithm of the map that presses the roll flat
_q = np.sqrt(-np.linalg.det(PRESS))
FLAT = np.cosh(_q) * np.eye(2) + np.sinh(_q) / _q * PRESS


def axis(z):
    return np.stack([np.interp(z, [p[0] for p in AXIS], [p[k] for p in AXIS]) for k in (1, 2)], -1)


def on_sheet(sheet, turn, z):
    """The point (z, y, x) of the scroll on a sheet, counted at turn 0, at a part 0 to 1 of the turn"""
    sheet, turn, z = np.broadcast_arrays(np.asarray(sheet, float), np.asarray(turn, float), np.asarray(z, float))
    a = 2 * np.pi * turn
    flat = ((sheet + turn) * SPACING)[..., None] * np.stack([np.sin(a), np.cos(a)], -1)
    return np.concatenate([z[..., None], flat @ FLAT.T + axis(z)], -1)


def sheet_at(points):
    """Which sheet lies at a point (a whole number on the sheets, fractions in between), and at which part of the turn"""
    q = (points[..., 1:] - axis(points[..., 0])) @ np.linalg.inv(FLAT).T
    turn = np.arctan2(q[..., 0], q[..., 1]) / (2 * np.pi) % 1
    return np.hypot(q[..., 0], q[..., 1]) / SPACING - turn, turn


def left_out(turn, z):
    """1 where the published fit has jumped over sheet 8, 0 where it hasn't, in between on the border"""
    beside = np.maximum(np.maximum(BLOCK[0] - turn, turn - BLOCK[1]) / RAMP, 0)
    return np.clip(1 - beside, 0, 1) * np.clip((z - FROM) / RISE + 0.5, 0, 1)


def m7_shows(sheet, turn):
    """Where the surface prediction m7 is over 0: on the sheets, about five voxels thick, but not where it misses one"""
    s = np.round(sheet)
    return (np.abs(sheet - s) < 0.17) & (s > 0.5) & (s < SHEETS + 0.5) & ~((s == 6) & (turn > UNSEEN[0]) & (turn < UNSEEN[1]))


def write_volume(folder, value, size, edge=64, across=11, thick=8):
    """A zarr whose voxels are `size` voxels of the fit wide. value(sheet, turn) -> uint8. The axis leans by a twentieth of a voxel in every layer, so
    `thick` layers are alike"""
    from numcodecs import Zstd
    code = Zstd(1)
    folder.mkdir()
    (folder / ".zarray").write_text(json.dumps(dict(zarr_format=2, shape=[edge * across] * 3, chunks=[edge] * 3, dtype="|u1", order="C",
                                                    fill_value=0, filters=None, compressor=code.get_config())))
    place = lambda k: size * k + (size - 1) / 2
    y, x = place(np.mgrid[:edge * across, :edge * across].astype(float))
    for k in range(LOW // (size * edge) - 1, HIGH // (size * edge) + 2):
        z = place(k * edge + np.arange(thick / 2, edge, thick))
        layers = np.stack([value(*sheet_at(np.stack([np.full(y.shape, h), y, x], -1))) for h in z]).repeat(thick, 0)
        for i, j in np.ndindex(across, across):
            chunk = layers[:, i * edge:(i + 1) * edge, j * edge:(j + 1) * edge]
            if k >= 0 and chunk.any():
                (folder / f"{k}.{i}.{j}").write_bytes(code.encode(np.ascontiguousarray(chunk)))


def cosine(sheet):
    """The lasagna cosine: a wave for every sheet"""
    return (127 + 120 * np.cos(2 * np.pi * sheet)).astype(np.uint8)


def write_fit(path, turns=20):
    """The published fit under the names of a villa checkpoint: its flow puts it up to about two voxels beside the sheets"""
    rng = np.random.default_rng(3)
    index = np.r_[0, np.cumsum(24 + 3 * np.arange(turns))].astype(np.float32)
    rows, top = 40, index[-1]
    place = np.arange(int(top)) * top / (top - 1)                          # every gap number stands for one place along the spiral
    w = np.clip(np.searchsorted(index, place, "right") - 1, 0, turns - 1)
    a = (place - index[w]) / (index[w + 1] - index[w])
    z = np.linspace(LOW - 160, HIGH + 160, rows)
    wide = SPACING * (1 + left_out(a[None], z[:, None]) * (w == SKIPPED - 1))      # the gap before turn 8 holds a whole sheet
    d = {"dr_per_winding_logit": np.log(np.expm1(SPACING - 2.5)) / 12, "linear_logits": np.tile(PRESS / 40, (9, 1, 1)), "z_begin": LOW, "z_end": HIGH,
         "gap_expander_params.winding_first_logit_idx": index, "gap_expander_params.logits": gap_logits(wide, SPACING)[None, None].astype(np.float32)}
    for name, rings, height, short in (("flow_field.flows.0", 8, 9, "lr"), ("flow_field.flows.1", 14, 30, "hr")):
        cells = np.r_[1, 6 * np.arange(1, rings)]
        d[f"flow_field._{short}_num_phi"], d[f"flow_field._{short}_offsets"] = cells, np.r_[0, np.cumsum(cells)]
        d[name] = rng.normal(0, 0.0005, (2, 3, height, int(cells.sum()))).astype(np.float32)
    np.savez(path, **d)


def write_readings(folder, published, n=1000, samples=200):
    """What `recount read` leaves behind: along every ray and eight lines beside it v3's probability and wrap position, m7 and the lasagna cosine. And the
    rays themselves as the team publishes them"""
    rng = np.random.default_rng(4)
    a, z = 2 * np.pi * rng.random(n), rng.uniform(LOW + 5, HIGH - 5, n)
    step = np.stack([rng.normal(0, 0.04, n), np.sin(a), np.cos(a)], 1)
    step /= np.linalg.norm(step, axis=1, keepdims=True)
    origin = np.concatenate([z[:, None], axis(z)], 1) + rng.uniform(1.5, 3.5, n)[:, None] * SPACING * step
    lines = origin[:, None, None] + np.arange(samples)[:, None] * step[:, None, None] + bundle_offsets(step, 5.0)[:, :, None]
    sheet, turn = sheet_at(lines)
    near = lambda s, width=0.17: (np.abs(s - np.round(s)) < width) & (s > 0.5) & (s < SHEETS + 0.5)
    split = (turn > SPLIT[0]) & (turn < SPLIT[1]) & (rng.random(n) < 1 / 3)[:, None, None]
    v3 = np.where(split, sheet + np.clip(2 * (sheet - 10), 0, 1), sheet)                     # sheet 10 parts: two sheets to v3, and one more to its count
    m7 = m7_shows(sheet, turn)
    rise = np.diff((v3 + turn)[:, 4] - np.unwrap(turn[:, 4], period=1), axis=1, append=np.nan)       # no step where the turn starts again at 0
    folder.mkdir()
    np.savez(folder / "rays_+00200.npz", ray_origin_zyx=origin.astype(np.float32), ray_step_zyx=step.astype(np.float32), seed_winding=np.full(n, 7, np.int16),
             number=np.arange(n), plan="0a1b2c", prob=np.where(near(v3), 240, 6).astype(np.uint8), m7=np.packbits(m7, axis=-1),
             wave=cosine(sheet[:, 4]), rise=rise.astype(np.float16))
    (published / "all").mkdir(parents=True)
    (published / "manifest.json").write_text(json.dumps(dict(shards=[dict(name="all")])))
    for name, v in dict(ray_origin_zyx=origin.astype(np.float32), ray_step_zyx=step.astype(np.float32), seed_winding=np.full(n, 7, np.int16),
                        crossing_offsets=2 * np.arange(n + 1), crossing_t=np.tile([0., samples], n), crossing_level=np.tile([0, SHEETS], n)).items():
        np.save(published / "all" / f"{name}.npy", v)


def write_pieces(path):
    """Two hand-checked pieces of the sheet. The first is two and a half turns long, runs right through the place with the fault and has a hole nine tenths of a
    turn wide; it is held back for the judge. The second lies on sheet 11 alone"""
    axis, q = Axis.from_points([dict(z=z, y=y, x=x) for z, y, x in AXIS]), []
    for first, last in ((7.2, 9.7), (11.1, 11.4)):
        along, z = np.meshgrid(np.arange(first, last, 0.01), np.arange(LOW + 40.0, HIGH - 40, 8), indexing="xy")
        grid = on_sheet(np.floor(along), along % 1, z)
        grid[8:, 60:150] = np.nan
        q.append(Mesh(grid.astype(np.float32), axis).thinned())
        assert q[-1]["part"].max() == 0
    number = np.repeat([0, 1], [len(v["zyx"]) for v in q])
    np.savez(path, zyx=np.concatenate([v["zyx"] for v in q]), angle=np.concatenate([v["angle"] for v in q]), piece=number, held_back=number == 0,
             few=np.ones(len(number), bool))


def write_lines(path):
    """People's counting lines, a mark on every sheet from 3 to 12. Lines 0 to 2 run through the place with the fault; 3 below it; 4 and 5 where v3 and m7 err"""
    lines = {}
    for k, (turn, z) in enumerate(((0.58, 470.0), (0.65, 500.0), (0.72, 540.0), (0.65, 270.0), (0.12, 500.0), (0.32, 440.0))):
        marks = on_sheet(np.arange(3, 13), turn, z)
        lines[str(k)] = {"name": f"line {k}", "points": {str(i): {"wind_a": i + 1, "p": p[::-1].tolist()} for i, p in enumerate(marks)}}
    path.write_text(json.dumps({"collections": lines}))


@pytest.fixture(scope="module")
def way(tmp_path_factory):
    """Everything from the readings to the judge's result, command by command"""
    d = tmp_path_factory.mktemp("way")
    at = lambda name: str(d / name)
    (d / "umbilicus.json").write_text(json.dumps({"control_points": [dict(z=z, y=y, x=x) for z, y, x in AXIS]}))
    write_fit(d / "published.npz")
    write_readings(d / "readings", d / "rays")
    write_volume(d / "m7.zarr", lambda sheet, turn: m7_shows(sheet, turn) * np.uint8(255), 1)
    write_volume(d / "wave.zarr", lambda sheet, turn: cosine(sheet), 2, across=6)
    (d / "scroll.json").write_text(json.dumps(dict(sheets=at("m7.zarr"), wave=at("wave.zarr"), rays=at("rays"), voxel_um=9.6, first=1)))
    write_pieces(d / "quarter.npz")
    write_lines(d / "lines.json")
    recount(["count", at("readings"), "--out", at("counted")])
    assert recount(["m7", "--scroll", at("scroll.json"), "--out", at("rays_m7.npz")]) == 0
    assert recount(["check", at("counted/rays_sure.npz")]) == recount(["check", at("rays_m7.npz"), "--least", "3"]) == 0
    turns = ["--windings", f"3-{LAST}", "--axis", at("umbilicus.json")]
    export([at("published.npz"), at("published"), *turns])
    solve = ["solve", at("published.npz"), at("umbilicus.json"), at("rays_m7.npz"), "--scroll", at("scroll.json"), "--v3", at("counted"),
             "--pieces", at("quarter.npz"), "--heights", "0", "800", *BOUNDS]
    with pytest.MonkeyPatch.context() as m:
        m.setattr(foreseen, "WINDINGS", ((FIRST, 8), (FIRST, LAST)))       # this scroll is smaller than the real one
        m.setattr(how_sure, "BANDS", ((0, 800, (4, .5, -3, -6, -4, -4, -4, 1, 0, 0)),))              # and simpler
        assert number([*solve, "--out", at("number")]) == number([*solve, "--out", at("test"), "--hold-back", "--share", at("number")]) == 0
    export([at("number/turns.npz"), at("corrected"), *turns, "--base", at("published"), "--base-fit", at("published.npz"), "--calm", at("number/calm.npz")])
    for name, other in (("published", []), ("corrected", ["--against", at("published")])):
        judge([at(name), *other, "--lines", at("lines.json"), "--umbilicus", at("umbilicus.json"), "--limit", "5", "--bands", "1", "--out", at(name + ".json")])
    return d


def off(folder, middle=False):
    """How many sheets every point of an unrolling lies away from the one its folder is named after, and which points lie in the place with the fault
    (True), outside of it (False). `middle`: without its borders."""
    away, inside = [], []
    s = Surface.load(folder)
    for w in s.windings():
        p = np.moveaxis(s.grid(w), 0, -1).astype(float)
        p = p[np.isfinite(p).all(-1)]
        sheet, turn = sheet_at(p)
        there = left_out(turn, p[:, 0]) if w >= SKIPPED else np.zeros(len(p))
        keep = (turn > 0.03) & (turn < 0.97)
        if middle:
            keep &= (there == 0) | (there == 1)
        away.append((sheet - w)[keep])
        inside.append(there[keep] > 0.5)
    return np.concatenate(away), np.concatenate(inside)


@pytest.mark.parametrize("name, least", [("counted/rays_sure.npz", 6000), ("rays_m7.npz", 6000)])
def test_the_counts_are_right_and_cut_where_the_witnesses_disagree(way, name, least):
    with np.load(way / name) as f:
        o, u, ends, t, level = (f[k] for k in ("ray_origin_zyx", "ray_step_zyx", "crossing_offsets", "crossing_t", "crossing_level"))
    ray = np.repeat(np.arange(len(o)), np.diff(ends))
    sheet, turn = sheet_at(o[ray] + t[:, None] * u[ray].astype(float))
    assert np.abs(sheet - np.round(sheet)).max() < 0.2
    same, start = ray[1:] == ray[:-1], turn[ends[:-1]][ray]
    crossed = np.round(sheet + turn - start - ((turn - start + 0.5) % 1 - 0.5))                # its number, followed over turn 0
    assert same.sum() > least and (np.diff(level.astype(int)) == np.diff(crossed))[same].all()


def test_the_published_unrolling_has_the_planted_fault_and_no_other(way):
    away, inside = off(way / "published", middle=True)
    assert 0.1 < inside.mean() < 0.3 and np.abs(away[inside] - 1).max() < 0.35 and np.abs(away[~inside]).max() < 0.35
    r = json.loads((way / "published.json").read_text())["lines"]
    assert r["marks_without_a_turn"] == 3                                  # sheet 8 on the three lines through the fault
    got = r["nearest"]["1 up"]
    assert got["judged"] == 3 * 36 + 3 * 45 and got["too_few"] == 3 * 5 * 4 and got["too_many"] == 0      # sheets 3-7 against 9-12


def test_rays_go_on_to_the_edge_of_the_papyrus_and_new_ones_end_there(way, monkeypatch, tmp_path):
    """The same rays, cut short, so that nearly all of them end inside"""
    monkeypatch.setattr(m7, "SAMPLES", 100)
    z, angle = np.arange(LOW - 100., HIGH + 100, 48), np.arange(360) / 360
    radius = []
    for h in z:                                                            # the last sheet by its angle about the axis
        q = on_sheet(SHEETS, np.arange(0, 1, 1e-3), h)[:, 1:] - axis(h)
        at = np.arctan2(q[:, 0], q[:, 1]) / (2 * np.pi) % 1
        radius.append(np.interp(angle, *(v[np.argsort(at)] for v in (at, np.hypot(*q.T))), period=1))
    np.savez(tmp_path / "end.npz", z=z, angle=angle, radius=np.array(radius), radius_error=np.full((len(z), 360), 12.))
    count = lambda name, *more: recount(["m7", "--scroll", str(way / "scroll.json"), "--out", str(tmp_path / name), *more])
    edge = ["--end", str(tmp_path / "end.npz"), "--axis", str(way / "umbilicus.json")]
    assert count("short.npz") == count("longer.npz", "--longer", "150", *edge) == 0
    assert count("both.npz", "--longer", "150", "--new", str(way / "published"), *edge, "--old", str(tmp_path / "short.npz")) == 0
    with pytest.raises(SystemExit):
        count("none.npz", "--longer", "150")
    short, longer, both = ({k: v for k, v in np.load(tmp_path / f"{name}.npz").items()} for name in ("short", "longer", "both"))
    pieces, crossings = len(short["official_ray"]), np.diff(short["crossing_offsets"])
    for name in ("official_ray", "ray_origin_zyx", "seed_winding"):        # what was counted before keeps its number, its levels and its places
        np.testing.assert_array_equal(longer[name][:pieces], short[name])
    own = np.arange(len(short["crossing_t"])) + np.repeat(longer["crossing_offsets"][:pieces] - short["crossing_offsets"][:-1], crossings)
    for name in ("crossing_t", "crossing_level"):
        np.testing.assert_array_equal(longer[name][own], short[name])
    for name in longer:                                                    # and the new rays come behind it all
        np.testing.assert_array_equal(both[name][:len(longer[name])], longer[name])
    ray = np.repeat(np.arange(len(both["official_ray"])), np.diff(both["crossing_offsets"]))
    t, new = both["crossing_t"], both["official_ray"][ray] < 0
    sheet, turn = sheet_at(both["ray_origin_zyx"][ray] + t[:, None] * both["ray_step_zyx"][ray].astype(float))
    follows = np.flatnonzero(np.diff(ray) == 0) + 1
    passed = np.diff(np.round(sheet) + np.round(np.unwrap(turn, period=1) - turn))[follows - 1]
    assert np.abs(sheet - np.round(sheet)).max() < .12 and np.round(sheet).max() == SHEETS
    np.testing.assert_array_equal(passed, np.diff(both["crossing_level"].astype(int))[follows - 1])
    assert t[~new].max() > 150 and len(np.unique(both["official_ray"][ray][new])) > 100
    last = lambda d: np.bincount(np.round(sheet_at(R.points(d).astype(float))[0]).astype(int), minlength=SHEETS + 1)[-2:]
    assert not last(short).any() and (last(longer) > 950).all() and (last(both) - last(longer) > 150).all()


def test_a_count_on_m7_that_was_stopped_goes_on(way, monkeypatch, tmp_path):
    monkeypatch.setattr(m7, "BUNDLE", 8)
    out = tmp_path / "rays_m7.npz"
    count = ["m7", "--scroll", str(way / "scroll.json"), "--out", str(out), "--threads", "1"]
    assert recount([*count, "--hours", "0"]) == 3 and not out.exists()
    with np.load(tmp_path / "rays_m7.state.npz") as f:
        assert f["done"] == 4 and 0 < len(np.unique(f["ray"])) <= 32
    assert recount(count) == 0
    with np.load(out) as f, np.load(way / "rays_m7.npz") as g:
        assert set(f.files) == set(g.files) and all((f[k] == g[k]).all() for k in g.files)


def test_the_crossings_on_the_checked_pieces_are_tied_as_they_run(way):
    c = Crossings.load(way / "number" / "crossings.npz")
    with np.load(way / "number" / "ties.npz") as f:
        i, j, d = f["i"], f["j"], f["d"]
    true = np.round(sheet_at(c.place())[0]).astype(int)
    assert len(i) > 300 and set(true[i]) | set(true[j]) == {7, 8, 9, 11} and (true[j] - true[i] == d).all()


def test_a_version_without_what_is_held_back_shares_the_rest_and_comes_to_the_same_numbers(way):
    said = (way / "test" / "log.txt").read_text("utf-8")
    assert all(f"{name}.npz is taken over" in said for name in ("crossings", "links", "v3")) and "ties.npz is taken over" not in said
    c = Crossings.load(way / "test" / "crossings.npz")
    true, (enters, _, single) = np.round(sheet_at(c.place())[0]).astype(int), rays_left_out(c)
    out = enters | single
    assert 0.12 < out.mean() < 0.3 and out[c.published[c.ray] % 10 == 0].all() and all(len(set(out[c.ray == r])) == 1 for r in range(200))
    with np.load(way / "test" / "ties.npz") as f, np.load(way / "test" / "numbers.npz") as g, np.load(way / "number" / "numbers.npz") as h:
        assert set(true[f["i"]]) == {11} and not out[f["i"]].any()         # the other piece, and only on rays that are still in
        assert (g["n"][out] == NONE).all() and (g["n"] != h["n"])[~out].mean() < 0.01


def test_every_number_says_how_sure_it_is(way):
    """Here no link is broken, so only those without a link are in doubt"""
    for name in ("number", "test"):
        with np.load(way / name / "how_sure.npz") as f, np.load(way / name / "numbers.npz") as g, np.load(way / name / "links.npz") as h:
            sure, n, i, j = f["sure"], g["n"], h["i"], h["j"]
        k = (n[i] != NONE) & (n[j] != NONE)
        links = np.bincount(np.r_[i[k], j[k]], minlength=len(n))
        assert (sure == how_sure.UNKNOWN).tolist() == (n == NONE).tolist() and (sure[links > 0] >= 99).all() and set(sure[(links == 0) & (n != NONE)]) <= {94}
        assert "are sure at 98% or more" in (way / name / "log.txt").read_text("utf-8")
        with np.load(way / name / "turns.npz") as t:                       # and so does every place that crossings speak for
            assert ((t["sure"] > 0) <= np.isfinite(t["place"])).all() and np.percentile(t["sure"][t["seen"] > 1], 1) >= 88
    for folder in (way / "corrected").glob("**/x.tif"):
        assert set(np.unique(tifffile.imread(folder.with_name("sure.tif")))) <= {0, *range(88, 101)}


def test_the_rays_that_were_left_out_fit_to_the_turns(way):
    f = json.loads((way / "test" / "foreseen.json").read_text("utf-8"))
    r = f[f"windings {FIRST} to {LAST}"]
    assert r["1 sheet"]["pairs"] > 500 and f[f"in the holes, windings {FIRST} to {LAST}"]["1 sheet"]["pairs"] > 500
    assert all(q["ours"] == 1 for line in f.values() for q in line.values())
    assert .7 < r["3 to 7 sheets"]["published"] < .9 < r["1 sheet"]["published"] < 1          # over the fault it has one turn too few
    assert "do the turns agree with the ray's count?" in (way / "test" / "log.txt").read_text("utf-8") and not (way / "number" / "foreseen.json").exists()


def test_the_script_for_kaggle_goes_on_from_a_run_among_its_inputs(way, monkeypatch):
    """The same command there, on another machine as it were, with another price and in stages: only what rests on these is made anew"""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "kaggle"))
    import number_build
    (way / "wanted.json").write_text('{"solutions": [{"missed": 0.3}]}')
    number_build.main([str(way / "run.py"), "--heights", "0", "800", "--circle", "--", "--price", "missed=0.3", "--choice", str(way / "wanted.json")])
    script = (way / "run.py").read_text("utf-8")
    compile(script, "run.py", "exec")
    package = zipfile.ZipFile(io.BytesIO(base64.b64decode(re.search('b64decode\\("(.+?)"', script)[1])))
    assert "'/tmp/crossdate_code/choice.json'], None, True)" in script and package.read("choice.json") == (way / "wanted.json").read_bytes()
    assert {"number_build.py", "crossdate/number/stages.py", "crossdate/judge/held_back.txt.gz"} <= set(package.namelist())
    monkeypatch.setattr(number_build, "FIT", "published.npz")              # what lies in the folder for data isn't fetched
    early = way / "a_first_run" / "number"                                 # beside the whole run and the test version there is one that was cut off
    early.mkdir(parents=True)
    for name in ("made.json", "crossings.npz"):
        (early / name).write_bytes((way / "number" / name).read_bytes())
    options = ["--scroll", str(way / "scroll.json"), *BOUNDS[:4], "--price", "missed=0.3", "--best-first", "200", "300"]
    log = way / "there" / "number" / "log.txt"
    assert number_build.run(["0", "800"], options, "rays", inputs=way, out=way / "there", data=way) == 0
    assert number_build.run(["0", "800"], options, "crossings", inputs=way, out=way / "there", data=way) == 0
    assert log.read_text("utf-8").rstrip().endswith("crossings.npz was the last step that is wanted")
    assert number_build.run(["0", "800"], options, inputs=way, out=way / "there", data=way) == 0
    said = log.read_text("utf-8")
    assert [name for name in STEPS if f"{name}.npz is taken over from" in said] == ["crossings", "links", "ties", "v3", "calm"]
    assert f"crossings.npz is taken over from {early}" in said and f"ties.npz is taken over from {way / 'number'}\n" in said
    assert number_build.in_time(0, ["0", "800"], options) is False         # ends well, too, so that the next one can go on
    assert "heights 200 to 300, with 300 voxels on either side: " in said and "all that is left: " in said
    with np.load(way / "there" / "number" / "numbers.npz") as f, np.load(way / "number" / "numbers.npz") as g:
        assert (f["n"] != g["n"]).mean() < 0.01 and f"turns 2 to {f['n'].max()} laid" in said             # to the last one that there is, if none is named
    asked = []                                                             # `--circle`: after the numbers, the witnesses are asked about the same folder
    monkeypatch.setattr("crossdate.number.__main__.evidence", lambda folder, threads: asked.append(Path(folder)) or {"m7": []})
    assert number_build.run(["0", "800"], options, None, True, inputs=way, out=way / "there", data=way) == 0 and asked == [way / "there" / "number"]


def test_the_corrected_unrolling_is_right_everywhere(way):
    r = json.loads((way / "corrected.json").read_text())["lines"]
    got, change = r["nearest"]["1 up"], r["nearest_against"]["1 up"]
    assert r["marks_without_a_turn"] == 0 and got["judged"] == got["pairs"] == 6 * 45 and got["right"] == 1.0
    assert change["pairs_put_right"] == 3 * 5 * 4 and change["pairs_broken"] == 0
    away, inside = off(way / "corrected", middle=True)
    assert (np.abs(away[inside]) < 0.35).mean() > 0.98 and (np.abs(away[~inside]) < 0.35).mean() > 0.99
    away, _ = off(way / "corrected")
    assert (np.abs(away) < 0.35).mean() > 0.95                             # with the borders of the place, where the turns come back from the next sheet


def test_what_was_right_stays_as_it_was(way):
    with open(way / "corrected" / "windings.csv", encoding="utf-8") as f:
        rows = {int(r["winding"]): r for r in csv.DictReader(f)}
    assert sorted(rows) == list(range(3, LAST + 1))
    old, new = (Surface.load(way / name) for name in ("published", "corrected"))
    for w in range(3, FIRST):                                              # the trusted turns: the same points bit for bit, but for a few
        a, b = old.grid(w), new.grid(w)                                    # that lie beside their sheet and go a little nearer to it
        there, still = np.isfinite(a).all(0), np.isfinite(b).all(0)
        assert (there & still).sum() > 0.95 * there.sum() and not (still & ~there).any()
        moved = np.linalg.norm(b - a, axis=0)[there & still]
        beside = [np.abs(sheet_at(g[:, there & still][:, moved > 0].T.astype(float))[0] - w).mean() for g in (a, b)]
        assert (moved == 0).mean() > 0.9 and moved.max() < 0.1 * SPACING and beside[1] < beside[0]
        assert float(rows[w]["share_new"]) < 0.1
    assert all(float(rows[w]["share_new"]) > 0.15 for w in range(SKIPPED, LAST + 1))
