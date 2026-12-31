"""An invented spiral with one sheet left out in a block. The judge must find exactly that: what the numbers have to be follows from how the spiral is made."""
import json

import numpy as np
import pytest
import tifffile

from crossdate.judge.__main__ import arguments, judge
from crossdate.judge.axis import Axis
from crossdate.judge.locate import Unrolling
from crossdate.surface import Surface

AXIS, SPACING, FIRST, LAST = np.array([800.0, 780.0]), 24.0, 10, 24        # y and x of the axis; voxels between sheets (0.23 mm); windings
SKIPPED, BLOCK = 17, (0.30, 0.70)                                          # sheet that the faulty unrolling leaves out, between these parts of a turn


def on_sheet(sheet, angle, z, beside=0.0):
    """Point (z, y, x) of true sheet number `sheet` (counted at angle 0) at `angle`, 0 to 1 turn, `beside` voxels outside it. The skipped sheet lies 4 voxels
    off the middle between its neighbours, so that no mark is exactly halfway."""
    sheet = np.asarray(sheet, float)
    r = SPACING * (sheet + angle) + 4 * np.maximum(1 - np.abs(sheet - SKIPPED), 0) + beside
    a = 2 * np.pi * np.asarray(angle, float)
    return np.stack(np.broadcast_arrays(np.asarray(z, float), AXIS[0] + r * np.sin(a), AXIS[1] + r * np.cos(a)), -1)


def write_spiral(path, skip: bool, reverse: bool = False):
    """An unrolling of windings FIRST to LAST: a compact .npz, or a folder with one tifxyz folder per winding. With `skip`, every winding from
    SKIPPED on lies one sheet too far out inside the block, crossing over on both sides of it."""
    z, a = np.arange(200.0, 400.0, 20.0), (np.arange(130) + 0.5) / 130
    ramp = np.clip((0.05 - np.abs(np.clip(a, *BLOCK) - a)) / 0.05, 0, 1)    # 1 inside the block, 0 from 0.05 turns outside it
    windings = np.arange(FIRST, LAST + 1)
    grids = np.stack([on_sheet(w + (ramp if skip and w >= SKIPPED else 0.0), a, z[:, None]) for w in windings]).astype(np.float32)
    grids[:, :2, :5] = -1.0                                                 # a hole
    grids = grids[:, :, ::-1] if reverse else grids
    if path.suffix == ".npz":
        np.savez(path, xyz=grids, winding=windings, valid=grids[..., 0] > 0)
        return path
    for w, p in zip(windings, grids):
        (path / f"w{w:03d}").mkdir(parents=True)
        for i, name in enumerate("zyx"):
            tifffile.imwrite(path / f"w{w:03d}" / f"{name}.tif", p[..., i])
    return path


def write_lines(path):
    """Counting lines with a mark on every sheet from 11 to 22, 4 voxels inside the sheet: 0, 1, 2 in the block, 3 outside it, 4 outside it and across angle 0."""
    lines = {}
    for k, angle in enumerate((0.40, 0.50, 0.60, 0.10, 0.98)):
        sheets = np.arange(11, 23)
        a = angle + (0.004 * (sheets - 11) if k == 4 else np.zeros(12))
        p = on_sheet(sheets + np.floor(a), a - np.floor(a), 300.0, -4.0)
        lines[str(k)] = {"name": f"line {k}", "points": {str(i): {"wind_a": i + 1, "p": q[::-1].tolist()} for i, q in enumerate(p)}}
    path.write_text(json.dumps({"collections": lines}))
    return path


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d = tmp_path_factory.mktemp("spiral")
    (d / "umbilicus.json").write_text(json.dumps({"control_points": [{"z": z, "y": AXIS[0], "x": AXIS[1]} for z in (0.0, 1000.0)]}))
    return dict(right=write_spiral(d / "right.npz", False), faulty=write_spiral(d / "faulty.npz", True),
                reversed=write_spiral(d / "reversed", True, reverse=True), lines=write_lines(d / "lines.json"), folder=d)


def run(made, name, *more):
    return judge(arguments([str(made[name]), "--lines", str(made["lines"]), "--umbilicus", str(made["folder"] / "umbilicus.json"), "--bands", "10,17", *map(str, more)]))


def total(result, key):
    return sum(band[key] for band in result.values())


def test_right_unrolling_has_no_fault(made):
    r = run(made, "right")[0]
    assert r["surface"]["jumps"] == 0 and r["surface"]["turns_per_folder"][1] < 1.01
    for reading in ("nearest", "between"):
        got = r["lines"][reading]
        assert total(got, "judged") == total(got, "pairs") == 5 * 66 and total(got, "too_few") == total(got, "too_many") == 0
        assert all(band["right"] == 1.0 for band in got.values())


@pytest.mark.parametrize("name", ["faulty", "reversed"])
def test_missing_turn_is_found_where_it_is_and_nowhere_else(made, name):
    # In the block sheet 17 has no turn; the marks on 11-16 and 18-22 have one. A pair across the gap is one turn short: 6 x 5 per line.
    inside, outside = (run(made, name, "--only", only)[0]["lines"] for only in ("0,1,2", "3,4"))
    n = inside["nearest"]
    assert inside["marks_without_a_turn"] == 3 and total(n, "judged") == 3 * 55 and total(n, "too_few") == 3 * 30 and total(n, "too_many") == 0
    assert n["10-16"]["too_few"] == 90 and n["17 up"]["right"] == 1.0
    apart = np.array([j - i for i in range(11, 17) for j in range(18, 23)])
    for name, low, high in (("1", 1, 1), ("2-3", 2, 3), ("4-7", 4, 7), ("8-15", 8, 15)):
        assert n["10-16"]["by_distance"][name]["too_few"] == 3 * ((apart >= low) & (apart <= high)).sum()
    assert total(outside["nearest"], "judged") == 2 * 66 and total(outside["nearest"], "too_few") == total(outside["nearest"], "too_many") == 0
    # Read by the place between two turns, the mark on sheet 17 falls to the turn inside it: 7 x 5 pairs are short.
    assert total(inside["between"], "judged") == 3 * 66 and total(inside["between"], "too_few") == 3 * 35 and total(inside["between"], "too_many") == 0


def test_cropped_windings_keep_their_numbers(made, tmp_path):
    # Scraps at changing ends of their turns: from the columns alone, sheets 22 and 24 looked like 21 and 23.
    parts, s = {21: (0.0, 0.3), 22: (0.6, 1.0), 23: (0.0, 0.25), 24: (0.7, 1.0)}, Surface.load(made["right"])
    for w in s.windings():
        g = s.grid(w)
        a, b = (int(v * g.shape[2]) for v in parts.get(w, (0, 1)))
        (tmp_path / f"w{w:03d}").mkdir()
        for name, v in zip("zyx", g):
            tifffile.imwrite(tmp_path / f"w{w:03d}" / f"{name}.tif", np.nan_to_num(v[:, a:b], nan=-1.0))
        note = {"crossdate": {"part_of_turn": [a / g.shape[2], b / g.shape[2]]}} if w in parts else {}
        (tmp_path / f"w{w:03d}" / "meta.json").write_text(json.dumps(note))
    turns = {}
    for w, _, turn in Unrolling(tmp_path, axis=Axis([0.0, 1000.0], [AXIS[0]] * 2, [AXIS[1]] * 2)).halves():
        turns.setdefault(w, []).append(turn[np.isfinite(turn)])
    for w, t in turns.items():
        a, b = parts.get(w, (0, 1))
        assert w + a - 0.01 < min(v.min() for v in t) and max(v.max() for v in t) < w + b + 0.01, w


def test_comparison_counts_steps_put_right_and_broken(made):
    better = run(made, "right", "--against", made["faulty"], "--only", "0,1,2")[0]["lines"]
    worse = run(made, "faulty", "--against", made["right"], "--only", "0,1,2")[0]["lines"]
    assert total(better["nearest_against"], "pairs") == 3 * 55 and total(better["nearest_against"], "pairs_put_right") == 90
    assert better["nearest_against"]["10-16"]["difference"] == pytest.approx(90 / (3 * 45)) and better["nearest_against"]["10-16"]["right"] == 1.0
    assert total(better["between_against"], "steps_put_right") == 3 and total(better["between_against"], "steps_broken") == 0
    assert total(worse["between_against"], "steps_put_right") == 0 and total(worse["between_against"], "steps_broken") == 3
    assert better["marks_without_a_turn"] == 0 and better["marks_without_a_turn_against"] == 3
    assert total(better["nearest_against"], "pairs_only_now") == total(worse["nearest_against"], "pairs_only_before") == 3 * 11      # the mark on sheet 17
    assert total(better["nearest_against"], "pairs_only_before") == 0 and worse["nearest_against"]["10-16"]["right_only_before"] == 1.0


def test_places_beside_the_marks(made, tmp_path):
    lines = json.loads(made["lines"].read_text())["collections"]
    marks = np.array([[q["p"][::-1] for q in lines[k]["points"].values()] for k in "013"]).reshape(-1, 3)
    up = np.stack([marks, marks + [16.0, 0, 0]], 1)
    down = np.stack([marks, marks - [16.0, 0, 0]], 1)
    ok = np.ones((2, 36), bool)
    ok[1, 24:] = False
    np.savez(tmp_path / "places.npz", P=np.stack([up, down]).astype(np.float32), ok=ok, dist=np.array([0, 16]), line=np.repeat([0, 1, 3], 12), people=np.tile(np.arange(1.0, 13), 3))
    r = run(made, "faulty", "--beside", tmp_path / "places.npz")[0]["beside"]["nearest"]
    assert total(r, "judged") == 4 * 55 + 66 and total(r, "too_few") == 4 * 30 and total(r, "too_many") == 0 and r["10-16"]["lines"] == 3


def test_pieces_between_turns_and_next_sheets(made, tmp_path):
    a = np.linspace(0.36, 0.64, 30)
    sheets = (14, 17, 20)
    points = np.concatenate([on_sheet(s, a, 260.0) for s in sheets])
    pairs = [(s, s + 1) for s in (12, 16, 19)]
    start, end = (np.concatenate([on_sheet(p[i], a, 260.0) for p in pairs]) for i in (0, 1))
    np.savez(tmp_path / "pieces.npz", zyx=points, angle=np.tile(a, 3), piece=np.repeat(np.arange(3), 30), cm2=np.full(90, 0.1), pair_from=start, pair_to=end)
    r = run(made, "faulty", "--pieces", tmp_path / "pieces.npz", "--bands", "10,16,18")[0]["pieces"]
    everything = {k: sum(b["cm2"] * (b[k] or 0) for b in r.values()) for k in ("on_a_turn", "between_turns", "between_turns_by_chance", "on_a_turn_by_chance")}
    assert everything["on_a_turn"] == pytest.approx(6.0) and everything["between_turns"] == pytest.approx(3.0)
    assert everything["on_a_turn_by_chance"] == pytest.approx(4.5) and everything["between_turns_by_chance"] == pytest.approx(3.6)
    assert sum(b["neighbours"] * (b["next_sheet"] or 0) for b in r.values()) == pytest.approx(30 + 30 * 28 / 48 + 30, abs=0.1)
    r = run(made, "right", "--pieces", tmp_path / "pieces.npz", "--against", made["faulty"])[0]["pieces"]
    assert all(b["on_a_turn"] == 1.0 and b["next_sheet"] == pytest.approx(1.0, abs=1e-3) for b in r.values())


def test_more_turns_alone_are_no_gain_beyond_chance():
    from crossdate.judge.locate import Places
    from crossdate.judge.pieces import Pieces
    from crossdate.judge.table import bands
    n, g = 40000, np.random.default_rng(1)
    zyx = g.uniform(0, 20000, (n, 3))

    def turns(gap):                                                         # turns `gap` voxels apart that have nothing to do with the pieces
        d = g.uniform(0, gap, n)
        return Places(np.zeros(n), d, np.full(n, 70.5), np.zeros(n), d - gap, np.ones(n), d)
    p = Pieces(zyx, np.zeros(n), np.arange(n), np.ones(n), zyx[:9], zyx[:9], np.zeros(9), np.zeros(9))
    few, many = (([a, a.part(slice(9)), a.part(slice(9))]) for a in (turns(g.uniform(14, 26, n)), turns(g.uniform(12, 22, n))))
    r = p.judge(many, few, bands([64]))["64 up"]
    assert r["between_turns_before"] - r["between_turns"] > 0.05 and r["between_turns_by_chance_before"] - r["between_turns_by_chance"] > 0.05
    assert abs(r["between_turns_beyond_chance"]) < 0.015 and abs(r["on_a_turn_beyond_chance"]) < 0.015


def test_the_axis_may_be_taken_from_the_innermost_winding(made):
    a = arguments([str(made["faulty"]), "--lines", str(made["lines"]), "--bands", "10,17", "--only", "0,1,2,3"])
    assert judge(a)[0]["lines"]["nearest"] == run(made, "faulty", "--only", "0,1,2,3")[0]["lines"]["nearest"]


def test_table_of_turns_puts_the_faulty_unrolling_right(made, tmp_path):
    angles, turns = (np.arange(180) + 0.5) / 180, np.arange(12, 24)
    block = (angles > BLOCK[0]) & (angles < BLOCK[1])
    own = np.repeat(np.repeat(turns[:, None, None], 180, 1), 3, 2).astype(np.float32)
    better = own.copy()                                                      # in the block sheet 17 lies 28 / 48 of the way from turn 16 to turn 17
    better[turns == SKIPPED] -= np.where(block, 1 - 28 / 48, 0)[:, None]
    better[turns > SKIPPED] -= np.where(block, 1, 0)[:, None]
    for name, place in (("own", own), ("better", better)):
        np.savez(tmp_path / f"{name}.npz", place=place, first=12, z0=100.0, dz=200.0)
    unchanged = run(made, "faulty", "--table", tmp_path / "own.npz", "--keep", tmp_path / "kept.npz")[0]["lines"]
    direct = run(made, "faulty")[0]["lines"]
    assert direct["whole_lines"]["rule"] == "least across" and [q["turns"] for q in direct["whole_lines"]["lines"]] == [10, 10, 10, 11, 11]
    for reading, same in direct.items():
        assert unchanged[reading] == same or reading == "whole_lines"
    assert all(line["turns"] == line["turns_before"] for line in unchanged["whole_lines"]["lines"])
    assert total(unchanged["between_against"], "pairs_put_right") == total(unchanged["between_against"], "pairs_broken") == 0
    made = dict(made, gone=tmp_path / "not there")                          # what was kept is enough for the next table, and for some of the lines
    some = [run(made, name, "--table", tmp_path / "better.npz", *more, "--only", "3,1")[0]["lines"]
            for name, more in (("faulty", ()), ("gone", ("--keep", tmp_path / "kept.npz")))]
    assert some[0]["between"] == some[1]["between"] and some[0]["nearest_against"] == some[1]["nearest_against"] and some[1]["marks"] == 24
    r = run(made, "gone", "--table", tmp_path / "better.npz", "--keep", tmp_path / "kept.npz")[0]["lines"]
    assert r["marks_without_a_turn"] == 0 and r["marks_without_a_turn_against"] == 3
    assert total(r["nearest"], "judged") == 5 * 66 and all(band["right"] == 1.0 for band in r["nearest"].values())
    assert total(r["between_against"], "pairs_put_right") == 3 * 35 and total(r["between_against"], "pairs_broken") == 0
    whole = r["whole_lines"]["windings"]["all"]
    assert whole["exact"] == whole["lines"] == 5 and whole["exact_before"] == whole["exact_alone"] == 2 and whole["turns_before"] == whole["people"] - 3
    for name, z0 in (("low", 100.0), ("high", 320.0)):                      # two tables for two ranges of height; the marks are at 300
        np.savez(tmp_path / f"{name}.npz", shift=(better if name == "low" else own) - turns[:, None, None], first=12, z0=z0, dz=100.0)
    two = run(made, "gone", "--table", tmp_path / "high.npz", tmp_path / "low.npz", "--keep", tmp_path / "kept.npz")[0]["lines"]
    assert two["between"] == run(made, "gone", "--table", tmp_path / "high.npz", "--keep", tmp_path / "kept.npz")[0]["lines"]["between"]
    above = run(made, "gone", "--table", tmp_path / "low.npz", "--keep", tmp_path / "kept.npz")[0]["lines"]
    assert total(above["between"], "judged") == 5 * 66 and above["between"] == r["between"]
    np.savez(tmp_path / "calm.npz", place=own, first=12, z0=100.0, dz=200.0, map="calm")           # its places are numbers of another map
    with pytest.raises(ValueError, match="without its peaks"):
        run(made, "gone", "--table", tmp_path / "calm.npz", "--keep", tmp_path / "kept.npz")


def test_sheets_are_followed_beside_a_mark():
    from crossdate.judge import beside
    steps, wave = np.arange(beside.LENGTH), np.stack([s * np.arange(beside.LENGTH) for s in (0.2, -0.3, 0.0, 0.1)])       # how the sheets drift, 4 ways
    phase = beside.ACROSS - wave[..., None]
    sheets = np.abs((phase + 9) % 18 - 9) < 2                                # a sheet every 18 voxels, 4 voxels thick, one of them on the mark
    assert np.nanmax(np.abs(beside.follow_sheets(sheets) - wave)) < 0.6
    sheets[1, 10:20] = False
    assert np.isnan(beside.follow_sheets(sheets)[1]).all() and np.isfinite(beside.follow_sheets(sheets)[0]).all()
    noise = np.random.default_rng(0).normal(0, 0.05, phase.shape)
    grey = np.cos(2 * np.pi * phase / 18) + 0.6 * np.cos(2 * np.pi * phase / 41 + 1) + noise
    moved, alike = beside.follow_scan(grey)
    assert np.abs(moved - wave)[:, steps <= 32].max() < 1.0 and alike.min() > 0.9
