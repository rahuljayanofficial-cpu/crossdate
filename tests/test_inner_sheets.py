"""crossdate.release.inner_sheets and the inner solve's modes on an invented scroll: three turns of a spiral about a straight axis; and the kept tests of the sheets."""
import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest

from crossdate.release import inner, inner_sheets as sheets, sheet_tests

ROOT = Path(__file__).parents[1]
APART, Z = 14.95, (13400, 13900)
AXIS = np.array([4000., 4200.])


def spiral(turns, z):
    """(z, y, x) at a place counted in turns"""
    r, a = turns * APART * 2, 2 * np.pi * turns
    return np.stack([z, AXIS[0] + r * np.sin(a), AXIS[1] + r * np.cos(a)], -1)


@pytest.fixture(scope="module")
def scroll(tmp_path_factory):
    """the crossings of turns 15 to 17, numbered by an automatic count that starts 3 higher and by a released one"""
    d = tmp_path_factory.mktemp("inner")
    axis = d / "umbilicus.json"
    axis.write_text(json.dumps(dict(control_points=[dict(z=z, y=AXIS[0], x=AXIS[1]) for z in (13000., 14500.)])))
    turns, z = (v.ravel() for v in np.meshgrid(np.arange(15, 18, 1 / 160), np.arange(Z[0] - 60, Z[1] + 60, 20.)))
    n = len(turns)
    number, angle = np.floor(turns).astype(int), turns % 1
    count = dict(p=spiral(turns, z), c=number + 3, d=number + 3, cert=np.full(n, 95), geo=angle, shift=np.full(n, 3), official=np.arange(n), t=np.zeros(n))
    released = dict(p=count["p"], num=number, num_d=number, cert=np.full(n, 95), turn=angle, official=count["official"], t=count["t"])
    return axis, count, released


def off(grid, seam=0.):
    """how far the points of a grid lie from the spiral, voxels; without the share `seam` of a turn on either side of where the number changes"""
    p = grid[grid[..., 0] >= 0].astype(float)
    y, x = (p[:, 1:] - AXIS).T
    r, a = np.hypot(y, x), np.arctan2(y, x) / 2 / np.pi % 1
    k = (r / (2 * APART) - a)[(a >= seam) & (a <= 1 - seam)]
    return np.abs(k - np.rint(k)).max() * 2 * APART


def test_sheets_are_laid_through_the_automatic_count_alone(scroll):
    axis, count, _ = scroll
    count = dict(count, c=count["c"] - 3, d=count["d"] - 3)
    tile, grid = sheets.alone(count, sheets.centre(axis), Z)
    assert set(tile[:, 0]) == {15, 16, 17} and (grid[..., 0] >= 0).sum() > 500
    assert off(grid, seam=.05) < 1.5
    uncertain = dict(count, cert=np.where(count["c"] == 16, 40, 95))
    assert 16 not in sheets.alone(uncertain, sheets.centre(axis), Z)[0][:, 0]


def test_only_pieces_that_both_counts_number_alike_stay(scroll):
    _, count, released = scroll
    turns, z = np.meshgrid(np.arange(9) * .02 + .3, np.arange(9) * 40. + 13480)
    tile = np.array([(n, 2, 0) for n in (15, 16, 17)])
    grid = np.stack([spiral(n + turns, z) for n in (15, 16, 17)]) + [0, 2., 0]          # two voxels off: they are set anew
    kept, laid = sheets.agree(count, released, tile, grid, Z)
    assert kept[:, 0].tolist() == [15, 16, 17] and off(laid) < 1 < off(grid)
    other = dict(count, c=count["c"] + (released["num"] == 16), d=count["d"] + (released["num"] == 16))      # one turn numbered otherwise
    assert sheets.agree(other, released, tile, grid, Z)[0][:, 0].tolist() == [15, 17]


def test_the_inner_solve_finds_its_reading():
    here = Path(inner.__path__[0])
    asked = re.findall(r'src\.index\("((?:[^"\\]|\\.)*)"\)', (here / "solve.py").read_text(encoding="utf-8"))
    check = (here / "check.py").read_text(encoding="utf-8")
    assert len(asked) == 4 and all(check.count(a.replace('\\"', '"')) == 1 for a in asked)


def test_the_page_prints_the_kept_tests_of_the_sheets():
    got = sheet_tests.read(ROOT / "docs/sheet_tests.csv")
    page = (ROOT / "README.md").read_text(encoding="utf-8")
    _, wrong, low, high, pieces, _ = got["pieces out", "all others", "100 up", "mark"]
    assert f"| {wrong:.1f}% ({low:.1f} to {high:.1f}) |" in page and pieces == 102
    likely = [got["pieces out", "all others", "100 up", "80"][1], got["seen before", "12100-13200", "100 up", "mark"][1], got["crossings out", "from 13200", "80-99", "mark"][1]]
    assert f"| {min(likely):.1f} to {max(likely):.1f}% |" in page
    low = [got["pieces out", "below 12100", t, c][1] for t in ("58-79", "80-99") for c in ("mark", "80")]
    assert f"{min(low):.1f} to {max(low):.1f}% at turns 58-99 below z 12,100" in page
    rest = {(z, t, c): got[r, z, t, c][1] for r, z, t, c in got if (r, z) in (("seen before", "12100-13200"), ("crossings out", "from 13200"))}
    few = rest.pop(("from 13200", "58-79", "mark"))                                    # on 15 pieces; stands in docs/REPRODUCE.md
    del rest["12100-13200", "100 up", "mark"], rest["from 13200", "80-99", "mark"]          # the likely ones
    assert len(rest) == 7 and f"elsewhere, where tested, {min(rest.values()):.1f} to {max(rest.values()):.1f}%" in page
    more = (ROOT / "docs/REPRODUCE.md").read_text(encoding="utf-8")
    both = lambda z, c: f"{rest[z, '58-79', c]:.1f}% / {rest[z, '80-99', c]:.1f}%"
    assert f"{both('12100-13200', '80')} |" in more and f"{both('from 13200', '80')} |" in more and f"{few:.1f}% on 15 pieces" in more
    with open(ROOT / "docs/sheet_tests_inner.csv", newline="", encoding="utf-8") as f:
        right = [sheet_tests.one(r["right"]) for r in csv.DictReader(f) if r["sheets"] == "yes"]
    assert f"| {100 - max(right)} to {100 - min(right)}%, depending on the height |" in page and f"inner {100 - max(right)} to {100 - min(right)}% (turns 15 to 57, by height)" in more
