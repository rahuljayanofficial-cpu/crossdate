"""The figures of the main table in README.md and docs/REPRODUCE.md against docs/results.json (SCORES)."""
import json
import re
from pathlib import Path

import pytest

from crossdate import score

REPO = Path(__file__).resolve().parents[1]
SCORES = json.loads((REPO / "docs/results.json").read_text(encoding="utf-8"))["SCORES"][0]
SIDES = ("crossdate_start_1", "crossdate_start_2", "fibres_alone")
CHOICE = ("13,400-14,400", "16,300-17,400")            # the heights with a part in choosing the recipe


def row(page, heights, start=0):
    text = (REPO / page).read_text(encoding="utf-8")[start:]
    line = next(x for x in text.splitlines() if x.startswith(f"| {heights} |"))
    return [c.strip() for c in line.strip("|").split("|")]


def in_words(heights):
    """8000-9000 -> 8,000-9,000"""
    return "-".join(f"{int(z):,}" for z in heights.split("-"))


def near(printed, value):
    assert abs(float(printed) - value) <= 0.0501, (printed, value)


@pytest.mark.parametrize("at", SCORES, ids=[s["heights"] for s in SCORES])
def test_the_pages_print_the_scores(at):
    one, two, alone = (at[s] for s in SIDES)
    cells = row("README.md", at["heights"])
    first, second = cells[1].split(", ")
    near(first, one["mean"]), near(second, two["mean"]), near(cells[2], alone["mean"])
    lead = (two if cells[3].endswith(", start 2") else one)["mean"] - alone["mean"]
    assert abs(float(re.match(r"[+-][\d.]+", cells[3]).group()) - lead) <= 0.0601
    page = (REPO / "docs/REPRODUCE.md").read_text(encoding="utf-8")
    cells = row("docs/REPRODUCE.md", at["heights"], page.index("## The main table by kind of point"))
    for cell, kind in zip(cells[1:4], ("arcs", "fibres", "marks")):
        assert bool(cell) == (kind in one["kinds"])
        if cell:
            a, b = re.match(r"([\d.]+) / ([\d.]+)", cell).groups()
            near(a, one["kinds"][kind]["share"]), near(b, alone["kinds"][kind]["share"])
    assert re.findall(r"(\d+) \(([\d,]+)\)", cells[4]) == [(str(v["lines"]), f"{v['points']:,}") for v in one["kinds"].values()]
    a, b = cells[5].split(" / ")
    near(a, one["all_points"]), near(b, alone["all_points"])


@pytest.mark.parametrize("at", SCORES, ids=[s["heights"] for s in SCORES])
def test_shares_follow_from_the_points(at):
    for side in SIDES:
        kinds = at[side]["kinds"]
        assert {k: (v["lines"], v["points"]) for k, v in kinds.items()} == {k: (v["lines"], v["points"]) for k, v in at[SIDES[2]]["kinds"].items()}
        near(at[side]["mean"], sum(v["share"] for v in kinds.values()) / len(kinds))
        if all("hold" in v for v in kinds.values()):
            for v in kinds.values():
                assert v["share"] == pytest.approx(100 * v["hold"] / v["points"], abs=.006)
            assert at[side]["all_points"] == pytest.approx(100 * sum(v["hold"] for v in kinds.values()) / sum(v["points"] for v in kinds.values()), abs=.006)


COUNTS = score.show_counts(REPO / "docs/scores.csv")


@pytest.mark.parametrize("at", SCORES, ids=[s["heights"] for s in SCORES])
def test_the_kept_counts_give_the_table_and_its_ranges(at):
    """docs/scores.csv against docs/results.json, and against the leads with their ranges as README.md prints them"""
    fits = COUNTS[at["heights"].replace(",", "")]
    for side, name in zip(SIDES, ("start_1", "start_2", "fibres_alone")):
        if name in fits:
            assert {k: (v["lines"], v["points"], v["hold"]) for k, v in at[side]["kinds"].items()} == {k: fits[name][k][:3] for k in at[side]["kinds"]}
        else:
            assert (name, at["heights"]) == ("start_1", "15,360-16,360")            # only its shares were kept
    kept, words = ("start_1", "") if "start_1" in fits else ("start_2", ", start 2")          # the lead that the kept counts give again
    assert row("README.md", at["heights"])[3] == "{:+.1f} ({:.1f} to {:.1f})".format(*fits[kept]["gain"]["mean"]) + words


def test_control_long_and_fast_as_the_pages_print_them():
    page = (REPO / "README.md").read_text(encoding="utf-8")
    for heights, where in (("13400-14400", "at 13,400-14,400"), ("8000-9000", "at 8,000-9,000")):
        r, alone = COUNTS[heights]["control"], COUNTS[heights]["fibres_alone"]
        assert "{:.1f} against {:.1f} {} ({:+.1f}, {:.1f} to {:.1f})".format(r["mean"][0], alone["mean"][0], where, *r["gain"]["mean"]) in page
        assert "{:.1f} against {:.1f}".format(r["all"][2], alone["all"][2]) in page          # its weaker side stands beside it
    long = {h: r["long"]["mean"][0] for h, r in COUNTS.items() if "long" in r}
    assert len(long) == 5 and f"reaches {sum(long.values()) / 5:.1f} in the mean of the five heights" in page
    alone = [[float(v) for v in row("README.md", in_words(h))[1].split(", ")] for h in long]          # five fits of their own, as the main table prints them
    one, two = (sum(v[i] for v in alone) / 5 for i in (0, 1))
    assert f"reach {one:.1f} (start 1) and {two:.1f} (start 2)" in page
    assert max(v[0] - round(long[h], 1) for h, v in zip(long, alone)) == pytest.approx(1.5)
    more = (REPO / "docs/REPRODUCE.md").read_text(encoding="utf-8")
    assert f"| **{sum(long.values()) / 5:.1f}** | **{one:.1f}, {two:.1f}** |" in more
    fast = [(h, r["fast_1"]["mean"][0], r["fast_2"]["mean"][0]) for h, r in COUNTS.items() if "fast_1" in r]
    usual = []
    for h, one, two in fast:
        cells = row("docs/REPRODUCE.md", f"Scroll 1, {in_words(h)}")
        usual += map(float, cells[1].split(", "))
        near(cells[2].split(", ")[0], one), near(cells[2].split(", ")[1], two)
        assert cells[1] == row("README.md", in_words(h))[1]
    mean = f"{sum(a + b for _, a, b in fast) / 8:.1f}"
    assert f"| **{sum(usual) / 8:.1f}** | **{mean}** |" in more


def test_the_top_of_the_page_says_what_the_table_says():
    """the leads and the gains by kind in the sentences above the table, from the kept counts and the table's own column"""
    page = (REPO / "README.md").read_text(encoding="utf-8")
    top = page[:page.index("## The result")]
    rest = [at for at in SCORES if at["heights"] not in CHOICE]
    lead = [at[side]["mean"] - at[SIDES[2]]["mean"] for at in rest for side in SIDES[:2]]          # of both starts
    assert len(rest) == 5 and f"scores {min(lead):.0f} to {max(lead):.0f} points higher" in top and "at the five heights that had no part in choosing the recipe" in top
    assert "was chosen at {}, with a look at the second judge at {}. The other five heights had no part in it.".format(*CHOICE) in page
    gain = lambda kind: [at[SIDES[0]]["kinds"][kind]["share"] - at[SIDES[2]]["kinds"][kind]["share"] for at in rest if kind in at[SIDES[0]]["kinds"]]
    span = lambda v: f"{min(v):.0f} to {max(v):.0f}"
    assert "At the five heights the marks" in top and f"gain {span(gain('marks'))} points, the arcs {span(gain('arcs'))}, single fibres {span(gain('fibres'))}." in top
    assert f"over all points together the lead is {span([at[SIDES[0]]['all_points'] - at[SIDES[2]]['all_points'] for at in rest])}." in top
    control = [COUNTS[h]["control"]["gain"]["mean"][0] for h in ("13400-14400", "8000-9000")]
    assert "still leads, at two heights by {:.1f} and {:.1f} points in the mean over the kinds; over all points together it does not".format(*control) in top
