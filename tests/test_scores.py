"""The figures of the main table in README.md and docs/REPRODUCE.md against docs/results.json (SCORES)."""
import json
import re
from pathlib import Path

import pytest

from crossdate import score
from crossdate.release import sheet_tests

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
    assert abs(float(re.match(r"[+-][\d.]+", cells[3]).group()) - (two["mean"] - alone["mean"])) <= 0.0601          # the leads are those of start 2
    page = (REPO / "docs/REPRODUCE.md").read_text(encoding="utf-8")
    start = page.index("## The main table by kind of point")
    assert "Start 2 of Crossdate / fibres alone" in page[start:page.index("| Height |", start)]
    cells = row("docs/REPRODUCE.md", at["heights"], start)
    for cell, kind in zip(cells[1:4], ("arcs", "fibres", "marks")):
        assert bool(cell) == (kind in two["kinds"])
        if cell:
            a, b = re.match(r"([\d.]+) / ([\d.]+)", cell).groups()
            near(a, two["kinds"][kind]["share"]), near(b, alone["kinds"][kind]["share"])
    assert re.findall(r"(\d+) \(([\d,]+)\)", cells[4]) == [(str(v["lines"]), f"{v['points']:,}") for v in two["kinds"].values()]
    a, b = cells[5].split(" / ")
    near(a, two["all_points"]), near(b, alone["all_points"])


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
    assert "| Lead of start 2 (range) |" in (REPO / "README.md").read_text(encoding="utf-8")
    assert row("README.md", at["heights"])[3] == "{:+.1f} ({:.1f} to {:.1f})".format(*fits["start_2"]["gain"]["mean"])


def test_control_long_and_fast_as_the_pages_print_them():
    page = (REPO / "README.md").read_text(encoding="utf-8")
    control = [(COUNTS[h]["control"], COUNTS[h]["fibres_alone"]) for h in ("8000-9000", "13400-14400")]
    said = "by {:.1f} points at 8,000-9,000 and by {:.1f} at 13,400-14,400, where the recipe was chosen:** ".format(*(r["gain"]["mean"][0] for r, _ in control))
    assert said + " and ".join("{:.1f} against {:.1f} ({:+.1f}, {:.1f} to {:.1f})".format(r["mean"][0], alone["mean"][0], *r["gain"]["mean"]) for r, alone in control) + "." in page
    assert "it doesn't lead:** " + " and ".join("{:.1f} against {:.1f}".format(r["all"][2], alone["all"][2]) for r, alone in control) + "." in page          # its weaker side
    long = {h: r["long"]["mean"][0] for h, r in COUNTS.items() if "long" in r}
    assert len(long) == 5 and f"reaches {sum(long.values()) / 5:.1f} in the mean of the five heights" in page
    alone = [[float(v) for v in row("README.md", in_words(h))[1].split(", ")] for h in long]          # five fits of their own, as the main table prints them
    one, two = (sum(v[i] for v in alone) / 5 for i in (0, 1))
    assert f"reach {one:.1f} (start 1) and {two:.1f} (start 2)" in page
    assert max(one, two) - sum(long.values()) / 5 < 1 and "So it stays within 1 point of both in the mean" in page
    more = (REPO / "docs/REPRODUCE.md").read_text(encoding="utf-8")
    assert f"| **{sum(long.values()) / 5:.1f}** | **{one:.1f}, {two:.1f}** |" in more
    kind, total, fits = score.counts(REPO / "docs/scores.csv")["13400-14400"]          # both sides in Crossdate's settings
    same = score.table(kind, total, fits["start_2"], fits["fibres_same_settings"])[0]
    assert "are worth {:+.1f} ({:.1f} to {:.1f}). The main table uses the fibres' better run, {:+.1f}.".format(*same["gain"]["mean"], COUNTS["13400-14400"]["start_2"]["gain"]["mean"][0]) in more
    assert "| Crossdate, start 2 | Crossdate's | {:.1f} | {:.1f} | {:.1f} | {:.1f} |".format(*(same[k][3] for k in ("arcs", "fibres", "marks")), same["mean"][0]) in more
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
    lead = [at[SIDES[1]]["mean"] - at[SIDES[2]]["mean"] for at in rest]          # of start 2, as in the table
    assert len(rest) == 5 and f"scores {min(lead):.0f} to {max(lead):.0f} points higher" in top
    assert "in the mean over the kinds of hidden points, at the five heights that had no part in choosing the recipe" in top
    ends = lambda heights: [int(z.replace(",", "")) for z in heights.split("-")]
    low, high = ends(CHOICE[0])
    shared = [(at["heights"], min(b, high) - max(a, low)) for at in rest for a, b in [ends(at["heights"])] if min(b, high) > max(a, low)]          # slices in common with the height of the choice
    assert len(shared) == 1 and "was chosen at {}, with a look at the second judge at {}. The other five heights had no part in it; one of them, {}, shares {} slices with".format(*CHOICE, *shared[0]) in page
    gain = lambda kind: [at[SIDES[1]]["kinds"][kind]["share"] - at[SIDES[2]]["kinds"][kind]["share"] for at in rest if kind in at[SIDES[1]]["kinds"]]
    span = lambda v: f"{min(v):.0f} to {max(v):.0f}"
    assert len(gain("arcs")) == 2 and "At the five heights the marks" in top
    assert f"gain {span(gain('marks'))} points, the arcs, at the two heights that have them, {span(gain('arcs'))}, single fibres {span(gain('fibres'))}." in top
    assert f"Over all points together, most of them on single fibres, Crossdate leads by {span([at[SIDES[1]]['all_points'] - at[SIDES[2]]['all_points'] for at in rest])}." in top
    control = [COUNTS[h]["control"]["gain"]["mean"][0] for h in ("8000-9000", "13400-14400")]
    said = "still leads in the mean over the kinds, by {:.1f} points at 8,000-9,000 and by {:.1f} at 13,400-14,400, where the recipe was chosen ([the control, by every way of counting](#the-control))."
    assert said.format(*control) in top


def test_at_a_glance_says_what_the_table_says():
    """the four bullets under the title, from the kept counts, the kept tests of the sheets and the section on the long fit"""
    page = (REPO / "README.md").read_text(encoding="utf-8")
    glance = page[page.index("**At a glance**"):page.index("A spiral fit sees papyrus everywhere")]
    rest = [at for at in SCORES if at["heights"] not in CHOICE]
    plus = lambda v: f"+{min(v):.0f} to +{max(v):.0f} points"
    assert f"**{plus([at[SIDES[1]]['mean'] - at[SIDES[2]]['mean'] for at in rest])}** over the automatic fibres alone, in the mean over the kinds" in glance
    ahead = [at[side]["kinds"][k]["share"] > v["share"] for at in SCORES for side in SIDES[:2] for k, v in at[SIDES[2]]["kinds"].items()]
    assert all(ahead) and len(SCORES) == 7 and len(ahead) == 34 and "ahead at all seven heights, with both random starts, on every kind of point" in glance
    assert f"**{plus([at[SIDES[1]]['kinds']['marks']['share'] - at[SIDES[2]]['kinds']['marks']['share'] for at in rest])} on the marks,**" in glance
    _, wrong, *_ = sheet_tests.read(REPO / "docs/sheet_tests.csv")["pieces out", "all others", "100 up", "mark"]
    assert f"wrong in only {wrong:.1f}% of the tests" in glance and "1,116 cm2" in glance and "| 1,116 | 3.1%" in page
    long = {h: r["long"]["mean"][0] for h, r in COUNTS.items() if "long" in r}
    single = [[float(v) for v in row("README.md", in_words(h))[1].split(", ")] for h in long]
    assert all(abs(sum(v[i] for v in single) - sum(long.values())) / 5 < 1 for i in (0, 1)) and "within 1 point of five separate fits in the mean" in glance
    assert "in 2 h 20 min on one graphics card" in glance and "It took 2 h 20 min on one NVIDIA L4." in page
