"""People's counting lines.

On such a line an annotator of the team marked one sheet after the other and numbered the marks. Between two marks the unrolling must have as
many turns as people counted sheets. The team's generation 19 was fitted with these very marks: where they favour anybody, it is generation 19.
The corrected outer half of this package was not fitted with them, but the rule that tells sure steps of the recount from doubtful ones was set
on 57 of the lines, all outside heights 14,500 to 16,600. The lines between these heights took part in nothing (`--only` judges chosen lines).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .axis import Axis
from .table import DISTANCES, percent, points, share, span, text

ZONES = ((0, 46), (46, 64), (64, 999), (76, 999), (0, 999))                    # windings, for whole lines
REACH = 45.0                                                               # voxels, for whole lines

@dataclass
class Marks:
    title: str
    line: np.ndarray                 # the line each mark belongs to; the marks of a line stand together
    people: np.ndarray               # people's number of the sheet
    zyx: np.ndarray
    angle: np.ndarray                # angle about the axis in turns, followed along the line
    drawn: np.ndarray                # what is drawn together for the 95% range: people's own line
    limit: float = 10.0              # a turn belongs to a mark if it passes within this many voxels

    def pairs(self):
        """Indices i, j of all pairs of marks on one line (i the inner one), and how many sheets people put between them."""
        i, j, ends = [], [], np.flatnonzero(np.r_[True, self.line[1:] != self.line[:-1], True])
        for a, b in zip(ends[:-1], ends[1:]):
            u, v = np.triu_indices(b - a, 1)
            i.append(u + a)
            j.append(v + a)
        i, j = np.concatenate(i), np.concatenate(j)
        return i, j, self.people[j] - self.people[i]

    def questions(self) -> list[dict]:
        return [dict(points=self.zyx, angle=self.angle, across=True)]

    def judge(self, found, old, bands) -> dict:
        """`found`, `old`: the unrolling's turns at the marks, and those of the unrolling to compare with (or None). Two readings: "nearest"
        takes the turn that passes at the mark, a mark without one is not judged; "between" takes every mark by its place between two turns."""
        winding = np.floor((old or found)[0].at)
        out = dict(marks=len(self.line), marks_without_a_turn=self._alone(found[0]))
        for name, read in (("nearest", lambda p: p.nearest(self.limit)), ("between", lambda p: p.between())):
            out[name] = self._by_band(read(found[0]), winding, bands)
            if old:
                out[name + "_against"] = self._compare(read(found[0]), read(old[0]), winding, bands)
        out["whole_lines"] = self._whole(found[0], old and old[0])
        if old:
            out["marks_without_a_turn_against"] = self._alone(old[0])
        return out

    def _alone(self, places) -> int:
        return int((~(np.abs(places.distance) <= self.limit)).sum())

    def _whole(self, found, old) -> dict:
        """Lines of four marks and more, each as a whole: right if as many turns lie between its first and its last mark as people counted sheets.
        With two unrollings the ends are the outermost marks where both have a turn, which cuts some lines short (`cut_short`; `exact_alone`: the
        older unrolling judged without the other). A mark takes the turn that LeastAcross says: A table of corrected turns has no grid points; there a mark
        takes the turn nearest to it, within 45 voxels."""
        used = (old, found) if old else (found,)
        rule = all(p.least_across is not None for p in used)
        turn = np.stack([p.least_across if rule else p.nearest(REACH) for p in used])
        ends, rows = np.flatnonzero(np.r_[True, self.line[1:] != self.line[:-1], True]), []

        def whole(has, a, b):                                                # the outermost marks with a turn; people's sheets between them
            k = a + np.flatnonzero(has[a:b])
            return (k[0], k[-1], self.people[k[-1]] - self.people[k[0]]) if len(k) > 1 else (a, a, np.nan)
        for a, b in zip(ends[:-1], ends[1:]):
            i, j, people = whole(np.isfinite(turn).all(0), a, b)
            if b - a < 4 or np.isnan(people):
                continue
            k, m, alone = whole(np.isfinite(turn[0]), a, b)
            t = turn[:, j] - turn[:, i]
            rows.append((np.median(used[0].at[a:b][np.isfinite(turn[0, a:b])]), people, t[-1], t[0], turn[0, m] - turn[0, k] - alone,
                         people < self.people[b - 1] - self.people[a], self.zyx[a:b, 0].mean(), self.drawn[a]))
        r = np.array(rows, float).reshape(-1, 8)
        out = dict(rule="least across" if rule else "nearest", lines=[dict(line=int(q[7]), winding=round(float(q[0]), 1), z=round(float(q[6])), people=int(q[1]), turns=int(q[2]))
                          | (dict(turns_before=int(q[3])) if old else {}) for q in r], windings={})
        for first, end in ZONES:
            q = r[(r[:, 0] >= first) & (r[:, 0] < end)]
            got = dict(lines=len(q), people=int(q[:, 1].sum()), cut_short=int(q[:, 5].sum()), exact_alone=int((q[:, 4] == 0).sum()))
            for t, name in ((q[:, 2], ""), (q[:, 3], "_before"))[:len(used)]:
                wrong = np.abs(t - q[:, 1])
                got |= {"exact" + name: int((wrong == 0).sum()), "off_by_one" + name: int((wrong == 1).sum()), "turns" + name: int(t.sum())}
            out["windings"]["all" if end - first == 999 else f"{first} up" if end == 999 else f"{first}-{end - 1}"] = got
        return out

    def _by_band(self, turn, winding, bands) -> dict:
        i, j, apart = self.pairs()
        wrong = np.round(turn[j] - turn[i]) - apart
        out = {}
        for first, end, name in bands:
            m = (winding[i] >= first) & (winding[i] < end)
            out[name] = _count(self.drawn[i][m], wrong[m])
            out[name]["by_distance"] = {}
            for low, high in DISTANCES:
                k = m & (apart >= low) & (apart <= (high or np.inf))
                label = f"{low} up" if high is None else f"{low}-{high}" if high > low else f"{low}"
                out[name]["by_distance"][label] = _count(self.drawn[i][k], wrong[k])
        return out

    def _compare(self, new, old, winding, bands) -> dict:
        """The pairs that both unrollings let us judge; and those that only one of them does, because a hole where an unrolling is wrong would
        look like a gain. A step is a pair of neighbouring sheets."""
        i, j, apart = self.pairs()
        now, before = (np.round(turn[j] - turn[i]) - apart for turn in (new, old))
        has, had = np.isfinite(now), np.isfinite(before)
        now, before, out = now == 0, before == 0, {}
        for first, end, name in bands:
            here = (winding[i] >= first) & (winding[i] < end)
            m, only_now, only_before = here & has & had, here & has & ~had, here & had & ~has
            step, group = m & (apart == 1), self.drawn[i][m]
            gain, spread = share(group, now[m].astype(float) - before[m])
            out[name] = dict(
                pairs=int(m.sum()), lines=len(np.unique(group)), before=share(group, before[m] * 1.0)[0],
                right=share(group, now[m] * 1.0)[0], difference=gain, range=spread,
                pairs_put_right=int((m & now & ~before).sum()), pairs_broken=int((m & ~now & before).sum()),
                steps=int(step.sum()), steps_put_right=int((step & now & ~before).sum()),
                steps_broken=int((step & ~now & before).sum()),
                pairs_only_before=int(only_before.sum()), right_only_before=share(self.drawn[i][only_before], before[only_before] * 1.0)[0],
                pairs_only_now=int(only_now.sum()), right_only_now=share(self.drawn[i][only_now], now[only_now] * 1.0)[0])
        return out

    def show(self, result, against) -> list[str]:
        out = []
        for name, words in (("nearest", f"the turn within {self.limit:g} voxels of a mark"),
                            ("between", "every mark, by its place between two turns")):
            rows = []
            for band, r in result[name].items():
                rows.append((band, r))
                if name == "nearest":
                    rows += [(f"  {k} apart", q) for k, q in r["by_distance"].items() if q["pairs"]]
            r = [q for _, q in rows]
            out.append(text(f"{self.title}: {words}", (
                ("windings", [k for k, _ in rows]), ("pairs judged", [f"{q['judged']} of {q['pairs']}" for q in r]),
                ("right", [percent(q["right"]) for q in r]), ("95% range", [span(q["range"]) for q in r]),
                ("too few", [q["too_few"] for q in r]), ("too many", [q["too_many"] for q in r]), ("lines", [q["lines"] for q in r]))))
            if against:
                c = result[name + "_against"]
                r = c.values()
                out.append(text(f"Against {against}, on the pairs that both let us judge", (
                    ("windings", c), ("pairs", [q["pairs"] for q in r]), ("before", [percent(q["before"]) for q in r]),
                    ("now", [percent(q["right"]) for q in r]), ("points", [points(q["difference"]) for q in r]),
                    ("95% range", [span(q["range"], 1) for q in r]),
                    ("steps put right", [f"{q['steps_put_right']} of {q['steps']}" for q in r]),
                    ("steps broken", [q["steps_broken"] for q in r]), ("lines", [q["lines"] for q in r]),
                    ("judged only before", [f"{q['pairs_only_before']} ({percent(q['right_only_before'], 0)} right)" for q in r]),
                    ("only now", [f"{q['pairs_only_now']} ({percent(q['right_only_now'], 0)} right)" for q in r]))))
        w = result["whole_lines"]["windings"]
        columns = [("windings", w), ("lines", [q["lines"] for q in w.values()]), ("cut short", [q["cut_short"] for q in w.values()]),
                   ("people's sheets", [q["people"] for q in w.values()])]
        columns += [(f"exact, {against} alone", [q["exact_alone"] for q in w.values()])] if against else []
        for name, words in (("_before", " before"), ("", " now" if against else ""))[0 if against else 1:]:
            columns += [(head + words, [q[key + name] for q in w.values()]) for head, key in (("exact", "exact"), ("off by one", "off_by_one"), ("turns", "turns"))]
        how = "a mark in a hole takes a neighbouring turn" if result["whole_lines"]["rule"] == "least across" else "the turn nearest to a mark"
        out.append(text(f"{self.title}, whole lines from the first to the last mark ({how})", columns))
        return out


def _count(group, wrong) -> dict:
    """`wrong` = turns of the unrolling minus people's, per pair, NaN = not judged."""
    f = np.isfinite(wrong)
    right, spread = share(group[f], (wrong[f] == 0) * 1.0)
    return dict(right=right, range=spread, judged=int(f.sum()), pairs=len(wrong), lines=len(np.unique(group[f])),
                too_few=int((wrong[f] < 0).sum()), too_many=int((wrong[f] > 0).sum()))


def read_lines(path, axis: Axis, only=None, limit: float = 10.0) -> Marks:
    """relative_windings.json of the spiral dataset: {"collections": {line: {"points": {..: {"wind_a": number, "p": [x, y, z]}}}}}.
    `only`: numbers of the lines to keep."""
    with open(path, encoding="utf-8") as f:
        lines = json.load(f)["collections"]
    got = []
    for name, c in lines.items():
        p = np.array(sorted((q["wind_a"], *q["p"][::-1]) for q in c["points"].values()), float)
        if len(p) > 1 and (only is None or int(name) in only):
            line = np.full(len(p), int(name))
            got.append((line, p[:, 0], p[:, 1:], np.unwrap(axis.angle(p[:, 1:]), period=1.0), line))
    if not got:
        raise ValueError(f"no counting line in {path}")
    return Marks("All pairs of marks on people's counting lines", *(np.concatenate(v) for v in zip(*got)), limit)


def read_beside(path, axis: Axis, distance: float, only=None, limit: float = 10.0) -> Marks:
    """Places beside the marks, on the same sheets. The .npz holds P [directions, marks, distances, 3] (z y x), ok [directions, marks],
    line and people [marks], dist [distances] in voxels; the first distance is the mark itself. Each direction counts as a line of its own,
    but the directions of one line are drawn together."""
    with np.load(path, allow_pickle=False) as f:
        at = np.flatnonzero(np.isclose(f["dist"], distance))
        if not len(at):
            raise ValueError(f"{path} has places at {f['dist'].tolist()} voxels, not at {distance}")
        P, ok, line, people = f["P"].astype(float), f["ok"], f["line"], f["people"]
    keep = np.ones(len(line), bool) if only is None else np.isin(line, list(only))
    order = np.lexsort((people, line))
    got = []
    for d in range(len(P)):
        followed = np.zeros(len(line))
        for k in np.unique(line):
            i = order[line[order] == k]
            followed[i] = np.unwrap(axis.angle(P[d, i, 0]), period=1.0)
        i = order[(ok[d] & keep & np.isfinite(P[d, :, at[0]]).all(-1))[order]]
        q = P[d, i, at[0]]
        angle = axis.angle(q)
        got.append((line[i] + d * (line.max() + 1), people[i], q, angle + np.round(followed[i] - angle), line[i]))
    title = f"The same, {distance:g} voxels beside the marks on the same sheets"
    return Marks(title, *(np.concatenate(v) for v in zip(*got)), limit)
