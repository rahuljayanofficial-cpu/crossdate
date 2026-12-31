"""Do rays that the numbering hasn't seen fit to it?

A test version does without some of the rays (`crossings.left_out`): single ones between others, and all that enter certain holes. When its turns are laid,
every crossing of such a ray lies somewhere between two turns of the table. Two crossings of one ray have to be as many turns apart there as the ray
has counted sheets between them, give or take less than half a turn.

m7 misses sheets, so a ray's own count can be wrong. Only runs of sure steps are asked, by the rule of the recount (`recount.count.sure`): m7 and v3 both
count one sheet, v3's wrap position rises by about one, and the waves of the cosine or the lines beside the ray say one as well.

The published fit is asked the same: how many of its own turns lie between the two crossings?

v3 learned on the lower two thirds of its scans only (docs/METHOD.md, step 1). The heights above that, where it can know nothing of this scroll from
its training, stand in a line of their own.
"""
from __future__ import annotations

import numpy as np

from ..judge.table import percent, share, span, text
from ..judge.turns import Table
from .crossings import Crossings, Steps, left_out

APART = {"1 sheet": (1,), "3 to 7 sheets": (3, 4, 5, 6, 7)}    # between the two crossings of a pair
WINDINGS = ((64, 78), (78, 92), (92, 108), (108, 130), (64, 130))        # of the fit, half-way between the two
HEIGHTS = 1000                                                 # voxels
FEWEST = 200                                                   # a line of the result has so many pairs at least


def between_turns(table: Table, winding, turn, z, part: int = 20_000) -> np.ndarray:
    """Between which two turns of the table does a place lie? 64.3: from turn 64 three tenths of the way to turn 65. The place is given in the map
    that the table was laid in"""
    out = np.empty(len(winding))
    for a in range(0, len(out), part):
        b = slice(a, a + part)
        lines, w = table.at(turn[b], z[b]), np.asarray(winding[b], float)                    # [turns, places]
        i, k = np.clip((lines <= w).sum(0) - 1, 0, len(lines) - 2), np.arange(len(w))
        low, high = lines[i, k], lines[i + 1, k]
        out[b] = table.first + i + (w - low) / np.maximum(high - low, .02)
    return out


def pairs(c: Crossings, s: Steps, sure, asked):
    """All pairs of crossings on one run of sure steps, both among `asked` (a mask): i, j, how many sheets the ray has counted from i to j, and
    the entry of APART"""
    row = np.flatnonzero(asked)
    run = np.cumsum(~(np.r_[False, np.diff(row) == 1] & s.follows[row] & sure[row]))          # a new one begins where no sure step ends
    along, found = np.cumsum(s.count), []
    for k, sheets in enumerate(APART.values()):
        for g in sheets:
            i = np.flatnonzero(run[g:] == run[:-g])
            found.append((row[i], row[i + g], along[row[i + g]] - along[row[i]], np.full(len(i), k)))
    return tuple(np.concatenate(v) for v in zip(*found))


def judge(c: Crossings, s: Steps, sure, table: Table, calm, unseen: float = np.inf) -> dict:
    """The share of the pairs on which the turns agree with the count. First for the single rays, by winding and by height, then inside the holes.
    sure: does a sure step end in the crossing? calm(rows): the windings of these crossings in the map of the table. unseen: the height from which up v3
    was not taught"""
    _, hole, single = left_out(c)
    result, holes = (_judge(c, s, sure, asked, table, calm, unseen) for asked in (single, hole))
    return result | {f"in the holes, {k}": holes[k] for k in (_name(*WINDINGS[-1]), _untaught(unseen)) if k in holes}


def _name(first, last) -> str:
    return f"windings {first} to {last}"


def _untaught(unseen) -> str:
    return f"heights {unseen:,.0f} and up, which v3 was not taught on"


def _judge(c, s, sure, asked, table, calm, unseen) -> dict:
    row = np.flatnonzero(asked & table.covers(c.z))
    ours = np.full(len(c), np.nan)
    ours[row] = between_turns(table, calm(row), c.turn[row], c.z[row])
    i, j, count, apart = pairs(c, s, sure, np.isfinite(ours))
    right = {name: np.abs(x[j] - x[i] - count) < .5 for name, x in (("published", c.winding.astype(float)), ("ours", ours))}
    w, z = (c.winding[i].astype(float) + c.winding[j]) / 2, np.floor(c.z / HEIGHTS)
    lines = {_name(a, b): (w >= a) & (w < b) for a, b in WINDINGS}
    everywhere = lines[_name(*WINDINGS[-1])]
    lines |= {f"heights {h * HEIGHTS:,.0f} to {(h + 1) * HEIGHTS:,.0f}": everywhere & (z[i] == h) & (z[j] == h) for h in np.unique(z)}
    lines[_untaught(unseen)] = everywhere & (np.minimum(c.z[i], c.z[j]) >= unseen)
    place, result = np.floor(c.turn[i] * 36) + 36 * np.floor(c.z[i] / 200), {}
    for name, m in lines.items():
        by = {label: m & (apart == k) for k, label in enumerate(APART)}
        if min(q.sum() for q in by.values()) >= FEWEST:
            result[name] = {label: _shares(place[q], {who: r[q] for who, r in right.items()}) for label, q in by.items()}
    return result


def _shares(place, right) -> dict:
    (published, _), (ours, range_) = (share(place, right[who].astype(float)) for who in ("published", "ours"))
    return dict(pairs=len(place), published=published, ours=ours, range=range_)


def show(result: dict) -> str:
    if not result:
        return f"fewer than {FEWEST} pairs of crossings on the rays that were left out: too few to say something"
    columns = [("", list(result))]
    for label in APART:
        r = [line[label] for line in result.values()]
        columns += [(f"pairs {label} apart", [f"{q['pairs']:,}" for q in r]), ("published", [percent(q["published"]) for q in r]),
                    ("ours", [percent(q["ours"]) for q in r]), ("95% range", [span(q["range"], 1) for q in r])]
    return text("Rays that were left out: on how many pairs of crossings do the turns agree with the ray's count?", columns)
