"""Hand-checked pieces of papyrus sheets.

Each piece is one sheet, so a right unrolling has a turn on it. A piece halfway between two turns is a sheet that was left out. Turns that
have nothing to do with the pieces would also hit some of them: that share stands beside every result.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .axis import Axis
from .table import number, percent, points, share, span, text

ON, HALFWAY = 0.25, 0.30             # distance to the nearest turn as a part of the distance between the two turns around it
APART_UM = 60.0                      # halfway also means at least this far from both turns
CLOSE_UM = 150.0                     # two turns nearer to each other than this are too close to tell
BOX = 1000.0                         # voxels: what lies in one box is one place when the 95% range is drawn


@dataclass
class Pieces:
    zyx: np.ndarray                  # points on the pieces, their angle (turns), the piece's number and the area each point stands for
    angle: np.ndarray
    piece: np.ndarray
    cm2: np.ndarray
    start: np.ndarray                # pairs of points on two sheets that lie on each other, and their angles
    end: np.ndarray
    start_angle: np.ndarray
    end_angle: np.ndarray
    voxel_um: float = 9.6

    @classmethod
    def read(cls, path, axis: Axis, voxel_um: float = 9.6, held_back: bool = False) -> "Pieces":
        """The file that `crossdate.judge.sample_pieces` writes. held_back: only what a test version of the numbering hasn't seen."""
        with np.load(path, allow_pickle=False) as f:
            k, pairs = (f["held_back"], f["pair_held_back"]) if held_back else (slice(None), slice(None))
            zyx, followed, piece, cm2 = (f[q][k] for q in ("zyx", "angle", "piece", "cm2"))
            start, end = f["pair_from"][pairs], f["pair_to"][pairs]
        zyx, start, end = (v.astype(float) for v in (zyx, start, end))
        angle, a, b = (axis.angle(v) for v in (zyx, start, end))
        return cls(zyx, angle + np.round(followed - angle), piece, cm2.astype(float), start, end, a, b + np.round(a - b), voxel_um)

    def questions(self) -> list[dict]:
        quick = dict(starts=1, window=2)
        return [dict(points=self.zyx, angle=self.angle, **quick), dict(points=self.start, angle=self.start_angle, **quick),
                dict(points=self.end, angle=self.end_angle, **quick)]

    def sort(self, places) -> dict:
        """For every point: judged at all, on a turn, between two turns, too close to tell; and the two shares that turns would reach that
        have nothing to do with the pieces (every piece moved by a random part of a turn)."""
        inside, outside = -places.inside_distance * self.voxel_um, places.outside_distance * self.voxel_um
        with np.errstate(invalid="ignore"):
            gap, near = inside + outside, np.minimum(inside, outside)
            wide = gap >= CLOSE_UM
            halfway = np.maximum(HALFWAY, APART_UM / np.maximum(gap, 1e-9))
            return dict(judged=np.isfinite(gap), on_a_turn=wide & (near <= ON * gap), between_turns=wide & (near >= halfway * gap),
                        too_close_to_tell=gap < CLOSE_UM, on_a_turn_by_chance=wide * 2 * ON,
                        between_turns_by_chance=np.where(wide, np.maximum(1 - 2 * halfway, 0), 0.0))

    def judge(self, found, old, bands) -> dict:
        """`found`, `old`: what the unrolling, and the one to compare with (or None), have at the points of `questions`."""
        now, before = self.sort(found[0]), self.sort(old[0]) if old else None
        step, step_before = (None if p is None else p[2].between() - p[1].between() for p in (found, old))
        at, at_pair = (np.floor((old or found)[k].at) for k in (0, 1))
        judged, paired = now["judged"], np.isfinite(step)
        if old:                                                                      # only points that both let us judge; the others are told
            only_now, only_before = judged & ~before["judged"], before["judged"] & ~judged
            judged, paired = judged & before["judged"], paired & np.isfinite(step_before)
        box, pair_box, out = _boxes(self.zyx), _boxes(self.start), {}
        for first, end, name in bands:
            m = judged & (at >= first) & (at < end)
            r = dict(cm2=float(self.cm2[m].sum()), pieces=len(np.unique(self.piece[m])), places=len(np.unique(box[m])))
            for key in ("on_a_turn", "between_turns", "too_close_to_tell"):
                r[key], r[key + "_range"] = share(box[m], now[key][m] * 1.0, self.cm2[m])
            for key in ("on_a_turn", "between_turns"):
                chance = key + "_by_chance"
                r[chance] = share(box[m], now[chance][m], self.cm2[m])[0]
                if old:                                                              # more turns alone also change the share: take chance off
                    r[key + "_before"] = share(box[m], before[key][m] * 1.0, self.cm2[m])[0]
                    r[chance + "_before"] = share(box[m], before[chance][m], self.cm2[m])[0]
                    change = (now[key][m] * 1.0 - now[chance][m]) - (before[key][m] * 1.0 - before[chance][m])
                    r[key + "_beyond_chance"], r[key + "_beyond_chance_range"] = share(box[m], change, self.cm2[m])
            if old:
                r["cm2_only_now"], r["cm2_only_before"] = (float(self.cm2[k & (at >= first) & (at < end)].sum()) for k in (only_now, only_before))
            m = paired & (at_pair >= first) & (at_pair < end)
            r["neighbours"] = int(m.sum())
            r["next_sheet"], r["next_sheet_range"] = share(pair_box[m], step[m])
            if old:
                r["next_sheet_before"] = share(pair_box[m], step_before[m])[0]
                r["next_sheet_difference"], r["next_sheet_difference_range"] = share(pair_box[m], step[m] - step_before[m])
            out[name] = r
        return out

    def show(self, result, against) -> list[str]:
        r = result.values()
        out = [text("Hand-checked pieces of sheets (area), and turns from one piece to the next sheet's (1.00 is right)", (
            ("windings", result), ("cm2", [f"{q['cm2']:.0f}" for q in r]),
            ("on a turn", [percent(q["on_a_turn"], 0) for q in r]), ("95% range", [span(q["on_a_turn_range"]) for q in r]),
            ("by chance", [percent(q["on_a_turn_by_chance"], 0) for q in r]),
            ("between turns", [percent(q["between_turns"], 0) for q in r]), ("95% range", [span(q["between_turns_range"]) for q in r]),
            ("by chance", [percent(q["between_turns_by_chance"], 0) for q in r]),
            ("too close", [percent(q["too_close_to_tell"], 0) for q in r]), ("places", [q["places"] for q in r]),
            ("next sheet", [number(q["next_sheet"]) for q in r]), ("95% range", [span(q["next_sheet_range"], 2, 1) for q in r]),
            ("pairs", [q["neighbours"] for q in r])))]
        if against:
            columns = [("windings", result)]
            for key, words in (("on_a_turn", "on a turn"), ("between_turns", "between turns")):
                for when, what in (("_before", "before"), ("", "now")):
                    columns += [(f"{words} {what}", [percent(q[key + when], 0) for q in r]),
                                ("by chance", [percent(q[key + "_by_chance" + when], 0) for q in r])]
                columns += [("change beyond chance", [points(q[key + "_beyond_chance"]) for q in r]),
                            ("95% range", [span(q[key + "_beyond_chance_range"], 1) for q in r])]
            columns += [("cm2", [f"{q['cm2']:.0f}" for q in r]), ("only before", [f"{q['cm2_only_before']:.0f}" for q in r]),
                        ("only now", [f"{q['cm2_only_now']:.0f}" for q in r])]
            out.append(text(f"Against {against}, on the points that both let us judge", columns))
            out.append(text("Turns from one piece to the next sheet's, on the pairs that both let us judge", (
                ("windings", result), ("before", [number(q["next_sheet_before"]) for q in r]), ("now", [number(q["next_sheet"]) for q in r]),
                ("change", [number(q["next_sheet_difference"], 3, "+") for q in r]),
                ("95% range", [span(q["next_sheet_difference_range"], 3, 1) for q in r]), ("pairs", [q["neighbours"] for q in r]))))
        return out


def _boxes(zyx):
    return np.unique(np.floor(zyx / BOX).astype(int), axis=0, return_inverse=True)[1].reshape(-1)
