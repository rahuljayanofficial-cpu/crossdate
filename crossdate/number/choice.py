"""The choice among whole turns: which of those in question does the result have, and what speaks for it?

Solutions at other prices differ by whole turns (switches.py). Whether such a turn is there is decided by witnesses that know no price. The decision
stands in a small settings file, and `crossdate.number solve --choice FILE` makes the result from it in one go:

    {"solutions": [{"missed": 0.15}, {"missed": 0.3}],
     "turns": [{"winding": 80.3, "sectors": [80.5, 80.6, ...], "heights": [7900, 17100], "in": false}, ...]}

    solutions   the prices in which each of the other solutions differs from the run's own (prices.Prices)
    turns       every whole turn that tells all these solutions apart: where it lies in the fit, in the middle and in every twelfth of the circle,
                between which heights, and whether the result has it. It is known again by its windings

A file without "turns" changes nothing. The run then lists the turns in question in `in_question.json`, in the same form, each as the run's own solution
has it. With another word behind "in" that file is the choice for the next run.

`evidence` calls the first of the witnesses: what v3 and m7 see of every turn in question all the way round (circle.py), next to turns whose answer is
known.
"""
from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import stages, switches
from .circle import HIGH, ZONE, Witness, vote, without
from .crossings import NONE, Crossings
from .folder import Folder
from .graph import Graph
from .prices import Prices

NEAR = 2.5                                                     # windings: so far may a turn lie from the place in the file, where another run finds it
OWN = "this run"                                               # name of the run's own solution
KNOWN, RAYS, TRUE = range(50, 136), 200, (64, 122)             # numbers of the turns that are taken out one by one. True ones for comparison are those that
#                                                                have so many rays, lie at these windings of the fit,
APART = ZONE + 2                                               #   and so many turns away from every one in question, which else would lie in their zone.
SHARED = 2 * ZONE + 1                                          # A true turn is held only against those that are further away from it than this
FORCED = range(57, 122, 4)                                     # from each of these numbers on a turn is put in by force (switches.WIDE)


# ---- the settings file

def read(path) -> tuple[list[dict], list[dict] | None]:
    """The other solutions, and the turns with a decision (None: nothing is decided yet)"""
    file, names = json.loads(Path(path).read_text("utf-8")), [f.name for f in fields(Prices)]
    for price in file["solutions"]:
        if not price or any(k not in names for k in price):
            raise ValueError(f"{path}: each solution differs in one or more of these prices: {', '.join(names)}")
    return file["solutions"], file.get("turns")


def write(path, solutions: list[dict], turns: list[switches.Turn], has) -> None:
    lines = [json.dumps({"winding": t.winding, "sectors": t.sectors, "heights": t.heights, "in": bool(x)}) for t, x in zip(turns, has)]
    Path(path).write_text(f'{{"solutions": {json.dumps(solutions)},\n "turns": [' + ",\n           ".join(lines) + "]}\n", "utf-8")


def wanted(turns: list[switches.Turn], listed: list[dict]) -> list[bool]:
    """Does the file want the whole turns that were found? Every one that was found has to be in the file, and every one in the file has to be found"""
    apart = [[_apart(t, entry) for entry in listed] for t in turns]
    nearest = [int(np.argmin(row)) if row and min(row) <= NEAR else None for row in apart]
    for t, k in zip(turns, nearest):
        if k is None or nearest.count(k) > 1:
            raise ValueError(f"the choice says nothing clear about the whole turn at winding {t.winding}; in_question.json has all that were found")
    for k, entry in enumerate(listed):
        if k not in nearest:
            raise ValueError(f"the choice speaks of a whole turn at winding {entry['winding']}, but no two solutions differ there; in_question.json has all that do")
    return [bool(listed[k]["in"]) for k in nearest]


def named(price: dict) -> str:
    return ", ".join(f"{k} {v:g}" for k, v in price.items())


def _apart(turn: switches.Turn, entry: dict) -> float:
    """Windings between a turn that was found and one of the file, the middle one of all sectors that both know"""
    both = [abs(a - b) for a, b in zip(turn.sectors, entry.get("sectors") or []) if a is not None and b is not None]
    return float(np.median(both)) if both else abs(turn.winding - entry["winding"])


# ---- the turns in question

class Question(NamedTuple):
    turns: list                                                # switches.Turn: the whole turns that tell the solutions apart
    has: list                                                  # which of them the run's own solution has
    solutions: list                                            # numbers of the crossings in every solution, fewest turns first

    @classmethod
    def ask(cls, solutions: dict, c: Crossings, g: Graph) -> Question:
        """solutions: name -> numbers, the run's own ones under OWN"""
        order, turns = switches.in_order(solutions, c), switches.between(solutions, c, g)
        return cls(turns, [order.index(OWN) >= order.index(t.more) for t in turns], [solutions[k] for k in order])

    def save(self, path) -> None:
        t = self.turns
        np.savez_compressed(path, has=np.array(self.has, bool), solutions=np.array(self.solutions, np.int16), winding=np.array([x.winding for x in t], float),
                            sectors=np.array([x.sectors for x in t], float).reshape(len(t), 12), beyond=np.packbits([x.beyond for x in t], axis=1) if t else [],
                            fewer=np.array([x.fewer for x in t], str), more=np.array([x.more for x in t], str), heights=np.array([x.heights for x in t], int))

    @classmethod
    def load(cls, path) -> Question:
        with np.load(path) as f:
            f = {k: f[k] for k in f.files}
        many = f["solutions"].shape[1]
        turns = [switches.Turn(str(a), str(b), np.unpackbits(beyond, count=many).astype(bool), float(w), [None if np.isnan(x) else float(x) for x in s], tuple(h.tolist()))
                 for a, b, beyond, w, s, h in zip(*(f[k] for k in ("fewer", "more", "beyond", "winding", "sectors", "heights")))]
        return cls(turns, f["has"].tolist(), list(f["solutions"].astype(np.int32)))

    def switched(self, g: Graph, n, wants) -> switches.Zone:
        """The run's own solution n (all nodes of g) with these turns and no others, ready to be solved"""
        return switches.switched(g, n, self.solutions, self.turns, self.has, wants)


# ---- what the witnesses say

def evidence(folder, threads: int = 4, out=print) -> dict:
    """What v3 and m7 see of every turn in question, each switched by itself in the run's own solution. And the same for turns whose answer is known: true
    ones, the solution's own turns taken out by their number, and false ones, put in by force. It goes to circle.json in the folder of the run"""
    work = Folder(folder, out=out)
    c, g, q = Crossings.load(work["crossings"]), Graph.load(work["graph"]), Question.load(work["question"])
    load = lambda name, *keys: [np.load(work[name])[k] for k in keys]
    (n, spread, first), (block, z) = load("solution", "n", "spread", "first"), load("graph", "block", "z")
    numbers = lambda m: np.where(spread < 0, NONE, m)[:len(c)].astype(np.int32)

    def solve(zone: switches.Zone):
        at = zone.nodes
        return numbers(zone.numbers(stages.solve_all(zone.graph, z[at], first, zone.n[at], block[at], threads).n))

    def alone(k, path):
        np.savez_compressed(path, n=solve(q.switched(g, n, [has != (i == k) for i, has in enumerate(q.has)])))

    def by_force(path):
        np.savez_compressed(path, beyond=np.packbits([solve(switches.forced(g, n, low)) > numbers(n) for low in FORCED], axis=1))

    own, turns = numbers(n), {}                                # name of a turn -> numbers without it, and which crossings lie beyond it
    for k, turn in enumerate(q.turns):
        work.step(f"alone_{k + 1}", lambda path, k=k: alone(k, path), ["solution", "question"], turn=k)
        other, = load(f"alone_{k + 1}", "n")
        fewer, more = (other, own) if q.has[k] else (own, other)
        turns["question", k] = fewer, more > fewer
    work.step("forced", by_force, ["solution"], turns=list(FORCED))
    for low, beyond in zip(FORCED, np.unpackbits(load("forced", "beyond")[0], axis=1, count=len(c)).astype(bool)):
        turns["false", low] = own, beyond
    for number in KNOWN:
        turns["true", number] = without(own, number)

    rise = load("v3", "rise")[0] if work["v3"].exists() else None
    said = {who: _table(Witness(c, rises), turns) for who, rises in (("v3", rise), ("m7", None)) if who == "m7" or rise is not None}
    for who, rows in said.items():
        for kind in ("true", "false"):
            hidden = [r["hidden"] for r in rows if r["kind"] == kind]
            votes = [r["vote"] for r in rows if r["kind"] == kind]
            work.say(f"{who}: {len(hidden)} {kind} turns are hidden in {100 * np.nanmin(hidden):.0f} to {100 * np.nanmax(hidden):.0f}% of the cells; votes for them "
                     f"{votes.count(1)}, against {votes.count(-1)}, open {votes.count(0)}")
        for r in rows:
            if r["kind"] == "question":
                turn, has = q.turns[r["turn"]], q.has[r["turn"]]
                work.say(f"{who}: whole turn {r['turn'] + 1} at winding {turn.winding:5.1f} ({'in' if has else 'not in'} the solution): {r['words']} | vote {r['vote']}")
    (work.path / "circle.json").write_text(json.dumps(said, indent=1), "utf-8")
    return said


def _table(w: Witness, turns: dict) -> list[dict]:
    """One row for every turn that is judged: those in question, the true ones and the false ones, each with its vote"""
    asked = {name: w.ask(*turn) for name, turn in turns.items()}
    w.low = float(np.floor(min(w.c.z[row].min() for (kind, _), (row, *_) in asked.items() if kind == "true" and len(row)) / HIGH) * HIGH)
    seen = {name: w.judge(*rays) for name, rays in asked.items()}
    question = [s.at for (kind, _), s in seen.items() if kind == "question"]
    clear = lambda s: s.rays >= RAYS and all(abs(s.at - at) >= APART for at in question)
    true = {name: s for name, s in seen.items() if name[0] == "true" and clear(s) and TRUE[0] <= s.winding <= TRUE[1]}
    false = {name: s for name, s in seen.items() if name[0] == "false" and clear(s)}
    hidden = lambda turns_: [s.hidden for s in turns_]
    rows = []
    for name, s in seen.items():
        if name[0] == "true" and name in true:
            against = hidden(t for t in true.values() if abs(t.at - s.at) > SHARED), hidden(false.values())
        elif name[0] == "question" or name in false:
            against = hidden(true.values()), hidden(f for other, f in false.items() if other != name)
        else:
            continue
        rows.append(dict(kind=name[0], turn=int(name[1]), **{k: v for k, v in s._asdict().items()}, vote=vote(s.hidden, *against), words=str(s)))
    return rows
