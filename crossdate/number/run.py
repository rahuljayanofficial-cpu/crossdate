"""From counted rays to a table of turns, step by step.

Every step reads the files of the steps before it and writes one of its own (folder.py):

    crossings.npz   the crossings in the coordinates of the fit
    links.npz       pairs of them on one sheet of the prediction m7
    ties.npz        pairs of them on one hand-checked piece                       where pieces are given
    v3.npz          what v3 says about the steps, and its position at the crossings       where v3's folders are given
    graph.npz       all of this with its prices
    solution.npz    the best number of every node, and the flow that proves it. With heights that come first (stages.py) there are solution_1.npz ...
                    before it, the same after every stage
    numbers.npz     the number of every crossing
    how_sure.npz    how sure each of these numbers is, 0 to 100
    calm.npz        the fit's map without its peaks, in which the turns are laid
    turns.npz       where every turn lies, for crossdate.export
    foreseen.npz    of a test version: do the rays that were left out fit to these turns? foreseen.json has it for people

With a choice among whole turns (choice.py) there are more files between solution.npz and numbers.npz:

    other_1.npz ... the numbers at other prices
    question.npz    the whole turns by which all these solutions differ, and in_question.json, the same for people
    zone.npz        the graph of everything that may move when turns are switched
    switched.npz    its best numbers and their flow, in stages like the solution
"""
from __future__ import annotations

import functools
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from ..recount import rays as R
from ..recount.sources import describe
from ..recount.volume import Volume
from . import blocks, choice, exact, foreseen, how_sure, links, pieces, stages, witness
from .crossings import FIRST, NONE, TRUSTED, Crossings, in_the_fit, left_out, steps, touching
from .folder import Folder
from .graph import KINDS, SCALE, Graph
from .prices import COUNTED_ON, Prices, begin, build, carry

STEPS = ("crossings", "links", "ties", "v3", "graph", "solution", "numbers", "how_sure", "calm", "turns", "foreseen")
CHUNKS = 400                                                   # of m7 in memory, as bits: .9 MB each. A cube of links.joined touches 27 of them


@dataclass
class Run:
    out: str                                                   # folder for everything that is made
    fit: str                                                   # the team's checkpoint, or its numbers as .npz
    axis: str                                                  # villa's umbilicus.json
    rays: str                                                  # a ray file, see recount/rays.py
    pieces: str | None = None                                  # points on hand-checked pieces, `judge.sample_pieces --for-number`
    hold_back: bool = False                                    # a test version: half of the pieces and some of the rays are kept for the judge
    v3: tuple = ()                                             # folders of `recount read --keep-cubes` and `recount count`
    scroll: str = "PHercParis4"                                # an entry of recount/sources.py, or a JSON file like one
    m7: str | None = None                                      # another address than the scroll's
    heights: tuple | None = None                               # only rays that touch these heights of the scan
    first: int = FIRST                                         # the table goes from this turn
    last: int | None = None                                    #   to this one. None: to the highest number that there is
    trusted: float = TRUSTED                                   # up to this turn the fit's own numbers are right
    prices: Prices = Prices()
    by_height: bool | None = None                              # see prices.build. None: yes on the scroll on which these shares were counted
    only_seen: bool = False                                    # see there, too
    best_first: tuple = ()                                     # heights of the fit that are solved first, pairs of from and to, see stages.py
    choice: str | None = None                                  # a settings file, see choice.py
    until: str | None = None                                   # the last step to make, one of STEPS
    anew: str | None = None                                    # the first step to make anew, though it may be there: after a change in the program
    threads: int = 4
    share: tuple = ()                                          # folders of other runs: steps that are the same there are taken over

    def __post_init__(self):
        self.work, self.of = Folder(self.out, self.share, self.anew), describe(self.scroll)
        self.say = self.work.say
        if self.by_height is None:
            self.by_height = self.scroll == COUNTED_ON
        self.counted, self.cubes = (sorted(p for f in self.v3 for p in Path(f).rglob(name) if not p.name.endswith(".part.npz"))
                                    for name in ("counted_*.npz", "cubes_*.zarr.zip"))

    def all(self) -> bool:
        """-> False if `until` ends it before a solution is there"""
        for path in self._steps():
            if path.stem == self.until:
                self.say(f"{path.name} was the last step that is wanted")
                break
        return self.work["solution"].exists()

    def _steps(self):
        """Makes one file after the other"""
        do, given = self.work.step, ["links"] + ["ties"] * bool(self.pieces) + ["v3"] * bool(self.v3)
        yield do("crossings", self.crossings, files=[self.fit, self.axis, self.rays], heights=self.heights, first=self.first, trusted=self.trusted)
        yield do("links", self.links, ["crossings"], m7=self._m7)
        if self.pieces:
            yield do("ties", self.ties, ["crossings"], files=[self.pieces], hold_back=self.hold_back)
        if self.v3:
            yield do("v3", self.listen, ["crossings"], files=[*self.counted, *self.cubes])
        yield do("graph", self.graph, ["crossings", *given], **asdict(self.prices), by_height=self.by_height, only_seen=self.only_seen, hold_back=self.hold_back)
        self.solved("graph", "solution")
        yield self.work["solution"]
        yield self.numbered()
        sure = ["how_sure"] * bool(how_sure.BANDS)
        if sure:
            yield do("how_sure", self.how_sure, ["crossings", "links", "numbers"], bands=how_sure.BANDS, floor=how_sure.FLOOR)
        yield do("calm", self.calm, files=[self.fit, self.axis], heights=self.heights)
        yield do("turns", functools.partial(self.turns, sure), ["crossings", "numbers", "calm", *sure], last=self.last)
        if self.hold_back and self.counted:
            yield do("foreseen", self.foreseen, ["crossings", "v3", "calm", "turns"], unseen=self.of.get("v3_unseen"))
            result = json.loads(str(_read(self.work["foreseen"])["result"]))
            (self.work.path / "foreseen.json").write_text(json.dumps(result, indent=1), "utf-8")
            self.say(foreseen.show(result))

    # ---- the evidence

    @functools.cached_property
    def _fit(self):
        from ..export.sources import load_fit                                               # reads the team's checkpoint, and a file of its numbers
        return load_fit(self.fit, self.axis, None if self.heights is None else (self.heights[0] - 100, self.heights[1] + 100))

    @functools.cached_property
    def _c(self):
        """The crossings and the steps between them"""
        c = Crossings.load(self.work["crossings"])
        return c, steps(c)

    @functools.cached_property
    def _used(self):
        """Which crossings go into the graph"""
        c = self._c[0]
        enters, _, single = left_out(c) if self.hold_back else [np.zeros(len(c), bool)] * 3
        return ~(enters | single)

    @property
    def _m7(self) -> str:
        return self.m7 or self.of["sheets"]

    def crossings(self, path):
        rays = R.read(self.rays)
        c = in_the_fit(self._fit, rays if self.heights is None else touching(rays, self.heights), self.first, self.trusted)
        self.say(f"{len(c):,} crossings of {len(np.unique(c.ray)):,} rays, at heights {c.z.min():,.0f} to {c.z.max():,.0f} of the fit")
        c.save(path)

    def links(self, path):
        c, s = self._c
        i, j, d = links.near(c, s, threads=self.threads)
        self.say(f"{len(i):,} pairs of crossings lie side by side; now a walk along m7 from one to the other")
        yes = links.joined(c, i, j, Volume(self._m7, CHUNKS, yes_no=True), self.threads, self.work.part("links"), self.say)
        self.say(f"{100 * yes.mean():.2f}% of them lie on one sheet of m7")
        np.savez(path, i=i[yes], j=j[yes], d=d[yes])

    def ties(self, path):
        rows = np.flatnonzero(self._used).astype(np.int32)
        c = self._c[0].take(rows)
        i, j, d = pieces.ties(c, *pieces.on_pieces(c, pieces.read(self.pieces, self._fit, self.hold_back, self.trusted), threads=self.threads))
        self.say(f"{len(i):,} crossings are tied to another one on the same hand-checked piece")
        np.savez(path, i=rows[i], j=rows[j], d=d)

    def listen(self, path):
        c, s = self._c
        found = {}
        if self.counted:
            counted = witness.counted_steps(self.v3)
            found = dict(odds=witness.log_odds(c, s, counted, self.of["voxel_um"]), rise=witness.rises(c, s, counted), sure=witness.sure(c, s, counted))
            asked = found["odds"][found["odds"] > -np.inf].size + np.isnan(found["odds"]).sum()
            self.say(f"v3 has seen {100 * np.isfinite(found['odds']).sum() / max(asked, 1):.1f}% of the steps outside of turn {self.trusted:g}")
        if self.cubes:
            found |= dict(zip(("row", "cube", "position"), witness.positions(c, s, self.v3, self.say)))
        np.savez(path, **found)

    # ---- the solution

    def _graph(self, prices: Prices):
        (c, s), used = self._c, self._used
        seen, sheets = _read(self.work["v3"], "odds", "row", "cube", "position") if self.v3 else {}, None
        if "row" in seen and prices.sheet > 0:
            k = used[seen["row"]]
            sheets = witness.on_sheets(seen["row"][k], seen["cube"][k], seen["position"][k], c.turn)
        links, ties = (_read(self.work[k]) if there else None for k, there in (("links", True), ("ties", self.pieces)))
        k = used[links["i"]] & used[links["j"]]
        links, ties = tuple(links[q][k] for q in "ijd"), ties and tuple(ties[q] for q in "ijd")
        return *build(c, s, links, ties, seen.get("odds"), sheets, prices, self.by_height, self.only_seen, used), sheets

    def graph(self, path):
        c, (g, said, sheets) = self._c[0], self._graph(self.prices)
        self.say(f"{g.nodes:,} nodes, {len(g.fixed):,} of them fixed; " + ", ".join(f"{n:,} edges of {k}" for n, k in zip(np.bincount(g.kind, minlength=len(KINDS)), KINDS)))
        self.say(f"{said.put_right:,} steps were put right by their neighbours")
        g.save(path, start=begin(c, sheets), block=blocks.by_height(c.z, sheets=sheets), z=np.r_[c.z, np.full(g.nodes - len(c), np.nan, np.float32)])

    def solved(self, of: str, name: str) -> None:
        """The best numbers of the graph in the file `of`, in the file `name`. For heights that come first there are files before it"""
        before = None
        for step, heights in self._stages(name):
            self.work.step(step, functools.partial(self.stage, of, step, heights, before), [of] + [before] * bool(before), heights=heights)
            before = step

    def _stages(self, name: str) -> list:
        """The files of all stages and their heights"""
        return [*((f"{name}_{k + 1}", tuple(h)) for k, h in enumerate(self.best_first)), (name, None)]

    def stage(self, of, name, heights, before, path):
        """One stage: these heights of the graph in the file `of`, or all that is left. before: name of the stage before it"""
        since, g, more = time.time(), Graph.load(self.work[of]), _read(self.work[of], "start", "block", "z")
        state = _state(self.work[before]) if before else stages.nothing_yet(g, more["start"])
        state, *proof = stages.solve(g, more["z"], heights, state, more["block"], self.work.part(name), self.threads, self.say)
        self.say(f"solved after {time.time() - since:.0f} s: {exact.in_words(*proof)}")
        np.savez(path, **state._asdict(), first=np.array(self.best_first, float).reshape(-1, 2))

    def numbered(self) -> Path:
        """The number of every crossing: from the solution, or from another one with the whole turns that are wanted"""
        switched = self.switched() if self.choice else []
        return self.work.step("numbers", functools.partial(self.numbers, bool(switched)), ["crossings", "solution", *switched])

    def numbers(self, switched: bool, path):
        c, found = self._c[0], _read(self.work["solution"], "n", "spread")
        if switched:
            zone, new = _read(self.work["zone"], "row"), _read(self.work["switched"], "n", "spread")
            found["n"], found["spread"][zone["row"]] = _with_the_choice(self.work.path), new["spread"]
        n, spread = found["n"][:len(c)], found["spread"][:len(c)]                             # behind them stand v3's sheets
        if self.hold_back:
            self.say(f"{int((~self._used).sum()):,} crossings are on rays that are kept for the judge and get no number")
        self.say(f"{int((spread[self._used] < 0).sum()):,} {'others' if self.hold_back else 'crossings'} hang on none with a trusted number and get none, "
                 f"{int((spread > 0).sum()):,} could have a higher one at the same cost")
        np.savez_compressed(path, n=np.where(spread < 0, NONE, n).astype(np.int16), spread=spread.astype(np.int16), ray=c.ray, level=c.level, switched=switched)

    def how_sure(self, path):
        c, n, links = self._c[0], _read(self.work["numbers"], "n")["n"].astype(np.int32), _read(self.work["links"])
        sure = how_sure.sure(n, c.z, links["i"], links["j"], links["d"], how_sure.BANDS, how_sure.FLOOR)
        far = (n != NONE) & (c.winding > self.trusted)
        self.say(f"{100 * (sure[far] >= 98).mean():.0f}% of the numbers outside of turn {self.trusted:g} are sure at 98% or more, {100 * (sure[far] < 80).mean():.0f}% at less than 80%")
        np.savez_compressed(path, sure=sure, ray=c.ray, level=c.level)

    # ---- the choice among whole turns

    def switched(self) -> list[str]:
        """The steps from the run's own solution to one with other whole turns. -> their names; none if the own solution has the turns that are wanted"""
        do, (others, listed) = self.work.step, choice.read(self.choice)
        names = [f"other_{k + 1}" for k in range(len(others))]
        for name, price in zip(names, others):
            do(name, functools.partial(self.other, price), ["graph", "solution"], **price)
        do("question", functools.partial(self.question, others), ["crossings", "graph", "solution", *names])
        q = choice.Question.load(self.work["question"])
        choice.write(self.work.path / "in_question.json", others, q.turns, q.has)
        wants = q.has if listed is None else choice.wanted(q.turns, listed)
        if wants == q.has:
            self.say("nothing is switched: " + ("the choice names no turns yet" if listed is None else "the run's own solution has the whole turns that are wanted"))
            return []
        do("zone", functools.partial(self.zone, q, wants), ["question"], wants=wants)
        self.solved("zone", "switched")
        return ["zone", "switched"]

    def other(self, price, path):
        """The numbers at other prices. In every stage the solver begins with what the run's own solution has there"""
        since, (g, *_), old, more = time.time(), self._graph(replace(self.prices, **price)), Graph.load(self.work["graph"]), _read(self.work["graph"], "start", "block", "z")
        own, state, proofs = stages.nothing_yet(old, more["start"]), stages.nothing_yet(g, more["start"][:g.nodes]), []
        for name, heights in self._stages("solution"):
            edges, flow = stages.edges_of(old, more["z"], heights, own.stays), np.zeros(len(old.i), np.int32)
            own = _state(self.work[name])
            flow[edges] = own.flow
            state = state._replace(n=np.where(state.stays, state.n, own.n[:g.nodes]))
            state, *proof = stages.solve(g, more["z"][:g.nodes], heights, state, more["block"][:g.nodes], None, self.threads, None, carry(old, own.n, flow, g))
            proofs.append(proof)
            self.say(f"with {choice.named(price)}, {stages.in_words(heights)}: {exact.in_words(*proof)}")
        cost, bound = np.sum(proofs, 0)
        np.savez_compressed(path, n=np.where(state.spread < 0, NONE, state.n)[:len(self._c[0])].astype(np.int16), cost=cost, bound=bound)

    def question(self, others, path):
        c, own = self._c[0], _read(self.work["solution"], "n", "spread")
        solutions = {choice.OWN: np.where(own["spread"] < 0, NONE, own["n"])[:len(c)]}
        solutions |= {choice.named(price): _read(self.work[f"other_{k + 1}"])["n"].astype(np.int32) for k, price in enumerate(others)}
        q = choice.Question.ask(solutions, c, Graph.load(self.work["graph"]))
        for k, (turn, has) in enumerate(zip(q.turns, q.has)):
            self.say(f"whole turn {k + 1} in question ({'in' if has else 'not in'} the run's own solution): {turn}")
        q.save(path)

    def zone(self, q, wants, path):
        z = q.switched(Graph.load(self.work["graph"]), _read(self.work["solution"], "n")["n"], wants)
        self.say(f"switched: whole turns {', '.join(str(k + 1) for k, (a, b) in enumerate(zip(q.has, wants)) if a != b)}; "
                 f"{100 * (~z.graph.held).sum() / len(z.n):.0f}% of all nodes are free")
        z.graph.save(path, row=z.nodes, moved=z.n, start=z.n[z.nodes], **{k: v[z.nodes] for k, v in _read(self.work["graph"], "block", "z").items()})

    # ---- the table

    def calm(self, path):
        from ..fit.calm import calm
        calm(self._fit).save(path)

    def turns(self, sure, path):
        from ..export.lay import lay
        from ..fit.calm import Calm, renumber
        c, n, still = self._c[0], _read(self.work["numbers"], "n")["n"].astype(np.int32), Calm.load(self.work["calm"], self._fit)
        table = lay(renumber(self._fit, still, c.winding, c.turn, c.z), c.turn, c.z, n, c.dr, self.first, self.last, np.floor(c.z.min()), np.ceil(c.z.max()),
                    still=still, sure=_read(self.work["how_sure"], "sure")["sure"] if sure else None)
        np.savez(path, **table, map="calm")
        self.say(f"turns {self.first} to {self.first + len(table['place']) - 1} laid, with {table['place'].shape[1]} x {table['place'].shape[2]} nodes each")

    def foreseen(self, path):
        from ..fit.calm import Calm, renumber
        from ..judge.turns import Table
        (c, s), still = self._c, Calm.load(self.work["calm"], self._fit)
        result = foreseen.judge(c, s, _read(self.work["v3"], "sure")["sure"], Table(**_read(self.work["turns"], "place", "first", "z0", "dz")),
                                lambda rows: renumber(self._fit, still, c.winding[rows], c.turn[rows], c.z[rows]), self.of.get("v3_unseen", np.inf))
        np.savez(path, result=json.dumps(result))


def _state(path) -> stages.State:
    return stages.State(**_read(path, *stages.State._fields))


def _read(path, *names) -> dict:
    """What the file has of these names, or everything"""
    with np.load(path) as f:
        return {k: f[k] for k in f.files if not names or k in names}


def _with_the_choice(folder) -> np.ndarray:
    """The numbers of all nodes after the choice among whole turns"""
    zone = _read(Path(folder, "zone.npz"), "row", "moved")
    zone["moved"][zone["row"]] = _read(Path(folder, "switched.npz"), "n")["n"]
    return zone["moved"]


def check(folder, say=print) -> bool:
    """Is the solution in this folder the best there is? Cost and lower bound of every stage are computed again, from graph.npz and solution.npz alone (and
    the files of the stages before it). After a choice among whole turns the same for everything that was free then, from zone.npz and switched.npz. And are
    these the numbers that numbers.npz hands on?"""
    def prove(graph, solution):
        """-> the graph, its numbers after the last stage, and whether the proof of every stage holds"""
        path = Path(folder, f"{graph}.npz")
        g, more, first, proven = Graph.load(path), _read(path, "start", "z"), _read(Path(folder, f"{solution}.npz"), "first")["first"], True
        state = stages.nothing_yet(g, more["start"])
        for k, heights in enumerate([*first, None]):
            name = f"{solution}.npz" if heights is None else f"{solution}_{k + 1}.npz"
            before, state = state, _state(Path(folder, name))
            cost, bound = stages.check(g, more["z"], heights, before, state)
            say(f"{name}{', ' + stages.in_words(heights) if len(first) else ''}: {exact.in_words(cost, bound)}")
            proven &= cost == bound
        return g, state.n, proven

    in_words = lambda g, n: ", ".join(f"{k} {c / SCALE:,.3f}" for k, c in zip(KINDS, g.cost_by_kind(n)))
    g, own, proven = prove("graph", "solution")
    say(f"the whole graph costs {g.cost(own) / SCALE:,.3f}: for " + in_words(g, own))
    if not Path(folder, "numbers.npz").exists():
        return proven
    numbers, n = _read(Path(folder, "numbers.npz"), "n", "switched"), own
    if numbers["switched"]:
        proven &= prove("zone", "switched")[2]
        n = _with_the_choice(folder)
        say(f"with the whole turns that were chosen it costs {(g.cost(n) - g.cost(own)) / SCALE:,.3f} more: for " + in_words(g, n))
    has = numbers["n"] != NONE
    other = int((numbers["n"] != n[:len(has)])[has].sum())                 # behind the crossings stand v3's sheets
    say(f"numbers.npz: {int(has.sum()):,} of {len(has):,} crossings have numbers, "
        + (f"{other:,} OF THEM WITH ANOTHER ONE THAN HERE" if other else "all of them the ones from here"))
    return proven and not other


def compare(one, other, say=print) -> int:
    """How many crossings have another number in another run? A crossing is the same if it lies at the same place on the same published ray. For a file of
    numbers alone, without the run's crossings.npz beside it, both have to come from the same ray file"""
    folders = [Path(p) if Path(p).is_dir() else Path(p).parent for p in (one, other)]
    a, b = (_read(p / "numbers.npz" if p.is_dir() else p) for p in map(Path, (one, other)))
    c, d = (_read(p / "crossings.npz", "ray", "published", "t") if (p / "crossings.npz").exists() else {} for p in folders)
    if all(len(v.get("t", ())) == len(w["n"]) for v, w in ((c, a), (d, b))):
        name = [v["published"][v["ray"]].astype(np.int64) << 32 | v["t"].astype(np.float32).view(np.uint32) for v in (c, d)]
    else:
        name = [v["ray"].astype(np.int64) * 1024 + v["level"] for v in (a, b)]
    _, i, j = np.intersect1d(*name, return_indices=True)
    say(f"{len(i):,} crossings are in both, {len(a['ray']) - len(i):,} only in the first, {len(b['ray']) - len(j):,} only in the second")
    n, m = a["n"][i], b["n"][j]
    has = (n != NONE) & (m != NONE)
    differs = has & (n != m)
    say(f"{int(((n != NONE) != (m != NONE)).sum()):,} have a number in only one of them, {int(differs.sum()):,} have two different ones")
    return int(differs.sum())
