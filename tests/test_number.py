"""The numbering on small invented scrolls: the solver against every possible answer and against an independent linear programme, its proof, and what
the numbers do with a missed sheet, a doubled one and a loose piece."""
import functools
import itertools
import json
import threading

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from crossdate.judge.turns import Table
from crossdate.nearest import nearest
from crossdate.number import blocks, choice, exact, foreseen, how_sure, links, pieces, stages, witness
from crossdate.number.__main__ import main
from crossdate.number.circle import Witness, vote, without
from crossdate.number.crossings import NONE, Crossings, steps
from crossdate.number.folder import Folder
from crossdate.number.graph import LINK, PIECE, SCALE, STEP, Graph
from crossdate.number.prices import MOST, Prices, average, begin, build, carry, step_edges
from crossdate.number.run import Run, check
from crossdate.number.switches import Turn, between, forced, moved, switched
from crossdate.recount import kept

DR = 15.0


def any_graph(rng, nodes, edges, most=3, fixed=1):
    """Edges at random, prices from 0 up, all nodes hang together"""
    i, j = rng.integers(0, nodes, (2, edges))
    i, j = np.r_[np.arange(nodes - 1), i], np.r_[np.arange(1, nodes), j]
    k = i != j
    return Graph(nodes, i[k], j[k], rng.integers(-most, most + 1, k.sum()), rng.integers(1, 2500, k.sum()) * rng.integers(0, 2, k.sum()) + 1,
                 rng.integers(1, 2500, k.sum()), np.arange(fixed), rng.integers(-1, 2, fixed))


def every_answer(g, low=-6, high=7):
    """All numbers from low to high - 1, [answers, nodes], and what each costs"""
    many = int((~g.held).sum())
    free = np.indices((high - low,) * many, np.int32).reshape(many, -1).T + low
    n = np.empty((len(free), g.nodes), np.int32)
    n[:, ~g.held], n[:, g.fixed] = free, g.value
    r = n[:, g.j] - n[:, g.i] - g.d
    return n, (np.where(r > 0, g.more, g.less) * np.abs(r)).sum(1)


def lowest_cost_by_linprog(g):
    """The same task for a program that knows nothing of ours: numbers and rests as real variables"""
    e, k = np.arange(len(g.i)), len(g.i)
    a = coo_matrix((np.r_[np.ones(k), -np.ones(k), -np.ones(k), np.ones(k)], (np.r_[e, e, e, e], np.r_[g.j, g.i, g.nodes + e, g.nodes + k + e])))
    room = [(None, None)] * g.nodes + [(0, None)] * (2 * k)
    for f, v in zip(g.fixed, g.value):
        room[f] = (v, v)
    s = linprog(np.r_[np.zeros(g.nodes), g.more, g.less], A_eq=a.tocsr(), b_eq=g.d.astype(float), bounds=room, method="highs")
    assert s.status == 0
    return s.fun


# ---- the solver and its proof

def test_no_answer_is_cheaper_and_the_lowest_of_the_best_comes_out():
    for seed in range(40):
        rng = np.random.default_rng(seed)
        g = any_graph(rng, nodes=5, edges=int(rng.integers(3, 12)), most=1)
        n, flow, _ = exact.solve(g, rng.integers(-3, 4, 5))
        answers, cost = every_answer(g)
        assert exact.check(g, n, flow) == (cost.min(), cost.min())
        best = answers[cost == cost.min()]
        assert best.min() > -6 and best.max() < 6                          # the answers that were tried reach farther than the best ones
        low, spread = exact.lowest(g, n, flow)
        np.testing.assert_array_equal(low, best.min(0))
        np.testing.assert_array_equal(low + spread, best.max(0))


def test_the_same_cost_as_an_independent_linear_programme():
    for seed in range(15):
        rng = np.random.default_rng(100 + seed)
        g = any_graph(rng, nodes=int(rng.integers(20, 200)), edges=int(rng.integers(50, 900)), fixed=int(rng.integers(1, 9)))
        cost, bound = exact.check(g, *exact.solve(g, np.zeros(g.nodes, int))[:2])
        assert cost == bound and cost == pytest.approx(lowest_cost_by_linprog(g), rel=1e-9)


def test_the_answer_depends_neither_on_the_start_nor_on_the_order_nor_on_blocks():
    rng = np.random.default_rng(7)
    g = any_graph(rng, 150, 600, fixed=5)
    n, flow, _ = exact.solve(g, np.zeros(150, int))
    low, spread = exact.lowest(g, n, flow)
    mixed = rng.permutation(len(g.i))
    h = Graph(150, g.i[mixed], g.j[mixed], g.d[mixed], g.more[mixed], g.less[mixed], g.fixed, g.value)
    for graph, start in ((g, rng.integers(-40, 40, 150)), (h, np.full(150, 9))):
        for block in (None, np.arange(150) * 7 // 150, rng.integers(0, 5, 150), (np.arange(150) == 9) * 1):
            n, flow, _ = exact.solve(graph, start) if block is None else blocks.solve(graph, start, block)
            assert exact.check(graph, n, flow)[0] == exact.check(graph, n, flow)[1]
            for a, b in zip(exact.lowest(graph, n, flow), (low, spread)):
                np.testing.assert_array_equal(a, b)


def test_a_run_that_was_cut_off_goes_on_and_not_with_another_graph(tmp_path):
    rng, keep, said = np.random.default_rng(8), tmp_path / "state.npz", []
    g, block = any_graph(rng, 150, 600, fixed=5), np.arange(150) * 8 // 150

    def cut(text):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        blocks.solve(g, np.zeros(150, int), block, keep, say=cut)
    n, flow, _ = blocks.solve(g, np.zeros(150, int), block, keep, say=said.append)
    assert "goes on after round 1" in said[0] and exact.check(g, n, flow)[0] == exact.check(g, n, flow)[1]
    g.more[3] += 1
    said.clear()
    blocks.solve(g, np.zeros(150, int), block, keep, say=said.append)
    assert len(said) == 3 and "goes on" not in said[0]


def test_the_check_catches_what_is_wrong():
    g = any_graph(np.random.default_rng(3), 60, 300, fixed=3)
    n, flow, _ = exact.solve(g, np.zeros(60, int))
    cost, bound = exact.check(g, n, flow)
    assert cost == bound
    worse = n.copy()
    worse[20] += 1
    assert exact.check(g, worse, flow)[0] > bound == exact.check(g, worse, flow)[1]
    e = int(np.flatnonzero((flow < g.more) & ~g.held[g.i] & ~g.held[g.j])[0])
    for spoil, words in ((lambda n, y: y.__setitem__(e, y[e] + 1), "gets lost"), (lambda n, y: y.__setitem__(e, g.more[e] + 1), "more than its price"),
                         (lambda n, y: n.__setitem__(1, n[1] + 1), "fixed node")):
        m, y = n.copy(), flow.copy()
        spoil(m, y)
        with pytest.raises(ValueError, match=words):
            exact.check(g, m, y)
    with pytest.raises(ValueError, match="whole number"):
        exact.check(g, n, flow.astype(float))
    with pytest.raises(TypeError):
        Graph(2, [0], [1], [1], [0.5], [1])


# ---- an invented scroll

def scroll(rays=(16, 12), sheets=range(54, 67), seen=lambda ray, sheet, turn, z: True):
    """Rays side by side through one wall of a scroll, over angle 0, half of them running inwards. -> their crossings, and the true number of each.
    `seen` says whether a ray meets a sheet; it may also say 2, then the ray counts it twice"""
    found, number = [], []
    for r, (i, k) in enumerate(np.ndindex(rays)):
        at, z, level = (i - rays[0] / 2 + .3) * .004, 100 + 20. * k, 0
        for s in sheets if r % 2 else reversed(sheets):
            turn = at + (s - 60) * 1e-4                                    # no ray runs quite straight away from the axis
            n = s + np.floor(turn)                                         # a sheet has one number less on the other side of angle 0
            for again in range(int(seen(r, s, turn, z))):
                level += 1
                found.append((r, level, n + .02 * np.sin(9 * r + s) + .1 * again, turn % 1, z))
                number.append(n)
    ray, level, winding, turn, z = np.array(found).T
    return Crossings(ray.astype(int), level.astype(int), winding, turn, z, dr=DR), np.array(number, int)


def solved(c, odds=None, prices=Prices(), **more):
    s = steps(c)
    pairs = links.near(c, s)
    g, said = build(c, s, pairs, odds=odds, prices=prices, **more)
    n, flow, _ = exact.solve(g, begin(c))
    assert exact.check(g, n, flow)[0] == exact.check(g, n, flow)[1]
    return *exact.lowest(g, n, flow), g, said, pairs


def test_a_scroll_without_faults_costs_nothing():
    c, true = scroll()
    n, spread, g, said, (i, j, d) = solved(c)
    np.testing.assert_array_equal(n, true)
    assert g.cost(n) == 0 and (spread == 0).all() and said.put_right == 0
    assert (true[j] - true[i] == d).all() and set(d) == {-1, 0, 1} and len(i) > 3 * len(c)              # links join one sheet, also over angle 0
    assert len(np.unique(np.minimum(i, j) * len(c) + np.maximum(i, j))) == len(i)


def slipped():
    """From z = 300 on the prediction doesn't show sheet 61. Every ray there counts one sheet too few, and all its neighbours agree. The published fit
    has slipped in the same way: over 700 voxels all turns outside of the place come to lie one sheet too far out. Below 300 every count is right.
    -> crossings, true numbers, which of them lie outside of the place, which steps are a sheet short"""
    c, true = scroll(rays=(10, 60), seen=lambda ray, sheet, turn, z: not (sheet == 61 and z > 300))
    outside = true + (c.turn > .5) >= 62
    c.winding -= (outside * np.clip((c.z - 300) / 700, 0, 1)).astype(np.float32)
    short = np.r_[False, (np.diff(c.ray) == 0) & (np.abs(np.diff(true + (c.turn > .5))) == 2)]
    assert short.sum() == 490
    return c, true, outside, short


def test_a_missed_sheet_is_put_back():
    c, true, outside, short = slipped()
    assert 0.1 < (begin(c) != true).mean() < 0.4                           # where the solver starts from
    knows, blind = np.where(short, 4., -4.), np.where(short, np.nan, -4.)  # what v3 says: two sheets are likelier there; nothing
    np.testing.assert_array_equal(solved(c, odds=knows)[0], true)
    np.testing.assert_array_equal(solved(c, odds=blind, prices=Prices(missed=.45))[0], true)            # an average step is cheap enough here
    for wrong in (solved(c), solved(c, odds=blind, prices=Prices(missed=.45), only_seen=True)):         # at the full price the links tear at 300
        assert ((wrong[0] == true) | (outside & (c.z > 300))).all() and (wrong[0] != true).mean() > .3


def test_a_sheet_counted_twice_is_taken_back_by_the_neighbours():
    c, true = scroll(seen=lambda ray, sheet, turn, z: 1 + (sheet == 60 and ray % 5 == 0))
    np.testing.assert_array_equal(solved(c)[0], true)
    c, true = scroll()
    c.level += ((c.ray % 5 == 0) & (c.level > 6)).astype(np.int16)          # a count that jumps where nothing is
    n, _, _, said, _ = solved(c)
    np.testing.assert_array_equal(n, true)
    assert said.put_right == 39                                            # every fifth of 192 rays, before anything is solved


def test_a_loose_piece_gets_no_number():
    c, true = scroll()
    away = Crossings(np.full(5, c.ray.max() + 1), range(5), np.arange(60, 65) + .4, np.full(5, .5), np.full(5, 200.), dr=DR)
    both = Crossings(*(np.r_[getattr(c, k), getattr(away, k)] for k in ("ray", "level", "winding", "turn", "z")), dr=DR)
    n, spread, *_ = solved(both)
    np.testing.assert_array_equal(n[:-5], true)
    assert (spread[-5:] == -1).all() and (spread[:-5] == 0).all()


def test_dearer_links_and_pieces_leave_the_prices_of_the_steps_as_they_are():
    c, true = scroll(seen=lambda ray, sheet, turn, z: 1 + (sheet == 60 and ray % 5 == 0))
    s, k = steps(c), np.flatnonzero(true == 64)
    pairs, ties = links.near(c, s), (np.full(len(k) - 1, k[0]), k[1:], np.zeros(len(k) - 1, np.int8))
    now, dear = (build(c, s, pairs, ties, prices=p)[0] for p in (Prices(), Prices(link=4, piece=100)))
    for name in ("i", "j", "d", "kind"):
        np.testing.assert_array_equal(getattr(now, name), getattr(dear, name))
    for side in ("more", "less"):
        a, b = getattr(now, side), getattr(dear, side)
        np.testing.assert_array_equal(a[now.kind == STEP], b[now.kind == STEP])
        assert set(b[now.kind == LINK]) == {4000} and set(b[now.kind == PIECE]) == {100_000}
    n, flow, _ = exact.solve(dear, begin(c))
    assert exact.check(dear, n, flow)[0] == exact.check(dear, n, flow)[1]
    np.testing.assert_array_equal(exact.lowest(dear, n, flow)[0], true)


def test_what_a_step_costs():
    """0 at the count, `first` for one sheet more, the full price for each further one and for each one fewer, on rays of either direction"""
    rng = np.random.default_rng(0)
    full = rng.uniform(.3, 6, 400)
    first, way = np.clip(rng.uniform(-1.3, 1.3, 400), -1, 1) * full, rng.choice([-1, 1], 400)
    count = way + rng.integers(-1, 2, 400)
    of, d, more, less = step_edges(count, way, full, first)
    cost = {}
    for e in range(-4, 5):
        r = (count + e * way)[of] - d
        cost[e] = np.bincount(of, np.where(r > 0, more, less) * np.abs(r))
    for e, price in cost.items():
        expected = first + full * (e - 1) if e > 0 else -full * e
        np.testing.assert_allclose(price - cost[0], expected, atol=2e-4)


def test_the_share_of_missed_sheets_may_change_with_the_height():
    against = average(.2, np.array([0., 8500, 8750, 9000, 14754, 99999]))
    share = 1 / (1 + np.exp(against))
    assert average(.2) == pytest.approx(np.log(4)) and share[1] == pytest.approx(.2 * np.exp(.92) / (.2 * np.exp(.92) + .8))
    assert against[2] == pytest.approx((against[1] + against[3]) / 2) and abs(share[4] - .2) < .003     # straight between the heights
    assert against[0] == average(.2, 7500.) and against[-1] == average(.2, 17500.)
    assert average(.45, 8500.) == average(MOST) and average(.6, 8500.) == average(.6)                   # not over even odds, unless it was already
    c, true, _, short = slipped()                                          # and nobody has seen the steps that are a sheet short
    z = c.z.copy()
    for low, right in ((9000, True), (14700, False)):                      # down there m7 misses more sheets than up here
        c.z = z + low
        n = {by: solved(c, odds=np.where(short, np.nan, -4.), by_height=by)[0] for by in (False, True)}
        assert (n[False] != true).mean() > .3 and (n[True] == true).all() == right


def test_the_share_changes_with_the_height_only_where_that_was_counted(tmp_path, monkeypatch):
    (tmp_path / "scroll.json").write_text(json.dumps({"sheets": "here"}))
    seen = []
    monkeypatch.setattr(Run, "all", lambda run: seen.append(run.by_height) or False)
    for more in ([], ["--flat"], ["--scroll", str(tmp_path / "scroll.json")]):
        main(["solve", "fit", "axis", "rays", "--out", str(tmp_path / "run"), *more])
    assert seen == [True, False, False]


# ---- the heights that are seen best, first

def test_every_stage_is_the_best_around_the_numbers_that_stay(monkeypatch):
    monkeypatch.setattr(stages, "MARGIN", 10.)
    kept = moved_on = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        g, z = any_graph(rng, 5, 7, most=1), np.r_[50., rng.choice([20., 80., 105., 150.], 3), np.nan].astype(np.float32)
        answers, _ = every_answer(g, -5, 6)                                # no best number is farther out than 1 + 4
        r = answers[:, g.j] - answers[:, g.i] - g.d
        price = np.where(r > 0, g.more, g.less) * np.abs(r)
        near = np.isnan(z) | (z < 110)                                     # the first stage is heights 0 to 100 and a margin of 10
        first, state = price[:, near[g.i] & near[g.j]].sum(1), stages.nothing_yet(g, np.zeros(5, int))
        one, cost, bound = stages.solve(g, z, (0., 100.), state, np.zeros(5, int))
        assert cost == bound == first.min() and stages.check(g, z, (0., 100.), state, one) == (cost, bound)
        best, has = answers[first == first.min()].min(0), one.spread >= 0
        np.testing.assert_array_equal(one.n[has], best[has])
        np.testing.assert_array_equal(one.stays, (has & (z < 100)) | g.held)                             # not the margin, and no sheet of v3
        possible = (answers[:, one.stays] == one.n[one.stays]).all(1)
        both, last = one.stays[g.i] & one.stays[g.j], price.sum(1)
        two, cost, bound = stages.solve(g, z, None, one, np.zeros(5, int))
        assert cost == bound == last[possible].min() - price[possible][0, both].sum()
        np.testing.assert_array_equal(two.n, answers[possible & (last == last[possible].min())].min(0))
        np.testing.assert_array_equal(stages.solve_all(g, z, [(0., 100.)], np.zeros(5, int), np.zeros(5, int)).n, two.n)
        kept, moved_on = kept + (one.stays.sum() > 2), moved_on + (one.n[has & ~one.stays] != two.n[has & ~one.stays]).any()
    assert kept > 40 and moved_on > 10                                     # so the test has seen numbers that stay, and others that change again


@pytest.fixture(scope="module")
def pulling_heights():
    """The prediction doesn't show sheet 61 at any height. v3 has seen it below 300, and says a little against it above, where most rays are"""
    c, true = scroll(rays=(10, 40), sheets=range(54, 80), seen=lambda ray, sheet, turn, z: sheet != 61)
    outside = true + (c.turn > .5) > 61
    c.winding -= outside.astype(np.float32)                                # the published fit doesn't have it either
    short = np.r_[False, (np.diff(c.ray) == 0) & (np.abs(np.diff(true + (c.turn > .5))) == 2)]
    return c, true, outside, np.where(short, np.where(c.z < 300, 4., -.1), -4.)


def staged(tmp_path, pulling_heights, monkeypatch, **more):
    """A run with its evidence, ready to be solved, and what it says"""
    monkeypatch.setattr(stages, "MARGIN", 40.)
    c, _, _, odds = pulling_heights
    r, said = Run(str(tmp_path / "run"), "fit", "axis", "rays", v3=(str(tmp_path),), by_height=False, **more), []
    r.work.out = lambda text, **k: said.append(text)
    r.work.step("crossings", c.save)
    r.work.step("links", lambda path: np.savez(path, **dict(zip("ijd", links.near(c, steps(c))))))
    r.work.step("v3", lambda path: np.savez(path, odds=odds.astype(np.float16)))
    r.work.step("graph", r.graph, ["crossings", "links", "v3"])
    return r, said


def test_the_heights_seen_best_are_not_pulled_along(tmp_path, pulling_heights, monkeypatch):
    c, true, outside, _ = pulling_heights
    numbers = lambda r: np.load(r.numbered())["n"]
    at_once, _ = staged(tmp_path / "a", pulling_heights, monkeypatch)
    at_once.solved("graph", "solution")
    np.testing.assert_array_equal(numbers(at_once), true - outside)        # all heights together lose the turn, also where v3 has seen it
    r, said = staged(tmp_path / "b", pulling_heights, monkeypatch, best_first=((0., 200.), (0., 300.)))
    r.solved("graph", "solution")
    np.testing.assert_array_equal(numbers(r), true)                        # and here the others follow those that have it
    said.clear()
    assert check(r.out, said.append) and [t[:14] for t in said[:3]] == ["solution_1.npz", "solution_2.npz", "solution.npz, "]
    r.solved("graph", "solution")
    assert sum("is there already" in t for t in said) == 3

    price = {"missed": .1}                                                 # other prices go through the same stages, from the numbers that are there
    r.other(price, r.work["other"])
    cold = stages.solve_all(r._graph(Prices(**price))[0], np.load(r.work["graph"])["z"], r.best_first, begin(c), np.zeros(len(c), int))
    np.testing.assert_array_equal(np.load(r.work["other"])["n"], cold.n)

    for name, words in (("solution_1", "a number has changed"), ("solution", "gets lost at a free node")):
        with np.load(r.work[name]) as f:
            good = {k: f[k] for k in f.files}
        n, flow = good["n"].copy(), good["flow"].copy()
        n[np.flatnonzero(good["stays"] & ~Graph.load(r.work["graph"]).held)[0]] += name == "solution_1"
        flow[np.flatnonzero(flow)[0]] -= name == "solution"
        np.savez(r.work[name], **good | dict(n=n, flow=flow))
        with pytest.raises(ValueError, match=words):
            check(r.out, said.append)
        np.savez(r.work[name], **good)
    assert check(r.out, said.append)


def test_a_search_with_threads_checks_its_answer():
    rng = np.random.default_rng(0)
    tree, x = cKDTree(rng.random((500, 3)).astype(np.float32)), rng.random((90, 3)).astype(np.float32)
    for k in (1, 4):
        right = tree.query(x, k=k, distance_upper_bound=.1)
        assert 0 < np.isinf(right[0]).mean() < 1                           # some have fewer neighbours within reach
        for a, b in zip(nearest(tree, x, k, .1, 3), right):
            np.testing.assert_array_equal(a, b)
    assert nearest(tree, x[:0], 4)[0].shape == (0, 4) and nearest(tree, x[:1])[1].shape == (1,)

    class Broken:
        """In its threads, or everywhere, one row of the last part comes back as nobody has written it"""
        n, data = tree.n, tree.data

        def __init__(self, rubbish, everywhere=False):
            self.rubbish, self.everywhere = rubbish, everywhere

        def query(self, part, **more):
            far, at = tree.query(part, **more)
            if (part == x[-1]).all(1).any() and (self.everywhere or threading.current_thread() is not threading.main_thread()):
                if self.rubbish is None:
                    raise MemoryError
                far[-1], at[-1] = self.rubbish
            return far, at
    for rubbish in (None, (0., 0), (0., tree.n), (0., -7), (1e-300, 2**62)):
        for a, b in zip(nearest(Broken(rubbish), x, 4, .1, 3), right):
            np.testing.assert_array_equal(a, b)
        with pytest.raises(MemoryError, match="4 nearest of 500 points at 90 places"):
            nearest(Broken(rubbish, everywhere=True), x, 4, .1, 3)


def test_two_runs_are_compared_place_by_place(tmp_path, capsys):
    """The other run has one ray more, before the others, and has other numbers for two of the six crossings that both have"""
    for name, rays, n in (("one", [7, -2], [60, 61, 62, 60, 61, NONE]), ("other", [5, 7, -2], [58, 59, 60, 60, 61, 63, 60, 61, 62])):
        ray, level = np.repeat(np.arange(len(rays)), 3), np.tile(np.arange(3), len(rays))
        (tmp_path / name).mkdir()
        Crossings(ray, level, np.array(n, float), np.full(len(n), .5), np.full(len(n), 200.), 20. * level, rays, np.zeros((len(rays), 3)),
                  np.ones((len(rays), 3))).save(tmp_path / name / "crossings.npz")
        np.savez(tmp_path / name / "numbers.npz", ray=ray, level=level, n=n)
    runs = [str(tmp_path / name) for name in ("one", "other")]
    assert main(["compare", *runs]) == 1 and main(["compare", runs[0], runs[0]]) == 0
    said = capsys.readouterr().out
    assert "6 crossings are in both, 0 only in the first, 3 only in the second" in said and "1 have a number in only one of them, 1 have two" in said


# ---- links along m7, pieces, the folder

class Wall:
    """A surface prediction made of plane sheets, every 15 voxels in x; the sheet at 90 ends at z = 100"""
    address = "wall"

    def __init__(self, fails_after=99):
        self.left = fails_after

    def box(self, corner, size):
        self.left -= 1
        if self.left < 0:
            raise OSError("no answer")
        z, x = (np.arange(corner[k], corner[k] + size) for k in (0, 2))
        on = np.broadcast_to(np.abs((x + 7) % 15 - 7) <= 1, (size, size)) & ~((x == np.clip(x, 85, 95)) & (z[:, None] > 100))
        return np.broadcast_to(on[:, None], (size,) * 3).astype(np.uint8)


def test_a_walk_along_m7_arrives_only_on_the_same_sheet(tmp_path):
    place = np.array([(z, y, x) for y in range(0, 1200, 40) for z, x in ((80, 90), (80, 105), (50, 90), (130, 90), (80, 90.8))], float)
    c = Crossings(np.arange(len(place)), np.zeros(len(place)), np.zeros(len(place)), np.zeros(len(place)), place[:, 0], np.full(len(place), 5.),
                  origin=place - [0, 0, 5], step=np.tile([0, 0, 1.], (len(place), 1)))
    a = np.arange(0, len(place), 5)
    i, j = np.tile(a, 4), np.concatenate([a + 1, a + 2, a + 3, a + 4])     # the next sheet; the same; where it has ended; the same, a little beside
    yes = links.joined(c, i, j, Wall(), threads=2).reshape(4, -1)
    assert yes.all(1).tolist() == [False, True, False, True] and yes.any(1).tolist() == [False, True, False, True]
    links.OFTEN, often = 0, links.OFTEN
    try:
        keep = tmp_path / "links.npz"
        with pytest.raises(OSError):
            links.joined(c, i, j, Wall(4), 1, keep)
        again = Wall()
        np.testing.assert_array_equal(links.joined(c, i, j, again, 1, keep), yes.ravel())
        assert again.left > 99 - 7                                         # there are seven cubes; those of the first run weren't read again
    finally:
        links.OFTEN = often


def test_a_piece_ties_its_crossings_over_two_turns():
    """A hand-checked piece runs along one sheet for two and a half turns, from turn 60.2 to 62.7"""
    c, true = scroll(rays=(16, 12))
    way = np.arange(60.2, 62.7, .0004)
    on = np.array([(w, z) for w in way for z in np.arange(100, 330, 15.)])
    p = pieces.Points((on[:, 0] // 1).astype(np.float32), (on[:, 0] % 1).astype(np.float32), on[:, 1].astype(np.float32), np.zeros(len(on), int), (on[:, 0] // 1 - 60).astype(np.int32))
    i, piece, passed = pieces.on_pieces(c, p)
    assert len(i) > 200 and (true[i] == 60 + passed).all() and set(passed) == {0, 1, 2}
    a, b, d = pieces.ties(c, i, piece, passed)
    assert len(a) == len(i) - 1 and (true[b] - true[a] == d).all() and len(np.unique(a)) == 1


def test_what_is_done_is_not_done_again(tmp_path):
    source, done = tmp_path / "rays.txt", []
    source.write_text("one")

    def run(price=1, break_at=None):
        done.clear()
        f = Folder(tmp_path / "run", out=lambda *a, **k: None)

        def make(name):
            def write(path):
                if name == break_at:
                    raise KeyboardInterrupt
                done.append(name)
                np.savez(path, v=price)
            return write
        f.step("rays", make("rays"), files=[source])
        f.step("graph", make("graph"), ["rays"], price=price)
        f.step("turns", make("turns"), ["graph"])
        return list(done)

    assert run() == ["rays", "graph", "turns"] and run() == []
    assert run(price=2) == ["graph", "turns"]                              # another price: the graph, and all that rests on it
    with pytest.raises(KeyboardInterrupt):
        run(price=3, break_at="graph")
    assert run(price=2) == ["graph"]                                       # an unfinished step is never taken as done
    source.write_text("another one")
    assert run(price=2) == ["rays", "graph", "turns"]
    moved = tmp_path / "elsewhere"                                         # the run and its input on another machine
    moved.mkdir()
    (moved / "rays.txt").write_text("another one")
    (tmp_path / "run").rename(moved / "run")
    source, tmp_path = moved / "rays.txt", moved
    assert run(price=2) == []


def test_runs_share_what_is_the_same_in_them(tmp_path):
    done = []

    def run(name, price, *share, anew=None):
        done.clear()
        said = []
        f = Folder(tmp_path / name, [tmp_path / s for s in share], anew, out=lambda text, **k: said.append(text))

        def make(step):
            def write(path):
                done.append(step)
                np.savez(path, v=price)
            return write
        f.step("links", make("links"))
        f.step("graph", make("graph"), ["links"], price=price)
        return list(done), sum("taken over" in t for t in said)

    assert run("one", 1) == (["links", "graph"], 0)
    assert run("two", 2, "one") == (["graph"], 1)                          # the links are the other run's, the graph is its own
    assert run("two", 2, "one") == ([], 0) and run("two", 1, "one") == ([], 1)
    assert run("two", 2) == (["graph"], 0)
    (tmp_path / "one" / "links.npz").unlink()
    with np.load(tmp_path / "two" / "links.npz") as f:                     # what was taken over stays when the other folder goes
        assert f["v"] == 1
    assert run("two", 2, "one", anew="links") == (["links", "graph"], 0) and run("two", 2, "one", anew="graph") == (["graph"], 0)
    assert run("two", 2, "one") == ([], 0)                                 # after a change in the program, and then once more without one
    for price in (1, 2):                                                   # every step from the run that has it, whichever that is
        assert run(f"new {price}", price, "not there yet", "one", "two") == ([], 2) and not (tmp_path / "not there yet").exists()
        with np.load(tmp_path / f"new {price}" / "graph.npz") as f:
            assert f["v"] == price


def test_steps_with_a_number_are_found_under_any_number(tmp_path):
    """Solutions at other prices, when the list of these prices has changed"""
    def run(name, prices, *share):
        said, made = [], []
        f = Folder(tmp_path / name, [tmp_path / s for s in share], out=lambda text, **k: said.append(text))
        f.step("solution", lambda path: np.savez(path, v=0))
        for k, price in enumerate(prices):
            f.step(f"other_{k + 1}", lambda path, price=price: made.append(price) or np.savez(path, v=price), ["solution"], price=price)
        there = [float(np.load(f[f"other_{k + 1}"])["v"]) for k in range(len(prices))]
        assert there == prices
        return made, [text.split("taken over from ")[1] for text in said if "other" in text and "taken over from " in text]

    assert run("one", [.05, .15, .3]) == ([.05, .15, .3], [])
    assert run("two", [.15, .3, .5], "one") == ([.5], [str(tmp_path / "one" / "other_2.npz"), str(tmp_path / "one" / "other_3.npz")])
    assert run("one", [.3, .05]) == ([.05], [str(tmp_path / "one" / "other_3.npz")])               # in the same folder, too: other_1 has gone by then


def test_a_step_that_was_cut_off_in_another_run_goes_on_here(tmp_path):
    said = []

    def run(name, price, *share, rounds=4):
        f = Folder(tmp_path / name, [tmp_path / s for s in share], out=lambda text, **k: said.append(text))

        def make(path):
            part, done = f.part("solution"), []
            if part.exists():
                with np.load(part) as was:
                    done = was["done"].tolist()
            for k in range(len(done), 4):
                if k == rounds:
                    raise KeyboardInterrupt
                done.append(10 * price + k)
                np.savez(part, done=done)
            np.savez(path, done=done, begins=price)
        f.step("solution", make, price=price)
        with np.load(f["solution"]) as made:
            return made["done"].tolist()

    for name, price in (("cheap", 1), ("dear", 2)):
        with pytest.raises(KeyboardInterrupt):
            run(name, price, rounds=3)
    with np.load(tmp_path / "dear" / "solution.part.npz") as f:
        np.savez(tmp_path / "dear" / "solution.part.npz", done=[*f["done"][:2], -1])                 # to see whose rounds these are
    assert run("third", 2, "cheap", "dear") == [20, 21, -1, 23] and "goes on from what" in said[-2] and "solution.npz is made: 0 s, " in said[-1]
    assert not (tmp_path / "third" / "solution.part.npz").exists() and (tmp_path / "dear" / "solution.part.npz").exists()
    assert run("dear", 2) == [20, 21, -1, 23] and run("fourth", 3, "cheap", "dear") == [30, 31, 32, 33]


def test_kinds_of_edges_add_up():
    c, _ = scroll()
    n, _, g, _, _ = solved(c)
    n[40] += 1
    by_kind = g.cost_by_kind(n)
    assert g.cost(n) == sum(by_kind) and by_kind[LINK] % SCALE == 0 and by_kind[STEP] > 0 and by_kind[2:] == [0, 0]


# ---- what v3 says

def test_what_v3_counts_over_a_step_says_whether_it_has_missed_a_sheet(tmp_path):
    """Three steps of published ray 40: v3 rises by two sheets over the first, by one over the second, and hasn't seen the third"""
    c = Crossings(np.zeros(5), range(5), [56.2, 60, 61, 62, 63], np.full(5, .5), np.full(5, 200.), [0, 60, 80, 95, 110], [40], np.zeros((1, 3)), np.ones((1, 3)))
    np.savez(tmp_path / "counted_+01000_ab.npz", step_ray=[40, 40, -1, 41], step_a=[61, 80, 0, 80], step_b=[79, 94, 0, 95], step_v3=[2, 1, 1, 2],
             step_m7=[1, 1, 1, 1], step_beside=[8, 8, 8, 8], step_beside_one=[0, 8, 8, 0], step_phase=[1.97, 1.02, 1, 2], step_wave=[1.8, 1., 1, 2])
    np.testing.assert_allclose(witness.rises(c, steps(c), witness.counted_steps([tmp_path])), [np.nan, np.nan, 1.97, 1.02, np.nan], rtol=1e-3)
    odds = witness.log_odds(c, steps(c), witness.counted_steps([tmp_path]), 9.6)
    assert np.isneginf(odds[0]) and np.isnan(odds[[1, 4]]).all() and odds[2] > 3 and odds[3] < -1.5       # no step ends; not seen; missed; right
    assert witness.sure(c, steps(c), witness.counted_steps([tmp_path])).tolist() == [False, False, False, True, False]
    c.trusted = 61.5                                                       # inside of the trusted turn v3 isn't asked
    assert np.isneginf(witness.log_odds(c, steps(c), witness.counted_steps([tmp_path]), 9.6)[:3]).all()
    with pytest.raises(FileNotFoundError):
        witness.counted_steps([tmp_path / "nothing"])


def test_of_sheets_beyond_the_end_of_a_ray_v3_says_nothing(tmp_path):
    """v3 was read along published ray 40, up to its end at 384. m7's count goes on from there, and it has a new ray, number -1. v3's recount had a ray
    of that number as well, at another place"""
    c = Crossings([0] * 4 + [1] * 3, [0, 1, 2, 3, 0, 1, 2], [60, 61, 62, 63, 61, 62, 63], np.full(7, .5), np.full(7, 200.), [340, 360, 380, 400, 340, 360, 380],
                  [40, -1], np.zeros((2, 3)), np.ones((2, 3)))
    np.savez(tmp_path / "counted_+01000_ab.npz", step_ray=[40, 40, -1, -1], step_a=[340, 360, 340, 360], step_b=[360, 380, 360, 380], step_v3=[1] * 4,
             step_m7=[1] * 4, step_beside=[8] * 4, step_beside_one=[8] * 4, step_phase=[1.02] * 4, step_wave=[1.] * 4)
    odds = witness.log_odds(c, steps(c), witness.counted_steps([tmp_path]), 9.6)
    assert np.isneginf(odds[[0, 4]]).all() and (odds[1:3] < -1.5).all() and np.isnan(odds[[3, 5, 6]]).all()
    assert np.isnan(witness.rises(c, steps(c), witness.counted_steps([tmp_path]))[[3, 5, 6]]).all()


def all_round(rays=240, numbers=range(50, 80)):
    """Rays in every direction that all cross the same turns, and what v3 says: a little over one sheet for every step"""
    n, turn = np.tile(numbers, rays), np.repeat((np.arange(rays) + .5) / rays, len(numbers))
    c = Crossings(np.repeat(np.arange(rays), len(numbers)), n - n.min(), n, turn, np.full(len(n), 100.), dr=DR)
    return c, n, np.where(steps(c).follows, 1.02, np.nan)


def test_rays_that_were_left_out_notice_a_turn_too_few():
    """Every ray is a published one with a number that ends in 0, so all are left out, some of them in holes"""
    c, n, _ = all_round()
    c.published, c.z, s = np.arange(240) * 10, np.where(c.ray % 5, 130., 100.), steps(c)
    table = lambda place: Table(np.broadcast_to(place[:, None, None], (len(place), 12, 3)), 50, 0, 100)
    ask = lambda place, *unseen: foreseen.judge(c, s, s.follows, table(place), lambda rows: c.winding[rows], *unseen)
    turns = np.arange(50., 80)
    right, short = ask(turns), ask(turns + (turns >= 70))                  # the second has no turn on sheet 70
    assert {"windings 64 to 130", "in the holes, windings 64 to 130"} <= set(right) == set(short)
    assert all(q["ours"] == q["published"] == 1 for line in right.values() for q in line.values())
    line = short["windings 64 to 130"]
    assert .8 < line["1 sheet"]["ours"] < .95 and line["3 to 7 sheets"]["ours"] < .7 and line["3 to 7 sheets"]["published"] == 1
    assert "windings 64 to 78" in foreseen.show(short) and "too few" in foreseen.show({})
    all_heights = "windings 64 to 130"
    above = {k: line["1 sheet"]["pairs"] for k, line in ask(turns, 110).items() if "v3 was not taught" in k}                 # 4 in 5 rays
    assert list(above) == [where + "heights 110 and up, which v3 was not taught on" for where in ("", "in the holes, ")] and not set(above) & set(right)
    assert all(.6 < n / right[k.split("heights")[0] + all_heights]["1 sheet"]["pairs"] < .95 for k, n in above.items())


def test_what_makes_a_number_sure_by_hand():
    """Sixteen crossings in a row, each linked to the next. The first has another number than the rest, the last has none"""
    n, i = np.r_[0, np.full(14, 1), NONE], np.arange(15)
    x = how_sure.marks(n, i, i + 1, np.zeros(15, int))
    links, none, broken, around, away, far = np.expm1(x[:, 1]), x[:, 2], x[:, 3] ** 2, x[:, 4] ** 2, x[:, 7] * 13, x[:, 8]
    assert (x[:, 0] == 1).all() and links[[0, 1, 14, 15]] == pytest.approx([1, 2, 1, 0]) and none.nonzero()[0].tolist() == [15]
    assert broken[:4] == pytest.approx([1, .5, 0, 0]) and around[:3] == pytest.approx([.5, .5, .25])
    assert away[:15] == pytest.approx([0, 0, *range(1, 13), 13]) and far.nonzero()[0].tolist() == [14, 15]
    assert 1000 ** x[:, 9] == pytest.approx([1, *[14] * 14, 1], rel=1e-4)  # islands: the first alone, fourteen together, the last alone
    low, high = [1.] + [0.] * 9, [0.] * 8 + [9., 0.]                       # one curve below height 8, another one above
    got = how_sure.sure(n, i.size - np.arange(16.), i, i + 1, np.zeros(15, int), [(-9, 8, low), (8, 99, high)])
    assert got.dtype == np.uint8 and got.tolist() == [50] * 8 + [73] * 7 + [how_sure.UNKNOWN]
    got = how_sure.sure(n, i.size - np.arange(16.), i, i + 1, np.zeros(15, int), [(-9, 8, low), (8, 99, high)], .6)             # no figure below 60
    assert got.tolist() == [80] * 8 + [89] * 7 + [how_sure.UNKNOWN]


def test_the_weights_of_the_figure_cover_every_height():
    ends = np.array([b[:2] for b in how_sure.BANDS])
    assert ends[0, 0] == -np.inf and ends[-1, 1] == np.inf and (ends[1:, 0] == ends[:-1, 1]).all() and all(len(b[2]) == 10 for b in how_sure.BANDS)
    assert 0 < how_sure.FLOOR < 1


def test_what_makes_a_number_sure_against_a_slow_second_way():
    g = np.random.default_rng(0)
    n = np.where(g.random(300) < .1, NONE, g.integers(0, 3, 300))
    i, j, d = g.integers(0, 300, 700), g.integers(0, 300, 700), g.integers(-1, 2, 700)
    i, j, d = (v[i != j] for v in (i, j, d))
    others, island = [[] for _ in n], np.arange(300)
    for a, b, e in zip(i, j, d):
        if n[a] != NONE and n[b] != NONE:
            others[a].append((b, n[b] - n[a] != e))
            others[b].append((a, n[b] - n[a] != e))
            if n[b] - n[a] == e:
                island[island == island[a]] = island[b]
    share = [np.array([np.mean([wrong for _, wrong in q]) if q else 0 for q in others])]
    for _ in range(7):
        share.append(np.array([np.mean([share[-1][b] for b, _ in q]) if q else 0 for q in others]))
    away = np.where(share[0] > 0, 0, 13)
    for k in range(1, 13):
        away = np.array([min(a, k if any(away[b] == k - 1 for b, _ in q) else 13) for a, q in zip(away, others)])
    many = np.array([len(q) for q in others])
    size = np.array([(island == k).sum() for k in island])
    assert size.min() == 1 and size.max() > 20
    want = [np.ones(300), np.log1p(np.minimum(many, 20)), many == 0, *(np.sqrt(share[k]) for k in (0, 1, 3, 7)), away / 13, away == 13, np.log(size) / np.log(1000)]
    assert how_sure.marks(n, i, j, d) == pytest.approx(np.array(want, float).T, abs=1e-4)


def test_a_turn_is_there_where_v3_sees_it_all_the_way_round():
    c, n, rise = all_round()
    there = Witness(c, rise).seen(*without(n, 65))
    assert (there.rays, there.more, there.hidden, there.cells) == (240, 1, 0, 12) and abs(there.at - 65) <= .5 and there.winding == pytest.approx(65, abs=1)
    absent = Witness(c, rise).seen(n, n > 65)                              # a solution that counts a turn too many from 65 on: nobody sees that turn
    assert (absent.rays, absent.more, absent.hidden, absent.cells) == (240, 0, 1, 12)
    double = np.where((n == 66) & (c.turn > .25) & (c.turn < .5), 1.96, rise)                           # a sheet that lies double in a quarter of the directions
    loose = Witness(c, double).seen(n, n > 65)
    assert (loose.more, loose.hidden) == (.25, .75) and loose.sectors == [0] * 3 + [1] * 3 + [0] * 6 and "hidden in  75% of  12 cells" in str(loose)
    assert Witness(c).seen(*without(n, 65)).more == 1                      # the count on m7 in place of v3
    assert Witness(c, np.full(len(c), np.nan)).seen(n, n > 65).rays == 0


def test_a_ray_has_a_say_only_if_v3_has_followed_it():
    c, n, rise = all_round()
    lost, wrong, one_side = (rise.copy() for _ in range(3))
    lost[(c.ray % 2 == 0) & (n == 66)] = np.nan                            # half of the rays: a step inside the zone isn't seen
    wrong[(c.ray % 2 == 0) & ((n == 61) | (n == 70))] = 1.96               # they see a sheet too many on both sides of it
    one_side[(c.ray % 2 == 0) & (n == 61)] = np.nan                        # they are lost on the inner side, and good on the outer one
    assert [Witness(c, r).seen(*without(n, 65)).rays for r in (lost, wrong, one_side)] == [120, 120, 240]


def test_a_turn_in_question_is_held_against_true_and_false_ones():
    true, false = [0, 0, .05, .1, .1], [.8, 1., .9]
    assert [vote(x, true, false) for x in (.1, .15, .25, .95, np.nan)] == [1, 0, 0, -1, None]
    assert vote(.45, true, false) == 0 and vote(.55, true, false) == -1    # nearer to the true ones, nearer to the false ones


@pytest.fixture(scope="module")
def three_solutions():
    """Sheets 54 to 118, two of which most rays don't show: 78 is seen up to height 150, 92 up to 110. The more sheets m7 is taken to miss, the more of
    the two are believed. -> crossings, true numbers, sheets, the graph at the middle price, and the numbers of all three solutions"""
    c, true = scroll(rays=(8, 12), sheets=range(54, 119), seen=lambda ray, sheet, turn, z: z < {78: 150, 92: 110}.get(sheet, 999))
    outside = true + (c.turn > .5)                                         # the sheet, whichever side of angle 0 the crossing lies on
    for rare in (78, 92):                                                  # the published fit has neither of them: there it puts them between two turns
        c.winding -= np.float32(np.heaviside(outside - rare, .5))
    short = np.r_[False, (np.diff(c.ray) == 0) & (np.abs(np.diff(outside)) == 2)]
    solutions = {name: solved(c, odds=np.where(short, np.nan, -4.), prices=Prices(missed=missed)) for name, missed in (("few", .01), ("middle", .2), ("many", .49))}
    n = {name: s[0] for name, s in solutions.items()}
    return c, true, outside, solutions["middle"][2], n


def test_whole_turns_that_tell_solutions_apart(three_solutions):
    c, true, outside, g, n = three_solutions
    np.testing.assert_array_equal(n["many"], true)
    noisy = {k: v + (np.random.default_rng(1).random(len(v)) < .01) for k, v in n.items()}              # and a few numbers that differ here and there
    turns = between(noisy, c, g)
    assert [(t.fewer, t.more) for t in turns] == [("few", "middle"), ("middle", "many")]
    for t, sheet in zip(turns, (78, 92)):
        assert ((t.beyond == (outside > sheet)) | (outside == sheet)).all()                            # that very sheet may lie on either side
        assert abs(t.winding - (77 if sheet == 78 else 90)) <= 1 and t.sectors[1:11] == [None] * 10       # the rays stand at angle 0
        assert t.heights == (100, 320)
    assert between({k: n["middle"] for k in "ab"}, c, g) == []


def test_a_part_that_hangs_on_nothing_is_no_turn(three_solutions):
    c, _, outside, g, n = three_solutions
    side = np.r_[outside > 78, np.zeros(g.nodes - len(c), bool)]
    moved = {"few": n["middle"], "many": n["middle"] + (outside > 78)}
    assert len(between(moved, c, g)) == 1
    joined = side[g.i] == side[g.j]                                        # take away every edge that joins the two sides
    assert between(moved, c, Graph(g.nodes, g.i[joined], g.j[joined], g.d[joined], g.more[joined], g.less[joined], kind=g.kind[joined])) == []


def test_every_choice_of_whole_turns_is_solved_exactly(three_solutions):
    c, true, outside, g, n = three_solutions
    turns = between(n, c, g)
    for wants in itertools.product((False, True), repeat=2):
        zone = switched(g, n["middle"], list(n.values()), turns, (True, False), wants)
        assert (~zone.graph.held).sum() < .6 * len(c)                     # most crossings keep their number, or move with the turn
        found, flow, _ = exact.solve(zone.graph, zone.n[zone.nodes])
        cost, bound = exact.check(zone.graph, found, flow)
        assert cost == bound == pytest.approx(lowest_cost_by_linprog(zone.graph), rel=1e-9)
        m, plain = zone.numbers(exact.lowest(zone.graph, found, flow)[0]), ~np.isin(outside, (78, 92))
        np.testing.assert_array_equal(m[plain], (true - sum((outside > s) & (not w) for s, w in zip((78, 92), wants)))[plain])
        as_ = {(False, False): "few", (True, False): "middle", (True, True): "many"}.get(wants)
        if as_:
            np.testing.assert_array_equal(m, n[as_])


def test_a_solution_is_a_good_start_at_other_prices(three_solutions):
    c, true, outside, g, n = three_solutions
    short = np.r_[False, (np.diff(c.ray) == 0) & (np.abs(np.diff(outside)) == 2)]
    m, flow, _ = exact.solve(g, begin(c))
    assert exact.check(g, m, carry(g, m, flow, g))[1] == g.cost(m)         # at the same prices nothing is left to do
    for name, missed in (("few", .01), ("many", .49)):
        other = build(c, steps(c), links.near(c, steps(c)), odds=np.where(short, np.nan, -4.), prices=Prices(missed=missed))[0]
        y = carry(g, m, flow, other)
        assert (y <= other.more).all() and (y >= -other.less).all()
        for solve in (exact.solve, functools.partial(blocks.solve, block=blocks.by_height(c.z, 60))):
            k, proof, _ = solve(other, m, flow=y)
            assert exact.check(other, k, proof)[0] == exact.check(other, k, proof)[1]
            np.testing.assert_array_equal(exact.lowest(other, k, proof)[0], n[name])


def test_a_turn_put_in_by_force_moves_everything_beyond_it(three_solutions):
    c, _, _, g, n = three_solutions
    zone = forced(g, n["middle"], 100)
    found, flow, _ = exact.solve(zone.graph, zone.n[zone.nodes])
    assert exact.check(zone.graph, found, flow)[0] == exact.check(zone.graph, found, flow)[1]
    more = zone.numbers(found) - n["middle"]
    assert set(more) == {0, 1} and (more[n["middle"] <= 100] == 0).all() and (more[n["middle"] >= 108] == 1).all()


def test_the_choice_among_whole_turns_from_one_command_to_the_next(three_solutions, tmp_path, monkeypatch, capsys):
    """The run lists the turns in question, the witnesses say which are there, the file takes it up, and the same command makes the result. v3 sees sheet
    78 on every ray. Of sheet 92 it says that it is a part of 91, where some rays count it"""
    c, true, outside, _, n = three_solutions
    s, file, folder = steps(c), tmp_path / "choice.json", tmp_path / "run"
    short = np.r_[False, (np.diff(c.ray) == 0) & (np.abs(np.diff(outside)) == 2)]
    middle = lambda w, sheet: short & (np.abs(w - sheet) < 1.5)
    rise = np.where(s.follows, np.where(middle(outside, 78), 1.98, 1.02), np.nan)
    rise[s.follows & ((outside == 92) | (np.r_[0, outside[:-1]] == 92))] = .5
    said = []
    r = Run(str(folder), "fit", "axis", "rays", v3=(str(tmp_path),), by_height=False, choice=str(file))
    r.work.out = lambda text, **k: said.append(text)
    pairs = dict(zip("ijd", links.near(c, s)))
    r.work.step("crossings", c.save)
    r.work.step("links", lambda path: np.savez(path, **pairs))
    r.work.step("v3", lambda path: np.savez(path, odds=np.where(short, np.nan, -4.).astype(np.float16), rise=rise.astype(np.float16)))
    r.work.step("graph", r.graph, ["crossings", "links", "v3"])
    r.solved("graph", "solution")

    def numbers(listed=None, switched=True):
        file.write_text(json.dumps({"solutions": [{"missed": .01}, {"missed": .49}]} | ({} if listed is None else {"turns": listed})))
        said.clear()
        r.numbered()
        assert check(folder, said.append) and "NOT PROVEN" not in " ".join(said)
        assert sum("switched.npz: cost" in t for t in said) == switched and sum("nothing is switched" in t for t in said) == 1 - switched
        with np.load(folder / "numbers.npz") as f:
            return f["n"]

    np.testing.assert_array_equal(numbers(switched=False), n["middle"])    # nothing is decided yet
    listed = json.loads((folder / "in_question.json").read_text())["turns"]
    assert [t["in"] for t in listed] == [True, False] and [round(t["winding"]) for t in listed] == [77, 90]
    assert [t["heights"] for t in listed] == [[100, 320]] * 2

    monkeypatch.setattr(choice, "RAYS", 50)                                # there are 96 rays here in all
    votes = choice.evidence(folder, out=lambda *a, **k: None)
    assert [t["vote"] for t in votes["v3"] if t["kind"] == "question"] == [1, -1]
    assert {t["vote"] for t in votes["v3"] if t["kind"] == "true"} == {1} and {t["vote"] for t in votes["v3"] if t["kind"] == "false"} == {-1}
    assert [round(12 * t["more"]) for t in votes["m7"] if t["kind"] == "question"] == [3, 1]             # and m7 on the lowest ones of twelve heights

    np.testing.assert_array_equal(numbers([t | {"in": True} for t in listed]), n["many"])
    np.testing.assert_array_equal(numbers([t | {"in": False} for t in listed]), n["few"])
    np.testing.assert_array_equal(numbers(listed, switched=False), n["middle"])                        # the run's own solution has these turns
    other = numbers([listed[0] | {"in": False}, listed[1] | {"in": True}])  # as no price has it
    plain = ~np.isin(outside, (78, 92))
    np.testing.assert_array_equal(other[plain], (true - (outside > 78))[plain])
    with np.load(folder / "numbers.npz") as f:
        good = {k: f[k] for k in f.files}
    assert main(["check", str(folder)]) == 0 and "all of them the ones from here" in capsys.readouterr().out
    np.savez(folder / "numbers.npz", **good | {"n": good["n"] + (np.arange(len(plain)) == np.flatnonzero(good["n"] != NONE)[500])})
    assert main(["check", str(folder)]) == 1 and "1 OF THEM WITH ANOTHER ONE THAN HERE" in capsys.readouterr().out
    np.savez(folder / "numbers.npz", **good)
    for wrong, words in ((listed[:1], "nothing clear about the whole turn at winding 9"), ([*listed, listed[0] | {"winding": 60., "sectors": []}], "speaks of a whole turn at winding 60")):
        with pytest.raises(ValueError, match=words):
            numbers(wrong)


def test_a_sheet_of_v3_moves_with_its_crossings():
    g = Graph(6, [4, 4, 4, 5], [0, 1, 2, 3], [0, 0, 0, 0], np.full(4, 9), np.full(4, 9), [0], [10], np.full(4, 3))
    turn = lambda *beyond: Turn("a", "b", np.array(beyond), 60., [])
    n = moved(g, np.array([10, 11, 12, 13, 12, 13]), [turn(False, True, True, True), turn(False, False, False, True)], (False, True), (True, False))
    assert n.tolist() == [10, 12, 13, 13, 13, 13]                          # the fixed node stays; two of three go up, and their sheet; one more, one less


def leaning(y, x):
    """Plane sheets, 15 voxels apart, 20 degrees off the faces of the cubes: which sheet lies at y, x (not rounded)"""
    return (x * np.cos(.35) + y * np.sin(.35)) / 15


class Held(np.ndarray):
    """An array that lies on a graphics card, as far as kept.Blocks can see"""
    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


@pytest.fixture
def cubes(tmp_path):
    """Two by two by two blocks of 80 voxels, in each v3's position with a sign and an offset of its own, on the sheets of `leaning`"""
    rng = np.random.default_rng(5)
    for z in (0, 80):
        layer = kept.Blocks(tmp_path / f"cubes_{z:+06d}.zarr.zip", (170, 170, 170), 80, 4)
        for y, x in np.ndindex(2, 2):
            true = leaning(np.arange(88)[:, None] + 80 * y, np.arange(88) + 80 * x)
            sheet = np.broadcast_to(rng.choice([-1, 1]) * true + rng.uniform(-3, 3), (88,) * 3).astype(np.float32)
            layer.add((z, 80 * y, 80 * x), (np.abs(sheet - np.round(sheet)) < .2).astype(np.float32).view(Held), sheet.view(Held))
        layer.close()
    return tmp_path


def test_kept_cubes_can_be_read_without_the_sheets(cubes):
    whole, half = list(kept.blocks([cubes])), list(kept.blocks([cubes], sheet=False))
    assert len(whole) == len(half) == 8 and all(b is None for _, b, _ in half) and whole[0][1].shape == (80,) * 3
    for (a, _, p), (b, _, q) in zip(whole, half):
        assert tuple(a) == tuple(b) and np.array_equal(p, q)


def test_crossings_with_one_position_in_a_cube_lie_on_one_sheet(cubes):
    """Rays along x through all cubes. Each cube numbers the sheets in its own way, and its neighbour's crossings near the face with them"""
    z, y = (v.ravel() for v in np.meshgrid(np.arange(5, 163, 6.), np.arange(5, 163, 6.), indexing="ij"))
    ray, sheet = (v.ravel() for v in np.meshgrid(np.arange(len(z)), np.arange(1, 14), indexing="ij"))
    x = (15 * sheet - y[ray] * np.sin(.35)) / np.cos(.35)
    ray, sheet, x = (v[(x > 5) & (x < 163)] for v in (ray, sheet, x))
    c = Crossings(ray, sheet, sheet + 60, np.full(len(ray), .3), z[ray], x, np.arange(len(z)), np.c_[z, y, 0 * z], np.tile([0, 0, 1.], (len(z), 1)), DR)
    row, cube, position = witness.positions(c, steps(c), [cubes])
    assert len(np.unique(cube)) == 8 and len(np.unique(row)) == len(c) and len(row) > 1.2 * len(c)      # many lie near a face and are in two cubes
    group, row, lower, counts = witness.on_sheets(row, cube, position, c.turn)
    first = np.full(group.max() + 1, -1)
    first[group] = sheet[row]
    assert (first[group] == sheet[row]).all() and (lower == 0).all() and set(counts) == {1.}
    assert len(first) < 8 * 11 and len(row) > 1.2 * len(c)
