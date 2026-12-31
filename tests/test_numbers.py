"""An invented roll whose fit has lost a turn: the rays have to bring it back."""
import numpy as np
import pytest

from crossdate.fit import numbers as N

INNER, OUTER, LOST, DR = 52, 84, 68.0, 15.0


def lost(phase):
    """Turns that the fit is short of, by the sheet's true place (number plus angle): none inside, one outside, spread over six turns"""
    return np.clip((phase - LOST + 3) / 6, 0, 1)


def rays(seed=0, count=5200, wrong=0.02, height=170.0):
    """Short pieces of rays through the roll, some across turn 0, a few with a sheet counted twice from one step on; and the true number of every crossing"""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("ray", "winding", "turn", "z", "level", "true")}
    for r in range(count):
        n, a, z, m = rng.integers(INNER, OUTER - 4), rng.random(), rng.random() * height, rng.integers(4, 9)
        k = np.arange(m)
        angle = a + rng.normal(0, 0.0004) * k                                    # one sheet further out with every step, and a little along the turn
        number = np.round(n + k + angle - angle % 1).astype(int)
        keep = number < OUTER
        level = k + (rng.random() < wrong * m) * (k >= rng.integers(1, m))
        level = level if rng.random() < 0.5 else level.max() - level             # half of the rays count inwards
        w = number - lost(number + angle % 1) + rng.normal(0, 0.03, m)
        for name, v in zip(out, (np.full(m, r), w, angle % 1, z + rng.normal(0, 1, m), level, number)):
            out[name].append(np.asarray(v)[keep])
    table = {k: np.concatenate(v) for k, v in out.items()}
    true = table.pop("true")
    return {k: v.astype(t) for (k, v), t in zip(table.items(), (np.int32, np.float32, np.float32, np.float32, np.int16))}, true


@pytest.fixture(scope="module")
def solved():
    table, true = rays()
    n, report = N.solve(table, inner=57.5, dr=DR, cycles=2, limit=5)
    return table, true, n, report


def test_every_crossing_gets_its_true_number(solved):
    table, true, n, report = solved
    assert (n == true).mean() > 0.985
    outside = table["winding"] > LOST + 4
    assert np.median(n[outside] - table["winding"][outside]) == pytest.approx(1, abs=0.05)       # the lost turn is back
    assert report["broken"]["cost"] < report["joined"]["cost"] + 1


def test_the_surface_foresees_rays_that_were_left_out(solved):
    table, true, n, _ = solved
    turns = N.surface(table, n, 46, 90, dr=DR)
    assert (np.diff(turns["place"], axis=0) > 0).all()
    other, truth = rays(seed=1, count=600, wrong=0)
    x = N.number(turns, other["winding"], other["turn"], other["z"])
    assert (np.abs(x - truth) < 0.5).mean() > 0.97
    ours, fit = N.foreseen(other, x, bands=((64, 74),)), N.foreseen(other, bands=((64, 74),))
    assert ours["3 to 7 sheets"]["64-73"] > 95 > fit["3 to 7 sheets"]["64-73"]


def test_known_numbers_stay_and_ties_have_the_right_difference(solved):
    table, true, _, _ = solved
    upper = table["z"] > 120
    known = np.where(upper, true, N.NONE)
    n, _ = N.solve(table, known, inner=57.5, dr=DR, cycles=1, limit=3)
    assert (n[upper] == true[upper]).mean() > 0.999
    a = np.linspace(0.6, 1.4, 900)                                               # a piece of sheet 75 that runs on through turn 0 as number 76
    m = np.floor(a).astype(int)
    a, m = np.repeat(a, 12), np.repeat(m, 12)
    points = dict(winding=75 + m - lost(75 + a), turn=a % 1, z=np.tile(np.linspace(0, 170, 12), 900), piece=np.zeros(len(a), int), turns=m)
    i, j, d, _ = N.ties_to_pieces(table, table["z"], points, DR)
    assert len(i) > 100 and set(np.unique(d)) in ({0, 1}, {-1, 0})
    assert (true[j] - true[i] == d).mean() > 0.99


def test_cuts_find_the_best_whole_numbers():
    rng = np.random.default_rng(3)
    for _ in range(40):
        a, b = rng.integers(0, 5, 9), rng.integers(0, 5, 9)
        a, b = a[a != b], b[a != b]
        e, w = rng.integers(-2, 3, len(a)), rng.integers(1, 20, len(a)) / 10
        p = N.cut_moves(np.zeros(5, int), a, b, e, w, np.arange(5) == 0, rounds=30, scale=10)
        g = np.stack(np.meshgrid([0], *[np.arange(-5, 6)] * 4, indexing="ij"), -1).reshape(-1, 5)
        best = (w * np.abs(g[:, b] - g[:, a] - e)).sum(1).min()
        assert (w * np.abs(p[b] - p[a] - e)).sum() == pytest.approx(best)
