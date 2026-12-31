import numpy as np

from artificial_fit import fit, rays, shifted
from crossdate.fit import parent as P

FIRST, LAST = 14, 36
FEW = dict(grids=((45, 96.0), (90, 96.0)), looks=((0, 2.0, 1.2), (0, 1.5, 0.8), (0, 1.0, 0.5)), rounds=(2, 3))        # for some thousand rays


def _right(truth, other, w, a, z):
    """Is the other fit's turn w on the sheet that the true fit calls w?"""
    q, u = truth.number(truth.to_spiral(other.surface(w, a, z)))
    return np.abs(q - w + np.round(u - a)) < 0.5


def test_map_there_and_back():
    m = fit()
    rng = np.random.default_rng(0)
    p = m.on(rng.uniform(3, 40, 500), rng.random(500), rng.uniform(1100, 1700, 500))
    np.testing.assert_allclose(m.to_spiral(m.to_scan(p)), p, atol=0.2)
    w, a = m.number(p)
    np.testing.assert_allclose(m.on(w, a, p[:, 0]), p, atol=1e-6)


def test_missing_and_false_turn_are_put_right(tmp_path):
    truth = fit(lift=0.04)                                                                             # heights in scan and fit differ by 66
    faults = [(22, (0.5, 0.8), (1100, 1500), 1), (20, (0.1, 0.3), (1200, 1700), -1)]              # the first one jumps over a sheet
    wrong = truth.with_gaps(P.regap(truth, shifted(FIRST, LAST + P.BEYOND - FIRST, 840.0, 13, faults))[0])
    r = rays(truth)
    np.savez(tmp_path / "rays.npz", ray_origin_zyx=r["origin"], ray_step_zyx=r["step"], crossing_offsets=r["offsets"], crossing_t=r["t"], crossing_level=r["level"])
    better, turns, report = P.correct(wrong, P.load_rays(tmp_path / "rays.npz", (1000, 1800)), FIRST, LAST, **FEW)
    w, a, z = (v.ravel() for v in np.meshgrid(np.arange(25, 34, 2), np.linspace(0.55, 0.75, 9), np.linspace(1130, 1470, 8), indexing="ij"))
    assert _right(truth, wrong, w, a, z).mean() < 0.2
    assert _right(truth, better, w, a, z).mean() > 0.95
    w, a, z = (v.ravel() for v in np.meshgrid(np.arange(23, 34, 2), np.linspace(0.14, 0.26, 7), np.linspace(1230, 1670, 8), indexing="ij"))
    assert _right(truth, better, w, a, z).mean() > 0.95 > 0.2 > _right(truth, wrong, w, a, z).mean()
    w, a, z = (v.ravel() for v in np.meshgrid(np.arange(15, 34, 2), np.linspace(0.36, 0.44, 5), np.linspace(1060, 1740, 9), indexing="ij"))
    assert _right(truth, better, w, a, z).mean() > 0.97
    t, h = (v.ravel() for v in np.meshgrid(np.linspace(0, 0.99, 40), np.linspace(1010, 1790, 14)))
    before, after = wrong.radii(t, h), better.radii(t, h)
    np.testing.assert_array_equal(before[:, : FIRST + 1], after[:, : FIRST + 1])                       # nothing inside the first turn moves
    assert np.diff(after[:, : LAST + 1], axis=1).min() > 2.5                                           # turns never cross
    P.save(tmp_path / "parent.npz", better, turns, report)
    again, _ = P.load(tmp_path / "parent.npz", wrong)
    np.testing.assert_array_equal(again.gaps, better.gaps)


def test_right_numbers_stay():
    truth = fit()
    same, turns, report = P.correct(truth, rays(truth, n=1500), FIRST, LAST, **FEW)
    t, h = (v.ravel() for v in np.meshgrid(np.linspace(0, 0.99, 30), np.linspace(1100, 1700, 9)))
    off = np.abs(same.radii(t, h) - truth.radii(t, h))[:, : LAST + 1]
    assert (off > 7.5).mean() < 0.005 and np.median(off) < 1.5
    assert report["number_at_the_last_turn"]["share_of_places"][str(LAST)] > 0.95
    w, a, z = np.arange(15.0, 35.0), np.linspace(0.02, 0.98, 20), np.linspace(1050, 1750, 20)
    assert (np.abs(turns.at(w, a, z) - w) < 0.4).mean() > 0.9
    assert turns.outermost().max() <= LAST + P.BEYOND
