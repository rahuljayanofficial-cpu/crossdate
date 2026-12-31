"""The fit's map without its peaks, on a small invented fit"""
import copy

import numpy as np
import pytest
from artificial_fit import fit
from crossdate.fit.calm import Calm, calm, renumber
from crossdate.fit.model import TAU, gap_logits

WINDING, ANGLE, ROW = 30, 0.41, 11                              # where the invented mark pulls


def with_peaks(plain, far=12.0, turns=(WINDING,)):
    """The fit with one number of its gaps moved, as a mark moves it: there these turns lie `far` voxels farther out, those around them don't"""
    logits = plain.gaps.copy()
    top = plain.index[-1]
    for w, way in ((turns[0] - 1, 1), (turns[-1], -1)):                          # the gap below them wider, the one above narrower
        node = int(round((plain.index[w] + (plain.index[w + 1] - plain.index[w]) * ANGLE) / top * (top - 1)))
        gap = plain.radii(ANGLE, plain.gap_heights()[ROW])[0]
        logits[ROW, node] = gap_logits(max(gap[w + 1] - gap[w] + way * far, 2.6), plain.dr)
    return plain.with_gaps(logits)


def places(n=4000, seed=0, windings=(6, 41)):
    rng = np.random.default_rng(seed)
    return rng.uniform(*windings, n), rng.uniform(0, 1, n), rng.uniform(1010, 1790, n)


def test_a_peak_goes_and_the_rest_stays():
    plain = fit()
    pulled = with_peaks(plain)
    z = pulled.gap_heights()[ROW]
    turns = np.arange(WINDING - 3, WINDING + 4, dtype=float)
    high = np.linalg.norm(pulled.surface(turns, ANGLE, z) - plain.surface(turns, ANGLE, z), axis=1)
    assert high.max() > 8
    still = calm(pulled)
    assert np.linalg.norm(still.surface(turns, ANGLE, z) - plain.surface(turns, ANGLE, z), axis=1).max() < 1
    w, a, h = places()
    along = np.abs((a - ANGLE + 0.5) % 1 - 0.5) * TAU * w * plain.dr
    far = (along > 60) | (np.abs(h - z) > 90)
    assert np.linalg.norm(still.surface(w, a, h) - pulled.surface(w, a, h), axis=1)[far].max() < 0.5


def test_both_maps_lead_to_the_same_scan():
    pulled = with_peaks(fit(), turns=(WINDING, WINDING + 1))
    still = calm(pulled)
    w, a, h = places()
    a[:500], h[:500] = ANGLE + np.linspace(-0.01, 0.01, 500), pulled.gap_heights()[ROW]
    w[:500] = np.linspace(WINDING - 2, WINDING + 3, 500)
    v = renumber(pulled, still, w, a, h)
    assert np.abs(v - w)[:500].max() > 0.5 and np.median(np.abs(v - w)[500:]) < 0.01
    x = pulled.surface(w, a, h)
    np.testing.assert_allclose(still.surface(v, a, h), x, atol=1e-6)
    number, turn = still.number(still.to_spiral(x))
    np.testing.assert_allclose(number + turn, v + a, atol=1e-3)                  # and back


def test_turns_keep_their_order():
    still = calm(with_peaks(fit(), far=40.0))
    a, h = np.linspace(ANGLE - 0.02, ANGLE + 0.02, 41), np.linspace(1010, 1790, 40)
    A, Z = (v.ravel() for v in np.meshgrid(a, h))
    r = np.stack([np.hypot(*still._apply_gaps(still.on(float(w), A, Z), False)[:, 1:].T) for w in range(2, 43)])
    assert np.diff(r, axis=0).min() > 2.4


def test_it_can_be_kept_for_all_heights_and_read_for_some(tmp_path):
    pulled = with_peaks(fit())
    still = calm(pulled)
    still.save(tmp_path / "calm.npz")
    part = copy.copy(pulled)
    part.gap_first, part.gaps = pulled.gap_first + 5, pulled.gaps[5:20]
    again = Calm.load(tmp_path / "calm.npz", part)
    w, a, _ = places()
    h = np.linspace(part.gap_heights()[0], part.gap_heights()[-1] - 1, len(w))
    np.testing.assert_array_equal(again.surface(w, a, h), still.surface(w, a, h))
    assert still.without_peaks and not getattr(pulled, "without_peaks", False)
    part.gap_first, part.gaps = pulled.gap_first + 15, np.concatenate([pulled.gaps[15:], pulled.gaps[:5]])
    with pytest.raises(ValueError, match="all the heights"):
        Calm.load(tmp_path / "calm.npz", part)
