import numpy as np

from artificial_fit import fit
from crossdate.fit.settle import BETWEEN, ON, UNSEEN, Lines, Sheets, into_fit, settle, starts

TURNS, ROWS, COLUMNS, GAP = 9, 24, 48, 20.0                                      # turns 20 voxels apart, a grid of 0.4 x 0.4 mm


def _sheets(true, rng, scatter=0.5, missed=0.15, false=0.1):
    """What a prediction shows: the true sheets, a little off, some missing, and a few that are none"""
    first, u = [0], []
    for i in range(true.shape[1]):
        for k in range(true.shape[2]):
            v = true[:, i, k][rng.random(len(true)) > missed]
            v = np.r_[v + rng.normal(0, scatter / GAP, len(v)), rng.uniform(0, TURNS - 1, rng.poisson(false * TURNS))]
            u.append(np.sort(v))
            first.append(first[-1] + len(v))
    return Sheets(np.array(first), np.concatenate(u))


def _world(seed=0):
    """Sheets that wave by a tenth of a gap; turn 4 was missing on one half and has been put halfway"""
    rng = np.random.default_rng(seed)
    i, k = np.meshgrid(np.arange(ROWS), np.arange(COLUMNS), indexing="ij")
    wave = 0.1 * np.sin(2 * np.pi * (i / 20 + k / 24))                           # the same at both ends of the turn
    true = np.arange(TURNS)[:, None, None] + np.repeat(wave[None], TURNS, 0)
    place = np.arange(TURNS)[:, None, None] + np.zeros_like(true)
    place[4, :, 12:36] += 0.4
    true[0] = place[0]
    return true, place, [_sheets(true, rng) for _ in range(3)]


def _lines(place, sheets):
    return Lines(place, np.full(place.shape, GAP), sheets, 0.4, 0.4)


def test_turns_come_onto_their_sheets():
    true, place, sheets = _world()
    done = settle(_lines(place, sheets))
    before, after = np.abs(place - true)[4, :, 12:36], np.abs(done.place - true)
    assert before.mean() > 0.35
    assert after[4, :, 12:36].mean() < 0.04                                      # under a voxel
    assert (after[1:] < 0.1).mean() > 0.97
    np.testing.assert_array_equal(done.place[0], place[0])                       # the fixed turn stays
    assert done.energy[2] <= done.energy[1] and done.energy[2] < done.energy[0]


def test_order_reach_and_share_without_sheets():
    true, place, sheets = _world(1)
    hole = [Sheets(*_without(s, slice(8, 16), slice(16, 32))) for s in sheets]   # no prediction shows anything there
    done = settle(_lines(place, hole))
    gap = np.diff(place, axis=0)
    assert (np.diff(done.place, axis=0) > 0.29 * gap).all()                      # never crossing, never touching
    way = done.place - place
    assert (way[1:-1] <= 0.5 * gap[1:] + 1e-9).all() and (way[1:-1] >= -0.5 * gap[:-1] - 1e-9).all()
    assert (done.state[1:, 10:14, 20:28] == UNSEEN).all()
    assert (np.abs(done.place - true)[1:, 10:14, 20:28] < 0.3).mean() > 0.9     # carried in from around the hole
    assert (done.state[1:, :6] == ON).mean() > 0.8 and (done.state == BETWEEN).any()


def _without(s, rows, columns):
    count = np.diff(s.first)
    line = np.repeat(np.arange(len(count)), count)
    i, k = line // COLUMNS, line % COLUMNS
    keep = ~((i >= rows.start) & (i < rows.stop) & (k >= columns.start) & (k < columns.stop))
    return np.r_[0, np.cumsum(np.bincount(line[keep], minlength=len(count)))], s.u[keep]


def test_there_and_back_through_the_gaps():
    """Places written into a fit's gaps make a fit whose turns run through them, and are read out of it again"""
    old, first, last, height = fit(), 16, 34, np.arange(1050, 1700, 48.0)
    n, i, k = np.meshgrid(np.arange(first, last + 1), np.arange(len(height)), np.arange(360), indexing="ij")
    way = n - first + (k + 0.5) / 360                                                      # turns from the start, on over the seam
    place = n + np.minimum(way, 4) * 0.05 * np.sin(2 * np.pi * (3 * way + i / 14))         # the innermost turn stays nearly as it was
    step = np.clip(3 - np.abs(way % 1 - 0.6) * 15, 0, 1)
    place -= step * step * (3 - 2 * step) * np.clip((n - 22) / 2, 0, 1)                    # between 0.47 and 0.73 of the turn there is one turn more: 23
    new = into_fit(old, place, first, height)
    np.testing.assert_allclose(starts(old, new, first, last, height), place, atol=0.06)     # of a turn of 15 voxels
    assert np.abs(starts(old, new, first, last, height) - place).mean() < 0.01
    r, s = (f.radii((np.arange(360) + 0.5) / 360, height[8]) for f in (old, new))
    np.testing.assert_array_equal(s[:, :first], r[:, :first])
    assert (np.diff(s, axis=1) > 2.5).all()
