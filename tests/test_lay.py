"""From numbered crossings to a table of turns: invented crossings whose places are known everywhere"""
import numpy as np
import pytest
from artificial_fit import AXIS, arrays, fit

from crossdate.export.lay import _close, in_fit, lay, main, read_crossings, read_numbers, read_sure
from crossdate.export.turns import Turns
from crossdate.fit.calm import calm

DR, FIRST, LAST = 15.0, 30, 40
Z = (1000.0, 1400.0)


class Even:
    """A map in which nothing happens"""
    dr = DR


def beside(n, a, z):
    """How far (in sheet distances) turn n lies beside the map: a gentle course that goes on over the seam, where turn n becomes turn n + 1"""
    s = n + a
    return 0.05 * np.sin(2 * np.pi * s / 1.7) + 0.3 * np.cos(z / 90 + s / 9)


def crossings(many=14000, scatter=0.3, wrong=0.03, seed=0):
    """Rays that cross all turns at about one angle and height, with the places of their crossings scattered by so many voxels; a few numbers are wrong"""
    rng = np.random.default_rng(seed)
    n = np.tile(np.arange(FIRST - 1, LAST + 2), many)
    a, z = (np.repeat(rng.uniform(*v, many), LAST - FIRST + 3) for v in ((0, 1), Z))
    w = n + beside(n, a, z) + rng.normal(0, scatter / DR, len(n))
    number = n + (rng.random(len(n)) < wrong) * rng.choice([-1, 1], len(n))
    return dict(winding=w, turn=a, height=z, number=number)


def off(table, n, a, z):
    """Voxels between the table's turns and the true ones"""
    t = Turns(Even(), table["place"], table["seen"], table["first"], table["z0"], table["dz"], around=0, torn=table["torn"])
    return np.abs(t.at(n, a, z) - n - beside(n, a, z)) * DR, t


@pytest.fixture(scope="module")
def table():
    return lay(**crossings(), dr=DR, first=FIRST, last=LAST, z0=Z[0], z1=Z[1])


def test_a_turn_goes_through_its_crossings(table):
    assert table["place"].shape == (11, 720, 35) and (np.diff(table["place"], axis=0) > 0.1).all()
    rng = np.random.default_rng(1)
    n, a, z = rng.integers(FIRST, LAST + 1, 20000), rng.uniform(0.02, 0.98, 20000), rng.uniform(1030, 1370, 20000)
    d, t = off(table, n, a, z)
    assert np.median(d) < 0.3 and np.percentile(d, 99) < 1.5 and d.max() < 5       # voxels, in spite of the wrong numbers
    assert t.seen[:, 2:-2, 2:-2].mean() > 0.99 and not t.torn[:, 2:-2, 2:-2].any()


def test_the_table_says_how_sure_its_numbers_are(table):
    x = crossings()
    sure = np.where(x["turn"] < 0.5, 90, 40)
    sure[x["number"] != np.rint(x["winding"])] = 1                                 # the wrong ones lie on other sheets: no node is laid through them
    keep = (x["turn"] < 0.7) | (x["turn"] > 0.8)
    got = lay(**{k: v[keep] for k, v in x.items()}, sure=sure[keep], dr=DR, first=FIRST, last=LAST, z0=Z[0], z1=Z[1])
    s = got["sure"]
    assert s.dtype == np.uint8 and s.shape == got["place"].shape and "sure" not in table
    assert (s[:, 10:350] == 90).mean() > 0.999 and (s[:, 370:490] == 40).mean() > 0.999 and set(np.unique(s[:, 10:350])) <= {0, 90}
    assert ((s[:, 340:380] >= 40) & (s[:, 340:380] <= 90)).mean() > 0.999 and not s[:, 540:560].any()                          # nobody has measured there
    np.testing.assert_array_equal(got["place"][:, :480], table["place"][:, :480])


def test_the_seam_is_like_any_other_place(table):
    n = np.repeat(np.arange(FIRST + 1, LAST), 200)
    a, z = np.tile(np.r_[np.linspace(0, 0.006, 100), np.linspace(0.994, 1 - 1e-9, 100)], LAST - FIRST - 1), np.linspace(1050, 1350, len(n))
    d, _ = off(table, n, a, z)
    assert np.median(d) < 0.3 and d.max() < 4


def test_where_the_count_changes_there_is_a_cut_and_nothing_between():
    x = crossings(wrong=0)
    x["number"] = x["number"] - ((x["height"] > 1200) & (x["number"] > 34))       # from here on one turn fewer was counted
    table = lay(**x, dr=DR, first=FIRST, last=LAST, z0=Z[0], z1=Z[1])
    n, a = np.full(3000, 37), np.random.default_rng(2).uniform(0.02, 0.98, 3000)
    for z, more in ((1150.0, 0), (1250.0, 1)):
        d, t = off(table, n, a, np.full(3000, z))
        moved = np.abs(t.at(n, a, np.full(3000, z)) - n - more - beside(n + more, a, z)) * DR
        assert np.median(moved) < 0.4 and np.percentile(moved, 99) < 3
    torn = t.torn[37 - FIRST, 5:-5]
    k = np.arange(torn.shape[1])
    assert torn.any(1).all()                                                       # all the way round
    assert (np.abs(1000 + 12 * (k + 0.5) - 1200)[torn.any(0)] < 45).all() and torn.sum(1).mean() < 4.5        # and only there: some 50 voxels


@pytest.mark.parametrize("say", (0.3, 0.7))
def test_two_turns_never_lie_on_one_sheet(say):
    x = crossings(many=9000, wrong=0)
    n, a, z = x["number"], x["turn"], x["height"]
    there = (np.abs(a - 0.5) < 0.1) & (np.abs(z - 1200) < 90)
    x["number"] = n + (there & (n == 34) & (np.random.default_rng(4).random(len(n)) < say))                  # so many on the sheet of turn 34 say 35,
    x["number"][there & (n == 35)] = -9999                                        # and nobody knows the number of the next sheet
    table = lay(**x, dr=DR, first=FIRST, last=LAST, z0=Z[0], z1=Z[1])
    inside = slice(300, 420), slice(12, 22)
    stays, goes = (34, 35) if say < 0.5 else (35, 34)
    seen = table["seen"][:, *inside]
    assert (seen[stays - FIRST] > 0.1).all() and not seen[goes - FIRST].any()
    angles, heights = (np.arange(*inside[0].indices(720)) + 0.5) / 720, 1000 + 12.0 * np.arange(12, 22)
    assert (np.abs(table["place"][stays - FIRST, *inside] - 34 - beside(34, angles[:, None], heights)) * DR).max() < 3


def test_no_two_turns_share_a_sheet_however_the_numbers_contradict_each_other():
    x, rng = crossings(many=9000, wrong=0), np.random.default_rng(7)
    for a, z in zip(rng.uniform(0, 1, 60), rng.uniform(*Z, 60)):                   # 60 patches in which one more or one fewer was counted
        there = np.hypot((x["turn"] - a) * 2 * np.pi * 35 * DR, x["height"] - z) < rng.uniform(10, 60)
        x["number"][there] += rng.choice([-1, 1])
    table = lay(**x, dr=DR, first=FIRST, last=LAST, z0=Z[0], z1=Z[1])
    for apart in range(1, 4):                                                      # nor do the nodes that nobody has measured: the export draws them too
        assert ((table["place"][apart:] - table["place"][:-apart]) * DR).min() > 5 * apart - 0.01
    assert 0.8 < (table["seen"] > 0).mean() < 0.999


@pytest.mark.parametrize("pressed, stay", ((0.6, 1.0), (0.3, 1 / 11)))
def test_how_close_two_turns_come_is_measured_in_the_scan(pressed, stay):
    still, x = calm(fit()), crossings(many=5000, wrong=0)
    still.surface = lambda w, a, z: np.stack([z, *(pressed * (w + a) * still.dr * v(2 * np.pi * a) for v in (np.sin, np.cos))], 1)          # behind the flow the
    x["winding"] = x["number"].astype(float)                                       # turns lie 9 or 4.5 voxels apart: in the second case only one of them is right
    table = lay(**x, dr=still.dr, first=FIRST, last=LAST, z0=Z[0], z1=Z[1], still=still)
    assert abs((table["seen"] > 0).mean() - stay) < 0.1


def test_a_sheet_that_is_inclined_to_the_map_is_not_cut_but_a_change_of_the_count_on_it_is():
    rng = np.random.default_rng(5)
    n, a, z = np.tile(np.arange(FIRST, LAST + 1), 5000), np.repeat(rng.uniform(0.3, 0.5, 5000), LAST - FIRST + 1), np.repeat(rng.uniform(*Z, 5000), LAST - FIRST + 1)
    ramp = lambda z: 15 * np.tanh((z - 1200) / 32)                                 # voxels: two sheet distances up, 11 of the 30 voxels within 24
    w = n + (ramp(z) + rng.normal(0, 0.5, len(n))) / DR
    even = dict(dr=DR, first=FIRST, last=LAST, z0=Z[0], z1=Z[1])
    table = lay(w, a, z, n, **even)
    inside = slice(230, 346), slice(4, -4)
    off = (table["place"] - np.arange(FIRST, LAST + 1)[:, None, None]) * DR - ramp(1000 + 12.0 * np.arange(35))
    assert np.abs(off)[:, *inside].max() < 2 and not table["torn"][:, *inside].any()
    table = lay(w, a, z, n + (a > 0.4), **even)                                    # from here on one more was counted
    torn = table["torn"][3:-3, *inside]
    assert torn.any(1).mean() > 0.99 and np.median(torn.sum(1)) < 3


def test_the_gaps_of_the_map_may_be_narrow_and_wide():
    f, rng = fit(), np.random.default_rng(6)
    still = calm(f)
    many = np.diff(still.start)
    w = np.repeat(np.arange(f.turns), many)
    a = (np.arange(still.start[-1]) - np.repeat(still.start[:-1], many)) / np.repeat(many, many)
    still.radius[:] = (f.dr * (w + a) + np.where(w % 2, 6, -6) * np.exp(-((a - 0.5) / 0.1) ** 4))[:, None]                # gaps of 3 and 27 voxels by turns
    n, a, z = np.tile(np.arange(20, 32), 6000), np.repeat(rng.uniform(0.35, 0.65, 6000), 12), np.repeat(rng.uniform(1100, 1500, 6000), 12)
    true = lambda n, a, z: f.dr * (n + 0.4 + a) + 2 * np.sin(z / 20) * np.cos(200 * a)                                    # the sheets lie evenly and have small waves
    r = true(n, a, z) + rng.normal(0, 0.3, len(n))
    x = still._apply_gaps(np.stack([z, r * np.sin(2 * np.pi * a), r * np.cos(2 * np.pi * a)], 1), True)
    winding = np.hypot(x[:, 1], x[:, 2]) / f.dr - a
    table = lay(winding, a, z, n, f.dr, z0=1100.0, z1=1500.0, still=still)
    inside = slice(260, 460), slice(2, -2)
    assert not table["torn"][:, *inside].any()
    t, a_, z_ = (v.ravel() for v in np.meshgrid(np.arange(1, 11), (np.arange(*inside[0].indices(720)) + 0.5) / 720, 1100 + 12.0 * np.arange(2, 32), indexing="ij"))
    node = t, np.rint(a_ * 720 - 0.5).astype(int), np.rint((z_ - 1100) / 12).astype(int)
    for places, its in ((table["place"], still), (in_fit(table, still, f), f)):    # the second one says the same places in the fit's own numbers
        y = its._apply_gaps(its.on(places[node].astype(float), a_, z_), False)
        off = np.abs(np.hypot(y[:, 1], y[:, 2]) - true(t + 20, a_, z_))            # voxels
        assert np.median(off) < 0.3 and off.max() < 2
    table = lay(winding, a, z, n - (z > 1300), f.dr, z0=1100.0, z1=1500.0, still=still)                                   # one fewer was counted: in the wide gaps a
    torn = table["torn"][2:-2, 300:420, 10:23]                                                                            # sheet farther is 0.56 of a winding
    assert torn.any(2).mean() > 0.99


def test_a_small_tear_is_closed_and_a_long_one_stays():
    j, k = np.meshgrid(np.arange(80), np.arange(40), indexing="ij")
    even = (0.004 * j - 0.01 * k).astype(np.float32)
    shift, torn = np.stack([even, even]), np.zeros((2, 80, 39), bool)
    shift[0, 30:32, 20:22] += 1                                                    # four nodes on another sheet: torn all around, whole between them
    torn[0, 29:32, 19:22] = True
    torn[0, 30, 20] = False
    shift[1, 40:, :25] += 1                                                        # a change of the count that ends inside the table
    torn[1, 39, :25] = True
    long, moved = shift[1].copy(), _close(shift, torn)
    assert moved[0].sum() == 16 and not moved[1].any() and (shift[1] == long).all()
    np.testing.assert_allclose(shift[0], even, atol=0.01)


def test_a_file_with_several_versions(tmp_path):
    ray, level = np.array([5, 5, 5, 9]), np.array([0, 1, 3, 2])
    names = dict(ray=ray, level=level, n=np.array([60, 61, -9999, 80], np.int16))
    np.savez(tmp_path / "one.npz", **names)
    np.savez(tmp_path / "many.npz", **names, choice=np.array([[False, True], [True, True]]), d=np.array([[0, 0, 1, 0], [0, 1, 0, -2]], np.int8), name=["a", "b"])
    key, n = read_numbers(tmp_path / "one.npz")
    assert n.tolist() == [60, 61, 80] and read_numbers(tmp_path / "many.npz", "11")[1].tolist() == [60, 62, 78] and read_numbers(tmp_path / "many.npz", "01")[1].tolist() == [60, 61, 80]
    for choice in (None, "10", "1"):
        with pytest.raises(ValueError, match="version"):
            read_numbers(tmp_path / "many.npz", choice)
    np.savez(tmp_path / "a.npz", ray=ray[1:], level=level[1:], winding=[61.5, 62.5, 80.5], turn=[0.1, 0.2, 0.3], z=[10.0, 20.0, 30.0])      # the files overlap,
    np.savez(tmp_path / "b.npz", ray=[5, 5, 7], level=[1, 0, 0], winding=[61.5, 60.5, 1.0], turn=[0.1, 0.0, 0.9], z=[10.0, 5.0, 1.0])       # and hold more than was numbered
    x = read_crossings([tmp_path / "a.npz", tmp_path / "b.npz"], key, n)
    assert sorted(zip(x["number"], x["winding"], x["height"])) == [(60, 60.5, 5.0), (61, 61.5, 10.0), (80, 80.5, 30.0)]
    with pytest.raises(ValueError, match="1 of 3"):
        read_crossings([tmp_path / "a.npz"], key, n)


def test_command_line(tmp_path, capsys):
    from crossdate.export.turns import ON
    d = arrays()
    f, still = fit(), None
    np.savez(tmp_path / "fit.npz", **d)
    (tmp_path / "axis.json").write_text('{"control_points": [%s]}' % ", ".join('{"z": %f, "y": %f, "x": %f}' % p for p in AXIS))
    rng = np.random.default_rng(3)
    ray, level = np.repeat(np.arange(5000), 8), np.tile(np.arange(8), 5000)
    n, a, z = 20 + level, np.repeat(rng.uniform(0, 1, 5000), 8), np.repeat(rng.uniform(1100, 1500, 5000), 8)
    np.savez(tmp_path / "crossings.npz", ray=ray, level=level, winding=(n + 0.4).astype(np.float32), turn=a.astype(np.float32), z=z.astype(np.float32))
    np.savez(tmp_path / "numbers.npz", ray=ray, level=level, n=n.astype(np.int16))
    mixed = rng.permutation(len(ray))
    np.savez(tmp_path / "sure.npz", ray=ray[mixed], level=level[mixed], sure=(70 + level)[mixed].astype(np.uint8))
    main([str(tmp_path / "numbers.npz"), str(tmp_path / "turns.npz"), "--crossings", str(tmp_path / "crossings.npz"), "--fit", str(tmp_path / "fit.npz"),
          "--axis", str(tmp_path / "axis.json"), "--calm", str(tmp_path / "calm.npz"), "--own", str(tmp_path / "own.npz"), "--heights", "1080-1520",
          "--sure", str(tmp_path / "sure.npz")])
    assert "turns 20 to 27" in capsys.readouterr().out
    with pytest.raises(ValueError, match="without its peaks"):
        Turns.load(tmp_path / "turns.npz", f)
    still = calm(f)
    t = Turns.load(tmp_path / "turns.npz", still)
    w, a, z = np.full(400, 23), rng.uniform(0.05, 0.95, 400), rng.uniform(1130, 1470, 400)
    assert (t.what(w, a, z) == ON).mean() > 0.99 and (t.how_sure(w, a, z) == 73).mean() > 0.99
    with pytest.raises(ValueError, match="1 of 3"):
        read_sure(tmp_path / "sure.npz", np.array([5 * 1024 + 2, 5 * 1024 + 9, 6 * 1024]))
    np.testing.assert_allclose(still.surface(t.at(w, a, z), a, z), f.surface(w + 0.4, a, z), atol=0.8)      # voxels in the scan
    own = Turns.load(tmp_path / "own.npz", f, around=0)
    np.testing.assert_allclose(f.surface(own.at(w, a, z), a, z), f.surface(w + 0.4, a, z), atol=0.8)


def test_a_surface_goes_straight_on_where_the_map_has_a_peak(tmp_path):
    from crossdate.export import fit_windings
    from crossdate.export.__main__ import main as write
    from crossdate.fit.model import GAPS
    from crossdate.surface import Surface
    from test_calm import ANGLE, ROW, WINDING, with_peaks
    plain, d = fit(), arrays()
    pulled = with_peaks(plain, turns=(WINDING, WINDING + 1))                       # as a mark pulls it: the sheets themselves lie where they lay
    d[GAPS][0, 0] = pulled.gaps
    np.savez(tmp_path / "fit.npz", **d)
    (tmp_path / "axis.json").write_text('{"control_points": [%s]}' % ", ".join('{"z": %f, "y": %f, "x": %f}' % p for p in AXIS))
    rng, height = np.random.default_rng(4), pulled.gap_heights()[ROW]
    turns = np.arange(WINDING - 3, WINDING + 5)
    a, z = (np.repeat(v, len(turns)) for v in (ANGLE + rng.uniform(-0.25, 0.25, 20000), rng.uniform(1050, 1750, 20000)))
    n = np.tile(turns, 20000)
    s = pulled.to_spiral(plain.surface(n + 0.4, a, z))
    w, t = pulled.number(s)                                                        # what the crossings' file says: places in the map with the peak
    np.savez(tmp_path / "crossings.npz", ray=np.arange(20000).repeat(len(turns)), level=np.tile(np.arange(len(turns)), 20000), winding=w.astype(np.float32), turn=t.astype(np.float32), z=s[:, 0].astype(np.float32))
    np.savez(tmp_path / "numbers.npz", ray=np.arange(20000).repeat(len(turns)), level=np.tile(np.arange(len(turns)), 20000), n=n.astype(np.int16))
    main([str(tmp_path / v) if "." in v else v for v in ("numbers.npz", "turns.npz", "--crossings", "crossings.npz", "--fit", "fit.npz", "--axis", "axis.json", "--calm", "calm.npz")])
    Surface(dict(fit_windings(pulled, range(WINDING - 1, WINDING + 3)))).save_npz(tmp_path / "base.npz")
    write([str(tmp_path / v) if "." in v else v for v in ("turns.npz", "./out", "--base", "base.npz", "--base-fit", "fit.npz", "--axis", "axis.json", "--calm", "calm.npz")] + ["--windings", f"{WINDING - 1}-{WINDING + 2}"])
    out, seen = Surface.load(tmp_path / "out"), 0
    for w in range(WINDING - 1, WINDING + 3):
        p = out.grid(w)
        p = p[:, np.isfinite(p).all(0)].T.astype(float)
        s = plain.to_spiral(p)
        number, turn = plain.number(s)
        near = (np.abs(turn - ANGLE) * 2 * np.pi * w * plain.dr < 60) & (np.abs(s[:, 0] - height) < 60)
        seen += near.sum()
        assert (np.abs(number - w - 0.4) * plain.dr)[near].max() < 2.0               # voxels beside the sheet, under the peak of 12
    assert seen > 60
