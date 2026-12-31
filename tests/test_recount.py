"""Counting along rays, on an invented scroll: a spiral whose sheets are 14 voxels apart, a network that sees one sheet too many in one
sector and a second model that misses one in another."""
import zipfile

import numpy as np
import pytest

from crossdate.recount import agree, collect, count, m7, rays as R
from crossdate.recount.kept import blocks
from crossdate.recount.seeds import on_surface
from crossdate.surface import Surface

torch = pytest.importorskip("torch")
from crossdate.recount.sweep import Sweep, bundle_offsets, plan  # noqa: E402

GAP, INNER, SIDE, STRIDE, SAMPLES = 14.0, 40.0, 64, 48, 128
EXTRA, MISSING = (0.10, 0.16), (0.45, 0.51)                                                      # sectors, in turns


def turn(y, x):
    """Winding number of a place: whole numbers on the sheets."""
    return (np.hypot(y, x) - INNER) / GAP - np.arctan2(y, x) / (2 * np.pi) % 1


def angle(y, x):
    return np.arctan2(y, x) / (2 * np.pi) % 1


def near_sheet(w, width=0.17):
    return np.abs(w - np.round(w)) < width


class Box:
    def __init__(self, value, scale=1.0):
        self.value, self.scale = value, scale

    def box(self, corner, size):
        z, y, x = (np.arange(size, dtype=np.float32) + c for c in corner)
        y, x = ((v + 0.25) * 2 if self.scale == 2 else v for v in (y, x))
        return np.broadcast_to(self.value(y[:, None], x[None, :]), (size,) * 3).astype(np.uint8)


class World:
    scan = Box(lambda y, x: np.ones(np.broadcast(y, x).shape))
    sheets = Box(lambda y, x: near_sheet(turn(y, x)) & ~((np.round(turn(y, x)) == 5) & (angle(y, x) > MISSING[0]) & (angle(y, x) < MISSING[1])))
    wave = Box(lambda y, x: 127 + 120 * np.cos(2 * np.pi * turn(y, x)), 2)


class Net:
    """v3 of the invented scroll: free sign and offset in every cube, and a sheet of its own between turns 5 and 6 in one sector."""
    device = "cpu"

    def __init__(self):
        self.calls, self.corner = 0, None

    def __call__(self, cube):
        self.calls += 1
        z, y, x = self.corner
        w = turn(np.arange(SIDE)[:, None] + y, np.arange(SIDE)[None] + x)
        a = angle(np.arange(SIDE)[:, None] + y, np.arange(SIDE)[None] + x)
        inside = (a > EXTRA[0]) & (a < EXTRA[1])
        p = np.where(near_sheet(w) | (inside & (np.abs(w - 5.5) < 0.12)), 0.95, 0.05)
        h = np.where(inside, np.where(w > 6, w + 1, np.where(w > 5, 2 * w - 5, w)), w)
        rng = np.random.default_rng(abs(hash((int(z), int(y), int(x)))) % 2**32)
        h = rng.choice([-1, 1]) * h + rng.uniform(-9, 9)
        return (torch.from_numpy(np.broadcast_to(v, (SIDE,) * 3).astype(np.float32).copy()) for v in (p, h))


class InventedSweep(Sweep):
    def _cube(self, net, corner, boxes):
        net.corner = corner
        super()._cube(net, corner, boxes)


def world_rays(n=60, heights=(10, 90)):
    rng = np.random.default_rng(1)
    a, z = np.arange(n) / n, rng.uniform(*heights, n)
    u = np.stack([rng.uniform(-0.1, 0.1, n), np.sin(2 * np.pi * a), np.cos(2 * np.pi * a)], 1)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return dict(ray_origin_zyx=np.stack([z, 45 * u[:, 1], 45 * u[:, 2]], 1).astype(np.float32), ray_step_zyx=u.astype(np.float32),
                seed_winding=np.full(n, 3, np.int16), official_ray=np.where(a < 0.8, np.arange(n) * 7, -1))


def sweep(folder, **k):
    return InventedSweep(world_rays(), World, [Net()], folder, side=SIDE, stride=STRIDE, samples=SAMPLES, beside=6.0, cover=1.0, say=lambda *_: None, **k)


@pytest.fixture(scope="module")
def counted(tmp_path_factory):
    d = tmp_path_factory.mktemp("recount")
    assert sweep(d / "whole", keep=True).run()
    return d, collect.collect([d / "whole"], d / "whole", gap=1e6, say=lambda *_: None)


def sheets_of(d):
    """True winding numbers at the crossings, and the piece of every crossing."""
    x = R.points(d)
    return turn(x[:, 1], x[:, 2]), np.repeat(np.arange(len(d["official_ray"])), np.diff(d["crossing_offsets"]))


def test_sure_pieces_are_right_and_cut_at_the_faults(counted):
    d = R.read(counted[0] / "whole" / "rays_sure.npz")
    assert R.faults(d, 4) == []
    w, i = sheets_of(d)
    assert np.abs(w - np.round(w)).max() < 0.2
    off = d["crossing_offsets"]
    for k in range(len(off) - 1):
        v, true = d["crossing_level"][off[k]:off[k + 1]], np.round(w[off[k]:off[k + 1]])
        assert (np.diff(v) == np.diff(true)).all()                                              # every step is one real sheet
        mid = d["ray_origin_zyx"][k] + 60 * d["ray_step_zyx"][k]
        a = angle(mid[1], mid[2])
        if EXTRA[0] + 0.02 < a < EXTRA[1] - 0.02:
            assert not (true[0] <= 5 and true[-1] >= 6)                                         # cut where v3 has a sheet of its own
        if MISSING[0] + 0.02 < a < MISSING[1] - 0.02:
            assert not (true[0] < 5 < true[-1])
    assert len(np.unique(d["official_ray"][d["official_ray"] >= 0])) == 48                      # every published ray has a sure piece


def test_plain_counts_are_v3s_own(counted):
    d = R.read(counted[0] / "whole" / "rays_v3_plain.npz")
    assert R.faults(d, 4) == [] and (d["official_ray"] >= 0).all() and len(d["official_ray"]) == 48
    w, _ = sheets_of(d)
    off = d["crossing_offsets"]
    for k in range(len(off) - 1):
        mid = d["ray_origin_zyx"][k] + 60 * d["ray_step_zyx"][k]
        a = angle(mid[1], mid[2])
        more = int(EXTRA[0] + 0.02 < a < EXTRA[1] - 0.02)
        if more or not EXTRA[0] - 0.02 < a < EXTRA[1] + 0.02:
            t = np.round(w[off[k + 1] - 1]) - np.round(w[off[k]])
            assert d["crossing_level"][off[k + 1] - 1] - d["crossing_level"][off[k]] == t + more


def test_the_kept_cubes_are_a_volume_without_gaps(counted):
    import zarr
    from zarr.storage import ZipStore
    files = sorted((counted[0] / "whole").glob("cubes_*.zarr.zip"))
    assert len(files) == 3                                                                      # one for each layer of cubes
    with ZipStore(files[0], mode="r") as store:
        g = zarr.open_group(store, mode="r")
        p, q = g["sheet"], g["position"]
        half, n = p.attrs["offset"], 40
        assert half == (SIDE - STRIDE) // 2 and q.attrs["offset"] == half + 2
        y, x = np.arange(100, 100 + 3 * n) + half, np.arange(3 * n) + half                      # over the border of blocks
        got = np.asarray(p[n, 100:100 + 3 * n, :3 * n])
        w, a = turn(y[:, None], x[None]), angle(y[:, None], x[None])
        r, clean = np.hypot(y[:, None], x[None]), ~((a > EXTRA[0] - 0.01) & (a < EXTRA[1] + 0.01))
        sure = clean & (r > 70) & (r < 130)
        assert (got[sure] == near_sheet(w)[sure]).all()
        assert np.ptp(np.asarray(q[:12, :12, :12])) > 1
    n = 0
    for corner, sheet, place in blocks([counted[0] / "whole", counted[0] / "whole"]):            # two runs that share a layer: every block once
        y, x = np.arange(STRIDE)[:, None] + corner[1], np.arange(STRIDE)[None] + corner[2]
        w, a, r = turn(y, x), angle(y, x), np.hypot(y, x)
        clean = ~((a > EXTRA[0] - 0.01) & (a < EXTRA[1] + 0.01)) & (r > 70)
        assert (sheet[5][clean] == near_sheet(w)[clean]).all()
        w, clean = w[2::4, 2::4], clean[2::4, 2::4]
        assert not clean.any() or min(np.ptp((place[3] - s * w)[clean]) for s in (1, -1)) < 0.05    # sign and offset are the block's own
        n += 1
    assert n == sum(len([k for k in zipfile.ZipFile(f).namelist() if k.startswith("sheet/") and "/." not in k]) for f in files)


def test_a_stopped_run_goes_on_to_the_same_result(counted, tmp_path):
    first = sweep(tmp_path / "a", layers=1)
    assert not first.run() and first.next == 1
    second = sweep(tmp_path / "b", go_on=tmp_path / "a")
    assert second.run() and first.networks[0].calls + second.networks[0].calls == len(first._flat)
    collect.collect([tmp_path / "a", tmp_path / "b"], tmp_path, gap=1e6, say=lambda *_: None)
    for name in ("rays_sure.npz", "rays_v3_plain.npz"):
        a, b = R.read(counted[0] / "whole" / name), R.read(tmp_path / name)
        order = lambda d: np.lexsort((d["crossing_t"][d["crossing_offsets"][:-1]], d["ray_origin_zyx"][:, 0]))
        a, b = collect.select(a, order(a)), collect.select(b, order(b))
        assert all(np.array_equal(a[k], b[k]) for k in R.KEYS)
    other = world_rays(61)
    with pytest.raises(ValueError, match="other rays"):
        InventedSweep(other, World, [Net()], tmp_path / "c", side=SIDE, stride=STRIDE, samples=SAMPLES, go_on=tmp_path / "a")


def test_new_rays_stay_only_where_no_published_one_is_sure(counted):
    d = counted[0] / "whole"
    near, far = (collect.collect([d], d / f"gap{g:.0f}", gap=g, say=lambda *_: None) for g in (1e6, 1.0))
    assert near["pieces of new rays"] == 0 and far["pieces of new rays"] == 12
    low = collect.collect([d], d / "low", gap=1.0, heights=(0, 40), say=lambda *_: None)
    assert 0 < low["pieces of published rays"] < far["pieces of published rays"]


def test_a_network_that_always_fails_stops_the_run(tmp_path):
    s = sweep(tmp_path)
    s.networks = [lambda cube: 1 / 0]
    s.networks[0].__dict__.update(device="cpu", corner=None)
    with pytest.raises(RuntimeError, match="cubes failed"):
        s.run()


def test_every_cube_has_a_line(counted):
    t = np.genfromtxt(counted[0] / "whole" / "cubes.csv", delimiter=",", names=True)
    assert len(np.unique(t[["z", "y", "x"]])) == len(t) > 50
    assert (t["falls"] <= 0.05 * t["rises"] + 0.5).all() and t["rises"].sum() > 100            # the invented network never contradicts itself


def test_a_layer_that_was_read_twice_counts_once(tmp_path):
    for folder, plan_, names in (("a", "p", ["+00010", "+00020", "+00030.part"]), ("b", "p", ["+00020", "+00030"]), ("c", "q", ["+00020"])):
        (tmp_path / folder).mkdir()
        for n in names:
            np.savez(tmp_path / folder / f"rays_{n}.npz", plan=plan_)
    got = {k: p.parent.name for k, p in collect.stores([tmp_path / f for f in "abc"]).items()}
    assert got == {(10, "p"): "a", (20, "p"): "b", (30, "p"): "b", (20, "q"): "c"}


def test_counting_along_the_way_gives_the_same_files(counted, tmp_path):
    along = collect.Along(tmp_path / "a", hours=9, say=lambda *_: None)                         # nine hours: only the last count, no process of its own
    first = sweep(tmp_path / "a", layers=2, after=along)
    first.run()
    along.last(gap=1e6)
    assert not list((tmp_path / "a").glob("rays_*")) and len(list((tmp_path / "a" / "rays").glob("counted_*"))) == 1     # no ray ends in the first layer
    along = collect.Along(tmp_path / "b", 9, [tmp_path / "a"], say=lambda *_: None)
    assert sweep(tmp_path / "b", go_on=tmp_path / "a", after=along).run()
    s = along.last(gap=1e6)
    assert s == counted[1] and s["layers"] == 2
    for name in ("rays_sure.npz", "rays_v3_plain.npz"):
        a, b = R.read(counted[0] / "whole" / name), R.read(tmp_path / "b" / "rays" / name)
        assert all(np.array_equal(a[k], b[k]) for k in R.KEYS)


def test_a_run_cut_off_between_state_and_note_goes_on(tmp_path):
    first = sweep(tmp_path / "a", layers=1)
    first.run()
    note = (tmp_path / "a" / "progress.json").read_text()
    second = sweep(tmp_path / "a", layers=1, go_on=tmp_path / "a")
    second.run()
    (tmp_path / "a" / "progress.json").write_text(note)                                         # carry.npz is one layer ahead of the note
    assert sweep(tmp_path / "a", go_on=tmp_path / "a").next == 2


def test_a_sheet_cut_off_by_the_end_has_no_place():
    on = np.zeros((1, 40), bool)
    on[0, [0, 1, 10, 11, 12, 20, 21, 30, 31, 38, 39]] = True
    seen = np.ones((1, 40), bool)
    seen[0, 22:26] = False                                                                      # not computed there: the sheet at 20, 21 may go on
    assert count.sheets(on)[1].tolist() == [0.5, 11, 20.5, 30.5, 38.5]
    assert count.sheets(on, seen)[1].tolist() == [11, 30.5]


def test_behind_the_last_sheet_of_the_papyrus_no_other_is_asked_for():
    """Two rays with sheets at 10, 25 and 40. On five of the eight lines beside them the last one lies a voxel nearer; on the second ray three of the lines
    don't show it"""
    on = np.zeros((2, 9, 60), bool)
    for line, nearer in enumerate((1, 1, 0, 1, 0, 0, 1, 1, 0)):
        for sheet in (10, 25, 40 - nearer):
            on[:, line, sheet - 1:sheet + 2] = True
    on[1, [0, 2, 3], 35:] = False
    ray, place, beside, one = m7._sheets(on, True)
    assert place.tolist() == [10, 25, 40] * 2 and beside[[0, 1, 3, 4]].tolist() == [8] * 4 and one[[0, 1, 3, 4]].tolist() == [8, 8, 8, 5]
    assert m7._sheets(on, False)[2][[0, 1, 3, 4]].tolist() == [8, 3, 8, 2]                      # elsewhere: only lines with a sheet there or farther out


def test_from_the_first_sheet_behind_the_papyrus_on_nothing_is_kept():
    """Of the first ray the last two sheets lie behind it. The second one is behind it at its second sheet already, and too little is left"""
    found = dict(ray_origin_zyx=np.zeros((2, 3), np.float32), ray_step_zyx=np.array([[0, 0, 1]] * 2, np.float32), seed_winding=np.array([90, 91]),
                 official_ray=np.array([4, 5]), ray_confidence=np.ones(2), crossing_offsets=np.array([0, 5, 9]),
                 crossing_t=np.array([10, 25, 40, 55, 70, 11, 26, 41, 56], np.float32), crossing_level=np.array([0, 1, 2, 3, 4, 0, 1, 2, 3]))
    kept, gone = m7.without_the_rest(found, lambda points, place: np.isin(points[:, 2], (26, 55, 70)))
    assert gone == 5 and kept["official_ray"].tolist() == [4] and kept["crossing_offsets"].tolist() == [0, 3]
    assert kept["crossing_t"].tolist() == [10, 25, 40] and kept["crossing_level"].tolist() == [0, 1, 2]


def test_comparison_with_published_counts(counted):
    new = R.read(counted[0] / "whole" / "rays_sure.npz")
    d = world_rays()
    old = collect.select(new, new["official_ray"] >= 0)
    ids = np.unique(old["official_ray"])
    n = 9                                                                                       # published: evenly spaced, one count too many over eight sheets
    old = dict(ray_origin_zyx=d["ray_origin_zyx"][ids // 7], ray_step_zyx=d["ray_step_zyx"][ids // 7], official_ray=ids, seed_winding=np.full(len(ids), 70, np.int16),
               ray_confidence=np.ones(len(ids), np.float32), crossing_offsets=np.arange(len(ids) + 1) * (n + 1), crossing_level=np.tile(np.arange(n + 1), len(ids)).astype(np.int16),
               crossing_t=np.tile(1 + np.arange(n + 1) * GAP * 8 / 9, len(ids)).astype(np.float32))
    t = collect.compare(new, old, bands=((60, 100),))["60-99"]
    assert t["1"][0] > 100 and t["3-7"][1] == 0 and t["3-7"][2] > 0.3 * t["3-7"][0]
    assert "60-99" in collect.table({"rays": 3, "published against new": {"sure": {"60-99": t}}})


def test_neighbours_that_contradict_each_other_are_found():
    n = 40                                                                                      # rays side by side, 5 voxels apart, through flat sheets
    o = np.stack([np.zeros(n), np.arange(n) * 5.0, np.zeros(n)], 1).astype(np.float32)
    t, v = np.tile(np.arange(1, 11) * GAP, (n, 1)), np.tile(np.arange(10), (n, 1))
    d = dict(ray_origin_zyx=o, ray_step_zyx=np.tile(np.float32([0, 0, 1]), (n, 1)), crossing_offsets=np.arange(n + 1) * 10, crossing_t=t.reshape(-1).astype(np.float32),
             seed_winding=np.full(n, 70), ray_confidence=np.ones(n), official_ray=np.arange(n))
    good = agree.contradictions({**d, "crossing_level": v.reshape(-1)})["64-75"]
    assert good["8-99"][0] == 2 * (39 + 38 + 37) and all(e[1] == 0 for e in good.values())
    v[20, 5:] += 1                                                                              # one ray counts a sheet too many
    bad = agree.contradictions({**d, "crossing_level": v.reshape(-1)})["64-75"]
    assert bad["8-99"][1] == 2 * 6
    assert "64-75" in agree.table(agree.contradictions({**d, "crossing_level": v.reshape(-1)}))


def test_faults_of_a_ray_file_are_named(tmp_path):
    d = dict(ray_origin_zyx=np.zeros((2, 3)), ray_step_zyx=np.array([[0, 0, 1.0], [0, 1.0, 0]]), crossing_offsets=np.array([0, 4, 8]), crossing_t=np.tile(np.arange(4.0), 2),
             crossing_level=np.tile(np.arange(4), 2), seed_winding=np.zeros(2), ray_confidence=np.ones(2), official_ray=np.array([3, -1]))
    broken = {"crossing_t": (np.r_[0, 2, 1, 3, 0:4], "places"), "crossing_level": (np.r_[0, 1, 1, 2, 0:4], "numbers"),
              "ray_step_zyx": (np.ones((2, 3)), "one voxel"), "crossing_offsets": (np.array([0, 3, 8]), "fewer")}
    assert R.faults(d, 4) == []
    R.write(tmp_path / "r.npz", d)
    assert R.read(tmp_path / "r.npz")["crossing_level"].dtype == np.int16
    for key, (value, word) in broken.items():
        bad = R.faults({**d, key: value}, 4)
        assert any(word in b for b in bad), (key, bad)
        with pytest.raises(ValueError):
            R.write(tmp_path / "x.npz", {**d, key: value})


def test_plain_splits_a_ray_where_nothing_was_computed():
    t = np.arange(200)
    p, rise, have = np.where(np.abs(t / 10 - np.round(t / 10)) < 0.15, 0.9, 0.1), np.full(199, 0.1), np.ones(199, bool)
    have[95:105] = False
    (a, na), (b, nb) = count.plain(p, rise, have)
    assert np.allclose(a, np.arange(10) * 10.0, atol=0.2) and np.allclose(b, np.arange(11, 20) * 10.0, atol=0.2)
    assert (np.diff(na) == 1).all() and (np.diff(nb) == 1).all()


def test_new_rays_stand_across_the_sheet():
    for columns, step in ((200, 10.0), (40, 50.0)):                                             # a fine and a coarse grid give the same spacing
        a, z = np.meshgrid(np.linspace(0, 2 * np.pi, columns), np.arange(0, 800, step))
        s = Surface({80: np.stack([z, 500 + 300 * np.sin(a), 500 + 300 * np.cos(a)]).astype(np.float32)})
        d = on_surface(s, [80], spacing=32, heights=(210, 590))
        p = d["ray_origin_zyx"] + 192 * d["ray_step_zyx"]
        r = p[:, 1:] - 500
        assert 0.7 < len(p) / (2 * np.pi * 300 * 380 / 32**2) < 1.1
        assert np.allclose(np.linalg.norm(r, axis=1), 300, atol=1.5)
        assert (np.sum(r / 300 * d["ray_step_zyx"][:, 1:], 1) > 0.99).all()


def test_plan_holds_the_places_it_promises():
    d = world_rays(40)
    n = [sum(len(c) for _, c in plan(d["ray_origin_zyx"], d["ray_step_zyx"], side=SIDE, stride=STRIDE, samples=SAMPLES, cover=c)) for c in (0.5, 0.9, 1.0)]
    assert n[0] < n[1] < n[2]
    f = bundle_offsets(d["ray_step_zyx"], 6.0)
    assert np.allclose((f * d["ray_step_zyx"][:, None]).sum(-1), 0, atol=1e-5) and np.allclose(np.sort(np.linalg.norm(f, axis=-1), 1)[:, :5], [0, 6, 6, 6, 6], atol=1e-4)
