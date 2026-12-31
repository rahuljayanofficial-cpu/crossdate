import csv
import json

import numpy as np
import pytest
import tifffile

from crossdate.export import Layout, carry, fit_windings, merge, mesh_windings, touching
from crossdate.export.__main__ import export, main, numbers
from crossdate.export.turns import ON, Turns, paper_end, without_islands
from crossdate.judge.axis import Axis
from crossdate.judge.locate import Unrolling
from crossdate.surface import Surface

DR, STEP, CENTRE = 18.0, 20.0, 400.0


class Spiral:
    """An invented fit: turn a of winding w at radius (w + a) * DR around an axis that leans a little; `moved` voxels farther
    out from winding `first` on."""
    dr, z_range, turns = DR, (200, 440), 20

    def __init__(self, moved=0.0, first=0):
        self.moved, self.first = moved, first

    def on(self, winding, turn, height):
        w, a, z = np.broadcast_arrays(np.asarray(winding, float), turn, height)
        r = (w + a) * DR
        return np.stack([z, r * np.sin(2 * np.pi * a), r * np.cos(2 * np.pi * a)], -1).reshape(-1, 3)

    def number(self, q):
        a = np.arctan2(q[:, 1], q[:, 2]) / (2 * np.pi) % 1
        return np.hypot(q[:, 1], q[:, 2]) / DR - a, a

    def to_scan(self, q):
        r = np.hypot(q[:, 1], q[:, 2])
        k = 1 + self.moved * (self.number(q)[0] > self.first - 0.5) / r
        return np.stack([q[:, 0], CENTRE + 0.05 * q[:, 0] + q[:, 1] * k, CENTRE + q[:, 2] * k], -1)

    def to_spiral(self, p):
        assert not self.moved
        return np.stack([p[:, 0], p[:, 1] - CENTRE - 0.05 * p[:, 0], p[:, 2] - CENTRE], -1)

    def surface(self, winding, turn, height):
        return self.to_scan(self.on(winding, turn, height))


AXIS = [[0, CENTRE, CENTRE], [1000, CENTRE + 50, CENTRE]]


def grids(windings=(10, 11, 12), moved=0.0):
    out = dict(fit_windings(Spiral(moved), windings, step=STEP))
    for g in out.values():
        g[:, 9, 3] = np.nan                                                     # a hole
    return out


def test_fit_is_sampled_like_villas_own_meshes():
    g = grids([12])[12]
    assert g.shape == (3, (240 + 320) // 20, len(np.arange(0, 2 * np.pi, STEP / 12.5 / DR)))
    z = g[0][np.isfinite(g[0])]
    assert z.min() == 200 and z.max() == 420                                    # nothing outside the fitted heights


@pytest.mark.parametrize("rows, columns", [(1, 1), (-1, 1), (1, -1), (-1, -1)])
def test_every_input_order_gives_the_published_layout(tmp_path, rows, columns):
    Surface({w: g[:, ::rows, ::columns] for w, g in grids().items()}).save_npz(tmp_path / "u.npz")
    export(tmp_path / "u.npz", tmp_path / "out", log=lambda *_: None)
    d = tmp_path / "out" / "w011"
    assert sorted(p.name for p in d.iterdir()) == ["meta.json", "x.tif", "y.tif", "z.tif"]
    x, y, z = (tifffile.imread(d / f"{a}.tif") for a in "xyz")
    assert x.dtype == y.dtype == z.dtype == np.float32
    missing = x == -1
    assert missing.any() and (y[missing] == -1).all() and (z[missing] == -1).all()
    fall = np.diff(np.where(missing, np.nan, z), axis=0)
    assert np.nanmax(fall) < 0                                                  # the top of the scroll comes first
    r = np.hypot(np.where(missing, np.nan, y) - CENTRE - 0.05 * z, np.where(missing, np.nan, x) - CENTRE)
    seen = np.flatnonzero(np.isfinite(r).any(0))
    assert np.nanmedian(r[:, seen[0]]) > np.nanmedian(r[:, seen[-1]])           # and the outer end of the winding
    m = json.loads((d / "meta.json").read_text("utf-8"))
    assert m["scale"] == [0.05, 0.05] and m["format"] == "tifxyz" and m["type"] == "seg" and len(m["uuid"]) == 36
    assert m["grid_orientation"] == {"z_direction_is_top_to_bottom": False} and m["crossdate"]["winding"] == 11
    np.testing.assert_allclose(m["bbox"], [[v[~missing].min() for v in (x, y, z)], [v[~missing].max() for v in (x, y, z)]])


@pytest.mark.parametrize("before", [1, -1])
def test_a_dented_scrap_runs_the_right_way(tmp_path, before):
    # Pressed in towards the axis, a scrap turns the other way round its own middle than round the scroll's axis.
    z, t = np.meshgrid(np.arange(420.0, 200.0, -STEP), np.linspace(1, -1, 40), indexing="ij")
    grid = np.stack([z, CENTRE + 0.05 * z + 400 * t, CENTRE + 1000 - 60 * (1 - t**2)]).astype(np.float32)      # the angle falls along the columns
    Surface({12: grid[:, :, ::before]}).save_npz(tmp_path / "u.npz")
    export(tmp_path / "u.npz", tmp_path / "out", axis=[(0, CENTRE, CENTRE), (1000, CENTRE + 50, CENTRE)], log=lambda *_: None)
    np.testing.assert_array_equal(Surface.load(tmp_path / "out").grid(12), grid)


def test_points_and_areas_come_back(tmp_path):
    s = Surface(grids())
    s.save_npz(tmp_path / "u.npz")
    export(tmp_path / "u.npz", tmp_path / "out", log=lambda *_: None)
    t = Surface.load(tmp_path / "out")
    assert t.windings() == [10, 11, 12]
    for w in t.windings():
        back = t.grid(w)[:, ::-1, ::-1][:, :, : s.grid(w).shape[2]] if t.grid(w).shape[2] == s.grid(w).shape[2] else None
        a, b = (np.sort(v[np.isfinite(v)]) for v in (s.grid(w), t.grid(w)))
        np.testing.assert_array_equal(a, b)
        if back is not None:
            np.testing.assert_array_equal(np.nan_to_num(back), np.nan_to_num(s.grid(w)))
        assert t.area_cm2(w) == pytest.approx(s.area_cm2(w), rel=1e-6)


def one_mesh(folder, windings, slant=3):
    """All windings side by side, outermost first, the seam askew through the grid, boxes that overlap (as in the published mesh)"""
    fit, rows = Spiral(), np.arange(420.0, 200.0, -STEP)
    turns = np.arange((max(windings) + 1) * 2 * np.pi, min(windings) * 2 * np.pi, -0.09) / (2 * np.pi)
    t = turns[None, :] - 0.09 / (2 * np.pi) * slant * np.linspace(-1, 1, len(rows))[:, None]
    p = fit.surface(np.floor(t), t % 1, rows[:, None]).reshape(*t.shape, 3).astype(np.float32)
    w = np.floor(t)
    p[(w < min(windings)) | (w > max(windings))] = -1
    w[(p == -1).all(-1)] = -1
    folder.mkdir()
    for k, a in enumerate("zyx"):
        tifffile.imwrite(folder / f"{a}.tif", p[..., k])
    box = []
    for v in windings:
        r, c = np.nonzero(w == v)
        box.append(dict(winding=v, row_begin=int(r.min()), row_end=int(r.max()) + 1, column_begin=int(c.min()), column_end=int(c.max()) + 1))
    (folder / "meta.json").write_text(json.dumps({"scale": [0.05, 0.05], "format": "tifxyz", "winding_bounds": box}))
    return p, w


def test_one_mesh_is_cut_at_the_seam(tmp_path):
    windings = [10, 11, 12, 13]
    p, w = one_mesh(tmp_path / "mesh", windings)
    cut = dict(mesh_windings(tmp_path / "mesh", axis=AXIS))
    for v in windings:
        got = np.moveaxis(cut[v], 0, -1)
        got = got[np.isfinite(got).all(-1)]
        want = p[w == v]
        np.testing.assert_array_equal(got[np.lexsort(got.T)], want[np.lexsort(want.T)])
    plain = dict(mesh_windings(tmp_path / "mesh"))                              # no axis: still every point exactly once
    assert sum(np.isfinite(g).all(0).sum() for g in plain.values()) == (w >= 0).sum()


def test_a_mesh_is_carried_over_to_a_corrected_fit(tmp_path):
    windings = [10, 11, 12, 13]
    one_mesh(tmp_path / "mesh", windings)
    old, new = Spiral(), Spiral(moved=DR, first=12)                             # from winding 12 on one sheet farther out
    cut = dict(mesh_windings(tmp_path / "mesh", fit=old))
    for w, g in cut.items():
        g += np.random.default_rng(w).normal(0, 0.05, g.shape).astype(np.float32)      # a mesh lies a little beside its fit
        got = carry(g, w, old, new)
        if w < 12:
            np.testing.assert_array_equal(got, g)                               # not moved: the same bit for bit
            continue
        there = np.isfinite(g).all(0)
        q = old.to_spiral(g[:, there].T.astype(float))
        number, turn = old.number(q)
        want = old.surface(np.round(number) + 1, turn, q[:, 0])                 # moved: where the old fit had its neighbour
        np.testing.assert_allclose(got[:, there].T, want, atol=0.02)
        half, kept = merge(carry(g, w, old, new, heights=(300, 440)), g)        # only the upper part is corrected
        assert (half[0, kept] < 300).all() and (half[0, np.isfinite(half[0]) & ~kept] >= 300).all()
        np.testing.assert_array_equal(half[:, kept], g[:, kept])
        assert np.nanmax(np.abs(np.diff(np.hypot(half[1] - CENTRE - 0.05 * half[0], half[2] - CENTRE), axis=0))) < DR / 2      # torn, not joined


def test_a_moved_mesh_is_cut_at_the_seams_of_its_base(tmp_path):
    windings = [10, 11, 12, 13]
    p, w = one_mesh(tmp_path / "base", windings)
    one_mesh(tmp_path / "new", windings)
    moved = p.copy()
    c = np.where(w == 11)
    moved[c] += np.array([0.0, 0.0, 7.0], np.float32)                           # a sideways shift turns points over the seam
    for k, a in enumerate("zyx"):
        tifffile.imwrite(tmp_path / "new" / f"{a}.tif", moved[..., k])
    rows = export(tmp_path / "new", tmp_path / "out", base=tmp_path / "base", axis=AXIS, one_mesh=tmp_path / "whole", log=lambda *_: None)
    whole = np.stack([tifffile.imread(tmp_path / "whole" / f"{a}.tif") for a in "zyx"], -1)
    np.testing.assert_array_equal(whole, moved)                                 # as one mesh again: the published grid, the new points
    before, after = (json.loads((d / "meta.json").read_text("utf-8")) for d in (tmp_path / "base", tmp_path / "whole"))
    assert after["winding_bounds"] == before["winding_bounds"] and len(after["uuid"]) == 36
    r = {x["winding"]: x for x in rows}
    assert [r[v]["points"] for v in windings] == [int((w == v).sum()) for v in windings]      # no point twice, none lost
    assert [r[v]["share_new"] for v in windings] == [0, 1, 0, 0]


def test_open_places_keep_the_points_of_the_base(tmp_path):
    base, new = grids(), grids(moved=12.0)
    Surface(base).save_npz(tmp_path / "base.npz")
    Surface(new).save_npz(tmp_path / "new.npz")
    with np.load(tmp_path / "new.npz") as f:
        d = dict(f)
    d["open"] = np.zeros(d["valid"].shape, bool)
    d["open"][1, :, :20] = True
    np.savez(tmp_path / "new.npz", **d)
    rows = export(tmp_path / "new.npz", tmp_path / "out", base=tmp_path / "base.npz", open_windings=[12], log=lambda *_: None)
    r = {x["winding"]: x for x in rows}
    assert r[10]["share_new"] == 1 and r[12]["share_base"] == 1 and 0.5 < r[11]["share_new"] < 1
    assert r[12]["share_on_next_inward"] == 0 and r[12]["base_share_on_next_inward"] == 0
    assert r[10]["largest_shift_um"] == pytest.approx(12 * 9.6, abs=0.2) and r[12]["largest_shift_um"] == 0
    back = Surface.load(tmp_path / "out")
    a, b = (np.sort(v[np.isfinite(v)]) for v in (back.grid(12), base[12]))
    np.testing.assert_array_equal(a, b)
    assert np.nanmax(np.linalg.norm(np.diff(back.grid(11), axis=2), axis=0)) < 1.2 * STEP     # no cell joins the two sheets
    with open(tmp_path / "out" / "windings.csv", encoding="utf-8") as f:
        t = list(csv.DictReader(f))
    assert [x["winding"] for x in t] == ["10", "11", "12"] and float(t[1]["share_new"]) + float(t[1]["share_base"]) == pytest.approx(1)


def table(fit, shift=0.0, first=10, last=13, angles=60, dz=24.0):
    """Turns lying `shift` windings beside their numbers from turn 12 on, seen everywhere"""
    number = np.arange(first, last + 1, dtype=np.float32)[:, None, None]
    place = np.broadcast_to(number + shift * (number >= 12), (last - first + 1, angles, 11)).copy()
    return place, np.full(place.shape, 2), first, 200.0, dz


def test_a_recount_puts_every_turn_on_its_sheet(tmp_path):
    fit = Spiral()
    one_mesh(tmp_path / "mesh", [10, 11, 12, 13])
    cut = dict(mesh_windings(tmp_path / "mesh", fit=fit))
    same, wrong = Turns(fit, *table(fit)), Turns(fit, *table(fit, shift=-1.0))
    for w, g in cut.items():
        got, what = same.carry(g, w)
        np.testing.assert_array_equal(got, g)                                   # the fit's own numbers give the mesh back bit for bit
        np.testing.assert_array_equal(what, np.isfinite(g).all(0) * ON)
        there = np.isfinite(g).all(0) & (w == 13)
        number, turn = fit.number(fit.to_spiral(g[:, there].T.astype(float)))
        want = fit.surface(np.round(number) - 1, turn, g[0, there])             # one turn too few before: now where the neighbour was
        np.testing.assert_allclose(wrong.carry(g, w)[0][:, there].T, want, atol=0.02)
    np.testing.assert_allclose(wrong.at([11, 12, 13], [0.5, 0.5, 0.5], [300, 300, 300]), [11, 11, 12])


def test_what_nobody_saw_becomes_a_hole(tmp_path):
    fit = Spiral()
    one_mesh(tmp_path / "mesh", [10, 11, 12, 13])
    place, seen, first, z0, dz = table(fit)
    seen[2, 20:40] = 0                                                          # turn 12, a third of the way round
    keys = dict(base=tmp_path / "mesh", base_fit=fit, log=lambda *_: None)
    rows = export(Turns(fit, place, seen, first, z0, dz, reach=20), tmp_path / "out", one_mesh=tmp_path / "whole", **keys)
    r = {x["winding"]: x for x in rows}
    for x in rows:
        assert x["uncut_cm2"] == pytest.approx(x["share_seen"] * x["uncut_cm2"] + sum(x[k] for k in ("beyond_cm2", "unseen_cm2", "jump_cm2", "small_cm2")), abs=2e-3)
    assert r[12]["unseen_cm2"] > 0 == r[12]["beyond_cm2"] and r[11]["share_seen"] == 1 and 0.6 < r[12]["share_seen"] < 0.8 and r[12]["area_cm2"] < r[12]["uncut_cm2"]
    g = Surface.load(tmp_path / "out", [12]).grid(12)
    turn = np.arctan2(g[1] - CENTRE - 0.05 * g[0], g[2] - CENTRE) / (2 * np.pi) % 1
    assert not ((turn > 0.37) & (turn < 0.63)).any() and (turn < 0.3).any() and (turn > 0.7).any()
    whole, before = (tifffile.imread(tmp_path / d / "x.tif") for d in ("whole", "mesh"))
    assert ((whole == -1) & (before != -1)).sum() == (before != -1).sum() - sum(x["points"] for x in rows)
    kept = export(Turns(fit, place, seen, first, z0, dz, reach=20), tmp_path / "kept", open_windings=[12], crop=True, **keys)
    assert kept[2]["share_base"] == 1 and kept[2]["share_seen"] == 1            # an open winding keeps the points of the mesh
    m = json.loads((tmp_path / "kept" / "w012" / "meta.json").read_text("utf-8"))["crossdate"]["published_grid"]
    piece, cut = tifffile.imread(tmp_path / "kept" / "w012" / "x.tif"), before[slice(*m["rows"]), slice(*m["columns"])]
    np.testing.assert_array_equal(piece[piece != -1], cut[piece != -1])         # the note says where it lies in the published grid


@pytest.mark.parametrize("layout", [Layout(), Layout(z_top_to_bottom=True, outward="ACW")])
def test_every_point_says_how_sure_its_number_is(tmp_path, layout):
    fit = Spiral()
    one_mesh(tmp_path / "mesh", [10, 11, 12, 13])
    place, seen, first, z0, dz = table(fit)
    seen[2, 20:40] = 0                                                          # a hole in turn 12
    sure = np.full(place.shape, 90, np.uint8)
    sure[:, 30:], sure[:, :, 6:] = 40, 60                                       # one value in each half of the turn, and one for the greater heights
    sure[0, 10, 3] = sure[1] = 0                                                # one node of turn 10 doesn't know it, and turn 11 nowhere does
    keys = dict(base=tmp_path / "mesh", base_fit=fit, crop=True, layout=layout, log=lambda *_: None)
    export(Turns(fit, place, seen, first, z0, dz, reach=20, sure=sure), tmp_path / "out", open_windings=[13], one_mesh=tmp_path / "whole", **keys)
    whole = tifffile.imread(tmp_path / "whole" / "sure.tif")
    many = np.zeros(101, int)
    for w in (10, 11, 12, 13):
        x, y, z, s = (tifffile.imread(tmp_path / "out" / f"w{w:03d}" / f"{k}.tif") for k in ("x", "y", "z", "sure"))
        meta = json.loads((tmp_path / "out" / f"w{w:03d}" / "meta.json").read_text("utf-8"))["crossdate"]
        there, turn = x != -1, np.arctan2(y - CENTRE - 0.05 * z, x - CENTRE) / (2 * np.pi) % 1
        assert s.dtype == np.uint8 and s.shape == x.shape and not s[~there].any() and "53 to 100" in meta["sure.tif"]
        if w == 11:                                                             # the ends lie next to turns 10 and 12, which do know it
            assert not s[(turn > 0.05) & (turn < 0.95)].any()
        if w == 13:                                                             # an open winding has the points of the mesh, and nobody counted them
            assert there.any() and not s.any()
        for value, here in () if w in (11, 13) else ((90, (turn > 0.05) & (turn < 0.45) & (z < 310)), (40, (turn > 0.55) & (turn < 0.95) & (z < 310)), (60, z > 350)):
            assert (there & here).any() and (s[there & here] == value).all()
        many += np.bincount(s.ravel(), minlength=101)
        if layout == Layout():                                                  # the published mesh runs like this
            piece = whole[tuple(slice(*meta["published_grid"][k]) for k in ("rows", "columns"))]
            np.testing.assert_array_equal(piece[s > 0], s[s > 0])
    np.testing.assert_array_equal(np.bincount(whole.ravel(), minlength=101)[1:], many[1:])
    assert "sure.tif" in (tmp_path / "out" / "README.md").read_text("utf-8")
    export(Turns(fit, place, seen, first, z0, dz, reach=20), tmp_path / "plain", **keys)
    assert not list((tmp_path / "plain").rglob("sure.tif")) and "sure.tif" not in (tmp_path / "plain" / "README.md").read_text("utf-8")


def test_scraps_say_where_they_lie_in_their_turn(tmp_path):
    fit = Spiral()
    one_mesh(tmp_path / "mesh", [10, 11, 12, 13])
    place, seen, first, z0, dz = table(fit)
    seen[1, 25:] = seen[2, :35] = seen[3, 25:] = 0                              # turns 11 and 13 only in their first two fifths, turn 12 in its last
    export(Turns(fit, place, seen, first, z0, dz, reach=20), tmp_path / "out", base=tmp_path / "mesh", base_fit=fit, crop=True, log=lambda *_: None)
    parts = {w: m["crossdate"]["part_of_turn"] for w, m in Surface.load(tmp_path / "out").meta.items()}
    assert parts[10][0] < 0.05 and parts[10][1] == 1 and parts[11][0] > 0.5 > parts[12][1] and parts[13][0] > 0.5       # the columns run from the outer end inward
    for _, g, turn in Unrolling(tmp_path / "out", axis=Axis([0.0, 1000.0], [CENTRE, CENTRE + 50.0], [CENTRE] * 2)).halves():
        ok = np.isfinite(turn)                                                  # so the judge gives every scrap the number on its folder
        if ok.any():
            number, part = fit.number(fit.to_spiral(g[ok].astype(float)))
            np.testing.assert_allclose(turn[ok], np.round(number) + part, atol=0.05)


def test_beyond_the_last_sheet_is_a_hole(tmp_path):
    fit = Spiral()
    one_mesh(tmp_path / "mesh", [10, 11, 12, 13])
    (tmp_path / "end.csv").write_text("z_from,angle_from,place\n200,0,13\n200,0.5,11.2\n330,0,9.9\n330,0.5,\n")
    np.savez(tmp_path / "end.npz", z=[250.0, 400.0], angle=[0, 0.25, 0.5, 0.75], radius=[[200, 210, 220, np.nan], [230] * 4], radius_error=[[5] * 4, [0] * 4])
    far, near = paper_end(tmp_path / "end.npz", AXIS), paper_end(tmp_path / "end.npz", AXIS, error=9)
    at = lambda z, turn, r: np.array([[z, CENTRE + 0.05 * z + r * np.sin(2 * np.pi * turn), CENTRE + r * np.cos(2 * np.pi * turn)]])
    for z, turn, limit in ((210, 0.01, 205), (320, 0.24, 215), (240, 0.99, 205), (240, 0.6, 225), (330, 0.5, 230)):        # nearest height and angle
        assert not far(at(z, turn, limit - 0.5), None)[0] and far(at(z, turn, limit + 0.5), None)[0]
    for z, turn, limit in ((210, 0.01, 209), (330, 0.5, 239)):                  # so many voxels everywhere, whatever the file says
        assert not near(at(z, turn, limit - 0.5), None)[0] and near(at(z, turn, limit + 0.5), None)[0]
    assert not far(at(240, 0.75, 9999), None)[0] and not near(at(240, 0.75, 9999), None)[0]                     # nothing measured: no end
    with pytest.raises(ValueError, match="names places of the fit"):
        paper_end(tmp_path / "end.csv", AXIS, error=9)
    t = Turns(fit, *table(fit), end=paper_end(tmp_path / "end.csv", AXIS))
    for w, g in mesh_windings(tmp_path / "mesh", fit=fit):
        there = np.isfinite(g).all(0)
        known = t.carry(g, w)[1][there] == ON
        turn = fit.number(fit.to_spiral(g[:, there].T.astype(float)))[1]
        middle = np.abs(turn % 0.5 - 0.25) < 0.23
        low, first = g[0, there] < 330, turn < 0.5
        np.testing.assert_array_equal(known[middle], np.where(low, first | (w <= 11), ~first | (w <= 10))[middle])


def test_a_turn_that_jumps_to_another_sheet_is_cut_there(tmp_path):
    fit = Spiral()
    one_mesh(tmp_path / "mesh", [10, 11, 12, 13])
    place, seen, first, z0, dz = table(fit)
    place[2, 30:] -= 1                                                          # turn 12: half way round on the next sheet inward
    place[3] -= 1
    t = Turns(fit, place, seen, first, z0, dz)
    grid, what = t.carry(dict(mesh_windings(tmp_path / "mesh", fit=fit))[12], 12)
    known = what == ON
    grid[:, ~known] = np.nan
    q = fit.to_spiral(np.nan_to_num(grid.reshape(3, -1).T, nan=1.0).astype(float))
    off = (fit.number(q)[0] - 12).reshape(known.shape)[known]
    assert ((np.abs(off) < 0.02) | (np.abs(off + 1) < 0.02)).all() and (off < -0.5).any() and (off > -0.5).any()   # on one sheet or the other, never between


def test_one_wrong_crossing_tears_nothing():
    place, seen, first, z0, dz = table(Spiral())
    place += np.linspace(0, 0.5, 60)[None, :, None]                             # a turn that drifts
    right = place.copy()
    place[1, 20, 5] += 1
    place[2, 40, 3] -= 2
    t = Turns(Spiral(), place, seen, first, z0, dz)
    np.testing.assert_allclose((t.shift + np.arange(10, 14)[:, None, None])[1:3, 3:-3], right[1:3, 3:-3], atol=0.02)
    assert not t.torn[1:3, 3:-3].any()


class Pulled(Spiral):
    """The fit with a peak in its map, as it has them at people's marks: 8 voxels around one place it lies up to 12 voxels farther out"""

    def __init__(self, turn, height):
        super().__init__()
        self.place = turn, height

    def _peak(self, q):
        beside = (self.number(q)[1] - self.place[0] + 0.5) % 1 - 0.5
        return 12 * np.clip(1 - np.hypot(beside * 2 * np.pi * 12.5 * DR, q[:, 0] - self.place[1]) / 8, 0, 1)

    def _pull(self, q, way):
        k = 1 + way * self._peak(q) / np.hypot(q[:, 1], q[:, 2])
        return np.stack([q[:, 0], q[:, 1] * k, q[:, 2] * k], -1)

    def to_scan(self, q):
        return super().to_scan(self._pull(q, 1))

    def to_spiral(self, p):
        return self._pull(super().to_spiral(p), -1)


def test_a_peak_of_the_map_makes_no_spike(tmp_path):
    fit = Spiral()
    one_mesh(tmp_path / "mesh", [10, 11, 12, 13])
    g = dict(mesh_windings(tmp_path / "mesh", fit=fit))[12]
    r, c = 5, 30
    q = fit.to_spiral(g[:, r, c][None].astype(float))
    pulled = Pulled(fit.number(q)[1][0], q[0, 0])
    assert np.linalg.norm(pulled.surface(12.4, *pulled.place) - fit.surface(12.4, *pulled.place)) == pytest.approx(12)
    want, got = (Turns(f, *table(f, shift=0.4)) for f in (fit, pulled))
    flat, what = want.carry(g, 12)
    grid, state = got.carry(g, 12)
    off = np.linalg.norm(grid - flat, axis=0)
    np.testing.assert_array_equal(state, what)
    assert (want.peaks, got.peaks) == (0, 1) and off[r, c] < 1.5                # on the turn, a little inside its bend
    off[r, c] = 0
    assert np.nanmax(off) < 0.01                                                # and no other point has moved


def test_a_dent_of_the_table_stays():
    fit = Spiral()
    place, seen, first, z0, dz = table(fit)
    place[2, 28:32, 4:6] += 0.45                                                # a sheet that bends outward, seen at eight nodes
    t = Turns(fit, place, seen, first, z0, dz)
    grid, _ = t.carry(grids([12])[12], 12)
    there = np.isfinite(grid).all(0)
    number = fit.number(fit.to_spiral(grid[:, there].T.astype(float)))[0]
    assert t.peaks == 0 and (number - np.round(number - 0.4)).max() > 0.4


def test_numbers_beyond_the_base_take_the_grid_of_its_last_winding(tmp_path):
    fit = Spiral()
    one_mesh(tmp_path / "mesh", [10, 11, 12, 13])
    keys = dict(base=tmp_path / "mesh", base_fit=fit, log=lambda *_: None)
    t = Turns(fit, *table(fit, shift=-1.0, last=14))                            # one turn more than the fit counted: 14 lies where 13 was
    assert [r["winding"] for r in export(t, tmp_path / "out", **keys)] == [10, 11, 12, 13, 14]
    rows = export(t, tmp_path / "last", [14], **keys)
    want, got = dict(mesh_windings(tmp_path / "mesh", fit=fit))[13], Surface.load(tmp_path / "last", [14]).grid(14)
    np.testing.assert_array_equal(got, want)
    assert rows[0]["share_new"] == 1 and "uncut_cm2" not in rows[0]
    with pytest.raises(ValueError, match="only w010 to w014"):
        export(t, tmp_path / "more", [14, 15], **keys)


def test_heights_cut_every_kind_of_source(tmp_path):
    one_mesh(tmp_path / "mesh", [10, 11, 12, 13])
    keys = dict(axis=AXIS, log=lambda *_: None)
    all_, few = (export(tmp_path / "mesh", tmp_path / n, heights=h, **keys) for n, h in (("all", None), ("few", (260, 380))))
    again = export(tmp_path / "all", tmp_path / "again", heights=(260, 380), **keys)              # a folder of windings
    for a, b, c in zip(all_, few, again, strict=True):
        z, whole = (Surface.load(tmp_path / n, [a["winding"]]).grid(a["winding"])[0] for n in ("few", "all"))
        assert z[np.isfinite(z)].min() >= 260 and z[np.isfinite(z)].max() < 380
        assert np.isfinite(z).sum() == ((whole >= 260) & (whole < 380)).sum() == c["points"] and b["area_cm2"] == c["area_cm2"] < a["area_cm2"]


def test_a_new_number_lies_on_a_sheet_that_moved_a_little(tmp_path):
    old = Spiral()
    one_mesh(tmp_path / "mesh", [10, 11, 12, 13])
    grid = dict(mesh_windings(tmp_path / "mesh", fit=old))[13]
    there = np.isfinite(grid).all(0)
    spiral = old.to_spiral(grid[:, there].T.astype(float))
    number, turn = old.number(spiral)
    for d in (0, 0.5, 1, 2, 4, 6):                                              # winding 14 of the new fit: d voxels outside the old 13
        new = Spiral(d - DR, 14)
        want = new.surface(np.round(number) + 1, turn, spiral[:, 0])
        np.testing.assert_allclose(carry(grid, 14, old, new, own=13)[:, there].T, want, atol=0.3)


def test_the_one_mesh_never_joins_two_sheets(tmp_path):
    fit = Spiral()
    one_mesh(tmp_path / "mesh", [10, 11, 12, 13])
    place, seen, first, z0, dz = table(fit)
    keys = dict(base=tmp_path / "mesh", base_fit=fit, log=lambda *_: None)
    for name, windings, heights in (("heights", None, (260, 380)), ("windings", [11, 12], None)):
        export(Turns(fit, place - 1, seen, first, z0, dz), tmp_path / f"{name} out", windings, heights=heights, one_mesh=tmp_path / name, **keys)
        g = np.stack([tifffile.imread(tmp_path / name / f"{a}.tif") for a in "zyx"]).astype(float)
        g[:, (g == -1).all(0)] = np.nan
        for axis in (1, 2):
            assert np.nanmax(np.linalg.norm(np.diff(g, axis=axis), axis=0)) < 1.4 * STEP      # next sheet: more than DR away and a step along


def test_a_checkpoint_is_read_as_plain_numbers(tmp_path):
    torch = pytest.importorskip("torch")
    from crossdate.export.sources import _checkpoint
    torch.save({"a": torch.arange(6.0), "b": np.arange(4, dtype=np.int64), "c": np.float64(2.5), "z_begin": 7, "r": np.random.RandomState(0).get_state()}, tmp_path / "x.ckpt")
    got = _checkpoint(tmp_path / "x.ckpt")
    assert got["a"].sum() == 15 and got["b"].tolist() == [0, 1, 2, 3] and got["c"] == 2.5 and got["z_begin"] == 7


def test_islands_are_left_out():
    there = np.zeros((60, 90), bool)
    there[5:40, 10:40] = there[45:55, 60:70] = there[2:6, 86:90] = True
    out = without_islands(there, np.ones_like(there))
    assert out[5:40, 10:40].all() and not out[45:55, 60:70].any() and out[2:6, 86:90].all()      # the last one may go on over the seam
    there[5:40, 10:40] = False
    assert not without_islands(there, np.ones_like(there)).any()                # a scrap alone is no winding


def test_two_windings_on_one_sheet_are_seen():
    g, moved = grids(), grids(moved=DR)                                         # moved by one sheet: w11 lies where w12 was
    assert touching(g[12], g[11]) == 0 and touching(g[12], moved[11]) > 0.9       # the edge rows have no direction to measure in


def test_merge_joins_surfaces_that_touch():
    a, b = grids([10])[10], grids([10], moved=1.0)[10]
    is_open = np.zeros(a.shape[1:], bool)
    is_open[:, :8] = True
    out, old = merge(b, a, is_open)
    assert old[:, :8].sum() == np.isfinite(a[:, :, :8]).all(0).sum() and not old[:, 8:].any()
    np.testing.assert_array_equal(out[:, old], a[:, old])


def test_command_line(tmp_path, capsys):
    Surface(grids()).save_npz(tmp_path / "u.npz")
    main([str(tmp_path / "u.npz"), str(tmp_path / "out"), "--windings", "11-12,40"])
    assert "2 windings" in capsys.readouterr().out
    text = (tmp_path / "out" / "README.md").read_text("utf-8")
    assert "CC BY-NC 4.0" in text and "Angelotti et al." in text and "w011 to w012" in text
    with pytest.raises(FileExistsError):
        main([str(tmp_path / "u.npz"), str(tmp_path / "out")])
    assert numbers("64-66,70") == [64, 65, 66, 70] and Layout().step == 20
