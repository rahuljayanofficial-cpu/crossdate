"""Fibres on the sheets of an invented scroll, whose published fit has missed one sheet in a part of the turn. The judge must find exactly the places
where the published numbers step, and tell them from two fibres that slide over to the next sheet: how many there are follows from how the scroll is
made."""
import json

import numpy as np
import pytest

from artificial_fit import AXIS, arrays
from crossdate.fit.model import SpiralMap
from crossdate.judge import fibres
from crossdate.number.crossings import NONE, Crossings

DR, HEIGHTS, ANGLES = 22.0, (1180, 1620), (0.83, 1.17)                     # voxels between turns; the piece of the scroll that is made, angle 0 is at 1.0
BLOCK, RAMP = (0.95, 1.05), 0.02                                           # here a sheet was missed, and the fit needs so much of a turn to give way
LEVEL, UPRIGHT = 1.0, 4.0                                                  # voxels: distance of the two kinds of fibres from their sheet
FAULTY = {f"faulty {k}.json": k for k in (68, 69, 70, 71, 72)}             # fibres that run through the block, and their sheets


def in_the_fit(sheet, angle):
    """Where the true sheets lie in the published fit: in the block six of them, 62 to 67, share the room of five turns, and those outside of them follow
    one turn farther in"""
    given_way = np.clip(np.minimum(angle - BLOCK[0], BLOCK[1] - angle) / RAMP + 0.5, 0, 1)
    return sheet - given_way * np.clip((sheet - 62) / 5, 0, 1)


def on_sheet(fit, sheet, angle, z, off=0.0):
    """Points `off` voxels outside a true sheet, at angles that run on through 1.0"""
    sheet, angle, z, off = np.broadcast_arrays(*(np.asarray(v, float) for v in (sheet, angle, z, off)))
    return fit.surface(in_the_fit(sheet, angle) + np.floor(angle) + off / DR, angle % 1, z)


def file_of(points, kind, clicks):
    """A fibre as the source keeps it: x, y, z in voxels of 2.4 um, clicks at some of the points, and the line runs on beyond the last one"""
    xyz = points[:, ::-1] * 4 + 1.5
    return json.dumps(dict(type="vc3d_fiber", username="anon", hv_classification=dict(automatic_tag=kind, manual_tag=""), line_points=xyz.tolist(),
                           control_points=[dict(position=xyz[k].tolist()) for k in clicks])).encode()


def traced(fit, sheet, seed, slides=False):
    """A level fibre with a point every 2 voxels, wobbling by a voxel. One that slides leaves its sheet and goes on 5 voxels inside the next one. The last
    tenth is air: there the line runs on beyond the last click"""
    r = np.random.default_rng(seed)
    length = 0.32 * 2 * np.pi * sheet * DR
    angle = np.linspace(0.84, 1.16, int(length / 2))
    off = LEVEL + np.convolve(r.normal(0, 5, len(angle) + 60), np.ones(61) / 61, "valid")[:len(angle)]
    if slides:
        off += np.clip((angle - 0.90) / 0.01, 0, 1) * (DR - 5 - LEVEL)
    end = int(0.9 * len(angle))
    off[end:] += np.linspace(0, 80, len(angle) - end)
    return file_of(on_sheet(fit, sheet, angle, 1400 + 60 * np.sin(20 * angle), off), "H", (0, end // 2, end - 1))


def standing(fit, sheet, angle):
    z = np.arange(HEIGHTS[0] + 10, HEIGHTS[1] - 10, 2.0)
    return file_of(on_sheet(fit, sheet, angle, z, UPRIGHT), "V", (0, len(z) - 1))


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d, r = tmp_path_factory.mktemp("fibres"), np.random.default_rng(5)
    made_of = arrays(turns=82, dr=DR)
    np.savez(d / "fit.npz", **made_of)
    (d / "umbilicus.json").write_text(json.dumps({"control_points": [dict(z=z, y=y, x=x) for z, y, x in AXIS]}))
    fit = SpiralMap(made_of, AXIS)
    # the crossings, with a scatter of half a voxel. The published number is the whole winding next to where one lies in the fit; ours is the true one
    sheet = np.repeat(np.arange(43, 79), 1000)
    angle, z = r.uniform(*ANGLES, len(sheet)), r.uniform(*HEIGHTS, len(sheet))
    c = Crossings(ray=np.arange(len(sheet)) // 4, level=np.arange(len(sheet)) % 4, turn=angle % 1, z=z,
                  winding=in_the_fit(sheet, angle) + np.floor(angle) + r.normal(0, 0.5 / DR, len(sheet)))
    n = np.where(r.uniform(size=len(sheet)) < 0.01, NONE, sheet + np.floor(angle).astype(int))
    (d / "number").mkdir()
    c.save(d / "number/crossings.npz")
    np.savez(d / "number/numbers.npz", n=n, ray=c.ray, level=c.level)
    files = {name: traced(fit, k, k) for name, k in FAULTY.items()}
    files |= {f"quiet {k}.json": traced(fit, k, k) for k in (48, 50, 52, 54, 59, 60)}
    files |= {"slides 51.json": traced(fit, 51, 51, True), "slides 74.json": traced(fit, 74, 74, True)}
    files |= {f"standing {k}.json": standing(fit, k, a) for k, a in ((47, 0.90), (49, 1.02), (53, 0.95), (55, 1.10), (70, 1.00))}
    (d / "source").mkdir()
    for name, text in files.items():
        (d / "source" / name).write_bytes(text)
    return dict(folder=d, fit=fit, crossings=c, numbers=n, files=files)


def run(made, *more):
    d = made["folder"]
    fibres.main([str(d / "number"), "--fit", str(d / "fit.npz"), "--umbilicus", str(d / "umbilicus.json"), "--fibres", str(d / "source"),
                 "--out", str(d / "out.json"), *map(str, more)])
    return json.loads((d / "out.json").read_text())


@pytest.fixture(scope="module")
def result(made):
    return run(made)


def test_steps_of_the_published_numbers_are_found_and_nothing_else(result):
    inside, beyond = result["zones"]
    assert (inside["windings"], beyond["windings"]) == ([57, 64], [64, 136])
    assert inside["published"]["all"]["changes"] == inside["ours"]["all"]["changes"] == 0 and inside["published"]["metres"] > 0.03
    # six fibres run through the block: one number less on the way in, one more on the way out. One of them has slid over to the next sheet before, and
    # that shows in both numberings
    steps = [p for p in beyond["published"]["places"] if p["keeps_its_distance"]]
    assert sorted(p["name"] for p in steps) == sorted([*FAULTY, "slides 74.json"] * 2) and sorted(p["change"] for p in steps) == [-1] * 6 + [1] * 6
    assert [(p["name"], p["change"]) for p in beyond["ours"]["places"]] == [("slides 74.json", 1)]
    assert beyond["published"]["all"]["changes"] == 13 and beyond["ours"]["keeps_its_distance"]["changes"] == 0
    d = beyond["difference"]["all"]
    assert d["per_metre"] < 0 and d["range"][1] < 0 and (d["fibres_with_fewer"], d["fibres_with_more"]) == (6, 0)


def test_sheets_are_whole_at_angle_zero(made):
    """There one number ends and the next begins, on the same sheet. Two places beside each other, one on either side, see the same three sheets"""
    c = made["crossings"]
    at = on_sheet(made["fit"], 50, np.array([0.99999, 1.00001]), 1400.0, LEVEL)
    found, away = fibres.Sheets(fibres.in_scan(made["fit"], c), c.turn, c.winding).around(at, np.array([0.99999, 0.00001]), made["numbers"])
    for number, distance, own in zip(found, away, (50, 51)):
        assert number[number > NONE].tolist() == [own - 1, own, own + 1]
        assert np.allclose(distance[number > NONE], [LEVEL + DR, LEVEL, LEVEL - DR], atol=2.5)                         # two sheets under one number: 11


def test_every_place_gets_the_sheet_on_which_its_fibre_was_made(made):
    c, fit, f = made["crossings"], made["fit"], fibres.Fibres.read(made["folder"] / "source").follow(made["fit"])
    sheets = fibres.Sheets(fibres.in_scan(fit, c), c.turn, c.winding)
    r = fibres.read_places(*fibres.distances(f, sheets, made["numbers"]), np.array([np.nan, LEVEL, UPRIGHT])[f.kind])
    word, sheet = np.array([n.split(".")[0].split() for n in f.name]).T
    stays, true = np.isin(word, ("quiet", "faulty"))[f.fibre], sheet.astype(int)[f.fibre]
    beside_zero = np.abs((f.turn + 0.5) % 1 - 0.5) * 2 * np.pi * f.winding * DR * fibres.MM < 1.5                      # mm along the sheet
    assert (r.number[stays & (r.number > NONE)] == true[stays & (r.number > NONE)]).all()
    assert (r.number > NONE)[stays].mean() > 0.95 and (stays & beside_zero).sum() > 50 and (r.number > NONE)[stays & beside_zero].all()


def test_steps_lie_at_the_borders_of_the_block(made, result):
    for p in result["zones"][1]["published"]["places"]:
        winding, turn = (v[0] for v in made["fit"].number(made["fit"].to_spiral(np.array([p["at"]], float))))
        if p["keeps_its_distance"]:
            border = BLOCK[0] if p["change"] < 0 else BLOCK[1] - 1
            assert abs((turn - border + 0.5) % 1 - 0.5) < 0.03             # 2.6 mm


def test_judge_sets_itself_on_the_known_windings(result):
    assert abs(result["usual_distance"]["level"] - LEVEL) < 0.4 and abs(result["usual_distance"]["upright"] - UPRIGHT) < 0.4
    own, = result["own_error"]
    assert own["windings"] == [46, 57.0] and own["all"]["changes"] == 1 and own["keeps_its_distance"]["changes"] == 0
    assert [(p["name"], p["change"]) for p in own["places"]] == [("slides 51.json", 1)]


def test_lines_are_cut_at_the_clicks_and_numbers_pass_angle_zero(made, result):
    f = fibres.Fibres.read(made["folder"] / "source").follow(made["fit"])
    assert set(f.name) == {*made["files"]} and set(f.traced_by) == {"anon"}
    for g, name in enumerate(f.name):
        k, sheet = f.fibre == g, int(name.split(".")[0].split()[1])
        assert set(f.kind[k]) == {2 if name.startswith("standing") else 1}
        if not name.startswith("standing"):
            assert abs(f.mm[k][-1] - 0.9 * 0.32 * 2 * np.pi * sheet * DR * fibres.MM) < 1.0 and set(f.passed[k]) == {0, 1}      # without the last tenth


def test_named_fibres_are_left_out_and_zones_stay_closed(made, capsys):
    names = made["folder"] / "voted.txt"
    names.write_text("# had a say\nfaulty 70.json   # in a turn\n\nnobody.json\n")
    r = run(made, "--leave-out", names)
    assert r["left_out"] == ["faulty 70.json"] and r["zones"][1]["published"]["keeps_its_distance"]["changes"] == 10
    assert "1 of the 2 names" in capsys.readouterr().out
    r = run(made, "--up-to", 64)
    assert [z["windings"] for z in r["zones"]] == [[57, 64]] and len(r["own_error"]) == 1
    assert run(made, "--up-to", 57)["zones"] == []


def test_part_of_the_heights(made, result, capsys):
    """The level fibres go up and down as they run. They go into the block at slice 1409, and the two that slide do so at 1355. They come out of the
    block at 1450 and turn down again at once. So the part above 1448 sees too little behind that step to say another number three times"""
    whole = result["zones"][1]
    capsys.readouterr()
    low = run(made, "--heights", 1180, 1448)
    assert "per metre, slices 1,180 to 1,448. Own error" in capsys.readouterr().out and low["heights"] == [1180, 1448] and "heights" not in result
    inside, beyond = low["zones"]
    steps = [p for p in beyond["published"]["places"] if p["keeps_its_distance"]]
    assert sorted((p["name"], p["change"]) for p in steps) == sorted((k, -1) for k in [*FAULTY, "slides 74.json"])
    assert all(p in whole["published"]["places"] and p["at"][0] < 1448 for p in beyond["published"]["places"])
    assert [(p["name"], p["change"]) for p in beyond["ours"]["places"]] == [("slides 74.json", 1)]
    assert beyond["difference"]["all"]["fibres_with_fewer"] == 6 and low["own_error"][0]["all"]["changes"] == 1
    high = run(made, "--heights", 1448, 1620)
    for r in (high["zones"][1]["published"], high["zones"][1]["ours"], high["own_error"][0]):
        assert r["all"]["changes"] == 0 and r["metres"] > 0.02
    # together they hold what the whole holds, but for the steps across the border
    for of in (lambda r: r["own_error"][0], lambda r: r["zones"][1]["published"], lambda r: r["zones"][1]["ours"]):
        a, b, both = (of(r)["metres"] for r in (low, high, result))
        assert max(a, b) < both and a + b > 0.95 * both
    assert low["usual_distance"] == high["usual_distance"] == result["usual_distance"] and low["fibres"] == high["fibres"] == result["fibres"]
    everything = run(made, "--heights", 0, 99999)
    assert [everything[k] for k in ("own_error", "zones")] == [result[k] for k in ("own_error", "zones")]
    nothing = run(made, "--heights", 5000, 6000)
    assert nothing["own_error"][0]["metres"] == 0
    assert all(z["published"]["all"]["per_metre"] is None and z["difference"]["all"] is None for z in nothing["zones"])
    with pytest.raises(SystemExit):
        run(made, "--heights", 1620, 1448)


def test_own_error_by_rays_in_the_form_of_the_dataset(made):
    """winding_inference: a manifest and one folder per shard. Here every crossing has a ray of its own"""
    d, c = made["folder"] / "rays", made["crossings"]
    place = made["fit"].surface(c.winding, c.turn, c.z).astype(np.float32)
    for k, rows in enumerate(np.array_split(np.arange(len(c)), 2)):
        (d / f"shard_{k}").mkdir(parents=True)
        for name, v in dict(ray_origin_zyx=place[rows], ray_step_zyx=np.tile(np.float32([0, 0, 1]), (len(rows), 1)),
                            crossing_offsets=np.arange(len(rows) + 1), crossing_t=np.zeros(len(rows), np.float32),
                            crossing_level=np.zeros(len(rows), np.int16), seed_winding=np.zeros(len(rows), np.int16)).items():
            np.save(d / f"shard_{k}/{name}.npy", v)
    (d / "manifest.json").write_text(json.dumps(dict(shards=[dict(name="shard_0"), dict(name="shard_1")])))
    own, by_the_team = run(made, "--up-to", 57, "--inner", d)["own_error"]
    assert by_the_team["windings"] == [20.0, 57.0] and by_the_team["all"]["changes"] == own["all"]["changes"] == 1


def test_without_a_fibre_at_known_windings_there_is_no_judgement(made):
    c, traced = made["crossings"], fibres.Fibres.read(made["folder"] / "source")
    far = c.winding > 62
    with pytest.raises(ValueError, match="no fibre could be read"):
        fibres.judge(c.take(far), made["numbers"][far], made["fit"], traced)


def test_fibres_are_fetched_page_by_page(made, tmp_path, monkeypatch):
    files, asked = made["files"], []

    def bucket(path):
        asked.append(path)
        if not path.startswith("?"):
            return files[path.removeprefix(fibres.SOURCE)]
        names = sorted(files)[9:] if "token" in path else sorted(files)[:9]
        page = "".join(f"<Contents><Key>{fibres.SOURCE}{n}</Key></Contents>" for n in names)
        return (page + ("" if "token" in path else "<NextContinuationToken>a&amp;b</NextContinuationToken>")).encode()

    monkeypatch.setattr(fibres, "fetch", bucket)
    fibres.fetch_fibres(tmp_path / "data/fibres")
    a, b = fibres.Fibres.read(tmp_path / "data/fibres"), fibres.Fibres.read(made["folder"] / "source")
    assert len(a.name) == len(files) and all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("name", "traced_by", "at", "kind", "line", "nearest"))
    assert sum(p.startswith("?") for p in asked) == 2 and "a%26b" in asked[1]


def test_ranges():
    quiet = fibres.Changes({0: 1.0, 1: 1.0})
    assert quiet.per_metre() == (0.0, [0.0, pytest.approx(-np.log(0.025) / 2)])              # none in 2 m: the exact Poisson range
    three = fibres.Changes({g: 0.25 for g in range(4)}, [dict(fibre=g, keeps_its_distance=g > 0) for g in (0, 1, 2)])
    rate, (low, high) = three.per_metre()
    assert rate == 3.0 and low == pytest.approx(0.6187, abs=1e-3) and high == pytest.approx(8.767, abs=1e-2)
    assert three.steps().per_metre()[0] == 2.0 and fibres.Changes().per_metre() == (None, None) and three.more_than(fibres.Changes()) is None
    d = three.more_than(fibres.Changes({g: 0.25 for g in range(4)}))
    assert d["per_metre"] == 3.0 and (d["fibres_with_fewer"], d["fibres_with_more"]) == (0, 3) and d["chance"] == 0.25
