"""crossdate.score on made-up points. The last test needs villa and its environment: CROSSDATE_VILLA=villa/spiral-fitting pytest tests/test_score.py"""
import json
import os
import sys

import numpy as np
import pytest

from crossdate import score
from crossdate.unroll import fetch


def collections(*lines):
    """[[(z, y, x, number or None)]] -> a file of the organisers' kind"""
    return {"collections": {str(k): {"points": {str(i): {"p": [x, y, z], **({} if n is None else {"wind_a": n})} for i, (z, y, x, n) in enumerate(line)}}
                            for k, line in enumerate(lines)}}


def files():
    return {"same_windings.json": collections([(10, 2, 3, None), (11, 2, 4, None)]), "relative_windings.json": collections([(10, 2, 3, 0), (10, 2, 9, 1)]),
            "eval_fibers/b.json": {"line_points": [[4, 8, 40], [8, 8, 44]]}, "eval_fibers/a.json": {"line_points": [[4, 8, 48]]}}


def test_lines_as_villa_keeps_them():
    got = list(score.lines(files()))
    assert [(k, n) for k, n, _ in got] == [("arcs", "arcs-0"), ("marks", "marks-0"), ("fibres", "a"), ("fibres", "b")]
    assert got[1][2][1]["zyx"].tolist() == [10, 2, 9] and [p["winding_annotation"] for p in got[1][2].values()] == [0, 1]
    assert np.isnan(got[0][2][0]["winding_annotation"]) and np.isnan(got[3][2][0]["winding_annotation"])
    assert got[3][2][1]["zyx"].tolist() == [11, 2, 2]                    # traced fibres are in voxels of the 2.4 um level


def test_points_from_the_bucket_and_from_a_folder(tmp_path, monkeypatch):
    made = files()
    monkeypatch.setattr(fetch, "names", lambda s, prefix: [fetch.SPIRAL + f for f in made if (fetch.SPIRAL + f).startswith(prefix)] + [prefix])
    monkeypatch.setattr(fetch, "get", lambda s, key: json.dumps(made[key[len(fetch.SPIRAL):]]).encode() if key[len(fetch.SPIRAL):] in made else None)
    monkeypatch.chdir(tmp_path)
    assert score.public(object()) == made and not list(tmp_path.iterdir())          # nothing is left on the disk
    (tmp_path / "eval_fibers").mkdir()
    for f, d in made.items():
        (tmp_path / f).write_text(json.dumps(d))
    assert score.local(tmp_path) == made
    del made["relative_windings.json"]
    with pytest.raises(SystemExit, match="relative_windings"):
        score.public(object())


def test_mean_over_the_kinds_stands_beside_all_points():
    kind, total = ["fibres"] * 3 + ["marks"] * 2, [100, 100, 200, 10, 10]
    a, b = score.table(kind, total, [40, 60, 100, 10, 8], [40, 50, 90, 5, 5])
    assert a["fibres"] == (3, 400, 200, 50.0) and a["marks"] == (2, 20, 18, 90.0) and "arcs" not in a
    assert a["mean"][0] == 70 and a["all"][:2] == (420, 218) and a["all"][2] == pytest.approx(100 * 218 / 420)
    assert a["mean"][1] < 70 < a["mean"][2] and a["all"][3] < a["all"][2] < a["all"][4]
    assert a["gain"]["mean"][0] == pytest.approx(70 - 47.5) and a["gain"]["mean"][1] > 0
    assert a["gain"]["all"][0] == pytest.approx(100 * (218 - 190) / 420)
    text = score.show(a).splitlines()
    assert "70.0%" in text[-2] and text[-2].startswith("mean over the kinds") and "51.9%" in text[-1] and text[-1].startswith("all points together")


def test_whole_lines_are_drawn():
    """two lines, one that holds whole and one not at all: drawn whole, the share is 0, 50 or 100"""
    r, = score.table(["marks"] * 2, [50, 50], [50, 0])
    assert r["mean"] == (50, 0, 100)


def test_no_checkpoint(tmp_path):
    with pytest.raises(SystemExit, match="no checkpoint_fitted"):
        score.checkpoint(tmp_path)


@pytest.mark.skipif(not os.environ.get("CROSSDATE_VILLA"), reason="needs villa: set CROSSDATE_VILLA to villa/spiral-fitting")
def test_made_up_spiral_through_villas_own_test(tmp_path, monkeypatch, capsys):
    """An untrained model and points set on its turns: arcs that hold whole, fibres with every fourth part one turn further out, marks with one wrong number of five"""
    torch = pytest.importorskip("torch")
    villa = os.path.abspath(os.environ["CROSSDATE_VILLA"])
    monkeypatch.syspath_prepend(villa)
    monkeypatch.chdir(villa)
    from config import Config
    from transforms import SpiralAndTransform
    z0, z1 = 5000, 5200
    axis = tmp_path / "umbilicus.json"
    axis.write_text(json.dumps({"control_points": [{"z": z, "y": 2000 + z / 100, "x": 2500} for z in (4000, 6000, 17750)]}))
    cfg = {**Config().as_dict(), "model_flow_bounds_radius": 1200, "model_flow_bounds_z_margin": 100}
    m = SpiralAndTransform(cfg["model_num_flow_integration_steps"], cfg["model_flow_integration_solver"], torch.tensor([z0 - 100, -1200, -1200]),
                           torch.tensor([z1 + 100, 1200, 1200]), torch.zeros(z1 - z0, 3), cfg, "CW")
    fit = tmp_path / "out" / "fit" / "run"
    fit.mkdir(parents=True)
    torch.save({"cfg": cfg, "z_begin": z0, "z_end": z1, "spiral_outward_sense": "CW", "completed_iterations": 0, "spiral_and_transform": m.state_dict()},
               fit / "checkpoint_fitted.ckpt")
    transform, dr, z, steps = score.model(fit / "checkpoint_fitted.ckpt", axis)
    assert z == (z0, z1) and steps == 0

    def on_turn(turn, angle, height=5100):
        r = float(dr) * (turn + angle / (2 * np.pi))
        p = torch.tensor(np.stack([np.full_like(angle, height), r * np.sin(angle), r * np.cos(angle)], 1), dtype=torch.float32, device=dr.device)
        with torch.no_grad():
            return transform.inv(p).cpu().numpy().astype(float)
    angle = np.linspace(.3, 6, 40)
    further = np.where(np.arange(40) < 30, 0, 1)
    fibre = np.where(further[:, None], on_turn(31, angle), on_turn(30, angle))
    mark = [(*on_turn(30 + n, np.array([1.]), 5060 + 20 * n)[0], n + (n == 4)) for n in range(5)]          # villa thins a line to a point every 16 voxels
    points = tmp_path / "points"
    (points / "eval_fibers").mkdir(parents=True)
    (points / "same_windings.json").write_text(json.dumps(collections(*[[(*p, None) for p in on_turn(t, angle)] for t in (25, 40)])))
    (points / "relative_windings.json").write_text(json.dumps(collections(mark)))
    (points / "eval_fibers" / "one.json").write_text(json.dumps({"line_points": (fibre[:, ::-1] * 4).tolist()}))
    r, = score.main(["--fit", str(tmp_path / "out"), "--villa", villa, "--axis", str(axis), "--points", str(points)])
    assert r["arcs"] == (2, 80, 80, 100) and r["fibres"] == (1, 40, 30, 75) and r["marks"] == (1, 5, 4, 80)
    assert r["mean"][0] == 85 and r["all"][:2] == (125, 114)
    assert "all points together" in capsys.readouterr().out and os.getcwd() == villa
    sys.path[:] = [p for p in sys.path if p != villa]
