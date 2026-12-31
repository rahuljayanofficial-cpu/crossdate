"""crossdate.unroll with a ready input, on a made-up scroll: the file becomes the fit's input, and the settings are the ones that were measured. Villa is not run."""
import json

import numpy as np
import pytest

import crossdate.unroll.__main__ as command
from crossdate.unroll import inputs


@pytest.fixture
def made(tmp_path):
    (tmp_path / "axis.json").write_text(json.dumps({"control_points": [{"z": z, "y": 4000.0, "x": 4000.0} for z in (0, 20000)]}))
    angle, z = np.meshgrid(np.linspace(.02, .98, 300), np.arange(9000.0, 9600.0, 20.0))
    points, turns = [], []
    for n in range(40, 70):
        r = 16.0 * (n + angle)
        points.append(np.stack([z, 4000 + r * np.sin(2 * np.pi * angle), 4000 + r * np.cos(2 * np.pi * angle)], -1).reshape(-1, 3))
        turns.append(np.full(angle.size, n))
    p, n = np.rint(np.concatenate(points) * 2).astype(np.int32), np.concatenate(turns).astype(np.int16)
    about = dict(z=[9000, 9600], constant=4, inner_share=.25, pairs=1.3, points=5000, settings=dict(sample_count_patches_per_step=900))
    np.savez(tmp_path / "ready.npz", tile=np.array([[45, 0, 0, 1], [60, 1, 0, 1]], np.int16), cells=np.full((2, 17, 5, 3), 7, np.int16), numbered=np.array([False, True]),
             points=p[:50], points_turn=n[:50], crossings=p, crossings_turn=n, about=json.dumps(about))
    return tmp_path


def arguments(d, *more):
    return ["--ready", str(d / "ready.npz"), "--axis", str(d / "axis.json"), "--out", str(d / "out"), *more]


def test_the_file_becomes_the_input(made):
    assert command.main(arguments(made, "--prepare-only")) == 0
    got = np.load(made / "out" / "inputs.npz")
    assert int(got["constant"]) == 4 and float(got["pairs_for_each"]) == 1.3 and int(got["points_a_step"]) == 5000 and got["numbered"].tolist() == [False, True]
    a, b = got["pair_zyx"][got["pair_a"]].astype(float), got["pair_zyx"][got["pair_b"]].astype(float)
    ax = inputs.axis(made / "axis.json")
    turn = lambda q: np.rint(inputs.polar(q, ax)[1] / 16.0 - inputs.polar(q, ax)[0])
    assert len(a) > 1000 and np.array_equal(turn(b) - turn(a), got["pair_turns"])


@pytest.mark.parametrize("more, steps, whole_turns_from, grid", [((), 30000, 25000, 32), (("--fast",), 10000, 6000, 16), (("--fast", "--steps", "5000"), 5000, 3000, 16)])
def test_the_settings_of_both_courses(made, monkeypatch, more, steps, whole_turns_from, grid):
    seen = {}
    monkeypatch.setattr(command.subprocess, "call", lambda cmd, env: seen.update(env) or 0)
    command.main(arguments(made, "--villa", str(made), *more))
    s = json.loads(seen["FIT_SPIRAL_CONFIG_OVERRIDES"])
    assert (s["optimizer_num_training_steps"], s["loss_start_patch_dt"], s["model_flow_voxel_resolution"]) == (steps, whole_turns_from, grid)
    assert s["sample_count_patches_per_step"] == 900 and [s["z_begin"], s["z_end"]] == [9000, 9600] and s["input_use_fibers"] is False
