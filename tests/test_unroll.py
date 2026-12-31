"""crossdate.unroll's inputs on a made-up scroll: a plain spiral of sheets and the crossings on them. The fit itself needs villa and is not run here."""
import json

import numpy as np
import tifffile

from crossdate.unroll import inputs
from crossdate.unroll.__main__ import main

CENTRE, DR, FROM, TO = 4000.0, 16.0, 98, 108


def place(turn, angle, z):
    r = DR * (turn + angle + 3)          # three turns between Crossdate's numbers and the spiral's: the constant to be found
    return np.stack([z, CENTRE + r * np.sin(2 * np.pi * angle), CENTRE + r * np.cos(2 * np.pi * angle)], -1)


def test_inputs_from_a_made_up_scroll(tmp_path):
    (tmp_path / "axis.json").write_text(json.dumps({"control_points": [{"z": z, "y": CENTRE, "x": CENTRE} for z in (0, 20000)]}))
    angle, z = np.meshgrid(np.linspace(0, 1, 400, endpoint=False), np.arange(9000.0, 9600.0, 20.0))
    points, numbers = [], []
    for n in range(FROM, TO):
        g = place(n, angle, z).astype(np.float32)
        d = tmp_path / "sheets" / f"w{n:03d}"
        d.mkdir(parents=True)
        for name, i in (("z", 0), ("y", 1), ("x", 2)):
            tifffile.imwrite(d / f"{name}.tif", g[..., i])
        tifffile.imwrite(d / "marked.tif", np.where(angle < .5, 1, 6).astype(np.uint8))
        p = g[::2, ::3].reshape(-1, 3)
        points.append(p)
        numbers.append(np.full(len(p), n))
    points, numbers = np.concatenate(points), np.concatenate(numbers)
    np.savez(tmp_path / "crossings.npz", zyx=points, number=numbers, sure=np.ones(len(points), bool), mark=np.zeros(len(points), bool))

    main(["--sheets", str(tmp_path / "sheets"), "--crossings", str(tmp_path / "crossings.npz"), "--axis", str(tmp_path / "axis.json"),
          "--z", "9000", "9600", "--out", str(tmp_path / "out"), "--prepare-only"])

    got = np.load(tmp_path / "out" / "inputs.npz")
    assert int(got["constant"]) == 3
    assert set(got["tile"][:, 0]) == set(range(FROM, TO)) and set(got["tile"][:, 1]) == set(range(inputs.EIGHTHS))
    n = numbers[inputs.thin(dict(zyx=points, number=numbers, sure=np.ones(len(points), bool), mark=np.zeros(len(points), bool)),
                            (9000, 9600), inputs.axis(tmp_path / "axis.json"))]
    assert len(n) > 1000
    # every pair says how many turns its ends really lie apart
    turns = lambda p: np.rint(inputs.polar(p.astype(float), inputs.axis(tmp_path / "axis.json"))[1] / DR - inputs.polar(p.astype(float), inputs.axis(tmp_path / "axis.json"))[0])
    a, b = got["pair_zyx"][got["pair_a"]], got["pair_zyx"][got["pair_b"]]
    assert np.array_equal(turns(b) - turns(a), got["pair_turns"]) and np.all(got["pair_turns"] != 0)
    # single points come only from where the sheets carry no mark, and from turns 100 up
    assert got["point_number"].min() >= 100
    assert (inputs.polar(got["point_zyx"].astype(float), inputs.axis(tmp_path / "axis.json"))[0] > .45).all()
