import json

import numpy as np
import tifffile

from crossdate.surface import Surface


def _write(folder, w, r=200.0, rows=6, cols=40):
    d = folder / f"scroll_w{w:03d}"
    d.mkdir(parents=True)
    a = np.linspace(0, 2 * np.pi, cols)
    z, t = np.meshgrid(np.arange(rows) * 10.0, a, indexing="ij")
    y, x = 1000 + r * np.sin(t), 1000 + r * np.cos(t)
    x[0, 0] = -1                                                  # a missing point
    for n, v in zip("zyx", (z, y, x)):
        tifffile.imwrite(d / f"{n}.tif", v.astype(np.float32))
    (d / "meta.json").write_text(json.dumps({"format": "tifxyz", "scale": [0.1, 0.1]}))


def test_folder_and_npz_agree(tmp_path):
    _write(tmp_path / "u", 64)
    _write(tmp_path / "u", 65, r=220.0)
    s = Surface.load(tmp_path / "u")
    assert s.windings() == [64, 65]
    assert np.isnan(s.grid(64)[:, 0, 0]).all() and np.isfinite(s.grid(64)[:, 1, 1]).all()
    s.save_npz(tmp_path / "u.npz")
    t = Surface.load(tmp_path / "u.npz")
    np.testing.assert_allclose(np.nan_to_num(t.grid(65)), np.nan_to_num(s.grid(65)))
    p, w = s.points()
    assert len(p) == len(w) == 2 * (6 * 40 - 1)


def test_area_of_a_cylinder(tmp_path):
    _write(tmp_path / "u", 70, r=500.0, rows=11, cols=721)
    got = Surface.load(tmp_path / "u").area_cm2(70, voxel_um=10.0)
    assert abs(got - 2 * np.pi * 500 * 100 * 1e-6) / got < 0.01
