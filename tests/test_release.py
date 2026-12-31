"""crossdate.release: the choice of crossings, the certainty, the merge of sheets and the steps' programs, on made-up numbers."""
import io
import json
import py_compile
import zipfile
from pathlib import Path

import numpy as np
import tifffile

from crossdate.release import choose, lay, merge, run
from crossdate.release.certainty import apply

HERE = Path(run.__file__).parent


def test_every_step_names_a_program_that_compiles(tmp_path, capsys):
    assert run.main([]) == 0
    assert "count-main" in capsys.readouterr().out
    for program, folder, *_ in run.STEPS.values():
        assert (HERE / folder / program).exists()
    for f in HERE.rglob("*.py"):
        py_compile.compile(str(f), cfile=str(tmp_path / "c.pyc"), doraise=True)


def test_certainty_from_marks(tmp_path):
    n = 2000
    ray, level = np.arange(n) // 10, np.arange(n) % 10
    number = np.where(np.arange(n) % 50 == 0, -9999, 100)
    np.savez(tmp_path / "rows.npz", ray=ray, level=level, z=np.linspace(8000, 17000, n))
    np.savez(tmp_path / "n.npz", ray=ray, level=level, n=number)
    i = np.arange(n - 1)
    np.savez(tmp_path / "links.npz", i=i, j=i + 1, d=np.zeros(n - 1, np.int8))
    weights = dict(floor=.5, bands=[dict(low=-1e9, high=1e9, weights=[1.] + [0.] * 9)])
    (tmp_path / "w.json").write_text(json.dumps(weights))
    apply.main([f"--{k}={tmp_path / v}" for k, v in dict(solution="n.npz", rows="rows.npz", links="links.npz", weights="w.json", out="s.npz").items()])
    s = np.load(tmp_path / "s.npz")["sure"]
    assert (s[number == -9999] == 255).all() and (s[number != -9999] == 87).all()


def test_stitch_gives_every_crossing_of_the_stretches_a_number(tmp_path):
    n = 6000
    key, z = np.arange(n, dtype=np.int64), np.linspace(7300, 17699, n)
    for k, (name, (lo, hi)) in enumerate(choose.STRETCHES.items()):
        q = np.flatnonzero((z >= lo) & (z < hi))
        (tmp_path / name).mkdir()
        number = np.full(len(q), 100 + 3 * k)                                       # every stretch counts from another start
        np.savez(tmp_path / name / "vote3.npz", ray=key[q] // 1024, level=key[q] % 1024, n_again=number, n_phase=number, part_again=np.zeros(len(q), int), marks=np.zeros((len(q), 13)))
    assert (choose.stitch(key, z, tmp_path, np.zeros(13))[0] != -9999).all()


def test_merge_joins_two_layers(tmp_path):
    def part(path, z0, z1):
        path.parent.mkdir(parents=True)
        rows, columns = 40, 60
        z, y = np.meshgrid(np.linspace(z0, z1, rows), np.arange(columns) * 20. + 100, indexing="ij")
        with zipfile.ZipFile(path, "w") as h:
            for name, image in (("z", z), ("y", y), ("x", np.full(z.shape, 500.)), ("layer", np.ones(z.shape))):
                b = io.BytesIO()
                tifffile.imwrite(b, image.astype(np.uint8 if name == "layer" else np.float32))
                h.writestr(f"w120/{name}.tif", b.getvalue())
            h.writestr("w120/meta.json", json.dumps({"crossdate": {"published_grid": {"rows": [int((z0 - 7300) // 20), 0], "columns": [0, columns]}}}))

    for kind, cuts in (("s", choose.MARK_PARTS), ("l", choose.LOOSE_PARTS)):
        for a, b in zip(cuts, cuts[1:]):
            part(tmp_path / "parts" / f"sheets_{kind}{a}" / "sheets.zip", a, a + 780)
    merge.main(["--parts", str(tmp_path / "parts"), "--out", str(tmp_path / "out")])
    v = tifffile.imread(tmp_path / "out" / "w120" / "marked.tif")
    assert set(np.unique(v)) <= {0, 1, 2, 3, 6} and (v > 0).any()
    assert (tmp_path / "out" / "cm2.json").exists()


def test_lay_shows_its_arguments(capsys):
    try:
        lay.main(["--help"])
    except SystemExit as e:
        assert e.code == 0
    assert "--crossings" in capsys.readouterr().out


def test_lay_on_an_invented_scroll(tmp_path):
    """the whole program, workers and all: crossings of ten turns of an invented fit -> sheets.zip"""
    from test_whole_way import AXIS, FIRST, LAST, write_fit

    from crossdate.export.__main__ import main as export

    write_fit(tmp_path / "fit.npz")
    (tmp_path / "axis.json").write_text(json.dumps({"control_points": [dict(z=z, y=y, x=x) for z, y, x in AXIS]}))
    export([str(tmp_path / "fit.npz"), str(tmp_path / "mesh"), "--windings", f"3-{LAST}", "--axis", str(tmp_path / "axis.json")])
    turns, heights = np.arange(.01, 1, .02), np.arange(240., 561., 20.)
    a, z = (v.ravel() for v in np.meshgrid(turns, heights, indexing="ij"))
    numbers = np.arange(FIRST, LAST)
    ray, level = np.repeat(np.arange(len(a)), len(numbers)), np.tile(numbers, len(a))
    (tmp_path / "tables").mkdir()
    np.savez(tmp_path / "tables" / "table_0_700.npz", ray=ray, level=level, winding=level.astype(np.float32), turn=a[ray].astype(np.float32), z=z[ray].astype(np.float32))
    np.savez(tmp_path / "chosen.npz", ray=ray, level=level, number=level.astype(np.int16), certainty=np.full(len(ray), 90, np.uint8))
    np.savez(tmp_path / "end.npz", z=np.array([0., 800.]), angle=np.linspace(0, 1, 36, endpoint=False), radius=np.full((2, 36), 1e4), radius_error=np.zeros((2, 36)))
    args = dict(crossings="chosen.npz", tables="tables", fit="fit.npz", axis="axis.json", mesh="mesh", out="out", end="end.npz", tmp="tmp")
    assert lay.main([f"--{k}={tmp_path / v}" for k, v in args.items()] + [f"--first={FIRST}", f"--last={LAST - 1}", "--workers=2"]) == 0
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert s["surface_cm2"] > 0 and s["wrong"] == [] and (tmp_path / "out" / "sheets.zip").exists()
