"""The programs that a reader runs on the released files: the part with a certainty, the cross-section, and the addresses in the README."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import tifffile

from crossdate.pictures import section
from crossdate.pictures.scan import Volume
from crossdate.release import check_tifxyz, keep
from test_pictures import write_zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))
import build  # noqa: E402

STEP, CENTRE = 20.0, 100.0


@pytest.fixture
def sheets(tmp_path):
    """turns 57 (as in sheets_inner.zip, without marks) and 100: rings about the axis, z upwards in steps of 20; the marks 1, 3 and 6 round the turn"""
    for turn, r in ((57, 40.0), (100, 60.0)):
        a = np.arange(0, 2 * np.pi * r / STEP) * STEP / r
        z, a = np.meshgrid(np.arange(20.0, 121, STEP), a, indexing="ij")
        d = tmp_path / "in" / f"w{turn:03d}"
        d.mkdir(parents=True)
        for c, v in zip("zyx", (z, CENTRE + r * np.sin(a), CENTRE + r * np.cos(a))):
            tifffile.imwrite(d / f"{c}.tif", v.astype(np.float32))
        (d / "meta.json").write_text(json.dumps(dict(scale=[1 / STEP, 1 / STEP], uuid="x", area_vx2=1.0, voxel_size_um=9.6)))
        if turn == 100:
            tifffile.imwrite(d / "marked.tif", np.where(np.arange(a.shape[1]) < 7, 1, np.where(np.arange(a.shape[1]) < 13, 3, 6)).astype(np.uint8) * np.ones(a.shape, np.uint8))
    return tmp_path / "in"


def packed(folder, name):
    with zipfile.ZipFile(name, "w") as z:
        for f in sorted(folder.rglob("w*/*")):
            z.write(f, f.relative_to(folder).as_posix())
    return name


def test_keep_leaves_only_the_marks_asked_for_in_folders_that_open(sheets, tmp_path, capsys):
    keep.main([str(packed(sheets, tmp_path / "s.zip")), "--marked", "1", "--turns", "100", "146", "--out", str(tmp_path / "sure")])
    d = tmp_path / "sure" / "w100"
    assert [f.name for f in (tmp_path / "sure").iterdir()] == ["w100"] and check_tifxyz.problems(d) == []
    x, mark, was = (tifffile.imread(f) for f in (d / "x.tif", d / "marked.tif", sheets / "w100" / "marked.tif"))
    assert ((x >= 0) == (was == 1)).all() and set(np.unique(mark)) == {0, 1}
    chord = 2 * 60 * np.sin(STEP / 60 / 2)
    assert "1 folders" in (said := capsys.readouterr().out) and f"{5 * 6 * STEP * chord * 9.6e-4 ** 2:,.1f} cm2" in said


def test_keep_leaves_out_turns_below_a_height_of_sheets_without_marks(sheets, tmp_path, capsys):
    keep.main([str(packed(sheets, tmp_path / "s.zip")), "--without", "48", "57", "60", "--turns", "15", "57", "--out", str(tmp_path / "inner")])
    d = tmp_path / "inner" / "w057"
    assert sorted(f.name for f in d.iterdir()) == ["meta.json", "x.tif", "y.tif", "z.tif"] and check_tifxyz.problems(d) == []
    z, was = tifffile.imread(d / "z.tif"), tifffile.imread(sheets / "w057" / "z.tif")
    assert ((z >= 0) == (was >= 60)).all() and (z[z >= 0] == was[was >= 60]).all() and (was < 60).any()
    assert "1 folders, turns 57 to 57" in capsys.readouterr().out


def test_check_passes_over_files_and_names_a_wrong_folder(sheets, tmp_path):
    def check(*a):
        return subprocess.run([sys.executable, "-m", "crossdate.release.check_tifxyz", *map(str, a)], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    keep.main([str(packed(sheets, tmp_path / "s.zip")), "--marked", "1", "--turns", "100", "146", "--out", str(tmp_path / "sure")])
    (tmp_path / "sure" / "windings.csv").write_text("winding\n")
    r = check(*(tmp_path / "sure").glob("w*"))
    assert r.returncode == 0 and r.stdout.strip().endswith("w100 ok") and len(r.stdout.splitlines()) == 1
    r = check(tmp_path / "none")
    assert r.returncode == 1 and "no tifxyz folder" in r.stderr


def test_keep_says_when_nothing_is_left(sheets, tmp_path):
    with pytest.raises(SystemExit, match="no surface"):
        keep.main([str(sheets), "--marked", "2", "--turns", "100", "146", "--out", str(tmp_path / "none")])


def test_section_finds_every_sheet_at_its_place_and_kind(sheets, tmp_path):
    got = section.sheets_at([sheets], 50)
    assert set(got) == {57, 100}
    for turn, r in ((57, 40.0), (100, 60.0)):
        p = got[turn][0]
        assert np.allclose(np.hypot(*(p - CENTRE).T), r, atol=1e-3)
    assert set(got[57][1]) == {section.INNER} and list(np.unique(got[100][1])) == [section.SURE, section.LIKELY, section.UNCERTAIN]
    assert section.sheets_at([sheets], 500) == {}
    scan = np.full((128, 200, 200), 120, np.uint8)
    section.draw(got, 50, Volume(str(write_zarr(tmp_path / "ct.zarr", scan)), 0, voxel_um=9.6), tmp_path / "s.png", width=600)
    assert (tmp_path / "s.png").stat().st_size > 5000


def test_every_address_comes_from_one_value():
    got = build.links({"FILES_URL": "https://github.com/Some-One/crossdate/releases/download/v1.0"})
    assert got == {"FILES_URL": "https://github.com/Some-One/crossdate/releases/download/v1.0", "REPO_URL": "https://github.com/Some-One/crossdate",
                   "RELEASE_URL": "https://github.com/Some-One/crossdate/releases/tag/v1.0", "SHOW_URL": "https://some-one.github.io/crossdate/show/"}
    assert build.links({"FILES_URL": None}) == {} == build.links({"FILES_URL": "http://localhost:8000"})
