"""crossdate.unroll.fetch against an invented bucket: what is asked for, what lands where, and that a broken fetch goes on"""
import json
import sys
import types
from pathlib import Path

import pytest

from crossdate.unroll import fetch


class Answer:
    def __init__(self, content=b"", status=200, length=None):
        self.content, self.status_code, self.text = content, status, content.decode("latin-1")
        self.headers = {"Content-Length": str(len(content) if length is None else length)}

    def raise_for_status(self):
        assert self.status_code < 400


class Bucket:
    """keys -> bytes; writes down what was asked for"""
    def __init__(self, files):
        self.files, self.asked = files, []

    def get(self, url, headers=None, params=None, timeout=None):
        if params:
            return Answer("".join(f"<Key>{k}</Key>" for k in sorted(self.files) if k.startswith(params["prefix"])).encode())
        key = url[len(fetch.BUCKET):]
        self.asked.append(key)
        if key not in self.files:
            return Answer(status=404)
        d = self.files[key]
        if headers and "Range" in headers:
            a, b = map(int, headers["Range"][6:].split("-"))
            d = d[a:b + 1]
        return Answer(d)

    def head(self, url, timeout=None):
        return Answer(length=len(self.files[url[len(fetch.BUCKET):]]))


class Store:
    """villa's store as far as it is used, with the arguments of its Python module at commit 39441cad8 (no `tags`: a surface brings them in meta.json)"""
    def __init__(self, path, author):
        self.path, self.author, self.tags = path, author, []

    @classmethod
    def create(cls, path, author):
        return cls(path, author)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        Path(self.path).write_text(self.author)

    def ingest_geometry_source(self, kind, source, coordinate_context={}, uuid_namespace=None, drop_dangling_branches=False, renumber_point_ids=False):
        assert kind == "surface" and coordinate_context == {"volume_uuid": fetch.VOLUME, "scale_factor": 1}
        self.tags = json.loads(Path(source, "meta.json").read_text()).get("tags", [])
        return {"problems": []}

    def objects_by_tag(self, tag):
        return [1] if tag in self.tags else []


@pytest.fixture
def bucket(monkeypatch):
    S, L = fetch.SPIRAL, fetch.LASAGNA
    files = {S + "umbilicus.json": b"axis", S + "winding_inference/manifest.json": b"{}", S + "winding_inference/shard_0/a.npy": b"rays",
             S + "eval_fibers/1.json": b"{}", S + "fibers.afv": bytes(range(256)) * 10, S + "fiber_directions.npz": b"directions"}
    files.update({S + "outer_shell/" + f: b'{"uuid": "shell"}' for f in ("meta.json", "x.tif", "y.tif", "z.tif")})
    files.update({L + k: b"about" for k in fetch.about_normals()})
    files[L + fetch.blocks((15360, 16360))[7]] = b"normals"
    b = Bucket(files)
    monkeypatch.setattr(fetch, "session", lambda: b)
    monkeypatch.setattr(fetch, "PART", 100)
    villas = types.ModuleType("vc_object_store")
    villas.ObjectStore = Store
    monkeypatch.setitem(sys.modules, "vc_object_store", villas)
    return b


def test_everything_lands_where_the_input_file_says(bucket, tmp_path):
    out = tmp_path / "scroll1"
    assert fetch.main(["--z", "15360", "16360", "--out", str(out)]) == 0
    m = json.loads((out / "spiral-inputs.json").read_text())
    for p in (m["umbilicus"]["path"], m["lasagna"]["manifest"], m["winding_inference"], m["fiber_directions"]):
        assert (out / p).exists(), p
    assert (out / "fibers.afv").read_bytes() == bytes(range(256)) * 10          # put together from its parts
    assert (out / "lasagna" / fetch.blocks((15360, 16360))[7]).read_bytes() == b"normals"
    assert (out / "eval_fibers" / "1.json").exists() and (out / "p4.vcobj").read_text() == "you"
    assert not list(out.rglob("*.part"))


def test_a_second_run_fetches_only_what_is_missing(bucket, tmp_path):
    fetch.main(["--z", "15360", "16360", "--out", str(tmp_path), "--no-fibres"])
    assert not (tmp_path / "fibers.afv").exists() and not (tmp_path / "eval_fibers").exists()
    (tmp_path / "umbilicus.json").unlink()
    bucket.asked.clear()
    fetch.main(["--z", "15360", "16360", "--out", str(tmp_path), "--no-fibres"])
    there = [k for k in bucket.asked if k in bucket.files]
    assert there == [fetch.SPIRAL + "umbilicus.json"]


def test_the_blocks_cover_the_heights_and_a_margin():
    layers = sorted({int(k.split("/")[2]) for k in fetch.blocks((15360, 16360))})
    assert layers[0] * fetch.BLOCK <= 15360 - fetch.MARGIN and (layers[-1] + 1) * fetch.BLOCK >= 16360 + fetch.MARGIN
    assert layers == list(range(layers[0], layers[-1] + 1)) and min(int(k.split("/")[2]) for k in fetch.blocks((0, 100))) == 0


def test_a_file_that_the_bucket_does_not_have_stops_it(bucket, tmp_path):
    del bucket.files[fetch.SPIRAL + "umbilicus.json"]
    with pytest.raises(SystemExit, match="not in the bucket"):
        fetch.main(["--z", "15360", "16360", "--out", str(tmp_path)])


def test_without_villas_store_it_says_so_before_it_fetches(bucket, tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "vc_object_store", None)
    with pytest.raises(SystemExit):
        fetch.main(["--z", "15360", "16360", "--out", str(tmp_path / "o")])
    assert "vc_object_store" in capsys.readouterr().err and not (tmp_path / "o").exists()
