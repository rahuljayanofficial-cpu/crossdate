"""The network's own answers, kept for later use without a graphics card.

Every layer of cubes of a run is one file `cubes_<z>.zarr.zip`, a zarr group (format 2) with two arrays:

    sheet      bool at every voxel: v3's probability of a sheet is over 0.4
    position   float32 at every fourth voxel, rounded to 1/64: v3's wrap position, whole on the sheets; sign and offset are free from
               block to block

A block (one chunk) is the middle of one cube; the blocks fill the space without a gap or an overlap. Voxel i of an array is voxel
offset + step * i of the scan; offset and step stand in the attributes. A block takes about 0.3 MB.

    for corner, sheet, position in blocks(["run1", "run2"], heights=(12000, 12500)):
        ...                                              # corner: the scan voxel [z, y, x] of sheet[0, 0, 0]
"""
from __future__ import annotations

import json
import os
import threading
import zipfile
from pathlib import Path

import numpy as np

THIN = 4                                                    # every n-th voxel of the wrap position is kept
SHEET = 0.4                                                 # as `Rule.band`


def _codecs() -> dict:
    """Array name: dtype, step, filters and compressor, as numcodecs builds them and as zarr reads them."""
    import numcodecs as n
    return dict(sheet=("|b1", 1, [n.PackBits()], n.Zstd(3)),
                position=("<f4", THIN, [n.FixedScaleOffset(0, 64, "<f4", "<i2"), n.Delta("<i2")], n.Blosc("zstd", 3, n.Blosc.BITSHUFFLE)))


class Blocks:
    """Writes the middle blocks of one layer of cubes."""

    def __init__(self, path: Path, shape, stride: int, half: int):
        self.path, self.stride, self.half, self.lock, self.codecs = path, stride, half, threading.Lock(), _codecs()
        self.file = zipfile.ZipFile(path.with_suffix(".part"), "w", zipfile.ZIP_STORED)
        self.file.writestr(".zgroup", json.dumps(dict(zarr_format=2)))
        for name, (kind, step, filters, code) in self.codecs.items():
            edge = stride // step
            self.file.writestr(f"{name}/.zarray", json.dumps(dict(
                zarr_format=2, shape=[-(-n // stride) * edge for n in shape], chunks=[edge] * 3, dtype=kind, order="C",
                fill_value=False if kind == "|b1" else 0.0, filters=[f.get_config() for f in filters], compressor=code.get_config())))
            self.file.writestr(f"{name}/.zattrs", json.dumps(dict(offset=half + step // 2, step=step)))

    def add(self, corner, band, place) -> None:
        c = [int(x) // self.stride for x in corner]
        if min(c) < 0:
            return
        packed = []
        for (name, (kind, step, filters, code)), values in zip(self.codecs.items(), (band, place)):
            s = slice(self.half + step // 2, self.half + self.stride, step)
            a = values[s, s, s]
            a = np.ascontiguousarray((a > SHEET if name == "sheet" else a).cpu().numpy()).astype(kind)
            for f in filters:
                a = f.encode(a)
            packed.append((f"{name}/{'.'.join(map(str, c))}", bytes(code.encode(a))))
        with self.lock:
            for n, a in packed:
                self.file.writestr(n, a)

    def close(self) -> None:
        self.file.close()
        os.replace(self.path.with_suffix(".part"), self.path)


def blocks(folders, heights=None, sheet: bool = True):
    """Every kept block of one or more runs once, z rising: corner in the scan, sheet [n, n, n], position [n / 4] * 3. The first value
    of position belongs to the scan voxel corner + 2. Without `sheet` the second is None, which saves most of the time."""
    files = {}
    for p in (p for f in folders for p in Path(f).rglob("cubes_*.zarr.zip")):
        files.setdefault(int(p.name.split("_")[1].split(".")[0]), []).append(p)

    def read(f, name, key, edge):
        kind, _, filters, code = _codecs()[name]
        a = code.decode(f.read(f"{name}/{key}"))
        for step in reversed(filters):
            a = step.decode(a)
        return np.frombuffer(a, kind).reshape((edge,) * 3)

    for z in sorted(files):
        seen = set()
        for path in files[z]:
            with zipfile.ZipFile(path) as f:
                edge, first = json.loads(f.read("sheet/.zarray"))["chunks"][0], json.loads(f.read("sheet/.zattrs"))["offset"]
                if heights is not None and (z + first + edge <= heights[0] or z + first >= heights[1]):
                    continue
                for name in f.namelist():
                    array, _, key = name.partition("/")
                    if array != "sheet" or key.startswith(".") or key in seen:
                        continue
                    seen.add(key)
                    yield (np.array([int(k) for k in key.split(".")]) * edge + first, read(f, "sheet", key, edge) if sheet else None,
                           read(f, "position", key, edge // THIN))
