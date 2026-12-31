"""Reads small parts of the scan and of its predictions straight from the challenge's open bucket, chunk by chunk.

    ct = Volume(CT, level=3)                  # 19.2 um voxels of the 2.4 um scan of PHercParis4
    grey = ct.at(points)                      # points: [3, ...] z, y, x in voxels of the fit volume (9.6 um)

Works on any OME-Zarr of format 2, over https or from a local folder. Nothing is written to disk.
"""
from __future__ import annotations

import http.client
import json
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import product
from pathlib import Path
from urllib.parse import quote, urlsplit

import numpy as np
from scipy.ndimage import map_coordinates

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/"
CT = BUCKET + "volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr"
SHEETS = BUCKET + "representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr"
SPIRAL = BUCKET + "representations/spiral/20260411134726-spiral-dataset-20261019084150/"
UMBILICUS = SPIRAL + "umbilicus.json"
MARKS = SPIRAL + "relative_windings.json"
FIT_UM = 9.6
CREDIT = "Scan and predictions: Vesuvius Challenge open data (Angelotti et al.), CC BY-NC 4.0"

_line = threading.local()


def fetch(source: str) -> bytes | None:
    """The bytes behind an https address or a local path; None if there is no such file."""
    if not str(source).startswith("http"):
        f = Path(source)
        return f.read_bytes() if f.exists() else None
    u = urlsplit(source)
    for n in range(7):
        try:
            if getattr(_line, "host", None) != u.netloc:
                _line.open, _line.host = http.client.HTTPSConnection(u.netloc, timeout=60), u.netloc
            _line.open.request("GET", quote(u.path))
            answer = _line.open.getresponse()
            data = answer.read()
            if answer.status == 200:
                return data
            if answer.status == 404:
                return None
        except (OSError, http.client.HTTPException):
            pass
        _line.host = None
        time.sleep(0.5 * 1.6 ** n)
    raise OSError(f"no answer from {source}")


def read_json(source) -> dict:
    raw = fetch(str(source))
    if raw is None:
        raise FileNotFoundError(source)
    return json.loads(raw)


class Volume:
    """One level of a zarr. `voxel_um` is the voxel size of level 0, `keep_mb` the memory for chunks that may be needed again."""

    def __init__(self, url: str, level: int = 0, voxel_um: float = 2.4, fit_um: float = FIT_UM, keep_mb: float = 100, threads: int = 16):
        self.url = f"{str(url).rstrip('/')}/{level}"
        head = read_json(f"{self.url}/.zarray")
        self.shape, self.chunks = np.array(head["shape"]), np.array(head["chunks"])
        self.dtype, self.fill, self.sep = np.dtype(head["dtype"]), head.get("fill_value") or 0, head.get("dimension_separator", ".")
        self.codec = None
        if head.get("compressor"):
            import numcodecs
            self.codec = numcodecs.get_codec(head["compressor"])
        self.voxel_um = voxel_um * 2 ** int(level)
        self.factor = fit_um / self.voxel_um                    # voxels of this level per voxel of the fit volume
        self.limit = max(1, int(keep_mb * 1e6 / (np.prod(self.chunks) * self.dtype.itemsize)))
        self.pool, self.kept, self.lock, self.loaded = ThreadPoolExecutor(threads), OrderedDict(), threading.Lock(), 0

    def _load(self, key):
        raw = fetch(f"{self.url}/{self.sep.join(map(str, key))}")
        if raw is None:
            return None                                          # not stored: air
        self.loaded += len(raw)
        return np.frombuffer(self.codec.decode(raw) if self.codec else raw, self.dtype).reshape(self.chunks)

    def chunk(self, key):
        with self.lock:
            hit = self.kept.get(key)
            mine = hit is None
            if mine:
                hit = self.kept[key] = Future()
            self.kept.move_to_end(key)
        if mine:
            try:
                hit.set_result(self._load(key))
            except BaseException as error:
                hit.set_exception(error)
                with self.lock:
                    self.kept.pop(key, None)
                raise
            with self.lock:
                for old in [k for k, f in self.kept.items() if f.done()][: max(0, len(self.kept) - self.limit)]:
                    del self.kept[old]
        return hit.result()

    def box(self, lo, hi) -> np.ndarray:
        """Voxels lo to hi (exclusive) of this level; the fill value outside of the volume."""
        lo, hi = np.asarray(lo), np.asarray(hi)
        out = np.full(hi - lo, self.fill, self.dtype)
        a, b = np.maximum(lo, 0), np.minimum(hi, self.shape)
        for key in product(*(range(p // c, (q - 1) // c + 1) for p, q, c in zip(a, b, self.chunks)) if (b > a).all() else ()):
            part = self.chunk(tuple(int(k) for k in key))
            if part is not None:
                at = np.array(key) * self.chunks
                s, e = np.maximum(a, at), np.minimum(b, at + self.chunks)
                out[tuple(map(slice, s - lo, e - lo))] = part[tuple(map(slice, s - at, e - at))]
        return out

    def at(self, points, order: int = 1) -> np.ndarray:
        """Values at points [3, ...] (z, y, x in voxels of the fit volume), float32; NaN where a point is missing or outside."""
        points = np.asarray(points)
        flat = points.reshape(3, -1)
        out = np.full(flat.shape[1], np.nan, np.float32)
        for start in range(0, flat.shape[1], 1 << 21):
            p = (flat[:, start:start + (1 << 21)].astype(np.float32) + 0.5) * np.float32(self.factor) - 0.5
            with np.errstate(invalid="ignore"):
                here = np.flatnonzero((p >= 0).all(0) & (p <= self.shape[:, None] - 1).all(0))
            if not len(here):
                continue
            p = p[:, here]
            grid = -(-self.shape // self.chunks)
            cell = np.ravel_multi_index(tuple(p.astype(np.int32) // self.chunks[:, None]), grid)
            by = np.argsort(cell, kind="stable")
            cuts = np.flatnonzero(np.diff(cell[by])) + 1

            def work(who):
                q = p[:, who]
                lo, hi = np.floor(q.min(1)).astype(int), np.floor(q.max(1)).astype(int) + 2
                out[start + here[who]] = map_coordinates(self.box(lo, hi), q - lo[:, None], np.float32, order=order, mode="nearest", prefilter=False)
            list(self.pool.map(work, np.split(by, cuts)))
        return out.reshape(points.shape[1:])
