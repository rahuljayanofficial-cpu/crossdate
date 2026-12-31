"""Boxes of voxels out of one level of an OME-Zarr volume, from the web or from a folder."""
from __future__ import annotations

import itertools
import json
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_POOL = ThreadPoolExecutor(64)


class Volume:
    """One level of a zarr (format 2, uint8, cubic chunks). What the volume doesn't hold is 0.

        scan = Volume("https://.../scan.zarr/2")
        scan.box((15000, 4000, 4000), 192)        # uint8 [192, 192, 192], corner in z, y, x

    `keep` chunks stay in memory. A volume that only says yes or no, such as a surface prediction, can keep them as bits (`yes_no`): that takes an
    eighth of the memory, and its boxes hold 0 and 1.
    """

    def __init__(self, address, keep: int = 500, yes_no: bool = False):
        self.address, self.keep, self.yes_no = str(address).rstrip("/"), keep, yes_no
        self._session, self._lock, self._chunks = None, threading.Lock(), OrderedDict()
        self._few = threading.Semaphore(4)                      # so many chunks are turned into bits at the same time
        if self.address.startswith("http"):
            import requests
            self._session = requests.Session()
            self._session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=96))
        meta = self._get(".zarray")
        if meta is None:
            raise FileNotFoundError(f"no zarr level at {self.address}")
        meta = json.loads(meta)
        self.shape, self.edge = tuple(meta["shape"]), meta["chunks"][0]
        if np.dtype(meta["dtype"]) != np.uint8 or len(set(meta["chunks"])) != 1 or len(self.shape) != 3:
            raise ValueError(f"need a 3D uint8 level with cubic chunks, not {meta['dtype']} {meta['chunks']}")
        self._mark = meta.get("dimension_separator", ".")
        self._decode = bytes
        if meta["compressor"]:
            import numcodecs
            self._decode = numcodecs.get_codec(meta["compressor"]).decode

    def _get(self, name: str):
        if self._session is None:
            p = Path(self.address, name)
            return p.read_bytes() if p.exists() else None
        for i in range(8):
            try:
                r = self._session.get(f"{self.address}/{name}", timeout=90)
                if r.status_code in (403, 404):
                    return None
                if r.ok:
                    return r.content
            except OSError:
                pass
            time.sleep(1.5 * (i + 1))
        raise OSError(f"{self.address}/{name} doesn't answer")

    def chunk(self, index):
        """One chunk, or None where nothing is stored. With yes_no as bits, packed along x"""
        with self._lock:
            if index in self._chunks:
                self._chunks.move_to_end(index)
                return self._chunks[index]
        raw = self._get(self._mark.join(map(str, index)))
        if raw is None:
            a = None
        elif self.yes_no:
            with self._few:
                a = np.packbits(self._cube(raw) != 0, axis=-1)
        else:
            a = self._cube(raw)
        with self._lock:
            self._chunks[index] = a
            while len(self._chunks) > self.keep:
                self._chunks.popitem(last=False)
        return a

    def _cube(self, raw) -> np.ndarray:
        return np.frombuffer(self._decode(raw), np.uint8).reshape((self.edge,) * 3)

    def at(self, places) -> np.ndarray:
        """The voxels at whole places [..., 3] (z, y, x)"""
        q, e = np.asarray(places).reshape(-1, 3), self.edge
        cell = q // e
        low, high = cell.min(0), cell.max(0)
        n = (high - low + 1).tolist()
        cell = np.ravel_multi_index(tuple((cell - low).T), n).astype(np.uint16 if np.prod(n) < 1 << 16 else np.int64)
        order = np.argsort(cell, kind="stable")
        rows = np.split(order, np.flatnonzero(np.diff(cell[order])) + 1)
        index = np.stack(np.unravel_index([cell[r[0]] for r in rows], n), 1) + low
        inside = ((index >= 0) & (index * e < self.shape)).all(1)
        rows, index = [r for r, k in zip(rows, inside) if k], [tuple(i) for i in index[inside].tolist()]
        out = np.zeros(len(q), np.uint8)
        for r, i, a in zip(rows, index, _POOL.map(self.chunk, index)):
            if a is not None:
                z, y, x = (q[r] - np.multiply(i, e)).T
                out[r] = a[z, y, x >> 3] >> (7 - (x & 7)) & 1 if self.yes_no else a[z, y, x]
        return out.reshape(np.shape(places)[:-1])

    def box(self, corner, size: int) -> np.ndarray:
        out, e = np.zeros((size,) * 3, np.uint8), self.edge
        lo = [int(c) for c in corner]
        hi = [min(c + size, s) for c, s in zip(lo, self.shape)]
        ids = list(itertools.product(*[range(max(a, 0) // e, (b - 1) // e + 1) if b > max(a, 0) else range(0) for a, b in zip(lo, hi)]))
        for i, a in zip(ids, _POOL.map(self.chunk, ids)):
            if a is None:
                continue
            p = [max(c, k * e) for c, k in zip(lo, i)]
            q = [min(h, (k + 1) * e) for h, k in zip(hi, i)]
            z, y, x = (slice(u - k * e, v - k * e) for u, v, k in zip(p, q, i))
            part = np.unpackbits(a[z, y], axis=-1)[..., x] if self.yes_no else a[z, y, x]
            out[tuple(slice(u - c, v - c) for u, v, c in zip(p, q, lo))] = part
        return out
