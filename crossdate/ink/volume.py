"""Boxes of a uint8 zarr (v2, blosc) from a folder or over http. Blocks that were never written count as zero."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/representations/predictions/"
#: published predictions for PHercParis4 (Scroll 1): address and the level that has 9.6 um voxels
SETS = {
    "student-v12A": (BUCKET + "ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1.zarr", 1),
    "v3-78k-fullsup": (BUCKET + "ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr", 2),
    "sheets-recto": (BUCKET + "surfaces/20260411134726-surface-20260413141734-surface-recto-2um-ps256-L0-th0.45.zarr", 2),
    "sheets-m7": (BUCKET + "surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr", 0),
}


class Volume:
    """One level of a volume. `scale` = its voxel size divided by that of the unrolling's coordinates (1 = 9.6 um, 2 = 19.2 um); the last `keep` blocks
    stay in memory."""

    def __init__(self, address: str, level: int, scale: float = 1.0, name: str = "", keep: int = 1):
        self.address, self.scale, self.name = f"{address.rstrip('/')}/{level}", float(scale), name or address
        head = json.loads(self._read(".zarray"))
        if head["dtype"] not in ("|u1", "u1") or head.get("order", "C") != "C":
            raise ValueError("expected uint8 blocks in C order")
        self.shape, self.block = tuple(head["shape"]), tuple(head["chunks"])
        self.sep, self.packed = head.get("dimension_separator", "."), head.get("compressor") is not None
        self._block = lru_cache(maxsize=keep)(self._load)

    @classmethod
    def published(cls, name: str, coarse: int = 0, keep: int = 1) -> "Volume":
        """A published prediction at 9.6 um (coarse=0), 19.2 um (1) or 38.4 um (2)."""
        address, level = SETS[name]
        return cls(address, level + coarse, 2.0 ** coarse, name, keep)

    def _read(self, key: str):
        if not self.address.startswith("http"):
            p = Path(self.address) / key
            return p.read_bytes() if p.exists() else None
        for n in range(7):
            try:
                with urllib.request.urlopen(f"{self.address}/{key}", timeout=90) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
            except OSError:
                pass
            time.sleep(min(15.0, 1.6 ** n))
        raise OSError(f"no answer for {self.address}/{key}")

    def _load(self, *index):
        raw = self._read(self.sep.join(str(i) for i in index))
        if raw is not None and self.packed:
            import numcodecs
            raw = numcodecs.Blosc().decode(raw)
        return None if raw is None else np.frombuffer(raw, np.uint8).reshape(self.block)

    def read(self, lo, size) -> np.ndarray:
        """Voxels lo .. lo + size (exclusive) as one array; zero where nothing is stored."""
        lo, size, n = np.array(lo, int), np.array(size, int), np.array(self.block)
        if (size == n).all() and (lo % n == 0).all() and (lo >= 0).all() and (lo + n <= self.shape).all():
            whole = self._block(*(int(i) for i in lo // n))
            return np.zeros(self.block, np.uint8) if whole is None else whole
        out = np.zeros(tuple(size), np.uint8)
        a, b = np.maximum(lo, 0) // n, (np.minimum(lo + size, self.shape) - 1) // n
        for k in np.ndindex(*np.maximum(b - a + 1, 0)):
            c = a + k
            part = self._block(*(int(i) for i in c))
            if part is None:
                continue
            s = np.maximum(c * n, lo)
            e = np.minimum(np.minimum((c + 1) * n, lo + size), self.shape)
            out[tuple(slice(*q) for q in zip(s - lo, e - lo))] = part[tuple(slice(*q) for q in zip(s - c * n, e - c * n))]
        return out


def sample(box: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Values of a box at positions p [..., 3] in its voxels, linear in between; NaN outside of it."""
    n = np.array(box.shape, np.float32)
    inside = ((p >= 0) & (p <= n - 1)).all(-1)
    q = np.clip(p, np.float32(0), n - np.float32(1.001))
    i = q.astype(np.int32)
    f = (q - i).astype(np.float32)
    flat, (_, b, c) = box.reshape(-1), box.shape
    k = (i[..., 0].astype(np.int64) * b + i[..., 1]) * c + i[..., 2]
    out = np.zeros(k.shape, np.float32)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = (f[..., 0] if dz else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dx else 1 - f[..., 2])
                out += w * flat[k + (dz * b + dy) * c + dx]
    out[~inside] = np.nan
    return out
