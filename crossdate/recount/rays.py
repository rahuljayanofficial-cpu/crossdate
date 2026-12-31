"""Winding rays: straight lines across the sheets with the places where they pass one, numbered outward.

A ray file (.npz) holds

    ray_origin_zyx    float32 [rays, 3]     start of the ray, in voxels of the fit volume
    ray_step_zyx      float32 [rays, 3]     unit step; the point at t is origin + t * step
    crossing_offsets  int64   [rays + 1]    the crossings of ray i are offsets[i] ... offsets[i + 1] - 1
    crossing_t        float32 [crossings]   places, rising along the ray
    crossing_level    int16   [crossings]   numbers, rising outward; only their differences within a ray mean something
    seed_winding      int16   [rays]        the turn the ray was drawn for (a name, not a count)
    ray_confidence    float32 [rays]        0 to 1
    official_ray      int64   [rays]        number of the published ray (all shards one after the other), below 0 for a new one

One published ray may come back as several pieces.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np

KEYS = {"ray_origin_zyx": "<f4", "ray_step_zyx": "<f4", "crossing_offsets": "<i8", "crossing_t": "<f4", "crossing_level": "<i2",
        "seed_winding": "<i2", "ray_confidence": "<f4", "official_ray": "<i8"}


def faults(d: dict, least: int = 2) -> list[str]:
    """What is wrong with a set of rays, in words; empty when every rule of the spiral fit is kept."""
    o, u, off, t, v = (np.asarray(d[k]) for k in ("ray_origin_zyx", "ray_step_zyx", "crossing_offsets", "crossing_t", "crossing_level"))
    n = np.diff(off)
    if o.shape != u.shape or o.shape != (len(n), 3) or off[0] != 0 or off[-1] != len(t) or len(t) != len(v) or (n < 0).any():
        return ["the arrays don't fit together"]
    out = []
    if not all(np.isfinite(a).all() for a in (o, u, t)):
        out.append("not every number is finite")
    if (n < least).any():
        out.append(f"{int((n < least).sum())} rays have fewer than {least} crossings")
    if not np.allclose(np.linalg.norm(u, axis=1), 1, atol=1e-3):
        out.append("a step isn't one voxel long")
    inner = np.ones(len(t), bool)
    inner[off[:-1][n > 0]] = False
    i = np.flatnonzero(inner)
    if (t[i] <= t[i - 1]).any():
        out.append("places don't rise along a ray")
    if (v[i].astype(int) <= v[i - 1].astype(int)).any():
        out.append("numbers don't rise along a ray")
    return out


def write(path, d: dict, least: int = 4) -> None:
    """Write a ray file; refuses one that breaks a rule."""
    bad = faults(d, least)
    if bad:
        raise ValueError("; ".join(bad))
    part = Path(path).with_suffix(".part.npz")
    np.savez_compressed(part, **{k: np.asarray(d[k]).astype(t) for k, t in KEYS.items() if k in d})
    os.replace(part, path)


def read(path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def points(d: dict) -> np.ndarray:
    """All crossings as points, float32 [crossings, 3]."""
    i = np.repeat(np.arange(len(d["ray_origin_zyx"])), np.diff(d["crossing_offsets"]))
    return d["ray_origin_zyx"][i] + d["crossing_t"][:, None].astype(np.float32) * d["ray_step_zyx"][i]


def together(a: dict, b: dict) -> dict:
    """Two sets of rays as one, those of b behind those of a"""
    return {k: np.r_[a[k], b[k][1:] + a[k][-1]] if k == "crossing_offsets" else np.concatenate([a[k], b[k]]) for k in a}


def take(offsets, rays) -> np.ndarray:
    """Indices of all crossings of the chosen rays, ray after ray."""
    n = np.diff(offsets)[rays]
    return np.repeat(np.asarray(offsets)[:-1][rays] - np.r_[0, np.cumsum(n)[:-1]] if len(n) else np.zeros(0, int), n) + np.arange(n.sum())


def published(address: str, heights=None, first: int = 60) -> dict:
    """The team's published rays (`winding_inference` of a spiral data set, on the web or in a folder) that were drawn for turn `first` or
    farther out and touch the heights; the same keys as a ray file, `official_ray` numbered through all shards in the manifest's order."""
    import requests
    s = requests.Session()

    def get(name):
        if not address.startswith("http"):
            return Path(address, name).read_bytes()
        for i in range(5):
            r = s.get(f"{address.rstrip('/')}/{name}", timeout=120)
            if r.ok:
                return r.content
        r.raise_for_status()

    keep, base = {k: [] for k in KEYS if k != "ray_confidence"}, 0
    for shard in json.loads(get("manifest.json"))["shards"]:
        a = {k: np.load(io.BytesIO(get(f"{shard['name']}/{k}.npy")), allow_pickle=False) for k in keep if k != "official_ray"}
        o, u, off, t = a["ray_origin_zyx"], a["ray_step_zyx"], a["crossing_offsets"], a["crossing_t"]
        ok = a["seed_winding"] >= first
        if heights is not None:
            z = np.sort(np.stack([o[:, 0] + t[off[:-1]] * u[:, 0], o[:, 0] + t[off[1:] - 1] * u[:, 0]]), 0)
            ok &= (z[1] >= heights[0]) & (z[0] < heights[1])
        k = np.flatnonzero(ok)
        c = take(off, k)
        for name, v in (("ray_origin_zyx", o[k]), ("ray_step_zyx", u[k]), ("seed_winding", a["seed_winding"][k]), ("official_ray", k + base),
                        ("crossing_offsets", np.diff(off)[k]), ("crossing_t", t[c]), ("crossing_level", a["crossing_level"][c])):
            keep[name].append(v)
        base += len(o)
    d = {k: np.concatenate(v) for k, v in keep.items()}
    d["crossing_offsets"] = np.r_[0, np.cumsum(d["crossing_offsets"])].astype(np.int64)
    return d
