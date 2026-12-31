"""From the readings along rays to ray files, and how the new counts compare with the published ones. No card needed."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from itertools import repeat
from pathlib import Path

import numpy as np

from . import rays as R
from .count import Rule, pieces, plain, steps, sure

BANDS = ((60, 64), (64, 76), (76, 88), (88, 100), (100, 116), (116, 130), (64, 130))
_K = 1000.0


def stores(folders) -> dict:
    """The files with readings of one or more runs, {(z, plan): file}. A layer that a run left behind when it was cut off, and that the
    run after it read again, is there once."""
    files = {}
    for p in (p for f in folders for p in sorted(Path(f).rglob("rays_[+-]*.npz"))):
        if not p.name.endswith(".part.npz"):
            with np.load(p) as f:
                files[int(p.stem.split("_")[1]), str(f["plan"])] = p
    return files


def layers(folders) -> dict:
    """The files `counted_<z>_<plan>.npz` of layers that are counted already, by the same keys."""
    files = [p for f in folders for p in sorted(Path(f).rglob("counted_*_*.npz")) if not p.name.endswith(".part.npz")]
    return {(int(p.stem.split("_")[1]), p.stem.split("_")[2]): p for p in files}


def readings(path, block: int = 3000):
    """The readings of one file in blocks of rays: (first ray, dict of prob, seen, m7, wave, rise, have)."""
    with np.load(path) as f:
        q, bits, wave, rise = f["prob"], f["m7"], f["wave"], f["rise"]
    n = q.shape[-1]
    for c in range(0, len(q), block):
        p, g = q[c:c + block], rise[c:c + block].astype(np.float32)
        yield c, dict(prob=np.maximum(p.astype(np.float32) - 1, 0) / 253, seen=p > 0, wave=wave[c:c + block],
                      m7=np.unpackbits(bits[c:c + block], axis=-1, count=n).astype(bool), rise=np.nan_to_num(g), have=np.isfinite(g))


def _rays(head: dict, ray, offsets, t, level, confidence) -> dict:
    return {**{k: v[ray] for k, v in head.items()}, "crossing_offsets": np.asarray(offsets, np.int64), "crossing_t": np.asarray(t, np.float32),
            "crossing_level": np.asarray(level, np.int16), "ray_confidence": np.asarray(confidence, np.float32)}


def count_file(path, rule: Rule = Rule()):
    """Sure pieces and plain counts of one file with readings, both as ray dicts, and every step with what all witnesses say (`steps`)."""
    with np.load(path) as f:
        head = {k: f["number" if k == "official_ray" else k] for k in ("ray_origin_zyx", "ray_step_zyx", "seed_winding", "official_ray")}
    good, own, every = [], [], []
    for c, b in readings(path):
        st = steps(b["prob"], b["seen"], b["m7"], b["wave"], b["rise"], rule)
        p = pieces(st, rule)
        good.append(_rays(head, p["ray"] + c, p["offsets"], p["t"], p["level"], p["confidence"]))
        every.append({**st, "ray": head["official_ray"][st["ray"] + c]})
        who, t, v = [], [], []
        for i in np.flatnonzero(head["official_ray"][c:c + len(b["prob"])] >= 0):
            for a, n in plain(b["prob"][i, 4], b["rise"][i, :-1], b["have"][i, :-1]):
                who.append(c + i), t.append(a), v.append(n - n[0])
        cat = lambda x: np.concatenate(x) if x else np.zeros(0)
        own.append(_rays(head, np.array(who, int), np.r_[0, np.cumsum([len(a) for a in t])], cat(t), cat(v), np.ones(len(who))))
    return join(good), join(own), {k: np.concatenate([e[k] for e in every]) for k in every[0]}


SMALL = dict(ray=np.int32, a=np.float32, b=np.float32, v3=np.int8, m7=np.int8, beside=np.uint8, beside_one=np.uint8, phase=np.float16, wave=np.float16)


def _count_layer(path, target, rule: Rule) -> str:
    """Count one file with readings and keep the result as one file."""
    good, own, st = count_file(path, rule)
    tally = [len(st["ray"]), int(((st["v3"] == 1) & (st["m7"] == 1)).sum()), int(sure(st, rule)[0].sum())]
    part = Path(target).with_suffix(".part.npz")
    np.savez_compressed(part, rule=repr(rule), tally=tally, **{f"sure_{k}": v for k, v in good.items()}, **{f"plain_{k}": v for k, v in own.items()},
                        **{f"step_{k}": (np.clip(v, -99, 99) if k in ("v3", "m7") else v).astype(SMALL[k]) for k, v in st.items()})
    os.replace(part, target)
    return f"{Path(path).name}: {tally[0]} steps between common sheets, {tally[2]} sure, {len(good['official_ray'])} pieces"


def join(parts: list[dict]) -> dict:
    """Several sets of rays as one."""
    n = np.concatenate([np.diff(p["crossing_offsets"]) for p in parts])
    return {**{k: np.concatenate([p[k] for p in parts]) for k in R.KEYS if k != "crossing_offsets"}, "crossing_offsets": np.r_[0, np.cumsum(n)].astype(np.int64)}


def select(d: dict, keep) -> dict:
    """The chosen rays of a set."""
    keep = np.flatnonzero(keep) if np.asarray(keep).dtype == bool else np.asarray(keep)
    c = R.take(d["crossing_offsets"], keep)
    out = {k: d[k][c if k in ("crossing_t", "crossing_level") else keep] for k in R.KEYS if k != "crossing_offsets"}
    return {**out, "crossing_offsets": np.r_[0, np.cumsum(np.diff(d["crossing_offsets"])[keep])].astype(np.int64)}


def fill_gaps(d: dict, gap: float, heights=None, layer: float = 400.0) -> dict:
    """All pieces of published rays, and those pieces of new rays of which at least half the crossings lie farther than `gap` voxels from
    every crossing of the published ones. With heights only pieces with four crossings in between stay."""
    from scipy.spatial import cKDTree
    x = R.points(d)
    own = np.repeat(np.arange(len(d["official_ray"])), np.diff(d["crossing_offsets"]))
    inside = np.ones(len(x), bool) if heights is None else (x[:, 0] >= heights[0]) & (x[:, 0] < heights[1])
    use = np.bincount(own, inside, len(d["official_ray"])) >= 4
    old = d["official_ray"] >= 0
    base, new = np.flatnonzero(old[own] & use[own]), np.flatnonzero(~old[own] & use[own])
    base, new = base[np.argsort(x[base, 0])], new[np.argsort(x[new, 0])]
    far = np.ones(len(x), bool)
    zb, zn = x[base, 0], x[new, 0]
    for a in np.arange(zn[0], zn[-1] + 1, layer) if len(new) and len(base) else ():
        k = new[np.searchsorted(zn, a):np.searchsorted(zn, a + layer)]
        b = base[np.searchsorted(zb, a - gap):np.searchsorted(zb, a + layer + gap)]
        if len(k) and len(b):
            far[k] = ~np.isfinite(cKDTree(x[b]).query(x[k], distance_upper_bound=gap)[0])
    n = np.maximum(np.bincount(own, inside, len(old)), 1)
    return select(d, use & (old | (np.bincount(own, inside & far, len(old)) >= 0.5 * n)))


def compare(new: dict, old: dict, bands=BANDS) -> dict:
    """The published number against the new one between the same two sheets of the same ray, by turn (as the published ray names it):
    {"64-75": {"1": [pairs, published counts fewer, published counts more], "3-7": [...]}, ...}."""
    order = np.argsort(old["official_ray"])
    keep = np.flatnonzero(new["official_ray"] >= 0)
    keep = keep[np.isin(new["official_ray"][keep], old["official_ray"])]
    new = select(new, keep)
    j = order[np.searchsorted(old["official_ray"][order], new["official_ray"])]
    n0, off = np.diff(old["crossing_offsets"]), old["crossing_offsets"]
    key, number = np.repeat(np.arange(len(n0)), n0) * _K + old["crossing_t"], old["crossing_level"].astype(float)
    first, last = old["crossing_t"][off[:-1]], old["crossing_t"][off[1:] - 1]
    piece = np.repeat(np.arange(len(j)), np.diff(new["crossing_offsets"]))
    ray, t, v = j[piece], new["crossing_t"].astype(float), new["crossing_level"].astype(int)
    at = lambda r, x: np.interp(r * _K + x, key, number)
    old_v, there = at(ray, t), (t >= first[ray] - 0.5) & (t <= last[ray] + 0.5)
    turn = old["seed_winding"][ray] + old_v - at(ray, np.clip(192.0, first[ray], last[ray]))
    out = {f"{a}-{b - 1}": {"1": [0, 0, 0], "3-7": [0, 0, 0]} for a, b in bands}
    for g in (1, 3, 4, 5, 6, 7):
        a = np.arange(max(len(t) - g, 0))
        a = a[(piece[a + g] == piece[a]) & there[a] & there[a + g]]
        d, w = np.round(old_v[a + g] - old_v[a]) - (v[a + g] - v[a]), (turn[a] + turn[a + g]) / 2
        for lo, hi in bands:
            q = (w >= lo) & (w < hi)
            e = out[f"{lo}-{hi - 1}"]["1" if g == 1 else "3-7"]
            e[0], e[1], e[2] = e[0] + int(q.sum()), e[1] + int((d[q] < 0).sum()), e[2] + int((d[q] > 0).sum())
    return out


def table(s: dict) -> str:
    """A summary as plain text."""
    out = [f"{v:>12,}  {k}" for k, v in s.items() if not isinstance(v, dict)]
    share = lambda e: f"{e[0]:>10,} {100 * e[1] / max(e[0], 1):>9.1f}% {100 * e[2] / max(e[0], 1):>9.1f}%"
    for name, bands in s.get("published against new", {}).items():
        out += ["", f"Published numbers against the {name} new ones, between the same two places of a ray",
                f"{'turns':>10} {'1 step':>10} {'fewer':>10} {'more':>10} {'3-7 steps':>10} {'fewer':>10} {'more':>10}"]
        out += [f"{b:>10} {share(e['1'])} {share(e['3-7'])}" for b, e in bands.items()]
    return "\n".join(out)


def collect(folders, out, rule: Rule = Rule(), gap: float = 62.5, heights=None, old: dict | None = None, jobs: int = 1, tidy: bool = False,
            say=partial(print, flush=True)) -> dict:
    """Count everything that was read in the runs' folders. Writes rays_sure.npz, rays_v3_plain.npz, summary.json and one file for every
    layer (counted_<z>_<plan>.npz: its pieces and every step with all witnesses) into `out`. Layers that are counted already aren't
    counted again. With `tidy` the readings of a counted layer are deleted; they take many times its place."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    have, read = layers([*folders, out]), stores(folders)
    todo = [k for k in sorted(read) if k not in have]
    new = [out / f"counted_{z:+06d}_{plan}.npz" for z, plan in todo]
    with ProcessPoolExecutor(jobs) if jobs > 1 else ThreadPoolExecutor(1) as pool:
        for k, f, text in zip(todo, new, pool.map(_count_layer, [read[k] for k in todo], new, repeat(rule))):
            have[k] = f
            say(text)
    if not have:
        raise FileNotFoundError(f"no readings (rays_<z>.npz) in {[str(f) for f in folders]}")
    good, own, tally = [], [], np.zeros(3, int)
    for k in sorted(have):
        with np.load(have[k]) as f:
            if str(f["rule"]) != repr(rule):
                raise ValueError(f"{have[k]} was counted with another rule: {f['rule']}")
            good.append({n: f[f"sure_{n}"] for n in R.KEYS}), own.append({n: f[f"plain_{n}"] for n in R.KEYS})
            tally += f["tally"]
    for k in read if tidy else ():
        try:
            read[k].unlink(missing_ok=True)
        except OSError:                                     # an earlier run that can only be read
            pass
    good, own = fill_gaps(join(good), gap, heights), join(own)
    R.write(out / "rays_sure.npz", good)
    R.write(out / "rays_v3_plain.npz", own)
    n, new = np.diff(good["crossing_offsets"]), good["official_ray"] < 0
    s = {"layers": len(have), "steps between common sheets": int(tally[0]), "both models count one": int(tally[1]), "sure steps": int(tally[2]),
         "pieces of published rays": int((~new).sum()), "published rays with a sure piece": int(len(np.unique(good["official_ray"][~new]))),
         "their steps": int((n[~new] - 1).sum()), "pieces of new rays": int(new.sum()), "steps of new rays": int((n[new] - 1).sum()),
         "plain rays": int(len(own["official_ray"])), "plain crossings": int(len(own["crossing_t"]))}
    if old is not None:
        s["published against new"] = {"sure": compare(good, old), "plain": compare(own, old)}
    (out / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    return s


class Along:
    """Counts in a process of its own what a running sweep has finished, at most every so many hours: Sweep(..., after=Along(out, 0.5)).
    The ray files stand in out/rays; readings that are counted are deleted."""

    def __init__(self, out, hours: float = 0.5, earlier=(), say=partial(print, flush=True)):
        self.folders, self.out, self.hours, self.say = [*map(str, earlier), str(out)], Path(out, "rays"), hours, say
        self.child, self.begin = None, time.time()

    def __call__(self) -> None:
        if time.time() - self.begin < 3600 * self.hours or (self.child is not None and self.child.poll() is None):
            return
        self.begin = time.time()
        path = os.pathsep.join([str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")])
        slow = ["nice", "-n", "10"] if os.name == "posix" and shutil.which("nice") else []       # the reading goes first
        self.child = subprocess.Popen([*slow, sys.executable, "-m", "crossdate.recount", "count", *self.folders, "--out", str(self.out), "--tidy"],
                                      env={**os.environ, "PYTHONPATH": path, "OMP_NUM_THREADS": "1"})

    def last(self, old: dict | None = None, gap: float = 62.5, jobs: int = 1) -> dict:
        """After the sweep: wait for the process and count the rest."""
        if self.child is not None:
            self.child.wait()
        return collect(self.folders, self.out, gap=gap, old=old, jobs=jobs, tidy=True, say=self.say)
