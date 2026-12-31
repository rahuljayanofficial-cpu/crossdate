"""Read the network and the two published predictions along rays, one layer of cubes after the other.

A cube costs more than a second on a card and serves hundreds of rays, so the work goes through the volume from low to high z: all cubes
of a layer, then the rays that no later layer touches are finished and written, then the next layer. After every layer the folder holds
everything that is needed to go on later (`progress.json`, `carry.npz`), so a run may be stopped after any number of hours.

    s = Sweep(rays, sources, [net0, net1], "run1", hours=8.5, keep=True)
    s.run()                       # True when everything is read, False when the time was up
    Sweep(rays, sources, nets, "run2", go_on="run1").run()

`rays` is a dict with ray_origin_zyx, ray_step_zyx, seed_winding, official_ray (as in a ray file; crossings aren't needed), `sources` has
three volumes with a method box(corner, size): `scan` and `sheets` (m7) on the rays' grid, `wave` (lasagna cosine) on the grid of half
the resolution. Every finished layer is one file `rays_<z>.npz`:

    ray_origin_zyx, ray_step_zyx, seed_winding, number     of the finished rays; number = `official_ray`
    prob   uint8 [rays, 9, samples]       v3's probability: 0 = not computed there, else 1 + 253 p
    m7     uint8 [rays, 9, samples / 8]   packed bits: a sheet of m7
    wave   uint8 [rays, samples]          the lasagna cosine
    rise   float16 [rays, samples]        v3's wrap position from a sample to the next, NaN = not computed

    plan   the settings and rays of the run, as a mark that later runs and `collect` compare

`cubes.csv` has one line for every cube: corner, how many rays pass it, how far v3's wrap position rises along them and how far it falls
(in wraps, over stretches of 8 voxels). A cube in which it falls by more than a few percent of the rise contradicts itself; such cubes
are worth computing again with more overlap.

With `keep` the network's own answers stay too, one file `cubes_<z>.zarr.zip` for every layer (see `kept.py`). `after` is called after
every layer.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from .kept import Blocks

HEAD = ("ray_origin_zyx", "ray_step_zyx", "seed_winding", "official_ray")


def bundle_offsets(step: np.ndarray, beside: float, kind=np.float32) -> np.ndarray:
    """Nine parallel lines around every ray, [rays, 9, 3]: the ray itself is line 4, the others lie on a square grid across it."""
    e = np.where(np.abs(step[:, :1]) < 0.95, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    a = e - (e * step).sum(1, keepdims=True) * step
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(step, a)
    return np.stack([i * beside * a + j * beside * b for i in (-1, 0, 1) for j in (-1, 0, 1)], 1).astype(kind)


def plan(origin, step, *, side: int, stride: int, samples: int, cover: float = 0.985, every: int = 8) -> list:
    """The cubes to compute: a regular lattice, only as many cubes as are needed to hold `cover` of all places along the rays, the best
    first. A place belongs to the cube in whose middle block of stride^3 it lies. Returns [(z, corners [n, 3]), ...], z rising."""
    half, t = (side - stride) // 2, np.arange(every // 2, samples, every, dtype=np.float32)
    count: dict[int, int] = {}
    for c in range(0, len(origin), 20000):
        p = origin[c:c + 20000, None] + t[None, :, None] * step[c:c + 20000, None]
        cell = np.floor((p - half) / stride).astype(np.int64) + 4096
        key, n = np.unique((cell[..., 0] << 40) | (cell[..., 1] << 20) | cell[..., 2], return_counts=True)
        for k, v in zip(key.tolist(), n.tolist()):
            count[k] = count.get(k, 0) + v
    if not count:
        return []
    key, n = np.array(list(count), np.int64), np.array(list(count.values()))
    o = np.lexsort((key, -n))
    keep = np.sort(key[o[:int(np.searchsorted(np.cumsum(n[o]), cover * n.sum())) + 1]])
    corner = (np.stack([keep >> 40, (keep >> 20) & 0xFFFFF, keep & 0xFFFFF], 1) - 4096) * stride
    return [(int(z), corner[corner[:, 0] == z]) for z in np.unique(corner[:, 0])]


class Sweep:
    def __init__(self, rays: dict, sources, networks: list, out, *, side: int = 192, stride: int = 160, cover: float = 0.985,
                 samples: int = 384, beside: float = 16.0, margin: int = 3, hours: float | None = None, go_on=None,
                 layers: int | None = None, keep: bool = False, after=None,
                 say=partial(print, flush=True)):
        self.rays, self.sources, self.networks = {k: np.asarray(rays[k]) for k in HEAD}, sources, networks
        self.out, self.side, self.stride, self.margin, self.samples = Path(out), side, stride, margin, samples
        self.keep, self.blocks, self.after = keep, None, after
        self.hours, self.most, self.say = hours, layers, say
        self.out.mkdir(parents=True, exist_ok=True)
        self.start = time.time()
        o, u = self.rays["ray_origin_zyx"].astype(np.float32), self.rays["ray_step_zyx"].astype(np.float32)
        self.o, self.u, self.offsets = o, u, bundle_offsets(u, beside)
        self.layers = plan(o, u, side=side, stride=stride, samples=samples, cover=cover)
        settings = json.dumps([side, stride, samples, beside, margin, cover]).encode()
        self.mark = hashlib.sha256(b"".join([o.tobytes(), u.tobytes(), settings])).hexdigest()[:16]
        self.reach = np.abs(self.offsets).max((1, 2))[:, None]                                   # how far a bundle goes to the side
        z = np.stack([o[:, 0], o[:, 0] + (samples - 1) * u[:, 0]])
        low, high = z.min(0) - self.reach[:, 0], z.max(0) + self.reach[:, 0]
        corner = np.array([z for z, _ in self.layers], float)
        self.first = np.searchsorted(corner + side - 1 - margin, low)                          # first and last layer that touches a ray
        self.last = np.searchsorted(corner + margin, high, side="right") - 1
        self.never = (self.last < self.first) | (len(corner) == 0)
        self.next, self.failed, self.done, self.broken, self.notes = 0, [], 0, False, []
        self.active = np.zeros(0, np.int64)                                                     # rays with a place in the store
        self.store = self._blank(0)
        self._lock, self._loader, self._writer = threading.Lock(), ThreadPoolExecutor(6), ThreadPoolExecutor(1)
        self._flat = [(k, i) for k, (_, c) in enumerate(self.layers) for i in range(len(c))]
        self._begin = np.r_[0, np.cumsum([len(c) for _, c in self.layers])].astype(int)
        self._loads, self._writes = {}, []
        if go_on:
            self._go_on([Path(f) for f in ([go_on] if isinstance(go_on, (str, Path)) else go_on)])

    # ---- the store: sums over the cubes, weighted by the distance from a cube's face -------------------------------------------------
    def _blank(self, n: int) -> dict:
        t = self.samples
        return dict(weight=np.zeros((n, 9, t), np.uint16), band=np.zeros((n, 9, t), np.uint16), m7=np.zeros((n, 9, t), bool),
                    wave=np.zeros((n, t), np.uint8), rise=np.zeros((n, t), np.float32), rise_weight=np.zeros((n, t), np.float32))

    def _enter(self, k: int) -> None:
        new = np.flatnonzero((self.first <= k) & (self.last >= k) & ~self.never)
        new = np.setdiff1d(new, self.active)
        self.active = np.r_[self.active, new]
        blank = self._blank(len(new))
        self.store = {n: np.concatenate([self.store[n], blank[n]]) for n in blank}

    def _leave(self, k: int) -> None:
        over = self.last[self.active] <= k
        s, ids = self.store, self.active[over]
        if len(ids):
            w = s["weight"][over]
            p = np.where(w > 0, 1 + (s["band"][over].astype(np.float32) * (253 / 200) / np.maximum(w, 1)).round().clip(0, 253), 0).astype(np.uint8)
            g = s["rise_weight"][over]
            rise = np.where(g > 0, s["rise"][over] / np.maximum(g, 1e-6), np.nan).astype(np.float16)
            d = dict(plan=self.mark, prob=p, m7=np.packbits(s["m7"][over], axis=-1), wave=s["wave"][over], rise=rise,
                     number=self.rays["official_ray"][ids], **{n: self.rays[n][ids] for n in HEAD[:3]})
            self._writes.append(self._writer.submit(self._save, self.out / f"rays_{self.layers[k][0]:+06d}.npz", d))
        self.active = self.active[~over]
        self.store = {n: v[~over] for n, v in s.items()}

    @staticmethod
    def _save(path: Path, d: dict, small: bool = True) -> None:
        part = path.with_suffix(".part.npz")
        (np.savez_compressed if small else np.savez)(part, **d)
        os.replace(part, path)

    def _keep_state(self) -> None:
        """Hand the state to the writer, behind the layer's own file. The next layer works on new arrays, so these stay as they are."""
        note = dict(plan=self.mark, next=self.next, layers=len(self.layers), cubes=self.done, cubes_in_all=len(self._flat), failed=list(self.failed),
                    finished=self.next == len(self.layers), z_corners=[z for z, _ in self.layers])

        def keep(active=self.active, store=self.store):
            store = {n: np.packbits(v, axis=-1) if v.dtype == bool else v for n, v in store.items()}
            state = dict(active=active, next=note["next"], plan=self.mark, failed=np.array(note["failed"], int).reshape(-1, 3))
            self._save(self.out / "carry.npz", {**state, **store}, small=False)
            part = self.out / "progress.part"
            part.write_text(json.dumps(note, indent=1))
            os.replace(part, self.out / "progress.json")

        self._writes = [w for w in self._writes if not w.done() or w.result()]                  # raises what went wrong in writing
        self._writes.append(self._writer.submit(keep))

    def _go_on(self, folders: list[Path]) -> None:
        """Take over the state of the earlier run that got farthest (carry.npz is written in one move, after the layer's readings)."""
        found = []
        for folder in folders:
            with np.load(folder / "carry.npz") as f:
                found.append((str(f["plan"]) == self.mark, int(f["next"]), str(folder)))
        fits, self.next, folder = max(found)
        if not fits:
            raise ValueError(f"other rays or other settings in {[str(f) for f in folders]}")
        with np.load(Path(folder, "carry.npz")) as f:
            self.active, self.failed, self.done = f["active"], f["failed"].tolist(), int(self._begin[self.next])
            self.store = {n: (np.unpackbits(f[n], axis=-1, count=self.samples).astype(bool) if n == "m7" else f[n]) for n in self.store}

    # ---- one cube -------------------------------------------------------------------------------------------------------------------
    def _load(self, corner):
        c = [int(x) for x in corner]
        return (self.sources.scan.box(c, self.side), self.sources.sheets.box(c, self.side), self.sources.wave.box([x // 2 - 1 for x in c], self.side // 2 + 3))

    def _ahead(self, at: int) -> None:
        """Start loading the next cubes, over the border of the layer too."""
        for q in self._flat[at:at + 4 * len(self.networks) + 2]:
            if q not in self._loads:
                self._loads[q] = self._loader.submit(self._load, self.layers[q[0]][1][q[1]])

    def _touching(self, corner) -> np.ndarray:
        """Places in the store whose bundles come into the cube."""
        c, reach = np.asarray(corner, np.float32), self.reach[self.active]
        lo, hi = c + self.margin, c + self.side - 1 - self.margin
        o, u = self.o[self.active], self.u[self.active]
        v = np.where(np.abs(u) < 1e-6, 1e-6, u)
        p, q = (lo - reach - o) / v, (hi + reach - o) / v
        a, b = np.minimum(p, q).max(1), np.maximum(p, q).min(1)
        return np.flatnonzero((b > np.maximum(a, 0)) & (a < self.samples - 1))

    def _cube(self, net, corner, boxes) -> None:
        import torch
        import torch.nn.functional as F
        slots = self._touching(corner)
        if not len(slots):
            return
        dev, n, side, half = net.device, self.samples, self.side, self.side // 2 + 2
        scan, sheets, wave = (torch.from_numpy(b).to(dev) for b in boxes)
        band, place = net(scan)
        if self.blocks is not None:
            self.blocks.add(corner, band, place)
        both = torch.stack([band, place])[None]
        t = torch.arange(n, device=dev, dtype=torch.float32)[None, None, :, None]
        lo = torch.tensor([float(c) for c in corner], device=dev)
        lo2 = torch.tensor([int(c) // 2 - 1 for c in corner], device=dev)
        got, turn, up, down = [], 0.0, 0.0, 0.0
        for c in range(0, len(slots), 400):
            s = slots[c:c + 400]
            r = self.active[s]
            to = lambda a: torch.from_numpy(a).to(dev)
            p = to(self.o[r])[:, None, None] + t * to(self.u[r])[:, None, None] + to(self.offsets[r])[:, :, None] - lo
            face = torch.minimum(p, side - 1 - p).amin(-1)
            ok = face >= self.margin
            if not bool(ok.any()):
                continue
            v = F.grid_sample(both, (p / (side - 1) * 2 - 1).flip(-1)[None], mode="bilinear", padding_mode="border", align_corners=True)[0]
            w = face.clamp(0, 40).round()
            q = p[ok].round().long()
            at = torch.nonzero(ok.reshape(-1))[:, 0]
            line = to(s)[at // (9 * n)] * (9 * n) + at % (9 * n)
            mid = ok[:, 4]
            h = (((p[:, 4][mid] + lo) / 2 - 0.25).round().long() - lo2).clamp(0, half)
            at = torch.nonzero(mid.reshape(-1))[:, 0]
            one = to(s)[at // n] * n + at % n
            pair = mid[:, 1:] & mid[:, :-1]
            rise = (v[1][:, 4, 1:] - v[1][:, 4, :-1])[pair]
            at = torch.nonzero(pair.reshape(-1))[:, 0]
            two = to(s)[at // (n - 1)] * n + at % (n - 1)
            turn += float(rise.sum())
            far = (v[1][:, 4, 8:] - v[1][:, 4, :-8])[mid[:, 8:] & mid[:, :-8]] / 8
            up, down = up + float(far.clamp(min=0).sum()), down - float(far.clamp(max=0).sum())
            got.append([x.cpu().numpy() for x in (
                line, w[ok].to(torch.int32), (v[0][ok] * w[ok] * 200).round().to(torch.int32), sheets[q[:, 0], q[:, 1], q[:, 2]] > 0,
                one, wave[h[:, 0], h[:, 1], h[:, 2]], two, rise, w[:, 4, 1:][pair])])
        sign = 1.0 if turn >= 0 else -1.0                                                       # v3's wraps may count inward in this cube
        flat = {k: a.reshape(-1) for k, a in self.store.items()}
        with self._lock:
            self.notes.append((*map(int, corner), len(slots), max(up, down), min(up, down)))
            for line, w, b, m, one, cos, two, rise, g in got:
                flat["weight"][line] += w.astype(np.uint16)
                flat["band"][line] += b.astype(np.uint16)
                flat["m7"][line] = m
                flat["wave"][one] = cos
                flat["rise"][two] += sign * rise * g
                flat["rise_weight"][two] += g

    def _works(self, net) -> bool:
        """Can this card still compute a cube that every card can?"""
        import torch
        try:
            cube = np.random.default_rng(0).integers(60, 200, (self.side,) * 3, np.uint8)
            return all(bool(torch.isfinite(v).all()) for v in net(torch.from_numpy(cube).to(net.device)))
        except Exception:
            return False

    # ---- the way through the volume --------------------------------------------------------------------------------------------------
    def _layer(self, k: int) -> None:
        jobs, corners, begin = deque(range(len(self.layers[k][1]))), self.layers[k][1], self._begin[k]

        def work(net):
            while True:
                with self._lock:
                    if not jobs:
                        return
                    i = jobs.popleft()
                    self._ahead(begin + i)
                    boxes = self._loads.pop((k, i))
                for attempt in range(3):
                    try:
                        self._cube(net, corners[i], boxes.result())
                        break
                    except Exception as e:                                                      # a cube that fails three times is named, the rest goes on
                        self.say(f"cube {corners[i].tolist()} failed ({type(e).__name__}: {str(e)[:200]})")
                        if attempt == 2:
                            traceback.print_exc()
                            if not self._works(net):                                            # not the cube but the card: another one gets it
                                with self._lock:
                                    jobs.append(i)
                                    self.networks = [n for n in self.networks if n is not net]
                                self.say(f"{net.device} computes nothing any more and is left out; cards left: {len(self.networks)}")
                                return
                            self.failed.append(corners[i].tolist())
                            if len(self.failed) > 12 and len(self.failed) > 0.25 * self.done:   # not a bad cube but a bad run
                                self.broken = True
                                jobs.clear()
                        else:
                            boxes = self._loader.submit(self._load, corners[i])
                with self._lock:
                    self.done += 1

        if self.keep:
            shape = getattr(self.sources.scan, "shape", None) or (corners.max(0) + 2 * self.side).tolist()
            self.blocks = Blocks(self.out / f"cubes_{self.layers[k][0]:+06d}.zarr.zip", shape, self.stride, (self.side - self.stride) // 2)
        while jobs and self.networks:                                                           # again if a card has given its cube back
            crew = [threading.Thread(target=work, args=(n,)) for n in self.networks]
            [c.start() for c in crew]
            [c.join() for c in crew]
        self._loads = {q: v for q, v in self._loads.items() if q[0] > k}
        if self.keep:
            self.blocks.close()
        table = self.out / "cubes.csv"
        text = "" if table.exists() else "z,y,x,rays,rises,falls\n"
        with open(table, "a", encoding="utf-8") as f:
            f.write(text + "".join("%d,%d,%d,%d,%.2f,%.2f\n" % n for n in sorted(self.notes)))
        self.notes = []
        if self.broken or jobs:
            raise RuntimeError(f"{len(self.failed)} cubes failed, {len(jobs)} have no card left; the state before layer {k + 1} is kept")

    def run(self) -> bool:
        pace, spent, cubes = 0.0, 0.0, 0
        self.say(f"{len(self.o)} rays, {len(self._flat)} cubes in {len(self.layers)} layers; {self.next} layers done before")
        for n, k in enumerate(range(self.next, len(self.layers))):
            size = len(self.layers[k][1])
            late = self.hours is not None and time.time() - self.start + 1.1 * pace * size + 120 > self.hours * 3600
            if late or (self.most is not None and n >= self.most):
                break
            t = time.time()
            self._enter(k)
            self._layer(k)
            self._leave(k)
            self.next = k + 1
            self._keep_state()
            spent, cubes = spent + time.time() - t, cubes + size
            pace = spent / max(cubes, 1)
            self.say(f"[{time.time() - self.start:6.0f} s] layer {k + 1} of {len(self.layers)} (z {self.layers[k][0]}): {size} cubes, "
                     f"{pace:.2f} s a cube, {len(self.active)} rays go on, {self.done} of {len(self._flat)} cubes")
            if self.after:
                self.after()
        for w in self._writes:
            w.result()
        return self.next == len(self.layers)
