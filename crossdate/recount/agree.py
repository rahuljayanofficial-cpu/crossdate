"""Do neighbouring rays count the same? A check of a ray file that needs no hand-counted line.

Two rays that run side by side pass the same sheets. The difference of their numbers may be anything, but it has to stay the same along
the stretch that they have in common; where it changes by half a turn or more, one of the two is wrong."""
from __future__ import annotations

import numpy as np

from . import rays as R

SPANS = ((1, 1), (2, 2), (3, 7), (8, 99))


def pairs(d: dict, apart: float = 15.6, layer: float = 100.0):
    """Every pair of rays (or pieces) of which one comes within `apart` voxels of a crossing of the other, seen from both sides:
    ray, the steps it has in common with its neighbour, and by how much the difference of their numbers changes on that stretch."""
    from scipy.spatial import cKDTree
    o, u, off = d["ray_origin_zyx"], d["ray_step_zyx"], np.asarray(d["crossing_offsets"], np.int64)
    t, v, n = d["crossing_t"].astype(float), d["crossing_level"].astype(float), len(d["ray_origin_zyx"])
    x = R.points(d)
    own = np.repeat(np.arange(n), np.diff(off))
    order = np.argsort(x[:, 0], kind="stable")
    z, key, reach = x[order, 0], own * 1000.0 + t, 1.3 * apart
    ids, change, number = [], [], []
    for a in np.arange(z[0], z[-1] + 1, layer) if len(z) else ():
        p = order[np.searchsorted(z, a - reach):np.searchsorted(z, a + layer + reach)]
        if len(p) < 2:
            continue
        q = p[cKDTree(x[p]).query_pairs(reach, output_type="ndarray")]
        q = np.concatenate([q, q[:, ::-1]])
        q = q[(own[q[:, 0]] != own[q[:, 1]]) & (x[q[:, 0], 0] >= a) & (x[q[:, 0], 0] < a + layer)]
        g = np.unique(q[:, 0] * n + own[q[:, 1]])                                               # a crossing of one ray, and another ray
        c, b = g // n, g % n
        away = x[c] - o[b]
        s = (away * u[b]).sum(1)
        near = np.linalg.norm(away - s[:, None] * u[b], axis=1) <= apart
        ok = near & (s >= t[off[b]]) & (s <= t[off[b + 1] - 1])
        c, b, s = c[ok], b[ok], s[ok]
        ids.append(own[c] * n + b)
        change.append(v[c] - np.interp(b * 1000.0 + s, key, v))
        number.append(v[c])
    if not ids or not sum(map(len, ids)):
        return np.zeros(0, int), np.zeros(0), np.zeros(0)
    ids, change, number = (np.concatenate(k) for k in (ids, change, number))
    order = np.argsort(ids, kind="stable")
    ids, change, number = ids[order], change[order], number[order]
    which, at = np.unique(ids, return_index=True)
    spread = lambda a: np.maximum.reduceat(a, at) - np.minimum.reduceat(a, at)
    return which // n, spread(number), spread(change)


def contradictions(d: dict, bands=((60, 64), (64, 76), (76, 88), (88, 100), (100, 116), (116, 130), (64, 130)), **k) -> dict:
    """By turn (the one a ray was drawn for) and steps in common: [pairs, pairs that contradict each other]."""
    ray, steps, change = pairs(d, **k)
    turn, bad = d["seed_winding"][ray], change >= 0.5
    return {f"{a}-{b - 1}": {f"{p}-{q}" if p < q else f"{p}": [int((s := (turn >= a) & (turn < b) & (steps >= p) & (steps <= q)).sum()), int((bad & s).sum())]
                             for p, q in SPANS} for a, b in bands}


def table(c: dict) -> str:
    """As plain text."""
    out = [f"{'turns':>10} " + " ".join(f"{('steps ' + k):>12} {'differ':>7}" for k in next(iter(c.values())))]
    return "\n".join(out + [f"{b:>10} " + " ".join(f"{n:>12,} {100 * w / max(n, 1):>6.1f}%" for n, w in e.values()) for b, e in c.items()])
