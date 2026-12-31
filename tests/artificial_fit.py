"""A small invented fit: 44 turns, 15 voxels apart, bent by a gentle random flow, heights 1000 to 1800. No download, no scroll."""
import math

import numpy as np

from crossdate.fit.model import SpiralMap

AXIS = [(0.0, 3000.0, 3100.0), (3000.0, 3040.0, 3060.0)]


def arrays(turns=44, dr=15.0, bend=0.0015, seed=0, lift=0.0):
    rng = np.random.default_rng(seed)
    cells = lambda rings, per: np.array([1] + [per * r for r in range(1, rings)])
    coarse, fine = cells(8, 6), cells(14, 6)
    index = np.r_[0, np.cumsum([24 + 3 * w for w in range(turns)])].astype(np.float32)
    d = {"dr_per_winding_logit": np.float32(math.log(math.expm1(dr - 2.5)) / 12), "linear_logits": np.zeros((9, 2, 2), np.float32),
         "gap_expander_params.winding_first_logit_idx": index, "z_begin": 1000, "z_end": 1800,
         "gap_expander_params.logits": rng.normal(0, 2e-5, (1, 1, 24, int(index[-1]))).astype(np.float32)}
    for name, n, rows, c, s in (("flow_field.flows.0", coarse, 9, "_lr_num_phi", "_lr_offsets"), ("flow_field.flows.1", fine, 30, "_hr_num_phi", "_hr_offsets")):
        d["flow_field." + c], d["flow_field." + s] = n, np.r_[0, np.cumsum(n)]
        d[name] = rng.normal(0, bend, (2, 3, rows, int(n.sum()))).astype(np.float32)
    d["flow_field.flows.0"][:, 0] += lift                                     # the same way up everywhere: heights in fit and scan differ
    return d


def fit(**keys):
    return SpiralMap(arrays(**keys), AXIS)


def shifted(first, ni, z0, nk, blocks, turns=90, step=96.0):
    """Places of turns that lie `add` windings farther out in blocks of (from winding, turns, heights, add)"""
    from crossdate.fit.parent import Turns
    v = np.zeros((ni, turns, nk), np.float32)
    a, z = (np.arange(turns) + 0.5) / turns, z0 + step * np.arange(nk)
    for winding, turn, height, add in blocks:
        v[winding - first:] += (((a > turn[0]) & (a < turn[1]))[:, None] & ((z > height[0]) & (z < height[1]))[None]) * np.float32(add)
    return Turns(v, np.ones_like(v), first, z0, step)


def rays(fit, n=2500, first=12.0, last=40.0, wrong=0.03, scatter=1.0, seed=1):
    """Straight lines outwards from near the axis, with the places where they cross the fit's turns and a running number; `wrong` of
    the steps skip a sheet or count one twice, the places are off by `scatter` voxels."""
    rng = np.random.default_rng(seed)
    th, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(1020, 1780, n)
    start = first + rng.uniform(0, 8, n)
    u = np.stack([rng.normal(0, 0.05, n), np.sin(th), np.cos(th)], 1)
    u /= np.linalg.norm(u, axis=1)[:, None]
    o = np.concatenate([z[:, None], fit.centre(z)], 1) + (start * fit.dr)[:, None] * u
    t = np.linspace(0, 18 * fit.dr, 72)
    p = o[:, None] + t[None, :, None] * u[:, None]
    w, a = (v.reshape(n, -1) for v in fit.number(fit.to_spiral(p.reshape(-1, 3))))
    count = w[:, :1] + np.concatenate([np.zeros((n, 1)), np.cumsum(np.diff(w + a, axis=1) - ((np.diff(a, axis=1) + 0.5) % 1 - 0.5), 1)], 1)
    off, tt, level, keep = [0], [], [], []
    for i in range(n):
        c = np.maximum.accumulate(count[i]) + 1e-9 * np.arange(len(t))
        q = np.arange(math.ceil(c[0]), math.floor(min(c[-1], last)) + 1)
        if len(q) < 4:
            continue
        tt.append(np.sort(np.interp(q, c, t) + rng.normal(0, scatter, len(q))))
        level.append(np.cumsum(np.r_[0, rng.choice([0, 1, 2], len(q) - 1, p=[wrong / 2, 1 - wrong, wrong / 2])]))
        off.append(off[-1] + len(q))
        keep.append(i)
    return dict(origin=o[keep].astype(np.float32), step=u[keep].astype(np.float32), offsets=np.array(off), t=np.concatenate(tt).astype(np.float32), level=np.concatenate(level).astype(np.int16))
