"""The rule: count sheets along a ray with two models and keep the steps on which everything agrees.

What is read along a ray is a bundle of nine parallel lines, the ray itself (line 4) and eight beside it, 0.15 mm apart.

- A sheet of a model is a run of samples over the model's threshold; its place is the middle of the run.
- A sheet is common when both models see it at the same place.
- A step from one common sheet to the next is sure when neither model has another sheet in between, v3's own wrap position rises
  by about one, and a further witness agrees: the lasagna cosine counts one wave there, or the eight lines beside say one as well.
- Sure steps in a row make a piece. At an unsure step the ray is cut: what a piece says, it says about its own sheets only.

The thresholds were set on hand-counted lines outside of the heights that are used for judging (`Rule`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_K = 1000.0                                                 # ray * _K + place: one sorted key for all rays; a ray is shorter than that


@dataclass(frozen=True)
class Rule:
    band: float = 0.4                                       # v3 sees a sheet where its probability is over this
    apart: float = 6.0                                      # voxels between the two models' middles of one sheet
    phase: float = 0.35                                     # v3's wrap position rises by 1 +- this
    wave: float = 0.5                                       # the cosine counts 1 +- this
    beside: float = 0.9                                     # or this share of the counts on the lines beside says one,
    beside_least: int = 4                                   # with at least so many counts
    steps: int = 3                                          # fewest steps of a piece


def sheets(on: np.ndarray, seen: np.ndarray | None = None):
    """Runs of True in on [lines, samples], holes of one sample closed: line, middle, width. With `seen` only whole ones: a sheet that is
    cut off by the end of the ray or of the computed cubes has no middle."""
    a = on.copy()
    a[:, 1:-1] |= on[:, :-2] & on[:, 2:]
    edge = np.zeros((len(a), 1), np.int8)
    d = np.diff(np.concatenate([edge, a.astype(np.int8), edge], 1), axis=1)
    line, first = np.nonzero(d == 1)
    last = np.nonzero(d == -1)[1] - 1
    if seen is not None:
        k = (first > 0) & (last < on.shape[1] - 1)
        k &= seen[line, np.maximum(first - 1, 0)] & seen[line, np.minimum(last + 1, on.shape[1] - 1)]
        line, first, last = line[k], first[k], last[k]
    return line, (first + last) / 2.0, last - first + 1


def _nearest(a, b):
    j = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
    return j - (np.abs(a - b[j - 1]) <= np.abs(a - b[j]))


def common(line_a, t_a, line_b, t_b, apart: float):
    """Pairs of sheets that are each other's nearest and at most `apart` voxels from each other: indices into a and into b."""
    a, b = line_a * _K + t_a, line_b * _K + t_b
    if len(a) < 2 or len(b) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    j, i = _nearest(a, b), _nearest(b, a)
    k = np.flatnonzero((i[j] == np.arange(len(a))) & (np.abs(a - b[j]) <= apart))
    return k, j[k]


class _Line:
    """All sheets of one model on one line of every bundle, ready to count between two places."""

    def __init__(self, on, seen):
        line, t, _ = sheets(on)
        n = len(on)
        self.key, self.first, self.last = line * _K + t, np.full(n, np.inf), np.full(n, -np.inf)
        np.minimum.at(self.first, line, t)
        np.maximum.at(self.last, line, t)
        self.unseen = np.cumsum(~seen, 1, dtype=np.int32)

    def between(self, ray, a, b):
        """How many sheets farther along b is than a; NaN where the line doesn't say."""
        if len(self.key) < 2:
            return np.full(len(ray), np.nan)
        v = np.interp(np.r_[ray * _K + a, ray * _K + b], self.key, np.arange(len(self.key)))
        ok = (a >= self.first[ray]) & (b <= self.last[ray]) & (self.unseen[ray, np.ceil(b).astype(int)] == self.unseen[ray, a.astype(int)])
        return np.where(ok, v[len(ray):] - v[:len(ray)], np.nan)


def waves(cos: np.ndarray, ray, a, b, prominence: float = 20.0) -> np.ndarray:
    """Waves of the lasagna cosine (uint8 [rays, samples]) between two places of a ray; NaN where it doesn't say."""
    from scipy.signal import find_peaks
    key, first, last = [], np.full(len(cos), np.inf), np.full(len(cos), -np.inf)
    for i, x in enumerate(cos):
        p = find_peaks(x.astype(np.float32), prominence=prominence)[0]
        if len(p) > 1:
            key.append(i * _K + p)
            first[i], last[i] = p[0], p[-1]
    if not key:
        return np.full(len(ray), np.nan)
    key = np.concatenate(key)
    v = np.interp(np.r_[ray * _K + a, ray * _K + b], key, np.arange(len(key)))
    return np.where((a >= first[ray]) & (b <= last[ray]), v[len(ray):] - v[:len(ray)], np.nan)


def steps(prob, seen, m7, cos, rise, rule: Rule = Rule()) -> dict:
    """Every step from one common sheet of the middle line to the next.

    prob [rays, 9, samples] v3's probability 0..1, seen the same shape: v3 was computed there and m7 read; m7 the same shape, bool;
    cos uint8 [rays, samples] the lasagna cosine; rise [rays, samples] v3's wrap position from a sample to the next, 0 where unknown.
    Returns arrays of one length: ray, a, b (places), v3, m7 (sheets counted), beside, beside_one (counts of the lines beside, and how
    many of them say the same as v3), phase (rise of v3's wrap position), wave (waves of the cosine)."""
    on = (prob > rule.band) & seen
    r3, t3, _ = sheets(on[:, 4], seen[:, 4])
    r7, t7, _ = sheets(m7[:, 4], seen[:, 4])
    i, j = common(r3, t3, r7, t7, rule.apart)
    r, t = r3[i], (t3[i] + t7[j]) / 2
    q = np.flatnonzero(r[1:] == r[:-1])
    ray, a, b = r[q], t[q], t[q + 1]
    d3, d7 = i[q + 1] - i[q], j[q + 1] - j[q]
    unseen = np.cumsum(~seen[:, 4], 1, dtype=np.int32)
    whole = unseen[ray, np.ceil(b).astype(int)] == unseen[ray, a.astype(int)]
    n, same = np.zeros(len(q), int), np.zeros(len(q), int)
    for k in (0, 1, 2, 3, 5, 6, 7, 8):
        for x in (on[:, k], m7[:, k]):
            e = _Line(x, seen[:, k]).between(ray, a, b)
            f = np.isfinite(e)
            n += f
            same += f & (np.abs(np.where(f, e, 0) - d3) < 0.5)
    w = np.concatenate([np.zeros((len(rise), 1)), np.cumsum(rise, 1, dtype=np.float64)], 1)
    at = lambda x: w[ray, np.floor(x).astype(int)] * (1 - x % 1) + w[ray, np.ceil(x).astype(int)] * (x % 1)
    return dict(ray=ray, a=a, b=b, v3=np.where(whole, d3, 99), m7=d7, beside=n, beside_one=same, phase=at(b) - at(a), wave=waves(cos, ray, a, b))


def sure(st: dict, rule: Rule = Rule()):
    """Which steps are sure, and which of them both further witnesses confirm."""
    side = (st["beside"] >= rule.beside_least) & (st["beside_one"] >= rule.beside * st["beside"])
    wave = np.abs(np.nan_to_num(st["wave"], nan=9.0) - 1) < rule.wave
    ok = (st["v3"] == 1) & (st["m7"] == 1) & (np.abs(st["phase"] - 1) < rule.phase) & (side | wave)
    return ok, ok & side & wave


def pieces(st: dict, rule: Rule = Rule()) -> dict:
    """Sure steps in a row: ray, offsets, t, level (0, 1, 2 ... outward) and a confidence, 0.91 to 1 by the share of steps that both
    further witnesses confirm."""
    ok, both = sure(st, rule)
    k = np.flatnonzero(ok)
    if not len(k):
        return dict(ray=np.zeros(0, int), offsets=np.zeros(1, int), t=np.zeros(0), level=np.zeros(0, int), confidence=np.zeros(0))
    new = np.r_[True, (np.diff(k) != 1) | (st["ray"][k[1:]] != st["ray"][k[:-1]]) | (st["a"][k[1:]] != st["b"][k[:-1]])]
    group = np.cumsum(new) - 1
    n, first = np.bincount(group), np.flatnonzero(new)
    keep = np.flatnonzero(n >= rule.steps)
    m = n[keep] + 1
    off = np.r_[0, np.cumsum(m)]
    start = np.repeat(first[keep], m)
    level = np.arange(off[-1]) - np.repeat(off[:-1], m)
    t = np.where(level == 0, st["a"][k[start]], st["b"][k[start + np.maximum(level - 1, 0)]])
    return dict(ray=st["ray"][k[first[keep]]], offsets=off, t=t, level=level, confidence=0.91 + 0.09 * (np.bincount(group, both[k]) / n)[keep])


def plain(prob, rise, have, least: int = 4) -> list:
    """v3's own count along one ray, nothing asked of anyone else.

    prob [samples], rise [samples - 1] of its wrap position, have [samples - 1]: that rise was computed. A crossing is a passage of the
    next whole number inside a stretch without a hole, as in the team's exporter of rays; the wrap position is shifted so that v3's
    sheets sit on whole numbers, as in v3's own inference. Returns [(places, numbers), ...], one per stretch with `least` crossings."""
    e = np.flatnonzero(np.diff(np.r_[0, have.astype(np.int8), 0]))
    out = []
    for a, z in zip(e[::2], e[1::2]):
        h = np.r_[0.0, np.cumsum(rise[a:z], dtype=float)]
        v = prob[a:z + 1]
        k = v > 0.5
        if not k.any():
            continue
        h -= np.angle((v[k] * np.exp(2j * np.pi * h[k])).sum()) / (2 * np.pi)
        h = np.maximum.accumulate(h)
        n = np.arange(np.ceil(h[0]), np.floor(h[-1]) + 1)
        if len(n) >= least:
            out.append((a + np.interp(n, h + np.arange(len(h)) * 1e-7, np.arange(len(h))), n.astype(int)))
    return out
