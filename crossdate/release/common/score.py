"""Scores of a solution."""
import numpy as np
BANDS = ((60, 78), (78, 92), (92, 108), (108, 140), (64, 130))

def counts(T, number, gaps=((1,), (3, 4, 5, 6, 7)), mask=None):
    ""
    a = T["a"].astype(float); da = np.r_[0, (np.diff(a) + .5) % 1 - .5]; seam = np.cumsum(np.r_[0, np.round(a[:-1] + da[1:] - a[1:])])
    x = number - seam - T["level"]; p, w = T["piece"], T["w"].astype(float); out = []
    for gs in gaps:
        ok, m = [], []
        for g in gs:
            k = np.flatnonzero(p[g:] == p[:-g])
            if mask is not None: k = k[mask[k] & mask[k + g]]
            ok.append(np.abs(x[k + g] - x[k]) < .5); m.append((w[k] + w[k + g]) / 2)
        ok, m = np.concatenate(ok), np.concatenate(m); out.append([(round(100 * float(ok[(m >= lo) & (m < hi)].mean()), 1) if ((m >= lo) & (m < hi)).any() else None) for lo, hi in BANDS])
    return out
