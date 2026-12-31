"""Turns laid through numbered crossings."""
import numpy as np, numba as nb

@nb.njit(cache=True)
def _place(start, order, w, a, z, n0, ni, nj, nk, z0, dz, dr, R, soft):
    P = np.full((ni, nj, nk), np.nan, np.float32); S = np.zeros((ni, nj, nk), np.float32); v, f, dd = np.empty(3000), np.empty(3000), np.empty(3000)
    for n in range(ni):
        for j in range(nj):
            aj = (j + .5) / nj; lat = 2 * np.pi * (n + n0 + aj) * dr; m0 = int(np.ceil(R / (lat / nj)))
            for k in range(nk):
                zk = z0 + k * dz; m = 0
                for dj in range(-m0, m0 + 1):
                    jj, nn = j + dj, n
                    if jj < 0: jj += nj; nn -= 1
                    elif jj >= nj: jj -= nj; nn += 1
                    if nn < 0 or nn >= ni: continue
                    for dk in range(-int(np.ceil(R / dz)), int(np.ceil(R / dz)) + 1):
                        kk = k + dk
                        if kk < 0 or kk >= nk: continue
                        c = (nn * nj + jj) * nk + kk
                        for q in range(start[c], start[c + 1]):
                            i = order[q]; da = a[i] - aj; da -= np.floor(da + .5); d2 = (da * lat) ** 2 + (z[i] - zk) ** 2
                            if d2 < R * R and m < 3000: v[m] = w[i]; f[m] = 1 / (1 + d2 / soft ** 2) ** 2; m += 1
                if m == 0: continue
                o = np.argsort(v[:m]); h = f[:m].sum() / 2; s = 0.
                for q in o:
                    s += f[q]
                    if s >= h: mid = v[q]; break
                s = c_ = 0.
                for q in range(m):
                    if abs(v[q] - mid) < .3: s += f[q] * v[q]; c_ += f[q]
                P[n, j, k] = s / c_; S[n, j, k] = c_
    return P, S

@nb.njit(cache=True)
def _order(P, S, least, gap):
    ""
    ni, nj, nk = P.shape; val, wt, cnt = np.empty(ni), np.empty(ni), np.empty(ni, np.int64); idx = np.empty(ni, np.int64); bad = 0
    for j in range(nj):
        for k in range(nk):
            m = 0; r = 0
            for n in range(ni):
                if S[n, j, k] >= least and not np.isnan(P[n, j, k]): idx[r] = n; r += 1
            for q in range(r):
                val[m] = P[idx[q], j, k] - gap * idx[q]; wt[m] = S[idx[q], j, k]; cnt[m] = 1; m += 1
                while m > 1 and val[m - 2] > val[m - 1]:
                    t = wt[m - 2] + wt[m - 1]; val[m - 2] = (val[m - 2] * wt[m - 2] + val[m - 1] * wt[m - 1]) / t; wt[m - 2] = t; cnt[m - 2] += cnt[m - 1]; m -= 1; bad += 1
            q = 0
            for b in range(m):
                for c in range(cnt[b]): P[idx[q], j, k] = val[b] + gap * idx[q]; q += 1
            for n in range(ni):
                if S[n, j, k] < least: P[n, j, k] = np.nan
    return bad

@nb.njit(cache=True)
def _fill(P, S, across, sweeps):
    ""
    ni, nj, nk = P.shape; X = np.empty((ni, nj, nk), np.float32); know = np.zeros((ni, nj, nk), np.bool_)
    for j in range(nj):
        for k in range(nk):
            last = -1; x0 = 0.
            for n in range(ni):
                if not np.isnan(P[n, j, k]):
                    v = P[n, j, k] - n; know[n, j, k] = True; X[n, j, k] = v
                    for q in range(last + 1, n): X[q, j, k] = v if last < 0 else x0 + (v - x0) * (q - last) / (n - last)
                    last = n; x0 = v
            for q in range(last + 1, ni): X[q, j, k] = x0
    for s in range(sweeps):
        most = 0.
        for n_ in range(ni):
            n = n_ if s % 2 == 0 else ni - 1 - n_
            for j_ in range(nj):
                j = j_ if s % 4 < 2 else nj - 1 - j_
                for k in range(nk):
                    if know[n, j, k]: continue
                    v = f = 0.
                    for dj in (-1, 1):
                        jj, nn = j + dj, n
                        if jj < 0: jj += nj; nn -= 1
                        elif jj >= nj: jj -= nj; nn += 1
                        if 0 <= nn < ni: v += X[nn, jj, k]; f += 1
                    for dk in (-1, 1):
                        if 0 <= k + dk < nk: v += X[n, j, k + dk]; f += 1
                    for dn in (-1, 1):
                        if 0 <= n + dn < ni: v += across * X[n + dn, j, k]; f += across
                    d = v / f - X[n, j, k]; X[n, j, k] += 1.6 * d; most = max(most, abs(d))
        if most < .003: break
    return X, know

class Surface:
    ""
    def __init__(s, place, seen, first, z0, dz): s.place, s.seen, s.first, s.z0, s.dz = place, seen, first, z0, dz
    def lines(s, a, z):
        ""
        ni, nj, nk = s.place.shape; y = np.asarray(a, float) * nj - .5; j = np.floor(y).astype(int); f = y - j; c = np.clip((np.asarray(z, float) - s.z0) / s.dz, 0, nk - 1.001); k = c.astype(int); g = c - k
        def col(jj):
            q = jj % nj; up = (jj >= nj).astype(int) - (jj < 0).astype(int); n = np.arange(ni)[None] + up[:, None]; e = np.clip(n, 0, ni - 1)
            return (1 - g)[:, None] * s.place[e, q[:, None], k[:, None]] + g[:, None] * s.place[e, q[:, None], k[:, None] + 1] + (n - e)
        return (1 - f)[:, None] * col(j) + f[:, None] * col(j + 1)
    def number(s, w, a, z, part=20000):
        ""
        w, a, z = (np.asarray(v, float).ravel() for v in (w, a, z)); o = np.empty(len(w)); ni = len(s.place)
        for q in range(0, len(w), part):
            e = slice(q, q + part); L = s.lines(a[e], z[e]); x = w[e]; i = np.clip((L <= x[:, None]).sum(1) - 1, 0, ni - 2); r = np.arange(len(i)); lo, hi = L[r, i], L[r, i + 1]; o[e] = s.first + i + (x - lo) / np.maximum(hi - lo, .02)
        return o

def lay(T, num, first, last, z0, z1, dr, nj=360, dz=24., R=45., soft=12., least=.05, gap=.15, across=.05, sweeps=150):
    ni = last - first + 1; nk = int(np.ceil((z1 - z0) / dz)) + 1; n = num - first; ok = np.flatnonzero((n >= 0) & (n < ni)); j = np.minimum((T["a"][ok] * nj).astype(np.int64), nj - 1); k = np.clip(np.round((T["z"][ok] - z0) / dz), 0, nk - 1).astype(np.int64)
    c = (n[ok].astype(np.int64) * nj + j) * nk + k; o = np.argsort(c, kind="stable"); start = np.searchsorted(c[o], np.arange(ni * nj * nk + 1))
    P, S = _place(start, ok[o], T["w"].astype(np.float64), T["a"].astype(np.float64), T["z"].astype(np.float64), first, ni, nj, nk, z0, dz, dr, R, soft)
    bad = _order(P, S, least, gap); P -= first; X, know = _fill(P, S, across, sweeps); place = X + (np.arange(ni, dtype=np.float32) + first)[:, None, None]
    return Surface(np.maximum.accumulate(place, 0).astype(np.float32), np.where(know, S, 0).astype(np.float32), first, z0, dz), bad
