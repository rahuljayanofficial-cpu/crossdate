"""Sheets cut out of v3's band."""
import numpy as np, numba as nb
from scipy.ndimage import gaussian_filter, uniform_filter1d
CUBE, MARGIN, STRIDE, CELL, FAR, LEAST = 256, 24, 160, 4, 42., 150


def tensor(M):
    n = CUBE // 2; h = M.reshape(n, 2, n, 2, n, 2).mean((1, 3, 5), dtype=np.float32); h = gaussian_filter(h, 1., truncate=3.); g = [np.zeros_like(h) for _ in range(3)]
    g[0][1:-1] = h[2:] - h[:-2]; g[1][:, 1:-1] = h[:, 2:] - h[:, :-2]; g[2][:, :, 1:-1] = h[:, :, 2:] - h[:, :, :-2]; out = np.zeros((n, n, n, 6), np.float32)
    for k, (a, b) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
        x = g[a] * g[b]
        for ax in range(3): x = uniform_filter1d(uniform_filter1d(x, 5, ax, mode="constant"), 3, ax, mode="constant")
        out[..., k] = x
    return out


@nb.njit(fastmath=True, cache=True)
def axis_(t):
    a, b, c, d, e, f = t[0], t[1], t[2], t[3], t[4], t[5]
    for _ in range(4):
        A = a * a + b * b + c * c; B = a * b + b * d + c * e; C = a * c + b * e + c * f; D = b * b + d * d + e * e; E = b * c + d * e + e * f; F = c * c + e * e + f * f; s = A + D + F + 1e-30; a, b, c, d, e, f = A / s, B / s, C / s, D / s, E / s, F / s
    if a >= d and a >= f: x, y, z = a, b, c
    elif d >= f: x, y, z = b, d, e
    else: x, y, z = c, e, f
    s = (x * x + y * y + z * z) ** .5 + 1e-30; return x / s, y / s, z / s


@nb.njit(fastmath=True, cache=True)
def at(M, z, y, x):
    a, b, c = int(z + .5), int(y + .5), int(x + .5); return 0 <= a < CUBE and 0 <= b < CUBE and 0 <= c < CUBE and M[a, b, c]


@nb.njit(fastmath=True, cache=True)
def points(M, S):
    n = (CUBE - 2 * MARGIN) // CELL; idx = np.full((n, n, n), -1, np.int32); Q = np.zeros((n * n * n // 2, 3), np.float32); N = np.zeros_like(Q); T = np.zeros(len(Q), np.float32); G = np.full((len(Q), 2), np.inf, np.float32); m = 0
    for i in range(n):
        for j in range(n):
            for k in range(n):
                best = 1e9; bz = by = bx = nz = ny = nx = th = 0.
                for z in range(MARGIN + i * CELL, MARGIN + i * CELL + CELL):
                    for y in range(MARGIN + j * CELL, MARGIN + j * CELL + CELL):
                        for x in range(MARGIN + k * CELL, MARGIN + k * CELL + CELL):
                            if (z + y + x) & 1 or not M[z, y, x]: continue
                            e = (z - MARGIN - i * CELL - 1.5) ** 2 + (y - MARGIN - j * CELL - 1.5) ** 2 + (x - MARGIN - k * CELL - 1.5) ** 2
                            if e >= best: continue
                            u, v, w = axis_(S[z // 2, y // 2, x // 2]); p = q = 0.
                            while p < 12 and at(M, z + (p + .5) * u, y + (p + .5) * v, x + (p + .5) * w): p += .5
                            while q < 12 and at(M, z - (q + .5) * u, y - (q + .5) * v, x - (q + .5) * w): q += .5
                            d = (p - q) / 2
                            if abs(d) > .5: continue
                            best, bz, by, bx, nz, ny, nx, th = e, z + d * u, y + d * v, x + d * w, u, v, w, p + q + 1
                if best < 1e8 and m < len(Q): idx[i, j, k] = m; Q[m, 0], Q[m, 1], Q[m, 2] = bz, by, bx; N[m, 0], N[m, 1], N[m, 2] = nz, ny, nx; T[m] = th; m += 1
    X = np.full((m, 2), -1, np.int32)
    for i in range(m):
        for s in range(2):
            f = 1. if s == 0 else -1.; t = T[i] / 2 + .5
            while t < FAR and at(M, Q[i, 0] + f * t * N[i, 0], Q[i, 1] + f * t * N[i, 1], Q[i, 2] + f * t * N[i, 2]): t += .5
            while t < FAR and not at(M, Q[i, 0] + f * t * N[i, 0], Q[i, 1] + f * t * N[i, 1], Q[i, 2] + f * t * N[i, 2]): t += .5
            if t >= FAR: continue
            e = t
            while e < t + 10 and at(M, Q[i, 0] + f * e * N[i, 0], Q[i, 1] + f * e * N[i, 1], Q[i, 2] + f * e * N[i, 2]): e += .5
            t = (t + e - .5) / 2; G[i, s] = t; pz, py, px = Q[i, 0] + f * t * N[i, 0], Q[i, 1] + f * t * N[i, 1], Q[i, 2] + f * t * N[i, 2]; a, b, c = int((pz + .5 - MARGIN) // CELL), int((py + .5 - MARGIN) // CELL), int((px + .5 - MARGIN) // CELL); near = 4.5 ** 2
            for u in range(max(a - 1, 0), min(a + 2, n)):
                for v in range(max(b - 1, 0), min(b + 2, n)):
                    for w in range(max(c - 1, 0), min(c + 2, n)):
                        j = idx[u, v, w]
                        if j < 0 or j == i: continue
                        d2 = (Q[j, 0] - pz) ** 2 + (Q[j, 1] - py) ** 2 + (Q[j, 2] - px) ** 2
                        if d2 < near and abs(N[i, 0] * N[j, 0] + N[i, 1] * N[j, 1] + N[i, 2] * N[j, 2]) > .7: near = d2; X[i, s] = j
    return idx, Q[:m], N[:m], T[:m], G[:m], X


@nb.njit(fastmath=True, cache=True)
def steps(idx, Q, N, G):
    n = idx.shape[0]; I = np.zeros(len(Q) * 13, np.int32); J = np.zeros_like(I); C = np.zeros(len(I), np.float32); m = 0
    for i in range(n):
        for j in range(n):
            for k in range(n):
                a = idx[i, j, k]
                if a < 0: continue
                for di in range(0, 2):
                    for dj in range(-1, 2):
                        for dk in range(-1, 2):
                            if di == 0 and (dj < 0 or (dj == 0 and dk <= 0)): continue
                            u, v, w = i + di, j + dj, k + dk
                            if u >= n or v < 0 or v >= n or w < 0 or w >= n: continue
                            b = idx[u, v, w]
                            if b < 0: continue
                            z, y, x = Q[b, 0] - Q[a, 0], Q[b, 1] - Q[a, 1], Q[b, 2] - Q[a, 2]; r = (z * z + y * y + x * x) ** .5; c = N[a, 0] * N[b, 0] + N[a, 1] * N[b, 1] + N[a, 2] * N[b, 2]; h = max(abs(z * N[a, 0] + y * N[a, 1] + x * N[a, 2]), abs(z * N[b, 0] + y * N[b, 1] + x * N[b, 2]))
                            if r > 7.5 or abs(c) < .8 or h > 2.2: continue
                            s = 0 if c > 0 else 1; g = 0.
                            for e in range(2):
                                p, q = G[a, e], G[b, e ^ s]
                                if np.isfinite(p) and np.isfinite(q): g += min(abs(p - q), 6.)
                                elif np.isfinite(p) or np.isfinite(q): g += 2.
                            I[m], J[m], C[m] = a, b, h + 3 * (1 - abs(c)) + .15 * g; m += 1
    return I[:m], J[:m], C[:m]


@nb.njit(cache=True)
def root(P, i):
    while P[i] != i: P[i] = P[P[i]]; i = P[i]
    return i


@nb.njit(cache=True)
def join(n, I, J, A, B):
    ""
    P = np.arange(n); head = np.full(n, -1, np.int64); tail = np.full(n, -1, np.int64); cnt = np.zeros(n, np.int64); nxt = np.full(2 * len(A), -1, np.int64); oth = np.zeros(2 * len(A), np.int64); m = 0
    for a, b in zip(A, B):
        for p, q in ((a, b), (b, a)):
            oth[m] = q
            if head[p] < 0: tail[p] = m
            nxt[m] = head[p]; head[p] = m; cnt[p] += 1; m += 1
    no = 0
    for i, j in zip(I, J):
        a, b = root(P, i), root(P, j)
        if a == b: continue
        if cnt[a] > cnt[b]: a, b = b, a
        e = head[a]; bad = False
        while e >= 0:
            if root(P, oth[e]) == b: bad = True; break
            e = nxt[e]
        if bad: no += 1; continue
        P[a] = b
        if head[a] >= 0:
            nxt[tail[a]] = head[b]
            if head[b] < 0: tail[b] = tail[a]
            head[b] = head[a]; cnt[b] += cnt[a]
    for i in range(n): P[i] = root(P, i)
    return P, no


def cube(M, lo, where):
    ""
    idx, Q, N, T, G, X = points(M, tensor(M)); out = dict(n=0, thick=np.percentile(T, (10, 50, 90)) if len(T) else None)
    if len(Q) < LEAST: return out
    thin = T <= 1.8 * np.median(T); I, J, C = steps(idx, Q, N, G); k = thin[I] & thin[J]; I, J, C = I[k], J[k], C[k]; o = np.argsort(C, kind="stable"); A = np.repeat(np.arange(len(Q)), 2); B = X.ravel(); k = B >= 0; A, B = A[k], B[k]; P, no = join(len(Q), I[o].astype(np.int64), J[o].astype(np.int64), A, B.astype(np.int64)); u, L, c = np.unique(P, return_inverse=True, return_counts=True); big = c >= LEAST; new = np.where(big, np.cumsum(big) - 1, -1); L = new[L]; on = np.flatnonzero(L >= 0); q = np.argwhere(idx >= 0)[on] + (np.asarray(lo, np.int64) + MARGIN) // CELL; assert (idx >= 0).sum() == len(Q)
    cell = (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2]; k = (L[A] >= 0) & (L[B] >= 0) & (L[A] != L[B]); a, b = np.minimum(L[A[k]], L[B[k]]), np.maximum(L[A[k]], L[B[k]]); w, m = np.unique(a.astype(np.int64) * 100000 + b, return_counts=True); m_ = m >= 15; out.update(n=int(big.sum()), cell=cell, label=L[on].astype(np.int32), size=c[big], beside=np.stack([w[m_] // 100000, w[m_] % 100000], 1).astype(np.int32), refused=int(no))
    if len(where):
        from scipy.spatial import cKDTree
        x = where - np.asarray(lo); d, i = cKDTree(Q).query(x, k=1, distance_upper_bound=6.); ok = np.isfinite(d); i = np.where(ok, i, 0); deep = np.abs(((x - Q[i]) * N[i]).sum(1)); ok &= deep <= 4; out.update(piece=np.where(ok, L[i], -1).astype(np.int32), gap=np.where(ok, np.minimum(np.nan_to_num(G[i].min(1), posinf=99), 99), 99).astype(np.float32), found=ok)
    return out
