"""How sure is each number: the marks and the curve. Needs numpy and scipy.
    X = marks(n, i, j, d)            n: number of every crossing (NONE: none); links k: crossings i[k] and j[k] lie on one sheet and should satisfy n[j] - n[i] = d[k]
    p = sure(X, z, bands, floor)     z: height of every crossing; bands, floor: from certainty_weights.json; p in 0..1
    w, floor = fit(X, y)             y: 1 where a number is right, 0 where it is wrong"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
CAP, STEPS, FAR, BIG = 20, (0, 1, 3, 7), 13, 1000
NAMES = ["always 1", "log(1 + links), 20 at most", "1 if no link", *(f"root of the share of broken links, averaged {s} times over the linked crossings" for s in STEPS), "links to the nearest broken one / 13", "1 if none within 12", "log(size of the patch held together by unbroken links, 1000 at most) / log(1000)"]


def marks(n, i, j, d, none=-9999):
    n = np.asarray(n, np.int32); N = len(n); ok = (n[i] != none) & (n[j] != none); i, j = i[ok], j[ok]; broken = n[j] - n[i] != d[ok]; many = np.bincount(i, minlength=N) + np.bincount(j, minlength=N); over = 1. / np.maximum(many, 1)
    share = ((np.bincount(i, broken, N) + np.bincount(j, broken, N)) * over).astype(np.float32); M, x = [], share
    for s in range(max(STEPS) + 1):
        if s in STEPS: M.append(np.sqrt(x))
        if s < max(STEPS): x = ((np.bincount(i, x[j], N) + np.bincount(j, x[i], N)) * over).astype(np.float32)          # the mean over the crossings that it is linked to; a crossing without links gets 0
    h = np.where(share > 0, 0, FAR).astype(np.int8)                                                                     # steps from link to link until a crossing with a broken link
    for s in range(1, FAR): at = h == s - 1; new = np.zeros(N, bool); new[i[at[j]]] = True; new[j[at[i]]] = True; h[new & (h > s)] = s
    whole = ~broken; c = connected_components(coo_matrix((np.ones(int(whole.sum()), np.int8), (i[whole], j[whole])), shape=(N, N)), directed=False)[1]; patch = np.bincount(c)[c]      # an island breaks no link, but only the rays hold it
    return np.stack([np.ones(N, np.float32), np.log1p(np.minimum(many, CAP)).astype(np.float32), (many == 0).astype(np.float32), *M, h / np.float32(FAR), (h >= FAR).astype(np.float32), (np.log(np.minimum(patch, BIG)) / np.log(BIG)).astype(np.float32)], 1)


def curve(X, w, floor=0.):
    return floor + (1 - floor) / (1 + np.exp(-(X @ np.asarray(w, np.float64))))                                         # floor: how often a number is right where every mark is bad


def sure(X, z, bands, floor=0.):
    p = np.zeros(len(X))
    for b in bands: q = (z >= b["low"]) & (z < b["high"]); p[q] = curve(X[q], b["weights"], floor)
    return p


def fit(X, y, toward=None, floor=None, pull=30.):
    """weights and floor of the curve (certainty.py) by the largest likelihood, Fisher's steps, halved while they don't help; toward: common weights that a band's own ones are drawn to; floor: given = it stays -> weights, floor"""
    X = X.astype(np.float64); k = X.shape[1]; free = floor is None; at, pull = (np.zeros(k), 1e-3) if toward is None else (toward, pull); w = np.zeros(k) if toward is None else toward.copy(); c = .2 if free else floor
    def loss(w, c): p = np.clip(curve(X, w, c), 1e-12, 1 - 1e-12); return -float(np.where(y > .5, np.log(p), np.log(1 - p)).sum()) + .5 * pull * float(((w - at) ** 2).sum())
    now = loss(w, c)
    for _ in range(200):
        s = 1 / (1 + np.exp(-X @ w)); p = np.clip(c + (1 - c) * s, 1e-12, 1 - 1e-12); J = X * ((1 - c) * s * (1 - s))[:, None]; J = np.c_[J, (1 - s) * c * (1 - c)] if free else J; v = 1 / (p * (1 - p)); G, A = J.T @ ((p - y) * v), (J * v[:, None]).T @ J; G[:k] += pull * (w - at); A[np.arange(k), np.arange(k)] += pull
        d = np.linalg.solve(A + 1e-9 * np.eye(len(G)), G); t = 1.
        while True:
            w2 = w - t * d[:k]; c2 = 1 / (1 + np.exp(-(np.log(c / (1 - c)) - t * d[k]))) if free else c; new = loss(w2, c2)
            if new <= now or t < 1e-6: break
            t /= 2
        done = now - new < 1e-7 * now; w, c, now = (w2, c2, new) if new <= now else (w, c, now)
        if done: break
    return w, c
