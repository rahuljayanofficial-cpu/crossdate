"""Is a whole turn there all the way round?"""
import json, time
import numpy as np
NONE, WIDE = -9999, 8


class Rays:
    def __init__(self, ray, level, winding, turn, z, rise):
        ""
        lev = level.astype(np.int32); self.same = np.r_[False, (ray[1:] == ray[:-1]) & (np.diff(lev) == 1)]; self.ray = np.r_[0, np.cumsum(ray[1:] != ray[:-1])].astype(np.int32); self.m = len(ray); self.w, self.a, self.z = winding, turn, z
        rho = winding.astype(np.float64) + turn; self.way = np.sign(np.r_[0, np.diff(rho)]).astype(np.int8); known = self.same & np.isfinite(rise); self.C = dict(v3=np.cumsum(np.where(known, np.abs(np.nan_to_num(rise)), 0.).astype(np.float64)), m7=np.cumsum(self.same).astype(np.float64)); self.blind = dict(v3=np.cumsum(self.same & ~known).astype(np.int32), m7=None)
        self.cut = np.cumsum(~self.same).astype(np.int32); self.wind = np.cumsum(np.where(self.same, np.round(np.r_[0, np.diff(turn.astype(np.float64))]), 0)).astype(np.int32); self.sector = np.floor(turn * 12).astype(np.int32); self.zmin = float(np.floor(z.min() / 200) * 200); self.high = np.floor((z - self.zmin) / 200).astype(np.int32); self.cell = np.floor(turn * 24).astype(np.int32) + 24 * self.high; self.cells = 24 * (int(self.high.max()) + 1)

    def nearest(self, n, goal):
        ""
        f = np.abs(n - goal); q = np.flatnonzero((n != NONE) & (f <= 1)); q = q[np.lexsort((f[q], self.ray[q]))]; out = np.full(int(self.ray[-1]) + 1, -1, np.int64)
        if len(q): first = np.r_[True, self.ray[q[1:]] != self.ray[q[:-1]]]; out[self.ray[q[first]]] = q[first]
        return out

    def part(self, n, p, q, who):
        ""
        ok = (p >= 0) & (q >= 0); p, q = np.where(ok, p, 0), np.where(ok, q, 0); s, e = np.minimum(p, q), np.maximum(p, q); T = np.abs(n[e] - n[s] + self.wind[e] - self.wind[s]); ok &= (self.cut[e] == self.cut[s]) & (s != e)
        if self.blind[who] is not None: ok &= self.blind[who][e] == self.blind[who][s]
        return np.where(ok, self.C[who][e] - self.C[who][s] - T, np.nan)

    def place(self, A, d, k, most=210):
        ""
        ok = (A != NONE) & (d != NONE) & (A >= 0) & (A < most); key = self.cell[ok].astype(np.int64) * most + A[ok]; low, up = (np.bincount(key[x], minlength=self.cells * most).reshape(self.cells, most) for x in (d[ok] < k, d[ok] >= k)); inside = np.cumsum(low, 1); outside = up.sum(1)[:, None] - np.cumsum(up, 1); right = inside + outside; v = right.argmax(1); total = np.maximum(low.sum(1) + up.sum(1), 1); best = right.max(1)
        clean = (best >= .9 * total) & (low.sum(1) >= 20) & (up.sum(1) >= 20); return np.where(clean, v + .5, np.nan)

    def each_ray(self, A, B, k=1, inner=3, beside=4, who="v3"):
        ""
        return self.ways(A, B, k, (("", inner, beside),), (who,), None)[""]

    def ways(self, A, B, k=1, zones=(("", 4, 6), ("_wide", 3, 4), ("_near", 2, 3), ("_one", 1, 2)), who=("v3", "m7"), ends=("_ends", 2, 3)):
        ""
        d = np.where((A != NONE) & (B != NONE), B - A, NONE); r = self.place(A, d, k)[self.cell]; out, near = {}, {}
        def at(x):
            if x not in near: near[x] = self.nearest(A, r + x)
            return near[x]
        def cut(i, b, w):
            P = [at(x) for x in (-i - b, -i, i, i + b)]; L, I, Q = (self.part(A, p, q, w) for p, q in zip(P, P[1:])); left, right = np.isfinite(L), np.isfinite(Q)
            return P, I, left, right, np.flatnonzero(np.isfinite(I) & (left | right) & (np.abs(np.nan_to_num(L)) < .5) & (np.abs(np.nan_to_num(Q)) < .5))
        for name, i, b in zones:
            for w in who:
                P, I, _, _, ray = cut(i, b, w); p = P[1][ray]
                if "_at" not in out: out["_at"] = np.percentile(r[p], [5, 50, 95]) if len(p) else np.full(3, np.nan)
                out[name + ("" if w == "v3" else "_" + w)] = np.c_[self.a[p], self.z[p], self.w[p], np.clip(np.round(I[ray]), -9, 9)].astype(np.float32)
        if ends:
            P, I, left, right, ray = cut(*ends[1:], "v3"); q = np.stack([np.where(left, P[0], -1), P[1], P[2], np.where(right, P[3], -1)], 1)[ray]; s, e = q[:, :-1], q[:, 1:]; s, e = np.minimum(s, e), np.maximum(s, e); T = np.where(s >= 0, np.abs(A[e] - A[s] + self.wind[e] - self.wind[s]), -1); out[ends[0]] = np.c_[q, T, np.clip(np.round(I[ray]), -9, 9)].astype(np.int32)
        return out

    def test(self, A, B, k=1, inner=4, beside=6, seed=0):
        ""
        d = np.where((A != NONE) & (B != NONE), B - A, NONE); pos = self.place(A, d, k); r = pos[self.cell]; P = [self.nearest(A, r + x) for x in (-inner - beside, -inner, inner, inner + beside)]; rng = np.random.default_rng(seed); g = np.isfinite(r); near = g & (np.abs(A - r) < 1); R = dict(winding=[round(float(x), 1) for x in np.percentile(self.w[near], [5, 50, 95])] if near.any() else None, places=int(np.isfinite(pos).sum()))
        for who in self.C:
            L, I, Q = (self.part(A, p, q, who) for p, q in zip(P, P[1:])); left, right = np.isfinite(L), np.isfinite(Q); ray = np.flatnonzero(np.isfinite(I) & (left | right) & (np.abs(np.nan_to_num(L)) < .5) & (np.abs(np.nan_to_num(Q)) < .5)); p = P[1][ray]; e = np.round(I[ray]).astype(int); more = e > 0
            if len(ray) < 40: R[who] = dict(rays=int(len(ray))); continue
            s, h = self.sector[p], self.high[p]; i = np.unique(s + 12 * h, return_inverse=True)[1]; S, M = np.bincount(i, more), np.bincount(i); dr = rng.integers(0, len(M), (300, len(M))); lo, hi = np.percentile(100 * S[dr].sum(1) / M[dr].sum(1), [5, 95]); by = lambda q: [[int((q & (s == x)).sum()), round(100 * float(more[q & (s == x)].mean())) if (q & (s == x)).any() else None] for x in range(12)]; every = by(np.ones(len(ray), bool)); have = [x for x in every if x[0] >= 12]; b = (self.z[p] // 1000).astype(int) * 1000
            R[who] = dict(rays=int(len(ray)), fewer=round(100 * float((e < 0).mean()), 1), same=round(100 * float((e == 0).mean()), 1), more=round(100 * float(more.mean()), 1), range=[round(float(lo), 1), round(float(hi), 1)], sectors=[sum(x[1] >= 25 for x in have), len(have)], by_sector=every, by_height={str(x): [int((b == x).sum()), round(100 * float(more[b == x].mean())), by(b == x)] for x in np.unique(b) if (b == x).sum() >= 30})
        return R


def line(name, R):
    f = lambda x: "too few rays" if "more" not in x else f"{x['rays']:6d} | {x['fewer']:3.0f} {x['same']:3.0f} {x['more']:3.0f} ({x['range'][0]:3.0f} to {x['range'][1]:3.0f}) | {x['sectors'][0]:2d} of {x['sectors'][1]:2d} | " + " ".join(f"{v[1]:3.0f}" if v[0] >= 12 else "  ." for v in x["by_sector"])
    return f"{name:46s} | {str(R['winding'] and R['winding'][1]):>5s} | " + f(R["v3"]) + (" || m7 " + (f"{R['m7']['more']:3.0f}" if "more" in R["m7"] else "  -"))


class Zone:
    ""
    def __init__(self, G, edges, nodes, new, free, value):
        self.n = len(nodes); self.i, self.j = new[G.i[edges]], new[G.j[edges]]; self.d, self.up, self.down = G.d[edges], G.up[edges], G.down[edges]; self.held = ~free; self.fixed = np.flatnonzero(self.held); self.value = value[self.fixed]

    def cost(self, n):
        r = n[self.j] - n[self.i] - self.d; return int((np.where(r > 0, self.up, self.down).astype(np.int64) * np.abs(r)).sum())


def forced(G, kind, num, part, m, zones, threads=4, say=print, until=None, run=None):
    ""
    import blocks, exact
    out, cost = {}, {}
    def whole(Z, nodes, start, part): n, y, rep = blocks.solve(Z, start, part, threads=threads); return (n, *exact.check(Z, n, y))
    for N0 in zones:
        free = (num > N0) & (num < N0 + WIDE) & ~G.held; e = np.flatnonzero(free[G.i] | free[G.j]); nodes = np.unique(np.concatenate((G.i[e], G.j[e]))); new = np.full(G.n, -1, np.int32); new[nodes] = np.arange(len(nodes), dtype=np.int32); b = num[nodes]; r0 = num[G.j[e]] - num[G.i[e]] - G.d[e]; price = lambda r: np.bincount(kind[e], np.where(r > 0, G.up[e], G.down[e]).astype(np.float64) * np.abs(r), 4) / 1000; c0 = price(r0)
        for step in (-1, 1):
            if until and time.time() > until: say("no time left for more zones"); return out, cost
            t0 = time.time(); Z = Zone(G, e, nodes, new, free[nodes], b + step * (b >= N0 + WIDE)); n, c, bound = (run or whole)(Z, nodes, (b + step * (b > N0 + WIDE // 2)).astype(np.int32), part[nodes]); r = n[Z.j] - n[Z.i] - Z.d; full = num + step * (num >= N0 + WIDE); full[nodes] = n; name = f"{N0}{'-' if step < 0 else '+'}"; out[name] = (full - num)[:m].astype(np.int8); cost[name] = dict(total=round(float(c - c0.sum()), 1), by_kind=[round(float(x), 1) for x in price(r) - c0], proven=c == bound, crossings=int(free[:m].sum()), seconds=round(time.time() - t0, 1)); say(name, json.dumps(cost[name]))
    return out, cost
