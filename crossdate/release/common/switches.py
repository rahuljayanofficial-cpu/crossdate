"""Solutions that differ by whole turns."""
import itertools, json, time
import numpy as np
import blocks, exact
from circle import NONE, Zone


def clean(f, i, j, rounds=3):
    ""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    f = f.copy(); n = len(f); turned = 0
    for _ in range(rounds):
        e = f[i] == f[j]; c = connected_components(coo_matrix((np.ones(int(e.sum()), np.int8), (i[e], j[e])), shape=(n, n)), directed=False)[1]; size = np.bincount(c); side = np.zeros(len(size), bool); side[c] = f; keep = np.zeros(len(size), bool)
        for s in (False, True):
            if (side == s).any(): keep[np.argmax(np.where(side == s, size, -1))] = True
        small = ~keep[c]
        if not small.any(): break
        f[small] = ~f[small]; turned = turned + int(small.sum())
        if small.mean() < 1e-5: break
    return f, turned


def ladder(N, w, a, i, j, say=print):
    ""
    far = (w > 100) & (w < 116); order = sorted(N, key=lambda k: N[k][far & (N[k] != NONE)].mean()); out = []
    for x, y in zip(order, order[1:]):
        ok = (N[x] != NONE) & (N[y] != NONE); d = np.where(ok, N[y] - N[x], 0); many = int(np.median(d[far & ok]))
        for k in range(1, many + 1):
            f, turned = clean(d >= k, i, j); cut = f[i] != f[j]; at = w[i[cut]]; s = np.floor(a[i[cut]] * 12).astype(int); by = [round(float(np.median(at[s == q])), 1) if (s == q).sum() >= 30 else None for q in range(12)]
            out.append(dict(name=f"{y} over {x}, turn {k}", smaller=x, larger=y, field=f, winding=round(float(np.median(at)), 1) if len(at) else None, by_sector=by)); say(out[-1]["name"], "| winding", out[-1]["winding"], "by sector of 30 degrees", by, "| islands given to the other side", round(100 * turned / len(w), 2), "%")
        if many < 1: say(f"{y} over {x}: no whole turn")
    return order, out


def combine(G, kind, num, part, m, turns, on, N, order, say=print, threads=4, until=None, hops=2, most=5, late=(), run=None):
    ""
    K = len(turns); F = np.array([t["field"] for t in turns]); base = num[:m]; choices = [c for c in itertools.product((False, True), repeat=K) if K <= most or sum(x != y for x, y in zip(c, on)) <= 2]; choices.sort(key=lambda c: (sum(c[k] for k in late), sum(x != y for x, y in zip(c, on))))
    own = kind != 3; sheet = np.flatnonzero(~own); loose = np.zeros(m, bool); raw = np.zeros(len(G.i), bool); e = np.flatnonzero(own)
    for x, y in zip(order, order[1:]): d = np.where((N[x] != NONE) & (N[y] != NONE), N[y] - N[x], 0); raw[e] |= d[G.i[e]] != d[G.j[e]]
    for f in F: raw[e] |= f[G.i[e]] != f[G.j[e]]
    free = np.zeros(G.n, bool); free[G.i[raw]] = True; free[G.j[raw]] = True
    for _ in range(hops): u = free[G.i] | free[G.j]; free[G.i[u]] = True; free[G.j[u]] = True
    free &= ~G.held; e = np.flatnonzero(free[G.i] | free[G.j]); nodes = np.unique(np.concatenate((G.i[e], G.j[e]))); new = np.full(G.n, -1, np.int32); new[nodes] = np.arange(len(nodes), dtype=np.int32); say("turns", K, "choices", len(choices), "| free crossings", round(100 * float(free[:m].mean()), 1), "% of", m, "| edges", len(e))
    def whole(Z, nodes, start, part): n, y, rep = blocks.solve(Z, start, part, threads=threads); return (n, *exact.check(Z, n, y))
    price = lambda r: np.bincount(kind, np.where(r > 0, G.up, G.down).astype(np.float64) * np.abs(r), 4) / 1000; c0 = price(num[G.j] - num[G.i] - G.d); D, cost, done = [], [], []; count = np.maximum(np.bincount(G.i[sheet], minlength=G.n), 1)
    for c in choices:
        if until and time.time() > until: say("no time left for more choices"); break
        t0 = time.time(); shift = np.zeros(G.n, np.int32)
        for f, was, want in zip(F, on, c): shift[:m] += (int(want) - int(was)) * f
        if len(sheet): shift[m:] = np.round(np.bincount(G.i[sheet], shift[G.j[sheet]], G.n) / count).astype(np.int32)[m:]
        n0 = num + shift; n0[G.held] = num[G.held]
        if any(x != y for x, y in zip(c, on)): Z = Zone(G, e, nodes, new, free[nodes], n0[nodes]); n, got, bound = (run or whole)(Z, nodes, n0[nodes].astype(np.int32), part[nodes]); full = n0.copy(); full[nodes] = n; ok = got == bound
        else: full, ok = num, True
        p = price(full[G.j] - full[G.i] - G.d) - c0; p0 = price(n0[G.j] - n0[G.i] - G.d) - c0; D.append((full[:m] - base).astype(np.int8)); done.append(c); cost.append(dict(turns=["on" if x else "off" for x in c], total=round(float(p.sum()), 1), steps=round(float(p[0]), 1), links=round(float(p[1]), 1), ties=round(float(p[2]), 1), v3s_sheets=round(float(p[3]), 1), before_solving=round(float(p0.sum()), 1), proven=ok, moved=round(100 * float((full[:m] != n0[:m]).mean()), 2), seconds=round(time.time() - t0, 1))); say(json.dumps(cost[-1]))
    return np.array(done), np.array(D), cost
