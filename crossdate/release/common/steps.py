"""Best-seen heights first."""
import time
import numpy as np
import blocks, exact

SCALE = 1000


class Piece:
    ""
    def __init__(self, G, edges, nodes, new, held, n):
        self.n = len(nodes); self.i, self.j = new[G.i[edges]], new[G.j[edges]]; self.d, self.up, self.down = G.d[edges], G.up[edges], G.down[edges]; self.held = held[nodes]; self.fixed = np.flatnonzero(self.held); self.value = n[nodes[self.fixed]]

    cost = blocks.Part.cost


def tied(g):
    ""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    c = connected_components(coo_matrix((np.ones(len(g.i), np.int8), (g.i, g.j)), shape=(g.n, g.n)), directed=False)[1]; ok = np.zeros(c.max() + 1, bool); ok[c[g.fixed]] = True; return ok[c]


def solve(G, m, z, bands, start, part, say=lambda *a: None, threads=2):
    t0 = time.time(); n = start.astype(np.int32).copy(); v = blocks.value_of(G); n[G.held] = v[G.held]; held = G.held.copy(); out = []; assert len(z) == m
    for k, (lo, hi, *hold) in enumerate(bands):
        a, b = hold or (lo, hi)
        inside = np.ones(G.n, bool); inside[:m] = (z >= lo) & (z < hi); e = np.flatnonzero(inside[G.i] & inside[G.j] & ~(held[G.i] & held[G.j]))
        if not len(e): out.append(dict(low=lo, high=hi, solved=0, cost=0., bound=0., proven=True, seconds=0.)); continue
        t = time.time(); mark = np.zeros(G.n, bool); mark[G.i[e]] = True; mark[G.j[e]] = True; nodes = np.flatnonzero(mark); new = np.full(G.n, -1, np.int32); new[nodes] = np.arange(len(nodes), dtype=np.int32); g = Piece(G, e, nodes, new, held, n); del mark, new, e, inside
        x, y, rep = blocks.solve(g, n[nodes], part[nodes], say, threads); c, low = exact.check(g, x, y); n[nodes] = x; free = int((~g.held[:np.searchsorted(nodes, m)]).sum())
        if k + 1 < len(bands): keep = nodes[tied(g)]; keep = keep[keep < m]; held[keep[(z[keep] >= a) & (z[keep] < b)]] = True
        out.append(dict(low=lo, high=hi, **(dict(hold=[a, b]) if hold else {}), solved=free, held=int(held[:m].sum()), cost=c, bound=low, proven=c == low, seconds=round(time.time() - t, 1))); say("step", k + 1, out[-1], "proven" if c == low else "NOT PROVEN"); del g, x, y
    c = G.cost(n) / SCALE; gap = sum(s["cost"] - s["bound"] for s in out); return n, dict(steps=out, cost=c, bound=round(c - gap, 3), proven=all(s["proven"] for s in out), seconds=round(time.time() - t0, 1))


def zones(m, z, bands, threads=4):
    ""
    def run(Z, nodes, start, part):
        k = int(np.searchsorted(nodes, m)); n, rep = solve(Z, k, z[nodes[:k]], bands, start, part, threads=threads); return n, rep["cost"], rep["cost"] if rep["proven"] else rep["bound"]
    return run


def read(text):
    ""
    return [tuple(float(x) for x in s.replace(">", " ").split()) for s in text.split("|")]
