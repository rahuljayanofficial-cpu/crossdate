"""Graphs of turn numbers and their minimum cuts."""
import time
import numpy as np

SCALE = 1000


class Graph:
    def __init__(self, g):
        i, j, d = g["i"].astype(np.int32, copy=False), g["j"].astype(np.int32, copy=False), g["d"].astype(np.int8 if np.abs(g["d"]).max() < 127 else np.int32, copy=False)
        self.n = int(g["nodes"]) if "nodes" in g else int(max(i.max(), j.max())) + 1
        self.i, self.j, self.d = i, j, d
        self.up, self.down = (np.round(g[k].astype(np.float64) * SCALE).astype(np.int32) for k in ("up", "down"))
        self.held = np.zeros(self.n, bool); self.held[g["fixed"]] = True
        self.fixed, self.value = g["fixed"], g["value"].astype(np.int32)

    def cost(self, n):
        r = n[self.j] - n[self.i] - self.d
        return int((np.where(r > 0, self.up, self.down).astype(np.int64) * np.abs(r)).sum())

    def move(self, n, sign):
        ""
        r = n[self.j] - n[self.i] - self.d
        k = r != 0
        s = np.where(r[k] > 0, self.up[k], -self.down[k]).astype(np.int64) * sign
        price = (np.bincount(self.j[k], s, self.n) - np.bincount(self.i[k], s, self.n)).round().astype(np.int64)
        k = np.flatnonzero(~k); i, j = self.i[k], self.j[k]; a, b = (self.up[k], self.down[k]) if sign > 0 else (self.down[k], self.up[k])
        hi, hj = self.held[i], self.held[j]
        price += np.bincount(j[hi & ~hj], a[hi & ~hj], self.n).astype(np.int64) + np.bincount(i[hj & ~hi], b[hj & ~hi], self.n).astype(np.int64)
        k = ~hi & ~hj
        price[self.held] = 0
        return price, i[k], j[k], a[k], b[k]


def by_pymaxflow(price, i, j, a, b):
    import maxflow
    t0 = time.time(); g = maxflow.GraphInt(len(price), len(i)); v = g.add_nodes(len(price)); g.add_edges(i, j, a, b); g.add_grid_tedges(v, np.maximum(price, 0).astype(np.int32), np.maximum(-price, 0).astype(np.int32)); t1 = time.time(); flow = g.maxflow(); t2 = time.time()
    return g.get_grid_segments(v), int(flow), t1 - t0, t2 - t1


def by_ortools(price, i, j, a, b):
    from ortools.graph.python import max_flow
    t0 = time.time(); n = len(price); f = max_flow.SimpleMaxFlow(); s, t = n, n + 1; up, dn = np.flatnonzero(price > 0), np.flatnonzero(price < 0)
    f.add_arcs_with_capacity(np.r_[i, j, np.full(len(up), s), dn].astype(np.int32), np.r_[j, i, up, np.full(len(dn), t)].astype(np.int32), np.r_[a, b, price[up], -price[dn]].astype(np.int64)); t1 = time.time(); st = f.solve(s, t); t2 = time.time()
    if st != f.OPTIMAL: raise RuntimeError(f"max flow ended with status {st}")
    m = np.zeros(n + 2, bool); m[f.get_sink_side_min_cut()] = True
    return m[:n], int(f.optimal_flow()), t1 - t0, t2 - t1


def descend(G, n, cut=by_pymaxflow, say=print, save=None, seconds=1e9):
    ""
    t0, idle, sign, c, hist, q = time.time(), 0, 1, G.cost(n), [], 0
    while idle < 2 and time.time() - t0 < seconds:
        price, i, j, a, b = G.move(n, sign); m, flow, built, solved = cut(price, i, j, a, b); gain = int(np.maximum(-price, 0).sum()) - flow
        n = n + sign * m.astype(n.dtype); c1 = G.cost(n); assert c - c1 == gain, (c, c1, gain)
        q += 1; hist.append(dict(cut=q, sign=sign, moved=int(m.sum()), cost=c1 / SCALE, gain=gain / SCALE, build=round(built, 1), solve=round(solved, 1), at=round(time.time() - t0))); say(hist[-1]); idle = 0 if gain > 0 else idle + 1; c, sign = c1, -sign
        if save: save(n, hist)
    return n, hist, idle >= 2
