"""A big graph solved block by block."""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import exact


def value_of(G):
    v = np.zeros(G.n, np.int32); v[G.fixed] = G.value; return v


class Part:
    ""
    def __init__(self, G, nodes, edges, new, value):
        self.n = len(nodes); self.i, self.j = new[G.i[edges]], new[G.j[edges]]; self.d, self.up, self.down = G.d[edges], G.up[edges], G.down[edges]; self.held = G.held[nodes]; self.fixed = np.flatnonzero(self.held); self.value = value[nodes[self.fixed]]

    def cost(self, n):
        r = n[self.j] - n[self.i] - self.d; return int((np.where(r > 0, self.up, self.down).astype(np.int64) * np.abs(r)).sum())


def solve(G, start, part, say=lambda *a: None, threads=2):
    t0 = time.time(); value = value_of(G); n = start.astype(np.int32).copy(); n[G.held] = value[G.held]; y = np.zeros(len(G.i), np.int32); part = np.unique(part, return_inverse=True)[1].astype(np.int16); rounds = []

    def one(p):
        t = time.time(); nodes = np.flatnonzero(part == p); new = np.full(G.n, -1, np.int32); new[nodes] = np.arange(len(nodes), dtype=np.int32); edges = np.flatnonzero(where == p)
        if not len(edges): return dict(crossings=len(nodes), start=0., cost=0., work=[0] * 4, seconds=0.)
        g = Part(G, nodes, edges, new, value); del new
        m, f, rep = exact.solve(g, n[nodes], flow=y[edges]); assert rep["up"]["done"] and rep["down"]["done"]; n[nodes] = m; y[edges] = f; return dict(crossings=len(nodes), start=rep["start"], cost=rep["cost"], work=(np.array(rep["down"]["work"]) + rep["up"]["work"]).tolist(), seconds=round(time.time() - t, 1))
    while part.max() > 0:
        t = time.time(); where = part[G.i]; where[where != part[G.j]] = -1; big = np.argsort(-np.bincount(part), kind="stable")
        with ThreadPoolExecutor(threads) as pool: rep = list(pool.map(one, big))
        del where; rounds.append(dict(blocks=len(rep), cost=round(sum(r["cost"] for r in rep), 3), work=np.sum([r["work"] for r in rep], 0).tolist(), longest=max(r["seconds"] for r in rep), all_blocks=round(sum(r["seconds"] for r in rep), 1), seconds=round(time.time() - t, 1), at=round(time.time() - t0, 1))); say(rounds[-1]); part //= 2
    n, y, rep = exact.solve(G, n, say, flow=y); rep.update(rounds=rounds, last_round=rep["seconds"], seconds=round(time.time() - t0, 1)); return n, y, rep
