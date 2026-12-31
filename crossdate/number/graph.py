"""What the numbers have to satisfy, and what it costs when they don't.

Every node carries a whole number n: the number of its turn. An edge joins two nodes i and j and says by how much their numbers differ if
both lie where the edge thinks they do: n[j] - n[i] = d. Every turn beside that has a price,

    rest = n[j] - n[i] - d          cost = more * rest  where rest > 0,   less * -rest  where rest < 0

and fixed nodes keep the value they have. The best numbers are those with the lowest sum over all edges.

Prices are kept in whole thousandths of a link (`thousandths`). So every sum is exact, on every computer, and so is the proof in `exact.check`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

SCALE = 1000                                                   # prices are counted in thousandths of a link
STEP, LINK, PIECE, SHEET = range(4)                            # kinds of edges, see prices.py
KINDS = ("steps", "links", "pieces", "v3's sheets")
PART = 8_000_000                                               # edges looked at in one go: long sums need little memory


def thousandths(price) -> np.ndarray:
    return np.round(np.asarray(price, np.float64) * SCALE).astype(np.int32)


@dataclass
class Graph:
    nodes: int                                                 # how many nodes
    i: np.ndarray                                              # one entry per edge: from node i
    j: np.ndarray                                              #   to node j
    d: np.ndarray                                              #   number of j minus number of i that costs nothing
    more: np.ndarray                                           #   price of every turn more, in thousandths
    less: np.ndarray                                           #   price of every turn less
    fixed: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))       # nodes that keep their number
    value: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))       # and which number that is
    kind: np.ndarray | None = None                             # one entry per edge: STEP, LINK, PIECE or SHEET

    def __post_init__(self):
        self.i, self.j, self.d = np.asarray(self.i, np.int32), np.asarray(self.j, np.int32), np.asarray(self.d)
        self.more, self.less = np.asarray(self.more), np.asarray(self.less)
        self.fixed, self.value = np.asarray(self.fixed), np.asarray(self.value, np.int32)
        if self.more.dtype.kind != "i" or self.less.dtype.kind != "i" or self.d.dtype.kind != "i":
            raise TypeError("differences and prices are whole numbers: thousandths(price)")
        if len(self.i) and (self.more.min() < 0 or self.less.min() < 0):
            raise ValueError("no price is below 0")

    @cached_property
    def held(self) -> np.ndarray:
        """Which nodes are fixed"""
        held = np.zeros(self.nodes, bool)
        held[self.fixed] = True
        return held

    def parts(self):
        """The edges in handy portions, as slices"""
        return (slice(q, q + PART) for q in range(0, len(self.i), PART))

    def rest(self, n, e=slice(None)):
        """How many turns every edge (or those of `e`) is off with the numbers n"""
        return n[self.j[e]] - n[self.i[e]] - self.d[e]

    def cost(self, n) -> int:
        """What the numbers n cost, in thousandths"""
        return sum(self.cost_by_kind(n)) if self.kind is not None else sum(int(self._price(n, e).sum()) for e in self.parts())

    def cost_by_kind(self, n) -> list[int]:
        total = np.zeros(len(KINDS), np.int64)
        for e in self.parts():
            price, kind = self._price(n, e), self.kind[e]
            total += [int(price[kind == k].sum()) for k in range(len(KINDS))]
        return total.tolist()

    def _price(self, n, e):
        r = self.rest(n, e)
        return np.where(r > 0, self.more[e], self.less[e]).astype(np.int64) * np.abs(r)

    def with_fixed(self, n) -> np.ndarray:
        """A copy of the numbers n in which the fixed nodes have their value"""
        n = np.array(n, np.int32)
        n[self.fixed] = self.value
        return n

    def inflow(self, flow) -> np.ndarray:
        """What flows into every node and doesn't leave it again. `flow`: one whole number per edge, from i to j"""
        total = np.zeros(self.nodes, np.int64)
        for e in self.parts():
            y = flow[e]
            total += np.bincount(self.j[e], y, self.nodes).astype(np.int64) - np.bincount(self.i[e], y, self.nodes).astype(np.int64)
        return total

    def part(self, nodes, edges, held, value) -> Graph:
        """A graph of its own of some nodes and the edges between them. held, value (for all nodes of this graph): who is fixed there, and at what"""
        new = np.full(self.nodes, -1, np.int32)
        new[nodes] = np.arange(len(nodes), dtype=np.int32)
        fixed = np.flatnonzero(held[nodes])
        return Graph(len(nodes), new[self.i[edges]], new[self.j[edges]], self.d[edges], self.more[edges], self.less[edges],
                     fixed, value[nodes[fixed]], None if self.kind is None else self.kind[edges])

    def save(self, path, **more) -> None:
        names = ("nodes", "i", "j", "d", "more", "less", "fixed", "value", "kind")
        np.savez(path, **{k: getattr(self, k) for k in names if getattr(self, k) is not None}, **more)

    @classmethod
    def load(cls, path) -> Graph:
        with np.load(path) as f:
            return cls(int(f["nodes"]), *(f[k] for k in ("i", "j", "d", "more", "less", "fixed", "value")), f["kind"] if "kind" in f.files else None)
