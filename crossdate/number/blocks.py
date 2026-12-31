"""A big graph, block by block.

`exact.solve` slows down as a graph gets higher, because the ways between its pushes get longer. So the graph is cut into blocks of some height. Each
is solved alone, without the edges that lead out of it. Then neighbours are joined two by two and solved again, beginning with the numbers and the
flow that they already have, and so on until one block is left. Only the seams have work then.

The last solution is that of the whole graph, and `exact.check` proves it like any other. The blocks are only a way to a good start.
"""
from __future__ import annotations

import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import exact
from .graph import SCALE, Graph

HEIGHT = 200.0                                                 # voxels, of the first blocks


def by_height(z, height: float = HEIGHT, sheets=None) -> np.ndarray:
    """The block of every crossing. A sheet of v3 (see prices.build) goes with one of its crossings"""
    block = np.floor((z - z.min()) / height).astype(np.int16)
    if sheets is None or not len(sheets[0]):
        return block
    sheet, row = sheets[:2]
    more = np.zeros(int(sheet.max()) + 1, np.int16)
    more[sheet] = block[row]
    return np.r_[block, more]


def solve(graph: Graph, start, block, keep=None, threads: int = 2, say=None, flow=None):
    """The same as exact.solve. block: a number for every node, neighbours in number are neighbours in space. keep: a file; after every round the state
    goes there, and a run that was cut off goes on from it."""
    say, begin = say or (lambda text: None), time.time()
    value = np.zeros(graph.nodes, np.int32)
    value[graph.fixed] = graph.value
    n, flow, done = _resume(graph, keep) or (graph.with_fixed(start), np.zeros(len(graph.i), np.int32) if flow is None else np.array(flow, np.int32), 0)
    block = np.unique(block, return_inverse=True)[1].astype(np.int16) >> done
    if done:
        say(f"goes on after round {done} of an earlier run")

    def one(b):
        nodes, edges = np.flatnonzero(block == b), np.flatnonzero(of == b)
        if not len(edges):
            return 0
        n[nodes], flow[edges], report = exact.solve(graph.part(nodes, edges, graph.held, value), n[nodes], flow[edges])
        return report["cost"]

    while block.max(initial=0) > 0:
        since, of = time.time(), block[graph.i]
        of[of != block[graph.j]] = -1                          # an edge from block to block waits for a later round
        order = np.argsort(-np.bincount(block), kind="stable")                               # the largest first
        with ThreadPoolExecutor(threads) as pool:
            cost = sum(pool.map(one, order))
        done, block = done + 1, block >> 1
        _keep(graph, keep, n, flow, done)
        say(f"{len(order)} blocks solved, together {cost / SCALE:,.3f}, in {time.time() - since:.0f} s")
    n, flow, report = exact.solve(graph, n, flow)
    return n, flow, {**report, "last round": report["seconds"], "seconds": round(time.time() - begin, 1)}


def _mark(graph: Graph) -> int:
    """A number that another graph would not have"""
    mark = 0
    for v in (graph.i, graph.j, graph.d, graph.more, graph.less, graph.fixed, graph.value):
        mark = zlib.crc32(np.ascontiguousarray(v).data, mark)
    return mark


def _keep(graph: Graph, path, n, flow, done: int) -> None:
    if path is not None:
        part = Path(path).with_suffix(".part.npz")
        np.savez(part, n=n, flow=flow, done=done, mark=_mark(graph))
        os.replace(part, path)


def _resume(graph: Graph, path):
    if path is None or not Path(path).exists():
        return None
    with np.load(path) as f:
        return (f["n"], f["flow"], int(f["done"])) if int(f["mark"]) == _mark(graph) else None
