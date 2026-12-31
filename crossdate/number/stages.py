"""The heights that are seen best, first.

One solution for the whole scroll weighs all heights against each other, and the links carry that from height to height. Where m7 misses many sheets, many
turns look one sheet too short, and that pulls on the heights where nearly every sheet is seen. So the graph can be solved in stages
(`solve --best-first FROM TO`, once or several times):

1. The heights that are seen best are solved alone. Their numbers stay from then on.
2. Wider heights are solved around them, and stay, too.
3. The last stage is everything that is left.

A stage takes in a margin above and below its heights. The numbers in the margin don't stay: the next stage solves them again, together with what lies
behind them. So no number is found at a cut.

Every stage is a graph like any other, with more fixed nodes. exact.solve finds its best numbers, and exact.check proves that none cost less as long as
the earlier ones stay. Without heights that come first there is one stage, the whole graph.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import blocks, exact
from .graph import Graph

MARGIN = 300.0                                                 # voxels


class State(NamedTuple):
    """What is known after a stage"""
    n: np.ndarray                                              # the number of every node. Before its first stage: where the solver may begin
    spread: np.ndarray                                         # see exact.lowest; -1 also before its first stage
    stays: np.ndarray                                          # whose number stays from now on
    flow: np.ndarray                                           # the proof of this stage: one whole number for each of its edges


def nothing_yet(graph: Graph, start) -> State:
    """What is known before the first stage: the numbers of the fixed nodes"""
    return State(graph.with_fixed(start), np.where(graph.held, 0, -1).astype(np.int32), graph.held.copy(), np.zeros(0, np.int32))


def edges_of(graph: Graph, z, heights, stays):
    """Which edges belong to a stage: those at its heights, margin included, that don't join two numbers that stay. z: the height of every node; NaN for a
    sheet of v3, which takes part in every stage. heights: from and to, or None for all that is left"""
    if heights is None and (stays == graph.held).all():
        return slice(None)
    inside = np.ones(graph.nodes, bool) if heights is None else ~((z < heights[0] - MARGIN) | (z >= heights[1] + MARGIN))
    return np.flatnonzero(inside[graph.i] & inside[graph.j] & ~(stays[graph.i] & stays[graph.j]))


def part(graph: Graph, edges, state: State):
    """The graph of a stage, and which nodes it has"""
    if isinstance(edges, slice):
        return graph, edges
    at = np.zeros(graph.nodes, bool)
    at[graph.i[edges]] = at[graph.j[edges]] = True
    nodes = np.flatnonzero(at)
    return graph.part(nodes, edges, state.stays, state.n), nodes


def solve(graph: Graph, z, heights, state: State, block, keep=None, threads: int = 2, say=None, flow=None) -> tuple[State, int, int]:
    """One stage. state: what the stages before it have found. block, keep, flow: see blocks.solve, for all nodes and edges of the graph.
    -> what is known then, the cost of the stage and its lower bound"""
    edges = edges_of(graph, z, heights, state.stays)
    g, nodes = part(graph, edges, state)
    if say and g is not graph:
        say(f"{in_words(heights)}: {int((~g.held).sum()):,} nodes without a number that stays, {len(g.i):,} edges")
    found, proof, _ = blocks.solve(g, state.n[nodes], block[nodes], keep, threads, say, None if flow is None else flow[edges])
    cost, bound = exact.check(g, found, proof)
    found, loose = exact.lowest(g, found, proof)
    n, spread, stays = state.n.copy(), state.spread.copy(), state.stays.copy()
    n[nodes], spread[nodes] = found, loose
    here = loose >= 0 if heights is None else (loose >= 0) & (z[nodes] >= heights[0]) & (z[nodes] < heights[1])
    stays[nodes] |= here
    return State(n, spread, stays, proof), cost, bound


def in_words(heights) -> str:
    if heights is None:
        return "all that is left"
    low, high = heights
    return f"heights {low:,.0f} {'and up' if high == np.inf else f'to {high:,.0f}'}, with {MARGIN:.0f} voxels on either side"


def solve_all(graph: Graph, z, first, start, block, threads: int = 2) -> State:
    """All stages in one go. first: the heights that come first, one pair for each stage before the last"""
    state = nothing_yet(graph, start)
    for heights in (*first, None):
        state, *_ = solve(graph, z, heights, state, block, threads=threads)
    return state


def check(graph: Graph, z, heights, before: State, found: State) -> tuple[int, int]:
    """The cost of a stage and its lower bound, both computed from the graph and from what was known before. See exact.check"""
    if (found.n[before.stays] != before.n[before.stays]).any():
        raise ValueError("a number has changed that was to stay")
    g, nodes = part(graph, edges_of(graph, z, heights, before.stays), before)
    return exact.check(g, found.n[nodes], found.flow)
