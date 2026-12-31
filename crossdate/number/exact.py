"""The numbers of the lowest cost, exactly, with a proof that anybody can check.

    n, flow, report = solve(graph, start)                      # start: any whole numbers; good ones save time
    cost, bound = check(graph, n, flow)                        # equal: no other numbers cost less
    n, spread = lowest(graph, n, flow)                         # of all numbers that cost as little, the lowest ones

The proof. Let every edge carry a flow y between -less and more, so that at every node that isn't fixed as much flows in as flows out. For any
numbers n an edge costs at least y * (n[j] - n[i] - d). Added up over all edges, a free node's number drops out, because its inflow and its
outflow are equal. What remains doesn't depend on n:

    bound = sum over fixed nodes of value * (inflow - outflow)  -  sum over edges of y * d

No numbers can cost less than this bound. `check` recomputes it and the cost from the graph alone. If the two are equal, n is the best there is.

The way there. An edge whose numbers are off carries its full price as flow (`more` if rest > 0, `-less` if rest < 0), an edge that fits
carries anything in between. What flows into a node and doesn't leave it is its push: too much inflow presses its number down, too much
outflow lifts it. The pushes are sent to each other, or into the fixed nodes, along edges that fit. When no way is left, all nodes that the
remaining pushes reach form the smallest set that gains by moving one turn; it moves, and the search goes on where it was. When nothing
pushes any more, the flow is the proof.

The search keeps two trees, one from the pushes that have to leave and one from those that take, and repairs them after every way that is
used up: Boykov and Kolmogorov, "An experimental comparison of min-cut/max-flow algorithms", IEEE TPAMI 26 (2004) 1124-1137, with the
marks for short ways of Kolmogorov's thesis. That flow and trees survive the moves follows Kolmogorov and Shioura, "New algorithms for
convex cost tension problem with application to computer vision", Discrete Optimization 6 (2009) 378-393.

One answer. A few nodes can have one number or another at the same cost. Which one comes out would depend on the start and on the order of the edges.
So `lowest` takes the lowest number of each. That is one solution, not a mixture: where two solutions are best, the lower number of the two at every
node is a best one as well. It also says how much higher each number could be.
"""
from __future__ import annotations

import time
from typing import NamedTuple

import numba as nb
import numpy as np

from .graph import SCALE, Graph

FREE, ROOT, ORPHAN = -1, -2, -3                                # instead of the way to a parent: in no tree, a push itself, parent lost
FAR = 1 << 60
HEAD, TAIL, CLOCK = 0, 1, 2                                    # places in Trees.at


class Arcs(NamedTuple):
    """Every edge from both of its ends. The arcs of node x are first[x] to first[x + 1] - 1"""
    first: np.ndarray
    to: np.ndarray                                             # where the arc leads
    back: np.ndarray                                           # the same edge seen from its other end
    d: np.ndarray                                              # number of the other end minus the own one that costs nothing
    room: np.ndarray                                           # how much more flow the arc can take away from x


class Trees(NamedTuple):
    """Two trees over arcs that fit and have room: ways from the pushes that have to leave, and ways to those that take"""
    parent: np.ndarray                                         # per node: the arc to its parent, or FREE, ROOT, ORPHAN
    takes: np.ndarray                                          # per node: does it belong to the tree of those that take?
    depth: np.ndarray                                          # arcs to the root,
    seen: np.ndarray                                           #   and when that was last known to be right
    queue: np.ndarray                                          # nodes whose neighbours are still to be looked at, a ring
    waits: np.ndarray                                          # per node: is it in the queue?
    lost: np.ndarray                                           # nodes whose parent is lost, a ring
    at: np.ndarray                                             # head and tail of the queue, and a clock that counts the ways


@nb.njit(cache=True, nogil=True)
def _arcs(nodes, i, j):
    first = np.zeros(nodes + 1, np.int64)
    for q in range(len(i)):
        first[i[q] + 1] += 1
        first[j[q] + 1] += 1
    for x in range(nodes):
        first[x + 1] += first[x]
    at = first[:-1].copy()
    to, back, place = np.empty(2 * len(i), np.int32), np.empty(2 * len(i), np.int32), np.empty(len(i), np.int32)
    for q in range(len(i)):
        x = at[i[q]]
        at[i[q]] += 1
        y = at[j[q]]
        at[j[q]] += 1
        to[x], to[y] = j[q], i[q]
        back[x], back[y] = y, x
        place[q] = x                                           # where the arc from i to j lies
    return first, to, back, place


@nb.njit(cache=True, nogil=True)
def _wait(trees, x):
    trees.queue[trees.at[TAIL]] = x
    trees.at[TAIL] = (trees.at[TAIL] + 1) % len(trees.queue)
    trees.waits[x] = True


@nb.njit(cache=True, nogil=True)
def _next(trees):
    """The next node of the queue that still belongs to a tree, or -1"""
    while trees.at[HEAD] != trees.at[TAIL]:
        x = trees.queue[trees.at[HEAD]]
        trees.at[HEAD] = (trees.at[HEAD] + 1) % len(trees.queue)
        trees.waits[x] = False
        if trees.parent[x] != FREE:
            return x
    return -1


@nb.njit(cache=True, nogil=True)
def _grow(arcs, trees, n, x):
    """Take the free neighbours of x into its tree. Returns the arc on which the two trees meet, from the giving to the taking side, or -1"""
    first, to, back, d, room = arcs
    parent, takes, depth, seen = trees.parent, trees.takes, trees.depth, trees.seen
    side = takes[x]
    for e in range(first[x], first[x + 1]):
        y = to[e]
        if n[y] - n[x] != d[e] or (room[back[e]] if side else room[e]) <= 0:
            continue
        if parent[y] != FREE and takes[y] != side:
            return back[e] if side else e
        if parent[y] == FREE or (seen[y] <= seen[x] and depth[y] > depth[x] + 1 and parent[y] != ROOT):       # the way over x is shorter
            new = parent[y] == FREE
            parent[y], takes[y], depth[y], seen[y] = back[e], side, depth[x] + 1, seen[x]
            if new and not trees.waits[y]:
                _wait(trees, y)
    return -1


@nb.njit(cache=True, nogil=True)
def _send(arcs, trees, push, meet):
    """Send as much as fits from one root to the other, over the arc on which the trees meet. Returns how many nodes lost their parent by it"""
    _, to, back, _, room = arcs
    parent, lost = trees.parent, trees.lost
    a, b = to[back[meet]], to[meet]
    much, x = np.int64(room[meet]), a
    while parent[x] != ROOT:
        much = min(much, room[back[parent[x]]])
        x = to[parent[x]]
    much, x = min(much, push[x]), b
    while parent[x] != ROOT:
        much = min(much, room[parent[x]])
        x = to[parent[x]]
    much = min(much, -push[x])
    room[meet] -= much
    room[back[meet]] += much
    orphans = 0
    for x, sign in ((a, 1), (b, -1)):
        while parent[x] != ROOT:
            up = parent[x]
            e = back[up] if sign > 0 else up
            room[e] -= much
            room[back[e]] += much
            if room[e] == 0:
                parent[x] = ORPHAN
                lost[orphans] = x
                orphans += 1
            x = to[up]
        push[x] -= sign * much
        if push[x] == 0:
            parent[x] = ORPHAN
            lost[orphans] = x
            orphans += 1
    return orphans


@nb.njit(cache=True, nogil=True)
def _depth(arcs, trees, x):
    """How many nodes lie on the way from x to its root, both counted; 0 if the way ends at an orphan"""
    parent, depth, seen, clock = trees.parent, trees.depth, trees.seen, trees.at[CLOCK]
    way = 0
    while True:
        if seen[x] == clock:
            return way + depth[x]
        way += 1
        if parent[x] == ROOT:
            seen[x], depth[x] = clock, 1
            return way
        if parent[x] == ORPHAN or parent[x] == FREE:
            return 0
        x = arcs.to[parent[x]]


@nb.njit(cache=True, nogil=True)
def _adopt(arcs, trees, n, orphans):
    """Every orphan looks for the neighbour with the shortest way to a root. One that finds none leaves the tree, and its children look in turn"""
    first, to, back, d, room = arcs
    parent, takes, depth, seen, _, waits, lost, at = trees
    head, tail = 0, orphans
    while head != tail:
        x = lost[head]
        head = (head + 1) % len(lost)
        side, best, short = takes[x], -1, FAR
        for e in range(first[x], first[x + 1]):
            y = to[e]
            if parent[y] == FREE or parent[y] == ORPHAN or takes[y] != side or n[y] - n[x] != d[e] or (room[e] if side else room[back[e]]) <= 0:
                continue
            way = _depth(arcs, trees, y)
            if way == 0:
                continue
            if way < short:
                short, best = way, e
            while seen[y] != at[CLOCK]:                        # the whole way is known now
                seen[y], depth[y] = at[CLOCK], way
                way -= 1
                y = to[parent[y]]
        if best >= 0:
            parent[x], seen[x], depth[x] = best, at[CLOCK], short + 1
            continue
        parent[x], seen[x] = FREE, 0
        for e in range(first[x], first[x + 1]):
            y = to[e]
            if parent[y] == FREE or takes[y] != side:
                continue
            if n[y] - n[x] == d[e] and (room[e] if side else room[back[e]]) > 0 and not waits[y]:
                _wait(trees, y)                                # may take x back later
            if parent[y] >= 0 and to[parent[y]] == x:
                parent[y] = ORPHAN
                lost[tail] = y
                tail = (tail + 1) % len(lost)


@nb.njit(cache=True, nogil=True)
def _move(arcs, trees, n):
    """No way is left. All nodes that a push still reaches move down, by one turn or by more until the next edge fits. Returns by how many; 0: no push is left"""
    first, to, _, d, room = arcs
    parent, takes, waits = trees.parent, trees.takes, trees.waits
    turns, reached = FAR, False
    for x in range(len(n)):
        if parent[x] == FREE or takes[x]:
            continue
        reached = True
        for e in range(first[x], first[x + 1]):
            y = to[e]
            if room[e] > 0 and (parent[y] == FREE or takes[y]):
                turns = min(turns, n[x] + d[e] - n[y])
    if not reached or turns == FAR:
        return 0 if not reached else -1
    for x in range(len(n)):
        if parent[x] != FREE and not takes[x]:
            n[x] -= turns
    for x in range(len(n)):
        if parent[x] == FREE or takes[x] or waits[x]:
            continue
        for e in range(first[x], first[x + 1]):
            y = to[e]
            if room[e] > 0 and n[y] - n[x] == d[e] and (parent[y] == FREE or takes[y]):
                _wait(trees, x)
                break
    return turns


@nb.njit(cache=True, nogil=True)
def _press_down(arcs, trees, n, push):
    """Send all pushes > 0 to nodes that take (push < 0). Numbers only go down. Returns moves and ways used; moves -1: something can fall for ever"""
    for x in range(len(n)):
        if push[x] != 0:
            trees.takes[x], trees.parent[x], trees.depth[x] = push[x] < 0, ROOT, 1
            _wait(trees, x)
    moves, ways, x = 0, 0, -1
    while True:
        if x < 0 or trees.parent[x] == FREE:
            x = _next(trees)
        if x < 0:
            turns = _move(arcs, trees, n)
            if turns <= 0:
                return (moves if turns == 0 else -1), ways
            moves += 1
            continue
        meet = _grow(arcs, trees, n, x)
        if meet < 0:
            x = -1
            continue
        trees.at[CLOCK] += 1
        ways += 1
        _adopt(arcs, trees, n, _send(arcs, trees, push, meet))


def _no_trees(nodes: int) -> Trees:
    return Trees(np.full(nodes, FREE, np.int64), np.zeros(nodes, bool), np.zeros(nodes, np.int32), np.zeros(nodes, np.int64),
                 np.empty(nodes + 1, np.int32), np.zeros(nodes, bool), np.empty(nodes + 1, np.int32), np.zeros(3, np.int64))


def _open(graph: Graph, flow):
    """The edges from both ends, with the room that this flow leaves; and where the arc from i to j lies"""
    first, to, back, place = _arcs(graph.nodes, graph.i, graph.j)
    room, d = np.empty(len(to), np.int32), np.empty(len(to), np.int8 if np.abs(graph.d).max(initial=0) < 128 else np.int32)
    room[place], room[back[place]] = graph.more - flow, flow + graph.less
    d[place], d[back[place]] = graph.d, -graph.d
    return Arcs(first, to, back, d, room), place


def solve(graph: Graph, start, flow=None):
    """The numbers of the lowest cost, the flow that proves it, and a report. start: whole numbers to begin with. flow: that of an earlier
    solution of nearly the same graph; it is kept where it still fits and saves most of the work."""
    begin = time.time()
    n = graph.with_fixed(start)
    r = graph.rest(n)
    y = np.where(r > 0, graph.more, np.where(r < 0, -graph.less, 0 if flow is None else np.clip(flow, -graph.less, graph.more))).astype(np.int32)
    del r
    push = graph.inflow(y)
    (first, to, back, d, room), place = _open(graph, y)
    del y
    report = dict(start=graph.cost(n), pushes=int(push[~graph.held & (push > 0)].sum()))
    for way in ("down", "up"):
        push[graph.held] = -FAR                                # a fixed node takes whatever comes
        moves, ways = _press_down(Arcs(first, to, back, d, room), _no_trees(graph.nodes), n, push)
        if moves < 0:
            raise RuntimeError("prices without a lowest cost")
        report[way] = dict(moves=moves, ways=ways, seconds=round(time.time() - begin, 1))
        n, d, push, room = -n, -d, -push, room[back]           # turned round, the same program lifts what the other pushes lift
    return n, graph.more - room[place], {**report, "cost": graph.cost(n), "seconds": round(time.time() - begin, 1)}


def check(graph: Graph, n, flow) -> tuple[int, int]:
    """What the numbers n cost, and the bound below which no numbers can come, both in thousandths of a link and both computed from the graph alone
    (see above). If they are equal, n is proven to be the best. Raises ValueError if n or flow break a rule."""
    n, flow = np.asarray(n), np.asarray(flow)
    if n.dtype.kind != "i" or flow.dtype.kind != "i" or len(n) != graph.nodes or len(flow) != len(graph.i):
        raise ValueError("one whole number per node, and one per edge")
    if (n[graph.fixed] != graph.value).any():
        raise ValueError("a fixed node has another number")
    if (flow < -graph.less).any() or (flow > graph.more).any():
        raise ValueError("an edge carries more than its price")
    left = graph.inflow(flow)
    if left[~graph.held].any():
        raise ValueError("the flow gets lost at a free node")
    value = np.zeros(graph.nodes, np.int64)
    value[graph.fixed] = graph.value
    bound = int((value * left).sum()) - sum(int((flow[e].astype(np.int64) * graph.d[e]).sum()) for e in graph.parts())
    return graph.cost(n), bound


@nb.njit(cache=True, nogil=True)
def _ways_down(arcs, n, held):
    """By how many turns every node can go down at no cost, if the others go with it; FAR if nothing holds it"""
    first, to, back, d, room = arcs
    down, waits, queue, head, tail = np.full(len(n), FAR, np.int64), held.copy(), np.empty(len(n) + 1, np.int32), 0, 0
    for x in range(len(n)):
        if held[x]:
            down[x], queue[tail] = 0, x
            tail += 1
    while head != tail:
        x = queue[head]
        head = (head + 1) % len(queue)
        waits[x] = False
        for e in range(first[x], first[x + 1]):
            y = to[e]
            if room[back[e]] > 0 and down[x] + n[y] - d[e] - n[x] < down[y]:                 # an edge with room keeps y from falling farther behind x
                down[y] = down[x] + n[y] - d[e] - n[x]
                if not waits[y]:
                    waits[y], queue[tail] = True, y
                    tail = (tail + 1) % len(queue)
    return down


def lowest(graph: Graph, n, flow):
    """Of all numbers that cost as little as n the lowest ones, and by how many turns each could be higher at the same cost: 0 for a number that is
    beyond doubt, -1 for a node that hangs on no fixed one and so has no number at all. n and flow: a solution that `check` has proven."""
    (first, to, back, d, room), _ = _open(graph, flow)
    down = _ways_down(Arcs(first, to, back, d, room), n, graph.held)
    up = _ways_down(Arcs(first, to, back, -d, room[back]), -n, graph.held)
    loose = down == FAR
    return np.where(loose, n, n - np.where(loose, 0, down)).astype(np.int32), np.where(loose, -1, down + np.where(loose, 0, up)).astype(np.int32)


def in_words(cost: int, bound: int) -> str:
    return f"cost {cost / SCALE:,.3f}, lower bound {bound / SCALE:,.3f}: " + ("proven, no other numbers cost less" if cost == bound else "NOT PROVEN")
