"""Numbers of the lowest cost, exactly, with a lower bound."""
import time
import numpy as np, numba as nb
from cuts import SCALE

FREE, ROOT, ORPHAN = -1, -2, -3
INF = 1 << 60


@nb.njit(cache=True, nogil=True)
def arcs(n, i, j):
    ""
    first = np.zeros(n + 1, np.int64)
    for q in range(len(i)): first[i[q] + 1] += 1; first[j[q] + 1] += 1
    for x in range(n): first[x + 1] += first[x]
    at = first[:-1].copy(); to, twin = np.empty(2 * len(i), np.int32), np.empty(2 * len(i), np.int32); place = np.empty(len(i), np.int32)
    for q in range(len(i)):
        x, y = at[i[q]], at[j[q]]; at[i[q]] += 1; at[j[q]] += 1; to[x] = j[q]; to[y] = i[q]; twin[x] = y; twin[y] = x; place[q] = x
    return first, to, twin, place


@nb.njit(cache=True, nogil=True)
def down(first, to, twin, left, dd, n, push, limit, tell):
    ""
    N = len(n); up = np.full(N, FREE, np.int64); takes = np.zeros(N, np.bool_); stamp = np.zeros(N, np.int64); depth = np.zeros(N, np.int32)
    queue = np.empty(N + 1, np.int64); waiting = np.zeros(N, np.bool_); head = tail = 0; lost = np.empty(4 * N + 10, np.int64); clock = np.int64(0); node = -1; moves = 0; paths = np.int64(0); work = np.int64(0); tries = np.zeros(4, np.int64)
    for x in range(N):
        if push[x] != 0: takes[x] = push[x] < 0; up[x] = ROOT; depth[x] = 1; queue[tail] = x; tail += 1; waiting[x] = True
    while True:
        if node >= 0 and up[node] == FREE: node = -1
        while node < 0 and head != tail:
            x = queue[head]; head = (head + 1) % (N + 1); waiting[x] = False
            if up[x] != FREE: node = x
        if node < 0:
            by = INF; reach = 0
            for x in range(N):
                if up[x] == FREE or takes[x]: continue
                reach += 1
                for e in range(first[x], first[x + 1]):
                    y = to[e]
                    if left[e] > 0 and (up[y] == FREE or takes[y]): by = min(by, n[x] + dd[e] - n[y])
            if reach == 0: return moves, paths, True, tries
            if by == INF: return moves, paths, False, tries
            for x in range(N):
                if up[x] != FREE and not takes[x]: n[x] -= by
            for x in range(N):
                if up[x] == FREE or takes[x] or waiting[x]: continue
                for e in range(first[x], first[x + 1]):
                    y = to[e]
                    if left[e] > 0 and n[y] - n[x] == dd[e] and (up[y] == FREE or takes[y]): queue[tail] = x; tail = (tail + 1) % (N + 1); waiting[x] = True; break
            moves += 1
            if len(tell): tell[min(moves, len(tell) - 1)] = reach
            if moves >= limit: return moves, paths, False, tries
            continue
        meet = -1; side = takes[node]
        for e in range(first[node], first[node + 1]):
            y = to[e]
            if n[y] - n[node] != dd[e] or (left[twin[e]] if side else left[e]) <= 0: continue
            if up[y] != FREE and takes[y] != side: meet = twin[e] if side else e; break
            if up[y] == FREE or (stamp[y] <= stamp[node] and depth[y] > depth[node] + 1 and up[y] != ROOT):
                new = up[y] == FREE; takes[y] = side; up[y] = twin[e]; stamp[y] = stamp[node]; depth[y] = depth[node] + 1
                if new and not waiting[y]: queue[tail] = y; tail = (tail + 1) % (N + 1); waiting[y] = True
        tries[0] += 1
        if meet < 0: node = -1; continue
        clock += 1; paths += 1
        a = to[twin[meet]]; b = to[meet]; much = np.int64(left[meet]); orphans = 0; x = a
        while up[x] != ROOT: much = min(much, left[twin[up[x]]]); x = to[up[x]]
        much = min(much, push[x]); x = b
        while up[x] != ROOT: much = min(much, left[up[x]]); x = to[up[x]]
        much = min(much, -push[x]); left[meet] -= much; left[twin[meet]] += much
        for x, sign in ((a, 1), (b, -1)):
            while up[x] != ROOT:
                e = up[x]; q = twin[e] if sign > 0 else e; left[q] -= much; left[twin[q]] += much; tries[1] += 1
                if left[q] == 0: up[x] = ORPHAN; lost[orphans] = x; orphans += 1
                x = to[e]
            push[x] -= sign * much
            if push[x] == 0: up[x] = ORPHAN; lost[orphans] = x; orphans += 1
        h = 0
        while h < orphans:
            x = lost[h]; h += 1; side = takes[x]; best = -1; near = INF
            for e in range(first[x], first[x + 1]):
                y = to[e]
                if up[y] == FREE or up[y] == ORPHAN or takes[y] != side or n[y] - n[x] != dd[e] or (left[e] if side else left[twin[e]]) <= 0: continue
                d = 0; z = y; holds = True
                while True:
                    tries[2] += 1
                    if stamp[z] == clock: d += depth[z]; break
                    d += 1
                    if up[z] == ROOT: stamp[z] = clock; depth[z] = 1; break
                    if up[z] == ORPHAN or up[z] == FREE: holds = False; break
                    z = to[up[z]]
                if not holds: continue
                if d < near: near = d; best = e
                z = y
                while stamp[z] != clock: stamp[z] = clock; depth[z] = d; d -= 1; z = to[up[z]]
            if best >= 0: up[x] = best; stamp[x] = clock; depth[x] = near + 1; continue
            up[x] = FREE; stamp[x] = 0; tries[3] += 1
            for e in range(first[x], first[x + 1]):
                y = to[e]
                if up[y] == FREE or takes[y] != side: continue
                if n[y] - n[x] == dd[e] and (left[e] if side else left[twin[e]]) > 0 and not waiting[y]: queue[tail] = y; tail = (tail + 1) % (N + 1); waiting[y] = True
                if up[y] >= 0 and to[up[y]] == x:
                    up[y] = ORPHAN
                    if orphans >= len(lost): lost = np.concatenate((lost, np.empty(len(lost), np.int64)))
                    lost[orphans] = y; orphans += 1


def solve(G, start, say=lambda *a: None, limit=10 ** 6, flow=None):
    ""
    t0 = time.time(); n = start.astype(np.int32).copy(); n[G.held] = 0; n[G.fixed] = G.value; r = n[G.j] - n[G.i] - G.d; y = np.where(r > 0, G.up, np.where(r < 0, -G.down, 0 if flow is None else np.clip(flow, -G.down, G.up))).astype(np.int32)
    push = np.bincount(G.j, y, G.n).round().astype(np.int64) - np.bincount(G.i, y, G.n).round().astype(np.int64); first, to, twin, place = arcs(G.n, G.i, G.j)
    left = np.empty(len(to), np.int32); left[place] = G.up - y; left[twin[place]] = y + G.down; dd = np.empty(len(to), np.int8 if np.abs(G.d).max() < 128 else np.int32); dd[place] = G.d; dd[twin[place]] = -G.d; free = ~G.held; rep = dict(start=G.cost(n) / SCALE, unrest=int(push[free & (push > 0)].sum()) / SCALE); say("ready", round(time.time() - t0, 1), "s", rep)
    for name in ("down", "up"):
        push[G.held] = -INF; tell = np.zeros(400, np.int64); m, paths, done, tries = down(first, to, twin, left, dd, n, push, limit, tell); rep[name] = dict(moves=m, reach=tell[1:m + 1].tolist(), paths=int(paths), work=tries.tolist(), done=bool(done), at=round(time.time() - t0, 1)); say(name, rep[name])
        n = -n; dd = -dd; push = -push; left = left[twin]
    y = G.up - left[place]; rep.update(cost=G.cost(n) / SCALE, seconds=round(time.time() - t0, 1)); return n, y, rep


def check(G, n, y):
    ""
    assert (y >= -G.down).all() and (y <= G.up).all() and (n[G.fixed] == G.value).all(); push = np.bincount(G.j, y, G.n).round().astype(np.int64) - np.bincount(G.i, y, G.n).round().astype(np.int64)
    assert (push[~G.held] == 0).all(), "the flow stops somewhere"
    v = np.zeros(G.n, np.int64); v[G.fixed] = G.value; return G.cost(n) / SCALE, int((v * push).sum() - (y.astype(np.int64) * G.d).sum()) / SCALE
