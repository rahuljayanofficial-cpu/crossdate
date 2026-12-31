"""The decided whole turns, held and mended cell by cell."""
import json, time
import numpy as np
NONE, FIRST, LAST, SECTORS, LAYER, LOW = -9999, 57, 132, 12, 500., 7000.


def cells(a, z):
    ""
    lay = np.clip(np.floor((z - LOW) / LAYER), 0, 23).astype(np.int64); return lay * SECTORS + np.floor(a * SECTORS).astype(np.int64) % SECTORS, 24 * SECTORS


def middles(e, key, many, least=20):
    ""
    c = np.cumsum(np.bincount(key * 15 + np.clip(e, -7, 7) + 7, minlength=many * 15).reshape(many, 15), 1); n = c[:, -1]; v = ((c >= (n[:, None] + 1) // 2).argmax(1) - 7).astype(np.float32); v[n < least] = np.nan; return v


def table(new, old, w, cell, many):
    ""
    wi = np.rint(w).astype(np.int64) - FIRST; k = np.flatnonzero((new != NONE) & (old != NONE) & (wi >= 0) & (wi < LAST - FIRST)); return middles(new[k] - old[k], cell[k] * (LAST - FIRST) + wi[k], many * (LAST - FIRST)).reshape(many, LAST - FIRST)


def profile(M, width=7):
    ""
    P, S, C = np.zeros(M.shape[1], int), np.zeros(M.shape[1]), np.isfinite(M).sum(0); last = 0
    for k in range(M.shape[1]):
        v = M[:, k][np.isfinite(M[:, k])]
        if len(v) >= .2 * max(C.max(), 1): u, c = np.unique(v, return_counts=True); last, S[k] = int(u[c.argmax()]), c.max() / len(v)
        P[k] = last
    h = width // 2; return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(P, h, mode="edge"), width), 1).astype(int), S, C


def differences(new, old, w, a, z):
    ""
    cell, many = cells(a, z); P, S, C = profile(table(new, old, w, cell, many)); out = [(FIRST + k, int(p), int(q)) for k, p, q in zip(range(1, len(P)), P, P[1:]) if p != q]; return ([(FIRST, 0, int(P[0]))] if P[0] else []) + out, P, S


def place(new, old, w, cell, many, at, p, q, span=9):
    ""
    k = np.flatnonzero((new != NONE) & (old != NONE) & (w > at - span) & (w < at + span)); up = ((new[k] - old[k] - p) * np.sign(q - p)) > 0; wi = np.floor(w[k] - (at - span)).astype(np.int64); m = 2 * span; key = cell[k] * m + wi; lo, hi = (np.bincount(key[x], minlength=many * m).reshape(many, m) for x in (~up, up))
    right = np.concatenate((hi.sum(1)[:, None], np.cumsum(lo, 1) + hi.sum(1)[:, None] - np.cumsum(hi, 1)), 1); v = right.argmax(1) + at - span; n = np.maximum((lo + hi).sum(1), 1); ok = (right.max(1) >= .8 * n) & (lo.sum(1) >= 50) & (hi.sum(1) >= 50); v = np.where(ok, v, np.nan).astype(float); sector = np.arange(many) % SECTORS
    every = np.nanmedian(v) if ok.any() else float(at); mid = np.array([np.nanmedian(v[sector == s]) if ok[sector == s].any() else every for s in range(SECTORS)])[sector]; return np.where(np.abs(v - mid) <= 4, v, mid), float(ok.mean())


def zone(G, kind, num, start, free, part, threads, run=None):
    ""
    import blocks, exact
    from circle import Zone
    free = free & ~G.held; e = np.flatnonzero(free[G.i] | free[G.j]); nodes = np.unique(np.concatenate((G.i[e], G.j[e]))); new = np.full(G.n, -1, np.int32); new[nodes] = np.arange(len(nodes), dtype=np.int32); Z = Zone(G, e, nodes, new, free[nodes], start[nodes]); n, y, rep = blocks.solve(Z, start[nodes].astype(np.int32), part[nodes], threads=threads); c, bound = exact.check(Z, n, y); full = start.copy(); full[nodes] = n; return full, c == bound, Z.cost(start[nodes]) / 1000 - c


def undo(G, kind, num, part, m, old, w, a, z, say=print, threads=4, reach=(5, 8), rounds=3):
    ""
    cell, many = cells(a, z); sheet = np.flatnonzero(G.i >= m); count = np.maximum(np.bincount(G.i[sheet], minlength=G.n), 1); rep = dict(cost_free=G.cost(num) / 1000, rounds=[]); full = num; near = np.zeros(m, bool)
    for r in range(rounds):
        D, P, S = differences(full[:m], old, w, a, z); say("whole turns by which the new numbers differ (winding, from, to):", D, "| difference by winding", dict(zip(range(FIRST, LAST, 5), P[::5].tolist())), "| share of the cells that have it", dict(zip(range(FIRST, LAST, 5), S[::5].round(2).tolist())))
        if not D: break
        shift, free = np.zeros(G.n, np.int32), np.zeros(G.n, bool); did = []
        for at, p, q in D: v, clean = place(full[:m], old, w, cell, many, at, p, q); x = w - v[cell]; shift[:m] -= (q - p) * (x >= 0); free[:m] |= np.abs(x) <= reach[0]; near |= np.abs(x) <= reach[1]; did.append(dict(winding=at, change=q - p, place=[round(float(y), 1) for y in np.percentile(v, (5, 50, 95))], cells_with_a_clean_border=round(clean, 2)))
        if len(sheet): shift[m:] = np.round(np.bincount(G.i[sheet], shift[G.j[sheet]], G.n) / count).astype(np.int32)[m:]; free[G.i[sheet[free[G.j[sheet]]]]] = True
        start = full + shift; start[G.held] = full[G.held]; t = time.time(); full, ok, gain = zone(G, kind, full, start, free, part, threads); rep["rounds"].append(dict(undone=did, proven=bool(ok), free=round(float(free[:m].mean()), 4), gained_by_solving=round(gain, 1), seconds=round(time.time() - t))); say("undone:", json.dumps(rep["rounds"][-1]))
    rep["left"] = [list(x) for x in differences(full[:m], old, w, a, z)[0]]
    if near.any():
        free = np.zeros(G.n, bool); free[:m] = near; free[G.i[sheet[free[G.j[sheet]]]]] = True; t = time.time(); wide, ok, gain = zone(G, kind, full, full, free, part, threads); left = differences(wide[:m], old, w, a, z)[0]; rep["wider"] = dict(free=round(float(near.mean()), 4), proven=bool(ok), gained=round(gain, 3), other_numbers=round(float((wide[:m] != full[:m]).mean()), 5), turns_still_as_decided=not left, seconds=round(time.time() - t)); say("a wider zone:", json.dumps(rep["wider"]))
        if not left: full = wide
    rep["cost"] = G.cost(full) / 1000; return full, rep


def across(w, a, z, spot, versions):
    ""
    c, many = cells(a, z); v = w - spot[c]; o, i = (v >= 3) & (v < 5), (v <= -3) & (v > -5); out = {}
    for k, n in versions.items():
        f = lambda q: (np.bincount(c[q], n[q], many), np.bincount(c[q], minlength=many))
        (x, nx), (y, ny) = f(o & (n != NONE)), f(i & (n != NONE)); out[k] = np.where((nx >= 30) & (ny >= 30), x / np.maximum(nx, 1) - y / np.maximum(ny, 1), np.nan)
    return out


def spots(w, a, z, field):
    ""
    c, many = cells(a, z); k = c * 160 + np.clip(np.floor(w).astype(np.int64), 0, 159); low, up = (np.bincount(k[q], minlength=many * 160).reshape(many, 160) for q in (field == 0, field != 0)); right = np.cumsum(low, 1) + up.sum(1)[:, None] - np.cumsum(up, 1); v = right.argmax(1) + 1.; ok = (right.max(1) >= .85 * (low + up).sum(1)) & (low.sum(1) > 100) & (up.sum(1) > 100); return np.where(ok, v, np.nan)


def by_height(w, a, z, S, choice, versions):
    ""
    out = {}; n = S["n"].astype(np.int32); pick = lambda c: np.flatnonzero((S["choice"] == np.array(c, bool)).all(1))
    for k, name in enumerate(S["name"].tolist()):
        c = [pick([v if x == k else choice[x] for x in range(len(choice))]) for v in (False, True)]
        if not all(len(x) for x in c): out[name] = "no pair of choices"; continue
        A = across(w, a, z, spots(w, a, z, np.where(n == NONE, 0, S["d"][c[1][0]].astype(np.int32) - S["d"][c[0][0]])), versions); lay = np.arange(24 * SECTORS) // SECTORS; T = {}
        for v in versions:
            if v == "decided": continue
            e = A[v] - A["decided"]; q = np.isfinite(e); T[v] = dict(cells=int(q.sum()), as_decided=round(float((np.abs(e[q]) < .5).mean()), 3) if q.any() else None, middle=round(float(np.median(e[q])), 2) if q.any() else None, by_height={int(LOW + LAYER * h): [int((q & (lay == h)).sum()), int((np.abs(e[q & (lay == h)]) < .5).sum())] for h in range(24) if (q & (lay == h)).any()})
        out[name] = dict(winding=float(S["winding"][k]), decided_in=bool(choice[k]), **T)
    return out
