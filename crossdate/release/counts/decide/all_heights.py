"""The count over all heights: all crossings in one graph, solved exactly."""
import glob, json, math, os, re, shutil, subprocess, sys, time
import numpy as np
IN, OUT, TMP = os.environ.get("IN", "/kaggle/input"), os.environ.get("OUT", "/kaggle/working/"), os.environ.get("TMPD", "/tmp/world/"); SPLIT = os.environ.get("SPLIT", "split_all.npz"); STEP, TIE = float(os.environ.get("STEP", "1")), float(os.environ.get("TIE", "1.5")); DR, INNER, NONE, HIGH = 14.95, 57.5, -9999, 200; os.makedirs(TMP, exist_ok=True)
LIFT = dict(z=[7500, 8000, 8500, 9000, 9500, 10000, 10500, 11000, 11500, 12000, 12500, 13000, 13500, 14000, 14500, 15000, 15500, 16000, 16500, 17000, 17500], lift=[1.03, 0.99, 0.92, 0.89, 1.0, 1.11, 1.1, 0.98, 0.75, 0.48, 0.3, 0.27, 0.23, 0.08, -0.01, -0.02, -0.03, -0.04, 0.08, 0.31, 0.43]); CAP = .49
what = sys.argv[1] if len(sys.argv) > 1 else "everything"; mode = sys.argv[2] if len(sys.argv) > 2 else ""; held_out = mode.startswith("held"); said = lambda letter, other: float((re.findall(rf"_{letter}([\d.]+)", mode) or [other])[0]); STEP, SHEETS = said("x", STEP), said("s", 0); PRICE = mode.split("_")[1] if "_" in mode else ""; BY_HEIGHT = bool(re.search(r"_h(_|$)", mode)); bands = lambda name: __import__("steps").read(os.environ.get("BANDS") or "14754 16363 | 11500 1e9 | -1e9 1e9") if re.search(r"_f(_|$)", name) else None; T0 = time.time(); LOWER = (re.findall(r"_lo(h|[bw][\d.]+?)(?:s[\d.]+)?(?:_|$)", mode) or [None])[0]; SOFT = float((re.findall(r"_lo[a-z][\d.]*s([\d.]+)", mode) or [1])[0]); BORDER, MARGIN, NEAR_TOP, BASE = float(os.environ.get("BORDER", "12000")), 1e9, 600., "held_lr.2_x2_s4_h"
find = lambda name: sorted(glob.glob(f"{IN}/**/{name}", recursive=True)); K = ("ray", "level", "winding", "turn", "z", "official"); at_ = lambda w, a, z: np.c_[z, (w + a) * DR * np.sin(2 * np.pi * a), (w + a) * DR * np.cos(2 * np.pi * a)].astype(np.float32)


def peak():
    try: import resource; return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    except ImportError: pass
    import ctypes; m = (ctypes.c_size_t * 10)(); ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p; ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentProcess()), m, ctypes.sizeof(m)); return round(m[1] / 1e9, 2)


def say(*a): print(f"[{what} {mode} {time.time() - T0:6.0f} s {peak():5.2f} GB]", *a, flush=True)


def load(name):
    with np.load(TMP + name) as f: return {k: f[k] for k in f.files}


def world():
    files = sorted(find("table_*.npz"), key=lambda f: int(os.path.basename(f).split("_")[1])); parts = []
    for f in files:
        with np.load(f) as g: parts.append({k: g[k] for k in K})
    T = {k: np.concatenate([p[k] for p in parts]) for k in K}; size = [len(p["ray"]) for p in parts]; del parts; assert T["level"].max() < 1024; key = T["ray"].astype(np.int64) * 1024 + T["level"]
    first, back = np.unique(key, return_index=True, return_inverse=True)[1:]; assert (T["winding"] == T["winding"][first][back]).all(), "one crossing, two places"; T = {k: v[first] for k, v in T.items()}; T["turn"] = np.clip(T["turn"], 0, 1 - 1e-7).astype(np.float32); n = len(first); np.savez(TMP + "T.npz", **T)
    say([os.path.basename(f) for f in files], size, "crossings", n, "rays", len(np.unique(T["ray"])), "official rays", len(np.unique(T["official"])), "heights", T["z"].min(), T["z"].max())
    at, codes, rho = 0, [], T["winding"].astype(np.float64) + T["turn"]
    for f, s in zip(files, size):
        with np.load(find(os.path.basename(f).replace("table", "ties"))[0]) as g:
            k = np.flatnonzero(g["runs"]); a, b = g["i"], g["j"]; assert max(a.max(), b.max()) < s; i, j = back[at + a[k]].astype(np.int64), back[at + b[k]].astype(np.int64); dt = T["turn"][i].astype(np.float64) - T["turn"][j]; dw = rho[i] - rho[j] - dt + np.round(dt); far = np.linalg.norm(at_(T["winding"][i[::50]], T["turn"][i[::50]], T["z"][i[::50]]) - at_(T["winding"][j[::50]], T["turn"][j[::50]], T["z"][j[::50]]), axis=1)
            say(os.path.basename(f), "ties", len(a), "with a sheet", len(k), "| windings apart 50/99/100%", np.percentile(np.abs(dw), [50, 99, 100]).round(3), "voxels apart 50/99%", np.percentile(far, [50, 99]).round(1)); assert np.percentile(np.abs(dw), 99) < .6, "the ties don't belong to these rows"
        codes.append(np.minimum(i, j) * n + np.maximum(i, j)); at += s
    codes = np.unique(np.concatenate(codes)); i, j = (codes // n).astype(np.int32), (codes % n).astype(np.int32); d = np.round(T["turn"][i].astype(np.float64) - T["turn"][j]).astype(np.int8); assert (T["ray"][i] != T["ray"][j]).all(); np.savez(TMP + "links.npz", i=i, j=j, d=d); say("links", len(i), "through angle 0", int((d != 0).sum())); del codes, i, j, d
    from scipy.spatial import cKDTree
    with np.load(find("pieces_all.npz")[0]) as g: P = dict(winding=g["w200"].astype(np.float32) / 200, turn=g["a65536"].astype(np.float32) / 65536, z_scan=g["z4"].astype(np.float32) / 3, part=g["piece"].astype(np.int64), turns=g["turns"].astype(np.int32), area=g["area"]); w200 = g["w200"]
    with np.load(find("fitz_pieces.npz")[0]) as g: zf, chk = g["z4"].astype(np.float32) / 3, g["check_w200"]
    m = len(w200); k = np.sort(np.random.default_rng(0).choice(m, len(zf), replace=False)) if len(zf) != m else np.arange(m); assert len(w200[k][::1000]) == len(chk) and (w200[k][::1000] == chk).all(), "other points than the fit's heights"
    X = at_(P["winding"], P["turn"], P["z_scan"]); off = zf - P["z_scan"][k]; test = np.random.default_rng(1).random(len(k)) < .05; fill = lambda known, val, x: (lambda d, q: ((val[q] / (d + 2)).sum(1) / (1 / (d + 2)).sum(1)).astype(np.float32))(*cKDTree(X[known]).query(x, k=4, workers=int(os.environ.get("KD_THREADS", "4"))))
    e = np.abs(fill(k[~test], off[~test], X[k[test]]) - off[test]); say("points on pieces", m, "with the fit's height", len(k), "| height of the others from 4 neighbours, error on left-out ones 50/95/99%", np.percentile(e, [50, 95, 99]).round(2), "voxels; fit's height minus the scan's 5/50/95%", np.percentile(off, [5, 50, 95]).round(1))
    P["z"] = P["z_scan"] + (fill(k, off, X) if len(k) != m else off); P["z"][k] = zf
    np_ = int(P["part"].max()) + 1; c = np.maximum(np.bincount(P["part"], minlength=np_), 1); mean = lambda v: np.bincount(P["part"], v, np_) / c; ang = np.arctan2(mean(np.sin(2 * np.pi * P["turn"])), mean(np.cos(2 * np.pi * P["turn"]))) / 2 / np.pi % 1
    block = (np.floor(ang * 12) * 7919 + np.floor((mean(P["z"]) - 15000) / 220) * 104729 + np.floor(mean(P["winding"]) / 8) * 1299709).astype(np.int64); half = np.random.default_rng(5).integers(0, 2, 1 << 16)[(block * 2654435761 >> 8) % (1 << 16)]
    with np.load(SPLIT) as g: ph = g["part_half"]
    inside = np.bincount(P["part"], (P["z_scan"] > 14950) & (P["z_scan"] < 16150), np_) > 0; ph = np.r_[ph, np.full(max(0, np_ - len(ph)), -1, np.int8)][:np_]; half = np.where(ph >= 0, ph, np.where(inside, 2, half)); P["half"] = half[P["part"]].astype(np.int8); np.savez(TMP + "pieces.npz", **P)
    say("parts", np_, "in the slab", int(inside.sum()), "of them with held.npz's half", int((inside & (ph >= 0)).sum()), "| points in the first half, other half, neither", [int((P["half"] == h).sum()) for h in (0, 1, 2)])


def crossings():
    ""
    T = load("T.npz"); n = len(T["ray"])
    if not held_out: return T, np.ones(n, bool), np.zeros(n, bool)
    st = np.flatnonzero(np.r_[True, T["ray"][1:] != T["ray"][:-1]]); b = (np.floor(T["turn"] * 36).astype(int) * 3 + np.floor((T["z"] - 14900) / 200).astype(int)) % 11 == 0; b = np.repeat(np.logical_or.reduceat(b, st), np.diff(np.r_[st, n])); out = (T["official"] % 10 == 0) & ~b; return T, ~b & ~out, out


def solve():
    import blocks, cuts, exact, prices, numbers_ties as N, ties as B
    T, used, _ = crossings()
    if LOWER:
        with np.load(os.environ.get("UPPER") or find(f"n_{BASE}.npz")[0]) as g: whole = {k: g[k] for k in g.files}
        assert (whole["ray"] == T["ray"][used]).all() and (whole["level"] == T["level"][used]).all(), "other rows"; import lower_price as LP; q = np.flatnonzero(used); q = q[(T["z"][q] >= BORDER) & (T["z"][q] < BORDER + 2000)]; m = np.searchsorted(np.flatnonzero(used), q); k = np.flatnonzero((T["ray"][q][1:] == T["ray"][q][:-1]) & (whole["n"][m][1:] != NONE) & (whole["n"][m][:-1] != NONE) & (np.diff(q) < 40)) + 1; tq, wq, nq = T["turn"][q].astype(np.float64), T["winding"][q].astype(np.float64), whole["n"][m].astype(np.int32); da = tq[k] - tq[k - 1]; wr = (da + .5) % 1 - .5; dw = wq[k] + tq[k] - wq[k - 1] - tq[k - 1] - wr; dn = nq[k] - nq[k - 1] + np.round(da - wr); sg = np.where(dw < 0, -1, 1); rate, S_ = LP.rate(dn * sg, dw * sg, tq[k], wq[k])
        say("turns per official turn, z", int(BORDER), "to", int(BORDER + 2000), "windings 64 to 128 by 8:", rate[:, 8:16].mean(0).round(3).tolist(), "over all", round(float((rate * S_)[:, 8:16].sum() / max(S_[:, 8:16].sum(), 1)), 3)); low_rows = np.flatnonzero(T["z"][used] < BORDER + MARGIN); used = used & (T["z"] < BORDER + MARGIN); top = whole["n"][low_rows].astype(np.int32); del q, m, k, tq, wq, nq, da, wr, dw, dn, sg
    row = np.flatnonzero(used); t = {k: T[k][row] for k in ("ray", "winding", "turn", "z", "level")}; new = np.cumsum(used) - 1; n = len(row); L = load("links.npz"); k = used[L["i"]] & used[L["j"]]; i, j, d = new[L["i"][k]].astype(np.int32), new[L["j"][k]].astype(np.int32), L["d"][k]; del k, L, T, new; say("crossings", n, "links", len(i))
    P = load("pieces.npz"); q = P["half"] == 0 if held_out else np.ones(len(P["half"]), bool)
    if LOWER and mode.endswith("_tA"):
        with np.load("split_first.npz") as g: sub = g["sub"]
        q = q & (sub[np.minimum(P["part"], len(sub) - 1)] == 0)
    0; ti, tj, td, _ = B.ties(t, {k: v[q] for k, v in P.items()}, weight=1.); say("ties", len(ti)); del P, q
    step0, same, off, lo, hi = N.steps(t); del lo, hi; both = N._both_ways(n, np.r_[i, ti, ti], np.r_[j, tj, tj], np.r_[d, td, td].astype(np.int8), np.r_[np.ones(len(i), np.float32), np.full(2 * len(ti), TIE / 2, np.float32)]); step, own, other, changed = N._steps_put_right(step0, off, both); del both
    weight = (3 * np.clip((own + .5) / (own + other + .5), .1, 1)).astype(np.float32) * np.float32(STEP); a = np.flatnonzero(same).astype(np.int32); w = t["winding"]; held_top = (t["z"] >= BORDER) & (top != NONE) if LOWER else np.zeros(n, bool); fixed = np.flatnonzero(held_top | ((w < INNER) & (np.abs(w - np.round(w)) < .3))); fixed_at = np.where(held_top, top, np.round(w).astype(np.int32))[fixed] if LOWER else np.round(w[fixed]); full = weight[a]; more = PRICE; say("steps", len(a), "put right by votes", changed, "fixed", len(fixed))
    less = full
    if more == "file" or more.startswith(("lr", "sh")):
        if more.startswith("sh"): key, val, lr = t["ray"][a].astype(np.int64) * 1024 + t["level"][a], {}, np.zeros(len(a), np.float32)
        else:
          with np.load((sorted(glob.glob(TMP + "prices.npz")) or find("prices.npz"))[0]) as g: key = g["ray"].astype(np.int64) * 1024 + g["level"]; val = {k: g[k] for k in ("more", "less") if k in g.files}; lr = g["lr"].astype(np.float32) if more != "file" else None
        o = np.argsort(key); mine = t["ray"][a].astype(np.int64) * 1024 + t["level"][a]; p = o[np.minimum(np.searchsorted(key[o], mine), len(key) - 1)]; there = key[p] == mine
        if lr is not None: share = float(more[2:]); val["more"] = np.clip(.5 * (np.log((1 - share) / share) - np.nan_to_num(lr, nan=0.)), -3, 3).astype(np.float32); say("price of one more from the odds,", share, "of the steps taken as short of a turn before looking; steps that v3 hasn't seen:", round(float((~np.isfinite(lr[p]) | ~there).mean()), 4))
        for k, v in val.items(): hit = there & np.isfinite(v[p]); val[k] = np.where(hit, v[p] * STEP, full).astype(np.float32); say("steps with a price of their own for one", k, round(float(hit.mean()), 4), "| lower than the full one", round(float((val[k] < full).mean()), 4))
        if lr is not None and BY_HEIGHT:
            lift = np.interp(t["z"][a], LIFT["z"], LIFT["lift"]); base = np.log((1 - share) / share); low = np.maximum(base - lift, min(base, np.log((1 - CAP) / CAP))); val["more"] = np.where(there, np.clip(.5 * (low - np.nan_to_num(lr[p], nan=0.)), -3, 3) * STEP, full).astype(np.float32)
            say("share by height:", {int(h): round(float(np.median(1 / (1 + np.exp(low[(t["z"][a] >= h) & (t["z"][a] < h + 1000)])))), 3) for h in range(7000, 18000, 1000) if ((t["z"][a] >= h) & (t["z"][a] < h + 1000)).any()}); del lift, low
        if LOWER and LOWER != "h":
            import near; Lo = np.full(n, np.nan, np.float32); Lo[a] = np.where(there, lr[p], np.nan); plain = N._both_ways(n, i, j, d, np.ones(len(i), np.float32)); ray_ = np.repeat(np.arange(len(off) - 1, dtype=np.int32), np.diff(off)); Ls, Lm = near.near_odds(off, ray_, plain[0], plain[1], Lo); del plain, ray_; e = LP.odds(Lo[a], Ls[a], Lm[a], json.load(open("lower2_fit.json"))["b"]); far_ = float(LOWER[1:]); weak = np.clip(1 - Lm[a] / far_, 0, 1); u_ = np.zeros(len(a)); zone = (w[a] >= 64) & (w[a] < 124) & (t["z"][a] < BORDER)
            dl = np.r_[0, np.diff(t["level"].astype(np.int32))] * same; wr = (np.r_[0, np.diff(t["turn"].astype(np.float64))] + .5) % 1 - .5; run = (np.r_[0, np.diff(w.astype(np.float64) + t["turn"])] - wr) * same; way_ = np.repeat(np.where(np.add.reduceat(dl * run, off[:-1]) < 0, -1, 1), np.diff(off))[a]; run = np.abs(run[a]); seen_ = step[a] * way_
            if LOWER[0] == "w": u_ = np.zeros(len(a)); nt = t["z"][a] < BORDER + NEAR_TOP; _, c_, q_ = LP.constants(e[nt], seen_[nt], run[nt], LP.cell(np.minimum(t["z"][a][nt], BORDER - 1), t["turn"][a][nt], w[a][nt]), rate, most=6., weak=weak[nt]); u_[nt] = c_[q_] * weak[nt]; c_ = np.zeros(len(a)) if not len(c_) else np.where(nt, np.r_[c_[q_], 0][np.where(nt, np.cumsum(nt) - 1, -1)], 0.); q_ = np.arange(len(a)); say("c by cell, 10, 50, 90%:", np.percentile(c_[q_][zone], (10, 50, 90)).round(2).tolist())
            say("setting", LOWER, "| m7 counts per 60 official turns", round(60 * float(seen_[zone].sum() / run[zone].sum()), 1), "| expected with the hidden sheets", round(60 * float((.978 * seen_ + 1 / (1 + np.exp(-(e + u_))))[zone].sum() / run[zone].sum()), 1), "| price of one more 10, 50, 90%, by height", np.percentile(val["more"][zone], (10, 50, 90)).round(2).tolist(), "measured", np.percentile(np.clip(-(e + u_), -6, 6)[zone], (10, 50, 90)).round(2).tolist()); val["more"] = (np.clip(-(e + u_), -6, 6) if LOWER[0] == "w" else weak * val["more"] + (1 - weak) * np.clip(-e, -6, 6)).astype(np.float32); say("price of one more now, 10, 50, 90%", np.percentile(val["more"][zone], (10, 50, 90)).round(2).tolist(), "| divided by", SOFT); del Lo, Ls, Lm, e, u_, dl, wr, run, way_, seen_, zone
        if SOFT != 1: val["more"] = val["more"] / np.float32(SOFT); full = full / np.float32(SOFT)
        more, less = val["more"], val.get("less", full); del key, val, o, mine, p, there
    else: more = full * np.float32(more)
    dl = np.r_[0, np.diff(t["level"].astype(np.int32))] * same; wr = (np.r_[0, np.diff(t["turn"].astype(np.float64))] + .5) % 1 - .5; run = (np.r_[0, np.diff(w.astype(np.float64) + t["turn"])] - wr) * same; way = np.repeat(np.where(np.add.reduceat(dl * run, off[:-1]) < 0, -1, 1), np.diff(off))[a].astype(np.int8); del dl, wr, run
    bi, bj, bd, bu, bl = (np.zeros(0, x) for x in (np.int32, np.int32, np.int8, np.float32, np.float32)); f = find("bridges*.npz") if PRICE == "file" or PRICE.startswith("lr") else []
    if f:
        with np.load(f[0]) as g: B_ = {k: g[k] for k in g.files}
        mine = t["ray"].astype(np.int64) * 1024 + t["level"]; seek = lambda r, l: (lambda q, p: np.where(mine[p] == q, p, -1))(*(lambda q: (q, np.minimum(np.searchsorted(mine, q), n - 1)))(r.astype(np.int64) * 1024 + l)); assert (np.diff(mine) > 0).all(); bi, bj = seek(B_["ray_i"], B_["level_i"]), seek(B_["ray_j"], B_["level_j"]); k = (bi >= 0) & (bj >= 0); bi, bj, bd, bu, bl = bi[k], bj[k], B_["d"][k], B_["up"][k], B_["down"][k]; say("bridges", len(k), "with both ends in the graph", int(k.sum()))
    k, sd, su, sl = prices.bends(step[a], way, full, more, less); lone = np.ones(len(i), np.float32); tie = np.full(len(ti), TIE, np.float32); E = dict(i=np.r_[a[k] - 1, bi, i, ti].astype(np.int32), j=np.r_[a[k], bj, j, tj].astype(np.int32), d=np.r_[sd, bd, d, td].astype(np.int8), up=np.r_[su, bu, lone, tie].astype(np.float32), down=np.r_[sl, bl, lone, tie].astype(np.float32), kind=np.r_[np.zeros(len(k) + len(bi), np.int8), np.ones(len(i), np.int8), np.full(len(ti), 2, np.int8)], fixed=fixed.astype(np.int32), value=fixed_at.astype(np.int16), nodes=np.int64(n)); del k, sd, su, sl
    del i, j, d, ti, tj, td, lone, tie, bi, bj, bd, bu, bl, more, less, step0, own, other, weight; begin = np.round(w).astype(np.int32); part = np.floor((t["z"] - t["z"].min()) / HIGH).astype(np.int16)
    if SHEETS:
        import nodes
        with np.load((sorted(glob.glob(TMP + "phi.npz")) or find("phi.npz"))[0]) as g: q = np.flatnonzero((g["block"] >= 0) & np.isfinite(g["phi"])); key = g["ray"][q].astype(np.int64) * 1024 + g["level"][q]; block, phi = g["block"][q], g["phi"][q].astype(np.float32)
        mine = t["ray"].astype(np.int64) * 1024 + t["level"]; assert (np.diff(mine) > 0).all(); p = np.minimum(np.searchsorted(mine, key), n - 1); hit = mine[p] == key; say("v3's position is known at", round(100 * float(hit.sum() / n), 2), "% of the crossings"); si, sj, sd, sw, many, begin = nodes.sheet_nodes(p[hit], block[hit], phi[hit], t["turn"], n, begin, SHEETS); del key, mine, p, hit, block, phi, q
        E.update(i=np.r_[E["i"], si], j=np.r_[E["j"], sj], d=np.r_[E["d"], sd], up=np.r_[E["up"], sw], down=np.r_[E["down"], sw], kind=np.r_[E["kind"], np.full(len(si), 3, np.int8)], nodes=np.int64(many)); part = np.r_[part, np.zeros(many - n, np.int16)]; part[si] = part[sj]; say("v3's sheets", many - n, "with", len(si), "crossings on them"); del si, sj, sd, sw
    if LOWER:
        hold = np.zeros(int(E["nodes"]), bool); hold[E["fixed"]] = True; keep = ~(hold[E["i"]] & hold[E["j"]]); say("edges between two held crossings left out", int((~keep).sum()), "of", len(keep)); E.update({k: E[k][keep] for k in ("i", "j", "d", "up", "down", "kind")}); del hold, keep
    kind = E["kind"]; G = cuts.Graph(E); del E; say("numbers fall along", round(float((way < 0).mean()), 4), "of the steps; edges", len(G.i))
    T_ = int(os.environ.get("THREADS", "4"))
    if bands(mode): import steps; num, rep = steps.solve(G, n, t["z"], bands(mode), begin, part, say, T_); c, bo = rep["cost"], rep["bound"]; say("in steps, the best-seen heights first:", json.dumps(rep["steps"]))
    else: num, y, rep = blocks.solve(G, begin, part, say, T_); c, bo = exact.check(G, num, y); del y
    if LOWER:
        own_ = num.copy(); q = top != NONE; own_[:n][q] = top[q]; e_ = np.flatnonzero(kind == 3)
        if len(e_): x_ = own_[G.j[e_]] - G.d[e_]; o_ = np.lexsort((x_, G.i[e_])); no_, wo_ = G.i[e_][o_], G.up[e_][o_].astype(np.int64); f_ = np.flatnonzero(np.r_[True, np.diff(no_) != 0]); cs_ = np.cumsum(wo_); before = np.r_[0, cs_[f_[1:] - 1]]; tot = np.diff(np.r_[before, cs_[-1]]); at_mid = np.searchsorted(cs_, before + (tot + 1) // 2); own_[no_[f_]] = x_[o_][at_mid]
        say("BY HEIGHT'S OWN NUMBERS cost", exact.check(G, own_, np.zeros(len(G.i), np.int32))[0], "in this graph; this solution", c, "| other numbers under the border", round(100 * float((num[:n] != top)[q & (t["z"] < BORDER)].mean()), 3), "%")
    r = num[G.j] - num[G.i] - G.d; say("COST", c, "LOWER BOUND", bo, "proven" if c == bo else "NOT PROVEN")
    if os.environ.get("FORCE") == mode: np.savez(TMP + "graph.npz", z=t["z"], num=num, part=part, kind=kind, m=n, n=G.n, **{k: getattr(G, k) for k in ("i", "j", "d", "up", "down", "held", "fixed", "value")})
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    comp = connected_components(coo_matrix((np.ones(len(G.i), np.int8), (G.i, G.j)), shape=(G.n, G.n)), directed=False)[1][:n]; ok = np.zeros(comp.max() + 1, bool); ok[comp[fixed]] = True; loose = ~ok[comp]; num = np.where(loose, NONE, num[:n]); x = ((np.r_[0, np.diff(num)] - step) * same)[a] * way; good = ~loose[a]; share = lambda m: round(100 * float(m.mean()), 2)
    rep.update(cost=c, bound=bo, crossings=n, edges=len(G.i), tied_to_nothing=int(loose.sum()), steps_one_more=share(x[good] == 1), steps_more=share(x[good] > 1), steps_fewer=share(x[good] < 0), links_broken=share(r[kind == 1] != 0), ties_broken=share(r[kind == 2] != 0), v3s_sheets_broken=share(r[kind == 3] != 0) if SHEETS else None, peak_gb=peak()); 0
    if LOWER:
        k = low_rows; new_ = np.where(t["z"] >= BORDER, top, num); full_n = whole["n"].astype(np.int32); q = (t["z"] < BORDER) & (num != NONE) & (top != NONE); rep.update(border=BORDER, below=int((t["z"] < BORDER).sum()), other_number=share(num[q] != top[q])); full_n[k] = new_; np.savez_compressed(OUT + f"n_{mode}.npz", n=full_n.astype(np.int16), ray=whole["ray"], level=whole["level"])
    else: np.savez_compressed(OUT + f"n_{mode}.npz", n=num.astype(np.int16), ray=t["ray"], level=t["level"]); json.dump(rep, open(OUT + f"solve_{mode}.json", "w"))
    q = (t["z"] > 14700) & (t["z"] < 16400); LOWER or np.savez_compressed(OUT + f"slab_{mode}.npz", n=num[q].astype(np.int16), **{k: t[k][q] for k in ("level", "winding", "turn", "z")}); say("SOLVED", json.dumps(rep))


Z0, Z1, DZ, FIRST, LAST, NJ = 7377., 17610., 24., 46, 150, 360


def stretch(job):
    import lay as Y
    k0, k1, nk = job; a, b = max(k0 - 8, 0), min(k1 + 8, nk); za, zb = Z0 + a * DZ, Z0 + (b - 1) * DZ; q = (S["z"] > za - 60) & (S["z"] < zb + 60)
    if q.sum() < 100: return k0, np.full((LAST - FIRST + 1, NJ, k1 - k0), np.nan, np.float32), np.zeros((LAST - FIRST + 1, NJ, k1 - k0), np.float32)
    F, _ = Y.lay({k: S[k][q] for k in ("w", "a", "z")}, S["n"][q], FIRST, LAST, za, zb, DR, nj=NJ, dz=DZ); return k0, F.place[:, :, k0 - a:k1 - a], F.seen[:, :, k0 - a:k1 - a]


def numbers(mode):
    ""
    c = re.search(r"_c([01]+)$", mode)
    if not c:
        with np.load(OUT + f"n_{mode}.npz") as f: return f["n"].astype(np.int32)
    with np.load(OUT + f"switches_{mode.split('_')[0]}.npz") as f: k = np.flatnonzero((f["choice"] == [x == "1" for x in c[1]]).all(1))[0]; n = f["n"].astype(np.int32); return np.where(n == NONE, NONE, n + f["d"][k])


def lay():
    global S
    import multiprocessing as mp
    T, used, _ = crossings()
    num = numbers(mode).astype(np.int64)
    S = dict(w=T["winding"][used], a=T["turn"][used], z=T["z"][used], n=np.where(num == NONE, -10000, num)); del T; nk = int(math.ceil((Z1 - Z0) / DZ)) + 1; lo, hi = max(int((S["z"].min() - Z0) / DZ), 0), min(int((S["z"].max() - Z0) / DZ) + 2, nk); jobs = [(k, min(k + 48, hi), nk) for k in range(lo, hi, 48)]
    P, seen = np.full((LAST - FIRST + 1, NJ, nk), np.nan, np.float32), np.zeros((LAST - FIRST + 1, NJ, nk), np.float32); many = int(os.environ.get("POOL", "3")); pool = mp.get_context("fork").Pool(many) if many else None
    for k0, p, s in (pool.imap_unordered(stretch, jobs) if pool else map(stretch, jobs)): P[:, :, k0:k0 + p.shape[2]] = p; seen[:, :, k0:k0 + p.shape[2]] = s; say("heights from", Z0 + k0 * DZ, "laid")
    np.savez_compressed(OUT + f"turns_{mode}.npz", place=P[:, :, lo:hi], seen=seen[:, :, lo:hi], first=FIRST, z0=Z0 + lo * DZ, dz=DZ, heights="fit"); say("written", P.shape, "from node", lo, "to", hi)


def judge():
    import lay as Y, score as C
    from scipy.spatial import cKDTree
    q = np.load(OUT + f"turns_{mode}.npz"); F = Y.Surface(q["place"], q["seen"], int(q["first"]), float(q["z0"]), float(q["dz"])); T, used, ray_out = crossings(); R = dict(rays_m7_alone_side_line={}, pieces={}, added={}); inside = lambda z: (z > q["z0"] + DZ) & (z < q["z0"] + DZ * (q["place"].shape[2] - 2)); bands = [None, *range(7000, 18000, 1000)]
    out = np.flatnonzero(ray_out & inside(T["z"]))
    if len(out):
        r, w, a, z = (T[k][out] for k in ("ray", "winding", "turn", "z")); lev = T["level"][out].astype(np.int32); rho = w.astype(float) + a; same = np.r_[False, r[1:] == r[:-1]]; off = np.r_[np.flatnonzero(~same), len(r)]; lev = np.where(np.repeat(rho[off[1:] - 1] < rho[off[:-1]], np.diff(off)), -lev, lev); A = dict(piece=np.cumsum(~same) - 1, w=w, a=a, z=z, level=lev); num = F.number(w, a, z)
        for h in bands:
            m = np.ones(len(r), bool) if h is None else (z >= h) & (z < h + 1000)
            if m.sum() > 3000: R["rays_m7_alone_side_line"][str(h or "all heights")] = {nm: [c[-1] for c in C.counts(A, x, mask=m)] for nm, x in (("generation 19", w.astype(float)), ("ours", num))}
        say("left-out rays, m7's own counts foreseen 1 and 3 to 7 sheets apart (side line: one-sided steps overrule m7 on purpose)", json.dumps(R["rays_m7_alone_side_line"]))
    seen = (sorted(glob.glob(TMP + "prices.npz")) or find("prices.npz") or [None])[0]
    if held_out and seen:
        with np.load(seen) as g: key, sure = g["ray"].astype(np.int64) * 1024 + g["level"], g["sure"].astype(bool) if "sure" in g.files else None
        if sure is not None:
            o = np.argsort(key); key, sure = key[o], sure[o]; inb = (np.floor(T["turn"] * 36).astype(int) * 3 + np.floor((T["z"] - 14900) / 200).astype(int)) % 11 == 0; R["sure_steps"] = {}
            for nm, sel in (("left-out rays", ray_out), ("left-out blocks", inb)):
                k = np.flatnonzero(sel & inside(T["z"])); mine = T["ray"][k].astype(np.int64) * 1024 + T["level"][k]; p = np.minimum(np.searchsorted(key, mine), len(key) - 1); lev = T["level"][k].astype(np.int32); good = np.r_[False, (np.diff(T["ray"][k]) == 0) & (np.diff(lev) == 1)] & (key[p] == mine) & sure[p]; r, w, a, z = (T[c][k] for c in ("ray", "winding", "turn", "z")); rho = w.astype(float) + a
                st = np.r_[np.flatnonzero(~good), len(k)]; lev = np.where(np.repeat(rho[st[1:] - 1] < rho[st[:-1]], np.diff(st)), -lev, lev); A = dict(piece=np.cumsum(~good) - 1, w=w, a=a, z=z, level=lev); num = F.number(w, a, z)
                for h in bands:
                    m = np.ones(len(k), bool) if h is None else (z >= h) & (z < h + 1000)
                    if (m & good).sum() > 2000: R["sure_steps"].setdefault(nm, {})[str(h or "all heights")] = {x: [c[-1] for c in C.counts(A, v, mask=m)] for x, v in (("generation 19", w.astype(float)), ("ours", num))}
            say("sure steps foreseen 1 and 3 to 7 sheets apart", json.dumps(R["sure_steps"]))
    if seen:
        import missed
        with np.load(seen) as g: key, rise = g["ray"].astype(np.int64) * 1024 + g["level"], g["phase"].astype(np.float32) if "phase" in g.files else None
        if rise is not None:
            o = np.argsort(key); key, rise = key[o], rise[o]; mine = T["ray"][used].astype(np.int64) * 1024 + T["level"][used]; p = np.minimum(np.searchsorted(key, mine), len(key) - 1); rise = np.where(key[p] == mine, rise[p], np.nan); del key, o, mine, p
            num = numbers(mode)
            R["missed_steps"] = missed.table(*(T[k][used] for k in ("ray", "level", "winding", "turn", "z")), num, rise, none=NONE); del rise, num; say("steps on which m7 is a turn short, %: by v3 alone [low, best, high], and in this version", json.dumps({h: {b: [*v["v3"], v["version"]] for b, v in x.items()} for h, x in R["missed_steps"].items()}))
    if held_out:
        P = load("pieces.npz"); place = lambda k: at_(P["winding"][k], P["turn"][k], P["z"][k]); one = np.flatnonzero(P["half"] == 0); k = np.flatnonzero((P["half"] == 1) & (P["winding"] >= 63.5) & (P["winding"] < 129.5) & inside(P["z"])); far = ~np.isfinite(cKDTree(place(one)).query(place(k), distance_upper_bound=24, workers=int(os.environ.get("KD_THREADS", "4")))[0]); k = k[far]; say("points of the other half, more than 24 voxels from the first half's thinned points", len(k)); c, ar, z = np.unique(P["part"][k], return_inverse=True)[1], P["area"][k].astype(float), P["z"][k]
        for nm, x in (("generation 19", P["winding"][k].astype(float)), ("ours", F.number(P["winding"][k], P["turn"][k], z))):
            s = x - P["turns"][k]; bad = ~np.isfinite(s); s = np.where(bad, -200.5, s); r = np.round(s).astype(np.int64); u, iv = np.unique(c * 1000 + r + 300, return_inverse=True); we = np.bincount(iv, ar * ~bad); o = np.lexsort((we, u // 1000)); last = np.r_[np.flatnonzero(np.diff(u[o] // 1000)), len(o) - 1]; best = np.zeros(c.max() + 1); best[u[o][last] // 1000] = u[o][last] % 1000 - 300; near = (np.abs(s - r) < .25) & ~bad; f = lambda m, h: round(100 * float(ar[m & h].sum() / ar[h].sum()), 1)
            for h in bands:
                m = np.ones(len(k), bool) if h is None else (z >= h) & (z < h + 1000)
                if m.sum() > 500: R["pieces"].setdefault(str(h or "all heights"), {})[nm] = [f(near & (r == best[c]), m), f(near & (r != best[c]), m), f(~near, m)]
        say("far half of the pieces: main turn, another, between", json.dumps(R["pieces"]))
    nk = q["place"].shape[2]; a = (np.arange(NJ) + .5) / NJ
    for h in bands:
        zs = float(q["z0"]) + DZ * np.arange(1, nk - 1, 4); zs = zs if h is None else zs[(zs >= h) & (zs < h + 1000)]
        if len(zs): A_, Z_ = np.meshgrid(a, zs, indexing="ij"); R["added"][str(h or "all heights")] = {v: [round(float(e), 1) for e in np.nanpercentile(F.number(np.full(A_.size, float(v)), A_.ravel(), Z_.ravel()) - v, (50, 5, 95))] for v in (64, 78, 92, 108, 124)}
    say("turns added: middle, 5%, 95%", json.dumps(R["added"])); json.dump(R, open(OUT + f"judge_{mode}.json", "w"), indent=1)


def force():
    ""
    import circle, types
    with np.load(TMP + "graph.npz") as f: g = {k: f[k] for k in f.files}
    G = types.SimpleNamespace(**{k: g[k] for k in ("i", "j", "d", "up", "down", "held", "fixed", "value")}); G.n = int(g["n"]); hours = float(os.environ.get("FORCE_HOURS", "2")); out, cost = circle.forced(G, g["kind"], g["num"], g["part"], int(g["m"]), range(57, 122, 4), int(os.environ.get("THREADS", "4")), say, time.time() + 3600 * hours, run=(lambda b: b and __import__("steps").zones(int(g["m"]), g["z"], b, int(os.environ.get("THREADS", "4"))))(bands(mode)))
    np.savez_compressed(OUT + f"forced_{mode}.npz", **out); json.dump(cost, open(OUT + f"forced_{mode}.json", "w"), indent=1)


def versions():
    ""
    import circle
    seen = (sorted(glob.glob(TMP + "prices.npz")) or find("prices.npz") or [None])[0]; T, used, _ = crossings(); t = {k: T[k][used] for k in ("ray", "level", "winding", "turn", "z")}; del T
    with np.load(seen) as g:
        if "phase" not in g.files: sys.exit(f"no rises of v3 in {seen}")
        key, rise = g["ray"].astype(np.int64) * 1024 + g["level"], g["phase"].astype(np.float32)
    o = np.argsort(key); key, rise = key[o], rise[o]; mine = t["ray"].astype(np.int64) * 1024 + t["level"]; p = np.minimum(np.searchsorted(key, mine), len(key) - 1); rise = np.where(key[p] == mine, rise[p], np.nan); del key, o, mine, p; R = circle.Rays(*(t[k] for k in ("ray", "level", "winding", "turn", "z")), rise); say("crossings", R.m, "cells", R.cells)
    N = {os.path.basename(f)[2:-4]: numbers(os.path.basename(f)[2:-4]) for f in sorted(glob.glob(OUT + f"n_{mode}_*.npz"))}; far = (t["winding"] > 100) & (t["winding"] < 116); order = sorted(N, key=lambda k: N[k][far & (N[k] != NONE)].mean()); say("versions, fewest turns first", order); return t, R, {k: N[k] for k in order}, far


HEAD = "turn | winding | v3: good rays | sees fewer, as many, MORE turns than the smaller version, % (5 to 95%) | sectors where seen by a quarter and more | % by sector of 30 degrees || m7 more %"


def round_the_circle():
    ""
    import circle
    t, R, N, far = versions(); order, out = list(N), {}; say(HEAD)
    for x, y in zip(order, order[1:]):
        k = far & (N[x] != NONE) & (N[y] != NONE); many = int(np.median(N[y][k] - N[x][k]))
        for v in range(1, many + 1): out[f"{y} over {x}, turn {v}"] = r = R.test(N[x], N[y], v); say(circle.line(f"{y} over {x}, turn {v}", r))
    for f in sorted(glob.glob(OUT + f"forced_{mode}_*.npz")):
        name = os.path.basename(f)[7:-4]; base = N[name]; say("forced turns of", name)
        with np.load(f) as g:
            for k in g.files: other = np.where(base != NONE, base + g[k], NONE); A, B = (other, base) if k[-1] == "-" else (base, other); out[f"{name} {k}"] = r = R.test(A, B); say(circle.line(f"numbers {k[:-1]} to {int(k[:-1]) + 8}, " + ("weakest turn" if k[-1] == "-" else "one put in"), r))
    json.dump(out, open(OUT + f"circle_{mode}.json", "w"), indent=1); base = os.environ.get("FORCE", "")
    if base not in N: return
    n, each, ways = N[base], {}, {}; keep = lambda name, A, B: ways.update({name + q: v for q, v in R.ways(A, B, zones=(("", 4, 6), ("_near", 2, 3))).items()})
    if os.path.exists(OUT + f"switches_{mode}.npz"):
        with np.load(OUT + f"switches_{mode}.npz") as g:
            on = g["on"]
            for k, name in enumerate(g["name"]):
                c = [np.flatnonzero((g["choice"] == np.where(np.arange(len(on)) == k, v, on)).all(1)) for v in (False, True)]
                if all(len(q) for q in c): keep(f"turn{k + 1}", *(np.where(n == NONE, NONE, n + g["d"][q[0]].astype(np.int32)) for q in c))
            ways.update(open_name=g["name"], open_winding=g["winding"], open_in_base=on)
    if os.path.exists(OUT + f"forced_{base}.npz"):
        opened, info = [float(v[1]) for q, v in ways.items() if q.startswith("turn") and q.endswith("_at")], {}
        with np.load(OUT + f"forced_{base}.npz") as g:
            for q in g.files:
                other = np.where(n != NONE, n + g[q], NONE); A, B = (other, n) if q[-1] == "-" else (n, other); x = R.place(A, np.where(A != NONE, B - A, NONE), 1); at, near = np.nanpercentile(x, [5, 50, 95]) if np.isfinite(x).any() else np.full(3, np.nan), np.abs(A - x[R.cell]) < 1
                info[q] = dict(kind=1 if q[-1] == "+" else -1, zone=int(q[:-1]), place=[round(float(v), 1) for v in at], winding=[round(float(v), 1) for v in np.percentile(t["winding"][near], [5, 50, 95])] if near.any() else None, clear=bool(all(abs(at[1] - o) >= 4 for o in opened)))
                if q[-1] == "+": keep(f"false{q[:-1]}", A, B)
        json.dump(dict(base=base, open_turns=opened, forced=info), open(OUT + f"forced_info_{mode}.json", "w"), indent=1)
    np.savez_compressed(OUT + f"ways_{mode}.npz", **ways); say("ways written:", len(ways), "| every turn of", base, "taken out at its own number; 53 to 63 are certainly true"); say(HEAD)
    for v in range(50, 136): A = np.where(n != NONE, n - (n > v), NONE); each[v] = r = R.test(A, n); say(circle.line(f"turn {v}", r)); keep(f"number{v}", A, n)
    np.savez_compressed(OUT + f"ways_{mode}.npz", **ways); json.dump(each, open(OUT + f"each_{mode}.json", "w"), indent=1)


def every_choice():
    ""
    import circle, switches, types
    t, R, N, far = versions(); base = os.environ["FORCE"]
    with np.load(TMP + "graph.npz") as f: g = {k: f[k] for k in f.files}
    G = types.SimpleNamespace(**{k: g[k] for k in ("i", "j", "d", "up", "down", "held", "fixed", "value")}); G.n, m = int(g["n"]), int(g["m"]); own = g["kind"] <= 1; order, turns = switches.ladder(N, t["winding"], t["turn"], G.i[own], G.j[own], say); del own
    if not turns: return say("no whole turn between the versions")
    on = [order.index(base) >= order.index(x["larger"]) for x in turns]; v = os.environ.get("LAST") or None; near = [abs((x["winding"] or 0) - float(v)) for x in turns] if v else []; late = [near.index(min(near))] if near and min(near) <= 3 else []; say("made last: the combinations with", [turns[k]["name"] for k in late]); choice, d, cost = switches.combine(G, g["kind"], g["num"], g["part"], m, turns, on, N, order, say, int(os.environ.get("THREADS", "4")), time.time() + 3600 * float(os.environ.get("CHOICE_HOURS", "2")), run=(lambda b: b and __import__("steps").zones(int(g["m"]), g["z"], b, int(os.environ.get("THREADS", "4"))))(bands(base)), late=late); name = ["".join("1" if x else "0" for x in c) for c in choice]
    np.savez_compressed(OUT + f"switches_{mode}.npz", ray=t["ray"], level=t["level"], n=N[base].astype(np.int16), choice=choice, d=d, on=np.array(on), name=np.array([x["name"] for x in turns]), winding=np.array([x["winding"] for x in turns], float)); say("choices written, turns in this order:", [f"{x['name']} (winding {x['winding']})" for x in turns], "| the base has", on); say(HEAD); seen = {}
    for k, x in enumerate(turns):
        c = [np.flatnonzero((choice == np.where(np.arange(len(on)) == k, v, on)).all(1)) for v in (False, True)]
        if all(len(q) for q in c): A, B = (np.where(N[base] == NONE, NONE, N[base] + d[q[0]]) for q in c); seen[x["name"]] = r = R.test(A, B); say(circle.line(f"{x['name']}, alone in {base}", r))
    json.dump(dict(base=base, turns=[{q: v for q, v in x.items() if q != "field"} for x in turns], base_has=on, choices={n: c for n, c in zip(name, cost)}, seen=seen), open(OUT + f"switches_{mode}.json", "w"), indent=1)


def seams():
    ""
    T, used, _ = crossings(); new = np.cumsum(used) - 1; z, w = T["z"][used], T["winding"][used]; del T; L = load("links.npz"); k = used[L["i"]] & used[L["j"]]; i, j, d = new[L["i"][k]].astype(np.int32), new[L["j"][k]].astype(np.int32), L["d"][k]; del L, k, new, used
    k = (np.minimum(w[i], w[j]) > INNER); i, j, d = i[k], j[k], d[k]; at = [float(x) for x in os.environ.get("SEAMS", "14754 16363 11500").split()]; mid = (z[i] + z[j]) / 2; k = np.min([np.abs(mid - s) for s in at], 0) < 500; i, j, d = i[k], j[k], d[k]; del mid, k; a, b = z[i], z[j]; out = {}
    for f in sorted(glob.glob(OUT + f"n_{mode}_*.npz")):
        name = os.path.basename(f)[2:-4]; n = numbers(name); ok = (n[i] != NONE) & (n[j] != NONE); bad = n[j] - n[i] != d; out[name] = {}
        for s in at:
            far = np.abs((a + b) / 2 - s); q = {"over it": (a < s) != (b < s), "within 100": far < 100, "100 to 500": (far >= 100) & (far < 500)}; out[name][str(int(s))] = r = {h: [int((v & ok).sum()), round(100 * float(bad[v & ok].mean()), 2) if (v & ok).any() else None] for h, v in q.items()}; say("seam", int(s), name, "links that join two numbers, %:", json.dumps(r))
    json.dump(out, open(OUT + f"seams_{mode}.json", "w"), indent=1); k = np.random.default_rng(3).random(len(i)) < .1; np.savez_compressed(OUT + f"seam_links_{mode}.npz", i=i[k], j=j[k], d=d[k], z_i=np.round(a[k]).astype(np.int16), z_j=np.round(b[k]).astype(np.int16), w=w[i[k]].astype(np.uint8))


if what == "everything":
    run = lambda *a: subprocess.run([sys.executable, "-u", "all_heights.py", *a]).returncode
    said_ = (os.environ.get("MODES") or (open("modes.txt").read() if os.path.exists("modes.txt") else "all_0.3 all_1 held_0.3 held_1")).split(); modes = [m for m in said_ if "=" not in m]; more_ = dict(m.split("=") for m in said_ if "=" in m)
    wide, last = int(os.environ.get("AT_ONCE") or more_.get("at_once", 2)), T0 + 3600 * float(more_["hours"]) if "hours" in more_ else None; end = last and last - 3600 * float(more_.get("keep", 0))
    if run("world"): sys.exit("no world")
    for part, made in (("make_prices.py", "prices.npz"), ("make_phi.py", "phi.npz")):
        if os.path.exists(part): code = subprocess.run([sys.executable, "-u", part], env=dict(os.environ, IN=IN, OUT=TMP)).returncode; ok = os.path.exists(TMP + made); say(part, "ended with", code, made, os.path.getsize(TMP + made) if ok else "MISSING"); ok and shutil.copy(TMP + made, OUT + made)
    say("modes", modes, more_); os.environ["FORCE"] = more_.get("force", ""); "bands" in more_ and os.environ.update(BANDS=more_["bands"].replace(",", " ")); "seams" in more_ and os.environ.update(SEAMS=more_["seams"].replace(",", " "))
    first = int(more_.get("alone", 0))
    for a in [*range(first), *range(first, len(modes), wide)]:
        group = modes[a:a + (1 if a < first else wide)]; ps = [(m, subprocess.Popen([sys.executable, "-u", "all_heights.py", "solve", m], env=dict(os.environ, THREADS=os.environ.get("THREADS", "4" if len(group) == 1 else "3")))) for m in group]
        for m, p in ps:
            try: code = p.wait(timeout=max(1, end - time.time()) if end else None)
            except subprocess.TimeoutExpired: p.kill(); say("solve", m, "STOPPED, out of time"); continue
            if code == 0: run("lay", m); run("judge", m)
            else: say("solve", m, "FAILED")
    left = lambda: (last - time.time()) / 3600 if last else 9.
    for family in sorted({m.split("_")[0] for m in modes}): run("seams", family)
    for family in sorted({m.split("_")[0] for m in modes}):
        if family == os.environ["FORCE"].split("_")[0] and os.path.exists(TMP + "graph.npz"):
            os.environ["CHOICE_HOURS"] = str(round(max(left() * float(more_.get("choice", .5)), .1), 2)); os.environ["LAST"] = more_.get("last", ""); run("choices", family); os.environ["FORCE_HOURS"] = str(round(max(min(left() * .3, 1), .1), 2)); run("force", os.environ["FORCE"])
        run("circle", family); table = OUT + f"switches_{family}.json"
        for c in (list(json.load(open(table))["choices"])[1:] if os.path.exists(table) else []):
            if left() > .3: run("lay", f"{family}_c{c}"); run("judge", f"{family}_c{c}")
    say("FINISHED")
else: {"world": world, "solve": solve, "lay": lay, "judge": judge, "force": force, "circle": round_the_circle, "seams": seams, "choices": every_choice}[what]()
