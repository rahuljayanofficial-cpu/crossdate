"""The inner half's table, links and fixed windings."""
import json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, H + "lib")
import numpy as np, cuts, exact, prices, numbers_ties as N
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
DR, NONE, UNSURE = 14.95, -9999, -9998; ROOT = H + "../../"; AXIS = ROOT + "umbilicus.json"; BANDS = ((18, 24), (25, 34), (35, 44), (45, 54), (55, 60), (20, 60))
t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f} s]", *a, flush=True)


def polar(p):
    ""
    c = np.array(sorted((q["z"], q["y"], q["x"]) for q in json.load(open(AXIS))["control_points"]), float); y, x = p[:, 1] - np.interp(p[:, 0], c[:, 0], c[:, 1]), p[:, 2] - np.interp(p[:, 0], c[:, 0], c[:, 2])
    return np.hypot(y, x) / DR, np.minimum(np.arctan2(y, x) / 2 / np.pi % 1, 1 - 1e-7)


def table(lo=14.5, hi=None, keep=None):
    f = os.environ.get("TABLE") or H + "dl/table_inner.npz"
    with np.load(f) as z: T = {k: z[k] for k in ("ray", "winding", "turn", "z", "level", "p")}
    k = T["winding"] >= lo
    if hi: k &= T["winding"] < hi
    if keep is not None: k &= keep
    return T, k


def renumbered(ray, level, k):
    ""
    r, l = ray[k], level[k].astype(np.int64); cut = np.r_[True, (np.diff(r) != 0) | (np.diff(l) != 1)]; return (np.cumsum(cut) - 1).astype(np.int32)


class World:
    def __init__(s, links="B", fix=(15, 16, 17), hi=None, link_file=None, level=None, keep=None, k=12, quiet=False, pick=None):
        T, use = table(min(fix) - .5, hi, keep); level = T["level"] if level is None else level; row = np.flatnonzero(use); s.row, s.kind, s.fix = row, links, fix; new = np.full(len(use), -1, np.int64); new[row] = np.arange(len(row))
        w, a = T["winding"][row].astype(np.float64), T["turn"][row].astype(np.float64); s.w, s.z, s.p = w, T["z"][row], T["p"][row]; s.true = np.round(w).astype(np.int32); s.clear = np.abs(w - s.true) < .3; s.fit_turn = a
        rho, geo = polar(s.p); s.rho, s.geo = rho, geo; t = dict(ray=renumbered(T["ray"], level, row), level=level[row], z=s.z)
        if links == "A": t.update(winding=T["winding"][row], turn=np.clip(a, 0, 1 - 1e-7).astype(np.float32))
        else: t.update(winding=(rho - geo).astype(np.float32), turn=geo.astype(np.float32)); s.true = s.true + np.round(a - geo).astype(np.int32)
        s.t = t; s.step0, s.same, s.off, s.lo, s.hi_ = N.steps(t); n = len(row); s.n = n; s.after = np.flatnonzero(s.same).astype(np.int32)
        dl = np.r_[0, np.diff(t["level"].astype(np.int32))] * s.same; seam = np.round(np.r_[0, np.diff(t["turn"].astype(np.float64))]) * s.same; s.seam = seam.astype(np.int32); s.way = np.sign(s.step0 + s.seam)[s.after].astype(np.int8); assert (np.abs(s.step0 + s.seam)[s.after] == 1).all()
        s.fixed = np.flatnonzero(np.isin(np.round(w), fix) & (np.abs(w - np.round(w)) < .3)).astype(np.int32); s.value = s.true[s.fixed].astype(np.int16)
        if link_file is None: link_file = H + ("dl/links_A.npz" if links == "A" else "dl/links_B_inner.npz")
        s.links_of = lambda which: s._links(link_file, which, new, use, k, pick)
        if not quiet: say(f"world {links}: crossings {n}, rays {len(s.off) - 1}, steps {len(s.after)}, fixed", {int(q): int(((np.round(w[s.fixed])) == q).sum()) for q in fix})

    def _links(s, f, which, new, use, k, pick):
        ""
        if which == "today" and not os.path.exists(f):
            i, j, d, wt = N.links(s.t, s.lo, s.hi_, DR); return i, j, d.astype(np.int8), wt
        with np.load(f) as z:
            if s.kind == "A": q = np.flatnonzero(z["today"] & (z["runs"] if which == "walk" else True) & use[z["i"]] & use[z["j"]]); i, j, d = new[z["i"][q]].astype(np.int32), new[z["j"][q]].astype(np.int32), z["d"][q]; return i, j, d, np.ones(len(q), np.float32) if which == "walk" else z["wt"][q].astype(np.float32)
            i, j, dist, miss = z["i"], z["j"], z["dist"].astype(np.float32), z["miss"].astype(np.float32); q = use[i] & use[j]
            if pick is not None: q &= pick(z)
            q = np.flatnonzero(q); i, j, dist, miss = i[q], j[q], dist[q], miss[q]
        i, j = new[i].astype(np.int32), new[j].astype(np.int32); r = s.t["ray"].astype(np.int64); m = np.arange(len(i))
        for x, y in ((i, j), (j, i)): key = x[m].astype(np.int64) * (int(r.max()) + 1) + r[y[m]]; o = np.lexsort((dist[m], miss[m], key)); m = np.sort(m[o[np.r_[True, np.diff(key[o]) != 0]]])
        i, j, dist = i[m], j[m], dist[m]; a = np.r_[i, j]; o = np.lexsort((np.r_[dist, dist], a)); st = np.searchsorted(a[o], np.arange(s.n)); rank = np.arange(len(o)) - st[a[o]]; near = np.zeros(len(i), bool); near[o[rank < k] % len(i)] = True; i, j = i[near], j[near]
        return i, j, np.round(s.geo[i] - s.geo[j]).astype(np.int8), np.ones(len(i), np.float32)

    def graph(s, price="c", ties=None, tie=1.5, more=None, less=None, links=None):
        ""
        i, j, d, wt = links if links is not None else s.links_of("today" if price == "a" else "walk"); none = np.zeros(0, np.int32); ti, tj, td = ties if ties is not None else (none, none, none)
        both = N._both_ways(s.n, np.r_[i, ti, ti].astype(np.int32), np.r_[j, tj, tj].astype(np.int32), np.r_[d, td, td].astype(np.int8), np.r_[wt, np.full(2 * len(ti), tie / 2, np.float32)].astype(np.float32)); step, own, other, s.changed = N._steps_put_right(s.step0, s.off, both); del both
        part, times, *cheap_less = dict(a=(1, 1), b=(1, 1), c=(.3, 1), d=(.3, 2)).get(price, price) if isinstance(price, str) else price; full = (3 * np.clip((own + .5) / (own + other + .5), .1, 1)).astype(np.float32)[s.after] * np.float32(times); s.step = step; s.full = full; more = more(full, (step == s.step0)[s.after], np.float32(times)) if callable(more) else more
        k, sd, su, sl = prices.bends(step[s.after], s.way, full, full * np.float32(part) if more is None else more, full * np.float32(cheap_less[0]) if cheap_less else full if less is None else less); A = s.after; tw = np.full(len(ti), tie, np.float32)
        return dict(i=np.r_[A[k] - 1, i, ti].astype(np.int32), j=np.r_[A[k], j, tj].astype(np.int32), d=np.r_[sd, d, td].astype(np.int8), up=np.r_[su, wt, tw].astype(np.float32), down=np.r_[sl, wt, tw].astype(np.float32), kind=np.r_[np.zeros(len(k), np.int8), np.ones(len(i), np.int8), np.full(len(ti), 2, np.int8)], fixed=s.fixed, value=s.value, nodes=np.int64(s.n))

    def solve(s, price="c", ties=None, tell=False, **more):
        ""
        g = s.graph(price, ties, **more); first = s.joined(g); G = cuts.Graph(g); kind = g["kind"]; del g; comp = connected_components(coo_matrix((np.ones(len(G.i), np.int8), (G.i, G.j)), shape=(G.n, G.n)), directed=False)[1]; ok = np.zeros(comp.max() + 1, bool); ok[comp[s.fixed]] = True; loose = ~ok[comp]; first = np.where(first == NONE, np.round(s.rho - s.geo).astype(np.int32), first); say("start ready")
        n, y, r = exact.solve(G, first, say if tell else (lambda *a: None)); c, b = exact.check(G, n, y); assert c == b, ("not proven", c, b); res = n[G.j] - n[G.i] - G.d; zero = res == 0; can_up, can_down = zero & (y < G.up), zero & (y > -G.down)
        def tied(a, b):
            m = G.n; A = coo_matrix((np.ones(len(a) + len(s.fixed), np.int8), (np.r_[a, np.full(len(s.fixed), m)], np.r_[b, s.fixed])), shape=(m + 1, m + 1)).tocsr(); from scipy.sparse.csgraph import breadth_first_order; k = np.zeros(m + 1, bool); k[breadth_first_order(A, m, directed=True, return_predecessors=False)] = True; return k[:m]
        up = ~tied(np.r_[G.i[can_up], G.j[can_down]], np.r_[G.j[can_up], G.i[can_down]]); down = ~tied(np.r_[G.i[can_down], G.j[can_up]], np.r_[G.j[can_down], G.i[can_up]]); differ = (up | down) & ~loose; good = ~loose[G.i] & ~loose[G.j]
        rep = dict(links=int((kind == 1).sum()), steps_put_right=int(s.changed), tied_to_nothing=int(loose.sum()), undetermined=int(differ.sum()), cost=c, start=r["start"], seconds=r["seconds"], moves=[r["down"]["moves"], r["up"]["moves"]], links_broken=round(100 * float((res[(kind == 1) & good] != 0).mean()), 2), ties_broken=round(100 * float((res[(kind == 2) & good] != 0).mean()), 2) if (kind == 2).any() else None); s.raw = n.copy(); s.G, s.y, s.loose = G, y, loose; n = n.copy(); n[differ] = UNSURE; n[loose] = NONE; return n, rep

    def joined(s, g):
        k = g["kind"]; m = k > 0; hold = np.zeros(s.n, bool); hold[s.after] = s.full > .6 * s.full.max(); first = np.flatnonzero(~hold); count = np.cumsum(s.step); st = np.repeat(first, np.diff(np.r_[first, s.n])).astype(np.int32); soft = np.flatnonzero(s.same & ~hold).astype(np.int32); weight = np.zeros(s.n, np.float32); weight[s.after] = s.full
        L = (np.r_[g["i"][m], soft - 1].astype(np.int32), np.r_[g["j"][m], soft].astype(np.int32), np.r_[g["d"][m], s.step[soft].astype(np.int8)], np.r_[g["up"][m], weight[soft]].astype(np.float32)); return N._merge(s.n, L, (st, (count - count[st]).astype(np.int32)), s.fixed, s.value.astype(np.int32))[0]

    def rises(s, n):
        ""
        return ((np.r_[0, np.diff(n.astype(np.int64))] + s.seam)[s.after] * s.way).astype(np.int64)

    def marks(s, n, blocks=(12, 3), draws=1000, first=None):
        first = max(s.fix) + 1 if first is None else first; have = n > UNSURE; e = np.where(have, n - s.true, 0); at = np.round(s.w).astype(int); use = s.clear & (at >= first); M = dict(not_clear=round(100 * float((~s.clear)[(at >= 20) & (at <= 60)].mean()), 1), bands={}, at={}, by_winding={}, steps={})
        pc = lambda k, m: round(100 * float(k[m].mean()), 1) if m.any() else None; block = (np.floor(s.fit_turn * blocks[0]).astype(int) * blocks[1] + np.clip((s.z - 15000) / 1100 * blocks[1], 0, blocks[1] - 1).astype(int)); nb = blocks[0] * blocks[1]; rng = np.random.default_rng(0)
        for lo, hi in BANDS:
            m = use & (at >= lo) & (at <= hi)
            if not m.any(): continue
            good = np.bincount(block[m], (have & (e == 0))[m], nb); many = np.bincount(block[m], minlength=nb); q = rng.integers(0, nb, (draws, nb)); share = good[q].sum(1) / np.maximum(many[q].sum(1), 1)
            M["bands"][f"{lo}-{hi}"] = dict(crossings=int(m.sum()), right=pc(have & (e == 0), m), by_blocks_5_95=[round(100 * float(v), 1) for v in np.percentile(share, (5, 95))], too_many=pc(have & (e > 0), m), too_few=pc(have & (e < 0), m), no_number=pc(~have, m), mean_error=round(float(e[m & have].mean()), 3), mean_size=round(float(np.abs(e[m & have]).mean()), 3))
        for v in (30, 40, 50, 60): m = use & (at == v) & have; M["at"][v] = dict(middle=float(np.median(e[m])), mean=round(float(e[m].mean()), 2), p5_95=[float(x) for x in np.percentile(e[m], (5, 95))], right=pc(e == 0, m)) if m.any() else None
        for v in range(first, 61): m = use & (at == v); M["by_winding"][v] = [pc(have & (e == 0), m), round(float(e[m & have].mean()), 2), round(float(np.abs(e[m & have]).mean()), 2)] if m.any() else None
        j = s.after; both = s.clear[j] & s.clear[j - 1] & have[j] & have[j - 1] & (at[j] >= first) & (at[j - 1] >= first) & (at[j] <= 60) & (at[j - 1] <= 60); off, ours = np.clip(s.rises(s.true), -1, 3)[both], np.clip(s.rises(n), -1, 3)[both]; tab = np.zeros((5, 5), int); np.add.at(tab, (off + 1, ours + 1), 1); one = off == 1; two = off == 2
        M["steps"] = dict(official_down_0_1_2_3up_by_ours_down_0_1_2_3up=tab.tolist(), steps=int(both.sum()), official_says=dict(none_or_less=round(100 * float((off <= 0).mean()), 2), one=round(100 * float(one.mean()), 2), two=round(100 * float(two.mean()), 2), more=round(100 * float((off > 2).mean()), 2)), where_official_says_one=dict(ours_two_or_more=round(100 * float((ours[one] >= 2).mean()), 2), ours_none=round(100 * float((ours[one] <= 0).mean()), 2)),
                          where_official_says_two=dict(ours_two=round(100 * float((ours[two] == 2).mean()), 1), ours_one=round(100 * float((ours[two] == 1).mean()), 1)) if two.any() else None, ours_two_and_more=round(100 * float((ours >= 2).mean()), 2), ours_none=round(100 * float((ours <= 0).mean()), 2)); return M


def show(name, rep, M):
    print(f"== {name}: links {rep.get('links')}, broken {rep.get('links_broken')}%, tied to nothing {rep.get('tied_to_nothing')}, undetermined {rep.get('undetermined')}, start {rep.get('start')} cost {rep.get('cost')}, seconds {rep.get('seconds')}")
    print("   right (blocks 5-95) / too many / too few / none | mean error:  " + "  ".join(f"{b}: {v['right']} ({v['by_blocks_5_95'][0]}-{v['by_blocks_5_95'][1]}) / {v['too_many']} / {v['too_few']} / {v['no_number']} | {v['mean_error']:+}" for b, v in M["bands"].items()))
    print("   at " + "  ".join(f"{k}: {v['middle']:+.0f} mean {v['mean']:+} ({v['p5_95'][0]:+.0f} to {v['p5_95'][1]:+.0f})" for k, v in M["at"].items() if v)); x = M["steps"]; print("   steps: official none/one/two/more", list(x["official_says"].values()), "| official one: ours two+", x["where_official_says_one"]["ours_two_or_more"], "none", x["where_official_says_one"]["ours_none"], "| official two:", x["where_official_says_two"], "| ours two+", x["ours_two_and_more"], "none", x["ours_none"], flush=True)


def keep(name, rep, M, n=None, W=None):
    f = H + "marks.json"; d = json.load(open(f)) if os.path.exists(f) else {}; d[name] = dict(rep=rep, marks=M); json.dump(d, open(f, "w"), indent=0); show(name, rep, M)
    if n is not None: os.makedirs(H + "dl/out", exist_ok=True); np.savez_compressed(H + f"dl/out/{name}.npz", n=n.astype(np.int16), row=W.row, true=W.true.astype(np.int16))
