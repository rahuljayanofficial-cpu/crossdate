"""The decision on the whole turns, applied."""
import glob, json, os, shutil, subprocess, sys, time
import numpy as np
IN, OUT, TMP = os.environ.get("IN", "/kaggle/input"), os.environ.get("OUT", "/kaggle/working/"), os.environ.get("TMPD", "/tmp/world/"); os.makedirs(TMP, exist_ok=True); NONE, BORDER = -9999, float(os.environ.get("BORDER", "12000")); T0 = time.time(); say = lambda *a: print(f"[after {time.time() - T0:5.0f} s]", *a, flush=True)
J = json.load(open("after.json")); do, setting = J["do"], J.get("setting", ""); BASE = J.get("base", "held_lr.2_x2_s4_h"); LOW = J.get("low", BASE + "_lo") + setting
find = lambda name, part="": sorted(f for f in glob.glob(f"{IN}/**/{name}", recursive=True) if part in f)


def rows():
    ""
    F = sorted(find("table_*.npz"), key=lambda f: int(os.path.basename(f).split("_")[1])); K = ("ray", "level", "winding", "turn", "z", "official"); P = []
    for f in F:
        with np.load(f) as g: P.append({k: g[k] for k in K})
    T = {k: np.concatenate([p[k] for p in P]) for k in K}; del P; key = T["ray"].astype(np.int64) * 1024 + T["level"]; first = np.unique(key, return_index=True)[1]; T = {k: v[first] for k, v in T.items()}; T["turn"] = np.clip(T["turn"], 0, 1 - 1e-7).astype(np.float32); n = len(first); st = np.flatnonzero(np.r_[True, T["ray"][1:] != T["ray"][:-1]])
    b = (np.floor(T["turn"] * 36).astype(int) * 3 + np.floor((T["z"] - 14900) / 200).astype(int)) % 11 == 0; b = np.repeat(np.logical_or.reduceat(b, st), np.diff(np.r_[st, n])); used = ~b & ~((T["official"] % 10 == 0) & ~b); return {k: v[used] for k, v in T.items()}


def across(t, place, versions, layers=500., sectors=12):
    ""
    c = np.floor((t["z"] - 7000) / layers).astype(np.int64) * sectors + np.floor(t["turn"] * sectors).astype(np.int64) % sectors; v = t["winding"] - place[c]; o, i = (v >= 3) & (v < 5), (v <= -3) & (v > -5); out = {}
    for k, n in versions.items():
        f = lambda q: (np.bincount(c[q], n[q], len(place)), np.bincount(c[q], minlength=len(place)))
        (a, x), (b, y) = f(o & (n != NONE)), f(i & (n != NONE)); out[k] = np.where((x >= 30) & (y >= 30), a / np.maximum(x, 1) - b / np.maximum(y, 1), np.nan)
    return out


def places(t, field, layers=500., sectors=12):
    ""
    c = np.floor((t["z"] - 7000) / layers).astype(np.int64) * sectors + np.floor(t["turn"] * sectors).astype(np.int64) % sectors; many = 24 * sectors; w = np.clip(np.floor(t["winding"]).astype(np.int64), 0, 159); k = c * 160 + w; low, up = (np.bincount(k[q], minlength=many * 160).reshape(many, 160) for q in (field == 0, field != 0)); right = np.cumsum(low, 1) + up.sum(1)[:, None] - np.cumsum(up, 1); v = right.argmax(1) + 1.; ok = (right.max(1) >= .85 * (low + up).sum(1)) & (low.sum(1) > 100) & (up.sum(1) > 100); return np.where(ok, v, np.nan)


def main():
    t = rows(); sw = find("switches_held.npz")[0]
    with np.load(sw) as g: S = {k: g[k] for k in g.files}
    assert (S["ray"] == t["ray"]).all() and (S["level"] == t["level"]).all(); n = S["n"].astype(np.int32); say("rows", len(n), "open turns", S["name"].tolist(), "at", S["winding"].tolist(), "by height has", S["on"].astype(int).tolist()); low = None
    if setting:
        with np.load(find(f"n_{LOW}.npz")[0]) as g: assert (g["ray"] == t["ray"]).all() and (g["level"] == t["level"]).all(); low = g["n"].astype(np.int32)
        up = t["z"] >= BORDER; assert (low[up] == n[up]).all(), "lower2 isn't by height's above the border"
    pick = lambda c: np.flatnonzero((S["choice"] == np.array(c, bool)).all(1)); on = S["on"].astype(bool)
    if "carry" in do:
        import circle
        for f in glob.glob(os.path.dirname(sw) + "/forced_held*.npz"): shutil.copy(f, OUT); forced = f
        np.savez_compressed(OUT + "switches_held.npz", **dict(S, n=low.astype(np.int16))); info = json.load(open(find("forced_info_held.json")[0])); R = circle.Rays(*(t[k] for k in ("ray", "level", "winding", "turn", "z")), np.full(len(n), np.nan, np.float32)); opened = []
        for k in range(len(on)):
            c = [pick(np.where(np.arange(len(on)) == k, v, on)) for v in (False, True)]
            if all(len(q) for q in c): A, B = (np.where(low == NONE, NONE, low + S["d"][q[0]].astype(np.int32)) for q in c); x = R.place(A, np.where(A != NONE, B - A, NONE), 1); opened.append(float(np.nanmedian(x)) if np.isfinite(x).any() else np.nan)
        with np.load(forced) as g:
            for q in g.files:
                other = np.where(low != NONE, low + g[q], NONE); A, B = (other, low) if q[-1] == "-" else (low, other); x = R.place(A, np.where(A != NONE, B - A, NONE), 1); at, near = np.nanpercentile(x, [5, 50, 95]) if np.isfinite(x).any() else np.full(3, np.nan), np.abs(A - x[R.cell]) < 1
                info["forced"][q] = dict(kind=1 if q[-1] == "+" else -1, zone=int(q[:-1]), place=[round(float(v), 1) for v in at], winding=[round(float(v), 1) for v in np.percentile(t["winding"][near], [5, 50, 95])] if near.any() else None, clear=bool(all(abs(at[1] - o) >= 4 for o in opened if o == o)))
        info.update(open_turns=opened, how="by height's forced turns on lower2's numbers, not solved anew; open turns the same way"); json.dump(info, open(OUT + "forced_info_held.json", "w"), indent=1); say("carried:", os.path.basename(forced), "open turns at", [round(o, 1) for o in opened], "| forced turns", {q: (v["place"][1], v["clear"]) for q, v in info["forced"].items()})
    if "height" in do or "lower2" in do:
        choice = [x == "1" for x in J["choice"]]; q = pick(choice); assert len(q) == 1 and len(choice) == len(on), "no such choice"; done = np.where(n == NONE, NONE, n + S["d"][q[0]].astype(np.int32)); keep = lambda name, x: np.savez_compressed(OUT + name, ray=t["ray"], level=t["level"], n=x.astype(np.int16), turns=S["name"], decision=np.array(choice, np.int8)); same = (np.array(choice) == on).all(); say("decision", dict(zip(S["name"].tolist(), J["choice"])), "is what by height has anyway" if same else "isn't by height's own"); keep("n_decided_height.npz", done)
    if "lower2" in do:
        new = low
        if not same:
            up_file = TMP + "upper.npz"; np.savez(up_file, n=done.astype(np.int16), ray=t["ray"], level=t["level"]); env = dict(os.environ, UPPER=up_file, OUT=TMP + "again/", THREADS="4"); os.makedirs(TMP + "again", exist_ok=True)
            for a in (["world"], ["solve", LOW]): code = subprocess.run([sys.executable, "-u", "all_heights.py", *a], env=env).returncode; assert code == 0, a
            with np.load(TMP + f"again/n_{LOW}.npz") as g: assert (g["ray"] == t["ray"]).all(); new = g["n"].astype(np.int32)
        up = t["z"] >= BORDER; assert (new[up] == done[up]).all(); keep("n_decided_lower2.npz", new); under = ~up; say("lower2 with the decision written; under the border", round(100 * float((new[under] != done[under]).mean()), 1), "% other numbers than by height's;", round(100 * float((new[under] != low[under]).mean()), 1), "% other than before")
        C = {}
        for k, name in enumerate(S["name"].tolist()):
            c = [pick(np.where(np.arange(len(on)) == k, v, choice)) for v in (False, True)]
            if not all(len(x) for x in c): say(name, "no pair of choices"); continue
            X = {f"by height {a}": np.where(n == NONE, NONE, n + S["d"][x[0]].astype(np.int32)) for a, x in zip(("without", "with"), c)}; f = np.where(n == NONE, 0, X["by height with"] - X["by height without"]); pl = places(t, f); D = across(t, pl, dict(X, **{"lower2 before": low, "lower2 after": new, "by height decided": done})); lay = np.arange(len(pl)) // 12; tab = []
            for h in range(24):
                q = (lay == h) & np.all([np.isfinite(v) for v in D.values()], 0)
                if q.any(): tab.append(dict(z=7000 + 500 * h, cells=int(q.sum()), **{a: round(float(np.mean(v[q])), 2) for a, v in D.items()}, turn_there_in_cells=int((D["by height with"][q] - D["by height without"][q] > .5).sum()), as_decided_in_cells=int((np.abs(D["lower2 after"][q] - D["by height decided"][q]) < .5).sum()), cells_with_a_place=int((np.isfinite(pl) & (lay == h)).sum())))
            C[name] = dict(winding=float(S["winding"][k]), decided_in=bool(choice[k]), layers=tab); say(name, "winding", S["winding"][k], "decided", "in" if choice[k] else "out"); [say("  ", json.dumps(x)) for x in tab]
        json.dump(C, open(OUT + "decided_check.json", "w"), indent=1)
    say("FINISHED", sorted(os.listdir(OUT)))


main()
