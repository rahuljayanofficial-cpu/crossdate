"""The main count's prices, and the decided whole turns held afterwards."""
import glob, json, os; import numpy as np; import hold
IN, OUT = os.environ.get("IN", "/kaggle/input"), os.environ.get("OUT", "/kaggle/working/"); S = json.load(open("second.json")); find = lambda name: sorted(glob.glob(f"{IN}/**/{name}", recursive=True))


def prices(E, t, say):
    ""
    for kind, name, now in ((1, "link", 1.), (2, "tie", 1.5)):
        v = np.float32(S.get(name, now)); k = E["kind"] == kind; assert (E["up"][k] == np.float32(now)).all() and (E["down"][k] == np.float32(now)).all(); E["up"][k] = v; E["down"][k] = v; say(name, "costs", float(v), "at", int(k.sum()), "edges")
    return E


def after(G, kind, num, part, m, t, say, threads):
    ""
    w, a, z = t["winding"], t["turn"], t["z"]; R = dict(settings=S); np.savez_compressed(OUT + "n_second_free.npz", n=num[:m].astype(np.int16), ray=t["ray"], level=t["level"])
    with np.load(find("n_decided_height.npz")[0]) as g: D = {k: g[k] for k in g.files}
    assert (D["ray"] == t["ray"]).all() and (D["level"] == t["level"]).all(), "other rows than the decided numbers"; old = D["n"].astype(np.int32); choice = [int(x) == 1 for x in D["decision"]]; same = lambda x, y: round(100 * float((x == y)[(y != hold.NONE)].mean()), 4); f = find("switches_held.npz"); Q = None
    if f:
        with np.load(f[0]) as g: Q = {k: g[k] for k in g.files if k in ("choice", "d", "n", "name", "winding", "on")}
        R["free_same_as_by_height"] = same(num[:m], Q["n"].astype(np.int32)); say("the free solution has by height's own numbers at", R["free_same_as_by_height"], "% of the crossings")
    full = num
    if S.get("hold", True): full, R["hold"] = hold.undo(G, kind, num, part, m, old, w, a, z, say, threads)
    R["same_as_decided"] = dict(free=same(num[:m], old), held=same(full[:m], old)); say("same number as decided, % of the crossings:", R["same_as_decided"]); R["cost_of_the_decided_numbers_at_these_prices"] = None
    if G.n == m or not (kind == 3).any(): x = num.copy(); x[:m] = np.where(old == hold.NONE, num[:m], old); R["cost_of_the_decided_numbers_at_these_prices"] = G.cost(x) / 1000
    if Q: R["turns"] = hold.by_height(w, a, z, Q, choice, {"decided": old, "free": num[:m], "held": full[:m]}); [say(k, json.dumps(v)) for k, v in R["turns"].items()]
    json.dump(R, open(OUT + "second_report.json", "w"), indent=1); return full, D
