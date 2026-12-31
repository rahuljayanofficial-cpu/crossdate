"""Where sheets are missed."""
import numpy as np
BINS = np.array([0, .5, .75, .9, 1.1, 1.25, 1.4, 1.5, 1.6, 1.7, 1.8, 2., 2.2, 2.5, 99])
RIGHT = np.array([.00009, .00511, .12148, .63209, .18624, .0341, .00616, .00388, .00213, .00206, .0041, .00194, .00061, .00001])
MISSED = np.array([.00022, .00422, .02156, .10156, .07533, .06778, .05356, .06111, .07756, .10378, .24467, .15311, .03222, .00333])


def share(rise):
    ""
    seen = np.histogram(np.abs(rise), BINS)[0].astype(float); s = np.linspace(0, .7, 1401)[:, None]; mix = (1 - s) * RIGHT + s * MISSED; best = float(s[np.argmax((seen * np.log(mix)).sum(1)), 0]); seen /= max(seen.sum(), 1)
    over = lambda k: float((seen[k:].sum() - RIGHT[k:].sum()) / (MISSED[k:].sum() - RIGHT[k:].sum())); return [round(100 * max(v, 0.), 1) for v in (over(10), best, over(5))]


def table(ray, level, winding, turn, z, n, rise, none=-9999, bands=((58, 65), (64, 116), (64, 74), (74, 84), (84, 90), (90, 98), (98, 112)), heights=(None, *range(7000, 18000, 1000)), least=2000):
    ""
    rho = winding.astype(np.float64) + turn; j = np.flatnonzero(np.r_[False, (ray[1:] == ray[:-1]) & (np.diff(level.astype(np.int32)) == 1)] & np.isfinite(rise) & (n != none) & np.r_[False, n[:-1] != none]); i = j - 1
    more = ((n[j].astype(np.int32) - n[i] + np.round(turn[j].astype(np.float64) - turn[i])) * np.sign(rho[j] - rho[i]) - 1).clip(-1, 3); w, h, r = winding[j], z[j], rise[j]; out = {}
    for lo in heights:
        a = np.ones(len(j), bool) if lo is None else (h >= lo) & (h < lo + 1000)
        for b in bands:
            q = a & (w >= b[0]) & (w < b[1])
            if q.sum() >= least: out.setdefault(str(lo or "all heights"), {})[f"{b[0]}-{b[1]}"] = dict(steps=int(q.sum()), v3=share(r[q]), version=round(100 * float(more[q].mean()), 1))
    return out


if __name__ == "__main__":
    import os, sys, slab; H = os.path.dirname(os.path.abspath(__file__)) + "/"; t = slab.load(H + "dl/payload.npz", H + "dl/arms/slab_rows.npz")[0]; rise = np.abs(np.load(H + "../evidence/dl/steps_seen.npz")["phase"][np.load(H + "../held.npz")["row"]]); T = {}
    for x in sys.argv[1:]: name, f = x.split("=", 1); T[name] = table(t["ray"], t["level"], t["winding"], t["turn"], t["z"], np.load(f)["n"].astype(np.int32)[:len(rise)], rise, heights=(None,))["all heights"]
    print("windings | steps | v3 alone: low, best, high | " + " | ".join(T))
    for b, v in next(iter(T.values())).items(): print(f"{b} | {v['steps']} | {', '.join(map(str, v['v3']))} | " + " | ".join(str(T[m][b]["version"]) for m in T))
