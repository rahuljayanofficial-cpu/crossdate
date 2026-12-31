"""How likely m7 missed a sheet at each step of a ray."""
import glob, json, os, sys, time; import numpy as np
T0 = time.time(); say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True); IN, OUT = os.environ.get("IN", "/kaggle/input"), os.environ.get("OUT", "/kaggle/working/"); find = lambda n: sorted(glob.glob(f"{IN}/**/{n}", recursive=True))
SHARE, SCALE, TOP = .2, .5, 3.


def match(number, t, same, S, play=4.0):
    ""
    key = S["ray"].astype(np.int64) * 1000. + S["a"]; n = len(t); s = np.flatnonzero(same); q0, q1 = t[s - 1].astype(np.float64), t[s].astype(np.float64); j = np.clip(np.searchsorted(key, number[s].astype(np.int64) * 1000. + q0 + play, side="right") - 1, 0, len(key) - 1)
    exact = (S["ray"][j] == number[s]) & (np.abs(S["a"][j] - q0) <= play) & (np.abs(S["b"][j] - q1) <= play); r, g = s[exact], j[exact]; v = S["v3"][g].astype(int); b = S["beside"][g].astype(float); O = dict(phase=np.full(n, np.nan, np.float32), wave=np.full(n, np.nan, np.float32), v3=np.full(n, 255, np.uint8), beside=np.full(n, np.nan, np.float32), sure=np.zeros(n, bool))
    O["phase"][r] = S["phase"][g]; O["wave"][r] = S["wave"][g]; O["v3"][r] = np.where((v < 0) | (v > 50), 255, v); O["beside"][r] = np.where(b > 0, S["beside_one"][g] / np.maximum(b, 1), np.nan)
    ph, wv = S["phase"][g], np.nan_to_num(S["wave"][g], nan=9.); O["sure"][r] = (v == 1) & (S["m7"][g] == 1) & (np.abs(ph - 1) < .35) & (((b >= 4) & (S["beside_one"][g] >= .9 * b)) | (np.abs(wv - 1) < .5)); return O


def log_ratio(O, gap, s):
    ""
    v = O["v3"][s].astype(float); v[v > 99] = np.nan; share = O["beside"][s].astype(float); f = dict(phase=O["phase"][s], count=v, one=np.where(v == 1, share, np.nan), two=np.where(v == 2, share, np.nan), wave=O["wave"][s], gap=gap[s]); b = np.array(MODEL["weights"]); z = np.full(len(s), b[0] - MODEL["prior"]); at = 1
    for k in MODEL["names"]:
        e = MODEL["bins"][k]; q = np.where(np.isnan(f[k]), len(e) + 1, np.digitize(f[k], e)); w = np.r_[0., b[at:at + len(e) + 1]]; z += w[q]; at += len(e) + 1
    assert at == len(b); return z.astype(np.float32)


def main():
    rays, own = [], np.full(4_000_000, -1, np.int8); files = find("rays_m7*.npz")
    for q, f in enumerate(files):
        with np.load(f) as z: r = {k: z[k] for k in ("crossing_offsets", "crossing_t", "crossing_level", "official_ray")}
        assert (own[r["official_ray"]] < 0).all(), "a ray in two files"; own[r["official_ray"]] = q; rays.append(r)
    K = ("ray", "winding", "turn", "z", "level", "official"); P = [np.load(f) for f in find("table_*.npz")]; T = {k: np.concatenate([p[k] for p in P]) for k in K}; del P; key = T["ray"].astype(np.int64) * 1024 + T["level"]; one = np.unique(key, return_index=True)[1]; T = {k: v[one] for k, v in T.items()}; say(len(files), "files of rays,", len(one), "crossings"); t = np.zeros(len(one), np.float32)
    for q, r in enumerate(rays):
        m = np.flatnonzero(own[T["official"]] == q)
        if not len(m): continue
        of, c = np.unique(r["official_ray"], return_counts=True); alone = np.full(4_000_000, -1, np.int64); k = np.isin(r["official_ray"], of[c == 1]); alone[r["official_ray"][k]] = np.flatnonzero(k); x = alone[T["official"][m]]; d = (T["ray"][m] - x)[x >= 0]; v, c = np.unique(d, return_counts=True); first = int(v[c.argmax()]); g = T["ray"][m] - first; assert (r["official_ray"][g] == T["official"][m]).all(), "ray numbers don't fit"
        off = r["crossing_offsets"]; c_ = off[g] + T["level"][m] - r["crossing_level"][off[g]]; assert (c_ < off[g + 1]).all(); t[m] = r["crossing_t"][c_]; say(os.path.basename(files[q]), "first number", first, "agreed by", round(float(c.max() / c.sum()), 5), "crossings", len(m))
    S, names = {}, find("counted_*.npz"); parts = []
    for f in names:
        with np.load(f) as z: k = z["step_ray"] >= 0; parts.append({q: z["step_" + q][k] for q in ("ray", "a", "b", "v3", "m7", "beside", "beside_one", "phase", "wave")})
    S = {q: np.concatenate([p[q] for p in parts]) for q in parts[0]}; del parts; o = np.lexsort((S["a"], S["ray"])); S = {k: v[o] for k, v in S.items()}; say(len(names), "layers of v3's count,", len(o), "steps on", len(np.unique(S["ray"])), "official rays")
    same = np.r_[False, (np.diff(T["ray"]) == 0) & (np.diff(T["level"].astype(np.int32)) == 1)]; O = match(T["official"], t, same, S); gap = np.where(same, np.r_[0, np.diff(t)], np.nan) * 9.6; s = np.flatnonzero(same & (T["winding"] >= 57)); lr = log_ratio(O, gap, s); more = np.clip(SCALE * (np.log((1 - SHARE) / SHARE) - lr), -TOP, TOP).astype(np.float32); seen = np.isfinite(O["phase"][s]); more[~seen] = np.nan
    np.savez_compressed(OUT + "prices.npz", ray=T["ray"][s], level=T["level"][s], lr=np.where(seen, lr, np.nan).astype(np.float16), more=more.astype(np.float16), sure=O["sure"][s], phase=O["phase"][s].astype(np.float16), v3=O["v3"][s]); w, z, ph = T["winding"][s], T["z"][s], O["phase"][s]; rep = dict(steps=len(s), layers=len(names), by_height={})
    for h in [None, *range(7000, 18000, 1000)]:
        for a, b in ((60, 64), (64, 76), (76, 88), (88, 100), (100, 116), (116, 130), (64, 130)):
            k = (w >= a) & (w < b) & (np.ones(len(s), bool) if h is None else (z >= h) & (z < h + 1000))
            if k.sum() < 500: continue
            p = ph[k]; g = np.isfinite(p); rep["by_height"].setdefault(str(h or "all"), {})[f"{a}-{b - 1}"] = dict(steps=int(k.sum()), seen=round(100 * float(g.mean()), 1), v3_rises=round(float(p[g].mean()), 3) if g.any() else None, over_1_6=round(100 * float((p[g] > 1.6).mean()), 1) if g.any() else None, under_half=round(100 * float((p[g] < .5).mean()), 2) if g.any() else None, two_likelier=round(100 * float((more[k][g] < 0).mean()), 1) if g.any() else None)
        if str(h or "all") in rep["by_height"]: say(h or "all heights", json.dumps(rep["by_height"][str(h or "all")]))
    k = (z > 14900) & (z < 16200); np.savez_compressed(OUT + "prices_slab.npz", ray=T["ray"][s][k], level=T["level"][s][k], official=T["official"][s][k], t=t[s][k], winding=w[k], phase=ph[k], v3=O["v3"][s][k], lr=lr[k], more=more[k], sure=O["sure"][s][k]); rep["sure"] = round(100 * float(O["sure"][s].mean()), 1); json.dump(rep, open(OUT + "report.json", "w"), indent=1); say("FINISHED", rep["steps"], "steps, seen", round(100 * float(seen.mean()), 1), "%")


main()
