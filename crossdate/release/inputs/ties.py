"""Which neighbouring crossings one sheet of m7 joins."""
import glob, json, os, sys, time, traceback; from concurrent.futures import ThreadPoolExecutor
import numpy as np, numba as nb
T0 = time.time(); IN, OUT = os.environ.get("TIES_IN", "/kaggle/input"), os.environ.get("TIES_OUT", "/kaggle/working/"); say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)
from crossdate.fit import numbers as NU; from crossdate.recount.volume import Volume; from crossdate.recount.sources import SCROLLS
STEPS, WIDE, CELL, EDGE = 12, 7, int(os.environ.get('TIES_CELL', 192)), 38
@nb.njit(nogil=True, cache=False)
def measure(box, corner, a, b, n, low, low1, mean, holes, miss):
    S = box.shape[0]; V = np.zeros(2 * WIDE + 1, np.bool_); W = 2 * WIDE + 1
    for i in range(len(a)):
        on = all1 = 0; at = float(WIDE); gaps = 0
        for k in range(STEPS + 1):
            f = k / STEPS; pz, py, px = (a[i, 0] + f * (b[i, 0] - a[i, 0]) - corner[0], a[i, 1] + f * (b[i, 1] - a[i, 1]) - corner[1], a[i, 2] + f * (b[i, 2] - a[i, 2]) - corner[2])
            for m in range(W):
                z, y, x = int(np.rint(pz + (m - WIDE) * n[i, 0])), int(np.rint(py + (m - WIDE) * n[i, 1])), int(np.rint(px + (m - WIDE) * n[i, 2])); V[m] = box[min(max(z, 0), S - 1), min(max(y, 0), S - 1), min(max(x, 0), S - 1)] > 0
            on += V[WIDE]; all1 += V[WIDE - 1] or V[WIDE] or V[WIDE + 1]; best, d, j = -1., 1e9, 0
            while j < W:
                if V[j]:
                    e = j
                    while e + 1 < W and V[e + 1]: e += 1
                    x_ = min(max(at, float(j)), float(e)) if e - j > 6 else (j + e) / 2.
                    if abs(x_ - at) < d: best, d = x_, abs(x_ - at)
                    j = e + 1
                j += 1
            if best < 0 or d > 2.5: gaps += 1
            else: at = best
        low[i], low1[i], mean[i], holes[i], miss[i] = on == STEPS + 1, all1 == STEPS + 1, on / (STEPS + 1), gaps, abs(at - WIDE)
def ties(tab, p, u, vol, name, **more):
    st, same, off, lo, hi = NU.steps(tab); i, j, d, wt = NU.links(tab, lo, hi, 14.95); say(name, len(p), "crossings", len(i), "ties"); a, b = p[i], p[j]; n = u[i] + u[j] * np.sign((u[i] * u[j]).sum(1, keepdims=True)); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    cell = np.floor((a + b) / 2 / CELL).astype(np.int64); key = (cell[:, 0] << 40) | (cell[:, 1] << 20) | cell[:, 2]; o = np.argsort(key, kind="stable"); cut = np.r_[0, np.flatnonzero(np.diff(key[o])) + 1, len(o)]; N = len(i)
    R = dict(low=np.zeros(N, np.uint8), low1=np.zeros(N, np.uint8), mean=np.zeros(N, np.float32), holes=np.zeros(N, np.uint8), miss=np.full(N, 99, np.float32)); lost = []
    def one(q):
        m = o[cut[q]:cut[q + 1]]; c = cell[m[0]] * CELL - EDGE
        try: box = vol.box(c, CELL + 2 * EDGE)
        except Exception as e: lost.append((c.tolist(), str(e)[:80])); return
        r = [np.zeros(len(m), v.dtype) for v in R.values()]; measure(box, c.astype(np.float64), a[m].astype(np.float64), b[m].astype(np.float64), n[m].astype(np.float64), *r)
        for v, x in zip(R.values(), r): v[m] = x
    with ThreadPoolExecutor(int(os.environ.get('TIES_THREADS', 4))) as ex:
        for q, _ in enumerate(ex.map(one, range(len(cut) - 1))):
            if q % 500 == 499: say(name, q + 1, "of", len(cut) - 1, "places")
    runs = (R["miss"] <= 2.5) & (R["holes"] <= 2); w = tab["winding"][i]; np.savez_compressed(OUT + f"ties_{name}.npz", i=i, j=j, runs=runs, **more, **{k: v.astype(np.float16) if v.dtype == np.float32 else v for k, v in R.items()})
    rep = {f"{x}-{y - 1}": [int(k.sum()), round(100 * float(runs[k].mean()), 1), round(100 * float(R["low"][k].mean()), 1), round(100 * float((R["miss"][k] > 4).mean()), 1)] for x, y in ((52, 64), (64, 76), (76, 88), (88, 100), (100, 116), (116, 130), (64, 130)) if (k := (w >= x) & (w < y)).any()}
    say(name, "written; places lost", len(lost), lost[:3], "| windings: [ties, sheet runs through %, m7 on all 13 places %, walk ends elsewhere %]", json.dumps(rep)); return rep
def main():
    files = sorted(glob.glob(IN + "/**/rays_m7*.npz", recursive=True)); tabs = sorted(glob.glob(IN + "/**/table_*.npz", recursive=True), key=lambda f: int(os.path.basename(f).split("_")[1])); say(files, tabs); vol = Volume(SCROLLS["PHercParis4"]["sheets"], int(os.environ.get("TIES_KEEP", 600))); rays = []; own = np.full(3_000_000, -1, np.int8)
    for q, f in enumerate(files):
        with np.load(f) as z: r = {k: z[k] for k in ("ray_origin_zyx", "ray_step_zyx", "crossing_offsets", "crossing_t", "crossing_level", "official_ray")}
        assert (own[r["official_ray"]] < 0).all(), "a ray in two files"; own[r["official_ray"]] = q; rays.append(r)
    T = [dict(np.load(f)) for f in tabs]; first = []
    for q, r in enumerate(rays):
        of, c = np.unique(r["official_ray"], return_counts=True); alone = np.full(3_000_000, -1, np.int64); idx = np.arange(len(r["official_ray"])); k = np.isin(r["official_ray"], of[c == 1]); alone[r["official_ray"][k]] = idx[k]; got = []
        for t in T: x = alone[t["official"]]; m = x >= 0; got.append(t["ray"][m] - x[m])
        v, c = np.unique(np.concatenate(got), return_counts=True); first.append(int(v[c.argmax()])); say(os.path.basename(files[q]), len(idx), "pieces, first number", first[-1], "agreed by", round(float(c.max() / c.sum()), 5))
    def places(t):
        p, u, q = np.zeros((len(t["ray"]), 3), np.float32), np.zeros((len(t["ray"]), 3), np.float32), own[t["official"]]; inside = np.zeros(len(p), np.int64)
        for f, r in enumerate(rays):
            m = np.flatnonzero(q == f)
            if not len(m): continue
            g = t["ray"][m] - first[f]; assert (r["official_ray"][g] == t["official"][m]).all(), "ray numbers don't fit"; c = r["crossing_offsets"][g] + t["level"][m] - r["crossing_level"][r["crossing_offsets"][g]]; assert (c < r["crossing_offsets"][g + 1]).all(); u[m] = r["ray_step_zyx"][g]; p[m] = r["ray_origin_zyx"][g] + r["crossing_t"][c, None] * u[m]; inside[m] = g
        say("height of the fit against the scan's, voxels: median", round(float(np.median(np.abs(p[:, 0] - t["z"]))), 1), "largest", round(float(np.abs(p[:, 0] - t["z"]).max()), 1)); return p, u, q, inside
    rep = {}
    s = next(q for q, r in enumerate(rays) if len(r["official_ray"]) == 217_666 or os.environ.get("TIES_IN")); r = rays[s]; o, u_, off, t_ = (r[k] for k in ("ray_origin_zyx", "ray_step_zyx", "crossing_offsets", "crossing_t")); x, y = (o[:, 0] + t_[k] * u_[:, 0] for k in (off[:-1], off[1:] - 1)); touch = (np.maximum(x, y) >= 15000) & (np.minimum(x, y) < 16100)
    parts = []
    for t in T:
        m = np.flatnonzero(own[t["official"]] == s); m = m[touch[t["ray"][m] - first[s]]]; parts.append({k: v[m] for k, v in t.items()})
    S = {k: np.concatenate([q[k] for q in parts]) for k in T[0]}; key = S["ray"].astype(np.int64) * 1000 + S["level"]; _, one = np.unique(key, return_index=True); S = {k: v[one] for k, v in S.items()}; number = np.cumsum(touch) - 1; row = dict(row_ray=number[S["ray"] - first[s]].astype(np.int32), row_level=S["level"]); say("slab rows", len(one), "(table_m7.npz has 1,151,494)")
    for name, t in [("slab", S)] + [(os.path.basename(f)[6:-4], t) for f, t in zip(tabs, T)]:
        try: p, u, _, _ = places(t); rep[name] = ties(t, p, u, vol, name, **(row if name == "slab" else {})); json.dump(rep, open(OUT + "ties.json", "w"), indent=1)
        except Exception: say(name, "FAILED", traceback.format_exc()[-1500:])
    say("FINISHED")
main()
