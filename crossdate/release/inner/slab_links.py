"""Table of crossings and blind links of one slab of the inner half (environment: Z0, Z1, SLAB)."""
import glob, json, os, subprocess, sys, time, traceback; from concurrent.futures import ThreadPoolExecutor
import numpy as np, numba as nb; from scipy.spatial import cKDTree
Z0, Z1, SLAB = int(os.environ["Z0"]), int(os.environ["Z1"]), os.environ["SLAB"]; T0 = time.time(); IN, OUT = os.environ.get("TIES_IN", "/kaggle/input"), os.environ.get("TIES_OUT", "/kaggle/working/"); TMP = os.environ.get("TMPD", "/tmp/"); TEST = bool(os.environ.get("TIES_IN")); say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)
from crossdate.fit import numbers as NU, parent as P; from crossdate.fit.model import SpiralMap; from crossdate.recount.volume import Volume; from crossdate.recount.sources import SCROLLS
STEPS, WIDE, CELL, EDGE, REACH, KEEP, THREADS = 12, 7, 192, 64, 45., 16, int(os.environ.get("TIES_THREADS", 4))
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
@nb.njit(nogil=True, cache=False)
def tensor(box, corner, p, out, R=8):
    ""
    S = box.shape[0]
    for i in range(len(p)):
        cz, cy, cx = int(np.rint(p[i, 0] - corner[0])), int(np.rint(p[i, 1] - corner[1])), int(np.rint(p[i, 2] - corner[2])); t = np.zeros(6)
        for dz in range(-R, R + 1):
            for dy in range(-R, R + 1):
                for dx in range(-R, R + 1):
                    r2 = dz * dz + dy * dy + dx * dx
                    if r2 > R * R: continue
                    z, y, x = cz + dz, cy + dy, cx + dx
                    if z < 1 or y < 1 or x < 1 or z >= S - 1 or y >= S - 1 or x >= S - 1: continue
                    gz, gy, gx = (box[z + 1, y, x] > 0) * 1. - (box[z - 1, y, x] > 0) * 1., (box[z, y + 1, x] > 0) * 1. - (box[z, y - 1, x] > 0) * 1., (box[z, y, x + 1] > 0) * 1. - (box[z, y, x - 1] > 0) * 1.; w = np.exp(-r2 / 32.)
                    t[0] += w * gz * gz; t[1] += w * gz * gy; t[2] += w * gz * gx; t[3] += w * gy * gy; t[4] += w * gy * gx; t[5] += w * gx * gx
        out[i] = t
@nb.njit(nogil=True, cache=False)
def along(box, corner, o, u, e1, e2, ok, out):
    ""
    S = box.shape[0]
    for i in range(len(o)):
        for k in range(out.shape[1]):
            if not ok[i, k]: continue
            v = 0.
            for q in range(5):
                a, b = (-2. if q == 1 else (2. if q == 2 else 0.)), (-2. if q == 3 else (2. if q == 4 else 0.)); z, y, x = (o[i, 0] + k * u[i, 0] + a * e1[i, 0] + b * e2[i, 0] - corner[0], o[i, 1] + k * u[i, 1] + a * e1[i, 1] + b * e2[i, 1] - corner[1], o[i, 2] + k * u[i, 2] + a * e1[i, 2] + b * e2[i, 2] - corner[2])
                z, y, x = min(max(z, 0.), S - 1.001), min(max(y, 0.), S - 1.001), min(max(x, 0.), S - 1.001); iz, iy, ix = int(z), int(y), int(x); fz, fy, fx = z - iz, y - iy, x - ix; r = 0.
                for dz in (0, 1):
                    for dy in (0, 1):
                        for dx in (0, 1): r += (fz if dz else 1 - fz) * (fy if dy else 1 - fy) * (fx if dx else 1 - fx) * box[iz + dz, iy + dy, ix + dx]
                v += r / 5
            out[i, k] = np.uint8(min(max(v, 0.), 255.) + .5)
def cells(mid):
    c = np.floor(mid / CELL).astype(np.int64); key = (c[:, 0] << 40) | (c[:, 1] << 20) | c[:, 2]; o = np.argsort(key, kind="stable"); return c, o, np.r_[0, np.flatnonzero(np.diff(key[o])) + 1, len(o)]
def every_cell(name, cut, one):
    with ThreadPoolExecutor(THREADS) as ex:
        for q, _ in enumerate(ex.map(one, range(len(cut) - 1))):
            if q % 200 == 199: say(name, q + 1, "of", len(cut) - 1, "cells")
def walks(vol, p, u, i, j, name):
    a, b = p[i], p[j]; n = u[i] + u[j] * np.sign((u[i] * u[j]).sum(1, keepdims=True)); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6); cell, o, cut = cells((a + b) / 2); N = len(i)
    R = dict(low=np.zeros(N, np.uint8), low1=np.zeros(N, np.uint8), mean=np.zeros(N, np.float32), holes=np.zeros(N, np.uint8), miss=np.full(N, 99, np.float32)); lost = []
    def one(q):
        m = o[cut[q]:cut[q + 1]]; c = cell[m[0]] * CELL - EDGE
        try: box = vol.box(c, CELL + 2 * EDGE)
        except Exception as e: lost.append((c.tolist(), str(e)[:80])); return
        r = [np.zeros(len(m), v.dtype) for v in R.values()]; measure(box, c.astype(np.float64), a[m].astype(np.float64), b[m].astype(np.float64), n[m].astype(np.float64), *r)
        for v, x in zip(R.values(), r): v[m] = x
    every_cell(name, cut, one); say(name, "pairs walked", N, "cells lost", len(lost), lost[:2]); return R, (R["miss"] <= 2.5) & (R["holes"] <= 2)
def table(fit, file, inner, name):
    r = P.load_rays(file, (Z0, Z1)); T = P.crossings(fit, r, inner)
    with np.load(file) as f: of, o_, s_, t_, off = (f[k] for k in ("official_ray", "ray_origin_zyx", "ray_step_zyx", "crossing_t", "crossing_offsets"))
    za, zb = (o_[:, 0] + t_[k] * s_[:, 0] for k in (off[:-1], off[1:] - 1)); kept = np.flatnonzero((np.maximum(za, zb) >= Z0) & (np.minimum(za, zb) < Z1)); T["official"] = of[kept][T["ray"]].astype(np.int32)
    c = r["offsets"][T["ray"]] + T["level"] - r["level"][r["offsets"][T["ray"]]]; u = r["step"][T["ray"]].astype(np.float32); t = r["t"][c]; p = (r["origin"][T["ray"]] + t[:, None] * u).astype(np.float32); T["t"] = t.astype(np.float32)
    cut = np.r_[True, (np.diff(T["ray"]) != 0) | (np.diff(T["level"].astype(int)) != 1)]; T["piece"] = T["ray"].copy(); T["ray"] = (np.cumsum(cut) - 1).astype(np.int32)
    say(name, "rays", len(np.unique(T["piece"])), "crossings", len(p), "rays cut in two", int(cut.sum() - len(np.unique(T["piece"]))), "outside the rows of the fit", fit.outside); return T, p, u
def normals(vol, p, name):
    cell, o, cut = cells(p); G = np.zeros((len(p), 6))
    def one(q):
        m = o[cut[q]:cut[q + 1]]; c = cell[m[0]] * CELL - 12; r = np.zeros((len(m), 6)); tensor(vol.box(c, CELL + 24), c.astype(np.float64), p[m].astype(np.float64), r); G[m] = r
    every_cell(name + " normals", cut, one); M = G[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3); w, v = np.linalg.eigh(M); return v[:, :, 2].astype(np.float32), (w[:, 2] / np.maximum(w.sum(1), 1e-9)).astype(np.float32)
def side_a(T, p, u, vol):
    st, same, off, lo, hi = NU.steps(T); a0, b0, d0, w0 = NU.links(T, lo, hi, 14.95); i, j, d, wt = NU.links(T, lo, hi, 14.95, most=.5, sure=.8); say("A: links of today's rule", len(a0), "candidates", len(i)); R, runs = walks(vol, p, u, i, j, "A")
    key = lambda x, y: x.astype(np.int64) << 32 | y; o = np.argsort(key(i, j)); f = o[np.minimum(np.searchsorted(key(i, j)[o], key(a0, b0)), len(o) - 1)]; hit = key(i, j)[f] == key(a0, b0); today = np.zeros(len(i), bool); today[f[hit]] = True; wt[f[hit]] = w0[hit]
    np.savez_compressed(OUT + "links_A.npz", i=i, j=j, d=d.astype(np.int8), today=today, runs=runs, sure=(R["miss"] <= 1.5) & (R["holes"] == 0) & (R["low1"] > 0), wt=wt.astype(np.float16), ds=np.linalg.norm(p[i] - p[j], axis=1).astype(np.float16), miss=R["miss"].astype(np.float16), holes=R["holes"], rows=len(p)); say("A written: today's", int(today.sum()), "of", len(a0), "| with a sheet %", round(100 * float(runs[today].mean()), 2))
def side_b(T, p, u, N, vol, name):
    pairs = cKDTree(p).query_pairs(REACH, output_type="ndarray").astype(np.int32); i, j = pairs[:, 0], pairs[:, 1]; k = T["official"][i] != T["official"][j]; i, j = i[k], j[k]; del pairs, k; say(name, "B: pairs up to", REACH, "voxels apart", len(i))
    R, runs = walks(vol, p, u, i, j, name + " B"); k = np.flatnonzero(runs); i, j = i[k], j[k]; v = p[j] - p[i]; n = N[i] + N[j] * np.where((N[i] * N[j]).sum(1, keepdims=True) < 0, -1, 1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6); n *= np.where((n * u[i]).sum(1, keepdims=True) < 0, -1, 1); across = (v * n).sum(1); dist = np.linalg.norm(v, axis=1)
    many = len(p); a, b = np.r_[i, j], np.r_[j, i]; o = np.lexsort((np.r_[dist, dist], a)); st = np.searchsorted(a[o], np.arange(many)); rank = np.arange(len(o)) - st[a[o]]; near = np.zeros(len(i), bool); near[o[rank < KEEP] % len(i)] = True; q = np.flatnonzero(near)
    np.savez_compressed(OUT + f"links_B_{name}.npz", i=i[q], j=j[q], across=across[q].astype(np.float16), dist=dist[q].astype(np.float16), tilt=np.abs((n * u[i]).sum(1))[q].astype(np.float16), miss=R["miss"][k[q]].astype(np.float16), holes=R["holes"][k[q]], low1=R["low1"][k[q]], rows=many, walked=len(runs)); say(name, "B written: accepted", len(k), "of", len(runs), "kept", len(q))
def scan(file):
    with np.load(file) as f: ID, O, U = f["official_ray"], f["ray_origin_zyx"].astype(np.float64), f["ray_step_zyx"].astype(np.float64)
    vol = Volume(SCROLLS["PHercParis4"]["scan"], 60 if TEST else 1500); e = np.where(np.abs(U[:, :1]) < .95, np.array([[1., 0, 0]]), np.array([[0, 1., 0]])); e1 = e - (e * U).sum(1)[:, None] * U; e1 /= np.linalg.norm(e1, axis=1)[:, None]; e2 = np.cross(U, e1); V = np.zeros((len(O), 384), np.uint8)
    q = (O[:, None] + np.arange(384)[None, :, None] * U[:, None]).reshape(-1, 3); c = np.floor(q / CELL).astype(np.int64); key = ((c[:, 0] << 40) | (c[:, 1] << 20) | c[:, 2]).reshape(len(O), 384); ray = np.repeat(np.arange(len(O)), 384); k = key.ravel(); first = np.r_[True, (np.diff(k) != 0) | (np.diff(ray) != 0)]; kk, rr = k[first], ray[first]; o = np.argsort(kk, kind="stable"); cut = np.r_[0, np.flatnonzero(np.diff(kk[o])) + 1, len(o)]
    def one(n):
        m = np.unique(rr[o[cut[n]:cut[n + 1]]]); K = kk[o[cut[n]]]; cc = np.array([K >> 40, (K >> 20) & 1048575, K & 1048575]) * CELL - 6; ok = key[m] == K; r = np.zeros((len(m), 384), np.uint8); along(vol.box(cc, CELL + 12), cc.astype(np.float64), O[m], U[m], e1[m], e2[m], ok, r); x, y = np.nonzero(ok); V[m[x], y] = r[x, y]
    every_cell("scan", cut, one); np.savez_compressed(OUT + "scan_inner.npz", official_ray=ID, scan=V); say("scan written", V.shape, "mean", round(float(V.mean()), 1))
def main():
    find = lambda f: sorted(glob.glob(IN + "/**/" + f, recursive=True)); inner = OUT + f"rays_m7_{SLAB}.npz"; outer = []; say(inner)
    if TEST: g19, axis = os.environ["G19"], os.environ["AXIS"]
    else:
        import urllib.request; g19, axis = TMP + "g19.npz", TMP + "umbilicus.json"; subprocess.run([sys.executable, os.environ["TIES_CODE_DIR"] + "/g19part.py", str(Z0 - 100), str(Z1 + 100), g19], check=True); urllib.request.urlretrieve(SCROLLS["PHercParis4"]["rays"].replace("winding_inference", "umbilicus.json"), axis)
    fit = SpiralMap.load(g19, axis, heights=(Z0 - 100, Z1 + 100)); vol = Volume(SCROLLS["PHercParis4"]["sheets"], 70 if TEST else 1200)
    for name, file, lo in [(SLAB, inner, 14.5)] + [("outer", f, 46) for f in outer]:
        try:
            T, p, u = table(fit, file, lo, name); N, sharp = normals(vol, p, name); np.savez_compressed(OUT + f"table_{name}.npz", **T, p=p, u=u, normal=N, sharp=sharp)
            if name == "inner":
                try: side_a(T, p, u, vol)
                except Exception: say("A FAILED", traceback.format_exc()[-1500:])
            side_b(T, p, u, N, vol, name)
            if name == "inner": scan(find("steps_m7_inner.npz")[0])
        except Exception: say(name, "FAILED", traceback.format_exc()[-1500:])
    say("FINISHED")
main()
