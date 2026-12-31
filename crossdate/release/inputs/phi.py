"""v3's position at every crossing."""
import glob, json, os, sys, time, zipfile; import numpy as np; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor; from scipy.ndimage import map_coordinates; from crossdate.recount import kept
T0 = time.time(); say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True); IN, OUT = os.environ.get("IN", "/kaggle/input"), os.environ.get("OUT", "/kaggle/working/"); find = lambda n: sorted(glob.glob(f"{IN}/**/{n}", recursive=True)); W0 = float(os.environ.get("W0", 57))


def places():
    ""
    rays, own = [], np.full(4_000_000, -1, np.int8); files = find("rays_m7*.npz")
    for q, f in enumerate(files):
        with np.load(f) as z: r = {k: z[k] for k in ("crossing_offsets", "crossing_t", "crossing_level", "official_ray", "ray_origin_zyx", "ray_step_zyx")}
        assert (own[r["official_ray"]] < 0).all(), "a ray in two files"; own[r["official_ray"]] = q; rays.append(r)
    P = [np.load(f) for f in find("table_*.npz")]; T = {k: np.concatenate([p[k] for p in P]) for k in ("ray", "winding", "level", "official")}; del P; k = np.flatnonzero(T["winding"] >= W0); T = {q: v[k] for q, v in T.items()}; key = T["ray"].astype(np.int64) * 1024 + T["level"]; one = np.unique(key, return_index=True)[1]; T = {q: v[one] for q, v in T.items()}; p = np.zeros((len(one), 3), np.float32)
    for q, r in enumerate(rays):
        m = np.flatnonzero(own[T["official"]] == q)
        if not len(m): continue
        of, c = np.unique(r["official_ray"], return_counts=True); alone = np.full(4_000_000, -1, np.int64); k = np.isin(r["official_ray"], of[c == 1]); alone[r["official_ray"][k]] = np.flatnonzero(k); x = alone[T["official"][m]]; d = (T["ray"][m] - x)[x >= 0]; v, c = np.unique(d, return_counts=True); first = int(v[c.argmax()]); g = T["ray"][m] - first; assert (r["official_ray"][g] == T["official"][m]).all(), "ray numbers don't fit"
        off = r["crossing_offsets"]; c_ = off[g] + T["level"][m] - r["crossing_level"][off[g]]; assert (c_ < off[g + 1]).all(); p[m] = r["ray_origin_zyx"][g] + r["crossing_t"][c_, None] * r["ray_step_zyx"][g]; say(os.path.basename(files[q]), "first number", first, "agreed by", round(float(c.max() / c.sum()), 5), "crossings", len(m))
    return T, p


def face(a, b, g):
    ""
    best = None; x = a[0] + (a[0] - a[1]) * (g / 2)
    for s in (1., -1.):
        d = x - s * (b[0] + (b[0] - b[1]) * (g / 2)); d = d[np.isfinite(d)]
        if len(d) < 50: return 0., 1., 0., np.full(a[0].shape, np.nan, np.float32)
        z = np.exp(2j * np.pi * d).mean()
        if best is None or abs(z) > best[0]: best = (float(abs(z)), s, float(np.angle(z) / (2 * np.pi)))
    r, s, c = best; d = x - s * (b[0] + (b[0] - b[1]) * (g / 2)) - c; n = np.round(d); return r, s, c, np.where(np.abs(d - n) < .3, n, np.nan).astype(np.float32)


def at_face(n, u, v):
    ""
    i, j = np.clip(np.round(u).astype(int), 0, n.shape[0] - 1), np.clip(np.round(v).astype(int), 0, n.shape[1] - 1); o = n[i, j]; k = np.flatnonzero(~np.isfinite(o))
    if len(k):
        p = np.pad(n, 1, constant_values=np.nan); q = np.stack([p[i[k] + a, j[k] + b] for a in range(3) for b in range(3)]); c = np.isfinite(q).sum(0); m = np.full(len(k), np.nan, np.float32); y = c >= 3
        if y.any(): m[y] = np.round(np.nanmedian(q[:, y], 0))
        o = o.copy(); o[k] = m
    return o


REACH = float(os.environ.get("REACH", 8))


def fields(path):
    ""
    kind, step, filters, code = kept._codecs()["position"]; out = {}
    with zipfile.ZipFile(path) as f:
        for n in f.namelist():
            if not n.startswith("position/") or n.split("/")[1].startswith("."): continue
            x = code.decode(f.read(n))
            for t in reversed(filters): x = t.decode(x)
            h = np.frombuffer(x, kind); m = round(len(h) ** (1 / 3)); out[tuple(int(q) for q in n.split("/")[1].split("."))[1:]] = h.reshape(m, m, m).astype(np.float32)
    return out


def layer(job):
    ""
    path, first, edge, upper = job; F = fields(path); G = fields(upper) if upper and REACH else {}; step = 4; m = edge // step; fit = []

    def own(first, H, low=None):
        ""
        a, b = np.searchsorted(Z, (first - .5, first + (edge if low is None else low) - .5)); r = ORDER[a:b]; q = P_[r]; yx = np.floor((q[:, 1:] - LOW) / edge).astype(np.int64); key = yx[:, 0] * 1000 + yx[:, 1]; s = np.argsort(key, kind="stable"); r, q, yx, key = r[s], q[s], yx[s], key[s]; cut = np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(key)] if len(key) else np.zeros(1, int); out = {}
        for c, e in zip(cut[:-1], cut[1:]):
            y, x = int(yx[c, 0]), int(yx[c, 1]); h = H.get((y, x))
            if h is not None: lo = np.array([first, LOW + y * edge, LOW + x * edge], np.float32) + step // 2; out[y, x] = (r[c:e], q[c:e], map_coordinates(h, ((q[c:e] - lo) / step).T, order=1, mode="nearest"))
        return out
    here = own(first, F); above = own(first + edge, G, REACH) if G else {}; X = [[], [], [], []]

    def pair(A, B, ax, HA, HB, la, lb):
        ""
        a, b = np.moveaxis(F[A], ax, 0), np.moveaxis((G if ax == 0 else F)[B], ax, 0); r, s, c, n = face(a[[m - 1, m - 2]], b[[0, 1]], 1.); fit.append(r)
        if r < .5: return
        corner = np.array([first, LOW + A[0] * edge, LOW + A[1] * edge], np.float32); plane = corner[ax] + edge - .5; oth = [q for q in range(3) if q != ax]
        for rows, Y, ly, back in ((HB.get(B), A, la, 0), (HA.get(A), B, lb, 1)):
            if rows is None: continue
            k = np.flatnonzero(np.abs(rows[1][:, ax] - plane) < REACH)
            if not len(k): continue
            q, f = rows[1][k], rows[2][k]; w = at_face(n, *((q[:, x] - corner[x] - step // 2) / step for x in oth)); g = np.isfinite(w); f = (s * f + c + w if not back else s * (f - c - w))[g]; X[0].append(rows[0][k][g].astype(np.int32)); X[1].append(np.full(g.sum(), ly, np.int8)); X[2].append(np.tile(np.array(Y, np.int16), (int(g.sum()), 1))); X[3].append(f.astype(np.float16))
    if REACH:
        for A in F:
            for ax, B in ((1, (A[0] + 1, A[1])), (2, (A[0], A[1] + 1))):
                if B in F and (A in here or B in here): pair(A, B, ax, here, here, 0, 0)
            if A in G and (A in here or A in above): pair(A, A, 0, here, above, 0, 1)
    j = lambda x, e: np.concatenate(x) if x else e; none = np.zeros(0, np.int32), np.zeros((0, 2), np.int16), np.zeros(0, np.float16); mine = [j([v[0].astype(np.int32) for v in here.values()], none[0]), j([np.tile(np.array(k, np.int16), (len(v[0]), 1)) for k, v in here.items()], none[1]), j([v[2].astype(np.float16) for v in here.values()], none[2])]
    return (*mine, j(X[0], none[0]), j(X[1], np.zeros(0, np.int8)), j(X[2], none[1]), j(X[3], none[2]), np.array(fit, np.float32))


def main():
    global ORDER, Z, P_, LOW
    T, p = places(); P_ = p; ORDER = np.argsort(p[:, 0], kind="stable"); Z = p[ORDER, 0]; files = {}; jobs = []
    for f in find("cubes_*.zarr.zip"):
        with zipfile.ZipFile(f) as z: edge = json.loads(z.read("sheet/.zarray"))["chunks"][0]; low = json.loads(z.read("sheet/.zattrs"))["offset"]
        jobs.append((f, int(os.path.basename(f).split("_")[1].split(".")[0]) + low, edge)); LOW = low
    say(len(jobs), "layers of blocks, edge", edge, "offset", LOW, "| crossings", len(p)); phi, block = np.full(len(p), np.nan, np.float16), np.full(len(p), -1, np.int32); many = int(os.environ.get("POOL", 4)); import multiprocessing as mp
    pool = mp.get_context("fork").Pool(many) if many else None
    jobs = [(*job, jobs[n + 1][0] if n + 1 < len(jobs) and jobs[n + 1][1] == job[1] + job[2] else None) for n, job in enumerate(jobs)]; more = [[], [], []]; fits = []
    for n, (r, q, v, r2, up2, q2, v2, fit) in enumerate(pool.imap(layer, jobs) if pool else map(layer, jobs)):
        phi[r] = v; block[r] = n * 10_000 + q[:, 0].astype(np.int32) * 100 + q[:, 1]; more[0].append(r2); more[1].append((n + up2.astype(np.int32)) * 10_000 + q2[:, 0].astype(np.int32) * 100 + q2[:, 1]); more[2].append(v2); fits.append(fit)
        if n % 8 == 0: say("layer", n, os.path.basename(jobs[n][0]), len(r), "crossings")
    same = np.r_[False, (np.diff(T["ray"]) == 0) & (np.diff(T["level"].astype(np.int32)) == 1)]; b = np.r_[-2, block[:-1]]; k = same & (block >= 0) & (b == block); d = np.where(k, phi.astype(np.float32) - np.r_[0, phi[:-1].astype(np.float32)], 0)
    u, iv = np.unique(block, return_inverse=True); up = np.bincount(iv, k & (d > .2), len(u)) - np.bincount(iv, k & (d < -.2), len(u)); sign = np.where(up < 0, -1, 1); phi = (phi * sign[iv]).astype(np.float16); d = (d * sign[iv])[k]; more = [np.concatenate(x) if x else np.zeros(0, np.int32) for x in more]; w = np.minimum(np.searchsorted(u, more[1]), len(u) - 1); more[2] = np.where(u[w] == more[1], more[2] * sign[w], more[2]).astype(np.float16); fits = np.concatenate(fits) if fits else np.zeros(1)
    e, eb, ef = more[0], more[1], more[2].astype(np.float32); f = phi.astype(np.float32); near1 = lambda x: round(100 * float((np.abs(x - 1) < .35).mean()), 1) if len(x) else None
    h = np.flatnonzero(same[e] & (block[e - 1] == eb)); up1 = ef[h] - f[e[h] - 1]; nx = np.minimum(e + 1, len(f) - 1); h = np.flatnonzero((e + 1 < len(f)) & same[nx] & (block[nx] == eb)); up2 = f[nx[h]] - ef[h]; over = np.r_[up1, up2]; inside, face_ = near1(d), near1(over); say("steps with a rise of .65 to 1.35: inside a block", inside, "% of", len(d), "| over a face", face_, "% of", len(over)); good = face_ is None or len(over) < 200 or face_ > inside - 12
    if not good: more = [x[:0] for x in more]; say("the readings from the neighbour's block are left out")
    say("blocks turned round", int((up < 0).sum()), "of", len(u), "| blocks where the steps don't agree on the way out", int(((np.abs(up) < .6 * np.bincount(iv, k, len(u))) & (np.bincount(iv, k, len(u)) > 10)).sum())); rep = dict(crossings=len(p), with_a_block=round(100 * float((block >= 0).mean()), 2), steps_in_one_block=round(100 * float(k.sum() / same.sum()), 1), rise_over_a_step=np.percentile(d, [5, 25, 50, 75, 95]).round(3).tolist() if len(d) else None, steps_near_one=dict(inside=inside, over_a_face=face_, faces_used=bool(good)), faces=len(fits), faces_fit=np.percentile(fits, [5, 25, 50, 75]).round(3).tolist() if len(fits) else None, seen_from_the_next_block=round(100 * len(more[0]) / max(int((block >= 0).sum()), 1), 1)); np.savez_compressed(OUT + "phi.npz", ray=np.r_[T["ray"], T["ray"][more[0]]], level=np.r_[T["level"], T["level"][more[0]]], block=np.r_[block, more[1]].astype(np.int32), phi=np.r_[phi, more[2]], own=np.r_[np.ones(len(phi), bool), np.zeros(len(more[0]), bool)]); json.dump(rep, open(OUT + "phi_report.json", "w")); say("FINISHED", json.dumps(rep))


if __name__ == "__main__": main()
