"""The rays of one slab of the inner half counted along m7 (environment: Z0, Z1, SLAB)."""
import io, json, os, subprocess, sys, time
try: import numcodecs
except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numcodecs"], check=True); import numcodecs
import numpy as np, requests, multiprocessing as mp; from concurrent.futures import ThreadPoolExecutor; from scipy.signal import find_peaks
T0 = time.time(); OUT = os.environ.get("OUT", "/kaggle/working/"); TEST = os.environ.get("EARLYTEST"); Z0, Z1, SKIP, NAME = int(os.environ["Z0"]), int(os.environ["Z1"]), None, "_" + os.environ["SLAB"]; FIRST, LASTSEED, NT, D = 14, 62, 384, 16
ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/"; say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True); H = requests.Session(); H.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64)); NTH = 16
def get(u):
    for k in range(8):
        try:
            r = H.get(u, timeout=90)
            if r.status_code in (403, 404): return None
            if r.ok: return r.content
        except requests.RequestException: pass
        time.sleep(1 + k)
    raise IOError(u)
class Vol:
    ""
    def __init__(s, u, keep):
        s.u = ROOT + u; m = json.loads(get(s.u + "/.zarray")); s.dec = numcodecs.get_codec(m["compressor"]).decode; s.sep = m.get("dimension_separator", "."); s.cs = m["chunks"][0]; s.n = np.array(m["shape"]); s.keep = keep; s.ch = {}; s.read = s.missing = 0; assert m["dtype"] in ("|u1", "<u1") and m["order"] == "C"
    def one(s, i):
        r = get(s.u + "/" + s.sep.join(map(str, i))); return None if r is None else np.frombuffer(s.dec(r), np.uint8)
    def at(s, q, ex):
        o = np.zeros(q.shape[:-1], np.uint8); c = q // s.cs; lo = c.reshape(-1, 3).min(0); n = c.reshape(-1, 3).max(0) - lo + 1; f = np.ravel_multi_index(tuple(np.moveaxis(c - lo, -1, 0)), n); there = np.zeros(int(n.prod()), bool); there[f.ravel()] = True; I = [tuple(int(x) for x in lo + np.unravel_index(k, n)) for k in np.flatnonzero(there)]
        new = [i for i in I if i not in s.ch]; s.read += len(new)
        for i, a in zip(new, ex.map(s.one, new)): s.ch[i] = a; s.missing += a is None
        slot = np.full(int(n.prod()), -1); have = [(k, s.ch[i]) for k, i in zip(np.flatnonzero(there), I) if s.ch[i] is not None]
        if have:
            for j, (k, _) in enumerate(have): slot[k] = j
            g = slot[f]; ok = g >= 0; p = q[ok] - c[ok] * s.cs; flat = (p[:, 0] * s.cs + p[:, 1]) * s.cs + p[:, 2]; g = g[ok]; v = np.empty(len(g), np.uint8); r = np.argsort(g, kind="stable"); e = np.searchsorted(g[r], np.arange(len(have) + 1))
            for j, (_, a) in enumerate(have): w = r[e[j]:e[j + 1]]; v[w] = a[flat[w]]
            o[ok] = v
        for i in list(s.ch)[:max(0, len(s.ch) - s.keep)]: s.ch.pop(i)
        return o
M7 = "representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr/0"; CO = "representations/predictions/lasagna/20260411134726-lasagna-20260419180421-L2/PHercParis4-20260411134726-las-sd2-5b17ff6c_cos.ome.zarr/3"
def official():
    ""
    B = ROOT + "representations/spiral/20260411134726-spiral-dataset-20261019084150/winding_inference/"; arr = lambda s, k: np.load(io.BytesIO(get(B + f"{s}/{k}.npy")), allow_pickle=False); base = 0; keep = [[] for _ in range(7)]; rng = np.random.default_rng(0)
    for s in json.loads(get(B + "manifest.json"))["shards"]:
        s = s["name"]; o, u, off, w = (arr(s, k) for k in ("ray_origin_zyx", "ray_step_zyx", "crossing_offsets", "seed_winding")); t, v = arr(s, "crossing_t"), arr(s, "crossing_level"); z = np.sort(np.stack([o[:, 0] + t[off[:-1]] * u[:, 0], o[:, 0] + t[off[1:] - 1] * u[:, 0]]), 0); mid = o[:, 0] + 192 * u[:, 0]
        ok = (z[1] >= Z0) & (z[0] < Z1) if SKIP is None else (mid >= Z0) & (mid < Z1) & ~((z[1] >= SKIP[0]) & (z[0] < SKIP[1])); inner = np.flatnonzero(ok & (w >= 30) & (w <= 57)); k = np.flatnonzero(ok & (w >= FIRST) & (w <= LASTSEED)); n = np.diff(off)[k]; c = np.repeat(off[:-1][k], n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); [a.append(b) for a, b in zip(keep, (o[k], u[k], w[k], k + base, n, t[c], v[c]))]; base += len(o)
    o, u, w, i, n, t, v = [np.concatenate(a) for a in keep]; inner = np.flatnonzero(w < FIRST); inner = inner[rng.permutation(len(inner))[:3000]]; k = np.r_[np.flatnonzero(w >= FIRST), inner]; f = np.r_[0, np.cumsum(n)]; return o[k], u[k], w[k], i[k], [(t[f[j]:f[j + 1]], v[f[j]:f[j + 1]].astype(float)) for j in k], base
def runs(p):
    ""
    p = p.copy(); p[1:-1] |= p[:-2] & p[2:]; b = np.flatnonzero(np.diff(np.r_[0, p.astype(np.int8), 0])); return (b[::2] + b[1::2] - 1) / 2, b[1::2] - b[::2]
def count(m, c):
    ""
    S = [runs(x)[0] for x in m]; t, w = runs(m[4]); k = max(len(t) - 1, 0); N, A, C = np.zeros(k, np.uint8), np.zeros(k, np.uint8), np.full(k, np.nan, np.float32)
    if k:
        for i in (0, 1, 2, 3, 5, 6, 7, 8):
            if len(S[i]) > 1: e = np.diff(np.interp(t, S[i], np.arange(len(S[i])), np.nan, np.nan)); f = np.isfinite(e); N += f; A += f & (np.abs(np.where(f, e, 0) - 1) < .5)
        pk = find_peaks(c.astype(np.float32), prominence=20)[0]
        if len(pk) > 1: C[:] = np.diff(np.interp(t, pk, np.arange(len(pk)), np.nan, np.nan))
    return t, w, N, A, C
def part(I):
    ""
    global VM, VC, EX, H
    if VM is None: H = requests.Session(); H.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=NTH)); VM, VC, EX = Vol(M7, 160), Vol(CO, 900), ThreadPoolExecutor(NTH)
    o, u = O[I].astype(np.float64), U[I].astype(np.float64); e = np.where(np.abs(u[:, :1]) < .95, np.array([[1., 0, 0]]), np.array([[0, 1., 0]])); e1 = e - (e * u).sum(1)[:, None] * u; e1 /= np.linalg.norm(e1, axis=1)[:, None]; e2 = np.cross(u, e1); off = np.stack([a * D * e1 + b * D * e2 for a in (-1, 0, 1) for b in (-1, 0, 1)], 1); mid = o[:, None] + np.arange(NT)[None, :, None] * u[:, None]
    m = VM.at(np.round(mid[:, None] + off[:, :, None]).astype(np.int32), EX) > 0; c = VC.at(np.round(mid / 2 - .25).astype(np.int32), EX); R = [count(m[i], c[i]) for i in range(len(I))]
    return I, [len(r[0]) for r in R], *[np.concatenate([r[k] for r in R]) for k in range(5)], (VM.read, VM.missing, VC.read, VC.missing), np.packbits(m, -1), c
def pieces(n, t, N, A, C, least=2, sup=.9, cos=.5, need=4):
    ""
    own = np.repeat(np.arange(len(n)), n); step = np.flatnonzero(own[1:] == own[:-1]); ok = (N >= need) & (A >= sup * N) & (np.abs(np.nan_to_num(C, nan=9.) - 1) < cos); s = np.zeros(len(own), bool); s[step] = ok; d = np.diff(np.r_[0, s.astype(np.int8), 0]); a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1); k = b - a >= least; return own[a[k]], a[k], b[k] - a[k] + 1, ok
if __name__ == "__main__":
    O, U, W, ID, OLD, ALL = official(); np_ = 4
    c = O + 192 * U; order = np.lexsort((c[:, 2], c[:, 1] // 160, c[:, 0] // 190)); size = 70 if TEST else 700; B = [order[i:i + size] for i in range(0, len(order), size)]; OUTER = np.asarray(W) >= FIRST; assert OUTER.all() and len(np.unique(ID)) == len(ID), "a ray twice"; say("seeds", dict(zip(*[x.tolist() for x in np.unique(W, return_counts=True)]))); say("official rays", int(OUTER.sum()), "and", int((~OUTER).sum()), "inner ones for the check, of", ALL, "bundles", len(B)); VM = None
    G = [None] * len(O); done = 0; T = {}; M9, CW = np.zeros((len(O), 9, NT // 8), np.uint8), np.zeros((len(O), NT), np.uint8)
    with (mp.get_context("fork").Pool(np_) if not TEST else ThreadPoolExecutor(1)) as P:
        for j, r in enumerate(P.imap_unordered(part, B, 6) if not TEST else P.map(part, B)):
            I, n, *v, seen, bits, wave = r; M9[I] = bits; CW[I] = wave; e = np.cumsum(n)[:-1]; es = np.cumsum(np.maximum(np.array(n) - 1, 0))[:-1]
            for i, a, b, x, y, z in zip(I, np.split(v[0], e), np.split(v[1], e), np.split(v[2], es), np.split(v[3], es), np.split(v[4], es)): G[i] = (a, b, x, y, z)
            if j % 10 == 0 or j == len(B) - 1: say("bundle", j + 1, "of", len(B), "chunks read and missing (m7, cosine) by this worker", seen)
    n = np.array([len(g[0]) for g in G]); t, w, N, A, C = (np.concatenate([g[k] for g in G]) for k in range(5)); L = np.concatenate([np.interp(g[0], a, b, np.nan, np.nan) for g, (a, b) in zip(G, OLD)]); mid = np.array([np.interp(192., a, b) for a, b in OLD]); own = np.repeat(np.arange(len(n)), n); wind = np.asarray(W)[own] + L - mid[own]
    np.savez_compressed(OUT + f"steps_m7{NAME}.npz", ray_origin_zyx=O.astype("<f4"), ray_step_zyx=U.astype("<f4"), seed_winding=W, official_ray=ID, sheets_per_ray=n.astype(np.int16), t=t.astype("<f4"), width=w.astype(np.uint8), side_rays=N, side_rays_say_one=A, cosine_wraps=C.astype("<f4"), official_number=L.astype("<f4"))
    np.savez_compressed(OUT + f"lines_m7{NAME}.npz", official_ray=ID, m7=M9, cosine=CW)
    r, a, k, ok = pieces(n, t, N, A, C); old = L[a + k - 1] - L[a]; at = (wind[a + k - 1] + wind[a]) / 2; T = {}
    T = "not printed: the marks are written first"
    x = OUTER[r]; r, a, k = r[x], a[x], k[x]; off = np.r_[0, np.cumsum(k)]; q = np.arange(off[-1]) - np.repeat(off[:-1], k); np.savez_compressed(OUT + f"rays_m7{NAME}.npz", ray_origin_zyx=O[r].astype("<f4"), ray_step_zyx=U[r].astype("<f4"), seed_winding=np.asarray(W)[r].astype("<i2"), crossing_offsets=off.astype("<i8"), crossing_t=t[np.repeat(a, k) + q].astype("<f4"), crossing_level=q.astype("<i2"), ray_confidence=np.ones(len(r), "<f4"), official_ray=np.asarray(ID)[r].astype("<i8"))
    e = np.flatnonzero(own[1:] == own[:-1]); e = OUTER[own[e]]; s = dict(z=[Z0, Z1], official_rays=int(OUTER.sum()), sheets=int(n[OUTER].sum()), steps=int(e.sum()), sure=round(float(ok[e].mean()), 4), side_rays_agree=round(float(((N >= 4) & (A >= .9 * N))[e].mean()), 4), cosine_agrees=round(float((np.abs(np.nan_to_num(C, nan=9.) - 1) < .5)[e].mean()), 4), pieces=len(r), sheets_per_piece=[float(x) for x in np.percentile(k, [5, 50, 95])] if len(k) else [], rays_with_a_piece=round(len(np.unique(r)) / max(int(OUTER.sum()), 1), 4), pieces_against_the_official_number_by_winding=T, seconds=round(time.time() - T0)); json.dump(s, open(OUT + f"rays_m7{NAME}.json", "w"), indent=1); say(json.dumps(s)); [say(f, os.path.getsize(OUT + f) // 1000, "KB") for f in (f"rays_m7{NAME}.npz", f"steps_m7{NAME}.npz")]
