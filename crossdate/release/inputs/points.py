"""Every point of the hand-checked pieces with the fit's own height."""
import glob, json, os, numpy as np, numba as nb
IN, OUT = os.environ.get("IN", "/kaggle/input"), os.environ.get("OUT", "/kaggle/working/")


def find(name, where=""):
    f = [x for x in sorted(glob.glob(f"{IN}/**/{name}", recursive=True)) if where in x.replace("\\", "/")]; assert len(f) == 1, (name, f); return f[0]


@nb.njit
def follow(p, z, part, mine):
    at, j = np.full(len(z), -1, np.int64), 0
    for i in range(len(z)):
        while j < len(mine) and (part[j] < p[i] or (part[j] == p[i] and abs(mine[j] - z[i]) > 1)): j += 1
        if j == len(mine) or part[j] != p[i]: continue
        at[i] = j; j += 1
    return at


with np.load(find("pieces_all.npz")) as g: piece, z4, w200, a = g["piece"].astype(np.int64), g["z4"].astype(np.int32), g["w200"].copy(), g["a65536"].astype(np.int64)
with np.load(find("quarter.npz")) as q: part, scan, of = q["piece"].astype(np.int64), np.round(q["zyx"][:, 0].astype(np.float64) * 3).astype(np.int32), np.unique(q["name"], return_inverse=True)[1]
with np.load(find("points_in_fit.npz")) as t: tw, ta, tz = t["w200"].astype(np.int64), t["a65536"].astype(np.int64), t["z"].astype(np.float64)
assert len(tw) == len(part); at = follow(of[piece], z4, of[part], scan); print("points", len(w200), "found among the package's", int((at >= 0).sum())); assert (at >= 0).all() and (np.diff(at) > 0).all()
dw, da = tw[at] - w200, (ta[at] - a + 32768) % 65536 - 32768; out = w200 > 57.5 * 200; R = dict(points=len(w200), beyond=int(out.sum()), beyond_winding_or_angle_off_by_more_than_rounding=int((out & ((np.abs(dw) > 1) | (np.abs(da) > 1))).sum())); assert R["beyond_winding_or_angle_off_by_more_than_rounding"] < .01 * out.sum(), R
z = tz[at]; new = np.clip(np.round(z * 3), 0, 65535).astype(np.uint16); assert np.abs(new / 3. - z).max() < .2
with np.load(find("fitz_pieces.npz")) as f: old, chk = f["z4"].astype(np.float64) / 3, f["check_w200"]
k = np.sort(np.random.default_rng(0).choice(len(w200), len(old), replace=False)); assert (w200[k][::1000] == chk).all(); d = np.abs(z[k] - old)[out[k]]; R.update(searched_before=len(old), searched_beyond=len(d), searched_off_by_more_than_a_voxel=int((d > 1).sum()), searched_off_50_95_99_max=np.percentile(d, [50, 95, 99, 100]).round(2).tolist(), fit_less_scan_5_50_95=np.percentile(z - z4 / 3., [5, 50, 95]).round(1).tolist())
os.makedirs(OUT, exist_ok=True); np.savez_compressed(OUT + "fitz_pieces.npz", z4=new, check_w200=w200[::1000]); json.dump(R, open(OUT + "points_exchange.json", "w"), indent=1); print(json.dumps(R)); print("FINISHED")
