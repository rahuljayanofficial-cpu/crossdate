"""The marks of the certainty for every crossing of the solution."""
import os, numpy as np, sure as U
OUT, TMP = os.environ.get("OUT", "/kaggle/working/"), os.environ.get("TMPD", "/tmp/world/"); NONE = -9999
with np.load(TMP + "T.npz") as f: key = f["ray"].astype(np.int64) * 1024 + f["level"]
with np.load(OUT + "n_second.npz") as g: rows = np.searchsorted(key, g["ray"].astype(np.int64) * 1024 + g["level"]); assert (key[rows] == g["ray"].astype(np.int64) * 1024 + g["level"]).all(); n = np.full(len(key), NONE, np.int32); n[rows] = g["n"]
with np.load(TMP + "links.npz") as f: X = U.marks(n, f["i"], f["j"], f["d"], NONE)[rows].astype(np.float16)
np.savez_compressed(OUT + "marks_all.npz", marks=X); print("MARKS", X.shape, flush=True)
if os.path.exists("on_b.npz"): i = np.cumsum(np.load("on_b.npz")["step"].astype(np.int64)); np.savez_compressed(OUT + "marks_b.npz", row=i.astype(np.int32), marks=X[i]); print("MARKS of half B", len(i), flush=True)
