"""The crossings on the hand-checked pieces that no count ties: the left-out half of the pieces that the certainty curve is fitted on.
    python -m crossdate.release.half_b --rows T.npz --pieces pieces_all.npz --heights fitz_pieces.npz --split split_first.npz --out half_b.npz
Points of the half B that lie within 24 voxels of a point of half A are dropped. Out: i (row), part (piece), m (turns along the piece), z, w (winding)."""
import argparse

import numpy as np
from scipy.spatial import cKDTree

from .common import ties as B


def at(q):
    return np.c_[q["z"], (q["winding"] + q["turn"]) * 14.95 * np.sin(2 * np.pi * q["turn"]), (q["winding"] + q["turn"]) * 14.95 * np.cos(2 * np.pi * q["turn"])].astype(np.float32)


def half_b(P, sub, rows):
    """under and above z 12,100 one after the other, each with its own pieces around the border"""
    s = sub[P["part"]]; z = rows["z"]; out = []
    for heights, held in ((lambda v: v < 12160, lambda v: v < 12100), (lambda v: v > 12040, lambda v: v >= 12100)):
        low = heights(P["z"])
        A = {k: v[low & (s == 0)] for k, v in P.items()}; J = {k: v[low & (s == 1)] for k, v in P.items()}
        d = cKDTree(at(A)).query(at(J), k=1, distance_upper_bound=24., workers=2)[0]; J = {k: v[~np.isfinite(d)] for k, v in J.items()}
        k = np.flatnonzero(held(z) & (rows["winding"] > 62.) & (rows["winding"] < 131)); t = {q: rows[q][k] for q in ("winding", "turn", "z", "ray")}
        i, p, m = B.on_piece(t, J); w = t["winding"][i]; q = (w >= 63.5) & (w < 129.5)
        out.append(dict(i=k[i[q]].astype(np.int32), part=p[q].astype(np.int32), m=m[q].astype(np.int16), z=t["z"][i[q]], w=w[q]))
    return {key: np.concatenate([o[key] for o in out]) for key in out[0]}


def main(argv=None):
    q = argparse.ArgumentParser(prog="crossdate.release.half_b", description=__doc__.splitlines()[0])
    for name in ("rows", "pieces", "heights", "split", "out"):
        q.add_argument(f"--{name}", required=True)
    a = q.parse_args(argv)
    with np.load(a.pieces) as g:
        P = dict(winding=g["w200"].astype(np.float32) / 200, turn=g["a65536"].astype(np.float32) / 65536, part=g["piece"].astype(np.int64), turns=g["turns"].astype(np.int32))
    P["z"] = np.load(a.heights)["z4"].astype(np.float32) / 3
    with np.load(a.rows) as g:
        rows = {k: g[k] for k in ("z", "winding", "turn", "ray")}
    with np.load(a.split) as g:
        out = half_b(P, g["sub"], rows)
    np.savez_compressed(a.out, **out)
    print("crossings", len(out["i"]), "pieces", len(np.unique(out["part"])))


if __name__ == "__main__":
    main()
