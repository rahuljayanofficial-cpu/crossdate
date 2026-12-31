"""The certainty of the main count at every crossing: the ten marks of certainty.marks through the fitted curve.
    python -m crossdate.release.certainty.apply --solution n_second.npz --links links.npz --rows T.npz --weights sure_weights.json --out sure_clean_all.npz
--marks marks_b.npz takes marks that are already made (row, marks) instead of --links.
--half-b half_b.npz --marks-out marks_b.npz (with --links) writes the marks of the crossings on the left-out pieces, for certainty.fit_weights."""
import argparse, json
import numpy as np
from ..common import sure as U

NONE = -9999


def certainty(marks, z, weights):
    """0 to 100 for every row of `marks`, in parts of half a million"""
    s = np.zeros(len(z), np.uint8)
    for c in range(0, len(z), 500_000):
        e = slice(c, c + 500_000)
        s[e] = np.round(100 * U.sure(marks[e].astype(np.float32), z[e], weights["bands"], weights["floor"]))
    return s


def main(argv=None):
    q = argparse.ArgumentParser(prog="crossdate.release.certainty.apply", description=__doc__.splitlines()[0])
    for name in ("solution", "rows", "weights", "out"):
        q.add_argument(f"--{name}", required=True)
    q.add_argument("--links"); q.add_argument("--marks"); q.add_argument("--half-b"); q.add_argument("--marks-out")
    a = q.parse_args(argv)
    g, T, W = np.load(a.solution), np.load(a.rows), json.load(open(a.weights))
    key, mine = (x["ray"].astype(np.int64) * 1024 + x["level"] for x in (T, g))
    if a.marks:
        with np.load(a.marks) as m:
            rows, X = m["row"], m["marks"]
        ray, level, n, z = T["ray"][rows], T["level"][rows], g["n"][rows], T["z"][rows]
    else:
        rows = np.searchsorted(key, mine)
        assert (key[rows] == mine).all(), "the solution has other crossings than the rows"
        all_ = np.full(len(key), NONE, np.int32); all_[rows] = g["n"]
        with np.load(a.links) as f:
            X = U.marks(all_, f["i"], f["j"], f["d"], NONE)[rows].astype(np.float16)
        if a.marks_out:
            with np.load(a.half_b) as h:
                i = np.unique(h["i"])
            i = i[np.isin(i, rows)]
            order = np.argsort(rows)
            np.savez_compressed(a.marks_out, row=i.astype(np.int32), marks=X[order][np.searchsorted(rows[order], i)])
        ray, level, n, z = g["ray"], g["level"], g["n"], T["z"][rows]
    s = certainty(X, z, W)
    s[n == NONE] = 255
    np.savez_compressed(a.out, ray=ray, level=level, sure=s)
    print("crossings", len(s), "certainty 80 and more %", round(100 * float(((s >= 80) & (s < 255)).mean()), 1))


if __name__ == "__main__":
    main()
