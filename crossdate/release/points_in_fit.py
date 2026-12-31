"""Where the points of the hand-checked pieces lie in the published fit: winding, angle and height, straight from their places in the scan.
    python -m crossdate.release.points_in_fit --quarter quarter.npz --fit checkpoint.ckpt --axis umbilicus.json --out points_in_fit.npz
quarter.npz comes from crossdate.judge.sample_pieces --for-number. The counts read the result through the `points` step."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..export.sources import load_fit


def main(argv=None):
    q = argparse.ArgumentParser(prog="crossdate.release.points_in_fit", description=__doc__.splitlines()[0])
    for name in ("quarter", "fit", "axis", "out"):
        q.add_argument(f"--{name}", required=True)
    q.add_argument("--threads", type=int, default=4)
    a = q.parse_args(argv)
    fit = load_fit(a.fit, a.axis, None)
    with np.load(a.quarter) as f:
        zyx = f["zyx"]
    parts = [slice(c, c + 50_000) for c in range(0, len(zyx), 50_000)]
    with ThreadPoolExecutor(a.threads) as pool:
        spiral = np.concatenate(list(pool.map(lambda e: fit.to_spiral(zyx[e]), parts)))
    winding, turn = fit.number(spiral)
    np.savez_compressed(a.out, w200=np.round(winding * 200).astype(np.int32), a65536=np.round(turn * 65536).astype(np.int64) % 65536, z=spiral[:, 0].astype(np.float32))
    print("points in the fit", len(winding))


if __name__ == "__main__":
    main()
