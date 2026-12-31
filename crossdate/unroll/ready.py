"""The fit's input for one range of heights, ready to use: fit_input_<from>-<to>.npz (one file, about 3 MB) -> OUT/inputs.npz for crossdate.unroll.fit.

Coordinates are z, y, x at the 9.6 um level of the scan; everything is Crossdate's own.

tile       [n, 4]  turn, eighth of a turn, block of heights, part: the name of each piece of sheet
cells      [n, rows, columns, 3]  int16, the piece's grid of places, -1 outside it
numbered   [n]     False: the piece goes in as a surface without its number
points     [m, 3]  half voxels, single crossings;               points_turn  [m]
crossings  [k, 3]  half voxels, crossings that pairs are drawn from;  crossings_turn  [k]
about      JSON: z, constant (fit's number minus Crossdate's), inner_share (share of the piece draws for turns 15-57), pairs (ours for each of the
           fit's own), points (drawn a step), settings (counts of draws, scaled to the area of the pieces)
"""
import json
from pathlib import Path

import numpy as np

from . import inputs


def prepare(file, axis_file, out, pairs=3_000_000):
    """writes OUT/inputs.npz -> (heights, settings, what it holds)"""
    with np.load(file) as f:
        d = {k: f[k] for k in f.files}
    about = json.loads(str(d["about"]))
    z, ax = about["z"], inputs.axis(axis_file)
    p, n = d["crossings"].astype(np.float32) / 2, d["crossings_turn"].astype(np.int64)
    a, b, turns = inputs.pair_pool(p.astype(np.float64), n, z, ax, want=pairs)
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out) / "inputs.npz", tile=d["tile"], grid=d["cells"].astype(np.float32), numbered=d["numbered"],
             point_zyx=d["points"].astype(np.float32) / 2, point_number=d["points_turn"].astype(np.int32), pair_zyx=p, pair_a=a, pair_b=b, pair_turns=turns,
             constant=about["constant"], z=np.array(z, float), inner_share=about["inner_share"], pairs_for_each=about["pairs"], points_a_step=about["points"])
    said = dict(pieces=len(d["tile"]), inner=int((d["tile"][:, 0] < inputs.FIRST).sum()), without_number=int((~d["numbered"]).sum()), points=len(d["points"]),
                crossings_in_pairs=len(p), pairs=len(a), constant=about["constant"])
    return z, about["settings"], said
