"""villa's fit_spiral.py, unchanged, with Crossdate's inputs hooked in. Run by `python -m crossdate.unroll`, which sets:

    CROSSDATE_WORK   folder with inputs.npz (and fibres.npz)      CROSSDATE_VILLA   villa/spiral-fitting
    CROSSDATE_AXIS   umbilicus.json                               FIT_SPIRAL_CONFIG_OVERRIDES, FIT_SPIRAL_OUT_DIR (villa's own)

The arguments are villa's. Hooks: (1) the organisers' hand-checked pieces are left out; (2) Crossdate's sheets join as patches, each with its number
as an absolute winding; (3) the automatic fibres join as unnumbered strips; (4) single crossings join villa's absolute-winding loss; (5) as many
pairs of crossings as villa draws from its winding rays (or the number the ready input asks for) are drawn beside them into the same loss; (6) the axis
is smoothed; (7) with a ready input, the inner sheets get their area's share of the piece draws.
Written against villa commit 39441cad8 (17 Dec 2026).
"""
import math
import os
import sys
import textwrap
from pathlib import Path

import numpy as np

VILLA = os.path.abspath(os.environ["CROSSDATE_VILLA"])
WORK = Path(os.environ["CROSSDATE_WORK"]).resolve()
AXIS_FILE = os.path.abspath(os.environ["CROSSDATE_AXIS"])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs as I          # noqa: E402  (by its own folder: villa has modules of its own on the path)

os.chdir(VILLA)
sys.path.insert(0, VILLA)
import torch                                        # noqa: E402

import fit_spiral as F                              # noqa: E402
import object_store_inputs as OSI                   # noqa: E402
import transforms as TF                             # noqa: E402
import winding_supervision as WS                    # noqa: E402
from sample_spiral import get_theta_and_radii       # noqa: E402
from spiral_helpers import patch_intersects_z_roi, patch_sampling_quad_mask, prepare_patch_for_fit      # noqa: E402
from tifxyz import Patch                            # noqa: E402

with np.load(WORK / "inputs.npz") as f:
    IN = {k: f[k] for k in f.files}
POINTS_A_STEP = int(IN.get("points_a_step", 4800))
PAIRS_FOR_EACH = float(IN.get("pairs_for_each", 1))           # pairs of crossings for each pair that villa draws
INNER_SHARE = float(IN.get("inner_share", 0))                 # share of the piece draws for the turns below 58; 0: as villa draws
K, Z = int(IN["constant"]), IN["z"]
AX = I.axis(AXIS_FILE)
MARGIN = {}


def pieces(store, snapshot, **kw):
    out, counts = _pieces(store, snapshot, **kw)
    MARGIN["z"] = [kw[x] for x in ("z_begin", "z_end", "z_margin")]
    out.clear()
    return out, counts


def collection(cid, name, points, group, absolute):
    return {"id": cid, "name": name, "points": points, "color": [0.0, 0.0, 0.0], "source_file": None, "sampling_group": group,
            "metadata": {"winding_is_absolute": absolute, "input_role": "absolute" if absolute else "relative", "resident_collection_id": cid,
                         "reference": None, "geometry_revision": None}}


def add_sheets(patches, collections, first_id):
    """each piece as a patch, with one point that carries its number, in collections of an eighth of a turn by 384 voxels"""
    z0, z1, margin = MARGIN["z"]
    boxes = {}
    numbered = IN.get("numbered", np.ones(len(IN["tile"]), bool))
    for (n, eighth, *place), g, has_number in zip(IN["tile"], IN["grid"], numbered):
        valid = g[..., 0] >= 0
        rows, cols = np.flatnonzero(valid.any(1)), np.flatnonzero(valid.any(0))
        g = g[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        valid = g[..., 0] >= 0
        side = [np.linalg.norm(np.diff(g, axis=a), axis=-1)[valid.take(range(g.shape[a] - 1), a) & valid.take(range(1, g.shape[a]), a)] for a in (0, 1)]
        if not all(len(s) for s in side):
            continue
        p = Patch(torch.from_numpy(g.copy()), torch.tensor([1 / float(np.median(s)) for s in side], dtype=torch.float32), None, None,
                  "-".join(map(str, ("numbered", n, eighth, *place))), 0)
        p.name = p.uuid
        if not patch_intersects_z_roi(p, z0, z1) or prepare_patch_for_fit(p, z0, z1, 0) is not None:
            continue
        p._sampling_valid_quad_mask_np = mask = patch_sampling_quad_mask(p, z0, z1, margin)
        ij = np.argwhere(mask)
        ij = ij[ij[:, 1] >= 1] if eighth == 0 else ij[ij[:, 1] < g.shape[1] - 2] if eighth == I.EIGHTHS - 1 else ij      # no number right at angle 0
        if len(ij) < 20:
            continue
        i, j = ij[((ij - ij.mean(0)) ** 2).sum(1).argmin()]
        middle = (g[i, j] + g[i + 1, j] + g[i, j + 1] + g[i + 1, j + 1]) / 4
        patches[p.name] = p
        if not has_number:                                      # a surface only
            continue
        boxes.setdefault((int(eighth), int((middle[0] - z0) // 384)), []).append((p.name, int(i), int(j), int(n), middle))
    for box, points in sorted(boxes.items()):
        cid = first_id + len(collections)
        while cid in collections:
            cid += 1
        ps = {x: {"id": x, "collectionId": cid, "p": c[::-1].tolist(), "zyx": np.asarray(c, np.float64), "winding_annotation": float(n + K), "creation_time": 0,
                  "on_patch": {"id": u, "ij": [i + .5, j + .5], "edge_uuid": f"numbered-{cid}-{x}"}}
              for x, (u, i, j, n, c) in enumerate(sorted(points, key=lambda q: q[3]))}
        collections[cid] = collection(cid, f"numbered-{box[0]}-{box[1]}", ps, "crossdate_turn_numbers", True)


def add_fibres(collections):
    with np.load(WORK / "fibres.npz") as g:
        zyx, off = g["zyx"].astype(np.float64), g["off"]
    cid = max(list(collections) + [0]) + 1000
    for i in range(len(off) - 1):
        ps = {x: {"id": x, "collectionId": cid, "p": q[::-1].tolist(), "zyx": q, "winding_annotation": np.nan, "creation_time": 0}
              for x, q in enumerate(zyx[off[i]:off[i + 1]])}
        collections[cid] = collection(cid, f"fibres-{cid}", ps, "fibre_links", False)
        cid += 1


def points(store, snapshot, patches, first_id=0, dropped=None):
    out, counts = _collections(store, snapshot, patches, first_id=first_id, dropped=dropped)
    out = dict(out)
    add_sheets(patches, out, first_id)
    if (WORK / "fibres.npz").exists():
        add_fibres(out)
    return out, counts


# single crossings: the same error as villa's absolute loss, with its weight
P = IN["point_zyx"].astype(np.float32)
P_ANGLE = I.polar(P.astype(np.float64), AX)[0].astype(np.float32)
P_NUMBER = IN["point_number"] + K
DICE = np.random.default_rng(7)


def points_loss(transform, dr):
    k = DICE.integers(0, len(P), POINTS_A_STEP)
    x, a, n = (torch.as_tensor(v[k]).to(dr.device) for v in (P, P_ANGLE, P_NUMBER))
    theta, r, _ = get_theta_and_radii(transform(x)[..., 1:], dr)
    theta = theta / (2 * math.pi)
    return (r - dr * (a + torch.remainder(theta - a + .5, 1.0) - .5) - dr * n.to(dr.dtype)).abs().mean()


def with_points(transform, dr, *a, **kw):
    return _absolute(transform, dr, *a, **kw) + points_loss(transform, dr)


# pairs of crossings, beside the ones villa draws from its ray store
POOL = {}


def sample_relative(self, count, lo, hi, *, generator=None):
    t = _relative(self, count, lo, hi, generator=generator)
    if not POOL:
        for name in ("pair_zyx", "pair_a", "pair_b", "pair_turns"):
            POOL[name] = torch.as_tensor(IN[name]).to(self.device)
    k = torch.randint(len(POOL["pair_a"]), (int(round(len(t["target"]) * PAIRS_FOR_EACH)),), device=self.device, generator=generator)
    ours = torch.stack([POOL["pair_zyx"][POOL["pair_a"][k]], POOL["pair_zyx"][POOL["pair_b"][k]]], 1).to(t["points"].dtype)
    return {"points": torch.cat([t["points"], ours]), "target": torch.cat([t["target"], POOL["pair_turns"][k].to(t["target"].dtype)])}


# the inner sheets take their area's share of the piece draws
def shares(self, patches):
    w = _shares(self, patches)
    w = np.ones(len(patches)) / len(patches) if w is None else np.array(w, float)
    inner = np.array([int(str(p.name).split("-")[1]) < I.FIRST if str(p.name).startswith("numbered-") else False for p in patches])
    if inner.any() and not inner.all():
        w[inner] *= INNER_SHARE / w[inner].sum()
        w[~inner] *= (1 - INNER_SHARE) / w[~inner].sum()
    return w / w.sum()


# the smoothed axis
AXIS = [torch.from_numpy(np.ascontiguousarray(x)) for x in AX]
_umbilicus = TF.UmbilicusTransform.__init__


def smoothed(self, umbilicus, *a, **k):
    _umbilicus(self, umbilicus, *a, **k)
    self._z, self._yx = AXIS[0][:, None].to(self._z), AXIS[1].to(self._yx)


_pieces, _collections = OSI.materialize_patches, OSI.materialize_point_collections
OSI.materialize_patches, OSI.materialize_point_collections = pieces, points
_absolute = F.get_patch_abs_winding_loss
F.get_patch_abs_winding_loss = with_points
_relative = WS.WindingInferenceStore.sample_relative
WS.WindingInferenceStore.sample_relative = sample_relative
TF.UmbilicusTransform.__init__ = smoothed
if INNER_SHARE:
    _shares = F.FitContext._patch_sampling_probabilities
    F.FitContext._patch_sampling_probabilities = shares

if __name__ == "__main__":
    source = Path("fit_spiral.py").read_text()
    block = textwrap.dedent(source[source.index("if __name__ == '__main__':"):].split("\n", 1)[1])
    sys.argv = ["fit_spiral.py"] + sys.argv[1:]
    exec(compile(block, "fit_spiral_main", "exec"), F.__dict__)
