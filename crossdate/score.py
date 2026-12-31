"""The score of the main table, for any finished spiral fit of Scroll 1: how many of the organisers' hidden points lie on one turn.

    python -m crossdate.score --villa villa/spiral-fitting --axis scroll1/umbilicus.json --fit out/ [--against other_out/]

Run it in villa's own environment (docs/UNROLL.md). FIT is the --out folder of `python -m crossdate.unroll` or a checkpoint_fitted.ckpt of villa's.
The hidden points are read from the organisers' public bucket each time and are not written to disk; --points takes a folder that has them already.
Every line is judged by villa's own test (satisfaction_metrics.get_unattached_pcl_satisfied_counts). Printed for each kind of points: the lines,
their points, how many hold and the share; then the mean over the kinds, which is the score in the tables, and beside it the share over all points
together. The 90 % ranges come from drawing whole lines again, 4,000 times. With --against both fits are read and their difference gets its range
from the same draws, as in the main table.

    python -m crossdate.score --counts docs/scores.csv

needs neither villa nor a download: it computes the tables of the pages from the counts kept in the repository, for every fit and every hidden line
how many of its points hold.
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .unroll import fetch, inputs

KINDS = {"arcs": "arcs", "fibres": "hand-traced fibres", "marks": "marks"}
FILES = {"arcs": "same_windings.json", "marks": "relative_windings.json"}
SPACING = 16.0                      # voxels between the points of a line, villa's default
DRAWS, SEED = 4000, 21


# ---- the hidden points

def public(s=None):
    """{file: its content} from the organisers' bucket, kept in memory"""
    s = s or fetch.session()
    keys = [fetch.SPIRAL + f for f in FILES.values()] + sorted(k for k in fetch.names(s, fetch.SPIRAL + "eval_fibers/") if k.endswith(".json"))
    with ThreadPoolExecutor(24) as pool:
        got = list(pool.map(lambda k: fetch.get(s, k), keys))
    if None in got:
        raise SystemExit(f"not in the bucket: {fetch.BUCKET + keys[got.index(None)]}")
    return {k[len(fetch.SPIRAL):]: json.loads(d) for k, d in zip(keys, got)}


def local(folder):
    """the same from a folder"""
    folder = Path(folder)
    files = [folder / f for f in FILES.values()] + sorted((folder / "eval_fibers").glob("*.json"))
    return {f.relative_to(folder).as_posix(): json.loads(f.read_text()) for f in files}


def lines(files):
    """(kind, name, {id: point as villa keeps it}); arcs and fibres carry no turn number, marks their relative one; level of 9.6 um"""
    nan = float("nan")
    for kind, f in FILES.items():
        for key, c in sorted(files[f]["collections"].items()):
            yield kind, f"{kind}-{key}", {int(i): {"zyx": np.array(p["p"][::-1], float),
                                                   "winding_annotation": nan if kind == "arcs" or p.get("wind_a") is None else float(p["wind_a"])}
                                          for i, p in c["points"].items()}
    for f in sorted(f for f in files if f.startswith("eval_fibers/")):
        yield "fibres", Path(f).stem, {i: {"zyx": np.array(p[::-1], float) / 4, "winding_annotation": nan} for i, p in enumerate(files[f]["line_points"])}


def strips(files, z, V):
    """every line cut to its longest run inside the heights, by villa's functions -> [(kind, strip)]"""
    out = []
    for kind, name, points in lines(files):
        V.normalise_pcl_winding_annotations({name: {"points": points, "name": name}})
        run = V.longest_run_in_z_window(sorted(points.items()), *z, 0)
        strip = V.regular_unattached_strip(name, {"points": dict(run), "name": name}, SPACING) if len(run) > 1 else None
        if strip is not None:
            out.append((kind, strip))
    return out


# ---- the fit

def checkpoint(path):
    """a checkpoint, or the last one below an --out folder"""
    path = Path(path).resolve()
    if path.is_file():
        return path
    found = sorted(path.rglob("checkpoint_fitted.ckpt"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit(f"no checkpoint_fitted.ckpt below {path}")
    return found[-1]


def model(path, axis, villas_axis=False):
    """villa's model with the parameters of the checkpoint -> transform (scan to spiral), spacing of the turns, heights, steps"""
    import torch
    from checkpoint_io import load_checkpoint_cpu
    from devices import fit_device
    from transforms import SpiralAndTransform
    from umbilicus import json_umbilicus_z_to_yx

    c, device = load_checkpoint_cpu(path), fit_device()
    cfg, z0, z1 = c["cfg"], int(c["z_begin"]), int(c["z_end"])
    radius, margin = int(cfg["model_flow_bounds_radius"]), int(cfg["model_flow_bounds_z_margin"])
    z = np.arange(z0, z1)
    yx = json_umbilicus_z_to_yx(str(axis), coordinate_scale=1.0)(z)
    m = SpiralAndTransform(
        flow_integration_steps=cfg["model_num_flow_integration_steps"], flow_integration_solver=cfg["model_flow_integration_solver"],
        umbilicus_zyx=torch.from_numpy(np.concatenate([z[:, None], yx], 1).astype(np.float32)).to(device),
        flow_min_corner_zyx=torch.tensor([z0 - margin, -radius, -radius], device=device),
        flow_max_corner_zyx=torch.tensor([z1 + margin, radius, radius], device=device), config=cfg, spiral_outward_sense=c["spiral_outward_sense"])
    m.load_state_dict(c["spiral_and_transform"])
    m.to(device).requires_grad_(False)
    if not villas_axis:                                     # `crossdate.unroll` smooths the axis over the whole scroll (unroll/fit.py)
        t = m.umbilicus_transform
        h, yx = (torch.from_numpy(np.ascontiguousarray(x)) for x in inputs.axis(axis))
        t._z, t._yx = h[:, None].to(t._z), yx.to(t._yx)
    return m.get_slice_to_spiral_transform(), m.get_dr_per_winding(), (z0, z1), c.get("completed_iterations")


def judge(transform, spacing, strip_list):
    """villa's test -> points that hold and points, for every line"""
    import torch
    from fit_spiral import get_or_build_unattached_pcl_flat
    from pcl_views import _UnattachedPclStripList
    from satisfaction_metrics import get_unattached_pcl_satisfied_counts

    with torch.no_grad():
        good, total, _ = get_unattached_pcl_satisfied_counts(transform, spacing, _UnattachedPclStripList(strip_list), get_or_build_unattached_pcl_flat)
    return good.cpu().numpy(), total.cpu().numpy()


# ---- the table

def table(kind, total, *goods):
    """for every fit {kind: (lines, points, hold, share), "mean": (share, low, high), "all": (points, hold, share, low, high)}; with two fits also
    "gain": the first less the second, for the mean and for all points"""
    kind, total = np.asarray(kind), np.asarray(total)
    dice, kinds = np.random.default_rng(SEED), [k for k in KINDS if (kind == k).any()]
    out, means, alls = [{} for _ in goods], [0] * len(goods), [[0, 0] for _ in goods]
    for k in kinds:
        i = np.flatnonzero(kind == k)
        drawn = i[dice.integers(0, len(i), (DRAWS, len(i)))]                    # the same lines for every fit
        for j, good in enumerate(np.asarray(g) for g in goods):
            out[j][k] = (len(i), int(total[i].sum()), int(good[i].sum()), 100 * good[i].sum() / total[i].sum())
            hold, points = good[drawn].sum(1), total[drawn].sum(1)
            means[j] = means[j] + 100 * hold / np.maximum(points, 1) / len(kinds)
            alls[j] = [alls[j][0] + hold, alls[j][1] + points]
    alls = [100 * hold / np.maximum(points, 1) for hold, points in alls]
    for j, r in enumerate(out):
        points, hold = (sum(r[k][x] for k in kinds) for x in (1, 2))
        r["mean"] = (float(np.mean([r[k][3] for k in kinds])), *np.percentile(means[j], [5, 95]))
        r["all"] = (points, hold, 100 * hold / points, *np.percentile(alls[j], [5, 95]))
    if len(goods) == 2:
        a, b = out
        a["gain"] = {"mean": (a["mean"][0] - b["mean"][0], *np.percentile(means[0] - means[1], [5, 95])),
                     "all": (a["all"][2] - b["all"][2], *np.percentile(alls[0] - alls[1], [5, 95]))}
    return out


def show(r):
    out = [f"{'':24}{'lines':>8}{'points':>9}{'hold':>9}{'share':>8}   90 % range"]
    for k, name in KINDS.items():
        if k in r:
            out.append(f"{name:24}{r[k][0]:8,}{r[k][1]:9,}{r[k][2]:9,}{r[k][3]:7.1f}%")
    m, a = r["mean"], r["all"]
    out.append(f"{'mean over the kinds':24}{'':26}{m[0]:7.1f}%   {m[1]:.1f} to {m[2]:.1f}")
    out.append(f"{'all points together':24}{sum(r[k][0] for k in KINDS if k in r):8,}{a[0]:9,}{a[1]:9,}{a[2]:7.1f}%   {a[3]:.1f} to {a[4]:.1f}")
    return "\n".join(out)


# ---- the kept counts

FITS = {"start_1": "Crossdate, start 1", "start_2": "Crossdate, start 2", "fast_1": "fast course, start 1", "fast_2": "fast course, start 2",
        "long": "38 mm in one fit", "control": "control: inner sheets of the automatic count alone", "fibres_same_settings": "fibres alone, Crossdate's settings"}
ALONE = "fibres_alone"


def counts(path):
    """{heights: (kinds, points, {fit: points that hold, for every line})}; a fit that wasn't read at a height is left out there"""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for h in dict.fromkeys(r["heights"] for r in rows):
        at = [r for r in rows if r["heights"] == h]
        out[h] = ([r["kind"] for r in at], np.array([int(r["points"]) for r in at]),
                  {n: np.array([int(r[n]) for r in at]) for n in (ALONE, *FITS) if at[0][n] != ""})
    return out


def show_counts(path):
    """every fit against the fibres alone, height by height -> {heights: {fit: its table}}"""
    out = {}
    for h, (kind, total, fits) in counts(path).items():
        out[h] = {}
        for n in FITS:
            if n in fits:
                out[h][n], out[h][ALONE] = table(kind, total, fits[n], fits[ALONE])
        kinds = [k for k in KINDS if k in out[h][ALONE]]
        print(f"\nz {h:47}" + "".join(f"{k:>8}" for k in kinds) + f"{'mean':>8}{'all':>8}   less the fibres alone, 90 % range")
        for n, r in sorted(out[h].items(), key=lambda x: x[0] != ALONE):
            gain = "   {:+.1f} ({:+.1f} to {:+.1f})".format(*r["gain"]["mean"]) if n != ALONE else ""
            print(f"{FITS.get(n, 'automatic fibres alone'):49}" + "".join(f"{r[k][3]:8.1f}" for k in kinds) + f"{r['mean'][0]:8.1f}{r['all'][2]:8.1f}{gain}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m crossdate.score", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", help="docs/scores.csv: print the tables of the pages from the kept counts, nothing else is needed")
    ap.add_argument("--fit", help="--out folder of crossdate.unroll, or a checkpoint_fitted.ckpt")
    ap.add_argument("--against", help="a second fit of the same heights; the difference is printed too")
    ap.add_argument("--villa", help="villa/spiral-fitting")
    ap.add_argument("--axis", help="umbilicus.json of the spiral dataset")
    ap.add_argument("--villas-axis", nargs="+", default=[], choices=["fit", "against"], metavar="fit|against",
                    help="which of the two was made by villa's fit_spiral.py without Crossdate, which smooths the axis within its own heights only")
    ap.add_argument("--points", help="folder with same_windings.json, relative_windings.json and eval_fibers/; default: read from the public bucket")
    ap.add_argument("--z", nargs=2, type=int, metavar=("BEGIN", "END"), help="judge these heights only; default: all heights of the fit")
    a = ap.parse_args(argv)
    if a.counts:
        return show_counts(a.counts)
    if not (a.fit and a.villa and a.axis):
        ap.error("--fit, --villa and --axis are needed (or --counts alone)")
    fits = {name: checkpoint(p) for name, p in (("fit", a.fit), ("against", a.against)) if p}
    axis, points = Path(a.axis).resolve(), Path(a.points).resolve() if a.points else None
    here, villa = os.getcwd(), str(Path(a.villa).resolve())
    os.chdir(villa)                                         # villa's modules expect to run from their own folder
    sys.path.insert(0, villa)
    try:
        import pcl_views

        files, goods, heights, before = local(points) if points else public(), [], None, None
        for name, path in fits.items():
            transform, spacing, z, steps = model(path, axis, name in a.villas_axis)
            heights = heights or tuple(a.z or z)
            if heights[0] < z[0] or heights[1] > z[1]:
                raise SystemExit(f"{path} covers heights {z[0]} to {z[1]}, not {heights[0]} to {heights[1]}")
            if before is None:
                cut = strips(files, heights, pcl_views)
                if not cut:
                    raise SystemExit("no hidden points at these heights")
            good, before = judge(transform, spacing, [s for _, s in cut])
            goods.append(good)
            print(f"{name}: {path}, {steps} steps, heights {heights[0]:,} to {heights[1]:,}", flush=True)
    finally:
        os.chdir(here)
    results = table([k for k, _ in cut], before, *goods)
    for name, r in zip(fits, results):
        print(f"\n{name}\n{show(r)}")
    if "gain" in results[0]:
        print("\nfit less against, points in 100")
        for k, name in (("mean", "mean over the kinds"), ("all", "all points together")):
            print("{:24}{:+.1f} ({:+.1f} to {:+.1f})".format(name, *results[0]["gain"][k]))
    return results


if __name__ == "__main__":
    main()
