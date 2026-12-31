"""One command: Crossdate's sheets and crossings -> villa's spiral fit -> unrolled surfaces.

    python -m crossdate.unroll --villa villa/spiral-fitting --sheets sheets/ --crossings crossings.npz --axis umbilicus.json \\
        --z 16300 17400 --out out/ [--fast] [--fibres fibers.afv [--hidden eval_fibers/]] --inputs spiral-inputs.json [any further argument of villa's fit_spiral.py]

or, with the input that Crossdate's results were measured with (inner sheets included, one file for each range of heights):

    python -m crossdate.unroll --villa villa/spiral-fitting --ready fit_input_15360-16360.npz --axis umbilicus.json --out out/ [--fast] [...]

Writes out/inputs.npz (and out/fibres.npz), then runs villa's fit, which writes its results below out/fit/.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import fibres, inputs, ready

HERE = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m crossdate.unroll", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ready", help="fit_input_<from>-<to>.npz: in place of --sheets, --crossings and --z")
    ap.add_argument("--sheets", help="folder (or zip) with the wNNN tifxyz folders")
    ap.add_argument("--crossings", help="npz: zyx, number, sure, mark")
    ap.add_argument("--axis", required=True, help="umbilicus.json of the spiral dataset")
    ap.add_argument("--z", nargs=2, type=int, metavar=("BEGIN", "END"), help="heights, voxels of the 9.6 um level")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fibres", help="the automatic fibres, fibers.afv")
    ap.add_argument("--hidden", help="traced fibres kept back for judging: near-copies of them are left out")
    ap.add_argument("--villa", help="villa/spiral-fitting")
    ap.add_argument("--fast", action="store_true", help="the fast settings (settings_fast.json): the whole course in 10,000 steps, a finer grid")
    ap.add_argument("--steps", type=int, help="30000, or 10000 with --fast; the course is scaled with it")
    ap.add_argument("--prepare-only", action="store_true", help="make the inputs and stop")
    a, rest = ap.parse_known_args(argv)
    if not a.prepare_only and not a.villa:
        ap.error("--villa is needed to run the fit")
    if not a.ready and not (a.sheets and a.crossings and a.z):
        ap.error("give --ready, or --sheets, --crossings and --z")
    out = Path(a.out).resolve()
    counts = {}
    if a.ready:
        a.z, counts, said = ready.prepare(a.ready, a.axis, out)
        print(json.dumps(said))
    else:
        print(json.dumps(inputs.prepare(a.sheets, a.crossings, a.axis, a.z, out)))
    if a.fibres:
        print("fibres", fibres.make(a.fibres, a.z, out, a.hidden))
    else:
        (out / "fibres.npz").unlink(missing_ok=True)
    if a.prepare_only:
        return 0
    settings = json.loads((HERE / "settings.json").read_text())
    if a.fast:
        settings.update(json.loads((HERE / "settings_fast.json").read_text()))
    whole = settings["optimizer_num_training_steps"]
    steps = a.steps or whole
    if a.fast or a.ready:                    # the step from which the pieces are pulled to whole turns moves with the course
        settings["loss_start_patch_dt"] = round((settings["loss_start_patch_dt"] if a.fast else 25000) * steps / whole)
    settings.update(counts, z_begin=a.z[0], z_end=a.z[1], optimizer_num_training_steps=steps)
    env = dict(os.environ, CROSSDATE_WORK=str(out), CROSSDATE_VILLA=str(Path(a.villa).resolve()), CROSSDATE_AXIS=str(Path(a.axis).resolve()),
               FIT_SPIRAL_CONFIG_OVERRIDES=json.dumps(settings), FIT_SPIRAL_OUT_DIR=str(out / "fit"))
    env.setdefault("WANDB_MODE", "disabled")
    # villa runs from its own folder, so file arguments are made absolute
    takes_path = ("--inputs", "--object-store", "--cache")          # --cache need not exist yet
    rest = [str(Path(x).resolve()) if i and rest[i - 1] in takes_path or not x.startswith("-") and Path(x).exists() else x for i, x in enumerate(rest)]
    return subprocess.call([sys.executable, str(HERE / "fit.py"), *rest], env=env)


if __name__ == "__main__":
    sys.exit(main())
