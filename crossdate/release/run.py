"""The steps that made the released count, each as the program that ran, with its folders as arguments.
    python -m crossdate.release.run STEP --in DIR --out DIR [--tmp DIR]        (no step: the list)

--in is one folder that holds, anywhere below it, the files the step reads (the outputs of the steps before it). Other settings are read from the
environment as the programs read them (THREADS, POOL, MODES, REGION for the vote's stretch of heights, G19, AXIS, RAYS for the tables)."""
import argparse, os, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).parent
# step: (program, folder of its files, what it reads, what it writes, where it ran)
STEPS = {
    "tables": ("tables.py", "inputs", "rays_m7*.npz, the published fit, umbilicus.json", "table_<from>_<to>.npz", "4 processors"),
    "ties": ("ties.py", "inputs", "table_*.npz; m7 from the open bucket", "ties_<from>_<to>.npz", "4 processors"),
    "places": ("places.py", "inputs", "the checked pieces and the scan (open bucket)", "pieces_all.npz", "4 processors"),
    "heights_fit": ("heights_fit.py", "inputs", "pieces_all.npz, places_all.npz, the published fit", "fitz_pieces.npz", "4 processors"),
    "points": ("points.py", "inputs", "pieces_all.npz, quarter.npz, points_in_fit.npz, fitz_pieces.npz", "fitz_pieces.npz", "4 processors"),
    "prices": ("prices.py", "inputs", "rays_m7*.npz, table_*.npz, counted_*.npz (v3 along the rays)", "prices.npz", "4 processors"),
    "phi": ("phi.py", "inputs", "rays_m7*.npz, table_*.npz, cubes_*.zarr.zip (v3's blocks)", "phi.npz", "4 processors"),
    "count-m7": ("all_heights.py", "counts/m7", "table_*, ties_*, pieces_all, fitz_pieces", "n_held_0.3_x2.npz", "4 processors"),
    "count-heights": ("all_heights.py", "counts/heights", "as count-m7, and prices.npz, phi.npz", "n_held_lr.2_x2_s4_h_f.npz", "4 processors"),
    "turn-tests": ("all_heights.py", "counts/turns", "as count-heights", "switches_held.npz, forced_<mode>.npz, forced_info_held.json", "4 processors, up to 9 h"),
    "decide-turns": ("lower_after.py", "counts/decide", "as count-heights, and switches_held.npz of turn-tests", "n_decided_height.npz", "4 processors"),
    "count-main": ("second_run.py", "counts/main", "as count-heights, and n_decided_height.npz, switches_held.npz", "n_second.npz, marks_all.npz", "4 processors"),
    "inner-links": ("links.py", "inner", "rays_m7_inner.npz, steps_m7_inner.npz; G19, AXIS; m7 from the open bucket", "table_inner.npz, links_B_inner.npz", "4 processors"),
    "inner-slab": ("slab_links.py", "inner", "nothing: fit, axis, rays and m7 from the open bucket; SLAB, Z0, Z1", "table_<SLAB>.npz, links_B_<SLAB>.npz", "4 processors"),
    "inner-solve": ("solve.py", "inner", "table_<tag>, links_B_<tag>, pieces_all, fitz_pieces, umbilicus.json; COUNT=auto (no pieces), STRETCH='<from> <to>', PARTS", "numbers_A.npz, read_A.json; COUNT=auto: numbers_auto.npz", "4 processors, about 3 h for all heights; one stretch 2 to 4 minutes"),
    "vote": ("vote3_main.py", "vote", "rays_m7*.npz, table_*.npz, cubes_*.zarr.zip; REGION='<from> <to>'", "vote3.npz", "4 processors, Linux"),
}


def main(argv=None):
    q = argparse.ArgumentParser(prog="crossdate.release.run", description=__doc__.splitlines()[0])
    q.add_argument("step", nargs="?", choices=STEPS)
    q.add_argument("--in", dest="in_"); q.add_argument("--out"); q.add_argument("--tmp")
    a, rest = q.parse_known_args(argv)
    if not a.step:
        for name, (program, folder, reads, writes, machine) in STEPS.items():
            print(f"{name:14s} {folder}/{program}\n    reads  {reads}\n    writes {writes}   [{machine}]")
        return 0
    if not a.in_ or not a.out:
        q.error("--in and --out are needed")
    _, folder, *_ = STEPS[a.step]; program = STEPS[a.step][0]
    tmp = Path(a.tmp or tempfile.mkdtemp()).resolve(); code = tmp / "code"; code.mkdir(parents=True, exist_ok=True)
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if folder == "inner":
        shutil.copytree(HERE / folder, code, dirs_exist_ok=True)
    elif folder != "inputs":                        # the programs of the counts import each other and read their settings from their own folder
        for d in (HERE / "common", HERE / folder):
            shutil.copytree(d, code, dirs_exist_ok=True)
    else:
        shutil.copy(HERE / folder / program, code)
    work = tmp.as_posix() + "/"
    env = dict(os.environ, IN=Path(a.in_).resolve().as_posix(), OUT=out.as_posix() + "/", TMPD=work + "world/", W0=work + "w/", TIES_IN=Path(a.in_).resolve().as_posix(), TIES_OUT=out.as_posix() + "/")
    env["PYTHONPATH"] = os.pathsep.join([str(HERE.parents[1]), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    Path(env["TMPD"]).mkdir(exist_ok=True)
    if a.step == "inner-slab":                    # the rays of the slab first, then its table and links
        env.pop("TIES_IN"); env["TIES_CODE_DIR"] = code.as_posix()
        first = subprocess.run([sys.executable, "-u", "slab_rays.py"], cwd=code, env=env).returncode
        if first:
            return first
    return subprocess.run([sys.executable, "-u", program, *rest], cwd=code, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
