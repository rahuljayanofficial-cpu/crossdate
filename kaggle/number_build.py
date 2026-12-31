"""One script for Kaggle (no card, internet on) that gives every crossing the number of its turn with `crossdate.number`.

    python kaggle/number_build.py run.py                                     # all heights; attach the output of the runs of recount_build.py
    python kaggle/number_build.py run.py                                     # attach the first run's output too: goes on there
    python kaggle/number_build.py first.py --until v3                        # only up to this step of `solve`; `--until rays`: only the count on m7
    python kaggle/number_build.py test.py -- --hold-back                     # what follows -- goes to `crossdate.number solve`, a file of --choice, too
    python kaggle/number_build.py test.py --circle -- --choice choice.json   # and then `crossdate.number circle`: what speaks for each turn in question

The script carries the package with it. The published fit and the axis come from the open bucket. Among its inputs the script looks for what v3 has said
(`cubes_*.zarr.zip`, `counted_*.npz`), for the count on m7 (`rays_m7.npz`), for the points on the checked pieces (`quarter.npz`), and for the folders of
earlier runs: every step that one of them has made with the same settings is taken over from there. Rays and points that aren't there it makes itself.
Results: `number/`, and next to it what was made on the way.

When its time is up (`--hours`), and also when a step fails, the script says so and ends well, so that its output can be attached to the next run.
"""
import argparse
import base64
import io
import multiprocessing
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

P4 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/"
FIT = P4 + "segments/20260926044226-spiral-output-generation-19/mesh/spiral-fit/checkpoint_autosave.ckpt"
AXIS = P4 + "representations/spiral/20260411134726-spiral-dataset-20261019084150/umbilicus.json"
CODE = "/tmp/crossdate_code"                                   # where the script unpacks the package
SCRIPT = '''"""Every crossing of the winding rays between the heights {title} gets the number of its turn (crossdate.number)"""
import base64, io, os, pathlib, subprocess, sys, zipfile
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numcodecs"], check=False)
CODE = pathlib.Path("{code}")
zipfile.ZipFile(io.BytesIO(base64.b64decode("{package}"))).extractall(CODE)
sys.path.insert(0, str(CODE))
os.environ["PYTHONPATH"] = str(CODE)
if __name__ == "__main__":
    from number_build import in_time
    in_time({hours}, {heights}, {more}, {until}, {circle})
'''


def in_time(hours, *what) -> bool:
    """`run` in a process of its own that has so many hours. -> was it finished, and is the solution proven?"""
    p = multiprocessing.Process(target=_run, args=what)
    p.start()
    p.join(3600 * hours)
    late = p.is_alive()
    p.terminate()
    p.join()
    print("the time is up: the next run goes on from what is there" if late else "finished" if p.exitcode == 0 else "NOT FINISHED, OR NOT PROVEN: see above", flush=True)
    return not late and p.exitcode == 0


def _run(*what):
    sys.exit(run(*what))


def run(heights, more=(), until=None, circle=False, inputs="/kaggle/input", out="/kaggle/working", data="/tmp/data") -> int:
    """What the script does there. heights: from and to, as text; more: options for `crossdate.number solve`; until: the last thing to make;
    circle: `crossdate.number circle` after it, too"""
    from crossdate.judge import sample_pieces
    from crossdate.number.__main__ import main as number
    from crossdate.recount.__main__ import main as recount
    inputs, out, data = Path(inputs), Path(out), Path(data)
    data.mkdir(parents=True, exist_ok=True)
    fit, axis = (data / address.rsplit("/", 1)[-1] for address in (FIT, AXIS))
    for path, address in ((fit, FIT), (axis, AXIS)):
        if not path.exists():
            urllib.request.urlretrieve(address, path)
    found = {name: sorted(inputs.rglob(name)) for name in ("made.json", "rays_m7.npz", "quarter.npz", "cubes_*.zarr.zip", "counted_*.npz")}
    print({name: [str(p.parent) for p in files[:1]] + [len(files)] for name, files in found.items()}, flush=True)
    rays, points = ((found[name] or [out / name])[0] for name in ("rays_m7.npz", "quarter.npz"))
    if not rays.exists():
        for p in list(inputs.rglob("rays_m7.state.npz"))[:1]:
            shutil.copy(p, rays.with_suffix(".state.npz"))
        recount(["m7", "--heights", *heights, "--out", str(rays)])
    if not points.exists():
        sample_pieces.build(str(out / "pieces.npz"), points=str(out / "points.npz"), for_number=str(points))
    if until == "rays":
        return 0
    v3 = sorted({str(p.parent) for name in ("cubes_*.zarr.zip", "counted_*.npz") for p in found[name]})
    earlier = [str(p.parent) for p in found["made.json"]]
    code = number(["solve", str(fit), str(axis), str(rays), "--out", str(out / "number"), "--pieces", str(points), *(["--v3", *v3] if v3 else []),
                   *(["--share", *earlier] if earlier else []), "--heights", *heights, *(["--until", until] if until else []), *more])
    return number(["circle", str(out / "number")]) if circle and code == 0 else code


def package(root: Path, more: dict) -> str:
    """The package, this file and more files (name there -> path here), as text"""
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(p for p in (root / "crossdate").rglob("*") if p.suffix in (".py", ".gz")):
            z.write(p, p.relative_to(root).as_posix())
        for name, path in {"number_build.py": __file__, **more}.items():
            z.write(path, name)
    return base64.b64encode(b.getvalue()).decode()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cut = argv.index("--") if "--" in argv else len(argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--heights", nargs=2, metavar=("FROM", "TO"), default=["7377", "17611"])
    p.add_argument("--until", metavar="STEP", help="the last thing to make: rays, or a step of `crossdate.number solve`")
    p.add_argument("--circle", action="store_true", help="ask v3 and m7 about the turns in question, too. For a run with --choice")
    p.add_argument("--hours", type=float, default=11.5, help="stop then, before Kaggle ends the run after 12 hours")
    a, more, files = p.parse_args(argv[:cut]), argv[cut + 1:], {}
    if "--choice" in more:
        k = more.index("--choice") + 1
        files["choice.json"], more[k] = more[k], f"{CODE}/choice.json"
    text = SCRIPT.format(title=" to ".join(a.heights), heights=a.heights, more=more, until=repr(a.until), circle=a.circle, hours=a.hours, code=CODE,
                         package=package(Path(__file__).resolve().parents[1], files))
    Path(a.out).write_text(text, encoding="utf-8")
    print(f"{a.out}: {len(text) // 1024} KB")


if __name__ == "__main__":
    main()
