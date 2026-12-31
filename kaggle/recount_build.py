"""One script for Kaggle (two T4, internet on) that counts a range of heights again with `crossdate.recount`.

    python kaggle/recount_build.py run.py --heights 7377 12500 --hours 8.8                   # reads until the time is up
    python kaggle/recount_build.py run.py --heights 7377 12500 --hours 8.8                   # attach the first run's output: goes on there
    python kaggle/recount_build.py count.py --count --heights 7377 12500                     # no card; attach the output of all runs

The script carries the package with it. Among its inputs it looks for earlier runs of the same plan and goes on where the farthest one
stopped. Results: `readings/` (state, log and one file per layer; ray files in `readings/rays/`) or, with --count, `rays/`."""
import argparse
import base64
import io
import zipfile
from pathlib import Path

BODY = '''"""{title}"""
import base64, io, os, pathlib, subprocess, sys, zipfile
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numcodecs", "timm", "einops"], check=False)
CODE = pathlib.Path("/tmp/crossdate_code")
zipfile.ZipFile(io.BytesIO(base64.b64decode("{package}"))).extractall(CODE)
sys.path.insert(0, str(CODE))
os.environ["PYTHONPATH"] = str(CODE)
from crossdate.recount.__main__ import main
inputs, work = pathlib.Path("/kaggle/input"), pathlib.Path("/kaggle/working")
earlier = sorted({{str(p.parent) for p in inputs.rglob("carry.npz")}}) if inputs.exists() else []
print("earlier runs among the inputs:", earlier, flush=True)
if __name__ == "__main__":
{steps}'''


def package(root: Path, extra: dict) -> str:
    """The parts of the package that counting needs, as text."""
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted([root / "crossdate/__init__.py", root / "crossdate/surface.py", *(root / "crossdate/recount").glob("*.py")]):
            z.write(p, p.relative_to(root).as_posix())
        for name, path in extra.items():
            z.write(path, name)
    return base64.b64encode(b.getvalue()).decode()


def main():
    p = argparse.ArgumentParser(description="Build the Kaggle script.")
    p.add_argument("out")
    p.add_argument("--heights", type=float, nargs=2, required=True)
    p.add_argument("--hours", type=float, default=8.8, help="the reading stops in time")
    p.add_argument("--stride", type=int, default=160)
    p.add_argument("--cover", type=float, default=0.985)
    p.add_argument("--layers", type=int, help="stop after so many layers (for a trial)")
    p.add_argument("--new", help="compact unrolling (.npz) for new rays; travels inside the script")
    p.add_argument("--new-turns", type=int, nargs="*", default=[66, 80, 94, 108, 122])
    p.add_argument("--keep-cubes", action="store_true", help="keep v3's own answers too")
    p.add_argument("--count", action="store_true", help="count what the inputs hold instead of reading")
    p.add_argument("--count-every", type=float, default=0.5, help="hours between two counts while the reading goes on")
    a = p.parse_args()
    heights = [f"{h:g}" for h in a.heights]
    read = ["read", "--heights", *heights, "--hours", a.hours, "--stride", a.stride, "--cover", a.cover]
    read += ["--count-every", a.count_every] + (["--layers", a.layers] if a.layers else [])
    read += ["--keep-cubes"] if a.keep_cubes else []
    read += ["--new", "/tmp/crossdate_code/turns.npz", "--new-turns", *a.new_turns] if a.new else []
    count = ["count", "--out", "/kaggle/working/rays", "--compare", "--jobs", 4]
    steps = []
    if not a.count:
        steps.append(f'    main({[str(x) for x in read]} + ["--out", str(work / "readings")] + (["--go-on", *earlier] if earlier else []))')
    if a.count:
        steps.append(f'    main({[str(x) for x in count]} + earlier)')
    text = BODY.format(title=f"Winding rays of the heights {heights[0]} to {heights[1]} counted again (crossdate.recount)",
                       package=package(Path(__file__).resolve().parents[1], {"turns.npz": a.new} if a.new else {}), steps="\n".join(steps) + "\n")
    Path(a.out).write_text(text, encoding="utf-8")
    print(f"{a.out}: {len(text) // 1024} KB")


if __name__ == "__main__":
    main()
