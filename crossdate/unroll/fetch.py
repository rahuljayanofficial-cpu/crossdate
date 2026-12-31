"""What the unroll command reads of Scroll 1's open data, for one range of heights: fetched from the open bucket, with villa's input file and store made from it.

    python -m crossdate.unroll.fetch --z 15360 16360 --out scroll1/

Run it in villa's environment (docs/UNROLL.md): the store is made with villa's own vc_object_store. Writes into OUT:

    umbilicus.json, winding_inference/, fiber_directions.npz, lasagna/ (normals, only the blocks at these heights), outer_shell/
    fibers.afv (11.1 GB) and eval_fibers/     for --fibres and --hidden; left out with --no-fibres
    spiral-inputs.json                        villa's input file for these
    p4.vcobj                                  villa's store with the outer shell in it; no hand-checked piece goes in

A file that is there already isn't fetched again, so a broken fetch goes on where it stopped, and other heights add only their blocks.
"""
import argparse
import json
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SPIRAL = "PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150/"
LASAGNA = "PHercParis4/representations/predictions/lasagna/20260411134726-lasagna-20260419180421-L2/"
NORMALS = "PHercParis4-20260411134726-las-sd2-5b17ff6c"
VOLUME = "20260411134726"
SHELL = "spiral-outer-shell"                    # the tag by which villa's fit finds the outer shell in the store
NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "PHercParis4/20260411134726-spiral-dataset-20261019084150")
BLOCK, ACROSS, MARGIN = 256, 32, 250          # a block of the normals: voxels of the 9.6 um level; blocks along y and x; voxels fetched above and below
PART = 64 << 20
TRIES = 6


def session():
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64))
    return s


def get(s, key, **headers):
    """the bytes of one object, or None where the bucket has none (an empty block)"""
    for i in range(TRIES):
        try:
            r = s.get(BUCKET + key, headers=headers, timeout=180)
            if r.status_code in (403, 404):
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            error = e
            time.sleep(2 * i + 1)
    raise SystemExit(f"could not fetch {BUCKET + key}: {error}")


def names(s, prefix):
    """every key below a prefix"""
    out, more = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, **({"continuation-token": more} if more else {})}
        r = s.get(BUCKET, params=q, timeout=60)
        r.raise_for_status()
        out += re.findall(r"<Key>([^<]*)</Key>", r.text)
        found = re.search(r"<NextContinuationToken>([^<]*)<", r.text)
        if not found:
            return out
        more = found.group(1).replace("&amp;", "&")


def small(s, jobs, may_miss=False):
    """[(key, path)] side by side; returns the bytes fetched"""
    def one(job):
        key, path = job
        if path.exists():
            return 0
        d = get(s, key)
        if d is None:
            if may_miss:
                return 0
            raise SystemExit(f"not in the bucket: {BUCKET + key}")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(d)
        part.replace(path)
        return len(d)
    with ThreadPoolExecutor(48) as ex:
        return sum(ex.map(one, jobs))


def large(s, key, path):
    """one large file, in parts side by side; returns the bytes fetched"""
    if path.exists():
        return 0
    r = s.head(BUCKET + key, timeout=60)
    r.raise_for_status()
    size, part = int(r.headers["Content-Length"]), path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        f.truncate(size)

    def one(a):
        b = min(size, a + PART)
        d = get(s, key, Range=f"bytes={a}-{b - 1}")
        if d is None or len(d) != b - a:
            raise SystemExit(f"{BUCKET + key}: a part came incomplete; run the command again")
        with open(part, "r+b") as f:
            f.seek(a)
            f.write(d)
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(one, range(0, size, PART)))
    part.replace(path)
    return size


def blocks(z):
    """keys of the normals' blocks for heights z, below LASAGNA"""
    layers = range(max(z[0] - MARGIN, 0) // BLOCK, (z[1] + MARGIN) // BLOCK + 1)
    return [f"{NORMALS}_{c}.ome.zarr/4/{k}/{y}/{x}" for k in layers for c in ("nx", "ny") for y in range(ACROSS) for x in range(ACROSS)]


def about_normals():
    """keys of the files that describe the normals, below LASAGNA"""
    out = [NORMALS + ".lasagna.json", "inference.json"]
    for c, level in (("nx", 4), ("ny", 4), ("grad_mag", 4), ("cos", 3)):
        out += [f"{NORMALS}_{c}.ome.zarr/{f}" for f in (".zgroup", ".zattrs", f"{level}/.zarray", f"{level}/.zattrs")]
    return out


def manifest():
    """villa's input file, paths beside it"""
    return {"schema_version": 1, "volume_uuid": VOLUME,
            "scroll": {"name": "PHercParis4", "voxel_size_um": 9.6, "base_shape_zyx": [18946, 8174, 8174], "spiral_outward_sense": "CW"},
            "umbilicus": {"path": "umbilicus.json"}, "lasagna": {"manifest": f"lasagna/{NORMALS}.lasagna.json"},
            "winding_inference": "winding_inference", "fiber_directions": "fiber_directions.npz"}


def make_store(out, author):
    """p4.vcobj with the outer shell, which villa's fit looks for by its tag"""
    from vc_object_store import ObjectStore
    path = out / "p4.vcobj"
    part = out / "p4.part.vcobj"
    for f in out.glob("p4.part.vcobj*"):
        f.unlink()
    about = out / "outer_shell" / "meta.json"          # the store takes the tag from the surface's own file
    about.write_text(json.dumps({**json.loads(about.read_text(encoding="utf-8")), "tags": [SHELL]}, indent=1), encoding="utf-8")
    with ObjectStore.create(str(part), author=author) as store:
        said = store.ingest_geometry_source("surface", str(out / "outer_shell"), coordinate_context={"volume_uuid": VOLUME, "scale_factor": 1},
                                            uuid_namespace=str(NAMESPACE))
        tagged = len(store.objects_by_tag(SHELL))
    if said["problems"] or tagged != 1:
        raise SystemExit(f"the store could not be made: {said['problems'] or 'the outer shell has no tag in it'}")
    for f in sorted(out.glob("p4.part.vcobj*")):
        f.replace(out / f.name.replace("p4.part", "p4"))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m crossdate.unroll.fetch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--z", nargs=2, type=int, required=True, metavar=("BEGIN", "END"), help="heights, voxels of the 9.6 um level; those of the ready file")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--author", default="you", help="the name in villa's store; give the same to --object-store-author")
    ap.add_argument("--no-fibres", action="store_true", help="without fibers.afv and eval_fibers/")
    a = ap.parse_args(argv)
    if a.z[0] >= a.z[1]:
        ap.error("--z: BEGIN has to be below END")
    try:
        import vc_object_store          # noqa: F401  (before 14 GB are fetched for nothing)
    except ImportError:
        ap.error(f"{sys.executable} has no vc_object_store: run this with the Python of villa's environment (docs/UNROLL.md)")
    out, s = a.out.resolve(), session()
    out.mkdir(parents=True, exist_ok=True)
    say = lambda what, n: print(f"{what}: {n / 1e6:,.1f} MB fetched", flush=True)
    jobs = [(SPIRAL + "umbilicus.json", out / "umbilicus.json")] + [(SPIRAL + "outer_shell/" + f, out / "outer_shell" / f) for f in ("meta.json", "x.tif", "y.tif", "z.tif")]
    jobs += [(k, out / k[len(SPIRAL):]) for k in names(s, SPIRAL + "winding_inference/") if not k.endswith("/")]
    say("axis, outer shell, winding rays", small(s, jobs + [(LASAGNA + k, out / "lasagna" / k) for k in about_normals()]))
    say(f"normals at {a.z[0]}-{a.z[1]}", small(s, [(LASAGNA + k, out / "lasagna" / k) for k in blocks(a.z)], may_miss=True))
    say("fibre directions", large(s, SPIRAL + "fiber_directions.npz", out / "fiber_directions.npz"))
    if not a.no_fibres:
        say("traced fibres", small(s, [(k, out / k[len(SPIRAL):]) for k in names(s, SPIRAL + "eval_fibers/") if k.endswith(".json")]))
        say("automatic fibres", large(s, SPIRAL + "fibers.afv", out / "fibers.afv"))
    (out / "spiral-inputs.json").write_text(json.dumps(manifest(), indent=1), encoding="utf-8")
    if not (out / "p4.vcobj").exists():
        make_store(out, a.author)
    print(f"ready: {out / 'spiral-inputs.json'} and {out / 'p4.vcobj'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
