"""Check one tifxyz folder against the rules that VC3D and villa's spiral fit read it by, and mend what can be mended.

usage: python -m crossdate.release.check_tifxyz FOLDER [FOLDER ...] [--write] [--scale]      (without --write it only reports)

Files among the arguments, such as the windings.csv that `sheets_inner/w*` also names, are passed over.

--scale also replaces a scale that is more than 10% off the measured median spacing of the points (vc_render_tifxyz's own rule: it
warns and squeezes such a surface, and --strict-scale refuses it).

Mended: no-data points that are not exactly -1 in all three images (NaN, infinite, zero or below, -1 in only some), images that are
not float32, a missing or non-canonical uuid, a bbox or area that does not belong to the points, a missing format or type.
Not mended (only reported): a missing or wrong scale, images of different sizes, a surface without one whole cell.
"""
import json, sys, uuid
from pathlib import Path
import numpy as np, tifffile


def _read(folder):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return meta, [tifffile.imread(folder / f"{a}.tif") for a in "xyz"]


def _measured(stack):
    """[x, y] = [columns, rows] grid points per voxel from the median distance of neighbouring points; `stack` is [3, rows, columns]."""
    q = np.where(stack != -1, stack.astype(np.float64), np.nan)
    return [1 / float(np.nanmedian(np.linalg.norm(np.diff(q, axis=a), axis=0))) for a in (2, 1)]


def _mend(meta, images, rescale=False):
    """The mended meta and images, what was wrong, and what stays wrong."""
    found, left = [], []
    if len({i.shape for i in images}) != 1 or images[0].ndim != 2:
        return meta, images, found, ["x, y and z are not 2D images of one size"]
    scale = meta.get("scale")
    if not (isinstance(scale, list) and len(scale) == 2 and all(type(v) in (int, float) and 0 < v < float("inf") for v in scale)):
        left.append("scale is not two finite positive numbers")
    if any(i.dtype != np.float32 for i in images):
        found.append("images not float32")
    stack = np.stack(images).astype(np.float32)
    ok = (np.isfinite(stack) & (stack > 0)).all(0)          # the C++ loader drops only exact -1 triples, villa's Patch any that is not all -1
    out = np.where(ok, stack, np.float32(-1))
    if not np.array_equal(out, stack, equal_nan=True):
        found.append("no-data points not exactly -1 in x, y and z")
    meta = dict(meta)
    cells = int((ok[1:, 1:] & ok[1:, :-1] & ok[:-1, 1:] & ok[:-1, :-1]).sum())
    if not cells:
        return meta, list(out), found, left + ["no cell with four points"]
    try:
        good = str(uuid.UUID(meta["uuid"])) == meta["uuid"]
    except Exception:
        good = False
    if not good:
        found.append("uuid missing or not canonical"); meta["uuid"] = str(uuid.uuid4())
    if rescale and not left:
        new = _measured(out)
        if max(abs(a / b - 1) for a, b in zip(meta["scale"], new)) > 0.1:
            found.append("scale more than 10% off the spacing of the points"); meta["scale"] = scale = new
    box = [[float(i[ok].min()) for i in out], [float(i[ok].max()) for i in out]]
    have = meta.get("bbox")
    if not (have is not None and np.shape(have) == (2, 3) and np.allclose(have, box, atol=0.01)):
        found.append("bbox not that of the points"); meta["bbox"] = box
    if not left and "area_vx2" in meta:
        area = cells / (scale[0] * scale[1])
        if not np.isclose(meta["area_vx2"], area, rtol=1e-3):
            found.append("area_vx2 not that of the cells"); meta["area_vx2"] = area
            if "voxel_size_um" in meta:
                meta["area_cm2"] = area * meta["voxel_size_um"] ** 2 / 1e8
    for key, value in (("format", "tifxyz"), ("type", "seg")):
        if meta.get(key) != value:
            found.append(f"{key} not {value}"); meta[key] = value
    return meta, list(out), found, left


def problems(folder):
    meta, images = _read(Path(folder))
    _, _, found, left = _mend(meta, images)
    return found + left


def fix(folder, write=False, rescale=False):
    folder = Path(folder)
    meta, images = _read(folder)
    new, out, found, left = _mend(meta, images, rescale)
    if write and found and not any("size" in v for v in left):
        for axis, image in zip("xyz", out):
            tifffile.imwrite(folder / f"{axis}.tif", image, photometric="minisblack")
        (folder / "meta.json").write_text(json.dumps(new, indent=4), encoding="utf-8")
    return found, left


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(len(sys.argv) < 2)
    bad = 0
    for f in (a for a in sys.argv[1:] if a not in ("--write", "--scale")):
        if Path(f).is_file():
            continue
        if not (Path(f) / "meta.json").is_file():
            sys.exit(f"no tifxyz folder (meta.json is missing): {f}")
        found, left = fix(f, "--write" in sys.argv, "--scale" in sys.argv)
        bad += bool(left or (found and "--write" not in sys.argv))
        print(f, "ok" if not (found or left) else f"{'mended' if '--write' in sys.argv else 'wrong'}: {found}" + (f"  not mendable: {left}" if left else ""))
    sys.exit(bool(bad))
