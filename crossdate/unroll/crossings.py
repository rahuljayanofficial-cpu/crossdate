"""The crossings file of `python -m crossdate.unroll`, made from the count's own output.

    python -m crossdate.unroll.crossings --tables table_*.npz --rays rays_m7_*.npz --sure loose_*.npz --mark clean_*.npz [--inner numbers_A.npz]
        --axis umbilicus.json --out crossings.npz

--tables  the rows of the count: ray, level, z, turn (angle of the fit, 0 to 1), official (published ray)
--rays    the counts on m7, all of them: where each ray runs and where its crossings lie
--sure    crossings of certainty 80 or more with their number (ray, level, number), turns 58 up
--mark    the same for the stricter mark
--inner   the inner solve (num, num_d, cert, winding, turn, p): turns 15-47 at all heights and 48-57 from z 14,100, where both counts agree and
          the certainty is 80 or more. Its certainty is not calibrated at these turns, and no inner crossing carries the mark.

Out: zyx [n, 3] (voxels of the 9.6 um level), number [n] (rises by one where the angle about the axis passes 0), sure [n], mark [n].
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

NONE = -9999
OUTER, TOP = 58, 146
INNER, INNER_ALL, INNER_HIGH, HIGH_Z = 15, 47, 57, 14100


def files(patterns):
    out = sorted({f for p in patterns for f in (glob.glob(p) or [p])})
    missing = [f for f in out if not Path(f).is_file()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    return out


def numbered(paths):
    """crossings of several parts -> key (ray * 1024 + level) in rising order, number. The parts overlap and have to agree there."""
    keys, numbers = [], []
    for f in paths:
        with np.load(f) as g:
            keys.append(g["ray"].astype(np.int64) * 1024 + g["level"])
            numbers.append(g["number"].astype(np.int16))
    keys, numbers = np.concatenate(keys), np.concatenate(numbers)
    order = np.argsort(keys, kind="stable")
    keys, numbers = keys[order], numbers[order]
    same = keys[1:] == keys[:-1]
    if (numbers[1:][same] != numbers[:-1][same]).any():
        raise SystemExit("two parts give one crossing two numbers")
    first = np.r_[True, ~same]
    return keys[first], numbers[first]


def look_up(keys, wanted):
    """place of each of `wanted` in the sorted `keys`, and whether it is there"""
    at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    return at, keys[at] == wanted


def places(t, paths):
    """place in the scan (z, y, x) of every row"""
    p = np.full((len(t["ray"]), 3), np.nan, np.float32)
    for f in paths:
        with np.load(f) as z:
            official = z["official_ray"]
            m = np.flatnonzero(np.isin(t["official"], official) & np.isnan(p[:, 0]))
            if not len(m):
                continue
            r = {k: z[k] for k in ("crossing_offsets", "crossing_t", "crossing_level", "ray_origin_zyx", "ray_step_zyx")}
        # the table's ray numbers are those of this file plus one constant, read off the published rays that occur once
        top = int(max(official.max(), t["official"].max())) + 1
        count = np.bincount(official, minlength=top)
        alone = np.full(top, -1, np.int64)
        once = count[official] == 1
        alone[official[once]] = np.flatnonzero(once)
        x = alone[t["official"][m]]
        values, how_often = np.unique((t["ray"][m] - x)[x >= 0], return_counts=True)
        g = t["ray"][m] - int(values[how_often.argmax()])
        ok = (g >= 0) & (g < len(official))
        m, g = m[ok], g[ok]
        ok = official[g] == t["official"][m]
        m, g = m[ok], g[ok]
        off = r["crossing_offsets"]
        c = off[g] + t["level"][m] - r["crossing_level"][off[g]]
        assert (c < off[g + 1]).all()
        p[m] = r["ray_origin_zyx"][g] + r["crossing_t"][c, None] * r["ray_step_zyx"][g]
    return p


def along_the_scan(points, turn, axis_file):
    """how many whole turns to add so that a number rises where the angle about the scan's axis passes 0, not the fit's"""
    u = np.array(sorted((c["z"], c["y"], c["x"]) for c in json.loads(Path(axis_file).read_text())["control_points"]), float)
    y = points[:, 1] - np.interp(points[:, 0], u[:, 0], u[:, 1])
    x = points[:, 2] - np.interp(points[:, 0], u[:, 0], u[:, 2])
    angle = np.mod(np.arctan2(y, x) / (2 * np.pi), 1.0)
    return np.rint(turn - angle).astype(np.int16)


def in_table(path, parts, done):
    """the crossings of one table that have a number in --sure or --mark, and that no earlier table had"""
    with np.load(path) as g:
        key = g["ray"].astype(np.int64) * 1024 + g["level"]
        order = np.argsort(key, kind="stable")
        key = key[order]
        n = np.full(len(key), NONE, np.int16)
        flags = [np.zeros(len(key), bool) for _ in parts]
        for flag, paths in zip(flags, parts):
            for f in paths:
                k, number = numbered([f])
                at, hit = look_up(key, k)
                at, number = at[hit], number[hit]
                if ((n[at] != NONE) & (n[at] != number)).any():
                    raise SystemExit("two parts give one crossing two numbers")
                n[at], flag[at] = number, True
        q = np.flatnonzero((n >= OUTER) & (n <= TOP))
        for earlier in done:
            q = q[~look_up(earlier, key[q])[1]]
        t = {"z": g["z"][order[q]], "turn": g["turn"][order[q]], "official": g["official"][order[q]].astype(np.int64)}
    t["ray"], t["level"] = key[q] // 1024, key[q] % 1024
    return t, key[q], n[q], [f[q] for f in flags]


def outer(a):
    parts, rays, done, out, lost_in_all = [files(a.sure), files(a.mark)], files(a.rays), [], [], 0
    for f in files(a.tables):          # one table at a time: the laptop's memory is enough for that
        t, keys, n, (sure, mark) = in_table(f, parts, done)
        if not len(keys):
            continue
        done.append(keys)
        p = places(t, rays)
        ok = np.isfinite(p[:, 0])
        lost_in_all += int((~ok).sum())
        p, z = p[ok], t["z"][ok]
        apart = np.abs(p[:, 0] - z)
        print(f"  height in the scan against the count's: half within {np.median(apart):.0f} voxels, 99.9% within {np.quantile(apart, .999):.0f}", flush=True)
        p = (np.rint(p * 2) / 2).astype(np.float32)          # half voxels: the file is a third the size
        out.append((p, n[ok] + along_the_scan(p, t["turn"][ok], a.axis), sure[ok], mark[ok]))
        print(Path(f).name, "outer crossings", len(keys), "without a place", int((~ok).sum()), flush=True)
    for f in parts[0] + parts[1]:
        key, number = numbered([f])
        key = key[(number >= OUTER) & (number <= TOP)]
        for earlier in done:
            key = key[~look_up(earlier, key)[1]]
        if len(key):
            raise SystemExit(f"{len(key)} crossings of {f} are in none of the tables")
    if lost_in_all >= .02 * sum(map(len, done)):
        raise SystemExit("too many crossings have no place: are all --rays given?")
    return out


def inner(a):
    with np.load(a.inner) as g:
        num = g["num"]
        keep = (num != NONE) & (num == g["num_d"]) & (g["cert"] >= 80) & (g["cert"] != 255) & (num >= INNER) & (num <= INNER_HIGH)
        points = g["p"][keep].astype(np.float32)
        turn = g["turn"][keep]
    num = num[keep].astype(np.int16)
    keep = (num <= INNER_ALL) | (points[:, 0] >= HIGH_Z)
    points, num, turn = points[keep], num[keep], turn[keep]
    print("inner crossings", len(num), flush=True)
    return [(points, num + along_the_scan(points, turn, a.axis), np.ones(len(num), bool), np.zeros(len(num), bool))]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m crossdate.unroll.crossings", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("tables", "rays", "sure", "mark"):
        ap.add_argument("--" + name, required=True, nargs="+")
    ap.add_argument("--inner")
    ap.add_argument("--axis", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    parts = outer(a) + (inner(a) if a.inner else [])
    for i, (p, number, sure, mark) in enumerate(parts):
        p = (np.rint(p * 2) / 2).astype(np.float32)
        order = np.lexsort((p[:, 1], p[:, 0] // 24, number))
        parts[i] = (p[order], number[order].astype(np.int16), sure[order], mark[order])
    zyx, number, sure, mark = (np.concatenate([q[i] for q in parts]) for i in range(4))
    np.savez_compressed(a.out, zyx=zyx, number=number, sure=sure, mark=mark)
    print(f"{a.out}: {len(number)} crossings, sure {int(sure.sum())}, marked {int(mark.sum())}, turns {int(number.min())} to {int(number.max())}, "
          f"z {zyx[:, 0].min():.0f} to {zyx[:, 0].max():.0f}, {Path(a.out).stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
