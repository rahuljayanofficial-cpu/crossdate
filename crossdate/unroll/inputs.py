"""What the fit is given, made from the released sheets and crossings. Only numpy, scipy and tifffile.

Coordinates are z, y, x in voxels of the 9.6 um level of the scan. A number is Crossdate's turn number at that place: along a ray it rises by one
from sheet to sheet, along a turn it rises by one where the angle about the axis passes 0.

crossings.npz: zyx [n, 3], number [n], sure [n] (certainty 80 or more), mark [n] (the stricter mark behind "sure" and "likely").
"""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

FIRST = 58                      # the outer turns, which the recipe was measured on
TILE_ROWS, EIGHTHS = 16, 8      # a piece: an eighth of a turn by this many grid rows (every second row of the released grid)
DR = 16.0                       # voxels between two turns of the fit's starting spiral


def axis(path, z0=4000, z1=17750, sigma=75.0):
    """the scroll's axis at every height, smoothed -> z, [[y, x]]"""
    p = np.array(sorted((q["z"], q["y"], q["x"]) for q in json.loads(Path(path).read_text())["control_points"]), float)
    z = np.arange(z0, z1, dtype=float)
    yx = np.stack([np.interp(z, p[:, 0], p[:, 1 + i]) for i in (0, 1)], 1)
    return z, ndimage.gaussian_filter1d(yx, sigma, axis=0, mode="nearest")


def polar(points, ax):
    """angle about the axis as a part of a turn, and distance from it"""
    y, x = (points[..., 1 + i] - np.interp(points[..., 0], ax[0], ax[1][:, i]) for i in (0, 1))
    return np.mod(np.arctan2(y, x) / (2 * np.pi), 1.0), np.hypot(y, x)


def folders(sheets):
    """the wNNN folders of a sheet folder or zip -> (winding, reader of one of its files)"""
    sheets = Path(sheets)
    if sheets.suffix == ".zip":
        z = zipfile.ZipFile(sheets)
        for name in sorted({n.split("/")[-2] for n in z.namelist() if n.endswith("/x.tif")}):
            prefix = next(n[:-5] for n in z.namelist() if n.endswith(name + "/x.tif"))
            yield int(name[1:]), lambda f, p=prefix: io.BytesIO(z.read(p + f))
    else:
        for d in sorted(sheets.glob("w[0-9]*")):
            yield int(d.name[1:]), lambda f, d=d: io.BytesIO((d / f).read_bytes())


def tiles(sheets, z, ax, first=FIRST, marks=True):
    """the sheets inside the heights z, cut into pieces -> [(turn, eighth, row block), grid [rows, columns, 3], -1 outside], and the mark's points"""
    import tifffile

    out, marked = [], []
    for n, read in folders(sheets):
        x, y, h = (tifffile.imread(read(k + ".tif")) for k in "xyz")
        g = np.stack([h, y, x], -1).astype(np.float32)
        ok = (x >= 0) & (h >= z[0]) & (h < z[1])
        if marks:
            marked.append((n, g[ok & np.isin(tifffile.imread(read("marked.tif")), (1, 2, 5))]))
        ok = ndimage.minimum_filter(ok, size=3, mode="constant", cval=False)[::2, ::2]
        g = g[::2, ::2]
        if n < first or not ok.any():
            continue
        turn = polar(g, ax)[0]
        for way in (0, 1):                                  # rows go up the scroll, columns go with the angle
            a, o = np.moveaxis(g[..., 0] if way == 0 else turn, way, 0), np.moveaxis(ok, way, 0)
            step = (a[1:] - a[:-1])[o[1:] & o[:-1]]
            step = step - np.rint(step) if way else step
            if len(step) and np.median(step) < 0:
                g, ok, turn = (np.flip(v, way) for v in (g, ok, turn))
        eighth = np.minimum((turn * EIGHTHS).astype(int), EIGHTHS - 1)
        for e in range(EIGHTHS):
            m = ok & (eighth == e)
            for b, r0 in enumerate(range(0, g.shape[0] - 1, TILE_ROWS)):
                q = m[r0:r0 + TILE_ROWS + 1]
                if (q[:-1, :-1] & q[1:, :-1] & q[:-1, 1:] & q[1:, 1:]).sum() < 20:
                    continue
                c = np.flatnonzero(q.any(0))
                cut = slice(c[0], c[-1] + 1)
                out.append(((n, e, b), np.where(q[:, cut, None], g[r0:r0 + TILE_ROWS + 1, cut], -1).astype(np.float32)))
    return out, marked


def constant(pieces, ax):
    """the one whole number between Crossdate's numbers and the fit's: the fit starts as a plain spiral, turn = radius / DR - angle"""
    off = []
    for (n, *_), g in pieces:
        p = g[g[..., 0] >= 0]
        angle, radius = polar(p, ax)
        level = np.mod(np.angle(np.exp(2j * np.pi * angle).mean()) / (2 * np.pi), 1.0)          # the piece's own angle: no jump at 0
        off.append(np.median(radius / DR - angle - np.rint(level - angle) - n))
    return int(np.rint(np.median(off)))


def thin(c, z, ax, most=260_000, seed=8):
    """sure and marked crossings of the outer turns, one a cell of sheet, the cells as small as `most` allows -> indices"""
    p, n = c["zyx"].astype(np.float64), c["number"].astype(np.int64)
    angle, radius = polar(p, ax)
    q = np.flatnonzero((c["sure"] | c["mark"]) & (p[:, 0] >= z[0] - 60) & (p[:, 0] < z[1] + 60) & (angle > .01) & (angle < .99) & (n >= FIRST))
    rng, size = np.random.default_rng(seed), 16
    while True:
        m = rng.permutation(len(q))
        cell = np.stack([n[q], (p[q, 0] // size).astype(int), (angle[q] * 2 * np.pi * radius[q] // size).astype(int)], 1)[m]
        first = np.unique(cell, axis=0, return_index=True)[1]
        if len(first) <= most:
            return q[np.sort(m[first])]
        size += 4


def single_points(c, marked, z, ax, far=15.0, cell=48, seed=5):
    """crossings away from the marked parts of the sheets: what the numbered pieces don't say -> indices"""
    p, n = c["zyx"].astype(np.float64), c["number"].astype(np.int64)
    angle, radius = polar(p, ax)
    ok = ((n >= 100) & (c["sure"] | c["mark"])) | ((n >= 80) & c["mark"])
    s = np.flatnonzero(ok & (p[:, 0] >= z[0]) & (p[:, 0] < z[1]) & (angle > .01) & (angle < .99))
    away = np.full(len(s), np.inf)
    for turn, points in marked:
        k = np.flatnonzero(n[s] == turn)
        if len(k) and len(points):
            away[k] = cKDTree(points).query(p[s[k]])[0]
    s = s[away > far]
    cells = np.stack([n[s], (p[s, 0] // cell).astype(int), (angle[s] * 2 * np.pi * radius[s] // cell).astype(int)], 1)
    m = np.random.default_rng(seed).permutation(len(s))
    return s[np.sort(m[np.unique(cells[m], axis=0, return_index=True)[1]])]


def pair_pool(p, n, z, ax, want=3_000_000, seed=12):
    """pairs a -> b of two different turns (villa's loss passes over pairs of the same turn): half straight across (3 to 7 turns apart, within
    50 voxels along the sheet), half slanted (1 to 7 turns and 1.5 mm to 3 cm along). No pair crosses angle 0. -> a, b, turns from a to b"""
    inside = np.flatnonzero((p[:, 0] >= z[0]) & (p[:, 0] < z[1]))
    p, n = p[inside], n[inside]
    a, radius = polar(p, ax)
    NA, NZ = 360, 128
    block = lambda h: ((h - z[0]) // 48).astype(np.int64)
    code = (n * NA + np.minimum((a * NA).astype(np.int64), NA - 1)) * NZ + block(p[:, 0])
    order = np.argsort(code, kind="stable")
    sorted_code = code[order]
    rng, half, out_a, out_b = np.random.default_rng(seed), want // 2, [], []
    for kind in (0, 1):
        got = 0
        for _ in range(400):
            i = rng.integers(0, len(n), min(500_000, 20 * want))
            if kind == 0:
                dz, ds, k = rng.uniform(-50, 50, len(i)), rng.uniform(-50, 50, len(i)), rng.integers(3, 8, len(i))
            else:
                far = np.exp(rng.uniform(np.log(156), np.log(3125), len(i)))
                dz = rng.uniform(-1, 1, len(i)) * np.minimum(far, z[1] - z[0])
                ds = np.sqrt(far ** 2 - dz ** 2) * rng.choice([-1, 1], len(i))
                k = rng.integers(1, 8, len(i))
            k = k * rng.choice([-1, 1], len(i))
            a2, h2 = a[i] + ds / (2 * np.pi * radius[i]), p[i, 0] + dz
            c = (a2 > 0) & (a2 < 1) & (h2 >= z[0]) & (h2 < z[1]) & (np.abs(a2 - a[i]) < .45)
            i, k, a2, h2 = i[c], k[c], a2[c], h2[c]
            c = ((n[i] + k) * NA + (a2 * NA).astype(np.int64)) * NZ + block(h2)
            lo, hi = np.searchsorted(sorted_code, c), np.searchsorted(sorted_code, c, side="right")
            hit = hi > lo
            b = order[lo[hit] + (rng.random(int(hit.sum())) * (hi - lo)[hit]).astype(np.int64)]
            out_a.append(i[hit])
            out_b.append(b)
            got += len(b)
            if got >= half:
                break
        over = max(got - half, 0)
        out_a[-1], out_b[-1] = out_a[-1][:len(out_a[-1]) - over], out_b[-1][:len(out_b[-1]) - over]
    a_, b_ = np.concatenate(out_a), np.concatenate(out_b)
    return inside[a_], inside[b_], (n[b_] - n[a_]).astype(np.float32)


def prepare(sheets, crossings, axis_file, z, out, pairs=3_000_000):
    """writes OUT/inputs.npz; -> what it holds"""
    ax = axis(axis_file)
    with np.load(crossings) as f:
        c = {k: f[k] for k in ("zyx", "number", "sure", "mark")}
    pieces, marked = tiles(sheets, z, ax)
    if not pieces:
        raise SystemExit("no sheet of turn 58 or further out between these heights")
    points = single_points(c, marked, z, ax)
    cross = thin(c, z, ax)
    pz, pn = c["zyx"][cross].astype(np.float32), c["number"][cross].astype(np.int64)
    a, b, d = pair_pool(pz.astype(np.float64), pn, z, ax, want=pairs)
    k = constant(pieces, ax)
    rows, cols = (max(g.shape[i] for _, g in pieces) for i in (0, 1))
    grid = np.full((len(pieces), rows, cols, 3), -1, np.float32)
    for i, (_, g) in enumerate(pieces):
        grid[i, :g.shape[0], :g.shape[1]] = g
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out) / "inputs.npz", tile=np.array([t for t, _ in pieces]), grid=grid, point_zyx=c["zyx"][points].astype(np.float32),
             point_number=c["number"][points].astype(np.int32), pair_zyx=pz, pair_a=a, pair_b=b, pair_turns=d, constant=k, z=np.array(z, float))
    return dict(pieces=len(pieces), points=len(points), crossings_in_pairs=len(cross), pairs=len(a), constant=k)
