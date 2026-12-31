"""The inner sheets, turns 15 to 57, laid through the automatic count: the ones in the ready fit inputs, and those of the control.

    python -m crossdate.release.inner_sheets alone --count numbers_auto.npz --axis umbilicus.json --z 13400 14400 --out laid.npz
    python -m crossdate.release.inner_sheets agree --count numbers_auto.npz --released numbers_A.npz --sheets sheets_inner.zip \
        --axis umbilicus.json --z 13400 14400 --out inner.npz

numbers_auto.npz is what `COUNT=auto STRETCH="13340 14460" python -m crossdate.release.run inner-solve` writes: no hand-checked piece in it, and one
published number, on one patch at turn 16, that says from where to count.

alone   lays every turn from that count and nothing else: a grid of angle about the scroll's axis and height, 43 voxels wide, every point on a curved
        surface through the sure crossings of its number. These are the control's sheets.
agree   keeps the pieces of the released inner sheets on which both counts number alike, and sets each of their points anew on a curved surface through
        the crossings on which both agree. These are the inner sheets of the ready inputs.

OUT holds `tile` [n, ...] (turn, place along the turn, block of heights, ...) and `grid` [n, rows, columns, 3] (z, y, x at the 9.6 um level, -1 outside).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

NONE, UNREAD, SURE = -9999, 255, 80                 # a crossing without a number; without a certainty; the certainty from which a number counts
FIRST, LAST = 15, 57
STEP, BLOCK = 43.0, 16                              # voxels between two points of a laid sheet; cells of one piece each way
REACH, WIDTH, NEAREST, FEWEST = 100.0, 35.0, 40.0, 12      # voxels: crossings a point is set by, their weight's width, how near one must lie; how many
JUMP, LOOSE = 12.0, 1.5                             # a point moves no further than this; crossings further off the surface than this weigh less


# ---- the counts

def centre(path):
    """the scroll's published axis: height -> y, x"""
    p = np.array(sorted((q["z"], q["y"], q["x"]) for q in json.loads(Path(path).read_text())["control_points"]), float)
    return lambda z: np.stack([np.interp(z, p[:, 0], p[:, 1]), np.interp(z, p[:, 0], p[:, 2])], -1)


def sure(c, d, certainty):
    """the counts at both prices alike and certain"""
    return (c != NONE) & (c == d) & (certainty >= SURE) & (certainty != UNREAD)


def crossings_of(count, mid):
    """the sure crossings of an automatic count -> places, turn (counted over from the angle about the axis), angle"""
    p = count["p"].astype(float)
    yx = p[:, 1:] - mid(p[:, 0])
    angle = np.mod(np.arctan2(yx[:, 0], yx[:, 1]) / 2 / np.pi, 1)
    s = sure(count["c"].astype(int), count["d"].astype(int), count["cert"])
    return p[s], (count["c"].astype(int) + np.rint(count["geo"].astype(float) - angle).astype(int))[s], angle[s]


# ---- a curved surface of the second degree through crossings

def curved(x, h, w):
    """height h over the plane x, weights w, twice weighted again -> the six coefficients and what is left over"""
    a, v = np.stack([np.ones(len(x)), x[:, 0], x[:, 1], x[:, 0] ** 2, x[:, 0] * x[:, 1], x[:, 1] ** 2], 1), np.ones(len(x))
    for _ in range(3):
        q = w * v
        k = np.linalg.solve(a.T @ (a * q[:, None]) + 1e-9 * np.eye(6) * q.sum(), a.T @ (q * h))
        rest = h - a @ k
        v = np.minimum(1, LOOSE / np.maximum(np.abs(rest), 1e-6))
    return k, rest


def moved(x, near):
    """how far, and which way, the surface through the crossings `near` lies from the point x"""
    w = np.exp(-(np.linalg.norm(near - x, axis=1) / WIDTH) ** 2 / 2)
    c = near - (w[:, None] * near).sum(0) / w.sum()
    way = np.linalg.eigh((c * w[:, None]).T @ c)[1]
    return curved((near - x) @ way[:, 1:] / WIDTH, (near - x) @ way[:, 0], w)[0][0], way[:, 0]


# ---- alone

def alone(count, mid, z):
    """every turn laid from the automatic count -> tile [n, 5], grid [n, 17, 17, 3]"""
    p, number, angle = crossings_of(count, mid)
    radius = np.hypot(*(p[:, 1:] - mid(p[:, 0])).T)
    rows, tiles, grids = np.arange(z[0] + STEP / 2, z[1], STEP), [], []
    for n in range(FIRST, LAST + 1):
        k = np.flatnonzero(number == n)
        if len(k) < 50:
            continue
        q, r = p[k], radius[k]
        r0 = np.median(r)
        columns = int(np.ceil(2 * np.pi * r0 / STEP))
        flat, tree = cKDTree(np.stack([angle[k] * 2 * np.pi * r0, q[:, 0]], 1)), cKDTree(q)
        grid = np.full((len(rows), columns + 1, 3), -1., np.float32)
        for j, t in enumerate(np.linspace(.002, .998, columns + 1)):
            for i, h in enumerate(rows):
                far, o = flat.query([t * 2 * np.pi * r0, h], k=8, distance_upper_bound=70)
                o = o[np.isfinite(far)]
                if len(o) >= 4:
                    out = np.array([np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)])
                    x = onto(np.r_[h, mid(h) + np.median(r[o]) * out], q, tree)          # it starts at the middle distance of the nearest crossings
                    if x is not None and z[0] - 5 <= x[0] < z[1] + 5:
                        grid[i, j] = x
        cell = whole(grid)
        for g, block, row in blocks(grid, cell):
            tiles.append((n, block, row, 7, 0))
            grids.append(g)
    return np.array(tiles), np.array(grids)


def onto(x, crossings, tree):
    """the point x set on the surface through the crossings around it, in two moves; None where they don't carry it"""
    for last in (False, True):
        q = np.array(tree.query_ball_point(x, REACH), int)
        if len(q) < FEWEST:
            return None
        far, way = moved(x, crossings[q])
        if last and (np.linalg.norm(crossings[q] - x, axis=1).min() > NEAREST or abs(far) > JUMP) or abs(far) > NEAREST:
            return None
        x = x + way * far
    return x


def whole(grid):
    """cells with four points and no edge longer than two and a half steps: a longer one is a fold or a jump"""
    ok = grid[..., 0] >= 0
    cell = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    for i, j in np.argwhere(cell):
        around = grid[[i, i, i + 1, i + 1, i], [j, j + 1, j + 1, j, j]]
        cell[i, j] = np.linalg.norm(np.diff(around, axis=0), axis=1).max() < 2.5 * STEP
    return cell


def blocks(grid, cell):
    """pieces of 16 by 16 cells with ten whole ones or more"""
    for h in range(0, len(grid) - 1, BLOCK):
        for e in range(0, grid.shape[1] - 1, BLOCK):
            q = cell[h:h + BLOCK, e:e + BLOCK]
            if q.sum() < 10:
                continue
            there = corners(q, (BLOCK + 1, BLOCK + 1))
            x, y = np.full((BLOCK + 1, BLOCK + 1, 3), -1., np.float32), grid[h:h + BLOCK + 1, e:e + BLOCK + 1]
            x[:y.shape[0], :y.shape[1]] = y
            x[~there] = -1
            yield x, e // BLOCK, h // BLOCK


def corners(cell, shape):
    """the points of the cells"""
    v, (a, b) = np.zeros(shape, bool), cell.shape[-2:]
    for i in (0, 1):
        for j in (0, 1):
            v[..., i:a + i, j:b + j] |= cell
    return v


# ---- agree

def key(ray, t):
    """a crossing's name in both counts: its ray and its place on it in quarter voxels"""
    return ray.astype(np.int64) * 100000 + np.rint(t * 4).astype(np.int64)


def both(count, released):
    """the released count's rows -> (the automatic number less the released one, less their one constant), sure in the automatic count, sure in the released"""
    k = key(count["official"], count["t"])
    order = np.argsort(k)
    want = key(released["official"], released["t"])
    j = np.minimum(np.searchsorted(k[order], want), len(order) - 1)
    hit, j = k[order][j] == want, order[j]
    ours = hit & sure(count["c"].astype(int)[j], count["d"].astype(int)[j], count["cert"][j])
    theirs = sure(released["num"].astype(int), released["num_d"].astype(int), released["cert"])
    less = count["c"].astype(int)[j] - count["shift"].astype(int)[j] - released["num"].astype(int)
    v, many = np.unique(less[theirs & ours & (released["num"] <= 47)], return_counts=True)
    return less - v[many.argmax()], ours, theirs


def alike(tile, grid, released, less, ours, theirs):
    """pieces on which nine of ten sure crossings of the released count are sure in the automatic one too and keep one number"""
    places, rows = released["p"].astype(float)[theirs], np.flatnonzero(theirs)
    tree, keep, s = cKDTree(places), np.zeros(len(tile), bool), np.arange(6) / 6
    for i, x in enumerate(grid):
        ok = x[..., 0] >= 0
        ok = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
        c = [v[ok] for v in (x[:-1, :-1], x[:-1, 1:], x[1:, :-1], x[1:, 1:])]
        inside = np.concatenate([(1 - a) * ((1 - b) * c[0] + b * c[1]) + a * ((1 - b) * c[2] + b * c[3]) for a in s for b in s])
        near = rows[np.unique(np.concatenate(tree.query_ball_point(inside, 5.))).astype(int)] if len(inside) else rows[:0]
        near = near[np.abs(released["num"][near].astype(int) - tile[i, 0]) <= 1]
        if len(near) >= 5:
            many = np.unique(less[near][ours[near]], return_counts=True)[1]
            keep[i] = (many.max() if len(many) else 0) / len(near) >= .9
    return keep


def through(tile, grid, places, number, angle):
    """every point of the pieces set anew on the surface through the crossings of its number; pieces that keep fewer than six points go out"""
    out = np.full_like(grid, -1.)
    for i, x in enumerate(grid):
        there = np.argwhere(x[..., 0] >= 0)
        v = x[x[..., 0] >= 0].astype(float)
        k = (number == tile[i, 0]) & (places[:, 0] > v[:, 0].min() - 110) & (places[:, 0] < v[:, 0].max() + 110) & (np.abs(places[:, 1:] - v[:, 1:].mean(0)) < 900).all(1)
        q, a = places[k], angle[k]
        if len(q) < FEWEST:
            continue
        close = a[cKDTree(v).query(q)[0] < 12]
        if len(close) < 5:
            continue
        middle = np.angle(np.exp(2j * np.pi * close).mean()) / (2 * np.pi) % 1
        q = q[np.abs(a - middle) < .3]                       # one and the same turn: nothing from over the seam, where the number changes
        tree = cKDTree(q)
        for at, point in zip(there, v):
            near = q[tree.query_ball_point(point, REACH)]
            if len(near) < FEWEST or np.linalg.norm(near - point, axis=1).min() > NEAREST:
                continue
            far, way = moved(point, near)
            if abs(far) <= JUMP:
                out[i][tuple(at)] = point + way * far
    ok = out[..., 0] >= 0
    out[~corners(ok[:, :-1, :-1] & ok[:, 1:, :-1] & ok[:, :-1, 1:] & ok[:, 1:, 1:], ok.shape)] = -1
    left = (out[..., 0] >= 0).sum((1, 2)) >= 6
    return tile[left], out[left]


def agree(count, released, tile, grid, z):
    """-> tile, grid of the inner sheets that both counts number alike, laid through the crossings they agree on"""
    at = (released["p"][:, 0] >= z[0] - 60) & (released["p"][:, 0] < z[1] + 60)
    released = {k: released[k][at] for k in ("p", "num", "num_d", "cert", "turn", "official", "t")}
    less, ours, theirs = both(count, released)
    keep = alike(tile, grid, released, less, ours, theirs)
    same = theirs & ours & (less == 0)
    print(f"sure crossings of the released count {theirs.sum():,}, with the same number in the automatic one {same.sum():,}; pieces alike {keep.sum()} of {len(tile)}")
    return through(tile[keep], grid[keep], released["p"][same].astype(float), released["num"][same].astype(int), released["turn"][same].astype(float) % 1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="crossdate.release.inner_sheets", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["alone", "agree"])
    p.add_argument("--count", required=True, help="numbers_auto.npz")
    p.add_argument("--released", help="numbers_A.npz of inner-solve (agree)")
    p.add_argument("--sheets", help="sheets_inner.zip or its folders (agree)")
    p.add_argument("--axis", required=True, help="umbilicus.json")
    p.add_argument("--z", type=int, nargs=2, required=True, metavar=("FROM", "TO"))
    p.add_argument("--out", required=True, help=".npz")
    a = p.parse_args(argv)
    count = dict(np.load(a.count))
    if a.what == "alone":
        tile, grid = alone(count, centre(a.axis), a.z)
    else:
        if not (a.released and a.sheets):
            p.error("agree needs --released and --sheets")
        from ..unroll import inputs
        cut = inputs.tiles(a.sheets, a.z, inputs.axis(a.axis), first=FIRST, marks=False)[0]
        shape = np.max([g.shape for _, g in cut], 0)
        grid = np.stack([np.pad(g, [(0, m - n) for m, n in zip(shape, g.shape)], constant_values=-1) for _, g in cut])
        with np.load(a.released) as f:
            tile, grid = agree(count, {k: f[k] for k in ("p", "num", "num_d", "cert", "turn", "official", "t")}, np.array([t for t, _ in cut]), grid, a.z)
    np.savez_compressed(a.out, tile=tile, grid=grid)
    print(f"{a.out}: {len(tile)} pieces, turns {tile[:, 0].min()} to {tile[:, 0].max()}")


if __name__ == "__main__":
    main()
