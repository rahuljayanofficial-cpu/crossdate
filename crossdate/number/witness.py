"""What the winding model v3 says about the crossings.

The crossings themselves were counted on the surface prediction m7. The recount (crossdate.recount) has read a second model along the same
rays: v3 gives a wrap position that rises by one from sheet to sheet, and it was made in another way than m7. Two things are taken from it.

`rises` and `log_odds`: how likely is it that a step of a ray has passed two sheets where m7 shows one? m7 misses sheets where two lie close together.
Then v3's position rises by nearly two over the step.

`positions` and `on_sheets`: which crossings lie on one sheet? Within one cube that v3 has looked at, its position numbers all sheets, whatever
ray they are met on. Sign and offset are free from cube to cube, so nothing is taken but this: crossings with the same number in the same cube
lie on the same sheet.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from ..recount import count, kept
from .crossings import Crossings, Steps

# ---- Has a step missed a sheet? -------------------------------------------------------------------------------------------------------
PLAY = 4.0                                                     # voxels between a crossing and the same sheet in the recount
_K = 1000.0                                                    # ray * _K + place: one sorted key; a ray is shorter than that

# A logistic model with one weight for every bin of every sign. It was fitted on steps whose truth is known without v3: a step of m7 from one
# hand-checked sheet straight to another, where at least 15 other rays pass between the same two sheets, 60 voxels and more away. Most of
# them count one sheet there (81,159 steps) or two (2,259 steps). On sheets that the fit had not seen, the model finds 56, 76 and 83% of the
# steps that miss a sheet, at 1, 3 and 10% false alarms. Origin: research scripts labels.py and odds_all.py, result odds_model.json.
CONSTANT = -1.73935
PRIOR = math.log(2_259 / 81_159)                               # taken out again: how many sheets are missed anywhere is prices.Prices.missed
#                limits of the bins                                    weights: below the first limit, ..., above the last, not known
SIGNS = dict(
    rise=((.75, .9, 1.1, 1.25, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.1, 2.3),                                 # of v3's wrap position over the step
          (0, -2.3031, -2.97732, -1.23502, .159, .58531, .93371, 1.20146, 1.1752, 1.81527, 2.08706, 1.83465, 1.94216, -.52014)),
    count=((1, 2, 3), (0, .23157, .11176, .23333, -.57666)),                                            # of v3's sheets from end to end
    beside_one=((.2, .4, .6, .75, .9, .99), (0, 0, .46876, .61928, .25715, -.11707, -.99337, -.23476)),  # v3 counts one: share of the counts on
    beside_two=((.1, .3, .5, .7, .9), (0, -.06681, .39151, .75407, .13827, .15582, -.11176)),            #   the lines beside that agree; the same for two
    wave=((.75, .9, 1.1, 1.25, 1.4, 1.6), (0, -.19429, .02884, .19138, .2891, .36967, .2472, -.69755)),  # waves of the lasagna cosine
    gap=((85, 105, 130, 160, 200, 250, 350), (0, .24802, .23103, .16207, -.20971, -.38853, -1.03301, -.07689, 0)))       # micrometres


def counted_steps(folders) -> dict:
    """Every step between two common sheets that the recount has kept (counted_<z>_<plan>.npz), sorted by published ray and place"""
    names, files = ("ray", "a", "b", "v3", "m7", "beside", "beside_one", "phase", "wave"), {}
    for p in (p for f in folders for p in sorted(Path(f).rglob("counted_*.npz")) if not p.name.endswith(".part.npz")):
        files[p.name] = p                                      # a layer that two runs have counted is there once
    if not files:
        raise FileNotFoundError(f"no counted_*.npz in {[str(f) for f in folders]}")
    parts = []
    for p in files.values():
        with np.load(p) as f:
            k = f["step_ray"] >= 0                             # new rays have no number
            parts.append({q: f["step_" + q][k] for q in names})
    s = {q: np.concatenate([p[q] for p in parts]) for q in names}
    order = np.lexsort((s["a"], s["ray"]))
    return {q: v[order] for q, v in s.items()}


def _whole(c: Crossings, s: Steps) -> np.ndarray:
    """Does a step end in the crossing, from one count to the next?"""
    return s.follows & np.r_[False, np.diff(c.level.astype(np.int32)) == 1]


def _seen(c: Crossings, counted: dict, i):
    """Those of the steps that end in the crossings i that v3 has seen from end to end, and their places in `counted`"""
    ray, a, b = c.published[c.ray[i]], c.t[i - 1].astype(np.float64), c.t[i].astype(np.float64)
    q = np.searchsorted(counted["ray"].astype(np.int64) * _K + counted["a"], ray.astype(np.int64) * _K + a + PLAY, side="right") - 1
    q = np.clip(q, 0, len(counted["ray"]) - 1)
    k = np.flatnonzero((counted["ray"][q] == ray) & (np.abs(counted["a"][q] - a) <= PLAY) & (np.abs(counted["b"][q] - b) <= PLAY))
    return i[k], q[k]


def rises(c: Crossings, s: Steps, counted: dict) -> np.ndarray:
    """By how many sheets v3's wrap position rises over the step that ends in each crossing, NaN where v3 hasn't seen it from end to end (circle.py)"""
    out = np.full(len(c), np.nan, np.float16)
    i, q = _seen(c, counted, np.flatnonzero(_whole(c, s)))
    out[i] = counted["phase"][q]
    return out


def sure(c: Crossings, s: Steps, counted: dict) -> np.ndarray:
    """Does a sure step end in the crossing, by the rule of the recount? (foreseen.py)"""
    out = np.zeros(len(c), bool)
    i, q = _seen(c, counted, np.flatnonzero(_whole(c, s)))
    out[i] = count.sure({k: v[q] for k, v in counted.items()})[0]
    return out


def log_odds(c: Crossings, s: Steps, counted: dict, voxel_um: float) -> np.ndarray:
    """For the step that ends in each crossing: ln(it has missed a sheet : it is right), how often sheets are missed left aside. NaN where v3 has
    not seen the step from end to end; -inf inside the turn up to which the published count is trusted, and where no step ends."""
    out = np.full(len(c), -np.inf, np.float16)
    i = np.flatnonzero(_whole(c, s) & (c.winding >= c.trusted))
    out[i] = np.nan
    i, q = _seen(c, counted, i)
    gap = ((c.t[i] - c.t[i - 1]) * voxel_um).astype(np.float32)
    sheets, lines = counted["v3"][q].astype(float), counted["beside"][q].astype(float)
    sheets[(sheets < 0) | (sheets > 50)] = np.nan
    share = np.where(lines > 0, counted["beside_one"][q] / np.maximum(lines, 1), np.nan).astype(np.float32)
    signs = dict(rise=counted["phase"][q].astype(np.float32), count=sheets, beside_one=np.where(sheets == 1, share, np.nan),
                 beside_two=np.where(sheets == 2, share, np.nan), wave=counted["wave"][q].astype(np.float32), gap=gap)
    total = np.full(len(i), CONSTANT - PRIOR)
    for name, (limits, weights) in SIGNS.items():
        v = signs[name]
        total += np.array(weights, float)[np.where(np.isnan(v), len(limits) + 1, np.digitize(v, limits))]
    out[i] = np.where(np.isfinite(signs["rise"]), total, np.nan).astype(np.float32)
    return out


# ---- Which crossings lie on one sheet? ------------------------------------------------------------------------------------------------
SIDE = 8.0                                                     # voxels: a crossing so near to the next cube is read there, too
FITS, OFF = .5, .3                                             # two cubes are joined if their positions fit so well; places farther off are left out
NEAR = ((.2, 1.), (.3, .5), (.4, .2))                          # sheets between v3's position and a whole number, and what a crossing counts then
FEWEST = 3                                                     # a sheet with fewer crossings in its cube says nothing


def positions(c: Crossings, s: Steps, folders, say=None):
    """v3's wrap position at the crossings, out of the blocks that `recount read --keep-cubes` has kept: row, cube, position (float16), one entry
    for every crossing and cube. The blocks don't overlap. So that sheets hold together from cube to cube, a crossing within `SIDE` voxels
    of a face has a second entry: its position as the cube behind that face would number it (`_across`)."""
    rows = np.flatnonzero(c.winding >= c.trusted)
    place = c.place(rows)
    order = np.argsort(place[:, 0], kind="stable")
    rows, place = rows[order], place[order]
    own, across, layers = [], [], _layers(folders)
    here = next(layers, None)
    below = None if here is None else _Layer(0, here, rows, place)
    while below is not None:
        up = next(layers, None)
        above = None if up is None else _Layer(below.number + 1, up, rows, place)
        own += below.own()
        across += below.across(above if above is not None and above.z == below.z + below.edge else None)
        if say and below.number % 8 == 7:
            say(f"{below.number + 1} layers of cubes read")
        below = above
    own, across = (tuple(np.concatenate(v) for v in zip(*x)) if x else (np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float16)) for x in (own, across))
    inside, over = _rises(c, s, own, across)
    good = len(over) < 200 or np.mean(over) > np.mean(inside) - .12
    if say and len(inside) and len(over):
        say(f"v3 rises by one over {100 * np.mean(inside):.1f}% of the steps inside a cube and over {100 * np.mean(over):.1f}% of those across a face"
            + ("" if good else ": the entries across the faces are left out"))
    row, cube, position = (np.concatenate(v) for v in zip(own, across)) if good else own
    return row.astype(np.int32), cube.astype(np.int32), position


def _rises(c: Crossings, s: Steps, own, across):
    """The test of `_across` on the scan itself. Over which steps of a ray does v3's position change by one, give or take .35? First those with both
    ends in one cube, then those that pass from one cube into the next, read in one of the two"""
    cube, at = np.full(len(c), -1), np.zeros(len(c), np.float32)
    cube[own[0]], at[own[0]] = own[1], own[2]
    whole = _whole(c, s)
    one = lambda rise: np.abs(np.abs(rise) - 1) < .35
    i = np.flatnonzero(whole & (cube >= 0) & (cube == np.r_[-1, cube[:-1]]))
    row, into, position = across[0], across[1], across[2].astype(np.float32)
    k = np.flatnonzero(whole[row] & (cube[row - 1] == into))                                # the crossing before it lies in that cube,
    after = np.minimum(row + 1, len(c) - 1)
    m = np.flatnonzero((after > row) & whole[after] & (cube[after] == into))                #   or the one after it
    return one(at[i] - at[i - 1]), one(np.r_[position[k] - at[row[k] - 1], at[after[m]] - position[m]])


def _layers(folders):
    """The kept blocks layer by layer: height, edge, {(row, column): position}"""
    z, layer = None, {}
    for corner, _, position in kept.blocks(folders, sheet=False):
        edge = len(position) * kept.THIN
        if corner[0] != z:
            if layer:
                yield z, edge, low, layer
            z, layer = int(corner[0]), {}
        low = int(corner[1]) % edge                            # where the blocks begin in y and x
        layer[(int(corner[1]) - low) // edge, (int(corner[2]) - low) // edge] = position
    if layer:
        yield z, edge, low, layer


class _Layer:
    """One layer of blocks, and the crossings in it"""

    def __init__(self, number: int, layer, rows, place):
        self.number, (self.z, self.edge, self.low, self.blocks) = number, layer
        a, b = np.searchsorted(place[:, 0], (self.z - .5, self.z + self.edge - .5))
        rows, place = rows[a:b], place[a:b]
        cell = np.floor((place[:, 1:] - self.low) / self.edge).astype(np.int64)
        key = cell[:, 0] * 1000 + cell[:, 1]
        order = np.argsort(key, kind="stable")
        self.inside = {}                                       # (row, column): crossings, their places, v3's position there
        for k in np.split(order, np.flatnonzero(np.diff(key[order])) + 1) if len(order) else ():
            block = tuple(cell[k[0]].tolist())
            if block in self.blocks:
                p = place[k]
                at = (p - (self.corner(block) + kept.THIN // 2)) / kept.THIN
                self.inside[block] = rows[k], p, map_coordinates(self.blocks[block], at.T, order=1, mode="nearest")

    def corner(self, block) -> np.ndarray:
        return np.array([self.z, self.low + block[0] * self.edge, self.low + block[1] * self.edge], np.float32)

    def name(self, block) -> int:
        return self.number * 10_000 + block[0] * 100 + block[1]

    def own(self):
        return [(rows, np.full(len(rows), self.name(b)), position.astype(np.float16)) for b, (rows, _, position) in self.inside.items()]

    def across(self, above: _Layer | None):
        """The second entries at the faces inside this layer and at those to the layer above it"""
        found = []
        for a in self.blocks:
            for axis, b, other in ((1, (a[0] + 1, a[1]), self), (2, (a[0], a[1] + 1), self), (0, a, above)):
                if other is None or b not in other.blocks or not (a in self.inside or b in other.inside):
                    continue
                fit = _across(np.moveaxis(self.blocks[a], axis, 0), np.moveaxis(other.blocks[b], axis, 0))
                if fit is None:
                    continue
                sign, offset, whole = fit
                corner, sides = self.corner(a), [k for k in range(3) if k != axis]
                face = corner[axis] + self.edge - .5
                for own, into, back in ((other.inside.get(b), self.name(a), False), (self.inside.get(a), other.name(b), True)):
                    if own is None:
                        continue
                    rows, place, position = own
                    k = np.flatnonzero(np.abs(place[:, axis] - face) < SIDE)
                    if not len(k):
                        continue
                    n = _at(whole, *((place[k, s] - corner[s] - kept.THIN // 2) / kept.THIN for s in sides))
                    v = sign * (position[k] - offset - n) if back else sign * position[k] + offset + n
                    ok = np.isfinite(n)
                    found.append((rows[k][ok], np.full(int(ok.sum()), into), v[ok].astype(np.float16)))
        return found


def _across(a, b):
    """How the numbers of block a go on in the block b behind it (both with the axis across the face first): position in a = sign * position in b
    + offset + whole, the last one a whole number for every place of the face, NaN where the two don't fit. None if they don't fit at all"""
    here, there = a[-1] + (a[-1] - a[-2]) / 2, b[0] + (b[0] - b[1]) / 2                    # both carried on to the face between them
    best = None
    for sign in (1., -1.):
        d = here - sign * there
        d = d[np.isfinite(d)]
        if len(d) < 50:
            return None
        z = np.exp(2j * np.pi * d).mean()
        if best is None or abs(z) > abs(best[1]):
            best = sign, z
    sign, z = best
    if abs(z) < FITS:
        return None
    offset = float(np.angle(z) / (2 * np.pi))
    d = here - sign * there - offset
    whole = np.round(d)
    return sign, offset, np.where(np.abs(d - whole) < OFF, whole, np.nan).astype(np.float32)


def _at(whole, u, v):
    """The whole number at the places u, v of a face: that of the nearest point of its grid, else the middle one of the nine around it"""
    i, j = np.clip(np.round(u).astype(int), 0, whole.shape[0] - 1), np.clip(np.round(v).astype(int), 0, whole.shape[1] - 1)
    out = whole[i, j].copy()
    empty = np.flatnonzero(~np.isfinite(out))
    if len(empty):
        wide = np.pad(whole, 1, constant_values=np.nan)
        nine = np.stack([wide[i[empty] + a, j[empty] + b] for a in range(3) for b in range(3)])
        k = np.isfinite(nine).sum(0) >= 3
        out[empty[k]] = np.round(np.nanmedian(nine[:, k], 0))
    return out


def on_sheets(row, cube, position, turn):
    """What `positions` found, sheet by sheet: number of the sheet (0, 1, ... through all cubes), crossing, how much lower the crossing's number is
    than the sheet's because of angle 0 (0, 1 or -1), and what it counts (`NEAR`). turn: the angle of every crossing.

    Two crossings of one hand-checked sheet, up to 200 voxels apart in one cube, get the same sheet in 97.5% of 1.41 million pairs."""
    cubes, b = np.unique(cube, return_inverse=True)
    n = len(cubes)

    def middle(x):                                             # of angles, given in turns, for every cube
        return np.angle(np.bincount(b, np.cos(math.tau * x), n) + 1j * np.bincount(b, np.sin(math.tau * x), n)) / math.tau

    x, a = position.astype(np.float64), turn[row].astype(np.float64)
    x -= middle(x)[b]                                          # now the crossings of a cube sit near whole numbers
    k = np.round(x)
    off = np.abs(x - k)
    lowest = np.full(n, np.inf)
    np.minimum.at(lowest, b, k)
    counts = np.select([off < q for q, _ in NEAR], [v for _, v in NEAR], 0.)
    key = b.astype(np.int64) * 256 + (k - lowest[b]).astype(np.int64)
    good = np.flatnonzero((counts > 0) & (k - lowest[b] < 256))
    _, sheet, many = np.unique(key[good], return_inverse=True, return_counts=True)
    good = good[many[sheet] >= FEWEST]
    _, sheet = np.unique(key[good], return_inverse=True)
    lower = np.round(middle(a)[b] - a)[good].astype(np.int8)
    return sheet.astype(np.int32), row[good].astype(np.int32), lower, counts[good]
