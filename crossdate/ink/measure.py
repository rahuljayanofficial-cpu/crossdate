"""Ink around the surfaces of an unrolling, along rays from the scroll's axis.

A cube of the ink volume is crossed by many windings at once. Rays run through it from the axis outwards, at fixed height and angle; on each ray every
winding owns the stretch from half way to the winding inside of it to half way to the winding outside of it, so that the stretches of all windings fill
the scroll without gaps or overlaps. Of the ink on its stretch a winding *catches* what lies in a thin layer along its surface.

Whether the surface sits on the written sheets shows against the same surface moved by a quarter and by half of the way to its neighbours: a surface that
follows the sheets catches clearly more where it is than when moved, one that cuts across the sheets catches the same everywhere.

Everything is counted twice: "ink" is the amount (predicted strength times thickness), "strokes" counts every stroke once, where it is strongest in depth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree

from .volume import sample

SHIFTS = (-0.5, -0.25, 0.0, 0.25, 0.5)            # moved by these shares of the way to the neighbour; negative = towards the axis
KINDS = ("ink", "strokes")


@dataclass(frozen=True)
class Settings:
    layer: tuple = (-40.0, 0.0)                    # um along the normal; negative = the side that faces the axis, where the writing is
    floor: float = 0.25                            # weaker predictions (0..1) don't count as ink
    voxel_um: float = 9.6                          # of the unrolling's coordinates
    cube: int = 256                                # side of a cube in these voxels
    rays: int = 32                                 # per cube, in height and in angle
    step_um: float = 5.0                           # along a ray
    bins: int = 32                                 # of the curve over a winding's stretch
    apart_um: float = 35.0                         # two strokes on one ray are at least this far apart
    render_um: float = 57.6                        # the team's own rendering takes the maximum up to this far on both sides
    rendered_ink: float = 0.5


@dataclass
class Bundle:
    """The rays of one cube: heights, angles, middle of the scroll at each height, distances from it."""
    lo: np.ndarray
    hi: np.ndarray
    zs: np.ndarray
    angles: np.ndarray
    centre: np.ndarray
    t: np.ndarray
    step: float

    @property
    def radius(self):
        return float(self.t.mean())


def bundle(corner, axis, s: Settings = Settings()) -> Bundle | None:
    """Rays through the cube that starts at voxel `corner` (z, y, x); None if the scroll's axis runs through it or right beside it."""
    lo = np.array(corner, float)
    hi = lo + s.cube - 1
    z0 = (lo[0] + hi[0]) / 2
    c = np.array([(y, x) for y in (lo[1], hi[1]) for x in (lo[2], hi[2])]) - [np.interp(z0, axis[:, 0], axis[:, k]) for k in (1, 2)]
    m, d = c.mean(0), np.hypot(*c.T)
    if np.hypot(*m) < 0.75 * s.cube:
        return None
    a = (np.arctan2(c[:, 0], c[:, 1]) - np.arctan2(*m) + np.pi) % (2 * np.pi) - np.pi
    zs = np.linspace(lo[0], hi[0], s.rays + 2)[1:-1]
    step = s.step_um / s.voxel_um
    shift = np.ptp(np.interp(zs, axis[:, 0], axis[:, 1])) + np.ptp(np.interp(zs, axis[:, 0], axis[:, 2]))
    t = np.arange(d.min() - shift - step, d.max() + shift + step, step)
    return Bundle(lo, hi, zs, np.arctan2(*m) + np.linspace(a.min(), a.max(), s.rays), np.stack([np.interp(zs, axis[:, 0], axis[:, k]) for k in (1, 2)], 1), t, step)


def along(volume, b: Bundle) -> np.ndarray:
    """Values (0..1) of a volume on all rays: float32 [heights, angles, distances], NaN outside of the cube."""
    lo = np.floor((b.lo + 0.5) / volume.scale - 0.5).astype(int)
    size = np.ceil((b.hi + 0.5) / volume.scale - 0.5).astype(int) - lo + 1
    box = volume.read(lo, size)
    out = np.empty((len(b.zs), len(b.angles), len(b.t)), np.float32)
    p = np.empty((len(b.angles), len(b.t), 3))
    for i, z in enumerate(b.zs):
        p[..., 0] = z
        p[..., 1] = b.centre[i, 0] + np.sin(b.angles)[:, None] * b.t
        p[..., 2] = b.centre[i, 1] + np.cos(b.angles)[:, None] * b.t
        q = ((p + 0.5) / volume.scale - 0.5 - lo).astype(np.float32)
        out[i] = sample(box, q)
        out[i][((p < b.lo) | (p > b.hi)).any(-1)] = np.nan
    return out / 255


class Windings:
    """Where rays from the axis meet the windings of a Surface."""

    def __init__(self, surface, axis=None):
        self.surface, self.ids, self.rows = surface, surface.windings(), {}
        for w in self.ids:
            z = np.asarray(surface.grid(w)[0])
            ok = np.isfinite(z).any(1)
            lo, hi = np.full(len(z), np.inf), np.full(len(z), -np.inf)
            if ok.any():
                lo[ok], hi[ok] = np.nanmin(z[ok], 1), np.nanmax(z[ok], 1)
            self.rows[w] = (lo, hi)
        self.axis = axis if axis is not None else find_axis(surface)

    def radii(self, b: Bundle):
        """Distance from the axis of every winding on every ray: float32 [windings, heights, angles] and the cosine of its tilt; NaN where there is
        no surface."""
        out = np.full((len(self.ids), len(b.zs), len(b.angles)), np.nan, np.float32)
        cos = np.full_like(out, np.nan)
        mid, half = b.angles.mean(), np.ptp(b.angles) / 2
        dz, da = b.zs[1] - b.zs[0], b.angles[1] - b.angles[0]
        grid_z, grid_a = np.meshgrid(b.zs, b.angles, indexing="ij")
        for i, w in enumerate(self.ids):
            lo, hi = self.rows[w]
            k = np.flatnonzero((hi >= b.zs[0]) & (lo <= b.zs[-1]))
            if not len(k):
                continue
            g = np.asarray(self.surface.grid(w)[:, max(k[0] - 2, 0): k[-1] + 3])
            z, y, x = (g[a].astype(np.float64) for a in range(3))
            dy, dx = y - np.interp(z, self.axis[:, 0], self.axis[:, 1]), x - np.interp(z, self.axis[:, 0], self.axis[:, 2])
            r, a = np.hypot(dy, dx), (np.arctan2(dy, dx) - mid + np.pi) % (2 * np.pi) - np.pi
            near = np.abs(a) < half + 0.6
            if near.sum() < 8:
                continue
            step = [np.nanmedian(np.sqrt(sum(np.diff(v, axis=n) ** 2 for v in (z, y, x)))) for n in (0, 1)]
            reach = 1.5 * np.nanmax(step)
            rm = float(np.median(r[near]))
            near &= (np.abs(a) * rm < half * rm + 2.5 * reach) & (z > b.zs[0] - 2.5 * reach) & (z < b.zs[-1] + 2.5 * reach) & (r > b.t[0] - 60) & (r < b.t[-1] + 60)
            if near.sum() < 8:
                continue
            p, q = np.c_[z[near], a[near] * rm], np.c_[grid_z.ravel(), (grid_a.ravel() - mid) * rm]
            try:
                v = LinearNDInterpolator(p, r[near])(q)
            except Exception:                                     # all points on one line
                continue
            v[cKDTree(p).query(q)[0] > reach] = np.nan            # a hole in the surface stays a hole
            v = v.reshape(grid_z.shape)
            gz, ga = np.gradient(v, dz, da)
            out[i], cos[i] = v, 1.0 / np.sqrt(1.0 + gz ** 2 + (ga / np.maximum(v, 1)) ** 2)
        return out, cos

    def crossings(self, b: Bundle) -> dict:
        """All places where a ray meets a winding that has both of its neighbours there: ray (i, j), winding, distance r from the axis, way to the inner
        and to the outer neighbour, cosine of the tilt."""
        r, cos = self.radii(b)
        ids = np.array(self.ids)
        inn, out = np.full_like(r, np.nan), np.full_like(r, np.nan)
        step = np.diff(ids) == 1
        inn[1:][step] = out[:-1][step] = (r[1:] - r[:-1])[step]
        with np.errstate(invalid="ignore"):
            good = (inn > 0) & (out > 0) & (cos > 0.25)
        w, i, j = np.nonzero(good)
        return dict(w=ids[w], i=i, j=j, r=r[good], inn=inn[good], out=out[good], cos=cos[good])


def nearest(c: dict, other: dict, b: Bundle) -> tuple:
    """For every crossing of c the nearest one of `other` on the same ray: its position in `other`, and how far it is (voxels; inf if there is none)."""
    if not len(other["r"]):
        return np.zeros(len(c["r"]), int), np.full(len(c["r"]), np.inf)
    n, far = len(b.angles), 4.0 * b.t[-1]
    order = np.lexsort((other["r"], other["i"] * n + other["j"]))
    line = ((other["i"] * n + other["j"]) * far + other["r"])[order]
    x = (c["i"] * n + c["j"]) * far + c["r"]
    k = np.clip(np.searchsorted(line, x), 0, len(line) - 1)
    k = np.where(np.abs(line[np.maximum(k - 1, 0)] - x) < np.abs(line[k] - x), np.maximum(k - 1, 0), k)
    d = np.abs(line[k] - x)
    return order[k], np.where(d < far / 2, d, np.inf)


def by_place(c: dict, first: dict, b: Bundle, within=60.0) -> dict:
    """The crossings c with the winding number (and, if they have none, the tilt) of the nearest crossing of `first` on the same ray, so that several
    unrollings are compared at the same places however they count; those without one within `within` voxels are left out."""
    k, d = nearest(c, first, b)
    ok = d < within
    if not ok.any():
        return {q: v[:0] for q, v in c.items()}
    return {q: v[ok] for q, v in (c | dict(w=first["w"][k], cos=np.where(np.isfinite(c["cos"]), c["cos"], first["cos"][k]))).items()}


def shared_places(one: dict, other: dict, b: Bundle) -> tuple:
    """The crossings of both that have a partner in the other within 0.6 of a gap on the same ray, `other` numbered like `one`. Only there two unrollings
    can be compared: a hole must not pass for an improvement."""
    near = nearest(one, other, b)[1] < 0.6 * (one["inn"] + one["out"]) / 2
    return {q: v[near] for q, v in one.items()}, by_place(other, one, b, 0.6 * (other["inn"] + other["out"]) / 2)


def sheet_crossings(sheets: np.ndarray, b: Bundle, first: dict) -> dict:
    """The places where the rays meet the predicted sheets themselves (values from `along`): what a surface right on the sheets would catch. Numbers and
    tilt come from the nearest crossing of `first`."""
    on = np.nan_to_num(sheets) >= 0.5
    edge = np.diff(np.pad(on, ((0, 0), (0, 0), (1, 1))).astype(np.int8), axis=2)
    i, j, start = np.nonzero(edge == 1)
    stop = np.nonzero(edge == -1)[2]
    r = b.t[0] + (start + stop - 1) / 2 * b.step
    ray = i * on.shape[1] + j
    out = np.where(np.r_[ray[1:] == ray[:-1], np.zeros(min(len(r), 1), bool)], np.r_[r[1:], r[:1]] - r, np.nan)
    inn = np.r_[r[:0], [np.nan] * min(len(r), 1), out[:-1]]
    ok = np.isfinite(inn) & np.isfinite(out)
    c = dict(w=np.zeros(len(r), int), i=i, j=j, r=r, inn=inn, out=out, cos=np.full(len(r), np.nan))
    return by_place({k: v[ok] for k, v in c.items()}, first, b)


def strokes(ink: np.ndarray, s: Settings = Settings()) -> np.ndarray:
    """1 at the step of a ray where a stroke is strongest, else 0."""
    v = gaussian_filter1d(np.nan_to_num(ink), 10.0 / s.step_um, axis=2)
    top = (v >= s.floor) & (v == maximum_filter1d(v, 2 * int(s.apart_um / s.step_um) + 1, axis=2))
    top[..., 1:] &= ~top[..., :-1]
    return top.astype(np.float32)


class Profiles:
    """The ink on all rays of a cube (from `along`), added up from the axis outwards, so that the amount between any two distances is one subtraction."""

    def __init__(self, ink: np.ndarray, b: Bundle, s: Settings = Settings()):
        self.b, ok = b, np.isfinite(ink)
        self.any = ok.any(2)
        self.first, self.last = b.t[ok.argmax(2)], b.t[ok.shape[2] - 1 - ok[..., ::-1].argmax(2)]
        ink = np.nan_to_num(ink)
        parts = dict(ink=np.where(ink >= s.floor, ink, 0) * s.step_um, strokes=strokes(ink, s))
        self.total = {k: np.pad(np.cumsum(v, 2, dtype=np.float64), ((0, 0), (0, 0), (1, 0))) for k, v in parts.items()}
        self.drawn = maximum_filter1d(ink, 2 * int(round(s.render_um / s.step_um)) + 1, axis=2) >= s.rendered_ink

    def upto(self, kind, i, j, x):
        """Amount on ray (i, j) from the axis to the distances x [n, k]."""
        v, b = self.total[kind], self.b
        u = np.clip((x - b.t[0]) / b.step + 0.5, 0, v.shape[2] - 1.001)
        k = u.astype(int)
        a = v[i[:, None], j[:, None], k]
        return a + (u - k) * (v[i[:, None], j[:, None], k + 1] - a)


def inside(p: Profiles, c: dict, s: Settings = Settings()) -> dict:
    """The crossings whose whole stretch, and the layer at every shift, lies in the cube; with `cm2`, the area that belongs to each, and `front`, the
    same seen from the axis."""
    b, i, j = p.b, c["i"], c["j"]
    lay = np.array(s.layer)[None] / s.voxel_um / c["cos"][:, None]
    keep = p.any[i, j] & (c["r"] - c["inn"] / 2 + np.minimum(lay[:, 0], 0) >= p.first[i, j]) & (c["r"] + c["out"] / 2 + np.maximum(lay[:, -1], 0) <= p.last[i, j])
    c = {k: v[keep] for k, v in c.items()}
    front = (b.angles[1] - b.angles[0]) * c["r"] * (b.zs[1] - b.zs[0]) * (s.voxel_um * 1e-4) ** 2
    return c | dict(front=front, cm2=front / c["cos"])


def moved(c: dict) -> np.ndarray:
    """Distances from the axis of the surface moved by SHIFTS: [crossings, 5]."""
    return np.stack([c["r"] + d * np.where(d < 0, c["inn"], c["out"]) for d in SHIFTS], 1)


def tally(p: Profiles, c: dict, s: Settings = Settings()) -> dict:
    """Sums for every winding among the crossings c: ink and strokes on its stretches (all, caught at the five shifts, curve), area in cm2, area drawn by
    the team's way of rendering. Ink is in um of full strength times cm2, strokes in cm2."""
    c, res = inside(p, c, s), {}
    i, j, r, w = c["i"], c["j"], c["r"], c["w"]
    f = np.linspace(-0.5, 0.5, s.bins + 1)
    edges = r[:, None] + f * np.where(f[None] < 0, c["inn"][:, None], c["out"][:, None])
    lay, at = np.array(s.layer)[None] / s.voxel_um / c["cos"][:, None], moved(c)
    parts = {}
    for kind in KINDS:
        curve = np.diff(p.upto(kind, i, j, edges), axis=1)
        caught = p.upto(kind, i, j, at + lay[:, 1:]) - p.upto(kind, i, j, at + lay[:, :1])
        parts[kind] = np.c_[curve.sum(1), caught, curve] * c["front"][:, None]
    drawn = p.drawn[i, j, np.clip(np.round((r - p.b.t[0]) / p.b.step).astype(int), 0, len(p.b.t) - 1)]
    gap = (c["inn"] + c["out"]) / 2 * c["cos"] * s.voxel_um
    for q in np.unique(w):
        k = w == q
        res[int(q)] = dict(cm2=float(c["cm2"][k].sum()), gap_um=float(np.median(gap[k])), drawn=float((drawn[k] * c["cm2"][k]).sum()))
        for kind, v in parts.items():
            v = v[k].sum(0)
            res[int(q)][kind] = dict(all=float(v[0]), caught=v[1:6].tolist(), curve=np.round(v[6:], 7).tolist())
    return res


def find_axis(surface, bins: int = 60) -> np.ndarray:
    """Middle of the innermost windings by height: [n, 3] with z, y, x."""
    p = np.concatenate([np.moveaxis(np.asarray(surface.grid(w)), 0, -1).reshape(-1, 3) for w in surface.windings()[:3]]).astype(np.float64)
    p = p[np.isfinite(p).all(1)]
    edges = np.linspace(p[:, 0].min(), p[:, 0].max() + 1e-3, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        q = p[(p[:, 0] >= lo) & (p[:, 0] < hi)]
        if len(q) < 24:
            continue
        c = q[:, 1:].mean(0)
        for _ in range(4):                                        # every direction counts the same, however dense its points are
            k = ((np.arctan2(q[:, 1] - c[0], q[:, 2] - c[1]) / (2 * np.pi) % 1) * 24).astype(int)
            n = np.bincount(k, minlength=24)
            c = (np.stack([np.bincount(k, q[:, a], 24) for a in (1, 2)], 1)[n > 0] / n[n > 0, None]).mean(0)
        out.append((0.5 * (lo + hi), *c))
    return np.array(out)


def pick_cubes(surface, number: int, windings, seed: int = 1, s: Settings = Settings(), tries: int = 60) -> list[tuple]:
    """Corners (z, y, x) of random cubes that the given windings pass through, every cm2 of them equally likely."""
    rng = np.random.default_rng((seed, int(windings[0])))
    ids = [w for w in surface.windings() if windings[0] <= w <= windings[1]]
    size = np.array([np.isfinite(np.asarray(surface.grid(w)[0])).sum() for w in ids], float)
    got: dict[tuple, None] = {}
    for _ in range(number * tries if size.sum() else 0):
        g = surface.grid(ids[rng.choice(len(ids), p=size / size.sum())])
        p = np.array(g[:, rng.integers(g.shape[1]), rng.integers(g.shape[2])], float)
        if np.isfinite(p).all() and (p >= 0).all():
            got[tuple(int(v) * s.cube for v in (p + 0.5) // s.cube)] = None
        if len(got) >= number:
            break
    return list(got)


def shares(caught: np.ndarray, total: np.ndarray, idx=None) -> tuple:
    """caught [cubes, 5], total [cubes]: share at every shift; chance, which is what a surface lying anywhere between its neighbours would catch: the mean of
    the four places 0, 1/4, 1/2 and 3/4 of the way (-1/2 and +1/2 are the same place); share at zero over chance; idx picks cubes."""
    idx = np.arange(len(total)) if idx is None else idx
    s = caught[idx].sum(-2) / np.maximum(total[idx].sum(-1), 1e-12)[..., None]
    chance = (0.5 * (s[..., 0] + s[..., 4]) + s[..., 1] + s[..., 2] + s[..., 3]) / 4
    return s, chance, s[..., 2] / np.maximum(chance, 1e-12)


def bands(cubes, edges, kind: str = "ink", sheets=None, draws: int = 2000, seed: int = 0) -> list[dict]:
    """One row per band of windings from a list of `tally` results: share caught, chance level, their ratio, each with its 95% range over cubes.
    With the results of the predicted sheets in the same cubes also `reached`: how far the surface gets on the way from chance to them."""
    rng, rows = np.random.default_rng(seed), []

    def sums(cells):
        return np.array([np.sum([x[kind]["caught"] for x in v], 0) if v else np.zeros(5) for v in cells]), np.array([sum(x[kind]["all"] for x in v) for v in cells])

    for lo, hi in edges:
        cells = [[x for w, x in q.items() if lo <= int(w) <= hi] for q in cubes]
        use = [n for n, v in enumerate(cells) if v]
        if not use:
            continue
        cells = [cells[n] for n in use]
        flat = [x for v in cells for x in v]
        cm2, curve = sum(x["cm2"] for x in flat), np.sum([x[kind]["curve"] for x in flat], 0)
        got, pick = sums(cells), rng.integers(0, len(cells), (draws, len(cells)))
        (s, chance, peak), (bs, bc, bp) = shares(*got), shares(*got, pick)
        q = lambda x: np.quantile(x, [0.025, 0.975]).round(4).tolist()  # noqa: E731
        row = dict(windings=[lo, hi], kind=kind, cubes=len(cells), cm2=round(cm2, 1), gap_um=round(float(np.average([x["gap_um"] for x in flat], weights=[x["cm2"] for x in flat])), 1),
                   caught=round(float(s[2]), 4), caught_range=q(bs[:, 2]), moved=dict(zip([str(d) for d in SHIFTS], s.round(4).tolist())), chance=round(float(chance), 4),
                   peak=round(float(peak), 3), peak_range=q(bp), per_cm2=round(float(got[1].sum() / cm2), 3),
                   curve=(curve / max(curve.sum(), 1e-12) * len(curve)).round(3).tolist(), drawn=round(sum(x["drawn"] for x in flat) / cm2, 4))
        if sheets is not None:
            ref = sums([[x for w, x in sheets[n].items() if lo <= int(w) <= hi] for n in use])
            (t, c, _), (bt, bd, _) = shares(*ref), shares(*ref, pick)
            row |= dict(reached=round(float((s[2] - chance) / (t[2] - c)), 3), reached_range=q((bs[:, 2] - bc) / (bt[:, 2] - bd)))
        rows.append(row)
    return rows


def difference(one, other, edges, kind: str = "ink", draws: int = 2000, seed: int = 0) -> list[dict]:
    """Caught / chance of `other` minus that of `one`, with its 95% range over cubes. Give it the results at the places both have (`shared_places`)."""
    rng, rows = np.random.default_rng(seed), []
    for lo, hi in edges:
        both = []
        for cubes in (one, other):
            cells = [[x[kind] for w, x in q.items() if lo <= int(w) <= hi] for q in cubes]
            both.append((np.array([np.sum([x["caught"] for x in v], 0) if v else np.zeros(5) for v in cells]), np.array([sum(x["all"] for x in v) for v in cells])))
        use = np.flatnonzero((both[0][1] > 0) | (both[1][1] > 0))
        if len(use):
            idx = use[rng.integers(0, len(use), (draws, len(use)))]
            d = shares(*both[1], idx)[2] - shares(*both[0], idx)[2]
            rows.append(dict(windings=[lo, hi], kind=kind, cubes=len(use), more=round(float(shares(*both[1])[2] - shares(*both[0])[2]), 3), range=np.quantile(d, [0.025, 0.975]).round(3).tolist()))
    return rows


def table(rows) -> str:
    """The rows of `bands` as plain text."""
    out = ["windings         cubes    cm2  gap um | caught  range          chance | caught / chance   range    | of the sheets' lead  range   | moved by -1/2  -1/4   +1/4   +1/2 | drawn ink"]
    for r in rows:
        m, lead = r["moved"], ""
        if "reached" in r:
            lead = f"{100*r['reached']:10.0f}%  {100*r['reached_range'][0]:8.0f}-{100*r['reached_range'][1]:.0f}%"
        out.append(f"{r['windings'][0]:3d}-{r['windings'][1]:<3d} {r['kind']:8s} {r['cubes']:5d} {r['cm2']:6.1f} {r['gap_um']:7.0f} | {100*r['caught']:5.1f}%  {100*r['caught_range'][0]:4.1f}-{100*r['caught_range'][1]:4.1f}%  {100*r['chance']:6.1f}% |"
                   f" {r['peak']:8.2f}      {r['peak_range'][0]:5.2f}-{r['peak_range'][1]:5.2f}  | {lead:28s} | {100*m['-0.5']:9.1f}% {100*m['-0.25']:5.1f}% {100*m['0.25']:5.1f}% {100*m['0.5']:5.1f}% | {100*r['drawn']:5.1f}%")
    return "\n".join(out)
