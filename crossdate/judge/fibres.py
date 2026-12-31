"""Does a turn keep its number along a papyrus fibre?

    python -m crossdate.judge.fibres out/number --fit generation19.ckpt --umbilicus umbilicus.json --out result.json
                                     [--fibres fibres.npz] [--leave-out names.txt] [--inner RAYS] [--up-to 57]
                                     [--bands 64,136] [--heights 11700 18946]

A fibre lies in one sheet of papyrus. So the number of its sheet, less the times that the fibre has passed angle 0, is the same from end to end. The
open spiral dataset of Scroll 1 holds 645 fibres that one person traced by hand. This judge reads every 0.5 mm which sheet lies under them, from the
crossings of the rays around, and counts where the number changes for good, per metre of fibre: by the published numbers, and by those that
`crossdate.number solve` has written into the folder out/number. Both are asked at the same places, with the same crossings. The published number of a
crossing is the whole winding next to where it lies in the published fit.

Reading a place. The crossings 0.1 to 1.7 mm around it say which sheets lie there and how far off (judge/sheets.py). A traced line wobbles by some voxels
across its sheet, so every distance is averaged over 3 mm of the line to either side. Level and upright fibres lie on the two faces of a sheet, so each
kind has a usual distance from it. A place gets the sheet that is nearest to this distance: at most 8 voxels off it, with the next sheet at least 6 voxels
off and at least twice as far. Any other place isn't read.

A lasting change. Three places in a row say one number, and the next three in a row, at most 5 mm on, say another. Some of these changes come from the
fibre or the reading: they slide over to the next sheet, and the distance from the sheet changes on the way. In the others the fibre is as far from its
sheet after the change as before it. There the number steps under a fibre that stays where it is, as it does where a sheet was missed or counted twice.
The tables give both: all lasting changes, and those where the fibre keeps its distance.

The judge's own error. Up to winding 57 every count of the turns agrees with the published numbers. What changes there is what this judge finds in right
numbers, and it stands above the comparison. The usual distances are taken there too, with the published numbers. The numbers that are judged have no
part in either. `--heights` asks about one part of the scroll's length only: the comparison and the judge's own error then count what lies between these
slices, and the usual distances still come from all heights.

Whom it favours. The published fit had these fibres among its inputs, so where they favour anybody, it is the published side.

Changes on one fibre hang together, so the 95% ranges come from drawing whole fibres again and again.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numba as nb
import numpy as np
from scipy.stats import binomtest, chi2

from ..number.crossings import BELOW_ONE, FIRST, NONE, TRUSTED, Crossings
from ..recount import rays as rayfile
from .sample_pieces import BUCKET, DATASET, fetch
from .sheets import Sheets
from .table import number, span, text

SOURCE = DATASET + "eval_fibers/"
VOTED = Path(__file__).with_name("voted.txt")
MM = 0.0096                                                                # one voxel of 9.6 um
EVERY = 4                                                                  # of the points in the files, 0.02 mm apart, every fourth is kept
STEP = 52.0                                                                # voxels from place to place along a fibre, 0.5 mm
KINDS = {"H": 1, "V": 2}                                                   # level and upright, as the files name them
WOBBLE, SEEN = 3.0, 0.5                                                    # mm of line to either side for one distance; so much of it has to see the sheet
OFF, NEXT, TWICE = 8.0, 6.0, 2.0                                           # voxels, voxels, times: see "Reading a place"
RUN, GAP = 3, 5.0                                                          # places in a row, mm: see "A lasting change"
LOOK, SLIP, THIRD = 6, 3.0, 1 / 3                                          # a fibre keeps its distance: by up to 6 places on both sides it moves at most
#                                                                            3 voxels and a third of the way to the next sheet
KNOWN = (20.0, TRUSTED)                                                    # published windings whose numbers are right
ZONES = ((57, 64), (64, 136))                                              # published windings that are compared
ALL_HEIGHTS = (-np.inf, np.inf)                                            # slices of the scan that are counted
MARGIN = 100.0                                                             # voxels above and below the crossings
DRAWS = 4000
ALL_RAYS = -(1 << 15)                                                      # of the team's: whatever turn they were drawn for


# ---- the fibres

def parse(file):
    """One file of the source -> kind, the line from the first click to the last (x, y, z in voxels of 2.4 um; in the files it runs on beyond them), and
    who traced it. None without two clicks and a line between them"""
    d = json.loads(file)
    clicks = np.array([c["position"] for c in d["control_points"]], float)
    line = np.array(d["line_points"], float).reshape(-1, 3)[::EVERY].astype(np.float32)
    if len(clicks) < 2 or not len(line):
        return None
    a, b = sorted(int(np.linalg.norm(line.astype(float) - clicks[k], axis=1).argmin()) for k in (0, -1))
    said = d.get("hv_classification") or {}
    return None if b - a < 2 else (KINDS.get(said.get("manual_tag") or said.get("automatic_tag"), 0), line[a:b + 1], d.get("username") or "not said")


def packed(files) -> dict:
    """The name of every file and what `parse` makes of it -> all fibres in a few arrays"""
    got = [(n, *p) for n, p in sorted(files, key=lambda f: f[0]) if p]
    if not got:
        raise ValueError("no traced fibres among these files")
    return dict(name=np.array([g[0] for g in got]), kind=np.array([g[1] for g in got], np.int8), traced_by=np.array([g[3] for g in got]),
                offsets=np.r_[0, np.cumsum([len(g[2]) for g in got])].astype(np.int64), line=np.concatenate([g[2] for g in got]))


def fetch_fibres(path) -> None:
    """The traced fibres of the open spiral dataset in one file. There they take 300 MB; 7 are kept"""
    names, token = [], ""
    while token is not None:
        page = fetch(f"?list-type=2&prefix={urllib.parse.quote(SOURCE)}" + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")).decode()
        names += re.findall(r"<Key>" + re.escape(SOURCE) + r"([^<]+\.json)</Key>", page)
        more = re.search(r"<NextContinuationToken>([^<]+)<", page)
        token = more and more.group(1).replace("&amp;", "&")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(16) as ex:
        got = packed(ex.map(lambda n: (n, parse(fetch(SOURCE + n))), names))
    with open(path, "wb") as f:
        np.savez_compressed(f, **got)


@dataclass
class Fibres:
    name: np.ndarray                                                       # of every fibre,
    traced_by: np.ndarray                                                  #   and who traced it
    at: np.ndarray                                                         # places 0.5 mm apart: z, y, x in voxels of 9.6 um,
    fibre: np.ndarray                                                      #   the fibre of each,
    mm: np.ndarray                                                         #   how far along it,
    kind: np.ndarray                                                       #   1 level, 2 upright, 0 not said
    line: np.ndarray                                                       # the traced line behind them, a point every 0.15 mm,
    line_fibre: np.ndarray
    line_mm: np.ndarray
    nearest: np.ndarray                                                    #   and the place next to each point
    winding: np.ndarray | None = None                                      # of every place in the published fit,
    turn: np.ndarray | None = None                                         #   0 to 1,
    passed: np.ndarray | None = None                                       #   and how often the fibre has passed angle 0 before it

    @classmethod
    def read(cls, path) -> Fibres:
        """From the file that `fetch_fibres` writes, or from a folder with the source's own .json files"""
        if Path(path).is_dir():
            f = packed((q.name, parse(q.read_bytes())) for q in Path(path).glob("*.json"))
        else:
            with np.load(path, allow_pickle=False) as z:
                f = {k: z[k] for k in z.files}
        kind, lines = f["kind"], f["line"].astype(float)
        got, n = {k: [] for k in ("at", "fibre", "mm", "kind", "line", "line_fibre", "line_mm", "nearest")}, 0
        for g, (a, b) in enumerate(zip(f["offsets"][:-1], f["offsets"][1:])):
            v = ((lines[a:b] - 1.5) / 4)[:, ::-1]                          # the middles of voxels are whole numbers at 2.4 um and at 9.6 um
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
            u, thin = np.arange(0, s[-1], STEP), s[::2]
            places = dict(at=np.stack([np.interp(u, s, v[:, k]) for k in range(3)], 1), fibre=np.full(len(u), g), mm=u * MM,
                          kind=np.full(len(u), int(kind[g])))
            line = dict(line=v[::2], line_fibre=np.full(len(thin), g), line_mm=thin * MM,
                        nearest=n + np.minimum(np.round(thin / STEP).astype(int), len(u) - 1))
            for k, x in {**places, **line}.items():
                got[k].append(x)
            n += len(u)
        return cls(f["name"], f["traced_by"], **{k: np.concatenate(v) for k, v in got.items()})

    def follow(self, fit) -> Fibres:
        """With winding, turn and passed. The plain angle about the axis is followed along the whole fibre, also where it can't be read"""
        winding, turn = fit.number(fit.to_spiral(self.at))
        middle = fit.centre(self.at[:, 0])
        angle = np.arctan2(self.at[:, 1] - middle[:, 0], self.at[:, 2] - middle[:, 1]) / (2 * np.pi)
        step = np.r_[0, np.diff(angle)]
        step -= np.round(step)
        first = np.r_[True, self.fibre[1:] != self.fibre[:-1]]
        step[first] = angle[first] % 1
        k, u = np.flatnonzero(first), np.cumsum(step)
        u -= np.repeat(u[k] - step[k], np.diff(np.r_[k, len(self.fibre)]))
        return replace(self, winding=winding, turn=turn, passed=np.round(u - turn).astype(np.int64))

    def only(self, places) -> Fibres:
        """These places (a mask) and the line next to them"""
        new, on = np.where(places, np.cumsum(places) - 1, -1), places[self.nearest]
        of_places = {k: getattr(self, k)[places] for k in ("at", "fibre", "mm", "kind", "winding", "turn", "passed") if getattr(self, k) is not None}
        return replace(self, **of_places, **{k: getattr(self, k)[on] for k in ("line", "line_fibre", "line_mm")}, nearest=new[self.nearest[on]])

    def between(self, heights) -> np.ndarray:
        """The places from one slice of the scan to another"""
        return (self.at[:, 0] >= heights[0]) & (self.at[:, 0] < heights[1])

    def beside(self, places) -> np.ndarray:
        """These places (a mask) and all that their distances are averaged over"""
        out = places.copy()
        for k in range(1, int(WOBBLE / (STEP * MM)) + 2):
            same = self.fibre[k:] == self.fibre[:-k]
            out[k:] |= places[:-k] & same
            out[:-k] |= places[k:] & same
        return out


# ---- the sheets under them

@nb.njit(cache=True, parallel=True)
def _along(fibre, mm, line_fibre, line_mm, name, away, half, most, least):
    """name, away [points of the line, sheets] -> the same for the places [m, most]: a sheet's distance is the weighted middle over the line within `half`
    mm, if at least the part `least` of that line sees it"""
    m = len(fibre)
    names, middle = np.full((m, most), NONE, np.int64), np.full((m, most), np.nan)
    begin, end = np.searchsorted(line_fibre, fibre), np.searchsorted(line_fibre, fibre + 1)
    for x in nb.prange(m):
        a = begin[x] + np.searchsorted(line_mm[begin[x]:end[x]], mm[x] - half)
        b = begin[x] + np.searchsorted(line_mm[begin[x]:end[x]], mm[x] + half + 1e-9)
        if b - a < 3:
            continue
        first, last = 1 << 30, -(1 << 30)
        for r in range(a, b):
            for k in range(name.shape[1]):
                if name[r, k] > NONE:
                    first, last = min(first, name[r, k]), max(last, name[r, k])
        c, v, w = 0, np.empty(b - a), np.empty(b - a)
        for g in range(first, last + 1):
            q, whole = 0, 0.0
            for r in range(a, b):
                u = (line_mm[r] - mm[x]) / (half + 1e-9)
                weight = (1 - abs(u) ** 3) ** 3
                whole += weight
                for k in range(name.shape[1]):
                    if name[r, k] == g:
                        v[q], w[q] = away[r, k], weight
                        q += 1
            if q == 0 or w[:q].sum() < least * whole:
                continue
            z = np.argsort(v[:q])
            so_far = np.cumsum(w[:q][z])
            if c < most:
                names[x, c], middle[x, c] = g, v[:q][z][np.searchsorted(so_far, so_far[-1] / 2)]
                c += 1
    return names, middle


def distances(f: Fibres, sheets: Sheets, numbers):
    """All sheets along the fibres by these numbers of the crossings: their numbers less the times past angle 0 [places, 24], NONE where there is no further
    one, and the distance of the fibre from each, outwards positive"""
    found, away = sheets.around(f.line, f.turn[f.nearest], numbers)
    name = np.where(found > NONE, found - f.passed[f.nearest][:, None], NONE)
    return _along(f.fibre, f.mm, f.line_fibre, f.line_mm, name, away, WOBBLE, 24, SEEN)


def usual_distances(away, kind, where) -> np.ndarray:
    """The usual distance of both kinds [not said, level, upright], voxels: the middle over the sheets nearest to it, from 0 on until it stands still"""
    out = np.full(3, np.nan)
    for k in np.unique(kind[where]):
        o, u = away[where & (kind == k)], 0.0
        o = o[np.isfinite(o).any(1)]
        for _ in range(50):
            d = np.where(np.isfinite(o), np.abs(o - u), np.inf)
            j = d.argmin(1)
            before, u = u, float(np.median(o[np.arange(len(o)), j][d[np.arange(len(o)), j] <= OFF]))
            if abs(u - before) < 1e-3:
                break
        out[k] = u
    return out


@dataclass
class Reading:
    """The sheet under every place"""
    number: np.ndarray                                                     # less the times past angle 0. NONE: not read
    off: np.ndarray                                                        # distance of the fibre from it, voxels outwards
    room: np.ndarray                                                       # from it to the nearer one of its neighbours


def read_places(name, away, usual) -> Reading:
    """What `distances` has found, and the usual distance of every place -> the sheet that each place gets"""
    i = np.arange(len(away))
    d = np.where(np.isfinite(away), np.abs(away - usual[:, None]), np.inf)
    j = d.argmin(1)
    best, others = d[i, j], d.copy()
    others[i, j] = np.inf
    second = others.min(1)
    read = np.isfinite(best) & (best <= OFF) & (second >= NEXT) & (second >= TWICE * best)
    off = np.where(np.isfinite(best), away[i, j], np.nan)
    apart = np.abs(np.where(np.isfinite(away), away, np.inf) - np.where(read, off, 0.0)[:, None])
    apart[i, apart.argmin(1)] = np.inf
    return Reading(np.where(read, name[i, j], NONE), off, apart.min(1))


# ---- where the number changes

@dataclass
class Changes:
    metres: dict[int, float] = field(default_factory=dict)                 # read, of every fibre
    lasting: list[dict] = field(default_factory=list)

    def steps(self) -> Changes:
        """Only those where the fibre keeps its distance from the sheet"""
        return Changes(self.metres, [c for c in self.lasting if c["keeps_its_distance"]])

    def _on(self, fibres):
        return np.array([self.metres.get(g, 0.0) for g in fibres]), np.array([sum(c["fibre"] == g for c in self.lasting) for g in fibres])

    def per_metre(self):
        """Lasting changes per metre, and the 95% range: the exact one for the number of fibres that have any, times the changes on such a fibre. Where
        drawing the fibres again and again gives a wider one, that; its lower end only from 10 fibres with changes on"""
        total = sum(self.metres.values())
        if total <= 0:
            return None, None
        m, n = self._on(sorted(self.metres))
        drawn = _drawn(n, m)
        have = len({c["fibre"] for c in self.lasting})
        each = len(self.lasting) / have if have else 1.0
        low, high = np.percentile(drawn, [2.5, 97.5])
        least = chi2.ppf(0.025, 2 * have) / 2 / total * each if have else 0.0
        most = chi2.ppf(0.975, 2 * have + 2) / 2 / total * each
        return float(n.sum() / m.sum()), [float(min(low, least) if have > 9 else least), float(max(high, most))]

    def more_than(self, other: Changes) -> dict | None:
        """So many changes per metre more than other numbers have on the same fibres, with the 95% range from the same draws; on how many fibres there are
        fewer and more; and how often chance alone gives such a split (sign test)"""
        if min(sum(self.metres.values()), sum(other.metres.values())) <= 0:
            return None
        fibres = sorted({*self.metres, *other.metres})
        (m, n), (m_other, n_other) = self._on(fibres), other._on(fibres)
        d = n - n_other
        fewer, more = int((d < 0).sum()), int((d > 0).sum())
        return dict(per_metre=float(n.sum() / m.sum() - n_other.sum() / m_other.sum()),
                    range=np.percentile(_drawn(n, m) - _drawn(n_other, m_other), [2.5, 97.5]).tolist(), fibres_with_fewer=fewer, fibres_with_more=more,
                    chance=float(binomtest(fewer, fewer + more).pvalue) if fewer + more else 1.0)

    def figures(self) -> dict:
        out = dict(metres=sum(self.metres.values()), fibres=len(self.metres))
        for name, c in (("all", self), ("keeps_its_distance", self.steps())):
            rate, low_high = c.per_metre()
            out[name] = dict(changes=len(c.lasting), on_fibres=len({x["fibre"] for x in c.lasting}), per_metre=rate, range=low_high)
        return out


def _drawn(changes, metres):
    """Changes per metre when whole fibres are drawn again and again. The same draws for all numbers on the same fibres"""
    r = np.random.default_rng(0).integers(0, len(metres), (DRAWS, len(metres)))
    return changes[r].sum(1) / np.maximum(metres[r].sum(1), 1e-9)


def changes(f: Fibres, r: Reading, where) -> Changes:
    """The lasting changes along the fibres, only by the places in `where` (a mask)"""
    out, ok = Changes(), where & (r.number > NONE)
    for g in np.unique(f.fibre[ok]):
        k = np.flatnonzero(ok & (f.fibre == g))
        k = k[np.argsort(f.mm[k], kind="stable")]
        gap = np.diff(f.mm[k])
        out.metres[int(g)] = float(gap[gap <= GAP].sum()) / 1000
        begin = np.r_[0, np.flatnonzero(np.diff(r.number[k])) + 1, len(k)]
        runs = [k[a:b] for a, b in zip(begin, begin[1:]) if b - a >= RUN]
        for before, after in zip(runs, runs[1:]):
            x, y = before[-1], after[0]
            if r.number[x] == r.number[y] or f.mm[y] - f.mm[x] > GAP:
                continue
            a, b = before[::-1][:LOOK], after[:LOOK]
            moved = abs(np.median(r.off[a]) - np.median(r.off[b]))
            room = min(np.median(r.room[a]), np.median(r.room[b]))
            out.lasting.append(dict(fibre=int(g), name=str(f.name[g]), mm=round(float(f.mm[x] + f.mm[y]) / 2, 1),
                                    at=f.at[x].round().astype(int).tolist(), number=int(r.number[x] + f.passed[x]),
                                    change=int(r.number[y] - r.number[x]), keeps_its_distance=bool(moved <= SLIP and moved <= THIRD * room)))
    return out


# ---- the judge

def in_scan(fit, c: Crossings, part: int = 500_000) -> np.ndarray:
    """The crossings' places in the scan, z, y, x, by the fit: its winding, turn and height say where a crossing lies"""
    out = np.empty((len(c), 3), np.float32)
    for a in range(0, len(c), part):
        out[a:a + part] = fit.surface(c.winding[a:a + part], c.turn[a:a + part], c.z[a:a + part])
    return out


def inner_crossings(rays: dict, fit, first: float = 13.0, last: float = 64.0, part: int = 400_000):
    """Place, turn and winding of the crossings between two windings, of the team's own rays, which reach the axis. A ray counts by its ends"""
    off, out = rays["crossing_offsets"], []

    def at(ray, c):
        return rays["ray_origin_zyx"][ray].astype(float) + rays["crossing_t"][c][:, None].astype(float) * rays["ray_step_zyx"][ray]

    some, use = np.flatnonzero(np.diff(off)), np.zeros(len(off) - 1, bool)
    ends = np.stack([fit.number(fit.to_spiral(at(some, c[some])))[0] for c in (off[:-1], off[1:] - 1)])
    use[some] = (ends.max(0) > first) & (ends.min(0) < last)
    ray = np.repeat(np.arange(len(use)), np.diff(off))
    c = np.flatnonzero(use[ray])
    for a in range(0, len(c), part):
        p = at(ray[c[a:a + part]], c[a:a + part])
        w, t = fit.number(fit.to_spiral(p))
        k = (w >= first) & (w < last)
        out.append((p[k].astype(np.float32), np.clip(t[k], 0, BELOW_ONE), w[k].astype(np.float32)))
    return [np.concatenate(v) for v in zip(*out)]


def own_error(f: Fibres, sheets: Sheets, published, winding, zone, known=KNOWN, heights=ALL_HEIGHTS):
    """The usual distances, and what changes in `zone` at these heights, by the published numbers where they are right"""
    inside = (winding >= known[0]) & (winding < known[1])
    around = f.beside(inside)
    near, inside, winding = f.only(around), inside[around], winding[around]
    name, away = distances(near, sheets, published)
    usual = usual_distances(away, near.kind, inside)
    return usual, changes(near, read_places(name, away, usual[near.kind]), inside & (winding >= zone[0]) & (winding < zone[1]) & near.between(heights))


def compare(f: Fibres, sheets: Sheets, numbers: dict, winding, usual, zones, leave_out=(), heights=ALL_HEIGHTS) -> dict:
    """zone -> name of the numbers -> Changes. Only crossings that have a number in all of them take part, and only fibres that aren't in `leave_out`"""
    has, use = np.logical_and.reduce([n > NONE for n in numbers.values()]), f.between(heights) & ~np.isin(f.name[f.fibre], list(leave_out))
    masks = {z: (winding >= z[0]) & (winding < z[1]) & use for z in zones}
    around, out = f.beside(np.logical_or.reduce(list(masks.values()))), {z: {} for z in zones}
    near = f.only(around)
    for name, n in numbers.items():
        reading = read_places(*distances(near, sheets, np.where(has, n, NONE)), usual[near.kind])
        for z in zones:
            out[z][name] = changes(near, reading, masks[z][around])
    return out


def judge(crossings: Crossings, ours, fit, fibres: Fibres, *, zones=ZONES, known=KNOWN, first=FIRST, leave_out=(), up_to=np.inf, inner=None,
          heights=ALL_HEIGHTS, say=print) -> dict:
    """All figures. `ours`: a number for every crossing, NONE for one without. `inner`: a ray file, see `inner_crossings`. Of a zone that reaches beyond
    `up_to` nothing is computed. `heights`: from, to; only what lies there is counted, in the zones and in the judge's own error"""
    fibres = fibres.follow(fit)
    rows = np.unique(crossings.key, return_index=True)[1]
    c, ours = crossings.take(rows), np.asarray(ours, np.int64)[rows]
    published = np.rint(c.winding).astype(np.int64)
    f = fibres.only((fibres.at[:, 0] > c.z.min() - MARGIN) & (fibres.at[:, 0] < c.z.max() + MARGIN))
    say(f"{len(np.unique(f.fibre))} fibres at the heights of the {len(c):,} crossings")
    sheets = Sheets(in_scan(fit, c), c.turn, c.winding)
    winding, _ = sheets.winding_at(f.at, f.turn, published)
    usual, error = own_error(f, sheets, published, winding, (first, known[1]), known, heights)
    if not np.isfinite(usual[1:]).any():
        raise ValueError(f"no fibre could be read at windings {known[0]:.0f} to {known[1]:.0f}, so their usual distance from a sheet isn't known")
    level, upright = (float(u) if np.isfinite(u) else None for u in usual[1:])
    say(f"usual distance from the sheet: level {number(level)}, upright {number(upright)} voxels")
    out = dict(fibres=len(fibres.name), traced_by=sorted({*map(str, fibres.traced_by)}), usual_distance=dict(level=level, upright=upright),
               own_error=[_row([first, known[1]], error, rays="the rays numbered here")])
    if heights != ALL_HEIGHTS:
        out["heights"] = list(heights)
    if inner is not None:
        place, turn, w = inner_crossings(inner, fit)
        near, sheets_, n = fibres.only((fibres.winding > 12) & (fibres.winding < 66)), Sheets(place, turn, w), np.rint(w).astype(np.int64)
        error = own_error(near, sheets_, n, sheets_.winding_at(near.at, near.turn, n)[0], known, known, heights)[1]
        out["own_error"].append(_row(known, error, rays="the team's own rays"))
    zones, out["zones"] = [z for z in zones if z[1] <= up_to], []
    if zones:
        found = compare(f, sheets, dict(published=published, ours=ours), winding, usual, zones, leave_out, heights)
        for z, by in found.items():
            r = dict(windings=list(z), **{name: dict(v.figures(), places=v.lasting) for name, v in by.items()})
            r["difference"] = dict(all=by["ours"].more_than(by["published"]), keeps_its_distance=by["ours"].steps().more_than(by["published"].steps()))
            out["zones"].append(r)
    return out


def _row(windings, found: Changes, **more) -> dict:
    return dict(windings=list(windings), **more, **found.figures(), places=found.lasting)


def show(result) -> str:
    """The figures as a table. A negative difference: fewer changes with our numbers"""
    rows = []
    for r in [*result["own_error"], *result["zones"]]:
        where = f"{r['windings'][0]:.0f} to {r['windings'][1]:.0f}" + (f", own error by {r['rays']}" if "rays" in r else "")
        before, now, more = (r, {}, {}) if "rays" in r else (r["published"], r["ours"], r["difference"])
        for key, words in (("all", "all"), ("keeps_its_distance", "fibre keeps its distance")):
            rates = [cell for q, sign in ((before, ""), (now, ""), (more, "+")) for cell in _cells(q.get(key), sign)]
            rows.append((where, words, before["fibres"], number(before["metres"]), number(now.get("metres")), *rates))
    heads = ("windings", "lasting changes", "fibres", "metres", "ours", "published", "95% range", "ours", "95% range", "difference", "95% range")
    part = ", slices {:,.0f} to {:,.0f}".format(*result["heights"]) if "heights" in result else ""
    title = (f"Lasting changes of the number along fibres traced by hand, per metre{part}. "
             "Own error: what the judge finds where the published numbers are right")
    return text(title, list(zip(heads, zip(*rows))))


def _cells(rate, sign):
    rate = rate or dict(per_metre=None, range=None)
    return number(rate["per_metre"], 1, sign), span(rate["range"], 1, 1.0)


def load_numbers(folder):
    """The crossings and their numbers from a folder of `crossdate.number solve`"""
    c = Crossings.load(Path(folder) / "crossings.npz")
    with np.load(Path(folder) / "numbers.npz") as f:
        n = f["n"]
        if len(n) != len(c) or any(k in f.files and not np.array_equal(f[k], getattr(c, k)) for k in ("ray", "level")):
            raise ValueError(f"{folder}: numbers.npz belongs to other crossings")
    return c, n


def names_in(path) -> list[str]:
    """One name to a line; what follows # is a remark"""
    return [n for n in (line.split("#")[0].strip() for line in Path(path).read_text("utf-8").splitlines()) if n]


def main(argv=None) -> None:
    from ..export import load_fit
    p = argparse.ArgumentParser(prog="python -m crossdate.judge.fibres", description="Does a turn keep its number along a papyrus fibre? "
                                "The published fit had the fibres among its inputs, so if they favour a side, it is that one.")
    p.add_argument("numbers", help="folder of `crossdate.number solve`: its crossings.npz and numbers.npz are read")
    p.add_argument("--fit", required=True, help="the published fit: the team's checkpoint, or its numbers as .npz")
    p.add_argument("--umbilicus", required=True, help="umbilicus.json of the spiral dataset")
    p.add_argument("--fibres", help="where the traced fibres are kept; fetched from the open bucket if there is no such file (default: "
                   "fibres.npz beside the umbilicus). Or a folder with the source's own .json files")
    p.add_argument("--leave-out", default=str(VOTED), metavar="FILE", help="fibres that don't take part in the comparison, one name to a line "
                   "(default: judge/voted.txt)")
    p.add_argument("--inner", metavar="RAYS", help="winding_inference of the spiral dataset, its address or a folder: gives the judge's own error "
                   "a second time, by the team's own rays, which reach the axis")
    p.add_argument("--bands", default=",".join(map(str, sorted({v for z in ZONES for v in z}))), metavar="W,W,W", help="borders of the published "
                   "windings that are compared (default %(default)s)")
    p.add_argument("--heights", type=float, nargs=2, default=ALL_HEIGHTS, metavar=("LOW", "HIGH"), help="count only what lies between these slices "
                   "of the scan (of 9.6 um), in the comparison and in the judge's own error (default: all)")
    p.add_argument("--up-to", type=float, default=np.inf, metavar="WINDING", help="compare nothing that reaches beyond this winding. With 57 only the "
                   "judge's own error is computed")
    p.add_argument("--out", help="write all numbers to this .json")
    a = p.parse_args(argv)
    if not a.heights[0] < a.heights[1]:
        p.error("--heights: LOW has to be below HIGH")
    began = time.time()

    def say(*words):
        print(f"[{time.time() - began:4.0f} s]", *words, flush=True)

    c, n = load_numbers(a.numbers)
    path = Path(a.fibres) if a.fibres else Path(a.umbilicus).with_name("fibres.npz")
    if not path.exists():
        say("fetching the traced fibres")
        fetch_fibres(path)
    traced, named, bands = Fibres.read(path), names_in(a.leave_out), [float(v) for v in a.bands.split(",")]
    leave_out = [k for k in named if k in traced.name]
    if len(leave_out) < len(named):
        say(f"{len(named) - len(leave_out)} of the {len(named)} names in {a.leave_out} aren't among the fibres")
    result = judge(c, n, load_fit(a.fit, a.umbilicus), traced, zones=list(zip(bands, bands[1:])), leave_out=leave_out, up_to=a.up_to, say=say,
                   heights=tuple(a.heights), inner=rayfile.published(a.inner, first=ALL_RAYS) if a.inner else None)
    result.update(left_out=leave_out, seconds=round(time.time() - began, 1))
    print("\n" + show(result))
    print(f"{result['fibres']} fibres, traced by hand by {', '.join(result['traced_by'])} (Vesuvius Challenge, {BUCKET}{SOURCE})")
    if leave_out:
        print(f"Left out of the comparison: {len(leave_out)} fibres ({a.leave_out})")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1), "utf-8")
        print(f"\nAll numbers in {a.out} ({result['seconds']} s)")


if __name__ == "__main__":
    main()
