"""Count the sheets along the published winding rays on the surface prediction m7. It needs no graphics card.

Nine parallel lines are read for every ray: the ray itself and eight beside it, 0.15 mm apart, as in the recount with v3 (sweep.py). A sheet is a run
of m7's voxels on a line; a hole of one voxel is closed, and the middle of the run is its place. The step from one sheet of the ray to the next is
sure when both witnesses say one as well:

- **the lines beside the ray:** at least four of them pass both places, and nine in ten of these count one sheet from one to the other;
- **the lasagna cosine** makes one wave there, give or take a half.

Sure steps in a row, two at least, make a piece. At any other step the ray is cut. The sheets of a piece are numbered 0, 1, 2 ... outward.

Near the edge of the papyrus many published rays end before the last sheet. `up_to_the_edge` says how far they could go on, `count` reads them again that
far, and `go_on` puts what is new behind the old count, which stays as it is. At the edge the lines beside are asked in another way. Elsewhere a line
passes a place if it meets a sheet farther out. Behind the last sheet there is none, so the line is taken to go on by half a sheet at most: lines whose
last sheet lies a little nearer agree, and lines without that sheet object. This was tried at 9,600 places in the middle of the papyrus, heights 15,400
to 15,500, by taking away all sheets behind them. Of the last steps that are sure with everything in view 97% stay sure, and 99% of those that are sure
at such an end are sure with everything in view. Asked as elsewhere it would be 76 and 95%. A ray is read up to where the papyrus surely ends, a little
behind its last sheet as measured. What lies more than `BEHIND` voxels behind that sheet is left out (`without_the_rest`).

The rule was set on 57 lines that people had marked, all of them wholly outside of heights 14,500 to 16,600. One sure step is right there in 98.0% of
the cases (96 to 99), three to seven in a row in 96.2% (89 to 99), and 61% of all steps are sure.
"""
from __future__ import annotations

import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np

from .count import Rule, waves
from .rays import points, take, together
from .sweep import HEAD, bundle_offsets

BESIDE, SAMPLES = 16.0, 384                                    # voxels between a ray and the lines beside it; voxels of a ray that are read
RULE = Rule(steps=2)                                           # of it: beside, beside_least, wave and steps
BUNDLE = 200                                                   # so many rays that lie close together are read at once
OFTEN = 60.                                                    # seconds between two notes of how far it is
SAME = 4.                                                      # voxels: two places on a ray that lie so close together are one sheet
PAST = 40                                                      # voxels behind the end of a ray (`stop`) at which the cosine is still asked: its waves go on there
BEHIND = 9                                                     # voxels: what lies farther behind the last sheet of the papyrus than that is no sheet of it


def count(rays: dict, sheets, wave, threads: int = 4, keep=None, say=None, until: float | None = None, stop=None) -> dict | None:
    """The sure pieces of these rays (rays.py; their own crossings aren't looked at) as a ray file. sheets, wave: m7 and the cosine, volume.Volume.
    keep: a file; the pieces so far go there every `OFTEN` seconds, and a run that was cut off goes on from it. until: a time (time.time()) at which it
    stops, keeps what it has and returns None. stop: how many voxels of each ray are read, instead of `SAMPLES`; a sheet that is cut off there isn't counted"""
    origin, step = (rays[k].astype(np.float64) for k in ("ray_origin_zyx", "ray_step_zyx"))
    middle = origin + SAMPLES / 2 * step
    order = np.lexsort((middle[:, 2], middle[:, 1] // 160, middle[:, 0] // 190))
    bundles = [order[a:a + BUNDLE] for a in range(0, len(order), BUNDLE)]
    mark = zlib.crc32(f"{sheets.address} {wave.address} {BUNDLE}".encode())
    for v in (rays["ray_origin_zyx"], rays["ray_step_zyx"], *([] if stop is None else [stop])):
        mark = zlib.crc32(v.tobytes(), mark)
    found, done = [np.zeros(0, k) for k in (np.int64, np.int64, np.float32)], 0                             # ray, sheets of the piece, places
    if keep is not None and Path(keep).exists():
        with np.load(keep) as f:
            if int(f["mark"]) == mark:
                found, done = [f[k] for k in ("ray", "many", "t")], int(f["done"])

    def one(b):
        ray, many, t = _count(origin[b], step[b], sheets, wave, None if stop is None else stop[b])
        return b[ray], many, t

    noted = time.time()
    with ThreadPoolExecutor(threads) as pool:
        for a in range(done, len(bundles), 4 * threads):
            new = list(pool.map(one, bundles[a:a + 4 * threads]))
            found, done = [np.concatenate([v, *n]) for v, *n in zip(found, *new)], min(a + 4 * threads, len(bundles))
            over = until is not None and time.time() > until and done < len(bundles)
            if time.time() - noted < OFTEN and done < len(bundles) and not over:
                continue
            noted = time.time()
            if keep is not None:
                part = Path(keep).with_suffix(".new.npz")
                np.savez(part, **dict(zip(("ray", "many", "t"), found)), done=done, mark=mark)
                os.replace(part, keep)
            if say:
                say(f"{done:,} of {len(bundles):,} bundles of rays counted, {len(found[0]):,} sure pieces so far")
            if over:
                return None
    return _file(rays, *found)


def _file(rays, ray, many, t) -> dict:
    """Pieces in any order -> a ray file in the order of the rays, and outward along each"""
    start = np.cumsum(many) - many
    order = np.lexsort((t[start], ray))
    ray, many, start = ray[order], many[order], start[order]
    ends = np.r_[0, np.cumsum(many)]
    level = np.arange(ends[-1]) - np.repeat(ends[:-1], many)
    return dict({k: rays[k][ray] for k in ("ray_origin_zyx", "ray_step_zyx", "seed_winding", "official_ray")}, crossing_offsets=ends,
                crossing_t=t[np.repeat(start, many) + level], crossing_level=level, ray_confidence=np.ones(len(ray)))


def up_to_the_edge(rays: dict, outside, longer: int, part: int = 20_000):
    """The rays that end less than `longer` voxels below the edge of the papyrus, and how many voxels of each lie inside (`stop` of `count`).
    outside(points, None): which points lie beyond the edge, `export.turns.paper_end`"""
    origin, step = (rays[k].astype(np.float64) for k in ("ray_origin_zyx", "ray_step_zyx"))
    t, stop = np.arange(SAMPLES - 1, SAMPLES + longer + 1), np.zeros(len(origin), np.int64)
    for a in range(0, len(origin), part):
        points = origin[a:a + part, None] + t[None, :, None] * step[a:a + part, None]
        out = outside(points.reshape(-1, 3), None).reshape(points.shape[:2])
        stop[a:a + part] = np.where(~out[:, 0] & out.any(1), t[out.argmax(1)], 0)
    k = np.flatnonzero(stop > SAMPLES)
    return {name: rays[name][k] for name in HEAD}, stop[k]


def without_the_rest(found: dict, behind):
    """A count without the sheets from which on a piece lies behind the papyrus, and how many that are. behind(points, None): `export.turns.paper_end`,
    asked with `BEHIND`"""
    off = found["crossing_offsets"].astype(np.int64)
    piece, gone = np.repeat(np.arange(len(off) - 1), np.diff(off)), behind(points(found).astype(np.float64), None)
    since = np.cumsum(gone)
    left = since == np.r_[0, since][off[:-1]][piece]                                                        # nothing up to here is behind
    many = np.bincount(piece, left, len(off) - 1).astype(np.int64)
    k = np.flatnonzero(many > RULE.steps)
    c = take(off, k)[left[take(off, k)]]
    return {n: np.r_[0, np.cumsum(many[k])] if n == "crossing_offsets" else v[c if n.startswith("crossing_") else k] for n, v in found.items()}, int((~left).sum())


def go_on(old: dict, more: dict) -> dict:
    """A count, and behind it what the same rays have farther out. more: a count that reads farther (`stop`). Every old piece keeps its number, its levels
    and its places; the sheets that follow its last one go on with its levels. Pieces that begin farther out come after all old ones"""
    ray, off = old["official_ray"], old["crossing_offsets"].astype(np.int64)
    last = np.flatnonzero(np.r_[ray[1:] != ray[:-1], True])                                                 # the last piece of every ray
    last = last[np.argsort(ray[last], kind="stable")]
    k = last[np.minimum(np.searchsorted(ray[last], more["official_ray"]), len(last) - 1)]                  # for every piece of `more` the old one
    end = np.where(ray[k] == more["official_ray"], old["crossing_t"][off[k + 1] - 1], -np.inf)              #   on its ray, and the last sheet of that
    piece, t = np.repeat(np.arange(len(k)), np.diff(more["crossing_offsets"])), more["crossing_t"]
    beyond, holds_it = t > end[piece] + SAME, np.zeros(len(k), bool)
    holds_it[piece[np.abs(t - end[piece]) <= SAME]] = True
    many = np.bincount(piece, beyond, len(k)).astype(np.int64)

    follows = np.flatnonzero(beyond & holds_it[piece])                                                      # sheets behind an old piece
    behind = off[k[piece[follows]] + 1]
    level = old["crossing_level"][behind - 1] + 1 + np.arange(len(follows)) - np.searchsorted(behind, behind)
    out = dict(old, crossing_t=np.insert(old["crossing_t"], behind, t[follows]), crossing_level=np.insert(old["crossing_level"], behind, level),
               crossing_offsets=off + np.r_[0, np.cumsum(np.bincount(k[piece[follows]], minlength=len(ray)))])
    new = ~holds_it & (many > RULE.steps)
    rows = np.flatnonzero(beyond & new[piece])
    return together(out, dict({name: more[name][new] for name in (*HEAD, "ray_confidence")}, crossing_offsets=np.r_[0, np.cumsum(many[new])],
                              crossing_t=t[rows], crossing_level=more["crossing_level"][rows]))


def _count(origin, step, sheets, wave, stop=None):
    """The sure pieces of a bundle of rays: ray, how many sheets, the places of these sheets"""
    most, past = (SAMPLES, 0) if stop is None else (stop.max(), PAST)
    along = origin[:, None] + np.arange(most + past)[None, :, None] * step[:, None]
    lines = along[:, None, :most] + bundle_offsets(step, BESIDE, np.float64)[:, :, None]
    on, cosine = sheets.at(np.round(lines).astype(np.int32)) > 0, wave.at(np.round(along / 2 - .25).astype(np.int32))         # its voxels are twice as large
    if stop is not None:
        _cut(on, stop)
        end = stop[:, None] + past                                                                          # behind it no wave is made up
        cosine = np.where(np.arange(most + past) < end, cosine, np.take_along_axis(cosine, end - 1, 1))
    ray, t, beside, one = _sheets(on, stop is not None)
    i = np.flatnonzero(ray[1:] == ray[:-1])
    waved = np.full(len(ray), np.nan, np.float32)
    waved[i] = waves(cosine, ray[i], t[i], t[i + 1])
    sure = np.zeros(len(ray) + 1, bool)
    sure[i] = ((beside >= RULE.beside_least) & (one >= RULE.beside * beside) & (np.abs(np.nan_to_num(waved, nan=9.) - 1) < RULE.wave))[i]
    turn = np.diff(np.r_[0, sure.astype(np.int8)])
    first, last = np.flatnonzero(turn == 1), np.flatnonzero(turn == -1)                                     # sheets of a piece, both ends included
    k = last - first >= RULE.steps
    first, many = first[k], (last - first + 1)[k]
    own = np.repeat(first, many) + np.arange(many.sum()) - np.repeat(np.cumsum(many) - many, many)
    return ray[first], many, t[own].astype(np.float32)


@nb.njit(cache=True, nogil=True)
def _cut(on, stop):
    """Takes away what m7 shows from `stop` on, [rays], and the run that is cut off there. on [rays, lines, samples]"""
    for r in range(on.shape[0]):
        for line in range(on.shape[1]):
            k = stop[r]
            while k > 0 and (on[r, line, k - 1] or (k > 1 and on[r, line, k - 2])):
                k -= 1
            on[r, line, k:] = False


@nb.njit(cache=True, nogil=True)
def _runs(on, middle):
    """Middles of the runs of True, holes of one sample closed -> how many"""
    many, first, n = 0, -1, len(on)
    for k in range(n + 1):
        here = k < n and (on[k] or (0 < k < n - 1 and on[k - 1] and on[k + 1]))
        if here and first < 0:
            first = k
        elif not here and first >= 0:
            middle[many], many, first = (first + k - 1) / 2, many + 1, -1
    return many


@nb.njit(cache=True, nogil=True)
def _place(x, middle, many, edge):
    """Where x lies among the sheets of a line: 2.5 is half way from its sheet 2 to its sheet 3. NaN outside of them; behind the last sheet of the papyrus
    (`edge`) half a sheet farther at most"""
    if edge and x > middle[many - 1]:
        return many - 1 + min((x - middle[many - 1]) / (middle[many - 1] - middle[many - 2]), .5)
    if x < middle[0] or x > middle[many - 1]:
        return np.nan
    k = np.searchsorted(middle[:many], x, side="right") - 1
    return float(k) if x == middle[k] else 1 / (middle[k + 1] - middle[k]) * (x - middle[k]) + k


@nb.njit(cache=True, nogil=True)
def _sheets(on, edge):
    """on [rays, 9, samples]: m7 along the lines, line 4 is the ray. edge: they end where the papyrus ends. -> for every sheet of a ray, in order: the ray,
    its place, and for the step to the next sheet how many lines beside the ray pass both, and how many of these count one"""
    rays, lines, samples = on.shape
    most = samples // 2 + 1
    ray, place = np.empty(rays * most, np.int64), np.empty(rays * most)
    beside, one = np.zeros(rays * most, np.int64), np.zeros(rays * most, np.int64)
    own, other, n = np.empty(most), np.empty(most), 0
    for r in range(rays):
        many = _runs(on[r, 4], own)
        ray[n:n + many], place[n:n + many] = r, own[:many]
        for line in range(lines):
            if line == 4 or many < 2:
                continue
            m = _runs(on[r, line], other)
            if m < 2:
                continue
            before = _place(own[0], other, m, edge)
            for k in range(many - 1):
                after = _place(own[k + 1], other, m, edge)
                if not np.isnan(after - before):
                    beside[n + k] += 1
                    one[n + k] += abs(after - before - 1) < .5
                before = after
        n += many
    return ray[:n].copy(), place[:n].copy(), beside[:n].copy(), one[:n].copy()
