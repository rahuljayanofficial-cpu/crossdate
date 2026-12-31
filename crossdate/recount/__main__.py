"""python -m crossdate.recount m7 | read | count | check | agree | cost      (see `python -m crossdate.recount <command> --help`)"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import rays as R
from .sources import describe, open_volumes


def _all_rays(a) -> dict:
    """Published rays whose seed lies in the heights, and new ones if an unrolling is given."""
    e = describe(a.scroll)
    d = R.published(e["rays"], None, a.first or e["first"])
    z = d["ray_origin_zyx"][:, 0] + 192 * d["ray_step_zyx"][:, 0]
    keep = (z >= a.heights[0]) & (z < a.heights[1])
    d = {k: d[k][keep] for k in ("ray_origin_zyx", "ray_step_zyx", "seed_winding", "official_ray")}
    if a.new:
        from ..surface import Surface
        from .seeds import on_surface
        n = on_surface(Surface.load(a.new), a.new_turns, heights=a.heights)
        print(f"{len(n['official_ray'])} new rays on the turns {a.new_turns}")
        d = {k: np.concatenate([d[k], n[k]]) for k in d}
    return d


def _peak() -> str:
    """The most memory that this process and the cards have used so far."""
    import torch
    parts = [f"card {i} {torch.cuda.max_memory_allocated(i) / 2**30:.1f} GB" for i in range(torch.cuda.device_count())]
    try:
        import resource
        parts.insert(0, f"process {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB")     # Linux gives KB
    except ImportError:                                     # Windows
        pass
    return "peak memory: " + (", ".join(parts) or "unknown")


def _read(a) -> int:
    from . import network
    from .collect import Along, table
    from .sweep import Sweep
    import torch
    start = time.time()
    Path(a.out).mkdir(parents=True, exist_ok=True)

    def say(text):
        print(text, flush=True)
        with open(Path(a.out, "log.txt"), "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%d %b %H:%M:%S', time.gmtime())} UTC  {text}\n")

    along = Along(a.out, a.count_every, a.go_on or [], say) if a.count_every is not None else None
    s = Sweep(_all_rays(a), open_volumes(describe(a.scroll)), [], a.out, stride=a.stride, cover=a.cover, go_on=a.go_on, layers=a.layers,
              keep=a.keep_cubes, after=along, say=say)
    if s.next < len(s.layers):                              # the plan and the earlier state fit; now the network, once per card
        cards = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
        s.networks = [network.load(c, a.weights) for c in cards]
        say(f"v3 is loaded on {cards} after {time.time() - start:.0f} s")
    s.hours = None if a.hours is None else a.hours - (s.start - start) / 3600
    say("everything is read" if s.run() else f"time is up; go on with --go-on {a.out}")
    say(_peak())
    if along:
        try:
            e = describe(a.scroll)
            say(table(along.last(R.published(e["rays"], None, a.first or e["first"]), 600 / e["voxel_um"], a.jobs)))
        except Exception:                                   # what is read stays; `count` can be run again on any machine
            say(traceback.format_exc())
    return 0


def _cost(a) -> int:
    from .sweep import plan
    d = _all_rays(a)
    for stride in a.strides:
        layers = plan(d["ray_origin_zyx"], d["ray_step_zyx"], side=192, stride=stride, samples=384, cover=a.cover)
        n = np.cumsum([len(c) for _, c in layers])
        print(f"stride {stride}: {n[-1]} cubes for {len(d['official_ray'])} rays, about {n[-1] * a.seconds / 3600:.1f} hours")
        if a.shares > 1:
            top = [z + 96 + stride / 2 for z, _ in layers]                                      # upper end of a layer's own block
            cuts = [a.heights[0], *(round(float(np.interp(n[-1] * i / a.shares, n, top))) for i in range(1, a.shares)), a.heights[1]]
            print(f"  {a.shares} equal shares: " + ", ".join(f"--heights {p:g} {q:g}" for p, q in zip(cuts, cuts[1:])))
    return 0


def _count(a) -> int:
    from .collect import collect, table
    e = describe(a.scroll)
    old = R.published(e["rays"], None, a.first or e["first"]) if a.compare else None
    print(table(collect(a.folders, a.out, gap=a.gap_mm * 1000 / e["voxel_um"], heights=a.heights, old=old, jobs=a.jobs,
                        tidy=a.tidy)))
    return 0


def _m7(a) -> int:
    from . import m7
    from .volume import Volume
    e, start = describe(a.scroll), time.time()
    say = lambda text: print(f"[{time.time() - start:7.0f} s] {text}", flush=True)
    d = R.published(e["rays"], a.heights, a.first or e["first"])
    say(f"{len(d['official_ray']):,} published rays")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    until, volumes = None if a.hours is None else start + 3600 * a.hours, (Volume(e["sheets"], 400, yes_no=True), Volume(e["wave"], 1000))

    def counted(rays, name="", stop=None):
        found = m7.count(rays, *volumes, a.threads, out.with_suffix(f"{name}.state.npz"), say, until, stop)
        if found is None:
            say("the time is up. The same command goes on from here")
        elif stop is not None:
            found, gone = m7.without_the_rest(found, behind)
            say(f"{gone:,} sheets more than {m7.BEHIND} voxels behind the last one of the papyrus are left out")
        return found

    if a.end:
        from ..export.turns import paper_end
        outside, behind = paper_end(a.end, a.axis), paper_end(a.end, a.axis, error=m7.BEHIND)
    found = R.read(a.old) if a.old else counted(d)
    if found and a.longer:
        rays, stop = m7.up_to_the_edge(d, outside, a.longer)
        say(f"{len(stop):,} of them end less than {a.longer} voxels below the edge and go on up to it")
        more = counted(rays, ".longer", stop)
        found = more and m7.go_on(found, more)
    if found and a.new:
        from ..surface import Surface
        from .seeds import at_the_edge
        rays = at_the_edge(Surface.load(a.new), outside, m7.SAMPLES, heights=a.heights)
        say(f"{len(rays['official_ray']):,} new rays end at the edge")
        more = counted(rays, ".new", np.full(len(rays["official_ray"]), m7.SAMPLES))
        found = more and R.together(found, more)
    if not found:
        return 3
    R.write(out, found, least=m7.RULE.steps + 1)
    say(f"{len(found['official_ray']):,} pieces with {len(found['crossing_t']):,} sheets, on {len(np.unique(found['official_ray'])):,} rays")
    return 0


def _check(a) -> int:
    d = R.read(a.file)
    bad = R.faults(d, a.least)
    n = np.diff(d["crossing_offsets"])
    new = f"; {int((d['official_ray'] < 0).sum())} new rays" if "official_ray" in d else ""
    print(f"{len(n)} rays, {len(d['crossing_t'])} crossings, {np.median(n) if len(n) else 0:.0f} a ray{new}")
    print("\n".join(bad) if bad else "every rule is kept")
    return int(bool(bad))


def _agree(a) -> int:
    from .agree import contradictions, table
    if a.file:
        d = R.read(a.file)
    else:
        e = describe(a.scroll)
        d = R.published(e["rays"], a.heights, a.first or e["first"])
    print("Pairs of rays side by side, by the steps they have in common, and how many of them contradict each other")
    print(table(contradictions(d)))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="crossdate.recount", description="Count the sheets along winding rays again.")
    sub = p.add_subparsers(required=True)

    def add(name, run, text):
        q = sub.add_parser(name, help=text, description=text)
        q.set_defaults(run=run)
        q.add_argument("--scroll", default="PHercParis4", help="a name from sources.py or a JSON file with the same entries")
        q.add_argument("--first", type=int, help="first turn whose rays are taken (default: the scroll's)")
        return q

    def ways(q):
        q.add_argument("--heights", type=float, nargs=2, required=True, metavar=("FROM", "TO"), help="z in voxels; a ray belongs to the height of its seed")
        q.add_argument("--new", help="an unrolling (folder of tifxyz folders or .npz): new rays on some of its turns")
        q.add_argument("--new-turns", type=int, nargs="*", default=[66, 80, 94, 108, 122])
        q.add_argument("--cover", type=float, default=0.985, help="share of all places along the rays that the cubes have to hold")

    q = add("m7", _m7, "Count the sheets along the published rays on the surface prediction m7 (no card). The same command goes on where it stopped.")
    q.add_argument("--heights", type=float, nargs=2, metavar=("FROM", "TO"), help="only rays that touch these heights, z in voxels")
    q.add_argument("--out", required=True, help="the ray file to write (.npz)")
    q.add_argument("--hours", type=float, help="stop then, and keep what is there")
    q.add_argument("--threads", type=int, default=4)
    q.add_argument("--longer", type=int, metavar="VOXELS", help="rays that end less than so many voxels below the edge of the papyrus go on up to it (with --end)")
    q.add_argument("--new", metavar="SURFACE", help="an unrolling (folder of tifxyz folders or .npz): new rays that end at the edge, one for every 32 x 32 voxels "
                                                    "of the outline (with --end)")
    q.add_argument("--end", metavar="FILE", help="where the papyrus ends, an .npz with the radius of the last sheet, see crossdate.export.turns.paper_end")
    q.add_argument("--axis", metavar="FILE", help="villa's umbilicus.json, for --end")
    q.add_argument("--old", metavar="FILE", help="the ray file that this command has written without --longer and --new, so that this part isn't counted again")
    q = add("read", _read, "Read v3, m7 and the lasagna cosine along the rays (graphics card). Can be stopped and gone on with.")
    ways(q)
    q.add_argument("--out", required=True)
    q.add_argument("--go-on", nargs="*", help="folders of earlier runs with the same settings; goes on where the farthest one stopped")
    q.add_argument("--hours", type=float, help="stop after a whole layer before this time is over")
    q.add_argument("--layers", type=int, help="stop after so many layers")
    q.add_argument("--stride", type=int, default=160, help="distance of the cubes; a cube has 192 voxels")
    q.add_argument("--keep-cubes", action="store_true", help="keep v3's own answers too (a zipped zarr per layer, about 0.3 MB a cube)")
    q.add_argument("--count-every", type=float, metavar="HOURS", help="also count what was read, every so many hours and at the end, into OUT/rays; "
                   "readings that are counted are deleted")
    q.add_argument("--jobs", type=int, default=4, help="processes for the counting at the end")
    q.add_argument("--weights", help="the checkpoint, if it is already here")
    q = add("cost", _cost, "How many cubes the rays need, for several distances of the cubes.")
    ways(q)
    q.add_argument("--strides", type=int, nargs="*", default=[160, 168, 176])
    q.add_argument("--seconds", type=float, default=1.25, help="for one cube, all cards together")
    q.add_argument("--shares", type=int, default=1, help="also say how to cut the heights into so many equal shares, for runs side by side")
    q = add("count", _count, "Count what was read and write the ray files (no card).")
    q.add_argument("folders", nargs="+")
    q.add_argument("--out", required=True)
    q.add_argument("--heights", type=float, nargs=2, help="only pieces with four crossings in these heights")
    q.add_argument("--gap-mm", type=float, default=0.6, help="new rays stay where no published ray has a sure piece within this distance")
    q.add_argument("--compare", action="store_true", help="hold the counts against the published ones")
    q.add_argument("--jobs", type=int, default=1, help="processes")
    q.add_argument("--tidy", action="store_true", help="delete the readings of a layer when it is counted")
    q = add("agree", _agree, "Do neighbouring rays count the same? For a ray file, or for the published rays when none is given.")
    q.add_argument("file", nargs="?")
    q.add_argument("--heights", type=float, nargs=2, help="of the published rays")
    q = add("check", _check, "Hold a ray file against the rules of the spiral fit.")
    q.add_argument("file")
    q.add_argument("--least", type=int, default=4, help="fewest crossings of a ray")
    a = p.parse_args(argv)
    if a.run is _m7 and (a.longer or a.new) and not (a.end and a.axis):
        p.error("--longer and --new need --end and --axis")
    return a.run(a)


if __name__ == "__main__":
    sys.exit(main())
