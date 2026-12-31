"""python -m crossdate.number solve | circle | check | compare      (see `python -m crossdate.number <command> --help`)"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import fields

from .choice import evidence
from .crossings import FIRST, TRUSTED
from .prices import Prices
from .run import STEPS, Run, check, compare


def _prices(texts) -> Prices:
    names = [f.name for f in fields(Prices)]
    pairs = [t.partition("=")[::2] for t in texts]
    if any(n not in names for n, _ in pairs):
        raise SystemExit(f"--price: the names are {', '.join(names)}")
    return Prices(**{n: float(v) for n, v in pairs})


def _solve(a) -> int:
    given = {k: v for k, v in vars(a).items() if k not in ("run", "price")}
    solved = Run(**given, prices=_prices(a.price)).all()
    return int(solved and not check(a.out))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="crossdate.number", description="Give every sheet that a winding ray crosses the number of its turn.")
    sub = p.add_subparsers(required=True)

    def add(name, run, text):
        q = sub.add_parser(name, help=text, description=text)
        q.set_defaults(run=run)
        return q

    q = add("solve", _solve, "From counted rays to a table of turns for crossdate.export. What is done isn't done again: the same command goes on where it stopped.")
    q.add_argument("fit", help="the fit that the rays are put into: the team's checkpoint, or its numbers as .npz")
    q.add_argument("axis", help="villa's umbilicus.json")
    q.add_argument("rays", help="a ray file, see crossdate/recount/rays.py")
    q.add_argument("--out", required=True, help="folder for everything that is made; turns.npz is its last file")
    q.add_argument("--pieces", help="points on hand-checked pieces, from `crossdate.judge.sample_pieces --for-number`")
    q.add_argument("--hold-back", action="store_true", help="a test version: half of the pieces and some of the rays stay out and can judge it (`crossdate.judge --held-back`)")
    q.add_argument("--v3", nargs="*", default=[], metavar="FOLDER", help="what `crossdate.recount read --keep-cubes` and `count` have written")
    q.add_argument("--scroll", default="PHercParis4", help="a name from recount/sources.py or a JSON file with the same entries")
    q.add_argument("--m7", help="another address or folder of the surface prediction")
    q.add_argument("--heights", type=float, nargs=2, metavar=("FROM", "TO"), help="only rays that touch these heights, z in voxels of the scan")
    q.add_argument("--first", type=int, default=FIRST, help="first turn of the table; crossings further in are left out")
    q.add_argument("--last", type=int, help="its last turn (without it: the highest number that a crossing has)")
    q.add_argument("--trusted", type=float, default=TRUSTED, help="up to this turn the fit's own numbers are right; all others follow from them")
    q.add_argument("--price", action="append", default=[], metavar="NAME=VALUE",
                   help="another price than in number/prices.py: " + ", ".join(f"{f.name}={f.default:g}" for f in fields(Prices)))
    q.add_argument("--flat", dest="by_height", action="store_false", default=None,
                   help="the same share of missed sheets at all heights. On PHercParis4 it changes with the height otherwise (number/prices.py)")
    q.add_argument("--only-seen", action="store_true", help="a sheet more is cheap only at steps that v3 has seen")
    q.add_argument("--best-first", type=float, nargs=2, action="append", default=[], metavar=("FROM", "TO"),
                   help="solve these heights of the fit first, alone, and keep their numbers; then the rest around them. May be given again for wider heights "
                        "(`inf`: up to the top), see crossdate/number/stages.py")
    q.add_argument("--choice", metavar="FILE", help="a settings file with other prices to solve at, and which of the whole turns by which the solutions differ "
                                                     "the result has (crossdate/number/choice.py)")
    q.add_argument("--until", metavar="STEP", choices=STEPS, help=f"the last step to make, one of {', '.join(STEPS)}. Up to `v3` all steps are the same "
                                                                  "whatever the prices are")
    q.add_argument("--anew", metavar="STEP", choices=STEPS, help="make this step and all that follow anew, though they are there: after a change in the program")
    q.add_argument("--share", nargs="+", metavar="FOLDER", default=[], help="of other runs: steps that would come out the same are taken over from there")
    q.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    q = add("circle", lambda a: int(not evidence(a.folder, a.threads)), "What v3 and m7 see all the way round of every whole turn in question, next to turns "
                                                                        "whose answer is known. After `solve --choice`.")
    q.add_argument("folder", help="of `solve --choice`")
    q.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    q = add("check", lambda a: int(not check(a.folder)), "Compute the cost of a solution and its lower bound again, from graph.npz and solution.npz alone.")
    q.add_argument("folder", help="of `solve`")
    q = add("compare", lambda a: int(bool(compare(a.one, a.other))), "How many crossings have another number in another run?")
    q.add_argument("one", help="a folder of `solve`, or its numbers.npz")
    q.add_argument("other")
    a = p.parse_args(argv)
    return a.run(a)


if __name__ == "__main__":
    sys.exit(main())
