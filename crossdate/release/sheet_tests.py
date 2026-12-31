"""How often the turns of the released sheets are right, from the kept counts on hand-checked pieces.

    python -m crossdate.release.sheet_tests docs/sheet_tests.csv docs/sheet_tests_inner.csv

A test is a pair of crossings 1 to 3 cm apart on one hand-checked piece, at most 400 a piece. It is answered if both crossings have the certainty asked
for, and wrong if the count puts them another number of turns apart than the piece does. The pieces belong to the judging half; the count read here is
the one that half A alone ties. `mark` is the stricter mark of three counts and their vote, `80` a certainty of 80 or more. The file has one line for
every piece with tests: reading, heights, turns, certainty, the piece's place among the `of` pieces of its reading, tests, answered, wrong. No
coordinates. The ranges (5 to 95 %) come from drawing whole pieces again, 2,000 times. The readings:

pieces out     without every piece that touches z 12,100-13,200 or 15,000-16,100, where the mark was fitted or tried
crossings out  only the crossings at those heights left out: more pieces
seen before    z 12,100-13,200, which had been looked at

The second file has turns 15 to 57 by height, as `crossdate.release.run inner-solve` prints and writes them (read_A.json): how many of the same tests
are answered and how many of these are right; printed is how many are wrong. `sheets` says whether the released inner sheets have that height.
"""
import csv
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

DRAWS, SEED = 2000, 700


def read(path):
    """{(reading, heights, turns, certainty): (answered %, wrong %, low, high, pieces with an answer, answered tests)}"""
    rows, out, drawn = {}, {}, {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.setdefault((r["reading"], r["heights"], r["turns"], r["certainty"]), []).append([int(r[k]) for k in ("piece", "of", "pairs", "answered", "wrong")])
    for name, r in rows.items():
        piece, of, pairs, answered, wrong = np.array(r).T
        k = int(of[0])
        if k not in drawn:                                   # how often each piece of the reading comes up in every draw
            drawn[k] = np.stack([np.bincount(np.random.default_rng(SEED + i).integers(0, k, k), minlength=k) for i in range(DRAWS)]).astype(np.float32)
        w = drawn[k][:, piece]
        low, high = np.percentile(100 * (w @ wrong.astype(np.float32)) / np.maximum(w @ answered.astype(np.float32), 1), (5, 95))
        out[name] = (100 * answered.sum() / pairs.sum(), 100 * wrong.sum() / max(answered.sum(), 1), low, high, int((answered > 0).sum()), int(answered.sum()))
    return out


def one(text):
    """a figure of the file with one decimal, halves up"""
    return Decimal(text).quantize(Decimal("0.1"), ROUND_HALF_UP)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (1, 2) or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    print(f"{'reading':15}{'heights':14}{'turns':8}{'certainty':11}{'answered':>9}{'wrong':>8}   5 to 95 %      pieces   tests")
    for (reading, heights, turns, certainty), (answered, wrong, low, high, pieces, tests) in read(argv[0]).items():
        print(f"{reading:15}{heights:14}{turns:8}{certainty:11}{answered:8.1f}%{wrong:7.1f}%   {low:4.1f} to {high:4.1f}{pieces:10}{tests:8,}")
    if len(argv) == 2:
        print(f"\nturns 15 to 57 {'answered':>10}{'wrong':>8}   5 to 95 %      pieces   tests   sheets")
        with open(argv[1], newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                wrong, low, high = (100 - one(r[k]) for k in ("right", "high", "low"))
                print(f"{r['heights']:15}{one(r['answered']):>9}%{wrong:>7}%   {low:>4} to {high:>4}{r['pieces']:>10}{int(r['tests']):8,}   {r['sheets']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
