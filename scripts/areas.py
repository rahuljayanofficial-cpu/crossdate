"""How much papyrus do two unrollings cover? One line from the windings.csv of both, to stand above every table that compares them.

    python scripts/areas.py out/published out/ours
"""
import csv
import sys
from pathlib import Path


def area(folder):
    """First and last winding, and cm2 of all of them"""
    with open(Path(folder, "windings.csv"), newline="", encoding="utf-8") as f:
        rows = [(int(r["winding"]), float(r["area_cm2"])) for r in csv.DictReader(f)]
    return min(rows)[0], max(rows)[0], sum(a for _, a in rows)


if __name__ == "__main__":
    print("   ".join(f"{Path(p).name}: {'%d to %d, %.1f cm2' % area(p)}" for p in sys.argv[1:]))
