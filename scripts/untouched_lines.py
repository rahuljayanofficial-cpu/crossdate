"""The numbers of the marked lines that took part in no choice, one in each row.

The rule for sure steps (crossdate/recount/count.py) was set on lines that lie wholly outside of heights 14,500 to 16,600. The lines that
reach between these heights were left alone.

    python scripts/untouched_lines.py relative_windings.json > untouched.txt
"""
import json
import sys

LOW, HIGH = 14500, 16600                      # z in voxels of 9.6 um


def untouched(path):
    with open(path, encoding="utf-8") as f:
        lines = json.load(f)["collections"]
    heights = {n: [p["p"][2] for p in line["points"].values()] for n, line in lines.items()}
    return [n for n, z in heights.items() if z and max(z) >= LOW and min(z) < HIGH]


if __name__ == "__main__":
    print("\n".join(untouched(sys.argv[1])))
