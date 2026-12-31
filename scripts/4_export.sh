#!/usr/bin/env bash
# Carry the published mesh over to the numbered sheets: one tifxyz folder per winding.
# A sheet that was missing gives every turn outside of it a higher number, so ours run on to the last number that a ray has seen.
source "$(dirname "$0")/settings.sh"
read -r low high <<< "$HEIGHTS"
last=$("$PYTHON" -c 'import sys, numpy as np
f = np.load(sys.argv[1])
seen = f["seen"] > 0
print(int(f["first"]) + int(np.flatnonzero(seen.reshape(len(seen), -1).any(1))[-1]))' "$MADE/turns.npz")
last=${last//[^0-9]/}
ours="${PUBLISHED%-*}-$last"
"$PYTHON" -m crossdate.export "$MADE/turns.npz" "$MADE/windings" --windings "$ours" --axis "$DATA/umbilicus.json" \
  --base "$DATA/generation19" --base-fit "$DATA/generation19.ckpt" --calm "$MADE/number/calm.npz" --heights "$low-$high"
written=$(ls "$MADE/windings" | grep -o '^w[0-9]*$' | tail -1)
[ "$written" = "$(printf 'w%03d' "$last")" ] || echo "The last number that a ray has seen is $last, the last winding written is $written."

# The two sides of every comparison, both cut to the same heights: outside of them, out/windings holds the published points.
"$PYTHON" -m crossdate.export "$MADE/windings" "$MADE/ours" --heights "$low-$high" --axis "$DATA/umbilicus.json"
[ -n "${TEST_VERSION:-}" ] && [ -d "$OUT/published" ] ||          # the test version is compared with the same published windings
  "$PYTHON" -m crossdate.export "$DATA/generation19" "$OUT/published" --windings "$PUBLISHED" --heights "$low-$high" --axis "$DATA/umbilicus.json"
areas "$MADE/ours"
