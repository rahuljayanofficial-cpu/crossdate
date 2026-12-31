#!/usr/bin/env bash
# The pictures: the places come from a rule (crossdate/pictures/places.py), left the published unrolling, right the new one.
source "$(dirname "$0")/settings.sh"
"$PYTHON" -m crossdate.pictures.places "$DATA/generation19" --heights $HEIGHTS --out "$OUT/places.json"
"$PYTHON" -m crossdate.pictures.cut "$DATA/generation19" "$OUT/windings" --places "$OUT/places.json" --out "$OUT/pictures"
"$PYTHON" -m crossdate.pictures.flat "$DATA/generation19" "$OUT/windings" --places "$OUT/places.json" --out "$OUT/pictures"
# The strip counts a place without a surface as a hole. So it gets the two sides that are cut to the same heights, and these heights in mm,
# one step of the mesh inside of the cut.
mm=$(awk '{printf "%.4f %.4f", $1 * 0.0096 + 0.2, $2 * 0.0096 - 0.2}' <<< "$HEIGHTS")
"$PYTHON" -m crossdate.pictures.outer "$OUT/published" "$OUT/ours" --windings ${PUBLISHED/-/ } --heights $mm --out "$OUT/pictures/outer_half.png"
