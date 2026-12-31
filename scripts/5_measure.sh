#!/usr/bin/env bash
# The tables. Both sides lie between the same heights: the published windings, and ours from the same number to our last one.
source "$(dirname "$0")/settings.sh"
lines=(--lines "$DATA/relative_windings.json" --umbilicus "$DATA/umbilicus.json")
[ -f "$DATA/places_both.npz" ] || "$PYTHON" -m crossdate.judge.beside "${lines[@]}" --out "$DATA/places"
"$PYTHON" scripts/untouched_lines.py "$DATA/relative_windings.json" > "$OUT/untouched.txt"

# Ours is laid on sheets that the prediction m7 shows too. So the places beside the marks are judged twice, first those that m7 has no part in:
# "scan" were found in the scan alone, "both" were found in m7 and kept where the scan agrees.
for places in scan both; do
  echo "== The marked lines that took part in no choice; places beside the marks: $places"; areas
  "$PYTHON" -m crossdate.judge "$OUT/ours" --against "$OUT/published" "${lines[@]}" --beside "$DATA/places_$places.npz" \
    --only "$OUT/untouched.txt" --out "$OUT/judge_untouched_$places.json"
done
for places in scan both; do
  echo "== All marked lines; places beside the marks: $places"; areas
  "$PYTHON" -m crossdate.judge "$OUT/ours" --against "$OUT/published" "${lines[@]}" --beside "$DATA/places_$places.npz" --out "$OUT/judge_all_$places.json"
done

# The checked pieces help to number the sheets. So they are asked about the test version, and only the half of them that it hasn't seen.
echo "== The checked pieces that the test version was made without"
areas "$OUT/test/ours"
"$PYTHON" -m crossdate.judge "$OUT/test/ours" --against "$OUT/published" --umbilicus "$DATA/umbilicus.json" \
  --pieces "$DATA/pieces.npz" --held-back --out "$OUT/judge_pieces.json"
# Fibres that a person traced by hand: does a turn keep its number along them? Asked of the numbers themselves, the published ones and ours. The
# judge's own error comes out beside it, once by the rays that were numbered here and once by the team's own, which reach the axis.
echo "== Traced fibres"
"$PYTHON" -m crossdate.judge.fibres "$OUT/number" --fit "$DATA/generation19.ckpt" --umbilicus "$DATA/umbilicus.json" --fibres "$DATA/fibres.npz" \
  --inner "$SPIRAL/winding_inference" --out "$OUT/judge_fibres.json"
echo "== Ink"; areas
"$PYTHON" -m crossdate.ink "$OUT/published" --against "$OUT/ours" --bands "$PUBLISHED" --out "$OUT/ink.json"
