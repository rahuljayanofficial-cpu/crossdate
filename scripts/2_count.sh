#!/usr/bin/env bash
# Count the sheets along the winding rays again: on the prediction m7, and with the model v3. Both can be stopped, and the same command goes on.
source "$(dirname "$0")/settings.sh"
# The crossings that step 3 numbers. No card needed
"$PYTHON" -m crossdate.recount m7 --heights $HEIGHTS --out "$OUT/rays/rays_m7.npz"
if [ -n "$NO_V3" ]; then
  echo "NO_V3 is set: only the count on m7, no v3"
  exit
fi
# v3 along the same rays, on a graphics card: the second witness of step 3, and a stricter count that both models confirm step by step
go_on=()
[ ! -f "$OUT/readings/carry.npz" ] || go_on=(--go-on "$OUT/readings")
# --stride: a cube has 192 voxels, so neighbouring ones share 16
# --new: more rays on five turns of the published unrolling, for places that no published ray counts surely
# --keep-cubes: v3's own answers stay too, the numbering asks them which crossings lie on one sheet
"$PYTHON" -m crossdate.recount read --heights $HEIGHTS --stride 176 --new "$DATA/generation19" --keep-cubes --out "$OUT/readings" ${go_on[@]+"${go_on[@]}"}
"$PYTHON" -m crossdate.recount count "$OUT/readings" --out "$OUT/rays" --compare
"$PYTHON" -m crossdate.recount check "$OUT/rays/rays_sure.npz"              # the rules of the team's spiral fit
"$PYTHON" -m crossdate.recount agree "$OUT/rays/rays_sure.npz"              # do neighbouring rays count the same?
"$PYTHON" -m crossdate.recount agree --heights $HEIGHTS                     # the same question to the published rays
