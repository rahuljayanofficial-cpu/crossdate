#!/usr/bin/env bash
# The published files of PHercParis4 that the later steps need. Addresses, authors and licences: docs/DATA.md
source "$(dirname "$0")/settings.sh"
fetch "$SPIRAL/umbilicus.json" "$DATA/umbilicus.json"                       # the axis of the scroll
fetch "$SPIRAL/relative_windings.json" "$DATA/relative_windings.json"       # people's marks across the sheets, for the judge only
fetch "$FIT/checkpoint_autosave.ckpt" "$DATA/generation19.ckpt"             # the fit of the published unrolling
# points on the pieces of sheet that people checked: two million for the judge, 5.9 million for the numbering. Takes 6.4 GB of memory
[ -f "$DATA/quarter.npz" ] || "$PYTHON" -m crossdate.judge.sample_pieces --out "$DATA/pieces.npz" --for-number "$DATA/quarter.npz"
[ -d "$DATA/generation19" ] || "$PYTHON" -m crossdate.judge.published september --out "$DATA/generation19"      # its mesh, one folder per winding
