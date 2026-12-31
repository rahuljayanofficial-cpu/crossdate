# Shared by all steps: where things lie and what is worked on. Every value can be set from outside: HEIGHTS="15000 16100" bash scripts/3_turns.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"
DATA="${DATA:-data}"                       # what is fetched
OUT="${OUT:-out}"                          # what is made
HEIGHTS="${HEIGHTS:-7377 17611}"           # z in voxels of 9.6 um; all published rays from winding 60 outward start between these
PUBLISHED="${PUBLISHED:-64-129}"           # the published windings whose papyrus is worked on; ours begin at the same number and run to our last one
TRUSTED="${TRUSTED:-57}"                   # up to this turn the published numbers are right; all others follow from them
NO_V3="${NO_V3:-}"                         # 1: no graphics card. Step 2 counts on m7 alone, and step 3 gives the numbers without v3
CHOICE="${CHOICE:-}"                       # settings file for the whole turns in question; its form stands in crossdate/number/choice.py
BUCKET=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4
SPIRAL=$BUCKET/representations/spiral/20260411134726-spiral-dataset-20261019084150
FIT=$BUCKET/segments/20260926044226-spiral-output-generation-19/mesh/spiral-fit
MADE="$OUT${TEST_VERSION:+/test}"                  # TEST_VERSION=1 makes a test version there: numbered without half of the checked pieces, which judge it in step 5
mkdir -p "$DATA" "$MADE"
for d in "$DATA" "$OUT"; do [ -f "$d/.gitignore" ] || echo "*" > "$d/.gitignore"; done      # nothing of it goes into git

# fetch ADDRESS FILE: goes on where a broken download stopped; a finished file isn't fetched again
fetch() {
  if [ ! -f "$2" ]; then
    curl --fail --location --retry 5 --continue-at - --output "$2.part" "$1"
    mv "$2.part" "$2"
  fi
}

# areas [OURS]: the area of both sides, printed above every table
areas() { "$PYTHON" scripts/areas.py "$OUT/published" "${1:-$OUT/ours}"; }
