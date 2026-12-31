#!/usr/bin/env bash
# Give every crossing the number of its turn, and say where every turn lies. Needs torch to read the checkpoint: pip install -e ".[fit]"
# Runs on processors only. It can be stopped, and the same command goes on.
# TEST_VERSION=1 bash scripts/3_turns.sh makes the test version. It takes over what both have in common.
source "$(dirname "$0")/settings.sh"
v3=(--v3)
[ -n "$NO_V3" ] || v3+=("$OUT/readings" "$OUT/rays")
"$PYTHON" -m crossdate.number solve "$DATA/generation19.ckpt" "$DATA/umbilicus.json" "$OUT/rays/rays_m7.npz" --out "$MADE/number" \
  --pieces "$DATA/quarter.npz" "${v3[@]}" --heights $HEIGHTS --trusted "$TRUSTED" \
  ${CHOICE:+--choice "$CHOICE"} ${TEST_VERSION:+--hold-back --share "$OUT/number"}
cp "$MADE/number/turns.npz" "$MADE/turns.npz"
