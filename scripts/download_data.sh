#!/usr/bin/env bash
# Fetch the NEMO 2023 eye-tracking data into ./data/.
#
# compiled_fixations.csv (~16 MB) is too large to commit; if a copy already exists
# in the "Preparing portfolio" folder it is copied from there. participant_info.csv
# is small and is pulled from the public GitHub raw URL (or KAGGLE_URL / a local file).
set -euo pipefail

DATA_DIR="data"
mkdir -p "$DATA_DIR"
BASE="https://raw.githubusercontent.com/AlexeyOm/eye-tracking/refs/heads/main"

# 1) Fixations: reuse a local copy if present, otherwise download.
FIX="$DATA_DIR/compiled_fixations.csv"
if [[ -f "$FIX" ]]; then
  echo "compiled_fixations.csv already present at $FIX"
elif [[ -f "$HOME/Preparing portfolio/Case Studies/Project 1/compiled_fixations.csv" ]]; then
  cp "$HOME/Preparing portfolio/Case Studies/Project 1/compiled_fixations.csv" "$FIX"
  echo "Copied compiled_fixations.csv from the local portfolio folder"
else
  curl -L --fail -o "$FIX" "$BASE/compiled_fixations.csv"
  echo "Downloaded compiled_fixations.csv"
fi

# 2) Participant info: small, pull from the public URL (or a local override).
INFO="$DATA_DIR/participant_info.csv"
if [[ -f "$INFO" ]]; then
  echo "participant_info.csv already present at $INFO"
elif [[ -n "${PARTICIPANT_INFO_URL:-}" ]]; then
  curl -L --fail -o "$INFO" "$PARTICIPANT_INFO_URL"
  echo "Downloaded participant_info.csv from $PARTICIPANT_INFO_URL"
else
  curl -L --fail -o "$INFO" "$BASE/participant_info.csv"
  echo "Downloaded participant_info.csv"
fi

echo "Data ready in $DATA_DIR/"
