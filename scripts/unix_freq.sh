#!/usr/bin/env bash
# Unix cross-check for top 100 token frequencies (PRD step 7).
#   bash scripts/unix_freq.sh <input_file> [out_file]
set -euo pipefail

IN="${1:?usage: bash scripts/unix_freq.sh <input_file> [out_file]}"
OUT="${2:-outputs/freq_unix_top100.txt}"
mkdir -p "$(dirname "$OUT")"

tr -s '[:space:]' '\n' < "$IN" \
  | grep -v '^$' \
  | LC_ALL=C sort -S 50% \
  | uniq -c \
  | sort -rn \
  | head -n 100 > "$OUT"

echo "Wrote top 100 Unix frequencies to $OUT"
