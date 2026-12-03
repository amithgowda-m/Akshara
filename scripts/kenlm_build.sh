#!/usr/bin/env bash
# Build full-corpus word 4-gram and character 6-gram KenLM models (PRD step 11).
# Requires KenLM CLI tools (`lmplz`, `build_binary`, `query`) on PATH.
#   bash scripts/kenlm_build.sh [train.txt] [heldout.txt] [models/lm/kenlm]
set -euo pipefail

TRAIN="${1:-data/final/train.txt}"
HELDOUT="${2:-data/final/heldout.txt}"
OUT_DIR="${3:-models/lm/kenlm}"
mkdir -p "$OUT_DIR"

if ! command -v lmplz >/dev/null 2>&1; then
  echo "KenLM binaries (lmplz/build_binary/query) not found on PATH." >&2
  echo "Use Python fallback: python -m src.models.lm.ngram --unit char --max-n 6 --max-tokens 0" >&2
  exit 1
fi

# Word 4-gram (modified Kneser-Ney)
lmplz -o 4 -S 40% --discount_fallback < "$TRAIN" > "$OUT_DIR/word_4gram.arpa"
build_binary "$OUT_DIR/word_4gram.arpa" "$OUT_DIR/word_4gram.klm"
query "$OUT_DIR/word_4gram.klm" < "$HELDOUT" | tail -n 5 > "$OUT_DIR/word_4gram_eval.txt"

# Space-separated character stream for character 6-gram
python - "$TRAIN" "$OUT_DIR/train.chars.txt" <<'PYEOF'
import sys
from src.common.io_utils import read_lines, open_out
with open_out(sys.argv[2]) as f:
    for line in read_lines(sys.argv[1]):
        s = line.strip()
        if s:
            f.write(" ".join("<sp>" if c == " " else c for c in s) + "\n")
PYEOF

lmplz -o 6 -S 40% --discount_fallback < "$OUT_DIR/train.chars.txt" > "$OUT_DIR/char_6gram.arpa"
build_binary "$OUT_DIR/char_6gram.arpa" "$OUT_DIR/char_6gram.klm"
python - "$HELDOUT" "$OUT_DIR/heldout.chars.txt" <<'PYEOF'
import sys
from src.common.io_utils import read_lines, open_out
with open_out(sys.argv[2]) as f:
    for line in read_lines(sys.argv[1]):
        s = line.strip()
        if s:
            f.write(" ".join("<sp>" if c == " " else c for c in s) + "\n")
PYEOF
query "$OUT_DIR/char_6gram.klm" < "$OUT_DIR/heldout.chars.txt" | tail -n 5 > "$OUT_DIR/char_6gram_eval.txt"
echo "Built KenLM word 4-gram and char 6-gram in $OUT_DIR"
