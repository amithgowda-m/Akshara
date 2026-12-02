#!/usr/bin/env bash
# Format checks (PRD steps 2 and 4, section 4 formats) on every text file we produce.
#   bash scripts/check_format.sh [files...]       default: data/extracted/*.txt data/final/*.txt
# For each file: `file` output; UTF-16 / BOM / CRLF / invalid UTF-8 / non-NFC counts
# (one binary-safe Python pass: grep's CR detection proved unreliable under Git Bash);
# fixes applied in place (iconv UTF-16 -> UTF-8, BOM strip, dos2unix); then `wc -l -w -c`.
# Never run it on data/raw/: raw files are never edited.
# Output is also saved to outputs/format_check.txt (override with FORMAT_CHECK_OUT=path).
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/Scripts/python}"; [ -x "$PY" ] || PY=".venv/bin/python"; [ -x "$PY" ] || command -v python >/dev/null 2>&1 && PY=python || PY=python3
OUT="${FORMAT_CHECK_OUT:-outputs/format_check.txt}"
mkdir -p "$(dirname "$OUT")"
if [ $# -gt 0 ]; then FILES=("$@"); else
  shopt -s nullglob; FILES=(data/extracted/*.txt data/final/*.txt); fi

scan() {   # prints: utf16 bom crlf_lines invalid_utf8_lines non_nfc_lines total_lines
  "$PY" - "$1" <<'PYEOF'
import sys, unicodedata
sys.stdout.reconfigure(newline="\n")   # Windows Python would otherwise print CRLF
path = sys.argv[1]
with open(path, "rb") as f:
    head = f.read(4)
utf16 = int(head.startswith((b"\xff\xfe", b"\xfe\xff")))
bom = int(head.startswith(b"\xef\xbb\xbf"))
crlf = bad = nfc = n = 0
if not utf16:
    with open(path, "rb") as f:
        for raw in f:
            n += 1
            crlf += raw.endswith(b"\r\n")
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                bad += 1
                continue
            nfc += not unicodedata.is_normalized("NFC", line)
print(utf16, bom, crlf, bad, nfc, n)
PYEOF
}

{
echo "# Format check $(date -u +%Y-%m-%dT%H:%M:%SZ)"
for f in "${FILES[@]}"; do
  case "$f" in data/raw/*) echo "refusing to touch raw file $f"; continue;; esac
  echo
  echo "## $f"
  echo "file:          $(file -b "$f")"
  read -r utf16 bom crlf bad nfc n < <(scan "$f")
  if [ "$utf16" = 1 ]; then
    echo "fix:           UTF-16 -> UTF-8 (iconv)"
    iconv -f UTF-16 -t UTF-8 "$f" > "$f.conv" && mv "$f.conv" "$f"
    read -r utf16 bom crlf bad nfc n < <(scan "$f")
  fi
  echo "BOM:           $([ "$bom" = 1 ] && echo yes || echo no)"
  if [ "$bom" = 1 ]; then echo "fix:           removed UTF-8 BOM"; tail -c +4 "$f" > "$f.nobom" && mv "$f.nobom" "$f"; fi
  echo "CRLF lines:    $crlf of $n"
  if [ "$crlf" -gt 0 ]; then echo "fix:           dos2unix"; dos2unix -q "$f"; fi
  echo "invalid UTF-8 lines: $bad"
  echo "non-NFC lines: $nfc  (normalized later by cleaning rule 3; v0 stays raw)"
  echo "after:         $(file -b "$f")"
  echo "wc -l -w -c:   $(LC_ALL=C wc -l -w -c < "$f")"
done
} 2>&1 | tr -d '\015' | tee "$OUT"
