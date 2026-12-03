"""Rule-based Kannada sentence splitter + IndicNLP baseline (PRD step 5, section 6.1).

    python -m src.segment.segment --in FILE --out FILE [--abbr resources/kn_abbreviations.txt] [--baseline] [--dedup]
"""
import argparse
import hashlib
import re
from pathlib import Path

from ..common.io_utils import StageLog, open_out, read_lines
from ..common.kannada import KN_DIGITS, VIRAMA, akshara_len, normalize

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ABBR = ROOT / "resources" / "kn_abbreviations.txt"

_BOUNDARY_CHARS = set(".?!।॥")
_CLOSERS = set("\"'”’)]»›")
_DIGITS = set("0123456789") | {chr(c) for c in range(0x0CE6, 0x0CF0)}
_LIST_START = re.compile(rf"^\s*[0-9{KN_DIGITS}]+\.$")
_INITIAL_PART = re.compile(r"^[\u0C80-\u0CFF]+$")
_MULTI_INITIAL = re.compile(r"^(?:[\u0C80-\u0CFF]{1,4}\.){2,}$")


def load_abbreviations(path: Path | None = DEFAULT_ABBR) -> set[str]:
    if path is None or not path.exists():
        return set()
    abbrs: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                abbrs.add(s)
    return abbrs


def _is_initial_part(part: str) -> bool:
    """True for 1-akshara initials ('ಎ', 'ಡಿ') or 2-akshara halant Latin initials ('ಎಸ್', 'ಎಚ್', 'ಆರ್')."""
    if not _INITIAL_PART.match(part):
        return False
    al = akshara_len(part)
    return al == 1 or (al == 2 and part.endswith(VIRAMA))


def _is_initial_token(tok: str) -> bool:
    """True for 'ಎಚ್.ಡಿ.', 'ಎ.', or 'ಎಸ್.' (not 2-akshara words like 'ಇದೆ.')."""
    if not tok.endswith("."):
        return False
    parts = [p for p in tok.split(".") if p]
    if not parts:
        return False
    if len(parts) >= 2:
        return all(_INITIAL_PART.match(p) and 1 <= akshara_len(p) <= 2 for p in parts)
    return _is_initial_part(parts[0])


def _token_at_dot(text: str, dot_idx: int) -> tuple[int, int, str]:
    """Return (start, end_incl_dot_run, token) around dot_idx."""
    start = dot_idx
    while start > 0 and not text[start - 1].isspace() and text[start - 1] not in "\"'“‘([«‹-–—•*":
        start -= 1
    end = dot_idx + 1
    while end < len(text) and not text[end].isspace() and text[end] not in _CLOSERS:
        end += 1
    # Slice up to the dot itself, and also the full dot-token (for multi-dot abbrs)
    return start, end, text[start:end]


def _should_split_at_dot(text: str, i: int, abbrs: set[str]) -> bool:
    # 1. Ellipsis: '...' or '..'
    if (i > 0 and text[i - 1] == ".") or (i + 1 < len(text) and text[i + 1] == "."):
        return False

    # 2. Decimal / version number: digit on both sides
    if i > 0 and i + 1 < len(text) and text[i - 1] in _DIGITS and text[i + 1] in _DIGITS:
        return False

    start, end, full_tok = _token_at_dot(text, i)
    prefix_tok = text[start:i + 1]

    # 3. List numbering at line start (e.g. "1." or "೧.")
    if _LIST_START.match(text[:i + 1]):
        return False

    # 4. Abbreviation list (check full multi-dot token first, then prefix up to this dot;
    #    also strip leading digits for glued quantity+unit forms like "35ರೂ." or "5ಕೆ.ಜಿ.")
    clean_full = full_tok.rstrip("".join(_CLOSERS) + ",;:")
    prefix_no_digits = prefix_tok.lstrip("0123456789" + "".join(chr(c) for c in range(0x0CE6, 0x0CF0)))
    full_no_digits = clean_full.lstrip("0123456789" + "".join(chr(c) for c in range(0x0CE6, 0x0CF0)))
    if (
        clean_full in abbrs
        or prefix_tok in abbrs
        or (prefix_no_digits and prefix_no_digits in abbrs)
        or (full_no_digits and full_no_digits in abbrs)
    ):
        return False
    # If inside a multi-dot abbreviation before its final dot, do not split
    if i + 1 < len(text) and "." in text[i + 1:end]:
        return False

    # 5. Initials: multi-dot initial (ಎಚ್.ಡಿ.) or 1-akshara initial (ಎ.)
    if _is_initial_token(clean_full) or _is_initial_token(prefix_tok):
        return False
    # 2-akshara token ending in dot: treat as initial if preceded or followed by an initial
    # (e.g. "ಎ. ಆರ್. ರೆಹಮಾನ್" or "ಎಚ್. ಡಿ.")
    if _INITIAL_PART.match(prefix_tok[:-1]) and akshara_len(prefix_tok[:-1]) == 2:
        prev_words = text[:start].rstrip().rsplit(None, 1)
        prev_tok = prev_words[-1].rstrip("".join(_CLOSERS)) if prev_words else ""
        rest = text[i + 1:].lstrip()
        next_tok = rest.split(None, 1)[0].rstrip("".join(_CLOSERS)) if rest else ""
        if _is_initial_token(prev_tok) or _is_initial_token(next_tok):
            return False

    return True


def split_paragraph(text: str, abbrs: set[str] | None = None) -> list[str]:
    """Split one paragraph into sentences using PRD table 6.1 rules."""
    text = normalize(text)
    if not text:
        return []
    abbrs = abbrs or set()
    sents: list[str] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _BOUNDARY_CHARS:
            if ch == "." and not _should_split_at_dot(text, i, abbrs):
                i += 1
                continue
            end = i + 1
            if ch in "?!।॥":
                while end < n and text[end] in "?!।॥":
                    end += 1
            while end < n and text[end] in _CLOSERS:
                end += 1
            # Only split if there is actual text remaining in the paragraph
            sent = text[start:end].strip()
            if sent:
                sents.append(sent)
            start = end
            while start < n and text[start].isspace():
                start += 1
            i = start
            continue
        i += 1
    tail = text[start:].strip()
    if tail:
        sents.append(tail)
    return sents


def split_paragraph_baseline(text: str) -> list[str]:
    """IndicNLP sentence_tokenize baseline."""
    from indicnlp.tokenize import sentence_tokenize
    text = normalize(text)
    if not text:
        return []
    return [s.strip() for s in sentence_tokenize.sentence_split(text, lang="kn") if s.strip()]


def segment_file(inp: Path, out: Path, abbr_path: Path | None = DEFAULT_ABBR,
                 baseline: bool = False, dedup: bool = False) -> dict:
    abbrs = set() if baseline else load_abbreviations(abbr_path)
    seen: set[bytes] | None = set() if dedup else None
    tmp = out.with_name(out.name + ".tmp")
    with StageLog("segment", input=inp, output=out, baseline=baseline, dedup=dedup) as log, \
            open_out(tmp) as f:
        for line in read_lines(inp):
            if not line.strip():
                continue
            log.add(paragraphs_in=1)
            sents = split_paragraph_baseline(line) if baseline else split_paragraph(line, abbrs)
            for s in sents:
                log.add(sentences_total=1)
                if seen is not None:
                    h = hashlib.md5(s.encode("utf-8")).digest()[:8]
                    if h in seen:
                        log.add(duplicates_removed=1)
                        continue
                    seen.add(h)
                f.write(s + "\n")
                log.add(sentences_out=1)
    tmp.replace(out)
    return log.counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--abbr", type=Path, default=DEFAULT_ABBR)
    ap.add_argument("--baseline", action="store_true", help="use IndicNLP sentence_tokenize baseline")
    ap.add_argument("--dedup", action="store_true", help="drop exact duplicate sentences")
    args = ap.parse_args(argv)
    segment_file(args.inp, args.out, args.abbr, args.baseline, args.dedup)


if __name__ == "__main__":
    main()
