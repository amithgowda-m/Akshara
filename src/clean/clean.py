"""Cleaning rules 1-11 of PRD section 5.2: data/extracted/<source>.txt -> data/interim/<source>.clean.txt

    python -m src.clean.clean --sources wiki indiccorp2 sangraha_v sangraha_u [--jobs 4]
    python -m src.clean.clean --in FILE --out FILE [--tag NAME]

Each rule is one function `line -> line | None` (None = drop the line), applied in
table order to every paragraph line. Blank lines (document breaks) pass through,
collapsed so a dropped document leaves no run of blank lines. StageLog records per
rule: lines changed, lines dropped, tokens removed, occurrences, and 5 before/after
examples. Lines over 200 words are kept but written to outputs/long_lines_<tag>.txt.
"""
import argparse
import html
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..common.io_utils import StageLog, open_out, read_lines
from ..common.kannada import ZERO_WIDTH, kannada_letter_ratio
from ..common.tokenizer import classify_tokens, kannada_words, tokenize

ROOT = Path(__file__).resolve().parents[2]
EXTRACTED = ROOT / "data" / "extracted"
INTERIM = ROOT / "data" / "interim"
OUTPUTS = ROOT / "outputs"
BOILERPLATE = ROOT / "resources" / "boilerplate_patterns.txt"

MIN_KN_RATIO = 0.8
MIN_KN_WORDS = 3
LONG_WORDS = 200
N_EXAMPLES = 5

# ---------- patterns ----------
_TAG = re.compile(r"<!--.*?-->|</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>")
_WIKI = re.compile(r"'{2,}|\[\[|\]\]|\{\{|\}\}")
_ENTITY = re.compile(r"&(?:[A-Za-z]+|#\d+|#x[0-9A-Fa-f]+);")
_ZW = re.compile(f"[{ZERO_WIDTH}]")
_CTRL = re.compile(r"[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F]")
_WS = re.compile(r"[ \t  -   　]+")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_HASHTAG = re.compile(r"(?<!\S)#[^\s#]+")
_HANDLE = re.compile(r"(?<![\w@])@\w+")
_LATIN1_LETTER = re.compile(r"[À-ÿ]")


def load_boilerplate(path: Path = BOILERPLATE) -> list[re.Pattern]:
    if not path.exists():
        return []
    pats = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.strip() and not line.lstrip().startswith("#"):
                pats.append(re.compile(line))
    return pats


# ---------- the rules (PRD table 5.2) ----------
# Each returns (new_line_or_None, occurrences).

def r01_markup(line):
    n = len(_TAG.findall(line)) + len(_WIKI.findall(line)) + len(_ENTITY.findall(line))
    if not n:
        return line, 0
    for _ in range(2):                   # double-escaped entities such as &amp;nbsp;
        line = html.unescape(line)
    line = _WIKI.sub("", _TAG.sub(" ", line))
    return line, n


def r02_bom_crlf(line):
    n = line.count("﻿") + line.count("\r")
    return (line.replace("﻿", "").replace("\r", ""), n) if n else (line, 0)


def r03_nfc(line, indic_normalizer=None):
    new = unicodedata.normalize("NFC", line)
    if indic_normalizer is not None:
        new = indic_normalizer.normalize(new)
    return new, int(new != line)


def _after_removal(line):
    """Removing an invisible or control character can join two halves of a vowel sign
    (U+0CC6 + U+0CC2 = ೊ) or complete a tag like "<​count>". Re-apply NFC and the tag
    strip so rule order cannot leave them behind (found as 4 non-NFC lines in v1)."""
    line = unicodedata.normalize("NFC", line)
    return _TAG.sub(" ", line) if "<" in line else line


def r04_zero_width(line):
    n = len(_ZW.findall(line))
    return (_after_removal(_ZW.sub("", line)), n) if n else (line, 0)


def r05_control_space(line):
    n = len(_CTRL.findall(line))
    new = _CTRL.sub("", line)
    if n:
        new = _after_removal(new)
    new = _WS.sub(" ", new).strip()
    return new, n + int(new != line and not n)


def r06_urls(line):
    n = 0
    for pat in (_URL, _EMAIL, _HASHTAG, _HANDLE):
        line, k = pat.subn(" ", line)
        n += k
    return (_WS.sub(" ", line).strip(), n) if n else (line, 0)


def r07_numbers(line):
    """Numbers are kept; only counted (analyses map them to <NUM>)."""
    return line, classify_tokens(tokenize(line, do_normalize=False)).get("num", 0)


def r08_code_mixing(line):
    return (line, 0) if kannada_letter_ratio(line) >= MIN_KN_RATIO else (None, 1)


def r09_mojibake(line):
    """Drop lines with 3+ Latin-1 letters (À-ÿ): legacy-font or wrong-charset residue."""
    n = len(_LATIN1_LETTER.findall(line))
    return (None, n) if n >= 3 else (line, 0)


def make_r10(patterns):
    def r10_boilerplate(line):
        for p in patterns:
            if p.search(line):
                return None, 1
        return line, 0
    return r10_boilerplate


def r11_length(line):
    return (line, 0) if len(kannada_words(line, do_normalize=False)) >= MIN_KN_WORDS else (None, 1)


def build_rules(patterns, indic_normalizer=None):
    return [
        ("r01_markup", r01_markup),
        ("r02_bom_crlf", r02_bom_crlf),
        ("r03_nfc", (lambda l: r03_nfc(l, indic_normalizer))),
        ("r04_zero_width", r04_zero_width),
        ("r05_control_space", r05_control_space),
        ("r06_urls", r06_urls),
        ("r07_numbers", r07_numbers),
        ("r08_code_mixing", r08_code_mixing),
        ("r09_mojibake", r09_mojibake),
        ("r10_boilerplate", make_r10(patterns)),
        ("r11_length", r11_length),
    ]


def clean_line(line, rules, stats=None):
    """Apply all rules to one paragraph line. Returns the cleaned line or None."""
    for name, rule in rules:
        new, n = rule(line)
        if stats is not None:
            s = stats[name]
            s["occurrences"] += n
            if new is None or new != line:
                before = len(tokenize(line, do_normalize=False))
                after = 0 if new is None else len(tokenize(new, do_normalize=False))
                s["tokens_removed"] += before - after
                s["lines_dropped" if new is None else "lines_changed"] += 1
                if len(s["examples"]) < N_EXAMPLES:
                    s["examples"].append({"before": line[:300], "after": None if new is None else new[:300]})
        if new is None:
            return None
        line = new
    return line


def clean_file(inp: Path, out: Path, tag: str, indic: bool = False) -> dict:
    patterns = load_boilerplate()
    normalizer = None
    if indic:
        from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
        normalizer = IndicNormalizerFactory().get_normalizer("kn")
    rules = build_rules(patterns, normalizer)
    stats = {name: {"lines_changed": 0, "lines_dropped": 0, "tokens_removed": 0,
                    "occurrences": 0, "examples": []} for name, _ in rules}
    tmp = out.with_name(out.name + ".tmp")
    long_path = OUTPUTS / f"long_lines_{tag}.txt"
    with StageLog(f"clean_{tag}", input=inp, output=out) as log, \
            open_out(tmp) as f, open_out(long_path) as flong:
        pending_break = False
        wrote_any = False
        for line in read_lines(inp):
            if not line.strip():
                pending_break = wrote_any
                continue
            log.add(lines_in=1, tokens_in=len(tokenize(line, do_normalize=False)))
            new = clean_line(line, rules, stats)
            if new is None:
                continue
            if pending_break:
                f.write("\n")
                pending_break = False
            f.write(new + "\n")
            wrote_any = True
            ntok = len(tokenize(new, do_normalize=False))
            log.add(lines_out=1, tokens_out=ntok)
            if len(new.split()) > LONG_WORDS:
                flong.write(new + "\n")
                log.add(long_lines=1)
        log.set(rules=stats, boilerplate_patterns=len(patterns), indic_normalizer=indic)
    tmp.replace(out)
    return stats


def _job(args):
    source, indic = args
    clean_file(EXTRACTED / f"{source}.txt", INTERIM / f"{source}.clean.txt", source, indic)
    return source


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", help="source slugs; reads data/extracted/<source>.txt")
    ap.add_argument("--in", dest="inp", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--indic-normalizer", action="store_true", help="also apply the Indic NLP Kannada normalizer")
    ap.add_argument("--jobs", type=int, default=4, help="sources cleaned in parallel")
    args = ap.parse_args(argv)
    if args.inp:
        clean_file(args.inp, args.out, args.tag or args.inp.stem, args.indic_normalizer)
        return
    sources = args.sources or sorted(p.stem for p in EXTRACTED.glob("*.txt") if not p.stem.endswith("_flagged"))
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for done in ex.map(_job, [(s, args.indic_normalizer) for s in sources]):
            print(f"  cleaned {done}")


if __name__ == "__main__":
    main()
