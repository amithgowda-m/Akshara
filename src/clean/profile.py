"""Quick corpus profile for the cleaning loop (PRD step 3): seconds on a 1M-line sample.

    python -m src.clean.profile --in FILE [--tag TAG] [--max-lines 1000000] [--top 100]

Reports token classes, the Kannada share of word tokens (punctuation and numbers
excluded: the PRD's 98% target), zero-width / non-NFC / URL / tag / Latin-1 counts,
and the top Kannada types. Tokens are counted raw (do_normalize=False), so the profile
shows what is really in the file. Writes outputs/stats/profile_<tag>.json.
"""
import argparse
import itertools
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from ..common.io_utils import open_out, read_lines
from ..common.kannada import count_zero_width, token_class
from ..common.tokenizer import tokenize

ROOT = Path(__file__).resolve().parents[2]
WORD_CLASSES = ("kn", "latin", "mixed", "other")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>")
_LATIN1 = re.compile(r"[À-ÿ]")


def kannada_word_share(classes: dict) -> float:
    words = sum(classes.get(c, 0) for c in WORD_CLASSES)
    return classes.get("kn", 0) / words if words else 0.0


def profile(path: Path, max_lines: int | None = None, top: int = 100) -> dict:
    classes: Counter = Counter()
    kn_types: Counter = Counter()
    lines = zw = non_nfc = urls = tags = latin1 = 0
    nonempty = (l for l in read_lines(path) if l.strip())
    for line in itertools.islice(nonempty, max_lines):
        lines += 1
        zw += count_zero_width(line)
        non_nfc += not unicodedata.is_normalized("NFC", line)
        urls += len(_URL.findall(line))
        tags += len(_TAG.findall(line))
        latin1 += len(_LATIN1.findall(line))
        for t in tokenize(line, do_normalize=False):
            c = token_class(t)
            classes[c] += 1
            if c == "kn":
                kn_types[t] += 1
    total = sum(classes.values())
    return {
        "file": str(path), "lines": lines, "tokens": total,
        "token_classes": dict(classes.most_common()),
        "token_class_pct": {k: round(100 * v / total, 3) for k, v in classes.most_common()} if total else {},
        "kannada_word_share_pct": round(100 * kannada_word_share(classes), 3),
        "kannada_types": len(kn_types),
        "zero_width_chars": zw, "non_nfc_lines": non_nfc, "urls": urls, "html_tags": tags,
        "latin1_letters": latin1,
        "top_types": kn_types.most_common(top),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--max-lines", type=int, default=1_000_000, help="0 = whole file")
    ap.add_argument("--top", type=int, default=100)
    args = ap.parse_args(argv)
    p = profile(args.inp, args.max_lines or None, args.top)
    tag = args.tag or args.inp.stem
    out = ROOT / "outputs" / "stats" / f"profile_{tag}.json"
    with open_out(out) as f:
        json.dump(p, f, ensure_ascii=False, indent=1)
    print(f"[profile {tag}] lines={p['lines']:,} tokens={p['tokens']:,} "
          f"kannada_word_share={p['kannada_word_share_pct']}% classes={p['token_class_pct']} "
          f"zw={p['zero_width_chars']:,} non_nfc={p['non_nfc_lines']:,} urls={p['urls']:,} "
          f"tags={p['html_tags']:,} latin1={p['latin1_letters']:,} -> {out}")


if __name__ == "__main__":
    main()
