"""Find boilerplate candidates: normalized lines repeated across many documents (PRD step 3).

    python -m src.clean.mine_boilerplate [--min-docs 20] [--top 200] [--max-words 30]

Two streaming passes over data/extracted/*.txt. Pass 1 counts, per 8-byte md5 of the
normalized line, the number of documents containing it (once per document). Pass 2
collects the text of lines above the threshold. Writes the top N with counts and
sources to outputs/boilerplate_candidates.tsv. Only lines of at most --max-words
words are considered (boilerplate is short), which also keeps memory small.

IndicCorp v2 has a blank line after every paragraph (observation O10), so for it
"documents" are paragraphs: a count there means "repeated paragraph".
"""
import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from ..common.io_utils import StageLog, open_out, read_lines
from ..common.kannada import normalize

ROOT = Path(__file__).resolve().parents[2]


def _key(line: str) -> bytes:
    return hashlib.md5(line.encode("utf-8")).digest()[:8]


def iter_doc_lines(path: Path, max_words: int):
    """Yield (doc_index, normalized_line) for short lines."""
    doc = 0
    for line in read_lines(path):
        if not line.strip():
            doc += 1
            continue
        n = normalize(line)
        if n and len(n.split()) <= max_words:
            yield doc, n


def mine(files: list[Path], min_docs: int, top: int, max_words: int, out: Path):
    counts: Counter = Counter()
    with StageLog("mine_boilerplate", input=" ".join(str(f) for f in files), output=out) as log:
        for f in files:
            last_doc, seen = -1, set()
            for doc, line in iter_doc_lines(f, max_words):
                if doc != last_doc:
                    last_doc, seen = doc, set()
                k = _key(line)
                if k not in seen:
                    seen.add(k)
                    counts[k] += 1
            log.add(files=1)
        hot = {k for k, c in counts.items() if c > min_docs}
        log.add(distinct_short_lines=len(counts), candidates=len(hot))
        text: dict[bytes, str] = {}
        sources: dict[bytes, set] = defaultdict(set)
        for f in files:
            for _, line in iter_doc_lines(f, max_words):
                k = _key(line)
                if k in hot:
                    text.setdefault(k, line)
                    sources[k].add(f.stem)
        rows = sorted(((counts[k], text[k], ",".join(sorted(sources[k]))) for k in text), reverse=True)[:top]
        with open_out(out) as fo:
            fo.write("documents\tsources\tline\n")
            for c, line, src in rows:
                fo.write(f"{c}\t{src}\t{line}\n")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, default=ROOT / "data" / "extracted")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "boilerplate_candidates.tsv")
    ap.add_argument("--min-docs", type=int, default=20)
    ap.add_argument("--top", type=int, default=200)
    ap.add_argument("--max-words", type=int, default=30)
    args = ap.parse_args(argv)
    files = sorted(p for p in args.in_dir.glob("*.txt") if not p.stem.endswith("_flagged"))
    mine(files, args.min_docs, args.top, args.max_words, args.out)


if __name__ == "__main__":
    main()
