"""Mine Kannada abbreviation candidates from corpus_v1 (PRD step 5).

    python -m src.segment.mine_abbrev --in data/final/corpus_v1.txt --out outputs/abbrev_candidates.tsv [--top 300]

Collects tokens of at most 3 aksharas ending with a dot inside a paragraph, with total
frequency and the share of times they appear at paragraph end.
"""
import argparse
import re
from collections import Counter
from pathlib import Path

from ..common.io_utils import StageLog, open_out, read_lines
from ..common.kannada import akshara_len

ROOT = Path(__file__).resolve().parents[2]
_DOT_TOK = re.compile(r"^[\u0C80-\u0CFF]+(?:\.[\u0C80-\u0CFF]+)*\.$")


def mine_abbreviations(inp: Path, out: Path, top: int = 300) -> list[tuple[str, int, int, float]]:
    inside: Counter = Counter()
    at_end: Counter = Counter()
    with StageLog("mine_abbrev", input=inp, output=out) as log:
        for line in read_lines(inp):
            line = line.strip()
            if not line:
                continue
            log.add(paragraphs=1)
            toks = line.split()
            for idx, raw in enumerate(toks):
                tok = raw.rstrip("\"'”’)]»›,;:")
                if not tok.endswith(".") or not _DOT_TOK.match(tok):
                    continue
                stem = tok.replace(".", "")
                if akshara_len(stem) > 3:
                    continue
                if idx == len(toks) - 1:
                    at_end[tok] += 1
                else:
                    inside[tok] += 1
        rows = []
        for tok, cnt in inside.most_common(top):
            end_cnt = at_end.get(tok, 0)
            total = cnt + end_cnt
            end_share = round(end_cnt / total, 4) if total else 0.0
            rows.append((tok, cnt, end_cnt, end_share))
        with open_out(out) as f:
            f.write("token\tinside_freq\tpara_end_freq\tpara_end_share\n")
            for tok, cnt, end_cnt, share in rows:
                f.write(f"{tok}\t{cnt}\t{end_cnt}\t{share}\n")
        log.add(candidates=len(rows))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, default=ROOT / "data" / "final" / "corpus_v1.txt")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "abbrev_candidates.tsv")
    ap.add_argument("--top", type=int, default=300)
    args = ap.parse_args(argv)
    mine_abbreviations(args.inp, args.out, args.top)


if __name__ == "__main__":
    main()
