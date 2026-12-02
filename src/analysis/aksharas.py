"""Akshara (grapheme cluster) inventory and coverage (PRD step 7, section 6.2).

    python -m src.analysis.aksharas [--in data/final/corpus_v1.txt] [--tag v1]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from ..common.io_utils import StageLog, open_out, read_lines
from ..common.kannada import aksharas
from ..common.tokenizer import kannada_words

ROOT = Path(__file__).resolve().parents[2]


def analyze_aksharas(inp: Path, tag: str = "v1", out_dir: Path | None = None) -> dict:
    out_dir = out_dir or (ROOT / "outputs")
    counts: Counter = Counter()
    with StageLog(f"aksharas_{tag}", input=inp) as log:
        for line in read_lines(inp):
            if not line.strip():
                continue
            for w in kannada_words(line, do_normalize=False):
                counts.update(aksharas(w))

        items = counts.most_common()
        total = sum(c for _, c in items)
        cum = 0
        targets = {90: None, 95: None, 99: None, 99.9: None}
        top_cov = {}
        checkpoints = {100, 500, 1000, 2000, 5000}
        for rank, (_, cnt) in enumerate(items, 1):
            cum += cnt
            pct = 100 * cum / total if total else 0.0
            for t in targets:
                if targets[t] is None and pct >= t:
                    targets[t] = rank
            if rank in checkpoints:
                top_cov[str(rank)] = round(pct, 4)

        stats = {
            "tag": tag,
            "total_aksharas": total,
            "distinct_aksharas": len(items),
            "types_for_pct": {str(k): v for k, v in targets.items()},
            "coverage_at_top_n": top_cov,
            "top_50": [{"rank": i, "akshara": a, "freq": c} for i, (a, c) in enumerate(items[:50], 1)],
        }
        with open_out(out_dir / "stats" / f"aksharas_{tag}.json") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        with open_out(out_dir / "stats" / "aksharas.json") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        log.add(total_aksharas=total, distinct_aksharas=len(items))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, default=ROOT / "data" / "final" / "corpus_v1.txt")
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args(argv)
    analyze_aksharas(args.inp, args.tag)


if __name__ == "__main__":
    main()
