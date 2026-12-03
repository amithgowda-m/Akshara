"""Shared Bits-Per-Character (BPC) helper for all language models (PRD steps 11-12).

BPC = -sum(log2 P(t_i | t_<i)) / number of characters in the held-out text.
All LM evaluators import count_heldout_chars() so every model shares the exact same denominator.
"""
import argparse
import itertools
import json
import math
from pathlib import Path

from ...common.io_utils import read_lines

ROOT = Path(__file__).resolve().parents[3]
LN2 = math.log(2.0)


def count_heldout_chars(path: Path, max_lines: int = 0) -> tuple[int, int]:
    """Return (total_lines, total_chars) counting each non-empty sentence plus its newline."""
    lines = 0
    chars = 0
    it = (l.strip() for l in read_lines(path) if l.strip())
    if max_lines > 0:
        it = itertools.islice(it, max_lines)
    for line in it:
        lines += 1
        chars += len(line) + 1
    return lines, chars


def bpc_from_nats(total_neg_log_prob_nats: float, total_chars: int) -> float:
    """Convert total negative log-likelihood in nats (base e) to bits per character."""
    if total_chars <= 0:
        return 0.0
    return (total_neg_log_prob_nats / LN2) / total_chars


def bpc_from_bits(total_neg_log2_prob: float, total_chars: int) -> float:
    """Convert total negative log2-likelihood (bits) to bits per character."""
    if total_chars <= 0:
        return 0.0
    return total_neg_log2_prob / total_chars


def ppl_from_nats(total_neg_log_prob_nats: float, total_tokens: int) -> float:
    if total_tokens <= 0:
        return 0.0
    return math.exp(min(100.0, total_neg_log_prob_nats / total_tokens))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--heldout", type=Path, default=ROOT / "data" / "final" / "heldout.txt")
    ap.add_argument("--stats-dir", type=Path, default=ROOT / "outputs" / "stats")
    args = ap.parse_args(argv)
    lines, chars = count_heldout_chars(args.heldout)
    summary = {"heldout": str(args.heldout), "lines": lines, "chars": chars, "models": {}}
    for p in sorted(args.stats_dir.glob("lm_*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        summary["models"][p.stem] = data
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
