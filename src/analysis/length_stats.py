"""Sentence and word length analysis and plots (PRD step 8, section 6.2).

    python -m src.analysis.length_stats --sentences data/final/sentences_v1.txt --tag v1
                                        [--v0 data/final/corpus_v0.txt] [--by-source data/clean]
"""
import argparse
import heapq
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..build_v0 import ORDER
from ..common.io_utils import StageLog, open_out, read_lines
from ..common.kannada import akshara_len
from ..common.tokenizer import kannada_words

ROOT = Path(__file__).resolve().parents[2]


def summarize_counter(counts: Counter) -> dict:
    """Compute summary stats from a {length: freq} counter without materializing huge arrays."""
    total = sum(counts.values())
    if not total:
        return {"count": 0}
    items = sorted(counts.items())
    mean = sum(k * v for k, v in items) / total
    var = sum(v * ((k - mean) ** 2) for k, v in items) / total
    mode_val = max(items, key=lambda kv: kv[1])[0]

    def quantile(q: float) -> float:
        target = q * (total - 1)
        lo_idx = int(np.floor(target))
        hi_idx = int(np.ceil(target))
        lo_val = hi_val = items[0][0]
        cum = 0
        for k, v in items:
            prev = cum
            cum += v
            if prev <= lo_idx < cum:
                lo_val = k
            if prev <= hi_idx < cum:
                hi_val = k
                break
        frac = target - lo_idx
        return float(lo_val + frac * (hi_val - lo_val))

    return {
        "count": total,
        "mean": round(mean, 4),
        "median": round(quantile(0.50), 4),
        "mode": int(mode_val),
        "std": round(float(np.sqrt(var)), 4),
        "min": int(items[0][0]),
        "max": int(items[-1][0]),
        "p5": round(quantile(0.05), 4),
        "p25": round(quantile(0.25), 4),
        "p75": round(quantile(0.75), 4),
        "p95": round(quantile(0.95), 4),
        "p99": round(quantile(0.99), 4),
    }


def _collect_sentence_lengths(path: Path, max_lines: int | None = None) -> Counter:
    c: Counter = Counter()
    for i, line in enumerate(read_lines(path)):
        if not line.strip():
            continue
        if max_lines and i >= max_lines:
            break
        c[len(kannada_words(line, do_normalize=False))] += 1
    return c


def analyze_lengths(sentences_path: Path, tag: str = "v1", v0_path: Path | None = None,
                    by_source_dir: Path | None = None, out_dir: Path | None = None,
                    plots_dir: Path | None = None) -> dict:
    out_dir = out_dir or (ROOT / "outputs")
    plots_dir = plots_dir or (ROOT / "plots")

    sent_len_counts: Counter = Counter()
    word_freq: Counter = Counter()
    top_sents: list[tuple[int, str]] = []   # min-heap of size 20

    with StageLog(f"length_stats_{tag}", input=sentences_path) as log:
        for line in read_lines(sentences_path):
            s = line.strip()
            if not s:
                continue
            words = kannada_words(s, do_normalize=False)
            slen = len(words)
            sent_len_counts[slen] += 1
            word_freq.update(words)
            if len(top_sents) < 20:
                heapq.heappush(top_sents, (slen, s[:300]))
            elif slen > top_sents[0][0]:
                heapq.heapreplace(top_sents, (slen, s[:300]))

        w_ak_tok: Counter = Counter()
        w_cp_tok: Counter = Counter()
        w_ak_type: Counter = Counter()
        w_cp_type: Counter = Counter()
        top_words: list[tuple[int, int, str]] = []
        rank_lens: list[tuple[int, int]] = []

        for rank, (w, freq) in enumerate(word_freq.most_common(), 1):
            ak = akshara_len(w)
            cp = len(w)
            w_ak_tok[ak] += freq
            w_cp_tok[cp] += freq
            w_ak_type[ak] += 1
            w_cp_type[cp] += 1
            if rank <= 50_000:
                rank_lens.append((rank, ak))
            if len(top_words) < 20:
                heapq.heappush(top_words, (ak, freq, w))
            elif ak > top_words[0][0]:
                heapq.heapreplace(top_words, (ak, freq, w))

        stats = {
            "tag": tag,
            "sentence_length_words": summarize_counter(sent_len_counts),
            "word_length_aksharas_token": summarize_counter(w_ak_tok),
            "word_length_aksharas_type": summarize_counter(w_ak_type),
            "word_length_codepoints_token": summarize_counter(w_cp_tok),
            "word_length_codepoints_type": summarize_counter(w_cp_type),
        }
        with open_out(out_dir / "stats" / f"lengths_{tag}.json") as f:
            json.dump(stats, f, indent=2)

        with open_out(out_dir / f"length_outliers_{tag}.txt") as f:
            f.write("# 20 longest sentences (by Kannada word count)\n")
            for slen, txt in sorted(top_sents, reverse=True):
                f.write(f"{slen}\t{txt}\n")
            f.write("\n# 20 longest words (by akshara length)\n")
            for ak, freq, w in sorted(top_words, reverse=True):
                f.write(f"{ak}\t{len(w)}\t{freq}\t{w}\n")

        src_counts = {}
        if by_source_dir and by_source_dir.exists():
            for s in ORDER:
                sp = by_source_dir / f"{s}.txt"
                if sp.exists():
                    src_counts[s] = _collect_sentence_lengths(sp, max_lines=200_000)

        v0_counts = _collect_sentence_lengths(v0_path, max_lines=200_000) if v0_path and v0_path.exists() else None
        _plot_lengths(sent_len_counts, w_ak_tok, w_ak_type, w_cp_tok, w_cp_type,
                      rank_lens, src_counts, v0_counts, plots_dir)
        log.set(sentences=sent_len_counts.total(), types=len(word_freq))
    return stats


def _plot_lengths(sent_counts, w_ak_tok, w_ak_type, w_cp_tok, w_cp_type,
                  rank_lens, src_counts, v0_counts, plots_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed; skipping length plots)")
        return

    plots_dir.mkdir(parents=True, exist_ok=True)
    if sent_counts:
        xs = sorted(k for k in sent_counts if k <= 100)
        ys = [sent_counts[k] for k in xs]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(xs, ys, width=0.8)
        ax.set_xlabel("Sentence length (Kannada words)")
        ax.set_ylabel("Sentences")
        ax.set_title("Sentence length distribution (v1, <=100 words)")
        fig.tight_layout()
        fig.savefig(plots_dir / "sent_len_hist.png", dpi=150)
        plt.close(fig)

    if w_ak_tok and w_cp_tok:
        fig, ax = plt.subplots(figsize=(7, 4))
        for label, c in [("Aksharas (token)", w_ak_tok), ("Aksharas (type)", w_ak_type),
                         ("Code points (token)", w_cp_tok), ("Code points (type)", w_cp_type)]:
            tot = sum(c.values())
            xs = sorted(k for k in c if k <= 25)
            ys = [100 * c[k] / tot for k in xs]
            ax.plot(xs, ys, "o-", markersize=3, label=label)
        ax.set_xlabel("Word length")
        ax.set_ylabel("Share (%)")
        ax.set_title("Word length: aksharas vs code points")
        ax.legend()
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(plots_dir / "word_len_hist.png", dpi=150)
        plt.close(fig)

    if rank_lens:
        fig, ax = plt.subplots(figsize=(7, 4))
        # Bin ranks logarithmically for a clean curve
        rs = np.array([r for r, _ in rank_lens], dtype=float)
        ls = np.array([l for _, l in rank_lens], dtype=float)
        bins = np.logspace(0, np.log10(max(2.0, rs[-1])), 30)
        bx, by = [], []
        for a, b in zip(bins[:-1], bins[1:]):
            mask = (rs >= a) & (rs < b)
            if mask.any():
                bx.append(np.sqrt(a * b))
                by.append(ls[mask].mean())
        ax.plot(bx, by, "o-", markersize=4)
        ax.set_xscale("log")
        ax.set_xlabel("Frequency rank (log)")
        ax.set_ylabel("Mean word length (aksharas)")
        ax.set_title("Zipf's law of abbreviation: word length vs rank")
        ax.grid(True, which="both", alpha=0.25)
        fig.tight_layout()
        fig.savefig(plots_dir / "word_len_vs_rank.png", dpi=150)
        plt.close(fig)

    if src_counts:
        fig, ax = plt.subplots(figsize=(7, 4))
        labels = list(src_counts.keys())
        data = []
        for s in labels:
            arr = []
            for k, v in src_counts[s].items():
                arr.extend([min(k, 100)] * min(v, 500))
            data.append(arr or [0])
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.set_ylabel("Paragraph length (Kannada words, capped at 100)")
        ax.set_title("Length by source")
        fig.tight_layout()
        fig.savefig(plots_dir / "sent_len_by_source.png", dpi=150)
        plt.close(fig)

    if v0_counts:
        fig, ax = plt.subplots(figsize=(7, 4))
        for label, c in [("v0", v0_counts), ("v1", sent_counts)]:
            tot = sum(c.values()) or 1
            xs = sorted(k for k in c if k <= 100)
            ax.plot(xs, [100 * c[k] / tot for k in xs], label=label, alpha=0.85)
        ax.set_xlabel("Length (Kannada words)")
        ax.set_ylabel("Share (%)")
        ax.set_title("Length distribution: v0 vs v1")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots_dir / "sent_len_v0_v1.png", dpi=150)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sentences", type=Path, default=ROOT / "data" / "final" / "sentences_v1.txt")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--v0", type=Path, default=None)
    ap.add_argument("--by-source", type=Path, default=None)
    args = ap.parse_args(argv)
    analyze_lengths(args.sentences, args.tag, args.v0, args.by_source)


if __name__ == "__main__":
    main()
