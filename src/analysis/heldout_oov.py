"""Held-out OOV rate across vocabulary sizes (PRD step 7, section 6.2).

    python -m src.analysis.heldout_oov [--train data/final/train.txt] [--heldout data/final/heldout.txt] [--tag v1]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from ..common.io_utils import StageLog, open_out, read_lines
from ..common.tokenizer import kannada_words

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIZES = [1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000]


def compute_heldout_oov(train_path: Path, heldout_path: Path, tag: str = "v1",
                        sizes: list[int] | None = None,
                        out_dir: Path | None = None, plots_dir: Path | None = None) -> dict:
    sizes = sizes or DEFAULT_SIZES
    out_dir = out_dir or (ROOT / "outputs")
    plots_dir = plots_dir or (ROOT / "plots")

    with StageLog(f"heldout_oov_{tag}", train=train_path, heldout=heldout_path) as log:
        train_counts: Counter = Counter()
        for line in read_lines(train_path):
            if line.strip():
                train_counts.update(kannada_words(line, do_normalize=False))

        ranked = [w for w, _ in train_counts.most_common()]
        rank_map = {w: idx + 1 for idx, w in enumerate(ranked)}

        held_total = 0
        # Count how many held-out tokens have rank <= k (or are completely unseen)
        seen_ranks: list[int] = []
        for line in read_lines(heldout_path):
            if not line.strip():
                continue
            for w in kannada_words(line, do_normalize=False):
                held_total += 1
                r = rank_map.get(w)
                if r is not None:
                    seen_ranks.append(r)

        curve: list[dict] = []
        for k in sizes:
            if k > len(ranked) and curve and curve[-1]["vocab_size"] == len(ranked):
                continue
            eff_k = min(k, len(ranked))
            in_vocab = sum(1 for r in seen_ranks if r <= eff_k)
            oov_rate = round(100 * (held_total - in_vocab) / held_total, 4) if held_total else 0.0
            curve.append({"vocab_size": eff_k, "oov_pct": oov_rate})

        full_in_vocab = len(seen_ranks)
        full_oov = round(100 * (held_total - full_in_vocab) / held_total, 4) if held_total else 0.0
        stats = {
            "tag": tag,
            "train_types": len(ranked),
            "heldout_tokens": held_total,
            "full_vocab_oov_pct": full_oov,
            "curve": curve,
        }
        with open_out(out_dir / "stats" / f"heldout_oov_{tag}.json") as f:
            json.dump(stats, f, indent=2)
        _plot_oov(curve, plots_dir)
        log.set(train_types=len(ranked), heldout_tokens=held_total, full_vocab_oov_pct=full_oov)
    return stats


def _plot_oov(curve: list[dict], plots_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed; skipping heldout_oov plot)")
        return
    if not curve:
        return
    plots_dir.mkdir(parents=True, exist_ok=True)
    xs = [c["vocab_size"] for c in curve]
    ys = [c["oov_pct"] for c in curve]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(xs, ys, "o-", linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel("Vocabulary size (log scale)")
    ax.set_ylabel("Held-out OOV token rate (%)")
    ax.set_title("Held-out OOV rate vs vocabulary size")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "heldout_oov.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "final" / "train.txt")
    ap.add_argument("--heldout", type=Path, default=ROOT / "data" / "final" / "heldout.txt")
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args(argv)
    compute_heldout_oov(args.train, args.heldout, args.tag)


if __name__ == "__main__":
    main()
