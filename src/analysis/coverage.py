"""Vocabulary coverage analysis and plot (PRD step 7, section 4 & 6.2).

    python -m src.analysis.coverage --freq outputs/freq_v1.tsv --tag v1 [--compare v0 v1_wiki ...]
"""
import argparse
import json
from pathlib import Path

from ..common.io_utils import StageLog, open_out

ROOT = Path(__file__).resolve().parents[2]
TARGETS = [10, 25, 50, 75, 90, 95, 99]
TOP_NS = [100, 1_000, 10_000, 50_000, 100_000]


def load_freq_curve(freq_path: Path) -> tuple[list[int], list[float]]:
    ranks: list[int] = []
    cum_pcts: list[float] = []
    with open(freq_path, encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            ranks.append(int(parts[0]))
            cum_pcts.append(float(parts[4]))
    return ranks, cum_pcts


def compute_coverage(freq_path: Path, tag: str, out_dir: Path | None = None,
                     plots_dir: Path | None = None, compare: list[str] | None = None) -> dict:
    out_dir = out_dir or (ROOT / "outputs")
    plots_dir = plots_dir or (ROOT / "plots")
    ranks, cum_pcts = load_freq_curve(freq_path)

    target_k: dict[int, int | None] = {p: None for p in TARGETS}
    for r, pct in zip(ranks, cum_pcts):
        for p in TARGETS:
            if target_k[p] is None and pct >= p:
                target_k[p] = r

    top_cov: dict[int, float] = {}
    for n in TOP_NS:
        if not ranks:
            top_cov[n] = 0.0
        elif n <= len(cum_pcts):
            top_cov[n] = cum_pcts[n - 1]
        else:
            top_cov[n] = cum_pcts[-1]

    cov_tsv = out_dir / f"coverage_{tag}.tsv"
    with StageLog(f"coverage_{tag}", freq=freq_path, out=cov_tsv) as log, open_out(cov_tsv) as f:
        f.write("metric\tvalue\n")
        for p in TARGETS:
            f.write(f"target_pct_{p}\t{target_k[p] if target_k[p] is not None else ''}\n")
        for n in TOP_NS:
            f.write(f"top_n_{n}\t{round(top_cov[n], 4)}\n")
        stats = {
            "tag": tag,
            "vocab_size": len(ranks),
            "types_for_pct": {str(k): v for k, v in target_k.items()},
            "coverage_at_top_n": {str(k): round(v, 4) for k, v in top_cov.items()},
        }
        with open_out(out_dir / "stats" / f"coverage_{tag}.json") as jf:
            json.dump(stats, jf, indent=2)
        log.set(**stats)

    _plot_coverage(tag, ranks, cum_pcts, plots_dir, out_dir, compare)
    return stats


def _plot_coverage(tag: str, ranks: list[int], cum_pcts: list[float],
                   plots_dir: Path, out_dir: Path, compare: list[str] | None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed; skipping coverage plot)")
        return

    if not ranks:
        return

    plots_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ranks, cum_pcts, label=tag, linewidth=2)
    if compare:
        for ctag in compare:
            cf = out_dir / f"freq_{ctag}.tsv"
            if cf.exists():
                cr, cp = load_freq_curve(cf)
                if cr:
                    ax.plot(cr, cp, label=ctag, linewidth=1.6, alpha=0.85)
    for y in (50, 90, 95):
        ax.axhline(y, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.text(1.2, y + 1, f"{y}%", fontsize=8, color="gray")
    ax.set_xscale("log")
    ax.set_xlabel("Vocabulary rank k (log scale)")
    ax.set_ylabel("Cumulative token coverage (%)")
    ax.set_title(f"Vocabulary coverage ({tag})")
    ax.set_ylim(0, 102)
    ax.legend()
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    out_png = plots_dir / (f"coverage_compare_{tag}.png" if compare else f"coverage_{tag}.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freq", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--compare", nargs="*", default=None, help="additional tags to overlay on the plot")
    args = ap.parse_args(argv)
    compute_coverage(args.freq, args.tag, compare=args.compare)


if __name__ == "__main__":
    main()
