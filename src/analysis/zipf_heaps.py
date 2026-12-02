"""Zipf's law and Heaps' law analysis and plots (PRD step 7, section 6.2).

    python -m src.analysis.zipf_heaps --in data/final/corpus_v1.txt --freq outputs/freq_v1.tsv --tag v1 [--step 1000000]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import linregress

from ..common.io_utils import StageLog, open_out, read_lines
from ..common.tokenizer import kannada_words

ROOT = Path(__file__).resolve().parents[2]


def fit_zipf(freq_path: Path, r_min: int = 10, r_max: int = 10_000) -> dict:
    ranks, freqs = [], []
    with open(freq_path, encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            ranks.append(int(parts[0]))
            freqs.append(int(parts[2]))

    if not ranks:
        return {"slope": 0.0, "intercept": 0.0, "r_squared": 0.0, "fit_ranks": [0, 0], "ranks": [], "freqs": []}

    lo = r_min if len(ranks) >= r_min + 5 else 1
    hi = min(r_max, len(ranks))
    sub_r = np.array(ranks[lo - 1:hi], dtype=float)
    sub_f = np.array(freqs[lo - 1:hi], dtype=float)
    res = linregress(np.log10(sub_r), np.log10(sub_f))
    return {
        "slope": round(float(res.slope), 4),
        "intercept": round(float(res.intercept), 4),
        "r_squared": round(float(res.rvalue ** 2), 4),
        "fit_ranks": [lo, hi],
        "ranks": ranks,
        "freqs": freqs,
    }


def _heaps_fn(n, k, beta):
    return k * np.power(n, beta)


def fit_heaps(inp: Path, step: int = 1_000_000) -> dict:
    seen: set[str] = set()
    n_tok = 0
    next_mark = step
    points: list[tuple[int, int]] = []
    for line in read_lines(inp):
        if not line.strip():
            continue
        for w in kannada_words(line, do_normalize=False):
            n_tok += 1
            seen.add(w)
            if n_tok >= next_mark:
                points.append((n_tok, len(seen)))
                next_mark += step
    if n_tok > 0 and (not points or points[-1][0] != n_tok):
        points.append((n_tok, len(seen)))

    k_val = beta_val = 0.0
    if len(points) >= 2:
        ns = np.array([p[0] for p in points], dtype=float)
        vs = np.array([p[1] for p in points], dtype=float)
        popt, _ = curve_fit(_heaps_fn, ns, vs, p0=[10.0, 0.5], maxfev=10_000)
        k_val, beta_val = float(popt[0]), float(popt[1])
    return {
        "K": round(k_val, 4),
        "beta": round(beta_val, 4),
        "total_tokens": n_tok,
        "total_types": len(seen),
        "points": points,
    }


def _plot_zipf_heaps(tag: str, zipf: dict, heaps: dict, plots_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed; skipping zipf/heaps plots)")
        return

    plots_dir.mkdir(parents=True, exist_ok=True)
    if zipf["ranks"]:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        r = np.array(zipf["ranks"], dtype=float)
        f = np.array(zipf["freqs"], dtype=float)
        ax.loglog(r, f, ".", markersize=2, alpha=0.6, label="Observed")
        lo, hi = zipf["fit_ranks"]
        rx = np.logspace(np.log10(max(1, lo)), np.log10(max(2, hi)), 100)
        fy = 10 ** (zipf["intercept"] + zipf["slope"] * np.log10(rx))
        ax.loglog(rx, fy, "r-", linewidth=1.8, label=f"Fit slope = {zipf['slope']:.2f} (R^2={zipf['r_squared']:.3f})")
        ax.set_xlabel("Rank (log)")
        ax.set_ylabel("Frequency (log)")
        ax.set_title(f"Zipf's Law ({tag})")
        ax.legend()
        ax.grid(True, which="both", alpha=0.25)
        fig.tight_layout()
        fig.savefig(plots_dir / "zipf.png", dpi=150)
        plt.close(fig)

    if len(heaps["points"]) >= 2:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ns = np.array([p[0] for p in heaps["points"]], dtype=float)
        vs = np.array([p[1] for p in heaps["points"]], dtype=float)
        ax.plot(ns, vs, "o-", markersize=3, label="Observed")
        nx = np.linspace(ns[0], ns[-1], 200)
        ax.plot(nx, _heaps_fn(nx, heaps["K"], heaps["beta"]), "r--",
                label=f"Fit V = {heaps['K']:.2f} * N^{heaps['beta']:.3f}")
        ax.set_xlabel("Tokens N")
        ax.set_ylabel("Types V")
        ax.set_title(f"Heaps' Law ({tag})")
        ax.legend()
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(plots_dir / "heaps.png", dpi=150)
        plt.close(fig)


def run_zipf_heaps(inp: Path, freq_path: Path, tag: str, step: int = 1_000_000,
                   out_dir: Path | None = None, plots_dir: Path | None = None) -> dict:
    out_dir = out_dir or (ROOT / "outputs")
    plots_dir = plots_dir or (ROOT / "plots")
    with StageLog(f"zipf_heaps_{tag}", input=inp, freq=freq_path) as log:
        zipf = fit_zipf(freq_path)
        heaps = fit_heaps(inp, step=step)
        summary = {
            "tag": tag,
            "zipf": {k: v for k, v in zipf.items() if k not in ("ranks", "freqs")},
            "heaps": heaps,
        }
        stats_path = out_dir / "stats" / f"zipf_heaps_{tag}.json"
        with open_out(stats_path) as f:
            json.dump(summary, f, indent=2)
        _plot_zipf_heaps(tag, zipf, heaps, plots_dir)
        log.set(zipf=summary["zipf"], heaps_K=heaps["K"], heaps_beta=heaps["beta"])
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--freq", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--step", type=int, default=1_000_000, help="token step for Heaps curve")
    args = ap.parse_args(argv)
    run_zipf_heaps(args.inp, args.freq, args.tag, args.step)


if __name__ == "__main__":
    main()
