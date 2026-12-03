"""Merge human ratings in eval_sets/similarity_kn_raw.tsv and report inter-rater agreement (PRD step 10).

    python -m src.models.embeddings.merge_ratings [--raw eval_sets/similarity_kn_raw.tsv]
                                                  [--out eval_sets/similarity_kn.tsv]
                                                  [--stats outputs/stats/similarity_agreement.json]
"""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

from scipy.stats import spearmanr

from ...common.io_utils import StageLog, open_out

ROOT = Path(__file__).resolve().parents[3]


def merge_ratings(raw_path: Path, out_path: Path, stats_path: Path) -> dict:
    with open(raw_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fieldnames = reader.fieldnames or []
        rater_cols = [c for c in fieldnames if c.startswith("rater")]
        rows = list(reader)

    active_raters = [c for c in rater_cols if any(r.get(c, "").strip() for r in rows)]
    if not active_raters:
        raise ValueError(f"No ratings populated in {raw_path}; fill rater columns before merging.")

    merged: list[tuple[str, str, float]] = []
    per_rater: dict[str, list[float]] = {c: [] for c in active_raters}
    for r in rows:
        vals = [float(r[c]) for c in active_raters if r.get(c, "").strip()]
        if not vals:
            continue
        for c in active_raters:
            if r.get(c, "").strip():
                per_rater[c].append(float(r[c]))
        merged.append((r["word1"], r["word2"], round(sum(vals) / len(vals), 4)))

    pairwise: dict[str, float] = {}
    for a, b in combinations(active_raters, 2):
        if len(per_rater[a]) == len(per_rater[b]) and len(per_rater[a]) >= 2:
            rho = float(spearmanr(per_rater[a], per_rater[b]).statistic)
            pairwise[f"{a}_vs_{b}"] = round(rho, 4)

    mean_rho = round(sum(pairwise.values()) / len(pairwise), 4) if pairwise else None
    with StageLog("merge_ratings", raw=raw_path, out=out_path) as log:
        with open_out(out_path) as f:
            f.write("word1\tword2\tscore_0_10\n")
            for w1, w2, sc in merged:
                f.write(f"{w1}\t{w2}\t{sc}\n")
        stats = {
            "pairs": len(merged),
            "raters": active_raters,
            "pairwise_spearman": pairwise,
            "mean_inter_rater_spearman": mean_rho,
        }
        with open_out(stats_path) as f:
            json.dump(stats, f, indent=2)
        log.set(**stats)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "eval_sets" / "similarity_kn_raw.tsv")
    ap.add_argument("--out", type=Path, default=ROOT / "eval_sets" / "similarity_kn.tsv")
    ap.add_argument("--stats", type=Path, default=ROOT / "outputs" / "stats" / "similarity_agreement.json")
    args = ap.parse_args(argv)
    merge_ratings(args.raw, args.out, args.stats)


if __name__ == "__main__":
    main()
