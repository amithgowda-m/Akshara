"""Evaluate word embeddings on Kannada word similarity (PRD step 10).

    python -m src.models.embeddings.eval_similarity --model models/emb/ft_sg_300.bin
                                                    [--eval eval_sets/similarity_kn.tsv]
                                                    [--out outputs/stats/emb_sim_ft_sg_300.json]
"""
import argparse
import json
from pathlib import Path

from scipy.stats import spearmanr

from ...common.io_utils import StageLog, open_out
from ..runs import RUNS_PATH, log_run
from ._corpus import load_vectors

ROOT = Path(__file__).resolve().parents[3]


def evaluate_similarity(
    model_path: Path,
    eval_path: Path,
    out_path: Path,
    *,
    tag: str | None = None,
    runs_path: Path | None = RUNS_PATH,
) -> dict:
    tag = tag or model_path.stem
    wv = load_vectors(model_path)
    human_scores: list[float] = []
    model_scores: list[float] = []
    total = 0
    oov = 0

    with StageLog(f"eval_similarity_{tag}", model=model_path, eval=eval_path) as log:
        with open(eval_path, encoding="utf-8") as f:
            for idx, raw in enumerate(f):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if idx == 0 and parts[0] == "word1":
                    continue
                w1, w2, score = parts[0], parts[1], float(parts[2])
                total += 1
                if w1 not in wv or w2 not in wv:
                    oov += 1
                    continue
                try:
                    sim = float(wv.similarity(w1, w2))
                except Exception:
                    oov += 1
                    continue
                human_scores.append(score)
                model_scores.append(sim)

        if len(human_scores) >= 2:
            res = spearmanr(human_scores, model_scores)
            rho = round(float(res.statistic), 4)
            pval = round(float(res.pvalue), 6)
        else:
            rho, pval = 0.0, 1.0

        stats = {
            "model": tag,
            "model_path": str(model_path),
            "total_pairs": total,
            "covered_pairs": len(human_scores),
            "oov_pairs": oov,
            "spearman_rho": rho,
            "p_value": pval,
        }
        with open_out(out_path) as f:
            json.dump(stats, f, indent=2)
        if runs_path is not None:
            log_run("embeddings", tag, "sim_spearman", rho, split="similarity_kn", runs_path=runs_path)
            log_run("embeddings", tag, "sim_oov_pairs", oov, split="similarity_kn", runs_path=runs_path)
        log.set(**stats)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--eval", dest="eval_path", type=Path, default=ROOT / "eval_sets" / "similarity_kn.tsv")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-runs-log", action="store_true")
    args = ap.parse_args(argv)
    tag = args.tag or args.model.stem
    out = args.out or (ROOT / "outputs" / "stats" / f"emb_sim_{tag}.json")
    evaluate_similarity(args.model, args.eval_path, out, tag=tag, runs_path=None if args.no_runs_log else RUNS_PATH)


if __name__ == "__main__":
    main()
