"""Evaluate word embeddings on rare/unseen inflected Kannada words (PRD step 10).

    python -m src.models.embeddings.eval_rare --model models/emb/ft_sg_300.bin
                                              [--eval eval_sets/rare_words_kn.txt]
                                              [--out outputs/stats/emb_rare_ft_sg_300.json]
"""
import argparse
import json
from pathlib import Path

from ...common.io_utils import StageLog, open_out
from ..runs import RUNS_PATH, log_run
from ._corpus import load_vectors

ROOT = Path(__file__).resolve().parents[3]


def evaluate_rare(
    model_path: Path,
    eval_path: Path,
    out_path: Path,
    *,
    top_k: int = 10,
    tag: str | None = None,
    runs_path: Path | None = RUNS_PATH,
) -> dict:
    tag = tag or model_path.stem
    wv = load_vectors(model_path)

    total = 0
    in_vocab = 0
    can_embed = 0
    root_in_vocab = 0
    root_hits = 0
    oov_total = 0
    oov_can_embed = 0
    oov_root_hits = 0
    examples = []

    with StageLog(f"eval_rare_{tag}", model=model_path, eval=eval_path) as log:
        with open(eval_path, encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                word, root = line.split("\t")
                total += 1
                w_in_v = word in wv.key_to_index
                r_in_v = root in wv.key_to_index
                if w_in_v:
                    in_vocab += 1
                else:
                    oov_total += 1
                if r_in_v:
                    root_in_vocab += 1

                embeddable = word in wv
                if not embeddable:
                    continue
                try:
                    nns = [w for w, _ in wv.most_similar(word, topn=top_k)]
                except Exception:
                    continue
                can_embed += 1
                if not w_in_v:
                    oov_can_embed += 1
                hit = root in nns
                if hit:
                    root_hits += 1
                    if not w_in_v:
                        oov_root_hits += 1
                if len(examples) < 10:
                    examples.append({"word": word, "root": root, "in_vocab": w_in_v, "hit": hit, "top5": nns[:5]})

        oov_cov_pct = round(100 * oov_can_embed / oov_total, 2) if oov_total else 100.0
        root_recall = round(root_hits / total, 4) if total else 0.0
        oov_root_recall = round(oov_root_hits / oov_total, 4) if oov_total else 0.0
        stats = {
            "model": tag,
            "model_path": str(model_path),
            "total": total,
            "in_vocab": in_vocab,
            "oov_words": oov_total,
            "can_embed": can_embed,
            "oov_coverage_pct": oov_cov_pct,
            "root_in_vocab": root_in_vocab,
            "root_top10_hits": root_hits,
            "root_top10_recall": root_recall,
            "oov_root_top10_hits": oov_root_hits,
            "oov_root_top10_recall": oov_root_recall,
            "examples": examples,
        }
        with open_out(out_path) as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        if runs_path is not None:
            log_run("embeddings", tag, "rare_oov_coverage_pct", oov_cov_pct, split="rare_words_kn", runs_path=runs_path)
            log_run("embeddings", tag, "rare_root_top10_recall", root_recall, split="rare_words_kn", runs_path=runs_path)
        log.set(total=total, oov_words=oov_total, oov_coverage_pct=oov_cov_pct, root_top10_recall=root_recall)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--eval", dest="eval_path", type=Path, default=ROOT / "eval_sets" / "rare_words_kn.txt")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-runs-log", action="store_true")
    args = ap.parse_args(argv)
    tag = args.tag or args.model.stem
    out = args.out or (ROOT / "outputs" / "stats" / f"emb_rare_{tag}.json")
    evaluate_rare(
        args.model,
        args.eval_path,
        out,
        top_k=args.top_k,
        tag=tag,
        runs_path=None if args.no_runs_log else RUNS_PATH,
    )


if __name__ == "__main__":
    main()
