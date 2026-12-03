"""Evaluate word embeddings on Kannada word analogies with 3CosAdd (PRD step 10).

    python -m src.models.embeddings.eval_analogy --model models/emb/ft_sg_300.bin
                                                 [--eval eval_sets/analogy_kn.txt]
                                                 [--out outputs/stats/emb_analogy_ft_sg_300.json]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from ...common.io_utils import StageLog, open_out
from ..runs import RUNS_PATH, log_run
from ._corpus import load_vectors

ROOT = Path(__file__).resolve().parents[3]


def evaluate_analogy(
    model_path: Path,
    eval_path: Path,
    out_path: Path,
    *,
    tag: str | None = None,
    restrict_vocab: int | None = 100_000,
    runs_path: Path | None = RUNS_PATH,
) -> dict:
    tag = tag or model_path.stem
    wv = load_vectors(model_path)
    vocab_cap = min(restrict_vocab, len(wv)) if restrict_vocab else None

    section = "default"
    sec_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "covered": 0, "oov": 0, "top1": 0, "top5": 0})

    with StageLog(f"eval_analogy_{tag}", model=model_path, eval=eval_path) as log:
        with open(eval_path, encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith(":"):
                    section = line[1:].strip()
                    continue
                parts = line.split()
                if len(parts) != 4:
                    continue
                a, b, c, d = parts
                st = sec_stats[section]
                st["total"] += 1
                if a not in wv or b not in wv or c not in wv or d not in wv.key_to_index:
                    st["oov"] += 1
                    continue
                st["covered"] += 1
                preds = [w for w, _ in wv.most_similar(positive=[b, c], negative=[a], topn=5, restrict_vocab=vocab_cap)]
                if preds and preds[0] == d:
                    st["top1"] += 1
                if d in preds:
                    st["top5"] += 1

        tot = sum(s["total"] for s in sec_stats.values())
        cov = sum(s["covered"] for s in sec_stats.values())
        top1 = sum(s["top1"] for s in sec_stats.values())
        top5 = sum(s["top5"] for s in sec_stats.values())

        sections_out = {}
        for sec, s in sec_stats.items():
            c = s["covered"]
            sections_out[sec] = {
                **s,
                "top1_acc": round(s["top1"] / c, 4) if c else 0.0,
                "top5_acc": round(s["top5"] / c, 4) if c else 0.0,
            }

        overall_top1 = round(top1 / cov, 4) if cov else 0.0
        overall_top5 = round(top5 / cov, 4) if cov else 0.0
        stats = {
            "model": tag,
            "model_path": str(model_path),
            "total": tot,
            "covered": cov,
            "oov": tot - cov,
            "top1_acc": overall_top1,
            "top5_acc": overall_top5,
            "sections": sections_out,
        }
        with open_out(out_path) as f:
            json.dump(stats, f, indent=2)
        if runs_path is not None:
            log_run("embeddings", tag, "analogy_top1", overall_top1, split="analogy_kn", runs_path=runs_path)
            log_run("embeddings", tag, "analogy_top5", overall_top5, split="analogy_kn", runs_path=runs_path)
        log.set(total=tot, covered=cov, top1_acc=overall_top1, top5_acc=overall_top5)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--eval", dest="eval_path", type=Path, default=ROOT / "eval_sets" / "analogy_kn.txt")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--restrict-vocab", type=int, default=100_000, help="0 = search full vocab")
    ap.add_argument("--no-runs-log", action="store_true")
    args = ap.parse_args(argv)
    tag = args.tag or args.model.stem
    out = args.out or (ROOT / "outputs" / "stats" / f"emb_analogy_{tag}.json")
    evaluate_analogy(
        args.model,
        args.eval_path,
        out,
        tag=tag,
        restrict_vocab=args.restrict_vocab or None,
        runs_path=None if args.no_runs_log else RUNS_PATH,
    )


if __name__ == "__main__":
    main()
