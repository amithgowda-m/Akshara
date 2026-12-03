"""Score subword boundary alignment against gold morpheme splits in eval_sets/morph_words_kn.tsv (PRD step 9).

    python -m src.models.tokenizers.morph_check [--eval eval_sets/morph_words_kn.tsv]
                                                [--spm-dir models/spm]
                                                [--out outputs/stats/morph_check.json]
"""
import argparse
import json
from pathlib import Path

import sentencepiece as spm

from ...common.io_utils import StageLog, open_out
from ..runs import RUNS_PATH, log_run

ROOT = Path(__file__).resolve().parents[3]


def load_morph_gold(path: Path) -> list[tuple[str, str, set[int]]]:
    items: list[tuple[str, str, set[int]]] = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            word, split = line.split("\t")
            parts = split.split("+")
            bounds: set[int] = set()
            pos = 0
            for p in parts[:-1]:
                pos += len(p)
                if 0 < pos < len(word):
                    bounds.add(pos)
            items.append((word, split, bounds))
    return items


def spm_internal_boundaries(sp: spm.SentencePieceProcessor, word: str) -> tuple[list[str], set[int]]:
    """Return (pieces, char-offset internal boundaries) using SentencePiece character offset mapping."""
    res = sp.encode_as_offset_mapping(word)
    pieces = list(res["pieces"])
    bounds: set[int] = set()
    for _, end in res["offsets"]:
        if 0 < end < len(word):
            bounds.add(end)
    return pieces, bounds


def score_model(sp: spm.SentencePieceProcessor, items: list[tuple[str, str, set[int]]]) -> dict:
    tp = fp = fn = exact = 0
    examples = []
    for word, split, gold_b in items:
        pieces, pred_b = spm_internal_boundaries(sp, word)
        tp += len(gold_b & pred_b)
        fp += len(pred_b - gold_b)
        fn += len(gold_b - pred_b)
        if pred_b == gold_b:
            exact += 1
        if len(examples) < 10:
            examples.append({"word": word, "gold": split, "pieces": pieces})
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "words": len(items),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "boundary_precision": round(prec, 4),
        "boundary_recall": round(rec, 4),
        "boundary_f1": round(f1, 4),
        "exact_match_pct": round(100 * exact / len(items), 2) if items else 0.0,
        "examples": examples,
    }


def run_morph_check(
    eval_path: Path,
    spm_dir: Path,
    out_path: Path,
    *,
    runs_path: Path | None = RUNS_PATH,
) -> dict:
    items = load_morph_gold(eval_path)
    results: dict[str, dict] = {}
    with StageLog("morph_check", eval=eval_path, out=out_path) as log:
        for p in sorted(spm_dir.glob("*.model")):
            sp = spm.SentencePieceProcessor()
            sp.load(str(p))
            res = score_model(sp, items)
            results[p.stem] = res
            if runs_path is not None:
                log_run("tokenizer", p.stem, "morph_boundary_f1", res["boundary_f1"],
                        split="morph_50", runs_path=runs_path)
                log_run("tokenizer", p.stem, "morph_boundary_precision", res["boundary_precision"],
                        split="morph_50", runs_path=runs_path)
        with open_out(out_path) as f:
            json.dump({"eval": str(eval_path), "models": results}, f, ensure_ascii=False, indent=2)
        log.set(words=len(items), models=len(results))
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", dest="eval_path", type=Path, default=ROOT / "eval_sets" / "morph_words_kn.tsv")
    ap.add_argument("--spm-dir", type=Path, default=ROOT / "models" / "spm")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "stats" / "morph_check.json")
    ap.add_argument("--no-runs-log", action="store_true")
    args = ap.parse_args(argv)
    run_morph_check(args.eval_path, args.spm_dir, args.out, runs_path=None if args.no_runs_log else RUNS_PATH)


if __name__ == "__main__":
    main()
