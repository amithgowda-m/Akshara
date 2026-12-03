"""Unified NER evaluation (seqeval per entity type) and error analysis (PRD step 14).

    python -m src.apps.ner.eval_ner --test data/final/ner/naamapadam/test.conll
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import joblib

from ...common.io_utils import StageLog, open_out
from ...models.runs import RUNS_PATH, log_run
from .crf import sent_to_features
from .gazetteer import read_conll, tag_tokens_gazetteer

ROOT = Path(__file__).resolve().parents[3]


def _classify_ner_error(gold: str, pred: str) -> str:
    if gold != "O" and pred == "O":
        return "missed_entity"
    if gold == "O" and pred != "O":
        return "false_positive"
    if gold[2:] != pred[2:]:
        return "type_confusion"
    return "boundary_mismatch"


def _predict_crf_sents(model_dir: Path, sents: list[list[str]]) -> list[list[str]]:
    bundle = joblib.load(model_dir / "model.joblib")
    crf = bundle["crf"]
    use_suffix = bool(bundle.get("use_suffix", True))
    use_gaz = bool(bundle.get("use_gazetteer", True))
    feats = [sent_to_features(s, use_suffix=use_suffix, use_gazetteer=use_gaz) for s in sents]
    return crf.predict(feats)


def evaluate_ner_models(
    test_path: Path,
    ner_dir: Path,
    *,
    summary_out: Path,
    errors_out: Path,
    dataset_name: str = "naamapadam",
    runs_path: Path = RUNS_PATH,
    max_errors: int = 50,
    seed: int = 42,
) -> dict:
    from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

    sents, gold_tags = read_conll(test_path)
    results: dict[str, dict] = {}
    preds_by_model: dict[str, list[list[str]]] = {}

    with StageLog("ner_eval", test=test_path, ner_dir=ner_dir, sentences=len(sents)) as log:
        # 1. Gazetteer baseline
        gaz_preds = [tag_tokens_gazetteer(s) for s in sents]
        preds_by_model["gazetteer"] = gaz_preds

        # 2. Trained CRF models (with and without suffix features)
        for mname in ("crf", "crf_no_suffix"):
            mdir = ner_dir / mname
            if (mdir / "model.joblib").exists():
                preds_by_model[mname] = _predict_crf_sents(mdir, sents)

        for mname, preds in preds_by_model.items():
            ov_p = round(float(precision_score(gold_tags, preds, zero_division=0)), 4)
            ov_r = round(float(recall_score(gold_tags, preds, zero_division=0)), 4)
            ov_f1 = round(float(f1_score(gold_tags, preds, zero_division=0)), 4)
            rep = classification_report(gold_tags, preds, output_dict=True, zero_division=0)
            per_type = {}
            for ent in ("PER", "LOC", "ORG"):
                if ent in rep:
                    per_type[ent] = {
                        "precision": round(float(rep[ent]["precision"]), 4),
                        "recall": round(float(rep[ent]["recall"]), 4),
                        "f1": round(float(rep[ent]["f1-score"]), 4),
                        "support": int(rep[ent]["support"]),
                    }
            results[mname] = {
                "precision": ov_p,
                "recall": ov_r,
                "entity_f1": ov_f1,
                "per_type": per_type,
            }

            log_run(
                component="ner",
                model=mname,
                metric="entity_f1",
                value=ov_f1,
                member="D",
                config_file="",
                data_version=dataset_name,
                split="test",
                seed=seed,
                notes=f"sents={len(sents)}",
                runs_path=runs_path,
            )
            for ent, edata in per_type.items():
                log_run(
                    component="ner",
                    model=mname,
                    metric=f"f1_{ent.lower()}",
                    value=edata["f1"],
                    member="D",
                    config_file="",
                    data_version=dataset_name,
                    split="test",
                    seed=seed,
                    notes=f"sents={len(sents)}",
                    runs_path=runs_path,
                )

        # Error analysis on the strongest available model
        best_model = max(results, key=lambda m: results[m]["entity_f1"])
        best_preds = preds_by_model[best_model]
        err_counts: Counter[str] = Counter()
        err_rows = []
        for s_idx, (toks, gtags, ptags) in enumerate(zip(sents, gold_tags, best_preds)):
            sent_str = " ".join(toks)[:140]
            for t_idx, (tok, gt, pt) in enumerate(zip(toks, gtags, ptags)):
                if gt == pt:
                    continue
                etype = _classify_ner_error(gt, pt)
                err_counts[etype] += 1
                if len(err_rows) < max_errors:
                    err_rows.append({
                        "sent_idx": s_idx,
                        "tok_idx": t_idx,
                        "token": tok,
                        "gold_tag": gt,
                        "pred_tag": pt,
                        "error_type": etype,
                        "sentence": sent_str,
                    })

        errors_out.parent.mkdir(parents=True, exist_ok=True)
        with open_out(errors_out) as f:
            w = csv.DictWriter(
                f,
                fieldnames=["sent_idx", "tok_idx", "token", "gold_tag", "pred_tag", "error_type", "sentence"],
                delimiter="\t",
                lineterminator="\n",
            )
            w.writeheader()
            w.writerows(err_rows)

        summary = {
            "dataset": dataset_name,
            "test_path": str(test_path),
            "sentences": len(sents),
            "best_model": best_model,
            "models": results,
            "error_breakdown": dict(err_counts),
        }
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        log.set(best_model=best_model, f1={k: v["entity_f1"] for k, v in results.items()})
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=Path, default=ROOT / "data" / "final" / "ner" / "naamapadam" / "test.conll")
    ap.add_argument("--ner-dir", type=Path, default=ROOT / "models" / "ner")
    ap.add_argument("--summary-out", type=Path, default=ROOT / "outputs" / "stats" / "ner_summary.json")
    ap.add_argument("--errors-out", type=Path, default=ROOT / "outputs" / "ner_errors.tsv")
    ap.add_argument("--dataset", default="naamapadam")
    ap.add_argument("--max-errors", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    summary = evaluate_ner_models(
        args.test,
        args.ner_dir,
        summary_out=args.summary_out,
        errors_out=args.errors_out,
        dataset_name=args.dataset,
        max_errors=args.max_errors,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
