"""TF-IDF (word 1-2 + char 2-5) LogisticRegression & LinearSVC baselines (PRD step 13).

    python -m src.apps.classify.baselines --data-dir data/final/clf/indicnlp_news [--max-train 20000]
"""
import argparse
import json
import random
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from ...common.io_utils import StageLog
from ...models.runs import RUNS_PATH, log_run
from ._datasets import compute_clf_metrics, load_clf_splits, tokenize_for_clf

ROOT = Path(__file__).resolve().parents[3]


def _cap_rows(rows: list[dict], max_rows: int, seed: int) -> list[dict]:
    if not max_rows or len(rows) <= max_rows:
        return rows
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    idx = sorted(idx[:max_rows])
    return [rows[i] for i in idx]


def _build_vectorizer(min_df: int) -> FeatureUnion:
    return FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                tokenizer=tokenize_for_clf,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 2),
                min_df=min_df,
                sublinear_tf=True,
                max_features=100_000,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                min_df=min_df,
                sublinear_tf=True,
                max_features=100_000,
            ),
        ),
    ])


def train_baselines(
    data_dir: Path,
    out_dir: Path,
    *,
    stats_out: Path | None = None,
    runs_path: Path = RUNS_PATH,
    max_train: int = 20_000,
    seed: int = 42,
) -> dict:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    dataset_name = data_dir.name
    splits, label2id, id2label = load_clf_splits(data_dir)

    train_rows = _cap_rows(splits["train"], max_train, seed)
    dev_rows = splits.get("dev") or splits["test"]
    test_rows = splits["test"]

    min_df = 1 if len(train_rows) < 200 else 2
    x_train_txt = [r["text"] for r in train_rows]
    y_train = [int(r["label_id"]) for r in train_rows]
    x_dev_txt = [r["text"] for r in dev_rows]
    y_dev = [int(r["label_id"]) for r in dev_rows]
    x_test_txt = [r["text"] for r in test_rows]
    y_test = [int(r["label_id"]) for r in test_rows]

    results: dict[str, dict] = {}
    with StageLog("classify_baselines", data_dir=data_dir, out_dir=out_dir, train_rows=len(train_rows)) as log:
        vec = _build_vectorizer(min_df=min_df)
        X_train = vec.fit_transform(x_train_txt)
        X_dev = vec.transform(x_dev_txt)
        X_test = vec.transform(x_test_txt)

        specs = [
            ("tfidf_logreg", LogisticRegression(max_iter=1000, C=2.0, random_state=seed)),
            ("tfidf_linsvc", LinearSVC(C=1.0, random_state=seed)),
        ]

        best_model_dir = None
        best_f1 = -1.0

        for name, clf in specs:
            clf.fit(X_train, y_train)
            dev_m = compute_clf_metrics(y_dev, clf.predict(X_dev).tolist())
            test_m = compute_clf_metrics(y_test, clf.predict(X_test).tolist())

            mdir = out_dir / f"{dataset_name}_{name}"
            mdir.mkdir(parents=True, exist_ok=True)
            joblib.dump({"vectorizer": vec, "clf": clf, "model_type": name}, mdir / "model.joblib")
            (mdir / "label_map.json").write_text(
                json.dumps({"label2id": label2id, "id2label": id2label}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            cfg = {
                "dataset": dataset_name,
                "model": name,
                "train_rows": len(train_rows),
                "vocab_features": int(X_train.shape[1]),
                "seed": seed,
                "dev": dev_m,
                "test": test_m,
            }
            (mdir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

            for split_name, metrics in (("dev", dev_m), ("test", test_m)):
                for mkey, mval in metrics.items():
                    log_run(
                        component="classify",
                        model=name,
                        metric=mkey,
                        value=mval,
                        member="D",
                        config_file="",
                        data_version=dataset_name,
                        split=split_name,
                        seed=seed,
                        notes=f"train_rows={len(train_rows)}",
                        runs_path=runs_path,
                    )
            results[name] = cfg
            if test_m["macro_f1"] > best_f1:
                best_f1 = test_m["macro_f1"]
                best_model_dir = mdir.name

        best_file = out_dir / "BEST"
        if best_model_dir and (dataset_name == "indicnlp_news" or not best_file.exists()):
            best_file.write_text(f"{best_model_dir}\n", encoding="utf-8")

        summary = {
            "dataset": dataset_name,
            "train_rows": len(train_rows),
            "dev_rows": len(dev_rows),
            "test_rows": len(test_rows),
            "best": best_model_dir,
            "models": results,
        }
        if stats_out is not None:
            stats_out.parent.mkdir(parents=True, exist_ok=True)
            stats_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        log.set(best=best_model_dir, results={k: v["test"] for k, v in results.items()})
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "final" / "clf" / "indicnlp_news")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models" / "clf")
    ap.add_argument("--stats-out", type=Path, default=None)
    ap.add_argument("--max-train", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    stats_out = args.stats_out or (ROOT / "outputs" / "stats" / f"clf_{args.data_dir.name}_baselines.json")
    summary = train_baselines(
        args.data_dir,
        args.out_dir,
        stats_out=stats_out,
        max_train=args.max_train,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

