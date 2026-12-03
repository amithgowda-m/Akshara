"""Classification error analysis, confusion matrix, and learning curve (PRD step 13).

    python -m src.apps.classify.analyze --data-dir data/final/clf/indicnlp_news --model-dir models/clf/indicnlp_news_tfidf_linsvc
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import LinearSVC

from ...common.io_utils import StageLog, open_out
from ._datasets import compute_clf_metrics, load_clf_splits
from .baselines import _build_vectorizer
from .predict import _softmax

ROOT = Path(__file__).resolve().parents[3]


def _stratified_subset(rows: list[dict], frac: float, seed: int = 42) -> list[dict]:
    if frac >= 1.0:
        return list(rows)
    rng = random.Random(seed)
    by_lbl: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_lbl[r["label"]].append(r)
    out = []
    for lbl in sorted(by_lbl):
        items = list(by_lbl[lbl])
        rng.shuffle(items)
        k = max(1, int(round(len(items) * frac)))
        out.extend(items[:k])
    rng.shuffle(out)
    return out


def _evidence_reason(text: str, true_lbl: str, pred_lbl: str, top_feats: list[str], margin: float) -> str:
    n_chars = len(text)
    n_words = len(text.split())
    latin_cnt = sum(1 for w in text.split() if w.isascii())
    parts = []
    if n_words < 20 or n_chars < 120:
        parts.append(f"short snippet ({n_words} words)")
    if latin_cnt >= 3:
        parts.append(f"heavy English/ASCII tokens ({latin_cnt})")
    if margin < 0.35:
        parts.append(f"low decision margin ({margin:.2f})")
    if top_feats:
        parts.append("pred cues: " + ", ".join(top_feats[:4]))
    if not parts:
        parts.append(f"lexical overlap between {true_lbl} and {pred_lbl}")
    return "; ".join(parts)


def _top_predicted_features(vec, clf, row_vec, pred_idx: int, k: int = 4) -> list[str]:
    if not hasattr(clf, "coef_"):
        return []
    coef = clf.coef_
    weights = coef[0] if coef.shape[0] == 1 else coef[pred_idx]
    if coef.shape[0] == 1 and pred_idx == 0:
        weights = -weights
    feat_names = vec.get_feature_names_out()
    nz_idx = row_vec.nonzero()[1]
    if len(nz_idx) == 0:
        return []
    scored = []
    for j in nz_idx:
        contrib = float(row_vec[0, j] * weights[j])
        if contrib > 0:
            name = str(feat_names[j])
            if name.startswith("word__"):
                scored.append((contrib, name[6:]))
    scored.sort(reverse=True)
    return [name for _, name in scored[:k]]


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Proportion")
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Class",
        ylabel="True Class",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = 100.0 * cm_norm[i, j]
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_learning_curve(curve_rows: list[dict], out_path: Path, dataset_name: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for model_key, label, marker in (
        ("tfidf_linsvc", "TF-IDF LinearSVC", "o"),
        ("tfidf_logreg", "TF-IDF LogisticRegression", "s"),
    ):
        xs = [r["train_pct"] for r in curve_rows if r["model"] == model_key]
        ys = [r["test_macro_f1"] * 100.0 for r in curve_rows if r["model"] == model_key]
        if xs:
            ax.plot(xs, ys, marker=marker, linewidth=2, label=label)
    ax.set_xlabel("Training Data Fraction (%)")
    ax.set_ylabel("Test Macro-F1 (%)")
    ax.set_title(f"Classification Learning Curve ({dataset_name})")
    ax.set_xticks([10, 25, 50, 100])
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_analysis(
    data_dir: Path,
    model_dir: Path,
    *,
    confusion_plot: Path,
    curve_plot: Path,
    errors_out: Path,
    summary_out: Path,
    max_errors: int = 20,
    seed: int = 42,
) -> dict:
    data_dir = Path(data_dir)
    model_dir = Path(model_dir)
    dataset_name = data_dir.name
    splits, label2id, id2label = load_clf_splits(data_dir)
    train_rows = splits["train"]
    test_rows = splits["test"]
    labels = [id2label[str(i)] for i in range(len(id2label))]

    bundle = joblib.load(model_dir / "model.joblib")
    vec = bundle["vectorizer"]
    clf = bundle["clf"]
    model_type = bundle.get("model_type", model_dir.name)

    with StageLog("classify_analyze", data_dir=data_dir, model_dir=model_dir) as log:
        x_test_txt = [r["text"] for r in test_rows]
        y_test = [int(r["label_id"]) for r in test_rows]
        X_test = vec.transform(x_test_txt)
        y_pred = clf.predict(X_test).tolist()

        metrics = compute_clf_metrics(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(labels))))
        rep = classification_report(
            y_test, y_pred, labels=list(range(len(labels))),
            target_names=labels, output_dict=True, zero_division=0,
        )

        plot_confusion_matrix(
            cm, labels, confusion_plot,
            title=f"Confusion Matrix: {model_type} ({dataset_name}, F1={metrics['macro_f1']:.4f})",
        )

        # Collect misclassified examples
        error_rows = []
        pair_counts: Counter[str] = Counter()
        for idx, (row, yt, yp) in enumerate(zip(test_rows, y_test, y_pred)):
            if yt == yp:
                continue
            true_lbl = id2label[str(yt)]
            pred_lbl = id2label[str(yp)]
            pair_counts[f"{true_lbl}->{pred_lbl}"] += 1
            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X_test[idx])[0]
                sorted_p = sorted(probs, reverse=True)
                margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) > 1 else float(sorted_p[0])
                conf = float(probs[yp])
            else:
                dec = clf.decision_function(X_test[idx])
                arr = dec[0] if getattr(dec, "ndim", 1) == 2 else np.asarray(dec)
                probs = _softmax(arr)
                sorted_d = sorted(np.asarray(arr).ravel().tolist(), reverse=True)
                margin = float(sorted_d[0] - sorted_d[1]) if len(sorted_d) > 1 else abs(float(sorted_d[0]))
                conf = float(probs[yp]) if yp < len(probs) else 0.0
            cues = _top_predicted_features(vec, clf, X_test[idx], yp)
            reason = _evidence_reason(row["text"], true_lbl, pred_lbl, cues, margin)
            snippet = row["text"][:160].replace("\t", " ")
            error_rows.append({
                "test_idx": idx,
                "true_label": true_lbl,
                "pred_label": pred_lbl,
                "pred_prob": round(conf, 4),
                "margin": round(margin, 4),
                "snippet": snippet,
                "reason": reason,
            })

        errors_out.parent.mkdir(parents=True, exist_ok=True)
        with open_out(errors_out) as f:
            w = csv.DictWriter(
                f,
                fieldnames=["test_idx", "true_label", "pred_label", "pred_prob", "margin", "snippet", "reason"],
                delimiter="\t",
                lineterminator="\n",
            )
            w.writeheader()
            w.writerows(error_rows[:max_errors])

        # Learning curve at 10%, 25%, 50%, 100% of train
        curve_rows = []
        for frac in (0.10, 0.25, 0.50, 1.00):
            sub_train = _stratified_subset(train_rows, frac=frac, seed=seed)
            min_df = 1 if len(sub_train) < 200 else 2
            sub_vec = _build_vectorizer(min_df=min_df)
            X_tr = sub_vec.fit_transform([r["text"] for r in sub_train])
            y_tr = [int(r["label_id"]) for r in sub_train]
            X_te = sub_vec.transform(x_test_txt)
            for mname, mclf in (
                ("tfidf_linsvc", LinearSVC(C=1.0, random_state=seed)),
                ("tfidf_logreg", LogisticRegression(max_iter=1000, C=2.0, random_state=seed)),
            ):
                mclf.fit(X_tr, y_tr)
                m = compute_clf_metrics(y_test, mclf.predict(X_te).tolist())
                curve_rows.append({
                    "model": mname,
                    "train_pct": int(round(frac * 100)),
                    "train_rows": len(sub_train),
                    "test_accuracy": m["accuracy"],
                    "test_macro_f1": m["macro_f1"],
                })

        plot_learning_curve(curve_rows, curve_plot, dataset_name)

        summary = {
            "dataset": dataset_name,
            "model_dir": str(model_dir),
            "model_type": model_type,
            "labels": labels,
            "test_total": len(test_rows),
            "error_count": len(error_rows),
            "metrics": metrics,
            "confusion_matrix": cm.tolist(),
            "error_pairs": dict(pair_counts.most_common()),
            "per_class": {
                lbl: {
                    "precision": round(float(rep[lbl]["precision"]), 4),
                    "recall": round(float(rep[lbl]["recall"]), 4),
                    "f1": round(float(rep[lbl]["f1-score"]), 4),
                    "support": int(rep[lbl]["support"]),
                }
                for lbl in labels
            },
            "learning_curve": curve_rows,
        }
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        log.set(error_count=len(error_rows), test_macro_f1=metrics["macro_f1"])
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "final" / "clf" / "indicnlp_news")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models" / "clf" / "indicnlp_news_tfidf_linsvc")
    ap.add_argument("--confusion-plot", type=Path, default=ROOT / "plots" / "clf_confusion.png")
    ap.add_argument("--curve-plot", type=Path, default=ROOT / "plots" / "clf_learning_curve.png")
    ap.add_argument("--errors-out", type=Path, default=ROOT / "outputs" / "clf_errors.tsv")
    ap.add_argument("--summary-out", type=Path, default=ROOT / "outputs" / "stats" / "clf_summary.json")
    ap.add_argument("--max-errors", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    summary = run_analysis(
        args.data_dir,
        args.model_dir,
        confusion_plot=args.confusion_plot,
        curve_plot=args.curve_plot,
        errors_out=args.errors_out,
        summary_out=args.summary_out,
        max_errors=args.max_errors,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
