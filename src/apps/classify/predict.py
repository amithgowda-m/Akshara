"""Inference wrapper for Stage 4 Kannada text classifiers (PRD section 4 & step 13)."""
import json
from pathlib import Path

import joblib
import numpy as np

from ...common.kannada import normalize

ROOT = Path(__file__).resolve().parents[3]
CLF_DIR = ROOT / "models" / "clf"
_CACHE: dict[Path, tuple] = {}


def _softmax(scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.array([-float(arr), float(arr)], dtype=np.float64)
    elif arr.ndim == 1 and arr.size == 1:
        v = float(arr[0])
        arr = np.array([-v, v], dtype=np.float64)
    shifted = arr - np.max(arr)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _resolve_model_dir(model: str = "best", clf_dir: Path | None = None) -> Path | None:
    clf_dir = clf_dir or CLF_DIR
    if not clf_dir.exists():
        return None
    if model != "best":
        cand = Path(model)
        if cand.is_dir() and (cand / "model.joblib").exists():
            return cand
        named = clf_dir / model
        if named.is_dir() and (named / "model.joblib").exists():
            return named
        # Also allow matching suffix like "tfidf_logreg"
        matches = sorted(p for p in clf_dir.iterdir() if p.is_dir() and p.name.endswith(model) and (p / "model.joblib").exists())
        return matches[0] if matches else None

    best_file = clf_dir / "BEST"
    if best_file.exists():
        target = best_file.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        if target and (clf_dir / target / "model.joblib").exists():
            return clf_dir / target

    best_dir = None
    best_f1 = -1.0
    for p in sorted(clf_dir.iterdir()):
        if not p.is_dir() or not (p / "model.joblib").exists():
            continue
        cfg_path = p / "config.json"
        score = 0.0
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            score = float(cfg.get("test", {}).get("macro_f1", 0.0))
        if best_dir is None or score > best_f1:
            best_f1 = score
            best_dir = p
    return best_dir


def _load_sklearn_model(mdir: Path):
    if mdir not in _CACHE:
        bundle = joblib.load(mdir / "model.joblib")
        lmap = json.loads((mdir / "label_map.json").read_text(encoding="utf-8"))
        id2label = {int(k): str(v) for k, v in lmap["id2label"].items()}
        _CACHE[mdir] = (bundle["vectorizer"], bundle["clf"], id2label)
    return _CACHE[mdir]


def classify(text: str, model: str = "best", clf_dir: Path | None = None) -> list[tuple[str, float]]:
    """Classify Kannada text and return [(label, probability)] sorted descending."""
    cleaned = normalize(text)
    if not cleaned:
        return []
    mdir = _resolve_model_dir(model, clf_dir=clf_dir)
    if mdir is None:
        print("model not trained yet")
        return []

    vec, clf, id2label = _load_sklearn_model(mdir)
    X = vec.transform([cleaned])
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X)[0]
    else:
        scores = clf.decision_function(X)
        if scores.ndim == 2:
            scores = scores[0]
        probs = _softmax(scores)

    classes = getattr(clf, "classes_", list(range(len(probs))))
    pairs = []
    for cls_idx, pr in zip(classes, probs):
        lbl = id2label.get(int(cls_idx), str(cls_idx))
        pairs.append((lbl, round(float(pr), 4)))
    pairs.sort(key=lambda x: (-x[1], x[0]))
    return pairs

