"""Inference wrapper for Stage 4 Kannada text classifiers (PRD section 4 & step 13)."""
import json
from pathlib import Path

import joblib
import numpy as np

from ...common.kannada import normalize
from ._datasets import encode_tokens, tokenize_for_clf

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


def _is_model_dir(p: Path) -> bool:
    return p.is_dir() and (
        (p / "model.joblib").exists()
        or (p / "best.pt").exists()
        or (p / "model.safetensors").exists()
        or (p / "pytorch_model.bin").exists()
    )


def _resolve_model_dir(model: str = "best", clf_dir: Path | None = None) -> Path | None:
    clf_dir = clf_dir or CLF_DIR
    if not clf_dir.exists():
        return None
    if model != "best":
        cand = Path(model)
        if _is_model_dir(cand):
            return cand
        named = clf_dir / model
        if _is_model_dir(named):
            return named
        matches = sorted(p for p in clf_dir.iterdir() if _is_model_dir(p) and p.name.endswith(model))
        return matches[0] if matches else None

    best_file = clf_dir / "BEST"
    if best_file.exists():
        target = best_file.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        if target and _is_model_dir(clf_dir / target):
            return clf_dir / target

    best_dir = None
    best_f1 = -1.0
    for p in sorted(clf_dir.iterdir()):
        if not _is_model_dir(p):
            continue
        cfg_path = p / "eval_summary.json"
        if not cfg_path.exists():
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
        _CACHE[mdir] = ("sklearn", bundle["vectorizer"], bundle["clf"], id2label)
    return _CACHE[mdir]


def _load_torch_model(mdir: Path):
    if mdir not in _CACHE:
        import torch
        from .bilstm import build_bilstm
        from .cnn import build_cnn

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(mdir / "best.pt", map_location=device, weights_only=False)
        cfg = ck["config"]
        vocab = json.loads((mdir / "vocab.json").read_text(encoding="utf-8"))
        lmap = json.loads((mdir / "label_map.json").read_text(encoding="utf-8"))
        id2label = {int(k): str(v) for k, v in lmap["id2label"].items()}
        net = build_cnn(cfg) if cfg.get("arch") == "cnn" else build_bilstm(cfg)
        net.load_state_dict(ck["model"])
        net.to(device).eval()
        _CACHE[mdir] = ("torch", net, vocab, cfg, id2label, device)
    return _CACHE[mdir]


def _load_bert_model(mdir: Path):
    if mdir not in _CACHE:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(mdir)
        net = AutoModelForSequenceClassification.from_pretrained(mdir).to(device).eval()
        cfg_file = mdir / "eval_summary.json"
        if not cfg_file.exists():
            cfg_file = mdir / "config.json"
        cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
        lmap = json.loads((mdir / "label_map.json").read_text(encoding="utf-8"))
        id2label = {int(k): str(v) for k, v in lmap["id2label"].items()}
        _CACHE[mdir] = ("bert", net, tok, cfg, id2label, device)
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

    if (mdir / "model.joblib").exists():
        _, vec, clf, id2label = _load_sklearn_model(mdir)
        X = vec.transform([cleaned])
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X)[0]
        else:
            scores = clf.decision_function(X)
            if scores.ndim == 2:
                scores = scores[0]
            probs = _softmax(scores)
        classes = getattr(clf, "classes_", list(range(len(probs))))
        pairs = [(id2label.get(int(c), str(c)), round(float(p), 4)) for c, p in zip(classes, probs)]
    elif (mdir / "best.pt").exists():
        import torch
        import torch.nn.functional as F

        _, net, vocab, cfg, id2label, device = _load_torch_model(mdir)
        ids = encode_tokens(tokenize_for_clf(cleaned), vocab, max_len=int(cfg.get("max_len", 256)))
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            probs = F.softmax(net(x)[0], dim=-1).cpu().tolist()
        pairs = [(id2label.get(i, str(i)), round(float(p), 4)) for i, p in enumerate(probs)]
    else:
        import torch
        import torch.nn.functional as F

        _, net, tok, cfg, id2label, device = _load_bert_model(mdir)
        enc = tok([cleaned], truncation=True, padding=True, max_length=int(cfg.get("max_len", 128)), return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            probs = F.softmax(net(**enc).logits[0], dim=-1).cpu().tolist()
        pairs = [(id2label.get(i, str(i)), round(float(p), 4)) for i, p in enumerate(probs)]

    pairs.sort(key=lambda x: (-x[1], x[0]))
    return pairs
