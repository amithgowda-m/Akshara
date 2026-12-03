"""Inference wrapper for Stage 4 Kannada NER taggers (PRD section 4 & step 14)."""
import json
from pathlib import Path

import joblib

from ...common.kannada import normalize
from ...common.tokenizer import tokenize
from .crf import sent_to_features
from .gazetteer import tag_tokens_gazetteer

ROOT = Path(__file__).resolve().parents[3]
NER_DIR = ROOT / "models" / "ner"
_CACHE: dict[Path, dict] = {}


def _resolve_ner_dir(model: str = "crf", ner_dir: Path | None = None) -> Path | None:
    ner_dir = ner_dir or NER_DIR
    if not ner_dir.exists():
        return None
    if model == "best":
        best_dir = None
        best_f1 = -1.0
        for p in sorted(ner_dir.iterdir()):
            if not p.is_dir() or not (p / "model.joblib").exists():
                continue
            cfg_p = p / "config.json"
            score = 0.0
            if cfg_p.exists():
                score = float(json.loads(cfg_p.read_text(encoding="utf-8")).get("overall_f1", 0.0))
            if best_dir is None or score > best_f1:
                best_f1 = score
                best_dir = p
        return best_dir

    cand = Path(model)
    if cand.is_dir() and (cand / "model.joblib").exists():
        return cand
    named = ner_dir / model
    if named.is_dir() and (named / "model.joblib").exists():
        return named
    return None


def _load_crf_bundle(mdir: Path) -> dict:
    if mdir not in _CACHE:
        _CACHE[mdir] = joblib.load(mdir / "model.joblib")
    return _CACHE[mdir]


def tag(text: str, model: str = "crf", ner_dir: Path | None = None) -> list[tuple[str, str]]:
    """Tag Kannada text into [(token, BIO_tag)] pairs."""
    cleaned = normalize(text)
    if not cleaned:
        return []
    tokens = tokenize(cleaned, do_normalize=False)
    if not tokens:
        return []

    if model == "gazetteer":
        return list(zip(tokens, tag_tokens_gazetteer(tokens)))

    mdir = _resolve_ner_dir(model, ner_dir=ner_dir)
    if mdir is None:
        print("model not trained yet")
        return []

    bundle = _load_crf_bundle(mdir)
    crf = bundle["crf"]
    use_suffix = bool(bundle.get("use_suffix", True))
    use_gaz = bool(bundle.get("use_gazetteer", True))
    feats = sent_to_features(tokens, use_suffix=use_suffix, use_gazetteer=use_gaz)
    pred_tags = crf.predict_single(feats)
    return list(zip(tokens, pred_tags))
