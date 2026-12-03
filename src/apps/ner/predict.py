"""Inference wrapper for Stage 4 Kannada NER taggers (PRD section 4 & step 14)."""
import json
from pathlib import Path

import joblib

from ...common.kannada import aksharas, normalize
from ...common.tokenizer import tokenize
from .crf import sent_to_features
from .gazetteer import tag_tokens_gazetteer

ROOT = Path(__file__).resolve().parents[3]
NER_DIR = ROOT / "models" / "ner"
_CACHE: dict[Path, dict] = {}


def _is_ner_dir(p: Path) -> bool:
    return p.is_dir() and (
        (p / "model.joblib").exists()
        or (p / "best.pt").exists()
        or (p / "model.safetensors").exists()
        or (p / "pytorch_model.bin").exists()
    )


def _resolve_ner_dir(model: str = "crf", ner_dir: Path | None = None) -> Path | None:
    ner_dir = ner_dir or NER_DIR
    if not ner_dir.exists():
        return None
    if model == "best":
        best_dir = None
        best_f1 = -1.0
        for p in sorted(ner_dir.iterdir()):
            if not _is_ner_dir(p):
                continue
            cfg_p = p / "eval_summary.json"
            if not cfg_p.exists():
                cfg_p = p / "config.json"
            score = 0.0
            if cfg_p.exists():
                score = float(json.loads(cfg_p.read_text(encoding="utf-8")).get("overall_f1", 0.0))
            if best_dir is None or score > best_f1:
                best_f1 = score
                best_dir = p
        return best_dir

    cand = Path(model)
    if _is_ner_dir(cand):
        return cand
    named = ner_dir / model
    if _is_ner_dir(named):
        return named
    return None


def _load_crf_bundle(mdir: Path) -> dict:
    if mdir not in _CACHE:
        _CACHE[mdir] = joblib.load(mdir / "model.joblib")
    return _CACHE[mdir]


def _load_bilstm_crf(mdir: Path) -> dict:
    if mdir not in _CACHE:
        import torch
        from .bilstm_crf import build_bilstm_crf

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(mdir / "best.pt", map_location=device, weights_only=False)
        cfg = ck["config"]
        voc = json.loads((mdir / "vocab.json").read_text(encoding="utf-8"))
        net = build_bilstm_crf(cfg)
        net.load_state_dict(ck["model"])
        net.to(device).eval()
        _CACHE[mdir] = {"kind": "bilstm_crf", "net": net, "cfg": cfg, "voc": voc, "device": device}
    return _CACHE[mdir]


def _load_bert_ner(mdir: Path) -> dict:
    if mdir not in _CACHE:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(mdir)
        net = AutoModelForTokenClassification.from_pretrained(mdir).to(device).eval()
        _CACHE[mdir] = {"kind": "bert", "net": net, "tok": tok, "device": device}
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

    if (mdir / "model.joblib").exists():
        bundle = _load_crf_bundle(mdir)
        crf = bundle["crf"]
        use_suffix = bool(bundle.get("use_suffix", True))
        use_gaz = bool(bundle.get("use_gazetteer", True))
        feats = sent_to_features(tokens, use_suffix=use_suffix, use_gazetteer=use_gaz)
        pred_tags = crf.predict_single(feats)
        return list(zip(tokens, pred_tags))

    if (mdir / "best.pt").exists():
        import torch
        from .bilstm_crf import ID2TAG

        b = _load_bilstm_crf(mdir)
        w_voc = b["voc"]["word_vocab"]
        c_voc = b["voc"]["char_vocab"]
        max_w = int(b["cfg"].get("max_word_len", 16))
        device = b["device"]
        L = len(tokens)
        ws = torch.tensor([[w_voc.get(normalize(t), 1) for t in tokens]], dtype=torch.long, device=device)
        cs = torch.zeros((1, L, max_w), dtype=torch.long, device=device)
        for j, t in enumerate(tokens):
            aks = aksharas(normalize(t))[:max_w]
            for k, a in enumerate(aks):
                cs[0, j, k] = c_voc.get(a, 1)
        ms = torch.ones((1, L), dtype=torch.bool, device=device)
        with torch.no_grad():
            path = b["net"].predict(ws, cs, ms)[0]
        return list(zip(tokens, [ID2TAG[idx] for idx in path]))

    import torch
    from .bilstm_crf import ID2TAG

    b = _load_bert_ner(mdir)
    enc = b["tok"]([tokens], is_split_into_words=True, truncation=True, max_length=128, return_tensors="pt")
    word_ids = enc.word_ids(batch_index=0)
    enc_gpu = {k: v.to(b["device"]) for k, v in enc.items()}
    with torch.no_grad():
        preds = b["net"](**enc_gpu).logits[0].argmax(dim=-1).cpu().tolist()
    out_tags = ["O"] * len(tokens)
    seen_w = set()
    for wid, p_idx in zip(word_ids, preds):
        if wid is not None and wid not in seen_w:
            seen_w.add(wid)
            out_tags[wid] = ID2TAG.get(int(p_idx), "O")
    return list(zip(tokens, out_tags))
