"""Inference wrapper for Stage 3 language models (PRD section 4 & step 12)."""
import gzip
import json
import pickle
from pathlib import Path

import torch
import torch.nn.functional as F

from ...common.kannada import normalize
from ..tokenizers.predict import load_processor
from .bpc import LN2
from .gpt import build_gpt
from .lstm_lm import build_lstm

ROOT = Path(__file__).resolve().parents[3]
LM_DIR = ROOT / "models" / "lm"
_CACHE: dict[str, tuple] = {}


def _load_neural(model_name: str, lm_dir: Path | None = None):
    lm_dir = lm_dir or LM_DIR
    key = f"{lm_dir}:{model_name}"
    if key in _CACHE:
        return _CACHE[key]

    mdir = Path(model_name)
    if not mdir.exists():
        mdir = lm_dir / model_name
    ckpt_file = mdir / "best.pt"
    if not ckpt_file.exists():
        ckpt_file = mdir / "checkpoint.pt"
    if not ckpt_file.exists():
        raise FileNotFoundError(f"LM checkpoint not found in {mdir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_file, map_location=device)
    cfg = ck.get("config") or json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    arch = cfg.get("arch", "gpt")
    model = build_gpt(cfg) if arch == "gpt" else build_lstm(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    sp = load_processor(cfg.get("spm_model", "chosen"))
    _CACHE[key] = (model, sp, cfg, device)
    return _CACHE[key]


def _load_ngram(model_name: str, lm_dir: Path | None = None):
    lm_dir = lm_dir or LM_DIR
    key = f"{lm_dir}:ngram:{model_name}"
    if key in _CACHE:
        return _CACHE[key]
    p = Path(model_name)
    if not p.exists():
        p = lm_dir / (model_name if model_name.endswith(".pkl.gz") else f"{model_name}.pkl.gz")
    with gzip.open(p, "rb") as f:
        lm = pickle.load(f)
    _CACHE[key] = lm
    return lm


@torch.no_grad()
def next_words(prefix: str, k: int = 5, model: str = "gpt") -> list[tuple[str, float]]:
    """Return top-k next subword/word predictions and probabilities for a Kannada prefix."""
    text = normalize(prefix)
    if not text:
        return []
    if model.startswith("ngram"):
        return _load_ngram(model).next_token_probs(text, top_k=k)

    net, sp, cfg, device = _load_neural(model)
    ids = sp.encode(text, out_type=int)
    if not ids:
        ids = [sp.bos_id()]
    block = int(cfg.get("block_size", cfg.get("seq_len", 256)))
    x = torch.tensor([ids[-block:]], dtype=torch.long, device=device)
    logits, _ = net(x)
    probs = F.softmax(logits[0, -1, :], dim=-1)
    top_probs, top_ids = torch.topk(probs, min(k * 2, probs.size(0)))
    out: list[tuple[str, float]] = []
    skip = {sp.unk_id(), sp.bos_id(), sp.eos_id(), sp.pad_id()}
    for tid, pr in zip(top_ids.tolist(), top_probs.tolist()):
        if tid in skip:
            continue
        piece = sp.id_to_piece(tid).replace("▁", " ").strip()
        if piece:
            out.append((piece, round(float(pr), 4)))
        if len(out) >= k:
            break
    return out


@torch.no_grad()
def generate(prompt: str, max_new_tokens: int = 50, temperature: float = 0.8,
             model: str = "gpt", top_k: int = 50) -> str:
    """Generate Kannada continuation from `prompt`."""
    text = normalize(prompt)
    net, sp, cfg, device = _load_neural(model)
    ids = sp.encode(text, out_type=int) or [sp.bos_id()]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    torch.manual_seed(42)
    out_ids = net.generate(x, max_new_tokens=max_new_tokens, temperature=temperature,
                           top_k=top_k, eos_id=sp.eos_id())[0].tolist()
    return sp.decode(out_ids)


@torch.no_grad()
def bpc(text: str, model: str = "gpt") -> float:
    """Compute bits-per-character of `text` under the named language model."""
    s = normalize(text)
    if not s:
        return 0.0
    net, sp, cfg, device = _load_neural(model)
    ids = [sp.bos_id()] + sp.encode(s, out_type=int) + [sp.eos_id()]
    if len(ids) < 2:
        return 0.0
    block = int(cfg.get("block_size", cfg.get("seq_len", 256)))
    x = torch.tensor([ids[:-1][-block:]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:][-block:]], dtype=torch.long, device=device)
    _, loss = net(x, y)
    total_nats = float(loss.item()) * y.numel()
    return round((total_nats / LN2) / len(s), 4)


def prefer_spelling(a: str, b: str, model: str = "gpt") -> dict:
    """Score two spelling variants by BPC (lower BPC = more probable under the LM)."""
    bpc_a = bpc(a, model=model)
    bpc_b = bpc(b, model=model)
    winner = a if bpc_a <= bpc_b else b
    return {"a": a, "bpc_a": bpc_a, "b": b, "bpc_b": bpc_b, "preferred": winner}
