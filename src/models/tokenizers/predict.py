"""Inference wrapper for Stage 3 subword tokenizers (PRD section 4 & step 9)."""
from pathlib import Path

import sentencepiece as spm

from ...common.kannada import normalize

ROOT = Path(__file__).resolve().parents[3]
SPM_DIR = ROOT / "models" / "spm"
_CACHE: dict[Path, spm.SentencePieceProcessor] = {}


def resolve_model_path(model: str = "chosen", spm_dir: Path | None = None) -> Path:
    spm_dir = spm_dir or SPM_DIR
    if model == "chosen":
        chosen_file = spm_dir / "CHOSEN"
        if not chosen_file.exists():
            raise FileNotFoundError(f"Chosen tokenizer file not found: {chosen_file}")
        for line in chosen_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                fname = s.split()[0]
                p = spm_dir / fname
                if not p.exists() and not fname.endswith(".model"):
                    p = spm_dir / f"{fname}.model"
                return p
        raise ValueError(f"Empty CHOSEN file: {chosen_file}")
    cand = Path(model)
    if cand.exists():
        return cand
    p = spm_dir / (model if model.endswith(".model") else f"{model}.model")
    if not p.exists():
        raise FileNotFoundError(f"Tokenizer model not found: {p}")
    return p


def load_processor(model: str = "chosen", spm_dir: Path | None = None) -> spm.SentencePieceProcessor:
    path = resolve_model_path(model, spm_dir)
    if path not in _CACHE:
        sp = spm.SentencePieceProcessor()
        sp.load(str(path))
        _CACHE[path] = sp
    return _CACHE[path]


def segment(text: str, model: str = "chosen") -> list[str]:
    """Segment Kannada text into subword pieces using the chosen (or named) SentencePiece model."""
    text = normalize(text)
    if not text:
        return []
    sp = load_processor(model)
    return sp.encode_as_pieces(text)
