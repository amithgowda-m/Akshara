"""Inference wrapper for Stage 3 word embeddings (PRD section 4 & step 10)."""
from pathlib import Path

from gensim.models import KeyedVectors

from ...common.kannada import normalize
from ._corpus import load_vectors

ROOT = Path(__file__).resolve().parents[3]
EMB_DIR = ROOT / "models" / "emb"
_CACHE: dict[Path, KeyedVectors] = {}


def resolve_emb_path(model: str = "ft_sg_300", emb_dir: Path | None = None) -> Path:
    emb_dir = emb_dir or EMB_DIR
    cand = Path(model)
    if cand.exists():
        return cand
    for ext in ("", ".bin", ".kv", ".vec"):
        p = emb_dir / f"{model}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"Embedding model '{model}' not found in {emb_dir}")


def _get_wv(model: str = "ft_sg_300", emb_dir: Path | None = None) -> KeyedVectors:
    path = resolve_emb_path(model, emb_dir)
    if path not in _CACHE:
        _CACHE[path] = load_vectors(path)
    return _CACHE[path]


def neighbours(word: str, k: int = 10, model: str = "ft_sg_300") -> list[tuple[str, float]]:
    """Return top-k nearest neighbours [(word, cosine_sim)] for a Kannada word."""
    w = normalize(word)
    if not w:
        return []
    wv = _get_wv(model)
    if w not in wv:
        return []
    return [(nbr, round(float(score), 4)) for nbr, score in wv.most_similar(w, topn=k)]


def analogy(a: str, b: str, c: str, k: int = 5, model: str = "ft_sg_300") -> list[tuple[str, float]]:
    """Solve a : b :: c : ? via 3CosAdd and return top-k candidates."""
    a_n, b_n, c_n = normalize(a), normalize(b), normalize(c)
    if not (a_n and b_n and c_n):
        return []
    wv = _get_wv(model)
    if a_n not in wv or b_n not in wv or c_n not in wv:
        return []
    return [(w, round(float(score), 4)) for w, score in wv.most_similar(positive=[b_n, c_n], negative=[a_n], topn=k)]
