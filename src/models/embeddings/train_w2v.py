"""Train gensim Word2Vec (CBOW / Skip-gram) embeddings (PRD step 10).

    python -m src.models.embeddings.train_w2v [--in data/final/train.txt] [--out models/emb/w2v_sg_300.kv]
                                              [--sg 1] [--dim 300] [--min-count 5] [--epochs 5]
                                              [--max-tokens 0] [--workers 4]
"""
import argparse
import os
from pathlib import Path

from gensim.models import Word2Vec

from ...common.io_utils import StageLog
from ._corpus import KannadaSentenceCorpus

ROOT = Path(__file__).resolve().parents[3]


def train_w2v(
    inp: Path,
    out: Path,
    *,
    sg: int = 1,
    dim: int = 300,
    window: int = 5,
    min_count: int = 5,
    negative: int = 10,
    epochs: int = 5,
    max_tokens: int = 0,
    do_normalize: bool = False,
    seed: int = 42,
    workers: int | None = None,
) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    corpus = KannadaSentenceCorpus(inp, max_tokens=max_tokens, do_normalize=do_normalize)
    n_workers = workers or min(8, os.cpu_count() or 2)
    with StageLog("train_w2v", input=inp, output=out, sg=sg, dim=dim, max_tokens=max_tokens) as log:
        model = Word2Vec(
            sentences=corpus,
            vector_size=dim,
            window=window,
            min_count=min_count,
            sg=sg,
            negative=negative,
            epochs=epochs,
            seed=seed,
            workers=n_workers,
        )
        model.wv.save(str(out))
        log.add(vocab_size=len(model.wv), tokens_seen=corpus.last_tokens, sentences=corpus.last_sentences)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, default=ROOT / "data" / "final" / "train.txt")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--sg", type=int, choices=[0, 1], default=1, help="0=CBOW, 1=skip-gram")
    ap.add_argument("--dim", type=int, default=300)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--negative", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=0, help="0 = full corpus")
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    arch = "sg" if args.sg == 1 else "cbow"
    out = args.out or (ROOT / "models" / "emb" / f"w2v_{arch}_{args.dim}.kv")
    train_w2v(
        args.inp,
        out,
        sg=args.sg,
        dim=args.dim,
        window=args.window,
        min_count=args.min_count,
        negative=args.negative,
        epochs=args.epochs,
        max_tokens=args.max_tokens,
        do_normalize=args.normalize,
        seed=args.seed,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
