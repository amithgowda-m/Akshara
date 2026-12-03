"""Train SentencePiece BPE and Unigram tokenizers on train.txt (PRD step 9).

    python -m src.models.tokenizers.train_spm [--train data/final/train.txt] [--out-dir models/spm]
                                              [--models bpe unigram] [--sizes 8000 16000 32000]
                                              [--input-sentence-size 5000000]
"""
import argparse
import os
from pathlib import Path

import sentencepiece as spm

from ...common.io_utils import StageLog

ROOT = Path(__file__).resolve().parents[3]


def size_label(vocab_size: int) -> str:
    return f"{vocab_size // 1000}k" if vocab_size >= 1000 and vocab_size % 1000 == 0 else str(vocab_size)


def train_one_spm(
    train_path: Path,
    out_dir: Path,
    model_type: str,
    vocab_size: int,
    *,
    input_sentence_size: int = 5_000_000,
    hard_vocab_limit: bool = True,
    threads: int | None = None,
) -> Path:
    """Train a single SentencePiece model with PRD step 9 settings."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"kn_{model_type}_{size_label(vocab_size)}"
    num_threads = threads or min(8, os.cpu_count() or 2)
    # SentencePiece rejects 0 < input_sentence_size <= 100; 0 reads the full file.
    eff_input_size = 0 if 0 < input_sentence_size <= 100 else input_sentence_size
    spm.SentencePieceTrainer.train(
        input=str(train_path),
        model_prefix=str(prefix),
        model_type=model_type,
        vocab_size=vocab_size,
        character_coverage=1.0,
        byte_fallback=True,
        normalization_rule_name="identity",
        input_sentence_size=eff_input_size,
        shuffle_input_sentence=True,
        hard_vocab_limit=hard_vocab_limit,
        num_threads=num_threads,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
    )
    return prefix.with_suffix(".model")


def train_all(
    train_path: Path,
    out_dir: Path,
    models: list[str] | None = None,
    sizes: list[int] | None = None,
    *,
    input_sentence_size: int = 5_000_000,
    hard_vocab_limit: bool = True,
    threads: int | None = None,
) -> list[Path]:
    models = models or ["bpe", "unigram"]
    sizes = sizes or [8000, 16000, 32000]
    trained: list[Path] = []
    with StageLog("train_spm", train=train_path, out_dir=out_dir, models=models, sizes=sizes) as log:
        for mtype in models:
            for vs in sizes:
                mpath = train_one_spm(
                    train_path,
                    out_dir,
                    mtype,
                    vs,
                    input_sentence_size=input_sentence_size,
                    hard_vocab_limit=hard_vocab_limit,
                    threads=threads,
                )
                trained.append(mpath)
                log.add(models_trained=1)
                print(f"  trained {mpath.name}")
    return trained


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "final" / "train.txt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models" / "spm")
    ap.add_argument("--models", nargs="+", choices=["bpe", "unigram"], default=["bpe", "unigram"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[8000, 16000, 32000])
    ap.add_argument("--input-sentence-size", type=int, default=5_000_000)
    ap.add_argument("--no-hard-vocab-limit", action="store_true", help="allow smaller actual vocab on tiny files")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args(argv)
    train_all(
        args.train,
        args.out_dir,
        args.models,
        args.sizes,
        input_sentence_size=args.input_sentence_size,
        hard_vocab_limit=not args.no_hard_vocab_limit,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
