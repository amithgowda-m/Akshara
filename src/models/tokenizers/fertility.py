"""Evaluate subword fertility and unknown-token rate on heldout.txt (PRD step 9).

    python -m src.models.tokenizers.fertility [--heldout data/final/heldout.txt]
                                              [--freq outputs/freq_v1.tsv]
                                              [--spm-dir models/spm]
                                              [--out outputs/stats/tokenizers.json]
                                              [--max-lines 0] [--no-indicbert]
"""
import argparse
import itertools
import json
from pathlib import Path

import sentencepiece as spm

from ...common.io_utils import StageLog, open_out, read_lines
from ...common.kannada import aksharas
from ...common.tokenizer import kannada_words
from ..runs import RUNS_PATH, log_run

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INDICBERT = "ai4bharat/IndicBERTv2-MLM-only"


def load_top_vocab(freq_path: Path, limit: int) -> set[str]:
    vocab: set[str] = set()
    if not freq_path.exists():
        return vocab
    with open(freq_path, encoding="utf-8") as f:
        f.readline()  # header
        for line in itertools.islice(f, limit):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                vocab.add(parts[1])
    return vocab


def evaluate_all(
    heldout_path: Path,
    freq_path: Path,
    spm_dir: Path,
    out_path: Path,
    *,
    max_lines: int = 0,
    indicbert_model: str | None = DEFAULT_INDICBERT,
    runs_path: Path | None = RUNS_PATH,
) -> dict:
    spm_paths = sorted(spm_dir.glob("*.model"))
    sp_models: dict[str, spm.SentencePieceProcessor] = {}
    for p in spm_paths:
        sp = spm.SentencePieceProcessor()
        sp.load(str(p))
        sp_models[p.stem] = sp

    vocab_50k = load_top_vocab(freq_path, 50_000)
    vocab_100k = load_top_vocab(freq_path, 100_000)

    hf_tok = None
    hf_err = None
    if indicbert_model:
        try:
            from transformers import AutoTokenizer
            hf_tok = AutoTokenizer.from_pretrained(indicbert_model)
        except Exception as e:
            hf_err = f"{type(e).__name__}: {e}"

    total_words = 0
    ws50_unk = 0
    ws100_unk = 0
    aksh_tokens = 0
    spm_stats = {name: {"subwords": 0, "unks": 0} for name in sp_models}
    hf_subwords = 0
    hf_unks = 0
    hf_unk_id = hf_tok.unk_token_id if hf_tok is not None else None

    with StageLog("tokenizer_fertility", heldout=heldout_path, out=out_path) as log:
        lines = (l for l in read_lines(heldout_path) if l.strip())
        if max_lines > 0:
            lines = itertools.islice(lines, max_lines)

        for line in lines:
            words = kannada_words(line, do_normalize=False)
            if not words:
                continue
            total_words += len(words)
            for w in words:
                if vocab_50k and w not in vocab_50k:
                    ws50_unk += 1
                if vocab_100k and w not in vocab_100k:
                    ws100_unk += 1
                aksh_tokens += len(aksharas(w))
                for name, sp in sp_models.items():
                    ids = sp.encode(w, out_type=int)
                    spm_stats[name]["subwords"] += len(ids)
                    uid = sp.unk_id()
                    spm_stats[name]["unks"] += sum(1 for i in ids if i == uid)
                if hf_tok is not None:
                    ids = hf_tok.encode(w, add_special_tokens=False)
                    hf_subwords += len(ids)
                    if hf_unk_id is not None:
                        hf_unks += sum(1 for i in ids if i == hf_unk_id)

        results: dict[str, dict] = {}
        if total_words:
            if vocab_50k:
                results["ws_50k"] = {
                    "vocab_size": len(vocab_50k),
                    "fertility": 1.0,
                    "unk_pct": round(100 * ws50_unk / total_words, 4),
                }
            if vocab_100k:
                results["ws_100k"] = {
                    "vocab_size": len(vocab_100k),
                    "fertility": 1.0,
                    "unk_pct": round(100 * ws100_unk / total_words, 4),
                }
            results["akshara"] = {
                "vocab_size": None,
                "fertility": round(aksh_tokens / total_words, 4),
                "unk_pct": 0.0,
            }
            for name, st in sp_models.items():
                d = spm_stats[name]
                results[name] = {
                    "vocab_size": st.get_piece_size(),
                    "fertility": round(d["subwords"] / total_words, 4),
                    "unk_pct": round(100 * d["unks"] / max(1, d["subwords"]), 4),
                }
            if hf_tok is not None:
                results["indicbert_v2"] = {
                    "vocab_size": len(hf_tok),
                    "fertility": round(hf_subwords / total_words, 4),
                    "unk_pct": round(100 * hf_unks / max(1, hf_subwords), 4),
                }

        payload = {
            "heldout": str(heldout_path),
            "total_kannada_words": total_words,
            "models": results,
        }
        if hf_err:
            payload["indicbert_error"] = hf_err

        with open_out(out_path) as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        if runs_path is not None:
            for name, m in results.items():
                log_run("tokenizer", name, "fertility", m["fertility"], runs_path=runs_path)
                log_run("tokenizer", name, "unk_pct", m["unk_pct"], runs_path=runs_path)

        log.set(total_words=total_words, models=len(results))
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heldout", type=Path, default=ROOT / "data" / "final" / "heldout.txt")
    ap.add_argument("--freq", type=Path, default=ROOT / "outputs" / "freq_v1.tsv")
    ap.add_argument("--spm-dir", type=Path, default=ROOT / "models" / "spm")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "stats" / "tokenizers.json")
    ap.add_argument("--max-lines", type=int, default=0, help="0 = full heldout")
    ap.add_argument("--indicbert-model", default=DEFAULT_INDICBERT)
    ap.add_argument("--no-indicbert", action="store_true")
    ap.add_argument("--no-runs-log", action="store_true")
    args = ap.parse_args(argv)
    evaluate_all(
        args.heldout,
        args.freq,
        args.spm_dir,
        args.out,
        max_lines=args.max_lines,
        indicbert_model=None if args.no_indicbert else args.indicbert_model,
        runs_path=None if args.no_runs_log else RUNS_PATH,
    )


if __name__ == "__main__":
    main()
