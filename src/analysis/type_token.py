"""Type-token analysis (PRD step 7, section 6.2).

    python -m src.analysis.type_token --in FILE --tag TAG [--all-tokens] [--normalize] [--chunk-merge]
"""
import argparse
import heapq
import json
import tempfile
from collections import Counter
from pathlib import Path

from ..common.io_utils import StageLog, open_out, read_lines
from ..common.tokenizer import classify_tokens, kannada_words, tokenize

ROOT = Path(__file__).resolve().parents[2]
CHUNK_TYPES_LIMIT = 500_000


def _write_chunk(counter: Counter, tmp_dir: Path, idx: int) -> Path:
    p = tmp_dir / f"chunk_{idx:04d}.tsv"
    with open_out(p) as f:
        for tok in sorted(counter):
            f.write(f"{tok}\t{counter[tok]}\n")
    return p


def _iter_chunk(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            tok, cnt = line.rstrip("\n").split("\t")
            yield tok, int(cnt)


def _merge_chunks(chunks: list[Path]) -> list[tuple[str, int]]:
    iters = [_iter_chunk(p) for p in chunks]
    merged: list[tuple[str, int]] = []
    cur_tok = None
    cur_cnt = 0
    for tok, cnt in heapq.merge(*iters, key=lambda x: x[0]):
        if tok == cur_tok:
            cur_cnt += cnt
        else:
            if cur_tok is not None:
                merged.append((cur_tok, cur_cnt))
            cur_tok, cur_cnt = tok, cnt
    if cur_tok is not None:
        merged.append((cur_tok, cur_cnt))
    merged.sort(key=lambda x: (-x[1], x[0]))
    return merged


def analyze_type_token(inp: Path, tag: str, all_tokens: bool = False,
                       do_normalize: bool = False, chunk_merge: bool = False,
                       out_dir: Path | None = None) -> dict:
    out_dir = out_dir or (ROOT / "outputs")
    freq_path = out_dir / f"freq_{tag}.tsv"
    stats_path = out_dir / "stats" / f"tt_{tag}.json"

    class_counts: Counter = Counter()
    vocab: Counter = Counter()
    chunk_files: list[Path] = []
    tmp_ctx = tempfile.TemporaryDirectory() if chunk_merge else None

    try:
        with StageLog(f"type_token_{tag}", input=inp, freq=freq_path, stats=stats_path,
                      all_tokens=all_tokens, do_normalize=do_normalize) as log:
            for line in read_lines(inp):
                if not line.strip():
                    continue
                log.add(lines=1)
                toks = tokenize(line, do_normalize=do_normalize)
                for k, v in classify_tokens(toks).items():
                    class_counts[k] += v
                selected = toks if all_tokens else kannada_words(line, do_normalize=do_normalize)
                vocab.update(selected)
                if chunk_merge and len(vocab) >= CHUNK_TYPES_LIMIT:
                    chunk_files.append(_write_chunk(vocab, Path(tmp_ctx.name), len(chunk_files)))
                    vocab.clear()

            if chunk_files:
                if vocab:
                    chunk_files.append(_write_chunk(vocab, Path(tmp_ctx.name), len(chunk_files)))
                    vocab.clear()
                items = _merge_chunks(chunk_files)
            else:
                items = sorted(vocab.items(), key=lambda x: (-x[1], x[0]))

            n_tokens = sum(cnt for _, cnt in items)
            n_types = len(items)
            hapax = sum(1 for _, cnt in items if cnt == 1)
            dis = sum(1 for _, cnt in items if cnt == 2)

            with open_out(freq_path) as f:
                f.write("rank\ttype\tfreq\tcum_freq\tcum_pct\n")
                cum = 0
                for rank, (tok, cnt) in enumerate(items, 1):
                    cum += cnt
                    pct = round(100 * cum / n_tokens, 6) if n_tokens else 0.0
                    f.write(f"{rank}\t{tok}\t{cnt}\t{cum}\t{pct}\n")

            stats = {
                "tag": tag,
                "input": str(inp),
                "all_tokens": all_tokens,
                "tokens": n_tokens,
                "types": n_types,
                "ttr": round(n_types / n_tokens, 6) if n_tokens else 0.0,
                "hapax_count": hapax,
                "hapax_share": round(hapax / n_types, 6) if n_types else 0.0,
                "dis_legomena": dis,
                "class_counts": dict(class_counts.most_common()),
                "top_50": [{"rank": i, "type": t, "freq": c} for i, (t, c) in enumerate(items[:50], 1)],
            }
            with open_out(stats_path) as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
            log.add(tokens=n_tokens, types=n_types, hapax=hapax, dis=dis)
            return stats
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--all-tokens", action="store_true", help="include punctuation, numbers, Latin, etc.")
    ap.add_argument("--normalize", action="store_true", help="apply src.common.kannada.normalize before counting")
    ap.add_argument("--chunk-merge", action="store_true", help="spill chunks to disk for low-RAM runs")
    args = ap.parse_args(argv)
    analyze_type_token(args.inp, args.tag, args.all_tokens, args.normalize, args.chunk_merge)


if __name__ == "__main__":
    main()
