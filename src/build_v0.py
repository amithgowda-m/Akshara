"""Concatenate data/extracted/<source>.txt into data/final/corpus_v0.txt (PRD step 2).

    python -m src.build_v0 [--in-dir data/extracted] [--out data/final/corpus_v0.txt]

Sources go in the fixed order below (the same order dedup uses). *_flagged.txt
files are never included. Writes two sidecars next to the corpus:
  corpus_v0.sources.tsv  source, documents, paragraphs, tokens, bytes  (PRD section 4)
  corpus_v0.offsets.tsv  source, first_line, last_line  (1-based line range of each source in v0,
                         so any line of v0 can be traced back to its source)
Token counts use src.common.tokenizer on the raw text (no normalization: v0 is raw).
"""
import argparse
import os
from pathlib import Path

from .common.io_utils import StageLog, open_out, read_lines
from .common.tokenizer import classify_tokens, tokenize

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["wiki", "indiccorp2", "sangraha_v", "sangraha_u", "indiccorp1", "news", "pdf"]


def build(in_dir: Path, out: Path, stage: str = "build_v0") -> list[dict]:
    """Concatenate <in_dir>/<source>.txt in ORDER into `out`; also used for corpus_v1 (stage="build_v1")."""
    files = [(s, in_dir / f"{s}.txt") for s in ORDER if (in_dir / f"{s}.txt").exists()]
    unknown = sorted(p.name for p in in_dir.glob("*.txt")
                     if p.stem not in ORDER and not p.stem.endswith("_flagged"))
    if unknown:
        print(f"  warning: not in the source order, skipped: {', '.join(unknown)}")
    if not files:
        raise SystemExit(f"no extracted files in {in_dir}")

    rows, offsets = [], []
    tmp = out.with_name(out.name + ".tmp")
    with StageLog(stage, input=in_dir, output=out) as log, open_out(tmp) as f:
        line_no = 0
        for source, path in files:
            docs = paras = toks = nbytes = 0
            classes: dict[str, int] = {}
            new_doc = True                   # every source starts a new document
            first = None
            for line in read_lines(path):
                line = line.strip()
                if not line:
                    new_doc = True
                    continue
                if new_doc:
                    if line_no:              # blank line before every document except the first
                        f.write("\n")
                        line_no += 1
                    docs += 1
                    new_doc = False
                f.write(line + "\n")
                line_no += 1
                first = first or line_no
                paras += 1
                nbytes += len(line.encode("utf-8")) + 1
                tokens = tokenize(line, do_normalize=False)
                toks += len(tokens)
                for k, v in classify_tokens(tokens).items():
                    classes[k] = classes.get(k, 0) + v
            rows.append({"source": source, "documents": docs, "paragraphs": paras,
                         "tokens": toks, "bytes": nbytes, "token_classes": classes})
            offsets.append((source, first or 0, line_no if first else 0))
            log.add(documents=docs, paragraphs=paras, tokens=toks, bytes=nbytes)
            print(f"  {source}: {docs:,} docs, {paras:,} paragraphs, {toks:,} tokens, {nbytes:,} bytes")
        log.set(per_source={r["source"]: {k: v for k, v in r.items() if k != "source"} for r in rows})
    os.replace(tmp, out)

    with open_out(out.with_name(out.stem + ".sources.tsv")) as f:
        f.write("source\tdocuments\tparagraphs\ttokens\tbytes\n")
        for r in rows:
            f.write(f"{r['source']}\t{r['documents']}\t{r['paragraphs']}\t{r['tokens']}\t{r['bytes']}\n")
    with open_out(out.with_name(out.stem + ".offsets.tsv")) as f:
        f.write("source\tfirst_line\tlast_line\n")
        for s, a, b in offsets:
            f.write(f"{s}\t{a}\t{b}\n")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, default=ROOT / "data" / "extracted")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "final" / "corpus_v0.txt")
    args = ap.parse_args(argv)
    build(args.in_dir, args.out)


if __name__ == "__main__":
    main()
