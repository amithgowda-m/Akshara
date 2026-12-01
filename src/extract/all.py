"""Extract every raw source to data/extracted/<source>.txt (PRD section 24 format).

    python -m src.extract.all --sources wiki indiccorp2 sangraha_v sangraha_u news pdf [--max-docs N]

Input is read from data/raw/<source>/ (never modified). Output is written
atomically, so re-running replaces a file only when extraction finishes.
"""
import argparse
from pathlib import Path

from ..common.io_utils import StageLog, open_out
from . import html, parquet, pdf, txt, wiki_xml
from .common import EXTRACTED, RAW, DocWriter

SOURCES = ["wiki", "indiccorp2", "sangraha_v", "sangraha_u", "indiccorp1", "news", "pdf"]
PATTERNS = {
    "wiki": "*.xml.bz2",
    "indiccorp2": "*.txt", "indiccorp1": "*.txt",
    "sangraha_v": "*.parquet", "sangraha_u": "*.parquet",
    "news": "*.html",
    "pdf": "*.pdf",
}


def _shard_key(p: Path):
    digits = "".join(c for c in p.stem if c.isdigit())
    return (int(digits) if digits else -1, p.name)


def inputs(source: str, raw_dir: Path) -> list[Path]:
    return sorted((raw_dir / source).glob(PATTERNS[source]), key=_shard_key)


def documents(source: str, files: list[Path], max_docs, flagged: list):
    if source == "wiki":
        yield from wiki_xml.iter_documents(files, max_docs)
    elif source in ("indiccorp2", "indiccorp1"):
        left = max_docs
        for f in files:
            for doc in txt.iter_documents(f, left):
                yield doc
                if left:
                    left -= 1
                    if left == 0:
                        return
    elif source in ("sangraha_v", "sangraha_u"):
        left = max_docs
        for f in files:
            for doc in parquet.iter_documents(f, max_docs=left):
                yield doc
                if left:
                    left -= 1
                    if left == 0:
                        return
    elif source == "news":
        yield from html.iter_documents(files, max_docs)
    elif source == "pdf":
        yield from pdf.iter_documents(files, flagged, max_docs)


def extract_source(source: str, raw_dir: Path, out_dir: Path, max_docs=None) -> Path | None:
    files = inputs(source, raw_dir)
    if not files:
        print(f"[{source}] no input files in {raw_dir / source}, skipped")
        return None
    out = out_dir / f"{source}.txt"
    flagged: list = []
    with StageLog(f"extract_{source}", input=raw_dir / source, output=out) as log:
        log.add(files_in=len(files), bytes_in=sum(f.stat().st_size for f in files))
        with DocWriter(out) as w:
            for doc in documents(source, files, max_docs, flagged):
                if not w.write(doc):
                    log.add(empty_documents=1)
        log.add(documents=w.documents, paragraphs=w.paragraphs, bytes_out=w.bytes)
        if source == "pdf":
            with open_out(out_dir / "pdf_flagged.txt") as f:
                for path, page, paras in flagged:
                    f.write(f"# {Path(path).name} page {page}\n" + "\n".join(paras) + "\n\n")
            log.add(flagged_pages=len(flagged))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    ap.add_argument("--raw-dir", type=Path, default=RAW)
    ap.add_argument("--out-dir", type=Path, default=EXTRACTED)
    ap.add_argument("--max-docs", type=int, help="stop after N documents per source (quick tests)")
    args = ap.parse_args(argv)
    for source in args.sources:
        extract_source(source, args.raw_dir, args.out_dir, args.max_docs)


if __name__ == "__main__":
    main()
