"""Download every source into data/raw/<source>/ and record it in manifest.csv.

    python -m src.download.all --sources wiki indiccorp2 sangraha news [--dry-run] [--max-files N] [--max-bytes N]

Safe to re-run: complete files are skipped, partial ones (*.part) resume.
"""
import argparse

from ..common.io_utils import StageLog
from . import indiccorp2, news, sangraha, wiki
from .common import download, in_manifest, record, session

SOURCES = ["wiki", "indiccorp2", "sangraha", "sangraha_v", "sangraha_u", "news"]


def plan_for(source, max_files, max_bytes):
    if source == "wiki":
        return wiki.plan(max_files, max_bytes)
    if source == "indiccorp2":
        return indiccorp2.plan(max_files, max_bytes)
    if source == "sangraha":
        return sangraha.plan(max_files, max_bytes)
    if source in ("sangraha_v", "sangraha_u"):
        return sangraha.plan(max_files, max_bytes, subsets=(source,))
    if source == "news":
        return news.plan(max_files, max_bytes)
    raise ValueError(source)


def parse_size(s: str) -> int:
    """'1.5G' -> bytes. Accepts K, M, G suffixes."""
    s = s.strip().upper()
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}.get(s[-1:], 1)
    return int(float(s.rstrip("KMG")) * mult)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", choices=SOURCES, default=["wiki", "indiccorp2"])
    ap.add_argument("--dry-run", action="store_true", help="list files and sizes, download nothing")
    ap.add_argument("--max-files", type=int, help="at most N files per source (sangraha shards, news URLs)")
    ap.add_argument("--max-bytes", type=parse_size,
                    help="single huge text files (indiccorp2): download only the first N bytes, e.g. 1.5G")
    args = ap.parse_args(argv)

    with StageLog("download", sources=" ".join(args.sources), dry_run=args.dry_run) as log:
        sess = session()
        for source in args.sources:
            files = plan_for(source, args.max_files, args.max_bytes)
            print(f"[{source}] {len(files)} file(s)")
            for rf in files:
                size = rf.max_bytes or rf.size
                size_txt = f"{size:,} bytes" if size else "size unknown"
                print(f"  {rf.rel}  {size_txt}  {rf.url}")
                log.add(files_planned=1, bytes_planned=size or 0)
                if args.dry_run:
                    continue
                fetched = news.fetch(rf, sess) if source == "news" else download(rf, sess)
                if rf.dest.exists() and (fetched or not in_manifest(rf)):
                    row = record(rf)
                    log.add(files_downloaded=int(fetched), bytes_on_disk=int(row["bytes"]))


if __name__ == "__main__":
    main()
