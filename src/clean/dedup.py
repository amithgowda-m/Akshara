"""Global exact dedup and corpus_v1 (PRD step 4, rule 12).

    python -m src.clean.dedup [--in-dir data/interim] [--out-dir data/clean]
                              [--out-concat data/final/corpus_v1.txt] [--near-dup-sample 200000]

Key = first 8 bytes of md5(normalize(paragraph)). The first occurrence wins, in source
order wiki, indiccorp2, sangraha_v, sangraha_u, indiccorp1, news, pdf (the same order as
build_v0). Writes data/clean/<source>.txt, then concatenates them into corpus_v1.txt
(+ corpus_v1.sources.tsv, .offsets.tsv) with src.build_v0.build.
Duplicates per source and per source pair ("dup_source<-first_source") go to
outputs/stats/dedup.json. --near-dup-sample estimates the near-duplicate rate with
MinHash LSH (threshold 0.9, word 3-gram shingles) on a random sample of v1 paragraphs.
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from ..build_v0 import ORDER, build
from ..common.io_utils import StageLog, open_out, read_lines
from ..common.kannada import normalize

ROOT = Path(__file__).resolve().parents[2]


def key(paragraph: str) -> bytes:
    return hashlib.md5(normalize(paragraph).encode("utf-8")).digest()[:8]


def dedup(in_dir: Path, out_dir: Path, out_concat: Path, stats_path: Path,
          near_dup_sample: int = 0) -> dict:
    sources = [s for s in ORDER if (in_dir / f"{s}.clean.txt").exists()]
    first_seen: dict[bytes, int] = {}          # hash -> index of the source that kept it
    by_pair: Counter = Counter()
    per_source: dict[str, dict] = {}
    with StageLog("dedup", input=in_dir, output=out_dir) as log:
        for si, source in enumerate(sources):
            kept = dropped = 0
            out = out_dir / f"{source}.txt"
            tmp = out.with_name(out.name + ".tmp")
            with open_out(tmp) as f:
                pending_break = wrote_any = False
                for line in read_lines(in_dir / f"{source}.clean.txt"):
                    if not line.strip():
                        pending_break = wrote_any
                        continue
                    k = key(line)
                    if k in first_seen:
                        dropped += 1
                        by_pair[f"{source}<-{sources[first_seen[k]]}"] += 1
                        continue
                    first_seen[k] = si
                    if pending_break:
                        f.write("\n")
                        pending_break = False
                    f.write(line + "\n")
                    wrote_any = True
                    kept += 1
            tmp.replace(out)
            total = kept + dropped
            per_source[source] = {"paragraphs_in": total, "kept": kept, "duplicates": dropped,
                                  "duplicate_pct": round(100 * dropped / total, 3) if total else 0.0}
            log.add(paragraphs_in=total, kept=kept, duplicates=dropped)
            print(f"  {source}: {kept:,} kept, {dropped:,} duplicates ({per_source[source]['duplicate_pct']}%)")
        stats = {"sources": per_source, "duplicates_by_pair": dict(by_pair.most_common()),
                 "paragraphs_kept": sum(v["kept"] for v in per_source.values()),
                 "duplicates_removed": sum(v["duplicates"] for v in per_source.values())}
        log.set(**stats)
    del first_seen
    build(out_dir, out_concat, stage="build_v1")
    if near_dup_sample:
        stats["near_dup"] = near_dup_estimate(out_concat, near_dup_sample)
    with open_out(stats_path) as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    return stats


def near_dup_estimate(path: Path, sample: int, threshold: float = 0.9, seed: int = 42) -> dict:
    """Reservoir-sample paragraphs, then count those with a near-duplicate partner (MinHash LSH)."""
    from datasketch import MinHash, MinHashLSH
    rng = random.Random(seed)
    res: list[str] = []
    for i, line in enumerate(l for l in read_lines(path) if l.strip()):
        if len(res) < sample:
            res.append(line)
        else:
            j = rng.randint(0, i)
            if j < sample:
                res[j] = line
    lsh = MinHashLSH(threshold=threshold, num_perm=64)
    near = 0
    examples = []
    for i, line in enumerate(res):
        words = line.split()
        shingles = {" ".join(words[k:k + 3]) for k in range(max(1, len(words) - 2))}
        m = MinHash(num_perm=64, seed=seed)
        for s in shingles:
            m.update(s.encode("utf-8"))
        hits = lsh.query(m)
        if hits:
            near += 1
            if len(examples) < 5:
                examples.append({"a": res[int(hits[0])][:200], "b": line[:200]})
        lsh.insert(str(i), m)
    return {"sample": len(res), "threshold": threshold, "near_duplicates": near,
            "near_duplicate_pct": round(100 * near / len(res), 3) if res else 0.0, "examples": examples}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, default=ROOT / "data" / "interim")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "clean")
    ap.add_argument("--out-concat", type=Path, default=ROOT / "data" / "final" / "corpus_v1.txt")
    ap.add_argument("--stats", type=Path, default=ROOT / "outputs" / "stats" / "dedup.json")
    ap.add_argument("--near-dup-sample", type=int, default=0, help="e.g. 200000; 0 = skip")
    args = ap.parse_args(argv)
    dedup(args.in_dir, args.out_dir, args.out_concat, args.stats, args.near_dup_sample)


if __name__ == "__main__":
    main()
