"""Sample 300 paragraphs stratified by source for gold sentence-segmentation annotation (PRD step 5).

    python -m src.segment.sample_gold [--in-dir data/clean] [--out gold/to_annotate.txt] [--n 300] [--seed 42]
"""
import argparse
import random
from pathlib import Path

from ..build_v0 import ORDER
from ..common.io_utils import StageLog, open_out, read_lines

ROOT = Path(__file__).resolve().parents[2]


def reservoir_sample(path: Path, k: int, rng: random.Random) -> list[str]:
    res: list[str] = []
    i = 0
    for line in read_lines(path):
        line = line.strip()
        if not line:
            continue
        if len(res) < k:
            res.append(line)
        else:
            j = rng.randint(0, i)
            if j < k:
                res[j] = line
        i += 1
    return res


def sample_gold(in_dir: Path, out: Path, n: int = 300, seed: int = 42) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    sources = [(s, in_dir / f"{s}.txt") for s in ORDER if (in_dir / f"{s}.txt").exists()]
    if not sources:
        txt_files = sorted(in_dir.glob("*.txt"))
        sources = [(p.stem, p) for p in txt_files]
    if not sources:
        raise SystemExit(f"no source files in {in_dir}")

    per_src, rem = divmod(n, len(sources))
    sampled: list[tuple[str, str]] = []
    with StageLog("sample_gold", input=in_dir, output=out, n=n, seed=seed) as log:
        for idx, (src, path) in enumerate(sources):
            k = per_src + (1 if idx < rem else 0)
            paras = reservoir_sample(path, k, rng)
            sampled.extend((src, p) for p in paras)
            log.add(**{f"sampled_{src}": len(paras)})
        rng.shuffle(sampled)
        with open_out(out) as f, open_out(out.with_suffix(".sources.tsv")) as sf:
            sf.write("index\tsource\n")
            for idx, (src, p) in enumerate(sampled, 1):
                f.write(p + "\n\n")
                sf.write(f"{idx}\t{src}\n")
        log.add(total_sampled=len(sampled))
    return sampled


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, default=ROOT / "data" / "clean")
    ap.add_argument("--out", type=Path, default=ROOT / "gold" / "to_annotate.txt")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    sample_gold(args.in_dir, args.out, args.n, args.seed)


if __name__ == "__main__":
    main()
