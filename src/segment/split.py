"""Deterministic 90/10 train/heldout split by sentence MD5 (PRD section 4, step 6).

    python -m src.segment.split [--in data/final/sentences_v1.txt]
                                [--train data/final/train.txt] [--heldout data/final/heldout.txt]

A sentence goes to heldout if int(md5(sentence.encode('utf-8')).hexdigest(), 16) % 10 == 0, else train.
"""
import argparse
import hashlib
from pathlib import Path

from ..common.io_utils import StageLog, open_out, read_lines

ROOT = Path(__file__).resolve().parents[2]


def is_heldout(sentence: str) -> bool:
    return int(hashlib.md5(sentence.encode("utf-8")).hexdigest(), 16) % 10 == 0


def split_sentences(inp: Path, train_out: Path, heldout_out: Path) -> dict[str, int]:
    t_tmp = train_out.with_name(train_out.name + ".tmp")
    h_tmp = heldout_out.with_name(heldout_out.name + ".tmp")
    with StageLog("split", input=inp, train=train_out, heldout=heldout_out) as log, \
            open_out(t_tmp) as ft, open_out(h_tmp) as fh:
        for line in read_lines(inp):
            s = line.strip()
            if not s:
                continue
            log.add(total=1)
            if is_heldout(s):
                fh.write(s + "\n")
                log.add(heldout=1)
            else:
                ft.write(s + "\n")
                log.add(train=1)
        counts = dict(log.counts)
    t_tmp.replace(train_out)
    h_tmp.replace(heldout_out)
    total = counts.get("total", 0)
    held = counts.get("heldout", 0)
    pct = 100 * held / total if total else 0.0
    print(f"  train={counts.get('train', 0):,} heldout={held:,} ({pct:.2f}%)")
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, default=ROOT / "data" / "final" / "sentences_v1.txt")
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "final" / "train.txt")
    ap.add_argument("--heldout", type=Path, default=ROOT / "data" / "final" / "heldout.txt")
    args = ap.parse_args(argv)
    split_sentences(args.inp, args.train, args.heldout)


if __name__ == "__main__":
    main()
