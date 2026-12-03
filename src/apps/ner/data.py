"""Download, normalize, and convert Naamapadam Kannada NER Parquet files to CoNLL (PRD step 14).

    python -m src.apps.ner.data --dataset naamapadam [--out-dir data/final/ner/naamapadam]
    python -m src.apps.ner.data --dataset sample --out-dir data/final/ner/sample
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from ...common.io_utils import StageLog, open_out
from ...common.kannada import normalize

ROOT = Path(__file__).resolve().parents[3]

# AI4Bharat Naamapadam standard BIO label mapping
NAAMAPADAM_ID2TAG = {
    0: "O",
    1: "B-PER",
    2: "I-PER",
    3: "B-ORG",
    4: "I-ORG",
    5: "B-LOC",
    6: "I-LOC",
}

_SAMPLE_NER: list[tuple[list[str], list[str]]] = [
    (["ಬೆಂಗಳೂರಿನಲ್ಲಿ", "ಇಸ್ರೋ", "ವಿಜ್ಞಾನಿಗಳ", "ಸಭೆ", "ನಡೆಯಿತು", "."], ["B-LOC", "B-ORG", "O", "O", "O", "O"]),
    (["ಡಾ.", "ರಾಜ್‌ಕುಮಾರ್", "ಕರ್ನಾಟಕದ", "ಪ್ರಸಿದ್ಧ", "ನಟರಾಗಿದ್ದರು", "."], ["O", "B-PER", "B-LOC", "O", "O", "O"]),
    (["ಮೈಸೂರು", "ವಿಶ್ವವಿದ್ಯಾಲಯದಲ್ಲಿ", "ಕುವೆಂಪು", "ಅವರು", "ಬೋಧಿಸಿದರು", "."], ["B-ORG", "I-ORG", "B-PER", "O", "O", "O"]),
    (["ಎಚ್.ಡಿ.", "ದೇವೇಗೌಡ", "ಅವರು", "ಭಾರತದ", "ಪ್ರಧಾನಮಂತ್ರಿಯಾಗಿದ್ದರು", "."], ["B-PER", "I-PER", "O", "B-LOC", "O", "O"]),
    (["ಇನ್ಫೋಸಿಸ್", "ಸಂಸ್ಥೆಯು", "ಮೈಸೂರಿಗೆ", "ಹೊಸ", "ಕೇಂದ್ರ", "ತಂದಿತು", "."], ["B-ORG", "O", "B-LOC", "O", "O", "O", "O"]),
    (["ಸಿದ್ದರಾಮಯ್ಯ", "ಅವರು", "ಬೆಂಗಳೂರಿನಲ್ಲಿ", "ಕನ್ನಡ", "ಸಾಹಿತ್ಯ", "ಪರಿಷತ್ತು", "ಸಭೆಯಲ್ಲಿ", "ಮಾತನಾಡಿದರು", "."],
     ["B-PER", "O", "B-LOC", "B-ORG", "I-ORG", "I-ORG", "O", "O", "O"]),
    (["ಹಂಪಿ", "ಮತ್ತು", "ಬಾದಾಮಿ", "ಕರ್ನಾಟಕದ", "ಪ್ರಮುಖ", "ಪ್ರವಾಸಿ", "ತಾಣಗಳಾಗಿವೆ", "."],
     ["B-LOC", "O", "B-LOC", "B-LOC", "O", "O", "O", "O"]),
    (["ಬಿಎಂಟಿಸಿ", "ಬಸ್ಸುಗಳು", "ಬೆಂಗಳೂರಿನ", "ಎಲ್ಲಾ", "ಭಾಗಗಳಿಗೆ", "ಸಂಚರಿಸುತ್ತವೆ", "."],
     ["B-ORG", "O", "B-LOC", "O", "O", "O", "O"]),
    (["ವಿಶ್ವೇಶ್ವರಯ್ಯ", "ಅವರು", "ಮಂಡ್ಯ", "ಜಿಲ್ಲೆಯ", "ಕೃಷ್ಣರಾಜಸಾಗರ", "ಅಣೆಕಟ್ಟು", "ನಿರ್ಮಿಸಿದರು", "."],
     ["B-PER", "O", "B-LOC", "O", "B-LOC", "O", "O", "O"]),
    (["ಆರ್‌ಬಿಐ", "ಮುಂಬೈನಲ್ಲಿ", "ಹೊಸ", "ನಿಯಮ", "ಪ್ರಕಟಿಸಿದೆ", "."],
     ["B-ORG", "B-LOC", "O", "O", "O", "O"]),
]


def _extract_id2tag_from_schema(table) -> dict[int, str]:
    meta = table.schema.metadata or {}
    hf_raw = meta.get(b"huggingface")
    if hf_raw:
        try:
            hf_info = json.loads(hf_raw.decode("utf-8"))
            names = hf_info.get("info", {}).get("features", {}).get("ner_tags", {}).get("feature", {}).get("names")
            if names:
                return {i: str(n) for i, n in enumerate(names)}
        except Exception:
            pass
    return dict(NAAMAPADAM_ID2TAG)


def _clean_sentence(tokens: list[str], tags: list[str]) -> tuple[list[str], list[str]]:
    clean_toks: list[str] = []
    clean_tags: list[str] = []
    prev_type = None
    for tok, tag in zip(tokens, tags):
        ntok = normalize(str(tok)).replace(" ", "")
        if not ntok:
            continue
        t = str(tag).strip()
        if t.startswith("I-"):
            etype = t[2:]
            if prev_type != etype:
                t = f"B-{etype}"
        prev_type = t[2:] if t.startswith(("B-", "I-")) else None
        clean_toks.append(ntok)
        clean_tags.append(t)
    return clean_toks, clean_tags


def write_conll_split(sents: list[tuple[list[str], list[str]]], out_path: Path) -> dict:
    tag_counts: Counter[str] = Counter()
    ent_counts: Counter[str] = Counter()
    total_tokens = 0
    with open_out(out_path) as f:
        for toks, tags in sents:
            if not toks:
                continue
            for tok, tag in zip(toks, tags):
                f.write(f"{tok}\t{tag}\n")
                tag_counts[tag] += 1
                if tag.startswith("B-"):
                    ent_counts[tag[2:]] += 1
                total_tokens += 1
            f.write("\n")
    return {
        "sentences": len(sents),
        "tokens": total_tokens,
        "entities": dict(ent_counts),
        "tags": dict(tag_counts),
    }


def load_naamapadam_parquet(
    *,
    max_train_sents: int = 0,
    max_dev_sents: int = 0,
    max_test_sents: int = 0,
) -> dict[str, list[tuple[list[str], list[str]]]]:
    """Download Naamapadam `kn` Parquet shards via huggingface_hub and convert to BIO sentences."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_tree(
        "ai4bharat/naamapadam",
        repo_type="dataset",
        revision="refs/convert/parquet",
        path_in_repo="kn",
        recursive=True,
    )
    split_files: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for f in files:
        rname = getattr(f, "rfilename", "")
        if not rname.endswith(".parquet"):
            continue
        for sp in split_files:
            if f"kn/{sp}/" in rname:
                split_files[sp].append(rname)

    limits = {"train": max_train_sents, "validation": max_dev_sents, "test": max_test_sents}
    dst_names = {"train": "train", "validation": "dev", "test": "test"}
    out: dict[str, list[tuple[list[str], list[str]]]] = {}

    for hf_split, rpaths in split_files.items():
        sents: list[tuple[list[str], list[str]]] = []
        cap = limits[hf_split]
        for rp in sorted(rpaths):
            local_pq = hf_hub_download(
                repo_id="ai4bharat/naamapadam",
                repo_type="dataset",
                revision="refs/convert/parquet",
                filename=rp,
            )
            table = pq.read_table(local_pq, columns=["tokens", "ner_tags"])
            id2tag = _extract_id2tag_from_schema(table)
            toks_col = table["tokens"].to_pylist()
            tags_col = table["ner_tags"].to_pylist()
            for raw_toks, raw_tags in zip(toks_col, tags_col):
                str_tags = [id2tag.get(int(t), "O") if isinstance(t, int) else str(t) for t in raw_tags]
                ctoks, ctags = _clean_sentence(raw_toks, str_tags)
                if ctoks:
                    sents.append((ctoks, ctags))
                    if cap and len(sents) >= cap:
                        break
            if cap and len(sents) >= cap:
                break
        out[dst_names[hf_split]] = sents
    return out


def load_sample_ner() -> dict[str, list[tuple[list[str], list[str]]]]:
    """Deterministic small Kannada NER sample splits for smoke tests."""
    return {
        "train": _SAMPLE_NER[:6],
        "dev": _SAMPLE_NER[6:8],
        "test": _SAMPLE_NER[8:],
    }


def prepare_ner_dataset(
    dataset: str,
    out_dir: Path,
    *,
    max_train_sents: int = 0,
    max_dev_sents: int = 0,
    max_test_sents: int = 0,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with StageLog("ner_data", dataset=dataset, out_dir=out_dir) as log:
        if dataset == "sample":
            splits = load_sample_ner()
        elif dataset == "naamapadam":
            splits = load_naamapadam_parquet(
                max_train_sents=max_train_sents,
                max_dev_sents=max_dev_sents,
                max_test_sents=max_test_sents,
            )
        else:
            raise ValueError(f"Unknown NER dataset: {dataset}")

        stats = {}
        for split_name, sents in splits.items():
            stats[split_name] = write_conll_split(sents, out_dir / f"{split_name}.conll")
            log.add(**{f"{split_name}_sents": stats[split_name]["sentences"]})
        summary = {"dataset": dataset, "out_dir": str(out_dir), "splits": stats}
        (out_dir / "dataset_stats.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["naamapadam", "sample"], default="naamapadam")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--max-train-sents", type=int, default=0)
    ap.add_argument("--max-dev-sents", type=int, default=0)
    ap.add_argument("--max-test-sents", type=int, default=0)
    args = ap.parse_args(argv)
    out_dir = args.out_dir or (ROOT / "data" / "final" / "ner" / args.dataset)
    summary = prepare_ner_dataset(
        args.dataset,
        out_dir,
        max_train_sents=args.max_train_sents,
        max_dev_sents=args.max_dev_sents,
        max_test_sents=args.max_test_sents,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
