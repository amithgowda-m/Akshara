"""Download, normalize, and split Kannada text classification datasets (PRD step 13).

    python -m src.apps.classify.data --dataset indicnlp_news [--out-dir data/final/clf/indicnlp_news]
    python -m src.apps.classify.data --dataset sample --out-dir data/final/clf/sample
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from ...common.io_utils import StageLog, open_out
from ...common.kannada import normalize

ROOT = Path(__file__).resolve().parents[3]

# Balanced 3-class Kannada sample lines used for fast smoke runs when --dataset sample is selected.
_SAMPLE_EXAMPLES: list[tuple[str, str]] = [
    ("ಬೆಂಗಳೂರಿನಲ್ಲಿ ಭಾರತ ಮತ್ತು ಆಸ್ಟ್ರೇಲಿಯಾ ನಡುವೆ ರೋಚಕ ಕ್ರಿಕೆಟ್ ಪಂದ್ಯ ನಡೆಯಿತು.", "sports"),
    ("ಕರ್ನಾಟಕ ತಂಡವು ರಣಜಿ ಟ್ರೋಫಿ ಪಂದ್ಯಾವಳಿಯಲ್ಲಿ ಭರ್ಜರಿ ಜಯ ಸಾಧಿಸಿದೆ.", "sports"),
    ("ಒಲಿಂಪಿಕ್ಸ್ ಕ್ರೀಡಾಕೂಟದಲ್ಲಿ ಭಾರತೀಯ ಅಥ್ಲೀಟ್‌ಗಳು ಉತ್ತಮ ಪ್ರದರ್ಶನ ನೀಡಿದರು.", "sports"),
    ("ಫುಟ್ಬಾಲ್ ಪಂದ್ಯದಲ್ಲಿ ಬೆಂಗಳೂರು ಎಫ್‌ಸಿ ತಂಡವು ಎರಡು ಗೋಲುಗಳಿಂದ ಗೆದ್ದಿತು.", "sports"),
    ("ಟೆನಿಸ್ ಟೂರ್ನಿಯಲ್ಲಿ ಯುವ ಆಟಗಾರ ಸೆಮಿಫೈನಲ್ ಹಂತಕ್ಕೆ ಪ್ರವೇಶಿಸಿದ್ದಾರೆ.", "sports"),
    ("ಕಬಡ್ಡಿ ಲೀಗ್ ಪಂದ್ಯಾವಳಿಯಲ್ಲಿ ಬೆಂಗಳೂರು ಬುಲ್ಸ್ ತಂಡವು ಅಗ್ರಸ್ಥಾನದಲ್ಲಿದೆ.", "sports"),
    ("ಬ್ಯಾಡ್ಮಿಂಟನ್ ಚಾಂಪಿಯನ್‌ಶಿಪ್‌ನಲ್ಲಿ ಚಿನ್ನದ ಪದಕ ಗೆದ್ದು ದೇಶಕ್ಕೆ ಕೀರ್ತಿ ತಂದರು.", "sports"),
    ("ಕ್ರೀಡಾಂಗಣದಲ್ಲಿ ನಡೆದ ಅಥ್ಲೆಟಿಕ್ಸ್ ಸ್ಪರ್ಧೆಯಲ್ಲಿ ಹೊಸ ದಾಖಲೆ ನಿರ್ಮಾಣವಾಯಿತು.", "sports"),
    ("ಡಾ. ರಾಜ್‌ಕುಮಾರ್ ಕನ್ನಡ ಚಿತ್ರರಂಗದ ಮೇರು ನಟರಾಗಿ ಕೋಟ್ಯಂತರ ಅಭಿಮಾನಿಗಳನ್ನು ಗಳಿಸಿದ್ದರು.", "entertainment"),
    ("ಹೊಸ ಕನ್ನಡ ಚಲನಚಿತ್ರದ ಹಾಡುಗಳು ಸಾಮಾಜಿಕ ಜಾಲತಾಣಗಳಲ್ಲಿ ಭಾರೀ ಜನಪ್ರಿಯವಾಗಿವೆ.", "entertainment"),
    ("ಮೈಸೂರು ದಸರಾ ಸಾಂಸ್ಕೃತಿಕ ಕಾರ್ಯಕ್ರಮದಲ್ಲಿ ಸಂಗೀತ ಮತ್ತು ನೃತ್ಯ ಪ್ರದರ್ಶನ ನಡೆಯಿತು.", "entertainment"),
    ("ರಂಗಭೂಮಿ ನಾಟಕೋತ್ಸವವು ಪ್ರೇಕ್ಷಕರ ಮೆಚ್ಚುಗೆಗೆ ಪಾತ್ರವಾಯಿತು.", "entertainment"),
    ("ಕನ್ನಡ ಸಿನಿಮಾ ರಾಜ್ಯ ಚಲನಚಿತ್ರ ಪ್ರಶಸ್ತಿಗಳಲ್ಲಿ ಉತ್ತಮ ಚಿತ್ರ ಪ್ರಶಸ್ತಿ ಪಡೆಯಿತು.", "entertainment"),
    ("ಖ್ಯಾತ ಗಾಯಕಿಯ ಸಂಗೀತ ಕಚೇರಿಗೆ ಸಾವಿರಾರು ಅಭಿಮಾನಿಗಳು ಆಗಮಿಸಿದ್ದರು.", "entertainment"),
    ("ಟಿವಿ ಧಾರಾವಾಹಿಯ ವಿಶೇಷ ಸಂಚಿಕೆಯು ಪ್ರೇಕ್ಷಕರ ಗಮನ ಸೆಳೆದಿದೆ.", "entertainment"),
    ("ಚಿತ್ರೋತ್ಸವದಲ್ಲಿ ಅನೇಕ ಹೊಸ ನಿರ್ದೇಶಕರ ಕಿರುಚಿತ್ರಗಳು ಪ್ರದರ್ಶನಗೊಂಡವು.", "entertainment"),
    ("ಬೆಳಗಿನ ಯೋಗ ಮತ್ತು ನಡಿಗೆಯು ಆರೋಗ್ಯಕರ ಜೀವನಶೈಲಿಗೆ ಬಹಳ ಮುಖ್ಯವಾಗಿದೆ.", "lifestyle"),
    ("ಮಳೆಗಾಲದಲ್ಲಿ ರೋಗನಿರೋಧಕ ಶಕ್ತಿ ಹೆಚ್ಚಿಸಲು ಪೌಷ್ಟಿಕ ಆಹಾರ ಸೇವಿಸುವುದು ಉತ್ತಮ.", "lifestyle"),
    ("ಮನೆಯ ತೋಟದಲ್ಲಿ ಸಾವಯವ ತರಕಾರಿಗಳನ್ನು ಬೆಳೆಯುವ ಹವ್ಯಾಸ ಹೆಚ್ಚುತ್ತಿದೆ.", "lifestyle"),
    ("ಮೈಸೂರು ಮತ್ತು ಕೊಡಗು ಪ್ರವಾಸಿ ತಾಣಗಳಿಗೆ ವಾರಾಂತ್ಯದಲ್ಲಿ ಪ್ರವಾಸಿಗರು ಭೇಟಿ ನೀಡುತ್ತಾರೆ.", "lifestyle"),
    ("ಸಾಂಪ್ರದಾಯಿಕ ಕನ್ನಡ ಅಡುಗೆಗಳಲ್ಲಿ ರಾಗಿ ಮುದ್ದೆ ಮತ್ತು ಬಿಸಿಬೇಳೆ ಬಾತ್ ಪ್ರಸಿದ್ಧವಾಗಿವೆ.", "lifestyle"),
    ("ಮಾನಸಿಕ ಒತ್ತಡವನ್ನು ಕಡಿಮೆ ಮಾಡಲು ಪ್ರತಿದಿನ ಧ್ಯಾನ ಮಾಡುವುದು ಸಹಕಾರಿ.", "lifestyle"),
    ("ಪರಿಸರ ಸ್ನೇಹಿ ಬಟ್ಟೆ ಮತ್ತು ಪ್ಲಾಸ್ಟಿಕ್ ಮುಕ್ತ ಜೀವನ ಪದ್ಧತಿಗೆ ಜನರು ಒಲವು ತೋರುತ್ತಿದ್ದಾರೆ.", "lifestyle"),
    ("ನಿದ್ರೆಯ ಗುಣಮಟ್ಟವನ್ನು ಸುಧಾರಿಸಲು ರಾತ್ರಿ ಮೊಬೈಲ್ ಬಳಕೆಯನ್ನು ಕಡಿಮೆ ಮಾಡಬೇಕು.", "lifestyle"),
]


def write_jsonl_splits(
    splits: dict[str, list[dict]],
    out_dir: Path,
) -> dict:
    """Write {train,dev,test}.jsonl + label_map.json in UTF-8 LF format."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = sorted({row["label"] for rows in splits.values() for row in rows})
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    id2label = {str(idx): lbl for idx, lbl in enumerate(labels)}
    (out_dir / "label_map.json").write_text(
        json.dumps({"label2id": label2id, "id2label": id2label}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    counts: dict[str, dict[str, int]] = {}
    for split_name, rows in splits.items():
        with open_out(out_dir / f"{split_name}.jsonl") as f:
            for row in rows:
                rec = {
                    "text": row["text"],
                    "label": row["label"],
                    "label_id": label2id[row["label"]],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts[split_name] = dict(Counter(r["label"] for r in rows))
    summary = {
        "out_dir": str(out_dir),
        "labels": labels,
        "splits": {k: len(v) for k, v in splits.items()},
        "class_counts": counts,
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def stratified_split(
    records: list[dict],
    *,
    train_frac: float = 0.8,
    dev_frac: float = 0.1,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Deterministic stratified train/dev/test split."""
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_label[r["label"]].append(r)

    train, dev, test = [], [], []
    for lbl in sorted(by_label):
        items = list(by_label[lbl])
        rng.shuffle(items)
        n = len(items)
        n_train = max(1, int(round(n * train_frac)))
        n_dev = max(1, int(round(n * dev_frac))) if n >= 3 else 0
        if n_train + n_dev >= n and n >= 3:
            n_train = max(1, n - 2)
            n_dev = 1
        train.extend(items[:n_train])
        dev.extend(items[n_train : n_train + n_dev])
        test.extend(items[n_train + n_dev :] if (n_train + n_dev) < n else items[-1:])

    rng.shuffle(train)
    rng.shuffle(dev)
    rng.shuffle(test)
    return {"train": train, "dev": dev, "test": test}


def stratified_two_way(
    records: list[dict],
    *,
    first_frac: float = 0.9,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Deterministic stratified 2-way split (e.g. 90% train / 10% dev)."""
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_label[r["label"]].append(r)

    first, second = [], []
    for lbl in sorted(by_label):
        items = list(by_label[lbl])
        rng.shuffle(items)
        n = len(items)
        n_first = max(1, min(n - 1, int(round(n * first_frac)))) if n >= 2 else n
        first.extend(items[:n_first])
        second.extend(items[n_first:])
    rng.shuffle(first)
    rng.shuffle(second)
    return first, second


def _normalize_records(rows, text_fn, label_fn, max_per_class: int = 0, seed: int = 42) -> list[dict]:
    seen = set()
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        raw_txt = str(text_fn(row)).replace("\r", " ").replace("\n", " ")
        text = normalize(raw_txt)
        label = str(label_fn(row)).strip()
        if not text or not label:
            continue
        key = (text, label)
        if key in seen:
            continue
        seen.add(key)
        by_label[label].append({"text": text, "label": label})

    rng = random.Random(seed)
    out = []
    for lbl in sorted(by_label):
        items = by_label[lbl]
        if max_per_class and len(items) > max_per_class:
            rng.shuffle(items)
            items = items[:max_per_class]
        out.extend(items)
    return out


_INDICNLP_KN_LABELS = {"0": "entertainment", "1": "lifestyle", "2": "sports"}


def load_indicnlp_news(max_per_class: int = 0, seed: int = 42) -> dict[str, list[dict]]:
    """Load Kannada IndicNLP News from HuggingFace (Parquet-backed, no legacy loading script)."""
    from datasets import load_dataset

    errors = []
    for repo, cfg in [
        ("mteb/IndicNLPNewsClassification", "kn"),
        ("mteb/IndicNLPNewsClassification", None),
        ("Sakshamrzt/IndicNLP-Kannada", None),
    ]:
        try:
            ds = load_dataset(repo, cfg) if cfg else load_dataset(repo)
            splits: dict[str, list[dict]] = {}
            label_feat = None
            first_split = next(iter(ds.values()))
            if "label" in first_split.features and hasattr(first_split.features["label"], "int2str"):
                label_feat = first_split.features["label"]

            def _lbl(r):
                v = r.get("label", r.get("category", ""))
                if label_feat is not None and isinstance(v, int):
                    return label_feat.int2str(v)
                s = str(v).strip()
                if repo.startswith("mteb/IndicNLPNewsClassification") and s in _INDICNLP_KN_LABELS:
                    return _INDICNLP_KN_LABELS[s]
                return s

            def _txt(r):
                return r.get("text", r.get("article", r.get("sentence", "")))

            split_map = {"train": "train", "validation": "dev", "valid": "dev", "dev": "dev", "test": "test"}
            for hf_name, dst_name in split_map.items():
                if hf_name in ds:
                    splits[dst_name] = _normalize_records(ds[hf_name], _txt, _lbl, max_per_class=max_per_class, seed=seed)
            if "train" in splits and "test" in splits and "dev" not in splits:
                splits["train"], splits["dev"] = stratified_two_way(splits["train"], first_frac=0.9, seed=seed)
            if "train" in splits and "dev" in splits and "test" in splits:
                return splits
            all_rows = [r for sp in splits.values() for r in sp]
            if all_rows:
                return stratified_split(all_rows, seed=seed)
        except Exception as exc:
            errors.append(f"{repo}({cfg}): {exc}")
    raise RuntimeError("Could not load IndicNLP News Kannada dataset:\n" + "\n".join(errors))


def load_indicsentiment(max_per_class: int = 0, seed: int = 42) -> dict[str, list[dict]]:
    """Load Kannada IndicSentiment directly from HF Hub JSON files (no loading script)."""
    from huggingface_hub import hf_hub_download

    all_rows = []
    for fname in ("data/validation/kn.json", "data/test/kn.json"):
        p = hf_hub_download("ai4bharat/IndicSentiment", repo_type="dataset", filename=fname)
        with open(p, encoding="utf-8") as f:
            head = f.read(1)
            f.seek(0)
            items = json.load(f) if head == "[" else [json.loads(l) for l in f if l.strip()]
        for r in items:
            txt = r.get("INDIC REVIEW") or r.get("text") or ""
            lbl = r.get("LABEL") or r.get("label") or ""
            if txt and lbl:
                all_rows.append({"text": str(txt), "label": str(lbl)})
    normed = _normalize_records(all_rows, lambda x: x["text"], lambda x: x["label"], max_per_class=max_per_class, seed=seed)
    return stratified_split(normed, seed=seed)


def load_l3cube_indicnews(max_per_class: int = 0, seed: int = 42) -> dict[str, list[dict]]:
    """Load L3Cube-IndicNews Kannada SHC splits directly from HuggingFace/GitHub."""
    from datasets import load_dataset

    errors = []
    for repo, cfg in [("l3cube-pune/IndicNews", "kn-shc"), ("l3cube-pune/IndicNews", "kn")]:
        try:
            ds = load_dataset(repo, cfg)
            splits: dict[str, list[dict]] = {}
            split_map = {"train": "train", "validation": "dev", "valid": "dev", "dev": "dev", "test": "test"}
            for hf_name, dst_name in split_map.items():
                if hf_name in ds:
                    splits[dst_name] = _normalize_records(
                        ds[hf_name],
                        lambda r: r.get("text", r.get("headline", r.get("news", ""))),
                        lambda r: r.get("label", r.get("category", "")),
                        max_per_class=max_per_class,
                        seed=seed,
                    )
            if "train" in splits and "test" in splits:
                if "dev" not in splits:
                    sub = stratified_split(splits["train"], train_frac=0.9, dev_frac=0.1, seed=seed)
                    splits["train"] = sub["train"]
                    splits["dev"] = sub["dev"] + sub["test"]
                return splits
        except Exception as exc:
            errors.append(f"{repo}({cfg}): {exc}")
    raise RuntimeError("Could not load L3Cube-IndicNews Kannada dataset:\n" + "\n".join(errors))


def load_local_file(path: Path, text_col: str = "text", label_col: str = "label",
                    max_per_class: int = 0, seed: int = 42) -> dict[str, list[dict]]:
    """Load a local JSONL, CSV, or TSV file and produce a stratified train/dev/test split."""
    path = Path(path)
    raw_rows = []
    if path.suffix.lower() == ".jsonl":
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_rows.append(json.loads(line))
    else:
        delim = "\t" if path.suffix.lower() == ".tsv" else ","
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter=delim):
                raw_rows.append(row)
    normed = _normalize_records(raw_rows, lambda r: r[text_col], lambda r: r[label_col],
                                max_per_class=max_per_class, seed=seed)
    return stratified_split(normed, seed=seed)


def load_sample_dataset(seed: int = 42) -> dict[str, list[dict]]:
    """Build deterministic 3-class Kannada sample dataset for smoke tests."""
    records = [{"text": normalize(t), "label": l} for t, l in _SAMPLE_EXAMPLES]
    return stratified_split(records, train_frac=0.75, dev_frac=0.125, seed=seed)


def prepare_dataset(
    dataset: str,
    out_dir: Path,
    *,
    in_file: Path | None = None,
    text_col: str = "text",
    label_col: str = "label",
    max_per_class: int = 0,
    seed: int = 42,
) -> dict:
    with StageLog("classify_data", dataset=dataset, out_dir=out_dir) as log:
        if in_file is not None:
            splits = load_local_file(in_file, text_col=text_col, label_col=label_col,
                                     max_per_class=max_per_class, seed=seed)
        elif dataset == "sample":
            splits = load_sample_dataset(seed=seed)
        elif dataset == "indicnlp_news":
            splits = load_indicnlp_news(max_per_class=max_per_class, seed=seed)
        elif dataset == "l3cube_indicnews":
            splits = load_l3cube_indicnews(max_per_class=max_per_class, seed=seed)
        elif dataset == "indicsentiment":
            splits = load_indicsentiment(max_per_class=max_per_class, seed=seed)
        else:
            raise ValueError(f"Unknown dataset: {dataset}")

        summary = write_jsonl_splits(splits, out_dir)
        log.add(**{f"{k}_rows": v for k, v in summary["splits"].items()})
        log.set(labels=summary["labels"], class_counts=summary["class_counts"])
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["indicnlp_news", "l3cube_indicnews", "indicsentiment", "sample"],
                    default="indicnlp_news")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--in-file", type=Path, default=None, help="Optional local JSONL/CSV/TSV file")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--max-per-class", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    out_dir = args.out_dir or (ROOT / "data" / "final" / "clf" / args.dataset)
    summary = prepare_dataset(
        args.dataset,
        out_dir,
        in_file=args.in_file,
        text_col=args.text_col,
        label_col=args.label_col,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
