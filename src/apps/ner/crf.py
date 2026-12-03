"""CRF Kannada NER tagger with 1-4 akshara affixes & suffix ablation (PRD step 14).

    python -m src.apps.ner.crf --train data/final/ner/naamapadam/train.conll --test data/final/ner/naamapadam/test.conll
    python -m src.apps.ner.crf --train ... --test ... --no-suffix   # ablation without suffix features
"""
import argparse
import json
from pathlib import Path

import joblib

from ...common.io_utils import StageLog
from ...common.kannada import VIRAMA, aksharas, normalize, token_class
from ...models.runs import RUNS_PATH, log_run
from .gazetteer import gazetteer_flags, read_conll

ROOT = Path(__file__).resolve().parents[3]


def token_features(
    tokens: list[str],
    i: int,
    *,
    use_suffix: bool = True,
    use_gazetteer: bool = True,
) -> dict[str, str | int | bool | float]:
    """Extract Kannada-aware CRF features (word, 1-4 akshara affixes, neighbours, gazetteer)."""
    raw = tokens[i]
    word = normalize(raw)
    tcls = token_class(word)
    aks = aksharas(word) if word else []

    feats: dict[str, str | int | bool | float] = {
        "bias": 1.0,
        "word": word,
        "word.lower": word.lower() if word.isascii() else word,
        "token_class": tcls,
        "is_number": tcls == "num",
        "is_punct": tcls == "punct",
        "is_latin": tcls == "latin",
        "has_virama": VIRAMA in word,
        "akshara_len": len(aks),
        "BOS": i == 0,
        "EOS": i == len(tokens) - 1,
    }

    if use_suffix and aks:
        for k in range(1, 5):
            if len(aks) >= k:
                feats[f"pref_{k}"] = "".join(aks[:k])
                feats[f"suf_{k}"] = "".join(aks[-k:])

    if use_gazetteer:
        feats.update(gazetteer_flags(word))

    for offset, tag in ((-2, "-2"), (-1, "-1"), (1, "+1"), (2, "+2")):
        j = i + offset
        if 0 <= j < len(tokens):
            nb = normalize(tokens[j])
            nb_cls = token_class(nb)
            feats[f"{tag}:word"] = nb
            feats[f"{tag}:class"] = nb_cls
            feats[f"{tag}:is_number"] = nb_cls == "num"
            feats[f"{tag}:has_virama"] = VIRAMA in nb
            if abs(offset) == 1:
                if use_suffix:
                    nb_aks = aksharas(nb)
                    for k in (1, 2):
                        if len(nb_aks) >= k:
                            feats[f"{tag}:suf_{k}"] = "".join(nb_aks[-k:])
                if use_gazetteer:
                    for gk, gv in gazetteer_flags(nb).items():
                        feats[f"{tag}:{gk}"] = gv
    return feats


def sent_to_features(
    tokens: list[str],
    *,
    use_suffix: bool = True,
    use_gazetteer: bool = True,
) -> list[dict]:
    return [
        token_features(tokens, i, use_suffix=use_suffix, use_gazetteer=use_gazetteer)
        for i in range(len(tokens))
    ]


def train_crf(
    train_path: Path,
    test_path: Path,
    out_dir: Path,
    *,
    use_suffix: bool = True,
    use_gazetteer: bool = True,
    c1: float = 0.1,
    c2: float = 0.1,
    max_iterations: int = 100,
    max_train_sents: int = 0,
    runs_path: Path = RUNS_PATH,
    dataset_name: str = "naamapadam",
    seed: int = 42,
) -> dict:
    """Train sklearn-crfsuite NER model and log seqeval entity F1 to runs.csv."""
    try:
        import sklearn_crfsuite
        from seqeval.metrics import classification_report, f1_score
    except ImportError as exc:
        raise RuntimeError(
            "sklearn-crfsuite and seqeval are required to train CRF NER. "
            "Install them via: pip install sklearn-crfsuite seqeval"
        ) from exc

    model_name = "crf" if use_suffix else "crf_no_suffix"
    train_toks, train_tags = read_conll(train_path)
    test_toks, test_tags = read_conll(test_path)
    if max_train_sents and len(train_toks) > max_train_sents:
        train_toks = train_toks[:max_train_sents]
        train_tags = train_tags[:max_train_sents]

    with StageLog("ner_crf", model=model_name, train=train_path, test=test_path,
                  use_suffix=use_suffix, train_sents=len(train_toks)) as log:
        X_train = [sent_to_features(s, use_suffix=use_suffix, use_gazetteer=use_gazetteer) for s in train_toks]
        X_test = [sent_to_features(s, use_suffix=use_suffix, use_gazetteer=use_gazetteer) for s in test_toks]

        crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs",
            c1=c1,
            c2=c2,
            max_iterations=max_iterations,
            all_possible_transitions=True,
        )
        crf.fit(X_train, train_tags)
        preds = crf.predict(X_test)
        overall_f1 = round(float(f1_score(test_tags, preds)), 4)
        rep = classification_report(test_tags, preds, output_dict=True, zero_division=0)

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"crf": crf, "use_suffix": use_suffix, "use_gazetteer": use_gazetteer}, out_dir / "model.joblib")
        cfg = {
            "model": model_name,
            "dataset": dataset_name,
            "use_suffix": use_suffix,
            "use_gazetteer": use_gazetteer,
            "c1": c1,
            "c2": c2,
            "max_iterations": max_iterations,
            "train_sents": len(train_toks),
            "test_sents": len(test_toks),
            "overall_f1": overall_f1,
            "per_type": {
                k: {
                    "precision": round(float(rep[k]["precision"]), 4),
                    "recall": round(float(rep[k]["recall"]), 4),
                    "f1": round(float(rep[k]["f1-score"]), 4),
                    "support": int(rep[k]["support"]),
                }
                for k in ("PER", "LOC", "ORG")
                if k in rep
            },
            "seed": seed,
        }
        (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

        log_run(
            component="ner",
            model=model_name,
            metric="entity_f1",
            value=overall_f1,
            member="D",
            config_file="",
            data_version=dataset_name,
            split="test",
            seed=seed,
            notes=f"use_suffix={use_suffix}",
            runs_path=runs_path,
        )
        for ent in ("PER", "LOC", "ORG"):
            if ent in rep:
                log_run(
                    component="ner",
                    model=model_name,
                    metric=f"f1_{ent.lower()}",
                    value=round(float(rep[ent]["f1-score"]), 4),
                    member="D",
                    config_file="",
                    data_version=dataset_name,
                    split="test",
                    seed=seed,
                    notes=f"use_suffix={use_suffix}",
                    runs_path=runs_path,
                )
        log.set(overall_f1=overall_f1)
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "final" / "ner" / "naamapadam" / "train.conll")
    ap.add_argument("--test", type=Path, default=ROOT / "data" / "final" / "ner" / "naamapadam" / "test.conll")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--no-suffix", action="store_true", help="Disable 1-4 akshara affix features (ablation)")
    ap.add_argument("--no-gazetteer", action="store_true", help="Disable gazetteer features")
    ap.add_argument("--c1", type=float, default=0.1)
    ap.add_argument("--c2", type=float, default=0.1)
    ap.add_argument("--max-iterations", type=int, default=100)
    ap.add_argument("--max-train-sents", type=int, default=0)
    ap.add_argument("--dataset", default="naamapadam")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    use_suffix = not args.no_suffix
    name = "crf" if use_suffix else "crf_no_suffix"
    out_dir = args.out_dir or (ROOT / "models" / "ner" / name)
    cfg = train_crf(
        args.train,
        args.test,
        out_dir,
        use_suffix=use_suffix,
        use_gazetteer=not args.no_gazetteer,
        c1=args.c1,
        c2=args.c2,
        max_iterations=args.max_iterations,
        max_train_sents=args.max_train_sents,
        dataset_name=args.dataset,
        seed=args.seed,
    )
    print(json.dumps(cfg, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

