"""Sample 500 Kannada sentences and auto-prelabel as a silver NER CoNLL set (PRD step 14).

    python -m src.apps.ner.sample_gold --in data/final/ner/naamapadam/test.conll --out eval_sets/ner_gold_500.conll
"""
import argparse
import random
from pathlib import Path

from ...common.io_utils import StageLog, open_out, read_lines
from ...common.tokenizer import tokenize
from .gazetteer import read_conll, tag_tokens_gazetteer
from .predict import _resolve_ner_dir, tag

ROOT = Path(__file__).resolve().parents[3]
SILVER_HEADER = "# AUTO-PRELABELLED, NOT HUMAN-REVIEWED"


def build_silver_conll(
    inp: Path,
    out_path: Path,
    *,
    n: int = 500,
    seed: int = 42,
    model: str = "crf",
    ner_dir: Path | None = None,
) -> dict:
    inp = Path(inp)
    rng = random.Random(seed)

    if inp.suffix.lower() == ".conll":
        sents_toks, _ = read_conll(inp)
    else:
        sents_toks = [tokenize(line) for line in read_lines(inp) if line.strip()]
        sents_toks = [s for s in sents_toks if len(s) >= 3]

    indices = list(range(len(sents_toks)))
    rng.shuffle(indices)
    chosen = [sents_toks[i] for i in sorted(indices[: min(n, len(indices))])]

    has_crf = _resolve_ner_dir(model, ner_dir=ner_dir) is not None
    used_model = model if has_crf else "gazetteer"

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    with StageLog("ner_sample_gold", input=inp, output=out_path, model=used_model) as log:
        with open_out(out_path) as f:
            f.write(SILVER_HEADER + "\n")
            for toks in chosen:
                if has_crf:
                    pairs = tag(" ".join(toks), model=model, ner_dir=ner_dir)
                    if len(pairs) != len(toks):
                        # Preserve exact token boundaries via gazetteer fallback if retokenization differs
                        from .crf import sent_to_features
                        from .predict import _load_crf_bundle

                        bundle = _load_crf_bundle(_resolve_ner_dir(model, ner_dir=ner_dir))
                        feats = sent_to_features(
                            toks,
                            use_suffix=bool(bundle.get("use_suffix", True)),
                            use_gazetteer=bool(bundle.get("use_gazetteer", True)),
                        )
                        pred_tags = bundle["crf"].predict_single(feats)
                        pairs = list(zip(toks, pred_tags))
                else:
                    pairs = list(zip(toks, tag_tokens_gazetteer(toks)))
                for tok, tg in pairs:
                    f.write(f"{tok}\t{tg}\n")
                    total_tokens += 1
                f.write("\n")
        log.add(sentences=len(chosen), tokens=total_tokens)
    return {"sentences": len(chosen), "tokens": total_tokens, "model": used_model, "out": str(out_path)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, default=ROOT / "data" / "final" / "ner" / "naamapadam" / "test.conll")
    ap.add_argument("--out", type=Path, default=ROOT / "eval_sets" / "ner_gold_500.conll")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="crf")
    args = ap.parse_args(argv)

    res = build_silver_conll(args.inp, args.out, n=args.n, seed=args.seed, model=args.model)
    print(res)


if __name__ == "__main__":
    main()
