"""Evaluate sentence segmentation against gold/segmentation_gold.txt (PRD step 5).

    python -m src.segment.eval_segment --gold gold/segmentation_gold.txt [--abbr resources/kn_abbreviations.txt]
                                       [--errors outputs/segment_errors.tsv] [--no-baseline]
                                       [--a1 gold/ann1.txt --a2 gold/ann2.txt]
"""
import argparse
import json
import re
from pathlib import Path

from ..common.io_utils import StageLog, open_out
from ..common.kannada import akshara_len
from .segment import DEFAULT_ABBR, load_abbreviations, split_paragraph, split_paragraph_baseline

ROOT = Path(__file__).resolve().parents[2]
_CLOSERS = set("\"'”’)]»›")


def read_gold_paragraphs(path: Path) -> list[list[str]]:
    """Paragraphs separated by blank lines; one sentence per line inside."""
    paras: list[list[str]] = []
    cur: list[str] = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                if cur:
                    paras.append(cur)
                    cur = []
            else:
                cur.append(line)
    if cur:
        paras.append(cur)
    return paras


def boundary_offsets(sents: list[str]) -> tuple[str, set[int]]:
    """Return (non-whitespace text, set of internal boundary offsets in non-ws chars)."""
    no_ws_parts: list[str] = []
    offsets: set[int] = set()
    pos = 0
    for idx, s in enumerate(sents):
        compact = "".join(s.split())
        no_ws_parts.append(compact)
        pos += len(compact)
        if idx < len(sents) - 1:
            offsets.add(pos)
    return "".join(no_ws_parts), offsets


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def cohen_kappa(paras1: list[list[str]], paras2: list[list[str]]) -> float:
    """Boundary-level Cohen's kappa across candidate boundary positions (., ?, !, ।, ॥)."""
    tp = fp = fn = tn = 0
    for s1, s2 in zip(paras1, paras2):
        text, b1 = boundary_offsets(s1)
        _, b2 = boundary_offsets(s2)
        cands = {i + 1 for i, ch in enumerate(text) if ch in ".?!।॥"}
        all_pos = cands | b1 | b2
        for p in all_pos:
            in1, in2 = p in b1, p in b2
            if in1 and in2:
                tp += 1
            elif in1 and not in2:
                fp += 1
            elif not in1 and in2:
                fn += 1
            else:
                tn += 1
    total = tp + fp + fn + tn
    if not total:
        return 0.0
    po = (tp + tn) / total
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (total * total)
    return round((po - pe) / (1 - pe), 4) if pe < 1.0 else 1.0


def classify_error(no_ws: str, pos: int) -> str:
    ctx = no_ws[max(0, pos - 12):min(len(no_ws), pos + 12)]
    left = no_ws[max(0, pos - 10):pos]
    right = no_ws[pos:min(len(no_ws), pos + 6)]
    if any(c in _CLOSERS for c in left[-2:]):
        return "quote"
    if left and right and left[-1] == "." and left[-2:-1].isdigit() and right[0].isdigit():
        return "number"
    m = re.search(r"([\u0C80-\u0CFF]+)\.$", left)
    if m:
        if akshara_len(m.group(1)) <= 2:
            return "initial"
        return "abbreviation"
    if "." in ctx:
        return "abbreviation"
    return "other"


def evaluate_splitter(paras: list[list[str]], splitter, err_path: Path | None = None) -> dict:
    tp = fp = fn = 0
    errors: list[tuple[int, str, str, str]] = []
    for idx, gold_sents in enumerate(paras, 1):
        para_text = " ".join(gold_sents)
        pred_sents = splitter(para_text)
        no_ws_g, g_b = boundary_offsets(gold_sents)
        no_ws_p, p_b = boundary_offsets(pred_sents)
        if no_ws_g != no_ws_p:
            # Fallback: compare counts if text normalization changed non-ws chars
            pass
        tp += len(g_b & p_b)
        for p in sorted(p_b - g_b):
            fp += 1
            errors.append((idx, "FP", classify_error(no_ws_g, p),
                           no_ws_g[max(0, p - 15):min(len(no_ws_g), p + 15)]))
        for p in sorted(g_b - p_b):
            fn += 1
            errors.append((idx, "FN", classify_error(no_ws_g, p),
                           no_ws_g[max(0, p - 15):min(len(no_ws_g), p + 15)]))
    if err_path is not None:
        with open_out(err_path) as f:
            f.write("para_idx\tkind\terror_type\tcontext\n")
            for idx, kind, etype, ctx in errors:
                f.write(f"{idx}\t{kind}\t{etype}\t{ctx}\n")
    res = prf(tp, fp, fn)
    res["errors"] = len(errors)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", type=Path, default=ROOT / "gold" / "segmentation_gold.txt")
    ap.add_argument("--abbr", type=Path, default=DEFAULT_ABBR)
    ap.add_argument("--errors", type=Path, default=ROOT / "outputs" / "segment_errors.tsv")
    ap.add_argument("--stats", type=Path, default=ROOT / "outputs" / "stats" / "segmentation_eval.json")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--a1", type=Path, default=None, help="annotator 1 file for kappa")
    ap.add_argument("--a2", type=Path, default=None, help="annotator 2 file for kappa")
    args = ap.parse_args(argv)

    paras = read_gold_paragraphs(args.gold)
    abbrs = load_abbreviations(args.abbr)
    with StageLog("eval_segment", gold=args.gold, paragraphs=len(paras)) as log:
        ours = evaluate_splitter(paras, lambda t: split_paragraph(t, abbrs), args.errors)
        results = {"paragraphs": len(paras), "ours": ours}
        if not args.no_baseline:
            try:
                results["baseline"] = evaluate_splitter(paras, split_paragraph_baseline)
            except Exception as e:
                results["baseline_error"] = str(e)
        if args.a1 and args.a2:
            results["kappa"] = cohen_kappa(read_gold_paragraphs(args.a1), read_gold_paragraphs(args.a2))
        with open_out(args.stats) as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        log.set(**results)


if __name__ == "__main__":
    main()
