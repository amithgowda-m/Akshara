"""Kannada NER gazetteer baseline with case-suffix stripping (PRD step 14).

    python -m src.apps.ner.gazetteer --text "ಬೆಂಗಳೂರಿನಲ್ಲಿ ಇಸ್ರೋ ವಿಜ್ಞಾನಿಗಳ ಸಭೆ ನಡೆಯಿತು."
    python -m src.apps.ner.gazetteer --in eval_sets/ner_gold_500.conll --out outputs/stats/ner_gazetteer.json
"""
import argparse
import json
from pathlib import Path

from ...common.io_utils import StageLog, read_lines
from ...common.kannada import normalize
from ...common.tokenizer import tokenize

ROOT = Path(__file__).resolve().parents[3]

LOC_GAZETTEER: set[str] = {
    "ಕರ್ನಾಟಕ", "ಭಾರತ", "ಬೆಂಗಳೂರು", "ಮೈಸೂರು", "ಮಂಗಳೂರು", "ಹುಬ್ಬಳ್ಳಿ", "ಧಾರವಾಡ",
    "ಬೆಳಗಾವಿ", "ಶಿವಮೊಗ್ಗ", "ತುಮಕೂರು", "ದಾವಣಗೆರೆ", "ಬಳ್ಳಾರಿ", "ವಿಜಯಪುರ", "ಕಲಬುರಗಿ",
    "ಉಡುಪಿ", "ಕೊಡಗು", "ಹಾಸನ", "ಚಿಕ್ಕಮಗಳೂರು", "ರಾಯಚೂರು", "ಬಾಗಲಕೋಟೆ", "ಗದಗ",
    "ಹಾವೇರಿ", "ಕೋಲಾರ", "ಮಂಡ್ಯ", "ಚಿತ್ರದುರ್ಗ", "ಬೀದರ್", "ಯಾದಗಿರಿ", "ಚಾಮರಾಜನಗರ",
    "ಕೊಪ್ಪಳ", "ರಾಮನಗರ", "ಚಿಕ್ಕಬಳ್ಳಾಪುರ", "ಉತ್ತರ ಕನ್ನಡ", "ದಕ್ಷಿಣ ಕನ್ನಡ",
    "ದೆಹಲಿ", "ನವದೆಹಲಿ", "ಮುಂಬೈ", "ಚೆನ್ನೈ", "ಹೈದರಾಬಾದ್", "ಕೋಲ್ಕತ್ತಾ", "ಪುಣೆ",
    "ಹಂಪಿ", "ಬಾದಾಮಿ", "ಐಹೊಳೆ", "ಪಟ್ಟದಕಲ್ಲು", "ಶ್ರವಣಬೆಳಗೊಳ", "ಗೋಕರ್ಣ", "ಮುರುಡೇಶ್ವರ",
    "ಮಡಿಕೇರಿ", "ಕಾರವಾರ", "ಭಟ್ಕಳ", "ತಿರುಪತಿ", "ವಾರಣಾಸಿ", "ಅಮೆರಿಕ", "ಲಂಡನ್", "ಚೀನಾ",
}

PER_GAZETTEER: set[str] = {
    "ರಾಜ್‌ಕುಮಾರ್", "ರಾಜ್ಕುಮಾರ್", "ಕುವೆಂಪು", "ಬೇಂದ್ರೆ", "ಶಿವರಾಮ ಕಾರಂತ", "ಕಾರಂತ",
    "ಮಾಸ್ತಿ", "ಗಿರೀಶ್ ಕಾರ್ನಾಡ್", "ಕಾರ್ನಾಡ್", "ಅಂಬರೀಶ್", "ವಿಷ್ಣುವರ್ಧನ್", "ಶಂಕರನಾಗ್",
    "ದೇವೇಗೌಡ", "ಬಸವಣ್ಣ", "ಅಲ್ಲಮಪ್ರಭು", "ಅಕ್ಕಮಹಾದೇವಿ", "ಪುರಂದರದಾಸ", "ಕನಕದಾಸ",
    "ವಿಶ್ವೇಶ್ವರಯ್ಯ", "ಸಿದ್ದರಾಮಯ್ಯ", "ಯಡಿಯೂರಪ್ಪ", "ಕುಮಾರಸ್ವಾಮಿ", "ರಾಮಯ್ಯ",
    "ಕೃಷ್ಣಮೂರ್ತಿ", "ನಾರಾಯಣ", "ಲಕ್ಷ್ಮಿ", "ಸೀತಾ", "ಗಾಂಧಿ", "ನೆಹರು", "ಅಂಬೇಡ್ಕರ್",
    "ಮೋದಿ", "ಸರ್ವಜ್ಞ", "ಪಂಪ", "ರನ್ನ", "ಜನ್ನ",
}

ORG_GAZETTEER: set[str] = {
    "ಇಸ್ರೋ", "ಬಿಎಂಟಿಸಿ", "ಕೆಎಸ್‌ಆರ್‌ಟಿಸಿ", "ಬಿಬಿಎಂಪಿ", "ಇನ್ಫೋಸಿಸ್", "ವಿಪ್ರೋ",
    "ಆರ್‌ಬಿಐ", "ಎಚ್‌ಎಎಲ್", "ಬಿಇಎಲ್", "ಡಿಆರ್‌ಡಿಒ", "ಕಾಂಗ್ರೆಸ್", "ಬಿಜೆಪಿ", "ಜೆಡಿಎಸ್",
    "ಬೆಂಗಳೂರು ವಿಶ್ವವಿದ್ಯಾಲಯ", "ಮೈಸೂರು ವಿಶ್ವವಿದ್ಯಾಲಯ", "ಕರ್ನಾಟಕ ಸರ್ಕಾರ", "ಭಾರತ ಸರ್ಕಾರ",
    "ಕನ್ನಡ ಸಾಹಿತ್ಯ ಪರಿಷತ್ತು", "ಸುಪ್ರೀಂ ಕೋರ್ಟ್", "ಹೈಕೋರ್ಟ್", "ಯುನೆಸ್ಕೋ", "ನಾಸಾ",
    "ಬೆಂಗಳೂರು ಎಫ್‌ಸಿ", "ಬೆಂಗಳೂರು ಬುಲ್ಸ್", "ಆರ್‌ಸಿಬಿ",
}

# Ordered longest-first so compound plural+case suffixes strip cleanly before base endings.
_CASE_SUFFIXES: tuple[str, ...] = (
    "ಗಳಲ್ಲಿರುವ", "ಗಳಲ್ಲಿಯೂ", "ಗಳಿಂದಲೇ", "ಗಳಲ್ಲಿ", "ಗಳಿಗೆ", "ಗಳಿಂದ", "ಗಳನ್ನು", "ಗಳ",
    "ನಲ್ಲಿಯೂ", "ನಲ್ಲಿ", "ಯಲ್ಲಿ", "ದಲ್ಲಿ", "ಇನಲ್ಲಿ",
    "ಗೆ", "ಕ್ಕೆ", "ಯಿಂದ", "ದಿಂದ", "ನಿಂದ", "ಇಂದ",
    "ಯನ್ನು", "ವನ್ನು", "ಅನ್ನು", "ನ್ನು",
    "ದವರ", "ನವರ", "ಯವರ",
    "ಗಳ", "ಗಳು", "ದ", "ನ", "ರ", "ಯ", "ಗೆ", "ವು", "ಉ",
)


def strip_case_suffix(token: str) -> list[str]:
    """Return candidate normalized Kannada stems after stripping common agglutinative case suffixes."""
    tok = normalize(token)
    if not tok:
        return []
    candidates: list[str] = [tok]

    # Handle u-stem sandhi: ಬೆಂಗಳೂರಿನಲ್ಲಿ -> ಬೆಂಗಳೂರಿ -> ಬೆಂಗಳೂರು; ಮೈಸೂರಿಗೆ -> ಮೈಸೂರಿ -> ಮೈಸೂರು
    for sfx in ("ಇನಲ್ಲಿ", "ಿನಲ್ಲಿ", "ಇಗೆ", "ಿಗೆ", "ಇಂದ", "ಿಂದ", "ಇನ", "ಿನ"):
        if tok.endswith(sfx) and len(tok) > len(sfx) + 1:
            stem = tok[: -len(sfx)]
            candidates.append(stem + "\u0CC1")  # + ು (e.g. ಬೆಂಗಳೂರ್ + ು -> ಬೆಂಗಳೂರು)
            candidates.append(stem)

    for sfx in _CASE_SUFFIXES:
        if tok.endswith(sfx) and len(tok) > len(sfx) + 1:
            stem = tok[: -len(sfx)]
            candidates.append(stem)
            # If stripping left a bare consonant/virama-less stem that corresponds to -ಉ nouns
            if not stem.endswith(("\u0CC1", "\u0CBE", "\u0CBF", "\u0CC0", "\u0CC2", "\u0CC6", "\u0CC7", "\u0CCA", "\u0CCB")):
                candidates.append(stem + "\u0CC1")

    # Preserve order while deduplicating
    seen = set()
    out = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def gazetteer_flags(token: str) -> dict[str, bool]:
    """Return boolean LOC/PER/ORG gazetteer match flags after suffix stripping."""
    cands = strip_case_suffix(token)
    return {
        "gaz_loc": any(c in LOC_GAZETTEER for c in cands),
        "gaz_per": any(c in PER_GAZETTEER for c in cands),
        "gaz_org": any(c in ORG_GAZETTEER for c in cands),
    }


def _match_entity_type(phrase: str) -> str | None:
    for c in strip_case_suffix(phrase):
        if c in LOC_GAZETTEER:
            return "LOC"
        if c in PER_GAZETTEER:
            return "PER"
        if c in ORG_GAZETTEER:
            return "ORG"
    return None


def tag_tokens_gazetteer(tokens: list[str]) -> list[str]:
    """Tag a token sequence with BIO labels using multi-word then single-token gazetteer lookup."""
    n = len(tokens)
    tags = ["O"] * n
    i = 0
    while i < n:
        matched = False
        # Try 3-token and 2-token spans first for multi-word organizations/names
        for span in (3, 2):
            if i + span <= n:
                phrase = " ".join(tokens[i : i + span])
                etype = _match_entity_type(phrase)
                if etype:
                    tags[i] = f"B-{etype}"
                    for j in range(i + 1, i + span):
                        tags[j] = f"I-{etype}"
                    i += span
                    matched = True
                    break
        if matched:
            continue
        etype = _match_entity_type(tokens[i])
        if etype:
            tags[i] = f"B-{etype}"
        i += 1
    return tags


def read_conll(path: Path) -> tuple[list[list[str]], list[list[str]]]:
    """Read two-column CoNLL (`token<tab/space>tag`) sentences separated by blank lines."""
    sents_tokens: list[list[str]] = []
    sents_tags: list[list[str]] = []
    cur_toks: list[str] = []
    cur_tags: list[str] = []
    for line in read_lines(path):
        s = line.strip()
        if s.startswith("#"):
            continue
        if not s:
            if cur_toks:
                sents_tokens.append(cur_toks)
                sents_tags.append(cur_tags)
                cur_toks, cur_tags = [], []
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        cur_toks.append(parts[0])
        cur_tags.append(parts[-1])
    if cur_toks:
        sents_tokens.append(cur_toks)
        sents_tags.append(cur_tags)
    return sents_tokens, sents_tags


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="", help="Single Kannada sentence to tag")
    ap.add_argument("--in", dest="inp", type=Path, default=None, help="CoNLL file to evaluate")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.text:
        toks = tokenize(args.text)
        tags = tag_tokens_gazetteer(toks)
        print(json.dumps(list(zip(toks, tags)), ensure_ascii=False, indent=2))
        return

    if args.inp:
        from seqeval.metrics import classification_report, f1_score

        with StageLog("ner_gazetteer", input=args.inp, output=args.out or "") as log:
            sents, gold = read_conll(args.inp)
            preds = [tag_tokens_gazetteer(s) for s in sents]
            overall_f1 = round(float(f1_score(gold, preds)), 4)
            rep = classification_report(gold, preds, output_dict=True, zero_division=0)
            out_data = {"sentences": len(sents), "overall_f1": overall_f1, "report": rep}
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
            log.set(overall_f1=overall_f1, sentences=len(sents))
            print(json.dumps(out_data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

