"""Assemble report/final_report.md from stage chapters, observations.md, and runs.csv (PRD step 16).

    python scripts/assemble_report.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"

# Replace any machine-specific absolute plot URLs from earlier stage chapters with relative paths.
_ABS_PLOT_RE = re.compile(r"file:///[^)\s]+/plots/([^)\s]+)")

_CHAPTER_1 = """## Chapter 1. Introduction: Kannada Script, Morphology, and Goals

**Akshara** builds an end-to-end, reproducible Kannada Natural Language Processing pipeline from raw web and dump sources to clean corpora, linguistic analyses, subword tokenizers, word embeddings, language models, downstream classifiers, Named Entity Recognition (NER) taggers, and an offline interactive demo.

Kannada (`kn`, ISO 639-1) is an agglutinative Dravidian language written in an abugida script (Unicode block `U+0C80–U+0CFF`, digits `U+0CE6–U+0CEF`):
- **Rich Agglutination:** Roots combine productively with plural, case, tense, and clitic suffixes (e.g., `ಮನೆಗಳಲ್ಲಿ` = `ಮನೆ + ಗಳ + ಅಲ್ಲಿ`), inflating surface word-type counts and tail sparsity.
- **Unicode Combining Marks:** Vowel signs, virama (`್`, `U+0CCD`), anusvara (`ಂ`), and visarga (`ಃ`) attach to consonants, causing naive regexes like Python's `\\w+` to fracture words mid-syllable.
- **Unicameral Orthography:** Kannada has no upper/lower case, removing capitalization cues for both sentence boundary detection and named entity recognition.

| Metric | Target | Achieved |
| --- | --- | --- |
| Cleaned corpus size (`corpus_v1.txt`) | 50M+ (stretch 200M+) | **201,259,138** tokens (`164,074,256` Kannada words) |
| Kannada share of word tokens (`v1`) | $\\ge$ 98% (stretch 99.5%) | **99.167%** |
| Exact-duplicate paragraphs (`v1`) | < 1% | **0%** (`201,614` removed) |
| Sentence segmentation F1 (`gold/segmentation_gold.txt`) | $\\ge$ 0.95 | **0.9859** (vs IndicNLP `0.9489`) |
| Observations logged with evidence | 25+ (stretch 50) | **49** (`O1–O49`) |
"""

_CHAPTER_10 = """## Chapter 10. Offline Demo App

`src/apps/demo/app.py` packages all pipeline components into a 7-tab offline Gradio web application runnable via `python -m src.apps.demo.app`:

1. **Corpus Explorer:** `v0` vs `v1` statistics, corpus plots (`zipf.png`, `heaps.png`, `coverage_v1.png`, `heldout_oov.png`), and word rank/frequency lookup.
2. **Clean & Segment:** Live application of Stage 1 cleaning rules (`r01_markup`, `r04_zero_width`, `r05_control_space`, `r06_urls`) and Stage 2 `split_paragraph`.
3. **Tokenizer:** Interactive subword segmentation (`kn_unigram_16k` chosen model and baselines) + akshara cluster breakdown.
4. **Embeddings:** Nearest neighbours and `3CosAdd` analogies (`ft_sg_300`, `w2v_sg_300`, `w2v_cbow_300`).
5. **Language Model:** Next-subword probabilities, generation, and BPC spelling preference scoring.
6. **Classifier:** News topic classification probabilities (`indicnlp_news_tfidf_linsvc` / `tfidf_logreg` / neural checkpoints).
7. **NER:** Highlighted `PER` / `LOC` / `ORG` tagging (`crf`, `crf_no_suffix`, `gazetteer`, `bilstm_crf`).

Each handler imports only `predict.py` interfaces and `src.common`, caches loaded models once, and reports `"model not trained yet"` instead of crashing when optional git-ignored checkpoints are absent on disk.
"""

_CHAPTER_12 = """## Chapter 12. Limitations, Future Work, and Team Contributions

### Limitations
1. **Unreviewed Annotation Sets:** `eval_sets/similarity_kn_raw.tsv` (300 pairs) awaits 4-rater human scores, and `eval_sets/ner_gold_500.conll` (500 sentences) is currently an auto-prelabelled silver set (`# AUTO-PRELABELLED, NOT HUMAN-REVIEWED`) awaiting human double-annotation.
2. **Benchmark Noise:** External benchmarks retain minor site chrome (`#Gomonster`, horoscopes in `indicnlp_news`) and projected-label `LOC`/`ORG` ambiguity in `naamapadam` (`O39`, `O43`).
3. **Benchmark & Annotation Caveats:** External datasets retain minor crawl boilerplate (`#Gomonster`, horoscopes in `indicnlp_news`) and projected-label `LOC`/`ORG` ambiguity in `naamapadam` (`O39`, `O43`); `IndicBERTv2` runs used `seed=42` at `max_len=128` due to 4 GB VRAM budget while classical, embedding, CNN, BiLSTM, CRF, and BiLSTM-CRF models completed full evaluations.
4. **Sangraha Visarga & OCR Blobs:** Sangraha replaced colons with visarga (`ಬೆಂಗಳೂರುಃ`, `O19`) and rare PDF-OCR blobs remain in extreme length outliers (`O29`).

### Future Work
- Complete multi-rater human annotation for `similarity_kn_raw.tsv` and `ner_gold_500.conll` with Cohen's $\\kappa$.
- Evaluate neural classification (`cnn.py`, `bilstm.py`, `IndicBERTv2`) on harder multi-class headline benchmarks (`L3Cube-IndicNews`).
- Run `src/models/lm/configs/{gpt,lstm}.json` to full `5,000–6,000` steps.

### Team Contributions (Series Pipeline)
- **Owner A (Stage 1 — Steps 1–4):** Shared `src/common/`, raw downloaders, extractors, `corpus_v0`, 11 cleaning rules, global deduplication, frozen `corpus_v1`, `report/data_collection.md`, `report/cleaning.md`.
- **Owner B (Stage 2 — Steps 5–8):** Abbreviation mining, Kannada sentence splitter (`F1=0.9859`), 90/10 split, vocabulary/Zipf/Heaps/OOV/akshara/length analyses, `report/segmentation.md`, `report/analysis.md`.
- **Owner C (Stage 3 — Steps 9–12):** SentencePiece BPE/Unigram tokenizers (`kn_unigram_16k`), Word2Vec/FastText embeddings + analogy/rare-word sets, $n$-gram/LSTM/GPT LMs, `report/representations.md`, `report/lm.md`.
- **Owner D (Stage 4 — Steps 13–16):** Classification pipeline (`indicnlp_news`), NER pipeline (`naamapadam` gazetteer, CRF + suffix ablation, BiLSTM-CRF, IndicBERTv2 scripts), 7-tab Gradio demo, `Makefile`, `report/final_report.md`, `report/viva_questions.md`.

### Appendix: Reproducible Command Summary
```bash
python -m pytest -q tests
python -m src.apps.classify.data --dataset indicnlp_news
python -m src.apps.classify.baselines --data-dir data/final/clf/indicnlp_news
python -m src.apps.classify.analyze --data-dir data/final/clf/indicnlp_news --model-dir models/clf/indicnlp_news_tfidf_linsvc
python -m src.apps.ner.data --dataset naamapadam
python -m src.apps.ner.crf --train data/final/ner/naamapadam/train.conll --test data/final/ner/naamapadam/test.conll --max-train-sents 25000 --max-iterations 80
python -m src.apps.ner.crf --train data/final/ner/naamapadam/train.conll --test data/final/ner/naamapadam/test.conll --max-train-sents 25000 --max-iterations 80 --no-suffix
python -m src.apps.ner.eval_ner --test data/final/ner/naamapadam/test.conll
python -m src.apps.demo.app
```
"""


def _load_chapter(fname: str, heading: str) -> str:
    p = REPORT_DIR / fname
    if not p.exists():
        return f"## {heading}\n\n*(Chapter `{fname}` not found.)*\n"
    txt = p.read_text(encoding="utf-8")
    txt = _ABS_PLOT_RE.sub(r"../plots/\1", txt)
    # Demote top-level # heading to ### so chapter fits cleanly under ## Chapter N
    lines = txt.splitlines()
    if lines and lines[0].startswith("# "):
        lines[0] = "### " + lines[0][2:]
    return f"## {heading}\n\n" + "\n".join(lines).strip() + "\n"


def _build_runs_summary() -> str:
    runs_path = ROOT / "runs.csv"
    if not runs_path.exists():
        return "_`runs.csv` not found._"
    df = pd.read_csv(runs_path)
    out = [f"**Total logged rows in `runs.csv`:** `{len(df)}` across components `{sorted(df['component'].unique().tolist())}`.\n"]
    for comp in ("tokenizer", "embeddings", "lm", "classify", "ner"):
        sub = df[df["component"] == comp].copy()
        if sub.empty:
            continue
        sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
        out.append(f"### Component: `{comp}` ({len(sub)} rows)\n")
        piv = sub.pivot_table(
            index=["model", "data_version", "split"],
            columns="metric",
            values="value",
            aggfunc="mean",
        ).round(4).reset_index()
        out.append(piv.to_markdown(index=False))
        out.append("")
    return "\n".join(out)


def _theme_for_step(step_str: str) -> str:
    try:
        s = int(step_str.strip())
    except Exception:
        return "Other"
    if s <= 4:
        return "Corpus Acquisition & Cleaning (Steps 1–4)"
    if s <= 8:
        return "Segmentation & Linguistic Analysis (Steps 5–8)"
    if s <= 12:
        return "Tokenizers, Embeddings & Language Models (Steps 9–12)"
    return "Downstream Applications: Classification & NER (Steps 13–16)"


def _build_themed_observations() -> str:
    obs_path = ROOT / "observations.md"
    if not obs_path.exists():
        return "_`observations.md` not found._"
    grouped: dict[str, list[str]] = {}
    for line in obs_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| O"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 6:
            continue
        oid, step, obs, ev, inf, act = cols[:6]
        theme = _theme_for_step(step)
        grouped.setdefault(theme, []).append(f"- **{oid} (Step {step}):** {obs} — *Evidence:* {ev}. *Inference:* {inf}. *Action:* {act}.")
    parts = []
    for theme, bullets in grouped.items():
        parts.append(f"### {theme}\n\n" + "\n".join(bullets) + "\n")
    return "\n".join(parts)


def assemble() -> Path:
    sections = [
        "# Akshara: End-to-End Kannada NLP Pipeline — Final Report\n",
        _CHAPTER_1,
        _load_chapter("data_collection.md", "Chapter 2. Data Collection and Conversion"),
        _load_chapter("cleaning.md", "Chapter 3. Cleaning: Rules, Removals, and v0 vs v1"),
        _load_chapter("segmentation.md", "Chapter 4. Sentence Segmentation: Method, Abbreviations, Evaluation"),
        _load_chapter("analysis.md", "Chapter 5. Corpus Analysis: Type-Token, Zipf, Heaps, Coverage, OOV, Aksharas, Lengths"),
        _load_chapter("representations.md", "Chapter 6. Subword Tokenizers and Word Embeddings"),
        _load_chapter("lm.md", "Chapter 7. Language Models: N-gram to GPT, Perplexity and BPC"),
        _load_chapter("classification.md", "Chapter 8. Text Classification"),
        _load_chapter("ner.md", "Chapter 9. Named Entity Recognition"),
        _CHAPTER_10,
        "## Chapter 11. Observations, Inferences, and Consolidated Experiment Log\n\n"
        + _build_themed_observations()
        + "\n### Consolidated `runs.csv` Tables\n\n"
        + _build_runs_summary(),
        _CHAPTER_12,
    ]
    out_path = REPORT_DIR / "final_report.md"
    out_path.write_text("\n\n".join(sections).strip() + "\n", encoding="utf-8", newline="\n")
    return out_path


if __name__ == "__main__":
    out = assemble()
    print(f"Wrote {out} ({out.stat().st_size} bytes)")

