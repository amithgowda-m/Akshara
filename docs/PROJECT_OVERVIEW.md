# Akshara — Project Overview & Functionality Guide

## 1. What Akshara Is

**Akshara** (formerly *PadaKosha*) is an end-to-end Kannada Natural Language Processing (NLP) project that takes raw multi-source web/dump text all the way to trained neural models and an interactive web demo.

Kannada is an agglutinative Dravidian language with a rich abugida script (Unicode block `U+0C80–U+0CFF`):
- Words combine roots with case, tense, person, and clitic suffixes (e.g., `ಮನೆಗಳಲ್ಲಿ` = `ಮನೆ + ಗಳ + ಅಲ್ಲಿ`).
- Unicode combining marks (vowel signs, virama `್`, anusvara `ಂ`, visarga `ಃ`) attach to consonants, meaning naive regexes like Python's `\w+` split Kannada words apart.
- Kannada has no upper/lower case, so capitalization cannot signal sentence boundaries or named entities.

Akshara addresses these properties systematically across **four sequential stages (16 steps)** defined in [`docs/PRD.md`](PRD.md):

1. **Stage 1 — Corpus (Member A, Steps 1–4):** Acquire raw Kannada sources, extract plain text, build raw `corpus_v0.txt`, apply 11 cleaning rules + global deduplication to produce frozen `corpus_v1.txt` (201.3M tokens, 99.17% Kannada word share).
2. **Stage 2 — Sentences & Analysis (Member B, Steps 5–8):** Segment paragraphs into sentences, split 90/10 into `train.txt` / `heldout.txt`, and run quantitative linguistic analyses (type-token, Zipf, Heaps, coverage, held-out OOV, akshara inventory, sentence/word lengths) comparing `v0` vs `v1` and per-source registers.
3. **Stage 3 — Representations & Language Models (Member C, Steps 9–12):** Train SentencePiece subword tokenizers (BPE/Unigram), word embeddings (word2vec, fastText), and language models (n-gram/KenLM, LSTM, small GPT).
4. **Stage 4 — Applications & Delivery (Member D, Steps 13–16):** Train text classifiers (CNN, BiLSTM, IndicBERTv2) and NER taggers (Gazetteer, CRF, BiLSTM-CRF, IndicBERTv2), build an offline Gradio demo app, and assemble the final report.

---

## 2. Core Shared Library (`src/common/`)

Every stage imports these shared utilities so tokenization, normalization, and logging are consistent across the entire repository:

- **`src/common/kannada.py`**:
  - `normalize(text, strip_zero_width=True)`: Applies Unicode NFC, strips control characters and zero-width characters (`ZWSP`, `ZWNJ`, `ZWJ`, `BOM`, soft hyphen), and collapses whitespace.
  - `token_class(tok)`: Classifies tokens into `kn` (Kannada word), `num` (Arabic/Kannada digits), `latin`, `punct`, `mixed`, or `other`.
  - `kannada_letter_ratio(line)`: Computes the share of letters/combining marks in a line belonging to the Kannada Unicode block.
  - `aksharas(word)` / `akshara_len(word)`: Splits words into true linguistic grapheme clusters (consonant + virama conjuncts + vowel signs/marks) rather than raw Unicode code points.
- **`src/common/tokenizer.py`**:
  - `tokenize(line, do_normalize=True)`: The single canonical tokenizer (`Kannada words`, `numbers`, `Latin words`, `ellipses`, `single-char punctuation`).
  - `kannada_words(line)` / `classify_tokens(tokens)`: Filters to Kannada word tokens and aggregates token class counts.
- **`src/common/io_utils.py`**:
  - `read_lines(path)` / `open_out(path)`: Streaming UTF-8, LF-only, no-BOM file I/O so multi-GB files never load into RAM.
  - `StageLog`: Context manager that records stage inputs, outputs, counters, and runtime into `outputs/logs/<stage>.json`.

---

## 3. Stage 1: Corpus Acquisition, Extraction & Cleaning

### Acquisition (`src/download/`)
- **`all.py`**: Unified CLI (`--sources`, `--dry-run`, `--max-files`, `--max-bytes`) that plans and downloads raw files into `data/raw/<source>/` and logs SHA-256 checksums, byte sizes, URLs, and licences to `manifest.csv`.
- **`common.py`**: Resumable HTTP downloader using `.part` files, HTTP `Range` slices (used for the 19.6 GB IndicCorp v2 file), document-break trimming, and cross-platform SSL verification (`truststore` OS trust store with `certifi` fallback).
- **Source modules**: `wiki.py` (Kannada Wikipedia XML dump), `indiccorp2.py` (AI4Bharat IndicCorp v2), `sangraha.py` (Sangraha verified/unverified Parquet shards), `news.py` (polite `robots.txt`-compliant HTML scraper).

### Extraction & `corpus_v0` (`src/extract/`, `src/build_v0.py`)
- **`wiki_xml.py`**: Drives WikiExtractor's `Extractor` directly with a per-article timeout, stripping titles, lists, tables, and reference sections.
- **`html.py`**: Extracts article paragraphs using `trafilatura` with a `BeautifulSoup` fallback.
- **`pdf.py`**: Uses PyMuPDF per page and flags legacy ASCII-mapped font gibberish (Nudi/Baraha) into `pdf_flagged.txt`.
- **`parquet.py` & `txt.py`**: Streams Parquet `text` columns in batches (`pyarrow`) and normalizes plain-text encodings/line endings.
- **`src/build_v0.py`**: Concatenates extracted sources in fixed order (`wiki`, `indiccorp2`, `sangraha_v`, `sangraha_u`, `indiccorp1`, `news`, `pdf`) into `data/final/corpus_v0.txt` with `.sources.tsv` and `.offsets.tsv` sidecars.

### Cleaning & Deduplication (`src/clean/`)
- **`mine_boilerplate.py`**: Streams extracted files to identify recurring boilerplate lines (`outputs/boilerplate_candidates.tsv`).
- **`clean.py`**: Applies 11 ordered, per-rule-logged functions (`r01_markup`, `r02_bom_crlf`, `r03_nfc`, `r04_zero_width`, `r05_control_space`, `r06_urls`, `r07_numbers`, `r08_code_mixing`, `r09_mojibake`, `r10_boilerplate`, `r11_length`) across sources in parallel.
- **`profile.py`**: Fast streaming corpus profiler reporting token classes, Kannada word share, zero-width/non-NFC/URL/tag counts, and top types.
- **`dedup.py`**: Global exact deduplication via 8-byte MD5 prefixes in fixed source priority order, producing `data/clean/<source>.txt` and `data/final/corpus_v1.txt`, plus optional MinHash LSH near-duplicate estimation (`datasketch`).
- **`report_cleaning.py`**: Generates `report/cleaning.md` directly from logs and profiles.

---

## 4. Stage 2: Sentence Segmentation & Linguistic Analysis

### Sentence Segmentation & Split (`src/segment/`)
- **`segment.py`**: Rule-based Kannada sentence splitter handling `. ? ! । ॥`, closing quotes/brackets, multi-dot & single-dot abbreviations (`resources/kn_abbreviations.txt`), 1–2 akshara initials (`ಎಚ್.ಡಿ.`, `ಎ. ಆರ್.`), Arabic/Kannada decimals (`102.5`, `೩.೫`), ellipses, list numbering, visarga `ಃ` datelines, an IndicNLP `--baseline` mode, and `--dedup` for `sentences_v1.txt`.
- **`mine_abbrev.py`**: Mines candidate abbreviations ($\le 3$ aksharas ending in `.`) from `corpus_v1.txt` with paragraph-end rates.
- **`sample_gold.py`**: Draws a stratified 300-paragraph sample from `data/clean/*.txt` for manual gold annotation.
- **`eval_segment.py`**: Evaluates boundary precision, recall, and F1 (ours vs baseline), inter-annotator Cohen's $\kappa$, and error categories (`abbreviation`, `initial`, `number`, `quote`, `other`).
- **`split.py`**: Reproducibly splits `sentences_v1.txt` into `train.txt` (90%) and `heldout.txt` (10%) via `int(md5(sentence).hexdigest(), 16) % 10 == 0`.

### Vocabulary & Length Analysis (`src/analysis/`, `scripts/unix_freq.sh`)
- **`type_token.py`**: Streaming type-token frequency counter (`kannada_words` or `--all-tokens`, with optional `--chunk-merge` external sort) producing `outputs/freq_<tag>.tsv` and `outputs/stats/tt_<tag>.json` (TTR, hapax/dis legomena, top 50).
- **`coverage.py`**: Computes vocabulary sizes $k(p)$ needed for 10–99% token coverage and coverage at top 100–100K types, with log-scale comparison plots.
- **`zipf_heaps.py`**: Fits Zipf's law (log-log slope on ranks 10–10,000) and Heaps' law ($V = K \cdot N^\beta$) to quantify Kannada's agglutinative vocabulary growth.
- **`heldout_oov.py`**: Measures held-out OOV token rate on `heldout.txt` across vocabulary sizes 1K–500K.
- **`aksharas.py`**: Builds the grapheme-cluster (akshara) inventory and coverage curve.
- **`length_stats.py`**: Computes sentence length (words) and word length (aksharas vs code points, token- & type-weighted) summary statistics (mean, median, mode, std, percentiles), extracts the 20 longest sentence/word outliers, and generates distribution/comparison plots.

---

## 5. Planned Stages 3 & 4 (`src/models/`, `src/apps/`)

Scaffolds exist for Stage 3 (`src/models/{tokenizers,embeddings,lm}/`) and Stage 4 (`src/apps/{classify,ner,demo}/`), to be implemented following the Stage 2 handoff:
- **Subword Tokenizers**: SentencePiece BPE & Unigram (8K/16K/32K), fertility, unknown rate, and morpheme-boundary alignment.
- **Word Embeddings**: `gensim` word2vec & fastText (CBOW/skip-gram, 100/300d), evaluated on Kannada word similarity, analogies, and rare inflected words.
- **Language Models**: 1–4-gram (add-$k$, Kneser-Ney, KenLM), 2-layer LSTM, and small GPT, compared via Bits Per Character (BPC).
- **Downstream Apps & Demo**: Kannada news/sentiment classification (TF-IDF, fastText, CNN, BiLSTM, IndicBERTv2), Named Entity Recognition (Gazetteer, CRF, BiLSTM-CRF, IndicBERTv2), and an offline 7-tab Gradio demo app.
