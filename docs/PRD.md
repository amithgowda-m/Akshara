# PRD — Kannada NLP Project: Corpus to Models (NLP EL, Phases 1 and 2)

Dec 1, 2026 · @amith

## 1. Overview and goals

We build a large, clean, UTF-8 Kannada plain-text corpus with a reproducible pipeline, run every analysis in the brief (steps 3 to 9) on it, and write the report (step 10). Phase 2 then trains subword tokenizers, word embeddings, language models, a neural text classifier and an NER tagger on that corpus. The project ends with one demo app that shows all of them working on Kannada. Phase 1 metrics are below; Phase 2 metrics are in section 10.

The core idea: build the corpus **twice**. v0 is the raw extracted text, v1 is the cleaned text. Every analysis runs on both, and the difference between them is the evidence for our observations and inferences (brief steps 6 and 7).

| Metric | Must hit | Stretch |
| --- | --- | --- |
| Cleaned corpus size (tokens) | 50M | 200M+ |
| Share of tokens in Kannada script (v1) | 98% | 99.5% |
| Exact-duplicate sentences (v1) | under 1% | 0% |
| `file corpus_v1.txt` output | "UTF-8 Unicode text", LF endings | same |
| Sentence segmentation F1 on our gold set | 0.95 | 0.98 |
| Rebuild from raw with one command | yes | yes, under 2 h on a laptop |
| Observations logged with evidence | 25 | 50 |

Why Kannada is interesting here: it is an agglutinative Dravidian language, so one root yields many surface forms (case, tense, person, clitics glued on). Expect far more types, more single-occurrence words, and slower coverage growth than English. Verifying and quantifying that is the headline finding of the report.

## 2. Scope and team

**In scope:** corpus collection, format conversion, cleaning, type-token analysis, coverage analysis, sentence segmentation, sentence and word length analysis, plots, observation log, report.

**Phase 2 scope:** subword tokenizers, word embeddings, n-gram and neural language models, neural text classification, named entity recognition, and a final demo app (sections 10 to 16). Out of scope: machine translation, speech, training large models from scratch.

| Member | Role | Owns | Main deliverables |
| --- | --- | --- | --- |
| A | Data lead | Sources, downloads, extraction from HTML/XML/PDF/parquet, manifest | `data/raw/`, `manifest.csv`, v0 corpus |
| B | Cleaning lead | Encoding, Unicode normalization, filters, dedup | v1 corpus, cleaning rules doc, before/after stats |
| C | Analysis lead | Tokenizer, type-token, coverage, Zipf, Heaps, length analysis | `freq_*.tsv`, coverage tables, all plots |
| D | Segmentation and QA lead | Sentence splitter, abbreviation list, gold set, evaluation, report assembly | `sentences.txt`, F1 score, final report |

We work **one stage after another**, in the order of Part D (steps 0 to 32). The owner drives each step with an AI coding tool; the owner of the next step checks its outputs before starting.

Rules for everyone:

- One shared git repo. `data/raw/` is never edited; every change is a script.
- Every member adds observations to the shared log (section 8) as they find them, with the number or file that proves it.
- Each script logs input and output line, token and byte counts, so every stage is auditable.

# Part A: Phase 1, the corpus

## 3. Data sources and acquisition

Use a mix: a big ready-made dump for size, plus sources we extract ourselves (XML, HTML, PDF) so the report shows real conversion work, which is what brief step 3 grades.

| Source | Format | Licence | Size | Priority | Why |
| --- | --- | --- | --- | --- | --- |
| [Kannada Wikipedia dump](https://dumps.wikimedia.org/knwiki/latest/) (`knwiki-latest-pages-articles.xml.bz2`) | MediaWiki XML | CC BY-SA | moderate | P0 | Clean encyclopedic text; we do the tag stripping ourselves with WikiExtractor |
| [IndicCorp v2](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) (`kn` split) | plain text, one sentence per line | CC0 per the HF card | large | P0 | Main bulk. The full corpus has [20.9B tokens across 24 languages](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) |
| [Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) (`verified/kan`, `unverified/kan`) | parquet | CC BY 4.0 | the unverified `kan.parquet` alone is about 1.46 GB | P1 | More bulk, different sources; practice parquet extraction |
| [IndicCorp v1](https://indicnlp.ai4bharat.org/corpora/) (`kn`) | plain text | CC BY-NC 4.0 | medium | P2 | News, magazines, books; overlaps with v2, so dedup matters |
| Self-scraped news (3 to 5 Kannada news sites) | HTML | check each site's terms and robots.txt | small | P1 | Shows HTML cleaning: boilerplate, menus, "read also" links |
| Kannada Wikisource, government PDFs | HTML, PDF | public domain / gov | small | P2 | Literary register; PDFs expose legacy-font problems |

Acquisition protocol:

1. Download into `data/raw/<source>/` and never touch those files again.
2. Record every file in `manifest.csv`: source, URL, download date, licence, bytes, sha256.
3. Extract to plain text per source into `data/extracted/<source>.txt` (WikiExtractor for XML; trafilatura or BeautifulSoup for HTML; PyMuPDF or `pdftotext` for PDF; pyarrow for parquet).
4. Run the brief's checks on each file and record the output:

```bash
file data/extracted/*.txt                      # must say UTF-8 Unicode text
iconv -f UTF-16 -t UTF-8 in.txt > out.txt      # only if file reports UTF-16
dos2unix data/extracted/*.txt                  # CRLF to LF
uconv -x any-nfc in.txt > out.txt              # Unicode NFC (or Python unicodedata)
wc -l -w -c data/extracted/*.txt               # lines, words, bytes per source
```

5. Concatenate into `corpus_v0.txt`, keeping a source tag per document in a sidecar file so analyses can be split by source later.

PDF warning: many Kannada PDFs use legacy ASCII-mapped fonts (Nudi, Baraha). Extraction gives Latin gibberish instead of Kannada Unicode. Detect it, log it as an observation, and either convert with a Nudi-to-Unicode converter or drop those files.

## 4. Cleaning and normalization

Cleaning turns v0 into v1 through ordered, logged stages. Each stage writes its own file and a count of lines and tokens removed, so the report can show exactly what each rule did.

### 4.1 Kannada facts the pipeline must respect

- Kannada Unicode block is U+0C80 to U+0CFF. Kannada digits ೦ to ೯ are U+0CE6 to U+0CEF.
- A word is letters **plus combining marks**: vowel signs (ಾ ಿ ೀ …), virama ್ (U+0CCD), anusvara ಂ, visarga ಃ. Splitting on marks breaks words.
- **Biggest trap:** Python's `re` `\w` does not match combining marks, so `re.findall(r"\w+", "ಕನ್ನಡ")` splits the word at the virama. Use the `regex` module with `\p{Kannada}` or an explicit range `[ಀ-೿]+`.
- ZWJ (U+200D) and ZWNJ (U+200C) change rendering only (for example the arkavottu form of ರ್). They create duplicate types that look identical on screen.
- Kannada has no upper/lower case. Lowercasing does nothing, and capital letters cannot signal a new sentence.
- The sentence end is usually `.`, sometimes the danda `।` or `॥`.

### 4.2 Rules

| # | Problem | Action | Logged metric |
| --- | --- | --- | --- |
| 1 | Leftover tags, entities, wiki markup | Strip HTML/XML tags, unescape `&amp;` etc., drop templates and tables | lines changed |
| 2 | Mixed encodings, BOM, CRLF | Convert to UTF-8, remove BOM, LF only | files converted |
| 3 | Several encodings of the same character | Unicode NFC + Indic NLP Library normalizer for Kannada | chars changed |
| 4 | ZWJ / ZWNJ, zero-width space, soft hyphen | Remove for the analysis corpus; count first | occurrences |
| 5 | Control chars, odd whitespace | Remove; collapse runs of spaces | chars removed |
| 6 | URLs, emails, hashtags, @handles | Remove | matches |
| 7 | Numbers (Arabic and Kannada digits) | Keep in text, but map to a `<NUM>` class for type counts; report both views | number tokens |
| 8 | English and other-script words (code-mixing) | Keep line if Kannada letters are at least 80% of letters; drop foreign tokens from type counts | lines dropped, foreign token share |
| 9 | Legacy-font gibberish | Drop lines flagged by a Latin-gibberish detector inside Kannada documents | lines dropped |
| 10 | Boilerplate ("ಇದನ್ನೂ ಓದಿ", menus, copyright lines) | Drop lines that repeat across many documents | lines dropped |
| 11 | Too short / too long lines | Drop lines under 3 words; flag lines over 200 words for review | lines dropped |
| 12 | Duplicates | Exact dedup on a hash of the normalized sentence; optional near-dup with MinHash | duplicates removed |
| 13 | Punctuation in tokens | Separate punctuation from words before tokenizing | n/a |

Spelling variation (anusvara vs nasal consonant, for example ಸಂತ vs ಸನ್ತ; dialect spellings; typos) is **not** normalized. It is a linguistic choice, so we measure it and report it as an observation instead.

The pipeline at a glance:

&#91;embedded content: corpus pipeline · raw to v0 to v1 to sentences\]

Each analysis finding that exposes noise becomes a new cleaning rule, and the pipeline reruns until v1 numbers stop changing.

## 5. Type-token and coverage analysis

Run both analyses on v0 and v1, and on each source separately. The v0 vs v1 comparison shows what cleaning bought; the per-source split shows how register changes vocabulary.

### 5.1 Tokenizer (shared by every analysis)

- Split on whitespace, then peel punctuation off both ends of each token.
- A Kannada token matches `^[ಀ-೿]+$` (after ZWJ/ZWNJ removal). Count non-Kannada tokens separately: Latin, number, mixed, other.
- One tokenizer module, imported everywhere. Never re-implement it per script.

### 5.2 Type-token analysis

Outputs per corpus version: `freq_v1.tsv` with columns rank, type, frequency, cumulative frequency, cumulative %; sorted by frequency descending.

| Statistic | Definition |
| --- | --- |
| Tokens N (corpus size) | total running words |
| Types V | distinct word forms |
| Type-token ratio | V / N (only compare at equal N) |
| Hapax legomena | types seen once, and their share of V |
| Dis legomena | types seen twice |
| Top 50 types | with English gloss, in the report |

Quick Unix cross-check (the brief likes this, and it validates the Python numbers):

```bash
tr -s ' ' '\n' < corpus_v1.tok | LC_ALL=C sort -S 50% | uniq -c | sort -rn > freq_unix.txt
```

Add two classic laws, since they cost little and strengthen the inferences:

- **Zipf:** log-log plot of frequency vs rank; fit the slope. Expect a slope near −1 with a long, heavy tail.
- **Heaps:** plot V against N as the corpus grows, in chunks of 1M tokens; fit V = K·N^β. A high β means new word forms keep appearing, which is the agglutination signature.

### 5.3 Coverage analysis

The number of types needed for coverage p is the smallest k where the top k types cover p of all tokens:

```latex
k(p) = \min \Big\{ k : \frac{1}{N}\sum_{i=1}^{k} f_i \ge p \Big\}
```

Report k(p) for p = 10, 25, 50, 75, 90, 95, 99%, and the reverse: coverage given by the top 100, 1K, 10K, 50K, 100K types. Plot the cumulative coverage curve with a log x axis.

Two extra checks that feed straight into Phase 2:

1. **Held-out coverage:** build the vocabulary on 90% of sentences, then measure what share of tokens in the other 10% is out of vocabulary at each vocabulary size. This tells us how big a word-level vocabulary must be and why subword tokenizers are needed.
2. **Akshara (grapheme) inventory:** count distinct aksharas and their coverage. A few thousand units cover almost everything, which supports character or subword models.

Expected findings to verify (hypotheses, not results): top types are function words and postpositions such as ಮತ್ತು, ಈ, ಒಂದು, ಎಂದು, ಹಾಗೂ; hapax share of V is very high; Kannada needs many more types than English for 90% coverage.

## 6. Sentence segmentation

Output is `sentences_v1.txt`, one sentence per line, deduplicated, with a measured F1 against a hand-labelled gold set. Paragraph breaks from the source are always sentence breaks.

**Boundary candidates:** `.` `?` `!` `।` `॥`, plus closing quotes or brackets right after them.

**False boundaries to handle** (the brief's warning about `.` having other uses):

| Case | Example | Rule |
| --- | --- | --- |
| Titles and honorifics | ಡಾ. ಶ್ರೀ. ಪ್ರೊ. | Abbreviation list: no split |
| Initials | ಎಚ್.ಡಿ. ದೇವೇಗೌಡ, ಎಸ್.ಎಂ. ಕೃಷ್ಣ | One or two aksharas then `.`, followed by another short unit or a name: no split |
| Era and units | ಕ್ರಿ.ಶ. ಕ್ರಿ.ಪೂ. ಕಿ.ಮೀ. ರೂ. | Abbreviation list: no split |
| Decimals and versions | 3.5, 2.0.1 | Digit on both sides: no split |
| Ellipsis | ... | Treat as one mark; split only if followed by a new clause |
| URLs, emails | example.com | Already removed in cleaning |
| Wiki or list numbering | 1. 2. at line start | No split after the number |

Because Kannada has no capitals, we cannot use "next word starts with a capital". Build the abbreviation list from data instead:

1. Collect every token that ends in `.` and is at most 3 aksharas long.
2. Rank by frequency; keep those that are rarely followed by a line break in the source.
3. Review the top 200 by hand; the approved list goes in `resources/kn_abbreviations.txt`.

**Baseline and evaluation:**

- Baseline: Indic NLP Library `sentence_tokenize` with language `kn`.
- Ours: rule-based splitter with the abbreviation list.
- Gold set: 300 paragraphs sampled across sources, boundaries marked by two members; disagreements resolved by a third.
- Report precision, recall and F1 for both, and list the top error types.

## 7. Sentence and word length analysis

Measure word length in two units and say which one each plot uses: Unicode code points inflate Kannada lengths, because one visible akshara like ಕ್ಷ್ಮೀ is several code points.

| Unit | How to count | Use |
| --- | --- | --- |
| Code points | `len(word)` | Storage, comparison with naive tools |
| Aksharas (grapheme clusters) | `len(regex.findall(r"\X", word))`, checked against an akshara splitter for conjuncts | The linguistically meaningful length; headline unit |
| Sentence length | tokens per sentence | Headline unit for sentences |

For each distribution report mean, median, mode, standard deviation, min, max, and the 5th, 25th, 75th, 95th, 99th percentiles.

| Plot | File | What to look for |
| --- | --- | --- |
| Sentence length histogram, v1 | `plots/sent_len_hist.png` | Shape, long tail, spike of very short lines (headlines, captions) |
| Sentence length by source (box plot) | `plots/sent_len_by_source.png` | Wikipedia vs news vs literature register |
| Sentence length, v0 vs v1 | `plots/sent_len_v0_v1.png` | Segmentation errors show up as a long tail in v0 |
| Word length histogram, by token and by type | `plots/word_len_hist.png` | Token-weighted is shorter because frequent words are short |
| Word length vs frequency rank | `plots/word_len_vs_rank.png` | Zipf's law of abbreviation |
| Zipf plot (log-log) | `plots/zipf.png` | From section 5 |
| Heaps curve | `plots/heaps.png` | From section 5 |
| Coverage curve | `plots/coverage.png` | From section 5 |

Plotting gotcha: Matplotlib does not shape Kannada text by default, so Kannada labels render as broken glyphs. Keep axis labels in English, put Kannada examples in report tables, or use the `mplcairo` backend with Noto Sans Kannada if Kannada labels are needed.

Outliers: print the 20 longest sentences and the 20 longest words. Very long sentences are usually missed boundaries or lists; very long words are usually glued tokens, compounds, or garbage. Each case becomes an observation and, if needed, a new cleaning rule.

## 8. Observation and inference log

The brief grades observation and inference as much as the code. Every finding gets a row with evidence and a consequence; the report's discussion chapter is written from this table.

Seed rows below are things to check first. Replace "to verify" with real numbers as they come in.

| ID | Step | Observation | Evidence | Inference | Action |
| --- | --- | --- | --- | --- | --- |
| O1 | 4 | Naive `\w+` splits Kannada words at vowel signs and virama | Type count with `\w+` vs Kannada-range regex (to verify) | Tokenizer choice changes V massively | Use Kannada-range tokenizer everywhere |
| O2 | 4, 7 | v0 top types include punctuation, digits, English words | `freq_v0.tsv` top 100 (to verify) | Raw counts mislead | Rules 5 to 8 in section 4 |
| O3 | 4 | Visually identical words counted as different types | Types merged after ZWJ/ZWNJ removal (to verify) | Invisible characters inflate V | Rule 4 |
| O4 | 3 | Some PDFs extract as Latin gibberish | Sample lines (to verify) | Legacy Nudi/Baraha fonts | Convert or drop; rule 9 |
| O5 | 5 | Hapax share of V is very high | Hapax count (to verify) | Agglutination plus noise | Separate noise from real rare words with a sample of 100 hapaxes |
| O6 | 5 | 90% coverage needs far more types than English | k(0.9) vs a published English figure (to verify) | Word-level vocab is impractical | Phase 2 uses subword tokenization |
| O7 | 6 | Splitting on every `.` breaks names with initials | Error list from gold set (to verify) | Need abbreviation list | Section 6 |
| O8 | 4 | Same sentences repeat across IndicCorp v1, v2 and Sangraha | Duplicate rate per source pair (to verify) | Overlapping crawls | Rule 12 |

Good inference sounds like: "X changed by Y% after rule Z, so Z was needed", or "Wikipedia sentences are longer than news by N tokens, so register matters for Phase 2 training mixes."

## 9. Repo structure and tech stack

Python 3.11 plus standard Unix tools; everything streams line by line, so a normal laptop handles a multi-GB corpus.

```text
kannada-corpus/
├── Makefile                 # make download | extract | clean | analyze | segment | plots | all
├── manifest.csv
├── requirements.txt
├── resources/
│   ├── kn_abbreviations.txt
│   └── boilerplate_patterns.txt
├── src/
│   ├── download/            # one script per source
│   ├── extract/             # wiki_xml.py, html.py, pdf.py, parquet.py
│   ├── tokenizer.py         # the ONE tokenizer
│   ├── clean.py             # rules 1-13, each a function, each logged
│   ├── dedup.py
│   ├── type_token.py
│   ├── coverage.py
│   ├── zipf_heaps.py
│   ├── segment.py
│   ├── eval_segment.py
│   ├── length_stats.py
│   └── plots.py
├── data/                    # git-ignored
│   ├── raw/  extracted/  interim/
│   └── final/  corpus_v0.txt  corpus_v1.txt  sentences_v1.txt  train.txt  heldout.txt
├── gold/segmentation_gold.txt
├── outputs/  freq_*.tsv  coverage_*.tsv  stats_*.json  logs/
├── plots/
├── observations.md
└── report/
```

| Need | Tool |
| --- | --- |
| Wikipedia XML to text | `wikiextractor` |
| HTML to text | `trafilatura`, `beautifulsoup4` |
| PDF to text | `pymupdf`, `pdftotext` (poppler) |
| Parquet / HF datasets | `pyarrow`, `datasets` |
| Kannada normalization, baseline splitter | `indic-nlp-library` |
| Unicode-aware regex, graphemes | `regex` |
| Near-duplicate detection (optional) | `datasketch` (MinHash) |
| Stats and plots | `pandas`, `numpy`, `matplotlib`, `scipy` (curve fits) |
| Shell checks | `file`, `iconv`, `dos2unix`, `uconv`, `wc`, `sort`, `uniq` |

Engineering rules: every script takes input and output paths as arguments, prints counts at the end, and is safe to re-run. Use `LC_ALL=C sort` for counting speed. Fix a random seed for the 90/10 split and the gold sample.

Phase 2 adds to the same repo:

```text
src/phase2/
├── tokenizers/      train_spm.py, fertility.py
├── embeddings/      train_w2v.py, train_fasttext.py, eval_similarity.py, eval_analogy.py, viz.py
├── lm/              ngram.py, kenlm_build.sh, lstm_lm.py, gpt.py, bpc.py, generate.py
├── classify/        baselines.py, cnn.py, bilstm.py, finetune_bert.py
├── ner/             gazetteer.py, crf.py, bilstm_crf.py, finetune_bert.py, eval_seqeval.py
└── demo/app.py
eval_sets/           similarity_kn.tsv, analogy_kn.txt, rare_words_kn.txt, ner_gold_500.conll
models/              git-ignored checkpoints
runs.csv             one row per experiment
```

Extra libraries: `sentencepiece`, `gensim`, `fasttext`, `kenlm`, `torch`, `transformers`, `datasets`, `scikit-learn`, `sklearn-crfsuite`, `seqeval`, `umap-learn`, `gradio`.

# Part B: Phase 2, models on the corpus

## 10. Phase 2 goals, team and compute

Phase 2 proves the corpus is useful: every model is trained on `train.txt` from Phase 1, scored on held-out or public test data, and compared against a simple baseline and a strong pretrained model. The story is "how far does our own corpus get us, and where does it fall short?"

| Component | Our models | Baseline | Upper bound | Metric | Must hit |
| --- | --- | --- | --- | --- | --- |
| Tokenizer | SentencePiece BPE and Unigram | whitespace words | IndicBERT tokenizer | fertility (subwords per word), OOV rate | report all three |
| Embeddings | word2vec, fastText (ours) | random vectors | pretrained fastText `cc.kn.300` | similarity Spearman, analogy accuracy, OOV coverage | fastText beats word2vec on rare words |
| Language model | n-gram KN, LSTM, small GPT | unigram | none needed | perplexity, bits per character | GPT beats 4-gram on bits per character |
| Classification | CNN / BiLSTM on our embeddings | TF-IDF + logistic regression | fine-tuned IndicBERT | accuracy, macro F1 | ours beats random-init embeddings |
| NER | CRF, BiLSTM-CRF | dictionary lookup | fine-tuned IndicBERT | entity-level F1 (seqeval) | BiLSTM-CRF beats CRF |
| Demo | one web app | n/a | n/a | works offline on a laptop | all five components live |

| Member | Phase 2 role | Owns |
| --- | --- | --- |
| A | Representations lead | Tokenizers (section 11), embeddings (section 12) |
| B | Language model lead | n-gram, LSTM and GPT language models (section 13) |
| C | Classification lead | Datasets, baselines, neural classifiers (section 14) |
| D | NER and demo lead | NER (section 15), demo app (section 16), Phase 2 report assembly |

**Compute plan.** A typical team laptop (16 GB RAM, 4 GB GPU such as an RTX 3050) is enough for everything except fine-tuning bigger transformers:

- CPU: tokenizers, word2vec, fastText, n-gram models, CRF. Multi-threaded, minutes to a few hours.
- 4 GB GPU, fp16, small batches: LSTM LM, small GPT (10M to 30M parameters), CNN/BiLSTM classifiers, BiLSTM-CRF, IndicBERT fine-tuning at sequence length 128.
- Free cloud GPU (Kaggle or Colab): MuRIL or other BERT-base fine-tuning, longer GPT runs. Save checkpoints often; sessions time out.
- Track every run (config, seed, data version, score) in one `runs.csv` or with Weights & Biases.

## 11. Subword tokenization

Phase 1's coverage analysis will show that a word-level vocabulary cannot cover Kannada well. Subword tokenizers fix that by splitting rare words into frequent pieces (often root + suffix), and every neural model in Phase 2 uses one.

**Experiments** (train on `train.txt`, evaluate on `heldout.txt`):

| Tokenizer | Vocab sizes | Library |
| --- | --- | --- |
| Whitespace words (baseline) | top 50K, 100K | ours from Phase 1 |
| SentencePiece BPE | 8K, 16K, 32K | `sentencepiece` |
| SentencePiece Unigram | 8K, 16K, 32K | `sentencepiece` |
| Character / akshara | all | ours |
| IndicBERT tokenizer (reference) | fixed | `transformers` |

Settings: `character_coverage=1.0` (all Kannada characters must be in the vocab), NFC input, byte fallback on.

**Measure:**

- Fertility: average subword tokens per word. Lower is better, but too low means a word-level vocab in disguise.
- Held-out unknown-token rate.
- Morphological sanity: segment 50 inflected words (for example ಮನೆಗಳಲ್ಲಿ = ಮನೆ + ಗಳ + ಅಲ್ಲಿ, "in the houses") and count how often a split lands on a real morpheme boundary.

**Decision output:** one chosen tokenizer (likely Unigram 16K or 32K) used by the LMs, classifiers and NER. Write down why with the numbers.

## 12. Word embeddings

Train static word embeddings on our corpus and show which method suits an agglutinative language. Expected result: fastText wins on rare and unseen word forms because it builds vectors from character n-grams, so ಮನೆಗಳಲ್ಲಿ shares information with ಮನೆ.

| Model | Variants | Library | Starting settings |
| --- | --- | --- | --- |
| word2vec | CBOW, skip-gram | `gensim` | dim 300, window 5, min\_count 5, 5 epochs, negative 10 |
| fastText | CBOW, skip-gram | `fasttext` or `gensim` | same, char n-grams 3 to 6 |
| GloVe (optional) | one | `glove-python` or Stanford binary | dim 300 |
| Pretrained reference | `cc.kn.300` (Facebook fastText) | download | none |

Ablations: dimension (100 vs 300), corpus size (10M, 50M, full tokens), v0 vs v1 corpus. The v0 vs v1 run directly shows what Phase 1 cleaning bought.

**Evaluation sets we build** (no good public Kannada sets exist, and building them is report-worthy work):

1. **Word similarity:** 300 word pairs, each rated 0 to 10 by all four members; use the mean. Score = Spearman correlation between cosine similarity and human ratings. Report inter-annotator agreement.
2. **Analogies:** about 1,000 items in two groups. Semantic: state–capital, male–female kinship, country–language. Morphological: singular–plural (ಮನೆ : ಮನೆಗಳು :: ಮರ : ಮರಗಳು), case forms, tense forms. Score = top-1 and top-5 accuracy.
3. **Rare and unseen words:** 200 inflected forms not in the training vocab. Only fastText can produce vectors; check whether their nearest neighbours are the same root.

**Qualitative:** nearest neighbours for 30 chosen words (in the report as tables), and a 2D UMAP or t-SNE plot of 500 words colored by category (places, people, numbers, verbs).

**Extrinsic:** the embeddings are reused as input layers in sections 14 and 15. Better embeddings should mean better classifier and NER scores; that is the strongest evidence.

## 13. Language models

Build a ladder of language models from counting to neural, all trained on the same `train.txt` and scored on the same `heldout.txt`. The comparison across the ladder is the main result of this section.

| Rung | Model | Unit | Tool | Size |
| --- | --- | --- | --- | --- |
| 1 | Unigram, bigram, trigram, 4-gram with add-k and Kneser-Ney smoothing | word and subword | own code for small n, `kenlm` for 4-gram on full corpus | n/a |
| 2 | Character / akshara 6-gram | character | `kenlm` | n/a |
| 3 | LSTM LM, 2 layers | subword | PyTorch | 10M to 20M parameters |
| 4 | Small GPT (decoder-only transformer, nanoGPT style) | subword | PyTorch | 10M to 30M parameters, context 256 |

**The comparison trap:** perplexity is only comparable between models with the same tokenizer. Word, subword and character models predict different units. So report perplexity within a unit, and use **bits per character** across all models:

```latex
\text{BPC} = \frac{-\sum_{i} \log_2 P(t_i \mid t_{<i})}{\text{number of characters in the held-out text}}
```

**Experiments:**

- n-gram: effect of n (1 to 4), smoothing method, and corpus size on perplexity; OOV handling with `<UNK>`.
- Neural: learning curves (loss vs tokens seen), effect of vocab size (8K vs 32K), model size.
- v0 vs v1 corpus for the best model: does cleaning lower held-out BPC?

**Qualitative outputs:** text generated from 10 Kannada prompts per model (temperature 0.8), next-word suggestions for 20 sentence prefixes, and a short error discussion (repetition, grammatical agreement, made-up words). Generated samples go in the report with a note that they are model output.

**Applications to demo:** next-word prediction, sentence scoring (which of two spellings is more likely), and a simple spelling suggester that ranks candidate words by LM score.

## 14. Neural text classification

Use labelled Kannada datasets to test whether our embeddings and tokenizer help neural networks. The key comparison is the same network with random, our own and pretrained input embeddings.

| Dataset | Task | Kannada details | Link |
| --- | --- | --- | --- |
| IndicNLP News Article Classification | news topic | entertainment, lifestyle, sports; 10K articles per class | [AI4Bharat indicnlp\_corpus](https://github.com/AI4Bharat/indicnlp_corpus) |
| L3Cube-IndicNews | news topic, headline / paragraph / full article | 10+ categories, includes Kannada | [paper](https://arxiv.org/abs/2401.02254) |
| IndicSentiment | review sentiment (positive / negative / neutral) | Kannada split available | [HF dataset](https://huggingface.co/datasets/ai4bharat/IndicSentiment) |

Start with IndicNLP News (big, balanced), then L3Cube headlines (short texts, harder), then sentiment if time allows.

| Model | Input | Notes |
| --- | --- | --- |
| TF-IDF + logistic regression / linear SVM | word and char n-grams | strong classical baseline |
| fastText supervised | words + char n-grams | fast, strong, a few minutes on CPU |
| 1D CNN (Kim-style) | random / word2vec / our fastText embeddings | the core embedding comparison |
| BiLSTM + attention | our fastText embeddings or subwords | shows sequence modelling |
| Fine-tuned IndicBERT | its own tokenizer | upper bound; fits a 4 GB GPU at length 128 |

**Protocol:** fixed train / dev / test split, 3 seeds per neural model, report mean and spread of accuracy and macro F1, confusion matrix for the best model, and 20 misclassified examples with a short reason each (ambiguous topic, code-mixed text, very short headline).

**Extra analysis:** learning curve with 10%, 25%, 50%, 100% of training data. Pretrained embeddings usually matter most when labels are scarce; show whether that holds for Kannada.

## 15. Named entity recognition

Tag Person, Location and Organization in Kannada text, train on a public dataset, and test on both its gold test set and a small set we annotate from our own corpus.

**Data:**

- [Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam): Kannada is one of its 11 languages. Training data was made automatically by projecting entities from English through parallel text, and Kannada has a [manually annotated gold test set](https://ai4bharat.iitm.ac.in/?p=1333). Tags: PER, LOC, ORG in BIO format.
- Our own test set: 500 sentences from `sentences_v1.txt`, annotated by two members (tool: Label Studio or doccano), disagreements resolved by a third. Report Cohen's kappa. This measures in-domain performance and is new work for the report.
- WikiANN Kannada: optional, noisy, only for extra comparison.

**Why Kannada NER is hard (write these up as observations):**

- No capital letters, so the biggest English NER cue is gone.
- Case suffixes are glued to names: ಬೆಂಗಳೂರಿನಲ್ಲಿ ("in Bengaluru") is one token. Decide and document whether the whole token is tagged LOC.
- Projected training labels are noisy; the gold test set shows how much that costs.

| Model | Features | Tool |
| --- | --- | --- |
| Gazetteer lookup (baseline) | lists of Karnataka places, common names, organizations | own code |
| CRF | word, prefixes and suffixes (1 to 4 aksharas), neighbouring words, is-number, gazetteer flags | `sklearn-crfsuite` |
| BiLSTM-CRF | our fastText vectors + character CNN | PyTorch |
| Fine-tuned IndicBERT | subword tokens, first-subword labelling | `transformers` |

**Metrics:** entity-level precision, recall, F1 per type with `seqeval`, on Naamapadam gold and on our 500 sentences. Error analysis: boundary errors vs type errors, top confused pairs (ORG vs LOC is common), and the effect of suffix features in the CRF (ablation with and without).

## 16. Final demo app

One local web app (Gradio or Streamlit) with a tab per component, so the viva shows the whole pipeline live instead of only slides. It loads saved models from `models/` and runs offline on a laptop.

| Tab | Input | Output |
| --- | --- | --- |
| Corpus explorer | none, or a word | corpus stats, Zipf / coverage plots, frequency and rank of any word |
| Clean and segment | pasted raw Kannada text | cleaned text, sentences one per line, tokens |
| Tokenizer | a word or sentence | whitespace vs BPE vs Unigram splits, fertility |
| Embeddings | a word, or an analogy A : B :: C : ? | nearest neighbours, analogy answer, works for unseen words with fastText |
| Language model | a prompt | next-word suggestions, generated continuation, BPC of the input |
| Classifier | a news paragraph | predicted topic with probabilities from baseline and neural model |
| NER | a sentence | text with PER / LOC / ORG highlighted, CRF vs BiLSTM-CRF side by side |

Stretch: deploy to a free Hugging Face Space so the evaluators can try it, and publish the cleaned corpus statistics, tokenizer and embeddings there with licences noted.

# Part C: Delivery, both phases

## 17. Timeline

The plan assumes four weeks for Phase 1 and six weeks for Phase 2. Open question: what are the actual deadlines for each phase? Stretch or compress the bands to fit.

&#91;embedded content: Phase 1 roadmap · 4 weeks, 4 gates\]

Week 2's gate is the critical one: every later analysis and the report depend on a frozen corpus\_v1.

&#91;embedded content: Phase 2 roadmap · weeks 5 to 10, 3 gates\]

The week 6 gate matters most in Phase 2: the classifiers, NER and language models all reuse the chosen tokenizer and embeddings.

## 18. Acceptance criteria

**Phase 1**

- [ ] `manifest.csv` lists every raw file with URL, licence, sha256
- [ ] `file` reports UTF-8 text with LF endings for v0, v1 and sentences
- [ ] v1 has at least 50M tokens and at least 98% Kannada-script tokens
- [ ] Type-token stats and `freq_*.tsv` exist for v0, v1 and each source
- [ ] Coverage table for 10, 25, 50, 75, 90, 95, 99%, plus held-out OOV curve
- [ ] Zipf and Heaps plots with fitted parameters
- [ ] `sentences_v1.txt`, one per line, segmentation F1 at least 0.95 on 300-paragraph gold set
- [ ] Sentence and word length stats and all plots in section 7
- [ ] Observation log with at least 25 rows, each with evidence
- [ ] `make all` rebuilds everything from `data/raw/`
- [ ] Report submitted

**Phase 2**

- [ ] Tokenizer comparison table (fertility, unknown rate, morpheme-boundary score) and one chosen tokenizer
- [ ] word2vec and fastText trained; similarity, analogy and rare-word evaluation sets built and scored
- [ ] n-gram, LSTM and GPT language models with perplexity per unit and bits per character for all
- [ ] Classifier results on IndicNLP News: baselines, CNN with 3 embedding types, IndicBERT; 3 seeds each
- [ ] NER results on Naamapadam gold test and our 500-sentence set; CRF suffix ablation
- [ ] Every experiment logged in `runs.csv` and reproducible from a config file
- [ ] Demo app runs offline with all seven tabs
- [ ] Phase 2 report submitted

## 19. Report outline

**Phase 1 report**

1. Introduction: why Kannada, its script and morphology in brief
2. Data collection: sources, licences, sizes, manifest
3. Conversion to plain text: per format, commands used, problems met
4. Initial analysis on v0: type-token, coverage, what looked wrong
5. Cleaning: each rule, what it removed, v0 vs v1 numbers side by side
6. Type-token analysis on v1: stats, top 50 with glosses, Zipf, Heaps
7. Coverage analysis: tables, curves, held-out OOV, comparison with English
8. Sentence segmentation: method, abbreviation list, evaluation, errors
9. Sentence and word length analysis: stats and plots, by source
10. Observations and inferences: the log, grouped by theme
11. Limitations and readiness for Phase 2
12. Appendix: scripts, commands, sample outputs, team contributions

**Phase 2 report**

1. Recap of the Phase 1 corpus: final size, splits, known limitations
2. Subword tokenization: comparison and choice
3. Word embeddings: training, our evaluation sets, results, visualizations
4. Language models: the n-gram to GPT ladder, perplexity and BPC, generated samples
5. Text classification: datasets, models, embedding comparison, learning curves, errors
6. Named entity recognition: data, Kannada-specific difficulties, models, results, errors
7. Demo app: screenshots and what each tab shows
8. Observations and inferences across all experiments
9. Limitations, future work, team contributions

## 20. Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Downloads too large for laptops or slow Wi-Fi | Blocks week 1 | Start with Wikipedia + IndicCorp v2 kn; add Sangraha later; share files over one drive |
| Tokenizer bug found late | All numbers wrong | One tokenizer module, unit-tested on 50 hand-checked sentences in week 1 |
| Legacy-font PDFs | Garbage in corpus | Detector + drop rule; PDFs are a small slice anyway |
| Heavy overlap between sources | Inflated size, skewed frequencies | Global dedup after merging, report per-source duplicate rates |
| Running out of time for the report | Weak grade on inference | Log observations daily; write report chapters as each step finishes |
| Licence mix (CC0, CC BY, CC BY-SA, CC BY-NC) | Reuse limits later | Track licence per line source in the sidecar; academic use only |

Phase 2 risks:

| Risk | Impact | Mitigation |
| --- | --- | --- |
| GPU too small, cloud sessions time out | Neural runs stall | Small models first; fp16; checkpoint every epoch; BERT fine-tuning on Kaggle or Colab |
| No public Kannada similarity or analogy sets | Embeddings can't be scored | Build our own early (week 5), with agreement scores |
| Noisy projected NER training labels | Low F1, unclear cause | Score on gold test and our own 500 sentences; analyse errors by type |
| Perplexities not comparable across tokenizers | Wrong conclusions | Bits per character for every cross-model comparison |
| Datasets need old loading scripts on Hugging Face | Setup delays | Download raw files from the dataset repos directly; cache locally |
| Too many experiments, no time to analyse | Shallow report | Fix the experiment grid in week 5; log results as they finish |

## 21. Phase 1 to Phase 2 handoff

Phase 1 hands over: `train.txt` and `heldout.txt` (sentence-level 90/10 split), the shared tokenizer, frequency tables, the abbreviation list, and the held-out OOV curve that sets the vocabulary size. Those are the direct inputs for word2vec/fastText embeddings, n-gram and neural language models, and a NER annotation sample.

## 22. How to use Part D

Part D is the complete build guide, from an empty folder to the final viva. Steps run strictly in order; each one names its owner, gives one prompt to paste into your AI coding tool (Claude Code, Cursor or similar), and ends with a **Done when** check you run yourself before moving on.

1. Before step 0, export this PRD as Markdown (doc menu, Export) and save it as `docs/PRD.md` in the repo, so the AI tool can read the section numbers the prompts cite.
2. One prompt at a time. Read the diff; if you can't explain a function, ask the AI to explain and comment it.
3. Every script runs on `data/sample/kn_sample.txt` first, then on real data.
4. Commit after every passed step. Add observations to `observations.md` as they appear.

# Part D: Step-by-step build guide

## 23. Step 0: setup and shared code (owner: A, half a day)

Step 0 creates the repo, the rules file every AI tool reads first, and the shared Kannada code every later step imports. The code below is tested; copy it as is.

**0.1 Repo and environment**

```bash
mkdir padakosha && cd padakosha && git init
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
mkdir -p src/common src/download src/extract src/clean src/analysis src/segment \
  src/phase2/{tokenizers,embeddings,lm,classify,ner,demo} \
  data/sample resources gold eval_sets outputs/stats outputs/logs plots report docs tests models
touch src/__init__.py src/common/__init__.py
```

Create `requirements.txt` from the Phase 1 tool list in section 9 (add `pytest`), `pip install -r requirements.txt`, and a `.gitignore` with `data/raw/ data/extracted/ data/interim/ data/clean/ data/final/ models/ outputs/logs/ .venv/ __pycache__/`. Save the PRD export as `docs/PRD.md`.

**0.2 `CLAUDE.md`, rules for the AI tool** (Claude Code reads it automatically; for other tools, paste it at the start of each session)

```markdown
# PadaKosha rules for AI coding agents
Read CLAUDE.md and docs/PRD.md (Part D section 24 = file contracts) before writing code.
1. Never tokenize Kannada yourself: use src.common.tokenizer (tokenize, kannada_words).
   Python re \w does not match Kannada vowel signs or the virama and splits words.
2. Do not edit src/common/ unless the user asks.
3. Never modify data/raw/. Every data change is a script.
4. Stream big files line by line with src.common.io_utils.read_lines; never f.read() a corpus.
5. Every script: argparse CLI with input/output paths, safe to re-run, wrapped in StageLog.
6. Every script must run on data/sample/kn_sample.txt in seconds before real data.
7. Tests in tests/ for Kannada-specific logic; pytest must pass before commit.
8. UTF-8, LF, NFC for every text file (open(..., encoding="utf-8", newline="\n")).
9. Matplotlib cannot shape Kannada: English axis labels, Kannada examples in tables.
10. Seed 42. Log every Phase 2 experiment as a row in runs.csv.
11. Clear code over clever code: the team must explain every line in the viva.
```

**0.3 `src/common/kannada.py`**

```python
import re, unicodedata

KN_DIGITS = "೦-೯"                    # ೦-೯
KN_LETTERS = "ಀ-೥೰-೿"      # Kannada block minus digits
VIRAMA = "್"
ZERO_WIDTH = "​‌‍⁠﻿­"
_ZW = re.compile(f"[{ZERO_WIDTH}]")
_WS = re.compile(r"[ \t  -   　]+")
_CTRL = re.compile(r"[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F]")
_KN_WORD = re.compile(f"^[{KN_LETTERS}]+$")
_NUM = re.compile(f"^[0-9{KN_DIGITS}]+([.,:][0-9{KN_DIGITS}]+)*$")
_LATIN = re.compile(r"^[A-Za-z]+('[A-Za-z]+)?$")

def normalize(text: str, strip_zero_width: bool = True) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _CTRL.sub("", text)
    if strip_zero_width:
        text = _ZW.sub("", text)
    return _WS.sub(" ", text).strip()

def count_zero_width(text: str) -> int:
    return len(_ZW.findall(text))

def token_class(tok: str) -> str:          # kn, num, latin, punct, mixed, other
    if _KN_WORD.match(tok): return "kn"
    if _NUM.match(tok): return "num"
    if _LATIN.match(tok): return "latin"
    if all(unicodedata.category(c)[0] in "PS" for c in tok): return "punct"
    kn = any("ಀ" <= c <= "೿" for c in tok)
    other = any(c.isalpha() and not "ಀ" <= c <= "೿" for c in tok)
    return "mixed" if kn and other else "other"

def kannada_letter_ratio(line: str) -> float:
    letters = [c for c in line if unicodedata.category(c)[0] in "LM"]
    return sum("ಀ" <= c <= "೿" for c in letters) / len(letters) if letters else 0.0

def aksharas(word: str) -> list[str]:
    """Grapheme clusters: marks join the current cluster; a virama joins the next consonant."""
    out: list[str] = []
    for c in word:
        mark = unicodedata.category(c) in ("Mn", "Mc", "Me")
        if out and (mark or out[-1].endswith(VIRAMA)):
            out[-1] += c
        else:
            out.append(c)
    return out

def akshara_len(word: str) -> int:
    return len(aksharas(word))
```

**0.4 `src/common/tokenizer.py`**

```python
import re
from .kannada import KN_DIGITS, KN_LETTERS, normalize, token_class

_TOKEN = re.compile(
    rf"[0-9{KN_DIGITS}]+(?:[.,:][0-9{KN_DIGITS}]+)*"   # numbers: 3.5, ೨೦೨೪
    rf"|[{KN_LETTERS}]+"                               # Kannada word incl. marks
    r"|[A-Za-z]+(?:'[A-Za-z]+)?"                       # Latin word
    r"|\.\.\.|…|\S")                                   # ellipsis, any other char

def tokenize(line: str, do_normalize: bool = True) -> list[str]:
    return _TOKEN.findall(normalize(line) if do_normalize else line)

def kannada_words(line: str, do_normalize: bool = True) -> list[str]:
    return [t for t in tokenize(line, do_normalize) if token_class(t) == "kn"]

def classify_tokens(tokens: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in tokens:
        counts[token_class(t)] = counts.get(token_class(t), 0) + 1
    return counts
```

**0.5 `src/common/io_utils.py`**

```python
import json, time
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[2] / "outputs" / "logs"

def read_lines(path):
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        for line in f:
            yield line.rstrip("\r\n")

class StageLog:
    """with StageLog("clean", input=a, output=b) as log: log.add(lines_in=1); log.set(rules={...})"""
    def __init__(self, stage, **meta):
        self.stage, self.data, self.counts = stage, {"stage": stage, **{k: str(v) for k, v in meta.items()}}, {}
    def add(self, **kw):
        for k, v in kw.items(): self.counts[k] = self.counts.get(k, 0) + v
    def set(self, **kw): self.data.update(kw)
    def __enter__(self): self.t0 = time.time(); return self
    def __exit__(self, *exc):
        self.data.update(counts=self.counts, seconds=round(time.time() - self.t0, 2))
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / f"{self.stage}.json").write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{self.stage}] {self.counts} in {self.data['seconds']}s")
```

**0.6 Sample data and tests.** Create `data/sample/kn_sample.txt` with about 25 deliberately messy lines: plain sentences, several sentences on one line, an HTML line (`<p>ಹಂಪಿ ಒಂದು ಐತಿಹಾಸಿಕ ಸ್ಥಳ.</p>`), a URL line (`ಇದನ್ನೂ ಓದಿ: https://…`), a code-mixed line, a duplicated line, abbreviations (`ಡಾ.`, `ಶ್ರೀ.`, `ಪ್ರೊ.`, `ಕ್ರಿ.ಶ.`, `ರೂ.`, `ಕಿ.ಮೀ.`), initials (`ಎಚ್.ಡಿ. ದೇವೇಗೌಡ`), Kannada and Arabic numbers (`೨೦೨೪ರಲ್ಲಿ`, `102.5`, `೩.೫`), a danda line (`।`, `॥`), a ZWNJ word (`ರಾಜ್‌ಕುಮಾರ್`), an ellipsis, and a copyright line. Then ask the AI tool:

```
Read CLAUDE.md. Write tests/test_common.py for src/common: \w+ splits "ಕನ್ನಡ" but tokenize keeps it whole;
punctuation including । is split off; "೨೦೨೪ರಲ್ಲಿ" -> ["೨೦೨೪", "ರಲ್ಲಿ"]; ZWNJ is removed and counted;
kannada_words drops English; token classes; aksharas("ಕನ್ನಡ") == ["ಕ", "ನ್ನ", "ಡ"], akshara_len("ಕರ್ನಾಟಕ") == 4;
kannada_letter_ratio for pure, English and mixed lines.
```

**Done when:** `python -m pytest -q tests` passes, and the repo is pushed with `CLAUDE.md`, `docs/PRD.md`, `src/common/` and the sample file. Also create an empty `observations.md` (columns from section 8) and `runs.csv` (header in section 24).

## 24. Data contracts

Every step reads and writes exactly these paths and formats, so each step can trust the previous one. Change a contract only if the whole team agrees.

**Phase 1 flow:**

```text
data/raw/<source>/...                 step 1    untouched downloads
data/extracted/<source>.txt           step 2    plain text
data/final/corpus_v0.txt              step 3    concat of extracted files
data/interim/<source>.clean.txt       step 6    after cleaning rules
data/clean/<source>.txt               step 8    after global dedup
data/final/corpus_v1.txt              step 8    concat of data/clean/*.txt
data/final/sentences_v1.txt           step 11   one sentence per line
data/final/train.txt, heldout.txt     step 14   90/10 sentence split
```

| File | Format |
| --- | --- |
| Text files (`extracted`, `clean`, `corpus_v*`) | UTF-8, LF, no BOM, **one paragraph per line, blank line between documents**. Source slugs: `wiki`, `indiccorp2`, `sangraha_v`, `sangraha_u`, `indiccorp1`, `news`, `pdf` |
| `manifest.csv` | `source,file,url,downloaded_on,licence,bytes,sha256` |
| `data/final/corpus_v0.sources.tsv` | `source  documents  paragraphs  tokens  bytes` |
| `sentences_v1.txt` | one sentence per line, NFC, deduplicated, no empty lines |
| `train.txt` / `heldout.txt` | a sentence goes to heldout if `int(md5(sentence.encode()).hexdigest(), 16) % 10 == 0`, else train |
| `outputs/freq_<tag>.tsv` | header `rank  type  freq  cum_freq  cum_pct`, sorted by freq desc then type; tags like `v0`, `v1`, `v1_wiki` |
| `outputs/coverage_<tag>.tsv` | `target_pct  types_needed` for 10, 25, 50, 75, 90, 95, 99, then `top_n  coverage_pct` for 100, 1K, 10K, 50K, 100K |
| `outputs/stats/<analysis>_<tag>.json` | flat JSON of numbers |
| `outputs/logs/<stage>.json` | written by `StageLog`: input, output, counts, seconds |
| `gold/segmentation_gold.txt` | paragraphs separated by a blank line; one gold sentence per line inside |
| `resources/kn_abbreviations.txt` | one abbreviation per line with its dots (`ಡಾ.`, `ಕ್ರಿ.ಶ.`), `#` for comments |
| `resources/boilerplate_patterns.txt` | one regex per line; matching lines are dropped |
| `observations.md` | table: `ID, Step, Observation, Evidence, Inference, Action` |

**Phase 2 artifacts:**

| File | Format |
| --- | --- |
| `models/spm/kn_{bpe,unigram}_{8k,16k,32k}.model` + `models/spm/CHOSEN` | SentencePiece models; CHOSEN holds the chosen filename |
| `models/emb/w2v_{cbow,sg}_{100,300}.kv`, `models/emb/ft_{cbow,sg}_{100,300}.bin` | gensim KeyedVectors, fastText binary |
| `eval_sets/similarity_kn.tsv` | `word1  word2  score_0_10` (mean of 4 raters); raw ratings in `similarity_kn_raw.tsv` |
| `eval_sets/analogy_kn.txt` | Google format: `: section` headers, then `a b c d` per line |
| `eval_sets/rare_words_kn.txt` | `word  root` |
| `eval_sets/ner_gold_500.conll` | `token  tag` per line, blank line between sentences; tags B/I-PER, B/I-LOC, B/I-ORG, O |
| `models/{lm,clf,ner}/<name>/` | checkpoint + `config.json` (+ `label_map.json` for clf and ner) |
| `runs.csv` | `date,member,component,model,config_file,data_version,split,metric,value,seed,notes`, one row per metric per run |

**Predict functions the demo imports** (each Phase 2 component exposes a `predict.py`):

```python
# src/phase2/tokenizers/predict.py
def segment(text: str, model: str = "chosen") -> list[str]: ...
# src/phase2/embeddings/predict.py
def neighbours(word: str, k: int = 10, model: str = "ft_sg_300") -> list[tuple[str, float]]: ...
def analogy(a: str, b: str, c: str, k: int = 5) -> list[tuple[str, float]]: ...
# src/phase2/lm/predict.py
def next_words(prefix: str, k: int = 5, model: str = "gpt") -> list[tuple[str, float]]: ...
def generate(prompt: str, max_new_tokens: int = 50, temperature: float = 0.8) -> str: ...
def bpc(text: str, model: str = "gpt") -> float: ...
# src/phase2/classify/predict.py
def classify(text: str, model: str = "best") -> list[tuple[str, float]]: ...
# src/phase2/ner/predict.py
def tag(text: str, model: str = "bilstm_crf") -> list[tuple[str, str]]: ...
```

## 25. Phase 1 build steps

Eighteen steps take the project from downloads to the submitted Phase 1 report. Each prompt assumes `CLAUDE.md` and `docs/PRD.md` are in the repo.

### Step 1: downloaders (owner A)

```
Read CLAUDE.md and docs/PRD.md sections 3 and 24. Build src/download/ with one module per source
(wiki.py, indiccorp2.py, sangraha.py, news.py) and src/download/all.py with a CLI
`python -m src.download.all --sources wiki indiccorp2 ... [--dry-run] [--max-files N]`.
- wiki: knwiki-latest-pages-articles.xml.bz2 from dumps.wikimedia.org/knwiki/latest/, resumable.
- indiccorp2: the Kannada file of ai4bharat/IndicCorpV2 via huggingface_hub (confirm the path on the dataset card).
- sangraha: Kannada parquet files under verified/kan and unverified/kan of ai4bharat/sangraha.
- news: polite scraper (1 request/s, honours robots.txt, own User-Agent) for URLs in resources/news_urls.txt; save raw HTML.
Save to data/raw/<source>/, skip files already complete, append one row per file to manifest.csv with sha256.
```

**Done when:** `--dry-run` lists every file, and a real run of the smallest source writes files and manifest rows.

### Step 2: extractors (owner A)

```
Read docs/PRD.md section 24 (text format: one paragraph per line, blank line between documents). Build src/extract/:
- wiki_xml.py: run wikiextractor --json on the dump, convert to our format, drop titles, lists, tables, references.
- html.py: trafilatura first, BeautifulSoup fallback; article paragraphs only.
- pdf.py: PyMuPDF per page; detect_legacy_font(text) flags pages that are mostly Latin gibberish (Nudi/Baraha fonts);
  write flagged pages to data/extracted/pdf_flagged.txt, not the main output.
- parquet.py: stream the text column with pyarrow in batches. txt.py: plain files, fix line endings, split documents.
- all.py: `python -m src.extract.all --sources ...` -> data/extracted/<source>.txt, UTF-8, LF, no BOM, StageLog counts.
Tests in tests/test_extract.py with small inline Kannada HTML, XML and JSON snippets.
```

**Done when:** tests pass and a saved Kannada news page extracts to clean paragraphs.

### Step 3: format checks and corpus\_v0 (owner A)

```
Build src/build_v0.py: concatenate data/extracted/*.txt (not *_flagged.txt) in a fixed order into data/final/corpus_v0.txt
and write data/final/corpus_v0.sources.tsv (format in PRD section 24; tokens via src.common.tokenizer).
Build scripts/check_format.sh: `file` on every text file, count CRLF lines, detect UTF-16 / BOM, fix with iconv and
dos2unix, print `wc -l -w -c`. Save its output to outputs/format_check.txt. Write report/data_collection.md:
size per source (documents, paragraphs, tokens, bytes) with licences from manifest.csv, and every problem met.
```

**Done when:** `file data/final/corpus_v0.txt` says UTF-8 text, and v0 has been built from the real sources.

### Step 4: type-token analysis on v0 (owner C)

```
Read docs/PRD.md sections 5 and 24. Build src/analysis/type_token.py: `--in FILE --tag TAG [--all-tokens]`.
Stream the file; count Kannada word types with src.common.tokenizer.kannada_words (default) or every token with
--all-tokens; count token classes with classify_tokens. Write outputs/freq_<tag>.tsv and outputs/stats/tt_<tag>.json
(tokens, types, TTR, hapax count and share, dis legomena, class counts, top 50). Add a --chunk-merge mode in case
RAM runs out. Add scripts/unix_freq.sh (tr | sort | uniq -c | sort -rn) and compare its top 100 with ours.
Run on corpus_v0 with --all-tokens (tag v0_all) and without (tag v0).
```

**Done when:** both v0 runs exist, and the v0\_all top 100 shows what pollutes raw counts (punctuation, digits, English).

### Step 5: coverage on v0 and first observations (owner C)

```
Build src/analysis/coverage.py: `--freq outputs/freq_TAG.tsv --tag TAG [--compare TAG1 TAG2 ...]`.
Write outputs/coverage_<tag>.tsv (format in PRD section 24) and plots/coverage_<tag>.png (cumulative coverage vs rank,
log x axis, lines at 50/90/95%). Run on v0. Then read the v0 outputs and add at least 8 rows to observations.md:
what looks wrong in the raw corpus and which cleaning rule in PRD section 4.2 should fix it.
```

**Done when:** coverage table and plot exist for v0, and observations list the problems for step 7 to fix.

### Step 6: boilerplate miner (owner B)

```
Build src/clean/mine_boilerplate.py: across data/extracted/*.txt, find normalized lines that appear in more than
N documents (default 20); write the top 200 with counts to outputs/boilerplate_candidates.tsv. Streaming only.
```

**Done when:** you have reviewed the candidates and added real boilerplate regexes to resources/boilerplate\_patterns.txt.

### Step 7: cleaning rules (owner B)

```
Read docs/PRD.md section 4 and observations.md. Build src/clean/clean.py: `--in data/extracted/X.txt --out
data/interim/X.clean.txt`. Each rule of table 4.2 is its own function, applied in order to each paragraph line;
blank lines pass through. Rules: tags/entities/wiki markup; BOM/CRLF; NFC via src.common.kannada.normalize (indicnlp
normalizer behind a flag); zero-width chars (count first); control chars and spaces; URLs/emails/hashtags/handles;
numbers kept but counted; drop lines with kannada_letter_ratio < 0.8 (flag); legacy-font gibberish; boilerplate
patterns; drop lines with < 3 Kannada words; write lines > 200 words to outputs/long_lines_<source>.txt.
StageLog records lines changed, lines dropped and tokens removed per rule. One test per rule in tests/test_clean.py
using lines from data/sample/kn_sample.txt.
```

**Done when:** tests pass; on the sample the URL, HTML tags, copyright and English-heavy lines are handled as expected.

### Step 8: dedup and corpus\_v1 (owner B)

```
Build src/clean/dedup.py: `--in-dir data/interim --out-dir data/clean --out-concat data/final/corpus_v1.txt`.
Global exact dedup across sources: key = md5 of the normalized paragraph; keep the first occurrence in source order
wiki, indiccorp2, sangraha_v, sangraha_u, indiccorp1, news, pdf. Keep 8-byte hash prefixes in a set; if RAM runs out,
shard by hash prefix on disk. Write duplicates per source and per source pair to outputs/stats/dedup.json.
Optional --near-dup with datasketch MinHash LSH (threshold 0.9) on a sample.
```

**Done when:** corpus\_v1.txt exists, has at least 50M tokens and 98% Kannada tokens, and the sample's repeated line appears once.

### Step 9: cleaning report (owner B)

```
Build src/clean/report_cleaning.py: read outputs/logs/clean*.json and outputs/stats/dedup.json and write
report/cleaning.md: per rule, lines changed, lines dropped, tokens removed, % of corpus; v0 vs v1 totals (tokens,
types, Kannada-token share); 10 before/after examples per rule. Add 5+ observations to observations.md.
```

**Done when:** report/cleaning.md reads well and v1 is frozen (no more changes to corpus\_v1.txt after this step).

### Step 10: v1 analysis, Zipf and Heaps (owner C)

```
Re-run type_token.py and coverage.py on corpus_v1 (tag v1) and on each data/clean/<source>.txt (tags v1_<source>).
Build src/analysis/zipf_heaps.py: Zipf log-log plot with a line fitted on ranks 10-10000 (scipy linregress) and its
slope; Heaps curve recording (tokens seen, types seen) every 1M tokens, fit V = K * N^beta with curve_fit, plot.
Save params to outputs/stats/zipf_heaps_<tag>.json. Draw coverage curves for v0 vs v1 and per source with --compare.
```

**Done when:** v1 and per-source tables exist, Zipf slope and Heaps K, beta are saved, and v0 vs v1 differences are logged as observations.

### Step 11: sentence splitter (owner D)

```
Read docs/PRD.md sections 6 and 24. Build src/segment/segment.py: `--in FILE --out FILE [--abbr
resources/kn_abbreviations.txt] [--baseline]`. Paragraph and document breaks are always boundaries. Candidates:
. ? ! । ॥ plus closing quotes/brackets after them. Do NOT split when: the token before the dot is in the abbreviation
list (match multi-dot ones like ಕ್ರಿ.ಶ. first); it is an initial (1-2 aksharas + dot, followed by another initial or a
word, e.g. ಎಚ್.ಡಿ. ದೇವೇಗೌಡ — use src.common.kannada.akshara_len); digits on both sides (3.5, ೩.೫); ellipsis mid-sentence.
Kannada has no capitals: never use case as a cue. --baseline uses indicnlp sentence_tokenize.sentence_split(text,
lang='kn'). Output one sentence per line, exact duplicates removed (count them). Seed
resources/kn_abbreviations.txt with ಡಾ. ಶ್ರೀ. ಶ್ರೀಮತಿ. ಪ್ರೊ. ಕ್ರಿ.ಶ. ಕ್ರಿ.ಪೂ. ರೂ. ಕಿ.ಮೀ. ಮೀ. ಸೆ.ಮೀ. ಕೆ.ಜಿ.
Tests in tests/test_segment.py with every tricky line of the sample.
```

**Done when:** a sample line with three sentences gives 3, and the lines starting with ಡಾ. and ಕ್ರಿ.ಶ. each stay as one sentence.

### Step 12: abbreviation miner (owner D)

```
Build src/segment/mine_abbrev.py: over corpus_v1.txt collect tokens of at most 3 aksharas that end with a dot inside a
paragraph (not at its end), with frequency and the share of times they appear at paragraph end. Write the top 300 to
outputs/abbrev_candidates.tsv.
```

**Done when:** you have reviewed the candidates, added real abbreviations to the list, and re-run step 11 on corpus\_v1.

### Step 13: gold set and segmentation evaluation (owner D, with the team)

```
Build src/segment/sample_gold.py: sample 300 paragraphs (seed 42), stratified by source, from data/clean/*.txt into
gold/to_annotate.txt. Build src/segment/eval_segment.py: boundary precision, recall, F1 for our splitter and the
baseline against gold/segmentation_gold.txt (format in PRD section 24), boundary-level kappa between two annotator
files, and every error with its type (abbreviation, initial, number, quote, other) in outputs/segment_errors.tsv.
```

Two members mark boundaries (one sentence per line), a third resolves disagreements into the gold file.

**Done when:** our splitter scores F1 of at least 0.95 on the gold set and beats the baseline, or the errors are explained.

### Step 14: train / heldout split (owner D)

```
Build src/segment/split.py exactly as PRD section 24 says (md5 % 10 == 0 -> heldout). Write data/final/train.txt and
heldout.txt and print counts.
```

**Done when:** the heldout share is close to 10% and re-running gives identical files.

### Step 15: held-out OOV and akshara inventory (owner C)

```
Build src/analysis/heldout_oov.py: vocab from train.txt; for vocab sizes 1k to 500k report the OOV token rate on
heldout.txt and plot plots/heldout_oov.png. Build src/analysis/aksharas.py: akshara inventory and coverage with
src.common.kannada.aksharas, saved to outputs/stats/aksharas.json.
```

**Done when:** the OOV curve and akshara inventory exist.

### Step 16: length analysis (owner C)

```
Read docs/PRD.md section 7. Build src/analysis/length_stats.py: `--sentences FILE --tag TAG`. Sentence length in
Kannada words; word length in aksharas and in code points, token- and type-weighted. For each: mean, median, mode, std,
min, max, p5/p25/p75/p95/p99 into outputs/stats/lengths_<tag>.json. Plots with English labels: sentence length
histogram, box plot by source, v0 vs v1 sentence lengths, word length histograms (aksharas vs code points), word length
vs frequency rank. Write the 20 longest sentences and words to outputs/length_outliers_<tag>.txt.
```

**Done when:** all section 7 plots exist and every outlier type is explained in observations.md.

### Step 17: analysis write-up (owner C)

```
Read every outputs/stats/*.json and write report/analysis.md: tables for type-token (v0 vs v1, per source), coverage,
Zipf/Heaps, held-out OOV, aksharas and lengths, with the plots. Under each table, 2-3 sentences of observation and
inference backed by numbers. Compare our 90% coverage figure with a published English figure and cite it.
```

**Done when:** every number in the write-up matches a file in outputs/.

### Step 18: Phase 1 report (owner D, all review)

```
Assemble report/phase1_report.md following the Phase 1 outline in docs/PRD.md section 19 from report/data_collection.md,
report/cleaning.md, report/analysis.md, segmentation results and observations.md grouped by theme. Check every number
against outputs/. Convert to .docx and .pdf with pandoc.
Also write a Makefile with one target per Phase 1 step (download, extract, v0, clean, v1, analyze, segment, split,
lengths) and `make all` chaining them, and confirm it rebuilds everything from data/raw/.
```

**Done when:** every Phase 1 box in section 18 is ticked and the report is submitted.

## 26. Phase 2 build steps

Fourteen steps take the frozen corpus to trained models, a live demo and the final report. Before step 19, add the Phase 2 libraries from section 9 to `requirements-phase2.txt` and install them. Every result goes into `runs.csv`.

### Step 19: subword tokenizers (owner A)

```
Read docs/PRD.md sections 11 and 24. Build src/phase2/tokenizers/:
- train_spm.py: SentencePiece BPE and Unigram at 8k, 16k, 32k on data/final/train.txt, character_coverage=1.0,
  byte_fallback=True, normalization_rule_name=identity, input_sentence_size=5000000, shuffle_input_sentence=True.
- fertility.py: on heldout.txt, fertility (subwords per Kannada word) and unknown rate for each model, whitespace words
  and the ai4bharat/IndicBERTv2 tokenizer -> outputs/stats/tokenizers.json and a table.
- morph_check.py: score how often subword boundaries hit gold morpheme boundaries in eval_sets/morph_words_kn.tsv
  (word<TAB>split with +). Draft 50 inflected words for that file.
- predict.py: segment(text, model="chosen") reading models/spm/CHOSEN.
```

**Done when:** the comparison table is in runs.csv, the team has checked the 50 morph words, and CHOSEN is written with a one-line reason.

### Step 20: evaluation sets for embeddings (owner A, whole team rates)

```
Draft eval_sets/: (1) 300 Kannada word pairs mixing related, partly related and unrelated, as a TSV with empty score
columns for 4 raters, plus merge_ratings.py that averages and reports inter-rater Spearman; (2) about 1000 analogies in
Google format, sections state-capital, kinship-gender, singular-plural, case-dative, case-locative, tense-past;
(3) 200 rare inflected words with roots.
```

**Done when:** every Kannada item is checked by a person, all four members have rated the 300 pairs, and agreement is computed.

### Step 21: word embeddings (owner A)

```
Read docs/PRD.md section 12. Build src/phase2/embeddings/: train_w2v.py and train_fasttext.py (gensim; CBOW and skip-gram;
dim 100 and 300; window 5, min_count 5, negative 10, 5 epochs; --max-tokens for the 10M/50M/all ablation; --corpus to
train on v0 vs v1), eval_similarity.py (Spearman, OOV pairs reported), eval_analogy.py (top-1/top-5 per section, 3CosAdd),
eval_rare.py (root in top-10 neighbours?), viz.py (UMAP of 500 words -> plots/emb_umap.png) and predict.py (neighbours,
analogy). Also evaluate pretrained fastText cc.kn.300.
```

**Done when:** one results table covers every model and evaluation, and fastText vs word2vec on rare words is explained.

### Step 22: n-gram language models (owner B)

```
Read docs/PRD.md section 13. Build src/phase2/lm/ngram.py: own 1- to 4-gram models with add-k and interpolated
Kneser-Ney, word and subword units (subwords via src.phase2.tokenizers.predict), configurable training slice (default
5M tokens), <UNK>, sentence boundary tokens; perplexity on heldout per n and smoothing. Add kenlm_build.sh for a word
4-gram and a character 6-gram on the full train.txt, and bpc.py computing bits per character from a model's total log2
probability over heldout and the heldout character count.
```

**Done when:** a perplexity table for n = 1 to 4 and BPC for every n-gram model are in runs.csv.

### Step 23: LSTM and small GPT (owner B)

```
Build src/phase2/lm/lstm_lm.py and gpt.py (PyTorch, nanoGPT style) on train.txt encoded with the CHOSEN SentencePiece
model. Configs in src/phase2/lm/configs/*.json: LSTM 2 layers x 512; GPT 6 layers, 6 heads, 384 dim, context 256.
Must fit a 4 GB GPU: fp16 autocast, gradient accumulation. Checkpoint every N steps to models/lm/<name>/ and resume
(needed on Kaggle/Colab). Log losses to CSV, plot plots/lm_<name>_loss.png, evaluate perplexity and BPC on heldout.
```

**Done when:** both models beat the 4-gram on BPC, or the gap is explained, and learning curves are saved.

### Step 24: generation and LM tools (owner B)

```
Build src/phase2/lm/generate.py (10 Kannada prompts, temperature 0.8, top-k 50, every model -> outputs/lm_samples.md)
and predict.py with next_words(), generate(), bpc(). Add a spelling-preference function that scores two spellings in
context. Run the v0 vs v1 corpus comparison for the best model. Write report/lm.md.
```

**Done when:** samples, the v0 vs v1 result and report/lm.md exist.

### Step 25: classification data and baselines (owner C)

```
Read docs/PRD.md section 14. Build src/phase2/classify/data.py: download IndicNLP News Article Classification (Kannada),
L3Cube-IndicNews (Kannada) and IndicSentiment (Kannada); if a Hugging Face loading script fails, fetch the raw files.
Normalize text and save fixed splits to data/final/clf/<dataset>/{train,dev,test}.jsonl (text, label).
Build baselines.py: TF-IDF (word 1-2 grams + char 2-5 grams) with LogisticRegression and LinearSVC, and fastText
supervised; accuracy and macro F1 on test.
```

**Done when:** baseline scores for IndicNLP News are in runs.csv.

### Step 26: neural classifiers (owner C)

```
Build src/phase2/classify/cnn.py (Kim CNN, filters 3/4/5) and bilstm.py (BiLSTM + attention) with --emb random | w2v |
fasttext, frozen or fine-tuned, and finetune_bert.py for ai4bharat/IndicBERTv2 (max length 128, fp16, batch 16).
3 seeds per config, mean and std to runs.csv, best model to models/clf/best/. Learning-curve option: 10/25/50/100%
of the training data.
```

**Done when:** random vs word2vec vs fastText embeddings are compared on IndicNLP News with 3 seeds each.

### Step 27: classifier analysis (owner C)

```
Build src/phase2/classify/analyze.py: confusion matrix for the best model, 20 misclassified test examples with a reason
each in outputs/clf_errors.md, learning-curve plot. Build predict.py with classify(). Write report/classification.md.
```

**Done when:** report/classification.md has every table, plot and at least 5 observations.

### Step 28: NER data, gazetteer and CRF (owner D)

```
Read docs/PRD.md section 15. Build src/phase2/ner/data.py: Naamapadam Kannada (ai4bharat/naamapadam; raw files if the
loading script fails) with its gold test set, converted to CoNLL. Build gazetteer.py (Karnataka places, common Kannada
names, organisations; strip case suffixes such as -ನಲ್ಲಿ -ಗೆ -ದ -ನ before lookup) and crf.py with sklearn-crfsuite
(features: word, prefixes/suffixes of 1-4 aksharas, neighbours, is_number, gazetteer flags; --no-suffix ablation).
Evaluate with seqeval per type on the Naamapadam gold test.
```

**Done when:** gazetteer, CRF and CRF without suffix features all have seqeval scores in runs.csv.

### Step 29: our own NER test set (owner D, two annotators)

```
Sample 500 sentences from sentences_v1.txt (seed 42, oversample likely-name sentences with the gazetteer) for Label Studio,
export to eval_sets/ner_gold_500.conll, compute Cohen's kappa. Write eval_sets/NER_GUIDELINES.md (a name with an attached
case suffix, like ಬೆಂಗಳೂರಿನಲ್ಲಿ, is tagged whole as B-LOC).
```

**Done when:** 500 sentences are annotated, disagreements resolved, and kappa is reported.

### Step 30: BiLSTM-CRF and IndicBERT for NER (owner D)

```
Build src/phase2/ner/bilstm_crf.py: fastText vectors from models/emb/ft_sg_300.bin + akshara-level char CNN + BiLSTM +
CRF layer. Build finetune_bert.py for IndicBERTv2 token classification, first-subword labelling. Both fit 4 GB (fp16,
small batch). Evaluate on Naamapadam gold and eval_sets/ner_gold_500.conll; error analysis (boundary vs type errors,
confused pairs). Save best models to models/ner/<name>/; build predict.py with tag(). Write report/ner.md.
```

**Done when:** all NER models are scored on both test sets and report/ner.md is written.

### Step 31: demo app (owner D)

```
Read docs/PRD.md section 16 and the predict functions in section 24. Build src/phase2/demo/app.py in Gradio with tabs:
Corpus explorer, Clean and segment, Tokenizer, Embeddings, Language model, Classifier, NER (highlighted entities).
Import only from each component's predict.py and src.common; load models once; show "model not trained yet" instead of
crashing when a file is missing. Run with `python -m src.phase2.demo.app`.
```

**Done when:** all seven tabs work offline on a laptop. Stretch: deploy to a free Hugging Face Space.

### Step 32: Phase 2 report and viva prep (owner D, all review)

```
Assemble report/phase2_report.md following the Phase 2 outline in docs/PRD.md section 19 from report/*.md, summary tables
built from runs.csv with pandas, and demo screenshots. Check every number against runs.csv. Convert with pandoc.
Then write report/viva_questions.md: 30 likely viva questions on our pipeline, models and results, with short answers
that cite our own numbers.
```

**Done when:** every Phase 2 box in section 18 is ticked, the report is submitted, and each member can demo and explain their steps.
