# PRD — Akshara: Kannada NLP from Corpus to Models (NLP EL)

Dec 1, 2026 · @amith · v2 (single pipeline, 16 steps, strict series)

## 1. Overview and goals

We build a large, clean, UTF-8 Kannada plain-text corpus with a reproducible pipeline,
analyse it, train tokenizers, embeddings and language models on it, use them for text
classification and named entity recognition, and finish with one demo app and one report.

The work is one pipeline in **four stages done in series**. Each member owns one stage,
receives one handoff, delivers one handoff, and never has to come back to an earlier stage.

The core idea of the corpus: build it **twice**. v0 is the raw extracted text, v1 is the
cleaned text. The analyses run on both, and the difference is the evidence for our
observations and inferences.

Why Kannada is interesting: it is agglutinative (one root yields many surface forms with
case, tense, person and clitics glued on). Expect far more word types, more words seen
once, and slower vocabulary coverage than English; that is why the models use subwords.

| Metric | Must hit | Stretch |
| --- | --- | --- |
| Cleaned corpus size (tokens) | 50M | 200M+ |
| Kannada share of word tokens in v1 (punctuation and numbers excluded) | 98% | 99.5% |
| Exact-duplicate paragraphs (v1) | under 1% | 0% |
| `file corpus_v1.txt` | UTF-8 text, LF endings | same |
| Sentence segmentation F1 on our gold set | 0.95 | 0.98 |
| Tokenizer, embeddings, LMs, classifier, NER | each beats its baseline (section 8) | each within reach of its pretrained upper bound |
| Demo | all tabs work offline on a laptop | deployed to a Hugging Face Space |
| Observations logged with evidence | 25 | 50 |
| Rebuild from raw with one command | yes | under 2 h on a laptop |

**Out of scope:** machine translation, speech, training large models from scratch.

## 2. Team, stages and handoffs

| Stage | Owner | Steps | Receives | Delivers (the handoff) |
| --- | --- | --- | --- | --- |
| 1. Corpus | **A** | 1–4 | nothing | frozen `corpus_v1.txt`, `data/clean/<source>.txt`, `corpus_v0.txt`, `manifest.csv`, chapters 2–3 |
| 2. Sentences and analysis | **B** | 5–8 | stage 1 handoff | `sentences_v1.txt`, `train.txt`, `heldout.txt`, frequency and coverage tables, OOV curve, chapters 4–5 |
| 3. Representations and language models | **C** | 9–12 | stage 2 handoff | chosen SentencePiece model, embeddings, language models with `predict.py`, chapters 6–7 |
| 4. Applications and delivery | **D** | 13–16 | stage 3 handoff | classifier, NER tagger, demo app, final report, viva notes |

```text
A: sources → extract → v0 → clean → dedup → v1  ══▶  B: segment → split → analyse  ══▶
C: tokenizers → embeddings → LMs  ══▶  D: classify → NER → demo → report
```

**Rules that keep the series clean**

1. **A handoff is final.** The receiving owner checks the handoff gate (section 11) on day
   one. If it fails, the previous owner fixes it before moving on; after the gate passes,
   nothing upstream changes. Corpus v1 is frozen at the end of stage 1.
2. **Findings never flow backwards.** A problem found later (say, B finds noise in v1) is
   logged as an observation and written into Limitations; it does not reopen stage 1.
   A therefore iterates cleaning with a quick profile (step 3) before freezing.
3. **Each owner writes their own report chapters at the end of their stage.** D assembles
   them; nobody is asked to write later.
4. **Prep while waiting.** Before their stage starts, each owner prepares everything that
   does not need the handoff (section 2.1). This is the only parallel work.
5. **Annotation help** (gold labels, word-similarity ratings) is the only cross-member
   task. It is done by members who are idle at that moment, is scheduled ahead, and never
   blocks the helper's own stage.

### 2.1 Prep while waiting (no handoff needed)

| Owner | Can do before their stage starts |
| --- | --- |
| B | Write the sentence splitter and its tests on `data/sample/kn_sample.txt`; seed the abbreviation list; write the analysis scripts against the sample |
| C | Draft the evaluation sets (word similarity, analogies, morphology words); write tokenizer, embedding and LM scripts against the sample; download pretrained fastText `cc.kn.300` |
| D | Download IndicNLP News, L3Cube-IndicNews, IndicSentiment and Naamapadam; train TF-IDF and gazetteer baselines (they need no corpus); scaffold the demo app with "model not trained yet" placeholders |

### 2.2 Annotation help (scheduled, never blocking)

| Task | Owner | Helpers (idle then) | When |
| --- | --- | --- | --- |
| Segmentation gold set: second annotator for 100 of the 300 paragraphs | B | A (finished), C or D (waiting) | stage 2 |
| Word similarity: 300 pairs rated 0–10 by 4 raters | C | A, B (finished), D (waiting) | sheet drafted in C's prep, rated before stage 3 ends |
| NER test set: second annotator for 500 sentences | D | A, B, C (finished) | stage 4 |

## 3. Kannada facts every stage must respect

- Kannada Unicode block is U+0C80 to U+0CFF. Kannada digits ೦ to ೯ are U+0CE6 to U+0CEF.
- A word is letters **plus combining marks**: vowel signs (ಾ ಿ ೀ …), virama ್ (U+0CCD),
  anusvara ಂ, visarga ಃ. Splitting on marks breaks words.
- **Biggest trap:** Python's `re` `\w` does not match combining marks, so `\w+` splits
  ಕನ್ನಡ at the virama. Use `src.common.tokenizer` everywhere (it uses the Kannada range).
- ZWJ (U+200D) and ZWNJ (U+200C) change rendering only, but in raw text they sit inside
  words and split or duplicate types (observation O3).
- Two-part vowel signs (ೊ ೇ ೋ ೀ ೈ) can be stored composed or decomposed; NFC fixes it (O11).
- No upper/lower case: lowercasing does nothing, capitals cannot signal a sentence start
  or a name.
- Sentence end is usually `.`, sometimes the danda `।` or `॥`. The dot also marks
  abbreviations (ಡಾ. ಕ್ರಿ.ಶ. ಕಿ.ಮೀ.) and initials (ಎಚ್.ಡಿ. ದೇವೇಗೌಡ).
- Count word length in **aksharas** (grapheme clusters, `src.common.kannada.aksharas`),
  not code points: one visible akshara like ಕ್ಷ್ಮೀ is several code points.
- Matplotlib cannot shape Kannada: English axis labels, Kannada examples in tables.

## 4. Data contracts

Every step reads and writes exactly these paths, so each stage can trust the previous one.
Change a contract only if the whole team agrees.

```text
data/raw/<source>/...                 step 2   untouched downloads (never edited)
data/extracted/<source>.txt           step 2   plain text
data/final/corpus_v0.txt              step 2   concat of extracted files (+ .sources.tsv, .offsets.tsv)
data/interim/<source>.clean.txt       step 3   after cleaning rules
data/clean/<source>.txt               step 4   after global dedup
data/final/corpus_v1.txt              step 4   concat of data/clean/*.txt   ══ A → B handoff
data/final/sentences_v1.txt           step 5   one sentence per line
data/final/train.txt, heldout.txt     step 6   sentence split              ══ (part of B → C handoff)
models/spm/, models/emb/, models/lm/  steps 9–12                          ══ C → D handoff
models/clf/, models/ner/              steps 13–14
```

| File | Format |
| --- | --- |
| Text files (`extracted`, `clean`, `corpus_v*`) | UTF-8, LF, no BOM, **one paragraph per line, blank line between documents**. Source slugs: `wiki`, `indiccorp2`, `sangraha_v`, `sangraha_u`, `indiccorp1`, `news`, `pdf` |
| `manifest.csv` | `source,file,url,downloaded_on,licence,bytes,sha256` |
| `data/final/corpus_v0.sources.tsv` (and `corpus_v1.sources.tsv`) | `source  documents  paragraphs  tokens  bytes` |
| `sentences_v1.txt` | one sentence per line, NFC, deduplicated, no empty lines |
| `train.txt` / `heldout.txt` | a sentence goes to heldout if `int(md5(sentence.encode()).hexdigest(), 16) % 10 == 0`, else train |
| `outputs/freq_<tag>.tsv` | header `rank  type  freq  cum_freq  cum_pct`, sorted by freq desc then type; tags like `v0`, `v1`, `v1_wiki` |
| `outputs/coverage_<tag>.tsv` | `target_pct  types_needed` for 10, 25, 50, 75, 90, 95, 99, then `top_n  coverage_pct` for 100, 1K, 10K, 50K, 100K |
| `outputs/stats/<analysis>_<tag>.json` | flat JSON of numbers |
| `outputs/logs/<stage>.json` | written by `StageLog`: input, output, counts, seconds |
| `gold/segmentation_gold.txt` | paragraphs separated by a blank line; one gold sentence per line inside |
| `resources/kn_abbreviations.txt` | one abbreviation per line with its dots (`ಡಾ.`, `ಕ್ರಿ.ಶ.`), `#` for comments |
| `resources/boilerplate_patterns.txt` | one regex per line; matching lines are dropped |
| `models/spm/kn_{bpe,unigram}_{8k,16k,32k}.model` + `models/spm/CHOSEN` | SentencePiece models; CHOSEN holds the chosen filename and a one-line reason |
| `models/emb/w2v_{cbow,sg}_{100,300}.kv`, `models/emb/ft_{cbow,sg}_{100,300}.bin` | gensim KeyedVectors, fastText |
| `eval_sets/similarity_kn.tsv` | `word1  word2  score_0_10` (mean of 4 raters); raw ratings in `similarity_kn_raw.tsv` |
| `eval_sets/analogy_kn.txt` | Google format: `: section` headers, then `a b c d` per line |
| `eval_sets/rare_words_kn.txt` | `word  root` |
| `eval_sets/morph_words_kn.tsv` | `word  split` with `+` between morphemes |
| `eval_sets/ner_gold_500.conll` | `token  tag` per line, blank line between sentences; B/I-PER, B/I-LOC, B/I-ORG, O |
| `models/{lm,clf,ner}/<name>/` | checkpoint + `config.json` (+ `label_map.json` for clf and ner) |
| `runs.csv` | `date,member,component,model,config_file,data_version,split,metric,value,seed,notes`, one row per metric per run |
| `observations.md` | table: `ID, Step, Observation, Evidence, Inference, Action` |

**Predict functions the demo imports** (each component exposes a `predict.py`):

```python
# src/models/tokenizers/predict.py
def segment(text: str, model: str = "chosen") -> list[str]: ...
# src/models/embeddings/predict.py
def neighbours(word: str, k: int = 10, model: str = "ft_sg_300") -> list[tuple[str, float]]: ...
def analogy(a: str, b: str, c: str, k: int = 5) -> list[tuple[str, float]]: ...
# src/models/lm/predict.py
def next_words(prefix: str, k: int = 5, model: str = "gpt") -> list[tuple[str, float]]: ...
def generate(prompt: str, max_new_tokens: int = 50, temperature: float = 0.8) -> str: ...
def bpc(text: str, model: str = "gpt") -> float: ...
# src/apps/classify/predict.py
def classify(text: str, model: str = "best") -> list[tuple[str, float]]: ...
# src/apps/ner/predict.py
def tag(text: str, model: str = "bilstm_crf") -> list[tuple[str, str]]: ...
```

## 5. Stage 1 — Corpus (owner A, steps 1–4)

### 5.1 Sources

A mix: big ready-made dumps for size, plus sources we extract ourselves (XML, HTML, PDF)
so the report shows real conversion work.

| Source | Format | Licence | Size | Priority |
| --- | --- | --- | --- | --- |
| [Kannada Wikipedia dump](https://dumps.wikimedia.org/knwiki/latest/) | MediaWiki XML | CC BY-SA 4.0 | 116 MB bz2 | P0 |
| [IndicCorp v2](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) `data/kn.txt` | plain text | CC0 per the HF card | 19.6 GB (we take a slice with `--max-bytes`) | P0 |
| [Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) `verified/kan`, `unverified/kan` | parquet | CC BY 4.0 | 21 + 4 shards, ~0.35 GB each | P1 |
| [IndicCorp v1](https://indicnlp.ai4bharat.org/corpora/) `kn` | plain text | CC BY-NC 4.0 | medium | P2 |
| Self-scraped news (3–5 sites) | HTML | check each site's terms and robots.txt | small | P1 |
| Kannada Wikisource, government PDFs | HTML, PDF | public domain / gov | small | P2 |

PDF warning: many Kannada PDFs use legacy ASCII-mapped fonts (Nudi, Baraha) and extract as
Latin gibberish. `src/extract/pdf.py` detects such pages and sets them aside.

### 5.2 Cleaning rules (v0 → v1)

Each rule is its own function, applied in order, with lines changed / dropped and tokens
removed logged per rule, so the report can show exactly what each rule did.

| # | Problem | Action | Logged metric |
| --- | --- | --- | --- |
| 1 | Leftover tags, entities, wiki markup | Strip HTML/XML tags, unescape `&amp;` etc. | lines changed |
| 2 | Mixed encodings, BOM, CRLF | UTF-8, no BOM, LF only (already true after extraction; verify) | files converted |
| 3 | Several encodings of the same character | Unicode NFC (+ Indic NLP normalizer behind a flag) | lines changed |
| 4 | ZWJ / ZWNJ, zero-width space, soft hyphen | Count, then remove | occurrences |
| 5 | Control chars, odd whitespace | Remove; collapse runs of spaces | chars removed |
| 6 | URLs, emails, hashtags, @handles | Remove | matches |
| 7 | Numbers (Arabic and Kannada digits) | Keep in text, count; analyses map them to `<NUM>` | number tokens |
| 8 | English and other-script words (code-mixing) | Keep a line only if Kannada letters are at least 80% of its letters | lines dropped |
| 9 | Legacy-font gibberish / mojibake | Drop lines dominated by Latin-1 letters | lines dropped |
| 10 | Boilerplate ("ಇದನ್ನೂ ಓದಿ", menus, copyright lines) | Drop lines matching `resources/boilerplate_patterns.txt` | lines dropped |
| 11 | Too short / too long lines | Drop lines under 3 Kannada words; write lines over 200 words to a review file | lines dropped |
| 12 | Duplicates | Exact dedup on md5 of the normalized paragraph across all sources; optional MinHash near-dup | duplicates removed |

Spelling variation (ಸಂತ vs ಸನ್ತ, dialect spellings, typos) is **not** normalized; it is
measured and reported as an observation.

### Step 1: setup and shared code — done

Repo, `CLAUDE.md`, `requirements.txt`, `src/common/` (`kannada.py`, `tokenizer.py` — the one
tokenizer — and `io_utils.py` with `StageLog`), `data/sample/kn_sample.txt` (26 messy lines),
tests, `observations.md`, `runs.csv`.

**Done when:** `python -m pytest -q tests` passes.

### Step 2: acquire, extract, corpus_v0 — done

```
Read CLAUDE.md and docs/PRD.md sections 4 and 5. Build src/download/ (one module per source,
resumable, --dry-run, --max-files, --max-bytes; manifest.csv row with sha256 per file),
src/extract/ (wiki XML, HTML with trafilatura + BeautifulSoup fallback, PDF with legacy-font
detector, parquet, txt; output in the section 4 text format), src/build_v0.py (concat in the
fixed source order + sources.tsv + offsets.tsv) and scripts/check_format.sh (file, BOM, CRLF,
invalid UTF-8, non-NFC, wc). Write report/data_collection.md and log observations.
```

**Done when:** `file data/final/corpus_v0.txt` says UTF-8 text, v0 is built from real
sources, and every problem met is in the report and `observations.md`.

### Step 3: cleaning rules with a quick profile loop

```
Read docs/PRD.md section 5.2 and observations.md. Build src/clean/mine_boilerplate.py:
normalized lines that appear in more than N documents (default 20) across data/extracted/*.txt;
top 200 with counts to outputs/boilerplate_candidates.tsv (IndicCorp has no document
boundaries, O10: mine it per source). Build src/clean/clean.py: --in data/extracted/X.txt
--out data/interim/X.clean.txt; each rule of table 5.2 (1-11) is its own function applied in
order; blank lines pass through; StageLog records per rule lines changed, lines dropped,
tokens removed, and 5 before/after examples. Build src/clean/profile.py: token classes,
Kannada share, top 100 types, zero-width and non-NFC counts for any text file, in seconds
on a 1M-line sample. One test per rule in tests/test_clean.py using the sample file.
```

Iterate: profile v0 → clean → profile → adjust rules or boilerplate patterns, until the
Kannada-token share and top types stop changing. This loop replaces any later "rerun
cleaning" request: after step 4, v1 is frozen.

**Done when:** tests pass; on the sample the URL, HTML, copyright and English-heavy lines
are handled; the profile of the cleaned files shows a Kannada share of word tokens of at least 98%.

### Step 4: dedup, corpus_v1, cleaning chapter — A → B handoff

```
Build src/clean/dedup.py: --in-dir data/interim --out-dir data/clean --out-concat
data/final/corpus_v1.txt. Global exact dedup: key = md5 of the normalized paragraph; keep the
first occurrence in source order wiki, indiccorp2, sangraha_v, sangraha_u, indiccorp1, news,
pdf; 8-byte hash prefixes in a set. Duplicates per source and per source pair to
outputs/stats/dedup.json. Optional --near-dup (MinHash LSH, threshold 0.9) on a sample.
Write corpus_v1.sources.tsv like v0's. Build src/clean/report_cleaning.py -> report/cleaning.md:
per rule lines changed / dropped / tokens removed and % of corpus; v0 vs v1 totals (tokens,
types, Kannada share); before/after examples. Run scripts/check_format.sh on v1.
```

**Done when:** the A → B gate in section 11 passes and `report/cleaning.md` is written.

## 6. Stage 2 — Sentences and analysis (owner B, steps 5–8)

### 6.1 Sentence segmentation rules

Paragraph and document breaks are always sentence breaks. Boundary candidates: `.` `?` `!`
`।` `॥`, plus closing quotes or brackets right after them.

| False boundary | Example | Rule |
| --- | --- | --- |
| Titles and honorifics | ಡಾ. ಶ್ರೀ. ಪ್ರೊ. | abbreviation list: no split |
| Initials | ಎಚ್.ಡಿ. ದೇವೇಗೌಡ, ಎಸ್.ಎಂ. ಕೃಷ್ಣ | 1–2 aksharas + dot, followed by another initial or a word: no split |
| Era and units | ಕ್ರಿ.ಶ. ಕ್ರಿ.ಪೂ. ಕಿ.ಮೀ. ರೂ. | abbreviation list (match multi-dot ones first) |
| Decimals and versions | 3.5, ೩.೫, 2.0.1 | digit on both sides: no split |
| Ellipsis | ... | one mark; split only if a new clause follows |
| List numbering | 1. 2. at line start | no split after the number |

Kannada has no capitals, so "next word is capitalized" is never a cue. The abbreviation list
is mined from data: tokens of at most 3 aksharas ending in a dot inside a paragraph, ranked by
frequency and by how rarely they end a paragraph; the top 200 are reviewed by hand.

### 6.2 Analysis definitions

| Statistic | Definition |
| --- | --- |
| Tokens N | total running words (Kannada words by default; `--all-tokens` for every class) |
| Types V | distinct word forms |
| Type-token ratio | V / N, compared only at equal N |
| Hapax / dis legomena | types seen once / twice, and their share of V |
| Zipf | log-log frequency vs rank, slope fitted on ranks 10–10,000 (expect about −1) |
| Heaps | V against N every 1M tokens, fit V = K·N^β (high β = agglutination signature) |
| Coverage k(p) | smallest k such that the top k types cover p of all tokens |
| Held-out OOV | vocabulary from train.txt; OOV token rate on heldout.txt for sizes 1K–500K |
| Aksharas | inventory and coverage of grapheme clusters |
| Lengths | sentence length in words; word length in aksharas and code points, token- and type-weighted; mean, median, mode, std, min, max, p5/p25/p75/p95/p99 |

Run vocabulary statistics on v0 and v1, and on each source of v1 separately: v0 vs v1 shows
what cleaning bought (to be written up, not to reopen cleaning), per source shows register.

### Step 5: sentence splitter, abbreviations, gold set, evaluation

```
Read docs/PRD.md sections 3, 4 and 6.1. Build src/segment/segment.py: --in FILE --out FILE
[--abbr resources/kn_abbreviations.txt] [--baseline]; rules of table 6.1; --baseline uses
indicnlp sentence_tokenize.sentence_split(text, lang='kn'). Seed resources/kn_abbreviations.txt
with ಡಾ. ಶ್ರೀ. ಶ್ರೀಮತಿ. ಪ್ರೊ. ಕ್ರಿ.ಶ. ಕ್ರಿ.ಪೂ. ರೂ. ಕಿ.ಮೀ. ಮೀ. ಸೆ.ಮೀ. ಕೆ.ಜಿ.
Build src/segment/mine_abbrev.py (top 300 candidates from corpus_v1 to outputs/abbrev_candidates.tsv),
src/segment/sample_gold.py (300 paragraphs, seed 42, stratified by source, from data/clean/*.txt)
and src/segment/eval_segment.py (boundary precision, recall, F1 for ours and the baseline;
boundary-level kappa on the 100 double-annotated paragraphs; every error with its type
in outputs/segment_errors.tsv). Tests in tests/test_segment.py with every tricky sample line.
```

B annotates all 300 paragraphs; one helper annotates 100 of them for agreement (section 2.2).

**Done when:** our splitter has F1 ≥ 0.95 on the gold set and beats the baseline, or the
errors are explained; review of the abbreviation candidates is finished.

### Step 6: sentences_v1 and the train / heldout split

```
Run segment.py on corpus_v1 -> data/final/sentences_v1.txt (one sentence per line, exact
duplicates removed and counted). Build src/segment/split.py exactly as section 4 says
(md5 % 10 == 0 -> heldout) -> data/final/train.txt, heldout.txt; print counts.
```

**Done when:** heldout share is close to 10% and re-running gives identical files.

### Step 7: vocabulary analysis (type-token, coverage, Zipf, Heaps, OOV, aksharas)

```
Read docs/PRD.md section 6.2. Build src/analysis/type_token.py (--in FILE --tag TAG
[--all-tokens], streaming; freq_<tag>.tsv and stats/tt_<tag>.json with tokens, types, TTR,
hapax count and share, dis legomena, class counts, top 50; --chunk-merge if RAM runs out),
scripts/unix_freq.sh (tr | sort | uniq -c cross-check of the top 100), coverage.py
(coverage_<tag>.tsv, plots/coverage_<tag>.png with log x axis, --compare for v0 vs v1 and per
source), zipf_heaps.py (plots/zipf.png, plots/heaps.png, stats/zipf_heaps_<tag>.json),
heldout_oov.py (plots/heldout_oov.png) and aksharas.py (stats/aksharas.json).
Run on corpus_v0 (tags v0, v0_all), corpus_v1 (v1) and each data/clean/<source>.txt (v1_<source>).
```

**Done when:** all tables and plots exist, and v0 vs v1 differences are logged as observations.

### Step 8: length analysis and corpus chapters — B → C handoff

```
Build src/analysis/length_stats.py: --sentences FILE --tag TAG; statistics of section 6.2 to
outputs/stats/lengths_<tag>.json; plots (English labels): sentence length histogram, box plot
by source, v0 vs v1 sentence lengths, word length in aksharas vs code points, word length vs
frequency rank; 20 longest sentences and words to outputs/length_outliers_<tag>.txt.
Write report/segmentation.md and report/analysis.md: every table and plot with 2-3 sentences
of observation and inference backed by numbers; compare our 90% coverage figure with a
published English figure and cite it.
```

**Done when:** the B → C gate in section 11 passes and every number in the chapters matches
a file in `outputs/`.

## 7. Stage 3 — Representations and language models (owner C, steps 9–12)

Install `requirements-models.txt`. Every result is a row in `runs.csv`.

### Step 9: subword tokenizers

| Tokenizer | Vocab sizes | Library |
| --- | --- | --- |
| Whitespace words (baseline) | top 50K, 100K | step 7 frequency table |
| SentencePiece BPE | 8K, 16K, 32K | `sentencepiece` |
| SentencePiece Unigram | 8K, 16K, 32K | `sentencepiece` |
| Character / akshara | all | `src.common.kannada.aksharas` |
| IndicBERTv2 tokenizer (reference) | fixed | `transformers` |

```
Build src/models/tokenizers/: train_spm.py (BPE and Unigram at 8k/16k/32k on train.txt,
character_coverage=1.0, byte_fallback=True, normalization_rule_name=identity,
input_sentence_size=5000000, shuffle_input_sentence=True), fertility.py (subwords per Kannada
word and unknown rate on heldout.txt for every tokenizer -> outputs/stats/tokenizers.json),
morph_check.py (share of subword boundaries on gold morpheme boundaries in
eval_sets/morph_words_kn.tsv, 50 words such as ಮನೆಗಳಲ್ಲಿ = ಮನೆ+ಗಳ+ಅಲ್ಲಿ) and predict.py.
```

**Done when:** the comparison table is in `runs.csv` and `models/spm/CHOSEN` names the chosen
model with a one-line reason (likely Unigram 16K or 32K).

### Step 10: word embeddings and their evaluation sets

| Model | Variants | Settings |
| --- | --- | --- |
| word2vec (`gensim`) | CBOW, skip-gram | dim 100 and 300, window 5, min_count 5, negative 10, 5 epochs |
| fastText (`gensim`) | CBOW, skip-gram | same, char n-grams 3–6 |
| Pretrained reference | `cc.kn.300` | none |
| Ablations | corpus size 10M / 50M / full; v0 vs v1 | best model only |

Evaluation sets (drafted in C's prep, section 2.1):
1. Word similarity: 300 pairs (related, partly related, unrelated), rated 0–10 by 4 raters;
   score = Spearman between cosine and the mean rating; report inter-rater agreement.
2. Analogies: about 1,000 items, sections state-capital, kinship-gender, singular-plural
   (ಮನೆ : ಮನೆಗಳು :: ಮರ : ಮರಗಳು), case-dative, case-locative, tense-past; top-1 and top-5 (3CosAdd).
3. Rare words: 200 inflected forms absent from the training vocabulary, with roots; only
   fastText can embed them; check whether the root is among the top-10 neighbours.

```
Build src/models/embeddings/: train_w2v.py, train_fasttext.py (--max-tokens, --corpus),
eval_similarity.py, eval_analogy.py, eval_rare.py, merge_ratings.py, viz.py (UMAP of 500
words by category -> plots/emb_umap.png) and predict.py (neighbours, analogy).
Also evaluate pretrained cc.kn.300.
```

**Done when:** one table covers every model and evaluation, and fastText vs word2vec on rare
words is explained (expected: fastText wins because ಮನೆಗಳಲ್ಲಿ shares n-grams with ಮನೆ).

### Step 11: n-gram language models

```
Build src/models/lm/ngram.py: 1- to 4-gram models with add-k and interpolated Kneser-Ney, word
and subword units (subwords via the CHOSEN SentencePiece model), <UNK>, sentence boundaries,
configurable training slice (default 5M tokens); perplexity on heldout per n and smoothing.
Add kenlm_build.sh (word 4-gram, character 6-gram on full train.txt) and bpc.py.
```

Perplexity is only comparable within one unit; **bits per character** compares all models:
BPC = −Σ log₂ P(tᵢ | t<ᵢ) / number of characters in the held-out text.

**Done when:** a perplexity table for n = 1 to 4 and BPC for every n-gram model are in `runs.csv`.

### Step 12: LSTM and small GPT, generation, LM chapter — C → D handoff

```
Build src/models/lm/lstm_lm.py (2 layers x 512) and gpt.py (nanoGPT style: 6 layers, 6 heads,
384 dim, context 256) on train.txt encoded with the CHOSEN model. Fit a 4 GB GPU: fp16
autocast, gradient accumulation, checkpoint every N steps and resume (Kaggle/Colab). Loss
curves to plots/lm_<name>_loss.png; perplexity and BPC on heldout. Build generate.py (10
prompts, temperature 0.8, top-k 50 -> outputs/lm_samples.md), predict.py (next_words,
generate, bpc) and a spelling-preference scorer. Run v0 vs v1 for the best model.
Write report/representations.md (tokenizers, embeddings) and report/lm.md.
```

**Done when:** the C → D gate in section 11 passes.

## 8. Stage 4 — Applications and delivery (owner D, steps 13–16)

| Component | Ours | Baseline | Upper bound | Metric |
| --- | --- | --- | --- | --- |
| Classification | CNN / BiLSTM on our embeddings | TF-IDF + logistic regression | fine-tuned IndicBERTv2 | accuracy, macro F1 |
| NER | CRF, BiLSTM-CRF | gazetteer lookup | fine-tuned IndicBERTv2 | entity-level F1 (seqeval) |

### Step 13: text classification

Datasets: [IndicNLP News](https://github.com/AI4Bharat/indicnlp_corpus) (start here),
[L3Cube-IndicNews](https://arxiv.org/abs/2401.02254) headlines, [IndicSentiment](https://huggingface.co/datasets/ai4bharat/IndicSentiment) if time allows.

```
Build src/apps/classify/: data.py (download, normalize, fixed splits to
data/final/clf/<dataset>/{train,dev,test}.jsonl), baselines.py (TF-IDF word 1-2 + char 2-5
grams with LogisticRegression and LinearSVC; fastText supervised), cnn.py (Kim CNN 3/4/5) and
bilstm.py (BiLSTM + attention) with --emb random | w2v | fasttext, frozen or fine-tuned,
finetune_bert.py (IndicBERTv2, length 128, fp16, batch 16), analyze.py (confusion matrix,
20 misclassified examples with reasons, learning curve at 10/25/50/100%) and predict.py.
3 seeds per neural config; mean and std to runs.csv.
```

**Done when:** random vs word2vec vs fastText embeddings are compared on IndicNLP News with
3 seeds each, and `report/classification.md` has its tables, plots and 5+ observations.

### Step 14: named entity recognition

Data: [Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) Kannada (projected
training labels, manual gold test set) and our own 500 sentences from `sentences_v1.txt`
(D annotates, one helper double-annotates; Cohen's kappa). Kannada difficulties to write up:
no capitals, case suffixes glued to names (ಬೆಂಗಳೂರಿನಲ್ಲಿ is tagged whole as B-LOC), noisy
projected labels.

```
Build src/apps/ner/: data.py (CoNLL conversion), gazetteer.py (Karnataka places, names,
organisations; strip case suffixes -ನಲ್ಲಿ -ಗೆ -ದ -ನ before lookup), crf.py (sklearn-crfsuite:
word, 1-4 akshara prefixes/suffixes, neighbours, is_number, gazetteer flags; --no-suffix
ablation), bilstm_crf.py (fastText vectors + akshara char CNN + BiLSTM + CRF),
finetune_bert.py (first-subword labelling), sample_gold.py, eval with seqeval per type on
Naamapadam gold and eval_sets/ner_gold_500.conll, error analysis, predict.py.
Write eval_sets/NER_GUIDELINES.md and report/ner.md.
```

**Done when:** all NER models are scored on both test sets, with the CRF suffix ablation.

### Step 15: demo app

```
Build src/apps/demo/app.py in Gradio with tabs: Corpus explorer (stats, Zipf/coverage plots,
rank of any word), Clean and segment, Tokenizer, Embeddings (neighbours, analogy, unseen
words), Language model (next words, generation, BPC), Classifier, NER (highlighted entities,
CRF vs BiLSTM-CRF). Import only predict.py files and src.common; load models once; show
"model not trained yet" instead of crashing. Run with `python -m src.apps.demo.app`.
```

**Done when:** all seven tabs work offline on a laptop (stretch: Hugging Face Space).

### Step 16: final report, Makefile, viva

```
Assemble report/final_report.md from the chapters (outline in section 12), observations.md
grouped by theme, and summary tables built from runs.csv with pandas; check every number
against outputs/ and runs.csv; convert to .docx and .pdf with pandoc. Write a Makefile with
one target per step and `make all`, and confirm it rebuilds the corpus from data/raw/.
Write report/viva_questions.md: 30 likely questions with answers citing our numbers.
```

**Done when:** every box in section 11 is ticked and the report is submitted.

## 9. Observation and inference log

Every member adds rows to `observations.md` as they find them, with the number or file that
proves it. The report's discussion chapter is written from this table.

Good inference sounds like: "X changed by Y% after rule Z, so Z was needed", or "Wikipedia
sentences are longer than news by N tokens, so register matters for the training mix".

## 10. Repo and tech stack

Python 3.11 plus standard Unix tools; everything streams line by line.

```text
akshara/
├── CLAUDE.md  README.md  requirements.txt  requirements-models.txt  manifest.csv  runs.csv  observations.md
├── docs/PRD.md
├── resources/            kn_abbreviations.txt  boilerplate_patterns.txt  news_urls.txt
├── src/common/           kannada.py  tokenizer.py  io_utils.py        (shared, stage 1)
├── src/download/  src/extract/  src/build_v0.py  src/clean/            (stage 1, A)
├── src/segment/   src/analysis/                                        (stage 2, B)
├── src/models/           tokenizers/  embeddings/  lm/                 (stage 3, C)
├── src/apps/             classify/  ner/  demo/                        (stage 4, D)
├── scripts/              check_format.sh  unix_freq.sh  kenlm_build.sh
├── data/                 raw/ extracted/ interim/ clean/ final/ sample/  (all but sample git-ignored)
├── gold/  eval_sets/  models/ (git-ignored)  outputs/  plots/  report/  tests/
```

| Need | Tool |
| --- | --- |
| Corpus | `requests`, `huggingface_hub`, `wikiextractor`, `trafilatura`, `beautifulsoup4`, `pymupdf`, `pyarrow`, `indic-nlp-library`, `regex`, `datasketch` |
| Analysis | `pandas`, `numpy`, `matplotlib`, `scipy`; `file`, `iconv`, `dos2unix`, `wc`, `sort`, `uniq` |
| Models | `sentencepiece`, `gensim`, `kenlm`, `torch`, `transformers`, `scikit-learn`, `sklearn-crfsuite`, `seqeval`, `umap-learn`, `gradio` |

Engineering rules: every script takes input and output paths, prints counts, and is safe to
re-run; `LC_ALL=C sort` for counting; seed 42 everywhere.

**Compute plan** (16 GB RAM, 4 GB GPU such as an RTX 3050): CPU for tokenizers, word2vec,
fastText, n-grams, CRF; GPU with fp16 for the LSTM, small GPT (10–30M parameters),
CNN/BiLSTM, BiLSTM-CRF and IndicBERTv2 at length 128; Kaggle/Colab for anything bigger.

## 11. Handoff gates and acceptance criteria

**A → B (end of step 4)**
- [ ] `manifest.csv` lists every raw file with URL, licence, sha256
- [ ] `file` reports UTF-8 text with LF endings for v0 and v1
- [ ] v1 has at least 50M Kannada word tokens, a Kannada share of word tokens of at least 98% (`src/clean/profile.py`), and under 1% exact-duplicate paragraphs
- [ ] `report/data_collection.md` and `report/cleaning.md` written; observations logged

**B → C (end of step 8)**
- [ ] `sentences_v1.txt`, `train.txt`, `heldout.txt` exist; heldout ≈ 10%, split reproducible
- [ ] Segmentation F1 ≥ 0.95 on the 300-paragraph gold set, baseline compared
- [ ] Type-token, coverage, Zipf, Heaps, OOV, akshara and length outputs for v0, v1 and each source
- [ ] `report/segmentation.md` and `report/analysis.md` written

**C → D (end of step 12)**
- [ ] Tokenizer comparison table and `models/spm/CHOSEN`
- [ ] word2vec and fastText trained; similarity, analogy and rare-word sets built and scored
- [ ] n-gram, LSTM and GPT models with perplexity per unit and BPC for all
- [ ] `predict.py` for tokenizers, embeddings and LM; `report/representations.md`, `report/lm.md`

**Final (end of step 16)**
- [ ] Classifier results on IndicNLP News: baselines, CNN with 3 embedding types, IndicBERTv2; 3 seeds each
- [ ] NER on Naamapadam gold and our 500 sentences; CRF suffix ablation
- [ ] Every experiment in `runs.csv`, reproducible from a config file
- [ ] Demo app runs offline with all seven tabs
- [ ] `make all` rebuilds the corpus from `data/raw/`; observation log has 25+ rows with evidence
- [ ] Final report submitted

## 12. Report outline (one report)

| # | Chapter | Written by (end of stage) |
| --- | --- | --- |
| 1 | Introduction: why Kannada, script and morphology | D |
| 2 | Data collection and conversion | A |
| 3 | Cleaning: each rule, what it removed, v0 vs v1 | A |
| 4 | Sentence segmentation: method, abbreviations, evaluation, errors | B |
| 5 | Corpus analysis: type-token, Zipf, Heaps, coverage, OOV, aksharas, lengths | B |
| 6 | Subword tokenizers and word embeddings | C |
| 7 | Language models: n-gram to GPT, perplexity and BPC, samples | C |
| 8 | Text classification | D |
| 9 | Named entity recognition | D |
| 10 | Demo app | D |
| 11 | Observations and inferences, grouped by theme | D (from the shared log) |
| 12 | Limitations, future work, team contributions; appendix with commands | D |

## 13. Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| A stage runs late and blocks everyone after it | Series delay | Prep while waiting (2.1); gates checked on day one; each stage has a fixed end date |
| Noise found after v1 is frozen | Tempting to reopen stage 1 | Log it, report it under Limitations; A's profile loop (step 3) catches most of it early |
| Downloads too large for laptops | Blocks stage 1 | `--max-bytes` slice of IndicCorp v2; Sangraha shards with `--max-files` |
| Tokenizer bug found late | All numbers wrong | One tokenizer module, unit-tested in step 1 |
| Legacy-font PDFs | Garbage in corpus | Detector + drop rule; PDFs are a small slice |
| Overlap between sources | Inflated size, skewed counts | Global dedup with per-source-pair duplicate rates |
| Licence mix (CC0, CC BY, CC BY-SA, CC BY-NC) | Reuse limits | Licence per file in `manifest.csv`; academic use only |
| GPU too small, cloud sessions time out | Neural runs stall | Small models first; fp16; checkpoint and resume |
| Perplexities not comparable across tokenizers | Wrong conclusions | Bits per character for every cross-model comparison |
| HF datasets need old loading scripts | Setup delays | Download raw files from the dataset repos directly (D's prep) |

## 14. Timeline (10 weeks)

| Weeks | Stage (owner) | Others meanwhile |
| --- | --- | --- |
| 1–2 | 1 Corpus (A) | B, C, D: prep (2.1) |
| 3–4 | 2 Sentences and analysis (B) | A: annotation help, then free; C, D: prep |
| 5–7 | 3 Representations and LMs (C) | A, B: similarity ratings; D: prep (baselines, demo scaffold) |
| 8–10 | 4 Applications and delivery (D) | A, B, C: NER annotation help, review the report |

Open question: the real submission deadline. Compress the bands to fit; the gates stay.

## 15. Using this PRD with an AI coding tool

Each step above has one prompt to paste into the tool (Claude Code, Cursor or similar) and a
**Done when** check you run yourself. Read the diff; if you cannot explain a function, ask the
tool to explain and comment it. Every script runs on `data/sample/kn_sample.txt` first, then on
real data. Commit after every passed step.
