# Stage 2: Corpus Vocabulary, Distributional Laws, and Length Analysis

This chapter documents PRD Stage 2 steps 7–8: type–token distributions (`v0` vs `v1` and per-source), Unix cross-validation, cumulative coverage vs English, Zipf's and Heaps' laws, held-out OOV curves, akshara inventory, and sentence/word length statistics.

> **Provenance note:** Stage 1 `report/data_collection.md` and `report/cleaning.md` were generated on the `2026-11-01` `knwiki` snapshot (`201,259,138` cleaned tokens). Rebuilding Stage 1 locally from the frozen `manifest.csv` (`2026-12-02` `knwiki` dump, 36,050 XML docs) produced bit-for-bit matching SHA-256 checksums for all raw archives and `201,551,814` tokens in `corpus_v1.txt` (`outputs/stats/profile_v1_local.json`).

## 1. Type–Token Statistics and Cleaning Effect (`v0` vs `v1`)

Using `src/common/tokenizer.py` (`outputs/stats/tt_v0_all.json`, `tt_v0.json`, `tt_v1.json`):

| Metric | `v0_all` (all tokens) | `v0` (Kannada words) | `v1` (Kannada words) | Change (`v0` $\rightarrow$ `v1`) |
| --- | ---: | ---: | ---: | ---: |
| Lines (paragraphs) | 5,812,596 | 5,812,596 | 5,267,382 | $-9.38\%$ |
| Tokens | 218,122,885 | 172,885,514 | **164,306,814** | $-4.96\%$ |
| Types ($V$) | 5,748,986 | 5,315,670 | **5,292,215** | $-0.44\%$ |
| Type–Token Ratio (TTR) | 0.026357 | 0.030747 | 0.032209 | $+4.75\%$ relative |
| Hapax legomena ($f=1$) | 3,475,003 (60.45%) | 3,219,240 (60.56%) | **3,314,206 (62.62%)** | $+2.06$ pp |
| Dis legomena ($f=2$) | 802,745 (13.96%) | 738,882 (13.90%) | 683,312 (12.91%) | $-0.99$ pp |

Token-class counts clarify why raw `--all-tokens` counts mislead without cleaning:
- In `v0_all`, non-Kannada tokens account for 45.24M tokens (`punct = 33,748,351`, `num = 4,790,578`, `other = 3,394,711`, `latin = 3,303,731`). Rank #1 is `.` (16.32M), Rank #2 is `,` (8.69M), and **Rank #3 is U+200C ZWNJ (`other`, `2,536,340`)** — outranking the top Kannada word `ಮತ್ತು` (`2,298,510`) because zero-width joiners tokenize into `"other"`.
- In `v1`, Stage 1 cleaning cuts `"other"` by **97.9%** (`3,394,711` $\rightarrow$ `71,387`) and `"latin"` by **60.3%** (`3,303,731` $\rightarrow$ `1,310,881`), leaving Kannada words at **99.17%** of word-bearing tokens (`kn = 164,306,814`).
- **Hapax inspection (`O5`):** In `v1`, `75.54%` of all word types occur $\le 2$ times ($f=1$: `62.62%`, $f=2$: `12.91%`). In a deterministic 100-hapax sample (`seed=42` from `outputs/freq_v1.tsv`), `98/100` words are 3–11 aksharas and `2/100` end in Sangraha visarga `ಃ`. Genuine multi-morpheme inflections and compounds dominate (`ವೃತ್ತಿಜೀವನದಲ್ಲಿದ್ದಾರೆ`, `ಕರ್ಮೋಪಾಸನೆಗಳಿಂದ`, `ಸಂಭವಿಸಿರುವುದೆಂದು`, `ಉದ್ಯಮಿಗಳಿಂದಲೇ`, loanword clitics like `ಸ್ಟೋರಿಯಷ್ಟೇ`), alongside occasional unspaced pairs (`ಸ್ಪಷ್ಟವಾದಜೀವನದ`).

### Top Types and Unix Cross-Check

The top 10 Kannada words in `v1` (`outputs/stats/tt_v1.json`) are function words, conjunctions, demonstratives, and pronouns (`ಮತ್ತು` 2,192,450; `ಈ` 1,801,902; `ಎಂದು` 1,481,386; `ಅವರು` 748,271; `ಹಾಗೂ` 721,464; `ಒಂದು` 634,697; `ಆದರೆ` 525,721; `ಅವರ` 487,659; `ಇದು` 457,314; `ಬಗ್ಗೆ` 422,464). Detached case fragments also appear in the top 50 (`ರಲ್ಲಿ` 250,115; `ರ` 233,182; `ಕೆ` 177,680; `ನೇ` 163,530) where numbers or Latin tokens precede Kannada suffixes (`2020ರಲ್ಲಿ`, `5ನೇ`), alongside transliterated initial `ಎಸ್` (rank 30, 199,533) and news entities `ಕಾಂಗ್ರೆಸ್` (rank 42, 169,992) and `ಬಿಜೆಪಿ` (rank 48, 162,514).

Cross-checking against standard Unix tools (`tr -s '[:space:]' '\n' | grep -v '^$' | LC_ALL=C sort | uniq -c | sort -rn | head -n 100` in `outputs/freq_unix_top100.txt`):
- Top 3 agree in rank (`ಮತ್ತು`: `2,180,376` Unix vs `2,192,450` Python; `ಈ`: `1,763,064` vs `1,801,902`; `ಎಂದು`: `1,460,469` vs `1,481,386`).
- Ranks 4 and 5 swap (`ಹಾಗೂ` `719,116` > `ಅವರು` `669,551` in Unix vs `721,464` < `748,271` in Python) because `ಅವರು` frequently precedes a comma or period (`ಅವರು,`), causing naive whitespace splitting to fragment its count, while clause-final words with attached punctuation (`ಎಂದರು.` 146,186; `ಹೇಳಿದರು.` 140,369; `ಇದೆ.` 120,476) and bare hyphens (`-` 226,578) pollute Unix ranks. *(Operational note: under Windows Git Bash, `scripts/unix_freq.sh`'s `set -euo pipefail` exits non-zero when `head` sends `SIGPIPE` to `sort -rn`, and sorting the 3.7 GB file required `-S 512M --compress-program=gzip` to stay within `/tmp`.)*

### Per-Source Comparison (`v1`)

| Source | Lines | Kannada Tokens | Types ($V$) | TTR | Hapax Share | 90% Coverage $k(0.9)$ | #1 Type |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v1_wiki` | 359,703 | 15,982,922 | 1,397,856 | 0.087459 | 63.99% | **218,916** | `ಮತ್ತು` (409,749) |
| `v1_indiccorp2` | 2,635,564 | 69,470,260 | 2,349,490 | 0.033820 | 60.96% | **91,717** | `ಮತ್ತು` (786,950) |
| `v1_sangraha_v` | 1,228,447 | 39,737,540 | 2,439,276 | 0.061385 | **66.03%** | 180,366 | **`ಈ`** (479,399) |
| `v1_sangraha_u` | 1,043,668 | 39,116,092 | 1,763,028 | 0.045072 | 60.62% | 108,508 | `ಮತ್ತು` (548,278) |

`v1_sangraha_v` exhibits **more unique types (2.44M) and a higher hapax share (66.03%) than `v1_indiccorp2` (2.35M types, 60.96%) despite having 42.8% fewer tokens** — reflecting OCR/scanned-book variants and the visarga `ಃ` substitution noted in Stage 1 (`O19`). Conversely, encyclopedic `v1_wiki` has the highest `k(0.9) = 218,916` due to entity/compound diversity, whereas news-heavy `v1_indiccorp2` has the tightest vocabulary (`91,717` types for 90% coverage).

## 2. Vocabulary Coverage vs English

From `outputs/stats/coverage_v1.json` and `plots/coverage_compare_v1.png`:

| Coverage Threshold | `v0` Types | `v1` Types | Top-$N$ Slice | `v1` Coverage |
| --- | ---: | ---: | --- | ---: |
| 10% | 38 | **38** | Top 100 | 15.32% |
| 25% | 312 | **312** | Top 1,000 | 37.50% |
| 50% | 2,731 | **2,737** | Top 10,000 | 66.72% |
| 75% | 20,299 | **20,374** | Top 50,000 | 83.39% |
| **90%** | 138,753 | **139,241** | Top 100,000 | 88.18% |
| 95% | 512,016 | **517,191** | — | — |
| 99% | 3,586,814 | **3,649,147** | — | — |

In published English benchmarks on the written Brown Corpus (Francis & Kučera / Nation vocabulary coverage breakdowns), the top **1,000** word types/lemmas cover **72.0%** of tokens and the top **6,000** reach **89.9%** (~90%). In our Kannada `v1` corpus, 1,000 types cover only **37.50%**, and **90% coverage requires 139,241 surface types — roughly 23$\times$ higher than English**, while reaching 99% explodes to **3.65M types**. Agglutinative case suffixes, postpositional clitics, and sandhi compounds spread every lemma across dozens of surface types, ruling out closed word-level vocabularies.

![Cumulative vocabulary coverage across sources](file:///C:/Users/AMOGH/College/SEM5/NLP/Akshara/plots/coverage_compare_v1.png)

## 3. Zipf's Law and Heaps' Law

Fitting $\log_{10} f(r)$ over ranks $10 \le r \le 10{,}000$ (`plots/zipf.png`, `outputs/stats/zipf_heaps_v0.json`, `zipf_heaps_v1.json`) and Heaps' growth $V = K \cdot N^\beta$ across 1M-token checkpoints (`plots/heaps.png`):

| Corpus | Zipf Slope $s$ | Intercept | $R^2$ | Heaps $K$ | Heaps $\beta$ | Final $(N, V)$ |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `corpus_v0` | $-0.9082$ | 7.0050 | 0.9924 | 18.4605 | 0.6629 | 172.89M / 5,315,670 |
| **`corpus_v1`** | **$-0.9085$** | **6.9835** | **0.9922** | **27.1448** | **0.6439** | **164.31M / 5,292,215** |

Two empirical takeaways stand out:
1. **Slow Heaps saturation ($\beta = 0.6439$):** Kannada vocabulary keeps growing steeply past 160M tokens, above typical English news/web $\beta \approx 0.45\text{–}0.55$, because new compound nouns and rare inflections keep appearing.
2. **Corpus-concatenation inflection at $N \approx 85.4\text{M}$:** In `plots/heaps.png`, the growth curve noticeably flattens near the end of `wiki` + `indiccorp2` ($15.98\text{M} + 69.47\text{M} = 85.45\text{M}$ tokens), then **kinks sharply upward** between $85\text{M}$ and $125\text{M}$ tokens precisely where `corpus_v1.txt` transitions into `sangraha_v` (book/OCR + visarga noise), before flattening again across `sangraha_u` ($125.2\text{M}\text{–}164.3\text{M}$).

| Zipf's Law (`v1`) | Heaps' Law (`v1`) |
| --- | --- |
| ![Zipf's Law](file:///C:/Users/AMOGH/College/SEM5/NLP/Akshara/plots/zipf.png) | ![Heaps' Law](file:///C:/Users/AMOGH/College/SEM5/NLP/Akshara/plots/heaps.png) |

## 4. Held-Out OOV Rates (`train.txt` vs `heldout.txt`)

Measuring OOV token rates on all `16,158,205` Kannada tokens in `heldout.txt` against vocabularies built from `train.txt` (`4,946,140` distinct training types; `outputs/stats/heldout_oov_v1.json`, `plots/heldout_oov.png`):

| Vocab Cutoff ($V$) | 1,000 | 5,000 | 10,000 | 25,000 | 50,000 | 100,000 | 250,000 | 500,000 | **Full (4.95M)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-out OOV (%)** | 62.53% | 42.19% | 33.33% | 22.91% | **16.67%** | **11.89%** | 7.52% | 5.34% | **2.20%** |

Even with a 500k word vocabulary — already impractically large for an embedding softmax — **5.34%** of held-out tokens remain unknown, and even retaining every training word (`4.95M` types) still leaves **2.20%** unseen tokens. This directly motivates Stage 3 subword tokenization (SentencePiece BPE/Unigram) and subword-aware embeddings (FastText).

## 5. Akshara Inventory (`corpus_v1.txt`)

Segmenting `corpus_v1.txt` into orthographic syllables (`akshara_tokenize` in `src/common/kannada.py`, `outputs/stats/aksharas_v1.json`):
- Total Kannada aksharas: **594,506,679** across **37,765** distinct clusters (3.62 aksharas/word token on `sentences_v1`).
- **Extreme compactness:** Just **273** aksharas cover **90%** of all occurrences (**510$\times$ smaller than the 139,241 words needed for 90% coverage**), **440** cover **95%**, **1,065** cover **99%**, and **3,413** cover **99.9%**. Top 500 = `95.94%`, Top 1,000 = `98.88%`, Top 5,000 = `99.95%`.
- Top aksharas reflect core stem consonants and common suffixes: `ದ` (20.92M), `ರ` (16.43M), `ವ` (14.78M), `ಗ` (14.42M), `ನ` (11.71M), `ಯ` (11.03M), `ರು` (10.12M), `ಕ` (10.01M), `ಅ` (9.70M), `ಸ` (9.39M), and locative `ಲ್ಲಿ` (#13, 7.81M).

## 6. Sentence and Word Length Distributions + Outliers

From `outputs/stats/lengths_v1.json` across all **14,255,118** sentences and **161,627,747** Kannada word tokens in `sentences_v1.txt`:

| Unit | Count | Mean | Median | Mode | Std | p5 | p95 | p99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sentence (words) | 14,255,118 | **11.34** | **10.0** | 7 | 7.64 | 3 | 25 | 37 | 2,355 |
| Word tokens (aksharas) | 161,627,747 | **3.62** | **3.0** | 3 | 1.56 | 2 | 6 | 8 | 88 |
| Word types (aksharas) | 5,292,215 | **5.63** | **5.0** | 5 | 2.02 | 3 | 9 | 11 | 88 |
| Word tokens (code points) | 161,627,747 | **7.07** | **6.0** | 4 | 3.38 | 3 | 13 | 17 | 328 |
| Word types (code points) | 5,292,215 | **11.55** | **11.0** | 10 | 4.18 | 6 | 19 | 23 | 328 |

Key patterns verified across the five plots (`plots/sent_len_hist.png`, `sent_len_v0_v1.png`, `sent_len_by_source.png`, `word_len_hist.png`, `word_len_vs_rank.png`):
- **Code points $\approx 2\times$ aksharas:** On average a Kannada akshara uses `1.95` Unicode code points (`7.07 / 3.62`), while long rare types (`5.63` aksharas / `11.55` code points) reflect compounding and stacked suffixes.
- **Zipf's law of abbreviation (`plots/word_len_vs_rank.png`):** Mean length rises monotonically with frequency rank from 1–2 aksharas (`ಈ` = 1, `ಮತ್ತು` = 2) to `4.5` aksharas by rank ~40k.
- **Segmentation tightening (`plots/sent_len_v0_v1.png`):** `corpus_v0` paragraphs carry a heavy tail past 100 words, whereas `sentences_v1` concentrates 95% of sentences within $\le 25$ words (`p99 = 37`). *(Note: `plots/sent_len_by_source.png` summarizes up to 200k cleaned **paragraphs** per source from `data/clean/*.txt`, showing encyclopedic `wiki` with the longest paragraphs and `indiccorp2` news snippets with the shortest.)*
- **Outliers (`outputs/length_outliers_v1.txt`):** The longest sentence (`2,355` words) is Sanskrit sloka text in Kannada script punctuated solely with single/double ASCII pipes (`|`, `||`) rather than periods or Devanagari dandas; #2 (`1,071` words) is an unpunctuated conversational radio transcript. The longest "words" (`59–88` aksharas / `105–173` code points) are **missing-space PDF-OCR concatenations** where an entire paragraph lost inter-word spaces (an upstream artifact flagged for Limitations rather than heuristically split).

| `v0` Paragraphs vs `v1` Sentences | Zipf's Law of Abbreviation |
| --- | --- |
| ![v0 vs v1 lengths](file:///C:/Users/AMOGH/College/SEM5/NLP/Akshara/plots/sent_len_v0_v1.png) | ![Word length vs rank](file:///C:/Users/AMOGH/College/SEM5/NLP/Akshara/plots/word_len_vs_rank.png) |
