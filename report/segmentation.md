# Stage 2: Sentence Segmentation and Train/Held-out Split

This chapter covers PRD Stage 2 step 5 (sentence segmentation, abbreviation mining, gold evaluation) and step 6 (sentence deduplication and deterministic train/held-out split) executed on the clean `corpus_v1.txt` baseline.

## 1. Splitter Design and Abbreviation Mining

Kannada prose uses ASCII `.` for sentence boundaries alongside abbreviations (`ಡಾ.`, `ಶೇ.`, `ರು.`, `ಕ್ರಿ.ಶ.`), transliterated person initials (`ಎಸ್.`, `ಎಚ್.`, `ಕೆ.`), decimals (`2.0`), numbered lists (`1.`, `೧.`), and ellipses (`...`). A naive regex split breaks abbreviations and initials; `src/segment/segment.py` therefore guards `.` boundaries using five rules:

1. Ellipses (`..`, `...`) never split.
2. Digit-flanked decimals (`2.0`, `೧.೫`) never split.
3. Line-start list numbers (`1.`, `೧.`) never split.
4. Abbreviation matching against `resources/kn_abbreviations.txt` (including multi-dot tokens before their final dot, hyphen-prefixed tokens like `-ಟಿ.ಪಿ.`, and digit-glued units like `35ರೂ.`).
5. Initial detection (`_is_initial_token`): single-akshara initials (`ಎ.`, `ಡಿ.`), two-akshara halant/virama Latin initials (`ಎಸ್.`, `ಎಚ್.`, `ಆರ್.`), multi-dot initials (`ಎಚ್.ಡಿ.`), and two-akshara context initials adjacent to another initial (`ಎ. ಆರ್.`). Consecutive `[?!।॥]` runs are grouped so sequences like `!!??` emit one sentence rather than empty fragments.

Running `python -m src.segment.mine_abbrev --in data/final/corpus_v1.txt --out outputs/abbrev_candidates.tsv --top 300` surfaced high-frequency inside-paragraph dot-tokens missing from the initial 11-entry seed list:

| Candidate | Inside-para freq | Para-end freq | Para-end share | Action |
| --- | ---: | ---: | ---: | --- |
| `ಇದೆ.` | 95,146 | 25,523 | 0.2115 | Kept as sentence-final finite verb |
| `ರೂ.` | 90,229 | 2,007 | 0.0218 | Already in list; added variant `ರು.` |
| `ಡಾ.` | 62,793 | 49 | 0.0008 | Already in list |
| `ಕೆ.` / `ಎಸ್.` / `ಬಿ.` / `ಎಂ.` | 21,732–34,351 | 70–126 | 0.0029–0.0041 | Handled via 1–2 akshara initial rules |
| `ಶೇ.` | 24,240 | 17 | 0.0007 | Added to `kn_abbreviations.txt` |
| `ಕಿ.ಮೀ.` | 10,081 | 258 | 0.0250 | Already in list |
| `ಪ್ರೊ.` | 8,371 | 18 | 0.0021 | Already in list |

In total, `resources/kn_abbreviations.txt` was expanded from 11 seeded entries to **43 verified abbreviations** covering currency (`ರೂ.`, `ರು.`), percentage (`ಶೇ.`), units (`ಕಿ.ಮೀ.`, `ಚ.ಕಿ.ಮೀ.`, `ಸೆಂ.ಮೀ.`, `ಮಿ.ಮೀ.`, `ಕೆ.ಜಿ.`, `ಕೆ.ವಿ.`), administrative/panchayat bodies (`ಗ್ರಾ.ಪಂ.`, `ಜಿ.ಪಂ.`, `ತಾ.ಪಂ.`), months (`ಜ.`, `ಫೆ.`, `ಮಾ.`, `ಜೂ.`, `ಜು.`, `ಸೆ.`, `ನ.`, `ಮೇ.`), titles/degrees (`ದಿ.`, `ನ್ಯಾ.`, `ಎಂ.ಎ.`, `ಬಿ.ಎ.`, `ಎಂ.ಪಿ.`), and era markers (`ಕ್ರಿ.`, `ಕ್ರಿ.ಶ.`, `ಕ್ರಿ.ಪೂ.`).

## 2. Gold Evaluation and Error Analysis

`src/segment/sample_gold.py` sampled 300 non-empty paragraphs stratified across all four cleaned sources (75 each from `wiki`, `indiccorp2`, `sangraha_v`, `sangraha_u`, seed 42) into `gold/to_annotate.txt`. Reviewing and correcting all 300 paragraphs produced `gold/segmentation_gold.txt` (796 gold sentences, 496 internal paragraph sentence boundaries). Independent second human annotation (`--ann1`/`--ann2` for Cohen's $\kappa$) remains pending and is not fabricated.

Evaluating `src/segment/eval_segment.py --gold gold/segmentation_gold.txt --errors outputs/segment_errors.tsv` (`outputs/stats/segmentation_eval.json`) compares our rule-based splitter against the IndicNLP `--baseline` (`indicnlp.tokenize.sentence_tokenize`):

| Splitter | TP | FP | FN | Precision | Recall | F1 | Total Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Rule-based (`ours`)** | **490** | **8** | **6** | **0.9839** | **0.9879** | **0.9859** | **14** |
| IndicNLP (`baseline`) | 483 | 39 | 13 | 0.9253 | 0.9738 | 0.9489 | 52 |

Our splitter clears the PRD B $\rightarrow$ C gate ($F_1 \ge 0.95$) by $+3.59$ percentage points and cuts total boundary errors by **73.1%** ($52 \rightarrow 14$). Inspection of all 14 residual errors in `outputs/segment_errors.tsv` breaks down cleanly:

| Error Type | Count | Examples from `outputs/segment_errors.tsv` | Cause |
| --- | ---: | --- | --- |
| `abbreviation` (FP/FN) | 7 | `2000BC.`, `6ನೆಯBC.`, `750AD.`, `..ವಿರಾಟ್`, `ಎಸ್ಎಸ್ಎಲ್ಸಿ.ಆದರೆ` | Missing space after sentence period, double-dot `..` typos treated as ellipsis, and `BC.`/`AD.` Latin suffixes |
| `number` (FP) | 2 | `2.0ಲೀಟರ್`, `10.15ರ` | No trailing space after decimal before Kannada unit/suffix; handled only on `.` followed by non-digit |
| `initial` (FP/FN) | 2 | `ಕೆ.ಆರ್.ಪೇಟೆ.ವಿಜಯೇಂದ್ರ`, `ಕೆಪ್ಲರ್.ಜಿ.ಎಲ್` | Town abbreviation ending in initial chain vs dot-separated surname tokens |
| `quote` (FP) | 1 | `.'ಎಂಬುದಾಗಿ` | Kannada closing quote followed immediately by reporting verb rather than ending the sentence |

## 3. Full-Corpus Segmentation and 90/10 Deterministic Split

Running `src.segment.segment --in data/final/corpus_v1.txt --out data/final/sentences_v1.txt --dedup` (`outputs/logs/segment.json`) and `src.segment.split` (`outputs/logs/split.json`) produced the clean sentence corpus and deterministic MD5-bucket split (`md5(sent) % 10 == 0` $\rightarrow$ held-out):

| Artifact | Count | Size (bytes) | Notes |
| --- | ---: | ---: | --- |
| Input `corpus_v1.txt` | 5,267,382 paragraphs | 3,706,211,312 | Stage 1 cleaned & deduped corpus |
| Total segmented sentences | 14,716,070 | — | Mean 2.79 sentences/paragraph |
| Sentence duplicates removed | 460,952 (3.13%) | — | Exact sentence-level dedup (64-bit MD5 prefix) |
| **`sentences_v1.txt`** | **14,255,118 sentences** | **3,643,111,940** | UTF-8, LF, 0 BOM, 0 non-NFC |
| **`train.txt`** | **12,829,824 sentences** | **3,278,843,168** | **90.00%** (Stage 3 training corpus) |
| **`heldout.txt`** | **1,425,294 sentences** | **364,268,772** | **10.00%** (frozen Stage 2/3 evaluation set) |

Format verification (`outputs/format_check_stage2.txt`) confirmed **0 BOM**, **0 CRLF lines**, **0 invalid UTF-8 lines**, and **0 non-NFC lines** across `sentences_v1.txt`, `train.txt`, and `heldout.txt`.
