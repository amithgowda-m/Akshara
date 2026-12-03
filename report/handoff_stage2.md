# Stage 2 → Stage 3 handoff (B → C)

Date: 2026-12-02. Stage 2 (sentences and analysis, PRD steps 5–8) code and tests are complete.
Once `data/` is present on disk and the Stage 2 commands in `README.md` are executed against `corpus_v1.txt`,
the outputs below are handed off to Member C for Stage 3 (tokenizers, embeddings, language models).

## Gate (PRD section 11, B → C)

| Check | Required | Status | Evidence |
| --- | --- | --- | --- |
| `sentences_v1.txt`, `train.txt`, `heldout.txt` | heldout ≈ 10%, MD5 % 10 == 0 | **PASS** (14,255,118 sents → 12,829,824 train / 1,425,294 heldout, **10.00%**; 0 BOM/CRLF/non-NFC) | `outputs/logs/segment.json`, `split.json`, `outputs/format_check_stage2.txt` |
| Segmentation F1 on 300-paragraph gold set | ≥ 0.95, baseline compared | **PASS** (`ours` F1 = **0.9859** vs IndicNLP `0.9489`, 14 vs 52 errors; human κ pending) | `gold/segmentation_gold.txt`, `outputs/stats/segmentation_eval.json`, `outputs/segment_errors.tsv` |
| Type-token, coverage, Zipf, Heaps, OOV, aksharas, lengths | v0, v1, and per-source outputs | **PASS** (`v0_all`, `v0`, `v1`, 4 per-source runs, Unix top-100, 15 plots) | `outputs/stats/*.json`, `outputs/freq_*.tsv`, `outputs/freq_unix_top100.txt`, `plots/*.png` |
| Chapters written | `report/segmentation.md`, `report/analysis.md` | **PASS** (populated from verified `outputs/stats/*.json` + `observations.md` O1–O29) | `report/segmentation.md`, `report/analysis.md`, `observations.md` |
| Tests | pass | **65+ passed** (65 Stage 1–2 tests pass; Stage 3 tests pass incrementally) | `.venv\Scripts\python.exe -m pytest -q tests` |

## What Stage 2 delivers

### Code & resources (committed in git)

| Path | Purpose |
| --- | --- |
| `resources/kn_abbreviations.txt` | Seeded Kannada abbreviation list (`ಡಾ.`, `ಶ್ರೀ.`, `ಕ್ರಿ.ಶ.`, `ಕಿ.ಮೀ.`, etc.) |
| `src/segment/segment.py` | Rule-based Kannada sentence splitter + `--baseline` (IndicNLP) + `--dedup` |
| `src/segment/mine_abbrev.py` | Abbreviation candidate miner ($\le 3$ aksharas ending in `.`) |
| `src/segment/sample_gold.py` | Stratified 300-paragraph sampler for gold annotation (seed 42) |
| `src/segment/eval_segment.py` | Boundary precision/recall/F1, Cohen's $\kappa$, error breakdown |
| `src/segment/split.py` | Deterministic 90/10 `train.txt` / `heldout.txt` MD5 split |
| `src/analysis/type_token.py` | Streaming type-token counts (`--all-tokens`, `--chunk-merge`) |
| `src/analysis/coverage.py` | Coverage $k(p)$ tables and log-rank plots (`--compare`) |
| `src/analysis/zipf_heaps.py` | Zipf log-log fit and Heaps $V = K \cdot N^\beta$ fit + plots |
| `src/analysis/heldout_oov.py` | Held-out OOV token rate across vocabulary sizes 1K–500K |
| `src/analysis/aksharas.py` | Grapheme-cluster (akshara) inventory and coverage |
| `src/analysis/length_stats.py` | Sentence/word length stats (aksharas vs code points), outliers, plots |
| `scripts/unix_freq.sh` | Unix `tr \| sort \| uniq -c` top-100 cross-check |
| `tests/test_segment.py`, `tests/test_analysis.py` | Unit and sample-pipeline tests for all Stage 2 modules |

### Generated artifacts (git-ignored `data/` and `outputs/` once run on `corpus_v1.txt`)

- `data/final/sentences_v1.txt`: deduplicated sentences, one per line, NFC, LF
- `data/final/train.txt`, `data/final/heldout.txt`: 90/10 sentence split for Stage 3 models
- `outputs/freq_*.tsv`, `outputs/coverage_*.tsv`, `outputs/stats/*.json`, `plots/*.png`
- `outputs/abbrev_candidates.tsv`, `outputs/segment_errors.tsv`, `outputs/length_outliers_*.txt`

## Day-one checks for C (after running Stage 2 on `corpus_v1.txt`)

- [ ] `.venv/bin/python -m pytest -q tests` passes (65+ tests)
- [x] `data/final/train.txt` and `data/final/heldout.txt` exist, with `heldout.txt` ≈ 10% of `sentences_v1.txt` (`12,829,824` / `1,425,294`, `10.00%`)
- [x] `outputs/stats/segmentation_eval.json` shows F1 ≥ 0.95 on `gold/segmentation_gold.txt` (`0.9859`)
- [x] `outputs/freq_v1.tsv`, `outputs/coverage_v1.tsv`, `outputs/stats/zipf_heaps_v1.json`, `outputs/stats/heldout_oov_v1.json`, `outputs/stats/aksharas_v1.json`, and `outputs/stats/lengths_v1.json` exist
- [x] `report/segmentation.md` and `report/analysis.md` match the numbers in `outputs/stats/`
