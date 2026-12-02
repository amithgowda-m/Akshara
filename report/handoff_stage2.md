# Stage 2 → Stage 3 handoff (B → C)

Date: 2026-12-02. Stage 2 (sentences and analysis, PRD steps 5–8) code and tests are complete.
Once `data/` is present on disk and the Stage 2 commands in `README.md` are executed against `corpus_v1.txt`,
the outputs below are handed off to Member C for Stage 3 (tokenizers, embeddings, language models).

## Gate (PRD section 11, B → C)

| Check | Required | Status | Evidence |
| --- | --- | --- | --- |
| `sentences_v1.txt`, `train.txt`, `heldout.txt` | heldout ≈ 10%, MD5 % 10 == 0 | **Code & tests ready**; run on `corpus_v1.txt` | `src/segment/segment.py`, `src/segment/split.py` |
| Segmentation F1 on 300-paragraph gold set | ≥ 0.95, baseline compared | **Code & tests ready**; annotate `gold/to_annotate.txt` | `src/segment/sample_gold.py`, `src/segment/eval_segment.py` |
| Type-token, coverage, Zipf, Heaps, OOV, aksharas, lengths | v0, v1, and per-source outputs | **Code & tests ready**; run on `corpus_v0`/`v1` | `src/analysis/*.py`, `scripts/unix_freq.sh` |
| Chapters written | `report/segmentation.md`, `report/analysis.md` | Pending full-corpus run | Populate from `outputs/stats/*.json` |
| Tests | pass | **65 passed** (including 14 new Stage 2 tests) | `.venv/bin/python -m pytest -q tests` |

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
- [ ] `data/final/train.txt` and `data/final/heldout.txt` exist, with `heldout.txt` ≈ 10% of `sentences_v1.txt`
- [ ] `outputs/stats/segmentation_eval.json` shows F1 ≥ 0.95 on `gold/segmentation_gold.txt`
- [ ] `outputs/freq_v1.tsv`, `outputs/coverage_v1.tsv`, `outputs/stats/zipf_heaps_v1.json`, `outputs/stats/heldout_oov_v1.json`, `outputs/stats/aksharas_v1.json`, and `outputs/stats/lengths_v1.json` exist
- [ ] `report/segmentation.md` and `report/analysis.md` match the numbers in `outputs/stats/`
