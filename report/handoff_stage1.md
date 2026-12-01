# Stage 1 → Stage 2 handoff (A → B)

Date: 2026-12-01. Stage 1 (corpus, steps 1–4) is complete and **corpus_v1 is frozen**:
no upstream change after this gate (PRD section 2, rule 1). Problems found later go into
`observations.md` and the report's Limitations.

## Gate (PRD section 11, A → B)

| Check | Required | Result | Evidence |
| --- | --- | --- | --- |
| Every raw file in `manifest.csv` with URL, licence, sha256 | yes | 4 files (wiki, IndicCorp v2 slice, Sangraha v and u shard 0) | `manifest.csv` |
| `file` says UTF-8 text, LF endings, for v0 and v1 | yes | UTF-8 text; 0 CRLF lines; 0 invalid UTF-8 lines; v1 0 non-NFC lines | `outputs/format_check.txt` |
| Kannada word tokens in v1 | ≥ 50M | **164,074,256** | `outputs/stats/profile_v1.json` |
| Kannada share of word tokens in v1 | ≥ 98% | **99.167%** (stretch 99.5%) | `outputs/stats/profile_v1.json` |
| Exact-duplicate paragraphs in v1 | < 1% | **0** (201,614 removed); near duplicates 0.007% of a 200k sample | `outputs/stats/dedup.json` |
| Chapters written | 2 and 3 | `report/data_collection.md`, `report/cleaning.md` | |
| Observations logged | yes | O1–O24 (18 with stage-1 evidence: O1, O3, O9–O24; the rest are seeds for later steps) | `observations.md` |
| Tests | pass | 51 passed | `python -m pytest -q tests` |

## What B receives

| Path | Content |
| --- | --- |
| `data/final/corpus_v1.txt` | 2,996,512 documents, 5,261,335 paragraphs, 201,259,138 tokens; one paragraph per line, blank line between documents |
| `data/final/corpus_v1.sources.tsv`, `.offsets.tsv` | size per source; line range of each source inside v1 |
| `data/clean/<source>.txt` | the same text split by source: wiki 353,713 paragraphs, indiccorp2 2,635,517, sangraha_v 1,228,448, sangraha_u 1,043,657 |
| `data/final/corpus_v0.txt` (+ sidecars) | the raw corpus for the v0 vs v1 analyses (217,822,241 tokens) |
| `outputs/stats/profile_v0.json`, `profile_v1.json` | token classes, Kannada types, top 100 types for both versions |

These files are git-ignored (about 7.6 GB together). Rebuild them from `data/raw/` with the
README commands, or copy the `data/` folder from member A's machine.

## Notes for stage 2

- **IndicCorp has no document boundaries** (O10): each of its paragraphs is its own document.
  Sampling the gold set "by document" would over-represent it; stratify by source (step 5 does).
- **Visarga used as a colon in Sangraha** (O19): datelines like ಬೆಂಗಳೂರುಃ ಮಂಗಳವಾರ ... A
  sentence splitter should not treat ಃ as a boundary; vocabulary counts will contain
  ಬೆಂಗಳೂರುಃ-type tokens.
- **Case-suffix fragments** (O24): the shared tokenizer splits 2020ರಲ್ಲಿ into 2020 + ರಲ್ಲಿ, so
  ರಲ್ಲಿ, ರಂದು, ನೇ rank high among Kannada types. Report them separately in step 7.
- **Long paragraphs**: 23,279 v1 paragraphs have over 200 words (wiki 2,596, indiccorp2 3,637,
  sangraha_v 5,860, sangraha_u 11,186), listed in `outputs/long_lines_<source>.txt` on A's
  machine. Sangraha paragraphs are often whole articles on one line, so segmentation matters
  most there.
- **Analyse v0 raw**: use `do_normalize=False` in the tokenizer when the point is to show raw
  noise (O3); v1 is already NFC with no zero-width characters, so either setting gives the same
  result on it.

## Not collected (optional, owner's choice)

News HTML (needs site selection and a terms check), PDFs (none collected yet, so O4 is untested
on real files) and more Sangraha shards. The corpus is 3.3x the size target without them.
