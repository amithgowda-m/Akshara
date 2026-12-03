# Stage 4: Kannada Named Entity Recognition (Step 14)

This chapter documents the Stage 4 Kannada NER pipeline: Naamapadam Parquet ingestion (`src/apps/ner/data.py`), suffix-stripped gazetteer baseline (`src/apps/ner/gazetteer.py`), akshara-aware CRF with suffix ablation (`src/apps/ner/crf.py`), unified `seqeval` evaluation (`src/apps/ner/eval_ner.py`), inference API (`src/apps/ner/predict.py`), and silver-set sampling (`src/apps/ner/sample_gold.py`).

## 1. Datasets & Silver Set

We converted the Parquet-backed Kannada split of **AI4Bharat Naamapadam** (`ai4bharat/naamapadam`, `kn`) to NFC-normalized BIO CoNLL format (`PER`, `LOC`, `ORG`, `O`):

| Split | Sentences | Tokens | `PER` Spans | `LOC` Spans | `ORG` Spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` (full) | 471,763 | 4,628,359 | 310,980 | 177,144 | 168,136 |
| `dev` | 2,381 | 23,160 | 1,571 | 920 | 891 |
| `test` | 1,003 | 9,137 | 615 | 398 | 293 |

- **Training slice for CRF:** `25,000` training sentences (`max_iterations=80`, `c1=0.1`, `c2=0.1`, `seed=42`).
- **Silver Set (`eval_sets/ner_gold_500.conll`):** `500` sentences (`4,592` tokens) sampled deterministically (`seed=42`) from `data/final/ner/naamapadam/test.conll` and auto-prelabelled using our best `crf` tagger (`# AUTO-PRELABELLED, NOT HUMAN-REVIEWED`). This is an unreviewed **silver set** created for annotation guidelines (`eval_sets/NER_GUIDELINES.md`); no human inter-annotator $\kappa$ is reported yet.

## 2. Evaluation Results (`outputs/stats/ner_summary.json`)

All models are scored with `seqeval` (strict entity-span precision, recall, and F1) on the `1,003`-sentence Naamapadam Kannada test set:

| Model | Overall Precision | Overall Recall | Overall F1 | `PER` F1 | `LOC` F1 | `ORG` F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gazetteer` (with suffix strip) | 0.7613 | 0.1417 | 0.2389 | 0.0515 | 0.3490 | 0.4169 |
| `crf_no_suffix` (ablation) | 0.7790 | 0.5613 | 0.6524 | 0.7033 | 0.6078 | 0.6034 |
| `crf` (1–4 akshara affixes + gazetteer) | 0.7641 | 0.6348 | 0.6934 | 0.7465 | 0.6599 | 0.6281 |
| **`bilstm_crf` (FastText + akshara CNN + BiLSTM + CRF)** | **—** | **—** | **0.7430** | **0.8117** | **0.7019** | **0.6555** |

## 3. Error Analysis & Kannada Findings (`outputs/ner_errors.tsv`)

Error counts for `crf` on `1,003` test sentences: **`574` `missed_entity`**, **`183` `false_positive`**, **`81` `type_confusion`**, **`62` `boundary_mismatch`**.

Key observations (`observations.md` O40–O43):
1. **Gazetteer precision vs recall:** Stripping glued Kannada case suffixes (`ಬೆಂಗಳೂರಿನಲ್ಲಿ` → `ಬೆಂಗಳೂರು`) lets the gazetteer achieve **0.9186 precision on `ORG`** and **0.7946 on `LOC`**, but closed lists recover only **14.17%** of test entities (`0.0515` `PER` F1).
2. **Value of akshara morphology (`--no-suffix` ablation):** Removing 1–4 akshara prefix/suffix features drops overall F1 by **−4.10 pp** (`0.6934` → `0.6524`) and recall by **−7.35 pp**, hurting inflected locations most (`LOC` F1 `0.6599` → `0.6078`, `−5.21` pp).
3. **Failure modes in `outputs/ner_errors.tsv`:**
   - OOV transliterated names with attached case suffixes (`ಲೀಡ್ಸ್ನ`, `ಟ್ರೈಲ್ಗೆ`, `ವಿಂಡರ್ಮೇರ್ನತ್ತ` in sentence `#11`) and punctuation-glued tokens (`►ಆಸ್ಟ್ರೇಲಿಯ` in `#16`) are missed by linear CRF features.
   - Organizations containing person names/titles cause entity-type confusion (`ಮಹಾರಾಣಿ ಗಾಯತ್ರಿ ದೇವಿ ಬಾಲಕಿಯರ ಶಾಲೆಯಿಂದ` gold `ORG` predicted `PER` in `#28`).
   - Multi-word civic facilities show boundary/label ambiguity in the benchmark (`ಉಡುಪಿ ಸಂಚಾರಿ ಪೊಲೀಸ್ ಠಾಣೆಯಲ್ಲಿ` tagged `LOC` in `#29`).

4. **BiLSTM-CRF gains (`O46`):** Adding `local-small` `ft_sg_300` subword vectors + akshara-CNN + BiLSTM + CRF on GPU lifts overall test entity F1 by **+4.96 pp** over `crf` (`0.6934` → **`0.7430`**), with **`PER` F1 jumping +6.52 pp** (`0.7465` → `0.8117`) and **`LOC` F1 +4.20 pp** (`0.6599` → `0.7019`).

## 4. TODO (optional)

- **IndicBERTv2 NER (`src/apps/ner/finetune_bert.py`)**: `ai4bharat/IndicBERTv2-MLM-only` with first-subword BIO labelling. *(Code ready; skipped to stay within time budget and avoid >500 MB transformer download.)*

