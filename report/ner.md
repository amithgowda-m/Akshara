# Stage 4: Kannada Named Entity Recognition (Step 14)

This chapter documents the Stage 4 Kannada NER pipeline: Naamapadam Parquet ingestion (`src/apps/ner/data.py`), suffix-stripped gazetteer baseline (`src/apps/ner/gazetteer.py`), akshara-aware CRF with suffix ablation (`src/apps/ner/crf.py`), FastText + akshara-CNN BiLSTM-CRF (`src/apps/ner/bilstm_crf.py`), `IndicBERTv2` token classification (`src/apps/ner/finetune_bert.py`), unified `seqeval` evaluation (`src/apps/ner/eval_ner.py`), inference API (`src/apps/ner/predict.py`), and silver-set sampling (`src/apps/ner/sample_gold.py`).

## 1. Datasets & Silver Set

We converted the Parquet-backed Kannada split of **AI4Bharat Naamapadam** (`ai4bharat/naamapadam`, `kn`) to NFC-normalized BIO CoNLL format (`PER`, `LOC`, `ORG`, `O`):

| Split | Sentences | Tokens | `PER` Spans | `LOC` Spans | `ORG` Spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` (full) | 471,763 | 4,628,359 | 310,980 | 177,144 | 168,136 |
| `dev` | 2,381 | 23,160 | 1,571 | 920 | 891 |
| `test` | 1,003 | 9,137 | 615 | 398 | 293 |

- **Training slices:** `25,000` training sentences for `crf`, `crf_no_suffix`, and `bilstm_crf`; `4,000` training sentences for `indicbert_v2_ner` (`max_len=128`, `fp16`, `batch_size=16`, `epochs=3`, `seed=42`).
- **Silver Set (`eval_sets/ner_gold_500.conll`):** `500` sentences (`4,592` tokens) sampled deterministically (`seed=42`) from `data/final/ner/naamapadam/test.conll` and auto-prelabelled using `crf` (`# AUTO-PRELABELLED, NOT HUMAN-REVIEWED`). This is an unreviewed **silver set** created alongside `eval_sets/NER_GUIDELINES.md`; no human inter-annotator $\kappa$ is reported yet.

## 2. Evaluation Results (`outputs/stats/ner_summary.json`)

All five models were scored uniformly with `seqeval` (strict entity-span precision, recall, and F1) on the `1,003`-sentence Naamapadam Kannada test set:

| Model | Overall Precision | Overall Recall | Overall F1 | `PER` F1 | `LOC` F1 | `ORG` F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gazetteer` (with suffix strip) | 0.7613 | 0.1417 | 0.2389 | 0.0515 | 0.3490 | 0.4169 |
| `crf_no_suffix` (ablation) | 0.7790 | 0.5613 | 0.6524 | 0.7033 | 0.6078 | 0.6034 |
| `crf` (1–4 akshara affixes + gazetteer) | 0.7641 | 0.6348 | 0.6934 | 0.7465 | 0.6599 | 0.6281 |
| `bilstm_crf` (`ft_sg_300` + akshara CNN + BiLSTM + CRF) | 0.7730 | 0.7144 | 0.7425 | 0.8104 | 0.6992 | **0.6587** |
| **`indicbert_v2_ner` (4k sents, `fp16`)** | **0.7735** | **0.8315** | **0.8015** | **0.8908** | **0.7818** | 0.6556 |

## 3. Error Analysis & Kannada Findings (`outputs/ner_errors.tsv`)

Error counts on `1,003` test sentences shift sharply from `crf` (`574` `missed_entity`, `183` `false_positive`, `81` `type_confusion`, `62` `boundary_mismatch`) to `indicbert_v2_ner` (**`205` `missed_entity`**, **`219` `false_positive`**, **`61` `type_confusion`**, **`28` `boundary_mismatch`**):

Key observations (`observations.md` O40–O43, O46, O49):
1. **Gazetteer precision vs recall:** Stripping glued Kannada case suffixes (`ಬೆಂಗಳೂರಿನಲ್ಲಿ` → `ಬೆಂಗಳೂರು`) lets the gazetteer reach **0.9186 precision on `ORG`** and **0.7946 on `LOC`**, but closed lists recover only **14.17%** of test entities (`0.0515` `PER` F1).
2. **Value of akshara morphology (`--no-suffix` ablation):** Removing 1–4 akshara prefix/suffix features from CRF drops overall F1 by **−4.10 pp** (`0.6934` → `0.6524`) and recall by **−7.35 pp**, hurting inflected locations most (`LOC` F1 `0.6599` → `0.6078`, `−5.21` pp).
3. **BiLSTM-CRF gains:** Adding `local-small` `ft_sg_300` subword vectors + akshara-CNN + BiLSTM + CRF on GPU lifts overall F1 by **+4.91 pp** over CRF (`0.6934` → `0.7425`), with `PER` F1 rising **+6.39 pp** (`0.7465` → `0.8104`).
4. **Contextual transformer (`IndicBERTv2`):** Fine-tuning `ai4bharat/IndicBERTv2-MLM-only` on only `4,000` sentences lifts entity recall to **0.8315** (`0.8015` F1, `0.8908` `PER` F1), cutting missed entities by **64.3%** (`574 → 205`) and boundary mismatches by **54.8%** (`62 → 28`), while `ORG` precision (`0.5881`) remains bounded by Naamapadam projected-label noise (`O43`).
