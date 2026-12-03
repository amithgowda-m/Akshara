# Stage 4: Kannada Text Classification (Step 13)

This chapter documents the Stage 4 text classification data pipeline (`src/apps/classify/data.py`), TF-IDF baseline models (`src/apps/classify/baselines.py`), neural classifiers (`src/apps/classify/cnn.py`, `src/apps/classify/bilstm.py`), `IndicBERTv2` fine-tuning (`src/apps/classify/finetune_bert.py`), error/learning-curve analysis (`src/apps/classify/analyze.py`), and inference wrapper (`src/apps/classify/predict.py`) across two Kannada benchmarks: **IndicNLP News** and **IndicSentiment**.

> **Dataset difficulty note:** `mteb/IndicNLPNewsClassification` (`kn`) contains **only 3 easy, lexically well-separated classes** (`entertainment`, `lifestyle`, `sports`). Even at 10% training size (182 articles), linear TF-IDF already reaches **97.22% macro-F1**, leaving little headroom (`1.58%` total error rate) for neural models. To test a harder, lower-resource setting, we also benchmarked **IndicSentiment** (`kn`, 1,152 product reviews, binary `Positive`/`Negative`).

## 1. Datasets & Splits

| Dataset | Split | Total | Class Distribution |
| --- | --- | ---: | --- |
| `indicnlp_news` | `train` | 1,829 | `entertainment`: 584 · `lifestyle`: 613 · `sports`: 632 |
| `indicnlp_news` | `dev` | 203 | `entertainment`: 65 · `lifestyle`: 68 · `sports`: 70 |
| `indicnlp_news` | `test` | 2,030 | `entertainment`: 652 · `lifestyle`: 673 · `sports`: 705 |
| `indicsentiment` | `train` | 922 | `Negative`: 458 · `Positive`: 464 |
| `indicsentiment` | `dev` | 115 | `Negative`: 57 · `Positive`: 58 |
| `indicsentiment` | `test` | 115 | `Negative`: 57 · `Positive`: 58 |

## 2. Full Model Comparison (`indicnlp_news`, Test = 2,030)

Neural models were trained on RTX 3050 GPU (`epochs=10`, early stopping `patience=3` on `dev` macro-F1, `max_len=256`, seeds `42, 43, 44`) using our `local-small` (3M-token) `w2v_sg_300` and `ft_sg_300` embeddings; `IndicBERTv2` used `max_len=128`, `fp16`, `batch_size=16`, `epochs=3` (`seed=42`).

| Model | Embeddings / Backbone | Test Accuracy (Mean ± Std) | Test Macro-F1 (Mean ± Std) |
| --- | --- | ---: | ---: |
| `tfidf_logreg` (`C=2.0`) | Word 1–2 + Char 2–5 | 0.9813 | 0.9812 |
| **`tfidf_linsvc` (`C=1.0`, best)** | **Word 1–2 + Char 2–5** | **0.9842** | **0.9841** |
| `cnn_random_tuned` | Random (tuned) | **0.9801 ± 0.0016** | **0.9800 ± 0.0016** |
| `cnn_w2v_frozen` | `w2v_sg_300` (frozen) | 0.9665 ± 0.0085 | 0.9663 ± 0.0087 |
| `cnn_fasttext_frozen` | `ft_sg_300` (frozen) | 0.9667 ± 0.0053 | 0.9663 ± 0.0055 |
| `cnn_fasttext_tuned` | `ft_sg_300` (tuned) | 0.9716 ± 0.0012 | 0.9713 ± 0.0012 |
| `bilstm_random_tuned` | Random (tuned) | 0.9665 ± 0.0047 | 0.9664 ± 0.0048 |
| `bilstm_w2v_frozen` | `w2v_sg_300` (frozen) | 0.9644 ± 0.0015 | 0.9641 ± 0.0014 |
| `bilstm_fasttext_frozen` | `ft_sg_300` (frozen) | 0.9696 ± 0.0017 | 0.9693 ± 0.0018 |
| `bilstm_fasttext_tuned` | `ft_sg_300` (tuned) | 0.9721 ± 0.0035 | 0.9719 ± 0.0035 |
| `indicbert_v2` (`seed=42`) | `ai4bharat/IndicBERTv2-MLM-only` | 0.9798 | 0.9796 |

### Per-Class Test Breakdown (`tfidf_linsvc`, 32 errors / 2,030)

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `entertainment` | 0.9741 | 0.9801 | 0.9771 | 652 |
| `lifestyle` | 0.9910 | 0.9866 | 0.9888 | 673 |
| `sports` | 0.9872 | 0.9858 | 0.9865 | 705 |

## 3. Secondary Benchmark: `IndicSentiment` (`kn`, Test = 115)

| Model | Test Accuracy (Mean ± Std) | Test Macro-F1 (Mean ± Std) |
| --- | ---: | ---: |
| **`tfidf_logreg` (best)** | **0.8783** | **0.8783** |
| `tfidf_linsvc` | 0.8522 | 0.8521 |
| `cnn_random_tuned` (3 seeds) | 0.8000 ± 0.0000 | 0.7999 ± 0.0001 |
| `cnn_fasttext_frozen` (3 seeds) | 0.7884 ± 0.0133 | 0.7879 ± 0.0136 |
| `bilstm_random_tuned` (3 seeds) | 0.7739 ± 0.0230 | 0.7738 ± 0.0232 |
| `bilstm_fasttext_frozen` (3 seeds) | 0.7623 ± 0.0133 | 0.7600 ± 0.0167 |

## 4. Learning Curve & Error Analysis (`outputs/stats/clf_summary.json`, `outputs/clf_errors.tsv`)

| Train Fraction | `indicnlp_news` `tfidf_linsvc` F1 | `indicsentiment` `tfidf_logreg` F1 |
| --- | ---: | ---: |
| 10% | 0.9722 (182 rows) | 0.7995 (92 rows) |
| 25% | 0.9777 (457 rows) | 0.8347 (230 rows) |
| 50% | 0.9812 (914 rows) | 0.8956 (461 rows) |
| 100% | **0.9841** (1,829 rows) | **0.8783** (922 rows) |

| Confusion Matrix (`indicnlp_news`) | Learning Curve (`indicnlp_news`) |
| --- | --- |
| ![Confusion Matrix](../plots/clf_confusion.png) | ![Learning Curve](../plots/clf_learning_curve.png) |

Key takeaways (`observations.md` O35–O39, O44–O45, O47–O48):
1. **Linear TF-IDF vs Neural & `IndicBERTv2`:** On `indicnlp_news`, `tfidf_linsvc` (`0.9841`) edges out `cnn_random_tuned` (`0.9800`) and `IndicBERTv2` (`0.9796`, `max_len=128`), because `128`-token truncation omits article body cues on an already lexically separated 3-class split.
2. **Pretrained FastText vs Word2Vec & fine-tuning:** On `indicnlp_news` BiLSTM, frozen `ft_sg_300` (`0.9693`) beats frozen `w2v_sg_300` (`0.9641`, `+0.52` pp) and random init (`0.9664`), and fine-tuning lifts FastText further on both CNN (`0.9663 → 0.9713`) and BiLSTM (`0.9693 → 0.9719`).
3. **Harder `IndicSentiment` benchmark:** With only `922` short translated reviews, L2-regularized `tfidf_logreg` (`0.8783`) beats scratch neural models (`0.7600–0.7999`) by `+7.84` pp.
4. **Qualitative errors (`outputs/clf_errors.tsv`):** **26 of 32 `indicnlp_news` errors (81.25%)** involve `entertainment` crossing over with celebrity sports (`#97`, `#123`, `#476`, `#569`) or crawl boilerplate (`#281`/`#332` horoscopes, `#497`/`#970` `#Gomonster`, `#980` comment notice).
