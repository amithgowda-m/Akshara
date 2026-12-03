# Stage 4: Kannada Text Classification (Step 13)

This chapter documents the Stage 4 text classification data pipeline (`src/apps/classify/data.py`), TF-IDF baseline models (`src/apps/classify/baselines.py`), neural classifiers (`src/apps/classify/cnn.py`, `src/apps/classify/bilstm.py`), error/learning-curve analysis (`src/apps/classify/analyze.py`), and inference wrapper (`src/apps/classify/predict.py`) evaluated on Kannada news articles.

> **Dataset difficulty note:** `mteb/IndicNLPNewsClassification` (`kn`) contains **only 3 easy, lexically well-separated classes** (`entertainment`, `lifestyle`, `sports`). Even at 10% training size (182 articles), linear TF-IDF already reaches **97.22% macro-F1**, leaving little headroom (`1.58%` total error rate) for neural models.

## 1. Dataset & Splits (`indicnlp_news`)

We fetched the Parquet-backed Kannada split of **IndicNLP News** (`mteb/IndicNLPNewsClassification`, config `kn`) using `src.apps.classify.data`. Raw articles were normalized with `src.common.kannada.normalize` (Unicode NFC, zero-width removal, whitespace cleanup) and deduplicated, yielding **4,062** unique articles across three balanced categories (`entertainment`, `lifestyle`, `sports`). A deterministic stratified `90/10` carve from the training set produced `dev` (`seed=42`) while keeping the official `test` split intact:

| Split | Total | `entertainment` | `lifestyle` | `sports` |
| --- | ---: | ---: | ---: | ---: |
| `train` | 1,829 | 584 | 613 | 632 |
| `dev` | 203 | 65 | 68 | 70 |
| `test` | 2,030 | 652 | 673 | 705 |

## 2. Full Model Comparison (`runs.csv`, 3-Seed Mean ± Std for Neural Models)

Neural models were trained on RTX 3050 GPU (`epochs=10`, early stopping `patience=3` on `dev` macro-F1, `max_len=256`, seeds `42, 43, 44`), using our `local-small` (3M-token) `w2v_sg_300` and `ft_sg_300` embeddings:

| Model | Embeddings | Test Accuracy (Mean ± Std) | Test Macro-F1 (Mean ± Std) |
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

### Per-Class Test Breakdown (`tfidf_linsvc`, 32 errors / 2,030)

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `entertainment` | 0.9741 | 0.9801 | 0.9771 | 652 |
| `lifestyle` | 0.9910 | 0.9866 | 0.9888 | 673 |
| `sports` | 0.9872 | 0.9858 | 0.9865 | 705 |

## 3. Learning Curve & Error Analysis (`outputs/stats/clf_summary.json`, `outputs/clf_errors.tsv`)

| Train Fraction | Train Rows | `tfidf_logreg` Macro-F1 | `tfidf_linsvc` Macro-F1 |
| --- | ---: | ---: | ---: |
| 10% | 182 | 0.9722 | 0.9722 |
| 25% | 457 | 0.9767 | 0.9777 |
| 50% | 914 | 0.9787 | 0.9812 |
| 100% | 1,829 | 0.9812 | **0.9841** |

| Confusion Matrix (`tfidf_linsvc`) | Learning Curve (`10%–100%`) |
| --- | --- |
| ![Confusion Matrix](../plots/clf_confusion.png) | ![Learning Curve](../plots/clf_learning_curve.png) |

Key takeaways (`observations.md` O35–O39, O44–O45):
1. **Strong lexical + subword linear baseline:** Word 1–2 grams combined with character 2–5 grams achieve **98.42% accuracy / 0.9841 macro-F1** on 2,030 held-out Kannada news articles, and already hit **0.9722 macro-F1** with only 182 training examples (`10%`).
2. **Pretrained FastText vs Word2Vec & fine-tuning:** On BiLSTM, frozen `ft_sg_300` (`0.9693`) outperforms frozen `w2v_sg_300` (`0.9641`, `+0.52` pp) and random init (`0.9664`), and fine-tuning lifts FastText further on both CNN (`0.9663 → 0.9713`) and BiLSTM (`0.9693 → 0.9719`).
3. **CNN vs TF-IDF:** `cnn_random_tuned` (`0.9800 ± 0.0016`) comes within **0.41 pp** of `tfidf_linsvc` (`0.9841`) because 3/4/5-gram filters capture topical news n-grams directly without being constrained by 3M-token `local-small` priors.
4. **Error distribution & causes (`outputs/clf_errors.tsv`):** **26 of 32 errors (81.25%)** involve `entertainment` (`entertainment→sports`: 9, `lifestyle→entertainment`: 9, `sports→entertainment`: 8) driven by celebrity-athlete crossover articles (`#97`, `#123`, `#476`, `#569`) and residual crawl boilerplate (`#281`/`#332` horoscopes, `#497`/`#970` `#Gomonster`, `#980` email notice).

## 4. TODO (not yet run)

- **IndicBERTv2 (`src/apps/classify/finetune_bert.py`)**: `ai4bharat/IndicBERTv2-MLM-only` (`max_len=128`, `fp16`, `batch=16`). *(Code ready; skipped to stay within time budget and avoid >500 MB transformer download.)*
