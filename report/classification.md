# Stage 4: Kannada Text Classification (Step 13 — Baselines & Analysis)

This chapter documents the Stage 4 text classification data pipeline (`src/apps/classify/data.py`), TF-IDF baseline models (`src/apps/classify/baselines.py`), error/learning-curve analysis (`src/apps/classify/analyze.py`), and inference wrapper (`src/apps/classify/predict.py`) evaluated on Kannada news articles.

> **Dataset difficulty note:** `mteb/IndicNLPNewsClassification` (`kn`) contains **only 3 easy, lexically well-separated classes** (`entertainment`, `lifestyle`, `sports`). Even at 10% training size (182 articles), linear TF-IDF already reaches **97.22% macro-F1**, leaving little headroom (`1.58%` total error rate) for neural models.

## 1. Dataset & Splits (`indicnlp_news`)

We fetched the Parquet-backed Kannada split of **IndicNLP News** (`mteb/IndicNLPNewsClassification`, config `kn`) using `src.apps.classify.data`. Raw articles were normalized with `src.common.kannada.normalize` (Unicode NFC, zero-width removal, whitespace cleanup) and deduplicated, yielding **4,062** unique articles across three balanced categories (`entertainment`, `lifestyle`, `sports`). A deterministic stratified `90/10` carve from the training set produced `dev` (`seed=42`) while keeping the official `test` split intact:

| Split | Total | `entertainment` | `lifestyle` | `sports` |
| --- | ---: | ---: | ---: | ---: |
| `train` | 1,829 | 584 | 613 | 632 |
| `dev` | 203 | 65 | 68 | 70 |
| `test` | 2,030 | 652 | 673 | 705 |

## 2. Baseline Results (`outputs/stats/clf_indicnlp_news_baselines.json`)

Both baselines share a `FeatureUnion` over canonical `src.common.tokenizer` word `1–2` grams and `char_wb` `2–5` grams (`167,856` total TF-IDF features, `min_df=2`, `sublinear_tf=True`, `seed=42`):

| Model | Features | Dev Acc | Dev Macro-F1 | Test Acc | Test Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tfidf_logreg` (`C=2.0`) | 167,856 | 0.9704 | 0.9703 | 0.9813 | 0.9812 |
| **`tfidf_linsvc` (`C=1.0`, best)** | **167,856** | **0.9803** | **0.9802** | **0.9842** | **0.9841** |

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

Key takeaways (`observations.md` O35–O39):
1. **Strong lexical + subword linear baseline:** Word 1–2 grams combined with character 2–5 grams achieve **98.42% accuracy / 0.9841 macro-F1** on 2,030 held-out Kannada news articles, and already hit **0.9722 macro-F1** with only 182 training examples (`10%`).
2. **Error distribution:** `lifestyle` and `sports` are nearly disjoint (`0` `lifestyle`→`sports`, `2` `sports`→`lifestyle`), whereas **26 of 32 errors (81.25%)** involve `entertainment` (`entertainment→sports`: 9, `lifestyle→entertainment`: 9, `sports→entertainment`: 8).
3. **Qualitative causes (`outputs/clf_errors.tsv`):** Misclassifications stem from celebrity-athlete crossover stories (e.g., `#97` KCC actors cricket cup, `#123` Sehwag tweet, `#476` Virat dancing at Yuvraj's wedding, `#569` Kohli–Anushka) and residual web crawl chrome/boilerplate in the external benchmark (`#281`/`#332` horoscope columns, `#497`/`#970` `#Gomonster` promo banners, `#980` email-comment notices).

## 4. TODO (not yet run)

- **CNN (`src/apps/classify/cnn.py`)**: Kim TextCNN (`3/4/5` filters) with `--emb random | w2v | fasttext` (frozen vs fine-tuned), 3 seeds (`42, 43, 44`), mean ± std to `runs.csv`. *(Code written; awaiting `torch` + embeddings.)*
- **BiLSTM (`src/apps/classify/bilstm.py`)**: BiLSTM + attention with `--emb random | w2v | fasttext`, 3 seeds. *(Code written; awaiting `torch` + embeddings.)*
- **IndicBERTv2 (`src/apps/classify/finetune_bert.py`)**: `ai4bharat/IndicBERTv2-MLM-only` (`max_len=128`, `fp16`, `batch=16`, 3 seeds). *(Not yet run.)*
