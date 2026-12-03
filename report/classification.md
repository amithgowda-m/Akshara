# Stage 4: Kannada Text Classification (Step 13 — Baselines)

This chapter documents the Stage 4 text classification data pipeline (`src/apps/classify/data.py`), TF-IDF baseline models (`src/apps/classify/baselines.py`), and inference wrapper (`src/apps/classify/predict.py`) evaluated on Kannada news articles.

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

Key takeaways (`observations.md` O35–O37):
1. **Strong lexical + subword linear baseline:** Word 1–2 grams combined with character 2–5 grams already achieve **98.42% accuracy / 0.9841 macro-F1** on 2,030 held-out Kannada news articles.
2. **Error distribution:** `lifestyle` and `sports` are nearly disjoint (`0` `lifestyle`→`sports`, `2` `sports`→`lifestyle`), whereas **26 of 32 errors (81.25%)** involve `entertainment` crossing over with celebrity lifestyle or sports news.

## 3. TODO (not yet run)

- **CNN (`src/apps/classify/cnn.py`)**: Kim TextCNN (`3/4/5` filters) with `--emb random | w2v | fasttext` (frozen vs fine-tuned), 3 seeds (`42, 43, 44`), mean ± std to `runs.csv`.
- **BiLSTM (`src/apps/classify/bilstm.py`)**: BiLSTM + attention with `--emb random | w2v | fasttext`, 3 seeds.
- **IndicBERTv2 (`src/apps/classify/finetune_bert.py`)**: `ai4bharat/IndicBERTv2-MLM-only` (`max_len=128`, `fp16`, `batch=16`, 3 seeds).
- **Analysis & Plots (`src/apps/classify/analyze.py`)**: learning curve (`10% / 25% / 50% / 100%`), saved confusion matrix plot (`plots/clf_confusion.png`), and 20 misclassified examples with error reasons.
